"""
老版本 MinerU 文档解析+合并 HTTP 服务（异步任务）。

用法: bash start.sh
接口:
  POST   /api/v1/tasks           上传 PDF，创建解析+合并任务
  GET    /api/v1/tasks/{id}      查询状态
  GET    /api/v1/tasks/{id}/result   按文件结构返回产物
  GET    /api/v1/tasks/{id}/download/{path}   下载产物
  GET    /api/v1/tasks           任务列表
  DELETE /api/v1/tasks/{id}      取消/删除
  GET    /healthz
"""
import base64
import json
import logging
import os
from contextlib import asynccontextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional

logger = logging.getLogger('app')

from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, PlainTextResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from config import settings
from service import TaskManager, QueueFullError

_ALLOWED_EXT = {'.pdf'}
_TEXT_EXTS = {'.json', '.md', '.txt'}


class TaskParams(BaseModel):
    file_name: str


class TaskCreated(BaseModel):
    task_id: str
    status: str
    params: TaskParams
    detail_url: str


class TaskStatus(BaseModel):
    task_id: str
    status: str
    created_at: datetime
    started_at: Optional[datetime] = None
    finished_at: Optional[datetime] = None
    params: TaskParams
    result: Optional[dict] = None
    error: Optional[str] = None


class Health(BaseModel):
    status: str
    active_tasks: int
    queued_tasks: int
    max_concurrency: int
    uptime_seconds: int
    version: str


@asynccontextmanager
async def lifespan(_app: FastAPI):
    yield
    task_manager.shutdown()


app = FastAPI(title='老版本 MinerU 文档处理服务', version='0.1.0', lifespan=lifespan)
app.add_middleware(CORSMiddleware, allow_origins=['*'], allow_methods=['*'], allow_headers=['*'])

task_manager = TaskManager(
    tasks_root=settings.tasks_root,
    max_concurrency=settings.max_concurrency,
    max_queue=settings.max_queue,
    ttl_hours=settings.task_ttl_hours,
    cleanup_interval=settings.cleanup_interval_seconds,
)

app.mount('/files', StaticFiles(directory=str(settings.tasks_root)), name='files')


def _magic_ok(path: Path) -> bool:
    try:
        with open(path, 'rb') as f:
            return f.read(5) == b'%PDF-'
    except OSError:
        return False


async def _stream_to_disk(file: UploadFile, dest: Path, max_bytes: int) -> int:
    size = 0
    with open(dest, 'wb') as f:
        while True:
            chunk = await file.read(1024 * 1024)
            if not chunk:
                break
            size += len(chunk)
            if size > max_bytes:
                raise HTTPException(status_code=413, detail='文件超过大小限制')
            f.write(chunk)
    return size


def _safe_rel(rel: str) -> Optional[str]:
    """清理下载路径，防目录穿越。"""
    parts = [p for p in rel.replace('\\', '/').split('/') if p and p not in ('.', '..')]
    return '/'.join(parts) if parts else None


@app.post('/api/v1/tasks', status_code=202, response_model=TaskCreated)
async def create_task(file: UploadFile = File(...)):
    filename = os.path.basename((file.filename or '').replace('\\', '/'))
    ext = os.path.splitext(filename)[1].lower()
    if not filename or ext not in _ALLOWED_EXT:
        raise HTTPException(status_code=400, detail=f'仅支持 .pdf 文件，收到: {ext or "(无扩展名)"}')

    try:
        record = task_manager.reserve(filename)
    except QueueFullError as e:
        raise HTTPException(status_code=429, detail=str(e))

    try:
        await _stream_to_disk(file, record.input_path, settings.max_upload_bytes)
    except HTTPException:
        task_manager.delete(record.task_id, force=True)
        raise

    if not _magic_ok(record.input_path):
        task_manager.delete(record.task_id, force=True)
        raise HTTPException(status_code=400, detail='文件不是有效的 PDF（魔数校验失败）')

    task_manager.enqueue(record)
    logger.info(f'POST /tasks | 文件: {filename} | task_id: {record.task_id}')
    return TaskCreated(
        task_id=record.task_id,
        status='pending',
        params={'file_name': filename},
        detail_url=f'/api/v1/tasks/{record.task_id}',
    )


@app.get('/api/v1/tasks/{task_id}', response_model=TaskStatus)
def get_task(task_id: str):
    r = task_manager.get(task_id)
    if not r:
        raise HTTPException(status_code=404, detail='任务不存在或已被清理')
    return {
        'task_id': r.task_id,
        'status': r.status,
        'created_at': r.created_at,
        'started_at': r.started_at,
        'finished_at': r.finished_at,
        'params': {'file_name': r.file_name},
        'result': r.result,
        'error': r.error,
    }


@app.get('/api/v1/tasks/{task_id}/result')
def get_result(task_id: str, include_content: bool = True):
    r = task_manager.get(task_id)
    if not r:
        raise HTTPException(status_code=404, detail='任务不存在或已被清理')
    if r.status != 'succeeded' or not r.result:
        raise HTTPException(status_code=409, detail=f'任务未完成（当前状态 {r.status}）')

    doc_out = Path(r.result['doc_out'])
    files = []
    for p in sorted(doc_out.rglob('*')):
        if not p.is_file():
            continue
        rel = str(p.relative_to(doc_out))
        entry = {'path': rel, 'size_bytes': p.stat().st_size}
        if include_content:
            if p.suffix.lower() in _TEXT_EXTS:
                # 文本/JSON：直接返回内容
                try:
                    raw = p.read_text(encoding='utf-8', errors='replace')
                    entry['content'] = json.loads(raw) if p.suffix.lower() == '.json' else raw
                except Exception:
                    pass
            else:
                # 二进制（图片/PDF）：返回 base64，client 可直接保存
                entry['content_base64'] = base64.b64encode(p.read_bytes()).decode('utf-8')
        files.append(entry)

    result = {'task_id': r.task_id, 'status': r.status, 'doc_out': r.result['doc_out'], 'files': files}
    if settings.delete_after_fetch:
        # 取回即删模式：返回所有文件后立即删除任务（记录 + 产物目录）
        logger.info(f'取回即删: 任务 {task_id} 结果已返回，删除任务')
        task_manager.delete(task_id)
    return result


@app.get('/api/v1/tasks/{task_id}/download/{rel_path:path}')
def download(task_id: str, rel_path: str):
    r = task_manager.get(task_id)
    if not r:
        raise HTTPException(status_code=404, detail='任务不存在或已被清理')
    if r.status != 'succeeded' or not r.result:
        raise HTTPException(status_code=409, detail=f'任务未完成（当前状态 {r.status}）')
    rel = _safe_rel(rel_path)
    if not rel:
        raise HTTPException(status_code=400, detail='非法路径')
    fpath = Path(r.result['doc_out']) / rel
    if not fpath.is_file():
        raise HTTPException(status_code=404, detail='文件不存在')
    media = 'application/json' if fpath.suffix == '.json' else 'text/markdown' if fpath.suffix == '.md' else 'application/octet-stream'
    logger.info(f'GET /download | task: {task_id} | 文件: {rel}')
    return FileResponse(fpath, media_type=media, filename=fpath.name)


@app.get('/api/v1/tasks')
def list_tasks(limit: int = 50):
    s = task_manager.stats()
    return {'total': s['total'], 'active': s['active'], 'queued': s['queued'],
            'tasks': task_manager.list_tasks(limit)}


@app.delete('/api/v1/tasks/{task_id}')
def delete_task(task_id: str):
    state = task_manager.cancel(task_id)
    if state == 'not_found':
        raise HTTPException(status_code=404, detail='任务不存在或已被清理')
    if state == 'running':
        raise HTTPException(status_code=409, detail='任务正在执行，无法取消')
    task_manager.delete(task_id)
    return {'status': state if state == 'cancelled' else 'deleted', 'deleted': True}


@app.get('/healthz', response_model=Health)
def healthz():
    s = task_manager.stats()
    return {
        'status': 'ok',
        'active_tasks': s['active'],
        'queued_tasks': s['queued'],
        'max_concurrency': settings.max_concurrency,
        'uptime_seconds': int((datetime.now(timezone.utc) - _START).total_seconds()),
        'version': '0.1.0',
    }


_START = datetime.now(timezone.utc)
