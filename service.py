"""
后台任务管理：TaskManager。

worker 通过 subprocess 调用 full_pipeline.sh（mineru 环境：magic_pdf 解析 + VLM 合并 + 导出），
输出到 {task_dir}/output/{pdf名}/auto/。
"""
import json
import logging
import os
import shutil
import subprocess
import threading
import time
import uuid
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional

from config import settings

logger = logging.getLogger(__name__)

FULL_PIPELINE_SH = str(Path(__file__).resolve().parent / 'full_pipeline.sh')


def _now() -> datetime:
    return datetime.now(timezone.utc)


@dataclass
class TaskRecord:
    task_id: str
    file_name: str
    task_dir: Path
    input_path: Path
    created_at: datetime
    status: str = 'pending'
    started_at: Optional[datetime] = None
    finished_at: Optional[datetime] = None
    error: Optional[str] = None
    result: Optional[dict] = None
    future: Optional[Future] = None

    def to_brief(self) -> dict:
        return {
            'task_id': self.task_id,
            'status': self.status,
            'file_name': self.file_name,
            'created_at': self.created_at,
        }


class QueueFullError(Exception):
    pass


def _worker_env() -> dict:
    env = dict(os.environ)
    env['TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD'] = '1'
    env['HF_HUB_OFFLINE'] = '1'
    env['CUDA_VISIBLE_DEVICES'] = settings.gpu
    return env


def _find_doc_out(task_dir: Path) -> Optional[str]:
    """full_pipeline.sh 输出到 {task_dir}/output/{name}/auto/。"""
    out_root = task_dir / 'output'
    if not out_root.is_dir():
        return None
    for d in out_root.iterdir():
        if d.is_dir():
            auto = d / 'auto'
            if auto.is_dir():
                return str(auto)
    return None


def _collect_files(doc_out: str) -> list:
    """列出 doc_out 下文件（相对路径 + 大小）。"""
    root = Path(doc_out)
    files = []
    for p in sorted(root.rglob('*')):
        if p.is_file():
            files.append({
                'path': str(p.relative_to(root)),
                'size_bytes': p.stat().st_size,
            })
    return files


class TaskManager:
    def __init__(self, tasks_root, max_concurrency=1, max_queue=10,
                 ttl_hours=24, cleanup_interval=3600):
        self._tasks_root = Path(tasks_root)
        self._tasks_root.mkdir(parents=True, exist_ok=True)
        self._max_queue = max_queue
        self._ttl_hours = ttl_hours
        self._lock = threading.Lock()
        self._tasks: dict = {}
        self._executor = ThreadPoolExecutor(max_workers=max(1, max_concurrency),
                                            thread_name_prefix='legacy')
        self._stop = threading.Event()
        if ttl_hours > 0:
            threading.Thread(target=self._cleanup_loop, daemon=True).start()

    def reserve(self, file_name: str) -> TaskRecord:
        with self._lock:
            pending = sum(1 for r in self._tasks.values() if r.status == 'pending')
            if pending >= self._max_queue:
                raise QueueFullError(f'队列已满（{self._max_queue} 个待处理任务）')
            task_id = uuid.uuid4().hex
            task_dir = self._tasks_root / task_id
            (task_dir / 'input').mkdir(parents=True)
            (task_dir / 'output').mkdir(parents=True)
            record = TaskRecord(
                task_id=task_id,
                file_name=file_name,
                task_dir=task_dir,
                input_path=task_dir / 'input' / file_name,
                created_at=_now(),
            )
            self._tasks[task_id] = record
        return record

    def enqueue(self, record: TaskRecord) -> None:
        fut = self._executor.submit(self._run_task, record)
        record.future = fut
        fut.add_done_callback(lambda _f, tid=record.task_id: self._on_done(tid))

    def get(self, task_id: str) -> Optional[TaskRecord]:
        with self._lock:
            return self._tasks.get(task_id)

    def list_tasks(self, limit=50) -> list:
        with self._lock:
            items = sorted(self._tasks.values(), key=lambda r: r.created_at, reverse=True)
            return [r.to_brief() for r in items[:limit]]

    def stats(self) -> dict:
        with self._lock:
            running = sum(1 for r in self._tasks.values() if r.status == 'running')
            pending = sum(1 for r in self._tasks.values() if r.status == 'pending')
            total = len(self._tasks)
        return {'active': running, 'queued': pending, 'total': total}

    def cancel(self, task_id: str) -> str:
        with self._lock:
            r = self._tasks.get(task_id)
            if not r:
                return 'not_found'
            if r.status == 'pending':
                if r.future is not None and r.future.cancel():
                    r.status = 'cancelled'
                    r.finished_at = _now()
                    return 'cancelled'
                return 'running'
            if r.status == 'running':
                return 'running'
            return 'terminal'

    def delete(self, task_id: str, force=False) -> bool:
        with self._lock:
            r = self._tasks.get(task_id)
            if not r:
                return False
            if not force and r.status in ('pending', 'running'):
                return False
            self._tasks.pop(task_id)
        shutil.rmtree(r.task_dir, ignore_errors=True)
        return True

    def shutdown(self):
        self._stop.set()
        self._executor.shutdown(wait=False, cancel_futures=True)

    def _run_task(self, record: TaskRecord):
        with self._lock:
            if record.status == 'cancelled':
                return
            record.status = 'running'
            record.started_at = _now()
        log_path = record.task_dir / 'task.log'
        try:
            with open(log_path, 'w', encoding='utf-8') as lf:
                result = subprocess.run(
                    ['bash', FULL_PIPELINE_SH, str(record.input_path), str(record.task_dir / 'output')],
                    env=_worker_env(), stdout=lf, stderr=subprocess.STDOUT,
                )
            if result.returncode != 0:
                raise RuntimeError(f'full_pipeline.sh 退出码 {result.returncode}')
            doc_out = _find_doc_out(record.task_dir)
            if not doc_out:
                raise RuntimeError('未找到输出目录 {name}/auto/')
            summary = {
                'output_dir': str(record.task_dir / 'output'),
                'doc_out': doc_out,
                'files': _collect_files(doc_out),
            }
        except Exception as e:
            logger.error(f'[{record.task_id}] 失败: {e}')
            with self._lock:
                record.status = 'failed'
                record.error = str(e)
                record.finished_at = _now()
            return
        with self._lock:
            record.status = 'succeeded'
            record.result = summary
            record.finished_at = _now()
        logger.info(f'[{record.task_id}] 完成')

    def _on_done(self, task_id: str):
        with self._lock:
            r = self._tasks.get(task_id)
            if r:
                r.future = None

    def _cleanup_loop(self):
        ttl_s = self._ttl_hours * 3600
        while not self._stop.wait(self._cleanup_interval or 3600):
            if ttl_s <= 0:
                continue
            now_ts = time.time()
            with self._lock:
                expired = [tid for tid, r in self._tasks.items()
                           if r.status in ('succeeded', 'failed', 'cancelled')
                           and r.finished_at and (now_ts - r.finished_at.timestamp()) > ttl_s]
                for tid in expired:
                    r = self._tasks.pop(tid, None)
                    if r:
                        shutil.rmtree(r.task_dir, ignore_errors=True)
