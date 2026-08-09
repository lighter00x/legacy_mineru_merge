"""
后台任务管理：TaskManager。

常驻 worker 进程（worker.py）处理任务：动态攒 batch 解析 + 逐个合并导出。
服务端用 multiprocessing.Queue 发任务、收结果；线程监听结果更新任务状态。
"""
import logging
import multiprocessing
import shutil
import threading
import time
import uuid
from dataclasses import dataclass
from datetime import datetime, timezone
from logging.handlers import RotatingFileHandler
from pathlib import Path
from typing import Optional

from config import settings
from worker import worker_loop

LOG_DIR = Path(__file__).resolve().parent / 'logs'
LOG_DIR.mkdir(exist_ok=True)

logger = logging.getLogger(__name__)


def _setup_logging():
    """服务进程日志：写 logs/service.log + 控制台。"""
    fmt = logging.Formatter('%(asctime)s | %(levelname)s | %(name)s | %(message)s')
    root = logging.getLogger()
    root.setLevel(logging.INFO)
    if not any(isinstance(h, RotatingFileHandler) for h in root.handlers):
        fh = RotatingFileHandler(str(LOG_DIR / 'service.log'),
                                 maxBytes=10 * 1024 * 1024, backupCount=5, encoding='utf-8')
        fh.setFormatter(fmt)
        root.addHandler(fh)
        sh = logging.StreamHandler()
        sh.setFormatter(fmt)
        root.addHandler(sh)


_setup_logging()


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

    def to_brief(self) -> dict:
        return {
            'task_id': self.task_id,
            'status': self.status,
            'file_name': self.file_name,
            'created_at': self.created_at,
        }


class QueueFullError(Exception):
    pass


class TaskManager:
    def __init__(self, tasks_root, max_concurrency=1, max_queue=10,
                 ttl_hours=24, cleanup_interval=3600):
        self._tasks_root = Path(tasks_root)
        self._tasks_root.mkdir(parents=True, exist_ok=True)
        self._max_queue = max_queue
        self._ttl_hours = ttl_hours
        self._cleanup_interval = cleanup_interval
        self._lock = threading.Lock()
        self._tasks: dict = {}
        self._stop = multiprocessing.Event()

        # 常驻 worker 进程（1 个，模型加载一次）
        self._task_queue = multiprocessing.Queue()
        self._result_queue = multiprocessing.Queue()
        self._process = multiprocessing.Process(
            target=worker_loop,
            args=(self._task_queue, self._result_queue, self._stop),
            daemon=True,
        )
        self._process.start()

        # 结果监听线程
        threading.Thread(target=self._result_listener, daemon=True).start()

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
        logger.info(f'提交任务 {task_id} | 文件: {file_name} | 队列待处理: {pending + 1}')
        return record

    def enqueue(self, record: TaskRecord) -> None:
        self._task_queue.put({
            'task_id': record.task_id,
            'file_name': record.file_name,
            'input_path': str(record.input_path),
            'output_dir': str(record.task_dir / 'output'),
        })
        logger.info(f'任务入队 {record.task_id}')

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
        """worker 进程已接管任务，队列中/运行中均无法取消；仅终态可删除。"""
        with self._lock:
            r = self._tasks.get(task_id)
            if not r:
                return 'not_found'
            if r.status in ('pending', 'running'):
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
        self._process.join(timeout=5)

    # ── 结果监听 ──────────────────────────────────────────────
    def _result_listener(self):
        while True:
            kind, task_id, payload = self._result_queue.get()
            with self._lock:
                r = self._tasks.get(task_id)
                if not r:
                    continue
                if kind == 'running':
                    r.status = 'running'
                    r.started_at = _now()
                    logger.info(f'任务开始 {task_id} | 文件: {r.file_name}')
                elif kind == 'succeeded':
                    r.status = 'succeeded'
                    r.result = payload
                    r.finished_at = _now()
                    logger.info(f'[{task_id}] 完成')
                elif kind == 'failed':
                    r.status = 'failed'
                    r.error = payload
                    r.finished_at = _now()
                    logger.error(f'[{task_id}] 失败: {payload}')

    # ── 清理 ──────────────────────────────────────────────────
    def _cleanup_loop(self):
        ttl_s = self._ttl_hours * 3600
        while True:
            time.sleep(self._cleanup_interval or 3600)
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
