"""服务配置。"""
import os
from dataclasses import dataclass
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent


def _env_int(name: str, default: int) -> int:
    v = os.getenv(name)
    return int(v) if v and v.strip() else default


def _env_bool(name: str, default: bool) -> bool:
    v = os.getenv(name)
    if v is None:
        return default
    return v.strip().lower() in ('1', 'true', 'yes', 'on')


@dataclass
class Settings:
    host: str = "0.0.0.0"
    port: int = 8001

    tasks_root: Path = BASE_DIR / "tasks_root"
    max_concurrency: int = 1
    max_queue: int = 10
    max_upload_bytes: int = 200 * 1024 * 1024
    task_ttl_hours: int = 24
    cleanup_interval_seconds: int = 3600
    delete_after_fetch: bool = False        # True: client 取回 result 后立即删除任务

    # 解析/合并进程环境（magic_pdf + BioMiner）
    gpu: str = "4"                          # CUDA_VISIBLE_DEVICES
    force_no_weights_only: bool = True      # TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD=1
    hf_hub_offline: bool = True             # HF_HUB_OFFLINE=1

    # 动态 batch
    batch_max_size: int = 4                 # 最多攒几个 PDF 一批
    batch_max_wait: float = 5.0             # 队列空时等多久（秒）

    # 模型加载模式
    preload_model: bool = False             # True: 启动预加载模型；False: 懒加载（首任务加载）


def _load() -> Settings:
    return Settings(
        host=os.getenv("HOST", "0.0.0.0"),
        port=_env_int("PORT", 8001),
        tasks_root=Path(os.getenv("TASKS_ROOT", str(BASE_DIR / "tasks_root"))),
        max_concurrency=_env_int("MAX_CONCURRENCY", 1),
        max_queue=_env_int("MAX_QUEUE", 10),
        max_upload_bytes=_env_int("MAX_UPLOAD_MB", 200) * 1024 * 1024,
        task_ttl_hours=_env_int("TASK_TTL_HOURS", 24),
        cleanup_interval_seconds=_env_int("CLEANUP_INTERVAL", 3600),
        gpu=os.getenv("GPU", "4"),
        batch_max_size=_env_int("BATCH_MAX_SIZE", 4),
        batch_max_wait=float(os.getenv("BATCH_MAX_WAIT", "5.0")),
        delete_after_fetch=_env_bool("DELETE_AFTER_FETCH", False),
        preload_model=_env_bool("PRELOAD_MODEL", False),
    )


settings = _load()
