"""
常驻 worker 进程：动态 batch 解析 + 逐个合并导出。

模型加载一次（magic_pdf ModelSingleton），多次解析复用；
worker 从任务队列动态攒 batch，用 batch_do_parse 批量推理多个 PDF。
"""
import logging
import os
import queue
import shutil
import sys
import tempfile
import time
from datetime import datetime
from pathlib import Path

# 必须在 import magic_pdf 前设置
os.environ.setdefault('MINERU_MODEL_SOURCE', 'local')
os.environ['TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD'] = '1'
os.environ['HF_HUB_OFFLINE'] = '1'
os.environ['CUDA_VISIBLE_DEVICES'] = os.getenv('GPU', '4')

sys.path.insert(0, str(Path(__file__).resolve().parent))
from config import settings  # noqa: E402

_LOG_DIR = Path(__file__).resolve().parent / 'logs'
_LOG_DIR.mkdir(exist_ok=True)
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s | %(levelname)s | %(name)s | %(message)s',
    handlers=[
        logging.FileHandler(_LOG_DIR / 'worker.log', encoding='utf-8'),
        logging.StreamHandler(),
    ],
)
logger = logging.getLogger('worker')


def _task_log(task: dict, message: str):
    """写每个任务的操作记录到 {task_dir}/task.log。"""
    try:
        task_dir = Path(task['output_dir']).parent
        ts = datetime.now().strftime('%Y-%m-%d %H:%M:%S')
        with open(task_dir / 'task.log', 'a', encoding='utf-8') as f:
            f.write(f'[{ts}] {message}\n')
    except Exception:
        pass


def _collect_files(root) -> list:
    files = []
    for p in sorted(Path(root).rglob('*')):
        if p.is_file():
            files.append({'path': str(p.relative_to(root)), 'size_bytes': p.stat().st_size})
    return files


def _find_auto(parse_tmp: str, file_name: str) -> Path:
    """定位 batch_do_parse 输出目录 {文件名}/auto/（middle.json 名为 {file_name}_middle.json）。"""
    for d in Path(parse_tmp).rglob('auto'):
        if d.is_dir() and (d / f'{file_name}_middle.json').exists():
            return d
    raise FileNotFoundError(f'解析输出目录未找到: {file_name}')


def _merge_one(task: dict, parse_tmp: str) -> dict:
    """对单个 PDF：归拢解析产物 → VLM 合并 → 导出，返回 summary。

    输出用 mineru 默认结构: {output_dir}/{PDF文件名}/auto/
    """
    from pipeline import run_pipeline

    file_name = task['file_name']          # 含扩展名，如 docA.pdf
    stem = Path(file_name).stem            # 去扩展名，如 docA
    auto_src = _find_auto(parse_tmp, file_name)
    doc_out = Path(task['output_dir']) / stem / 'auto'
    doc_out.mkdir(parents=True, exist_ok=True)

    # 归拢解析产物到 {文档名}/auto/，文件名去掉 .pdf 前缀（docA.pdf_middle.json → docA_middle.json）
    for f in auto_src.iterdir():
        if f.is_file():
            new_name = (stem + f.name[len(file_name):]) if f.name.startswith(file_name) else f.name
            shutil.copy2(f, doc_out / new_name)
    img_src = auto_src / 'images'
    if img_src.is_dir():
        shutil.copytree(img_src, doc_out / 'images', dirs_exist_ok=True)

    middle_json = doc_out / f'{stem}_middle.json'
    if not middle_json.exists():
        raise FileNotFoundError(f'middle.json 未找到: {middle_json}')
    origin_pdf = doc_out / f'{stem}_origin.pdf'

    run_pipeline(
        middle_json_path=str(middle_json),
        pdf_path=str(origin_pdf) if origin_pdf.exists() else task['input_path'],
        output_dir=str(doc_out),
        enable_vlm=True,
        enable_cross=True,
        log_level='INFO',
    )
    return {
        'output_dir': str(Path(task['output_dir'])),
        'doc_out': str(doc_out),
        'files': _collect_files(doc_out),
    }


def _process_batch(tasks: list, result_queue):
    """批量解析 + 逐个合并。"""
    parse_tmp = tempfile.mkdtemp(prefix='legacy_batch_')
    try:
        names = [t['file_name'] for t in tasks]
        bytes_list = [Path(t['input_path']).read_bytes() for t in tasks]
        logger.info(f'batch 解析 {len(tasks)} 篇: {names}')
        from magic_pdf.tools.common import batch_do_parse
        batch_do_parse(
            output_dir=parse_tmp,
            pdf_file_names=names,
            pdf_bytes_or_datasets=bytes_list,
            parse_method='auto',
        )
        for t in tasks:
            try:
                summary = _merge_one(t, parse_tmp)
                _task_log(t, f'解析+合并完成 | doc_out: {summary["doc_out"]} | 文件数: {len(summary["files"])}')
                result_queue.put(('succeeded', t['task_id'], summary))
            except Exception as e:
                logger.exception(f'[{t["task_id"]}] 合并失败: {e}')
                _task_log(t, f'失败: {e}')
                result_queue.put(('failed', t['task_id'], str(e)))
    finally:
        shutil.rmtree(parse_tmp, ignore_errors=True)


def _preload_model():
    """预加载解析模型（magic_pdf ModelSingleton 缓存，常驻复用）。

    ocr=True 覆盖扫描/混合 PDF（绝大多数）；纯文本 PDF 首次解析会再加载 ocr=False。
    """
    from magic_pdf.model.doc_analyze_by_custom_model import custom_model_init
    logger.info('预加载解析模型（首次约 10-30 秒）...')
    custom_model_init(ocr=True, show_log=False, lang=None)
    logger.info('模型预加载完成，常驻复用')


def worker_loop(task_queue, result_queue, stop_event):
    """常驻 worker 主循环。

    模型加载双模式（config.PRELOAD_MODEL）:
      - True  : 启动时预加载（首任务无需等待模型加载）
      - False : 懒加载（模型在首次解析时加载并常驻）
    """
    if settings.preload_model:
        logger.info('worker 启动，预加载模型模式...')
        try:
            _preload_model()
        except Exception as e:
            logger.warning(f'模型预加载失败（首任务时会再加载）: {e}')
    else:
        logger.info('worker 启动（懒加载模式：模型在首次解析时加载并常驻）')
    while not stop_event.is_set():
        try:
            first = task_queue.get(timeout=1.0)
        except queue.Empty:
            continue

        batch = [first]
        # 动态攒 batch：队列里有更多任务就一起拿，直到满或等待超时
        deadline = time.time() + settings.batch_max_wait
        while len(batch) < settings.batch_max_size and time.time() < deadline:
            try:
                batch.append(task_queue.get(timeout=0.2))
            except queue.Empty:
                pass

        for t in batch:
            result_queue.put(('running', t['task_id'], None))
            _task_log(t, f'开始处理 | batch={len(batch)}篇 | 文件: {t["file_name"]}')
        logger.info(f'处理 batch: {len(batch)} 篇')
        try:
            _process_batch(batch, result_queue)
        except Exception as e:
            logger.exception('batch 处理失败')
            for t in batch:
                result_queue.put(('failed', t['task_id'], str(e)))
                _task_log(t, f'batch 处理失败: {e}')
    logger.info('worker 退出')
