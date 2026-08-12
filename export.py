"""
导出：复用原版 merge_optimized.export_layout_pdf / export_layout_markdown。

与原版渲染/导出效果完全一致（pypdf+reportlab 画框、BlockType 类型判断）。
"""
import logging
from pathlib import Path

# 本地模块（legacy_mineru_merge 独立项目）
from merge_optimized import export_layout_pdf, export_layout_markdown

logger = logging.getLogger(__name__)


def _normalize_mode(mode: str) -> str:
    """'merged' 对齐到原版导出的 'confirmed' 行为（画合并后的块）；'detailed' 保持。"""
    return 'confirmed' if mode == 'merged' else mode


def export_markdown(layout: list, output_path: str, mode: str = 'merged'):
    """导出 Markdown（复用原版）。"""
    p = Path(output_path)
    p.parent.mkdir(parents=True, exist_ok=True)
    return export_layout_markdown(layout, str(p.parent), p.name, mode=_normalize_mode(mode))


def export_pdf(layout: list, pdf_bytes: bytes, output_path: str, mode: str = 'merged'):
    """导出画框 PDF（复用原版，pypdf + reportlab 叠加到原 PDF）。"""
    p = Path(output_path)
    p.parent.mkdir(parents=True, exist_ok=True)
    return export_layout_pdf(layout, pdf_bytes, str(p.parent), p.name, mode=_normalize_mode(mode))
