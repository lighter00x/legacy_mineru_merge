"""
纯工具函数：图像 / bbox / PDF 页面加载 / 标注图绘制 / 文本提取。

针对 magic_pdf 1.x 老格式 middle.json 的合并工具库。
所有函数均为纯函数，不依赖 MinerU 包或 middle.json 具体格式（除特殊标注外）。
"""
import base64
import copy
import hashlib
import io
import json
import logging
import os
import re
import subprocess
from pathlib import Path
from typing import List, Optional

from PIL import Image, ImageDraw, ImageFont

logger = logging.getLogger(__name__)


# ────────────────────────────────────────────────────────────────
# 图像工具
# ────────────────────────────────────────────────────────────────

def image_to_base64(img, fmt='JPEG'):
    """PIL Image → base64 字符串。"""
    buf = io.BytesIO()
    img.save(buf, format=fmt)
    return base64.b64encode(buf.getvalue()).decode('utf-8')


def crop_from_pdf_page(page_image, bbox_pixel, save_path):
    """从页面图像中按像素 bbox 裁剪并保存。"""
    x0, y0, x1, y1 = [int(v) for v in bbox_pixel]
    w, h = page_image.size
    x0, y0 = max(0, x0), max(0, y0)
    x1, y1 = min(w, x1), min(h, y1)
    if x1 <= x0 or y1 <= y0:
        return
    cropped = page_image.crop((x0, y0, x1, y1))
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    cropped.save(save_path, quality=95)


def concat_images_vertical(images, output_path):
    """垂直拼接多张图片保存到 output_path，返回保存路径。"""
    if not images:
        return None
    height = sum(img.height for img in images)
    width = max(img.width for img in images)
    canvas = Image.new('RGB', (width, height), (255, 255, 255))
    y = 0
    for img in images:
        canvas.paste(img, (0, y))
        y += img.height
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    canvas.save(output_path, quality=95)
    return output_path


# ────────────────────────────────────────────────────────────────
# bbox 工具
# ────────────────────────────────────────────────────────────────

def compute_merged_bbox(bbox_list: list) -> list:
    """计算多个 bbox 的并集 [x0_min, y0_min, x1_max, y1_max]。空 bbox 会被忽略。"""
    valid = [b for b in (bbox_list or []) if isinstance(b, (list, tuple)) and len(b) >= 4]
    if not valid:
        return [0, 0, 0, 0]
    return [
        min(b[0] for b in valid),
        min(b[1] for b in valid),
        max(b[2] for b in valid),
        max(b[3] for b in valid),
    ]


def hash_crop_name(page_idx: int, bbox: list, ext: str = '.jpg') -> str:
    """根据 sha256 生成裁剪图文件名。"""
    raw = f"{page_idx}_{bbox[0]}_{bbox[1]}_{bbox[2]}_{bbox[3]}"
    h = hashlib.sha256(raw.encode('utf-8')).hexdigest()
    return f"{h}{ext}"


def convert_bboxes_to_pixel(blocks, page_size, image_size):
    """将块 bbox 从 PDF 坐标缩放到像素坐标（深拷贝，不改原块）。"""
    pdf_w, pdf_h = page_size[0], page_size[1]
    img_w, img_h = image_size
    if pdf_w <= 0 or pdf_h <= 0:
        return copy.deepcopy(blocks)
    scale_x, scale_y = img_w / pdf_w, img_h / pdf_h
    new_blocks = copy.deepcopy(blocks)
    for blk in new_blocks:
        bbox = blk.get('bbox', [])
        if bbox and len(bbox) >= 4:
            blk['bbox'] = [bbox[0]*scale_x, bbox[1]*scale_y,
                           bbox[2]*scale_x, bbox[3]*scale_y]
    return new_blocks


# ────────────────────────────────────────────────────────────────
# VLM 输出解析
# ────────────────────────────────────────────────────────────────

def parse_merge_groups(text):
    """从 VLM 输出解析二维 JSON 数组 [[1,2],[3]]。"""
    text = (text or '').strip()
    if not text:
        logger.warning('VLM 返回空内容')
        return None
    text = re.sub(r'```(?:json)?\s*', '', text).strip('`').strip()
    match = re.search(r'\[\s*\[.*?\]\s*\]', text, re.DOTALL)
    if match:
        try:
            groups = json.loads(match.group())
            if isinstance(groups, list) and all(
                isinstance(g, list) and all(isinstance(i, int) for i in g) for g in groups
            ):
                return groups
        except json.JSONDecodeError:
            pass
    try:
        groups = json.loads(text)
        if isinstance(groups, list):
            normalized = []
            for g in groups:
                if isinstance(g, int):
                    normalized.append([g])
                elif isinstance(g, list):
                    normalized.append(g)
                else:
                    continue
            if normalized:
                return normalized
    except json.JSONDecodeError:
        pass
    logger.warning(f'无法解析 VLM 输出: {text}')
    return None


# ────────────────────────────────────────────────────────────────
# PDF 页面加载
# ────────────────────────────────────────────────────────────────

def _page_num_from_image_path(path) -> int:
    """从 'page_12.jpg' 提取页码。"""
    name = Path(path).name
    match = re.search(r'page[_-]?(\d+)', name)
    if not match:
        return 10 ** 9
    return int(match.group(1))


def load_pdf_page_images(pdf_path: str, dpi: int = 300) -> List[Image.Image]:
    """加载 PDF 页面图像。优先 pages/ 缓存，否则 pdf2image 渲染，回退 pdftoppm。"""
    pdf_path = str(pdf_path)
    pdf_dir = os.path.dirname(os.path.abspath(pdf_path))

    # 尝试 auto 同级 / 同级目录下的 pages/
    for pages_dir in [os.path.join(pdf_dir, 'pages'), os.path.join(pdf_dir, 'auto', 'pages')]:
        if not os.path.isdir(pages_dir):
            continue
        page_files = sorted(
            list(Path(pages_dir).glob('page_*.jpg')) + list(Path(pages_dir).glob('page_*.png')),
            key=_page_num_from_image_path,
        )
        if page_files:
            logger.info(f'使用已有页面图像: {pages_dir}, pages={len(page_files)}')
            return [Image.open(p).convert('RGB') for p in page_files]

    try:
        import pdf2image
        images = pdf2image.convert_from_path(pdf_path, dpi=dpi)
        logger.info(f'使用 pdf2image 渲染 PDF: pages={len(images)}')
        return [img.convert('RGB') for img in images]
    except Exception as exc:
        logger.warning(f'pdf2image 不可用，尝试 pdftoppm: {exc}')

    render_dir = os.path.join(pdf_dir, 'pages')
    try:
        os.makedirs(render_dir, exist_ok=True)
    except OSError:
        digest = hashlib.sha256(os.path.abspath(pdf_path).encode('utf-8')).hexdigest()[:12]
        render_dir = f'/tmp/legacy_merge_pages_{digest}'
        os.makedirs(render_dir, exist_ok=True)
    prefix = os.path.join(render_dir, 'page')
    try:
        subprocess.run(['pdftoppm', '-jpeg', '-r', str(dpi), pdf_path, prefix],
                       check=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    except Exception as exc:
        raise RuntimeError(f'无法渲染 PDF 页面图像: {exc}') from exc

    page_files = sorted(Path(render_dir).glob('page-*.jpg'), key=_page_num_from_image_path)
    logger.info(f'使用 pdftoppm 渲染 PDF: pages={len(page_files)}')
    return [Image.open(p).convert('RGB') for p in page_files]


# ────────────────────────────────────────────────────────────────
# 标注图绘制
# ────────────────────────────────────────────────────────────────

# 块类型 → 颜色（字符串 key，适配老格式）
VLM_TYPE_COLORS = {
    'image_body':     (153, 255,  51),
    'image_caption':  (102, 178, 255),
    'image_footnote': (255, 178, 102),
    'table_body':     (204, 204,   0),
    'table_caption':  (255, 255, 102),
    'table_footnote': (229, 255, 204),
}
VLM_DEFAULT_COLOR = (255, 0, 0)


def draw_bboxes_on_page(page_image, blocks, target_indices, colors=None,
                        line_width=3, font_size=28, font_path=None):
    """在页面图像上画框并标注块的 index 编号。

    blocks 必须含 'index'（标注编号）和 'bbox'（像素坐标）。
    colors: type→color 映射，默认用 VLM_TYPE_COLORS。
    """
    img = page_image.copy().convert('RGBA')
    overlay = Image.new('RGBA', img.size, (0, 0, 0, 0))
    overlay_draw = ImageDraw.Draw(overlay)

    font = None
    if font_path:
        try:
            font = ImageFont.truetype(font_path, font_size)
        except Exception:
            pass
    if font is None:
        for fp in ['/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf',
                   '/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf']:
            try:
                font = ImageFont.truetype(fp, font_size)
                break
            except Exception:
                continue
    if font is None:
        font = ImageFont.load_default()

    idx_to_blk = {blk['index']: blk for blk in blocks}
    color_map = colors or VLM_TYPE_COLORS

    draw = ImageDraw.Draw(img)
    for idx in target_indices:
        blk = idx_to_blk.get(idx)
        if blk is None:
            continue
        bbox = blk.get('bbox', [])
        if not bbox or len(bbox) < 4:
            continue
        color = color_map.get(str(blk.get('type', '')), VLM_DEFAULT_COLOR)
        x0, y0, x1, y1 = [int(v) for v in bbox]
        overlay_draw.rectangle([x0, y0, x1, y1], fill=(*color, 50))
        for i in range(line_width):
            draw.rectangle([x0-i, y0-i, x1+i, y1+i], outline=color)
        label = str(blk['index'])
        draw.text((x1 + 4, y0 - 2), label, fill=(255, 0, 0), font=font)

    return Image.alpha_composite(img, overlay).convert('RGB')


# ────────────────────────────────────────────────────────────────
# 老格式结构辅助
# ────────────────────────────────────────────────────────────────

FIGURE_TABLE_TYPES = {'image_body', 'table_body'}


def extract_text_from_span_block(block: dict) -> str:
    """从块（text/table_caption 等）的 lines→spans 提取文本。"""
    texts = []
    for line in block.get('lines', []) or []:
        for span in line.get('spans', []) or []:
            content = span.get('content') or ''
            if content:
                texts.append(content)
    return ''.join(texts).strip()


def get_image_path(block: dict) -> Optional[str]:
    """从 image 块的 blocks[0].lines[0].spans[0].image_path 提取图片路径。"""
    for sub in block.get('blocks', []) or []:
        for line in sub.get('lines', []) or []:
            for span in line.get('spans', []) or []:
                ip = span.get('image_path')
                if ip:
                    return ip
    return None


def page_has_figure_or_table(blocks: list) -> bool:
    """检查块列表是否含 image_body/table_body。"""
    return any(str(b.get('type', '')) in FIGURE_TABLE_TYPES for b in blocks or [])
