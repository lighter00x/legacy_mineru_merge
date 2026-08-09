"""
页内合并：magic_pdf 1.x 老格式 middle.json → 原版兼容 layout → 复用原版 VLM 合并。

核心思路：让老格式解析产生与原版 merge_optimized.extract_layout_json 一致的块结构
（image/table 预合并成单个 body 块，caption/footnote 收进 sub_blocks），
然后直接复用原版 vlm_correct_layout / _apply_merge_groups / _assign_confirmed_indices /
_sync_unmerged_images，保证合并效果与原版完全一致。
"""
import logging
import os

# 本地模块（legacy_mineru_merge 独立项目）
import merge_optimized as _MO
from merge_optimized import (
    vlm_correct_layout,
    _assign_confirmed_indices,
    _sync_unmerged_images,
)

from utils import compute_merged_bbox, convert_bboxes_to_pixel, extract_text_from_span_block  # noqa: E402
from vlm import _vlm_config, build_intra_prompt, call_vlm_intra  # noqa: E402

# 用优化后的页内合并 prompt + 结构化输出 替换原版
_MO._build_vlm_prompt = build_intra_prompt
_MO._call_vllm = call_vlm_intra

logger = logging.getLogger(__name__)


def _merge_text(block: dict) -> str:
    return extract_text_from_span_block(block)


def _build_figure_table_body(para_block, body_type, parent_type, page_idx, img_bucket_path, extract_body_fn):
    """从老格式 image/table 块的 blocks[] 中提取 body 块，caption/footnote 预合并到 sub_blocks。

    与原版 merge_optimized._build_figure_table_body 逻辑一致，增加空 bbox 容错。
    """
    caption_type = f'{parent_type}_caption'
    footnote_type = f'{parent_type}_footnote'

    caption_blocks = []
    footnote_blocks = []
    body_block_info = None

    for block in para_block.get('blocks', []) or []:
        block_type = str(block.get('type', ''))
        if block_type == body_type:
            body_info = {
                'type': body_type,
                'bbox': block.get('bbox', para_block.get('bbox', [])),
                'page_idx': page_idx,
                'parent_type': parent_type,
            }
            extract_body_fn(block, body_info)
            body_block_info = body_info
        elif block_type == caption_type:
            caption_blocks.append({
                'type': caption_type,
                'bbox': block.get('bbox', []),
                'text': _merge_text(block),
                'page_idx': page_idx,
                'parent_type': parent_type,
            })
        elif block_type == footnote_type:
            footnote_blocks.append({
                'type': footnote_type,
                'bbox': block.get('bbox', []),
                'text': _merge_text(block),
                'page_idx': page_idx,
                'parent_type': parent_type,
            })

    if body_block_info is None:
        body_block_info = {
            'type': body_type,
            'bbox': para_block.get('bbox', []),
            'page_idx': page_idx,
            'parent_type': parent_type,
        }

    body_block_info['caption_text'] = '\n'.join(b['text'] for b in caption_blocks)
    body_block_info['footnote_text'] = '\n'.join(b['text'] for b in footnote_blocks)

    # 扩展 body bbox 以覆盖 caption/footnote 区域（空 bbox 容错）
    body_bbox = body_block_info.get('bbox') or []
    all_bboxes = [b for b in [body_bbox] + [x.get('bbox', []) for x in caption_blocks + footnote_blocks]
                  if isinstance(b, (list, tuple)) and len(b) >= 4]
    body_block_info['bbox'] = compute_merged_bbox(all_bboxes) if all_bboxes else body_bbox

    body_block_info['sub_blocks'] = caption_blocks + footnote_blocks
    return body_block_info


def _extract_image_body(block, info):
    """从 image_body 的 lines→spans 提取 image_path。"""
    img_path = ''
    for line in block.get('lines', []) or []:
        for span in line.get('spans', []) or []:
            if str(span.get('type', '')) == 'image' and span.get('image_path'):
                img_path = span['image_path']
    info['img_path'] = img_path


def _extract_table_body(block, info):
    """从 table_body 的 lines→spans 提取 html / image_path。"""
    table_html = ''
    table_img = ''
    for line in block.get('lines', []) or []:
        for span in line.get('spans', []) or []:
            if str(span.get('type', '')) == 'table':
                if span.get('html'):
                    table_html = span['html']
                if span.get('image_path'):
                    table_img = span['image_path']
    if table_html:
        info['html'] = table_html
    if table_img:
        info['img_path'] = table_img


def extract_layout_from_old_format(pdf_info: list, img_bucket_path: str = 'images') -> list:
    """从 magic_pdf 1.x 老格式 middle.json 的 pdf_info 提取原版兼容 layout。

    输出块结构与 merge_optimized.extract_layout_json 一致：
      - image/table → 单个 body 块（bbox=并集，caption/footnote 收进 sub_blocks）
      - text/title/list/index → 文本块
    """
    result = []
    for page_info in pdf_info:
        page_idx = page_info.get('page_idx', 0)
        page_size = page_info.get('page_size', [0, 0])
        page_blocks = []

        for para_block in page_info.get('para_blocks', []) or []:
            btype = str(para_block.get('type', ''))
            bbox = para_block.get('bbox', [])

            if btype in ('text', 'list', 'index'):
                page_blocks.append({
                    'type': btype,
                    'bbox': bbox,
                    'text': _merge_text(para_block),
                    'page_idx': page_idx,
                })
            elif btype == 'title':
                page_blocks.append({
                    'type': btype,
                    'bbox': bbox,
                    'text': _merge_text(para_block),
                    'title_level': 1,
                    'page_idx': page_idx,
                })
            elif btype == 'image':
                body = _build_figure_table_body(
                    para_block, 'image_body', 'image', page_idx, img_bucket_path, _extract_image_body,
                )
                if body.get('img_path'):
                    body['img_path'] = f"{img_bucket_path}/{body['img_path']}"
                page_blocks.append(body)
            elif btype == 'table':
                body = _build_figure_table_body(
                    para_block, 'table_body', 'table', page_idx, img_bucket_path, _extract_table_body,
                )
                if body.get('img_path'):
                    body['img_path'] = f"{img_bucket_path}/{body['img_path']}"
                page_blocks.append(body)
            else:
                logger.debug(f'跳过未知块类型: {btype} (page {page_idx})')

        # 分配页内连续 detailed_index
        for idx, blk in enumerate(page_blocks):
            blk['detailed_index'] = idx
        result.append({
            'page_idx': page_idx,
            'page_size': page_size,
            'para_blocks': page_blocks,
        })
    return result


def annotate_merges_on_debug(layout: list, debug_dir: str):
    """在 debug_vlm_annotated 页面图上，用红色粗框标出 VLM 合并的区域并加标签。

    例如块 0、1、2 合并 → 在 page_{idx}_annotated.jpg 上用红色框画出三者的并集区域，
    并标注 "merge [0, 1, 2]"。便于核对 VLM 合并判断。
    """
    if not debug_dir or not os.path.isdir(debug_dir):
        return
    from PIL import Image, ImageDraw, ImageFont

    font = None
    for fp in ['/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf',
               '/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf']:
        try:
            font = ImageFont.truetype(fp, 26)
            break
        except Exception:
            continue
    if font is None:
        font = ImageFont.load_default()

    for page_data in layout:
        page_idx = page_data.get('page_idx', 0)
        page_size = page_data.get('page_size', [0, 0])
        debug_path = os.path.join(debug_dir, f'page_{page_idx}_annotated.jpg')
        if not os.path.exists(debug_path):
            continue
        img = Image.open(debug_path).convert('RGB')
        draw = ImageDraw.Draw(img)

        # 合并区域标注色：蓝色（区别于红色块框）
        MERGE_COLOR = (0, 0, 255)
        for blk in page_data.get('para_blocks', []):
            merged_from = blk.get('merged_from')
            if not merged_from or len(merged_from) < 2:
                continue
            bbox = blk.get('bbox', [])
            if len(bbox) < 4:
                continue
            pixel = convert_bboxes_to_pixel([{'bbox': bbox}], page_size, img.size)[0]['bbox']
            x0, y0, x1, y1 = [int(v) for v in pixel]
            # 洋红粗框（区别于其他块颜色）
            draw.rectangle([x0, y0, x1, y1], outline=MERGE_COLOR, width=5)
            # 左上角标签（白底洋红字）
            label = f"merge {merged_from}"
            draw.rectangle([x0, max(0, y0 - 28), x0 + draw.textlength(label, font=font) + 6, max(0, y0 - 2)],
                           fill=(255, 255, 255), outline=MERGE_COLOR)
            draw.text((x0 + 3, max(0, y0 - 26)), label, fill=MERGE_COLOR, font=font)

        img.save(debug_path, quality=95)


def intra_page_merge(layout: list, pdf_images, images_dir: str, confirmed_images_dir: str,
                     confirmed_img_prefix: str = 'confirmed_images',
                     base_url=None, model_name=None, api_key=None,
                     debug_dir=None, skip_vlm=False):
    """VLM 页内合并：复用原版 vlm_correct_layout。

    skip_vlm=True 时仅分配 confirmed_index + 同步未合并图。
    """
    import os
    os.makedirs(confirmed_images_dir, exist_ok=True)

    if skip_vlm:
        _sync_unmerged_images(layout, images_dir, confirmed_images_dir, confirmed_img_prefix,
                              pdf_images=pdf_images)
        _assign_confirmed_indices(layout)
        return layout

    # 解析 VLM 配置（None 时从环境/默认读取）
    base_url, model_name, api_key = _vlm_config(base_url, model_name, api_key)

    corrected = vlm_correct_layout(
        layout_json=layout,
        pdf_images=pdf_images,
        images_dir=images_dir,
        confirmed_images_dir=confirmed_images_dir,
        confirmed_img_prefix=confirmed_img_prefix,
        vllm_base_url=base_url,
        vllm_model=model_name,
        api_key=api_key,
        debug_dir=debug_dir,
    )

    # 在调试图上标出 VLM 合并区域
    annotate_merges_on_debug(corrected, debug_dir)
    return corrected
