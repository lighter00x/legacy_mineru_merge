"""
跨页合并：复用原版 merge_cross_page 逻辑，仅对 VLM 输入图片做缩小（适配 Qwen3.6-27B 上下文上限）。

原版是整序列多图一次调用；Qwen3.6-27B context 32768，11 张原始 dpi 图 token 超限。
缩小 VLM 输入图（保留 pdf_images 高分辨率用于裁剪），保持整序列语义不变。
"""
import copy
import logging
import os

# 本地模块（legacy_mineru_merge 独立项目）
from merge_cross_page import (
    find_figure_page_groups,
    annotate_page_images,
    execute_cross_page_merge,
    normalize_existing_cross_page_merges,
    _has_cross_page_role,
    _to_type_str,
)

from vlm import _vlm_config, call_vlm_cross

logger = logging.getLogger(__name__)

# 跨页 VLM 输入图最大宽度（缩小以减少图像 token，适配模型上下文）
CROSS_VLM_MAX_WIDTH = 500


def _shrink_images(images, max_width: int = CROSS_VLM_MAX_WIDTH):
    """等比缩小图片，减少 VLM 输入 token。"""
    out = []
    for img in images:
        if img.width > max_width:
            ratio = max_width / img.width
            out.append(img.resize((max_width, max(1, int(img.height * ratio)))))
        else:
            out.append(img)
    return out


def cross_page_merge(layout: list, pdf_images, confirmed_images_dir: str,
                     confirmed_img_prefix: str = 'confirmed_images',
                     base_url=None, model_name=None, api_key=None,
                     debug_dir=None):
    """VLM 跨页合并：原版逻辑 + VLM 输入图缩小。"""
    base_url, model_name, api_key = _vlm_config(base_url, model_name, api_key)
    layout_json = copy.deepcopy(layout)

    normalize_existing_cross_page_merges(
        layout_json,
        confirmed_images_dir=confirmed_images_dir,
        confirmed_img_prefix=confirmed_img_prefix,
    )

    sequences = find_figure_page_groups(layout_json)
    if not sequences:
        logger.info('未发现含图表页面序列，跳过跨页合并')
        normalize_existing_cross_page_merges(
            layout_json,
            confirmed_images_dir=confirmed_images_dir,
            confirmed_img_prefix=confirmed_img_prefix,
        )
        return layout_json

    logger.info(f'发现 {len(sequences)} 个连续图表页面序列')
    page_idx_to_layout = {p['page_idx']: p for p in layout_json}

    for page_sequence in sequences:
        logger.info(f'分析页面序列 {page_sequence} 的跨页元素...')

        # 收集每页块信息（使用 confirmed_index）
        block_infos_by_page = {}
        for page_idx in page_sequence:
            page = page_idx_to_layout.get(page_idx)
            if not page:
                continue
            blocks = page.get('para_blocks', [])
            infos = []
            for blk in blocks:
                cidx = blk.get('confirmed_index')
                if cidx is None:
                    continue
                if 'belong_to' in blk:
                    continue
                if _has_cross_page_role(blk):
                    continue
                info = {
                    'index': cidx,
                    'type': _to_type_str(blk.get('type', '')),
                    'is_merged': 'merged_from' in blk,
                }
                text = blk.get('caption_text', '') or blk.get('text', '')
                if text:
                    info['text'] = text
                infos.append(info)
            block_infos_by_page[page_idx] = infos

        # 页面图像
        page_images = []
        page_layouts = []
        for page_idx in page_sequence:
            if page_idx < len(pdf_images):
                page_images.append(pdf_images[page_idx])
                page_layouts.append(page_idx_to_layout.get(page_idx, {}))
        if not page_images:
            logger.warning(f'页面序列 {page_sequence} 无对应图像，跳过')
            continue

        # 生成标注图 (confirmed 模式)
        page_labels = [f"Page {idx}" for idx in page_sequence]
        annotated_images = annotate_page_images(
            page_images, page_layouts, page_labels,
            mode='confirmed',
            skip_cross_merged=True,
        )

        # 保存调试图像
        if debug_dir:
            os.makedirs(debug_dir, exist_ok=True)
            seq_str = '_'.join(str(p) for p in page_sequence)
            for ann_img, p_idx in zip(annotated_images, page_sequence):
                ann_img.save(os.path.join(debug_dir, f'cross_page_seq_{seq_str}_p{p_idx}.jpg'))

        # 调用 VLM（结构化输出）：缩小输入图以适配模型上下文
        vlm_input = _shrink_images(annotated_images, CROSS_VLM_MAX_WIDTH)
        vlm_result = call_vlm_cross(
            vlm_input,
            block_infos_by_page,
            page_sequence,
            base_url=base_url,
            model_name=model_name,
            api_key=api_key,
        )

        if vlm_result is None:
            logger.warning(f'页面序列 {page_sequence}: VLM 返回为空，跳过')
            continue

        has_cross_page = vlm_result.get('has_cross_page_merge', False)
        merge_groups = vlm_result.get('merge_groups', [])
        if not has_cross_page or not merge_groups:
            logger.info(f'页面序列 {page_sequence}: 无需跨页合并')
            continue

        # 规范化 VLM 返回类型（page/index 可能为 "Page 3" / "3" / 3.0 / 3 等）
        def _to_int(v):
            if isinstance(v, str):
                import re
                m = re.search(r'\d+', v)
                return int(m.group()) if m else None
            try:
                return int(float(v))
            except (TypeError, ValueError):
                return None

        for g in merge_groups:
            valid_blocks = []
            for b in g.get('blocks', []):
                p = _to_int(b.get('page'))
                idx = _to_int(b.get('index'))
                if p is None or idx is None:
                    logger.warning(f'跨页合并块 page/index 无法解析，跳过: {b}')
                    continue
                b['page'] = p
                b['index'] = idx
                valid_blocks.append(b)
            g['blocks'] = valid_blocks
        # 过滤空组
        merge_groups = [g for g in merge_groups if len(g.get('blocks', [])) >= 2]

        logger.info(f'页面序列 {page_sequence}: 发现 {len(merge_groups)} 组跨页合并')
        layout_json = execute_cross_page_merge(
            layout_json, merge_groups,
            page_sequence,
            pdf_images, confirmed_images_dir, confirmed_img_prefix,
        )

    normalize_existing_cross_page_merges(
        layout_json,
        confirmed_images_dir=confirmed_images_dir,
        confirmed_img_prefix=confirmed_img_prefix,
    )
    logger.info('跨页元素合并完成')
    return layout_json
