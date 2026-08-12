"""
老版本 MinerU（magic_pdf 1.x）解析产物的页内 + 跨页 VLM 合并流水线。

用法:
  python pipeline.py <middle.json> --pdf <原始.pdf> -o <输出目录>
  python pipeline.py <middle.json> --pdf <原始.pdf> -o <输出目录> --no-vlm
  python pipeline.py <middle.json> --pdf <原始.pdf> -o <输出目录> --no-cross

VLM 配置: 环境变量 VLM_BASE_URL / VLM_MODEL / VLM_API_KEY（或 .env）
"""
import argparse
import json
import logging
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))

from utils import load_pdf_page_images
from intra_merge import extract_layout_from_old_format, intra_page_merge
from cross_merge import cross_page_merge
from export import export_markdown, export_pdf


def setup_logging(level: str = 'INFO'):
    logging.basicConfig(
        level=getattr(logging, level.upper(), logging.INFO),
        format='%(asctime)s | %(levelname)s | %(name)s | %(message)s',
    )


def run_pipeline(middle_json_path: str, pdf_path: str, output_dir: str,
                 enable_vlm: bool = True, enable_cross: bool = True,
                 vlm_base_url: str = None, vlm_model: str = None, vlm_api_key: str = None,
                 export_mode: str = 'merged', dpi: int = 200, log_level: str = 'INFO'):
    """完整流水线：老格式 middle.json → 页内合并 → 跨页合并 → 导出。

    返回结果 dict。
    """
    setup_logging(log_level)
    logger = logging.getLogger(__name__)

    middle_path = Path(middle_json_path)
    pdf_path_obj = Path(pdf_path)
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    stem = middle_path.stem
    # middle.json 名为 {文档名}_middle.json → 产物名用纯文档名（去掉 _middle 后缀）
    if stem.endswith('_middle'):
        stem = stem[:-len('_middle')]

    if not middle_path.exists():
        raise FileNotFoundError(f'middle.json 不存在: {middle_path}')
    if not pdf_path_obj.exists():
        raise FileNotFoundError(f'PDF 不存在: {pdf_path}')

    # 1. 读取 middle.json
    with open(middle_path, 'r', encoding='utf-8') as f:
        data = json.load(f)
    pdf_info = data.get('pdf_info', data)
    if not isinstance(pdf_info, list):
        pdf_info = [pdf_info]
    logger.info(f'pdf_info 页数: {len(pdf_info)}')

    # 2. 加载 PDF 页面图像
    print('加载 PDF 页面图像...')
    pdf_images = load_pdf_page_images(str(pdf_path_obj), dpi=dpi)
    logger.info(f'PDF 页面图像: {len(pdf_images)} 页')

    # 3. 提取布局
    print('提取布局...')
    layout = extract_layout_from_old_format(pdf_info, img_bucket_path='images')
    logger.info(f'布局提取完成: {len(layout)} 页')

    # 4. 页内合并
    confirmed_dir = out_dir / 'merged_images'
    debug_vlm = out_dir / 'debug_vlm_annotated'
    if enable_vlm:
        print('页内合并（VLM）...')
        layout = intra_page_merge(
            layout, pdf_images,
            images_dir=str(middle_path.parent / 'images'),
            confirmed_images_dir=str(confirmed_dir),
            confirmed_img_prefix='merged_images',
            base_url=vlm_base_url, model_name=vlm_model, api_key=vlm_api_key,
            debug_dir=str(debug_vlm),
        )
        print('页内合并完成')
    else:
        print('页内合并跳过（--no-vlm），分配 confirmed_index')
        layout = intra_page_merge(
            layout, pdf_images,
            images_dir=str(middle_path.parent / 'images'),
            confirmed_images_dir=str(confirmed_dir),
            confirmed_img_prefix='merged_images',
            skip_vlm=True,
        )

    # 5. 跨页合并
    debug_cross = out_dir / 'debug_cross_page'
    if enable_cross and enable_vlm:
        print('跨页合并（VLM）...')
        layout = cross_page_merge(
            layout, pdf_images,
            confirmed_images_dir=str(confirmed_dir),
            confirmed_img_prefix='merged_images',
            base_url=vlm_base_url, model_name=vlm_model, api_key=vlm_api_key,
            debug_dir=str(debug_cross),
        )
        print('跨页合并完成')
    else:
        print('跨页合并跳过')

    # 6. 保存 layout JSON
    layout_json_path = out_dir / f'{stem}_layout.json'
    with open(layout_json_path, 'w', encoding='utf-8') as f:
        json.dump(layout, f, ensure_ascii=False, indent=2)
    print(f'Layout JSON → {layout_json_path}')

    # 7. 导出（复用原版 export_layout_pdf/markdown）
    pdf_bytes = pdf_path_obj.read_bytes()  # 原始 PDF 字节，用于叠加画框
    md_name = f'{stem}_{export_mode}.md'
    md_path = export_markdown(layout, str(out_dir / md_name), mode=export_mode)
    print(f'Markdown → {md_path}')

    pdf_name = f'{stem}_{export_mode}.pdf'
    pdf_path_out = export_pdf(layout, pdf_bytes, str(out_dir / pdf_name), mode=export_mode)
    print(f'PDF → {pdf_path_out}')

    print('\n流水线完成!')
    return {
        'layout': layout,
        'output_dir': str(out_dir),
        'layout_json': str(layout_json_path),
        'md_path': str(md_path),
        'pdf_path': str(pdf_path_out),
    }


def main():
    parser = argparse.ArgumentParser(description='老版本 MinerU 产物页内/跨页 VLM 合并')
    parser.add_argument('middle_json', help='magic_pdf 1.x 的 middle.json 路径')
    parser.add_argument('--pdf', required=True, help='原始 PDF 路径（用于渲染页面图像）')
    parser.add_argument('-o', '--output', default='./output', help='输出目录')
    parser.add_argument('--no-vlm', action='store_true', help='跳过 VLM 页内合并')
    parser.add_argument('--no-cross', action='store_true', help='跳过跨页合并')
    parser.add_argument('--vlm-url', default=None, help='VLM API 地址')
    parser.add_argument('--vlm-model', default=None, help='VLM 模型名')
    parser.add_argument('--vlm-api-key', default=None, help='VLM API Key')
    parser.add_argument('--export-mode', default='merged', choices=['merged', 'detailed'])
    parser.add_argument('--dpi', type=int, default=200, help='PDF 渲染 dpi')
    parser.add_argument('--log-level', default='INFO')
    args = parser.parse_args()

    run_pipeline(
        middle_json_path=args.middle_json,
        pdf_path=args.pdf,
        output_dir=args.output,
        enable_vlm=not args.no_vlm,
        enable_cross=not args.no_cross,
        vlm_base_url=args.vlm_url,
        vlm_model=args.vlm_model,
        vlm_api_key=args.vlm_api_key,
        export_mode=args.export_mode,
        dpi=args.dpi,
        log_level=args.log_level,
    )


if __name__ == '__main__':
    main()
