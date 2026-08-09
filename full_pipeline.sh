#!/usr/bin/env bash
# 批量文档解析+合并流水线（全程 mineru 老版本环境，独立项目）
#
# 用法:
#   bash full_pipeline.sh <输入PDF或文件夹> <输出文件夹>
#
# 输出结构（每个 PDF 一个子文件夹，内部是 auto 模式目录）:
#   输出文件夹/
#     └── {pdf文件名}/
#         └── auto/
#             ├── {name}_middle.json / content_list / md / pdf ...
#             ├── {name}_layout.json / {name}_confirmed.md / {name}_confirmed.pdf
#             ├── images/  confirmed_images/  debug_vlm_annotated/  debug_cross_page/
set -e

INPUT="$1"
OUT_DIR="$2"
if [ -z "$INPUT" ] || [ -z "$OUT_DIR" ]; then
    echo "用法: bash full_pipeline.sh <输入PDF或文件夹> <输出文件夹>"
    exit 1
fi

# 项目/配置路径
PROJ=/mnt/data/home/xq/rag/legacy_mineru_merge
MINERU_PY=/home/xq/.conda/envs/mineru/bin/python
MAGIC_PDF=/home/xq/.conda/envs/mineru/bin/magic-pdf

OUT_DIR=$(realpath "$OUT_DIR")
mkdir -p "$OUT_DIR"

# VLM 配置（独立项目 .env）
set -a; source "$PROJ/.env"; set +a
export PYTHONPATH="$PROJ"

process_pdf() {
    local pdf="$1"
    local name
    name=$(basename "$pdf" | sed 's/\.[^.]*$//')
    local doc_out="$OUT_DIR/$name/auto"
    mkdir -p "$doc_out"

    echo "════════════════════════════════════════════"
    echo "  处理: $pdf"
    echo "  输出: $doc_out"
    echo "════════════════════════════════════════════"

    # 1. magic_pdf 解析（BioMiner 模型）
    local TMP
    TMP=$(mktemp -d /tmp/full_parse_XXXX)
    echo "[1/3] magic_pdf 解析..."
    TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD=1 HF_HUB_OFFLINE=1 CUDA_VISIBLE_DEVICES=4 \
        "$MAGIC_PDF" -p "$pdf" -o "$TMP" -m auto

    local MJ ORIG_PDF AUTO_DIR
    MJ=$(find "$TMP" -name "*_middle.json" | head -1)
    ORIG_PDF=$(find "$TMP" -name "*_origin.pdf" | head -1)
    AUTO_DIR=$(dirname "$MJ")
    if [ -z "$MJ" ]; then
        echo "错误: 未找到 middle.json"; exit 1
    fi

    # 2. 归拢解析产物到 {name}/auto/
    echo "[2/3] 归拢解析产物..."
    cp "$pdf" "$doc_out/${name}.pdf" 2>/dev/null || true
    if [ -n "$ORIG_PDF" ]; then cp "$ORIG_PDF" "$doc_out/${name}_origin.pdf"; fi
    cp "$MJ" "$doc_out/${name}_middle.json"
    for f in "$AUTO_DIR"/*.json "$AUTO_DIR"/*.md "$AUTO_DIR"/*.pdf; do
        [ -f "$f" ] && cp "$f" "$doc_out/"
    done
    if [ -d "$AUTO_DIR/images" ]; then
        cp -r "$AUTO_DIR/images" "$doc_out/images"
    fi

    # 3. VLM 页内/跨页合并（mineru 环境，结构化输出）
    echo "[3/3] VLM 页内/跨页合并..."
    "$MINERU_PY" "$PROJ/pipeline.py" "$MJ" --pdf "${ORIG_PDF:-$pdf}" -o "$doc_out"

    rm -rf "$TMP"
    echo "  完成: $doc_out"
}

if [ -d "$INPUT" ]; then
    # 批量：处理文件夹下所有 PDF
    shopt -s nullglob
    pdfs=("$INPUT"/*.pdf)
    echo "发现 ${#pdfs[@]} 个 PDF"
    for pdf in "${pdfs[@]}"; do
        process_pdf "$pdf"
    done
else
    process_pdf "$INPUT"
fi

echo "════════════════════════════════════════════"
echo "全部完成! 输出目录: $OUT_DIR"
echo "════════════════════════════════════════════"
