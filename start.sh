#!/usr/bin/env bash
# 启动老版本 MinerU 文档处理服务（mineru 环境）
#
# 用法:
#   bash start.sh                 # 前台运行
#   bash start.sh --background    # 后台运行（nohup，日志到 logs/service_stdout.log）
#
# 可配置环境变量:
#   MINERU_PY    python 解释器（默认 mineru 环境）
#   HOST / PORT  监听地址 / 端口（默认 0.0.0.0:8001）
#   GPU          解析用 GPU（默认 4）
set -e
cd "$(dirname "$0")"

# ── 配置 ──
MINERU_PY=${MINERU_PY:-/home/xq/.conda/envs/mineru/bin/python}
HOST=${HOST:-0.0.0.0}
PORT=${PORT:-8001}
GPU=${GPU:-4}
LOG_DIR="$(pwd)/logs"

# ── 前置检查 ──
if [ ! -x "$MINERU_PY" ]; then
    echo "错误: mineru 环境 python 不存在: $MINERU_PY（可用 MINERU_PY 环境变量指定）" >&2
    exit 1
fi
if [ ! -f .env ]; then
    echo "错误: 缺少 .env（VLM 配置）" >&2
    exit 1
fi
if [ ! -f "$HOME/magic-pdf.json" ]; then
    echo "警告: 缺少 $HOME/magic-pdf.json（模型路径配置，见 README 模型下载章节）" >&2
fi

# ── 环境 ──
set -a; source .env; set +a
export PYTHONPATH="$(pwd):${PYTHONPATH}"
export CUDA_VISIBLE_DEVICES="$GPU"
export TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD=1
export HF_HUB_OFFLINE=1
mkdir -p "$LOG_DIR"

# ── 启动 ──
if [ "${1:-}" = "--background" ]; then
    nohup "$MINERU_PY" -m uvicorn app:app \
        --host "$HOST" --port "$PORT" --workers 1 --timeout-keep-alive 30 \
        > "$LOG_DIR/service_stdout.log" 2>&1 &
    echo "服务已后台启动: http://$HOST:$PORT (PID $!)"
    echo "日志: $LOG_DIR/service_stdout.log"
    echo "停止: kill $!"
else
    echo "启动服务: http://$HOST:$PORT (Ctrl+C 停止)"
    exec "$MINERU_PY" -m uvicorn app:app \
        --host "$HOST" --port "$PORT" --workers 1 --timeout-keep-alive 30
fi
