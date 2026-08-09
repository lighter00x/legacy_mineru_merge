#!/usr/bin/env bash
# 启动老版本 MinerU 文档处理服务（mineru 环境）
# 用法: bash start.sh   (默认 0.0.0.0:8001)
cd "$(dirname "$0")"
set -a; source .env; set +a
export PYTHONPATH="$(pwd):${PYTHONPATH}"
exec /home/xq/.conda/envs/mineru/bin/python -m uvicorn app:app \
    --host "${HOST:-0.0.0.0}" --port "${PORT:-8001}" --workers 1 --timeout-keep-alive 30
