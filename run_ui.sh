#!/bin/bash
# 启动小满的 Web UI：它的“大脑”是经验之网，不再需要大模型服务。
set -e

APP_DIR="$(cd "$(dirname "$0")" && pwd)"
ROOT="$(cd "$APP_DIR" && pwd)"
PY="$ROOT/work/.venv/bin/python"
if [ -f "$ROOT/work/models/qwen2.5-7b-instruct-q4_k_m.gguf" ]; then
  LLM_MODEL="$ROOT/work/models/qwen2.5-7b-instruct-q4_k_m.gguf"
else
  LLM_MODEL="$ROOT/work/models/Qwen3-4B-Instruct-2507-Q4_K_M.gguf"
fi
UI_PORT="${VCM_UI_PORT:-8765}"

if [ ! -x "$PY" ]; then
  echo "找不到 Python 环境：$PY"
  exit 1
fi

cd "$APP_DIR"
echo "浏览器若未自动打开，请访问：http://127.0.0.1:$UI_PORT"
open "http://127.0.0.1:$UI_PORT" 2>/dev/null || true

if curl -sf "http://127.0.0.1:$UI_PORT/" >/dev/null 2>&1; then
  echo "检测到 UI 已在运行，直接使用即可。"
  exit 0
fi

exec "$PY" src/ui_server.py
