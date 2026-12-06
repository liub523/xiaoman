#!/bin/bash
# 启动本地语音伙伴：拉起 llama-server，再进入语音对话。
set -e

APP_DIR="$(cd "$(dirname "$0")" && pwd)"
ROOT="$(cd "$APP_DIR" && pwd)"
PY="$ROOT/work/.venv/bin/python"
if [ -f "$ROOT/work/models/qwen2.5-7b-instruct-q4_k_m.gguf" ]; then
  LLM_MODEL="$ROOT/work/models/qwen2.5-7b-instruct-q4_k_m.gguf"
else
  LLM_MODEL="$ROOT/work/models/Qwen3-4B-Instruct-2507-Q4_K_M.gguf"
fi
PORT="${VCM_LLM_PORT:-8001}"

if [ ! -f "$LLM_MODEL" ]; then
  echo "找不到模型：$LLM_MODEL"
  echo "请确认模型已下载到 work/models/。"
  exit 1
fi

if [ ! -x "$PY" ]; then
  echo "找不到 Python 环境：$PY"
  echo "请先运行：python3 -m venv work/.venv && work/.venv/bin/pip install numpy sounddevice"
  exit 1
fi

# 若端口上已有服务则不重复启动
if curl -sf "http://127.0.0.1:$PORT/health" >/dev/null 2>&1; then
  echo "检测到 llama-server 已在运行（端口 $PORT）。"
else
  echo "启动本地大模型服务……"
  llama-server -m "$LLM_MODEL" -c 8192 -ngl 99 --host 127.0.0.1 --port "$PORT" --alias voice-companion &
  LLAMA_PID=$!
  trap 'kill $LLAMA_PID 2>/dev/null' EXIT
  for i in $(seq 1 60); do
    curl -sf "http://127.0.0.1:$PORT/health" >/dev/null 2>&1 && break
    sleep 1
  done
fi

cd "$APP_DIR"
exec "$PY" src/app.py
