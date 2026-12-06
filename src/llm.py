"""本地大模型客户端：与 llama-server 的 OpenAI 兼容接口通信。"""
import json
import urllib.request

import config


def _url(path: str) -> str:
    return f"http://{config.LLM_HOST}:{config.LLM_PORT}{path}"


def server_ready() -> bool:
    try:
        with urllib.request.urlopen(_url("/health"), timeout=3) as r:
            return r.status == 200
    except Exception:
        return False


def chat(messages: list[dict], temperature: float = 0.7, max_tokens: int = 1024) -> str:
    payload = {
        "model": config.LLM_ALIAS,
        "messages": messages,
        "temperature": temperature,
        "top_p": 0.8,
        "max_tokens": max_tokens,
        "stream": False,
        # Qwen3 默认带思考模式，这里关掉，让对话直接、快速
        "chat_template_kwargs": {"enable_thinking": False},
    }
    req = urllib.request.Request(
        _url("/v1/chat/completions"),
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(req, timeout=600) as r:
        data = json.loads(r.read().decode("utf-8"))
    return data["choices"][0]["message"]["content"]


def chat_stream(messages: list[dict], temperature: float = 0.7, max_tokens: int = 1024):
    """流式生成：逐段产出增量文本。"""
    payload = {
        "model": config.LLM_ALIAS,
        "messages": messages,
        "temperature": temperature,
        "top_p": 0.8,
        "max_tokens": max_tokens,
        "stream": True,
        "chat_template_kwargs": {"enable_thinking": False},
    }
    req = urllib.request.Request(
        _url("/v1/chat/completions"),
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json", "Accept": "text/event-stream"},
    )
    with urllib.request.urlopen(req, timeout=600) as r:
        for raw in r:
            line = raw.decode("utf-8").strip()
            if not line.startswith("data:"):
                continue
            data = line[5:].strip()
            if data == "[DONE]":
                break
            try:
                obj = json.loads(data)
                delta = obj["choices"][0].get("delta", {}).get("content", "")
                if delta:
                    yield delta
            except Exception:
                continue
