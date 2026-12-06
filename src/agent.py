"""共用的对话大脑：供终端版和 UI 版调用。"""
import json
import re
import time

import brain
import config
import genome
import llm
import tools

TOOL_RE = re.compile(r"<tool\s+name=\"([^\"]+)\">(.*?)</tool>", re.DOTALL)


def build_system_prompt(user_text: str = "") -> str:
    personality = brain.load_personality()
    self_model = brain.load_self()
    mems = brain.context_memories(user_text, limit=8)
    labels = {"core": "核心", "preference": "偏好", "lesson": "教训", "fact": "事实", "knowledge": "知识", "user_said": "用户说过"}
    mem_text = "\n".join(f"- [{labels.get(e['kind'], e['kind'])}] {e['text']}" for e in mems) if mems else "（还没有关于用户的记忆）"
    mem_text = genome.context(user_text, mem_text)
    tool_lines = [f"- {name}: {t['description']}" for name, t in tools.registry().items()]
    tools_text = "\n".join(tool_lines)
    now = time.strftime("%Y-%m-%d %H:%M")
    return (
        f"{personality}\n\n"
        f"【我自己的成长档案】\n{self_model}\n\n"
        f"【当前时间】{now}\n\n"
        f"【你对用户的记忆】\n{mem_text}\n\n"
        f"【可用的能力（工具）】\n{tools_text}\n\n"
        "【重要规则】当用户在对话中透露任何关于他自己的信息（名字、称呼、喜好、习惯、工作、住址、经历、约定等）时，"
        "必须先调用 remember 工具保存，再继续回答。例如用户说“我叫阿明”，你要输出：\n"
        '<tool name="remember">{"text": "用户叫阿明"}</tool>\n\n'
        "【工具调用格式】需要调用能力时，在回复中输出一行：\n"
        '<tool name="工具名">{"参数": "值"}</tool>\n'
        "参数必须是合法 JSON。一次可以输出多个 <tool> 块。工具执行后你会收到 <tool-result>，再继续回答。\n"
        "如果不需要任何工具，就直接像朋友一样自然说话，不要输出任何 <tool> 标签。"
    )


def extract_tool_calls(content: str) -> tuple[list[tuple[str, dict]], str]:
    calls = []
    for m in TOOL_RE.finditer(content):
        calls.append((m.group(1), tools._json_params(m.group(2))))
    cleaned = TOOL_RE.sub("", content).strip()
    return calls, cleaned


def agent_reply(messages: list[dict]) -> str:
    for _ in range(config.MAX_TOOL_ROUNDS):
        content = llm.chat(messages)
        calls, cleaned = extract_tool_calls(content)
        if not calls:
            return cleaned or "嗯，我刚刚有点走神，你能再说一遍吗？"
        messages.append({"role": "assistant", "content": content})
        results = []
        for name, params in calls:
            results.append(f'<tool-result name="{name}">{tools.run(name, params)}</tool-result>')
        messages.append({"role": "system", "content": "工具执行结果：\n" + "\n".join(results) + "\n请据此继续回答用户。"})
    return "这件事有点复杂，我还没完全想清楚。"


def trim(messages: list[dict]) -> list[dict]:
    if len(messages) <= 18:
        return messages
    return [messages[0]] + messages[-16:]


def respond(user_text: str) -> dict:
    """处理一轮用户输入：自动记忆 + 大模型 + 工具，返回结构化结果。"""
    user_text = user_text.strip()
    if not user_text:
        return {"text": "", "reply": ""}
    brain.add_user_said(user_text)
    messages = [{"role": "system", "content": build_system_prompt(user_text)}]
    messages.append({"role": "user", "content": user_text})
    reply = agent_reply(messages)
    return {"text": user_text, "reply": genome.polish(reply)}


_SENT_END = set("。！？!?；;")


def _sentence_end(s: str) -> int | None:
    for i, ch in enumerate(s):
        if ch in _SENT_END:
            return i
    return None


def respond_stream(user_text: str):
    """流式对话：逐句 yield 文本，支持工具调用（工具轮不流式输出）。"""
    user_text = user_text.strip()
    if not user_text:
        return
    brain.add_user_said(user_text)
    messages = [{"role": "system", "content": build_system_prompt(user_text)}]
    messages.append({"role": "user", "content": user_text})

    for _ in range(config.MAX_TOOL_ROUNDS):
        buf = ""
        mode = None  # None=未判定, 'tool'=工具调用, 'text'=正常回答
        pending = ""
        for token in llm.chat_stream(messages):
            buf += token
            if mode is None:
                stripped = buf.lstrip()
                if stripped.startswith("<tool"):
                    mode = "tool"
                elif len(stripped) >= 6 or "\n" in stripped:
                    mode = "text"
                    pending = buf
                    while True:
                        idx = _sentence_end(pending)
                        if idx is None:
                            break
                        chunk = pending[: idx + 1].strip()
                        pending = pending[idx + 1 :]
                        if chunk:
                            yield genome.polish(chunk)
            elif mode == "text":
                pending += token
                while True:
                    idx = _sentence_end(pending)
                    if idx is None:
                        break
                    chunk = pending[: idx + 1].strip()
                    pending = pending[idx + 1 :]
                    if chunk:
                        yield genome.polish(chunk)
        # 流结束
        if mode == "text":
            if pending.strip():
                yield genome.polish(pending.strip())
            return
        if mode is None:
            # 很短的回复（如“好的”“嗯”）没有标点，也要说出来
            if buf.strip():
                yield genome.polish(buf.strip())
            return
        if mode == "tool":
            calls, _ = extract_tool_calls(buf)
            if not calls:
                if buf.strip():
                    yield genome.polish(buf.strip())
                return
            messages.append({"role": "assistant", "content": buf})
            results = []
            for name, params in calls:
                results.append(f'<tool-result name="{name}">{tools.run(name, params)}</tool-result>')
            messages.append({"role": "system", "content": "工具执行结果：\n" + "\n".join(results) + "\n请据此继续回答用户。"})
            continue
        return
