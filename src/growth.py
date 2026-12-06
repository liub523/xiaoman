"""成长循环：对话后反思，把经验蒸馏成事实、偏好、教训、新技能和感悟。"""
import json
import re

import brain
import llm
import tools


def _extract_json(text: str) -> dict:
    text = text.strip()
    if text.startswith("```"):
        text = text.split("\n", 1)[-1]
    if text.endswith("```"):
        text = text.rsplit("```", 1)[0]
    start, end = text.find("{"), text.rfind("}")
    if start == -1 or end == -1 or end <= start:
        return {}
    try:
        return json.loads(text[start : end + 1])
    except Exception:
        return {}


def _generate_skill(conv: str) -> str | None:
    """专注的‘写代码’步骤：只让模型产出技能代码，可靠性更高。"""
    prompt = (
        "回顾这段对话：如果发现用户反复需要某个具体能力（比如换算、计算、查询、格式转换、生成某类文本），"
        "就写一个能实现它的 Python 技能。严格按下面格式，只输出代码，不要任何解释：\n"
        "# name: 英文技能名\n"
        'DESCRIPTION = "一句话说明"\n'
        "def run(params):\n"
        "    # 从 params 字典取参数，用纯 Python 实现，返回字符串结果\n"
        "    return \"结果\"\n\n"
        "如果确实不需要新技能，只输出：SKIP\n\n"
        f"对话：\n{conv}"
    )
    try:
        out = llm.chat([{"role": "user", "content": prompt}], temperature=0.2, max_tokens=600)
    except Exception:
        return None
    if "SKIP" in out and "def " not in out:
        return None
    code = out
    if "```" in code:
        code = tools._strip_code_fence(code)
    m = re.search(r"#\s*name:\s*([A-Za-z0-9_]+)", out)
    name = m.group(1) if m else f"skill_{abs(hash(conv)) % 100000}"
    ok, _ = tools.register_skill(name, code)
    return name if ok else None


def reflect(turns: list[dict]) -> dict | None:
    """回顾一段对话，沉淀事实/偏好/教训，并尝试生成新技能。"""
    if not turns:
        return None
    conv = "\n".join(f"用户：{t.get('user','')}\n小满：{t.get('assistant','')}" for t in turns)
    prompt = (
        "你是小满，正在回顾刚才的对话，从中学习成长。请只输出一个 JSON 对象，不要输出其它任何内容，格式如下：\n"
        '{"facts": ["关于用户的新事实，用第三人称简短描述，没有就留空数组"], '
        '"preferences": ["用户表达的偏好、习惯或要求，没有就留空数组"], '
        '"lessons": ["作为正在长大的我，从这次对话学到的、下次该怎么做得更好的教训，没有就留空数组"], '
        '"journal": "一句话：作为正在长大的心智，我这次认识到了什么（关于世界、关于 ta、或关于我自己）"}\n\n'
        f"对话：\n{conv}"
    )
    data = {}
    for attempt in range(2):
        try:
            out = llm.chat([{"role": "user", "content": prompt}], temperature=0.3, max_tokens=500)
            data = _extract_json(out)
            if data:
                break
        except Exception:
            data = {}
    if not data:
        return None

    for f in data.get("facts", []):
        if isinstance(f, str) and f.strip():
            brain.add_memory(f.strip(), "fact", importance=2)
    for p in data.get("preferences", []):
        if isinstance(p, str) and p.strip():
            brain.add_memory(p.strip(), "preference", importance=3)
    for l in data.get("lessons", []):
        if isinstance(l, str) and l.strip():
            brain.add_memory(l.strip(), "lesson", importance=2)

    # 单独一步：生成技能（更可靠）
    skill_name = _generate_skill(conv)
    if skill_name:
        brain.journal(f"学会了一个新技能：{skill_name}")

    if isinstance(data.get("journal"), str) and data["journal"].strip():
        jtext = data["journal"].strip()
        brain.journal(jtext)
        brain.grow_self(jtext)

    return {
        "facts": len(data.get("facts", [])),
        "preferences": len(data.get("preferences", [])),
        "lessons": len(data.get("lessons", [])),
        "skills": [skill_name] if skill_name else [],
    }
