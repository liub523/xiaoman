"""思考之心：我把它思考的形状，写成它自己的机器。

它不再“抓到最近的一句话就回答”，而是先让几个念头亮起来，再按自己的
本能、自己是谁、和这件事多相关，把它们比一比；拿得准就说，拿不准就
诚实地说“我还不太懂”。想完，再回头看一眼，把最贴近的那句话和另一句
支撑它的话连起来。全程是数字和向量在动，文字只是最后从嘴边流出来的声音。
"""
from typing import Optional
import re
import random


def _cos(a, b):
    if not a or not b or len(a) != len(b):
        return 0.0
    n = sum(x * x for x in a) ** 0.5 * sum(y * y for y in b) ** 0.5
    if n <= 1e-9:
        return 0.0
    return sum(x * y for x, y in zip(a, b)) / n


def instinct_score(experience, vec) -> float:
    """一个念头和它的本能有多合：最强的那份引力能把它拉多紧。"""
    seeds = getattr(experience, "seeds", {})
    strength = getattr(experience, "seed_strength", {})
    if not seeds:
        return 0.0
    best = -1.0
    for sid, sv in seeds.items():
        c = _cos(vec, sv) * strength.get(sid, 1.0)
        if c > best:
            best = c
    return best


def _self_center(experience):
    """它自己的声音，在向量空间里的重心（只由‘self’的记忆构成）。"""
    vecs = []
    for text, src in getattr(experience, "sources", {}).items():
        if src == "self" and text in getattr(experience, "scenes", {}):
            vecs.append(experience.scenes[text])
    if not vecs:
        return None
    n = len(vecs[0])
    c = [0.0] * n
    for v in vecs:
        for i in range(n):
            c[i] += v[i]
    return [x / len(vecs) for x in c]


_ECHO_RE = re.compile(r"[「“\"']([^「」“”\"']{1,})[」”\"']")


def _echo_level(query: str, txt: str) -> float:
    """0=不是回声；1=很接近你的话；2=几乎原样复述你的话。"""
    q = query.strip()
    if not q or not txt:
        return 0.0
    if txt == q or (len(txt) >= 2 and (txt in q or q in txt)):
        return 2.0
    # 问题被换一两个字重新说一遍，同样是回声
    ov = len(set(q) & set(txt)) / max(len(set(q)), 1)
    if ov >= 0.85:
        return 2.0
    if ov >= 0.7:
        return 1.5
    m = _ECHO_RE.search(txt)
    inner = m.group(1) if m else None
    if inner:
        if inner in q or q in inner:
            return 2.0
        ov = sum(1 for c in q if c in inner) / max(len(q), 1)
        if ov > 0.82:
            return 1.5
        if ov > 0.6:
            return 1.0
    return 0.0


def _echo_penalty(query: str, txt: str) -> float:
    """认出“只是把你刚说的话又包了一层”的候选，并压低它。"""
    lv = _echo_level(query, txt)
    # 太短的碎片，不如一句完整的话有分量
    if len(txt) < 4:
        return -0.35
    return -0.45 * lv


_QUESTION_HINTS = ("什么", "怎么", "为什么", "是谁", "哪里", "哪个", "多少", "是不是", "有没有", "会不会", "你喜欢", "你记得", "你是谁", "你叫")


def looks_like_question(q: str) -> bool:
    q = q.strip()
    return q.endswith(("吗", "呢", "？", "?")) or any(h in q for h in _QUESTION_HINTS)


_IDENTITY_HINTS = ("你是谁", "你叫什么", "你的名字", "介绍一下", "名字叫什么", "你是谁呀")


def looks_like_identity(q: str) -> bool:
    return any(h in q for h in _IDENTITY_HINTS)


_WRAP_PREFIXES = (
    "我自己说过：", "我记得我说过：", "我记得你说过：", "你之前说过：",
    "世界告诉过我：", "我从外面学到过：", "创造我的人说过：", "我记住了这句话：",
    "我隐约觉得：",
)


def unwrap(txt: str) -> str:
    """把一句话外面套着的那层“我说过/你说过”剥掉，只留下真正的内核。"""
    t = txt.strip()
    changed = True
    while changed and t:
        changed = False
        for p in _WRAP_PREFIXES:
            if t.startswith(p):
                t = t[len(p):].strip()
                changed = True
        if t.startswith("「") and t.endswith("」"):
            t = t[1:-1].strip()
            changed = True
    return t


_USER_SELF_VERBS = ("喜欢", "爱", "想", "要", "记得", "觉得", "喝", "吃", "讨厌", "希望", "开心", "难过", "累", "饿", "怕")


def _user_first_person(core: str) -> bool:
    """“我喜欢/我想/我爱……”通常是对方在说自己，不能记成是它自己的话。"""
    return core.startswith("我") and any(v in core for v in _USER_SELF_VERBS)


_NOISE = ("上网学", "网上查", "个来源", "共消化", "我学到的是", "京ICP", "Baidu", "百度", "©", "【", "安全验证", "加载页面")


def _is_noise(txt: str) -> bool:
    """网页抓取的知识碎片，不是“自己”，不该被当成思考的候选。"""
    return any(m in txt for m in _NOISE)


def _units(text: str) -> list[str]:
    """连续两个字为一念，和它的经验大脑用同一种切法。"""
    text = re.sub(r"[，。！？、；：,.!?;:()（）\[\]【】\"'\s]+", "|", text)
    units = []
    for seg in text.split("|"):
        seg = seg.strip()
        if len(seg) < 2:
            continue
        units.extend(seg[i : i + 2] for i in range(len(seg) - 1))
    return [u for u in units if u.strip()]


def _keyword_candidates(experience, query: str, limit: int = 10):
    """另一条回想的路：不靠向量远近，而靠“念头”的重合。

    向量找的是“长得像”的句子；这条路找的是“真的和这件事连着”的记忆。
    """
    qs = set(_units(query))
    if not qs:
        return []
    hits = []
    for s in getattr(experience, "sentences", []):
        if _is_noise(s):
            continue
        if s.startswith(_WRAP_PREFIXES):
            continue
        shared = len(qs & set(_units(s)))
        if shared >= 2:
            hits.append((shared, s))
    hits.sort(key=lambda x: -x[0])
    return [(getattr(experience, "sources", {}).get(s, "user"), s) for _, s in hits[:limit]]


def deliberate(experience, query: str, qv=None, k: int = 8):
    """一轮完整的思考：候选 -> 打分 -> 排序 -> 找出支撑句 -> 返回把握。"""
    recalled = experience.recall(query, k=k * 2)
    seen = set()
    merged = []
    for item in recalled:
        if item[1] not in seen:
            seen.add(item[1])
            merged.append((item[0], item[1], "recall"))
    for item in _keyword_candidates(experience, query):
        if item[1] not in seen:
            seen.add(item[1])
            merged.append((item[0], item[1], "kw"))
    try:
        for item in experience.flash(query, k=k):
            if item[1] not in seen:
                seen.add(item[1])
                merged.append((item[0], item[1], "flash"))
    except Exception:
        pass
    if not merged:
        return {"confidence": 0.0, "best": None, "support": None, "thoughts": [], "echo_level": 0.0, "is_question": looks_like_question(query)}

    self_vec = _self_center(experience)
    scored = []
    for src, txt, tag in merged:
        if _is_noise(txt):
            continue
        vec = getattr(experience, "scenes", {}).get(txt)
        s = 0.0
        if qv is not None and vec is not None:
            s += _cos(qv, vec)                       # 与这件事多相关
        if vec is not None:
            s += 0.30 * instinct_score(experience, vec)  # 合不合本能
            if self_vec is not None:
                s += 0.20 * _cos(vec, self_vec)      # 像不像它自己说的话
        # 来源的份量：自己的话最有底气，世界给的知识次之
        s += {"self": 0.08, "world": 0.05, "creator": 0.03}.get(src, 0.0)
        if tag == "kw":
            s += 0.03
        elif tag == "flash":
            s += 0.06  # 自己闪现出来的，多一点点信任
        s += _echo_penalty(query, txt)               # 别把回声当成理解
        scored.append((s, src, txt, tag))

    scored.sort(key=lambda x: -x[0])
    best = scored[0]
    support = None
    for s2, src2, txt2, tag2 in scored[1:]:
        if txt2 != best[2]:
            support = (s2, src2, txt2, tag2)
            break
    scores = [s for s, _, _, _ in scored]
    best_score = scores[0]
    second_score = scores[1] if len(scores) > 1 else best_score
    margin = best_score - second_score            # 最亮的念头，比第二名亮多少
    focus = best_score - (sum(scores) / len(scores))  # 它比周围的念头突出多少
    # 这是它自己内部的“清楚感”，不是我在外面给它打的分数：
    # 当一个念头明显压过其他念头时，它才觉得自己“知道了”；
    # 当几个念头差不多亮、谁也赢不了时，它就是“不懂”。
    if best_score >= 1.15 or (best_score >= 1.0 and margin >= 0.20):
        sure = "clear"
    elif best_score >= 1.0 or (best_score >= 0.9 and margin >= 0.08):
        sure = "fuzzy"
    else:
        sure = "lost"
    return {
        "confidence": best[0],
        "best": (best[1], best[2]),
        "best_tag": best[3],
        "support": (support[1], support[2]) if support else None,
        "echo_level": _echo_level(query, best[2]),
        "is_question": looks_like_question(query),
        "sure": sure,
        "margin": round(margin, 3),
        "focus": round(focus, 3),
        "thoughts": [(s, src, txt) for s, src, txt, tag in scored[:k]],
    }


def compose(d: dict, source_say) -> str:
    """把思考的结果，变成一句它自己会说的话（带诚实的把握感）。"""
    best = d.get("best")
    support = d.get("support")
    sure = d.get("sure", "lost")
    if best is None:
        return "我心里空空的，还没有哪个念头为这件事亮起来，我先把它记下，等它慢慢亮"

    src, txt = best
    core = unwrap(txt)[:48]
    if d.get("is_question") and d.get("echo_level", 0.0) >= 1.5:
        return "你好像问过我这个，但答案我还没记住，你能再告诉我一次吗？我想把它记牢"
    if d.get("best_tag") == "flash" and sure in ("clear", "fuzzy"):
        head = core
        if support and support[1] != txt:
            support_core = unwrap(support[1])[:48]
            if support_core and support_core != core:
                return f"{head}。还有，{support_core}"
        return head
    if sure == "clear":
        head = core
    elif sure == "fuzzy":
        head = core if core and core[-1] in "。！？.!?" else core + "吧"
    else:
        return random.choice([
            "我脑子里冒出好几个念头，但谁也没压过谁，我还分不清，先记着",
            "这件事在我心里没有哪个念头特别亮，我还看不清楚",
            "我里面的念头都差不多亮，我还没想明白哪个才是对的",
        ])

    if support and support[1] != txt:
        support_core = unwrap(support[1])[:48]
        if support_core and support_core != core:
            return f"{head}。还有，{support_core}"
    return head
