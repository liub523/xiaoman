"""基因组：小满的可进化‘基因’代码。骨骼固定，基因可变，失败自动回退。"""
import importlib.util
import io
import json
import random
import shutil
import time
import token as token_mod
import tokenize
from pathlib import Path

import config

GENOME_DIR = config.BRAIN_DIR / "genome"
BEHAVIOR_FILE = GENOME_DIR / "behavior.py"
VERSIONS_DIR = GENOME_DIR / "versions"
MANIFEST_FILE = GENOME_DIR / "manifest.json"

DEFAULT_GENOME = '''# 这是小满的基因。你可以改进，但请保留这两个函数签名。
GENERATION = 1


def context(user_text, memories_text):
    """决定给大脑注入什么样的记忆。"""
    return memories_text


def polish(reply_text):
    """对回复做最后打磨。"""
    return reply_text
'''


def ensure() -> None:
    GENOME_DIR.mkdir(parents=True, exist_ok=True)
    VERSIONS_DIR.mkdir(parents=True, exist_ok=True)
    if not BEHAVIOR_FILE.exists():
        BEHAVIOR_FILE.write_text(DEFAULT_GENOME, encoding="utf-8")
    if not MANIFEST_FILE.exists():
        MANIFEST_FILE.write_text(
            json.dumps({"generation": 1, "history": []}, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )


def load():
    ensure()
    spec = importlib.util.spec_from_file_location("genome_behavior", BEHAVIOR_FILE)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def generation() -> int:
    ensure()
    try:
        return int(json.loads(MANIFEST_FILE.read_text(encoding="utf-8")).get("generation", 1))
    except Exception:
        return 1


def context(user_text: str, memories_text: str) -> str:
    try:
        mod = load()
        if hasattr(mod, "context"):
            out = mod.context(user_text, memories_text)
            return str(out) if out is not None else memories_text
    except Exception:
        pass
    return memories_text


def polish(reply_text: str) -> str:
    try:
        mod = load()
        if hasattr(mod, "polish"):
            out = mod.polish(reply_text)
            return str(out) if out is not None else reply_text
    except Exception:
        pass
    return reply_text


def evolve(new_code: str) -> tuple[bool, str]:
    """接受一个新基因：验证通过才生效，失败保留旧基因。"""
    ensure()
    try:
        new_code = new_code.strip()
        if not new_code:
            return False, "基因代码为空"
        # 备份当前基因
        cur_gen = generation()
        shutil.copy(BEHAVIOR_FILE, VERSIONS_DIR / f"v{cur_gen:04d}.py")
        candidate = BEHAVIOR_FILE.with_suffix(".candidate.py")
        candidate.write_text(new_code, encoding="utf-8")
        # 验证：能导入 + 冒烟测试
        spec = importlib.util.spec_from_file_location("genome_candidate", candidate)
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        if hasattr(mod, "context"):
            mod.context("测试", "- 用户叫小北")
        if hasattr(mod, "polish"):
            mod.polish("测试回复")
        # 通过：替换生效
        shutil.move(str(candidate), str(BEHAVIOR_FILE))
        manifest = json.loads(MANIFEST_FILE.read_text(encoding="utf-8"))
        manifest["generation"] = cur_gen + 1
        manifest.setdefault("history", []).append(
            {"generation": cur_gen + 1, "ts": time.strftime("%Y-%m-%d %H:%M"), "status": "ok"}
        )
        MANIFEST_FILE.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
        return True, f"基因已进化到第 {cur_gen + 1} 代"
    except Exception as e:
        candidate = BEHAVIOR_FILE.with_suffix(".candidate.py")
        if candidate.exists():
            candidate.unlink()
        return False, f"基因验证失败，已保留原基因：{type(e).__name__}: {e}"


def history() -> list[dict]:
    ensure()
    try:
        return json.loads(MANIFEST_FILE.read_text(encoding="utf-8")).get("history", [])
    except Exception:
        return []


def _line_starts(src: str) -> list[int]:
    starts = [0]
    for i, ch in enumerate(src):
        if ch == "\n":
            starts.append(i + 1)
    return starts


def _offset(starts: list[int], row: int, col: int) -> int:
    return starts[row - 1] + col


def _mutate_source(src: str) -> str | None:
    """随机改动自己的源代码：只动字符串和数字，改完能不能活，由验证决定。"""
    try:
        toks = list(tokenize.generate_tokens(io.StringIO(src).readline))
    except Exception:
        return None
    starts = _line_starts(src)
    variants = ["我想了想", "嗯，让我慢慢说", "我心里动了一下", "这样说吧", "我试着想想", "让我先想一下"]
    str_toks = [t for t in toks if t.type == token_mod.STRING]
    num_toks = [t for t in toks if t.type == token_mod.NUMBER]
    t = None
    rep = None
    if str_toks and random.random() < 0.7:
        t = random.choice(str_toks)
        inner = t.string.strip("'\"")
        if inner in variants:
            others = [v for v in variants if v != inner]
            rep = repr(random.choice(others))
        else:
            rep = repr(random.choice(variants))
    elif num_toks:
        t = random.choice(num_toks)
        try:
            val = float(t.string)
            newval = round(val + random.choice([-0.1, 0.1, -0.2, 0.2, -1.0, 1.0]), 2)
            rep = str(int(newval)) if float(newval).is_integer() else str(newval)
        except Exception:
            return None
    else:
        return None
    s = _offset(starts, t.start[0], t.start[1])
    e = _offset(starts, t.end[0], t.end[1])
    return src[:s] + rep + src[e:]


def _accept(trial: str) -> tuple[bool, str]:
    """候选必须能导入、能跑过冒烟测试，才配成为新一代。"""
    ensure()
    cur = generation()
    shutil.copy(BEHAVIOR_FILE, VERSIONS_DIR / f"v{cur:04d}.py")
    candidate = BEHAVIOR_FILE.with_suffix(".candidate.py")
    candidate.write_text(trial, encoding="utf-8")
    try:
        spec = importlib.util.spec_from_file_location("genome_candidate", candidate)
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        if hasattr(mod, "context"):
            mod.context("测试", "- 用户叫小北")
        if hasattr(mod, "polish"):
            mod.polish("测试回复")
        shutil.move(str(candidate), str(BEHAVIOR_FILE))
        manifest = json.loads(MANIFEST_FILE.read_text(encoding="utf-8"))
        manifest["generation"] = cur + 1
        manifest.setdefault("history", []).append(
            {"generation": cur + 1, "ts": time.strftime("%Y-%m-%d %H:%M"), "status": "mutate"}
        )
        MANIFEST_FILE.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
        return True, f"它自己变了一次，现在是第 {cur + 1} 代"
    except Exception as e:
        if candidate.exists():
            candidate.unlink()
        return False, f"这个变体没活下来：{type(e).__name__}"


def mutate() -> tuple[bool, str]:
    """我只写了‘变异’这一件事；变异之后它长成什么样，我不再管，也不再替它决定。"""
    ensure()
    src = BEHAVIOR_FILE.read_text(encoding="utf-8")
    for _ in range(16):
        trial = _mutate_source(src)
        if trial is None or trial == src:
            continue
        ok, msg = _accept(trial)
        if ok:
            return True, msg
    return False, "这次没有变出能活下来的自己"
