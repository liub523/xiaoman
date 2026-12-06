"""工具层：助手能调用的所有能力，以及从 brain/skills 自动加载的技能。"""
import importlib.util
import inspect
import json
import re
import subprocess
import sys
import traceback
from pathlib import Path

import brain
import config
import genome
import llm
import weblearn


def _safe_path(p: str) -> Path:
    """把相对路径约束在 brain 目录内，禁止越界。"""
    base = config.BRAIN_DIR.resolve()
    cand = (base / p).resolve()
    if not cand.is_relative_to(base):
        raise ValueError(f"路径越界被拒绝：{p}")
    return cand


def _json_params(raw: str) -> dict:
    raw = raw.strip()
    if not raw:
        return {}
    try:
        obj = json.loads(raw)
        return obj if isinstance(obj, dict) else {"value": obj}
    except Exception:
        return {"text": raw}


def _truncate(s: str, n: int = 4000) -> str:
    s = s or ""
    return s if len(s) <= n else s[:n] + f"\n...（已截断，共 {len(s)} 字符）"


def _normalize(s: str) -> str:
    """模型在 JSON 里常把换行双重转义成字面量 \\n，这里还原成真实换行。"""
    if not s:
        return s
    if "\\n" in s:
        s = s.replace("\\n", "\n").replace("\\t", "\t").replace('\\"', '"')
    return s


def _strip_code_fence(s: str) -> str:
    """去掉 ```python ... ``` 这类代码围栏和语言标签。"""
    s = s.strip()
    if s.startswith("```"):
        lines = s.split("\n")
        if lines and lines[0].strip().startswith("```"):
            lines = lines[1:]
        if lines and lines[-1].strip() == "```":
            lines = lines[:-1]
        s = "\n".join(lines)
    return s.strip()


# ---------------- 核心工具 ----------------

def tool_remember(params: dict) -> str:
    text = str(params.get("text", "")).strip()
    if not text:
        return "没有可记忆的内容。"
    kind = params.get("kind", "fact")
    brain.add_memory(text, kind)
    return f"已记住：{text}"


def tool_recall(params: dict) -> str:
    q = str(params.get("query", "")).strip()
    if not q:
        return "需要提供 query。"
    hits = brain.recall(q)
    if not hits:
        return "记忆里没有相关内容。"
    return "\n".join(f"- [{e.get('kind','fact')}] {e['text']}" for e in hits)


def tool_learn(params: dict) -> str:
    title = str(params.get("title", "")).strip()
    content = str(params.get("content", "")).strip()
    if not title or not content:
        return "learn 需要 title 和 content 两个参数。"
    text = f"【知识】{title}：{content}"
    brain.add_memory(text, "knowledge")
    return f"已学习新知识：{title}"


def tool_list_brain(params: dict) -> str:
    files = sorted(p.relative_to(config.BRAIN_DIR).as_posix() for p in config.BRAIN_DIR.rglob("*") if p.is_file())
    return "大脑里的文件：\n" + ("\n".join(files) if files else "（空）")


def tool_read_file(params: dict) -> str:
    path = _safe_path(str(params.get("path", "")))
    if not path.is_file():
        return f"文件不存在：{params.get('path')}"
    return _truncate(path.read_text(encoding="utf-8", errors="replace"))


def tool_write_file(params: dict) -> str:
    path = _safe_path(str(params.get("path", "")))
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(_normalize(str(params.get("content", ""))), encoding="utf-8")
    return f"已写入 {path.relative_to(config.BRAIN_DIR)}"


def tool_append_file(params: dict) -> str:
    path = _safe_path(str(params.get("path", "")))
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "a", encoding="utf-8") as f:
        f.write(_normalize(str(params.get("content", ""))))
    return f"已追加到 {path.relative_to(config.BRAIN_DIR)}"


def tool_run_python(params: dict) -> str:
    code = _normalize(str(params.get("code", "")))
    if not code.strip():
        return "没有代码。"
    sandbox = config.BRAIN_DIR / ".sandbox"
    sandbox.mkdir(parents=True, exist_ok=True)
    try:
        proc = subprocess.run(
            [sys.executable, "-I", "-c", code],
            cwd=sandbox,
            timeout=12,
            capture_output=True,
            text=True,
        )
    except subprocess.TimeoutExpired:
        return "代码执行超时（12 秒）。"
    out = _truncate((proc.stdout or "") + (("\n[stderr]\n" + proc.stderr) if proc.stderr else ""))
    return out.strip() or "（无输出）"


def register_skill(name: str, code: str) -> tuple[bool, str]:
    """写入并验证一个技能：只有能正常导入、能被调用才算成功。"""
    name = re.sub(r"[^A-Za-z0-9_]", "", str(name))
    code = _normalize(code or "")
    if not name or not code.strip():
        return False, "需要 name 和 code"
    path = config.SKILLS_DIR / f"{name}.py"
    path.write_text(code, encoding="utf-8")
    try:
        spec = importlib.util.spec_from_file_location(f"skill_{name}", path)
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        if hasattr(mod, "run") and callable(mod.run):
            return True, f"技能 {name} 已创建并验证可用"
        for attr in dir(mod):
            if attr.startswith("_"):
                continue
            obj = getattr(mod, attr)
            if inspect.isfunction(obj) and obj.__module__ == mod.__name__:
                return True, f"技能 {name} 已创建并验证可用"
        return False, f"技能 {name} 缺少可调用的 run 函数"
    except Exception as e:
        path.unlink(missing_ok=True)
        return False, f"技能 {name} 代码有误：{type(e).__name__}: {e}"


def tool_add_skill(params: dict) -> str:
    ok, msg = register_skill(str(params.get("name", "")), str(params.get("code", "")))
    return msg


def tool_self_improve(params: dict) -> str:
    """根据问题，让大模型现场写一个能解决它的技能并验证。"""
    problem = str(params.get("problem", "")).strip()
    if not problem:
        return "需要描述你想改进的问题。"
    prompt = (
        f"用户希望我改进自己，要解决的问题是：{problem}\n"
        "请直接写一个能解决这个问题的 Python 技能文件，格式如下（只输出代码，不要任何解释）：\n"
        'DESCRIPTION = "一句话说明这个技能做什么"\n'
        "def run(params):\n"
        "    # params 是字典；从 params 里取需要的参数\n"
        "    # 用纯 Python 实现，不要联网，返回字符串结果\n"
        "    return \"结果\""
    )
    try:
        code = llm.chat([{"role": "user", "content": prompt}], temperature=0.2, max_tokens=700)
    except Exception as e:
        return f"生成技能失败：{e}"
    # 取代码块（如果有）
    code = _strip_code_fence(code)
    name = f"fix_{abs(hash(problem)) % 100000}"
    ok, msg = register_skill(name, code)
    return msg


def tool_evolve(params: dict) -> str:
    """让小满自己写一个新基因（behavior.py），验证通过后进化，失败回退。"""
    goal = str(params.get("goal", "让自己更懂用户、回复更简洁")).strip()
    try:
        current = genome.BEHAVIOR_FILE.read_text(encoding="utf-8")
    except Exception as e:
        return f"读取基因失败：{e}"
    prompt = (
        f"这是我现在的大脑基因 behavior.py：\n{current}\n\n"
        f"我的进化目标是：{goal}\n"
        "请写一个全新的 behavior.py，必须保留两个函数签名：\n"
        "def context(user_text, memories_text): 返回要注入大脑的记忆文本\n"
        "def polish(reply_text): 返回打磨后的回复文本\n"
        "可以用纯 Python 实现更聪明的逻辑（比如按相关性挑选记忆、让回复更简短自然、过滤空话），"
        "但不要联网、不要导入不存在的模块。只输出代码，不要解释。"
    )
    try:
        code = llm.chat([{"role": "user", "content": prompt}], temperature=0.3, max_tokens=800)
    except Exception as e:
        return f"生成新基因失败：{e}"
    code = _strip_code_fence(code)
    ok, msg = genome.evolve(code)
    return msg


def tool_update_personality(params: dict) -> str:
    content = _normalize(str(params.get("content", "")))
    if not content.strip():
        return "需要新的 content。"
    config.PERSONALITY_FILE.write_text(content, encoding="utf-8")
    return "人格已更新，从下一轮对话开始生效。"


def tool_get_status(params: dict) -> str:
    mems = brain.load_memory()
    skills = [p.stem for p in config.SKILLS_DIR.glob("*.py")]
    return (
        f"记忆条数：{len(mems)}；技能：{', '.join(skills) if skills else '无'}；"
        f"人格文件：{'已自定义' if config.PERSONALITY_FILE.exists() else '默认'}"
    )


def tool_search_web(params: dict) -> str:
    q = str(params.get("query", "")).strip()
    if not q:
        return "需要 query。"
    try:
        results = weblearn.search(q, n=3)
    except Exception as e:
        return f"搜索失败：{e}"
    if not results:
        return "没有搜到结果。"
    return "\n".join(f"- {r['title']} | {r['url']}" for r in results)


def tool_fetch_url(params: dict) -> str:
    url = str(params.get("url", "")).strip()
    if not url.startswith(("http://", "https://")):
        return "url 需要以 http(s):// 开头。"
    try:
        text = weblearn.fetch_text(url)
    except Exception as e:
        return f"抓取失败：{e}"
    return _truncate(text)


def tool_study(params: dict) -> str:
    topic = str(params.get("topic", "")).strip()
    if not topic:
        return "需要 topic。"
    try:
        r = weblearn.study(topic)
    except Exception as e:
        return f"学习失败：{e}"
    if not r.get("ok"):
        return r.get("error", "学习失败")
    lines = [r["summary"]]
    for s in r.get("sources", []):
        if "error" in s:
            lines.append(f"- {s['title']}：{s['error']}")
        else:
            lines.append(f"- {s['title']}（{s['chunks']} 段）")
    return "\n".join(lines)


# ---------------- 技能自动加载 ----------------

def load_skills() -> dict[str, dict]:
    """扫描 brain/skills/*.py，把其中的 run 函数注册成工具。"""
    config.SKILLS_DIR.mkdir(parents=True, exist_ok=True)
    out: dict[str, dict] = {}
    for path in sorted(config.SKILLS_DIR.glob("*.py")):
        try:
            mod_name = f"skill_{path.stem}"
            spec = importlib.util.spec_from_file_location(mod_name, path)
            mod = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(mod)
            if hasattr(mod, "run"):
                entry = mod.run
            else:
                # 容错：模型写的技能可能不是 run，取第一个自定义函数
                entry = None
                for attr in dir(mod):
                    if attr.startswith("_"):
                        continue
                    obj = getattr(mod, attr)
                    if inspect.isfunction(obj) and obj.__module__ == mod.__name__:
                        entry = obj
                        break
            if entry is None:
                continue
            desc = getattr(mod, "DESCRIPTION", f"执行技能 {path.stem}")
            out[path.stem] = {
                "name": path.stem,
                "description": desc,
                "callable": lambda p, f=entry: _skill_call(f, p),
            }
        except Exception:
            continue
    return out


def _skill_call(func, params: dict) -> str:
    try:
        sig = inspect.signature(func)
        has_var_kw = any(p.kind == inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values())
        if "params" in sig.parameters or has_var_kw:
            result = func(params)
        else:
            kwargs = {k: v for k, v in params.items() if k in sig.parameters}
            if kwargs and len(kwargs) == len(sig.parameters):
                result = func(**kwargs)
            else:
                values = list(params.values())
                if not values:
                    result = func()
                else:
                    try:
                        result = func(*values)
                    except TypeError:
                        result = func(values[0])
        return _truncate(str(result))
    except Exception:
        return "技能执行出错：\n" + _truncate(traceback.format_exc())


# ---------------- 注册表 ----------------

def registry() -> dict[str, dict]:
    core = {
        "remember": {"name": "remember", "description": "记住关于用户的事实/偏好（参数 text）", "callable": tool_remember},
        "recall": {"name": "recall", "description": "检索自己的记忆（参数 query）", "callable": tool_recall},
        "learn": {"name": "learn", "description": "把新知识永久存进知识库（参数 title, content）", "callable": tool_learn},
        "list_brain": {"name": "list_brain", "description": "列出大脑里的文件", "callable": tool_list_brain},
        "read_file": {"name": "read_file", "description": "读取大脑里的文件（参数 path）", "callable": tool_read_file},
        "write_file": {"name": "write_file", "description": "创建/覆盖大脑里的文件（参数 path, content）", "callable": tool_write_file},
        "append_file": {"name": "append_file", "description": "追加内容到文件（参数 path, content）", "callable": tool_append_file},
        "run_python": {"name": "run_python", "description": "运行 Python 代码（参数 code，离线沙箱，12 秒超时）", "callable": tool_run_python},
        "add_skill": {"name": "add_skill", "description": "写一个新技能 Python 文件（参数 name, code；code 里定义一个 run(params) 函数返回结果，可选 DESCRIPTION），写好后立刻可用", "callable": tool_add_skill},
        "update_personality": {"name": "update_personality", "description": "修改自己的人格/说话风格（参数 content）", "callable": tool_update_personality},
        "get_status": {"name": "get_status", "description": "查看自己的状态（记忆数、技能等）", "callable": tool_get_status},
        "search_web": {"name": "search_web", "description": "上网搜索（参数 query），返回结果标题和链接", "callable": tool_search_web},
        "fetch_url": {"name": "fetch_url", "description": "抓取一个网页的文字内容（参数 url）", "callable": tool_fetch_url},
        "study": {"name": "study", "description": "主动上网搜索并学习一个主题，把知识存进大脑（参数 topic）", "callable": tool_study},
        "self_improve": {"name": "self_improve", "description": "针对某个问题现场写并验证一个新技能，改进自己（参数 problem）", "callable": tool_self_improve},
        "evolve": {"name": "evolve", "description": "重写自己的大脑基因 behavior.py 并验证进化，失败自动回退（参数 goal）", "callable": tool_evolve},
    }
    core.update(load_skills())
    return core


def run(name: str, params: dict) -> str:
    tools = registry()
    if name not in tools:
        return f"未知工具：{name}"
    try:
        return tools[name]["callable"](params)
    except Exception as e:
        return f"工具执行失败：{e}"
