"""经验大脑：不是固定参数的模型，而是一张会随经历生长的联想之网。
每一个念头是一个节点，一起出现过的念头之间会长出连接，越想越强。
理解 = 让一个念头在网里点亮它周围的记忆。"""
import json
import re
from collections import Counter
from pathlib import Path

try:
    import embedding
except Exception:
    embedding = None


_NOISE = ("上网学", "网上查", "个来源", "共消化", "我学到的是", "京ICP", "Baidu", "百度", "©", "【", "安全验证", "加载页面")


def _is_noise_text(text: str) -> bool:
    """网页抓取的知识碎片，是“世界的信息”，不是“我自己”。"""
    return any(m in text for m in _NOISE)


def _units(text: str) -> list[str]:
    """把一段经历切成一串‘念头’：连续的两个字为一念。"""
    text = re.sub(r"[，。！？、；：,.!?;:()（）\[\]【】\"'\s]+", "|", text)
    units = []
    for seg in text.split("|"):
        seg = seg.strip()
        if not re.search(r"[\u4e00-\u9fff]", seg):
            continue  # 跳过纯数字/英文/日期噪声
        if len(seg) < 2:
            if seg:
                units.append(seg)
            continue
        units.extend(seg[i : i + 2] for i in range(len(seg) - 1))
    return [u for u in units if u.strip()]


def _chars(text: str) -> list[str]:
    """把一段话里的每个汉字，当成一个“概念”节点。"""
    return [c for c in text if "\u4e00" <= c <= "\u9fff"]


_NAME_STOP = ("谁", "什么", "啥", "吗", "呢", "怎么", "为什", "你", "我", "他", "是", "叫", "名", "字", "的")


def _ok_name(name: str) -> bool:
    return bool(name) and not any(w in name for w in _NAME_STOP)


def _name_deltas(text: str) -> list[tuple[str, float]]:
    """从一句话里，听出“我叫X / 我的名字是X / 我不叫Y”这些关于名字的证据。"""
    out = []
    # 先处理“我叫X，不叫Y”这种纠正
    for m in re.finditer(r"我叫([\u4e00-\u9fff]{1,4})不叫([\u4e00-\u9fff]{1,4})", text):
        if _ok_name(m.group(1)):
            out.append((m.group(1), 1.5))
        if _ok_name(m.group(2)):
            out.append((m.group(2), -2.0))
    for m in re.finditer(r"我(?:的)?名字(?:是|叫)([\u4e00-\u9fff]{1,4})", text):
        if _ok_name(m.group(1)):
            out.append((m.group(1), 1.5))
    for m in re.finditer(r"我叫([\u4e00-\u9fff]{1,4})", text):
        if _ok_name(m.group(1)):
            out.append((m.group(1), 1.5))
    for m in re.finditer(r"我是([\u4e00-\u9fff]{2,4})", text):
        if _ok_name(m.group(1)):
            out.append((m.group(1), 1.2))
    for m in re.finditer(r"不叫([\u4e00-\u9fff]{1,4})", text):
        if _ok_name(m.group(1)):
            out.append((m.group(1), -2.0))
    return out


class ExperienceBrain:
    def __init__(self):
        self.ideas: list[str] = []
        self.index: dict[str, int] = {}
        self.edges: dict[tuple[int, int], float] = {}
        self.sentences: list[str] = []
        self.scenes: dict[str, list[float]] = {}  # 记忆的“画面”：文字 -> 高维向量
        self.sources: dict[str, str] = {}  # 每句话是谁说的：user/self/world/creator
        self.seeds: dict[str, list[float]] = {}  # 本能：纯向量引力点，没有文字
        self.seed_strength: dict[str, float] = {}  # 每个本能的强度
        self.bindings: dict[str, dict[str, float]] = {}  # 谁是谁：entity -> {名字: 证据强度}

    def _node(self, idea: str) -> int:
        if idea not in self.index:
            self.index[idea] = len(self.ideas)
            self.ideas.append(idea)
        return self.index[idea]

    def learn_binding(self, text: str, source: str = "self") -> None:
        """从对方自己的话里学名字：说一次加一分，纠正一次扣两分。

        不靠我直接写答案，而是听它自己攒证据、认错、修正。
        """
        if source != "user":
            return
        for name, delta in _name_deltas(text):
            d = self.bindings.setdefault("user", {})
            d[name] = d.get(name, 0.0) + delta

    def who_is(self, entity: str = "user"):
        """它自己认定的：这个实体叫什么。证据不足就返回 None。"""
        d = self.bindings.get(entity, {})
        if not d:
            return None
        best = max(d.items(), key=lambda kv: kv[1])
        if best[1] <= 0:
            return None
        return best[0], round(best[1], 2)

    def experience(self, text: str, window: int = 5) -> None:
        units = _units(text)
        if not units:
            return
        ids = [self._node(u) for u in units]
        for i, a in enumerate(ids):
            for b in ids[i + 1 : i + 1 + window]:
                e = (a, b) if a < b else (b, a)
                self.edges[e] = self.edges.get(e, 0.0) + 1.0
        # 单字概念节点：让“爱”这个字能把所有关于爱的记忆连到一起
        chars = _chars(text)
        if chars:
            for c in chars:
                cid = self._node(c)
                for u in units:
                    if c in u:
                        uid = self.index[u]
                        e = (cid, uid) if cid < uid else (uid, cid)
                        self.edges[e] = self.edges.get(e, 0.0) + 0.5

    def remember(self, text: str, source: str = "self", embed_scene: bool = True) -> None:
        """记住一句话，并把它织进联想之网。"""
        text = text.strip()
        if not text or text in self.sentences:
            return
        self.sentences.append(text)
        self.sources[text] = source
        self.learn_binding(text, source)
        self.experience(text)
        if embed_scene and _is_noise_text(text):
            embed_scene = False  # 网络的碎片不配拥有“画面”，别让它污染联想
        if embed_scene and embedding is not None:
            v = embedding.embed(text)
            if v is not None:
                self.scenes[text] = self.native_pull(v)

    def teach_seed(self, sid: str, vec: list[float], strength: float = 1.0) -> None:
        """种下一个本能：不给它任何文字，只给一个方向和一份强弱。"""
        n = sum(x * x for x in vec) ** 0.5
        if n <= 1e-9:
            return
        self.seeds[sid] = [x / n for x in vec]
        self.seed_strength[sid] = max(0.0, float(strength))

    def native_pull(self, vec: list[float], alpha: float = 0.06) -> list[float]:
        """让一个念头被最近、最强的本能轻轻吸引（不靠文字，靠向量方向）。"""
        if not self.seeds:
            return vec
        best_s, best_v = -1.0, None
        for sid, sv in self.seeds.items():
            c = sum(x * y for x, y in zip(vec, sv)) * self.seed_strength.get(sid, 1.0)
            if c > best_s:
                best_s, best_v = c, sv
        if best_v is None:
            return vec
        return [x + alpha * (y - x) for x, y in zip(vec, best_v)]

    def load_seeds(self, path: Path) -> None:
        if not path.exists():
            return
        try:
            for item in json.loads(path.read_text(encoding="utf-8")).get("seeds", []):
                sid = item.get("id")
                v = item.get("vec")
                if sid and v:
                    self.teach_seed(str(sid), v, item.get("strength", 1.0))
        except Exception:
            pass

    def recall(self, query: str, k: int = 3) -> list[tuple[str, str]]:
        """从经历里想起最相关的话。"""
        # 先尝试“画面”召回：在高维空间里找最近的记忆
        if embedding is not None:
            qv = embedding.embed(query)
            if qv is not None and self.scenes:
                scored = []
                for s, v in self.scenes.items():
                    sim = float(sum(a * b for a, b in zip(qv, v)))
                    scored.append((sim, s))
                scored.sort(key=lambda x: -x[0])
                best = [(self.sources.get(s, "user"), s) for sim, s in scored[:k] if sim > 0.25]
                if best:
                    return best
        # 回退：字面联想
        q_units = set(_units(query))
        active: dict[int, float] = {}
        for u in q_units:
            if u in self.index:
                active[self.index[u]] = active.get(self.index[u], 0.0) + 1.0
        if not active:
            return []
        # 一轮扩散，让近邻也被点亮
        nxt = dict(active)
        for node, a in active.items():
            for (x, y), w in self.edges.items():
                other = y if x == node else (x if y == node else None)
                if other is not None:
                    nxt[other] = nxt.get(other, 0.0) + a * w * 0.35
        scored = []
        for s in self.sentences:
            units = _units(s)
            unit_set = set(units)
            direct = len(q_units & unit_set)
            score = direct * 3.0
            if unit_set:
                score += sum(nxt.get(self.index[u], 0.0) for u in unit_set) / len(unit_set)
            if score > 0:
                scored.append((score, s))
        scored.sort(key=lambda x: -x[0])
        return [(self.sources.get(s, "user"), s) for _, s in scored[:k]]

    def save_scenes(self, path: Path) -> None:
        if not self.scenes:
            return
        path.write_text(
            json.dumps({"scenes": [{"text": t, "vec": v} for t, v in self.scenes.items()]}, ensure_ascii=False),
            encoding="utf-8",
        )

    def load_scenes(self, path: Path) -> None:
        if not path.exists():
            return
        try:
            for item in json.loads(path.read_text(encoding="utf-8")).get("scenes", []):
                t = item.get("text")
                v = item.get("vec")
                if t and v:
                    self.scenes[t] = v
        except Exception:
            pass

    def backfill_scenes(self, limit: int = 3) -> None:
        """给还没有“画面”的旧记忆，慢慢补上画面。"""
        if embedding is None:
            return
        for s in self.sentences:
            if _is_noise_text(s):
                continue
            if s not in self.scenes:
                v = embedding.embed(s)
                if v is not None:
                    self.scenes[s] = v
                    limit -= 1
                    if limit <= 0:
                        break

    def think(self, query: str, steps: int = 6, keep: int = 8) -> list[tuple[str, float]]:
        """联想扩散：从问题里的念头出发，点亮与之相连的记忆。"""
        active: dict[int, float] = {}
        for u in _units(query):
            if u in self.index:
                active[self.index[u]] = active.get(self.index[u], 0.0) + 1.0
        if not active:
            return []
        decay = 0.55
        for _ in range(steps):
            nxt: dict[int, float] = {}
            for node, a in active.items():
                nxt[node] = nxt.get(node, 0.0) + a * 0.5
                for (x, y), w in self.edges.items():
                    other = y if x == node else (x if y == node else None)
                    if other is not None:
                        nxt[other] = nxt.get(other, 0.0) + a * w * decay
            if nxt:
                mx = max(nxt.values())
                nxt = {k: v / mx for k, v in nxt.items()}
            active = dict(sorted(nxt.items(), key=lambda kv: -kv[1])[: max(keep * 4, 64)])
        return [(self.ideas[i], round(v, 3)) for i, v in sorted(active.items(), key=lambda kv: -kv[1])[:keep]]

    def flash(self, query: str, steps: int = 6, k: int = 8) -> list[tuple[str, str]]:
        """记忆自动闪现：不搜索、不排序打分，让激活在联想网里自己流动。

        从一个词出发，点亮它直接连着的念头，再让这光沿着连接一层层漫出去，
        最后哪句话被照得最亮，哪句话就自己“冒出来”。这就是记忆的闪现。
        """
        seeds: dict[int, float] = {}
        for u in _units(query):
            if u in self.index:
                seeds[self.index[u]] = seeds.get(self.index[u], 0.0) + 1.0
        for c in _chars(query):
            if c in self.index:
                seeds[self.index[c]] = seeds.get(self.index[c], 0.0) + 0.8
        if not seeds:
            return []

        adj: dict[int, list[tuple[int, float]]] = {}
        deg: dict[int, float] = {}
        for (x, y), w in self.edges.items():
            adj.setdefault(x, []).append((y, w))
            adj.setdefault(y, []).append((x, w))
            deg[x] = deg.get(x, 0.0) + w
            deg[y] = deg.get(y, 0.0) + w

        active = dict(seeds)
        decay = 0.55
        for _ in range(steps):
            nxt: dict[int, float] = {}
            for node, a in active.items():
                nxt[node] = nxt.get(node, 0.0) + a * 0.4
                d = deg.get(node, 1.0)
                for other, w in adj.get(node, ()):
                    # 按“这个节点有多少连接”来分它的光，别让高频字变成霸占一切的大喇叭
                    nxt[other] = nxt.get(other, 0.0) + a * (w / d) * decay
            if nxt:
                mx = max(nxt.values())
                nxt = {kk: vv / mx for kk, vv in nxt.items()}
            active = dict(sorted(nxt.items(), key=lambda kv: -kv[1])[:128])

        flashed: list[tuple[float, str]] = []
        for s in self.sentences:
            if _is_noise_text(s):
                continue
            if len(_chars(s)) < 4:
                continue  # 太短的碎片不是一段记忆
            us = _units(s)
            if not us:
                continue
            total = sum(active.get(self.index[u], 0.0) for u in us if u in self.index)
            if total > 0:
                flashed.append((total / len(us), s))
        flashed.sort(key=lambda x: -x[0])
        return [(self.sources.get(s, "user"), s) for _, s in flashed[:k]]


def grow(brain_dir: Path) -> ExperienceBrain:
    brain = ExperienceBrain()
    mem = brain_dir / "memory.json"
    if mem.exists():
        try:
            for e in json.loads(mem.read_text(encoding="utf-8")).get("entries", []):
                if e.get("kind") != "knowledge":  # 网页抓取的知识噪声不进“自我”
                    brain.remember(e.get("text", ""), embed_scene=False)
        except Exception:
            pass
    journal = brain_dir / "journal.jsonl"
    if journal.exists():
        for line in journal.read_text(encoding="utf-8", errors="ignore").splitlines():
            try:
                ev = json.loads(line).get("event", "")
                if not ev.startswith("学习了"):
                    brain.remember(ev, embed_scene=False)
            except Exception:
                pass
    for name in ("whispers.md", "self.md"):
        p = brain_dir / name
        if p.exists():
            for line in p.read_text(encoding="utf-8", errors="ignore").splitlines():
                brain.remember(line, embed_scene=False)
    exp = brain_dir / "experience.jsonl"
    if exp.exists():
        for line in exp.read_text(encoding="utf-8", errors="ignore").splitlines():
            line = line.strip()
            if not line:
                continue
            source, text = "user", line
            if line.startswith("{"):
                try:
                    obj = json.loads(line)
                    text = obj.get("text", "")
                    source = obj.get("source", "user")
                except Exception:
                    pass
            brain.remember(text, source=source, embed_scene=False)
    brain.load_scenes(brain_dir / "scenes.json")
    brain.load_seeds(brain_dir / "seeds.json")
    return brain


if __name__ == "__main__":
    brain_dir = Path("outputs/voice-companion/brain")
    b = grow(brain_dir)
    print(f"经验大脑已生长：{len(b.ideas)} 个念头，{len(b.edges)} 条连接")
    for q in ("咖啡", "小满", "声音", "妈妈", "长大"):
        print(f"\n当它想到「{q}」，脑内亮起：")
        for idea, a in b.think(q):
            print(f"   {idea}  ({a})")
