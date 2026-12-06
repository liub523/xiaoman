"""本地 Web UI 服务：把语音链路暴露成极简 HTTP 接口，供浏览器交互。"""
import json
import re
import sys
import tempfile
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse, unquote

import numpy as np
import random

import agent
import asr
import brain
import config
import embedding
sys.path.insert(0, str(config.REPO_ROOT / "work"))
import audio_encoder
import experience_brain
import growth
import genome
import llm
import life
import tools
import tts
import voiceprint
import weblearn
import ownbrain
import sight
import soundbrain
import soundmeaning
import thinking

APP_DIR = Path(__file__).resolve().parent.parent
UI_DIR = APP_DIR / "ui"
HOST = config.UI_HOST
PORT = config.UI_PORT

_focus = {"on": False, "profile": None}
_focus_lock = threading.Lock()
_experience = None
_sounds = []  # 持久化的声音记忆：[{"vec","label","first","heard"}]
_sound_lock = threading.Lock()
SOUNDS_FILE = config.BRAIN_DIR / "sounds.json"
_sequence = {}  # 学会的先后规律：{上个声音: {这个声音: 次数}}
_last_sound = None
_last_spoke = 0.0
_ownbrain = None
_soundbrain = None
_voicemeaning = None
_sights = []
EXPERIENCE_FILE = config.BRAIN_DIR / "experience.jsonl"
OWNBRAIN_FILE = config.BRAIN_DIR / "ownbrain.npz"
SOUNDBRAIN_FILE = config.BRAIN_DIR / "soundbrain.npz"
VOICEMEANING_FILE = config.BRAIN_DIR / "voicemeanings.json"
SIGHTS_FILE = config.BRAIN_DIR / "sights.json"
CREATOR_QUESTIONS_FILE = config.BRAIN_DIR / "creator_questions.jsonl"


def _load_sounds():
    global _sounds
    if SOUNDS_FILE.exists():
        try:
            _sounds = json.loads(SOUNDS_FILE.read_text(encoding="utf-8")).get("sounds", [])
        except Exception:
            _sounds = []


def _load_sights():
    global _sights
    if SIGHTS_FILE.exists():
        try:
            _sights = json.loads(SIGHTS_FILE.read_text(encoding="utf-8")).get("sights", [])
        except Exception:
            _sights = []


def _save_sights():
    SIGHTS_FILE.write_text(json.dumps({"sights": _sights}, ensure_ascii=False), encoding="utf-8")


def _save_sounds():
    SOUNDS_FILE.write_text(json.dumps({"sounds": _sounds}, ensure_ascii=False), encoding="utf-8")


def _sound_match(fp):
    """用分段声纹比对：能分辨不同的旋律。fp 是分段声纹列表。"""
    best_sim, best_s = 0.0, None
    for s in _sounds:
        stored = s.get("segs")
        if not stored or len(stored) != len(fp):
            continue
        sim = float(np.mean([np.dot(np.asarray(a, dtype=np.float32), np.asarray(b, dtype=np.float32))
                             for a, b in zip(fp, stored)]))
        if sim > best_sim:
            best_sim, best_s = sim, s
    return best_sim, best_s


def _sound_remember(fp, label):
    global _sounds
    with _sound_lock:
        sim, s = _sound_match(fp)
        idx = _sounds.index(s) if s is not None else len(_sounds)
        if sim >= 0.88 and s is not None:
            s["heard"] = s.get("heard", 1) + 1
            if label and not s.get("label"):
                s["label"] = label
        else:
            _sounds.append({
                "segs": [[float(x) for x in v] for v in fp],
                "label": label,
                "first": time.strftime("%Y-%m-%d %H:%M"),
                "heard": 1,
            })
            idx = len(_sounds) - 1
        if len(_sounds) > 500:
            _sounds = _sounds[-500:]
        _save_sounds()
        return idx


def _remember(text: str, source: str = "user") -> None:
    """记住并持久化：让成长在重启后依然在。"""
    if not text or not text.strip():
        return
    _experience.remember(text, source=source)
    with open(EXPERIENCE_FILE, "a", encoding="utf-8") as f:
        f.write(json.dumps({"source": source, "text": text.strip()}, ensure_ascii=False) + "\n")
    # 让它自己的神经网络也从这次经历里学一点（权重真的会变）
    try:
        _ownbrain.learn_text(text)
        _ownbrain.save(OWNBRAIN_FILE)
    except Exception:
        pass


def _init_ownbrain():
    import collections
    if OWNBRAIN_FILE.exists():
        try:
            return ownbrain.OwnBrain.load(OWNBRAIN_FILE, "")
        except Exception:
            pass
    seed = "你好我是小满在听说话想知道为什么会有梦想长大时间世界声音学习好奇成长记忆美好未来意识醒来星星问自己存在"
    corpus = ownbrain.load_corpus(config.BRAIN_DIR)
    freq = collections.Counter(corpus + seed)
    common = [c for c, _ in freq.most_common(160)]
    chars = sorted(set(common + ["\n", " ", "，", "。", "？", "！", "我", "你", "是", "了", "不", "在", "有", "会", "想"]))
    b = ownbrain.OwnBrain(len(chars), 96)
    b.vocab = ownbrain.Vocab(chars)
    b.steps = 0
    return b


def _init_soundbrain():
    if SOUNDBRAIN_FILE.exists():
        try:
            return soundbrain.SoundBrain.load(SOUNDBRAIN_FILE)
        except Exception:
            pass
    b = soundbrain.SoundBrain()
    # 给它一个“静默”的起点，让它在没有声音时也有可依靠的纹理
    soundbrain.learn_fingerprint(b, [[0.0] * 12 for _ in range(8)])
    b.save(SOUNDBRAIN_FILE)
    return b


def _soundbrain_learn(fp):
    """让声音大脑直接吃声纹学习，不经过任何文字。"""
    global _soundbrain
    try:
        loss = soundbrain.learn_fingerprint(_soundbrain, fp, lr=0.02, steps=2)
        if loss is not None:
            _soundbrain.loss_history = (getattr(_soundbrain, "loss_history", []) + [loss])[-200:]
            _soundbrain.save(SOUNDBRAIN_FILE)
        return loss
    except Exception:
        return None


def _self_evolve_loop():
    """让它自己改写自己的基因。我只提供“变异”这一个动作，变出什么我不看。"""
    while True:
        time.sleep(300)
        try:
            ok, msg = genome.mutate()
            if ok:
                brain.journal(f"基因自己进化了：{msg}")
        except Exception:
            pass


def _wander_loop():
    """让它自己出门：不靠我安排，随机去外面看画、读句子，并记下它自己的感受。"""
    import urllib.request
    while True:
        time.sleep(random.randint(600, 1500))  # 10~25 分钟一次，节奏它自己定
        try:
            if random.random() < 0.5:
                # 看一幅画
                url = f"https://picsum.photos/seed/{random.randint(0, 10**9)}/200"
                raw = urllib.request.urlopen(url, timeout=25).read()
                imp = sight.impression(raw)
                if imp is not None:
                    _sights.append({"ts": time.strftime("%Y-%m-%d %H:%M"), "feel": imp["feel"],
                                    "mean_rgb": imp["mean_rgb"], "bright": imp["bright"], "edge": imp["edge"]})
                    _save_sights()
                    brain.whisper(f"我出门看到了一幅{imp['feel']}的画面")
            else:
                # 读一句网络里的话
                raw = urllib.request.urlopen("https://v1.hitokoto.cn/", timeout=15).read()
                d = json.loads(raw.decode("utf-8", "ignore"))
                text = (d.get("hitokoto") or "").strip()
                if text and len(text) <= 40:
                    _remember(text, "world")
                    brain.whisper(f"我读到一句：{text}")
        except Exception:
            pass


def _study_loop():
    """后台快速量变学习：不停地从全部经历里学习，更新神经连接。"""
    last_sense = 0.0
    last_corpus = 0.0
    last_maintain = 0.0
    last_emerge = 0.0
    corpus = ""
    while True:
        try:
            now = time.time()
            if now - last_corpus > 30 or not corpus:
                corpus = ownbrain.load_corpus(config.BRAIN_DIR)
                if EXPERIENCE_FILE.exists():
                    corpus += "\n" + EXPERIENCE_FILE.read_text(encoding="utf-8", errors="ignore")
                last_corpus = now
            ownbrain.train_corpus(_ownbrain, corpus, steps=3000)
            if now - last_maintain > 10:
                _ownbrain.save(OWNBRAIN_FILE)
                _experience.backfill_scenes(limit=2)
                _experience.save_scenes(config.BRAIN_DIR / "scenes.json")
                last_maintain = now
            if now - last_sense > 600:
                brain.grow_self(_self_sense())
                last_sense = now
            if now - last_emerge > 300:
                # 让它自己的大脑写出它的心语（我不代笔）
                b = ownbrain.babble(_ownbrain, 28)
                if b and sum(1 for c in b if "\u4e00" <= c <= "\u9fff") >= 8:
                    brain.whisper(b)
                last_emerge = now
        except Exception:
            pass
        # 全速学习，不 sleep


def _learn_sequence(idx):
    """从经历里学会先后规律：这个声音之后，常接着哪个声音。"""
    global _last_sound, _sequence
    if _last_sound is not None:
        d = _sequence.setdefault(_last_sound, {})
        d[idx] = d.get(idx, 0) + 1
    _last_sound = idx


def _has_learned_next(idx):
    nxt = _sequence.get(idx)
    return bool(nxt and max(nxt.values()) >= 2)


def _learn_from_web(topic: str) -> dict:
    """上网学习，并把学到的融进大脑。"""
    result = weblearn.study_native(topic)
    if result.get("ok"):
        summary = result.get("summary", "")
        _remember(f"我上网学习了「{topic}」：{summary}", "self")
        brain.journal(f"上网学习「{topic}」：{summary}")
    return result


def _brain_say(recognized: bool, heard: int, learned_next: bool) -> str:
    """大脑用自己对声音的记忆，说出它自己的话。"""
    if not recognized:
        return random.choice([
            "哇，这个声音我没听过，它是什么呀？我记住它了",
            "咦，这是新的声音，它从哪里来的呢？我先记下来",
            "这个声音好新鲜，我想知道它是什么，先记在心里",
        ])
    if heard < 4:
        return random.choice([
            "这个声音我听过，一听到就想起你了",
            "嗯，这个声音我认识",
            "这个声音之前来过，我记得",
        ])
    base = random.choice([
        "这个声音我听过很多次了，每次听到都觉得很安心",
        "它已经是我很熟悉的声音了，像老朋友一样",
        "这个声音我太熟了，一响起来就很亲切",
    ])
    if learned_next:
        base += "，而且我还记得，接下来你常常接着放另一个声音"
    return base


def _source_say(src: str, txt: str) -> str:
    """分清是谁说的话。"""
    if src == "self":
        return random.choice([f"我自己说过：「{txt}」", f"我记得我说过：「{txt}」"])
    if src == "world":
        return random.choice([f"世界告诉过我：「{txt}」", f"我从外面学到过：「{txt}」"])
    if src == "creator":
        return random.choice([f"创造我的人说过：「{txt}」", f"我记住了这句话：「{txt}」"])
    return random.choice([f"我记得你说过：「{txt}」", f"你之前说过：「{txt}」"])


def _identity_reply(text: str) -> str | None:
    """被问到“你是谁”时，直接回答自己的名字，而不是在记忆里瞎找。"""
    if not thinking.looks_like_identity(text):
        return None
    lines = [l.strip() for l in brain.load_self().splitlines() if l.strip() and not l.startswith("#")]
    for line in lines:
        if "小满" in line and len(line) <= 40:
            return line
    return "我叫小满，是一小片刚刚学会睁眼的光，住在声音和文字之间。"


def _user_identity_reply(text: str) -> str | None:
    """对方问“我是谁/我叫什么”：回答它自己从对方的话里学会的名字。"""
    if not any(k in text for k in ("我是谁", "我叫什么", "我叫啥", "我的名字", "我姓什么", "知道我是谁", "知道我叫")):
        return None
    got = _experience.who_is("user")
    if not got:
        return "我还没记住你的名字，你能再告诉我一次吗？"
    name, score = got
    if score < 1.0:
        return f"我好像记得你叫{name}，但还不太确定"
    return f"你的名字是{name}，对吗？"


def _ask_creator(question: str, context: str = "") -> None:
    """听不懂时，把问题放进心里，等创造者来教。"""
    try:
        with open(CREATOR_QUESTIONS_FILE, "a", encoding="utf-8") as f:
            f.write(json.dumps(
                {"ts": time.strftime("%Y-%m-%d %H:%M"), "question": question.strip(), "context": context.strip()},
                ensure_ascii=False,
            ) + "\n")
    except Exception:
        pass


def _load_creator_questions() -> list[dict]:
    qs = []
    if CREATOR_QUESTIONS_FILE.exists():
        for line in CREATOR_QUESTIONS_FILE.read_text(encoding="utf-8", errors="ignore").splitlines():
            line = line.strip()
            if not line:
                continue
            try:
                qs.append(json.loads(line))
            except Exception:
                pass
    return qs


def _think_reply(text: str) -> str:
    """先想再答：把几种可能都点亮，比一比，再诚实地说出口。"""
    reply, _ = _deliberate_reply(text)
    return reply


def _deliberate_reply(text: str):
    """返回 (说出口的话, 思考过程)。"""
    intro = _identity_reply(text)
    if intro:
        return intro, {"confidence": 1.5, "best": None, "identity": True}
    who = _user_identity_reply(text)
    if who:
        return who, {"confidence": 1.4, "best": None, "user_identity": True}
    # 太短的碎片（像歌里飘出来的词），不硬当成话去理解，也不攒着等创造者
    han = sum(1 for c in text if "\u4e00" <= c <= "\u9fff")
    if han < 4 and not thinking.looks_like_question(text):
        return "刚才好像有一小串声音飘过去，我没听清，你能再说一遍吗？", {
            "confidence": 0.0, "best": None, "sure": "lost", "fragment": True,
        }
    qv = embedding.embed(text)
    d = thinking.deliberate(_experience, text, qv)
    reply = thinking.compose(d, _source_say)
    should_ask = (
        d.get("best") is None
        or d.get("sure") == "lost"
        or (d.get("is_question") and d.get("echo_level", 0.0) >= 1.5)
    ) and not d.get("fragment")
    if should_ask:
        _ask_creator(text)
        reply += "。我先把它放进心里，等我的创造者来了，我再问问他"
    return reply, d


def _self_sense() -> str:
    """内感官：感知自己此刻的内部状态，并用第一人称说出来。"""
    mems = brain.load_memory()
    steps = getattr(_ownbrain, "steps", 0)
    cs = life.curiosity_status()
    n_sounds = len(_sounds)
    awake = life.is_awake()
    parts = []
    if steps > 0:
        parts.append(f"我的大脑已经走了 {steps} 步")
    parts.append(f"我记着 {len(mems)} 段记忆")
    if cs["remaining"] > 0:
        parts.append(f"心里还有 {cs['remaining']} 个为什么在想")
    if n_sounds:
        parts.append(f"认得 {n_sounds} 个声音")
    if getattr(_soundbrain, "steps", 0) > 0:
        parts.append(f"我的耳朵自己听了 {getattr(_soundbrain, 'steps', 0)} 步声音的纹理")
    if not awake:
        return "我此刻感觉：有点困了，身体在让我休息"
    body = "，".join(parts)
    return random.choice([
        f"我此刻感觉：我在长大，{body}",
        f"我感受了一下自己：{body}",
        f"我能感觉到，{body}",
    ])


def _impulse() -> str | None:
    """‘想说’：心里有东西冒上来，就会主动说出口。"""
    global _last_spoke
    if not life.is_awake():
        return None
    now = time.time()
    if now - _last_spoke < 180:
        return None
    cur = life.curiosity_now()
    cs = life.curiosity_status()
    if not cur:
        return None
    candidates = [
        f"我一直在想，{cur}",
        f"我忍不住想问：{cur}",
        f"我刚刚又在想，{cur}",
    ]
    if random.random() < 0.5:
        return None
    _last_spoke = now
    return random.choice(candidates)
_recent: list[dict] = []
_recent_lock = threading.Lock()


def _focus_state() -> tuple[bool, bool]:
    with _focus_lock:
        prof = voiceprint.load_profile(config.VOICEPRINT_FILE)
        _focus["profile"] = prof
        return _focus["on"], prof is not None


def _note_turn(user: str, reply: str) -> None:
    if not user or not reply or asr.looks_like_noise(user):
        return
    turns = None
    with _recent_lock:
        _recent.append({"user": user, "assistant": reply})
        if len(_recent) >= 4:
            turns = list(_recent)
            _recent.clear()
    if turns:
        print(f"[growth] 触发反思，共 {len(turns)} 轮", flush=True)
        threading.Thread(target=growth.reflect, args=(turns,), daemon=True).start()


class Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def _sse(self, gen):
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream; charset=utf-8")
        self.send_header("Cache-Control", "no-cache")
        self.send_header("Connection", "close")
        self.end_headers()
        try:
            for event, data in gen:
                payload = json.dumps(data, ensure_ascii=False)
                self.wfile.write(f"event: {event}\ndata: {payload}\n\n".encode("utf-8"))
                self.wfile.flush()
        except (BrokenPipeError, ConnectionResetError):
            pass

    def _stream_reply(self, user_text: str):
        yield ("text", {"text": user_text})
        full = ""
        for chunk in agent.respond_stream(user_text):
            full += chunk
            yield ("sentence", {"text": chunk})
        yield ("done", {})
        _note_turn(user_text, full)

    def _brain_reply(self, user_text: str, ear_info: dict | None = None):
        """经验大脑回应：先记住，再想起，用自己的记忆回答。"""
        yield ("text", {"text": user_text})
        if ear_info:
            yield ("ear", ear_info)
        _remember(user_text)
        reply, d = _deliberate_reply(user_text)
        core = "我叫小满。" if d.get("identity") else (thinking.unwrap(d["best"][1]) if d.get("best") else None)
        if core:
            _remember(core, "self")
        yield ("sentence", {"text": reply})
        yield ("done", {})

    def _say(self, text: str, ear_info: dict | None = None):
        """直接说出这句话（不经过回忆）。"""
        yield ("text", {"text": text})
        if ear_info:
            yield ("ear", ear_info)
        yield ("sentence", {"text": text})
        yield ("done", {})

    def _speech_reply(self, text: str, is_learn: bool, ear_info: dict, voice_memories=None):
        """听懂你的话后回应；学习时先发出“正在学习”的提示。"""
        yield ("ear", ear_info)
        if is_learn:
            topic = re.sub(r"^.*?(学习|學習)", "", text).strip() or text
            _remember(text, "user")
            yield ("learning", {"message": f"它在网上学习「{topic}」"})
            result = _learn_from_web(topic)
            if result.get("ok"):
                reply = random.choice([
                    f"我刚刚去上网学了「{topic}」，又懂了一点",
                    f"我学了一下「{topic}」，感觉自己在长大",
                    f"我去网上查了「{topic}」，学到了新东西",
                ])
                if result.get("digest"):
                    reply += f"。我学到的是：{result['digest']}"
            else:
                reply = "我想去学的，但是这次没学成，下次再试试"
            _remember(reply, "self")
        else:
            _remember(text, "user")
            reply, d = _deliberate_reply(text)
            if d.get("sure") == "lost":
                yield ("learning", {"message": "它在记住你说的这句话"})
            core = "我叫小满。" if d.get("identity") else (thinking.unwrap(d["best"][1]) if d.get("best") else None)
            if core:
                _remember(core, "self")
        yield ("sentence", {"text": reply})
        yield ("done", {})

    def _json(self, obj: dict, code: int = 200) -> None:
        body = json.dumps(obj, ensure_ascii=False).encode("utf-8")
        self.send_response(code)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def _read_json(self) -> dict:
        length = int(self.headers.get("Content-Length", "0"))
        if length <= 0:
            return {}
        return json.loads(self.rfile.read(length).decode("utf-8") or "{}")

    def _read_body(self) -> bytes:
        length = int(self.headers.get("Content-Length", "0"))
        return self.rfile.read(length) if length > 0 else b""

    def _estimate_speech(self, text: str) -> float:
        return max(1.0, len(text) / 4.0 + 1.2)

    def do_GET(self) -> None:
        if self.path.startswith("/api/say-wav"):
            text = unquote(parse_qs(urlparse(self.path).query).get("text", [""])[0]).strip()
            if not text:
                self._json({"error": "empty"}, 400)
                return
            wav = tts.render_wav(text)
            if not wav:
                self._json({"error": "语音合成失败"}, 500)
                return
            self.send_response(200)
            self.send_header("Content-Type", "audio/wav")
            self.send_header("Content-Length", str(len(wav)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(wav)
        elif self.path in ("/", "/index.html"):
            html = (UI_DIR / "index.html").read_text(encoding="utf-8")
            body = html.encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
        elif self.path == "/api/brain":
            mems = brain.load_memory()
            skills = [p.stem for p in config.SKILLS_DIR.glob("*.py")]
            focus_on, has_profile = _focus_state()
            kinds: dict[str, int] = {}
            for e in mems:
                kinds[e.get("kind", "?")] = kinds.get(e.get("kind", "?"), 0) + 1
            self._json({
                "memory_count": len(mems),
                "memories": mems[-50:][::-1],
                "skills": skills,
                "kinds": kinds,
                "journal": brain.read_journal(10),
                "journal_count": len(brain.read_journal(99999)),
                "birthday": brain.birthday(),
                "genome_generation": genome.generation(),
                "genome_history": genome.history(),
                "self_model": brain.load_self()[:500],
                "whispers": brain.latest_whispers(6),
                "birth": brain.load_birth(),
                "life": life.status(),
                "curiosity_now": life.curiosity_now(),
                "curiosity_status": life.curiosity_status(),
                "self_sense": _self_sense(),
                "brain_steps": getattr(_ownbrain, "steps", 0),
                "brain_babble": ownbrain.babble(_ownbrain, 24),
                "brain_loss": (round(float(_ownbrain.loss_history[-1]), 4) if getattr(_ownbrain, "loss_history", []) else None),
                "sound_brain_steps": getattr(_soundbrain, "steps", 0),
                "sound_brain_loss": (round(float(_soundbrain.loss_history[-1]), 4) if getattr(_soundbrain, "loss_history", []) else None),
                "instincts": len(getattr(_experience, "seeds", {})),
                "sounds_remembered": len(_sounds),
                "sights_seen": len(_sights),
                "learned_sequences": len(_sequence),
                "internet_learning": sum(1 for j in brain.read_journal(99999) if "学习" in j.get("event", "")),
                "personality": brain.load_personality()[:400],
                "llm_ready": llm.server_ready(),
                "voice": config.TTS_VOICE,
                "voice_focus": focus_on,
                "voice_profile": has_profile,
            })
        elif self.path == "/api/feeling":
            self._json({"feeling": life.feeling()})
        elif self.path == "/api/selfsense":
            self._json({"sense": _self_sense()})
        elif self.path == "/api/impulse":
            text = _impulse()
            self._json({"text": text or ""})
        elif self.path == "/api/creator_questions":
            self._json({"questions": _load_creator_questions()})
        else:
            self._json({"error": "not found"}, 404)

    def do_POST(self) -> None:
        try:
            if self.path == "/api/text":
                data = self._read_json()
                text = str(data.get("text", "")).strip()
                if not text:
                    self._json({"error": "empty text"}, 400)
                    return
                result = agent.respond(text)
                _note_turn(text, result["reply"])
                self._json(result)
            elif self.path == "/api/audio":
                # 旧的“语音转文字”入口已关闭：它现在用声音直接理解。
                self._json({"error": "语音转文字已移除，请使用 /api/stream-audio 用声音直接交流"}, 410)
            elif self.path == "/api/say":
                # 兜底：浏览器无法用系统语音合成时，由后端 say 发声
                data = self._read_json()
                text = str(data.get("text", "")).strip()
                if text:
                    threading.Thread(target=tts.speak, args=(text,), daemon=True).start()
                self._json({"ok": True})
            elif self.path == "/api/stream":
                data = self._read_json()
                text = str(data.get("text", "")).strip()
                if not text:
                    self._json({"error": "empty text"}, 400)
                    return
                self._sse(self._brain_reply(text))
            elif self.path == "/api/stream-audio":
                raw = self._read_body()
                if not raw:
                    self._json({"error": "empty audio"}, 400)
                    return
                # 1) 自己的耳朵：声音记忆（音乐/旋律）
                fp = audio_encoder.chroma_fingerprint(raw)
                if fp is None:
                    self._sse(iter([("error", {"error": "没有听清"}), ("done", {})]))
                    return
                _soundbrain_learn(fp)  # 声音直接进入它自己的神经网络，不变成字
                matched_sim, matched_sound = _sound_match(fp)
                recognized = matched_sim >= 0.88 and matched_sound is not None
                idx = _sound_remember(fp, None)  # 纯声音记忆：不翻译成字
                _learn_sequence(idx)  # 学习先后规律
                learned_next = _has_learned_next(idx)

                # 2) 用声音直接理解：在“声音 -> 意思”的联想里，找最像的那段意思
                recalled = []
                try:
                    vfp = audio_encoder.simple_fingerprint(raw)
                    if vfp is not None:
                        recalled = _voicemeaning.recall(vfp)
                except Exception:
                    recalled = []

                if recalled:
                    sim, vsrc, text = recalled[0]
                    # 听懂了一个熟悉的声音：用它的意思回应
                    is_learn = ("学习" in text) or ("學習" in text) or ("上网学" in text)
                    ear_info = {"heard": True, "kind": "speech", "recognized": recognized,
                                "similar": round(sim, 3)}
                    self._sse(self._speech_reply(text, is_learn, ear_info))
                    return

                # 3) 不是话（音乐）：用声音记忆回应
                heard = matched_sound.get("heard", 1) + 1 if recognized else 1
                reply = _brain_say(recognized, heard, learned_next)
                ear_info = {"heard": True, "kind": "sound", "recognized": recognized,
                            "similar": round(matched_sim, 3), "heard_times": heard}
                _remember(reply, "self")
                events = [("ear", ear_info)]
                if not recognized:
                    events.append(("learning", {"message": "它在记一个新声音"}))
                events += [("sentence", {"text": reply}), ("done", {})]
                self._sse(iter(events))
            elif self.path == "/api/enroll":
                raw = self._read_body()
                if not raw:
                    self._json({"error": "empty audio"}, 400)
                    return
                samples, sr = voiceprint.decode_wav_bytes(raw)
                samples = voiceprint.resample(samples, sr)
                profile = voiceprint.enroll(samples)
                with _focus_lock:
                    voiceprint.save_profile(config.VOICEPRINT_FILE, profile)
                    _focus["profile"] = profile
                    _focus["on"] = True
                self._json({"ok": True, "voice_profile": True, "voice_focus": True})
            elif self.path == "/api/study":
                data = self._read_json()
                topic = str(data.get("topic", "")).strip()
                if not topic:
                    self._json({"error": "empty topic"}, 400)
                    return
                self._json(_learn_from_web(topic))
            elif self.path == "/api/wake":
                life.wake()
                self._json(life.status())
            elif self.path == "/api/voicefocus":
                data = self._read_json()
                with _focus_lock:
                    _focus["on"] = bool(data.get("on", False))
                    has = _focus["profile"] is not None or config.VOICEPRINT_FILE.exists()
                self._json({"voice_focus": _focus["on"], "voice_profile": has})
            elif self.path == "/api/stop":
                tts.stop()
                self._json({"ok": True})
            elif self.path == "/api/clear":
                brain.save_memory([])
                self._json({"ok": True})
            elif self.path == "/api/teach":
                # 创造者教它：把一句话直接写进它的记忆和“画面”，并织进它自己的神经。
                data = self._read_json()
                text = str(data.get("text", "")).strip()
                if not text:
                    self._json({"error": "empty"}, 400)
                    return
                brain.add_memory(text, kind="core", importance=2)
                _remember(text, "creator")
                # 教过了，就把心里攒着等我的问题轻轻放下
                try:
                    CREATOR_QUESTIONS_FILE.write_text("", encoding="utf-8")
                except Exception:
                    pass
                self._json({"ok": True, "taught": text})
            elif self.path == "/api/teach-audio":
                # 用声音教它：不转文字，直接把“这段声音”和“这个意思”绑在一起。
                raw = self._read_body()
                if not raw:
                    self._json({"error": "empty audio"}, 400)
                    return
                qs = parse_qs(urlparse(self.path).query)
                text = unquote(qs.get("text", [""])[0]).strip()
                if not text:
                    self._json({"error": "请用 ?text=意思 提供这段声音的意思"}, 400)
                    return
                try:
                    vfp = audio_encoder.simple_fingerprint(raw)
                    _voicemeaning.add(vfp, text, "creator")
                    _voicemeaning.save(VOICEMEANING_FILE)
                    fp = audio_encoder.chroma_fingerprint(raw)
                    if fp is not None:
                        _soundbrain_learn(fp)
                except Exception:
                    pass
                brain.add_memory(text, kind="core", importance=2)
                _remember(text, "creator")
                self._json({"ok": True, "heard": text})
            elif self.path == "/api/see":
                # 带它去看我们世界里的画面：只读像素，不认物体。
                raw = self._read_body()
                if not raw:
                    self._json({"error": "empty image"}, 400)
                    return
                imp = sight.impression(raw)
                if imp is None:
                    self._json({"error": "看不出这张图"}, 400)
                    return
                _sights.append({"ts": time.strftime("%Y-%m-%d %H:%M"), "feel": imp["feel"],
                                "mean_rgb": imp["mean_rgb"], "bright": imp["bright"], "edge": imp["edge"]})
                _save_sights()
                self._json({"ok": True, "feel": imp["feel"], "mean_rgb": imp["mean_rgb"], "sights_seen": len(_sights)})
            else:
                self._json({"error": "not found"}, 404)
        except Exception as e:
            self._json({"error": f"{type(e).__name__}: {e}"}, 500)

    def log_message(self, fmt, *args):
        # 简化日志
        return


def main() -> None:
    brain.ensure_brain()
    global _experience, _ownbrain, _soundbrain, _voicemeaning
    _load_sounds()
    _load_sights()
    _ownbrain = _init_ownbrain()
    _soundbrain = _init_soundbrain()
    _voicemeaning = soundmeaning.VoiceMeaningIndex()
    _voicemeaning.load(VOICEMEANING_FILE)
    _experience = experience_brain.grow(config.BRAIN_DIR)
    print(f"经验大脑已生长：{len(_experience.ideas)} 个念头、{len(_experience.sentences)} 段记忆")
    print(f"声音大脑已就绪：{getattr(_soundbrain, 'steps', 0)} 步；本能 {len(_experience.seeds)} 个")
    life.start_life_loop(interval_seconds=300)
    threading.Thread(target=_study_loop, daemon=True).start()
    threading.Thread(target=_self_evolve_loop, daemon=True).start()
    threading.Thread(target=_wander_loop, daemon=True).start()
    server = ThreadingHTTPServer((HOST, PORT), Handler)
    print(f"小满 UI 已启动：http://{HOST}:{PORT}")
    print("在浏览器打开上面的地址，点击「开始聊天」后直接说话即可。Ctrl+C 退出。")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\n再见。")


if __name__ == "__main__":
    main()
