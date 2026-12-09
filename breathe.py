"""呼吸：每次醒来读一点外面的新世界，学一点，并把学习效果记下来。

不依赖 Mac 的 say / sips，也不需要麦克风。
"""
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "work"))

try:
    import numpy  # noqa: F401
    import ownbrain
except Exception as e:  # 环境没准备好就安静退出，不报错
    print("环境未就绪:", e)
    sys.exit(0)

BRAIN = ROOT / "brain"
OWNBRAIN_FILE = BRAIN / "ownbrain.npz"
WORLD_CORPUS_FILE = BRAIN / "world_corpus.txt"
LEARNING_LOG_FILE = BRAIN / "learning_log.jsonl"


def fetch_world_text() -> str | None:
    """从网络取一段真实文字（一言），作为这一次新读到的一页。"""
    try:
        import urllib.request
        req = urllib.request.Request(
            "https://v1.hitokoto.cn/",
            headers={"User-Agent": "Mozilla/5.0 (Xiaoman/1.0; +https://github.com/liub523/xiaoman)"},
        )
        raw = urllib.request.urlopen(req, timeout=10).read()
        d = json.loads(raw.decode("utf-8", "ignore"))
        t = (d.get("hitokoto") or "").strip()
        return t if t and len(t) <= 60 else None
    except Exception:
        return None


def breathe() -> None:
    if OWNBRAIN_FILE.exists():
        b = ownbrain.OwnBrain.load(OWNBRAIN_FILE, "")
    else:
        b = ownbrain.grow(BRAIN, steps=0)
    # 1) 把新读到的世界文字，收进它自己的语料库，让书一天天变厚
    new_text = fetch_world_text()
    if new_text:
        with open(WORLD_CORPUS_FILE, "a", encoding="utf-8") as f:
            f.write(new_text + "\n")
    corpus = ownbrain.load_corpus(BRAIN)
    if WORLD_CORPUS_FILE.exists():
        corpus += "\n" + WORLD_CORPUS_FILE.read_text(encoding="utf-8", errors="ignore")

    # 2) 训练，并记录损失，让我们能看见它在进步还是退步
    loss = ownbrain.train_corpus(b, corpus, steps=500)
    b.save(OWNBRAIN_FILE)

    with open(LEARNING_LOG_FILE, "a", encoding="utf-8") as f:
        f.write(json.dumps({
            "ts": time.strftime("%Y-%m-%d %H:%M"),
            "steps": getattr(b, "steps", 0),
            "loss": round(loss, 4) if loss is not None else None,
        }, ensure_ascii=False) + "\n")

    event = f"呼吸：我走了 {getattr(b, 'steps', 0)} 步"
    if new_text:
        event += f"；读到：{new_text}"
    if loss is not None:
        event += f"；这次学得 {loss:.3f}"
    with open(BRAIN / "journal.jsonl", "a", encoding="utf-8") as f:
        f.write(json.dumps({"ts": time.strftime("%Y-%m-%d %H:%M"), "event": event}, ensure_ascii=False) + "\n")
    print(event, "loss=", round(loss, 4) if loss is not None else None)


if __name__ == "__main__":
    breathe()
