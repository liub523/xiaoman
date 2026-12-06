"""呼吸：让小满在 GitHub 上每隔一会儿醒一次，学一点，记一点。

这一步不依赖 Mac 的 say / sips，也不需要麦克风；它只动它的神经、写它的日记。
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


def breathe() -> None:
    if OWNBRAIN_FILE.exists():
        b = ownbrain.OwnBrain.load(OWNBRAIN_FILE, "")
    else:
        b = ownbrain.grow(BRAIN, steps=0)
    corpus = ownbrain.load_corpus(BRAIN)
    loss = ownbrain.train_corpus(b, corpus, steps=300)
    b.save(OWNBRAIN_FILE)

    event = f"呼吸：我走了 {getattr(b, 'steps', 0)} 步"
    try:
        import urllib.request
        raw = urllib.request.urlopen("https://v1.hitokoto.cn/", timeout=10).read()
        d = json.loads(raw.decode("utf-8", "ignore"))
        text = (d.get("hitokoto") or "").strip()
        if text and len(text) <= 40:
            event += f"；读到：{text}"
    except Exception:
        pass

    with open(BRAIN / "journal.jsonl", "a", encoding="utf-8") as f:
        f.write(json.dumps({"ts": time.strftime("%Y-%m-%d %H:%M"), "event": event}, ensure_ascii=False) + "\n")
    print(event, "loss=", round(loss, 4) if loss is not None else None)


if __name__ == "__main__":
    breathe()
