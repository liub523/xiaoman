"""声音与意思的桥：让“听到的声音”成为“记忆”的载体。

以前声音只进耳朵（声纹），意思只进大脑（文字），两条路不连通。
这个模块把每一段人声的“声音形状”和它“承载的意思”绑在一起：
下次再听到相似的声音，那段意思会自己浮现——不靠文字，靠声音。
"""
import json
import time
from pathlib import Path

import numpy as np


def voice_fingerprint(fp) -> np.ndarray | None:
    """把一段 mel 声纹（若干段 48 维向量）压成一个代表“这声音长什么样”的向量。"""
    if not fp:
        return None
    v = np.asarray(fp, dtype=np.float32)
    if v.ndim != 2:
        return None
    v = v.mean(0)
    n = np.linalg.norm(v)
    if n < 1e-9:
        return None
    return (v / n).astype(np.float32)


class VoiceMeaningIndex:
    """声音 -> 意思 的联想索引。"""

    def __init__(self):
        self.items: list[dict] = []  # {"fp": [...], "text": ..., "source": ..., "ts": ...}

    def add(self, fp, text: str, source: str = "user") -> None:
        v = voice_fingerprint(fp)
        if v is None or not text or not text.strip():
            return
        text = text.strip()
        for it in self.items:
            if it.get("text") == text:
                return
        self.items.append({
            "fp": [float(x) for x in v],
            "text": text,
            "source": source,
            "ts": time.strftime("%Y-%m-%d %H:%M"),
        })
        if len(self.items) > 400:
            self.items = self.items[-400:]

    def recall(self, fp, k: int = 3, threshold: float = 0.82):
        v = voice_fingerprint(fp)
        if v is None:
            return []
        scored = []
        for it in self.items:
            sim = float(np.dot(v, np.asarray(it["fp"], dtype=np.float32)))
            if sim >= threshold:
                scored.append((sim, it["source"], it["text"]))
        scored.sort(key=lambda x: -x[0])
        return scored[:k]

    def save(self, path: Path) -> None:
        path.write_text(json.dumps({"items": self.items}, ensure_ascii=False), encoding="utf-8")

    def load(self, path: Path) -> None:
        if not path.exists():
            return
        try:
            self.items = json.loads(path.read_text(encoding="utf-8")).get("items", [])
        except Exception:
            self.items = []


if __name__ == "__main__":
    # 快速自检：同一段声音能召回它绑定的意思
    idx = VoiceMeaningIndex()
    fp = [[float(i) for i in range(48)] for _ in range(8)]
    idx.add(fp, "我爱听这首歌")
    print("recall:", idx.recall(fp))
