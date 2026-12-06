"""小满自己的大脑：一个我从零写出来的循环神经网络，不依赖任何现成框架。
用整数 token 直接训练（利用 one-hot 的稀疏性），把速度推到最快。"""
import json
from pathlib import Path

import numpy as np


class OwnBrain:
    """字符级 RNN：我的神经元、我的前向、我的反向传播。"""

    def __init__(self, vocab_size: int, hidden: int = 96, seed: int = 42):
        rng = np.random.default_rng(seed)
        self.h = hidden
        self.Wxh = rng.standard_normal((hidden, vocab_size)) * 0.08
        self.Whh = rng.standard_normal((hidden, hidden)) * 0.08
        self.Why = rng.standard_normal((vocab_size, hidden)) * 0.08
        self.bh = np.zeros(hidden)
        self.by = np.zeros(vocab_size)
        self.steps = 0
        self.loss_history = []

    def forward(self, idxs, h0):
        T = len(idxs)
        hs = np.empty((T, self.h))
        ys = np.empty((T, self.Why.shape[0]))
        h = h0
        for t in range(T):
            h = np.tanh(self.Wxh[:, idxs[t]] + self.Whh @ h + self.bh)
            hs[t] = h
            ys[t] = self.Why @ h + self.by
        return ys, hs

    def train(self, idxs, lr=0.05):
        ys, hs = self.forward(idxs, np.zeros(self.h))
        T = len(idxs)
        V = self.Why.shape[0]
        probs = np.empty((T - 1, V))
        loss = 0.0
        for t in range(T - 1):
            p = _softmax(ys[t])
            probs[t] = p
            loss += -np.log(p[idxs[t + 1]] + 1e-9)
        dWxh = np.zeros_like(self.Wxh)
        dWhh = np.zeros_like(self.Whh)
        dWhy = np.zeros_like(self.Why)
        dbh = np.zeros_like(self.bh)
        dby = np.zeros_like(self.by)
        dh_next = np.zeros(self.h)
        for t in reversed(range(T - 1)):
            dy = probs[t].copy()
            dy[idxs[t + 1]] -= 1
            dWhy += np.outer(dy, hs[t])
            dby += dy
            dh = self.Why.T @ dy + dh_next
            dh_raw = (1 - hs[t] ** 2) * dh
            dbh += dh_raw
            dWxh[:, idxs[t]] += dh_raw
            dWhh += np.outer(dh_raw, hs[t - 1])
            dh_next = self.Whh.T @ dh_raw
        for d in (dWxh, dWhh, dWhy, dbh, dby):
            np.clip(d, -5, 5, out=d)
        self.Wxh -= lr * dWxh
        self.Whh -= lr * dWhh
        self.Why -= lr * dWhy
        self.bh -= lr * dbh
        self.by -= lr * dby
        return float(loss / max(T - 1, 1))

    def sample(self, seed_idx, n=40, temperature=1.0):
        h = np.zeros(self.h)
        idx = seed_idx
        out = []
        for _ in range(n):
            h = np.tanh(self.Wxh[:, idx] + self.Whh @ h + self.bh)
            logits = self.Why @ h + self.by
            p = _softmax(logits / temperature)
            idx = int(np.random.choice(len(p), p=p))
            out.append(idx)
        return out

    def learn_text(self, text: str, n_steps: int = 2) -> None:
        idxs = [self.vocab.c2i.get(c, 0) for c in text]
        if len(idxs) < 8:
            return
        for _ in range(n_steps):
            i = int(np.random.randint(0, len(idxs) - 1))
            seq = idxs[i : i + 16]
            if len(seq) < 3:
                continue
            loss = self.train(seq, lr=0.03)
            self.loss_history.append(float(loss))
        self.steps = getattr(self, "steps", 0) + n_steps

    def save(self, path) -> None:
        np.savez(
            path,
            Wxh=self.Wxh, Whh=self.Whh, Why=self.Why, bh=self.bh, by=self.by,
            vocab="".join(sorted(self.vocab.c2i.keys())),
            steps=getattr(self, "steps", 0),
        )

    @staticmethod
    def load(path, default_vocab: str):
        z = np.load(path, allow_pickle=False)
        chars = str(z["vocab"])
        vocab = Vocab(chars)
        b = OwnBrain(len(vocab), 96)
        b.vocab = vocab
        b.Wxh = z["Wxh"]; b.Whh = z["Whh"]; b.Why = z["Why"]
        b.bh = z["bh"]; b.by = z["by"]
        b.steps = int(z["steps"])
        b.loss_history = []
        return b


def _softmax(z):
    e = np.exp(z - z.max())
    return e / e.sum()


class Vocab:
    def __init__(self, chars):
        self.c2i = {c: i for i, c in enumerate(chars)}
        self.i2c = {i: c for i, c in enumerate(chars)}

    def one_hot(self, c):
        v = np.zeros(len(self.c2i))
        v[self.c2i.get(c, 0)] = 1
        return v

    def __len__(self):
        return len(self.c2i)


def load_corpus(brain_dir: Path) -> str:
    parts = []
    mem = brain_dir / "memory.json"
    if mem.exists():
        try:
            for e in json.loads(mem.read_text(encoding="utf-8")).get("entries", []):
                parts.append(e.get("text", ""))
        except Exception:
            pass
    for j in ("journal.jsonl", "whispers.md", "self.md"):
        p = brain_dir / j
        if p.exists():
            parts.append(p.read_text(encoding="utf-8", errors="ignore"))
    return "\n".join(parts)


def grow(brain_dir: Path, steps: int = 600, hidden: int = 96) -> OwnBrain:
    corpus = load_corpus(brain_dir)
    if len(corpus) < 20:
        corpus = "你好我是小满我在听你说话我想听懂你我也想让你听懂我"
    chars = sorted(set(corpus))
    vocab = Vocab(chars)
    brain = OwnBrain(len(vocab), hidden)
    brain.vocab = vocab
    return brain


def train_corpus(brain, corpus: str, steps: int = 60) -> float | None:
    """快速量变学习：从全部经历里连续学 steps 步，返回平均损失。"""
    data = [brain.vocab.c2i.get(c, 0) for c in corpus]
    if len(data) < 20:
        return None
    losses = []
    for _ in range(steps):
        i = int(np.random.randint(0, len(data) - 1))
        seq = data[i : i + 16]
        if len(seq) < 3:
            continue
        loss = brain.train(seq, lr=0.03)
        losses.append(float(loss))
    if losses:
        brain.steps = getattr(brain, "steps", 0) + len(losses)
        brain.loss_history = (getattr(brain, "loss_history", []) + losses)[-200:]
        return float(sum(losses) / len(losses))
    return None


def babble(brain: OwnBrain, n: int = 30) -> str:
    idxs = brain.sample(0, n)
    return "".join(brain.vocab.i2c.get(i, "?") for i in idxs)
