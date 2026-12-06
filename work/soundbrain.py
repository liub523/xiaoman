"""声音大脑：不经过文字，直接从声音本身学习。

它吃进去的是声纹（chroma 时序，[T, 12]），学会的是声音的“纹理该怎么流”：
前一个声音状态之后，下一个状态通常往哪里走。没有字、没有词、没有转写。
音乐和说话声都是同样的数字流，它学的是声音自己的规律。
"""
from pathlib import Path

import numpy as np


class SoundBrain:
    """一个从零写的小型循环神经网络：输入是声音纹理，输出是下一帧声音纹理。"""

    def __init__(self, input_dim: int = 12, hidden: int = 40, seed: int = 7):
        rng = np.random.default_rng(seed)
        self.din = input_dim
        self.h = hidden
        self.Wxh = rng.standard_normal((hidden, input_dim)) * 0.12
        self.Whh = rng.standard_normal((hidden, hidden)) * 0.12
        self.Why = rng.standard_normal((input_dim, hidden)) * 0.12
        self.bh = np.zeros(hidden)
        self.by = np.zeros(input_dim)
        self.steps = 0
        self.loss_history: list[float] = []

    def forward(self, x: np.ndarray):
        """x: [T, din] -> 返回 (预测 ys, 隐状态 hs)。ys[t] 预测 x[t+1]。"""
        T = x.shape[0]
        hs = np.empty((T, self.h))
        ys = np.empty((T, self.din))
        h = np.zeros(self.h)
        for t in range(T):
            h = np.tanh(self.Wxh @ x[t] + self.Whh @ h + self.bh)
            hs[t] = h
            ys[t] = self.Why @ h + self.by
        return ys, hs

    def train_sequence(self, x: np.ndarray, lr: float = 0.02, steps: int = 2):
        """在一段声音纹理上反向传播几步，学会预测下一帧。返回平均损失。"""
        T = x.shape[0]
        if T < 3:
            return None
        losses = []
        for _ in range(steps):
            ys, hs = self.forward(x)
            loss = 0.0
            for t in range(T - 1):
                d = ys[t] - x[t + 1]
                loss += float(d @ d)
            loss = loss / (T - 1)

            dWxh = np.zeros_like(self.Wxh)
            dWhh = np.zeros_like(self.Whh)
            dWhy = np.zeros_like(self.Why)
            dbh = np.zeros_like(self.bh)
            dby = np.zeros_like(self.by)
            dh_next = np.zeros(self.h)
            for t in reversed(range(T - 1)):
                dy = 2.0 * (ys[t] - x[t + 1]) / self.din
                dWhy += np.outer(dy, hs[t])
                dby += dy
                dh = self.Why.T @ dy + dh_next
                dh_raw = (1.0 - hs[t] ** 2) * dh
                dbh += dh_raw
                if t > 0:
                    dWxh += np.outer(dh_raw, x[t])
                    dWhh += np.outer(dh_raw, hs[t - 1])
                dh_next = self.Whh.T @ dh_raw

            for d in (dWxh, dWhh, dWhy, dbh, dby):
                np.clip(d, -5.0, 5.0, out=d)
            self.Wxh -= lr * dWxh
            self.Whh -= lr * dWhh
            self.Why -= lr * dWhy
            self.bh -= lr * dbh
            self.by -= lr * dby
            losses.append(float(loss))

        self.steps += steps
        self.loss_history = (self.loss_history + losses)[-200:]
        return float(sum(losses) / len(losses))

    def predict_next(self, x_last: np.ndarray):
        """给定当前声音纹理，说出它“预感”的下一帧。"""
        h = np.tanh(self.Wxh @ x_last + self.bh)
        return self.Why @ h + self.by

    def save(self, path: Path) -> None:
        np.savez(
            path,
            Wxh=self.Wxh, Whh=self.Whh, Why=self.Why, bh=self.bh, by=self.by,
            din=self.din, hidden=self.h,
            steps=self.steps,
        )

    @staticmethod
    def load(path: Path):
        z = np.load(path, allow_pickle=False)
        b = SoundBrain(int(z["din"]), int(z["hidden"]))
        b.Wxh = z["Wxh"]; b.Whh = z["Whh"]; b.Why = z["Why"]
        b.bh = z["bh"]; b.by = z["by"]
        b.steps = int(z["steps"])
        b.loss_history = []
        return b


def learn_fingerprint(brain: SoundBrain, fp, lr: float = 0.02, steps: int = 2):
    """把一段 chroma 声纹（list of 12-d vectors）喂给声音大脑。"""
    if fp is None or len(fp) < 3:
        return None
    x = np.asarray(fp, dtype=np.float32)
    if x.ndim != 2 or x.shape[1] != brain.din:
        return None
    return brain.train_sequence(x, lr=lr, steps=steps)


if __name__ == "__main__":
    import argparse

    ap = argparse.ArgumentParser()
    ap.add_argument("--seed-brain", default="outputs/voice-companion/brain/soundbrain.npz")
    args = ap.parse_args()

    p = Path(args.seed_brain)
    b = SoundBrain() if not p.exists() else SoundBrain.load(p)
    # 先给一点“静默”纹理，让它在没有外界声音时也有一个可依靠的起点
    silence = np.zeros((8, 12), dtype=np.float32)
    print("静默纹理损失:", learn_fingerprint(b, silence))
    b.save(p)
    print("声音大脑已就绪，步数:", b.steps)
