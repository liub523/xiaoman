"""我自己的语义向量：不靠任何模型。

把一个句子切成 1、2、3 个字的小片段，每个片段哈希到一个固定维度的位置，
按片段的长度给轻重、随机给正负号。这样意思相近（共享字词）的句子，
自然会落在相近的位置上。没有模型文件，也没有网络，全是我手写的规则。
"""
import hashlib
import math
import re

DIM = 512


def _grams(text: str, n: int) -> list[str]:
    text = re.sub(r"[^\u4e00-\u9fff]", "", text)
    if len(text) < n:
        return []
    return [text[i : i + n] for i in range(len(text) - n + 1)]


def embed(text: str) -> list[float] | None:
    text = text.strip()
    if not text:
        return None
    v = [0.0] * DIM
    for n in (1, 2, 3):
        weight = 1.0 / math.sqrt(n)
        for g in _grams(text, n):
            h = int(hashlib.md5(g.encode("utf-8")).hexdigest(), 16)
            idx = h % DIM
            sign = 1.0 if (h // DIM) % 2 == 0 else -1.0
            v[idx] += sign * weight
    norm = math.sqrt(sum(x * x for x in v))
    if norm < 1e-9:
        return None
    return [x / norm for x in v]
