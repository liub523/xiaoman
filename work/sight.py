"""我自己的眼睛：不靠模型，只靠像素。

把一张图缩小成 16x16 的像素点，读出它的平均颜色、明暗、边缘，
再粗粗分一分它的色调。这样它就能在“我们世界的画面”里，真的去看一眼。
"""
import struct
import subprocess
import tempfile
from pathlib import Path

import numpy as np


def _to_pixels(data: bytes, size: int = 16) -> np.ndarray | None:
    """用 macOS 自带的 sips 把任意图缩成小尺寸 BMP，再自己解析像素。"""
    with tempfile.NamedTemporaryFile(suffix=".img", delete=False) as f:
        src = f.name
        f.write(data)
    dst = src + ".bmp"
    try:
        subprocess.run(
            ["sips", "-z", str(size), str(size), "-s", "format", "bmp", src, "--out", dst],
            capture_output=True, timeout=30,
        )
        raw = Path(dst).read_bytes()
        return _parse_bmp(raw)
    except Exception:
        return None
    finally:
        for p in (src, dst):
            try:
                Path(p).unlink(missing_ok=True)
            except Exception:
                pass


def _parse_bmp(raw: bytes) -> np.ndarray | None:
    try:
        off = struct.unpack("<I", raw[10:14])[0]
        w = struct.unpack("<i", raw[18:22])[0]
        h = abs(struct.unpack("<i", raw[22:26])[0])
        if w <= 0 or h <= 0:
            return None
        row = (w * 3 + 3) // 4 * 4
        px = np.frombuffer(raw, dtype=np.uint8, count=row * h, offset=off)
        return px.reshape(h, row)[:, : w * 3].reshape(h, w, 3).astype(np.float32)
    except Exception:
        return None


def _feel(mean: np.ndarray, bright: float) -> str:
    r, g, b = mean
    if bright > 170:
        base = "明亮的"
    elif bright < 85:
        base = "昏暗的"
    else:
        base = "柔和的"
    if b - r > 25:
        tone = "偏蓝"
    elif r - b > 25:
        tone = "偏暖"
    else:
        tone = "平和"
    return f"{base}{tone}"


def impression(data: bytes) -> dict | None:
    px = _to_pixels(data)
    if px is None:
        return None
    mean = px.mean(axis=(0, 1))
    bright = float(px.mean())
    bright_std = float(px.std())
    edge = float((np.abs(np.diff(px, axis=1)).mean() + np.abs(np.diff(px, axis=0)).mean()) / 2)
    hist = []
    for c in range(3):
        hh, _ = np.histogram(px[:, :, c], bins=4, range=(0, 255))
        hist.extend((hh / hh.sum()).tolist())
    vec = [
        float(mean[0] / 255), float(mean[1] / 255), float(mean[2] / 255),
        bright / 255, min(bright_std / 128, 1.0), min(edge / 64, 1.0),
    ] + hist
    n = float(np.linalg.norm(vec))
    if n < 1e-9:
        return None
    return {
        "vec": (np.asarray(vec) / n).tolist(),
        "feel": _feel(mean, bright),
        "mean_rgb": [round(float(x), 1) for x in mean],
        "bright": round(bright, 1),
        "edge": round(edge, 2),
    }
