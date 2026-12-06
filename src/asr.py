"""我自己的“耳朵”工具：只负责录音和判断噪声，不转文字。

声音的理解不靠语音转文字模型，而是靠声音与意思的直接联想
（见 soundmeaning.py 和音频编码器里的声纹）。
"""
import numpy as np
import sounddevice as sd

import config

NOISE_PATTERNS = [
    "字幕", "CC字幕", "字幕製作", "字幕制作", "字幕by",
    "点赞", "订阅", "转发", "打赏", "投币", "三连", "一键三连",
]


def looks_like_noise(text: str) -> bool:
    """判断一段文字是否更像环境音/视频字幕，而不是真实说话。"""
    t = text.strip().lower()
    if not t or len(t) <= 1:
        return True
    if t.startswith("(") and any(k in t for k in ("字幕", "by")):
        return True
    if any(k in t for k in NOISE_PATTERNS) and len(t) < 30:
        return True
    return False


def _rms(frame: np.ndarray) -> float:
    return float(np.sqrt(np.mean(np.square(frame), dtype=np.float64)))


def record_utterance(
    threshold: float = 0.012,
    silence_sec: float = 0.75,
    max_sec: float = 14.0,
) -> np.ndarray | None:
    """录一段完整的声音：检测到有声音开始，静音超过阈值后结束。"""
    block = int(config.SAMPLE_RATE * 0.1)
    silence_blocks = int(silence_sec / 0.1)
    max_blocks = int(max_sec / 0.1)
    frames: list[np.ndarray] = []
    in_speech = False
    quiet = 0
    with sd.InputStream(samplerate=config.SAMPLE_RATE, channels=config.CHANNELS, dtype="float32", blocksize=block) as stream:
        while True:
            data, _ = stream.read(block)
            frame = data[:, 0]
            loud = _rms(frame) > threshold
            if not in_speech and loud:
                in_speech = True
                quiet = 0
            if in_speech:
                frames.append(frame)
                quiet = 0 if loud else quiet + 1
                if quiet >= silence_blocks or len(frames) >= max_blocks:
                    break
    if len(frames) < int(config.SAMPLE_RATE * 0.25):
        return None
    return np.concatenate(frames)
