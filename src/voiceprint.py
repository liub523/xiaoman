"""轻量声纹：用 MFCC + 马氏距离做‘只回应主人声音’的门限。
注意：这是近似方案，用于过滤背景噪音/他人声音，不是商用级声纹识别。"""
import numpy as np

SAMPLE_RATE = 16000


def decode_wav_bytes(data: bytes) -> tuple[np.ndarray, int]:
    """把 WAV 字节解码成 float32 单声道样本和采样率（仅处理 PCM16）。"""
    import io
    import wave
    with wave.open(io.BytesIO(data), "rb") as w:
        sr = w.getframerate()
        nch = w.getnchannels()
        sw = w.getsampwidth()
        raw = w.readframes(w.getnframes())
    if sw == 2:
        x = np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0
    elif sw == 1:
        x = (np.frombuffer(raw, dtype=np.uint8).astype(np.float32) - 128) / 128.0
    else:
        x = np.zeros(0, dtype=np.float32)
    if nch > 1:
        x = x.reshape(-1, nch).mean(axis=1)
    return x, sr


def resample(x: np.ndarray, sr_in: int, sr_out: int = SAMPLE_RATE) -> np.ndarray:
    if sr_in == sr_out or len(x) == 0:
        return x
    n_out = int(round(len(x) * sr_out / sr_in))
    pos = np.linspace(0, len(x) - 1, n_out)
    return np.interp(pos, np.arange(len(x)), x).astype(np.float32)


def _preemph(x: np.ndarray) -> np.ndarray:
    return np.append(x[0], x[1:] - 0.97 * x[:-1])


def _frames(x: np.ndarray, sr: int, win: float = 0.025, hop: float = 0.010) -> np.ndarray:
    fl = int(win * sr)
    fh = int(hop * sr)
    if len(x) < fl:
        # 补零到一帧
        x = np.pad(x, (0, fl - len(x)))
    n = 1 + (len(x) - fl) // fh
    idx = np.arange(fl)[None, :] + fh * np.arange(n)[:, None]
    return x[idx]


def _hamming(n: int) -> np.ndarray:
    return 0.54 - 0.46 * np.cos(2 * np.pi * np.arange(n) / max(n - 1, 1))


def _mel_filterbank(n_fft: int, sr: int, n_mels: int = 26, fmin: float = 0.0, fmax: float | None = None) -> np.ndarray:
    if fmax is None:
        fmax = sr / 2
    def hz_to_mel(f):
        return 2595.0 * np.log10(1.0 + f / 700.0)
    def mel_to_hz(m):
        return 700.0 * (10.0 ** (m / 2595.0) - 1.0)
    mels = np.linspace(hz_to_mel(fmin), hz_to_mel(fmax), n_mels + 2)
    hz = mel_to_hz(mels)
    bins = np.floor((n_fft + 1) * hz / sr).astype(int)
    fb = np.zeros((n_mels, n_fft // 2 + 1))
    for m in range(n_mels):
        lo, mid, hi = bins[m], bins[m + 1], bins[m + 2]
        if mid > lo:
            fb[m, lo:mid] = (np.arange(lo, mid) - lo) / (mid - lo)
        if hi > mid:
            fb[m, mid:hi] = (hi - np.arange(mid, hi)) / (hi - mid)
    return fb


def _mfcc(x: np.ndarray, sr: int = SAMPLE_RATE, n_mfcc: int = 13) -> np.ndarray:
    """每帧输出 13 维 MFCC + 1 维对数能量 = 14 维。"""
    x = _preemph(x)
    frames = _frames(x, sr)
    win = _hamming(frames.shape[1])
    spec = np.abs(np.fft.rfft(frames * win, n=512, axis=1)) ** 2
    fb = _mel_filterbank(512, sr)
    mel = np.log(np.maximum(spec @ fb.T, 1e-10))
    mfcc = np.zeros((mel.shape[0], n_mfcc))
    # 手写 DCT-II（归一化不重要，比较时一致即可）
    n = mel.shape[1]
    k = np.arange(n_mfcc)[:, None]
    m = np.arange(n)[None, :]
    mfcc = mel @ np.cos(np.pi * (m + 0.5) * k / n).T
    energies = (frames.astype(np.float64) ** 2).sum(axis=1)
    log_energy = np.log(np.maximum(energies, 1e-10))
    return np.hstack([mfcc, log_energy.reshape(-1, 1)]).astype(np.float32)


def _features(audio16k: np.ndarray) -> np.ndarray:
    return _mfcc(audio16k, SAMPLE_RATE)


def enroll(audio16k: np.ndarray) -> dict:
    feats = _features(audio16k)
    if len(feats) < 5:
        raise ValueError("声音太短，请至少录 3 秒")
    mu = feats.mean(axis=0)
    sigma = feats.std(axis=0) + 1e-4
    # 用本人帧的马氏距离分布定门限
    dists = _maha(feats, mu, sigma)
    threshold = float(np.percentile(dists, 80) + 1.0)
    return {"mu": mu, "sigma": sigma, "threshold": threshold}


def _maha(feats: np.ndarray, mu: np.ndarray, sigma: np.ndarray) -> np.ndarray:
    z = (feats - mu) / sigma
    return (z ** 2).mean(axis=1)


def verify(audio16k: np.ndarray, profile: dict) -> tuple[float, bool]:
    feats = _features(audio16k)
    if len(feats) == 0:
        return float("inf"), False
    d = float(_maha(feats, profile["mu"], profile["sigma"]).mean())
    return d, d <= profile["threshold"]


def save_profile(path, profile: dict) -> None:
    np.savez(path, mu=profile["mu"], sigma=profile["sigma"], threshold=np.array(profile["threshold"]))


def load_profile(path) -> dict | None:
    if not path.exists():
        return None
    z = np.load(path)
    return {"mu": z["mu"], "sigma": z["sigma"], "threshold": float(z["threshold"])}
