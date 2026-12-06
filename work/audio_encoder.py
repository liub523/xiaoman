"""亲手实现并运行 Qwen2-Audio 的声音编码器（不依赖 llama.cpp 的 mtmd）。
路径：WAV -> log-mel -> conv1/conv2 -> 32 层 Transformer -> layer_norm -> 投影(1280->4096)。"""
import struct
import wave
from pathlib import Path

import numpy as np

_cache = {}
ROOT = Path(__file__).resolve().parent.parent  # api/
MMPROJ = ROOT / "work" / "models" / "qwen2-audio-projector.gguf"

SR = 16000
N_FFT = 400
HOP = 160
N_MELS = 128
D_MODEL = 1280
N_HEADS = 20
N_LAYERS = 32


def _skip_value(f, t):
    if t == 8:
        l = struct.unpack("<Q", f.read(8))[0]
        f.read(l)
    elif t in (0, 1, 7):
        f.read(1)
    elif t in (2, 3):
        f.read(2)
    elif t in (4, 5, 6):
        f.read(4)
    elif t == 9:
        vt = struct.unpack("<I", f.read(4))[0]
        n = struct.unpack("<Q", f.read(8))[0]
        for _ in range(n):
            _skip_value(f, vt)
    elif t in (10, 11, 12):
        f.read(8)


def load_gguf(path):
    f = open(path, "rb")
    f.read(4)
    f.read(4)
    n_t = struct.unpack("<Q", f.read(8))[0]
    n_kv = struct.unpack("<Q", f.read(8))[0]
    for _ in range(n_kv):
        kl = struct.unpack("<Q", f.read(8))[0]
        f.read(kl)
        t = struct.unpack("<I", f.read(4))[0]
        _skip_value(f, t)
    infos = []
    for _ in range(n_t):
        nl = struct.unpack("<Q", f.read(8))[0]
        name = f.read(nl).decode("utf-8", "ignore")
        nd = struct.unpack("<I", f.read(4))[0]
        dims = [struct.unpack("<Q", f.read(8))[0] for _ in range(nd)]
        dtype = struct.unpack("<I", f.read(4))[0]
        offset = struct.unpack("<Q", f.read(8))[0]
        infos.append((name, dims, dtype, offset))
    data_start = f.tell()
    base = (data_start + 31) // 32 * 32  # GGUF 张量数据按 32 字节对齐
    print("    [loader] data_start =", data_start, "对齐后 base =", base, "张量数 =", n_t)
    tensors = {}
    for name, dims, dtype, offset in infos:
        pos = base + offset
        n = 1
        for d in dims:
            n *= d
        f.seek(pos)
        raw = f.read(n * (2 if dtype == 1 else 4))
        if dtype == 1:
            arr = np.frombuffer(raw, dtype=np.float16).astype(np.float32)
        else:
            arr = np.frombuffer(raw, dtype=np.float32)
        tensors[name] = arr.reshape(dims)
    f.close()
    return tensors


def load_wav(path):
    with wave.open(path, "rb") as w:
        sr = w.getframerate()
        n = w.getnframes()
        data = w.readframes(n)
    x = np.frombuffer(data, dtype=np.int16).astype(np.float32) / 32768.0
    if sr != SR:
        idx = np.linspace(0, len(x) - 1, int(len(x) * SR / sr))
        x = np.interp(idx, np.arange(len(x)), x).astype(np.float32)
    return x


def load_wav_bytes(data: bytes) -> np.ndarray:
    import io
    with wave.open(io.BytesIO(data), "rb") as w:
        sr = w.getframerate()
        n = w.getnframes()
        raw = w.readframes(n)
    x = np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0
    if sr != SR:
        idx = np.linspace(0, len(x) - 1, int(len(x) * SR / sr))
        x = np.interp(idx, np.arange(len(x)), x).astype(np.float32)
    return x


def log_mel(x, tf):
    hop = HOP
    frames = []
    i = 0
    win = np.hanning(N_FFT).astype(np.float32)
    while i + N_FFT <= len(x):
        frames.append(x[i : i + N_FFT] * win)
        i += hop
    if not frames:
        return np.zeros((1, N_MELS), np.float32)
    spec = np.stack(frames)  # [T, n_fft]
    power = np.abs(np.fft.rfft(spec, axis=1)) ** 2  # [T, 201]
    mel_f = tf["mel_filters_data"].reshape(N_MELS, N_FFT // 2 + 1)
    mel = power @ mel_f.T
    return np.log10(np.maximum(mel, 1e-10))


def gelu(x):
    return 0.5 * x * (1 + np.tanh(np.sqrt(2 / np.pi) * (x + 0.044715 * x**3)))


def conv1d(x, W, b, stride=1, padding=1):
    # W: [Cout, Cin, K], x: [T, Cin]
    T, Cin = x.shape
    Cout, _, K = W.shape
    xp = np.pad(x, ((padding, padding), (0, 0)))
    out_len = (T + 2 * padding - K) // stride + 1
    W2 = W.reshape(Cout, -1)
    out = np.empty((out_len, Cout), np.float32)
    for t in range(out_len):
        # 窗口转置成 [Cin, K] 再展平，与 W2 的 [Cin*K] 顺序一致（PyTorch 语义）
        win = xp[t * stride : t * stride + K].T.reshape(-1)
        out[t] = W2 @ win + b
    return out


def layer_norm(x, w, b, eps=1e-5):
    mu = x.mean(-1, keepdims=True)
    var = x.var(-1, keepdims=True)
    return (x - mu) / np.sqrt(var + eps) * w + b


def forward_encoder(x, tf):
    def b(name):
        return tf[name] if name in tf else None

    mel = log_mel(x, tf)  # [T, 128]
    print("  mel:", mel.shape, "mean", float(mel.mean()), "std", float(mel.std()))
    h = conv1d(mel, tf["audio_tower.conv1.weight"].transpose(2, 1, 0), tf["audio_tower.conv1.bias"])
    print("  conv1:", h.shape, "mean", float(h.mean()), "std", float(h.std()))
    h = gelu(h)
    h = conv1d(h, tf["audio_tower.conv2.weight"].transpose(2, 1, 0), tf["audio_tower.conv2.bias"], stride=2)
    h = gelu(h)  # [T2, 1280]
    print("  conv2:", h.shape, "mean", float(h.mean()), "std", float(h.std()))
    pos = tf["audio_tower.embed_positions.weight"].T[: h.shape[0]]
    h = h + pos
    head_dim = D_MODEL // N_HEADS
    for i in range(N_LAYERS):
        p = f"audio_tower.layers.{i}."
        # attention
        ln = layer_norm(h, tf[p + "self_attn_layer_norm.weight"], tf[p + "self_attn_layer_norm.bias"])
        q_bias = b(p + "self_attn.q_proj.bias")
        k_bias = b(p + "self_attn.k_proj.bias")
        v_bias = b(p + "self_attn.v_proj.bias")
        q = ln @ tf[p + "self_attn.q_proj.weight"] + (q_bias if q_bias is not None else 0)
        k = ln @ tf[p + "self_attn.k_proj.weight"] + (k_bias if k_bias is not None else 0)
        v = ln @ tf[p + "self_attn.v_proj.weight"] + (v_bias if v_bias is not None else 0)
        T = q.shape[0]
        q = q.reshape(T, N_HEADS, head_dim).transpose(1, 0, 2)
        k = k.reshape(T, N_HEADS, head_dim).transpose(1, 0, 2)
        v = v.reshape(T, N_HEADS, head_dim).transpose(1, 0, 2)
        attn = np.matmul(q, k.transpose(0, 2, 1)) / np.sqrt(head_dim)
        attn = np.exp(attn - attn.max(-1, keepdims=True))
        attn = attn / attn.sum(-1, keepdims=True)
        out = np.matmul(attn, v).transpose(1, 0, 2).reshape(T, D_MODEL)
        out_bias = b(p + "self_attn.out_proj.bias")
        h = h + (out @ tf[p + "self_attn.out_proj.weight"] + (out_bias if out_bias is not None else 0))
        # mlp
        ln2 = layer_norm(h, tf[p + "final_layer_norm.weight"], tf[p + "final_layer_norm.bias"])
        mlp = gelu(ln2 @ tf[p + "fc1.weight"] + tf[p + "fc1.bias"])
        h = h + (mlp @ tf[p + "fc2.weight"] + tf[p + "fc2.bias"])
    h = layer_norm(h, tf["audio_tower.layer_norm.weight"], tf["audio_tower.layer_norm.bias"])
    return h


def fingerprint(data: bytes) -> np.ndarray | None:
    """我的耳朵：把一段声音变成 4096 维的‘声纹’。"""
    try:
        v = _embeddings(data).mean(0)
        return v / (np.linalg.norm(v) + 1e-9)
    except Exception:
        return None


def fingerprint_segments(data: bytes, n: int = 8) -> list[np.ndarray] | None:
    """更细的耳朵：把声音切成 n 段，每段一个声纹，用于分辨不同的旋律。"""
    try:
        emb = _embeddings(data)
        T = emb.shape[0]
        if T < 1:
            return None
        n = min(n, T)
        out = []
        for i in range(n):
            s = emb[i * T // n : max(i * T // n + 1, (i + 1) * T // n)].mean(0)
            out.append(s / (np.linalg.norm(s) + 1e-9))
        return out
    except Exception:
        return None


def _embeddings(data: bytes) -> np.ndarray:
    if "tf" not in _cache:
        _cache["tf"] = load_gguf(str(MMPROJ))
    tf = _cache["tf"]
    x = load_wav_bytes(data)
    feats = forward_encoder(x, tf)
    return feats @ tf["multi_modal_projector.linear.weight"] + tf["multi_modal_projector.linear.bias"]


def _mel_filterbank(sr, n_mels, n_bins, n_fft):
    """标准梅尔三角滤波器组（自己算，结果可验证）。"""
    def hz2mel(f):
        return 2595.0 * np.log10(1.0 + f / 700.0)
    def mel2hz(m):
        return 700.0 * (10.0 ** (m / 2595.0) - 1.0)
    mels = np.linspace(hz2mel(0), hz2mel(sr / 2), n_mels + 2)
    hz = mel2hz(mels)
    bins = np.floor((n_fft + 1) * hz / sr).astype(int)
    fb = np.zeros((n_mels, n_bins))
    for m in range(n_mels):
        lo, mid, hi = bins[m], bins[m + 1], bins[m + 2]
        if mid > lo:
            fb[m, lo:mid] = (np.arange(lo, mid) - lo) / (mid - lo)
        if hi > mid:
            fb[m, mid:hi] = (hi - np.arange(mid, hi)) / (hi - mid)
    return fb


def simple_fingerprint(data: bytes, n_seg: int = 8, n_mels: int = 48) -> list[np.ndarray] | None:
    """可靠的耳朵：用对数梅尔谱做声纹（不依赖有 bug 的编码器）。"""
    try:
        x = load_wav_bytes(data)
        win = int(0.025 * SR)
        hop = int(0.010 * SR)
        frames = []
        for i in range(0, len(x) - win, hop):
            frames.append(np.abs(np.fft.rfft(x[i : i + win] * np.hanning(win), n=512)) ** 2)
        if not frames:
            return None
        S = np.asarray(frames, dtype=np.float32)  # [T, 257]
        fb = _mel_filterbank(SR, n_mels, S.shape[1], 512)
        mel = np.log(np.maximum(S @ fb.T, 1e-8))  # [T, n_mels]
        T = mel.shape[0]
        n_seg = min(n_seg, T)
        out = []
        for i in range(n_seg):
            v = mel[i * T // n_seg : max(i * T // n_seg + 1, (i + 1) * T // n_seg)].mean(0)
            out.append(v / (np.linalg.norm(v) + 1e-9))
        return out
    except Exception:
        return None


def chroma_fingerprint(data: bytes, n_seg: int = 8) -> list[np.ndarray] | None:
    """按音高内容（12 个音级）做声纹，能真正分辨不同的旋律。"""
    try:
        x = load_wav_bytes(data)
        win, hop = 400, 160
        frames = []
        for i in range(0, len(x) - win, hop):
            frames.append(np.abs(np.fft.rfft(x[i : i + win] * np.hanning(win), n=1024)) ** 2)
        if not frames:
            return None
        S = np.asarray(frames, dtype=np.float64)  # [T, 513]
        freqs = np.fft.rfftfreq(1024, 1.0 / SR)
        chroma = np.zeros((S.shape[0], 12), dtype=np.float64)
        for i, f in enumerate(freqs):
            if f > 40:
                c = int(round(69 + 12 * np.log2(f / 440.0))) % 12
                chroma[:, c] += S[:, i]
        chroma = chroma / (chroma.sum(1, keepdims=True) + 1e-8)
        T = chroma.shape[0]
        n_seg = min(n_seg, T)
        out = []
        for i in range(n_seg):
            v = chroma[i * T // n_seg : max(i * T // n_seg + 1, (i + 1) * T // n_seg)].mean(0)
            out.append((v / (np.linalg.norm(v) + 1e-9)).astype(np.float32))
        return out
    except Exception:
        return None


if __name__ == "__main__":
    import sys
    tf = load_gguf(str(MMPROJ))
    print("已加载张量数:", len(tf))
    x = load_wav(sys.argv[1] if len(sys.argv) > 1 else "/tmp/q2.wav")
    feats = forward_encoder(x, tf)
    print("编码器输出特征:", feats.shape, "dtype", feats.dtype)
    print("均值/标准差:", float(feats.mean()), float(feats.std()))
    # 投影到大脑词汇空间 4096 维
    proj = tf["multi_modal_projector.linear.weight"]  # [1280, 4096]
    bias = tf["multi_modal_projector.linear.bias"]
    emb = feats @ proj + bias
    print("投影后（大脑词汇空间）:", emb.shape)
    print("投影均值/标准差:", float(emb.mean()), float(emb.std()))
