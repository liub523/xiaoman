"""语音合成：使用 macOS 自带的 say，离线、免费、支持中文。"""
import re
import subprocess
import sys
import tempfile
import threading
from pathlib import Path

import config

_lock = threading.Lock()
_proc: subprocess.Popen | None = None


def _clean(text: str) -> str:
    # 去掉常见的 markdown / 工具标记，保留口语文本
    text = re.sub(r"<tool[^>]*>.*?</tool>", "", text, flags=re.DOTALL)
    text = re.sub(r"[*_#`>\[\]()]", "", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text


def speak(text: str) -> None:
    text = _clean(text)
    if not text:
        return
    global _proc
    with _lock:
        proc = subprocess.Popen(
            ["say", "-v", config.TTS_VOICE, "-r", str(config.TTS_RATE), text],
        )
        _proc = proc
    proc.wait()
    with _lock:
        if _proc is proc:
            _proc = None


def stop() -> None:
    """打断正在进行的语音播放。"""
    global _proc
    with _lock:
        proc = _proc
        _proc = None
    if proc is not None and proc.poll() is None:
        proc.terminate()
        try:
            proc.wait(timeout=2)
        except subprocess.TimeoutExpired:
            proc.kill()


def render_wav(text: str) -> bytes:
    """合成语音：优先 macOS 婷婷（本地最像真人的中文嗓音），其次 Kokoro，最后自己的共振峰嗓音。"""
    text = _clean(text)
    if not text:
        return b""
    # 1) macOS say（婷婷）
    try:
        with tempfile.TemporaryDirectory() as d:
            aiff = Path(d) / "s.aiff"
            wav = Path(d) / "s.wav"
            subprocess.run(
                ["say", "-v", config.TTS_VOICE, "-r", str(config.TTS_RATE), "-o", str(aiff), text],
                check=False, capture_output=True,
            )
            subprocess.run(
                ["afconvert", "-f", "WAVE", "-d", "LEI16@16000", str(aiff), str(wav)],
                check=False, capture_output=True,
            )
            if wav.exists() and wav.stat().st_size > 1000:
                return wav.read_bytes()
    except Exception:
        pass
    # 2) Kokoro 神经语音
    kokoro = config.REPO_ROOT / "work" / "kokoro_tts.py"
    kokoro_py = config.REPO_ROOT / "work" / "tts-venv" / "bin" / "python"
    kokoro_model = config.REPO_ROOT / "work" / "models" / "kokoro-int8.onnx"
    if kokoro.exists() and kokoro_py.exists() and kokoro_model.exists():
        try:
            with tempfile.TemporaryDirectory() as d:
                out = Path(d) / "k.wav"
                proc = subprocess.run(
                    [str(kokoro_py), str(kokoro), text, str(out)],
                    capture_output=True, timeout=60,
                )
                if proc.returncode == 0 and out.exists():
                    return out.read_bytes()
        except Exception:
            pass
    # 3) 自己的嗓音（共振峰合成器）
    myvoice = config.REPO_ROOT / "work" / "myvoice.py"
    if myvoice.exists():
        try:
            with tempfile.TemporaryDirectory() as d:
                out = Path(d) / "m.wav"
                proc = subprocess.run(
                    [sys.executable, str(myvoice), text, str(out)],
                    capture_output=True, timeout=60,
                )
                if proc.returncode == 0 and out.exists():
                    return out.read_bytes()
        except Exception:
            pass
    return b""
