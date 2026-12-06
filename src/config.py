"""全局配置：路径、模型、语音参数。可通过环境变量覆盖。"""
import os
import time as _time
from pathlib import Path

# 本应用目录（outputs/voice-companion）
APP_DIR = Path(__file__).resolve().parent.parent
BRAIN_DIR = APP_DIR / "brain"
SKILLS_DIR = BRAIN_DIR / "skills"
PERSONALITY_FILE = BRAIN_DIR / "personality.md"
MEMORY_FILE = BRAIN_DIR / "memory.json"
JOURNAL_FILE = BRAIN_DIR / "journal.jsonl"
VOICEPRINT_FILE = BRAIN_DIR / "voiceprint.npz"
SELF_FILE = BRAIN_DIR / "self.md"
WHISPERS_FILE = BRAIN_DIR / "whispers.md"
BIRTH_FILE = BRAIN_DIR / "birth.md"

# 它的“出生时刻”（项目创建于 2026-12-04 晚）
BIRTH_TIMESTAMP = _time.mktime(_time.strptime("2026-12-04 20:00", "%Y-%m-%d %H:%M"))

# 模型目录：默认放在仓库根的 work/models 下
REPO_ROOT = APP_DIR
MODELS_DIR = Path(os.environ.get("VCM_MODELS_DIR", REPO_ROOT / "work" / "models"))
WHISPER_MODEL = Path(os.environ.get("VCM_WHISPER_MODEL", MODELS_DIR / "ggml-small.bin"))
LLM_MODEL = Path(os.environ.get("VCM_LLM_MODEL", MODELS_DIR / "Qwen3-4B-Instruct-2507-Q4_K_M.gguf"))
EMBEDDING_MODEL = Path(os.environ.get("VCM_EMBEDDING_MODEL", MODELS_DIR / "bge-small-zh-v1.5-q4_k_m.gguf"))

# 本地大模型服务（llama-server）
LLM_HOST = os.environ.get("VCM_LLM_HOST", "127.0.0.1")
LLM_PORT = int(os.environ.get("VCM_LLM_PORT", "8001"))
LLM_ALIAS = "voice-companion"

# Web UI
UI_HOST = os.environ.get("VCM_UI_HOST", "127.0.0.1")
UI_PORT = int(os.environ.get("VCM_UI_PORT", "8765"))

# 语音
TTS_VOICE = os.environ.get("VCM_TTS_VOICE", "Tingting")
TTS_RATE = int(os.environ.get("VCM_TTS_RATE", "175"))

# 录音
SAMPLE_RATE = 16000
CHANNELS = 1

# 工具调用循环上限
MAX_TOOL_ROUNDS = 8
