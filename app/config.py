import os
from dataclasses import dataclass
from pathlib import Path

ENV_FILE = Path(__file__).resolve().parent.parent / ".env"

# Default speaker embedding model (raw-waveform ONNX, 16 kHz), downloaded from
# Hugging Face on first use, same mechanism as the faster-whisper STT model.
DEFAULT_SPEAKER_EMBEDDING_MODEL = "hf://chrissmartin/redimnet2-plus-onnx/redimnet2-plus.onnx"


def load_dotenv(path: Path = ENV_FILE) -> None:
    """Load KEY=VALUE pairs from a .env file into os.environ.

    Blank lines and '#' comments are ignored, values may be quoted.
    Variables already present in the environment take precedence.
    """
    if not path.is_file():
        return
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, _, value = line.partition("=")
        key = key.strip()
        value = value.strip()
        if len(value) >= 2 and value[0] == value[-1] and value[0] in "\"'":
            value = value[1:-1]
        if key and key not in os.environ:
            os.environ[key] = value


load_dotenv()


def _env_int(key: str, default: str) -> int:
    return int(os.getenv(key, default))


def _env_float(key: str, default: str) -> float:
    return float(os.getenv(key, default))


def _env_str(key: str, default: str) -> str:
    return os.getenv(key, default)


def _env_opt(key: str) -> str | None:
    return os.getenv(key, "") or None


def _speaker_model_from_env() -> str | None:
    """Unset -> default HF model; set to empty -> diarization disabled; else the value."""
    raw = os.getenv("SPEAKER_EMBEDDING_MODEL")
    if raw is None:
        return DEFAULT_SPEAKER_EMBEDDING_MODEL
    return raw or None


def _env_bool(key: str, default: str) -> bool:
    return os.getenv(key, default).strip().lower() in ("1", "true", "yes", "on")


@dataclass
class Settings:
    sample_rate: int = 16000
    stt_model: str = "small"
    stt_device: str = "auto"
    stt_compute_type: str = "int8_float16"
    stt_language: str | None = None
    stt_min_detect_prob: float = 0.1
    tts_engine: str = "piper"
    tts_engine_en: str | None = None
    tts_engine_de: str | None = "piper"
    tts_device: str = "auto"
    tts_voice: str | None = None
    melotts_speaker: str | None = None
    piper_repo: str = "rhasspy/piper-voices"
    piper_voice_en: str = "en_US-lessac-high"
    piper_voice_de: str = "de_DE-thorsten-high"
    vad_threshold: float = 0.5
    min_speech_ms: int = 250
    silence_ms: int = 800
    max_segment_ms: int = 60000  # cap continuous speech segments (0 = off); bounds per-segment memory (~2 MB at 60 s)
    speech_pad_ms: int = 300
    vad_filter_min_silence_ms: int = 800
    partial_every_ms: int = 2000
    # Raw-waveform ONNX speaker embedding model. Default: ReDimNet2-plus, auto-downloaded
    # from Hugging Face on first use (like the STT model). Use a local path or hf:// spec;
    # set SPEAKER_EMBEDDING_MODEL= (empty) to disable diarization.
    speaker_embedding_model: str | None = DEFAULT_SPEAKER_EMBEDDING_MODEL
    speaker_threshold: float = 0.55
    speaker_min_segment_ms: int = 1500
    llm_base_url: str = "http://127.0.0.1:11434/v1"
    llm_model: str = "llama3.2"
    llm_api_key: str | None = None
    chat_max_minutes: int = 10
    chat_max_history: int = 50
    host: str = "127.0.0.1"
    port: int = 8000
    log_level: str = "info"
    api_key: str | None = None
    allow_no_api_key: bool = False
    max_upload_bytes: int = 25 * 1024 * 1024
    ws_max_seconds: int = 0  # 0 = no time limit
    ws_max_frame_bytes: int = 1024 * 1024

    @classmethod
    def from_env(cls) -> "Settings":
        return cls(
            sample_rate=_env_int("SAMPLE_RATE", "16000"),
            stt_model=_env_str("STT_MODEL", "small"),
            stt_device=_env_str("STT_DEVICE", "auto"),
            stt_compute_type=_env_str("STT_COMPUTE_TYPE", "int8_float16"),
            stt_language=_env_opt("STT_LANGUAGE"),
            stt_min_detect_prob=_env_float("STT_MIN_DETECT_PROB", "0.1"),
            tts_engine=_env_str("TTS_ENGINE", "piper"),
            tts_engine_en=_env_opt("TTS_ENGINE_EN"),
            tts_engine_de=_env_str("TTS_ENGINE_DE", "piper") or None,
            tts_device=_env_str("TTS_DEVICE", "auto"),
            tts_voice=_env_opt("TTS_VOICE"),
            melotts_speaker=_env_opt("MELOTTS_SPEAKER"),
            piper_repo=_env_str("PIPER_REPO", "rhasspy/piper-voices"),
            piper_voice_en=_env_str("PIPER_VOICE_EN", "en_US-lessac-high"),
            piper_voice_de=_env_str("PIPER_VOICE_DE", "de_DE-thorsten-high"),
            vad_threshold=_env_float("VAD_THRESHOLD", "0.5"),
            min_speech_ms=_env_int("MIN_SPEECH_MS", "250"),
            silence_ms=_env_int("SILENCE_MS", "800"),
            max_segment_ms=_env_int("MAX_SEGMENT_MS", "60000"),
            speech_pad_ms=_env_int("SPEECH_PAD_MS", "300"),
            vad_filter_min_silence_ms=_env_int("VAD_FILTER_MIN_SILENCE_MS", "800"),
            partial_every_ms=_env_int("PARTIAL_EVERY_MS", "2000"),
            speaker_embedding_model=_speaker_model_from_env(),
            speaker_threshold=_env_float("SPEAKER_THRESHOLD", "0.55"),
            speaker_min_segment_ms=_env_int("SPEAKER_MIN_SEGMENT_MS", "1500"),
            llm_base_url=_env_str("LLM_BASE_URL", "http://127.0.0.1:11434/v1"),
            llm_model=_env_str("LLM_MODEL", "llama3.2"),
            llm_api_key=_env_opt("LLM_API_KEY"),
            chat_max_minutes=_env_int("CHAT_MAX_MINUTES", "10"),
            chat_max_history=_env_int("CHAT_MAX_HISTORY", "50"),
            host=_env_str("HOST", "127.0.0.1"),
            port=_env_int("PORT", "8000"),
            log_level=_env_str("LOG_LEVEL", "info"),
            api_key=_env_opt("SPEAK_API_KEY"),
            allow_no_api_key=_env_bool("SPEAK_ALLOW_NO_API_KEY", "false"),
            max_upload_bytes=_env_int("MAX_UPLOAD_BYTES", str(25 * 1024 * 1024)),
            ws_max_seconds=_env_int("WS_MAX_SECONDS", "0"),
            ws_max_frame_bytes=_env_int("WS_MAX_FRAME_BYTES", str(1024 * 1024)),
        )


def get_settings() -> Settings:
    return Settings.from_env()
