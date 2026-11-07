import os
from dataclasses import dataclass, field


def _env_int(key: str, default: str) -> int:
    return int(os.getenv(key, default))


def _env_float(key: str, default: str) -> float:
    return float(os.getenv(key, default))


def _env_str(key: str, default: str) -> str:
    return os.getenv(key, default)


def _env_opt(key: str) -> str | None:
    return os.getenv(key, "") or None


@dataclass
class Settings:
    sample_rate: int = field(default_factory=lambda: _env_int("SAMPLE_RATE", "16000"))
    stt_model: str = field(default_factory=lambda: _env_str("STT_MODEL", "small"))
    stt_device: str = field(default_factory=lambda: _env_str("STT_DEVICE", "auto"))
    stt_compute_type: str = field(default_factory=lambda: _env_str("STT_COMPUTE_TYPE", "int8_float16"))
    stt_language: str | None = field(default_factory=lambda: _env_opt("STT_LANGUAGE"))
    tts_engine: str = field(default_factory=lambda: _env_str("TTS_ENGINE", "melotts"))
    tts_engine_en: str | None = field(default_factory=lambda: _env_opt("TTS_ENGINE_EN"))
    tts_engine_de: str | None = field(default_factory=lambda: _env_str("TTS_ENGINE_DE", "piper") or None)
    tts_device: str = field(default_factory=lambda: _env_str("TTS_DEVICE", "auto"))
    tts_voice: str = field(default_factory=lambda: _env_str("TTS_VOICE", "af_heart"))
    tts_lang_code: str = field(default_factory=lambda: _env_str("TTS_LANG_CODE", "a"))
    melotts_speaker: str | None = field(default_factory=lambda: _env_opt("MELOTTS_SPEAKER"))
    piper_repo: str = field(default_factory=lambda: _env_str("PIPER_REPO", "rhasspy/piper-voices"))
    piper_voice_en: str = field(default_factory=lambda: _env_str("PIPER_VOICE_EN", "en_US-lessac-high"))
    piper_voice_de: str = field(default_factory=lambda: _env_str("PIPER_VOICE_DE", "de_DE-thorsten-high"))
    vad_threshold: float = field(default_factory=lambda: _env_float("VAD_THRESHOLD", "0.5"))
    min_speech_ms: int = field(default_factory=lambda: _env_int("MIN_SPEECH_MS", "250"))
    silence_ms: int = field(default_factory=lambda: _env_int("SILENCE_MS", "800"))
    speech_pad_ms: int = field(default_factory=lambda: _env_int("SPEECH_PAD_MS", "300"))
    vad_filter_min_silence_ms: int = field(default_factory=lambda: _env_int("VAD_FILTER_MIN_SILENCE_MS", "800"))
    partial_every_ms: int = field(default_factory=lambda: _env_int("PARTIAL_EVERY_MS", "2000"))
    host: str = field(default_factory=lambda: _env_str("HOST", "127.0.0.1"))
    port: int = field(default_factory=lambda: _env_int("PORT", "8000"))


def get_settings() -> Settings:
    return Settings()
