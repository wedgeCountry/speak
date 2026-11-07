import os
from dataclasses import dataclass


@dataclass
class Settings:
    sample_rate: int = int(os.getenv("SAMPLE_RATE", "16000"))
    stt_model: str = os.getenv("STT_MODEL", "small")
    stt_device: str = os.getenv("STT_DEVICE", "auto")
    stt_compute_type: str = os.getenv("STT_COMPUTE_TYPE", "int8_float16")
    stt_language: str | None = os.getenv("STT_LANGUAGE", "") or None
    tts_engine: str = os.getenv("TTS_ENGINE", "melotts")
    tts_engine_en: str | None = os.getenv("TTS_ENGINE_EN", "") or None
    tts_engine_de: str | None = os.getenv("TTS_ENGINE_DE", "piper") or None
    tts_device: str = os.getenv("TTS_DEVICE", "auto")
    tts_voice: str = os.getenv("TTS_VOICE", "af_heart")
    tts_lang_code: str = os.getenv("TTS_LANG_CODE", "a")
    melotts_speaker: str | None = os.getenv("MELOTTS_SPEAKER", "") or None
    piper_repo: str = os.getenv("PIPER_REPO", "rhasspy/piper-voices")
    piper_voice_en: str = os.getenv("PIPER_VOICE_EN", "en_US-lessac-high")
    piper_voice_de: str = os.getenv("PIPER_VOICE_DE", "de_DE-thorsten-high")
    vad_threshold: float = float(os.getenv("VAD_THRESHOLD", "0.5"))
    min_speech_ms: int = int(os.getenv("MIN_SPEECH_MS", "250"))
    silence_ms: int = int(os.getenv("SILENCE_MS", "800"))
    speech_pad_ms: int = int(os.getenv("SPEECH_PAD_MS", "300"))
    vad_filter_min_silence_ms: int = int(os.getenv("VAD_FILTER_MIN_SILENCE_MS", "800"))
    partial_every_ms: int = int(os.getenv("PARTIAL_EVERY_MS", "2000"))
    host: str = os.getenv("HOST", "127.0.0.1")
    port: int = int(os.getenv("PORT", "8000"))


def get_settings() -> Settings:
    return Settings()
