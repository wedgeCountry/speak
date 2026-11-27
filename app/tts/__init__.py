from .base import TTSEngine, take_complete_sentences
from .text_processor import preprocess_text_for_tts, preprocess_sentences
import torch

__all__ = ["TTSEngine", "take_complete_sentences", "create_tts_engine", "TTS_ENGINES", "detect_language", "preprocess_text_for_tts", "preprocess_sentences"]


def detect_language(text: str) -> str:
    """Detect the prompt language: "en" for English, "de" otherwise
    (mirrors the .NET side, which only special-cases English)."""
    try:
        from langdetect import detect
        return "en" if detect(text) == "en" else "de"
    except Exception:
        return "de"


def _build_melotts(settings):
    from .melotts import MeloTTSService

    device = settings.tts_device
    if device == "auto":
        import torch

        device = "cuda" if torch.cuda.is_available() else "cpu"
    return MeloTTSService(device=device, speaker=settings.melotts_speaker)


def _build_piper(settings):
    from .piper import PiperService

    device = settings.tts_device
    if device == "auto":
        import torch
        device = "cuda" if torch.cuda.is_available() else "cpu"
    return PiperService(
        repo=settings.piper_repo,
        voices={"en": settings.piper_voice_en, "de": settings.piper_voice_de},
        device=device,
    )


TTS_ENGINES = {
    "melotts": _build_melotts,
    "piper": _build_piper,
}


class DispatchTTS:
    def __init__(self, settings):
        self._settings = settings
        self._services: dict[tuple[str, str], TTSEngine] = {}

    def _engine_name(self, language: str | None) -> str:
        lang = language or "en"
        override = {"en": self._settings.tts_engine_en, "de": self._settings.tts_engine_de}.get(lang)
        return override or self._settings.tts_engine

    def _service(self, language: str | None) -> TTSEngine:
        lang = language or "en"
        name = self._engine_name(lang)
        key = (name, lang)
        if key not in self._services:
            builder = TTS_ENGINES.get(name)
            if builder is None:
                raise ValueError(
                    f"unknown TTS engine '{name}' for language '{lang}' "
                    f"(available: {sorted(TTS_ENGINES)}; configure via TTS_ENGINE / TTS_ENGINE_EN / TTS_ENGINE_DE)"
                )
            self._services[key] = builder(self._settings)
        return self._services[key]

    @property
    def sample_rate(self) -> int:
        return self.sample_rate_for(None)

    def sample_rate_for(self, language: str | None = None) -> int:
        return self._service(language).sample_rate

    def _resolve_language(self, language: str | None, text: str) -> str:
        """Resolve language: explicit > auto-detect > default."""
        if language in ("en", "de"):
            return language
        if language == "auto" or language is None:
            return detect_language(text)
        return "de"  # fallback

    def synthesize(self, text: str, voice: str | None = None, language: str | None = None):
        lang = self._resolve_language(language, text)
        # Preprocess text to remove markdown and handle URLs
        text = preprocess_text_for_tts(text)
        return self._service(lang).synthesize(text, voice, lang)

    def synthesize_stream(self, sentences, voice: str | None = None, language: str | None = None):
        # For streaming, we detect language from the first sentence if not explicit
        lang = language
        sentences_iter = iter(sentences)
        first = None
        for s in sentences_iter:
            first = s
            break
        if first is None:
            return
        if lang not in ("en", "de"):
            lang = detect_language(first)
        # Preprocess sentences to remove markdown and handle URLs
        processed_sentences = preprocess_sentences([first] + list(sentences_iter))
        yield from self._service(lang).synthesize_stream(processed_sentences, voice, lang)


def create_tts_engine(settings):
    return DispatchTTS(settings)
