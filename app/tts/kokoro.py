from typing import Iterator

import numpy as np

KOKORO_LANG_CODES = {"en": "a"}


class KokoroTTS:
    sample_rate = 24000

    def __init__(self, lang_code: str = "a", default_voice: str = "af_heart"):
        from kokoro import KokoroPipeline

        self._default_lang_code = lang_code
        self._pipelines = {lang_code: KokoroPipeline(lang_code=lang_code)}
        self.default_voice = default_voice

    def _pipe(self, language: str | None = None):
        lang = language or "en"
        code = KOKORO_LANG_CODES.get(lang)
        if code is None:
            raise ValueError(
                f"kokoro engine does not support language '{lang}' "
                f"(stock Kokoro-82M ships no German model; supported: {sorted(KOKORO_LANG_CODES)}). "
                "Set TTS_ENGINE_DE=piper (the default) or another engine to serve German."
            )
        pipe = self._pipelines.get(code)
        if pipe is None:
            from kokoro import KokoroPipeline

            pipe = KokoroPipeline(lang_code=code)
            self._pipelines[code] = pipe
        return pipe

    def _synth(self, text: str, voice: str | None, language: str | None = None) -> np.ndarray:
        out: np.ndarray | None = None
        for _, _, audio in self._pipe(language)(text, voice=voice or self.default_voice):
            out = audio if out is None else np.concatenate([out, audio])
        if out is None:
            return np.zeros(0, dtype=np.float32)
        return out.astype(np.float32)

    def synthesize(self, text: str, voice: str | None = None, language: str | None = None) -> np.ndarray:
        return self._synth(text, voice, language)

    def synthesize_stream(
        self, sentences: Iterator[str], voice: str | None = None, language: str | None = None
    ) -> Iterator[np.ndarray]:
        for s in sentences:
            if s.strip():
                yield self._synth(s, voice, language)
