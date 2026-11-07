import re
from typing import Iterator, Protocol

import numpy as np

SENTENCE_RE = re.compile(r"(?<=[.!?])\s+")
TERMINAL_RE = re.compile(r"[.!?][\"')\]]?\s*$")


def take_complete_sentences(text: str) -> tuple[list[str], str]:
    if TERMINAL_RE.search(text):
        return [p for p in SENTENCE_RE.split(text) if p.strip()], ""
    parts = SENTENCE_RE.split(text)
    if len(parts) == 1:
        return [], text
    return [p for p in parts[:-1] if p.strip()], parts[-1]


class TTSEngine(Protocol):
    sample_rate: int

    def synthesize(self, text: str, voice: str | None = None) -> np.ndarray: ...

    def synthesize_stream(self, sentences: Iterator[str], voice: str | None = None) -> Iterator[np.ndarray]: ...


class KokoroTTS:
    sample_rate = 24000

    def __init__(self, lang_code: str = "a", default_voice: str = "af_heart"):
        from kokoro import KokoroPipeline

        self._pipe = KokoroPipeline(lang_code=lang_code)
        self.default_voice = default_voice

    def _synth(self, text: str, voice: str | None) -> np.ndarray:
        out: np.ndarray | None = None
        for _, _, audio in self._pipe(text, voice=voice or self.default_voice):
            out = audio if out is None else np.concatenate([out, audio])
        if out is None:
            return np.zeros(0, dtype=np.float32)
        return out.astype(np.float32)

    def synthesize(self, text: str, voice: str | None = None) -> np.ndarray:
        return self._synth(text, voice)

    def synthesize_stream(self, sentences: Iterator[str], voice: str | None = None) -> Iterator[np.ndarray]:
        for s in sentences:
            if s.strip():
                yield self._synth(s, voice)
