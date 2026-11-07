from typing import Protocol

import numpy as np

from .audio import pcm16_to_float32
from .vad import Endpointing


class STTEngine(Protocol):
    sample_rate: int

    def transcribe(self, audio: np.ndarray, language: str | None = None, vad: bool = True) -> str: ...


class FasterWhisperSTT:
    sample_rate = 16000

    def __init__(
        self,
        model_size: str = "small",
        device: str = "auto",
        compute_type: str = "int8_float16",
        vad_filter_min_silence_ms: int = 800,
        speech_pad_ms: int = 300,
        min_speech_duration_ms: int = 250,
    ):
        from faster_whisper import WhisperModel

        self._model = WhisperModel(model_size, device=device, compute_type=compute_type)
        self._vad_params = dict(
            min_silence_duration_ms=vad_filter_min_silence_ms,
            speech_pad_ms=speech_pad_ms,
            min_speech_duration_ms=min_speech_duration_ms,
        )

    def transcribe(self, audio: np.ndarray, language: str | None = None, vad: bool = True) -> str:
        kwargs = dict(beam_size=5, vad_filter=vad)
        if vad:
            kwargs["vad_parameters"] = self._vad_params
        segments, _ = self._model.transcribe(audio, language=language, **kwargs)
        return " ".join(s.text.strip() for s in segments if s.text.strip()).strip()


class STTStreamSession:
    def __init__(
        self,
        engine: STTEngine,
        endpointing: Endpointing,
        language: str | None = None,
        partial_every_ms: int = 2000,
    ):
        self.engine = engine
        self.endpointing = endpointing
        self.language = language
        self.partial_every = int(round(endpointing.sr * partial_every_ms / 1000))
        self._since_partial = 0

    def feed(self, pcm: bytes) -> list[dict]:
        events: list[dict] = []
        x = pcm16_to_float32(pcm)
        for seg in self.endpointing.push(x):
            text = self.engine.transcribe(seg, language=self.language, vad=True)
            if text:
                events.append({"type": "final", "text": text})
        self._since_partial += x.size
        if self.endpointing.current_segment_samples >= self.partial_every and self._since_partial >= self.partial_every:
            self._since_partial = 0
            seg = self.endpointing.current_segment_audio()
            if seg is not None and seg.size > 0:
                text = self.engine.transcribe(seg, language=self.language, vad=True)
                if text:
                    events.append({"type": "partial", "text": text})
        return events

    def finish(self) -> list[dict]:
        events: list[dict] = []
        for seg in self.endpointing.flush():
            text = self.engine.transcribe(seg, language=self.language, vad=True)
            if text:
                events.append({"type": "final", "text": text})
        events.append({"type": "done"})
        return events
