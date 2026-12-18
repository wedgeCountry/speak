import logging
from typing import Protocol

import numpy as np

from .audio import pcm16_to_float32
from .lid import SUPPORTED_LANGUAGES
from .vad import Endpointing

logger = logging.getLogger("speak")


class STTEngine(Protocol):
    sample_rate: int

    def transcribe(self, audio: np.ndarray, language: str | None = None, vad: bool = True) -> str: ...

    def detect_language(self, audio: np.ndarray) -> tuple[str, float]: ...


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
        if device in ("auto", "cuda"):
            from .cuda import configure_cuda_path
            configure_cuda_path()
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

    def detect_language(self, audio: np.ndarray) -> tuple[str, float]:
        _language, _probability, all_probs = self._model.detect_language(audio)
        allowed = [p for p in all_probs if p[0] in SUPPORTED_LANGUAGES]
        if allowed:
            return max(allowed, key=lambda p: p[1])
        return SUPPORTED_LANGUAGES[0], 0.0


class STTStreamSession:
    def __init__(
        self,
        engine: STTEngine,
        endpointing: Endpointing,
        language: str | None = None,
        partial_every_ms: int = 2000,
        detector=None,
        min_detect_prob: float = 0.1,
        registry=None,
    ):
        self.engine = engine
        self.endpointing = endpointing
        self.language = language
        self.registry = registry
        self.language_probability: float | None = None
        self.detector = detector
        self.partial_every = int(round(endpointing.sr * partial_every_ms / 1000))
        self.min_detect_prob = min_detect_prob
        self._explicit = language is not None
        self._since_partial = 0
        self._just_detected = False
        self._partial_upto = 0
        self._partial_text = ""

    def _resolve_language(self, seg: np.ndarray) -> str | None:
        if self._explicit:
            return self.language
        if self.detector is not None:
            language, probability = self.detector.detect(seg)
        else:
            language, probability = self.engine.detect_language(seg)
        if probability >= self.min_detect_prob:
            if language != self.language:
                self._just_detected = True
            self.language, self.language_probability = language, probability
        return self.language

    def _event(self, kind: str, text: str, language: str) -> dict:
        event = {"type": kind, "text": text, "language": language}
        if self._just_detected:
            event["language_probability"] = self.language_probability
            self._just_detected = False
        return event

    def _process_segments(self, segments, kind: str = "final") -> list[dict]:
        events: list[dict] = []
        for seg in segments:
            language = self._resolve_language(seg)
            text = self.engine.transcribe(seg, language=language, vad=True)
            label = None
            is_new = False
            if self.registry is not None and kind == "final":
                # Enroll every finalized segment, even one that transcribed to
                # empty text, so the first speaker is never skipped.  Diarization
                # must never break transcription: an embedding failure yields
                # an unlabeled final, not a dead session.
                try:
                    label, is_new = self.registry.assign(seg)
                    logger.debug(
                        "stt final: speaker=%s new=%s seg=%.2fs text=%r",
                        label, is_new, seg.size / self.endpointing.sr, text,
                    )
                except Exception:
                    logger.warning("speaker assignment failed; emitting unlabeled final", exc_info=True)
            if text:
                event = self._event(kind, text, language)
                if label is not None:
                    event["speaker"] = label
                    if is_new:
                        event["speaker_new"] = True
                events.append(event)
        return events

    def feed(self, pcm: bytes) -> list[dict]:
        events: list[dict] = []
        x = pcm16_to_float32(pcm)
        finalized = self.endpointing.push(x)
        if finalized:
            self._partial_upto = 0
            self._partial_text = ""
        events.extend(self._process_segments(finalized))
        self._since_partial += x.size
        if self.endpointing.current_segment_samples >= self.partial_every and self._since_partial >= self.partial_every:
            self._since_partial = 0
            seg = self.endpointing.current_segment_audio()
            if seg is not None and seg.size > self._partial_upto:
                chunk = seg[self._partial_upto :]
                self._partial_upto = seg.size
                language = self._resolve_language(chunk)
                text = self.engine.transcribe(chunk, language=language, vad=True)
                if text:
                    self._partial_text = f"{self._partial_text} {text}".strip()
                    event = self._event("partial", self._partial_text, language)
                    if self.registry is not None:
                        # provisional label: the first speaker is labeled as
                        # soon as they start, not only after the first pause
                        peek = self.registry.peek()
                        if peek is not None:
                            event["speaker"] = peek
                    events.append(event)
        return events

    def finish(self) -> list[dict]:
        events = self._process_segments(self.endpointing.flush())
        if self.registry is not None:
            events.append({"type": "speakers", "speakers": self.registry.labels})
        events.append({"type": "done"})
        return events
