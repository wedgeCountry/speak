"""Speaker diarization: per-segment voice embeddings with online clustering.

The VAD endpointing finalizes a segment at every pause in the audio.  Each
finalized segment is embedded once and matched against the session's speaker
registry by cosine similarity; no match above the threshold yields a new
"Speaker N" label.  Segments too short for a reliable embedding inherit the
previous speaker instead of risking a false new-speaker decision.
"""

from typing import Protocol

import numpy as np


class SpeakerEmbedder(Protocol):
    def embed(self, audio: np.ndarray) -> np.ndarray: ...


def _l2n(x: np.ndarray) -> np.ndarray:
    norm = float(np.linalg.norm(x))
    return x / norm if norm > 0 else x


class OnnxSpeakerEmbedder:
    """Raw-waveform speaker embedding backed by an ONNX model (16 kHz mono float32).

    The model is expected to accept a single waveform input of shape
    [1, samples] and return one embedding vector per call.
    """

    def __init__(self, model_path: str, sample_rate: int = 16000, max_seconds: float = 8.0):
        import onnxruntime as ort

        self._max_samples = int(sample_rate * max_seconds)
        self._session = ort.InferenceSession(model_path, providers=["CPUExecutionProvider"])
        self._input = self._session.get_inputs()[0].name

    def embed(self, audio: np.ndarray) -> np.ndarray:
        x = np.asarray(audio, dtype=np.float32)
        if x.size > self._max_samples:
            x = x[: self._max_samples]
        out = self._session.run(None, {self._input: x[None, :]})[0]
        return _l2n(np.asarray(out, dtype=np.float32).reshape(-1))


class SpeakerRegistry:
    """Online clustering of segment embeddings into labeled speakers.

    One registry per streaming session (or per uploaded file): speaker
    identities do not carry over between sessions.
    """

    def __init__(
        self,
        embedder: SpeakerEmbedder,
        threshold: float = 0.55,
        min_segment_ms: int = 1500,
        sample_rate: int = 16000,
    ):
        self.embedder = embedder
        self.threshold = threshold
        self.min_samples = int(round(sample_rate * min_segment_ms / 1000))
        self._centroids: list[np.ndarray] = []
        self._last: str | None = None

    @property
    def labels(self) -> list[str]:
        return [f"Speaker {i + 1}" for i in range(len(self._centroids))]

    @property
    def current(self) -> str | None:
        return self._last

    def assign(self, audio: np.ndarray) -> tuple[str, bool]:
        """Return (label, is_new) for one finalized speech segment."""
        if audio.size < self.min_samples and self._last is not None:
            return self._last, False
        emb = self.embedder.embed(audio)
        best_idx, best_score = -1, -1.0
        for i, centroid in enumerate(self._centroids):
            score = float(np.dot(emb, centroid))
            if score > best_score:
                best_idx, best_score = i, score
        if best_idx >= 0 and best_score >= self.threshold:
            self._centroids[best_idx] = _l2n(self._centroids[best_idx] + emb)
            self._last = f"Speaker {best_idx + 1}"
            return self._last, False
        self._centroids.append(emb)
        self._last = f"Speaker {len(self._centroids)}"
        return self._last, True
