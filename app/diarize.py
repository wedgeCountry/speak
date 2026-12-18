"""Speaker diarization: per-segment voice embeddings with online clustering.

The VAD endpointing finalizes a segment at every pause in the audio.  Each
finalized segment is embedded once and matched against the session's speaker
registry by cosine similarity; no match above the threshold yields a new
"Speaker N" label.  Segments too short for a reliable embedding inherit the
previous speaker instead of risking a false new-speaker decision.
"""

import logging
from typing import Protocol

import numpy as np

logger = logging.getLogger("speak")


class SpeakerEmbedder(Protocol):
    def embed(self, audio: np.ndarray) -> np.ndarray: ...


def _l2n(x: np.ndarray) -> np.ndarray:
    norm = float(np.linalg.norm(x))
    return x / norm if norm > 0 else x


def resolve_model_path(model_path: str) -> str:
    """Resolve a model spec to a local file.

    "hf://<repo_id>/<filename>" is downloaded from Hugging Face (cached), like
    the STT model; anything else is treated as a local path.
    """
    if model_path.startswith("hf://"):
        spec = model_path[len("hf://") :]
        repo_id, _, filename = spec.rpartition("/")
        if not repo_id or not filename:
            raise ValueError(f"invalid Hugging Face model spec {model_path!r} (expected hf://<repo_id>/<filename>)")
        from huggingface_hub import hf_hub_download

        logger.info("downloading speaker embedding model hf://%s", spec)
        return hf_hub_download(repo_id, filename)
    return model_path


class OnnxSpeakerEmbedder:
    """Raw-waveform speaker embedding backed by an ONNX model (16 kHz mono float32).

    Accepted input shapes: [1, samples] or [1, 1, samples] (batch, channel,
    waveform), dynamic or fixed length.  Feature-input models (e.g. fbank
    [1, n_mels, n_frames], i.e. 3-D with a middle dim > 1) are rejected at load
    time, and a dummy forward pass validates the model, so a broken or
    incompatible model degrades diarization to "unavailable" (logged) instead
    of producing garbage embeddings or crashing sessions at runtime.
    """

    def __init__(self, model_path: str, sample_rate: int = 16000, max_seconds: float = 5.0):
        import onnxruntime as ort

        model_path = resolve_model_path(model_path)
        self._session = ort.InferenceSession(model_path, providers=["CPUExecutionProvider"])
        inp = self._session.get_inputs()[0]
        shape = list(inp.shape or [])
        self._channel_dim = False
        self._fixed = None
        if len(shape) == 2:
            self._fixed = shape[1] if isinstance(shape[1], int) and shape[1] > 0 else None
        elif len(shape) == 3 and shape[1] == 1:
            self._channel_dim = True
            self._fixed = shape[2] if isinstance(shape[2], int) and shape[2] > 0 else None
        else:
            raise ValueError(
                f"speaker embedding model {model_path!r} expects input shape {shape}; "
                "a raw-waveform ONNX export ([1, samples] or [1, 1, samples]) is required"
            )
        self._max_samples = int(sample_rate * max_seconds)
        self._input = inp.name
        logger.info(
            "speaker embedding model loaded: %s (input %s%s)",
            model_path, inp.name, f" shape {shape}" if shape else " dynamic",
        )
        # validate the model end-to-end at load, not on the first segment
        self.embed(np.zeros(min(self._fixed or sample_rate, sample_rate), dtype=np.float32))

    def embed(self, audio: np.ndarray) -> np.ndarray:
        x = np.asarray(audio, dtype=np.float32)
        if self._fixed is not None:
            if x.size >= self._fixed:
                x = x[: self._fixed]
            else:
                x = np.pad(x, (0, self._fixed - x.size))
        elif x.size > self._max_samples:
            x = x[: self._max_samples]
        batch = x[None, None, :] if self._channel_dim else x[None, :]
        out = self._session.run(None, {self._input: batch})[0]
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
        self._sr = sample_rate
        self.min_samples = int(round(sample_rate * min_segment_ms / 1000))
        self._centroids: list[np.ndarray] = []
        self._last: str | None = None

    @property
    def labels(self) -> list[str]:
        return [f"Speaker {i + 1}" for i in range(len(self._centroids))]

    @property
    def current(self) -> str | None:
        return self._last

    def peek(self) -> str | None:
        """Provisional label for the segment currently being spoken.

        Before the first final, no speaker is enrolled yet; the in-progress
        segment is then necessarily the first speaker, so it is labeled
        "Speaker 1" right away instead of only after the first pause.
        """
        if not self._centroids:
            return "Speaker 1"
        return self._last

    def assign(self, audio: np.ndarray) -> tuple[str, bool]:
        """Return (label, is_new) for one finalized speech segment.

        Every segment is matched against the known speakers.  Only segments
        at least `min_segment_ms` long (or the very first one) may start a new
        speaker; a shorter segment that matches nothing inherits the previous
        speaker instead of risking a false new-speaker decision.
        """
        emb = self.embedder.embed(audio)
        best_idx, best_score = -1, -1.0
        for i, centroid in enumerate(self._centroids):
            score = float(np.dot(emb, centroid))
            if score > best_score:
                best_idx, best_score = i, score
        seg_s = audio.size / self._sr
        if best_idx >= 0 and best_score >= self.threshold:
            self._centroids[best_idx] = _l2n(self._centroids[best_idx] + emb)
            self._last = f"Speaker {best_idx + 1}"
            logger.debug(
                "diarize: seg %.2fs -> %s (match score %.3f >= threshold %.2f)",
                seg_s, self._last, best_score, self.threshold,
            )
            return self._last, False
        if audio.size >= self.min_samples or not self._centroids:
            self._centroids.append(emb)
            self._last = f"Speaker {len(self._centroids)}"
            logger.debug(
                "diarize: seg %.2fs -> NEW %s (best score %.3f < threshold %.2f, %d known speakers)",
                seg_s, self._last, best_score, self.threshold, len(self._centroids) - 1,
            )
            return self._last, True
        logger.debug(
            "diarize: seg %.2fs too short to enroll -> inherit %s (best score %.3f < threshold %.2f)",
            seg_s, self._last, best_score, self.threshold,
        )
        return self._last, False
