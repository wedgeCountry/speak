import numpy as np
import pytest

from app.config import Settings
from app.diarize import SpeakerRegistry
from conftest import FRAME, SR, make_client, make_wav_bytes, make_wav_pcm


class FakeEmbedder:
    """Returns a queued embedding per call (L2-normalized), so tests control
    exactly which segments count as the same or a different speaker."""

    def __init__(self, vectors):
        self.vectors = [np.asarray(v, dtype=np.float32) for v in vectors]
        self.calls = 0

    def embed(self, audio):
        v = self.vectors[min(self.calls, len(self.vectors) - 1)]
        self.calls += 1
        norm = float(np.linalg.norm(v))
        return v / norm if norm else v


V1 = [1.0, 0.0, 0.0, 0.0]
V2 = [0.0, 1.0, 0.0, 0.0]  # orthogonal to V1 -> different speaker


def test_registry_same_voice_same_speaker():
    reg = SpeakerRegistry(FakeEmbedder([V1, V1]), threshold=0.55, min_segment_ms=0)
    assert reg.assign(np.zeros(SR, dtype=np.float32)) == ("Speaker 1", True)
    assert reg.assign(np.zeros(SR, dtype=np.float32)) == ("Speaker 1", False)
    assert reg.labels == ["Speaker 1"]


def test_registry_new_voice_gets_new_label():
    reg = SpeakerRegistry(FakeEmbedder([V1, V2, V1]), threshold=0.55, min_segment_ms=0)
    assert reg.assign(np.zeros(SR, dtype=np.float32)) == ("Speaker 1", True)
    assert reg.assign(np.zeros(SR, dtype=np.float32)) == ("Speaker 2", True)
    assert reg.assign(np.zeros(SR, dtype=np.float32)) == ("Speaker 1", False)
    assert reg.labels == ["Speaker 1", "Speaker 2"]


def test_registry_short_segment_matches_but_never_creates():
    embedder = FakeEmbedder([V1, V1, V2])
    reg = SpeakerRegistry(embedder, threshold=0.55, min_segment_ms=1500, sample_rate=SR)
    assert reg.assign(np.zeros(SR, dtype=np.float32)) == ("Speaker 1", True)
    # short segment of the known speaker: matched, not inherited blindly
    assert reg.assign(np.zeros(100, dtype=np.float32)) == ("Speaker 1", False)
    # short segment of an UNKNOWN voice: must not create a new speaker
    label, is_new = reg.assign(np.zeros(100, dtype=np.float32))
    assert (label, is_new) == ("Speaker 1", False)
    assert reg.labels == ["Speaker 1"]
    # a long segment of a new voice still creates Speaker 2
    assert reg.assign(np.zeros(2 * SR, dtype=np.float32)) == ("Speaker 2", True)


def _two_segment_pattern():
    # speech, >=800 ms pause, speech, trailing pause -> two finalized segments
    return [True] * 10 + [False] * 26 + [True] * 10 + [False] * 30


def test_stream_diarize_labels_each_final():
    settings = Settings(speaker_min_segment_ms=0)
    client = make_client(
        vad_pattern=_two_segment_pattern(),
        settings=settings,
        speaker_factory=lambda: FakeEmbedder([V1, V2]),
    )
    with client.websocket_connect("/v1/stt/stream?diarize=true") as ws:
        chunk = make_wav_pcm(FRAME / SR)
        for _ in _two_segment_pattern():
            ws.send_bytes(chunk)
        ws.send_text('{"type": "end"}')
        events = []
        while True:
            ev = ws.receive_json()
            events.append(ev)
            if ev["type"] == "done":
                break
    finals = [e for e in events if e["type"] == "final"]
    assert len(finals) == 2
    assert finals[0]["speaker"] == "Speaker 1" and finals[0]["speaker_new"] is True
    assert finals[1]["speaker"] == "Speaker 2" and finals[1]["speaker_new"] is True
    summary = [e for e in events if e["type"] == "speakers"]
    assert summary == [{"type": "speakers", "speakers": ["Speaker 1", "Speaker 2"]}]
    assert events[-1]["type"] == "done"


def test_stream_without_diarize_param_has_no_speaker_fields():
    settings = Settings(speaker_min_segment_ms=0)
    client = make_client(
        vad_pattern=_two_segment_pattern(),
        settings=settings,
        speaker_factory=lambda: FakeEmbedder([V1, V2]),
    )
    with client.websocket_connect("/v1/stt/stream") as ws:
        chunk = make_wav_pcm(FRAME / SR)
        for _ in _two_segment_pattern():
            ws.send_bytes(chunk)
        ws.send_text('{"type": "end"}')
        events = []
        while True:
            ev = ws.receive_json()
            events.append(ev)
            if ev["type"] == "done":
                break
    assert [e for e in events if e["type"] == "final"]
    assert all("speaker" not in e and "speaker_new" not in e for e in events)
    assert not any(e["type"] == "speakers" for e in events)


def test_stream_diarize_without_model_degrades_gracefully():
    settings = Settings(speaker_min_segment_ms=0)
    client = make_client(
        vad_pattern=_two_segment_pattern(),
        settings=settings,
        speaker_factory=lambda: None,  # no embedding model configured
    )
    with client.websocket_connect("/v1/stt/stream?diarize=true") as ws:
        chunk = make_wav_pcm(FRAME / SR)
        for _ in _two_segment_pattern():
            ws.send_bytes(chunk)
        ws.send_text('{"type": "end"}')
        events = []
        while True:
            ev = ws.receive_json()
            events.append(ev)
            if ev["type"] == "done":
                break
    assert len([e for e in events if e["type"] == "final"]) == 2
    assert all("speaker" not in e for e in events)


def test_batch_stt_diarize_returns_segments():
    client = make_client(
        vad_pattern=[True] * 100,
        settings=Settings(speaker_min_segment_ms=0),
        speaker_factory=lambda: FakeEmbedder([V1]),
    )
    resp = client.post(
        "/v1/stt?diarize=true",
        files={"file": ("audio.wav", make_wav_bytes(1.5), "audio/wav")},
    )
    assert resp.status_code == 200
    body = resp.json()
    assert body["text"].startswith("heard")
    assert len(body["segments"]) == 1
    seg = body["segments"][0]
    assert seg["speaker"] == "Speaker 1"
    assert seg["text"].startswith("heard")
    assert seg["end"] > seg["start"] >= 0.0


def test_batch_stt_without_diarize_has_no_segments():
    client = make_client(
        vad_pattern=[True] * 100,
        speaker_factory=lambda: FakeEmbedder([V1]),
    )
    resp = client.post(
        "/v1/stt",
        files={"file": ("audio.wav", make_wav_bytes(1.5), "audio/wav")},
    )
    assert resp.status_code == 200
    assert "segments" not in resp.json()


def test_batch_stt_diarize_without_model_omits_segments():
    client = make_client(vad_pattern=[True] * 100, speaker_factory=lambda: None)
    resp = client.post(
        "/v1/stt?diarize=true",
        files={"file": ("audio.wav", make_wav_bytes(1.5), "audio/wav")},
    )
    assert resp.status_code == 200
    assert "segments" not in resp.json()


def test_registry_peek_labels_first_speaker_before_any_final():
    reg = SpeakerRegistry(FakeEmbedder([V1]), threshold=0.55, min_segment_ms=0)
    assert reg.peek() == "Speaker 1"  # nothing enrolled yet: in-progress segment is Speaker 1
    reg.assign(np.zeros(SR, dtype=np.float32))
    assert reg.peek() == "Speaker 1"
