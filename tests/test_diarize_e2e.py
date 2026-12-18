"""End-to-end diarization tests with synthetic two-speaker audio.

A conversation is synthesized deterministically: speaker A is a 120 Hz
harmonic voice, speaker B a 210 Hz one, with 1.2 s pauses between turns
(including one short 1.0 s turn).  The tests drive the real
/v1/stt/stream WebSocket and POST /v1/stt endpoints with a VAD pattern
matching the known layout (as all endpoint tests do), a fake STT, and a
content-based embedder (dominant frequency), so the full
audio -> endpointing -> registry -> event pipeline is exercised.
"""

import io
import wave

import numpy as np

from app.config import Settings
from conftest import FRAME, SR, PatternVAD, make_client

# (speaker, seconds) turns of the synthetic conversation
TURNS = [("A", 2.0), ("B", 2.0), ("A", 1.0), ("B", 2.5)]
PAUSE_S = 1.2
TRAILING_SILENCE_S = 1.5
F0 = {"A": 120.0, "B": 210.0}


def _voice(speaker: str, seconds: float, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    t = np.arange(int(seconds * SR)) / SR
    f0 = F0[speaker]
    sig = sum((1.0 / k) * np.sin(2 * np.pi * f0 * k * t) for k in range(1, 6))
    sig *= (0.6 + 0.4 * np.sin(2 * np.pi * 4.5 * t)) ** 2
    sig += 0.05 * rng.standard_normal(t.size)
    return (0.5 * sig / np.max(np.abs(sig))).astype(np.float32)


def conversation_audio(turns=TURNS) -> np.ndarray:
    parts = []
    for i, (speaker, seconds) in enumerate(turns):
        parts.append(_voice(speaker, seconds, seed=1000 + i))
        parts.append(np.zeros(int(PAUSE_S * SR), dtype=np.float32))
    parts.append(np.zeros(int(TRAILING_SILENCE_S * SR), dtype=np.float32))
    return np.concatenate(parts)


def conversation_vad_pattern(turns=TURNS) -> list[bool]:
    pattern = []
    for _speaker, seconds in turns:
        pattern += [True] * int(round(seconds * SR / FRAME))
        pattern += [False] * int(round(PAUSE_S * SR / FRAME))
    pattern += [False] * int(round(TRAILING_SILENCE_S * SR / FRAME))
    return pattern


def wav_bytes(audio: np.ndarray) -> bytes:
    buf = io.BytesIO()
    with wave.open(buf, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(SR)
        w.writeframes((np.clip(audio, -1, 1) * 32767).astype(np.int16).tobytes())
    return buf.getvalue()


class FrequencyEmbedder:
    """Content-based stand-in for the ONNX model: band energy around each
    speaker's fundamental, so A (120 Hz) -> [1, 0] and B (210 Hz) -> [0, 1]."""

    def embed(self, audio: np.ndarray) -> np.ndarray:
        n = audio.size
        spec = np.abs(np.fft.rfft(audio * np.hanning(n)))
        freqs = np.fft.rfftfreq(n, 1 / SR)
        v = np.zeros(2, dtype=np.float32)
        for i, f0 in enumerate((F0["A"], F0["B"])):
            band = (freqs > f0 - 15) & (freqs < f0 + 15)
            v[i] = spec[band].max() if band.any() else 0.0
        norm = float(np.linalg.norm(v))
        return v / norm if norm else v


class ExplodingEmbedder:
    def embed(self, audio: np.ndarray) -> np.ndarray:
        raise RuntimeError("simulated ONNX runtime failure")


def _collect_stream_events(ws, audio: np.ndarray) -> list[dict]:
    pcm = (np.clip(audio, -1, 1) * 32767).astype("<i2").tobytes()
    for i in range(0, len(pcm), FRAME * 2):
        ws.send_bytes(pcm[i : i + FRAME * 2])
    ws.send_text('{"type": "end"}')
    events = []
    while True:
        ev = ws.receive_json()
        events.append(ev)
        if ev["type"] == "done":
            break
    return events


def test_e2e_stream_two_speakers_no_content_loss():
    client = make_client(vad_factory=lambda: PatternVAD(conversation_vad_pattern()), speaker_factory=lambda: FrequencyEmbedder())
    with client.websocket_connect("/v1/stt/stream?diarize=true") as ws:
        events = _collect_stream_events(ws, conversation_audio())
    finals = [e for e in events if e["type"] == "final"]
    assert len(finals) == len(TURNS)  # every turn transcribed: no content loss
    assert all(e["text"].startswith("heard") for e in finals)
    # the short 1.0 s turn must still be MATCHED to Speaker 1, not mislabeled
    assert [e["speaker"] for e in finals] == ["Speaker 1", "Speaker 2", "Speaker 1", "Speaker 2"]
    assert [e.get("speaker_new") for e in finals] == [True, True, None, None]
    assert {"type": "speakers", "speakers": ["Speaker 1", "Speaker 2"]} in events
    assert events[-1]["type"] == "done"


def test_e2e_stream_without_diarize_stays_plain():
    client = make_client(vad_factory=lambda: PatternVAD(conversation_vad_pattern()), speaker_factory=lambda: FrequencyEmbedder())
    with client.websocket_connect("/v1/stt/stream") as ws:
        events = _collect_stream_events(ws, conversation_audio())
    finals = [e for e in events if e["type"] == "final"]
    assert len(finals) == len(TURNS)
    assert all("speaker" not in e for e in events)


def test_e2e_stream_embedding_failure_keeps_all_content():
    """Regression: an embedder that raises must not kill the session."""
    client = make_client(vad_factory=lambda: PatternVAD(conversation_vad_pattern()), speaker_factory=lambda: ExplodingEmbedder())
    with client.websocket_connect("/v1/stt/stream?diarize=true") as ws:
        events = _collect_stream_events(ws, conversation_audio())
    finals = [e for e in events if e["type"] == "final"]
    assert len(finals) == len(TURNS)
    assert all("speaker" not in e for e in finals)
    assert events[-1]["type"] == "done"


def test_e2e_batch_two_speakers():
    client = make_client(vad_factory=lambda: PatternVAD(conversation_vad_pattern()), speaker_factory=lambda: FrequencyEmbedder())
    resp = client.post(
        "/v1/stt?diarize=true",
        files={"file": ("conversation.wav", wav_bytes(conversation_audio()), "audio/wav")},
    )
    assert resp.status_code == 200
    body = resp.json()
    assert body["text"]
    segs = body["segments"]
    assert len(segs) == len(TURNS)
    assert [s["speaker"] for s in segs] == ["Speaker 1", "Speaker 2", "Speaker 1", "Speaker 2"]
    assert all(s["text"].startswith("heard") for s in segs)
    assert all(s["end"] > s["start"] >= 0.0 for s in segs)


def test_e2e_first_speaker_labeled_from_the_first_partial():
    """The first speaker must be labeled as soon as they start speaking:
    partials before the first final already carry 'Speaker 1'."""
    turns = [("A", 3.0), ("B", 2.0)]  # 3 s first turn -> a partial fires before any final
    client = make_client(
        vad_factory=lambda: PatternVAD(conversation_vad_pattern(turns)),
        speaker_factory=lambda: FrequencyEmbedder(),
    )
    with client.websocket_connect("/v1/stt/stream?diarize=true") as ws:
        events = _collect_stream_events(ws, conversation_audio(turns))
    first_final_idx = next(i for i, e in enumerate(events) if e["type"] == "final")
    pre_final_partials = [e for e in events[:first_final_idx] if e["type"] == "partial"]
    assert pre_final_partials, "expected at least one partial before the first final"
    assert all(e.get("speaker") == "Speaker 1" for e in pre_final_partials)
    first_final = events[first_final_idx]
    assert first_final["speaker"] == "Speaker 1"
    assert first_final.get("speaker_new") is True


def test_e2e_diarization_debug_logging(caplog):
    import logging
    client = make_client(
        vad_factory=lambda: PatternVAD(conversation_vad_pattern()),
        speaker_factory=lambda: FrequencyEmbedder(),
    )
    with caplog.at_level(logging.DEBUG, logger="speak"):
        with client.websocket_connect("/v1/stt/stream?diarize=true") as ws:
            _collect_stream_events(ws, conversation_audio())
    text = caplog.text
    assert "diarization on" in text  # endpoint-level
    assert "diarize: seg" in text and "Speaker 1" in text  # per-segment decision
    assert "stt final: speaker=" in text  # per-final assignment


def test_e2e_fast_speaker_exchange_without_pauses():
    """User scenario: speakers exchange sentences with no pauses. With
    MAX_SEGMENT_MS the continuous speech is split, so each speaker still gets
    their own label."""
    turns = [("A", 2.0), ("B", 2.0), ("A", 2.0)]  # back-to-back, no pauses
    audio = np.concatenate([_voice(s, d, seed=2000 + i) for i, (s, d) in enumerate(turns)])
    pattern = [True] * int(round(audio.size / FRAME))  # VAD sees continuous speech
    client = make_client(
        vad_factory=lambda: PatternVAD(pattern),
        settings=Settings(max_segment_ms=2000),
        speaker_factory=lambda: FrequencyEmbedder(),
    )
    with client.websocket_connect("/v1/stt/stream?diarize=true") as ws:
        events = _collect_stream_events(ws, audio)
    finals = [e for e in events if e["type"] == "final"]
    assert len(finals) == 3  # split by the cap, no content loss
    assert [e["speaker"] for e in finals] == ["Speaker 1", "Speaker 2", "Speaker 1"]
