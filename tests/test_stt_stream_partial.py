"""Regression tests for incremental partial transcription.

A partial tick must transcribe only the audio appended since the previous
tick and emit the accumulated preview text.  Re-transcribing the whole
growing segment on every tick makes the total work quadratic in the
utterance length: on a slow (CPU) model the server event loop starves,
keepalive pings go unanswered and a long single-speaker stream dies
mid-speech.
"""

import asyncio
import socket
import threading
import time

import numpy as np
import pytest

from app.config import Settings
from app.main import create_app
from app.stt import STTStreamSession
from app.vad import Endpointing
from conftest import FRAME, SR, FakeLID, FakeTTS, make_client


class AlwaysSpeechVAD:
    def reset(self):
        pass

    def __call__(self, frame):
        return True


class PatternVAD:
    def __init__(self, pattern):
        self.pattern = list(pattern)
        self.pos = 0

    def reset(self):
        pass

    def __call__(self, frame):
        v = self.pattern[self.pos] if self.pos < len(self.pattern) else False
        self.pos += 1
        return v


class RecordingSTT:
    """Fake engine that records how much audio each transcribe call received."""

    sample_rate = SR

    def __init__(self, delay_s: float = 0.0):
        self.inputs: list[float] = []
        self.delay_s = delay_s

    def transcribe(self, audio, language=None, vad=True):
        seconds = audio.size / SR
        self.inputs.append(seconds)
        if self.delay_s:
            time.sleep(self.delay_s)
        return f"t{len(self.inputs)}" if seconds >= 0.1 else ""

    def detect_language(self, audio):
        return "en", 0.99


def make_session(engine, vad, partial_every_ms=2000, max_segment_ms=0):
    endpointing = Endpointing(
        vad,
        sample_rate=SR,
        min_speech_ms=250,
        silence_ms=800,
        speech_pad_ms=300,
        max_segment_ms=max_segment_ms,
    )
    return STTStreamSession(engine, endpointing, language="en", partial_every_ms=partial_every_ms)


def feed_seconds(session, seconds):
    events = []
    pcm = np.zeros(int(seconds * SR), dtype="<i2").tobytes()
    for i in range(0, len(pcm), FRAME * 2):
        events.extend(session.feed(pcm[i : i + FRAME * 2]))
    return events


def test_partial_ticks_transcribe_only_new_audio():
    engine = RecordingSTT()
    session = make_session(engine, AlwaysSpeechVAD())
    events = feed_seconds(session, 10.0)
    partials = [e for e in events if e["type"] == "partial"]
    assert partials
    # every partial tick transcribes at most one tick interval of new audio
    # (plus one frame of slack), no matter how long the segment has grown
    assert all(seconds <= 2.1 for seconds in engine.inputs), engine.inputs
    # total preview work stays linear in the streamed audio (was quadratic)
    assert sum(engine.inputs) <= 1.5 * 10.0, engine.inputs
    # the final still transcribes the whole segment authoritatively
    finish_events = session.finish()
    assert any(e["type"] == "final" for e in finish_events)
    assert engine.inputs[-1] == pytest.approx(10.0, abs=0.1)


def test_partial_text_accumulates_across_ticks():
    engine = RecordingSTT()
    session = make_session(engine, AlwaysSpeechVAD())
    events = feed_seconds(session, 7.0)
    partials = [e["text"] for e in events if e["type"] == "partial"]
    assert len(partials) == len(engine.inputs)
    for i, text in enumerate(partials):
        assert text == " ".join(f"t{j + 1}" for j in range(i + 1))


def test_partial_state_resets_between_segments():
    pattern = (
        [True] * int(round(3.0 * SR / FRAME))
        + [False] * int(round(1.2 * SR / FRAME))
        + [True] * int(round(3.0 * SR / FRAME))
        + [False] * int(round(1.5 * SR / FRAME))
    )
    engine = RecordingSTT()
    session = make_session(engine, PatternVAD(pattern))
    pcm = np.zeros(len(pattern) * FRAME, dtype="<i2").tobytes()
    events = []
    for i in range(0, len(pcm), FRAME * 2):
        events.extend(session.feed(pcm[i : i + FRAME * 2]))
    events.extend(session.finish())

    kinds = [e["type"] for e in events]
    first_final = kinds.index("final")
    before = [e["text"] for e in events[:first_final] if e["type"] == "partial"]
    after = [e["text"] for e in events[first_final:] if e["type"] == "partial"]
    assert before and after
    # the second segment's preview starts fresh: a single new chunk, no text
    # carried over from the first segment, then accumulates from there
    assert " " not in after[0]
    assert after[0] not in before
    for prev, cur in zip(after, after[1:]):
        assert cur.startswith(prev + " ")


def test_long_continuous_stream_bounded_work_over_websocket():
    """Full-stack regression: 50 s of continuous speech must not cause
    quadratic re-transcription (pre-fix: ~625 s of audio transcribed)."""
    engine = RecordingSTT()
    client = make_client(stt_engine=engine, vad_factory=lambda: AlwaysSpeechVAD())
    pcm = np.zeros(50 * SR, dtype="<i2").tobytes()
    with client.websocket_connect("/v1/stt/stream?language=en") as ws:
        for i in range(0, len(pcm), 2 * SR):
            ws.send_bytes(pcm[i : i + 2 * SR])
        ws.send_text('{"type": "end"}')
        events = []
        while True:
            ev = ws.receive_json()
            events.append(ev)
            if ev["type"] == "done":
                break
    assert events[-1]["type"] == "done"
    assert any(e["type"] == "final" for e in events)
    assert sum(engine.inputs) <= 3 * 50.0, sum(engine.inputs)
    # every partial tick transcribes a constant-bounded amount of new audio
    # (2 s tick interval + one 1 s message of frame-alignment slack), never a
    # growing re-transcription of the whole segment; the last call is the final
    assert all(seconds <= 3.1 for seconds in engine.inputs[:-1]), engine.inputs


def _free_port():
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def test_slow_transcription_does_not_block_event_loop():
    """A single slow transcription must not starve the WebSocket loop: with
    the old synchronous feed the keepalive pings went unanswered and the
    connection died mid-stream."""
    import uvicorn
    from websockets.asyncio.client import connect

    port = _free_port()
    app = create_app(
        settings=Settings(),
        stt_engine=RecordingSTT(delay_s=3.0),
        tts_engine=FakeTTS(),
        vad_factory=lambda: AlwaysSpeechVAD(),
        lid_factory=lambda: FakeLID(),
        llm_client=object(),
    )
    server = uvicorn.Server(uvicorn.Config(app, host="127.0.0.1", port=port, log_level="error"))
    thread = threading.Thread(target=server.run, daemon=True)
    thread.start()
    deadline = time.monotonic() + 15
    while not server.started:
        if time.monotonic() > deadline:
            pytest.fail("server did not start")
        time.sleep(0.05)

    async def run_client():
        uri = f"ws://127.0.0.1:{port}/v1/stt/stream?language=en"
        async with connect(uri, ping_interval=0.5, ping_timeout=1.0) as ws:
            pcm = np.zeros(int(2.5 * SR), dtype="<i2").tobytes()
            for i in range(0, len(pcm), 2 * SR):
                await ws.send(pcm[i : i + 2 * SR])
            await asyncio.sleep(4.0)  # the partial transcription blocks for 3 s
            await ws.send('{"type": "end"}')
            events = []
            while True:
                ev = await ws.recv()
                events.append(ev)
                if '"done"' in ev:
                    return events

    try:
        events = asyncio.run(asyncio.wait_for(run_client(), timeout=30))
    finally:
        server.should_exit = True
        thread.join(timeout=5)
    assert any('"final"' in e for e in events)
    assert '"done"' in events[-1]
