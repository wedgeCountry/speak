import io
import wave

from app.tts import take_complete_sentences
from conftest import make_client


def test_take_complete_sentences():
    done, rest = take_complete_sentences("Hello world. This is")
    assert done == ["Hello world."]
    assert rest == "This is"
    done, rest = take_complete_sentences("Hello world.")
    assert done == ["Hello world."]
    assert rest == ""
    done, rest = take_complete_sentences("No terminator yet")
    assert done == []
    assert rest == "No terminator yet"


def test_tts_non_streaming_returns_wav():
    client = make_client()
    resp = client.post("/v1/tts", json={"text": "Hello there."})
    assert resp.status_code == 200
    assert resp.headers["content-type"] == "audio/wav"
    with wave.open(io.BytesIO(resp.content), "rb") as w:
        assert w.getframerate() == 24000
        assert w.getnchannels() == 1
        assert w.getnframes() > 0


def test_tts_stream_sends_audio_chunks_then_done():
    client = make_client()
    with client.websocket_connect("/v1/tts/stream") as ws:
        start = ws.receive_json()
        assert start == {"type": "start", "sample_rate": 24000, "format": "pcm16", "channels": 1}
        ws.send_text('{"type": "text", "text": "First sentence. Second part"}')
        msg = ws.receive()
        assert msg.get("bytes") is not None and len(msg["bytes"]) > 0
        ws.send_text('{"type": "text", "text": " continues here."}')
        msg = ws.receive()
        assert msg.get("bytes") is not None and len(msg["bytes"]) > 0
        ws.send_text('{"type": "end"}')
        done = ws.receive_json()
        assert done == {"type": "done"}


def test_tts_stream_end_only():
    client = make_client()
    with client.websocket_connect("/v1/tts/stream") as ws:
        ws.receive_json()
        ws.send_text('{"type": "text", "text": "Tail without punctuation"}')
        ws.send_text('{"type": "end"}')
        msg = ws.receive()
        assert msg.get("bytes") is not None
        done = ws.receive_json()
        assert done == {"type": "done"}
