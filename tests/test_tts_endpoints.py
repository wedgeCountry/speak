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


def test_take_complete_sentences_abbreviation_not_split():
    done, rest = take_complete_sentences("Mr. Smith arrived. He left.")
    assert done == ["Mr. Smith arrived.", "He left."]
    assert rest == ""
    done, rest = take_complete_sentences("Dr. No went home.")
    assert done == ["Dr. No went home."]
    assert rest == ""


def test_take_complete_sentences_decimal_not_split():
    done, rest = take_complete_sentences("Pi is 3.14. And more.")
    assert done == ["Pi is 3.14.", "And more."]
    assert rest == ""


def test_take_complete_sentences_lowercase_continuation_kept_together():
    done, rest = take_complete_sentences("He left. she stayed.")
    assert done == ["He left. she stayed."]
    assert rest == ""


def test_take_complete_sentences_quoted_terminal():
    done, rest = take_complete_sentences('He said "Hi." Then left.')
    assert done == ['He said "Hi."', "Then left."]
    assert rest == ""


def test_take_complete_sentences_multiple_open_tail():
    done, rest = take_complete_sentences("One. Two. Three")
    assert done == ["One.", "Two."]
    assert rest == "Three"


def test_take_complete_sentences_empty():
    assert take_complete_sentences("") == ([], "")


def test_take_complete_sentences_incremental_stream():
    emitted = []
    buf = ""
    for chunk in ["Mr. Sm", "ith went", " home. He", " left."]:
        buf += chunk
        done, buf = take_complete_sentences(buf)
        emitted.extend(done)
    assert emitted == ["Mr. Smith went home.", "He left."]
    assert buf == ""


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


def test_tts_stream_abbreviation_not_split_into_chunks():
    client = make_client()
    with client.websocket_connect("/v1/tts/stream") as ws:
        ws.receive_json()
        ws.send_text('{"type": "text", "text": "Mr. Smith arrived. He left."}')
        first = ws.receive()
        second = ws.receive()
        assert first.get("bytes") is not None and len(first["bytes"]) > 0
        assert second.get("bytes") is not None and len(second["bytes"]) > 0
        ws.send_text('{"type": "end"}')
        done = ws.receive_json()
        assert done == {"type": "done"}


def test_tts_stream_lowercase_continuation_single_chunk():
    client = make_client()
    with client.websocket_connect("/v1/tts/stream") as ws:
        ws.receive_json()
        ws.send_text('{"type": "text", "text": "He left. she stayed."}')
        msg = ws.receive()
        assert msg.get("bytes") is not None and len(msg["bytes"]) > 0
        ws.send_text('{"type": "end"}')
        done = ws.receive_json()
        assert done == {"type": "done"}


def test_tts_stream_decimal_not_split():
    client = make_client()
    with client.websocket_connect("/v1/tts/stream") as ws:
        ws.receive_json()
        ws.send_text('{"type": "text", "text": "Pi is 3.14 today. It is fine."}')
        first = ws.receive()
        second = ws.receive()
        assert first.get("bytes") is not None and len(first["bytes"]) > 0
        assert second.get("bytes") is not None and len(second["bytes"]) > 0
        ws.send_text('{"type": "end"}')
        done = ws.receive_json()
        assert done == {"type": "done"}
