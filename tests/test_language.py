import io
import wave

import pytest
from starlette.websockets import WebSocketDisconnect

from app.config import Settings
from conftest import FRAME, SR, make_client, make_wav_pcm


def make_wav_bytes(seconds, sr=SR):
    buf = io.BytesIO()
    with wave.open(buf, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(sr)
        w.writeframes(make_wav_pcm(seconds, sr=sr))
    return buf.getvalue()


def test_stt_accepts_language_de():
    client = make_client()
    resp = client.post(
        "/v1/stt?language=de",
        files={"file": ("audio.wav", make_wav_bytes(1.5), "audio/wav")},
    )
    assert resp.status_code == 200
    assert client.app.state.stt.languages[-1] == "de"


def test_stt_accepts_language_en():
    client = make_client()
    resp = client.post(
        "/v1/stt?language=en",
        files={"file": ("audio.wav", make_wav_bytes(1.5), "audio/wav")},
    )
    assert resp.status_code == 200
    assert client.app.state.stt.languages[-1] == "en"


def test_stt_rejects_unsupported_language():
    client = make_client()
    resp = client.post(
        "/v1/stt?language=fr",
        files={"file": ("audio.wav", make_wav_bytes(1.5), "audio/wav")},
    )
    assert resp.status_code == 422


def test_stt_defaults_to_settings_language():
    client = make_client(settings=Settings(stt_language="de"))
    resp = client.post(
        "/v1/stt",
        files={"file": ("audio.wav", make_wav_bytes(1.5), "audio/wav")},
    )
    assert resp.status_code == 200
    assert client.app.state.stt.languages[-1] == "de"


def test_stt_stream_accepts_language():
    pattern = [True] * 10 + [False] * 30
    client = make_client(vad_pattern=pattern)
    with client.websocket_connect("/v1/stt/stream?language=de") as ws:
        chunk = make_wav_pcm(FRAME / SR)
        for _ in pattern:
            ws.send_bytes(chunk)
        ws.send_text('{"type": "end"}')
        while True:
            ev = ws.receive_json()
            if ev["type"] == "done":
                break
    assert "de" in client.app.state.stt.languages


def test_stt_stream_rejects_unsupported_language():
    client = make_client()
    with pytest.raises(WebSocketDisconnect):
        with client.websocket_connect("/v1/stt/stream?language=fr"):
            pass


def test_tts_accepts_language_de():
    client = make_client()
    resp = client.post("/v1/tts", json={"text": "Hallo Welt.", "language": "de"})
    assert resp.status_code == 200
    assert resp.headers["content-type"] == "audio/wav"
    assert client.app.state.tts.languages == ["de"]


def test_tts_accepts_language_en():
    client = make_client()
    resp = client.post("/v1/tts", json={"text": "Hello world.", "language": "en"})
    assert resp.status_code == 200
    assert client.app.state.tts.languages == ["en"]


def test_tts_rejects_unsupported_language():
    client = make_client()
    resp = client.post("/v1/tts", json={"text": "Bonjour.", "language": "fr"})
    assert resp.status_code == 422


def test_tts_defaults_to_no_language():
    client = make_client()
    resp = client.post("/v1/tts", json={"text": "Hello world."})
    assert resp.status_code == 200
    assert client.app.state.tts.languages == [None]


def test_tts_stream_accepts_language():
    client = make_client()
    with client.websocket_connect("/v1/tts/stream?language=de") as ws:
        start = ws.receive_json()
        assert start["type"] == "start"
        ws.send_text('{"type": "text", "text": "Hallo Welt."}')
        msg = ws.receive()
        assert msg.get("bytes") is not None
        ws.send_text('{"type": "end"}')
        done = ws.receive_json()
        assert done == {"type": "done"}
    assert "de" in client.app.state.tts.languages


def test_tts_stream_rejects_unsupported_language():
    client = make_client()
    with pytest.raises(WebSocketDisconnect):
        with client.websocket_connect("/v1/tts/stream?language=fr"):
            pass
