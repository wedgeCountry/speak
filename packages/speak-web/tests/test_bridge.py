"""Tests for app.webbridge.create_bridge_router: the wheel-shipped Python bridge
that consuming web apps mount under their own page. Upstream is a real stub
Speak server on a loopback port, so the HTTP/WS proxying and the server-side
WAV fallback are exercised end to end."""
import json
import socket
import threading
import time

import httpx
import pytest
import uvicorn
from fastapi import FastAPI, File, UploadFile, WebSocket
from fastapi.responses import Response
from fastapi.testclient import TestClient

from speak_web._wav import wav_bytes
from speak_web.bridge import create_bridge_router

API_KEY = "test-secret"


def _free_port() -> int:
    s = socket.socket()
    s.bind(("127.0.0.1", 0))
    port = s.getsockname()[1]
    s.close()
    return port


def _make_stub_speak(record: dict) -> FastAPI:
    """Stub of the Speak server's /v1 interface; records Authorization headers."""
    app = FastAPI()

    @app.get("/health")
    async def health():
        return {"status": "ok"}

    @app.get("/ready")
    async def ready():
        return {"status": "ready", "stt": True, "tts": True, "chat": True}

    @app.post("/v1/stt")
    async def stt(file: UploadFile = File(...), diarize: bool = False):
        record.setdefault("stt_params", []).append({"diarize": diarize})
        if diarize:
            return {
                "text": "Hello world Hi",
                "language": "en",
                "segments": [
                    {"start": 0.0, "end": 1.0, "text": "Hello", "speaker": "Speaker 1"},
                    {"start": 1.0, "end": 2.0, "text": "world", "speaker": "Speaker 1"},
                    {"start": 2.0, "end": 3.0, "text": "Hi", "speaker": "Speaker 2"},
                ],
            }
        return {"text": "stub transcript", "language": "en"}

    @app.post("/v1/tts")
    async def tts(req: dict):
        record.setdefault("tts_body", []).append(req)
        pcm = b"\x00\x01" * 24000
        return Response(content=wav_bytes(pcm, 24000), media_type="audio/wav")

    @app.websocket("/v1/tts/stream")
    async def tts_stream(ws: WebSocket):
        record.setdefault("tts_ws_frames", []).append(ws.scope.get("path", ""))
        await ws.accept()
        await ws.send_json({"type": "start", "sample_rate": 24000, "format": "pcm16", "channels": 1})
        try:
            while True:
                msg = await ws.receive()
                if msg.get("text") is not None:
                    ctrl = json.loads(msg["text"])
                    record.setdefault("tts_ws_ctrl", []).append(ctrl)
                    if ctrl.get("type") == "text":
                        await ws.send_bytes(b"\x00\x01" * 2400)
                    elif ctrl.get("type") == "end":
                        await ws.send_json({"type": "done"})
                        break
        except Exception:
            pass

    @app.websocket("/v1/stt/stream")
    async def stt_stream(ws: WebSocket):
        record.setdefault("ws_auth", []).append(ws.headers.get("authorization"))
        qs = ws.scope.get("query_string", b"").decode()
        record.setdefault("ws_path", []).append(ws.scope.get("path", "") + ("?" + qs if qs else ""))
        await ws.accept()
        if record.get("ws_broken"):
            await ws.close()
            return
        try:
            while True:
                msg = await ws.receive()
                if msg.get("bytes") is not None:
                    await ws.send_json({"type": "partial", "text": "stu"})
                elif msg.get("text") is not None:
                    if json.loads(msg["text"]).get("type") == "end":
                        await ws.send_json({"type": "final", "text": "stub transcript", "language": "en"})
                        await ws.send_json({"type": "done"})
                        break
        except Exception:
            pass

    # capture the Authorization header on HTTP routes via middleware
    @app.middleware("http")
    async def capture_auth(request, call_next):
        resp = await call_next(request)
        auth = request.headers.get("authorization")
        if request.url.path == "/v1/stt":
            record.setdefault("stt_auth", []).append(auth)
        elif request.url.path == "/v1/tts":
            record.setdefault("tts_auth", []).append(auth)
        return resp

    return app


@pytest.fixture(scope="module")
def stub_speak():
    record: dict = {}
    port = _free_port()
    config = uvicorn.Config(_make_stub_speak(record), host="127.0.0.1", port=port, log_level="error")
    server = uvicorn.Server(config)
    threading.Thread(target=server.run, daemon=True).start()
    for _ in range(200):
        try:
            if httpx.get(f"http://127.0.0.1:{port}/health", timeout=0.5).status_code == 200:
                break
        except Exception:
            time.sleep(0.05)
    yield record, port
    server.should_exit = True


def _make_client(port: int, **router_kwargs) -> TestClient:
    app = FastAPI()
    app.include_router(
        create_bridge_router(lambda *a: (f"http://127.0.0.1:{port}", API_KEY), prefix="/api", **router_kwargs)
    )
    return TestClient(app)


def test_get_target_may_be_async(stub_speak):
    _, port = stub_speak
    app = FastAPI()

    async def target(scope):
        return f"http://127.0.0.1:{port}", API_KEY

    app.include_router(create_bridge_router(target, prefix="/api"))
    client = TestClient(app)
    resp = client.get("/api/status")
    assert resp.status_code == 200
    assert resp.json()["available"] is True


def test_status_aggregates_health_and_ready(stub_speak):
    _, port = stub_speak
    client = _make_client(port)
    resp = client.get("/api/status")
    assert resp.status_code == 200
    assert resp.json() == {"available": True, "stt": True, "tts": True, "chat": True}


def test_status_unavailable_when_speak_down():
    dead = _free_port()
    client = _make_client(dead)
    assert client.get("/api/status").json() == {"available": False, "stt": False, "tts": False, "chat": False}


def test_stt_forwards_wav_and_bearer_key(stub_speak):
    record, port = stub_speak
    record.setdefault("stt_auth", []).clear()
    client = _make_client(port)
    resp = client.post("/api/stt", files={"file": ("a.wav", b"RIFF" + b"\x00" * 100, "audio/wav")})
    assert resp.status_code == 200
    assert resp.json()["text"] == "stub transcript"
    assert record["stt_auth"][-1] == f"Bearer {API_KEY}"


def test_tts_returns_wav_and_bearer_key(stub_speak):
    record, port = stub_speak
    record.setdefault("tts_auth", []).clear()
    client = _make_client(port)
    resp = client.post("/api/tts", json={"text": "hello"})
    assert resp.status_code == 200
    assert resp.headers["content-type"].startswith("audio/wav")
    assert resp.content[:4] == b"RIFF"
    assert record["tts_auth"][-1] == f"Bearer {API_KEY}"


def test_voice_test_uses_server_side_key(stub_speak):
    record, port = stub_speak
    record.setdefault("tts_auth", []).clear()
    client = _make_client(port)
    host, _, p = f"127.0.0.1:{port}".partition(":")
    resp = client.post("/api/test", json={"host": host, "port": p})
    assert resp.status_code == 200
    assert resp.json()["available"] is True
    # validation still applies
    assert client.post("/api/test", json={"host": "http://x", "port": ""}).status_code == 422
    assert client.post("/api/test", json={"host": "h", "port": "abc"}).status_code == 422


def test_voice_test_dead_port_reports_unavailable():
    dead = _free_port()
    client = _make_client(dead)
    resp = client.post("/api/test", json={"host": "127.0.0.1", "port": str(dead)})
    assert resp.json() == {"available": False, "stt": False, "tts": False, "chat": False}


def test_stt_stream_relays_events_and_bearer_key(stub_speak):
    record, port = stub_speak
    record.setdefault("ws_auth", []).clear()
    client = _make_client(port)
    with client.websocket_connect("/api/stt/stream") as ws:
        ws.send_bytes(b"\x00\x01" * 1600)
        ws.send_text(json.dumps({"type": "end"}))
        events = []
        while True:
            ev = ws.receive_json()
            events.append(ev)
            if ev["type"] == "done":
                break
    assert any(e["type"] == "partial" for e in events)
    assert any(e["type"] == "final" and e["text"] == "stub transcript" for e in events)
    assert events[-1]["type"] == "done"
    assert record["ws_auth"][-1] == f"Bearer {API_KEY}"


def test_stt_upload_cap(stub_speak):
    _, port = stub_speak
    client = _make_client(port, max_upload_bytes=10)
    big = client.post("/api/stt", files={"file": ("a.wav", b"RIFF" + b"\x00" * 100, "audio/wav")})
    assert big.status_code == 413
    small = client.post("/api/stt", files={"file": ("a.wav", b"RIFF\x00\x00", "audio/wav")})
    assert small.status_code == 200


def test_stt_stream_defaults_to_language_auto(stub_speak):
    record, port = stub_speak
    record.setdefault("ws_path", []).clear()
    client = _make_client(port)
    with client.websocket_connect("/api/stt/stream") as ws:
        ws.send_text(json.dumps({"type": "end"}))
        while True:
            ev = ws.receive_json()
            if ev["type"] == "done":
                break
    assert any("language=auto" in p for p in record["ws_path"]), record["ws_path"]


def test_stt_stream_forwards_diarize_flag(stub_speak):
    record, port = stub_speak
    record.setdefault("ws_path", []).clear()
    client = _make_client(port)
    with client.websocket_connect("/api/stt/stream?diarize=true") as ws:
        ws.send_text(json.dumps({"type": "end"}))
        while True:
            ev = ws.receive_json()
            if ev["type"] == "done":
                break
    assert any("diarize=true" in p and "language=auto" in p for p in record["ws_path"]), record["ws_path"]


def test_stt_fallback_formats_diarized_segments(stub_speak):
    record, port = stub_speak
    record["ws_broken"] = True
    try:
        client = _make_client(port)
        with client.websocket_connect("/api/stt/stream?diarize=true") as ws:
            ws.send_bytes(b"\x00\x01" * 1600)
            ws.send_text(json.dumps({"type": "end"}))
            events = []
            while True:
                ev = ws.receive_json()
                events.append(ev)
                if ev["type"] in ("done", "error"):
                    break
        finals = [e for e in events if e["type"] == "final"]
        assert finals and finals[-1]["text"] == "Speaker 1: Hello world\nSpeaker 2: Hi", events
        assert events[-1]["type"] == "done"
        assert record["stt_params"][-1]["diarize"] is True
    finally:
        record["ws_broken"] = False


def test_detected_language_is_chained_to_tts(stub_speak):
    record, port = stub_speak
    record.setdefault("tts_body", []).clear()
    client = _make_client(port)
    # run an STT session; the stub's final event carries language "en"
    with client.websocket_connect("/api/stt/stream") as ws:
        ws.send_bytes(b"\x00\x01" * 1600)
        ws.send_text(json.dumps({"type": "end"}))
        while True:
            ev = ws.receive_json()
            if ev["type"] == "done":
                break
    # no explicit language -> the detected one is used
    assert client.post("/api/tts", json={"text": "hello"}).status_code == 200
    assert record["tts_body"][-1].get("language") == "en"
    # explicit language wins over the detected one
    assert client.post("/api/tts", json={"text": "hallo", "language": "de"}).status_code == 200
    assert record["tts_body"][-1].get("language") == "de"


def test_second_concurrent_stt_session_is_rejected(stub_speak):
    _, port = stub_speak
    client = _make_client(port)
    with client.websocket_connect("/api/stt/stream"):
        with client.websocket_connect("/api/stt/stream") as ws2:
            ev = ws2.receive_json()
            assert ev["type"] == "error"
            assert "already active" in ev["message"]


def test_stt_session_max_duration(stub_speak):
    _, port = stub_speak
    client = _make_client(port, max_session_seconds=1)
    with client.websocket_connect("/api/stt/stream") as ws:
        ws.send_bytes(b"\x00\x01" * 1600)  # keep it open, no end
        events = []
        while True:
            ev = ws.receive_json()
            events.append(ev)
            if ev["type"] == "error":
                break
        assert events[-1] == {"type": "error", "message": "session too long"}


def test_stt_buffer_cap(stub_speak):
    _, port = stub_speak
    # max_session_seconds=5 -> buffer cap = 16000*2*5 = 160000 bytes
    client = _make_client(port, max_session_seconds=5)
    with client.websocket_connect("/api/stt/stream") as ws:
        ws.send_bytes(b"\x00\x01" * 100000)  # 200000 bytes > cap
        ws.send_text(json.dumps({"type": "end"}))
        ev = ws.receive_json()
        assert ev == {"type": "error", "message": "recording too large"}


def test_tts_voice_selection_server_side(stub_speak):
    record, port = stub_speak
    record.setdefault("tts_body", []).clear()
    voices = {"de": "de-voice", "default": "default-voice"}
    client = _make_client(port, voices=voices)
    client.post("/api/tts", json={"text": "hallo", "language": "de"})
    assert record["tts_body"][-1].get("voice") == "de-voice"
    client.post("/api/tts", json={"text": "hello"})  # no language, nothing detected yet
    assert record["tts_body"][-1].get("voice") == "default-voice"
    client.post("/api/tts", json={"text": "hi", "language": "en", "voice": "custom"})
    assert record["tts_body"][-1].get("voice") == "custom"


def test_tts_cache_hits_same_text_language_voice(stub_speak):
    record, port = stub_speak
    record.setdefault("tts_body", []).clear()
    client = _make_client(port)
    r1 = client.post("/api/tts", json={"text": "cache me", "language": "en"})
    r2 = client.post("/api/tts", json={"text": "cache me", "language": "en"})
    assert r1.status_code == r2.status_code == 200
    assert r1.content == r2.content
    assert len(record["tts_body"]) == 1  # second call served from cache
    client.post("/api/tts", json={"text": "cache me", "language": "de"})  # different key
    assert len(record["tts_body"]) == 2


def test_tts_stream_proxies_pcm_and_injects_voice(stub_speak):
    record, port = stub_speak
    record.setdefault("tts_ws_ctrl", []).clear()
    client = _make_client(port, voices={"de": "de-voice"})
    with client.websocket_connect("/api/tts/stream?language=de") as ws:
        ws.send_text(json.dumps({"type": "text", "text": "Hallo Welt"}))
        ws.send_text(json.dumps({"type": "end"}))
        events = []
        pcm = b""
        while True:
            msg = ws.receive()
            if "bytes" in msg and msg["bytes"] is not None:
                pcm += msg["bytes"]
                continue
            ev = json.loads(msg["text"])
            events.append(ev)
            if ev["type"] == "done":
                break
    assert events[0]["type"] == "start" and events[0]["sample_rate"] == 24000
    assert events[-1]["type"] == "done"
    assert len(pcm) == 2400 * 2
    text_frames = [c for c in record["tts_ws_ctrl"] if c.get("type") == "text"]
    assert text_frames[0]["text"] == "Hallo Welt"
    assert text_frames[0]["voice"] == "de-voice"  # injected server-side


def test_stt_stream_falls_back_to_wav_post_when_upstream_ws_broken(stub_speak):
    record, port = stub_speak
    record["ws_broken"] = True
    record.setdefault("stt_auth", []).clear()
    try:
        client = _make_client(port)
        with client.websocket_connect("/api/stt/stream") as ws:
            ws.send_bytes(b"\x00\x01" * 1600)
            ws.send_text(json.dumps({"type": "end"}))
            events = []
            while True:
                ev = ws.receive_json()
                events.append(ev)
                if ev["type"] in ("done", "error"):
                    break
        # server-side fallback: buffered PCM16 went out as WAV via POST /v1/stt
        assert any(e["type"] == "final" and e["text"] == "stub transcript" for e in events)
        assert events[-1]["type"] == "done"
        assert record["stt_auth"][-1] == f"Bearer {API_KEY}"
    finally:
        record["ws_broken"] = False
