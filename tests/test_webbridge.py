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

from app.audio import wav_bytes
from app.webbridge import create_bridge_router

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
    async def stt(file: UploadFile = File(...)):
        return {"text": "stub transcript", "language": "en"}

    @app.post("/v1/tts")
    async def tts(req: dict):
        pcm = b"\x00\x01" * 24000
        return Response(content=wav_bytes(pcm, 24000), media_type="audio/wav")

    @app.websocket("/v1/stt/stream")
    async def stt_stream(ws: WebSocket):
        record.setdefault("ws_auth", []).append(ws.headers.get("authorization"))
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


def _make_client(port: int) -> TestClient:
    app = FastAPI()
    app.include_router(create_bridge_router(lambda: (f"http://127.0.0.1:{port}", API_KEY), prefix="/api"))
    return TestClient(app)


def test_status_aggregates_health_and_ready(stub_speak):
    _, port = stub_speak
    client = _make_client(port)
    resp = client.get("/api/status")
    assert resp.status_code == 200
    assert resp.json() == {"available": True, "stt": True, "tts": True}


def test_status_unavailable_when_speak_down():
    dead = _free_port()
    client = _make_client(dead)
    assert client.get("/api/status").json() == {"available": False, "stt": False, "tts": False}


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
    resp = client.post("/api/voice/test", json={"host": host, "port": p})
    assert resp.status_code == 200
    assert resp.json()["available"] is True
    # validation still applies
    assert client.post("/api/voice/test", json={"host": "http://x", "port": ""}).status_code == 422
    assert client.post("/api/voice/test", json={"host": "h", "port": "abc"}).status_code == 422


def test_voice_test_dead_port_reports_unavailable():
    dead = _free_port()
    client = _make_client(dead)
    resp = client.post("/api/voice/test", json={"host": "127.0.0.1", "port": str(dead)})
    assert resp.json() == {"available": False, "stt": False, "tts": False}


def test_stt_stream_relays_events_and_bearer_key(stub_speak):
    record, port = stub_speak
    record.setdefault("ws_auth", []).clear()
    client = _make_client(port)
    with client.websocket_connect("/api/voice/stt/stream") as ws:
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


def test_stt_stream_falls_back_to_wav_post_when_upstream_ws_broken(stub_speak):
    record, port = stub_speak
    record["ws_broken"] = True
    record.setdefault("stt_auth", []).clear()
    try:
        client = _make_client(port)
        with client.websocket_connect("/api/voice/stt/stream") as ws:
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
