"""Tests for the hardened /v1 interface: bearer auth (HTTP + WS), loopback-only
fallback, resource limits, /ready, /metrics (see docs/interface.md)."""

import json
import time

import pytest
from fastapi import HTTPException
from starlette.datastructures import Headers
from starlette.websockets import WebSocketDisconnect

from app.config import Settings
from app.main import create_app
from app.security import WsGuard, check_auth
from conftest import FRAME, SR, FakeLID, FakeSTT, FakeTTS, make_client, make_wav_bytes, make_wav_pcm

KEY = "test-speak-key"
AUTH = {"Authorization": f"Bearer {KEY}"}


def make_authed_client(**kwargs):
    kwargs.setdefault("settings", Settings(api_key=KEY))
    client = make_client(**kwargs)
    client.headers.update(AUTH)
    return client


def test_health_is_open_without_key():
    client = make_client()
    assert client.get("/health").status_code == 200


def test_v1_http_requires_key_when_set():
    client = make_client(settings=Settings(api_key=KEY))
    assert client.post("/v1/stt", files={"file": ("a.wav", make_wav_bytes(0.5), "audio/wav")}).status_code == 401
    assert client.post("/v1/tts", json={"text": "hi"}).status_code == 401
    assert client.get("/ready").status_code == 401
    assert client.get("/v1/metrics").status_code == 401
    client.headers.update(AUTH)
    ready = client.get("/ready")
    assert ready.status_code == 200
    # fake engines are injected, llm is not -> stt/tts ready, chat not
    assert ready.json() == {"status": "ready", "stt": True, "tts": True, "chat": False}
    assert client.post("/v1/tts", json={"text": "hi"}).status_code == 200


def test_wrong_key_rejected():
    client = make_client(settings=Settings(api_key=KEY))
    client.headers.update({"Authorization": "Bearer wrong"})
    assert client.get("/ready").status_code == 401


def test_ws_requires_key_when_set():
    client = make_client(settings=Settings(api_key=KEY))
    with pytest.raises(WebSocketDisconnect) as exc:
        with client.websocket_connect("/v1/stt/stream"):
            pass
    assert exc.value.code == 4401
    client.headers.update(AUTH)
    with client.websocket_connect("/v1/stt/stream") as ws:
        ws.send_text(json.dumps({"type": "end"}))
        ev = ws.receive_json()
    assert ev["type"] == "done"


def test_loopback_only_without_key():
    # no key + loopback peer (testclient) -> allowed
    check_auth(Headers({}), "testclient", None)
    # no key + remote peer -> 403
    with pytest.raises(HTTPException) as exc:
        check_auth(Headers({}), "10.0.0.5", None)
    assert exc.value.status_code == 403
    # key set + remote peer with valid key -> allowed
    check_auth(Headers({"authorization": f"Bearer {KEY}"}), "10.0.0.5", KEY)
    # no key + allow_no_key -> remote peer allowed
    check_auth(Headers({}), "10.0.0.5", None, allow_no_key=True)


def test_refuses_non_loopback_bind_without_key():
    with pytest.raises(RuntimeError):
        create_app(settings=Settings(host="0.0.0.0"), stt_engine=FakeSTT(), tts_engine=FakeTTS(),
                   vad_factory=lambda: None, lid_factory=lambda: FakeLID(), llm_client=None)


def test_allow_no_api_key_permits_non_loopback_bind():
    app = create_app(settings=Settings(host="0.0.0.0", allow_no_api_key=True),
                     stt_engine=FakeSTT(), tts_engine=FakeTTS(),
                     vad_factory=lambda: None, lid_factory=lambda: FakeLID(), llm_client=None)
    assert app is not None


def test_allow_no_api_key_defaults_to_false():
    import os
    os.environ.pop("SPEAK_ALLOW_NO_API_KEY", None)
    assert Settings.from_env().allow_no_api_key is False
    os.environ["SPEAK_ALLOW_NO_API_KEY"] = "1"
    try:
        assert Settings.from_env().allow_no_api_key is True
    finally:
        del os.environ["SPEAK_ALLOW_NO_API_KEY"]


def test_upload_cap_413():
    client = make_authed_client(settings=Settings(api_key=KEY, max_upload_bytes=64))
    res = client.post("/v1/stt", files={"file": ("a.wav", make_wav_bytes(0.5), "audio/wav")})
    assert res.status_code == 413


def test_ws_frame_too_large_sends_error_event():
    client = make_authed_client(settings=Settings(api_key=KEY, ws_max_frame_bytes=100))
    with client.websocket_connect("/v1/stt/stream") as ws:
        ws.send_bytes(b"\x00" * 200)
        ev = ws.receive_json()
    assert ev["type"] == "error"
    assert ev["message"] == "frame too large"


def test_ws_max_duration_sends_error_event():
    # sub-second limit keeps the test fast (no real waiting)
    client = make_authed_client(settings=Settings(api_key=KEY, ws_max_seconds=0.05))
    with client.websocket_connect("/v1/stt/stream") as ws:
        time.sleep(0.1)
        ws.send_bytes(make_wav_pcm(FRAME / SR))
        ev = ws.receive_json()
    assert ev["type"] == "error"
    assert ev["message"] == "session too long"


def test_metrics_count_sessions():
    client = make_authed_client()
    with client.websocket_connect("/v1/stt/stream") as ws:
        ws.send_text(json.dumps({"type": "end"}))
        while ws.receive_json()["type"] != "done":
            pass
    m = client.get("/v1/metrics").json()
    assert m["stt_stream_sessions"] == 1
    assert m["stt_stream_ended"] == 1


def test_ws_guard_unit():
    g = WsGuard(max_seconds=60, max_frame_bytes=10, max_bytes=20)
    assert g.check_frame({"bytes": b"x" * 10}) is None
    assert g.check_frame({"bytes": b"x" * 11}) == "frame too large"
    assert g.check_frame({"text": "xxxxx"}) is None
    assert g.check_frame({"text": "x" * 10}) == "session too large"
    assert not g.expired


def test_ws_guard_expiry_with_fake_clock():
    now = [1000.0]
    g = WsGuard(max_seconds=30, max_frame_bytes=10, max_bytes=100, clock=lambda: now[0])
    assert not g.expired
    now[0] += 31
    assert g.expired
    # 0 = no deadline
    g2 = WsGuard(max_seconds=0, max_frame_bytes=10, max_bytes=100, clock=lambda: now[0])
    now[0] += 10_000
    assert not g2.expired
