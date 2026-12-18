"""Reusable web bridge for the voice companion, shipped in the wheel.

A consuming web app mounts ``create_bridge_router`` into its own FastAPI app and
serves its own page; the browser then talks only to that app (thin JSON/WS
bridge), never to the Speak server directly. All authorization — the
``Authorization: Bearer <SPEAK_API_KEY>`` header on every upstream HTTP and
WebSocket call — happens here in Python, because browsers cannot set WebSocket
headers and must never see the API key.

    browser --JSON/WS--> consuming app (this router) --HTTP/WS--> Speak server

The router serves no pages and holds no settings; the app provides:

- ``get_target``: ``() -> (base_url, api_key | None)`` for the configured Speak
  server (e.g. from env config or a per-user store),
- optionally ``auth``: a FastAPI dependency protecting the HTTP endpoints of
  the bridge (the consuming app's own session auth),
- optionally ``ws_guard``: ``async (ws) -> bool`` authorizing the WebSocket
  before accept (default: allow; the example runs loopback-only),
- optionally ``get_client_key``: ``(request_or_ws) -> str`` identifying the
  browser client for per-client state (default: one shared client).

Server-side policy implemented here (not in the JS client):

- **language chaining**: the STT stream runs with ``language=auto`` unless the
  client pins ``en``/``de``; every detected ``language`` in a relayed STT event
  is remembered per client and applied to ``POST /tts`` when the request does
  not name a language explicitly (the en/de voice loop),
- **session policy**: at most one active STT stream per client, a max session
  duration, and a max buffered-recording size,
- **upload cap** on ``POST /stt`` (mirrors Speak's ``MAX_UPLOAD_BYTES``).

Endpoints under ``prefix`` (default ``/api``):

    GET  /status            {"available", "stt", "tts"} from Speak /health + /ready
    POST /stt               multipart WAV "file" -> {"text", "language"}   (Speak /v1/stt)
    WS   /voice/stt/stream  owns the upstream session: PCM16 chunks (16 kHz mono) in,
                            partial/final/done JSON events out (Speak /v1/stt/stream).
                            If the upstream stream fails, falls back server-side to
                            POST /v1/stt with a WAV built via app.audio.wav_bytes.
    POST /tts               JSON {"text", "language"?} -> WAV audio       (Speak /v1/tts)
    POST /voice/test        JSON {"host", "port"} -> {"available", "stt", "tts"},
                            probed with the server-side configured API key
"""
from __future__ import annotations

import asyncio
import contextlib
import json
from collections.abc import Awaitable, Callable

import httpx
import websockets
from fastapi import APIRouter, Depends, File, HTTPException, Request, UploadFile, WebSocket
from fastapi.responses import JSONResponse, Response
from pydantic import BaseModel, Field

from .audio import wav_bytes

STT_SAMPLE_RATE = 16000
DEFAULT_MAX_UPLOAD_BYTES = 25 * 1024 * 1024
DEFAULT_MAX_SESSION_SECONDS = 300

GetTarget = Callable[[], "tuple[str, str | None]"]
WsGuard = Callable[[WebSocket], Awaitable[bool]]
ClientKey = Callable[..., str]


def _ws_url(base: str, path: str, language: str | None = None) -> str:
    uri = base.replace("https://", "wss://").replace("http://", "ws://") + path
    if language:
        uri += "?language=" + language
    return uri


def _validate_target(host: str, port: str) -> tuple[str, str]:
    host = host.strip()
    if "://" in host or not host:
        raise HTTPException(status_code=422, detail="Host without scheme (e.g. 127.0.0.1)")
    port = port.strip()
    if port and not port.isdigit():
        raise HTTPException(status_code=422, detail="Port must be numeric")
    return host, port


async def _probe(base: str, headers: dict[str, str]) -> dict:
    """Liveness + per-component readiness of a Speak server."""
    fallback = {"available": False, "stt": False, "tts": False}
    async with httpx.AsyncClient(timeout=5.0, headers=headers) as client:
        try:
            health = await client.get(f"{base}/health")
            ready = await client.get(f"{base}/ready")
        except httpx.HTTPError:
            return fallback
    if health.status_code != 200:
        return fallback
    if ready.status_code == 200:
        body = ready.json()
        return {"available": True, "stt": bool(body.get("stt")), "tts": bool(body.get("tts"))}
    # older server without /ready: alive means serving
    return {"available": True, "stt": True, "tts": True}


async def _stt_fallback(ws: WebSocket, base: str, headers: dict[str, str], received: bytearray) -> None:
    """Upstream STT stream unavailable: transcribe the buffered PCM16 recording
    via POST /v1/stt (WAV built with app.audio) and emit final/done to the client."""
    if not received:
        await ws.send_json({"type": "done"})
        return
    wav = wav_bytes(bytes(received), STT_SAMPLE_RATE)
    async with httpx.AsyncClient(timeout=120.0, headers=headers) as client:
        try:
            res = await client.post(f"{base}/v1/stt", files={"file": ("recording.wav", wav, "audio/wav")})
        except httpx.HTTPError:
            await ws.send_json({"type": "error", "message": "Speak server unreachable"})
            return
    if res.status_code == 200:
        text = res.json().get("text", "")
        if text:
            await ws.send_json({"type": "final", "text": text})
    else:
        await ws.send_json({"type": "error", "message": res.text[:200]})
    await ws.send_json({"type": "done"})


class VoiceTestRequest(BaseModel):
    """POST /voice/test: probe host/port from the settings form; the API key
    always comes from the server-side configured target, never from the client."""

    host: str = Field(min_length=1, max_length=255)
    port: str = Field(default="", max_length=10)


class TTSRequest(BaseModel):
    text: str
    language: str | None = None  # explicit en/de wins; otherwise the detected language is used


def create_bridge_router(
    get_target: GetTarget,
    *,
    prefix: str = "/api",
    auth=None,
    ws_guard: WsGuard | None = None,
    get_client_key: ClientKey | None = None,
    max_upload_bytes: int = DEFAULT_MAX_UPLOAD_BYTES,
    max_session_seconds: int = DEFAULT_MAX_SESSION_SECONDS,
) -> APIRouter:
    """Build the bridge router. See the module docstring for the contract."""
    router = APIRouter(prefix=prefix, tags=["webbridge"])
    http_deps = [Depends(auth)] if auth is not None else []
    max_stt_buffer_bytes = STT_SAMPLE_RATE * 2 * max(1, max_session_seconds)

    client_key = get_client_key or (lambda *a, **k: "default")
    last_language: dict[str, str] = {}  # per client: last language detected by STT
    active_sessions: set[str] = set()  # client keys with an open STT stream

    def _target() -> tuple[str, dict[str, str]]:
        base, key = get_target()
        headers = {"Authorization": f"Bearer {key}"} if key else {}
        return base.rstrip("/"), headers

    @router.get("/status", dependencies=http_deps)
    async def status() -> JSONResponse:
        base, headers = _target()
        return JSONResponse(await _probe(base, headers))

    @router.post("/voice/test", dependencies=http_deps)
    async def voice_test(req: VoiceTestRequest) -> dict:
        host, port = _validate_target(req.host, req.port)
        _, headers = _target()  # configured API key, server-side only
        return await _probe(f"http://{host}{':' + port if port else ''}", headers)

    @router.post("/stt", dependencies=http_deps)
    async def stt(file: UploadFile = File(...), language: str | None = None):
        data = await file.read(max_upload_bytes + 1)
        if len(data) > max_upload_bytes:
            raise HTTPException(status_code=413, detail="upload too large")
        params = {"language": language} if language in ("en", "de", "auto") else None
        base, headers = _target()
        async with httpx.AsyncClient(timeout=120.0, headers=headers) as client:
            try:
                res = await client.post(
                    f"{base}/v1/stt",
                    params=params,
                    files={"file": (file.filename or "recording.wav", data, "audio/wav")},
                )
            except httpx.HTTPError as e:
                raise HTTPException(status_code=502, detail=f"Speak server unreachable: {e}") from e
        if res.status_code == 503:
            raise HTTPException(status_code=503, detail="Speak server is still loading models")
        if res.status_code != 200:
            raise HTTPException(status_code=res.status_code, detail=res.text[:200])
        return res.json()  # {"text": ..., "language": ...}

    @router.post("/tts", dependencies=http_deps)
    async def tts(req: TTSRequest, request: Request) -> Response:
        base, headers = _target()
        body: dict = {"text": req.text}
        # explicit language wins; otherwise chain the language detected by this
        # client's last STT session (the en/de voice loop)
        lang = req.language if req.language in ("en", "de") else last_language.get(client_key(request))
        if lang:
            body["language"] = lang
        async with httpx.AsyncClient(timeout=120.0, headers=headers) as client:
            try:
                res = await client.post(f"{base}/v1/tts", json=body)
            except httpx.HTTPError as e:
                raise HTTPException(status_code=502, detail=f"Speak server unreachable: {e}") from e
        if res.status_code != 200:
            raise HTTPException(status_code=res.status_code, detail=res.text[:200])
        return Response(content=res.content, media_type="audio/wav")

    @router.websocket("/voice/stt/stream")
    async def stt_stream(ws: WebSocket, language: str | None = None) -> None:
        if ws_guard is not None and not await ws_guard(ws):
            await ws.close(code=4401)
            return
        await ws.accept()
        key = client_key(ws)
        if key in active_sessions:
            await ws.send_json({"type": "error", "message": "an STT session is already active for this client"})
            await ws.close(code=4409)
            return
        active_sessions.add(key)
        base, headers = _target()
        # no pinned language from the client -> let the server detect (auto)
        lang = language if language in ("en", "de", "auto") else "auto"
        uri = _ws_url(base, "/v1/stt/stream", lang)
        received = bytearray()
        client_done = asyncio.Event()
        client_gone = False
        overflow = False
        saw_done = False

        async def pump_frames(upstream) -> None:
            """Client -> upstream, buffering every PCM16 frame (capped); never dies
            on a dead upstream, so the fallback can transcribe `received` later."""
            nonlocal client_gone, overflow
            while True:
                msg = await ws.receive()
                if msg["type"] == "websocket.disconnect":
                    client_gone = True
                    client_done.set()
                    return
                data = msg.get("bytes")
                if data is not None:
                    if len(received) + len(data) > max_stt_buffer_bytes:
                        overflow = True
                        client_done.set()
                        with contextlib.suppress(Exception):
                            await upstream.close()
                        return
                    received.extend(data)
                    try:
                        await upstream.send(data)
                    except Exception:
                        pass
                    continue
                text = msg.get("text")
                if text is not None:
                    try:
                        await upstream.send(text)
                    except Exception:
                        pass
                    try:
                        if json.loads(text).get("type") == "end":
                            client_done.set()
                            return
                    except json.JSONDecodeError:
                        pass

        pump = None
        try:
            async def relay() -> None:
                nonlocal saw_done
                async with websockets.connect(uri, open_timeout=10, close_timeout=1, additional_headers=headers) as upstream:
                    nonlocal pump
                    pump = asyncio.create_task(pump_frames(upstream))
                    try:
                        async for message in upstream:
                            if isinstance(message, bytes):
                                await ws.send_bytes(message)
                            else:
                                try:
                                    ev = json.loads(message)
                                    if ev.get("type") in ("partial", "final") and ev.get("language"):
                                        last_language[key] = ev["language"]
                                    if ev.get("type") == "done":
                                        saw_done = True
                                except json.JSONDecodeError:
                                    pass
                                await ws.send_text(message)
                    finally:
                        try:
                            await asyncio.wait_for(client_done.wait(), timeout=30)
                        except asyncio.TimeoutError:
                            pass
                        pump.cancel()
                        await asyncio.gather(pump, return_exceptions=True)

            await asyncio.wait_for(relay(), timeout=max_session_seconds)
        except asyncio.TimeoutError:
            with contextlib.suppress(Exception):
                await ws.send_json({"type": "error", "message": "session too long"})
        except (OSError, websockets.WebSocketException):
            pass
        finally:
            active_sessions.discard(key)
        if pump is None:
            # upstream never connected: read client frames until end/disconnect
            while not client_done.is_set():
                msg = await ws.receive()
                if msg["type"] == "websocket.disconnect":
                    client_gone = True
                    break
                data = msg.get("bytes")
                if data is not None:
                    if len(received) + len(data) > max_stt_buffer_bytes:
                        overflow = True
                        break
                    received.extend(data)
                    continue
                text = msg.get("text")
                if text is not None:
                    try:
                        if json.loads(text).get("type") == "end":
                            break
                    except json.JSONDecodeError:
                        pass
        if overflow:
            with contextlib.suppress(Exception):
                await ws.send_json({"type": "error", "message": "recording too large"})
        elif not saw_done and not client_gone:
            with contextlib.suppress(Exception):
                await _stt_fallback(ws, base, headers, received)
        with contextlib.suppress(Exception):
            await ws.close()

    return router
