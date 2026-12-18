"""Minimal web example: STT + TTS through a running Speak server.

Serves one page with a text area, a microphone button, a speaker button and
a burger menu whose single entry opens the Speak server settings (the same
speech-mode / host / port / API key configuration the chat app offers under
"Voice"). The microphone and speaker buttons behave exactly like the chat
app's: streaming STT over a WebSocket proxy, system-speech fallback, live
transcripts at the cursor, recording suppressed during playback.

The browser only talks to this app (minimal JSON / WS); every call to the
Speak server happens here in Python:

    browser --JSON/WS--> this app --HTTP/WS--> Speak server

Endpoints of this example app (the "JSON bridge"):

    GET  /                    the page (index.html, loads bridge.js / menu.js / client.ts)
    GET  /api/status          {"available", "stt", "tts"} from Speak /health + /ready
    POST /api/stt             multipart WAV "file" -> {"text", "language"}   (Speak /v1/stt)
    WS   /api/voice/stt/stream  binary PCM16 chunks + {"type":"end"} -> JSON events (Speak /v1/stt/stream)
    POST /api/tts             JSON {"text"}          -> WAV audio              (Speak /v1/tts)
    GET  /api/settings        {"host", "port", "api_key_set", "speech_mode"} of the configured Speak server
    PUT  /api/settings         JSON {"host", "port", "api_key"?, "speech_mode"?} to save them (api_key is write-only)
    POST /api/voice/test      JSON {"host", "port", "api_key"} probe -> {"available", "stt", "tts"}

The Speak server is configured via the burger menu and persisted in
``data/settings.json`` next to this file (created on first save); without a
saved file the environment provides the defaults.

Run, with a Speak server already up (default http://127.0.0.1:8000):

    pip install -e .            # from the repo root, once
    pip install -r examples/web_stt_tts/requirements.txt
    python examples/web_stt_tts/main.py

Environment variables (initial defaults, overridable via the settings menu):

    SPEAK_BASE_URL   Speak server base URL   (default http://127.0.0.1:8000)
                     or SPEAK_HOST / SPEAK_PORT / SPEAK_API_KEY
    EXAMPLE_DATA_DIR where settings.json lives (default ./data next to main.py)
    HOST / PORT      where this example app listens (default 127.0.0.1:8080)

Then open http://127.0.0.1:8080
"""
from __future__ import annotations

import asyncio
import contextlib
import json
import os
from pathlib import Path
from urllib.parse import urlsplit

import httpx
import websockets
from fastapi import FastAPI, File, HTTPException, UploadFile, WebSocket
from fastapi.responses import FileResponse, JSONResponse, Response
from pydantic import BaseModel, Field

STATIC_DIR = Path(__file__).resolve().parent
DATA_DIR = Path(os.environ.get("EXAMPLE_DATA_DIR", str(STATIC_DIR / "data")))
SETTINGS_FILE = DATA_DIR / "settings.json"

HOST = os.environ.get("HOST", "127.0.0.1")
PORT = int(os.environ.get("PORT", "8080"))

SPEECH_MODES = ("system", "server", "none")

app = FastAPI(title="speak-web-example")


# --- Speak server configuration: saved file > environment > built-in default ---


def _env_defaults() -> dict[str, str]:
    base = os.environ.get("SPEAK_BASE_URL", "").strip()
    if base:
        parts = urlsplit(base if "://" in base else f"http://{base}")
        return {
            "host": parts.hostname or "127.0.0.1",
            "port": str(parts.port) if parts.port else "",
            "api_key": os.environ.get("SPEAK_API_KEY", "").strip(),
            "speech_mode": os.environ.get("SPEECH_MODE", "server").strip(),
        }
    return {
        "host": os.environ.get("SPEAK_HOST", "127.0.0.1").strip(),
        "port": os.environ.get("SPEAK_PORT", "8000").strip(),
        "api_key": os.environ.get("SPEAK_API_KEY", "").strip(),
        "speech_mode": os.environ.get("SPEECH_MODE", "server").strip(),
    }


def _load_settings() -> dict[str, str]:
    saved: dict = {}
    try:
        saved = json.loads(SETTINGS_FILE.read_text())
    except (OSError, json.JSONDecodeError):
        pass
    defaults = _env_defaults()
    mode = (saved.get("speech_mode") or defaults["speech_mode"] or "server").strip()
    return {
        "host": (saved.get("host") or defaults["host"] or "127.0.0.1").strip(),
        "port": (saved.get("port") or defaults["port"] or "8000").strip(),
        "api_key": str(saved.get("api_key", defaults["api_key"])).strip(),
        "speech_mode": mode if mode in SPEECH_MODES else "server",
    }


def _base_url(host: str, port: str) -> str:
    return f"http://{host}{':' + port if port else ''}"


def _ws_url(host: str, port: str, path: str, language: str | None = None) -> str:
    base = _base_url(host, port)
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


def _speak_target() -> tuple[str, dict[str, str]]:
    """Effective (base_url, auth headers) of the configured Speak server."""
    s = _load_settings()
    headers = {"Authorization": f"Bearer {s['api_key']}"} if s["api_key"] else {}
    return _base_url(s["host"], s["port"]), headers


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


# --- the page and the JSON bridge ---


@app.get("/", include_in_schema=False)
async def index() -> FileResponse:
    return FileResponse(STATIC_DIR / "index.html")


# page assets; client.ts is plain-JS-syntax TypeScript served as text/javascript
# so the example runs without a build step
@app.get("/{asset}", include_in_schema=False)
async def page_asset(asset: str) -> FileResponse:
    if asset in ("bridge.js", "menu.js", "client.ts"):
        return FileResponse(STATIC_DIR / asset, media_type="text/javascript")
    raise HTTPException(status_code=404)


@app.get("/api/status")
async def status() -> JSONResponse:
    base, headers = _speak_target()
    return JSONResponse(await _probe(base, headers))


class SettingsOut(BaseModel):
    host: str
    port: str
    api_key_set: bool
    speech_mode: str


@app.get("/api/settings")
async def get_settings() -> SettingsOut:
    s = _load_settings()
    return SettingsOut(host=s["host"], port=s["port"], api_key_set=bool(s["api_key"]), speech_mode=s["speech_mode"])


class SettingsUpdate(BaseModel):
    host: str = Field(min_length=1, max_length=255)
    port: str = Field(default="", max_length=10)
    api_key: str | None = Field(default=None, max_length=255)  # write-only: None = keep, "" = clear
    speech_mode: str | None = None


@app.put("/api/settings")
async def put_settings(req: SettingsUpdate) -> SettingsOut:
    host, port = _validate_target(req.host, req.port)
    if req.speech_mode is not None and req.speech_mode not in SPEECH_MODES:
        raise HTTPException(status_code=422, detail="speech_mode must be one of system, server, none")
    saved: dict = {}
    try:
        saved = json.loads(SETTINGS_FILE.read_text())
    except (OSError, json.JSONDecodeError):
        pass
    saved["host"] = host
    saved["port"] = port
    if req.api_key is not None:
        saved["api_key"] = req.api_key.strip()
    if req.speech_mode is not None:
        saved["speech_mode"] = req.speech_mode
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    SETTINGS_FILE.write_text(json.dumps(saved))
    s = _load_settings()
    return SettingsOut(host=s["host"], port=s["port"], api_key_set=bool(s["api_key"]), speech_mode=s["speech_mode"])


class VoiceTestRequest(BaseModel):
    """POST /api/voice/test: probe a Speak server with the values from the settings form."""

    host: str = Field(min_length=1, max_length=255)
    port: str = Field(default="", max_length=10)
    api_key: str = Field(default="", max_length=255)


@app.post("/api/voice/test")
async def voice_test(req: VoiceTestRequest) -> dict:
    host, port = _validate_target(req.host, req.port)
    headers = {"Authorization": f"Bearer {req.api_key.strip()}"} if req.api_key.strip() else {}
    return await _probe(_base_url(host, port), headers)


@app.websocket("/api/voice/stt/stream")
async def stt_stream(ws: WebSocket, language: str | None = None) -> None:
    """WS proxy to the Speak server's /v1/stt/stream: PCM16 chunks in, JSON events out.

    Ends when the upstream ends (after the done event) or the client disconnects.
    """
    await ws.accept()
    s = _load_settings()
    headers = {"Authorization": f"Bearer {s['api_key']}"} if s["api_key"] else {}
    lang = language if language in ("en", "de", "auto") else None
    uri = _ws_url(s["host"], s["port"], "/v1/stt/stream", lang)
    try:
        async with websockets.connect(uri, open_timeout=10, close_timeout=1, additional_headers=headers) as upstream:

            async def client_to_upstream() -> None:
                while True:
                    msg = await ws.receive()
                    if msg["type"] == "websocket.disconnect":
                        break
                    data = msg.get("bytes")
                    if data is not None:
                        await upstream.send(data)
                        continue
                    text = msg.get("text")
                    if text is not None:
                        await upstream.send(text)

            pump = asyncio.create_task(client_to_upstream())
            try:
                async for message in upstream:
                    if isinstance(message, bytes):
                        await ws.send_bytes(message)
                    else:
                        await ws.send_text(message)
            finally:
                pump.cancel()
                await asyncio.gather(pump, return_exceptions=True)
    except (OSError, websockets.WebSocketException):
        pass
    finally:
        with contextlib.suppress(Exception):
            await ws.close()


@app.post("/api/stt")
async def stt(file: UploadFile = File(...), language: str | None = None):
    """Forward a WAV recording to Speak's POST /v1/stt, return its JSON as-is."""
    data = await file.read()
    params = {"language": language} if language in ("en", "de", "auto") else None
    base, headers = _speak_target()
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


class TTSRequest(BaseModel):
    text: str


@app.post("/api/tts")
async def tts(req: TTSRequest) -> Response:
    """Forward text to Speak's POST /v1/tts, return the WAV audio."""
    base, headers = _speak_target()
    async with httpx.AsyncClient(timeout=120.0, headers=headers) as client:
        try:
            res = await client.post(f"{base}/v1/tts", json={"text": req.text})
        except httpx.HTTPError as e:
            raise HTTPException(status_code=502, detail=f"Speak server unreachable: {e}") from e
    if res.status_code != 200:
        raise HTTPException(status_code=res.status_code, detail=res.text[:200])
    return Response(content=res.content, media_type="audio/wav")


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(app, host=HOST, port=PORT)
