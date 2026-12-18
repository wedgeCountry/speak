"""Minimal web example: STT + TTS through a running Speak server.

Serves one page with a text area, a record button and a speaker button.
The browser only talks to this app (minimal JSON); every call to the Speak
server happens here in Python:

    browser --JSON--> this app --HTTP--> Speak server (POST /v1/stt, /v1/tts)

Endpoints of this example app (the "JSON bridge"):

    GET  /            the page (index.html)
    GET  /api/status  {"available", "stt", "tts"} from Speak /health + /ready
    POST /api/stt     multipart WAV "file" -> {"text", "language"}   (Speak /v1/stt)
    POST /api/tts     JSON {"text"}          -> WAV audio              (Speak /v1/tts)

Run, with a Speak server already up (default http://127.0.0.1:8000):

    pip install -e .            # from the repo root, once
    pip install -r examples/web_stt_tts/requirements.txt
    python examples/web_stt_tts/main.py

Environment variables:

    SPEAK_BASE_URL   Speak server base URL   (default http://127.0.0.1:8000)
    SPEAK_API_KEY    Bearer key, if the Speak server requires one
    HOST / PORT      where this example app listens (default 127.0.0.1:8080)

Then open http://127.0.0.1:8080
"""
from __future__ import annotations

import os
from pathlib import Path

import httpx
from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.responses import FileResponse, JSONResponse, Response
from pydantic import BaseModel

SPEAK_BASE_URL = os.environ.get("SPEAK_BASE_URL", "http://127.0.0.1:8000").rstrip("/")
SPEAK_API_KEY = os.environ.get("SPEAK_API_KEY") or None
HOST = os.environ.get("HOST", "127.0.0.1")
PORT = int(os.environ.get("PORT", "8080"))

STATIC_DIR = Path(__file__).resolve().parent

app = FastAPI(title="speak-web-example")


def _headers() -> dict[str, str]:
    return {"Authorization": f"Bearer {SPEAK_API_KEY}"} if SPEAK_API_KEY else {}


@app.get("/", include_in_schema=False)
async def index() -> FileResponse:
    return FileResponse(STATIC_DIR / "index.html")


@app.get("/api/status")
async def status() -> JSONResponse:
    """Liveness + per-component readiness of the Speak server."""
    fallback = JSONResponse({"available": False, "stt": False, "tts": False})
    async with httpx.AsyncClient(timeout=5.0, headers=_headers()) as client:
        try:
            health = await client.get(f"{SPEAK_BASE_URL}/health")
            ready = await client.get(f"{SPEAK_BASE_URL}/ready")
        except httpx.HTTPError:
            return fallback
    if health.status_code != 200:
        return fallback
    if ready.status_code == 200:
        body = ready.json()
        return JSONResponse({"available": True, "stt": bool(body.get("stt")), "tts": bool(body.get("tts"))})
    # older server without /ready: alive means serving
    return JSONResponse({"available": True, "stt": True, "tts": True})


@app.post("/api/stt")
async def stt(file: UploadFile = File(...), language: str | None = None):
    """Forward a WAV recording to Speak's POST /v1/stt, return its JSON as-is."""
    data = await file.read()
    params = {"language": language} if language in ("en", "de", "auto") else None
    async with httpx.AsyncClient(timeout=120.0, headers=_headers()) as client:
        try:
            res = await client.post(
                f"{SPEAK_BASE_URL}/v1/stt",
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
    async with httpx.AsyncClient(timeout=120.0, headers=_headers()) as client:
        try:
            res = await client.post(f"{SPEAK_BASE_URL}/v1/tts", json={"text": req.text})
        except httpx.HTTPError as e:
            raise HTTPException(status_code=502, detail=f"Speak server unreachable: {e}") from e
    if res.status_code != 200:
        raise HTTPException(status_code=res.status_code, detail=res.text[:200])
    return Response(content=res.content, media_type="audio/wav")


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(app, host=HOST, port=PORT)
