"""Example web app: a page with a text area, a microphone button, a speaker
button and a burger menu with the Speak server settings, built entirely from
the wheel-shipped pieces:

- ``speak_web.bridge.create_bridge_router`` (mounted under /api) owns all
  communication with the Speak server — including the API key, which lives only
  here in Python (env ``SPEAK_API_KEY``), never in the browser;
- ``speak_web.webclient`` provides the JavaScript (``/webclient/speak_bridge.js``,
  ``/webclient/speak_client.js``), served from the installed package;
- this file only adds the page (``index.html``), the DOM shell (``client.ts``,
  ``menu.js``) and the app's own settings storage (``/api/settings``).

Run, with a Speak server already up (default http://127.0.0.1:8000):

    pip install -e .            # from the repo root, once
    python examples/web_stt_tts/main.py

Environment variables:

    SPEAK_BASE_URL / SPEAK_HOST / SPEAK_PORT   initial Speak server (default http://127.0.0.1:8000)
    SPEAK_API_KEY                              Bearer key for the Speak server (server-side only)
    EXAMPLE_DATA_DIR                           where settings.json lives (default ./data next to main.py)
    HOST / PORT                                where this example listens (default 127.0.0.1:8080)

Then open http://127.0.0.1:8080
"""
from __future__ import annotations

import json
import os
from importlib.resources import files
from pathlib import Path
from urllib.parse import urlsplit

from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse, Response
from pydantic import BaseModel, Field

from speak_web.bridge import create_bridge_router

STATIC_DIR = Path(__file__).resolve().parent
DATA_DIR = Path(os.environ.get("EXAMPLE_DATA_DIR", str(STATIC_DIR / "data")))
SETTINGS_FILE = DATA_DIR / "settings.json"

HOST = os.environ.get("HOST", "127.0.0.1")
PORT = int(os.environ.get("PORT", "8080"))

WEBCLIENT_ASSETS = ("speak_bridge.js", "speak_client.js")

app = FastAPI(title="speak-web-example")


# --- the example's own settings: host/port only; the API key is env-only ---


def _env_defaults() -> dict[str, str]:
    base = os.environ.get("SPEAK_BASE_URL", "").strip()
    if base:
        parts = urlsplit(base if "://" in base else f"http://{base}")
        return {
            "host": parts.hostname or "127.0.0.1",
            "port": str(parts.port) if parts.port else "",
        }
    return {
        "host": os.environ.get("SPEAK_HOST", "127.0.0.1").strip(),
        "port": os.environ.get("SPEAK_PORT", "8000").strip(),
    }


def _load_settings() -> dict[str, str]:
    saved: dict = {}
    try:
        saved = json.loads(SETTINGS_FILE.read_text())
    except (OSError, json.JSONDecodeError):
        pass
    defaults = _env_defaults()
    return {
        "host": (saved.get("host") or defaults["host"] or "127.0.0.1").strip(),
        "port": (saved.get("port") or defaults["port"] or "8000").strip(),
    }


def _speak_target() -> tuple[str, str | None]:
    s = _load_settings()
    base = f"http://{s['host']}{':' + s['port'] if s['port'] else ''}"
    return base, os.environ.get("SPEAK_API_KEY", "").strip() or None


app.include_router(create_bridge_router(lambda *a: _speak_target(), prefix="/api"))


class SettingsOut(BaseModel):
    host: str
    port: str
    api_key_set: bool  # the key itself is server-side only and never returned


class SettingsUpdate(BaseModel):
    host: str = Field(min_length=1, max_length=255)
    port: str = Field(default="", max_length=10)


@app.get("/api/settings")
async def get_settings() -> SettingsOut:
    s = _load_settings()
    return SettingsOut(host=s["host"], port=s["port"], api_key_set=bool(os.environ.get("SPEAK_API_KEY")))


@app.put("/api/settings")
async def put_settings(req: SettingsUpdate) -> SettingsOut:
    host = req.host.strip()
    if "://" in host or not host:
        raise HTTPException(status_code=422, detail="Host without scheme (e.g. 127.0.0.1)")
    port = req.port.strip()
    if port and not port.isdigit():
        raise HTTPException(status_code=422, detail="Port must be numeric")
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    SETTINGS_FILE.write_text(json.dumps({"host": host, "port": port}))
    return SettingsOut(host=host, port=port, api_key_set=bool(os.environ.get("SPEAK_API_KEY")))


# --- the page and its assets ---


@app.get("/", include_in_schema=False)
async def index() -> FileResponse:
    return FileResponse(STATIC_DIR / "index.html")


@app.get("/client.ts", include_in_schema=False)
async def client_ts() -> Response:
    return Response(content=(STATIC_DIR / "client.ts").read_bytes(), media_type="text/javascript")


@app.get("/menu.js", include_in_schema=False)
async def menu_js() -> Response:
    return Response(content=(STATIC_DIR / "menu.js").read_bytes(), media_type="text/javascript")


@app.get("/webclient/{name}", include_in_schema=False)
async def webclient_asset(name: str) -> Response:
    if name in WEBCLIENT_ASSETS:
        return Response(content=bytes(files("speak_web.webclient").joinpath(name).read_bytes()), media_type="text/javascript")
    raise HTTPException(status_code=404)


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(app, host=HOST, port=PORT)
