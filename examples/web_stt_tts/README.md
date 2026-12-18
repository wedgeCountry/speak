# Example: minimal web UI for a running Speak server (STT + TTS)

A single-page web app with a **text area**, a **record button** (speech-to-text),
a **speaker button** (text-to-speech) and a **burger menu** whose single entry
opens the **Speak server settings** — the same host / port / API key
configuration the chat app offers in its burger menu under "Voice"
(`voiceHost` / `voicePort` / `voiceApiKey` + connection test there), backed by
a running [Speak](../../README.md) server. The record/speaker flows are the
same ones the chat app's microphone and speaker buttons use
(`recorder.js` / `ttsDetectionService.js` there), but reduced to the essentials:

```
browser --minimal JSON--> this example app --HTTP--> Speak server
```

The browser never talks to the Speak server directly. All core functionality —
status check, WAV forwarding, TTS request — lives in the Python backend
(`main.py`); the page (`index.html`) only exchanges minimal JSON with it.

## The JSON bridge (browser ↔ example app)

| Endpoint | Request | Response |
|---|---|---|
| `GET /api/status` | — | `{"available": bool, "stt": bool, "tts": bool}` |
| `POST /api/stt` | multipart WAV, field `file` | `{"text": str, "language": str}` |
| `POST /api/tts` | `{"text": str}` | WAV audio (`audio/wav`) |
| `GET /api/settings` | — | `{"host": str, "port": str, "api_key_set": bool}` (the key itself is never returned) |
| `PUT /api/settings` | `{"host": str, "port": str, "api_key"?: str}` | same as GET; `api_key` is write-only (`""` clears a saved key) |
| `POST /api/voice/test` | `{"host": str, "port": str, "api_key": str}` | `{"available": bool, "stt": bool, "tts": bool}` — probes the values from the form, like the chat app's "Test" button |

The configured Speak server is persisted in `data/settings.json` next to
`main.py` (created on first save, override the location with
`EXAMPLE_DATA_DIR`). `/api/status`, `/api/stt` and `/api/tts` always use the
configured server; without a saved file the environment defaults apply.

## What the backend forwards to the Speak server

| Example endpoint | Speak endpoint | Notes |
|---|---|---|
| `GET /api/status` | `GET /health` + `GET /ready` | readiness per component (`stt`/`tts`) |
| `POST /api/stt` | `POST /v1/stt` (multipart WAV) | non-streaming transcription |
| `POST /api/tts` | `POST /v1/tts` (`{"text": ...}`) | non-streaming synthesis, WAV out |

The streaming counterparts (`WS /v1/stt/stream`, `WS /v1/tts/stream`, see
[docs/AGENTS.md](../../docs/AGENTS.md)) are left out on purpose to keep the
example minimal; the chat app shows how to use them.

## Run

```bash
# 1. start a Speak server (repo root)
uvicorn app.main:app --host 127.0.0.1 --port 8000

# 2. start this example
pip install -e .                      # repo root, once
pip install -r examples/web_stt_tts/requirements.txt
python examples/web_stt_tts/main.py   # listens on http://127.0.0.1:8080
```

Open <http://127.0.0.1:8080>, allow microphone access, press **Record**, speak,
press **Stop** — the transcript lands in the text area. Edit if needed, then
press **Speak** to hear it via the Speak server's TTS.

## Configuration (environment variables)

| Variable | Default | Meaning |
|---|---|---|
| `SPEAK_BASE_URL` | `http://127.0.0.1:8000` | initial Speak server (or use `SPEAK_HOST` / `SPEAK_PORT` / `SPEAK_API_KEY`) |
| `EXAMPLE_DATA_DIR` | `./data` next to `main.py` | where `settings.json` is stored |
| `HOST` / `PORT` | `127.0.0.1` / `8080` | where this example app listens |
