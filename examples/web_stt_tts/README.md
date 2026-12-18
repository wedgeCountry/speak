# Example: minimal web UI for a running Speak server (STT + TTS)

A single-page web app with a **text area**, a **microphone button** (speech-to-text),
a **speaker button** (text-to-speech) and a **burger menu** whose single entry
opens the **Speak settings** — the same speech-mode / host / port / API key
configuration the chat app offers in its burger menu under "Voice"
(`speechMode` radios + `voiceHost` / `voicePort` / `voiceApiKey` + connection
test there), backed by a running [Speak](../../README.md) server.

The microphone and speaker buttons behave **exactly like the chat app's**
(`recorder.js` / `voice.js` / `ttsDetectionService.js` there, ported 1:1):

- **Streaming STT**: mic audio is downsampled to 16 kHz PCM16 and streamed over
  `WS /api/voice/stt/stream` (proxied to the Speak server's `WS /v1/stt/stream`),
  with live `partial`/`final` transcripts inserted at the cursor; on stop the
  stream is finished (`{"type":"end"}` → `done`). If the stream breaks, the
  whole recording is posted as WAV to `POST /api/stt` (Speak `/v1/stt`) instead.
- **Two modes**: "Server (Speak)" or "System API (browser SpeechRecognition /
  speechSynthesis)", with automatic fallback to the other mode when the
  selected one is unavailable, plus "Off"; the setting lives in the burger menu.
- **Playback wins over recording**: starting the speaker button stops a running
  recording (`discard`), and pressing the mic button during playback shows an
  error — just like the chat app.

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
| `WS /api/voice/stt/stream` | binary PCM16 chunks (16 kHz mono) + `{"type":"end"}` | JSON events `partial` / `final` / `done` |
| `POST /api/tts` | `{"text": str}` | WAV audio (`audio/wav`) |
| `GET /api/settings` | — | `{"host": str, "port": str, "api_key_set": bool, "speech_mode": str}` (the key itself is never returned) |
| `PUT /api/settings` | `{"host": str, "port": str, "api_key"?: str, "speech_mode"?: str}` | same as GET; `api_key` is write-only (`""` clears a saved key) |
| `POST /api/voice/test` | `{"host": str, "port": str, "api_key": str}` | `{"available": bool, "stt": bool, "tts": bool}` — probes the values from the form, like the chat app's "Test" button |

The configured Speak server is persisted in `data/settings.json` next to
`main.py` (created on first save, override the location with
`EXAMPLE_DATA_DIR`). `/api/status`, `/api/stt` and `/api/tts` always use the
configured server; without a saved file the environment defaults apply.

## What the backend forwards to the Speak server

| Example endpoint | Speak endpoint | Notes |
|---|---|---|
| `GET /api/status` | `GET /health` + `GET /ready` | readiness per component (`stt`/`tts`) |
| `POST /api/stt` | `POST /v1/stt` (multipart WAV) | non-streaming transcription (fallback) |
| `WS /api/voice/stt/stream` | `WS /v1/stt/stream` | streaming transcription with live partials; Bearer key added server-side |
| `POST /api/tts` | `POST /v1/tts` (`{"text": ...}`) | non-streaming synthesis, WAV out |

The streaming TTS counterpart (`WS /v1/tts/stream`, see
[docs/AGENTS.md](../../docs/AGENTS.md)) is left out on purpose to keep the
example's design minimal; the chat app shows how to use it.

## Files

| File | Role |
|---|---|
| `main.py` | the whole backend: serves the page, the JSON/WS bridge endpoints, proxies STT/TTS to the Speak server |
| `index.html` | markup + CSS only, loads the client module |
| `bridge.js` | browser ↔ example-backend bridge: `voiceStatus`, `transcribeAudio`, `openSttStream`, settings get/save, voice test |
| `menu.js` | burger menu + Speak settings overlay (speech mode, host/port, API key, connection test) |
| `client.ts` | main client: speech-mode/availability logic, microphone button (recorder), speaker button (TTS) — ported 1:1 from the chat app |

`client.ts` is written in plain-JS syntax (valid TypeScript) and served as
`text/javascript`, so the example runs without a build step.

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
| `SPEAK_BASE_URL` | `http://127.0.0.1:8000` | initial Speak server (or use `SPEAK_HOST` / `SPEAK_PORT` / `SPEAK_API_KEY` / `SPEECH_MODE`) |
| `EXAMPLE_DATA_DIR` | `./data` next to `main.py` | where `settings.json` is stored |
| `HOST` / `PORT` | `127.0.0.1` / `8080` | where this example app listens |
