# Example: minimal web UI for a running Speak server (STT + TTS)

A single-page web app with a **text area**, a **microphone button** (speech-to-text),
a **speaker button** (text-to-speech) and a **burger menu** with the **Speak server
settings** (host / port + connection test), backed by a running [Speak](../../README.md)
server.

The app is built entirely from pieces shipped in the wheel, so other apps can reuse
them without re-implementation:

```
browser --JSON/WS--> this example app --HTTP/WS--> Speak server
```

- **`app.webbridge.create_bridge_router(get_target)`** (mounted here under `/api`)
  owns all communication with the Speak server. All authorization happens in Python:
  the `Authorization: Bearer <SPEAK_API_KEY>` header is attached server-side on every
  upstream HTTP *and* WebSocket call (browsers cannot set WebSocket headers, and the API
  key must never reach client-side JS). The WS endpoint `/api/voice/stt/stream` owns the
  upstream session and falls back server-side to `POST /v1/stt` (WAV built via
  `app.audio.wav_bytes`) if the upstream stream fails.
- **`app/webclient/`** (shipped as package data, served here under `/webclient/`) holds
  the credential-free JavaScript:
  - `speak_bridge.js` — protocol only: `createSpeakBridge({prefix})` → `voiceStatus()`,
    `transcribeAudio()`, `openSttStream()`, `synthesizeSpeech()`, `testVoiceServer()`;
  - `speak_client.js` — DOM-free client core: `Pcm16Streamer`, `encodeWav`, transcript
    helpers, and the `createSttRecorder()` / `createSpeaker()` factories.

This example adds only its own page and settings: `index.html` (markup), `client.ts`
(DOM shell wiring the wheel modules), `menu.js` (burger menu + settings overlay), and
`main.py` (mounts the bridge router, serves the assets, stores host/port in
`data/settings.json`). The API key comes from the `SPEAK_API_KEY` env var only and is
never sent to or stored in the browser.

## Behavior

- **Mic button**: mic → 16 kHz PCM16 → `WS /api/voice/stt/stream` → Speak
  `WS /v1/stt/stream`, with live `partial`/`final` transcripts inserted at the
  cursor; on stop the stream is finished (`{"type":"end"}` → `done`). If the upstream
  fails, the Python bridge transcribes the buffered recording via `POST /v1/stt`.
- **Speaker button**: text → `POST /api/tts` → Speak `POST /v1/tts` → play the WAV;
  a second click stops playback, and starting playback stops a running recording.
- **Settings** (burger menu → "Speak"): host/port (persisted in `data/settings.json`),
  read-only API-key indicator, and Test STT / Test TTS probing the form values with
  the server-side key via `POST /api/voice/test`.

## Bridge endpoints (provided by `app.webbridge`)

| Endpoint | Request | Response |
|---|---|---|
| `GET /api/status` | — | `{"available": bool, "stt": bool, "tts": bool}` |
| `POST /api/stt` | multipart WAV, field `file` | `{"text": str, "language": str}` |
| `WS /api/voice/stt/stream` | binary PCM16 chunks (16 kHz mono) + `{"type":"end"}` | JSON events `partial` / `final` / `done` |
| `POST /api/tts` | `{"text": str}` | WAV audio (`audio/wav`) |
| `POST /api/voice/test` | `{"host": str, "port": str}` (no key — server-side) | `{"available": bool, "stt": bool, "tts": bool}` |

The example additionally serves `GET /api/settings` / `PUT /api/settings`
(`{"host", "port", "api_key_set"}`; PUT takes `{"host", "port"}` only).

## Run

```bash
# 1. start a Speak server (repo root)
uvicorn app.main:app --host 127.0.0.1 --port 8000

# 2. start this example
pip install -e .                      # repo root, once
python examples/web_stt_tts/main.py  # listens on http://127.0.0.1:8080
```

Open <http://127.0.0.1:8080>, allow microphone access, press the mic button, speak,
press again — the transcript lands in the text area. Then press the speaker button to
hear it via the Speak server's TTS.

## Configuration (environment variables)

| Variable | Default | Meaning |
|---|---|---|
| `SPEAK_BASE_URL` | `http://127.0.0.1:8000` | initial Speak server (or `SPEAK_HOST` / `SPEAK_PORT`) |
| `SPEAK_API_KEY` | — | Bearer key for the Speak server; server-side only, never in the browser |
| `EXAMPLE_DATA_DIR` | `./data` next to `main.py` | where `settings.json` is stored |
| `HOST` / `PORT` | `127.0.0.1` / `8080` | where this example app listens |

## Tests

```bash
python -m pytest tests/test_webbridge.py   # Python bridge router (stub Speak server)
node --test tests/js/*.test.mjs           # shipped JS modules (zero npm deps)
```
