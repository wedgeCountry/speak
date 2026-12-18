# Example: web UI for a running Speak server

A minimal page with a **text area**, a **microphone button** (STT), a **speaker
button** (TTS) and a **burger menu** with the Speak server settings (host/port +
connection test). It is built entirely from the pieces shipped in the wheel —
see [EMBEDDING.md](EMBEDDING.md) for the architecture and how to embed them in
your own web app.

## Run

```bash
# 1. start a Speak server (repo root)
uvicorn app.main:app --host 127.0.0.1 --port 8000

# 2. start this example
pip install -e .                      # repo root, once
python examples/web_stt_tts/main.py  # listens on http://127.0.0.1:8080
```

Open <http://127.0.0.1:8080>, allow microphone access, press the mic button and
speak — the transcript appears live in the text area. Press the speaker button
to hear it back via the Speak server's TTS.

## Configuration (environment variables)

| Variable | Default | Meaning |
|---|---|---|
| `SPEAK_BASE_URL` | `http://127.0.0.1:8000` | initial Speak server (or `SPEAK_HOST` / `SPEAK_PORT`) |
| `SPEAK_API_KEY` | — | Bearer key for the Speak server (server-side only, never in the browser) |
| `EXAMPLE_DATA_DIR` | `./data` next to `main.py` | where `settings.json` (host/port) is stored |
| `HOST` / `PORT` | `127.0.0.1` / `8080` | where this example listens |

## Files

| File | Role |
|---|---|
| `main.py` | mounts the wheel's bridge router (`speak_web.bridge`) + this app's own `/api/settings`, serves the page and JS assets |
| `index.html` | markup + CSS only |
| `client.ts` | thin DOM shell wiring the wheel's JS modules |
| `menu.js` | burger menu + settings overlay |

The reusable JS (`speak_bridge.js`, `speak_client.js`) is served from the
installed package under `/webclient/` — not duplicated here.

## Tests

```bash
python -m pytest tests/test_webbridge.py   # bridge router (stub Speak server)
node --test tests/js/*.test.mjs           # shipped JS modules, zero npm deps
```
