# speak-web

Embeddable web bridge + JS client for a running [voice-companion](../..) (speak) server.
The speak server runs independently; this wheel only contains the pieces a web
app needs to talk to it:

- **`speak_web.bridge.create_bridge_router(get_target, ...)`** — a FastAPI router
  owning all communication with the speak server (Bearer auth server-side on
  HTTP *and* WS, STT stream session with server-side WAV fallback, TTS with
  language chaining / voice selection / response cache, session policy, upload
  cap). Mount it under your app's prefix, e.g. `prefix="/api/voice"`.
- **`speak_web.webclient/`** — credential-free ES modules (`speak_bridge.js`,
  `speak_client.js`), shipped as package data; serve them via
  `importlib.resources.files("speak_web.webclient")`.

See [examples/web_stt_tts](../../examples/web_stt_tts/) in the speak repo for a
complete runnable app and the embedding manual (`EMBEDDING.md`).

## Tests

```bash
pip install -e ".[dev]"
python -m pytest tests/ -q
node --test tests/js/*.test.mjs
```
