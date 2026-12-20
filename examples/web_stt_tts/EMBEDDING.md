# Embedding the Speak web client in your own web app

The `voice-companion` wheel ships everything a web app needs to talk to a
running Speak server — no page is served by Speak itself, and no API key ever
reaches the browser:

```
browser --JSON/WS--> your app (bridge router + your page) --HTTP/WS--> Speak server
```

Two shipped pieces:

| Piece | Location in wheel | What it is |
|---|---|---|
| **Web bridge** (Python) | `speak_web.bridge.create_bridge_router` | FastAPI router owning all Speak communication and all policy |
| **Web client** (JS) | `speak_web.webclient/` (`speak_bridge.js`, `speak_client.js`) | credential-free ES modules: protocol + DOM-free recorder/speaker core |

## 1. Mount the bridge router in your FastAPI app

```python
from fastapi import FastAPI
from speak_web.bridge import create_bridge_router

app = FastAPI()

# your own config/store decides which Speak server and which API key to use
app.include_router(create_bridge_router(
    lambda: (SPEAK_BASE_URL, SPEAK_API_KEY),
    prefix="/api",
    voices={"de": "de-voice", "default": "default-voice"},  # optional per-language voices
))
```

`create_bridge_router(get_target, *, prefix="/api", auth=None, ws_guard=None,
get_client_key=None, max_upload_bytes=…, max_session_seconds=…,
voices=None, tts_cache_entries=128, tts_cache_max_bytes=64MB)`:

- `get_target()` → `(base_url, api_key | None)` — called per request, so per-user
  overrides work (pass `get_client_key` to key per-client state by user/session).
- `auth` — a FastAPI dependency (e.g. your session auth) protecting the bridge's
  HTTP endpoints; `ws_guard` — `async (ws) -> bool` for the WebSocket.

Endpoints provided under the prefix:

| Endpoint | Purpose |
|---|---|
| `GET /api/status` | `{available, stt, tts}` — from Speak `/health` + `/ready` |
| `WS /api/stt/stream` | streaming STT: PCM16 16 kHz mono in, `partial`/`final`/`done` out; server-side WAV fallback if the upstream fails; `?diarize=true` is forwarded to Speak (speaker-labelled events, also in the fallback) |
| `POST /api/stt` | non-streaming STT (multipart WAV), upload-capped |
| `POST /api/tts` | `{text, language?, voice?}` → WAV; chains the detected language and picks the voice server-side; responses cached (LRU) |
| `WS /api/tts/stream` | streaming TTS: `{type:"text"}` frames in, `start` + PCM16 + `done` out; voice injected server-side |
| `POST /api/test` | `{host, port}` → probe with the server-side key (never send the key from the browser) |

Server-side policy included: Bearer auth on every upstream call (HTTP and WS),
`language=auto` STT with detected-language chaining into TTS, per-language voice
selection, TTS response cache, one STT session per client, session duration and
recording-size caps, upload cap.

## 2. Serve and use the shipped JS modules

Locate the files in the installed wheel and serve them from your app (any path
works — pass the same base to `createSpeakBridge`):

```python
from importlib.resources import files
from fastapi.responses import Response

@app.get("/webclient/{name}")
async def webclient(name: str):
    if name in ("speak_bridge.js", "speak_client.js"):
        return Response(content=files("speak_web.webclient").joinpath(name).read_bytes(),
                        media_type="text/javascript")
    raise HTTPException(404)
```

Then in your page:

```html
<script type="module" src="/your-client.js"></script>
```

```js
import { createSpeakBridge } from "/webclient/speak_bridge.js";
import { createSttRecorder, createSpeaker } from "/webclient/speak_client.js";

const bridge = createSpeakBridge({ prefix: "/api" });
const recorder = createSttRecorder(textarea, { bridge, onError: showError });
const speaker  = createSpeaker({ bridge, onError: showError,
                                 onRecordingStop: (o) => recorder.stop(o) });

micBtn.onclick   = () => recorder.toggle();
speakBtn.onclick = () => speaker.isSpeaking() ? speaker.stop() : speaker.speak(textarea.value, speakBtn);
```

- `speak_bridge.js` — protocol only: `voiceStatus()`, `transcribeAudio()`,
  `openSttStream()` (accepts `language` and `diarize` options),
  `openTtsStream()` (streaming TTS; PCM chunks via `onPcm`),
  `synthesizeSpeech()`, `testVoiceServer()`. No DOM, no credentials.
- `speak_client.js` — DOM-free core: `Pcm16Streamer` (mic → 16 kHz PCM16),
  `encodeWav`, `joinTranscript`/`spliceAtCursor`, and the `createSttRecorder` /
  `createSpeaker` factories above. The recorder renders live partial/final
  transcripts at the input's cursor; pass `diarize: true` (or a getter, read
  when each recording starts) to render speaker turns as `Speaker N: text`
  with a new line per speaker. The speaker plays the returned WAV and
  stopping playback is a second click.

Deliberately **not** shipped: any HTML, menu, or settings UI — that stays in
your app (see `web_stt_tts/` for a minimal example: `index.html` + `menu.js` +
`client.ts` DOM shell). Downsampling stays client-side on purpose (6× less
bandwidth than raw Float32); transcript accumulation stays client-side too
(`joinTranscript`), because cumulative text per event would grow quadratically.

## 3. Tests

```bash
python -m pytest tests/test_webbridge.py   # bridge router against a stub Speak server
node --test tests/js/*.test.mjs           # shipped JS modules (zero npm deps)
```

See [README.md](README.md) in this directory for the complete runnable example.
