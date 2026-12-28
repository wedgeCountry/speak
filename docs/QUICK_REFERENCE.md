# Quick Reference: STT / TTS over HTTP and WebSocket

One page to connect and parse. Full details: [AGENTS.md](AGENTS.md) (endpoint
reference, configuration), [REQUIREMENTS-fdc.md](REQUIREMENTS-fdc.md) (`WS /v1/chat`).

## Start the server

```sh
python -m uvicorn app.main:app --host 127.0.0.1 --port 8000
```

Base URL: `http://127.0.0.1:8000`, WebSocket base: `ws://127.0.0.1:8000`.
On first start models download from Hugging Face (can take minutes): poll
`GET /ready` until it returns `200` before sending requests. `GET /health`
(always unauthenticated) is a dependency-free liveness probe.

## Auth

If `SPEAK_API_KEY` is set, every `/v1` route — HTTP **and WebSocket** — requires
the header `Authorization: Bearer <key>`. A WebSocket handshake without a valid
key is closed with code `4401` (bad key) or `4403` (non-loopback peer without a
key configured). Browsers cannot set headers on `WebSocket`; proxy through a
server (see `examples/web_stt_tts`) or connect from a non-browser client. Without
`SPEAK_API_KEY`, only loopback peers may connect.

## Limits (all WebSockets)

Defaults: `WS_MAX_SECONDS=300`, `WS_MAX_FRAME_BYTES=1048576` (1 MiB per frame).
On violation the server sends `{"type": "error", "message": "session too long" |
"frame too large" | "session too large"}` and closes. `0` disables a limit.

## WS /v1/stt/stream — streaming speech-to-text

Connect: `ws://HOST:PORT/v1/stt/stream?language=en|de|auto&diarize=true`
- `language` optional (`auto` = detect on first segment via Silero, then pin);
  any other value closes the connection during the handshake.
- `diarize=true` optional; needs `SPEAKER_EMBEDDING_MODEL`, otherwise ignored.

Send:
- **binary frames**: PCM16, little-endian, mono, 16 kHz (≤ 1 MiB each)
- **one text frame** to finish: `{"type":"end"}`

Receive (JSON text frames):

| Event | Fields |
|---|---|
| `partial` | `type`, `text`, `language`; + `language_probability` on the detection event; + `speaker` if diarizing |
| `final` | `type`, `text`, `language`; + `language_probability` on the detection event; + `speaker`, `speaker_new` if diarizing |
| `speakers` | `type`, `speakers` (list of labels; diarize only, sent before `done`) |
| `done` | `type` only — session over |
| `error` | `type`, `message` (limit violation) |

`final` events fire after `SILENCE_MS` (default 800 ms) of sustained silence;
`partial` events at most every `PARTIAL_EVERY_MS` (default 2000 ms).

```python
import asyncio, json
import websockets

async def transcribe():
    async with websockets.connect("ws://127.0.0.1:8000/v1/stt/stream?language=auto") as ws:
        async def send():
            with open("audio.pcm", "rb") as f:
                while chunk := f.read(8000):          # 0.25 s of 16 kHz PCM16
                    await ws.send(chunk)
            await ws.send(json.dumps({"type": "end"}))
        sender = asyncio.create_task(send())
        async for msg in ws:
            event = json.loads(msg)
            if event["type"] in ("partial", "final"):
                print(event["type"], event["text"])
            elif event["type"] == "done":
                break
        await sender

asyncio.run(transcribe())
```

## WS /v1/tts/stream — streaming text-to-speech

Connect: `ws://HOST:PORT/v1/tts/stream?language=en|de` (`language` optional).

Receive first: `{"type": "start", "sample_rate": N, "format": "pcm16", "channels": 1}`
— all following binary frames are PCM16 mono at that sample rate (the `start`
event is authoritative; it depends on engine and voice).

Send (text frames):
- `{"type": "text", "text": "Hello.", "voice": "optional-voice-id"}` — may repeat; sentences are split and synthesized as they complete
- `{"type": "end"}` — flushes the remaining buffer, then the server replies `{"type": "done"}` and closes

Receive: binary PCM16 audio chunks, then `{"type": "done"}`; `{"type": "error", "message": ...}` on limit violations or engine errors.

```python
async def speak():
    async with websockets.connect("ws://127.0.0.1:8000/v1/tts/stream?language=en") as ws:
        print(await ws.recv())                       # {"type": "start", "sample_rate": ...}
        await ws.send(json.dumps({"type": "text", "text": "Hello world."}))
        await ws.send(json.dumps({"type": "end"}))
        pcm = b""
        async for msg in ws:
            if isinstance(msg, bytes):
                pcm += msg
            elif json.loads(msg)["type"] == "done":
                break
        open("out.pcm", "wb").write(pcm)
```

## Non-streaming shortcuts

- `POST /v1/stt?language=auto` — multipart WAV file → `{"text", "language", "language_probability"?}` (add `&diarize=true` for a `segments` list with `start`/`end`/`text`/`speaker`).
- `POST /v1/tts` — JSON `{"text", "voice"?, "language"?}` → WAV audio.

## Gotchas

- Always read the `start` event on the TTS stream before interpreting binary frames — the sample rate depends on the engine/language.
- An invalid `language` value is rejected at handshake time on WebSockets (connection closed), not with a JSON error.
- Frames larger than `WS_MAX_FRAME_BYTES` kill the session with an `error` event — chunk mic audio (e.g. 8–16 KB per frame).
- Markdown in TTS text is preprocessed automatically (headings/lists become pauses): see [MARKDOWN_TTS_QUICK_REFERENCE.md](MARKDOWN_TTS_QUICK_REFERENCE.md).
