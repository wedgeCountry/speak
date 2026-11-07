# voice-companion

Local voice companion service on a single GPU machine. Four endpoints:

| Endpoint | Mode | Input | Output |
|---|---|---|---|
| `POST /v1/stt` | non-streaming | multipart WAV file | JSON `{"text": ...}` |
| `WS /v1/stt/stream` | streaming | binary PCM16 chunks (16 kHz mono) + `{"type":"end"}` | JSON events `partial` / `final` / `done` |
| `POST /v1/tts` | non-streaming | JSON `{"text": ..., "voice": ..., "language": ...}` | WAV audio |
| `WS /v1/tts/stream` | streaming | JSON `{"type":"text","text":...}` chunks + `{"type":"end"}` | `start` event, binary PCM16 chunks (24 kHz), `done` |

## Languages

All four endpoints accept an optional `language` parameter: `en` (English) or
`de` (German). Any other value is rejected (422 on HTTP, connection closed on
WebSocket). It is a query parameter on `/v1/stt` and both WebSocket endpoints
(e.g. `POST /v1/stt?language=de`, `WS /v1/tts/stream?language=de`) and a
field in the `/v1/tts` JSON body. When omitted, the server defaults apply
(`STT_LANGUAGE` / `TTS_LANG_CODE`). STT passes the code straight to the
transcriber; TTS maps `en` to Kokoro lang code `a` and `de` to `de`.

### Automatic language detection

The STT endpoints also accept `language=auto` (or omit the parameter when
`STT_LANGUAGE` is unset) to detect the spoken language automatically,
restricted to `en`/`de`:

- `POST /v1/stt?language=auto` detects the language with the Whisper model's
  built-in detector and returns
  `{"text": ..., "language": "de", "language_probability": 0.93}`.
- `WS /v1/stt/stream?language=auto` detects the language with a Silero
  language classifier (`app/lid.py`) on the first speech segment, pins it for
  the rest of the session, and includes `language` in every `partial` /
  `final` event (`language_probability` on the event where detection
  happened).

An explicit `en`/`de` always wins over detection. The detected language can
be passed on to the TTS endpoints for a full en/de voice loop.

## Silence handling

Streaming STT runs a Silero VAD frame classifier plus an endpointing state
machine (`app/vad.py`). A segment is only finalized after `SILENCE_MS`
(default 800 ms) of sustained silence, so mid-sentence pauses do not cut the
utterance. Segments shorter than `MIN_SPEECH_MS` (250 ms) are discarded as
noise, and `SPEECH_PAD_MS` (300 ms) of pre-speech audio is kept so word
onsets are not clipped. Non-streaming STT uses faster-whisper's VAD filter
with the same thresholds.

## Sentence splitting

Streaming TTS splits the text buffer into sentences before synthesis
(`app/tts.py`). A split point is a `[.!?]` followed by whitespace and a
capitalized next word, excluding a built-in abbreviation list (`Mr.`, `Dr.`,
`etc.`, ...). Decimals like `3.14` are never split, and a lowercase word
after a terminator (`"He left. she stayed."`) is kept in the same sentence.

## Run

```bash
pip install -e ".[dev]"
uvicorn app.main:app --host 127.0.0.1 --port 8000
```

Configuration via environment variables: `STT_MODEL`, `STT_DEVICE`,
`STT_COMPUTE_TYPE`, `STT_LANGUAGE`, `TTS_VOICE`, `TTS_LANG_CODE`,
`SILENCE_MS`, `MIN_SPEECH_MS`, `SPEECH_PAD_MS`, `PARTIAL_EVERY_MS`.

Engines are pluggable: `create_app(stt_engine=..., tts_engine=..., vad_factory=...)`
accepts any object implementing the protocols in `app/stt.py` / `app/tts.py` /
`app/vad.py`.

## Test

```bash
python -m pytest tests/
```
