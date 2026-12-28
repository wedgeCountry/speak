# AGENTS.md

Everything about this repository beyond the minimal [README.md](../README.md):
endpoint reference, configuration, setup, architecture, and dev/agent setup.
For a one-page cheat sheet with copy-pasteable clients for the HTTP/WebSocket
endpoints, see [QUICK_REFERENCE.md](QUICK_REFERENCE.md).

## Endpoints

| Endpoint | Mode | Input | Output |
|---|---|---|---|
| `POST /v1/stt` | non-streaming | multipart WAV file | JSON `{"text": ...}` |
| `WS /v1/stt/stream` | streaming | binary PCM16 chunks (16 kHz mono) + `{"type":"end"}` | JSON events `partial` / `final` / `done` |
| `POST /v1/tts` | non-streaming | JSON `{"text": ..., "voice": ..., "language": ...}` | WAV audio |
| `WS /v1/tts/stream` | streaming | JSON `{"type":"text","text":...}` chunks + `{"type":"end"}` | `start` event, binary PCM16 chunks (24 kHz), `done` |
| `WS /v1/chat` | streaming | JSON frames, PCM16 audio as base64 (24 kHz) | JSON frames, PCM16 audio as base64 (24 kHz) |
| `GET /health` | liveness | none | JSON `{"status": "ok"}` — never authenticated |
| `GET /ready` | readiness | none | JSON `{"status": "ready", "stt": bool, "tts": bool, "chat": bool}`; `503` with per-component state while models load |
| `GET /v1/metrics` | monitoring | none | JSON metrics snapshot (auth required) |

## Languages

All endpoints accept an optional `language` parameter: `en` (English) or `de`
(German). Any other value is rejected (422 on HTTP, connection closed on
WebSocket). It is a query parameter on `/v1/stt` and both WebSocket endpoints
and a field in the `/v1/tts` JSON body. When omitted, the server defaults apply
(`STT_LANGUAGE` / the TTS engine default).

### TTS engines (plug and play)

TTS is split into individual services in `app/tts/`, selected by configuration
and interchangeable without code changes:

| Engine | Module | Languages | Notes |
|---|---|---|---|
| `melotts` | `app/tts/melotts.py` | `en` | MeloTTS; speaker via `MELOTTS_SPEAKER` |
| `piper` (default) | `app/tts/piper.py` | `en`, `de` | Piper voices from `PIPER_REPO` (`PIPER_VOICE_EN` / `PIPER_VOICE_DE`) |

`TTS_ENGINE` selects the default engine (`piper` unless overridden);
`TTS_ENGINE_EN` / `TTS_ENGINE_DE` override it per language. MeloTTS supports
`en` only, so serve German with `piper` (the default). Each service exposes its
own `sample_rate`, which the endpoints report in WAV headers and the streaming
`start` event.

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
  `final` event (`language_probability` on the event where detection happened).

An explicit `en`/`de` always wins over detection. The detected language can be
passed on to the TTS endpoints for a full en/de voice loop.

## Behavior notes

### Silence handling

Streaming STT runs a Silero VAD frame classifier plus an endpointing state
machine (`app/vad.py`). A segment is only finalized after `SILENCE_MS`
(default 800 ms) of sustained silence, so mid-sentence pauses do not cut the
utterance. Segments shorter than `MIN_SPEECH_MS` (250 ms) are discarded as
noise, and `SPEECH_PAD_MS` (300 ms) of pre-speech audio is kept so word onsets
are not clipped. Non-streaming STT uses faster-whisper's VAD filter with the
same thresholds.

### Sentence splitting

Streaming TTS splits the text buffer into sentences before synthesis
(`app/tts/base.py`). A split point is a `[.!?]` followed by whitespace and a
capitalized next word, excluding a built-in abbreviation list (`Mr.`, `Dr.`,
`etc.`, ...). Decimals like `3.14` are never split, and a lowercase word after
a terminator (`"He left. she stayed."`) is kept in the same sentence.

## Configuration

All configuration is via environment variables; put them in a `.env` file at
the repo root (copy `.env.example`, never commit `.env`). One `KEY=VALUE` per
line, `#` comments allowed, values may be quoted. Variables already set in the
environment take precedence over the `.env` file.

`SAMPLE_RATE`, `STT_MODEL` (default `small`; options: `tiny`, `base`, `small`,
`medium`, `large-v2`, `large-v3`), `STT_DEVICE`, `STT_COMPUTE_TYPE` (use
`float16` for `medium`/`large`, `int8_float16` for smaller models),
`STT_LANGUAGE`, `STT_MIN_DETECT_PROB`, `TTS_ENGINE`, `TTS_ENGINE_EN`, `TTS_ENGINE_DE`, `TTS_DEVICE`,
`TTS_VOICE`, `MELOTTS_SPEAKER`, `PIPER_REPO`, `PIPER_VOICE_EN`,
`PIPER_VOICE_DE`, `SILENCE_MS`, `MIN_SPEECH_MS`, `SPEECH_PAD_MS`,
`VAD_FILTER_MIN_SILENCE_MS`, `PARTIAL_EVERY_MS`, `VAD_THRESHOLD`, `HOST`,
`PORT`, `LOG_LEVEL`, plus `LLM_BASE_URL` (default
`http://127.0.0.1:11434/v1`, i.e. Ollama), `LLM_MODEL`, `LLM_API_KEY`,
`CHAT_MAX_MINUTES` (default 10), `CHAT_MAX_HISTORY` (default 50, `0` disables)
for `WS /v1/chat`. MeloTTS is an optional dependency: `pip install -e ".[melotts]"`.

### Model recommendations

| Model | VRAM | Speed | Accuracy | Use case |
|---|---|---|---|---|
| `tiny` | ~150 MB | Fastest | Lowest | Testing, very low-resource |
| `base` | ~150 MB | Fast | Low | Real-time on weak hardware |
| `small` (default) | ~500 MB | Medium | Medium | Balanced speed/accuracy |
| `medium` | ~1.5 GB | Medium-High | High | **Better en/de accuracy** |
| `large-v3` | ~3 GB | Slow | Highest | Maximum accuracy, batch processing |

## GPU setup

Use the `gpu-cu12` extra for CUDA 12. See the [Windows setup and inference smoke test](../README.md#windows-nvidia-gpu-cuda-12) before launching the server.


## Hugging Face setup

On first start the server pulls its models from the Hugging Face Hub:
faster-whisper downloads `Systran/faster-whisper-<STT_MODEL>`, Piper downloads
the voice files from `PIPER_REPO` (`rhasspy/piper-voices` by default), and the
streaming language detector downloads `lang_classifier_95.onnx` from
`deepghs/silero-lang95-onnx`. Anonymous requests are rate-limited (HTTP 429
under load), so configure a read-only token from
<https://huggingface.co/settings/tokens> — via `.env` (`HF_TOKEN=hf_...`,
recommended for local runs), `huggingface-cli login`, or `export HF_TOKEN=...`.

Optionally pre-download the models so the first request doesn't wait on the
network:

```bash
huggingface-cli download Systran/faster-whisper-small
python scripts/run_test_mode.py   # first start also fetches the Piper voices
```

Once cached you can run fully offline with `HF_HUB_OFFLINE=1`.

## fdc integration (`WS /v1/chat`)

For [full-duplex-code](https://github.com/wedgeCountry/full_duplex_code)
(`--voice-provider answer`) the server exposes one combined WebSocket per
conversation that chains VAD/STT, a server-side LLM, and TTS. All frames are
JSON text frames; audio is 24 kHz PCM16 mono, base64-encoded in `audio`/`delta`
fields (resampled internally: 24 kHz -> 16 kHz for faster-whisper, TTS engine
rate -> 24 kHz out). The full wire-protocol tables are in
[REQUIREMENTS-fdc.md](REQUIREMENTS-fdc.md) (same `docs/` folder).

The LLM stage sits between STT and TTS. Every LLM call (chat-completions
compatible) carries the current instructions as the **system message**:
`session.start.instructions` sets them, and each `session.instructions.append`
replaces them for subsequent calls. `thinking` appends become developer context
messages, `commentary` appends become assistant text to speak. Server-side
VAD/turn detection (`app/vad.py`) decides when the LLM is invoked.
`CHAT_MAX_MINUTES` caps one session; on expiry the server sends
`session.closed` with reason `max_duration`. The conversation history sent to
the LLM is capped at `CHAT_MAX_HISTORY` messages (oldest dropped first).

## Architecture

- Package code lives in `app/`; tests in `tests/` with fakes in the root
  `tests/conftest.py` (`make_client`, `FakeSTT`, `FakeTTS`, `FakeVAD`, ...).
- Engines are pluggable: `create_app(stt_engine=..., tts_engine=..., vad_factory=...)`
  accepts any object implementing the protocols in `app/stt.py` /
  `app/tts/base.py` / `app/vad.py`.
- Configuration is env-driven via `app/config.py` (loads `.env` at import).

## Running the tests

```bash
python -m pytest tests/
```

CI (`.github/workflows/ci.yml`, Python 3.11–3.13) runs the unit tests with
`--ignore=tests/test_regression_samples.py --ignore=tests/test_roundtrip.py`:
those two files need GPU models (faster-whisper, silero-vad, HF downloads) and
error at fixture setup without them — an environment limitation, not a code
failure. Expected locally without models: 133 passed, 1 skipped, 1 xfailed,
19 such errors.

### Rootless setup (no sudo)

```bash
python -m pip install --user pytest httpx numpy fastapi pydantic python-multipart
python -m pytest tests/ -q
```

`faster-whisper`, `silero-vad`, `onnxruntime`, and the Piper/MeloTTS models are
not needed for the unit tests.

## Docs

- [../README.md](../README.md) — minimal front matter: what this is, quick setup
- [REQUIREMENTS-fdc.md](REQUIREMENTS-fdc.md) — `WS /v1/chat` wire protocol
- [QUICK_REFERENCE.md](QUICK_REFERENCE.md) — one-page STT/TTS cheat sheet (clients, event tables, limits)
- [MARKDOWN_TTS_QUICK_REFERENCE.md](MARKDOWN_TTS_QUICK_REFERENCE.md), [MARKDOWN_TTS_IMPLEMENTATION.md](MARKDOWN_TTS_IMPLEMENTATION.md) — markdown-to-TTS preprocessing, same `docs/` folder
