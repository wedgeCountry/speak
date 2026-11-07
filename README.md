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
(`STT_LANGUAGE` / the TTS engine default). STT passes the code straight to the
transcriber.

### TTS engines (plug and play)

TTS is split into individual services in `app/tts/`, selected by configuration
and interchangeable without code changes:

| Engine | Module | Languages | Notes |
|---|---|---|---|
| `melotts` | `app/tts/melotts.py` | `en` | MeloTTS; speaker via `MELOTTS_SPEAKER` |
| `piper` (default) | `app/tts/piper.py` | `en`, `de` | Piper voices from `PIPER_REPO` (`PIPER_VOICE_EN` / `PIPER_VOICE_DE`) |

`TTS_ENGINE` selects the default engine (`piper` unless overridden);
`TTS_ENGINE_EN` / `TTS_ENGINE_DE` override it per language. MeloTTS
supports `en` only, so serve German with `piper` (the default). Each service
exposes its own `sample_rate`, which the endpoints report in WAV headers and
the streaming `start` event.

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
sudo apt install libcublas12
pip install -e ".[dev]"
uvicorn app.main:app --host 127.0.0.1 --port 4321
```

Configuration via environment variables: `STT_MODEL`, `STT_DEVICE`,
`STT_COMPUTE_TYPE`, `STT_LANGUAGE`, `TTS_ENGINE`, `TTS_ENGINE_EN`,
`TTS_ENGINE_DE`, `TTS_DEVICE`, `TTS_VOICE`, `MELOTTS_SPEAKER`,
`PIPER_REPO`, `PIPER_VOICE_EN`, `PIPER_VOICE_DE`, `SILENCE_MS`,
`MIN_SPEECH_MS`, `SPEECH_PAD_MS`, `PARTIAL_EVERY_MS`.
MeloTTS is an optional dependency: `pip install -e ".[melotts]"`.

Instead of exporting the variables in the shell, put them in a `.env` file
at the repo root — copy the template and edit it:

```bash
cp .env.example .env
```

One `KEY=VALUE` per line, `#` comments allowed, values may be quoted.
Variables already set in the environment take precedence over the `.env`
file. `.env` is gitignored — never commit it (it may hold your `HF_TOKEN`).

Engines are pluggable: `create_app(stt_engine=..., tts_engine=..., vad_factory=...)`
accepts any object implementing the protocols in `app/stt.py` / `app/tts/base.py` /
`app/vad.py`.

## Hugging Face setup

On first start the server pulls its models from the Hugging Face Hub:
faster-whisper downloads `Systran/faster-whisper-<STT_MODEL>` and Piper
downloads the voice files from `PIPER_REPO` (`rhasspy/piper-voices` by
default). Anonymous requests are rate-limited, so without a token you get the
"sending unauthenticated requests to the HF Hub" warning and, under load,
HTTP 429 / failed downloads at startup. To set it up properly:

1. Create a Hugging Face account and a read-only access token at
   <https://huggingface.co/settings/tokens>.
2. Configure the token for the server process — any one of:

   put it in the `.env` file at the repo root (see `.env.example`, loaded
   automatically on startup, gitignored):

   ```bash
   cp .env.example .env   # then edit
   # .env:
   HF_TOKEN=hf_...
   ```

   or log in once (stores the token in `~/.cache/huggingface/token`):

   ```bash
   huggingface-cli login
   ```

   or export it for the server process (shell profile / systemd unit):

   ```bash
   export HF_TOKEN=hf_...
   ```

   The `.env` variant is the recommended one for local runs; `huggingface-cli
   login` / `export` are better for systemd services and shared machines.

3. Optionally choose the cache location and pre-download the models, so the
   first request does not have to wait on the network:

   ```bash
   export HF_HOME=~/.cache/huggingface   # this is the default
   huggingface-cli download Systran/faster-whisper-small
   python scripts/run_test_mode.py        # first start also fetches the Piper voices
   ```

Once everything is cached you can run fully offline with `HF_HUB_OFFLINE=1`.

Related first-run prompt: the streaming language detector (`app/lid.py`) loads
`snakers4/silero-vad` via `torch.hub`, which asks once whether to trust the
repository. Answer `y` on first use (or pre-add it to
`~/.cache/torch/hub/trusted_list.json`); under uvicorn the prompt gets no
input and `WS /v1/stt/stream` dies with `EOFError`.

## Test

```bash
python -m pytest tests/
```
