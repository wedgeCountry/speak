# voice-companion

Local voice companion service: speech-to-text, text-to-speech, and a
full-duplex voice chat endpoint that chains VAD/STT → LLM → TTS on a single
machine. English and German.

## What it's for

- **Transcribe speech** — `POST /v1/stt` (WAV file) and `WS /v1/stt/stream` (live PCM)
- **Synthesize speech** — `POST /v1/tts` (WAV out) and `WS /v1/tts/stream` (live PCM)
- **Voice conversations** — `WS /v1/chat`, a combined WebSocket used by
  [full-duplex-code](https://github.com/wedgeCountry/full_duplex_code) (`--voice-provider answer`)

## Setup

Requires Python ≥ 3.11. For GPU acceleration you also need an NVIDIA GPU with
CUDA 12.x (details in [AGENTS.md](AGENTS.md)).

```bash
pip install -e ".[dev]"
cp .env.example .env   # optional; see AGENTS.md for all configuration variables
uvicorn app.main:app --host 127.0.0.1 --port 8000
```

Models are downloaded from Hugging Face on first start (a token is
recommended, see [AGENTS.md](AGENTS.md)).

## Test

```bash
python -m pytest tests/
```

Unit tests also run in CI on every push/PR (`.github/workflows/ci.yml`,
Python 3.11–3.13).

## Documentation

- [AGENTS.md](AGENTS.md) — endpoint reference, configuration, GPU/HF setup,
  architecture notes, agent/dev setup
- [REQUIREMENTS-fdc.md](REQUIREMENTS-fdc.md) — `WS /v1/chat` wire protocol
