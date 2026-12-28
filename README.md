# speak

Local English/German speech-to-text and text-to-speech service. Use `POST /v1/stt` or `POST /v1/tts` for WAV files, and `WS /v1/stt/stream` or `WS /v1/tts/stream` for live PCM.

## Setup

Use a separate virtual environment for each backend. For CPU development (Python ≥3.11):

```sh
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
python -m pip install -e ".[cpu,dev]"
```

The `speak-web` bridge package is bundled in [`packages/speak-web`](packages/speak-web) and pulled in automatically as a local path dependency, so the single install above provides `speak_web` (imported by `app/audio.py`). To build that wheel on its own: `python -m pip wheel packages/speak-web -w dist/`.

### Windows NVIDIA GPU (CUDA 12)

Use a CUDA 12-capable NVIDIA driver and 64-bit Python 3.11. The `gpu-cu12` extra pins the native runtime packages in `pyproject.toml`; a system-wide toolkit or TensorRT installation is not needed. A newer CUDA version reported by `nvidia-smi` is fine. Start in the project directory with a **new venv**, not the previous CUDA 13 environment:

```powershell
.venv/Scripts/python.exe -m venv .venv-cu12
.\.venv-cu12\Scripts\Activate.ps1
python --version  # Must report Python 3.11.x
python -m pip install -e ".[gpu-cu12,dev]"
python -m pip show onnxruntime onnxruntime-gpu
```

Some dependencies (including faster-whisper) request the `onnxruntime` distribution by name. Pip does not know that the GPU wheel provides the same Python module. **If both distributions are listed**, remove the CPU wheel and restore the pinned GPU wheel's shared files:

```powershell
python -m pip uninstall -y onnxruntime
python -m pip install --no-deps --force-reinstall onnxruntime-gpu==1.24.1
```

This is a pip packaging workaround: `pip check` may still report that a dependency wants `onnxruntime`. Do not reinstall the CPU wheel into this venv; recheck after dependency updates. Do not combine the CPU and GPU extras. On Windows the app adds the venv's NVIDIA DLL directories to its own process; no permanent PATH edits are needed.

```powershell
$env:STT_DEVICE = 'cuda'
python test_cuda.py
```

The smoke test downloads models on first run and exercises both language detection and Whisper encoding; listing providers alone does not test the DLLs. When changing the native pins, repeat this test in a fresh venv. See the [ONNX Runtime CUDA compatibility table](https://onnxruntime.ai/docs/execution-providers/CUDA-ExecutionProvider.html#requirements).

## Run and test

```sh
python -m uvicorn app.main:app --host 127.0.0.1 --port 8000
python -m pytest tests/
```

On first start the server downloads its models (Whisper, Silero VAD/LID, the
diarization model, Piper voices) from Hugging Face, which can take minutes.
Poll `GET /ready` until it returns `200` before sending requests — it answers
`503` while models are still loading (`GET /health` is a dependency-free
liveness probe that always answers `200`). Set `HF_TOKEN` to avoid anonymous
download rate limits (see below).

### Troubleshooting

- **Port in use** — change `PORT` in `.env`.
- **Model download fails or HTTP 429** — set `HF_TOKEN` (read-only token), retry, or pre-download and run with `HF_HUB_OFFLINE=1` (see [docs/AGENTS.md](docs/AGENTS.md)).
- **`pip check` complains about `onnxruntime` on CUDA** — expected packaging workaround, see the GPU section above.

Models are downloaded from Hugging Face on first use. See [docs/QUICK_REFERENCE.md](docs/QUICK_REFERENCE.md) for a one-page cheat sheet with copy-pasteable clients for the STT/TTS HTTP and WebSocket endpoints, [docs/AGENTS.md](docs/AGENTS.md) for configuration, endpoint reference, Hugging Face setup and architecture notes, and [docs/REQUIREMENTS-fdc.md](docs/REQUIREMENTS-fdc.md) for the chat wire protocol.

## Configuration

All settings live in `.env` (see [`.env.example`](.env.example) for the full list). The important ones:

- **STT** — `STT_MODEL` (faster-whisper size, default `small`)
- **TTS** — `TTS_ENGINE` (`piper` default)
- **Speaker Diarization** — `SPEAKER_EMBEDDING_MODEL` defaults to ReDimNet2-plus
