# AGENTS.md

Guidance for agents working on this repository (voice-companion).

## Rootless setup (no sudo, no system Python changes)

All tooling installs into the user site-packages with `pip --user`:

```bash
python -m pip install --user pytest httpx
python -m pip install --user numpy fastapi pydantic python-multipart
python -m pip install --user torch --index-url https://download.pytorch.org/whl/cpu
```

Notes:

- Use the **CPU wheel** of torch (`--index-url https://download.pytorch.org/whl/cpu`)
  to avoid pulling the multi-GB CUDA build; the test suite does not need GPU.
- `torch` is only needed because `app/tts/__init__.py` has a top-level
  `import torch`; the actual VAD/TTS models load lazily at runtime.
- `faster-whisper`, `silero-vad`, `onnxruntime`, and the Piper/MeloTTS models
  are **not** required for the unit tests and are not installed here.

## Running the tests

```bash
python -m pytest tests/ -q
```

Expected result in a rootless environment: **133 passed, 1 skipped, 1 xfailed**.
The 19 tests in `tests/test_regression_samples.py` and `tests/test_roundtrip.py`
error at fixture setup (`ModuleNotFoundError: silero_vad` / missing HF model
downloads) — they are GPU/model integration tests and are expected to be
skipped-or-error outside the full runtime environment. Treat those errors as
environment limitations, not code failures.

## Repository conventions

- Package code lives in `app/`; tests in `tests/` with fakes defined in the
  root `conftest.py` (`make_client`, `FakeSTT`, `FakeTTS`, `FakeVAD`, ...).
- Configuration is env-driven via `app/config.py`; copy `.env.example` to
  `.env` for local runs (never commit `.env`).
- Docs live in `README.md` (endpoints, engines, HF setup) and
  `REQUIREMENTS-fdc.md` (the `WS /v1/chat` contract).
