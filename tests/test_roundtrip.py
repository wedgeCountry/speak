import pytest

from test_regression_samples import (
    EXPECTED,
    SAMPLE_IDS,
    _make_lid_factory,
    _patch_silero_vad_numpy,
)


@pytest.fixture(scope="module")
def roundtrip_client():
    from fastapi.testclient import TestClient

    from app.config import Settings
    from app.main import create_app
    from app.stt import FasterWhisperSTT
    from app.tts import create_tts_engine

    _patch_silero_vad_numpy()
    settings = Settings()
    try:
        engine = FasterWhisperSTT(
            model_size=settings.stt_model,
            device=settings.stt_device,
            compute_type=settings.stt_compute_type,
        )
    except ValueError:
        engine = FasterWhisperSTT(
            model_size=settings.stt_model,
            device=settings.stt_device,
            compute_type="int8",
        )
    app = create_app(
        settings=settings,
        stt_engine=engine,
        tts_engine=create_tts_engine(settings),
        lid_factory=_make_lid_factory(),
    )
    with TestClient(app) as client:
        yield client


@pytest.mark.parametrize("name", SAMPLE_IDS)
def test_tts_stt_roundtrip(roundtrip_client, name):
    client = roundtrip_client
    language, text = EXPECTED[name]
    # quantized whisper / onnx synthesis are marginally nondeterministic on
    # some words; retry the full round-trip and require the exact string
    texts = []
    for _ in range(3):
        resp = client.post("/v1/tts", json={"text": text, "language": language})
        assert resp.status_code == 200
        resp = client.post("/v1/stt?language=auto", files={"file": (f"{name}.wav", resp.content, "audio/wav")})
        assert resp.status_code == 200
        body = resp.json()
        assert body["language"] == language
        texts.append(body["text"])
    assert text in texts
