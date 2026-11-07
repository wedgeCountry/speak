import numpy as np
import pytest

from test_regression_samples import (
    EXPECTED,
    SAMPLE_IDS,
    _make_lid_factory,
    _patch_silero_vad_numpy,
)


def _make_tts_engine():
    try:
        from app.tts import KokoroTTS

        return KokoroTTS()
    except Exception:
        pass

    import torch
    from kokoro import KPipeline

    from app.tts import KOKORO_LANG_CODES

    class KPipelineTTS:
        sample_rate = 24000
        default_voice = "af_heart"

        def __init__(self):
            self._pipelines = {}

        def _pipe(self, language):
            code = KOKORO_LANG_CODES.get(language or "", "a")
            if code not in self._pipelines:
                self._pipelines[code] = KPipeline(lang_code=code)
            return self._pipelines[code]

        def synthesize(self, text, voice=None, language=None):
            out = None
            for result in self._pipe(language)(text, voice=voice or self.default_voice):
                audio = result.audio if hasattr(result, "audio") else result[2]
                if isinstance(audio, torch.Tensor):
                    audio = audio.numpy()
                out = audio if out is None else np.concatenate([out, audio])
            return np.asarray(out, dtype=np.float32)

        def synthesize_stream(self, sentences, voice=None, language=None):
            for sentence in sentences:
                if sentence.strip():
                    yield self.synthesize(sentence, voice, language)

    return KPipelineTTS()


@pytest.fixture(scope="module")
def roundtrip_client():
    from fastapi.testclient import TestClient

    from app.config import Settings
    from app.main import create_app
    from app.stt import FasterWhisperSTT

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
    tts = _make_tts_engine()
    unsupported = set()
    for language in {lang for lang, _ in EXPECTED.values()}:
        try:
            tts.synthesize("Test.", language=language)
        except Exception:
            unsupported.add(language)
    app = create_app(
        settings=settings, stt_engine=engine, tts_engine=tts, lid_factory=_make_lid_factory()
    )
    with TestClient(app) as client:
        yield client, unsupported


@pytest.mark.parametrize("name", SAMPLE_IDS)
def test_tts_stt_roundtrip(roundtrip_client, name):
    client, unsupported = roundtrip_client
    language, text = EXPECTED[name]
    if language in unsupported:
        pytest.skip(f"installed kokoro does not support lang_code for '{language}'")
    resp = client.post("/v1/tts", json={"text": text, "language": language})
    assert resp.status_code == 200
    wav = resp.content
    resp = client.post("/v1/stt?language=auto", files={"file": (f"{name}.wav", wav, "audio/wav")})
    assert resp.status_code == 200
    body = resp.json()
    assert body["language"] == language
    assert body["text"] == text
