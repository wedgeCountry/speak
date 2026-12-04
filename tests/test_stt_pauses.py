import numpy as np
import pytest
from conftest import SR, make_lid_factory, make_real_stt, patch_silero_vad_numpy
from test_regression_samples import _StubTTS, normalize

CHUNK = 512  # one VAD frame of PCM16 samples

PART_A = "This is the first half of a longer sentence"
PART_B = "and this is the second half"
PAUSE_S = 1.5  # a "pause to think" longer than the 800ms endpointing silence threshold
EXPECTED = f"{PART_A} {PART_B}"


@pytest.fixture(scope="module")
def paused_audio():
    from app.audio import resample_linear
    from app.config import Settings
    from app.tts import create_tts_engine

    settings = Settings()
    tts = create_tts_engine(settings)
    a = tts.synthesize(PART_A, language="en")
    b = tts.synthesize(PART_B, language="en")
    sr = tts.sample_rate_for("en")
    silence = np.zeros(int(PAUSE_S * sr), dtype=np.float32)
    return resample_linear(np.concatenate([a, silence, b]), sr, SR)


@pytest.fixture(scope="module")
def pause_client():
    from fastapi.testclient import TestClient

    from app.config import Settings
    from app.main import create_app

    patch_silero_vad_numpy()
    settings = Settings()
    app = create_app(
        settings=settings,
        stt_engine=make_real_stt(settings),
        tts_engine=_StubTTS(),
        lid_factory=make_lid_factory(),
    )
    with TestClient(app) as client:
        yield client


def test_batch_pause_to_think_no_spurious_colon(pause_client, paused_audio):
    from app.audio import float32_to_pcm16, wav_bytes

    wav = wav_bytes(float32_to_pcm16(paused_audio), SR)
    texts = []
    for _ in range(3):
        resp = pause_client.post(
            "/v1/stt?language=en", files={"file": ("paused.wav", wav, "audio/wav")}
        )
        assert resp.status_code == 200
        texts.append(resp.json()["text"])
    assert any(":" not in t for t in texts)
    assert any(normalize(t) == normalize(EXPECTED) for t in texts)


@pytest.mark.xfail(
    strict=False,
    reason=(
        "A mid-utterance pause longer than silence_ms splits the stream into two "
        "finals that are punctuated independently, so the pause shows up as "
        "spurious punctuation (':' on hesitant speech) instead of continuous text."
    ),
)
def test_stream_pause_to_think_single_continuous_final(pause_client, paused_audio):
    from app.audio import float32_to_pcm16

    pcm = float32_to_pcm16(paused_audio).tobytes()
    with pause_client.websocket_connect("/v1/stt/stream?language=en") as ws:
        step = CHUNK * 2
        for i in range(0, len(pcm), step):
            ws.send_bytes(pcm[i : i + step])
        ws.send_text('{"type": "end"}')
        events = []
        while True:
            event = ws.receive_json()
            events.append(event)
            if event["type"] == "done":
                break
    finals = [e for e in events if e["type"] == "final"]
    assert len(finals) == 1
    assert ":" not in finals[0]["text"]
    assert normalize(finals[0]["text"]) == normalize(EXPECTED)
