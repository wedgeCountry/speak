import re
import shutil
import subprocess
import tempfile
from pathlib import Path

import numpy as np
import pytest
from conftest import EXPECTED, SAMPLE_IDS, SR, make_lid_factory, make_real_stt, patch_silero_vad_numpy

SAMPLES_DIR = Path(__file__).parent / "static" / "samples"
CHUNK = 512  # one VAD frame of PCM16 samples


def normalize(text):
    return re.sub(r"\s+", " ", re.sub(r"[^\w\s]", "", text.lower())).strip()


def _ffmpeg():
    try:
        import imageio_ffmpeg

        return imageio_ffmpeg.get_ffmpeg_exe()
    except ImportError:
        exe = shutil.which("ffmpeg")
        if exe is None:
            pytest.skip("ffmpeg is required to decode the .m4a regression samples")
        return exe


@pytest.fixture(scope="module")
def decoded():
    ffmpeg = _ffmpeg()
    out = {}
    for name in SAMPLE_IDS:
        src = SAMPLES_DIR / f"{name}.m4a"
        with tempfile.TemporaryDirectory() as td:
            wav = Path(td) / f"{name}.wav"
            pcm = Path(td) / f"{name}.pcm"
            subprocess.run(
                [ffmpeg, "-y", "-loglevel", "error", "-i", str(src),
                 "-ac", "1", "-ar", str(SR), "-f", "wav", str(wav)],
                check=True,
            )
            subprocess.run(
                [ffmpeg, "-y", "-loglevel", "error", "-i", str(src),
                 "-ac", "1", "-ar", str(SR), "-f", "s16le", str(pcm)],
                check=True,
            )
            out[name] = (wav.read_bytes(), pcm.read_bytes())
    return out


class _StubTTS:
    sample_rate = 24000

    def synthesize(self, text, voice=None, language=None):
        return np.zeros(0, dtype=np.float32)

    def synthesize_stream(self, sentences, voice=None, language=None):
        return iter(())

    def sample_rate_for(self, language=None):
        return self.sample_rate


@pytest.fixture(scope="module")
def regression_client():
    from fastapi.testclient import TestClient

    from app.config import Settings
    from app.main import create_app

    patch_silero_vad_numpy()
    settings = Settings()
    engine = make_real_stt(settings)
    app = create_app(
        settings=settings, stt_engine=engine, tts_engine=_StubTTS(), lid_factory=make_lid_factory()
    )
    with TestClient(app) as client:
        yield client


def _stream(client, pcm, language):
    with client.websocket_connect(f"/v1/stt/stream?language={language}") as ws:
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
    return events


@pytest.mark.parametrize("name", SAMPLE_IDS)
def test_batch_auto_detect(regression_client, decoded, name):
    language, text = EXPECTED[name]
    wav, _ = decoded[name]
    resp = regression_client.post(
        "/v1/stt?language=auto", files={"file": (f"{name}.wav", wav, "audio/wav")}
    )
    assert resp.status_code == 200
    body = resp.json()
    assert body["language"] == language
    assert 0.0 < body["language_probability"] <= 1.0
    assert body["text"] == text


@pytest.mark.parametrize("name", SAMPLE_IDS)
def test_batch_explicit_language(regression_client, decoded, name):
    language, text = EXPECTED[name]
    wav, _ = decoded[name]
    resp = regression_client.post(
        f"/v1/stt?language={language}", files={"file": (f"{name}.wav", wav, "audio/wav")}
    )
    assert resp.status_code == 200
    body = resp.json()
    assert body["language"] == language
    assert body["text"] == text


@pytest.mark.parametrize("name", SAMPLE_IDS)
def test_stream_explicit_language(regression_client, decoded, name):
    language, text = EXPECTED[name]
    _, pcm = decoded[name]
    events = _stream(regression_client, pcm, language)
    assert events[-1]["type"] == "done"
    finals = [e for e in events if e["type"] == "final"]
    assert finals, "expected at least one final event"
    assert all(e["language"] == language for e in events if e["type"] in ("partial", "final"))
    assert normalize(" ".join(e["text"] for e in finals)) == normalize(text)


@pytest.mark.parametrize(
    "name",
    [
        pytest.param(
            "test_english_2",
            marks=pytest.mark.xfail(
                strict=False,
                reason="Silero lang classifier misdetects this short English clip as de (p~0.9)",
            ),
        )
        if name == "test_english_2"
        else name
        for name in SAMPLE_IDS
    ],
)
def test_stream_auto_detect(regression_client, decoded, name):
    language, text = EXPECTED[name]
    _, pcm = decoded[name]
    events = _stream(regression_client, pcm, "auto")
    assert events[-1]["type"] == "done"
    finals = [e for e in events if e["type"] == "final"]
    assert finals, "expected at least one final event"
    detected = {e["language"] for e in events if e["type"] in ("partial", "final")}
    assert detected == {language}
    assert any("language_probability" in e for e in events)
    assert normalize(" ".join(e["text"] for e in finals)) == normalize(text)
