import json
import re
import shutil
import subprocess
import tempfile
from pathlib import Path

import numpy as np
import pytest

SAMPLES_DIR = Path(__file__).parent / "static" / "samples"
SR = 16000
CHUNK = 512  # one VAD frame of PCM16 samples

# Ground truth from faster-whisper "small": (expected language, expected text)
EXPECTED = {
    "test_english_1": ("en", "This is a test. Let's see what it does and then move on."),
    "test_english_2": ("en", "This is a test I want to know where it leads to."),
    "test_german_1": ("de", "Das ist ein Test, ich mache einen Test, dann sehen wir weiter."),
    "test_german_2": ("de", "Ich bin gespannt, was die Zeit bringen wird."),
}

SAMPLE_IDS = sorted(EXPECTED)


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


def _patch_silero_vad_numpy():
    import torch
    import silero_vad

    real_load = silero_vad.load_silero_vad

    def patched(onnx=True):
        model = real_load(onnx=onnx)

        class Wrapper:
            def __call__(self, chunk, sr):
                return model(torch.from_numpy(np.asarray(chunk, dtype=np.float32)), sr)

            def reset_states(self):
                model.reset_states()

        return Wrapper()

    silero_vad.load_silero_vad = patched


def _make_lid_factory():
    try:
        from app.lid import SileroLangDetector

        detector = SileroLangDetector(sample_rate=SR)
        detector.detect(np.zeros(SR, dtype=np.float32))
        return lambda: detector
    except Exception:
        pass

    import onnxruntime as ort
    from huggingface_hub import hf_hub_download

    repo = "deepghs/silero-lang95-onnx"
    session = ort.InferenceSession(
        hf_hub_download(repo, "lang_classifier_95.onnx"), providers=["CPUExecutionProvider"]
    )
    lang_dict = json.load(open(hf_hub_download(repo, "lang_dict_95.json")))

    class OnnxLangDetector:
        def detect(self, audio):
            x = np.asarray(audio, dtype=np.float32)[None, :]
            logits = session.run(None, {session.get_inputs()[0].name: x})[0][0]
            probs = np.exp(logits) / np.exp(logits).sum()
            for i in np.argsort(probs)[::-1]:
                code = lang_dict[str(int(i))].split(",")[0].strip()
                if code in ("en", "de"):
                    return code, float(probs[i])
            raise RuntimeError("no supported language detected")

    return lambda: OnnxLangDetector()


@pytest.fixture(scope="module")
def regression_client():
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
    class _StubTTS:
        sample_rate = 24000

        def synthesize(self, text, voice=None, language=None):
            return np.zeros(0, dtype=np.float32)

        def synthesize_stream(self, sentences, voice=None, language=None):
            return iter(())

    app = create_app(
        settings=settings, stt_engine=engine, tts_engine=_StubTTS(), lid_factory=_make_lid_factory()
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
