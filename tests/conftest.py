import io
import wave

import numpy as np
import pytest

from app.config import Settings
from app.main import create_app

SR = 16000
FRAME = 512


class FakeVAD:
    def __init__(self, pattern):
        self.pattern = list(pattern)
        self.pos = 0

    def reset(self):
        self.pos = 0

    def __call__(self, frame):
        v = self.pattern[self.pos] if self.pos < len(self.pattern) else False
        self.pos += 1
        return v


class FakeSTT:
    sample_rate = SR

    def __init__(self, detected_language="en", detected_probability=0.99):
        self.languages = []
        self.detect_calls = 0
        self.detected_language = detected_language
        self.detected_probability = detected_probability

    def transcribe(self, audio, language=None, vad=True):
        self.languages.append(language)
        if audio is None or audio.size < SR // 10:
            return ""
        seconds = audio.size / SR
        return f"heard {seconds:.1f}s"

    def detect_language(self, audio):
        self.detect_calls += 1
        return self.detected_language, self.detected_probability


class FakeLID:
    def __init__(self, language="de", probability=0.97):
        self.language = language
        self.probability = probability
        self.calls = 0

    def detect(self, audio):
        self.calls += 1
        return self.language, self.probability


class FakeTTS:
    sample_rate = 24000

    def __init__(self):
        self.languages = []

    def synthesize(self, text, voice=None, language=None):
        self.languages.append(language)
        n = max(1, len(text)) * 100
        t = np.arange(n, dtype=np.float32) / self.sample_rate
        return (0.2 * np.sin(2 * np.pi * 440.0 * t)).astype(np.float32)

    def synthesize_stream(self, sentences, voice=None, language=None):
        for s in sentences:
            if s.strip():
                yield self.synthesize(s, voice, language=language)

    def sample_rate_for(self, language=None):
        return self.sample_rate


def make_wav_pcm(seconds, sr=SR, freq=220.0):
    n = int(seconds * sr)
    t = np.arange(n, dtype=np.float32) / sr
    x = 0.3 * np.sin(2 * np.pi * freq * t)
    return (x * 32767.0).astype(np.int16).tobytes()


def make_wav_bytes(seconds, sr=SR):
    buf = io.BytesIO()
    pcm = make_wav_pcm(seconds, sr=sr)
    with wave.open(buf, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(sr)
        w.writeframes(pcm)
    return buf.getvalue()


def make_real_stt(settings=None):
    from app.stt import FasterWhisperSTT

    settings = settings or Settings()
    try:
        return FasterWhisperSTT(
            model_size=settings.stt_model,
            device=settings.stt_device,
            compute_type=settings.stt_compute_type,
        )
    except ValueError:
        return FasterWhisperSTT(
            model_size=settings.stt_model,
            device=settings.stt_device,
            compute_type="int8",
        )


EXPECTED = {
    "test_english_1": ("en", "This is a test. Let's see what it does and then move on."),
    "test_english_2": ("en", "This is a test I want to know where it leads to."),
    "test_german_1": ("de", "Das ist ein Test, ich mache einen Test, dann sehen wir weiter."),
    "test_german_2": ("de", "Ich bin gespannt, was die Zeit bringen wird."),
}

SAMPLE_IDS = sorted(EXPECTED)


def patch_silero_vad_numpy():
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


def make_lid_factory():
    import json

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


class PatternVAD:
    """Stateless pattern VAD: unlike FakeVAD, reset() keeps the position, so a
    multi-segment pattern is consumed exactly once across segment closes."""

    def __init__(self, pattern):
        self.pattern = list(pattern)
        self.pos = 0

    def reset(self):
        pass

    def __call__(self, frame):
        v = self.pattern[self.pos] if self.pos < len(self.pattern) else False
        self.pos += 1
        return v


def make_client(vad_pattern=None, settings=None, stt_engine=None, lid=None, llm_client=None, speaker_factory=None, vad_factory=None):
    from fastapi.testclient import TestClient

    settings = settings or Settings()
    lid = lid or FakeLID()
    client_app = create_app(
        settings=settings,
        stt_engine=stt_engine or FakeSTT(),
        tts_engine=FakeTTS(),
        vad_factory=vad_factory or (lambda: FakeVAD(vad_pattern or [])),
        lid_factory=lambda: lid,
        llm_client=llm_client,
        speaker_factory=speaker_factory,
    )
    return TestClient(client_app)


@pytest.fixture
def client():
    return make_client()
