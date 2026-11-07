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

    def __init__(self):
        self.languages = []

    def transcribe(self, audio, language=None, vad=True):
        self.languages.append(language)
        if audio is None or audio.size < SR // 10:
            return ""
        seconds = audio.size / SR
        return f"heard {seconds:.1f}s"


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


def make_wav_pcm(seconds, sr=SR, freq=220.0):
    n = int(seconds * sr)
    t = np.arange(n, dtype=np.float32) / sr
    x = 0.3 * np.sin(2 * np.pi * freq * t)
    return (x * 32767.0).astype(np.int16).tobytes()


def make_client(vad_pattern=None, settings=None):
    from fastapi.testclient import TestClient

    settings = settings or Settings()
    client_app = create_app(
        settings=settings,
        stt_engine=FakeSTT(),
        tts_engine=FakeTTS(),
        vad_factory=lambda: FakeVAD(vad_pattern or []),
    )
    return TestClient(client_app)


@pytest.fixture
def client():
    return make_client()
