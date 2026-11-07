import pytest

from app.config import Settings
from app.tts import DispatchTTS, TTS_ENGINES
from app.tts.melotts import MeloTTSService
from app.tts.piper import PiperService
from conftest import FakeLID, FakeSTT, FakeVAD


def _client_with_tts(tts_engine):
    from fastapi.testclient import TestClient

    from app.main import create_app

    app = create_app(
        settings=Settings(),
        stt_engine=FakeSTT(),
        tts_engine=tts_engine,
        vad_factory=lambda: FakeVAD([]),
        lid_factory=lambda: FakeLID(),
    )
    return TestClient(app)


def test_unknown_engine_raises_with_available_list():
    dispatch = DispatchTTS(Settings(tts_engine="bogus"))
    with pytest.raises(ValueError, match="unknown TTS engine 'bogus'.*melotts"):
        dispatch.synthesize("hello", language="en")


def test_engine_selection_defaults_and_overrides():
    dispatch = DispatchTTS(Settings())
    assert dispatch._engine_name("en") == "melotts"
    assert dispatch._engine_name("de") == "piper"
    dispatch = DispatchTTS(Settings(tts_engine="piper", tts_engine_de=None))
    assert dispatch._engine_name("de") == "piper"
    assert dispatch._engine_name("en") == "piper"
    dispatch = DispatchTTS(Settings(tts_engine_de="kokoro"))
    assert dispatch._engine_name("de") == "kokoro"
    assert dispatch._engine_name("en") == "melotts"


def test_melotts_rejects_german_with_clear_message():
    service = MeloTTSService(device="cpu")
    with pytest.raises(ValueError, match="MeloTTS service does not support language 'de'"):
        service.synthesize("Hallo", language="de")


def test_piper_rejects_unconfigured_language_with_clear_message():
    service = PiperService(voices={"en": "en_US-lessac-high"})
    with pytest.raises(ValueError, match="no voice configured for language 'fr'"):
        service.synthesize("bonjour", language="fr")


def test_kokoro_rejects_german_with_clear_message():
    from app.tts.kokoro import KokoroTTS

    engine = KokoroTTS.__new__(KokoroTTS)
    engine._default_lang_code = "a"
    engine._pipelines = {}
    engine.default_voice = "af_heart"
    with pytest.raises(ValueError, match="kokoro engine does not support language 'de'.*TTS_ENGINE_DE=piper"):
        engine._pipe("de")


class _RaisingTTS:
    sample_rate = 24000

    def synthesize(self, text, voice=None, language=None):
        raise ValueError("kokoro engine does not support language 'de'")

    def synthesize_stream(self, sentences, voice=None, language=None):
        raise ValueError("kokoro engine does not support language 'de'")
        yield

    def sample_rate_for(self, language=None):
        return self.sample_rate


def test_tts_endpoint_returns_400_with_engine_message():
    client = _client_with_tts(_RaisingTTS())
    resp = client.post("/v1/tts", json={"text": "Hallo", "language": "de"})
    assert resp.status_code == 400
    assert "does not support language 'de'" in resp.json()["detail"]


def test_tts_stream_sends_error_event_on_engine_failure():
    client = _client_with_tts(_RaisingTTS())
    with client.websocket_connect("/v1/tts/stream?language=de") as ws:
        assert ws.receive_json()["type"] == "start"
        ws.send_text('{"type": "text", "text": "Hallo."}')
        ws.send_text('{"type": "end"}')
        events = []
        while True:
            ev = ws.receive_json()
            events.append(ev)
            if ev["type"] in ("done", "error"):
                break
    assert events[-1]["type"] == "error"
    assert "does not support language 'de'" in events[-1]["message"]


def test_registered_engines():
    assert sorted(TTS_ENGINES) == ["kokoro", "melotts", "piper"]
