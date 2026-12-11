import numpy as np
import pytest
from starlette.websockets import WebSocketDisconnect

from app.config import Settings
from conftest import FRAME, SR, FakeLID, FakeSTT, make_client, make_wav_bytes, make_wav_pcm


def test_stt_accepts_language_de():
    client = make_client()
    resp = client.post(
        "/v1/stt?language=de",
        files={"file": ("audio.wav", make_wav_bytes(1.5), "audio/wav")},
    )
    assert resp.status_code == 200
    assert client.app.state.stt.languages[-1] == "de"


def test_stt_accepts_language_en():
    client = make_client()
    resp = client.post(
        "/v1/stt?language=en",
        files={"file": ("audio.wav", make_wav_bytes(1.5), "audio/wav")},
    )
    assert resp.status_code == 200
    assert client.app.state.stt.languages[-1] == "en"


def test_stt_rejects_unsupported_language():
    client = make_client()
    resp = client.post(
        "/v1/stt?language=fr",
        files={"file": ("audio.wav", make_wav_bytes(1.5), "audio/wav")},
    )
    assert resp.status_code == 422


def test_stt_defaults_to_settings_language():
    client = make_client(settings=Settings(stt_language="de"))
    resp = client.post(
        "/v1/stt",
        files={"file": ("audio.wav", make_wav_bytes(1.5), "audio/wav")},
    )
    assert resp.status_code == 200
    assert client.app.state.stt.languages[-1] == "de"


def test_stt_stream_accepts_language():
    pattern = [True] * 10 + [False] * 30
    client = make_client(vad_pattern=pattern)
    with client.websocket_connect("/v1/stt/stream?language=de") as ws:
        chunk = make_wav_pcm(FRAME / SR)
        for _ in pattern:
            ws.send_bytes(chunk)
        ws.send_text('{"type": "end"}')
        while True:
            ev = ws.receive_json()
            if ev["type"] == "done":
                break
    assert "de" in client.app.state.stt.languages


def test_stt_stream_rejects_unsupported_language():
    client = make_client()
    with pytest.raises(WebSocketDisconnect):
        with client.websocket_connect("/v1/stt/stream?language=fr"):
            pass


def test_tts_accepts_language_de():
    client = make_client()
    resp = client.post("/v1/tts", json={"text": "Hallo Welt.", "language": "de"})
    assert resp.status_code == 200
    assert resp.headers["content-type"] == "audio/wav"
    assert client.app.state.tts.languages == ["de"]


def test_tts_accepts_language_en():
    client = make_client()
    resp = client.post("/v1/tts", json={"text": "Hello world.", "language": "en"})
    assert resp.status_code == 200
    assert client.app.state.tts.languages == ["en"]


def test_tts_rejects_unsupported_language():
    client = make_client()
    resp = client.post("/v1/tts", json={"text": "Bonjour.", "language": "fr"})
    assert resp.status_code == 422


def test_tts_defaults_to_no_language():
    client = make_client()
    resp = client.post("/v1/tts", json={"text": "Hello world."})
    assert resp.status_code == 200
    assert client.app.state.tts.languages == [None]


def test_tts_stream_accepts_language():
    client = make_client()
    with client.websocket_connect("/v1/tts/stream?language=de") as ws:
        start = ws.receive_json()
        assert start["type"] == "start"
        ws.send_text('{"type": "text", "text": "Hallo Welt."}')
        msg = ws.receive()
        assert msg.get("bytes") is not None
        ws.send_text('{"type": "end"}')
        done = ws.receive_json()
        assert done == {"type": "done"}
    assert "de" in client.app.state.tts.languages


def test_tts_stream_rejects_unsupported_language():
    client = make_client()
    with pytest.raises(WebSocketDisconnect):
        with client.websocket_connect("/v1/tts/stream?language=fr"):
            pass


def test_stt_auto_detects_language():
    stt = FakeSTT(detected_language="de", detected_probability=0.93)
    client = make_client(stt_engine=stt)
    resp = client.post(
        "/v1/stt?language=auto",
        files={"file": ("audio.wav", make_wav_bytes(1.5), "audio/wav")},
    )
    assert resp.status_code == 200
    body = resp.json()
    assert body["text"].startswith("heard")
    assert body["language"] == "de"
    assert body["language_probability"] == 0.93
    assert stt.detect_calls == 1
    assert stt.languages[-1] == "de"


def test_stt_without_param_auto_detects_when_no_env_default():
    stt = FakeSTT(detected_language="en", detected_probability=0.99)
    client = make_client(stt_engine=stt)
    resp = client.post(
        "/v1/stt",
        files={"file": ("audio.wav", make_wav_bytes(1.5), "audio/wav")},
    )
    assert resp.status_code == 200
    assert resp.json()["language"] == "en"
    assert stt.detect_calls == 1


def test_stt_explicit_language_skips_detection():
    stt = FakeSTT()
    client = make_client(stt_engine=stt)
    resp = client.post(
        "/v1/stt?language=de",
        files={"file": ("audio.wav", make_wav_bytes(1.5), "audio/wav")},
    )
    assert resp.status_code == 200
    body = resp.json()
    assert body["language"] == "de"
    assert "language_probability" not in body
    assert stt.detect_calls == 0
    assert stt.languages[-1] == "de"


def test_stt_env_default_skips_detection():
    stt = FakeSTT()
    client = make_client(settings=Settings(stt_language="de"), stt_engine=stt)
    resp = client.post(
        "/v1/stt",
        files={"file": ("audio.wav", make_wav_bytes(1.5), "audio/wav")},
    )
    assert resp.status_code == 200
    assert resp.json()["language"] == "de"
    assert stt.detect_calls == 0


def test_stt_stream_auto_detects_language_on_first_segment():
    pattern = [True] * 10 + [False] * 30
    lid = FakeLID(language="de", probability=0.91)
    stt = FakeSTT()
    client = make_client(vad_pattern=pattern, stt_engine=stt, lid=lid)
    with client.websocket_connect("/v1/stt/stream?language=auto") as ws:
        chunk = make_wav_pcm(FRAME / SR)
        for _ in pattern:
            ws.send_bytes(chunk)
        ws.send_text('{"type": "end"}')
        events = []
        while True:
            ev = ws.receive_json()
            events.append(ev)
            if ev["type"] == "done":
                break
    finals = [e for e in events if e["type"] == "final"]
    assert len(finals) == 1
    assert finals[0]["language"] == "de"
    assert finals[0]["language_probability"] == 0.91
    assert lid.calls >= 1
    assert set(stt.languages) == {"de"}


def test_stt_stream_defers_language_lock_on_uncertain_detection():
    class UncertainLID:
        def __init__(self):
            self.calls = 0

        def detect(self, audio):
            self.calls += 1
            if self.calls == 1:
                return "en", 0.01
            return "de", 0.9

    # FakeVAD.reset() restarts the pattern after each finalized segment,
    # so repeating the pattern yields several short segments in a row.
    pattern = ([True] * 10 + [False] * 30) * 3
    lid = UncertainLID()
    client = make_client(vad_pattern=pattern, lid=lid)
    with client.websocket_connect("/v1/stt/stream?language=auto") as ws:
        chunk = make_wav_pcm(FRAME / SR)
        for _ in pattern:
            ws.send_bytes(chunk)
        ws.send_text('{"type": "end"}')
        events = []
        while True:
            ev = ws.receive_json()
            events.append(ev)
            if ev["type"] == "done":
                break
    finals = [e for e in events if e["type"] == "final"]
    assert len(finals) >= 2
    assert finals[0]["language"] is None
    locked = [e for e in finals if e["language"] == "de"]
    assert locked, "expected the language to lock once detection became confident"
    assert locked[0]["language_probability"] == 0.9
    assert lid.calls == len(finals)


def test_stt_stream_allows_language_swap_on_confident_segment():
    class SwitchingLID:
        def __init__(self):
            self.calls = 0

        def detect(self, audio):
            self.calls += 1
            if self.calls == 1:
                return "en", 0.9
            return "de", 0.9

    pattern = ([True] * 10 + [False] * 30) * 2
    lid = SwitchingLID()
    client = make_client(vad_pattern=pattern, lid=lid)
    with client.websocket_connect("/v1/stt/stream?language=auto") as ws:
        chunk = make_wav_pcm(FRAME / SR)
        for _ in pattern:
            ws.send_bytes(chunk)
        ws.send_text('{"type": "end"}')
        events = []
        while True:
            ev = ws.receive_json()
            events.append(ev)
            if ev["type"] == "done":
                break
    finals = [e for e in events if e["type"] == "final"]
    assert len(finals) >= 2
    assert finals[0]["language"] == "en"
    switched = next(e for e in finals if e["language"] == "de")
    assert switched["language_probability"] == 0.9
    assert all(e["language"] == "de" for e in finals[finals.index(switched):])


def test_stt_stream_min_detect_prob_comes_from_settings():
    pattern = [True] * 10 + [False] * 30
    lid = FakeLID(language="de", probability=0.9)
    client = make_client(vad_pattern=pattern, lid=lid, settings=Settings(stt_min_detect_prob=0.95))
    with client.websocket_connect("/v1/stt/stream?language=auto") as ws:
        chunk = make_wav_pcm(FRAME / SR)
        for _ in pattern:
            ws.send_bytes(chunk)
        ws.send_text('{"type": "end"}')
        events = []
        while True:
            ev = ws.receive_json()
            events.append(ev)
            if ev["type"] == "done":
                break
    finals = [e for e in events if e["type"] == "final"]
    assert len(finals) == 1
    assert finals[0]["language"] is None
    assert lid.calls >= 1


def test_stt_stream_explicit_language_skips_detector():
    pattern = [True] * 10 + [False] * 30
    lid = FakeLID()
    client = make_client(vad_pattern=pattern, lid=lid)
    with client.websocket_connect("/v1/stt/stream?language=en") as ws:
        chunk = make_wav_pcm(FRAME / SR)
        for _ in pattern:
            ws.send_bytes(chunk)
        ws.send_text('{"type": "end"}')
        events = []
        while True:
            ev = ws.receive_json()
            events.append(ev)
            if ev["type"] == "done":
                break
    finals = [e for e in events if e["type"] == "final"]
    assert len(finals) == 1
    assert finals[0]["language"] == "en"
    assert "language_probability" not in finals[0]
    assert lid.calls == 0


def test_tts_accepts_language_auto():
    """TTS endpoint should accept 'auto' language and auto-detect."""
    client = make_client()
    resp = client.post("/v1/tts", json={"text": "Hello world.", "language": "auto"})
    assert resp.status_code == 200
    assert resp.headers["content-type"] == "audio/wav"
    
    resp = client.post("/v1/tts", json={"text": "Hallo Welt.", "language": "auto"})
    assert resp.status_code == 200
    assert resp.headers["content-type"] == "audio/wav"


def test_whisper_detect_language_picks_best_supported():
    from app.stt import FasterWhisperSTT

    class StubModel:
        def detect_language(self, audio):
            return "da", 0.90, [("da", 0.90), ("nl", 0.05), ("en", 0.03), ("de", 0.02)]

    stt = object.__new__(FasterWhisperSTT)
    stt._model = StubModel()
    assert stt.detect_language(np.zeros(SR, dtype=np.float32)) == ("en", 0.03)


def test_whisper_detect_language_fallback_is_first_supported():
    from app.stt import FasterWhisperSTT

    class StubModel:
        def detect_language(self, audio):
            return "da", 0.95, [("da", 0.95), ("nl", 0.05)]

    stt = object.__new__(FasterWhisperSTT)
    stt._model = StubModel()
    assert stt.detect_language(np.zeros(SR, dtype=np.float32)) == ("en", 0.0)


def _make_lid(logits, lang_dict, top_n=10, allowed=("en", "de")):
    from app.lid import SileroLangDetector

    det = object.__new__(SileroLangDetector)
    det.allowed = allowed
    det._top_n = top_n
    det._lang_dict = lang_dict
    det._input_name = "input"

    class StubSession:
        def run(self, _outputs, _feed):
            return [np.asarray(logits, dtype=np.float32)[None, :]]

    det._session = StubSession()
    return det


def test_silero_lid_picks_best_allowed_language():
    lang_dict = {"0": "da, Danish", "1": "nl, Dutch", "2": "de, German", "3": "en, English"}
    det = _make_lid([5.0, 4.0, 3.0, 2.0], lang_dict)
    lang, _ = det.detect(np.zeros(SR, dtype=np.float32))
    assert lang == "de"


def test_silero_lid_fallback_scans_beyond_top_n():
    lang_dict = {"0": "da, Danish", "1": "nl, Dutch", "2": "en, English"}
    det = _make_lid([5.0, 4.0, 1.0], lang_dict, top_n=1)
    lang, _ = det.detect(np.zeros(SR, dtype=np.float32))
    assert lang == "en"


def test_silero_lid_ultimate_fallback_is_first_allowed():
    lang_dict = {"0": "da, Danish", "1": "nl, Dutch"}
    det = _make_lid([5.0, 4.0], lang_dict, allowed=("en", "de"))
    assert det.detect(np.zeros(SR, dtype=np.float32)) == ("en", 0.0)
