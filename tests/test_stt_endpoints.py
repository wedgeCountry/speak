import io
import wave

from conftest import FRAME, SR, make_client, make_wav_pcm


def make_wav_bytes(seconds, sr=SR):
    buf = io.BytesIO()
    pcm = make_wav_pcm(seconds, sr=sr)
    with wave.open(buf, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(sr)
        w.writeframes(pcm)
    return buf.getvalue()


def test_stt_non_streaming():
    client = make_client()
    resp = client.post(
        "/v1/stt",
        files={"file": ("audio.wav", make_wav_bytes(1.5), "audio/wav")},
    )
    assert resp.status_code == 200
    body = resp.json()
    assert body["text"].startswith("heard")


def test_stt_stream_emits_final_after_silence():
    pattern = [True] * 10 + [False] * 12 + [True] * 10 + [False] * 30
    client = make_client(vad_pattern=pattern)
    with client.websocket_connect("/v1/stt/stream") as ws:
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
    assert finals[0]["text"].startswith("heard")
    assert events[-1]["type"] == "done"


def test_stt_stream_short_pause_single_final():
    pattern = [True] * 10 + [False] * 12 + [True] * 10
    client = make_client(vad_pattern=pattern)
    with client.websocket_connect("/v1/stt/stream") as ws:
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


def test_stt_stream_noise_only_no_final():
    pattern = [True] * 2 + [False] * 40
    client = make_client(vad_pattern=pattern)
    with client.websocket_connect("/v1/stt/stream") as ws:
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
    assert [e for e in events if e["type"] == "final"] == []
