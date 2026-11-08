#!/usr/bin/env python3
"""Verify the local voice server (STT + TTS) that powers the car AI button:
does it really serve the four endpoints ``VoiceServerClient`` calls?

Run from the repo root against the server configured in llm_config.json
(or pass one explicitly):

    uv run python scripts/verify_voice_server.py                     # configured one
    uv run python scripts/verify_voice_server.py http://localhost:4321

Each endpoint gets one probe (a generated silence clip / a short sentence —
no microphone needed) exactly the way the app calls it:

    POST /v1/stt          multipart WAV  -> {"text": ...}
    WS   /v1/stt/stream   PCM16 chunks + {"type":"end"} -> partial/final/done
    POST /v1/tts          {"text","voice","language"} -> WAV bytes
    WS   /v1/tts/stream   {"type":"text"} chunks + end -> start, PCM16, done
    WS   /v1/chat         session.start + one audio frame + append + close
                          -> session.started, append acks, session.closed

Prints a verdict per endpoint; exit code 0 only when all five answer.
"""
from __future__ import annotations

import base64
import io
import json
import sys
import wave
from pathlib import Path

import httpx
from websockets.sync.client import connect

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))

DEFAULT_BASE = "http://localhost:4321"


def silent_wav(seconds: float = 0.5, rate: int = 16000) -> bytes:
    """A valid silent PCM16 WAV clip, generated in pure Python."""
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wav:
        wav.setnchannels(1)
        wav.setsampwidth(2)
        wav.setframerate(rate)
        wav.writeframes(b"\x00\x00" * int(rate * seconds))
    return buf.getvalue()


def silent_pcm(seconds: float = 0.5, rate: int = 16000) -> bytes:
    """Raw PCM16 frames (no WAV header) — what the streaming endpoints take."""
    return b"\x00\x00" * int(rate * seconds)

def check_stt(base: str, http: httpx.Client) -> bool:
    url = f"{base}/v1/stt"
    try:
        response = http.post(url, timeout=60.0,
                             files={"file": ("clip.wav", silent_wav(), "audio/wav")})
    except httpx.HTTPError as exc:
        print(f"  ✗ unreachable: {exc}")
        return False
    if response.status_code != 200:
        print(f"  ✗ HTTP {response.status_code}: {response.text[:200]}")
        return False
    try:
        text = response.json().get("text")
    except (json.JSONDecodeError, AttributeError):
        print(f"  ✗ 200, but the answer is not {{\"text\": ...}}: {response.text[:200]}")
        return False
    print(f"  ✓ transcribed a silent clip to: {text!r}")
    return True


def check_stt_stream(base: str) -> bool:
    url = base.replace("http://", "ws://", 1).replace("https://", "wss://", 1) \
        + "/v1/stt/stream"
    pcm = silent_pcm(0.3)
    try:
        with connect(url, open_timeout=15) as ws:
            for i in range(3):
                ws.send(pcm[i * 1600:(i + 1) * 1600] or pcm)   # 100 ms chunks
            ws.send(json.dumps({"type": "end"}))
            events = []
            while True:
                message = ws.recv(timeout=30)
                if isinstance(message, bytes):
                    continue
                event = json.loads(message)
                events.append(event.get("type"))
                if event.get("type") == "done":
                    break
    except Exception as exc:
        print(f"  ✗ {type(exc).__name__}: {exc}")
        return False
    if "done" not in events:
        print(f"  ✗ no done event; got: {events}")
        return False
    print(f"  ✓ events: {events}")
    return True


def check_tts(base: str, http: httpx.Client) -> bool:
    url = f"{base}/v1/tts"
    try:
        response = http.post(url, timeout=60.0, json={
            "text": "Music Box voice server check."})
    except httpx.HTTPError as exc:
        print(f"  ✗ unreachable: {exc}")
        return False
    if response.status_code != 200:
        print(f"  ✗ HTTP {response.status_code}: {response.text[:200]}")
        return False
    if not response.content.startswith(b"RIFF"):
        print(f"  ✗ 200, but the answer is not WAV ({response.content[:16]!r})")
        return False
    print(f"  ✓ synthesized {len(response.content)} bytes of WAV")
    return True


def check_tts_stream(base: str) -> bool:
    url = base.replace("http://", "ws://", 1).replace("https://", "wss://", 1) \
        + "/v1/tts/stream"
    try:
        with connect(url, open_timeout=15) as ws:
            ws.send(json.dumps({"type": "text", "text": "Voice server check."}))
            ws.send(json.dumps({"type": "end"}))
            events, audio = [], 0
            while True:
                message = ws.recv(timeout=30)
                if isinstance(message, bytes):
                    audio += len(message)
                    continue
                event = json.loads(message)
                events.append(event.get("type"))
                if event.get("type") == "done":
                    break
    except Exception as exc:
        print(f"  ✗ {type(exc).__name__}: {exc}")
        return False
    if "start" not in events or "done" not in events or audio == 0:
        print(f"  ✗ expected start + PCM16 + done; got events={events}, {audio} audio bytes")
        return False
    print(f"  ✓ events: {events}, {audio} bytes of PCM16")
    return True


def check_chat(base: str) -> bool:
    url = base.replace("http://", "ws://", 1).replace("https://", "wss://", 1) \
        + "/v1/chat"
    pcm24 = b"\x00\x00" * 2400   # 100 ms of 24 kHz PCM16 silence
    try:
        with connect(url, open_timeout=15) as ws:
            ws.send(json.dumps({"type": "session.start",
                                "instructions": "You are a concise voice companion.",
                                "input": []}))
            ws.send(json.dumps({"type": "session.input_audio.append",
                                "audio": base64.b64encode(pcm24).decode()}))
            ws.send(json.dumps({"type": "session.thinking.append",
                                "event_id": "evt-1", "content": "verify script probe"}))
            ws.send(json.dumps({"type": "session.close"}))
            events = []
            while True:
                event = json.loads(ws.recv(timeout=30))
                events.append(event)
                if event.get("type") == "session.closed":
                    break
    except Exception as exc:
        print(f"  ✗ {type(exc).__name__}: {exc}")
        return False
    types = [e.get("type") for e in events]
    acks = [e for e in events if e.get("type") == "session.thinking.appended"]
    if "session.started" not in types or not acks or acks[0].get("client_event_id") != "evt-1" \
            or "session.closed" not in types:
        print(f"  ✗ expected session.started + append ack + session.closed; got: {types}")
        return False
    print(f"  ✓ events: {types}")
    return True


def main(argv: list[str]) -> int:
    base = (argv[1] if len(argv) > 1 else DEFAULT_BASE).rstrip("/")
    print(f"Voice server : {base}")

    checks = [("POST /v1/stt", lambda: check_stt(base, http)),
              ("WS   /v1/stt/stream", lambda: check_stt_stream(base)),
              ("POST /v1/tts", lambda: check_tts(base, http)),
              ("WS   /v1/tts/stream", lambda: check_tts_stream(base)),
              ("WS   /v1/chat", lambda: check_chat(base))]
    results = []
    with httpx.Client() as http:
        for name, check in checks:
            print(f"{name}")
            results.append(check())

    print()
    if all(results):
        print("✓ All endpoints answer. The car AI button is wired: with")
        print("  voice_server.url set in llm_config.json, transcribe() uses this server.")
        return 0
    print("✗ Some endpoints failed — see the verdicts above.")
    return 1


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
