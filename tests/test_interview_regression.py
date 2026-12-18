"""Regression test: real Speak server vs. committed ground-truth transcript.

The ground truth `tests/static/interview_transcript.json` is a diarized
transcript of `tests/static/samples/Interview.mp4` (two interview partners).
This test boots the real server (uvicorn subprocess, real Whisper STT, real
Silero VAD, real speaker diarization), streams the MP4's audio through
`WS /v1/stt/stream?diarize=true`, saves the server's transcription to
`tests/static/interview_server_transcript.json`, and compares the two.
"""

import json
import os
import re
import shutil
import socket
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import pytest

STATIC = Path(__file__).parent / "static"
SAMPLES = STATIC / "samples"
MP4 = SAMPLES / "Interview.mp4"
GROUND_TRUTH = STATIC / "interview_transcript.json"
SERVER_OUT = STATIC / "interview_server_transcript.json"

SR = 16000
CHUNK_BYTES = 32000  # 1 s of PCM16 mono


def normalize(text):
    return re.sub(r"\s+", " ", re.sub(r"[^\w\s]", "", text.lower())).strip()


def _ffmpeg():
    try:
        import imageio_ffmpeg

        return imageio_ffmpeg.get_ffmpeg_exe()
    except ImportError:
        exe = shutil.which("ffmpeg")
        if exe is None:
            pytest.skip("ffmpeg is required to decode the Interview.mp4 sample")
        return exe


def _free_port():
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


@pytest.fixture(scope="module")
def interview_pcm():
    if not MP4.exists():
        pytest.skip("Interview.mp4 sample not present")
    with tempfile.TemporaryDirectory() as td:
        pcm = Path(td) / "interview.pcm"
        subprocess.run(
            [_ffmpeg(), "-y", "-loglevel", "error", "-i", str(MP4),
             "-ac", "1", "-ar", str(SR), "-f", "s16le", str(pcm)],
            check=True,
        )
        return pcm.read_bytes()


@pytest.fixture(scope="module")
def speak_server():
    """Boot the real app in a uvicorn subprocess and wait until it serves."""
    import httpx

    port = _free_port()
    env = dict(os.environ)
    env.update(
        {
            "HOST": "127.0.0.1",
            "PORT": str(port),
            "SPEAK_ALLOW_NO_API_KEY": "1",
            # the interview is 6.5 min / ~12.4 MB of PCM16; lift the default
            # 300 s / 9.6 MB WebSocket session limits for this test server
            "WS_MAX_SECONDS": "1800",
            # skip partial events: each partial re-transcribes the growing
            # segment, which would dominate the runtime of a 6.5 min file
            "PARTIAL_EVERY_MS": "3600000",
            # int8_float16 (the default) is unsupported on some CPUs
            "STT_COMPUTE_TYPE": "int8",
        }
    )
    repo = STATIC.parent.parent
    proc = subprocess.Popen(
        # disable websocket keepalive: the server blocks its event loop while
        # transcribing a segment, so a ping/pong would time out mid-session
        [
            sys.executable, "-m", "uvicorn", "app.main:app",
            "--host", "127.0.0.1", "--port", str(port),
            "--ws-ping-interval", "86400", "--ws-ping-timeout", "86400",
        ],
        cwd=repo,
        env=env,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    base = f"http://127.0.0.1:{port}"
    deadline = time.time() + 600
    try:
        while time.time() < deadline:
            if proc.poll() is not None:
                pytest.fail("Speak server exited during startup")
            try:
                if httpx.get(f"{base}/health", timeout=2).status_code == 200:
                    break
            except httpx.HTTPError:
                pass
            time.sleep(1)
        else:
            pytest.fail("Speak server did not become healthy within 600 s")
        yield base
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=15)
        except subprocess.TimeoutExpired:
            proc.kill()


def _canonical(labels):
    """Map speaker labels to order of first appearance: Speaker X -> S1, S2, ..."""
    mapping = {}
    out = []
    for label in labels:
        if label not in mapping:
            mapping[label] = f"S{len(mapping) + 1}"
        out.append(mapping[label])
    return out


def test_interview_server_matches_ground_truth(speak_server, interview_pcm):
    import asyncio

    import httpx
    import websockets

    ground_truth = json.loads(GROUND_TRUTH.read_text())
    language = ground_truth["language"]

    async def run_session():
        uri = f"{speak_server.replace('http', 'ws')}/v1/stt/stream?language={language}&diarize=true"
        events = []
        # no keepalive: the server blocks its event loop while transcribing a
        # segment, so a ping would time out and kill the session
        async with websockets.connect(uri, max_size=None, ping_interval=None) as ws:
            for i in range(0, len(interview_pcm), CHUNK_BYTES):
                await ws.send(interview_pcm[i : i + CHUNK_BYTES])
            await ws.send(json.dumps({"type": "end"}))
            while True:
                event = json.loads(await ws.recv())
                events.append(event)
                if event["type"] == "done":
                    break
        return events

    events = asyncio.run(run_session())

    finals = [e for e in events if e["type"] == "final" and e.get("text")]
    speakers_event = next(e for e in events if e["type"] == "speakers")
    server_transcript = {
        "file": ground_truth["file"],
        "language": language,
        "speakers": speakers_event["speakers"],
        "segments": [{"speaker": e.get("speaker"), "text": e["text"]} for e in finals],
    }
    SERVER_OUT.write_text(json.dumps(server_transcript, indent=2, ensure_ascii=False) + "\n")

    # --- comparison against the ground truth ---
    gt_segments = [s for s in ground_truth["segments"] if s["text"].strip()]

    gt_text = normalize(" ".join(s["text"] for s in gt_segments))
    server_text = normalize(" ".join(s["text"] for s in server_transcript["segments"]))
    assert server_text == gt_text, "server transcript text differs from ground truth"

    gt_speakers = _canonical([s["speaker"] for s in gt_segments])
    server_speakers = _canonical([s["speaker"] for s in server_transcript["segments"]])
    assert server_speakers == gt_speakers, (
        "speaker turn sequence differs from ground truth:\n"
        f"  expected {gt_speakers}\n  got      {server_speakers}"
    )

    # both interview partners must be identified as distinct speakers (the
    # ground truth also contains the intro/jingle voice at the file start)
    assert len(speakers_event["speakers"]) == len(ground_truth["speakers"]) >= 2, (
        f"server speakers {speakers_event['speakers']} vs ground truth {ground_truth['speakers']}"
    )

    for canonical in {*gt_speakers}:
        gt_sp = normalize(" ".join(s["text"] for s, l in zip(gt_segments, gt_speakers) if l == canonical))
        sv_sp = normalize(" ".join(s["text"] for s, l in zip(server_transcript["segments"], server_speakers) if l == canonical))
        assert sv_sp == gt_sp, f"per-speaker text differs for {canonical}"
