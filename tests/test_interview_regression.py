"""Regression tests: real Speak server vs. committed ground-truth transcripts.

Each case pairs a sample in `tests/static/samples/` with a committed
ground-truth transcript in `tests/static/` (diarized: speakers + per-segment
text). The tests boot the real server (uvicorn subprocess, real Whisper STT,
real Silero VAD, real speaker diarization), stream the sample's audio through
`WS /v1/stt/stream?diarize=true` — once as fast as possible, once paced like
a live feed — save the server's transcription to JSON, and compare it with
the ground truth.

Disabled by default (also excluded from CI): these tests boot a real server
and transcribe real audio, taking minutes. Run them explicitly with:
    SPEAK_RUN_INTERVIEW_REGRESSION=1 python -m pytest tests/test_interview_regression.py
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

CASES = {
    "interview": {
        "sample": SAMPLES / "Interview.mp4",
        "ground_truth": STATIC / "interview_transcript.json",
        "server_out": STATIC / "interview_server_transcript.json",
        "server_out_paced": STATIC / "interview_server_transcript_paced.json",
    },
    "politik_de": {
        "sample": SAMPLES / "politik_de.wav",
        "ground_truth": STATIC / "politik_de_transcript.json",
        "server_out": STATIC / "politik_de_server_transcript.json",
        "server_out_paced": STATIC / "politik_de_server_transcript_paced.json",
    },
}

pytestmark = pytest.mark.skipif(
    os.environ.get("SPEAK_RUN_INTERVIEW_REGRESSION") != "1",
    reason="heavy real-server regression; set SPEAK_RUN_INTERVIEW_REGRESSION=1 to run",
)

SR = 16000
CHUNK_BYTES = 32000  # 1 s of PCM16 mono
CHUNK_SECONDS = CHUNK_BYTES / (2 * SR)
# paced streaming sends each 1 s chunk after CHUNK_SECONDS / PACE seconds of
# wall time (PACE=4 -> 4x realtime, keeping the 6.5 min file testable)
PACE = 4.0


def normalize(text):
    return re.sub(r"\s+", " ", re.sub(r"[^\w\s]", "", text.lower())).strip()


def _ffmpeg():
    try:
        import imageio_ffmpeg

        return imageio_ffmpeg.get_ffmpeg_exe()
    except ImportError:
        exe = shutil.which("ffmpeg")
        if exe is None:
            pytest.skip("ffmpeg is required to decode the audio samples")
        return exe


def _free_port():
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


_PCM_CACHE = {}


def _pcm_for(case):
    """Decode the case's sample to 16 kHz mono PCM16 (cached per module)."""
    if case not in _PCM_CACHE:
        cfg = CASES[case]
        if not cfg["sample"].exists():
            pytest.skip(f"{cfg['sample'].name} sample not present")
        with tempfile.TemporaryDirectory() as td:
            pcm = Path(td) / "sample.pcm"
            subprocess.run(
                [_ffmpeg(), "-y", "-loglevel", "error", "-i", str(cfg["sample"]),
                 "-ac", "1", "-ar", str(SR), "-f", "s16le", str(pcm)],
                check=True,
            )
            _PCM_CACHE[case] = pcm.read_bytes()
    return _PCM_CACHE[case]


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


def _stream_session(base, pcm, language, pace=None):
    """Stream PCM16 through WS /v1/stt/stream and return all events.

    pace=None sends everything as fast as possible; otherwise each 1 s chunk
    is sent after CHUNK_SECONDS / pace seconds of wall time, like a live feed.
    """
    import asyncio

    import websockets

    async def run():
        uri = f"{base.replace('http', 'ws')}/v1/stt/stream?language={language}&diarize=true"
        events = []
        # no keepalive: the server blocks its event loop while transcribing a
        # segment, so a ping would time out and kill the session
        async with websockets.connect(uri, max_size=None, ping_interval=None) as ws:
            for i in range(0, len(pcm), CHUNK_BYTES):
                await ws.send(pcm[i : i + CHUNK_BYTES])
                if pace:
                    await asyncio.sleep(CHUNK_SECONDS / pace)
            await ws.send(json.dumps({"type": "end"}))
            while True:
                event = json.loads(await ws.recv())
                events.append(event)
                if event["type"] == "done":
                    break
        return events

    return asyncio.run(run())


def _check_against_ground_truth(events, out_path, gt_path):
    ground_truth = json.loads(gt_path.read_text())
    finals = [e for e in events if e["type"] == "final" and e.get("text")]
    speakers_event = next(e for e in events if e["type"] == "speakers")
    server_transcript = {
        "file": ground_truth["file"],
        "language": ground_truth["language"],
        "speakers": speakers_event["speakers"],
        "segments": [{"speaker": e.get("speaker"), "text": e["text"]} for e in finals],
    }
    out_path.write_text(json.dumps(server_transcript, indent=2, ensure_ascii=False) + "\n")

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

    # every speaker the ground truth found must be found by the server too
    # (the interview sample also contains the intro/jingle voice at the start)
    assert len(speakers_event["speakers"]) == len(ground_truth["speakers"]), (
        f"server speakers {speakers_event['speakers']} vs ground truth {ground_truth['speakers']}"
    )

    for canonical in {*gt_speakers}:
        gt_sp = normalize(" ".join(s["text"] for s, l in zip(gt_segments, gt_speakers) if l == canonical))
        sv_sp = normalize(" ".join(s["text"] for s, l in zip(server_transcript["segments"], server_speakers) if l == canonical))
        assert sv_sp == gt_sp, f"per-speaker text differs for {canonical}"


@pytest.mark.parametrize("case", sorted(CASES))
def test_server_matches_ground_truth(speak_server, case):
    cfg = CASES[case]
    language = json.loads(cfg["ground_truth"].read_text())["language"]
    events = _stream_session(speak_server, _pcm_for(case), language)
    _check_against_ground_truth(events, cfg["server_out"], cfg["ground_truth"])


@pytest.mark.parametrize("case", sorted(CASES))
def test_server_matches_ground_truth_paced_streaming(speak_server, case):
    """Same comparison, but the audio is fed at a live-feed pace."""
    cfg = CASES[case]
    language = json.loads(cfg["ground_truth"].read_text())["language"]
    events = _stream_session(speak_server, _pcm_for(case), language, pace=PACE)
    _check_against_ground_truth(events, cfg["server_out_paced"], cfg["ground_truth"])
