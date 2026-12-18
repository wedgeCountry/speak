"""Single-source WAV writer shared by the speak server (app.audio re-exports it)
and the web bridge's STT fallback. Pure stdlib, no numpy."""

import io
import wave


def wav_bytes(pcm: bytes, sample_rate: int, channels: int = 1) -> bytes:
    buf = io.BytesIO()
    with wave.open(buf, "wb") as w:
        w.setnchannels(channels)
        w.setsampwidth(2)
        w.setframerate(sample_rate)
        w.writeframes(pcm)
    return buf.getvalue()
