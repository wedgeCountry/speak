import asyncio
import base64
import uuid

import numpy as np

from .audio import float32_to_pcm16, pcm16_to_float32, resample_linear
from .stt import STTStreamSession

CHAT_SAMPLE_RATE = 24000
STT_SAMPLE_RATE = 16000


def _content_to_text(content) -> str:
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts = []
        for part in content:
            if isinstance(part, dict) and part.get("type") == "input_text":
                parts.append(str(part.get("text", "")))
            elif isinstance(part, str):
                parts.append(part)
        return " ".join(p for p in parts if p)
    return str(content) if content else ""


class ChatSession:
    """One `WS /v1/chat` conversation: VAD/STT -> LLM -> TTS.

    Input audio arrives as 24 kHz PCM16, is resampled to 16 kHz for the
    STT engine; TTS output is resampled back to 24 kHz. Server-side
    endpointing decides when a finished utterance is sent to the LLM.
    """

    def __init__(
        self,
        stt,
        tts,
        llm,
        endpointing,
        language: str | None = None,
        partial_every_ms: int = 2000,
        detector=None,
        min_detect_prob: float = 0.1,
        session_id: str | None = None,
        max_history: int = 50,
    ):
        self.stt = stt
        self.tts = tts
        self.llm = llm
        self.endpointing = endpointing
        self.instructions = ""
        self.history: list[dict] = []
        self.max_history = max_history
        self.session_id = session_id or uuid.uuid4().hex
        self._stt_session = STTStreamSession(
            stt,
            endpointing,
            language=language,
            partial_every_ms=partial_every_ms,
            detector=detector,
            min_detect_prob=min_detect_prob,
        )

    def _append_history(self, role: str, content: str) -> None:
        self.history.append({"role": role, "content": content})
        if self.max_history > 0:
            del self.history[: max(0, len(self.history) - self.max_history)]

    async def start(self, instructions: str, input_items: list | None) -> dict:
        self.instructions = instructions or ""
        for item in input_items or []:
            role = item.get("role", "user")
            content = _content_to_text(item.get("content", ""))
            if content:
                self._append_history(role, content)
        return {"type": "session.started", "session": {"id": self.session_id}}

    async def append_audio(self, pcm24: bytes) -> list[dict]:
        events: list[dict] = []
        x = resample_linear(pcm16_to_float32(pcm24), CHAT_SAMPLE_RATE, STT_SAMPLE_RATE)
        for ev in await asyncio.to_thread(self._stt_session.feed, float32_to_pcm16(x)):
            if ev.get("type") != "final" or not ev.get("text"):
                continue
            text = ev["text"]
            self._append_history("user", text)
            events.append({"type": "session.input_transcript.delta", "delta": text})
            try:
                reply = await self.llm.complete(self.instructions, self.history)
            except Exception as e:
                events.append({"type": "error", "error": {"message": f"LLM request failed: {e}"}})
                continue
            self._append_history("assistant", reply)
            events.append({"type": "session.output_transcript.delta", "delta": reply})
            events.extend(await self._speak(reply, ev.get("language")))
        return events

    async def append_thinking(self, event_id, content: str) -> dict:
        if content:
            self._append_history("developer", content)
        return {"type": "session.thinking.appended", "client_event_id": event_id}

    async def append_commentary(self, event_id, content: str) -> list[dict]:
        events = [{"type": "session.commentary.appended", "client_event_id": event_id}]
        if content:
            self._append_history("assistant", content)
            events.append({"type": "session.output_transcript.delta", "delta": content})
            events.extend(await self._speak(content))
        return events

    async def append_instructions(self, event_id, content: str) -> dict:
        self.instructions = content or ""
        return {"type": "session.instructions.appended", "client_event_id": event_id}

    async def close(self, reason: str = "client_close") -> dict:
        return {"type": "session.closed", "reason": reason}

    async def _speak(self, text: str, language: str | None = None) -> list[dict]:
        try:
            audio = await asyncio.to_thread(self.tts.synthesize, text, None, language)
        except Exception as e:
            return [{"type": "error", "error": {"message": f"TTS synthesis failed: {e}"}}]
        out = resample_linear(np.asarray(audio, dtype=np.float32), self.tts.sample_rate_for(language), CHAT_SAMPLE_RATE)
        pcm = float32_to_pcm16(out)
        return [
            {
                "type": "session.output_audio.delta",
                "delta": base64.b64encode(pcm).decode("ascii"),
            }
        ]
