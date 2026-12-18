import asyncio
import base64
import json
import logging
import wave
from contextlib import asynccontextmanager
from typing import Literal

from fastapi import Depends, FastAPI, File, HTTPException, UploadFile, WebSocket, WebSocketDisconnect
from fastapi.responses import Response
from pydantic import BaseModel

from .audio import decode_wav, float32_to_pcm16, resample_linear, wav_bytes
from .chat import ChatSession
from .config import Settings, get_settings
from .diarize import OnnxSpeakerEmbedder, SpeakerRegistry
from .lid import SileroLangDetector
from .llm import create_llm_client
from .metrics import Metrics, new_session_id
from .security import LOOPBACK_HOSTS, WsGuard, http_auth_dependency, ws_auth_or_close
from .stt import FasterWhisperSTT, STTStreamSession
from .tts import create_tts_engine, take_complete_sentences, detect_language
from .vad import Endpointing, SileroVAD

logger = logging.getLogger("speak")

Language = Literal["en", "de"]
AutoLanguage = Literal["en", "de", "auto"]


def _resolve_stt_language(param: AutoLanguage | None, default: str | None) -> str | None:
    if param in ("en", "de"):
        return param
    if param is None:
        return default
    return None


def _load_speaker(app: FastAPI):
    """Load the speaker embedding model once; diarization stays unavailable on failure."""
    if app.state.speaker is None and not app.state.speaker_failed:
        try:
            app.state.speaker = app.state.speaker_factory()
        except Exception:
            app.state.speaker_failed = True
            logger.warning("Speaker embedding model failed to load; diarization unavailable", exc_info=True)
        if app.state.speaker is None and not getattr(app.state, "speaker_none_logged", False):
            app.state.speaker_none_logged = True
            logger.info("No SPEAKER_EMBEDDING_MODEL configured; diarization unavailable (?diarize=true will be ignored)")
    return app.state.speaker


class TTSRequest(BaseModel):
    text: str
    voice: str | None = None
    language: AutoLanguage | None = None


def create_app(
    settings: Settings | None = None,
    stt_engine=None,
    tts_engine=None,
    vad_factory=None,
    lid_factory=None,
    llm_client=None,
    speaker_factory=None,
) -> FastAPI:
    settings = settings or get_settings()
    if not settings.api_key and not settings.allow_no_api_key and settings.host not in LOOPBACK_HOSTS:
        raise RuntimeError(
            "refusing to bind a non-loopback host without SPEAK_API_KEY"
            " (set SPEAK_ALLOW_NO_API_KEY=1 to allow running without a key)"
        )

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        if app.state.stt is None:
            app.state.stt = FasterWhisperSTT(
                model_size=settings.stt_model,
                device=settings.stt_device,
                compute_type=settings.stt_compute_type,
                vad_filter_min_silence_ms=settings.vad_filter_min_silence_ms,
                speech_pad_ms=settings.speech_pad_ms,
                min_speech_duration_ms=settings.min_speech_ms,
            )
        if app.state.tts is None:
            app.state.tts = create_tts_engine(settings)
        if app.state.llm is None:
            app.state.llm = create_llm_client(settings)
        if app.state.speaker is None:
            app.state.speaker = _load_speaker(app)
        yield

    app = FastAPI(title="voice-companion", lifespan=lifespan)
    app.state.settings = settings
    app.state.metrics = Metrics()
    app.state.stt = stt_engine
    app.state.tts = tts_engine
    app.state.llm = llm_client
    app.state.speaker = None
    app.state.speaker_failed = False
    app.state.speaker_factory = speaker_factory or (
        lambda: OnnxSpeakerEmbedder(settings.speaker_embedding_model, settings.sample_rate)
        if settings.speaker_embedding_model
        else None
    )
    app.state.vad_factory = vad_factory or (
        lambda: SileroVAD(threshold=settings.vad_threshold, sample_rate=settings.sample_rate)
    )
    app.state.lid_factory = lid_factory or (lambda: SileroLangDetector(sample_rate=settings.sample_rate))

    # liveness only, deliberately unauthenticated and dependency-free
    @app.get("/health")
    async def health():
        return {"status": "ok"}

    auth = Depends(http_auth_dependency(settings.api_key, settings.allow_no_api_key))

    @app.get("/ready", dependencies=[auth])
    async def ready():
        """Per-component readiness: which subsystems are ready to serve.

        stt/tts = models loaded, chat = LLM client configured. 503 while the
        core models are still loading, with the per-component state in detail.
        """
        state = {
            "stt": app.state.stt is not None,
            "tts": app.state.tts is not None,
            "chat": app.state.llm is not None,
        }
        if not (state["stt"] and state["tts"]):
            raise HTTPException(status_code=503, detail={"status": "loading", **state})
        return {"status": "ready", **state}

    @app.get("/v1/metrics", dependencies=[auth])
    async def metrics():
        return app.state.metrics.snapshot()

    @app.post("/v1/stt", dependencies=[auth])
    async def stt(file: UploadFile = File(...), language: AutoLanguage | None = None, diarize: bool = False):
        data = await file.read(settings.max_upload_bytes + 1)
        if len(data) > settings.max_upload_bytes:
            logger.info(
                "stt batch limit reached: upload too large size=%d max_upload_bytes=%d",
                len(data), settings.max_upload_bytes,
            )
            raise HTTPException(status_code=413, detail="upload too large")
        try:
            x, sr = decode_wav(data)
        except (ValueError, wave.Error, EOFError) as e:
            raise HTTPException(status_code=400, detail=f"invalid WAV file: {e}") from e
        x = resample_linear(x, sr, settings.sample_rate)
        lang = _resolve_stt_language(language, settings.stt_language)
        if lang is None:
            lang, probability = app.state.stt.detect_language(x)
            text = app.state.stt.transcribe(x, language=lang, vad=True)
            result = {"text": text, "language": lang, "language_probability": probability}
        else:
            text = app.state.stt.transcribe(x, language=lang, vad=True)
            result = {"text": text, "language": lang}
        speaker = _load_speaker(app)
        if diarize and speaker is not None:
            result["segments"] = _diarize_audio(x, lang, app, settings)
            logger.debug("stt batch diarize: %d labeled segments", len(result["segments"]))
        elif diarize:
            logger.info("diarize=true requested but no speaker embedding model is available (SPEAKER_EMBEDDING_MODEL)")
        return result

    def _diarize_audio(x: "np.ndarray", lang: str, app: FastAPI, settings: Settings) -> list[dict]:
        """Segment the uploaded audio by VAD pauses and label each with a speaker.

        Timestamps are cumulative speech-samples based; silence between
        segments is not counted, so they are approximate.
        """
        endpointing = Endpointing(
            app.state.vad_factory(),
            sample_rate=settings.sample_rate,
            min_speech_ms=settings.min_speech_ms,
            silence_ms=settings.silence_ms,
            max_segment_ms=settings.max_segment_ms,
            speech_pad_ms=settings.speech_pad_ms,
        )
        segments = endpointing.push(x) + endpointing.flush()
        registry = SpeakerRegistry(
            _load_speaker(app),
            threshold=settings.speaker_threshold,
            min_segment_ms=settings.speaker_min_segment_ms,
            sample_rate=settings.sample_rate,
        )
        out: list[dict] = []
        offset = 0
        for seg in segments:
            text = app.state.stt.transcribe(seg, language=lang, vad=True)
            try:
                speaker, _ = registry.assign(seg)
            except Exception:
                logger.warning("speaker assignment failed; leaving segment unlabeled", exc_info=True)
                speaker = None
            out.append({
                "start": round(offset / settings.sample_rate, 3),
                "end": round((offset + seg.size) / settings.sample_rate, 3),
                "text": text,
                "speaker": speaker,
            })
            offset += seg.size
        return out

    @app.websocket("/v1/stt/stream")
    async def stt_stream(ws: WebSocket, language: AutoLanguage | None = None, diarize: bool = False):
        if not await ws_auth_or_close(ws, settings.api_key, settings.allow_no_api_key):
            app.state.metrics.incr("ws_unauthorized")
            return
        await ws.accept()
        sid = new_session_id()
        app.state.metrics.incr("stt_stream_sessions")
        logger.info("stt.stream start session=%s", sid)
        guard = WsGuard(
            max_seconds=settings.ws_max_seconds,
            max_frame_bytes=settings.ws_max_frame_bytes,
            max_bytes=(
                settings.sample_rate * 2 * settings.ws_max_seconds
                if settings.ws_max_seconds > 0
                else 0  # 0 = unlimited, matches ws_max_seconds=0
            ),
        )
        endpointing = Endpointing(
            app.state.vad_factory(),
            sample_rate=settings.sample_rate,
            min_speech_ms=settings.min_speech_ms,
            silence_ms=settings.silence_ms,
            max_segment_ms=settings.max_segment_ms,
            speech_pad_ms=settings.speech_pad_ms,
        )
        speaker = _load_speaker(app)
        registry = None
        if diarize and speaker is None:
            logger.info("diarize=true requested but no speaker embedding model is available (SPEAKER_EMBEDDING_MODEL)")
        if diarize and speaker is not None:
            registry = SpeakerRegistry(
                speaker,
                threshold=settings.speaker_threshold,
                min_segment_ms=settings.speaker_min_segment_ms,
                sample_rate=settings.sample_rate,
            )
            logger.info(
                "stt.stream diarization on session=%s threshold=%.2f min_segment_ms=%d",
                sid, settings.speaker_threshold, settings.speaker_min_segment_ms,
            )
        session = STTStreamSession(
            app.state.stt,
            endpointing,
            language=_resolve_stt_language(language, settings.stt_language),
            partial_every_ms=settings.partial_every_ms,
            detector=app.state.lid_factory(),
            min_detect_prob=settings.stt_min_detect_prob,
            registry=registry,
        )
        try:
            while True:
                msg = await ws.receive()
                if guard.expired:
                    logger.info(
                        "stt.stream limit reached: session too long session=%s max_seconds=%d received_bytes=%d",
                        sid, settings.ws_max_seconds, guard.received,
                    )
                    await ws.send_json({"type": "error", "message": "session too long"})
                    break
                violation = guard.check_frame(msg)
                if violation:
                    logger.info(
                        "stt.stream limit reached: %s session=%s received_bytes=%d max_bytes=%d max_frame_bytes=%d",
                        violation, sid, guard.received,
                        guard.max_bytes,
                        settings.ws_max_frame_bytes,
                    )
                    await ws.send_json({"type": "error", "message": violation})
                    break
                if msg.get("bytes") is not None:
                    for event in await asyncio.to_thread(session.feed, msg["bytes"]):
                        await ws.send_json(event)
                elif msg.get("text") is not None:
                    ctrl = json.loads(msg["text"])
                    if ctrl.get("type") == "end":
                        for event in await asyncio.to_thread(session.finish):
                            await ws.send_json(event)
                        break
        except WebSocketDisconnect:
            pass
        finally:
            app.state.metrics.incr("stt_stream_ended")
            logger.info("stt.stream end session=%s received_bytes=%d", sid, guard.received)

    @app.post("/v1/tts", dependencies=[auth])
    async def tts(req: TTSRequest):
        try:
            audio = app.state.tts.synthesize(req.text, req.voice or settings.tts_voice, language=req.language)
            sample_rate = app.state.tts.sample_rate_for(req.language)
        except ValueError as e:
            raise HTTPException(status_code=400, detail=str(e)) from e
        pcm = float32_to_pcm16(audio)
        return Response(content=wav_bytes(pcm, sample_rate), media_type="audio/wav")

    async def _synthesize_and_send(ws: WebSocket, sentences, voice: str, language: Language | None) -> bool:
        try:
            for chunk in app.state.tts.synthesize_stream(iter(sentences), voice, language=language):
                await ws.send_bytes(float32_to_pcm16(chunk))
            return True
        except ValueError as e:
            await ws.send_json({"type": "error", "message": str(e)})
            return False

    @app.websocket("/v1/tts/stream")
    async def tts_stream(ws: WebSocket, language: Language | None = None):
        if not await ws_auth_or_close(ws, settings.api_key, settings.allow_no_api_key):
            app.state.metrics.incr("ws_unauthorized")
            return
        await ws.accept()
        sid = new_session_id()
        app.state.metrics.incr("tts_stream_sessions")
        logger.info("tts.stream start session=%s", sid)
        guard = WsGuard(
            max_seconds=settings.ws_max_seconds,
            max_frame_bytes=settings.ws_max_frame_bytes,
            max_bytes=1024 * 1024 * 16,
        )
        await ws.send_json(
            {"type": "start", "sample_rate": app.state.tts.sample_rate_for(language), "format": "pcm16", "channels": 1}
        )
        buf = ""
        try:
            while True:
                msg = await ws.receive()
                if guard.expired:
                    logger.info(
                        "tts.stream limit reached: session too long session=%s max_seconds=%d received_bytes=%d",
                        sid, settings.ws_max_seconds, guard.received,
                    )
                    await ws.send_json({"type": "error", "message": "session too long"})
                    break
                violation = guard.check_frame(msg)
                if violation:
                    logger.info(
                        "tts.stream limit reached: %s session=%s received_bytes=%d max_bytes=%d max_frame_bytes=%d",
                        violation, sid, guard.received,
                        1024 * 1024 * 16,
                        settings.ws_max_frame_bytes,
                    )
                    await ws.send_json({"type": "error", "message": violation})
                    break
                if msg.get("text") is None:
                    continue
                ctrl = json.loads(msg["text"])
                if ctrl.get("type") == "text":
                    buf += ctrl.get("text", "")
                    complete, buf = take_complete_sentences(buf)
                    if not await _synthesize_and_send(ws, complete, ctrl.get("voice") or settings.tts_voice, language):
                        break
                elif ctrl.get("type") == "end":
                    if buf.strip():
                        if not await _synthesize_and_send(ws, [buf], ctrl.get("voice") or settings.tts_voice, language):
                            break
                    await ws.send_json({"type": "done"})
                    break
        except WebSocketDisconnect:
            pass
        finally:
            app.state.metrics.incr("tts_stream_ended")
            logger.info("tts.stream end session=%s received_bytes=%d", sid, guard.received)

    @app.websocket("/v1/chat")
    async def chat(ws: WebSocket):
        if not await ws_auth_or_close(ws, settings.api_key, settings.allow_no_api_key):
            app.state.metrics.incr("ws_unauthorized")
            return
        await ws.accept()
        sid = new_session_id()
        app.state.metrics.incr("chat_sessions")
        logger.info("chat start session=%s", sid)
        ws_guard = WsGuard(
            max_seconds=settings.ws_max_seconds,
            max_frame_bytes=settings.ws_max_frame_bytes,
            max_bytes=1024 * 1024 * 16,
        )
        session: ChatSession | None = None

        async def _max_duration_guard() -> None:
            if settings.chat_max_minutes > 0:
                await asyncio.sleep(settings.chat_max_minutes * 60)
                logger.info(
                    "chat limit reached: max_duration session=%s max_minutes=%d",
                    sid, settings.chat_max_minutes,
                )

        guard = asyncio.create_task(_max_duration_guard())
        receive = asyncio.create_task(ws.receive())
        try:
            while True:
                done, _ = await asyncio.wait({receive, guard}, return_when=asyncio.FIRST_COMPLETED)
                if guard in done:
                    if session is not None:
                        await ws.send_json({"type": "session.closed", "reason": "max_duration"})
                    break
                msg = receive.result()
                receive = asyncio.create_task(ws.receive())
                if ws_guard.expired:
                    logger.info(
                        "chat limit reached: session too long session=%s max_seconds=%d received_bytes=%d",
                        sid, settings.ws_max_seconds, ws_guard.received,
                    )
                    await ws.send_json({"type": "error", "error": {"message": "session too long"}})
                    break
                violation = ws_guard.check_frame(msg)
                if violation:
                    logger.info(
                        "chat limit reached: %s session=%s received_bytes=%d max_bytes=%d max_frame_bytes=%d",
                        violation, sid, ws_guard.received,
                        1024 * 1024 * 16,
                        settings.ws_max_frame_bytes,
                    )
                    await ws.send_json({"type": "error", "error": {"message": violation}})
                    break
                if msg.get("text") is None:
                    continue
                try:
                    ctrl = json.loads(msg["text"])
                except json.JSONDecodeError:
                    await ws.send_json({"type": "error", "error": {"message": "invalid JSON frame"}})
                    break
                kind = ctrl.get("type")
                if kind == "session.start":
                    if session is not None:
                        await ws.send_json({"type": "error", "error": {"message": "session already started"}})
                        break
                    session = ChatSession(
                        stt=app.state.stt,
                        tts=app.state.tts,
                        llm=app.state.llm,
                        endpointing=Endpointing(
                            app.state.vad_factory(),
                            sample_rate=settings.sample_rate,
                            min_speech_ms=settings.min_speech_ms,
                            silence_ms=settings.silence_ms,
                            max_segment_ms=settings.max_segment_ms,
                            speech_pad_ms=settings.speech_pad_ms,
                        ),
                        language=_resolve_stt_language(None, settings.stt_language),
                        partial_every_ms=settings.partial_every_ms,
                        detector=app.state.lid_factory(),
                        min_detect_prob=settings.stt_min_detect_prob,
                        max_history=settings.chat_max_history,
                    )
                    await ws.send_json(await session.start(ctrl.get("instructions", ""), ctrl.get("input") or []))
                elif session is None:
                    await ws.send_json({"type": "error", "error": {"message": "session.start required first"}})
                    break
                elif kind == "session.input_audio.append":
                    try:
                        pcm = base64.b64decode(ctrl.get("audio", ""), validate=True)
                    except ValueError:
                        await ws.send_json({"type": "error", "error": {"message": "invalid base64 audio"}})
                        break
                    for event in await session.append_audio(pcm):
                        await ws.send_json(event)
                elif kind == "session.thinking.append":
                    await ws.send_json(await session.append_thinking(ctrl.get("event_id"), ctrl.get("content", "")))
                elif kind == "session.commentary.append":
                    for event in await session.append_commentary(ctrl.get("event_id"), ctrl.get("content", "")):
                        await ws.send_json(event)
                elif kind == "session.instructions.append":
                    await ws.send_json(await session.append_instructions(ctrl.get("event_id"), ctrl.get("content", "")))
                elif kind == "session.close":
                    await ws.send_json(await session.close())
                    break
                else:
                    await ws.send_json({"type": "error", "error": {"message": f"unknown frame type: {kind!r}"}})
                    break
        except WebSocketDisconnect:
            pass
        finally:
            guard.cancel()
            receive.cancel()
            app.state.metrics.incr("chat_ended")
            logger.info("chat end session=%s received_bytes=%d", sid, ws_guard.received)

    return app


app = create_app()
