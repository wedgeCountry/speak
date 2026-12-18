# Voice companion interface (`/v1`)

Contract of the HTTP + WebSocket API exposed by `app/main.py`. Versioned under
`/v1`; breaking changes require a version bump.

## Authentication

- `SPEAK_API_KEY` set: every `/v1/*` route **and** WebSocket endpoint requires
  `Authorization: Bearer <SPEAK_API_KEY>` (constant-time compare). Missing or
  wrong key -> HTTP 401; WebSocket handshake is closed with code 4401 (surfaced
  by the server as a 403 handshake response).
- `SPEAK_API_KEY` unset: only loopback peers are accepted (HTTP 403 otherwise),
  and the server refuses to start on a non-loopback `HOST`.
- `SPEAK_ALLOW_NO_API_KEY=1` (default `0`): overrides the above when no key is
  set — the server may bind a non-loopback `HOST` and accepts non-loopback
  peers without a bearer token. Only enable on trusted networks.
- `GET /health` is the only unauthenticated route (liveness, no state).
- `GET /ready` (auth required) reports per-component readiness:
  `{"status": "ready", "stt": true, "tts": true, "chat": true}` once the
  models are loaded (`chat` = LLM client available for `/v1/chat`); 503 with
  `{"status": "loading", ...}` while STT/TTS are still loading.

## HTTP endpoints

- `GET /health` -> `{"status": "ok"}` (liveness)
- `GET /ready` -> `{"status": "ready"}` (readiness, auth)
- `GET /v1/metrics` -> JSON counter snapshot (auth)
- `POST /v1/stt` -> multipart `file` (WAV), optional `?language=en|de|auto`;
  max `MAX_UPLOAD_BYTES` (413 beyond); `{"text", "language", ...}`.
  With `?diarize=true` and `SPEAKER_EMBEDDING_MODEL` configured, the response
  additionally contains `"segments": [{"start", "end", "text", "speaker"}]`
  (start/end are approximate, speech-only). Without a model the parameter is
  ignored and the response is unchanged. The default model is ReDimNet2-plus
  (`hf://chrissmartin/redimnet2-plus-onnx/redimnet2-plus.onnx`), downloaded from
  Hugging Face on first use like the STT model; use a local path or another
  `hf://<repo>/<file>` spec, and set the variable empty to disable diarization.
- `POST /v1/tts` -> JSON `{text, voice?, language?}` -> WAV bytes

## WebSocket endpoints

All under `/v1`, all auth-checked before accept, all limited per session by
`WS_MAX_SECONDS` (duration), `WS_MAX_FRAME_BYTES` (single frame) and a total
byte cap. Violations are reported as an explicit `{"type": "error", ...}`
event before the socket closes - never a silent drop.

- `/v1/stt/stream`: binary frames = PCM16, 16 kHz, mono, little-endian.
  Text frame `{"type": "end"}` finishes. Server -> client JSON events:
  `partial`, `final`, `done`, `error`, each with `text`/`language` as
  applicable. With `?diarize=true` and `SPEAKER_EMBEDDING_MODEL` configured,
  `final` events additionally carry `"speaker": "Speaker N"` (plus
  `"speaker_new": true` on first appearance), `partial` events carry the
  current `"speaker"`, and a `{"type": "speakers", "speakers": [...]}` summary
  is sent before `done`. Without a model the parameter is ignored and the
  events are unchanged.
- `/v1/tts/stream`: text frames `{"type": "text", "text", "voice"?}` and
  `{"type": "end"}`; server sends a `start` event then binary PCM16 chunks,
  then `done`/`error`.
- `/v1/chat`: session protocol (`session.start`, `session.input_audio.append`
  with base64 PCM, ..., `session.close`); every failure is an
  `{"type": "error", "error": {"message"}}` event.

## Observability

Every WebSocket session gets a short correlation id (`session=<id>` in the
`speak` logger) and is counted in the metrics snapshot (`stt_stream_sessions`,
`stt_stream_ended`, `ws_unauthorized`, ...), exposed at `GET /v1/metrics`.
