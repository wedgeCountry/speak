# Requirements: `answer` as a voice backend for full-duplex-code (fdc)

Status: proposed. Author: @wedgeCountry. Scope: changes to **this** repository (`answer`) so that
[full-duplex-code](https://github.com/wedgeCountry/full_duplex_code) can use `answer` as one of its
pluggable voice providers (`--voice-provider answer`). The fdc-side provider is tracked separately.

## Background

fdc's bridge talks to a voice backend through one session contract (`src/voice/provider.ts` in fdc):
a single per-conversation WebSocket session with lifecycle events, 24 kHz PCM16 audio both ways,
transcripts both ways, and silent-context appends. `answer` today exposes two independent channels
(`WS /v1/stt/stream`, `WS /v1/tts/stream`) with the LLM on the caller's side, so it needs a combined
endpoint plus a server-side LM to fit.

**Chosen option: A** — a small local LM inside `answer` summarizes what the coding agent did and holds
the spoken conversation; fdc decides what reaches the coding agent (delegation stays on fdc's side).

## R1 — Combined endpoint `WS /v1/chat`

One WebSocket per conversation. JSON text frames; PCM16 audio as base64 in `audio`/`delta` fields.

Client → server:

| frame | fields | meaning |
| --- | --- | --- |
| `session.start` | `instructions`, `input[]` | begin session: system instructions + prior conversation items |
| `session.input_audio.append` | `audio` | microphone PCM, real-time paced, 24 kHz PCM16 mono |
| `session.thinking.append` | `event_id`, `content` | silent context: what the agent did (hidden from speech) |
| `session.commentary.append` | `event_id`, `content` | text the companion should say aloud |
| `session.instructions.append` | `event_id`, `content` | standing instruction, countermanding earlier ones |
| `session.close` | — | end the session |

Server → client:

| frame | fields | meaning |
| --- | --- | --- |
| `session.started` | `session: { id }` | all stages ready; sent once, within 20 s of connect |
| `session.output_audio.delta` | `delta` | companion speech, 24 kHz PCM16 base64 |
| `session.input_transcript.delta` | `delta` | operator's words as recognized |
| `session.output_transcript.delta` | `delta` | companion's words as spoken |
| `session.thinking.appended` / `session.commentary.appended` / `session.instructions.appended` | `client_event_id` | ack of an append; must echo the `event_id` |
| `session.closed` | `reason` | session ended cleanly |
| `error` | `error: { message }` | fatal; fdc aborts the session |

## R2 — Server-side LM stage, with an `instructions` parameter

Add an LM stage between STT and TTS (the "LM call in between"), configured by env:

- `LLM_BASE_URL` (default `http://127.0.0.1:11434/v1` — Ollama), `LLM_MODEL`, optional `LLM_API_KEY`.
- The LM endpoint call **must carry an `instructions` parameter** (string): fdc passes its startup
  instructions in `session.start.instructions`, and every `session.instructions.append` updates them.
  Concretely: when calling the LM (chat-completions-compatible endpoint), include the current
  instructions as the system message, e.g. `{"model": …, "messages": [{"role": "system", "content":
  instructions}, …]}` — or an equivalent top-level `"instructions"` field if the endpoint supports it.
  `thinking` appends go in as developer/assistant context messages; `commentary` appends as assistant
  text to speak.
- The LM summarizes agent work for the operator (short spoken summaries, not narration) and answers
  smalltalk itself; fdc decides what is delegated to the coding agent.

## R3 — Audio format

`WS /v1/chat` speaks **24 kHz PCM16 mono** base64 both ways. Resample internally: 24 kHz → 16 kHz for
faster-whisper, TTS engine rate → 24 kHz out. Existing `/v1/stt*`, `/v1/tts*` endpoints keep their
current formats unchanged.

## R4 — Session semantics fdc relies on

- `session.started` only after VAD + STT + LM + TTS are ready (fdc times out at 20 s).
- Every append is acked with its `client_event_id`; fdc fails appends whose acks stall 20 s, so acks
  may be immediate but must echo the id.
- Input audio is real-time paced (fdc enforces this itself; the server may rely on it).
- Client `session.close` → server replies `session.closed` and closes; abrupt socket close means an
  unfinalized end.
- Server-side VAD/turn detection (existing `app/vad.py` endpointing) drives when the LM is invoked.

## R5 — Config & docs

- `app/config.py` + `.env.example`: add `LLM_BASE_URL`, `LLM_MODEL`, `LLM_API_KEY`, and a
  `CHAT_MAX_MINUTES` cap (default e.g. 10) for `/v1/chat` sessions.
- README: new "fdc integration" section documenting `WS /v1/chat`, the wire protocol tables above,
  the `instructions` parameter contract, and the new env vars.
- `scripts/verify_voice_server.py`: add a `/v1/chat` leg (connect, `session.start`, one audio frame,
  expect `session.started` + acks + `session.closed`).

## R6 — Tests

- Unit/integration tests with a **mock LM** (httpx mock transport; no GPU, no Ollama needed):
  full `/v1/chat` round trip — `session.start` with instructions → audio in → STT transcript →
  mock-LM reply (assert the request carried the `instructions` system message) → PCM out → append
  acks echo `client_event_id` → `session.close` → `session.closed`.
- Assert instruction updates: a `session.instructions.append` must change the `instructions` sent to
  the LM on the next call.
- All existing endpoint tests keep passing unchanged.

## R7 — fdc-side counterpart (not this repo)

fdc adds `src/voice/providers/answer.ts` speaking the R1 protocol, `config/voice/answer.json`
(`{ "url": "ws://127.0.0.1:8000/v1/chat" }`), capabilities
`{ nativeProtocol: false, webrtc: false, fork: false, contextRatio: false, usage: false }`,
mock-server unit tests, and an `FDC_TEST_ANSWER_URL` integration leg. Selected with
`--voice-provider answer`.

## Out of scope

Full-duplex barge-in (that is Moshi's slot in fdc), WebRTC transport, server-side session
storage/forking, usage billing, languages beyond en/de, changes to the existing `/v1/stt*` and
`/v1/tts*` endpoints' behavior.
