import base64
import json

import httpx

from conftest import make_client, make_wav_pcm

CHAT_SR = 24000

# One speech turn: 10 speech frames + 25 silence frames finalizes the segment
# (800 ms at 512 samples/frame). FakeVAD.reset() restarts the pattern after each
# finalized segment, so the same 35 frames produce one turn per batch.
TURN = [True] * 10 + [False] * 25
TURN_FRAMES = len(TURN)


def make_mock_llm(calls, reply="Mock reply."):
    from app.llm import ChatCompletionsLLM

    def handler(request):
        calls.append(request)
        return httpx.Response(200, json={"choices": [{"message": {"content": reply}}]})

    return ChatCompletionsLLM(
        base_url="http://mock-llm/v1",
        model="mock-model",
        client=httpx.AsyncClient(transport=httpx.MockTransport(handler)),
    )


def send_audio(ws, seconds_per_frame=768 / CHAT_SR):
    chunk = make_wav_pcm(seconds_per_frame, sr=CHAT_SR)
    ws.send_text(json.dumps({"type": "session.input_audio.append", "audio": base64.b64encode(chunk).decode()}))


def receive_until(ws, predicate, limit=50):
    events = []
    for _ in range(limit):
        ev = ws.receive_json()
        events.append(ev)
        if predicate(ev):
            return events
    raise AssertionError(f"no matching event within {limit} frames; got: {events}")


def llm_bodies(calls):
    return [json.loads(c.content) for c in calls]


def test_chat_full_round_trip_with_instructions():
    calls = []
    llm = make_mock_llm(calls)
    client = make_client(vad_pattern=TURN, llm_client=llm)
    with client.websocket_connect("/v1/chat") as ws:
        ws.send_text(json.dumps({
            "type": "session.start",
            "instructions": "Be brief.",
            "input": [{"role": "user", "content": "earlier question"}],
        }))
        started = ws.receive_json()
        assert started["type"] == "session.started"
        assert started["session"]["id"]

        for _ in range(TURN_FRAMES):
            send_audio(ws)
        events = receive_until(ws, lambda e: e["type"] == "session.output_audio.delta")

        kinds = [e["type"] for e in events]
        assert "session.input_transcript.delta" in kinds
        assert "session.output_transcript.delta" in kinds
        input_delta = next(e for e in events if e["type"] == "session.input_transcript.delta")
        assert input_delta["delta"].startswith("heard")
        output_delta = next(e for e in events if e["type"] == "session.output_transcript.delta")
        assert output_delta["delta"] == "Mock reply."
        audio_delta = next(e for e in events if e["type"] == "session.output_audio.delta")
        pcm = base64.b64decode(audio_delta["delta"])
        assert len(pcm) > 0 and len(pcm) % 2 == 0

        bodies = llm_bodies(calls)
        assert len(bodies) == 1
        assert bodies[0]["model"] == "mock-model"
        assert str(calls[0].url) == "http://mock-llm/v1/chat/completions"
        messages = bodies[0]["messages"]
        assert messages[0] == {"role": "system", "content": "Be brief."}
        assert {"role": "user", "content": "earlier question"} in messages
        assert messages[-1]["role"] == "user"
        assert messages[-1]["content"].startswith("heard")

        ws.send_text(json.dumps({"type": "session.close"}))
        closed = ws.receive_json()
        assert closed["type"] == "session.closed"
        assert closed["reason"] == "client_close"


def test_chat_append_acks_echo_client_event_id():
    calls = []
    llm = make_mock_llm(calls)
    client = make_client(vad_pattern=[], llm_client=llm)
    with client.websocket_connect("/v1/chat") as ws:
        ws.send_text(json.dumps({"type": "session.start", "instructions": "Be brief.", "input": []}))
        assert ws.receive_json()["type"] == "session.started"

        ws.send_text(json.dumps({"type": "session.thinking.append", "event_id": "evt-think", "content": "agent ran tests"}))
        ack = ws.receive_json()
        assert ack == {"type": "session.thinking.appended", "client_event_id": "evt-think"}

        ws.send_text(json.dumps({"type": "session.commentary.append", "event_id": "evt-say", "content": "Tests passed."}))
        events = receive_until(ws, lambda e: e["type"] == "session.output_audio.delta")
        assert events[0] == {"type": "session.commentary.appended", "client_event_id": "evt-say"}
        transcript = next(e for e in events if e["type"] == "session.output_transcript.delta")
        assert transcript["delta"] == "Tests passed."

        ws.send_text(json.dumps({"type": "session.instructions.append", "event_id": "evt-inst", "content": "Answer in German."}))
        ack = ws.receive_json()
        assert ack == {"type": "session.instructions.appended", "client_event_id": "evt-inst"}

        ws.send_text(json.dumps({"type": "session.close"}))
        assert ws.receive_json()["type"] == "session.closed"


def test_chat_instructions_append_changes_next_llm_call():
    calls = []
    llm = make_mock_llm(calls)
    client = make_client(vad_pattern=TURN, llm_client=llm)
    with client.websocket_connect("/v1/chat") as ws:
        ws.send_text(json.dumps({"type": "session.start", "instructions": "Be brief.", "input": []}))
        assert ws.receive_json()["type"] == "session.started"

        for _ in range(TURN_FRAMES):
            send_audio(ws)
        receive_until(ws, lambda e: e["type"] == "session.output_audio.delta")
        assert llm_bodies(calls)[0]["messages"][0]["content"] == "Be brief."

        ws.send_text(json.dumps({"type": "session.instructions.append", "event_id": "e1", "content": "Speak German now."}))
        assert ws.receive_json()["type"] == "session.instructions.appended"

        for _ in range(TURN_FRAMES):
            send_audio(ws)
        receive_until(ws, lambda e: e["type"] == "session.output_audio.delta")

        assert len(calls) == 2
        bodies = llm_bodies(calls)
        assert bodies[1]["messages"][0] == {"role": "system", "content": "Speak German now."}
        # thinking/commentary context is visible to the LLM as conversation messages
        assert any(m["role"] == "assistant" and m["content"] == "Mock reply." for m in bodies[1]["messages"])

        ws.send_text(json.dumps({"type": "session.close"}))
        assert ws.receive_json()["type"] == "session.closed"


def test_chat_error_before_session_start():
    calls = []
    llm = make_mock_llm(calls)
    client = make_client(vad_pattern=[], llm_client=llm)
    with client.websocket_connect("/v1/chat") as ws:
        send_audio(ws)
        ev = ws.receive_json()
        assert ev["type"] == "error"
        assert "session.start" in ev["error"]["message"]


def test_chat_unknown_frame_type_is_error():
    calls = []
    llm = make_mock_llm(calls)
    client = make_client(vad_pattern=[], llm_client=llm)
    with client.websocket_connect("/v1/chat") as ws:
        ws.send_text(json.dumps({"type": "session.start", "instructions": "", "input": []}))
        assert ws.receive_json()["type"] == "session.started"
        ws.send_text(json.dumps({"type": "session.bogus"}))
        ev = ws.receive_json()
        assert ev["type"] == "error"
        assert "session.bogus" in ev["error"]["message"]


def test_chat_start_input_content_parts_normalized_to_text():
    calls = []
    llm = make_mock_llm(calls)
    client = make_client(vad_pattern=TURN, llm_client=llm)
    with client.websocket_connect("/v1/chat") as ws:
        ws.send_text(json.dumps({
            "type": "session.start",
            "instructions": "Be brief.",
            "input": [
                {"role": "user", "content": [{"type": "input_text", "text": "hello"}, {"type": "input_text", "text": "there"}]},
                {"role": "assistant", "content": "Hi! How can I help?"},
            ],
        }))
        assert ws.receive_json()["type"] == "session.started"

        for _ in range(TURN_FRAMES):
            send_audio(ws)
        receive_until(ws, lambda e: e["type"] == "session.output_audio.delta")

        messages = llm_bodies(calls)[0]["messages"]
        assert {"role": "user", "content": "hello there"} in messages
        assert {"role": "assistant", "content": "Hi! How can I help?"} in messages
        assert all(isinstance(m["content"], str) for m in messages)

        ws.send_text(json.dumps({"type": "session.close"}))
        assert ws.receive_json()["type"] == "session.closed"
