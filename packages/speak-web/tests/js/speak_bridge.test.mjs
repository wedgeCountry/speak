import test from "node:test";
import assert from "node:assert/strict";
import http from "node:http";

import { createSpeakBridge, VOICE_UNAVAILABLE_MSG } from "../../src/speak_web/webclient/speak_bridge.js";

async function withServer(handler, fn) {
  const server = http.createServer(handler);
  await new Promise((r) => server.listen(0, "127.0.0.1", r));
  const port = server.address().port;
  try {
    await fn(`http://127.0.0.1:${port}/api`);
  } finally {
    server.close();
  }
}

function readBody(req) {
  return new Promise((resolve) => {
    const chunks = [];
    req.on("data", (c) => chunks.push(c));
    req.on("end", () => resolve(Buffer.concat(chunks)));
  });
}

test("voiceStatus returns the bridge status JSON", async () => {
  await withServer((req, res) => {
    if (req.url === "/api/status") {
      res.setHeader("content-type", "application/json");
      res.end(JSON.stringify({ available: true, stt: true, tts: true }));
    } else {
      res.statusCode = 404;
      res.end();
    }
  }, async (prefix) => {
    const bridge = createSpeakBridge({ prefix });
    assert.deepEqual(await bridge.voiceStatus(), { available: true, stt: true, tts: true });
  });
});

test("voiceStatus maps connection failure to unavailable", async () => {
  const bridge = createSpeakBridge({ prefix: "http://127.0.0.1:1/api" }); // nothing listens
  assert.deepEqual(await bridge.voiceStatus(), { available: false, stt: false, tts: false });
});

test("transcribeAudio posts multipart WAV and returns text", async () => {
  await withServer(async (req, res) => {
    const body = await readBody(req);
    assert.ok(req.url.startsWith("/api/stt"));
    assert.ok(req.headers["content-type"].includes("multipart/form-data"));
    assert.ok(body.includes(Buffer.from("RIFF")));
    res.setHeader("content-type", "application/json");
    res.end(JSON.stringify({ text: "hello there", language: "en" }));
  }, async (prefix) => {
    const bridge = createSpeakBridge({ prefix });
    const wav = new Blob([new Uint8Array([82, 73, 70, 70])], { type: "audio/wav" }); // "RIFF"
    assert.equal(await bridge.transcribeAudio(wav), "hello there");
  });
});

test("transcribeAudio maps 503 to the unavailable message", async () => {
  await withServer((req, res) => {
    res.statusCode = 503;
    res.end(JSON.stringify({ detail: "loading" }));
  }, async (prefix) => {
    const bridge = createSpeakBridge({ prefix });
    await assert.rejects(() => bridge.transcribeAudio(new Blob(["x"])), new Error(VOICE_UNAVAILABLE_MSG));
  });
});

test("testVoiceServer posts host/port only (no API key) and returns the probe result", async () => {
  await withServer(async (req, res) => {
    const body = JSON.parse((await readBody(req)).toString());
    assert.equal(req.url, "/api/test");
    assert.deepEqual(Object.keys(body).sort(), ["host", "port"]);
    res.setHeader("content-type", "application/json");
    res.end(JSON.stringify({ available: true, stt: true, tts: false }));
  }, async (prefix) => {
    const bridge = createSpeakBridge({ prefix });
    assert.deepEqual(await bridge.testVoiceServer({ host: "127.0.0.1", port: "8000" }), { available: true, stt: true, tts: false });
  });
});

test("openTtsStream sends text frames (with voice) and routes start/pcm/done", async () => {
  class FakeWS {
    static OPEN = 1;
    constructor(url) {
      this.url = url;
      this.readyState = FakeWS.OPEN;
      this.sent = [];
      this.binaryType = "";
      FakeWS.last = this;
    }
    send(d) { this.sent.push(d); }
    close() { this.readyState = 3; this.onclose?.(); }
  }
  const oldWS = globalThis.WebSocket;
  const oldLocation = globalThis.location;
  globalThis.WebSocket = FakeWS;
  globalThis.location = { protocol: "http:", host: "app.test" };
  try {
    const bridge = createSpeakBridge({ prefix: "/api" });
    const events = [];
    const pcm = [];
    const tts = bridge.openTtsStream({
      language: "de",
      onEvent: (ev) => events.push(ev),
      onPcm: (buf) => pcm.push(buf),
      onError: () => {},
    });
    const ws = FakeWS.last;
    assert.equal(ws.url, "ws://app.test/api/tts/stream?language=de");
    assert.equal(ws.binaryType, "arraybuffer");
    tts.sendText("Hallo", "de-voice");
    tts.end();
    assert.deepEqual(JSON.parse(ws.sent[0]), { type: "text", text: "Hallo", voice: "de-voice" });
    assert.deepEqual(JSON.parse(ws.sent[1]), { type: "end" });
    ws.onmessage({ data: JSON.stringify({ type: "start", sample_rate: 24000 }) });
    ws.onmessage({ data: new ArrayBuffer(8) });
    ws.onmessage({ data: JSON.stringify({ type: "done" }) });
    assert.deepEqual(events, [{ type: "start", sample_rate: 24000 }]);
    assert.equal(pcm.length, 1);
    assert.equal(await tts.waitDone(1000), true);
  } finally {
    globalThis.WebSocket = oldWS;
    globalThis.location = oldLocation;
  }
});

test("openSttStream builds the ws URL and dispatches partial/final/done events", async () => {
  class FakeWS {
    static OPEN = 1;
    constructor(url) {
      this.url = url;
      this.readyState = FakeWS.OPEN;
      this.sent = [];
      FakeWS.last = this;
    }
    send(d) { this.sent.push(d); }
    close() { this.readyState = 3; this.onclose?.(); }
  }
  const oldWS = globalThis.WebSocket;
  const oldLocation = globalThis.location;
  globalThis.WebSocket = FakeWS;
  globalThis.location = { protocol: "http:", host: "app.test" };
  try {
    const bridge = createSpeakBridge({ prefix: "/api" });
    const events = [];
    const stt = bridge.openSttStream({
      language: "de",
      onEvent: (ev) => events.push(ev),
      onError: () => {},
    });
    const ws = FakeWS.last;
    assert.equal(ws.url, "ws://app.test/api/stt/stream?language=de");
    assert.equal(stt.open, true);
    stt.send(new ArrayBuffer(8));
    stt.end();
    assert.deepEqual(ws.sent[1], JSON.stringify({ type: "end" }));
    ws.onmessage({ data: JSON.stringify({ type: "partial", text: "hal" }) });
    ws.onmessage({ data: JSON.stringify({ type: "final", text: "hallo" }) });
    ws.onmessage({ data: "not json" });
    ws.onmessage({ data: JSON.stringify({ type: "done" }) });
    assert.deepEqual(events, [{ type: "partial", text: "hal" }, { type: "final", text: "hallo" }]);
    assert.equal(await stt.waitDone(1000), true);
  } finally {
    globalThis.WebSocket = oldWS;
    globalThis.location = oldLocation;
  }
});

test("openSttStream forwards the diarize flag in the ws URL", async () => {
  class FakeWS {
    static OPEN = 1;
    constructor(url) {
      this.url = url;
      this.readyState = FakeWS.OPEN;
      this.sent = [];
      FakeWS.last = this;
    }
    send(d) { this.sent.push(d); }
    close() { this.readyState = 3; this.onclose?.(); }
  }
  const oldWS = globalThis.WebSocket;
  const oldLocation = globalThis.location;
  globalThis.WebSocket = FakeWS;
  globalThis.location = { protocol: "http:", host: "app.test" };
  try {
    const bridge = createSpeakBridge({ prefix: "/api" });
    bridge.openSttStream({ language: "de", diarize: true, onEvent: () => {}, onError: () => {} });
    assert.equal(FakeWS.last.url, "ws://app.test/api/stt/stream?language=de&diarize=true");
    bridge.openSttStream({ diarize: true, onEvent: () => {}, onError: () => {} });
    assert.equal(FakeWS.last.url, "ws://app.test/api/stt/stream?diarize=true");
    bridge.openSttStream({ onEvent: () => {}, onError: () => {} });
    assert.equal(FakeWS.last.url, "ws://app.test/api/stt/stream");
  } finally {
    globalThis.WebSocket = oldWS;
    globalThis.location = oldLocation;
  }
});
