import test from "node:test";
import assert from "node:assert/strict";

import {
  Pcm16Streamer,
  encodeWav,
  joinTranscript,
  mergeTranscript,
  spliceAtCursor,
  createSttRecorder,
  createSpeaker,
} from "../../src/speak_web/webclient/speak_client.js";

test("joinTranscript joins final and partial with one space", () => {
  assert.equal(joinTranscript("hello", "world"), "hello world");
  assert.equal(joinTranscript("hello", ""), "hello");
  assert.equal(joinTranscript("", "world"), "world");
  assert.equal(joinTranscript("", ""), "");
});

test("mergeTranscript only counts results from resultIndex, final vs interim", () => {
  const results = [
    { isFinal: true, 0: { transcript: "Hello" } },
    { isFinal: false, 0: { transcript: " world" } },
    { isFinal: true, 0: { transcript: " again" } },
  ];
  const m = mergeTranscript("", results, 1);
  assert.equal(m.final, " again");
  assert.equal(m.text, " again world");
  const m2 = mergeTranscript("Hello", results, 1);
  assert.equal(m2.final, "Hello again");
  assert.equal(m2.text, "Hello again world");
});

test("spliceAtCursor inserts at the cursor and clamps out-of-range positions", () => {
  assert.deepEqual(spliceAtCursor("helloworld", 5, 5, " "), { value: "hello world", cursor: 6 });
  assert.deepEqual(spliceAtCursor("abc", 99, 99, "x"), { value: "abcx", cursor: 4 });
  assert.deepEqual(spliceAtCursor("abc", 0, 0, "x"), { value: "xabc", cursor: 1 });
  assert.deepEqual(spliceAtCursor("abc", 1, 3, "X"), { value: "aX", cursor: 2 });
});

test("Pcm16Streamer downsamples 48kHz to 16kHz in 100ms PCM16 chunks", () => {
  const s = new Pcm16Streamer(48000, 16000, 100);
  const oneSecond = new Float32Array(48000);
  for (let i = 0; i < oneSecond.length; i++) oneSecond[i] = Math.sin((2 * Math.PI * 220 * i) / 48000) * 0.5;
  const chunks = [];
  // feed in small slices like audioprocess events do
  for (let off = 0; off < oneSecond.length; off += 4096) {
    const c = s.push(oneSecond.slice(off, off + 4096));
    if (c) chunks.push(c);
  }
  assert.ok(chunks.length >= 1);
  assert.equal(chunks[0].byteLength, 1600 * 2); // 100 ms of PCM16 at 16 kHz
  const rest = s.flush();
  const total = chunks.reduce((a, c) => a + c.byteLength, 0) + (rest ? rest.byteLength : 0);
  // 1 s at 16 kHz = 16000 samples = 32000 bytes, minus at most one chunk of latency
  assert.ok(total >= 32000 - 3200 && total <= 32000, `total ${total}`);
  const pcm = new Int16Array(chunks[0]);
  assert.ok(Math.max(...pcm) <= 0x7fff && Math.min(...pcm) >= -0x8000);
});

test("Pcm16Streamer rejects invalid rates and passes silence through", () => {
  assert.throws(() => new Pcm16Streamer(0, 16000));
  const s = new Pcm16Streamer(16000, 16000, 100);
  assert.equal(s.push(new Float32Array(0)), null);
  const chunk = s.push(new Float32Array(3200)); // 200 ms of silence at same rate
  assert.ok(chunk instanceof ArrayBuffer);
  assert.equal(chunk.byteLength, 3200);
});

test("encodeWav builds a RIFF/WAVE header with PCM16 data", () => {
  const samples = new Float32Array([0, 0.5, -0.5, 1, -1]);
  const blob = encodeWav(samples, 16000);
  assert.equal(blob.type, "audio/wav");
  assert.equal(blob.size, 44 + samples.length * 2);
  return blob.arrayBuffer().then((buf) => {
    const v = new DataView(buf);
    const str = (o, n) => String.fromCharCode(...new Uint8Array(buf, o, n));
    assert.equal(str(0, 4), "RIFF");
    assert.equal(str(8, 4), "WAVE");
    assert.equal(v.getUint32(24, true), 16000); // sample rate
    assert.equal(v.getUint16(34, true), 16); // bits per sample
    assert.equal(v.getUint32(40, true), samples.length * 2);
    assert.equal(v.getInt16(44, true), 0);
    assert.equal(v.getInt16(46, true), Math.trunc(0.5 * 0x7fff));
    assert.equal(v.getInt16(48, true), Math.round(-0.5 * 0x8000));
  });
});

test("recorder/speaker factories expose the expected API", () => {
  const fakeInput = { value: "", selectionStart: 0, selectionEnd: 0, setSelectionRange() {}, dispatchEvent() {} };
  const rec = createSttRecorder(fakeInput, { bridge: null });
  assert.equal(rec.isRecording(), false);
  assert.equal(typeof rec.start, "function");
  assert.equal(typeof rec.stop, "function");
  assert.equal(typeof rec.toggle, "function");
  const spk = createSpeaker({ bridge: null });
  assert.equal(spk.isSpeaking(), false);
  assert.equal(typeof spk.speak, "function");
  assert.equal(typeof spk.stop, "function");
});

// Fakes for the recorder's audio stack + bridge, so start() runs end to end
// in node and the test can drive STT events through the captured handler.
async function withFakeRecorder(diarizeOption, fn) {
  const fakeInput = {
    value: "",
    selectionStart: 0,
    selectionEnd: 0,
    setSelectionRange(s, e) { this.selectionStart = s; this.selectionEnd = e; },
    dispatchEvent() {},
  };
  let eventHandler = null;
  const fakeBridge = {
    diarize: undefined,
    openSttStream({ onEvent, diarize }) {
      eventHandler = onEvent;
      this.diarize = diarize;
      return { open: true, send() {}, end() {}, waitDone: async () => true, close() {} };
    },
  };
  const fakeStream = { getTracks: () => [{ stop() {} }] };
  class FakeCtx {
    constructor() { this.sampleRate = 16000; this.destination = {}; }
    createMediaStreamSource() { return { connect() {}, disconnect() {} }; }
    createScriptProcessor() { return { connect() {}, disconnect() {}, onaudioprocess: null }; }
    createGain() { return { gain: { value: 0 }, connect() {}, disconnect() {} }; }
    close() { return Promise.resolve(); }
  }
  const oldNavigator = Object.getOwnPropertyDescriptor(globalThis, "navigator");
  const oldWindow = Object.getOwnPropertyDescriptor(globalThis, "window");
  Object.defineProperty(globalThis, "navigator", {
    value: { mediaDevices: { getUserMedia: async () => fakeStream } },
    configurable: true,
  });
  Object.defineProperty(globalThis, "window", { value: { AudioContext: FakeCtx }, configurable: true });
  try {
    const rec = createSttRecorder(fakeInput, { bridge: fakeBridge, diarize: diarizeOption });
    await rec.start();
    assert.equal(rec.isRecording(), true);
    await fn({ input: fakeInput, bridge: fakeBridge, emit: (ev) => eventHandler(ev), rec });
    await rec.stop();
  } finally {
    if (oldNavigator) Object.defineProperty(globalThis, "navigator", oldNavigator);
    else delete globalThis.navigator;
    if (oldWindow) Object.defineProperty(globalThis, "window", oldWindow);
    else delete globalThis.window;
  }
}

test("recorder renders 'Speaker N:' labels with a new line per speaker turn when diarize is on", async () => {
  await withFakeRecorder(() => true, async ({ input, bridge, emit }) => {
    assert.equal(bridge.diarize, true); // getter evaluated at recording start
    emit({ type: "final", text: "Hello there.", speaker: "Speaker 1", speaker_new: true });
    assert.equal(input.value, "Speaker 1: Hello there.");
    emit({ type: "partial", text: "How are", speaker: "Speaker 2" });
    assert.equal(input.value, "Speaker 1: Hello there.\nSpeaker 2: How are");
    emit({ type: "final", text: "How are you?", speaker: "Speaker 2", speaker_new: true });
    assert.equal(input.value, "Speaker 1: Hello there.\nSpeaker 2: How are you?");
    emit({ type: "partial", text: "Fine", speaker: "Speaker 2" });
    assert.equal(input.value, "Speaker 1: Hello there.\nSpeaker 2: How are you? Fine");
    emit({ type: "final", text: "Fine thanks.", speaker: "Speaker 2" });
    assert.equal(input.value, "Speaker 1: Hello there.\nSpeaker 2: How are you? Fine thanks.");
  });
});

test("recorder ignores speaker labels when diarize is off", async () => {
  await withFakeRecorder(undefined, async ({ input, bridge, emit }) => {
    assert.equal(bridge.diarize, false);
    emit({ type: "final", text: "Hello", speaker: "Speaker 1" });
    assert.equal(input.value, "Hello");
    emit({ type: "partial", text: "wor", speaker: "Speaker 1" });
    assert.equal(input.value, "Hello wor");
    emit({ type: "final", text: "world", speaker: "Speaker 1" });
    assert.equal(input.value, "Hello world");
  });
});
