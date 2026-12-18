// client.ts — main client logic of the example page: speech-mode handling,
// the microphone button (recorder.js equivalent) and the speaker button
// (ttsDetectionService.js equivalent), ported 1:1 from the chat app.
// Written in plain-JS syntax (valid TypeScript) so the page runs without
// a build step; client.ts is served as text/javascript by main.py.
import { voiceStatus, transcribeAudio, openSttStream, getSettings, VOICE_UNAVAILABLE_MSG } from "./bridge.js";
import { initMenu, SPEECH_MODES } from "./menu.js";

const $ = (id) => document.getElementById(id);
const input = $("text"), micBtn = $("micBtn"), speakBtn = $("speakBtn");

const RECORDING_SUPPRESSED_MSG = "Playback is running – voice input is suppressed during playback.";
const SYSTEM_UNAVAILABLE_MSG = "System speech service not available in the browser.";
const SPEECH_UNAVAILABLE_MSG = "Speech service not available.";

const state = {
  settings: { host: "", port: "", api_key_set: false, speech_mode: "server" },
  speech: { systemStt: false, systemTts: false, serverStt: false, serverTts: false },
};

// --- tiny error overlay (chat: confirm.js showError) -------------------------
function showError(msg) {
  return new Promise((resolve) => {
    $("errorText").textContent = msg;
    $("errorOverlay").classList.add("open");
    $("errorOk").onclick = () => {
      $("errorOverlay").classList.remove("open");
      resolve();
    };
  });
}

// --- voice.js helpers: transcript + cursor -------------------------------------
function joinTranscript(final, partial) {
  if (final && partial) return final + " " + partial;
  return final || partial || "";
}

function spliceAtCursor(value, start, end, text) {
  const v = String(value ?? "");
  const s = Math.max(0, Math.min(start ?? v.length, v.length));
  const e = Math.max(s, Math.min(end ?? s, v.length));
  return { value: v.slice(0, s) + text + v.slice(e), cursor: s + text.length };
}

function mergeTranscript(finalSoFar, results, resultIndex) {
  let final = finalSoFar || "";
  let interim = "";
  for (let i = resultIndex; i < results.length; i++) {
    const r = results[i];
    const t = r?.[0]?.transcript || "";
    if (r?.isFinal) final += t;
    else interim += t;
  }
  return { final, text: final + interim };
}

// downsample a Float32 audio stream to outputRate via linear interpolation,
// returns PCM16 chunks (ArrayBuffer) with chunkMs of content
class Pcm16Streamer {
  constructor(inputRate, outputRate = 16000, chunkMs = 100) {
    if (!(inputRate > 0) || !(outputRate > 0)) throw new Error("invalid sample rate");
    this._step = inputRate / outputRate;
    this._chunkSize = Math.max(1, Math.round((outputRate * chunkMs) / 1000));
    this._in = new Float32Array(0);
    this._next = 0;
    this._out = [];
  }
  push(samples) {
    if (!samples || !samples.length) return null;
    const merged = new Float32Array(this._in.length + samples.length);
    merged.set(this._in, 0);
    merged.set(samples, this._in.length);
    this._in = merged;
    while (this._next < this._in.length - 1) {
      const i = Math.floor(this._next);
      const t = this._next - i;
      const s = this._in[i] * (1 - t) + this._in[i + 1] * t;
      this._out.push(s < -1 ? -1 : s > 1 ? 1 : s);
      this._next += this._step;
    }
    const drop = Math.floor(this._next) - 1;
    if (drop > 0) {
      this._in = this._in.slice(drop);
      this._next -= drop;
    }
    if (this._out.length < this._chunkSize) return null;
    return this._take(this._chunkSize);
  }
  flush() {
    if (!this._out.length) return null;
    return this._take(this._out.length);
  }
  _take(n) {
    const pcm = new Int16Array(n);
    for (let k = 0; k < n; k++) {
      const s = this._out[k];
      pcm[k] = s < 0 ? s * 0x8000 : s * 0x7fff;
    }
    this._out.splice(0, n);
    return pcm.buffer;
  }
}

function encodeWav(samples, sampleRate) {
  const buf = new ArrayBuffer(44 + samples.length * 2);
  const v = new DataView(buf);
  const ws = (o, s) => { for (let i = 0; i < s.length; i++) v.setUint8(o + i, s.charCodeAt(i)); };
  ws(0, "RIFF"); v.setUint32(4, 36 + samples.length * 2, true); ws(8, "WAVE");
  ws(12, "fmt "); v.setUint32(16, 16, true); v.setUint16(20, 1, true); v.setUint16(22, 1, true);
  v.setUint32(24, sampleRate, true); v.setUint32(28, sampleRate * 2, true);
  v.setUint16(32, 2, true); v.setUint16(34, 16, true);
  ws(36, "data"); v.setUint32(40, samples.length * 2, true);
  for (let i = 0, o = 44; i < samples.length; i++, o += 2) {
    const s = Math.max(-1, Math.min(1, samples[i]));
    v.setInt16(o, s < 0 ? s * 0x8000 : s * 0x7fff, true);
  }
  return new Blob([v], { type: "audio/wav" });
}

// --- ttsDetectionService.js: mode + availability --------------------------------
function speechMode() {
  return SPEECH_MODES.includes(state.settings.speech_mode) ? state.settings.speech_mode : "server";
}
function systemSttAvailable() {
  return !!(window.SpeechRecognition || window.webkitSpeechRecognition);
}
function systemTtsAvailable() {
  return "speechSynthesis" in window;
}
async function refreshSpeechAvailability() {
  state.speech.systemStt = systemSttAvailable();
  state.speech.systemTts = systemTtsAvailable();
  const s = await voiceStatus();
  state.speech.serverStt = !!s.stt;
  state.speech.serverTts = !!s.tts;
  document.dispatchEvent(new CustomEvent("speak:speech-availability"));
  return state.speech;
}
function speechControlsVisible(mode, kind, speech) {
  if (mode === "none") return false;
  if (mode === "system") return kind === "stt" ? !!speech?.systemStt : !!speech?.systemTts;
  if (mode === "server") return kind === "stt" ? !!speech?.serverStt : !!speech?.serverTts;
  return false;
}
function modeAvailableFor(mode, kind) {
  return speechControlsVisible(mode, kind, state.speech);
}
function effectiveModeFor(kind) {
  const mode = speechMode();
  if (mode === "none") return "none";
  if (modeAvailableFor(mode, kind)) return mode;
  const other = mode === "system" ? "server" : "system";
  if (modeAvailableFor(other, kind)) return other;
  return "none";
}
function controlsVisible(kind) {
  return speechControlsVisible(speechMode(), kind, state.speech);
}
async function selectedModeAvailable(kind) {
  const mode = speechMode();
  if (mode === "system") return kind === "stt" ? systemSttAvailable() : systemTtsAvailable();
  if (mode === "server") {
    const s = await voiceStatus();
    return kind === "stt" ? !!s.stt : !!s.tts;
  }
  return false;
}
function applyComposerButtons() {
  micBtn.classList.toggle("u-hidden", !controlsVisible("stt"));
  speakBtn.classList.toggle("u-hidden", !controlsVisible("tts"));
}

// --- recorder.js: mic button ---------------------------------------------------
let active = null; // { rec?, stop({discard}) } – exactly one at a time
let starting = false;
let recordingStopper = null;
function registerRecordingStopper(fn) { recordingStopper = fn; }
function stopRecordingHook(opts) { if (recordingStopper) recordingStopper(opts); }

function insertAtCursor(text) {
  if (!text) return;
  const r = spliceAtCursor(input.value, input.selectionStart, input.selectionEnd, text);
  input.value = r.value;
  input.setSelectionRange(r.cursor, r.cursor);
  input.dispatchEvent(new Event("input"));
}

function startSystemRecognition() {
  const SR = window.SpeechRecognition || window.webkitSpeechRecognition;
  const rec = new SR();
  rec.lang = "en-US";
  rec.interimResults = true;
  rec.continuous = true;
  const base = input.value;
  const cursor = input.selectionStart ?? base.length;
  let final = "";
  let discarded = false;
  rec.onresult = (e) => {
    const m = mergeTranscript(final, e.results, e.resultIndex);
    final = m.final;
    const r2 = spliceAtCursor(base, cursor, cursor, m.text);
    input.value = r2.value;
    input.dispatchEvent(new Event("input"));
  };
  const release = () => {
    if (active?.rec === rec) {
      active = null;
      micBtn.classList.remove("on");
    }
  };
  rec.onend = () => {
    release();
    if (final && !discarded) {
      const r2 = spliceAtCursor(base, cursor, cursor, final);
      input.value = r2.value;
      input.setSelectionRange(r2.cursor, r2.cursor);
      input.dispatchEvent(new Event("input"));
    }
    input.focus();
  };
  rec.onerror = release;
  rec.start();
  return {
    rec,
    stop: ({ discard = false } = {}) => {
      discarded = discard;
      try { rec.stop(); } catch {}
    },
  };
}

async function startWavRecorder() {
  const stream = await navigator.mediaDevices.getUserMedia({ audio: true });
  const Ctx = window.AudioContext || window.webkitAudioContext;
  const ctx = new Ctx();
  const sampleRate = ctx.sampleRate;
  const src = ctx.createMediaStreamSource(stream);
  const proc = ctx.createScriptProcessor(4096, 1, 1);
  const gain = ctx.createGain();
  gain.gain.value = 0;
  const chunks = [];
  let stopped = false;
  const base = input.value;
  const cursor = input.selectionStart ?? base.length;
  let finalText = "";
  let partialText = "";
  let rendered = false;
  let stt = null;
  let streamer = null;
  let streamBroken = false;
  const pending = [];
  const render = (text) => {
    const r = spliceAtCursor(base, cursor, cursor, text);
    input.value = r.value;
    input.setSelectionRange(r.cursor, r.cursor);
    input.dispatchEvent(new Event("input"));
  };
  try {
    streamer = new Pcm16Streamer(sampleRate, 16000, 100);
    stt = openSttStream({
      onEvent: (ev) => {
        if (ev.type === "partial") partialText = ev.text || "";
        else if (ev.type === "final") {
          finalText = joinTranscript(finalText, ev.text);
          partialText = "";
        } else return;
        const text = joinTranscript(finalText, partialText);
        if (!text) return;
        rendered = true;
        render(text);
      },
      onError: () => { streamBroken = true; },
    });
  } catch {
    streamBroken = true;
  }
  proc.onaudioprocess = (e) => {
    if (stopped) return;
    const data = new Float32Array(e.inputBuffer.getChannelData(0));
    chunks.push(data);
    if (!streamer) return;
    const pcm = streamer.push(data);
    if (!pcm) return;
    if (stt?.open) {
      for (const p of pending.splice(0)) stt.send(p);
      stt.send(pcm);
    } else if (stt && !streamBroken) {
      pending.push(pcm);
    }
  };
  src.connect(proc);
  proc.connect(gain);
  gain.connect(ctx.destination);
  return {
    stop: async ({ discard = false } = {}) => {
      stopped = true;
      if (discard) chunks.length = 0;
      try { src.disconnect(); proc.disconnect(); gain.disconnect(); } catch {}
      stream.getTracks().forEach((t) => t.stop());
      await ctx.close().catch(() => {});
      if (discard) { stt?.close(); return; }
      const n = chunks.reduce((a, c) => a + c.length, 0);
      if (!n) { stt?.close(); return; }
      if (stt && !streamBroken) {
        try {
          const rest = streamer.flush();
          if (rest) stt.send(rest);
          stt.end();
          await stt.waitDone(10000);
        } catch {}
        stt.close();
        if (finalText) render(finalText);
        input.focus();
        return;
      }
      // fallback without streaming: post the complete recording as WAV
      stt?.close();
      const samples = new Float32Array(n);
      let off = 0;
      for (const c of chunks) { samples.set(c, off); off += c.length; }
      try {
        const text = await transcribeAudio(encodeWav(samples, sampleRate));
        if (text) {
          if (rendered) render(text);
          else insertAtCursor(text);
        }
        input.focus();
      } catch (err) {
        await showError(err.message || "Speech input failed.");
      }
    },
  };
}

function stopRecording({ discard = false } = {}) {
  const a = active;
  if (!a) return;
  active = null;
  micBtn.classList.remove("on");
  a.stop({ discard });
}
registerRecordingStopper(stopRecording);

async function onMicClick() {
  const mode = effectiveModeFor("stt");
  if (mode === "none" || !controlsVisible("stt")) {
    await showError(SPEECH_UNAVAILABLE_MSG);
    return;
  }
  if (active) {
    stopRecording();
    return;
  }
  if (isSpeaking()) {
    await showError(RECORDING_SUPPRESSED_MSG);
    return;
  }
  if (starting) return;
  starting = true;
  try {
    if (mode === "system") {
      if (!(await selectedModeAvailable("stt"))) {
        await showError(SYSTEM_UNAVAILABLE_MSG);
        return;
      }
      active = startSystemRecognition();
      micBtn.classList.add("on");
      return;
    }
    if (!(await selectedModeAvailable("stt"))) {
      await showError(VOICE_UNAVAILABLE_MSG);
      return;
    }
    if (!navigator.mediaDevices?.getUserMedia) {
      await showError("Microphone not available in the browser.");
      return;
    }
    try {
      active = await startWavRecorder();
    } catch {
      active = null;
      await showError("Microphone not available.");
      return;
    }
    micBtn.classList.add("on");
  } finally {
    starting = false;
  }
}
micBtn.onclick = () => onMicClick();

// --- ttsDetectionService.js: speaker button ------------------------------------
let activeAudio = null;
let systemSpeaking = false;
function isSpeaking() {
  return !!activeAudio || systemSpeaking;
}
function stopSpeech() {
  if (activeAudio) {
    activeAudio.__stopped = true;
    activeAudio.pause();
    activeAudio = null;
  }
  if (systemSpeaking) {
    systemSpeaking = false;
    try { speechSynthesis.cancel(); } catch {}
  }
  speakBtn.classList.remove("on");
}

async function speak(text, btn, { onError } = {}) {
  const mode = effectiveModeFor("tts");
  if (mode === "none" || !controlsVisible("tts")) {
    await onError?.(SPEECH_UNAVAILABLE_MSG);
    return;
  }
  if (!(await selectedModeAvailable("tts"))) {
    await onError?.(mode === "system" ? SYSTEM_UNAVAILABLE_MSG : VOICE_UNAVAILABLE_MSG);
    return;
  }
  stopRecordingHook({ discard: true }); // playback wins over STT
  if (mode === "system") {
    const u = new SpeechSynthesisUtterance(text || "");
    u.lang = "en-US";
    systemSpeaking = true;
    const done = () => {
      systemSpeaking = false;
      btn?.classList.remove("on");
    };
    u.onend = done;
    u.onerror = done;
    btn?.classList.add("on");
    speechSynthesis.speak(u);
    return;
  }
  const audio = new Audio();
  activeAudio = audio;
  btn?.classList.add("on");
  try {
    const res = await fetch("/api/tts", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ text }),
    });
    if (res.status === 503) throw new Error(VOICE_UNAVAILABLE_MSG);
    if (!res.ok) throw new Error((await res.json().catch(() => ({}))).detail || "Read-aloud failed.");
    if (activeAudio !== audio) return; // stopped via stopSpeech() meanwhile
    audio.src = URL.createObjectURL(await res.blob());
    audio.onended = () => {
      btn?.classList.remove("on");
      if (activeAudio === audio) activeAudio = null;
    };
    audio.onerror = audio.onended;
    await audio.play();
  } catch (err) {
    if (audio.__stopped) return;
    if (activeAudio === audio) activeAudio = null;
    btn?.classList.remove("on");
    await onError?.(err.message || "Read-aloud failed.");
  }
}

speakBtn.onclick = async () => {
  if (isSpeaking()) {
    stopSpeech();
    return;
  }
  await speak(input.value || "", speakBtn, { onError: (msg) => showError(msg) });
};

// --- bootstrap ------------------------------------------------------------------
async function refreshStatusLine() {
  const s = await voiceStatus();
  const el = $("status");
  if (!s.available) {
    el.innerHTML = '<span class="err">Speak server not reachable</span>';
  } else {
    el.innerHTML =
      'Speak server <span class="ok">online</span> — STT: ' + (s.stt ? "✓" : "✗") +
      ", TTS: " + (s.tts ? "✓" : "✗");
  }
}
document.addEventListener("speak:speech-availability", () => {
  applyComposerButtons();
  refreshStatusLine();
});

initMenu({
  getState: () => state,
  onSaved: (saved) => {
    state.settings = { ...state.settings, ...saved };
    refreshSpeechAvailability();
  },
  showError,
});

(async () => {
  try {
    state.settings = { ...state.settings, ...(await getSettings()) };
  } catch {}
  await refreshSpeechAvailability();
})();
