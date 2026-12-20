// speak_client.js — DOM-free core of the speak web client, shipped in the
// voice-companion wheel (app/webclient/). It contains the audio codecs, the
// transcript helpers and the recorder/speaker state machines as factories.
// The consuming app provides the DOM shell: a textarea-like input object
// ({ value, selectionStart, selectionEnd, setSelectionRange, dispatchEvent })
// and callbacks for rendering/errors/playback.

import { createSpeakBridge } from "./speak_bridge.js";

export function joinTranscript(final, partial) {
  if (final && partial) return final + " " + partial;
  return final || partial || "";
}

export function mergeTranscript(finalSoFar, results, resultIndex) {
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

export function spliceAtCursor(value, start, end, text) {
  const v = String(value ?? "");
  const s = Math.max(0, Math.min(start ?? v.length, v.length));
  const e = Math.max(s, Math.min(end ?? s, v.length));
  return { value: v.slice(0, s) + text + v.slice(e), cursor: s + text.length };
}

// downsample a Float32 audio stream to outputRate via linear interpolation,
// returns PCM16 chunks (ArrayBuffer) with chunkMs of content
export class Pcm16Streamer {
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

export function encodeWav(samples, sampleRate) {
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

// Recorder: mic -> PCM16 -> streaming STT via the bridge. Live partial/final
// transcripts are rendered at the input's cursor via spliceAtCursor.
// The server owns the upstream session (incl. the WAV fallback), so this
// client only renders the events that arrive.
// The optional `diarize` flag (boolean or getter, read when a recording
// starts) requests speaker labels; events that carry `speaker` then render as
// "Speaker N: text" with a new line per speaker turn.
export function createSttRecorder(input, { bridge = createSpeakBridge(), onError, diarize = false } = {}) {
  let active = null; // { stop({discard}) }
  let starting = false;

  function renderAtCursor(base, cursor, text) {
    const r = spliceAtCursor(base, cursor, cursor, text);
    input.value = r.value;
    input.setSelectionRange(r.cursor, r.cursor);
    input.dispatchEvent(new Event("input"));
  }

  async function start() {
    if (active || starting) return;
    if (!navigator.mediaDevices?.getUserMedia) {
      await onError?.("Microphone not available in the browser.");
      return;
    }
    starting = true;
    try {
      const stream = await navigator.mediaDevices.getUserMedia({ audio: true });
      const Ctx = window.AudioContext || window.webkitAudioContext;
      const ctx = new Ctx();
      const sampleRate = ctx.sampleRate;
      const src = ctx.createMediaStreamSource(stream);
      const proc = ctx.createScriptProcessor(4096, 1, 1);
      const gain = ctx.createGain();
      gain.gain.value = 0;
      let stopped = false;
      const base = input.value;
      const cursor = input.selectionStart ?? base.length;
      const diarizeOn = typeof diarize === "function" ? !!diarize() : !!diarize;
      let finalText = "";
      let partialText = "";
      let lastSpeaker = null;
      let partialSpeaker = null;
      const streamer = new Pcm16Streamer(sampleRate, 16000, 100);
      const render = () => {
        let text = finalText;
        if (partialText) {
          if (diarizeOn && partialSpeaker && partialSpeaker !== lastSpeaker) {
            const labelled = partialSpeaker + ": " + partialText;
            text = text ? text + "\n" + labelled : labelled;
          } else {
            text = joinTranscript(text, partialText);
          }
        }
        if (text) renderAtCursor(base, cursor, text);
      };
      const stt = bridge.openSttStream({
        diarize: diarizeOn,
        onEvent: (ev) => {
          if (ev.type === "partial") {
            partialText = ev.text || "";
            partialSpeaker = ev.speaker || null;
          } else if (ev.type === "final") {
            const speaker = ev.speaker || null;
            if (diarizeOn && speaker && speaker !== lastSpeaker) {
              finalText += (finalText ? "\n" : "") + speaker + ": " + (ev.text || "");
              lastSpeaker = speaker;
            } else {
              finalText = joinTranscript(finalText, ev.text);
            }
            partialText = "";
            partialSpeaker = null;
          } else return;
          render();
        },
        onError: () => {},
      });
      const pending = [];
      proc.onaudioprocess = (e) => {
        if (stopped) return;
        const data = new Float32Array(e.inputBuffer.getChannelData(0));
        const pcm = streamer.push(data);
        if (!pcm) return;
        if (stt.open) {
          for (const p of pending.splice(0)) stt.send(p);
          stt.send(pcm);
        } else {
          pending.push(pcm);
        }
      };
      src.connect(proc);
      proc.connect(gain);
      gain.connect(ctx.destination);
      active = {
        stop: async ({ discard = false } = {}) => {
          stopped = true;
          try { src.disconnect(); proc.disconnect(); gain.disconnect(); } catch {}
          stream.getTracks().forEach((t) => t.stop());
          await ctx.close().catch(() => {});
          if (discard) { stt.close(); return; }
          try {
            const rest = streamer.flush();
            if (rest) stt.send(rest);
            stt.end();
            await stt.waitDone(10000);
          } catch {}
          stt.close();
          if (finalText) renderAtCursor(base, cursor, finalText);
          input.focus?.();
        },
      };
    } catch {
      await onError?.("Microphone not available.");
    } finally {
      starting = false;
    }
  }

  async function stop({ discard = false } = {}) {
    const a = active;
    if (!a) return;
    active = null;
    await a.stop({ discard });
  }

  return {
    isRecording: () => !!active,
    start,
    stop,
    toggle: async () => {
      if (active) await stop();
      else await start();
    },
  };
}

// Speaker: text -> bridge TTS -> play the returned WAV. A second speak() or
// stop() ends playback. start() first stops a running recorder via onRecordingStop.
export function createSpeaker({ bridge = createSpeakBridge(), onError, onRecordingStop } = {}) {
  let activeAudio = null;

  function isSpeaking() {
    return !!activeAudio;
  }

  function stop() {
    if (activeAudio) {
      activeAudio.__stopped = true;
      activeAudio.pause();
      activeAudio = null;
    }
  }

  async function speak(text, btn) {
    onRecordingStop?.({ discard: true }); // playback wins over STT
    const audio = new Audio();
    activeAudio = audio;
    btn?.classList.add("on");
    try {
      const blob = await bridge.synthesizeSpeech(text || "");
      if (activeAudio !== audio) return; // stopped meanwhile
      audio.src = URL.createObjectURL(blob);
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

  return { speak, stop, isSpeaking };
}
