// speak_bridge.js — credential-free protocol bridge between a browser page and
// the consuming app's web bridge (app.webbridge.create_bridge_router, mounted
// under a path prefix, default "/api"). The browser never sees the Speak API
// key; all authorization happens server-side in Python.
//
// Shipped in the voice-companion wheel (app/webclient/), reusable by any web
// app. Pure protocol: no DOM, no app state, no settings.

export const VOICE_UNAVAILABLE_MSG = "Speech service not available – please check the Speak server.";

export function createSpeakBridge({ prefix = "/api" } = {}) {
  const base = prefix.replace(/\/$/, "");

  // GET {prefix}/status -> {"available", "stt", "tts"}
  async function voiceStatus() {
    try {
      return await (await fetch(`${base}/status`)).json();
    } catch {
      return { available: false, stt: false, tts: false };
    }
  }

  // POST {prefix}/stt: multipart WAV, field "file" -> {"text", "language"}
  async function transcribeAudio(blob, language) {
    const fd = new FormData();
    fd.append("file", blob, "recording.wav");
    const params = language ? "?language=" + encodeURIComponent(language) : "";
    const res = await fetch(`${base}/stt${params}`, { method: "POST", body: fd });
    if (res.status === 503) throw new Error(VOICE_UNAVAILABLE_MSG);
    if (!res.ok) throw new Error((await res.json().catch(() => ({}))).detail || "Speech input failed.");
    const data = await res.json();
    return data.text || "";
  }

  // WS {prefix}/stt/stream: PCM16 chunks (16 kHz mono) out,
  // JSON events partial/final/done in. The server owns the upstream session
  // (including the WAV fallback), so events always arrive on this socket.
  // diarize=true asks Speak for speaker labels on the events.
  function openSttStream({ language, diarize, onEvent, onError } = {}) {
    const scheme = location.protocol === "https:" ? "wss" : "ws";
    const params = new URLSearchParams();
    if (language) params.set("language", language);
    if (diarize) params.set("diarize", "true");
    const qs = params.toString();
    const ws = new WebSocket(`${scheme}://${location.host}${base}/stt/stream${qs ? "?" + qs : ""}`);
    let settle;
    const done = new Promise((res) => (settle = res));
    ws.onmessage = (e) => {
      if (typeof e.data !== "string") return;
      let ev;
      try { ev = JSON.parse(e.data); } catch { return; }
      if (ev.type === "done") settle(true);
      else if (ev.type === "error") { onError?.(ev.message || "Speech input failed."); settle(false); }
      else onEvent?.(ev);
    };
    ws.onerror = () => { onError?.(); settle(false); };
    ws.onclose = () => settle(false);
    return {
      get open() { return ws.readyState === WebSocket.OPEN; },
      send: (data) => { if (ws.readyState === WebSocket.OPEN) ws.send(data); },
      end: () => { if (ws.readyState === WebSocket.OPEN) ws.send(JSON.stringify({ type: "end" })); },
      waitDone: (ms = 10000) => Promise.race([done, new Promise((r) => setTimeout(() => r(false), ms))]),
      close: () => { try { ws.close(); } catch {} },
    };
  }

  // POST {prefix}/tts {"text"} -> WAV audio blob
  async function synthesizeSpeech(text) {
    const res = await fetch(`${base}/tts`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ text }),
    });
    if (res.status === 503) throw new Error(VOICE_UNAVAILABLE_MSG);
    if (!res.ok) throw new Error((await res.json().catch(() => ({}))).detail || "Read-aloud failed.");
    return await res.blob();
  }

  // WS {prefix}/tts/stream: JSON {"type":"text"} frames out, start event +
  // binary PCM16 chunks + done in. The bridge injects the selected voice server-side.
  function openTtsStream({ language, onEvent, onPcm, onError } = {}) {
    const scheme = location.protocol === "https:" ? "wss" : "ws";
    const params = language ? "?language=" + encodeURIComponent(language) : "";
    const ws = new WebSocket(`${scheme}://${location.host}${base}/tts/stream${params}`);
    ws.binaryType = "arraybuffer";
    let settle;
    const done = new Promise((res) => (settle = res));
    ws.onmessage = (e) => {
      if (typeof e.data !== "string") {
        onPcm?.(e.data);
        return;
      }
      let ev;
      try { ev = JSON.parse(e.data); } catch { return; }
      if (ev.type === "done") settle(true);
      else if (ev.type === "error") { onError?.(ev.message || "Read-aloud failed."); settle(false); }
      else onEvent?.(ev);
    };
    ws.onerror = () => { onError?.(); settle(false); };
    ws.onclose = () => settle(false);
    return {
      get open() { return ws.readyState === WebSocket.OPEN; },
      sendText: (text, voice) => {
        if (ws.readyState !== WebSocket.OPEN) return;
        const frame = { type: "text", text };
        if (voice) frame.voice = voice;
        ws.send(JSON.stringify(frame));
      },
      end: () => { if (ws.readyState === WebSocket.OPEN) ws.send(JSON.stringify({ type: "end" })); },
      waitDone: (ms = 30000) => Promise.race([done, new Promise((r) => setTimeout(() => r(false), ms))]),
      close: () => { try { ws.close(); } catch {} },
    };
  }

  // POST {prefix}/test {"host", "port"} -> {"available", "stt", "tts"}
  // Probes the given host/port with the server-side configured API key.
  async function testVoiceServer({ host, port }) {
    const res = await fetch(`${base}/test`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ host, port }),
    });
    if (!res.ok) {
      const d = await res.json().catch(() => ({}));
      throw new Error(d.detail || String(res.status));
    }
    return await res.json();
  }

  return { voiceStatus, transcribeAudio, openSttStream, openTtsStream, synthesizeSpeech, testVoiceServer };
}
