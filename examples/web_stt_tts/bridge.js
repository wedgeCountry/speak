// bridge.js — the minimal JSON/WS bridge between the browser and this
// example's backend (main.py). The browser never talks to the Speak server
// directly; every call to it happens server-side in Python.

export const VOICE_UNAVAILABLE_MSG = "Speech service not available – please check the Speak server.";

export async function voiceStatus() {
  try {
    return await (await fetch("/api/status")).json();
  } catch {
    return { available: false, stt: false, tts: false };
  }
}

export async function transcribeAudio(blob, language) {
  const fd = new FormData();
  fd.append("file", blob, "recording.wav");
  const params = language ? "?language=" + encodeURIComponent(language) : "";
  const res = await fetch("/api/stt" + params, { method: "POST", body: fd });
  if (res.status === 503) throw new Error(VOICE_UNAVAILABLE_MSG);
  if (!res.ok) throw new Error((await res.json().catch(() => ({}))).detail || "Speech input failed.");
  const data = await res.json();
  return data.text || "";
}

// WebSocket client for this backend's streaming STT proxy (/api/voice/stt/stream).
// PCM16 chunks (16 kHz mono) are sent, JSON events (partial/final/done) received.
export function openSttStream({ language, onEvent, onError } = {}) {
  const scheme = location.protocol === "https:" ? "wss" : "ws";
  const params = language ? "?language=" + encodeURIComponent(language) : "";
  const ws = new WebSocket(`${scheme}://${location.host}/api/voice/stt/stream${params}`);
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

export async function getSettings() {
  return await (await fetch("/api/settings")).json();
}

export async function saveSettings(body) {
  const res = await fetch("/api/settings", {
    method: "PUT",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(body),
  });
  if (!res.ok) {
    const d = await res.json().catch(() => ({}));
    throw new Error(d.detail || String(res.status));
  }
  return await res.json();
}

// Probe a Speak server with the values from the settings form (chat: POST /api/voice/test).
export async function testVoiceServer({ host, port, api_key }) {
  const res = await fetch("/api/voice/test", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ host, port, api_key }),
  });
  if (!res.ok) {
    const d = await res.json().catch(() => ({}));
    throw new Error(d.detail || String(res.status));
  }
  return await res.json();
}
