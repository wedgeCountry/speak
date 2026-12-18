// menu.js — burger menu with a single entry opening the Speak settings overlay
// (same fields as the chat app's burger-menu "Voice" settings: speech mode,
// host / port, API key, connection test).
import { getSettings, saveSettings, testVoiceServer } from "./bridge.js";

export const SPEECH_MODES = ["system", "server", "none"];

export function speechStatusLabel(mode, speech) {
  if (mode === "none") return { text: "Off", cls: "" };
  const stt = mode === "system" ? !!speech?.systemStt : !!speech?.serverStt;
  const tts = mode === "system" ? !!speech?.systemTts : !!speech?.serverTts;
  if (stt && tts) return { text: "Available", cls: "ok" };
  if (stt || tts) return { text: stt ? "STT only" : "TTS only", cls: "err" };
  const other = mode === "system" ? "server" : "system";
  const otherAvail = other === "system" ? !!(speech?.systemStt && speech?.systemTts) : !!(speech?.serverStt && speech?.serverTts);
  if (otherAvail) return { text: "Not available – fallback: " + (other === "system" ? "system API" : "server"), cls: "err" };
  return { text: "Not available", cls: "err" };
}

export function initMenu({ getState, onSaved, showError }) {
  const $ = (id) => document.getElementById(id);
  const burgerMenu = $("burgerMenu"), settingsOverlay = $("settingsOverlay");

  $("burgerBtn").onclick = (e) => {
    e.stopPropagation();
    burgerMenu.classList.toggle("open");
  };
  document.addEventListener("click", (e) => {
    if (!e.target.closest("#burgerWrap")) burgerMenu.classList.remove("open");
  });

  function speechMode() {
    return SPEECH_MODES.includes(getState().settings.speech_mode) ? getState().settings.speech_mode : "server";
  }
  function selectedSpeechMode() {
    const r = document.querySelector('input[name="speechMode"]:checked');
    return r && SPEECH_MODES.includes(r.value) ? r.value : "server";
  }
  function syncSpeechModeRadios() {
    document.querySelectorAll('input[name="speechMode"]').forEach((r) => {
      r.checked = r.value === speechMode();
    });
  }
  function syncVoiceServerFields() {
    $("voiceServerFields").style.display = selectedSpeechMode() === "server" ? "" : "none";
  }
  function updateSpeechStatus() {
    const label = speechStatusLabel(speechMode(), getState().speech);
    const el = $("speechStatus");
    el.textContent = label.text;
    el.className = "connStatus" + (label.cls ? " " + label.cls : "");
  }

  async function openSettings() {
    burgerMenu.classList.remove("open");
    try {
      const s = await getSettings();
      onSaved(s, { silent: true });
    } catch {}
    syncSpeechModeRadios();
    const keyInput = $("voiceApiKey");
    keyInput.value = "";
    keyInput.dataset.set = getState().settings.api_key_set ? "1" : "";
    keyInput.dataset.touched = "";
    $("voiceHost").value = getState().settings.host || "";
    $("voicePort").value = getState().settings.port || "";
    syncVoiceServerFields();
    $("voiceTestStatus").textContent = "";
    updateSpeechStatus();
    settingsOverlay.classList.add("open");
  }
  function closeSettings() {
    settingsOverlay.classList.remove("open");
  }

  $("voiceSettingsBtn").onclick = openSettings;
  $("setCancel").onclick = closeSettings;
  settingsOverlay.addEventListener("click", (e) => {
    if (e.target === settingsOverlay) closeSettings();
  });
  document.querySelectorAll('input[name="speechMode"]').forEach((r) => {
    r.addEventListener("change", () => {
      updateSpeechStatus();
      syncVoiceServerFields();
    });
  });
  $("voiceApiKey").addEventListener("input", () => {
    $("voiceApiKey").dataset.touched = "1";
  });

  $("setSave").onclick = async () => {
    const body = {
      host: $("voiceHost").value.trim(),
      port: $("voicePort").value.trim(),
      speech_mode: selectedSpeechMode(),
    };
    // api key is write-only: send when entered; empty + touched clears a saved key
    const keyInput = $("voiceApiKey");
    if (keyInput.value) body.api_key = keyInput.value;
    else if (keyInput.dataset.set === "1" && keyInput.dataset.touched === "1") body.api_key = "";
    let saved;
    try {
      saved = await saveSettings(body);
    } catch (err) {
      await showError("Save failed: " + err.message);
      return;
    }
    onSaved(saved);
    closeSettings();
  };

  async function testVoice(component) {
    const status = $("voiceTestStatus");
    const host = $("voiceHost").value.trim() || getState().settings.host || "127.0.0.1";
    const port = $("voicePort").value.trim() || getState().settings.port || "8000";
    status.textContent = "testing…";
    status.className = "connStatus";
    try {
      const r = await testVoiceServer({ host, port, api_key: $("voiceApiKey").value });
      const ok = component === "stt" ? r.stt : r.tts;
      status.textContent = component.toUpperCase() + ": " + (ok ? "ready" : r.available ? "not ready" : "unreachable");
      status.className = "connStatus" + (ok ? " ok" : " err");
    } catch (err) {
      status.textContent = component.toUpperCase() + ": " + (err.message || "error");
      status.className = "connStatus err";
    }
  }
  $("voiceTestSttBtn").onclick = () => testVoice("stt");
  $("voiceTestTtsBtn").onclick = () => testVoice("tts");

  document.addEventListener("speak:speech-availability", updateSpeechStatus);
}
