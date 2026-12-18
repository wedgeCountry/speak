// client.ts — DOM shell of the example page. All reusable logic lives in the
// wheel-shipped modules: /webclient/speak_bridge.js (protocol) and
// /webclient/speak_client.js (recorder/speaker factories). This file only
// wires DOM elements and callbacks.
import { createSpeakBridge, VOICE_UNAVAILABLE_MSG } from "/webclient/speak_bridge.js";
import { createSttRecorder, createSpeaker } from "/webclient/speak_client.js";
import { initMenu } from "/menu.js";

const $ = (id) => document.getElementById(id);
const input = $("text"), micBtn = $("micBtn"), speakBtn = $("speakBtn");
const bridge = createSpeakBridge({ prefix: "/api" });

const RECORDING_SUPPRESSED_MSG = "Playback is running – voice input is suppressed during playback.";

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

let serverStt = false;
let serverTts = false;

const recorder = createSttRecorder(input, { bridge, onError: showError });
const speaker = createSpeaker({
  bridge,
  onError: showError,
  onRecordingStop: (opts) => recorder.stop(opts), // playback wins over STT
});

async function refresh() {
  const s = await bridge.voiceStatus();
  serverStt = !!s.stt;
  serverTts = !!s.tts;
  micBtn.classList.toggle("u-hidden", !serverStt);
  speakBtn.classList.toggle("u-hidden", !serverTts);
  const el = $("status");
  if (!s.available) {
    el.innerHTML = '<span class="err">Speak server not reachable</span>';
  } else {
    el.innerHTML =
      'Speak server <span class="ok">online</span> — STT: ' + (s.stt ? "✓" : "✗") +
      ", TTS: " + (s.tts ? "✓" : "✗");
  }
}

micBtn.onclick = async () => {
  if (recorder.isRecording()) {
    micBtn.classList.remove("on");
    await recorder.stop();
    return;
  }
  if (speaker.isSpeaking()) {
    await showError(RECORDING_SUPPRESSED_MSG);
    return;
  }
  if (!serverStt) {
    await showError(VOICE_UNAVAILABLE_MSG);
    return;
  }
  micBtn.classList.add("on");
  await recorder.start();
  if (!recorder.isRecording()) micBtn.classList.remove("on");
};

speakBtn.onclick = async () => {
  if (speaker.isSpeaking()) {
    speaker.stop();
    speakBtn.classList.remove("on");
    return;
  }
  if (!serverTts) {
    await showError(VOICE_UNAVAILABLE_MSG);
    return;
  }
  await speaker.speak(input.value || "", speakBtn);
};

initMenu({ bridge, showError, onChanged: refresh });
refresh();
