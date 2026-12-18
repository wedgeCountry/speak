// menu.js — example-local burger menu + Speak settings overlay (host/port and
// connection test). The API key is server-side only (SPEAK_API_KEY env), so
// there is no key field here; the overlay just shows whether one is configured.
export function initMenu({ bridge, showError, onChanged }) {
  const $ = (id) => document.getElementById(id);
  const burgerMenu = $("burgerMenu"), settingsOverlay = $("settingsOverlay");

  $("burgerBtn").onclick = (e) => {
    e.stopPropagation();
    burgerMenu.classList.toggle("open");
  };
  document.addEventListener("click", (e) => {
    if (!e.target.closest("#burgerWrap")) burgerMenu.classList.remove("open");
  });

  async function openSettings() {
    burgerMenu.classList.remove("open");
    try {
      const s = await (await fetch("/api/settings")).json();
      $("voiceHost").value = s.host;
      $("voicePort").value = s.port;
      $("apiKeyState").textContent = s.api_key_set
        ? "API key: configured server-side (SPEAK_API_KEY)"
        : "API key: none configured (SPEAK_API_KEY unset)";
    } catch {}
    $("voiceTestStatus").textContent = "";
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

  $("setSave").onclick = async () => {
    const res = await fetch("/api/settings", {
      method: "PUT",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ host: $("voiceHost").value.trim(), port: $("voicePort").value.trim() }),
    });
    if (!res.ok) {
      const d = await res.json().catch(() => ({}));
      await showError("Save failed: " + (d.detail || res.status));
      return;
    }
    closeSettings();
    await onChanged?.();
  };

  async function testVoice(component) {
    const status = $("voiceTestStatus");
    status.textContent = "testing…";
    status.className = "connStatus";
    try {
      const r = await bridge.testVoiceServer({
        host: $("voiceHost").value.trim(),
        port: $("voicePort").value.trim(),
      });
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
}
