/**
 * Main single-page PWA controller coordinating mic capture, canvas visualizer,
 * WebSocket streaming predictions, and PWA installation.
 */

import { AudioCapture } from "./audio.js";
import { AudioVisualizer } from "./visualizer.js";
import { LanguageWSClient } from "./ws_client.js";

const LANG_CODES = {
  English: "EN",
  German: "DE",
  Spanish: "ES",
  Unknown: "?",
  Listening: "…",
};

const els = {
  micBtn: document.getElementById("micBtn"),
  statusPill: document.getElementById("statusPill"),
  statusText: document.getElementById("statusText"),
  langBadge: document.getElementById("langBadge"),
  confidenceBadge: document.getElementById("confidenceBadge"),
  languageOutput: document.getElementById("languageOutput"),
  hintText: document.getElementById("hintText"),
  probBars: document.getElementById("probBars"),
  thresholdSlider: document.getElementById("thresholdSlider"),
  thresholdValue: document.getElementById("thresholdValue"),
  bufferInfo: document.getElementById("bufferInfo"),
  installBtn: document.getElementById("installBtn"),
  canvas: document.getElementById("visualizerCanvas"),
};

const visualizer = new AudioVisualizer(els.canvas);
let isListening = false;
let hasResult = false;
let deferredInstallPrompt = null;

function currentThreshold() {
  return Number(els.thresholdSlider.value) / 100;
}

function setStatus(state, label) {
  els.statusPill.dataset.state = state;
  els.statusText.textContent = label;
}

function updateProbabilities(probabilities, highlightLang) {
  const rows = els.probBars.querySelectorAll(".prob-row");
  for (const row of rows) {
    const cls = row.dataset.class;
    const prob = Number((probabilities && probabilities[cls]) || 0);
    const pct = Math.max(0, Math.min(100, prob * 100));
    row.querySelector(".prob-fill").style.width = `${pct.toFixed(1)}%`;
    row.querySelector(".prob-val").textContent = `${pct.toFixed(1)}%`;
    row.classList.toggle("is-top", cls === highlightLang);
  }
}

function handlePrediction(data) {
  const { status, language, confidence = 0, probabilities = {}, buffered_sec } = data;
  if (typeof buffered_sec === "number") {
    els.bufferInfo.textContent = `${buffered_sec.toFixed(1)}s speech`;
  }

  if (status === "ready" || status === "waiting" || status === "buffering") {
    if (!hasResult) {
      document.body.dataset.lang = "idle";
      els.langBadge.textContent = LANG_CODES.Listening;
      els.confidenceBadge.textContent = "—";
      els.languageOutput.textContent = status === "buffering" ? "Analyzing…" : "Listening…";
      els.hintText.textContent =
        status === "buffering"
          ? "Speech detected — keep talking for a moment"
          : "Waiting for speech — speak English, German, or Spanish";
      updateProbabilities(probabilities, null);
    }
    return;
  }

  if (status === "holding" || status === "buffering_next") {
    // Keep the last predicted language & probability bars on screen cleanly
    els.hintText.textContent =
      status === "buffering_next"
        ? "New speech detected — updating prediction…"
        : "Paused · holding last result — speak again to update";
    return;
  }

  if (status === "unknown") {
    hasResult = true;
    document.body.dataset.lang = "Unknown";
    els.langBadge.textContent = LANG_CODES.Unknown;
    els.confidenceBadge.textContent = `${(confidence * 100).toFixed(1)}%`;
    els.languageOutput.textContent = "Unknown";
    els.hintText.textContent = `Confidence below ${Math.round(currentThreshold() * 100)}% gate — keep speaking`;
    updateProbabilities(probabilities, null);
    return;
  }

  if (status === "predicted") {
    hasResult = true;
    document.body.dataset.lang = language;
    els.langBadge.textContent = LANG_CODES[language] || language.slice(0, 2).toUpperCase();
    els.confidenceBadge.textContent = `${(confidence * 100).toFixed(1)}%`;
    els.languageOutput.textContent = language;
    els.hintText.textContent = "Live prediction updating as you speak";
    updateProbabilities(probabilities, language);
  }
}

const wsClient = new LanguageWSClient({
  onMessage: handlePrediction,
  onStateChange: (state) => {
    if (state === "live") setStatus("live", "Live");
    else if (state === "connecting") setStatus("idle", "Connecting…");
    else if (state === "error") setStatus("error", "Disconnected");
    else if (!isListening) setStatus("idle", "Ready");
  },
});

const audioCapture = new AudioCapture({
  targetRate: 16000,
  chunkMs: 250,
  onPcmChunk: (chunk) => wsClient.sendPcm(chunk),
});

async function startListening() {
  try {
    hasResult = false;
    setStatus("idle", "Starting mic…");
    await wsClient.connect();
    wsClient.sendConfig(currentThreshold());

    const analyser = await audioCapture.start();
    visualizer.setAnalyser(analyser);

    isListening = true;
    els.micBtn.classList.add("is-live");
    els.micBtn.setAttribute("aria-pressed", "true");
    els.micBtn.setAttribute("aria-label", "Stop listening");
    setStatus("live", "Live");
  } catch (err) {
    await stopListening();
    setStatus("error", "Mic blocked");
    els.languageOutput.textContent = "Permission needed";
    els.hintText.textContent = err.message || "Please grant microphone access and try again.";
  }
}

async function stopListening() {
  isListening = false;
  visualizer.setAnalyser(null);
  await audioCapture.stop();
  wsClient.disconnect();

  els.micBtn.classList.remove("is-live");
  els.micBtn.setAttribute("aria-pressed", "false");
  els.micBtn.setAttribute("aria-label", "Start listening");
  if (hasResult) {
    els.hintText.textContent = "Stopped · tap mic to speak again";
  } else {
    document.body.dataset.lang = "idle";
    els.langBadge.textContent = "—";
    els.confidenceBadge.textContent = "0.0%";
    els.languageOutput.textContent = "Tap mic to speak";
    els.hintText.textContent = "Detects English, German, and Spanish live · shows Unknown if uncertain";
    els.bufferInfo.textContent = "0.0s buffered";
    updateProbabilities({}, null);
  }
  setStatus("idle", "Ready");
}

els.micBtn.addEventListener("click", () => {
  if (isListening) stopListening();
  else startListening();
});

els.thresholdSlider.addEventListener("input", () => {
  const pct = Number(els.thresholdSlider.value);
  els.thresholdValue.textContent = `${pct}%`;
  wsClient.sendConfig(pct / 100);
});

// PWA Service Worker & Install Prompt
if ("serviceWorker" in navigator) {
  window.addEventListener("load", () => {
    navigator.serviceWorker.register("/sw.js").catch(() => {});
  });
}

window.addEventListener("beforeinstallprompt", (event) => {
  event.preventDefault();
  deferredInstallPrompt = event;
  els.installBtn.classList.remove("hidden");
});

els.installBtn.addEventListener("click", async () => {
  if (!deferredInstallPrompt) return;
  deferredInstallPrompt.prompt();
  await deferredInstallPrompt.userChoice;
  deferredInstallPrompt = null;
  els.installBtn.classList.add("hidden");
});
