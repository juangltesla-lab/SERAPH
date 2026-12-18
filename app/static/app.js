import { notebook } from "./notebook.js";
import { createLabController } from "./lab.js";
import { cancelBrowserFallback, detectBrowserVoices, player, speakBrowserFallback } from "./player.js";
import { applyAppearance, configureGraphics, getMode, setBootProgress, setExpression, setMeter, setMode, setRendererSuspended, setVisualState, toggleSheet } from "./droid.js";
import { configureCamera } from "./camera.js";
import { createGestureController } from "./gesture_controller.js";
import { createGestureInteractionManager, GESTURE_EVENTS } from "./gesture_manager.js";
import { createChronosController } from "./chronos_ui.js";
import { mountSim3DStage } from "./sim3d_stage.js";
import { renderRichMath, renderUniversalContent } from "./markdown_math.js";
import { studioStore } from "./studio_store.js";

let labLockedForTurn = false;

const el = (id) => document.getElementById(id);

const STATE_LABELS = {
  reposo: "Reposo",
  listo: "Reposo",
  escucha: "Escuchando",
  escuchando: "Escuchando",
  recuperacion_memoria: "Memoria",
  procesamiento: "Procesando",
  procesando: "Procesando",
  validacion_matematica: "Validando",
  generacion: "Explicando",
  hablando: "Hablando",
  error: "Error",
};

const statusText = (value, visualState) => {
  const canonical = value === "listo" ? "reposo" : value;
  const node = el("state");
  if (node) {
    node.dataset.state = canonical;
    node.textContent = visualState?.label || STATE_LABELS[canonical] || (canonical[0].toUpperCase() + canonical.slice(1));
  }
  if (visualState) setVisualState(visualState);
  else setVisualState({ state: canonical });
};

// ---------- Notificaciones técnicas estrictamente visuales con deduplicación (NUNCA pasan a TTS) ----------
const _recentToasts = new Map();
function showSystemToast(message, level = "info") {
  const host = el("system-toasts");
  if (!host || !message) return;
  const key = `${level}:${String(message).trim()}`;
  const now = Date.now();
  // Deduplicar notificaciones idénticas dentro de una ventana de 4.5 s (evita pilas de errores repetidos)
  if (_recentToasts.has(key) && (now - _recentToasts.get(key)) < 4500) return;
  for (const existing of host.children) {
    if (existing.dataset.toastKey === key) return;
  }
  _recentToasts.set(key, now);
  const toast = document.createElement("div");
  toast.className = `sys-toast ${level}`;
  toast.dataset.toastKey = key;
  toast.textContent = message;
  host.append(toast);
  while (host.childElementCount > 3) host.firstElementChild?.remove();
  setTimeout(() => { toast.remove(); }, level === "error" ? 6500 : 4800);
}

function notice(text) {
  const box = el("alert");
  if (!box) return;
  box.hidden = !text;
  box.textContent = text;
  if (text) statusText("error");
}

function infoBanner(text) {
  const box = el("info-banner");
  if (!box) return;
  box.hidden = !text;
  box.textContent = text;
}

// ---------- Máquina de estados explícita de audio y subtítulos (Secciones 6-8) ----------
// Estados: reposo | escucha | procesamiento | preparacion_audio | reproduccion | pausa | interrupcion | finalizacion | error_recuperable
let lifecycleState = "reposo";
let activeInterventionId = "";
let hasAudioInIntervention = false;
let subtitleTextOnlyMode = false;
let activeSubtitleText = "";
let activeSubtitleFullText = "";
let activeSubtitleSyncMode = "segment_estimated";
let activeSubtitlePages = [];
let activeSubtitlePageIndex = 0;
let activeSubtitleCharOffset = 0;
let activeSubtitleProgress = 0;
let subtitleSyncRaf = 0;
let subtitleDrivenByAudio = false;
let subtitleWindowTimers = [];
let subtitleHoldTimer = null;
let subtitleFadeTimer = null;
let subtitleFontScale = Number(localStorage.getItem("seraph.subtitleScale")) || 1.0;

const subtitleConfig = {
  holdMs: 1500,
  fadeMs: 320,
};
window.__seraphSubtitleConfig = subtitleConfig;

function setLifecycle(next) {
  lifecycleState = next;
  const bar = el("subtitle-bar");
  if (bar) bar.dataset.lifecycle = next;
}

function stopSubtitleSyncLoop() {
  if (subtitleSyncRaf) {
    cancelAnimationFrame(subtitleSyncRaf);
    subtitleSyncRaf = 0;
  }
}

function clearSubtitleTimers() {
  stopSubtitleSyncLoop();
  for (const t of subtitleWindowTimers) clearTimeout(t);
  subtitleWindowTimers = [];
}

function cancelSubtitleAutoHide() {
  if (subtitleHoldTimer) { clearTimeout(subtitleHoldTimer); subtitleHoldTimer = null; }
  if (subtitleFadeTimer) { clearTimeout(subtitleFadeTimer); subtitleFadeTimer = null; }
  el("subtitle-bar")?.classList.remove("is-fading");
}

function hideSubtitleImmediately() {
  clearSubtitleTimers();
  cancelSubtitleAutoHide();
  const bar = el("subtitle-bar");
  if (bar) {
    bar.classList.remove("is-fading", "is-paused", "is-text-only");
    bar.hidden = true;
    bar.textContent = "";
  }
  activeSubtitleText = "";
  activeSubtitleFullText = "";
  activeSubtitlePages = [];
  activeSubtitlePageIndex = 0;
  activeSubtitleCharOffset = 0;
  activeSubtitleProgress = 0;
  subtitleDrivenByAudio = false;
  subtitleTextOnlyMode = false;
}

function scheduleSubtitleFadeOut(interventionId) {
  cancelSubtitleAutoHide();
  const bar = el("subtitle-bar");
  if (!bar || bar.hidden || subtitleTextOnlyMode || output.isPaused()) return;
  const holdMs = Math.max(0, Number(subtitleConfig.holdMs) || 1500);
  const fadeMs = Math.max(50, Number(subtitleConfig.fadeMs) || 320);
  setLifecycle("finalizacion");
  subtitleHoldTimer = setTimeout(() => {
    subtitleHoldTimer = null;
    if (interventionId && activeInterventionId && interventionId !== activeInterventionId) return;
    if (output.pending() > 0 || output.isPaused() || subtitleTextOnlyMode) return;
    bar.style.transitionDuration = `${fadeMs}ms`;
    bar.classList.add("is-fading");
    subtitleFadeTimer = setTimeout(() => {
      subtitleFadeTimer = null;
      if (interventionId && activeInterventionId && interventionId !== activeInterventionId) return;
      if (output.pending() > 0 || output.isPaused() || subtitleTextOnlyMode) {
        bar.classList.remove("is-fading");
        return;
      }
      hideSubtitleImmediately();
      setLifecycle(micReady && inputCtx?.state === "running" ? "escucha" : "reposo");
      setExpression({ intent: "reposo", intensity: 0.4, gazeTarget: "front" });
    }, fadeMs);
  }, holdMs);
}

/**
 * Segmentación VISUAL independiente de la síntesis vocal (Secciones 1 y 2).
 * Distribuye el texto en ventanas legibles respetando estrictamente límites de palabra
 * y devolviendo rangos de caracteres [startChar, endChar] para conservar la posición al redimensionar.
 */
function paginateVisualSubtitleRanges(fullText) {
  const clean = String(fullText || "").replace(/\s+/g, " ").trim();
  if (!clean) return [];
  const vw = window.innerWidth || 1024;
  const baseLimit = vw <= 860 ? 110 : 165;
  const maxChars = Math.max(60, Math.round(baseLimit / Math.max(0.75, subtitleFontScale)));
  if (clean.length <= maxChars) return [{ text: clean, start: 0, end: clean.length }];
  const words = clean.split(" ");
  const pages = [];
  let cur = "";
  let pageStart = 0;
  let cursorPos = 0;
  for (const w of words) {
    if (!cur) {
      pageStart = cursorPos;
      cur = w;
    } else if (cur.length + 1 + w.length <= maxChars) {
      cur += " " + w;
    } else {
      pages.push({ text: cur, start: pageStart, end: pageStart + cur.length });
      pageStart = cursorPos;
      cur = w;
    }
    cursorPos += w.length + 1;
  }
  if (cur) pages.push({ text: cur, start: pageStart, end: pageStart + cur.length });
  return pages;
}

function paginateVisualSubtitle(fullText) {
  return paginateVisualSubtitleRanges(fullText).map((p) => p.text);
}

function pageIndexForCharOffset(pages, charOffset) {
  if (!pages.length) return 0;
  const clamped = Math.max(0, charOffset);
  for (let i = 0; i < pages.length; i++) {
    if (clamped < pages[i].end || i === pages.length - 1) return i;
  }
  return pages.length - 1;
}

function reflowActiveSubtitlePreservingPosition() {
  if (!activeSubtitleFullText || el("subtitle-bar")?.hidden) return;
  const pages = paginateVisualSubtitleRanges(activeSubtitleFullText);
  if (!pages.length) return;
  activeSubtitlePages = pages;
  const targetOffset = subtitleDrivenByAudio
    ? Math.round(activeSubtitleProgress * activeSubtitleFullText.length)
    : activeSubtitleCharOffset;
  const idx = pageIndexForCharOffset(pages, targetOffset);
  activeSubtitlePageIndex = idx;
  activeSubtitleCharOffset = Math.max(pages[idx].start, Math.min(pages[idx].end, targetOffset));
  setSubtitle(pages[idx].text, { paused: output.isPaused(), keepFull: true, textOnly: subtitleTextOnlyMode });
}

function applySubtitleScale(scale) {
  subtitleFontScale = Math.max(0.75, Math.min(1.6, Number(scale) || 1.0));
  localStorage.setItem("seraph.subtitleScale", String(subtitleFontScale));
  const bar = el("subtitle-bar");
  if (bar) bar.style.fontSize = `${(0.95 * subtitleFontScale).toFixed(2)}rem`;
  reflowActiveSubtitlePreservingPosition();
}

window.addEventListener("resize", () => {
  reflowActiveSubtitlePreservingPosition();
});

function setSubtitle(text, { paused = false, keepFull = false, textOnly = false, interventionId = "" } = {}) {
  const bar = el("subtitle-bar");
  if (!bar) return;
  const enabled = el("subtitles-toggle")?.checked !== false;
  if (!enabled || !text) {
    hideSubtitleImmediately();
    return;
  }
  if (interventionId && activeInterventionId && interventionId !== activeInterventionId) return;
  cancelSubtitleAutoHide();
  activeSubtitleText = text;
  if (!keepFull) {
    activeSubtitleFullText = text;
    activeSubtitlePages = paginateVisualSubtitleRanges(text);
    activeSubtitlePageIndex = 0;
    activeSubtitleCharOffset = 0;
    activeSubtitleProgress = 0;
  }
  subtitleTextOnlyMode = Boolean(textOnly);
  bar.style.fontSize = `${(0.95 * subtitleFontScale).toFixed(2)}rem`;
  bar.dataset.syncMode = activeSubtitleSyncMode;
  bar.dataset.interventionId = activeInterventionId || "";
  bar.dataset.pageIndex = String(activeSubtitlePageIndex);
  bar.dataset.pageCount = String(Math.max(1, activeSubtitlePages.length));
  bar.textContent = paused ? `⏸ ${text}` : text;
  bar.classList.toggle("is-paused", Boolean(paused));
  bar.classList.toggle("is-text-only", Boolean(textOnly));
  bar.classList.remove("is-fading");
  bar.hidden = false;
}

/**
 * Sincroniza las ventanas de subtítulos directamente contra el reloj de reproducción AudioContext.currentTime.
 * - Usa marcas temporales de palabra reales cuando existen (`word_timestamps`).
 * - Cuando solo existe audio por segmento, avanza sobre la duración efectiva del segmento completo
 *   (jamás la duración del primer paquete PCM de ~100 ms).
 * - Se detiene exactamente al pausar y retoma desde la misma posición al reanudar.
 */
function presentAudioSubtitle(packet) {
  clearSubtitleTimers();
  cancelSubtitleAutoHide();
  const pktIntervention = packet?.intervention_id || activeInterventionId || "";
  if (pktIntervention && activeInterventionId && pktIntervention !== activeInterventionId) return;
  const fullText = String(packet?.segment_text || "").replace(/\s+/g, " ").trim();
  activeSubtitleSyncMode = packet?.sync_mode || "segment_estimated";
  activeSubtitleFullText = fullText;
  if (!fullText) return;
  const pages = paginateVisualSubtitleRanges(fullText);
  activeSubtitlePages = pages;
  activeSubtitlePageIndex = 0;
  activeSubtitleCharOffset = 0;
  activeSubtitleProgress = 0;
  setSubtitle(pages[0].text, { keepFull: true, textOnly: false, interventionId: pktIntervention });

  const segId = packet?.segment_id || packet?.step_id || "";
  const syncTick = () => {
    if (!subtitleDrivenByAudio || activeSubtitleFullText !== fullText) {
      subtitleSyncRaf = 0;
      return;
    }
    if (pktIntervention && activeInterventionId && pktIntervention !== activeInterventionId) {
      subtitleSyncRaf = 0;
      return;
    }
    const clock = output.getPlaybackClock();
    if (!clock.active || (segId && clock.segmentId && clock.segmentId !== segId)) {
      subtitleSyncRaf = 0;
      return;
    }
    activeSubtitleSyncMode = clock.sync_mode || activeSubtitleSyncMode;
    if (!clock.paused) {
      let charPos = 0;
      if (Array.isArray(clock.word_timestamps) && clock.word_timestamps.length) {
        // Búsqueda de marca temporal real de palabra
        let matchedIdx = 0;
        for (let i = 0; i < clock.word_timestamps.length; i++) {
          const w = clock.word_timestamps[i];
          if (clock.elapsed_s >= Number(w.start_s ?? w.start ?? 0)) matchedIdx = i;
        }
        const wt = clock.word_timestamps[matchedIdx];
        if (typeof wt?.char_offset === "number") {
          charPos = wt.char_offset;
        } else {
          const frac = (matchedIdx + 0.5) / clock.word_timestamps.length;
          charPos = Math.round(frac * fullText.length);
        }
        activeSubtitleProgress = Math.max(0, Math.min(1, charPos / Math.max(1, fullText.length)));
      } else {
        const effDur = Math.max(0.5, clock.effective_duration_s || packet.effective_duration_s || packet.estimated_duration_s || 2.5);
        activeSubtitleProgress = Math.max(0, Math.min(0.999, clock.elapsed_s / effDur));
        charPos = Math.round(activeSubtitleProgress * fullText.length);
      }
      activeSubtitleCharOffset = charPos;
      const curPages = activeSubtitlePages.length ? activeSubtitlePages : paginateVisualSubtitleRanges(fullText);
      const nextPageIdx = pageIndexForCharOffset(curPages, charPos);
      if (nextPageIdx !== activeSubtitlePageIndex) {
        activeSubtitlePageIndex = nextPageIdx;
        setSubtitle(curPages[nextPageIdx].text, { keepFull: true, textOnly: false, interventionId: pktIntervention });
      }
    }
    subtitleSyncRaf = requestAnimationFrame(syncTick);
  };
  subtitleSyncRaf = requestAnimationFrame(syncTick);
}

window.__seraphSubtitleState = () => {
  const clock = typeof output?.getPlaybackClock === "function" ? output.getPlaybackClock() : null;
  return {
    lifecycleState,
    activeInterventionId,
    hasAudioInIntervention,
    subtitleDrivenByAudio,
    subtitleTextOnlyMode,
    syncMode: activeSubtitleSyncMode,
    pageIndex: activeSubtitlePageIndex,
    pageCount: activeSubtitlePages.length,
    charOffset: activeSubtitleCharOffset,
    progress: Number(activeSubtitleProgress.toFixed(3)),
    elapsed_s: clock ? Number(clock.elapsed_s.toFixed(3)) : 0,
    effective_duration_s: clock ? Number(clock.effective_duration_s.toFixed(3)) : 0,
    visible: !el("subtitle-bar")?.hidden,
    fading: Boolean(el("subtitle-bar")?.classList.contains("is-fading")),
    text: el("subtitle-bar")?.textContent || "",
  };
};

// ---------- Indicadores permanentes de motor cognitivo y voz en la barra superior ----------
function updateCognitivePill(cog) {
  if (!cog) return;
  const pill = el("pill-ai");
  const label = el("pill-ai-text");
  if (!pill || !label) return;
  const st = cog.status || "";
  const prov = cog.active_provider || "local";
  if (st === "recovering") {
    pill.dataset.status = "recovering";
    label.textContent = "Recuperando";
  } else if (st === "unavailable") {
    pill.dataset.status = "unavailable";
    label.textContent = "Sin motor";
  } else if (prov === "gemini") {
    pill.dataset.status = "gemini";
    label.textContent = cog.mode === "advanced" ? "Gemini Pro" : "Gemini";
  } else {
    pill.dataset.status = "local";
    label.textContent = "Local";
  }
  pill.title = `Motor cognitivo: ${prov} (${cog.active_model || ""}) · modo ${cog.mode || "auto"}`;

  // Sincronizar selectores de Ajustes si existen
  const modeSel = el("ai-mode-select");
  if (modeSel && cog.mode) modeSel.value = cog.mode;
  const fastSel = el("ai-fast-model");
  if (fastSel && cog.gemini?.fast_model) ensureOption(fastSel, cog.gemini.fast_model);
  const advSel = el("ai-adv-model");
  if (advSel && cog.gemini?.advanced_model) ensureOption(advSel, cog.gemini.advanced_model);
  const privChk = el("ai-privacy-profile");
  if (privChk && typeof cog.privacy_send_profile === "boolean") privChk.checked = cog.privacy_send_profile;

  const usage = cog.budget?.usage;
  const budgetEl = el("ai-budget-summary");
  if (budgetEl && usage?.today && usage?.month) {
    budgetEl.textContent =
      `Consumo Gemini · Hoy: ${usage.today.tokens_total} tok ($${usage.today.cost_usd.toFixed(4)}) · ` +
      `Mes: ${usage.month.tokens_total} tok ($${usage.month.cost_usd.toFixed(4)}) · ` +
      `Límite diario: $${cog.budget.daily_cost_usd_limit}`;
  }
}

function updateVoicePill(provider) {
  const pill = el("pill-voice");
  const label = el("pill-voice-text");
  if (!pill || !label || !provider) return;
  const edgeSel = el("edge-voice-select")?.value || "";
  const edgeShort = edgeSel.includes("Alvaro") ? "Álvaro"
    : edgeSel.includes("Gonzalo") ? "Gonzalo"
    : edgeSel.includes("Alonso") ? "Alonso"
    : edgeSel.includes("Tomas") ? "Tomás"
    : "Lorenzo";
  const map = {
    edge: { status: "gemini", text: edgeShort },
    fish: { status: "fish", text: "Fish" },
    gemini: { status: "google", text: "Google Charon" },
    google: { status: "google", text: "Google" },
    piper: { status: "piper", text: "Piper" },
    local: { status: "piper", text: "Local" },
    local_os: { status: "piper", text: "Local" },
    local_fallback: { status: "piper", text: "Local" },
    windows: { status: "piper", text: "Local" },
    text_only: { status: "text_only", text: "Solo texto" },
  };
  const spec = map[provider] || { status: "piper", text: provider };
  pill.dataset.status = spec.status;
  label.textContent = spec.text;
}

function ensureOption(selectEl, val) {
  if (!val) return;
  if (!Array.from(selectEl.options).some((o) => o.value === val)) {
    const opt = document.createElement("option");
    opt.value = val;
    opt.textContent = val;
    selectEl.append(opt);
  }
  selectEl.value = val;
}

el("pill-ai")?.addEventListener("click", () => {
  toggleSheet("settings", true);
  void refreshFullDiagnostics();
});
el("pill-voice")?.addEventListener("click", () => {
  toggleSheet("settings", true);
  void runTtsDiagnostics(false);
});
el("pill-camera")?.addEventListener("click", () => {
  toggleSheet("camera");
});

let socket, seq = 0, gen = 0, ready = false, busy = false;
let stream, inputCtx, inputNode, micReady = false, acquiring = false;
let wantsMic = false, reconnectMic = false;
let lastSpokenFallbackText = "";

function deviceMetric(stage, start, err) {
  const detail = err?.name || "";
  fetch("/api/device-event", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ stage, ms: performance.now() - start, result: err ? "error" : "ok", detail }),
  }).catch(() => {});
}

function idle() {
  busy = false;
  el("stop").disabled = true;
  el("stop").hidden = true;
  if (el("alert").hidden) {
    statusText(micReady && inputCtx?.state === "running" ? "escuchando" : "reposo");
  }
}

function report(event) {
  if (ready) socket.send(JSON.stringify({ type: "playback", gen, event }));
}

let teachingModeActive = false;

function setTeachingMode(enabled, { switchToLab = true, notifyServer = true } = {}) {
  const next = Boolean(enabled);
  teachingModeActive = next;
  document.body.classList.toggle("teaching-mode", next);
  setRendererSuspended(next);
  if (next && switchToLab) {
    toggleSheet(null, false);
    setMode("lab");
    lab.openCalculus?.();
  }
  lab.setTeachingModeState?.(next);
  if (notifyServer && ready && socket?.readyState === WebSocket.OPEN) {
    socket.send(JSON.stringify({ type: "teaching_mode", enabled: next }));
  }
}

let sharedSim3DStageCtrl = null;
function getOrAttachSharedSim3D(slot, opts = {}) {
  if (sharedSim3DStageCtrl) {
    return sharedSim3DStageCtrl.attachTo(slot, {
      viewId: opts.viewId,
      onSwitchLabView: opts.onSwitchLabView,
    });
  }
  sharedSim3DStageCtrl = mountSim3DStage(slot, {
    cameraControl,
    sharedGestureCtrl: globalReflexCtrl,
    gestureManager,
    onSetRendererSuspended: (flag) => setRendererSuspended(Boolean(flag) || teachingModeActive),
    onScientificPrompt: (text) => control("text", {text, speak:false}),
    onReflex: () => {}, // Los gestos se enrutan a la escena mediante gestureManager.
    onSensorSync: (partial) => pushSensorStatus(partial),
    onNotice: (msg, level) => showSystemToast(msg, level),
    ...opts,
  });
  return sharedSim3DStageCtrl;
}

const lab = createLabController(el("lab-host"), {
  onBack: () => {
    if (teachingModeActive) setTeachingMode(false, { switchToLab: false });
    lab.leaveLabView();
    setMode(book.getActiveCard() ? "pedagogy" : "entity");
  },
  isTeachingMode: () => teachingModeActive,
  onToggleTeachingMode: (forceVal) => {
    setTeachingMode(forceVal !== undefined ? Boolean(forceVal) : !teachingModeActive, { switchToLab: true });
  },
  onSetRendererSuspended: (flag) => setRendererSuspended(Boolean(flag) || teachingModeActive),
  onMountSim3D: (slot, opts = {}) => getOrAttachSharedSim3D(slot, opts),
  gestureManager: null,
  onLabContextChange: (ctx) => syncUniversalGestureContext(ctx),
  onReplay: async (response_id, step_id) => {
    if (!ready) return;
    await unlockAudio();
    control("replay", { response_id, step_id, detailed: el("detail-reading").checked });
  },
  onNotice: (msg, level) => showSystemToast(msg, level),
  onCatalogChange: () => { void loadSavedSimulations(); void loadTrash(); },
  onAstroLayerConfirmed: (payload) => {
    if (ready && socket?.readyState === WebSocket.OPEN) {
      socket.send(JSON.stringify({ type: "astro_layer_confirmed", ...payload }));
    }
  },
  onAstroStateSync: (snapshot) => {
    if (ready && socket?.readyState === WebSocket.OPEN && snapshot) {
      socket.send(JSON.stringify({ type: "astro_state_sync", state: snapshot }));
    }
  },
  onFluidStateSync: (snapshot) => {
    if (ready && socket?.readyState === WebSocket.OPEN && snapshot) {
      socket.send(JSON.stringify({ type: "fluid_state_sync", state: snapshot }));
    }
  },
  onCalculusStateSync: (snapshot) => {
    if (ready && socket?.readyState === WebSocket.OPEN && snapshot) {
      socket.send(JSON.stringify({ type: "calculus_state_sync", state: snapshot }));
    }
  },
  onScientificPrompt: (text) => control("text", {text, speak:false}),
  onAudioInterrupt: () => {
    // El transporte de una animación no es una orden de cancelación de voz.
    lab.getMathStudioCtrl?.()?.clearNarrationSync?.();
  },
});

studioStore.setWsEmitter((ev) => {
  if (ready && socket?.readyState === WebSocket.OPEN) {
    try {
      socket.send(JSON.stringify({ type: "studio_lifecycle", ...ev }));
    } catch {}
  }
});

const chronosCtrl = createChronosController({
  onAction: (ev) => {
    if (ready && socket?.readyState === WebSocket.OPEN) {
      try {
        socket.send(JSON.stringify({ type: "chronos_action", ...ev }));
      } catch {}
    }
  },
  onComplete: (snap) => {
    setExpression({ intent: "curiosidad", intensity: 0.72, gazeTarget: "front" });
    if (ready && socket?.readyState === WebSocket.OPEN) {
      try {
        socket.send(JSON.stringify({ type: "chronos_completed", timer_id: snap.timer_id, snapshot: snap }));
      } catch {}
    }
  },
});

let micSpeechActive = false;

// Selector ligero local de microrreacciones expresivas durante el habla (Sección 10 — 0 llamadas extra al LLM)
function triggerContextualMicroExpression(text) {
  const s = String(text || "").trim().toLowerCase();
  if (!s) return;
  const gain = teachingModeActive ? 0.45 : 1.0;
  if (/\b(jaja|haha|broma|chiste|chimba|parcero|socio|funny|joke|lustig|divertid)\b/.test(s)) {
    setExpression({ intent: "humor", intensity: 0.82 * gain, gazeTarget: "front", durationMs: 2200 });
  } else if (/\b(wow|guau|incre[ií]ble|asombros|amazing|unglaublich|すごい)\b|!{2,}/.test(s)) {
    setExpression({ intent: "sorpresa", intensity: 0.86 * gain, gazeTarget: "front", durationMs: 1600 });
  } else if (/\b(por\s+qu[eé]|interesante|curios|hip[oó]tesis|wonder|warum|pourquoi)\b|\?/.test(s)) {
    setExpression({ intent: "curiosidad", intensity: 0.76 * gain, gazeTarget: "think_up_right", durationMs: 1900 });
  } else if (/\b(demostr|teorema|derivada|integral|runge|kutta|gravitacional|relatividad|cu[aá]ntic|sympy)\b/.test(s)) {
    setExpression({ intent: "concentracion", intensity: 0.84 * gain, gazeTarget: "equation", durationMs: 2200 });
  }
}

const output = player({
  gainValue: () => (el("mute")?.checked ? 0 : Math.max(0, Math.min(1, Number(el("volume")?.value ?? 1)))),
  autoDuckEnabled: false,
  start: (packet) => {
    cancelSubtitleAutoHide();
    setLifecycle("reproduccion");
    hasAudioInIntervention = true;
    if (packet.intervention_id && !activeInterventionId) activeInterventionId = packet.intervention_id;
    statusText("hablando", {
      state: "hablando",
      label: "Hablando",
      active_rings: [3, 7, 8, 9],
      ring_weights: [0.40, 0.36, 0.96, 0.46, 0.42, 0.52, 0.78, 0.86, 0.98],
    });
    el("stop").hidden = false;
    el("stop").disabled = false;
    if (packet.segment_text) {
      subtitleDrivenByAudio = true;
      subtitleTextOnlyMode = false;
      lastSpokenFallbackText = packet.segment_text;
      presentAudioSubtitle(packet);
      if (!packet.expression_cue) triggerContextualMicroExpression(packet.segment_text);
    }
    book.highlightAudioSync(packet);
    if (packet.narration_sync && typeof packet.narration_sync === "object") {
      const ns = packet.narration_sync;
      const msCtrl = lab.getMathStudioCtrl?.();
      if (msCtrl?.syncNarrationPlay) {
        const span = Math.max(0.5, Number(ns.t_end || 1) - Number(ns.t_start || 0));
        const textDur = Math.max(0.9, (String(packet.segment_text || "").length || 20) / 14.5);
        const estDur = Number(packet.estimated_duration_s || 0) > 0.3 ? Number(packet.estimated_duration_s) : Math.max(span, textDur);
        msCtrl.syncNarrationPlay(Number(ns.t_start || 0), Number(ns.t_end || span), estDur);
      }
    }
    // Sincronizar expresividad facial/anillos y dirección de mirada con el segmento reproducido
    const modeNow = getMode();
    const cue = packet.expression_cue || {};
    const inferredGaze = cue.gaze_target || (
      packet.highlight_eq_id ? "equation"
      : (modeNow === "pedagogy" ? "card" : (modeNow === "lab" ? "lab" : "front"))
    );
    setExpression({
      intent: cue.intent || "hablando",
      intensity: cue.intensity ?? 0.72,
      gazeTarget: inferredGaze,
    });
    report("inicio");
  },
  end: (event) => {
    book.highlightAudioSync(null);
    if (event === "cancelado") {
      lab.getMathStudioCtrl?.()?.clearNarrationSync?.();
      setLifecycle("interrupcion");
      hideSubtitleImmediately();
      setExpression({ intent: "reposo", intensity: 0.45, gazeTarget: "front" });
    }
    report(event);
  },
  failure: (err) => {
    lab.getMathStudioCtrl?.()?.clearNarrationSync?.();
    setLifecycle("error_recuperable");
    report("error");
    if (err?.reason === "autoplay_blocked") {
      showSystemToast("Audio pausado por el navegador: tocá «Repetir paso» para escuchar.", "info");
    } else {
      showSystemToast(`Reproducción de audio interrumpida (${err?.reason || "audio"}).`, "warn");
    }
  },
  drained: () => {
    subtitleDrivenByAudio = false;
    lab.getMathStudioCtrl?.()?.clearNarrationSync?.();
    if (!busy) {
      idle();
      if (hasAudioInIntervention && !output.isPaused() && !subtitleTextOnlyMode) {
        scheduleSubtitleFadeOut(activeInterventionId);
      } else {
        setExpression({ intent: "reposo", intensity: 0.4, gazeTarget: "front" });
      }
    } else if (el("alert").hidden) {
      setLifecycle("preparacion_audio");
      statusText("procesando");
    }
  },
});

const book = notebook({
  onReplay: async (response_id, step_id) => {
    if (!ready) throw Error("El servidor está desconectado.");
    await unlockAudio();
    control("replay", { response_id, step_id, detailed: el("detail-reading").checked });
  },
  onTogglePause: async () => {
    const paused = await output.togglePause();
    if (paused) {
      cancelSubtitleAutoHide();
      setLifecycle("pausa");
      statusText("reposo");
      setExpression({ intent: "reposo", intensity: 0.35, gazeTarget: getMode() === "pedagogy" ? "card" : "front" });
      if (activeSubtitleText) setSubtitle(activeSubtitleText, { paused: true, keepFull: true, textOnly: subtitleTextOnlyMode });
    } else {
      if (output.pending()) {
        setLifecycle("reproduccion");
        statusText("hablando");
        setExpression({ intent: "hablando", intensity: 0.7, gazeTarget: getMode() === "pedagogy" ? "card" : "front" });
      }
      if (activeSubtitleText) setSubtitle(activeSubtitleText, { paused: false, keepFull: true, textOnly: subtitleTextOnlyMode });
    }
    return paused;
  },
  onOpenLab: (card, eq) => {
    toggleSheet(null, false);
    lab.render({ card, focusedEquation: eq });
    setMode("lab");
  },
  onStepChange: (stepIdx, _card, visibleEq) => {
    if (ready) socket.send(JSON.stringify({ type: "ui_step", step_index: stepIdx, visible_equation: visibleEq || null }));
  },
  onModeChange: (mode) => {
    // Nunca permitir que una tarjeta pedagógica robe el foco cuando en este turno se abrió Math Studio / Laboratorio
    if (mode === "pedagogy" && labLockedForTurn && getMode() === "lab") {
      return;
    }
    toggleSheet(null, false);
    setMode(mode);
  },
  isPaused: () => output.isPaused(),
});

setMeter(output.amplitude);
function applySeraphVolume({ value = null, muted = null, persist = true } = {}) {
  const volEl = el("volume");
  const muteEl = el("mute");
  const pctEl = el("volume-pct");
  if (!volEl) return { ok: false, reason: "volume_control_missing" };
  if (value !== null && value !== undefined && Number.isFinite(Number(value))) {
    const clamped = Math.max(0, Math.min(1, Number(value)));
    volEl.value = clamped.toFixed(2);
    if (persist) {
      try { localStorage.setItem("seraph.volume", volEl.value); } catch {}
    }
  }
  if (muted !== null && muted !== undefined && muteEl) {
    muteEl.checked = Boolean(muted);
  }
  output.unduck?.(60);
  const state = output.volume();
  const effectivePct = muteEl?.checked ? 0 : Math.round(Number(volEl.value || 0) * 100);
  if (pctEl) pctEl.textContent = `${effectivePct}%`;
  return {
    ok: true,
    volume: Number(volEl.value || 0),
    percent: effectivePct,
    muted: Boolean(muteEl?.checked),
    scope: "seraph_app",
    audioState: state,
  };
}
try {
  const savedVol = localStorage.getItem("seraph.volume");
  if (savedVol !== null && Number.isFinite(Number(savedVol))) {
    applySeraphVolume({ value: Number(savedVol), persist: false });
  } else {
    applySeraphVolume({ value: Number(el("volume")?.value ?? 1), persist: false });
  }
  const savedDuck = localStorage.getItem("seraph.autoDuck") === "1";
  if (el("auto-duck-toggle")) {
    el("auto-duck-toggle").checked = savedDuck;
    output.setAutoDuckEnabled?.(savedDuck);
    el("auto-duck-toggle").onchange = () => {
      const enabled = Boolean(el("auto-duck-toggle").checked);
      output.setAutoDuckEnabled?.(enabled);
      try { localStorage.setItem("seraph.autoDuck", enabled ? "1" : "0"); } catch {}
    };
  }
} catch {}
el("mute").onchange = () => {
  applySeraphVolume({ muted: Boolean(el("mute").checked), persist: false });
  sendSubsystemMsg({ type: "voice_mute", muted: Boolean(el("mute").checked) });
};
el("volume").oninput = () => {
  applySeraphVolume({ value: Number(el("volume").value), persist: true });
};
el("read")?.addEventListener("change", () => {
  const muted = !el("read").checked;
  if (muted) output.stop();
  sendSubsystemMsg({ type: "voice_mute", muted });
});
const silenceSlider = el("silence-timeout");
const silenceValLbl = el("silence-timeout-val");
if (silenceSlider) {
  const savedSil = Number(localStorage.getItem("seraph.silenceSecs") || "4");
  if (Number.isFinite(savedSil) && savedSil >= 1 && savedSil <= 8) {
    silenceSlider.value = String(savedSil);
  }
  if (silenceValLbl) silenceValLbl.textContent = `${Number(silenceSlider.value).toFixed(1)} s`;
  silenceSlider.oninput = () => {
    const v = Number(silenceSlider.value) || 4.0;
    if (silenceValLbl) silenceValLbl.textContent = `${v.toFixed(1)} s`;
    localStorage.setItem("seraph.silenceSecs", String(v));
  };
  silenceSlider.onchange = () => {
    const v = Number(silenceSlider.value) || 4.0;
    localStorage.setItem("seraph.silenceSecs", String(v));
    if (ready && socket?.readyState === WebSocket.OPEN) {
      socket.send(JSON.stringify({ type: "set_silence_timeout", seconds: v }));
    }
  };
}
el("detail-reading").onchange = () => {
  if (ready) socket.send(JSON.stringify({ type: "reading", detailed: el("detail-reading").checked }));
};
el("subtitles-toggle").onchange = () => {
  if (!el("subtitles-toggle").checked) setSubtitle("");
};

function silence() {
  cancelBrowserFallback();
  output.stop();
}
async function unlockAudio() { await output.unlock(); }

function sendSubsystemMsg(payload) {
  if (!ready || !socket || socket.readyState !== WebSocket.OPEN) return false;
  try {
    socket.send(JSON.stringify(payload));
    return true;
  } catch {
    return false;
  }
}

function control(type, extras = {}) {
  if (!ready) return false;
  if (["text","interrupt","replay"].includes(type)) {
    silence();
    notice("");
    infoBanner("");
  }
  seq++;
  socket.send(JSON.stringify({ type, seq, ...extras }));
  return true;
}

// ---------- Panel discreto de Tareas Activas y Subsistemas Desacoplados (Sección 12) ----------
let _latestSubsystems = { audio_input: "IDLE", cognitive: "IDLE", tools: "IDLE", audio_output: "IDLE", active_tasks_count: 0 };
let _latestTasksSnapshot = { manager_state: "IDLE", active_count: 0, tasks: [] };

function renderSubsystemBadges(sub) {
  if (!sub) return;
  _latestSubsystems = { ..._latestSubsystems, ...sub };
  const setB = (id, active) => {
    const n = el(id);
    if (n) n.dataset.active = active ? "true" : "false";
  };
  const listening = sub.audio_input === "LISTENING" || sub.audio_input === "DICTATING" || micSpeechActive;
  const reasoning = sub.cognitive === "REASONING" || (busy && sub.cognitive !== "VERIFYING");
  const toolRun = sub.tools === "RUNNING_TOOL" || sub.tools === "CONFIRMING_UI";
  const verifying = sub.cognitive === "VERIFYING";
  const speaking = sub.audio_output === "SPEAKING" || Boolean(output.pending() && !output.isPaused());
  setB("badge-sub-mic", listening);
  setB("badge-sub-cog", reasoning);
  setB("badge-sub-tool", toolRun);
  setB("badge-sub-ver", verifying);
  setB("badge-sub-spk", speaking);

  const pill = el("pill-tasks");
  const txt = el("pill-tasks-text");
  const activeN = Number(sub.active_tasks_count || _latestTasksSnapshot.active_count || 0);
  if (pill && txt) {
    pill.dataset.status = activeN > 0 ? "gemini" : "idle";
    txt.textContent = activeN > 0 ? `Tareas · ${activeN}` : "Tareas · 0";
  }
}

function renderTasksPanel(tasksSnap) {
  if (tasksSnap) _latestTasksSnapshot = tasksSnap;
  const body = el("tasks-panel-body");
  if (!body) return;
  const list = Array.isArray(_latestTasksSnapshot.tasks) ? _latestTasksSnapshot.tasks.slice().reverse() : [];
  if (!list.length) {
    body.innerHTML = '<p class="tasks-empty">Sin tareas científicas activas en curso.</p>';
    return;
  }
  body.replaceChildren();
  for (const t of list.slice(0, 4)) {
    const card = document.createElement("div");
    card.className = "task-card";
    const top = document.createElement("div");
    top.className = "task-card-top";
    const title = document.createElement("span");
    title.className = "task-card-title";
    title.textContent = t.objective || t.original_request || t.task_id;
    title.title = t.original_request || "";
    const pill = document.createElement("span");
    pill.className = "task-state-pill";
    pill.dataset.state = t.state || "PENDING";
    pill.textContent = t.state || "PENDING";
    top.append(title, pill);

    const meta = document.createElement("div");
    meta.className = "task-meta-row";
    meta.textContent = `Subtareas: ${t.completed_count ?? 0}/${t.total_subtasks ?? 0} · ${Number(t.elapsed_s || 0).toFixed(1)} s` +
      (t.tools_executed?.length ? ` · Herramientas: ${t.tools_executed.join(", ")}` : "");

    const ul = document.createElement("ul");
    ul.className = "task-sublist";
    const iconMap = { COMPLETED: "✓", VERIFIED: "✓", RUNNING: "▸", VERIFYING: "◎", PAUSED: "⏸", FAILED: "✕", UNAVAILABLE: "!", CANCELLED: "−", PENDING: "○" };
    if (Array.isArray(t.requirements) && t.requirements.length) {
      const reqWrap = document.createElement("div");
      reqWrap.className = "task-req-list";
      for (const r of t.requirements) {
        const chip = document.createElement("span");
        chip.className = "task-req-chip";
        chip.dataset.status = r.status || "PENDING";
        chip.title = r.error || r.result || r.description || "";
        chip.textContent = `${iconMap[r.status] || "○"} ${r.req_id}`;
        reqWrap.append(chip);
      }
      card.append(top, meta, reqWrap, ul);
    } else {
      card.append(top, meta, ul);
    }
    for (const st of (t.subtasks || [])) {
      const li = document.createElement("li");
      li.className = "task-subitem";
      li.dataset.status = st.status || "PENDING";
      li.textContent = `${iconMap[st.status] || "○"} ${st.title}${st.error ? ` — ${st.error}` : ""}`;
      ul.append(li);
    }

    if (t.errors?.length) {
      const errBox = document.createElement("div");
      errBox.className = "task-err-box";
      errBox.textContent = t.errors[t.errors.length - 1];
      card.append(errBox);
    }

    const ctrls = document.createElement("div");
    ctrls.className = "task-controls";
    if (["RUNNING", "VERIFYING", "PENDING"].includes(t.state)) {
      const bPause = document.createElement("button");
      bPause.type = "button"; bPause.className = "task-ctrl-btn"; bPause.textContent = "Pausar";
      bPause.onclick = () => sendSubsystemMsg({ type: "task_action", action: "pause", task_id: t.task_id });
      const bCancel = document.createElement("button");
      bCancel.type = "button"; bCancel.className = "task-ctrl-btn danger"; bCancel.textContent = "Cancelar";
      bCancel.onclick = () => sendSubsystemMsg({ type: "task_action", action: "cancel", task_id: t.task_id });
      ctrls.append(bPause, bCancel);
    } else if (t.state === "PAUSED") {
      const bRes = document.createElement("button");
      bRes.type = "button"; bRes.className = "task-ctrl-btn"; bRes.textContent = "Continuar";
      bRes.onclick = () => sendSubsystemMsg({ type: "task_action", action: "resume", task_id: t.task_id });
      const bCancel = document.createElement("button");
      bCancel.type = "button"; bCancel.className = "task-ctrl-btn danger"; bCancel.textContent = "Cancelar";
      bCancel.onclick = () => sendSubsystemMsg({ type: "task_action", action: "cancel", task_id: t.task_id });
      ctrls.append(bRes, bCancel);
    } else if (t.state === "FAILED") {
      const bRetry = document.createElement("button");
      bRetry.type = "button"; bRetry.className = "task-ctrl-btn"; bRetry.textContent = "Reintentar fallidas";
      bRetry.onclick = () => sendSubsystemMsg({ type: "task_action", action: "retry", task_id: t.task_id });
      ctrls.append(bRetry);
    }
    if (ctrls.childElementCount > 0) card.append(ctrls);
    body.append(card);
  }
}

el("pill-tasks")?.addEventListener("click", () => {
  const panel = el("seraph-tasks-panel");
  if (!panel) return;
  const open = panel.hidden;
  panel.hidden = !open;
  el("pill-tasks").setAttribute("aria-expanded", String(open));
  if (open) renderTasksPanel();
});
el("tasks-panel-close")?.addEventListener("click", () => {
  const panel = el("seraph-tasks-panel");
  if (panel) panel.hidden = true;
  el("pill-tasks")?.setAttribute("aria-expanded", "false");
});

let conferenceState = { enabled: false, silent_work: false, ptt_active: false, unseen_results_count: 0 };
function renderConferenceState(conf) {
  if (conf && typeof conf === "object") {
    conferenceState = { ...conferenceState, ...conf };
  }
  const on = Boolean(conferenceState.enabled);
  const silentListen = Boolean(conferenceState.silent_listening);
  const silent = Boolean(conferenceState.silent_work);
  const ptt = Boolean(conferenceState.ptt_active);
  document.body.dataset.conference = on ? "true" : "false";
  document.body.dataset.silentListening = silentListen ? "true" : "false";
  const pill = el("pill-conference");
  const pillTxt = el("pill-conference-text");
  if (pill && pillTxt) {
    pill.dataset.status = on ? (silent ? "piper" : "gemini") : (silentListen ? "piper" : "off");
    pill.setAttribute("aria-pressed", String(on || silentListen));
    pillTxt.textContent = on
      ? (silent ? "Conferencia · Silencio" : "Conferencia · ACTIVA")
      : (silentListen ? "Silencio · Escuchando" : "Conferencia");
  }
  const bar = el("conference-bar");
  if (bar) bar.hidden = !(on || silentListen);
  const stEl = el("conf-status-text");
  if (stEl) {
    const notesN = Number(conferenceState.passive_notes_count || 0);
    stEl.textContent = !on && silentListen
      ? `SILENT LISTENING · Callado hasta nueva invocación (${notesN} notas pasivas · di «SERAPH, vuelve a hablar»)`
      : ptt
        ? "CONFERENCE · Push-to-Talk activo (escuchando orden directa)"
        : silent
          ? `CONFERENCE · Trabajo silencioso (${notesN} notas de sala · di «SERAPH, intervén»)`
          : `CONFERENCE · Escucha pasiva (${notesN} notas de sala · di «SERAPH, intervén»)`;
  }
  el("btn-conf-ptt")?.setAttribute("aria-pressed", String(ptt));
  el("btn-conf-silent")?.setAttribute("aria-pressed", String(silent));
  const badge = el("conf-ready-badge");
  if (badge) {
    const unseen = Number(conferenceState.unseen_results_count || 0);
    badge.hidden = unseen <= 0;
    badge.textContent = unseen === 1 ? "1 resultado listo" : `${unseen} resultados listos`;
  }
}

el("pill-conference")?.addEventListener("click", () => {
  const next = !conferenceState.enabled;
  renderConferenceState({ enabled: next, silent_work: next ? conferenceState.silent_work : false, ptt_active: false });
  sendSubsystemMsg({ type: "set_conference_mode", enabled: next, silent_work: conferenceState.silent_work });
});
el("btn-conf-silent")?.addEventListener("click", () => {
  const next = !conferenceState.silent_work;
  renderConferenceState({ silent_work: next });
  sendSubsystemMsg({ type: "set_conference_mode", enabled: conferenceState.enabled, silent_work: next });
});
el("btn-conf-ptt")?.addEventListener("click", () => {
  const next = !conferenceState.ptt_active;
  renderConferenceState({ ptt_active: next });
  sendSubsystemMsg({ type: "conference_ptt", active: next });
});
el("btn-conf-stop")?.addEventListener("click", () => {
  silence();
  sendSubsystemMsg({ type: "stop_speech_only" });
});
el("conf-ready-badge")?.addEventListener("click", () => {
  const panel = el("seraph-tasks-panel");
  if (panel) {
    panel.hidden = false;
    el("pill-tasks")?.setAttribute("aria-expanded", "true");
    renderTasksPanel();
  }
  renderConferenceState({ unseen_results_count: 0 });
  sendSubsystemMsg({ type: "conference_ack_results" });
});
document.addEventListener("keydown", (ev) => {
  if (ev.key === "Escape" && conferenceState.enabled) {
    silence();
    sendSubsystemMsg({ type: "stop_speech_only" });
  }
});

let dictationModeOn = false;
el("btn-dictation-toggle")?.addEventListener("click", () => {
  dictationModeOn = !dictationModeOn;
  el("btn-dictation-toggle").setAttribute("aria-pressed", String(dictationModeOn));
  const bar = el("dictation-bar");
  if (bar) bar.hidden = !dictationModeOn;
  sendSubsystemMsg({ type: "set_dictation_mode", enabled: dictationModeOn });
});
el("btn-finish-dictation")?.addEventListener("click", () => {
  sendSubsystemMsg({ type: "finish_dictation" });
  const prev = el("dictation-preview");
  if (prev) prev.textContent = "Enviando intervención completa a SERAPH…";
});

function addUserMessage(text) {
  el("empty")?.remove();
  const box = document.createElement("article");
  box.className = "message user";
  const who = document.createElement("div");
  who.className = "who";
  who.textContent = "Juan";
  const p = document.createElement("p");
  p.textContent = text;
  box.append(who, p);
  el("feed")?.prepend(box);
}

function sendUiAck(ackId, ok = true, detail = "") {
  if (!ackId || !ready || socket?.readyState !== WebSocket.OPEN) return;
  try {
    socket.send(JSON.stringify({ type: "ui_ack", ack_id: ackId, ok: Boolean(ok), detail: String(detail || "") }));
  } catch {}
}

// ---------- Comandos operativos y herramientas autónomas recibidas desde backend ----------
async function handleUiCommand(cmd) {
  const action = cmd.action;
  const ackId = cmd.ack_id || "";
  let ackOk = true;
  let ackDetail = action || "";
  try {
  if (action === "conference_mode" && cmd.conference) {
    renderConferenceState(cmd.conference);
    return;
  }
  if (action === "speech_hold") {
    await output.holdForSpeech(Boolean(cmd.active));
    return;
  }
  if (action === "stop_speech_only") {
    silence();
    renderSubsystemBadges({ ..._latestSubsystems, audio_output: "IDLE" });
    return;
  }
  if (action === "hard_stop") {
    const wasActive = Boolean(busy || output.pending() > 0);
    activeVisionRunId++;
    silence();
    lab.getMathStudioCtrl?.()?.clearNarrationSync?.();
    lab.pauseAllAnimations?.();
    idle();
    if (wasActive) {
      showSystemToast("Interrupción ejecutada: voz y animaciones detenidas.", "info");
    }
    return;
  }
  if (action === "pause_all") {
    if (!output.isPaused()) await output.togglePause();
    lab.getMathStudioCtrl?.()?.clearNarrationSync?.();
    lab.pauseAllAnimations?.();
    return;
  }
  if (action === "resume_all") {
    if (output.isPaused()) await output.togglePause();
    lab.getCalculusCtrl?.()?.getMathStudioCtrl?.()?.playback?.("play");
    return;
  }
  if (action === "calculus_toggle") {
    toggleSheet(null, false);
    setMode("lab");
    lab.openCalculus?.();
    ackOk = Boolean(lab.getCalculusCtrl?.()?.toggleOverlay?.(cmd.field, cmd.value));
    return;
  }
  if (action === "calculus_zoom") {
    toggleSheet(null, false);
    setMode("lab");
    lab.openCalculus?.();
    ackOk = Boolean(lab.getCalculusCtrl?.()?.zoomRelative?.(cmd.factor ?? 0.65));
    return;
  }
  if (action === "reset_view") {
    toggleSheet(null, false);
    setMode("lab");
    lab.openCalculus?.();
    ackOk = Boolean(lab.getCalculusCtrl?.()?.resetView?.());
    return;
  }
  if (action === "volume_step") {
    const volEl = el("volume");
    const muteEl = el("mute");
    if (cmd.mute && muteEl) {
      const r = applySeraphVolume({ muted: true, persist: false });
      ackOk = r.ok;
      ackDetail = r.ok ? "volume:0% (silenciado · app SERAPH)" : (r.reason || "error");
    } else if (volEl) {
      const nextV = Math.max(0.05, Math.min(1.0, Number(volEl.value || 1) + Number(cmd.delta || -0.25)));
      const r = applySeraphVolume({ value: nextV, muted: false, persist: true });
      ackOk = r.ok;
      ackDetail = r.ok ? `volume:${r.percent}% (app SERAPH)` : (r.reason || "error");
    } else {
      ackOk = false;
      ackDetail = "volume_control_missing";
    }
    return;
  }
  if (action === "rotate_3d") {
    toggleSheet(null, false);
    setMode("lab");
    const simCtrl = lab.openSim3D?.();
    if (simCtrl?.applyManualRotation) {
      simCtrl.applyManualRotation({ dYaw: Number(cmd.dYaw) || 0.4, dPitch: Number(cmd.dPitch) || 0 });
    }
    return;
  }
  if (action === "cad_open" && cmd.model) {
    toggleSheet(null, false);
    if (cmd.open_lab !== false) {
      labLockedForTurn = true;
      setMode("lab");
    }
    const cadCtrl = lab.openCadStudio?.(cmd.model);
    syncUniversalGestureContext({ mode: "lab", tab: "cad", objectId: cmd.model.model_id });
    ackOk = Boolean(cadCtrl);
    ackDetail = cmd.model.model_id || "cad";
    return;
  }
  if (action === "sci3d_load" && cmd.scene) {
    toggleSheet(null, false);
    const incomingId = String(cmd.scene.scene_id || "");
    const incomingRev = Number(cmd.revision || cmd.scene.revision || 1);
    const incomingReqId = String(cmd.request_id || cmd.scene.request_id || "");
    const expectedRev = cmd.expected_revision !== undefined && cmd.expected_revision !== null ? Number(cmd.expected_revision) : null;
    const isUndoRedo = Boolean(cmd.allow_rollback || /undo|redo/i.test(incomingReqId));
    const prevMeta = window.__SERAPH_LAST_SCI3D_META__;
    if (
      !isUndoRedo &&
      prevMeta &&
      prevMeta.scene_id === incomingId &&
      (incomingRev < prevMeta.revision || (expectedRev !== null && expectedRev < prevMeta.revision && incomingRev <= prevMeta.revision))
    ) {
      ackOk = false;
      ackDetail = `stale_revision:${incomingId}:rev${incomingRev}<rev${prevMeta.revision}`;
      return;
    }
    if (cmd.open_lab !== false) {
      labLockedForTurn = true;
      setMode("lab");
    }
    // Destino canónico = Simulación (`sim`) para 2D, 3D, geometrías y sistemas dinámicos;
    // Cálculo → Simulación 3D solo si se solicitó explícitamente `sim3d` o el usuario ya está en Cálculo 3D.
    const explicitTarget = String(cmd.target_module || "").toLowerCase().trim();
    const targetView = explicitTarget === "sim3d" || explicitTarget === "calculus"
      ? "sim3d"
      : (explicitTarget === "sim"
        ? "sim"
        : (lab.getActiveTab?.() === "calculus" && lab.getCalculusCtrl?.()?.getActiveDomain?.() === "sim3d" ? "sim3d" : "sim"));
    const simCtrl = lab.openUnified3D?.(targetView, cmd.scene, {
      preserveCamera: Boolean(cmd.preserve_camera),
      allowRollback: isUndoRedo,
    }) || lab.openSim3D?.();
    const ok = Boolean(simCtrl);
    let loadRes = { ok, status: String(cmd.edit_outcome || cmd.scene.edit_outcome || "effective_change") };
    if (ok) {
      const activeSceneNow = simCtrl?.getDynamicScene?.();
      if (!activeSceneNow || activeSceneNow.scene_id !== incomingId || Number(activeSceneNow.revision || 0) !== incomingRev) {
        const res = simCtrl.loadDynamicScene?.(cmd.scene, {
          preserveCamera: Boolean(cmd.preserve_camera),
          allowRollback: isUndoRedo,
        });
        if (res && typeof res === "object") loadRes = res;
      }
    }
    if (loadRes.status === "stale_revision") {
      ackOk = false;
      ackDetail = `stale_revision:${incomingId}:rev${incomingRev}`;
      return;
    }
    window.__SERAPH_LAST_SCI3D_META__ = {
      scene_id: incomingId,
      revision: incomingRev,
      request_id: incomingReqId,
      status: loadRes.status,
    };
    if (targetView === "sim") {
      syncUniversalGestureContext({ mode: "lab", tab: "sim", objectId: cmd.scene.scene_id });
    } else {
      syncUniversalGestureContext({ mode: "lab", tab: "calculus", calcDomain: "sim3d", objectId: cmd.scene.scene_id });
    }
    // Confirmar SOLO después del primer frame renderizado de la revisión aplicada
    const frameMeta = ok && simCtrl?.waitNextRenderedFrame
      ? await simCtrl.waitNextRenderedFrame(incomingId, incomingRev, { timeoutMs: 1400 })
      : { rendered: false, frame_number: 0 };
    const displayed = simCtrl?.getDynamicScene?.();
    ackOk = ok && loadRes.ok !== false && frameMeta?.rendered === true && simCtrl.isCanvasMounted?.()
      && lab.getActiveTab?.() === (targetView === "sim" ? "sim" : "calculus")
      && displayed?.scene_id === incomingId && Number(displayed?.revision || 1) === incomingRev
      && frameMeta.scene_id === incomingId && Number(frameMeta.revision) === incomingRev;
    if (ackOk && cmd.verify_motion) {
      ackOk = Boolean(await simCtrl.checkParticleMotion?.({reveal: Boolean(cmd.reveal_particle)}));
      if (!ackOk) {
        ackDetail = "particle_not_confirmed:" + incomingId + ":rev" + incomingRev;
        return;
      }
    }
    const frameTag = !simCtrl?.isCanvasMounted?.() ? "canvas_detached" : frameMeta?.rendered ? `frame${frameMeta.frame_number}` : (frameMeta?.reason || "no_frame");
    ackDetail = `${loadRes.status || "effective_change"}:${incomingId || "sci3d"}:rev${incomingRev}:${targetView}:${frameTag}`;
    return;
  }
  if (action === "sci3d_representation") {
    const simCtrl = lab.getActive3DStageCtrl?.() || window.__SERAPH_UNIFIED_3D__ || lab.openSim3D?.();
    const prevMode = simCtrl?.getRepresentationMode?.() || "solid";
    const applied = simCtrl?.changeRepresentation?.(cmd.mode || "solid", { syncBackend: false });
    const outcome = cmd.edit_outcome || (applied === prevMode ? "no_op" : "effective_change");
    const frameMeta = simCtrl?.waitNextRenderedFrame
      ? await simCtrl.waitNextRenderedFrame(cmd.scene_id || "", Number(cmd.revision || 0), { timeoutMs: 450 })
      : { rendered: false, frame_number: 0 };
    ackOk = Boolean(applied);
    ackDetail = `${outcome}:representation:${applied || "unknown"}:${frameMeta?.rendered ? `frame${frameMeta.frame_number}` : "no_frame"}`;
    return;
  }
  if (action === "sci3d_camera") {
    const simCtrl = lab.getActive3DStageCtrl?.() || window.__SERAPH_UNIFIED_3D__ || lab.openSim3D?.();
    ackOk = Boolean(simCtrl?.setCamera?.(cmd.camera || cmd));
    ackDetail = ackOk ? "camera_updated" : "camera_update_failed";
    return;
  }
  if (action === "lesson_video") {
    const current = lab.getLesson?.();
    ackOk = Boolean(current && current.id === cmd.scene_id && await current.showFilm(cmd.url));
    ackDetail = ackOk ? "manim_playing" : "movie_not_shown";
    return;
  }
  if (action === "lesson_time" || action === "sci3d_set_time") {
    const stored = lab.getActiveSimulation?.();
    const spatial = lab.getStored3DScene?.();
    if (action === "lesson_time" && stored?.kind === "lesson_motion" && stored.id === cmd.scene_id) {
      labLockedForTurn = true;
      if (getMode() !== "lab") setMode("lab");
      if (!lab.getLesson?.()) lab.setSimulation(stored);
    } else if (action === "sci3d_set_time" && spatial && spatial.scene_id === cmd.scene_id && spatial.revision === cmd.revision) {
      labLockedForTurn = true;
      if (getMode() !== "lab") setMode("lab");
      if (!lab.getActive3DStageCtrl?.()?.isCanvasMounted?.()) lab.openUnified3D("sim",spatial,{preserveCamera:true});
    }
    const lesson = lab.getLesson?.();
    if (lesson && (!cmd.scene_id || cmd.scene_id === lesson.id)) {
      const t = cmd.relative ? cmd.t * lesson.duration / 100 : cmd.t;
      ackOk = Boolean(await lesson.setTime(t,cmd.playing)) && lesson.state().visible;
      ackDetail = ackOk ? JSON.stringify(lesson.state()) : "lesson_time_rejected";
      return;
    }
    const ctrl = lab.getActive3DStageCtrl?.();
    const scene = ctrl?.getDynamicScene?.(), tl = scene?.timeline;
    const matches = ctrl?.isCanvasMounted?.() && tl?.enabled &&
      (!cmd.scene_id || scene.scene_id === cmd.scene_id) && (!cmd.revision || scene.revision === cmd.revision);
    const t = cmd.relative ? tl?.t_min+(tl?.t_max-tl?.t_min)*cmd.t/100 : cmd.t;
    ackOk = false;
    ackDetail = "no_matching_timeline";
    if (matches && (t == null || (Number.isFinite(t) && t >= tl.t_min && t <= tl.t_max))) {
      const before = ctrl.getSceneTime();
      const target = t ?? before.t;
      if (!ctrl.setSceneTime(target, cmd.playing)) return;
      const frame = await ctrl.waitNextRenderedFrame(scene.scene_id, scene.revision, {timeoutMs:1800});
      const after = ctrl.getSceneTime();
      ackOk = ctrl.isCanvasMounted() && frame.rendered === true && frame.scene_id === scene.scene_id
        && frame.revision === scene.revision && (cmd.playing == null || after.playing === cmd.playing)
        && (after.playing || Math.abs(after.t-target)<.001);
      ackDetail = ackOk ? JSON.stringify(after) : "time_not_confirmed";
    }
    return;
  }
  if (action === "open_lab_module") {
    toggleSheet(null, false);
    labLockedForTurn = true;
    setMode("lab");
    const mod = String(cmd.module || "sim3d");
    const res = lab.openModule?.(mod);
    ackOk = Boolean(res);
    ackDetail = `module:${mod}`;
    return;
  }
  if (action === "settings_apply") {
    const setting = String(cmd.setting || "");
    if (setting === "camera") {
      const wantOn = Boolean(cmd.value);
      try {
        if (wantOn) {
          const opened = cameraControl.isActive() ? true : await cameraControl.open();
          ackOk = Boolean(opened && cameraControl.isActive());
          ackDetail = ackOk ? "camera_on" : "camera_permission_or_device_denied";
        } else {
          cameraControl.off("Cámara apagada por comando.");
          ackOk = !cameraControl.isActive();
          ackDetail = ackOk ? "camera_off" : "camera_still_active";
        }
      } catch (err) {
        ackOk = false;
        ackDetail = String(err?.message || "camera_error");
      }
      return;
    }
    if (setting === "mic") {
      const wantOn = Boolean(cmd.value);
      try {
        if (wantOn) {
          const okMic = stream ? true : await openMic();
          ackOk = Boolean(okMic && stream);
          ackDetail = ackOk ? "mic_on" : "mic_permission_or_device_denied";
        } else {
          releaseMic();
          ackOk = !stream;
          ackDetail = ackOk ? "mic_off" : "mic_still_active";
        }
      } catch (err) {
        ackOk = false;
        ackDetail = String(err?.message || "mic_error");
      }
      return;
    }
    if (setting === "gestures") {
      const wantOn = Boolean(cmd.value);
      if (gestureManager) {
        const res = await gestureManager.setUniversalEnabled(wantOn, { openCameraIfNeeded: wantOn });
        const actualOn = Boolean(res?.universalEnabled);
        if (wantOn) {
          const camReady = Boolean(cameraControl?.isActive?.());
          ackOk = actualOn && camReady;
          ackDetail = ackOk ? "gestures_on" : (camReady ? "gestures_enable_failed" : "camera_inactive_for_gestures");
        } else {
          ackOk = !actualOn;
          ackDetail = ackOk ? "gestures_off" : "gestures_still_on";
        }
      } else {
        ackOk = false;
        ackDetail = "gesture_manager_unavailable";
      }
      return;
    }
    if (setting === "gesture_params" && cmd.value && typeof cmd.value === "object") {
      const cfg = { ...cmd.value };
      if (cfg.sensitivity_delta !== undefined) {
        const cur = Number(globalReflexCtrl?.getConfig?.()?.sensitivity ?? 1.0);
        cfg.sensitivity = Math.max(0.3, Math.min(2.5, Number((cur + Number(cfg.sensitivity_delta)).toFixed(2))));
        delete cfg.sensitivity_delta;
      }
      const s3d = lab.getActive3DStageCtrl?.() || window.__SERAPH_UNIFIED_3D__ || window.__SERAPH_SIM3D__;
      if (s3d?.configureGestures) {
        s3d.configureGestures(cfg);
      } else {
        globalReflexCtrl?.configure?.(cfg);
      }
      const applied = globalReflexCtrl?.getConfig?.() || {};
      const verified = Object.entries(cfg).every(([k, v]) => applied[k] === undefined || Math.abs(Number(applied[k]) - Number(v)) < 0.02);
      ackOk = verified;
      ackDetail = JSON.stringify({ applied: { sensitivity: applied.sensitivity, smoothing: applied.smoothing, deadzone: applied.deadzone } });
      return;
    }
    if (setting === "teaching_mode") {
      const wantOn = Boolean(cmd.value);
      setTeachingMode(wantOn, { switchToLab: wantOn, notifyServer: false });
      ackOk = Boolean(teachingModeActive) === wantOn;
      ackDetail = `teaching_mode:${teachingModeActive}`;
      return;
    }
    if (setting === "animations") {
      const paused = Boolean(cmd.paused);
      const s3d = lab.getActive3DStageCtrl?.() || window.__SERAPH_UNIFIED_3D__ || window.__SERAPH_SIM3D__;
      if (paused) {
        lab.pauseAllAnimations?.();
        s3d?.setAnimationPaused?.(true);
      } else {
        s3d?.setAnimationPaused?.(false);
        lab.getCalculusCtrl?.()?.getMathStudioCtrl?.()?.playback?.("play");
      }
      ackOk = true;
      ackDetail = paused ? "animations_paused" : "animations_resumed";
      return;
    }
    if (setting === "volume") {
      const wantMuted = cmd.muted === true;
      const v = wantMuted ? null : Math.max(0, Math.min(1, Number(cmd.value ?? 1.0)));
      const r = applySeraphVolume({ value: v, muted: wantMuted, persist: !wantMuted });
      ackOk = Boolean(r.ok);
      ackDetail = r.ok
        ? `volume:${r.percent}%|muted:${r.muted}|scope:seraph_app`
        : (r.reason || "volume_apply_failed");
      return;
    }
    if (setting === "auto_duck") {
      const enabled = Boolean(cmd.value);
      if (el("auto-duck-toggle")) el("auto-duck-toggle").checked = enabled;
      output.setAutoDuckEnabled?.(enabled);
      try { localStorage.setItem("seraph.autoDuck", enabled ? "1" : "0"); } catch {}
      ackOk = true;
      ackDetail = `auto_duck:${enabled}`;
      return;
    }
    if (setting === "silent_listening" || setting === "conference_mode") {
      if (cmd.conference && typeof cmd.conference === "object") {
        renderConferenceState(cmd.conference);
      } else if (setting === "silent_listening") {
        renderConferenceState({ silent_listening: Boolean(cmd.value) });
      } else if (cmd.value && typeof cmd.value === "object") {
        renderConferenceState(cmd.value);
      }
      ackOk = true;
      ackDetail = `${setting}:${Boolean(cmd.value)}`;
      return;
    }
    ackOk = false;
    ackDetail = `unknown_setting:${setting}`;
    return;
  }
  if (action === "hologram_open") {
    window.open("/hologram", "seraph_hologram_output", "width=1080,height=760,menubar=no,toolbar=no,location=no,status=no");
    setTimeout(() => {
      window.__SERAPH_SIM3D__?.broadcastHologramSync?.("scene");
      window.__SERAPH_CAD__?.broadcastHologramSync?.("scene");
    }, 450);
    ackOk = true;
    ackDetail = "hologram_opened";
    return;
  }
  if (action === "geogebra_eval" && cmd.batch) {
    try {
      const ch = typeof BroadcastChannel !== "undefined" ? new BroadcastChannel("seraph-geogebra-3d") : null;
      if (cmd.open_window !== false) {
        window.open("/geogebra-3d", "seraph_geogebra_3d", "width=1120,height=740");
      }
      setTimeout(() => {
        try { ch?.postMessage({ type: "geogebra_eval", batch: cmd.batch }); ch?.close(); } catch {}
      }, 650);
      ackOk = true;
      ackDetail = `geogebra:${(cmd.batch.commands || []).length}_cmds`;
    } catch (err) {
      ackOk = false;
      ackDetail = String(err?.message || "geogebra_error");
    }
    return;
  }
  if (action === "math_studio_open" && cmd.payload) {
    toggleSheet(null, false);
    if (cmd.open_lab !== false) {
      labLockedForTurn = true;
      setMode("lab");
    }
    const msCtrl = lab.openMathStudio?.(cmd.payload, {
      request_id: cmd.request_id || cmd.payload?.request_id || "",
      preserve_time: Boolean(cmd.preserve_time),
      morph: Boolean(cmd.morph),
      auto_play: cmd.auto_play !== false,
      start_time: cmd.start_time ?? null,
      seek_to_new_action: Boolean(cmd.seek_to_new_action),
    });
    ackOk = Boolean(msCtrl);
    ackDetail = cmd.payload?.scene_id || "math_studio";
    return;
  }
  if (action === "math_studio_timeline") {
    const res = lab.controlMathTimeline?.(cmd);
    ackOk = res?.ok !== false;
    ackDetail = cmd.command || "timeline";
    return;
  }
  if (action === "math_studio_narrate_sync") {
    toggleSheet(null, false);
    labLockedForTurn = true;
    setMode("lab");
    const msCtrl = lab.getMathStudioCtrl?.() || lab.openMathStudio?.(null, { request_id: cmd.request_id || "" });
    if (cmd.phase === "prepare" && cmd.t_start !== undefined) {
      msCtrl?.syncNarrationHold?.(Number(cmd.t_start) || 0);
    } else if (cmd.phase === "clear") {
      msCtrl?.clearNarrationSync?.();
    }
    ackOk = Boolean(msCtrl);
    ackDetail = cmd.phase || "narrate_sync";
    return;
  }
  if (action === "chronos_update" && cmd.chronos) {
    chronosCtrl.applyServerState(cmd.chronos);
    ackOk = true;
    ackDetail = `${cmd.chronos.state}:${cmd.chronos.view_mode}`;
    return;
  }
  if (action === "math_studio_step") {
    const msCtrl = lab.getCalculusCtrl?.()?.getMathStudioCtrl?.();
    if (msCtrl) {
      msCtrl.step(cmd.delta, cmd.step_index);
    } else {
      book.stepByDelta?.(Number(cmd.delta) || 1);
    }
    return;
  }
  if (action === "math_studio_playback") {
    lab.getCalculusCtrl?.()?.getMathStudioCtrl?.()?.playback?.(cmd.command || "play");
    return;
  }
  if (action === "math_studio_param") {
    await lab.getCalculusCtrl?.()?.getMathStudioCtrl?.()?.updateParameter?.(cmd.name, cmd.value);
    return;
  }
  if (action === "math_studio_highlight") {
    lab.getCalculusCtrl?.()?.getMathStudioCtrl?.()?.highlightElement?.(cmd.element_id);
    return;
  }
  if (action === "math_studio_equation") {
    lab.getCalculusCtrl?.()?.getMathStudioCtrl?.()?.setEquationVisible?.(cmd.visible !== false, cmd.expression || "");
    return;
  }
  if (action === "math_studio_viewport") {
    if (cmd.zoom) lab.getCalculusCtrl?.()?.zoomRelative?.(cmd.zoom);
    return;
  }
  if (action === "teaching_mode") {
    setTeachingMode(cmd.enabled !== false, { switchToLab: cmd.enabled !== false, notifyServer: false });
    return;
  }
  if (action === "gesture_control") {
    const want = cmd.enabled !== false;
    toggleSheet(null, false);
    if (want) {
      setMode("lab");
      const simCtrl = lab.openSim3D?.();
      if (simCtrl) void simCtrl.setGestureEnabled(true);
    } else {
      const simCtrl = lab.getCalculusCtrl?.()?.getSim3DCtrl?.();
      if (simCtrl) void simCtrl.setGestureEnabled(false);
    }
    return;
  }
  if (action === "reset_3d_orientation") {
    const simCtrl = lab.getCalculusCtrl?.()?.getSim3DCtrl?.();
    if (simCtrl) simCtrl.resetOrientation();
    return;
  }
  if (action === "mode") {
    if (cmd.mode !== "lab" && teachingModeActive) {
      setTeachingMode(false, { switchToLab: false, notifyServer: true });
    }
    toggleSheet(null, false);
    if (cmd.mode !== "lab" && getMode() === "lab") lab.leaveLabView();
    if (cmd.mode === "lab") {
      const card = book.getActiveCard();
      const eq = cmd.focus === "equation" && card?.equations?.length ? card.equations[0] : null;
      setMode("lab");
      lab.enterLabView({ card, focusedEquation: eq });
    } else if (cmd.mode === "memory") {
      setMode("memory");
      if (cmd.open_latest) {
        const latest = await book.openLatestSaved();
        if (latest) setMode("pedagogy");
      } else {
        void refreshMemoryAll();
      }
    } else {
      setMode(cmd.mode || "entity");
    }
    return;
  }
  if (action === "open_sheet" && cmd.sheet) {
    toggleSheet(cmd.sheet, true);
    if (cmd.sheet === "settings") void refreshFullDiagnostics();
    return;
  }
  if (action === "open_image_import") {
    toggleSheet("images", true);
    return;
  }
  if (action === "focus_step" && typeof cmd.step_index === "number") {
    toggleSheet(null, false);
    setMode("pedagogy");
    book.focusStepIndex(cmd.step_index);
    return;
  }
  if (action === "pause_explanation") {
    silence();
    showSystemToast("Explicación detenida. Decí «Continúa desde donde quedamos» para reanudar.", "info");
    return;
  }
  if (action === "resume_explanation") {
    toggleSheet(null, false);
    setMode("pedagogy");
    if (typeof cmd.step_index === "number") book.focusStepIndex(cmd.step_index);
    return;
  }
  if (action === "save_card") {
    if (cmd.saved) {
      showSystemToast("Tarjeta guardada en Memoria.", "info");
      void book.loadSavedCards();
    }
    return;
  }
  if (action === "show_card" && cmd.card) {
    book.setCard(cmd.card);
    setMode("pedagogy");
    return;
  }
  if (action === "clear_cards" || action === "clear_workspace") {
    book.clearCards();
    if (getMode() === "pedagogy") setMode("entity");
    showSystemToast("Espacio de tarjetas limpiado.", "info");
    return;
  }
  if (action === "card_expand") {
    book.setExpanded(cmd.expanded !== false);
    setMode("pedagogy");
    return;
  }
  if (action === "repeat_card") {
    const c = book.getActiveCard();
    if (c && ready) {
      const idx = typeof cmd.step_number === "number" ? cmd.step_number - 1 : book.getStepIndex();
      const step = c.steps?.[Math.max(0, Math.min(idx, (c.steps?.length || 1) - 1))];
      await unlockAudio();
      control("replay", { response_id: c.id, step_id: step?.id || null, detailed: el("detail-reading").checked });
    }
    return;
  }
  if (action === "simulation_loaded" && cmd.simulation) {
    toggleSheet(null, false);
    lab.setSimulation(cmd.simulation);
    if (cmd.open_lab !== false) { labLockedForTurn = true; setMode("lab"); }
    const expectedTab = ["fluid_circuit_1d", "fluid_navier_stokes_2d"].includes(cmd.simulation.kind) ? "fluids" : "sim";
    await new Promise((resolve) => requestAnimationFrame(resolve));
    const st = lab.getSimulationStatus?.() || {};
    const expectedVer = Number(cmd.expected_revision || cmd.simulation.version || 0);
    const tabOk = lab.getActiveTab?.() === expectedTab;
    const revOk = !expectedVer || Number(st.version || 0) === expectedVer;
    const visualOk = Boolean(st.renderedVisual || expectedTab === "fluids" || cmd.simulation.kind === "lesson_motion");
    const sameArtifact = st.id === cmd.simulation.id && st.kind === cmd.simulation.kind;
    ackOk = Boolean(tabOk && revOk && visualOk && (expectedTab === "fluids" || (sameArtifact && st.visible)));
    if (cmd.simulation.kind === "lesson_motion") {
      const mounted = lab.getLesson?.();
      ackOk = Boolean(tabOk && mounted && mounted.id === cmd.simulation.id && mounted.paint() && mounted.state().visible);
      ackDetail = ackOk ? `drawn:${mounted.id}:rev${expectedVer || 1}` : "motion_not_drawn";
    } else if (cmd.simulation.kind === "fourier_generative") {
      const pb = st.playback || {};
      const framesOk = Number(pb.framesCount || st.framesCount || 0) > 0 && Boolean(pb.renderedSvg || st.renderedVisual);
      ackOk = Boolean(ackOk && framesOk);
      ackDetail = ackOk
        ? `fourier:${st.id}:rev${st.version}:k${pb.kModes ?? st.domParams?.K_modes ?? ""}:frames${pb.framesCount || st.framesCount}:sweep${pb.sweepActive ? 1 : 0}`
        : `fourier_unconfirmed:tab=${tabOk}:rev=${st.version}/${expectedVer}:frames=${pb.framesCount || 0}`;
    } else {
      ackDetail = ackOk ? `${expectedTab}:${st.id || cmd.simulation.id || ""}:rev${st.version || 1}` : `sim_unconfirmed:tab=${tabOk}:rev=${revOk}:vis=${visualOk}`;
    }
    return;
  }
  if (action === "simulation_cleared") {
    lab.clearSimulation();
    showSystemToast("Laboratorio limpiado.", "info");
    return;
  }
  if (action === "simulation_state") {
    lab.setRunning(cmd.running !== false);
    return;
  }
  if (action === "fluid_loaded") {
    toggleSheet(null, false);
    lab.setFluidView(cmd.mode || "1d", {
      simulation: cmd.simulation,
      fluid_1d: cmd.fluid_1d,
      previous_1d: cmd.previous_1d,
      fluid_2d: cmd.fluid_2d,
    });
    if (cmd.open_lab !== false) setMode("lab");
    setExpression({ intent: "curiosidad", intensity: 0.75, gazeTarget: "lab" });
    return;
  }
  if (action === "fluid_highlight" && Array.isArray(cmd.components)) {
    lab.highlightFluidComponents(cmd.components);
    return;
  }
  if (action === "calculus_update" && cmd.payload) {
    toggleSheet(null, false);
    lab.setCalculusView(cmd.payload);
    if (cmd.open_lab !== false) { labLockedForTurn = true; setMode("lab"); }
    setExpression({ intent: "curiosidad", intensity: 0.72, gazeTarget: "lab" });
    return;
  }
  if (action === "astro_view" && cmd.data) {
    toggleSheet(null, false);
    lab.setAstroView(cmd.view || "resolve", cmd.data);
    if (cmd.open_lab !== false) { labLockedForTurn = true; setMode("lab"); }
    setExpression({ intent: "curiosidad", intensity: 0.72, gazeTarget: "lab" });
    return;
  }
  if (action === "aladin_command") {
    toggleSheet(null, false);
    labLockedForTurn = true;
    setMode("lab");
    const navRes = await lab.runAladinCommand(cmd);
    if (navRes && navRes.ok === false && !navRes.superseded) {
      ackOk = false;
      ackDetail = navRes.error || "aladin_nav_failed";
    } else if (navRes?.confirmed_hms_dms) {
      ackDetail = navRes.confirmed_hms_dms;
    }
    setExpression({ intent: "curiosidad", intensity: 0.7, gazeTarget: "lab" });
    return;
  }
  if (action === "astro_capture_view") {
    toggleSheet(null, false);
    setMode("lab");
    const cap = await lab.captureObservatoryView?.();
    ackOk = Boolean(cap?.ok);
    ackDetail = cap?.ok
      ? `AR ${Number(cap.center?.ra_deg).toFixed(4)}°, Dec ${Number(cap.center?.dec_deg).toFixed(4)}° · FoV ${Number(cap.fov_deg).toFixed(3)}°`
      : (cap?.error || "aladin_not_ready");
    return;
  }
  if (action === "astro_analyze_pointer") {
    toggleSheet(null, false);
    setMode("lab");
    const res = await lab.analyzeSelectedRegion?.(cmd.question || "Analiza la región celeste que estoy señalando.");
    ackOk = Boolean(res?.ok);
    ackDetail = res?.ok
      ? (res.catalog_identification?.summary || `Región analizada en ${res.coordinates?.hms_dms || "ICRS"}.`).slice(0, 260)
      : (res?.error || "astro_analyze_failed");
    setExpression({ intent: "curiosidad", intensity: 0.78, gazeTarget: "lab" });
    return;
  }
  if (action === "expression_cue" && cmd.cue) {
    setExpression(cmd.cue);
    return;
  }
  if (action === "download_astro_report" && cmd.content) {
    try {
      const blob = new Blob([cmd.content], { type: cmd.media_type || "text/plain;charset=utf-8" });
      const a = document.createElement("a");
      a.href = URL.createObjectURL(blob);
      a.download = cmd.filename || "seraph_observatory_report.md";
      a.click();
      setTimeout(() => URL.revokeObjectURL(a.href), 1500);
      showSystemToast(`Informe exportado: ${a.download}`, "info");
    } catch (err) {
      showSystemToast(`No se pudo descargar el informe: ${err?.message || err}`, "warn");
    }
    return;
  }
  if (action === "web_panel" && cmd.data) {
    toggleSheet(null, false);
    lab.setWebView(cmd.view || "search", cmd.data);
    if (cmd.open_lab !== false) setMode("lab");
    setExpression({ intent: "curiosidad", intensity: 0.68, gazeTarget: "lab" });
    return;
  }
  if (action === "appearance_update" && cmd.appearance) {
    applyAppearance(cmd.appearance);
    if (cmd.appearance.quality && el("graphics-profile")) el("graphics-profile").value = cmd.appearance.quality;
    if (cmd.appearance.ring_count && el("rings-count")) el("rings-count").value = String(cmd.appearance.ring_count);
    if (cmd.appearance.rotation_speed !== undefined && el("rings-speed")) el("rings-speed").value = String(cmd.appearance.rotation_speed);
    if (cmd.appearance.glow !== undefined && el("rings-intensity")) el("rings-intensity").value = String(cmd.appearance.glow);
    return;
  }
  if (action === "expand_equation") {
    const card = book.getActiveCard();
    const visEq = book.getVisibleEquationContext();
    const eqObj = card?.equations?.find((e) => e.id === visEq?.eq_id) || card?.equations?.[0] || null;
    if (eqObj) {
      toggleSheet(null, false);
      lab.render({ card, focusedEquation: eqObj });
      setMode("lab");
    } else {
      showSystemToast("No hay una ecuación visible para ampliar en este momento.", "info");
    }
    return;
  }
  if (action === "stop_audio") {
    silence();
    idle();
    return;
  }
  if (action === "animation_config") {
    configureGraphics({
      profile: cmd.profile,
      ringCount: cmd.ringCount,
      speedMultiplier: cmd.speedMultiplier,
      intensityMultiplier: cmd.intensityMultiplier,
    });
    if (cmd.profile && el("graphics-profile")) el("graphics-profile").value = cmd.profile;
    if (cmd.ringCount && el("rings-count")) el("rings-count").value = String(cmd.ringCount);
    if (cmd.speedMultiplier !== undefined && el("rings-speed")) el("rings-speed").value = String(cmd.speedMultiplier);
    if (cmd.intensityMultiplier !== undefined && el("rings-intensity")) el("rings-intensity").value = String(cmd.intensityMultiplier);
    return;
  }
  if (action === "audio_config" && cmd.volume !== undefined) {
    const r = applySeraphVolume({ value: Number(cmd.volume), muted: false, persist: true });
    ackOk = r.ok;
    ackDetail = r.ok ? `volume:${r.percent}% (app SERAPH)` : "error";
    return;
  }
  if (action === "conversation_created") {
    const feed = el("feed");
    if (feed) feed.replaceChildren();
    book.clearCards();
    showSystemToast(`Nueva conversación: «${cmd.conversation?.title || "Sin título"}».`, "info");
    void loadConversations();
    return;
  }
  if (action === "open_conversation" && cmd.conversation) {
    renderConversationInHistory(cmd.conversation);
    setMode("memory");
    activateMemoryTab("history");
    showSystemToast(`Conversación abierta: «${cmd.conversation.title}».`, "info");
    return;
  }
  if (action === "open_camera") {
    toggleSheet("camera", true);
    const camBtn = el("cam");
    if (camBtn && camBtn.textContent.includes("Encender")) camBtn.click();
    return;
  }
  if (action === "capture_frame_only") {
    const snap = await cameraControl.captureFreshFrame();
    ackOk = Boolean(snap?.ok);
    ackDetail = snap?.ok ? `${snap.width}x${snap.height}` : (snap?.code || "camera_off");
    return;
  }
  if (action === "capture_and_analyze") {
    void runLiveVisionQuery(cmd.question || "¿Qué ves ahora?", { speak: Boolean(el("read")?.checked) });
    return;
  }
  } catch (err) {
    ackOk = false;
    ackDetail = err?.message || "error";
  } finally {
    if (ackId) sendUiAck(ackId, ackOk, ackDetail);
  }
}

// ---------- WebSocket principal ----------
function releaseMic() {
  micReady = false;
  micSpeechActive = false;
  if (inputNode) { inputNode.port.onmessage = null; inputNode.disconnect(); inputNode = null; }
  stream?.getTracks().forEach((track) => track.stop());
  stream = null;
  inputCtx?.close().catch(() => {});
  inputCtx = null;
  el("mic").classList.remove("recording");
  el("mic").setAttribute("aria-pressed", "false");
}

const _seenWsEventKeys = new Set();
function _dedupWsEvent(key) {
  if (!key) return false;
  if (_seenWsEventKeys.has(key)) return true;
  _seenWsEventKeys.add(key);
  if (_seenWsEventKeys.size > 600) _seenWsEventKeys.clear();
  return false;
}

function connect() {
  socket = new WebSocket((location.protocol === "https:" ? "wss://" : "ws://") + location.host + "/ws");
  socket.onmessage = ({ data }) => {
    const m = JSON.parse(data);
    if (m.type === "ready") {
      ready = true; seq = gen = 0;
      el("connection").textContent = "Conectado";
      el("led").className = "on";
      el("send").disabled = el("mic").disabled = false;
      notice("");
      idle();
      el("detail-reading").onchange();
      // Re-sincronizar estado del visor astronómico y fluidos de ESTA pestaña al reconectar
      const snap = lab.getAstroViewportSnapshot?.();
      if (snap) socket.send(JSON.stringify({ type: "astro_state_sync", state: snap }));
      const fsnap = lab.getFluidStateSnapshot?.();
      if (fsnap) socket.send(JSON.stringify({ type: "fluid_state_sync", state: fsnap }));
      const csnap = lab.getCalculusStateSnapshot?.();
      if (csnap) socket.send(JSON.stringify({ type: "calculus_state_sync", state: csnap }));
      if (chronosCtrl.isActive()) {
        socket.send(JSON.stringify({ type: "chronos_action", action: "sync", snapshot: chronosCtrl.getSnapshot() }));
      }
      const savedSil = Number(localStorage.getItem("seraph.silenceSecs") || el("silence-timeout")?.value || 4.0);
      if (Number.isFinite(savedSil)) {
        socket.send(JSON.stringify({ type: "set_silence_timeout", seconds: savedSil }));
      }
      pushSensorStatus({});
      if (wantsMic && reconnectMic) void openMic();
      return;
    }
    if (m.type === "cognitive_status" && m.cognitive) {
      updateCognitivePill(m.cognitive);
      return;
    }
    if (m.type === "voice_status" && m.active_provider) {
      updateVoicePill(m.active_provider);
      return;
    }
    if (m.type === "mic_speech") {
      micSpeechActive = Boolean(m.active);
      if (micSpeechActive && output.pending() && output.isAutoDuckEnabled?.()) {
        output.duck?.(0.28, 60, { maxHoldMs: 1400 });
      } else if (!micSpeechActive && output.isDucked?.()) {
        output.unduck?.(110);
      }
      if (micReady) el("mic-status").textContent = micSpeechActive ? "Recibiendo voz…" : "";
      return;
    }
    if (m.type === "system_notice") {
      showSystemToast(m.message || "", m.level || "info");
      return;
    }
    const taskPayload = m.task_status || m.plan;
    if (m.type === "task_status" && taskPayload) {
      const subs = taskPayload.subtasks || [];
      const doneN = subs.filter((s) => s.status === "COMPLETED").length;
      const cur = subs.find((s) => ["RUNNING", "WAITING_FOR_TOOL", "PROCESSING", "VALIDATING", "INTERPRETING"].includes(s.status));
      if (cur) {
        setSubtitle(`Ejecutando (${doneN}/${subs.length}): ${cur.title}…`);
      } else if ((taskPayload.status === "COMPLETED" || taskPayload.status === "PARTIAL_COMPLETED") && subs.length > 1) {
        showSystemToast(`Plan científico completado (${doneN}/${subs.length} subtareas).`, "info");
      }
      return;
    }
    if (m.type === "subsystem_state") {
      if (m.subsystems) renderSubsystemBadges(m.subsystems);
      if (m.tasks) renderTasksPanel(m.tasks);
      if (m.conference) renderConferenceState(m.conference);
      return;
    }
    if (m.type === "conference_status" || m.type === "conference_result_ready") {
      if (m.conference) renderConferenceState(m.conference);
      return;
    }
    if (m.type === "task_update" || m.type === "task_action_result") {
      if (m.tasks) renderTasksPanel(m.tasks);
      if (m.subsystems) renderSubsystemBadges(m.subsystems);
      const panel = el("seraph-tasks-panel");
      if (panel && m.task && ["RUNNING", "VERIFYING", "FAILED"].includes(m.task.state)) {
        panel.hidden = false;
        el("pill-tasks")?.setAttribute("aria-expanded", "true");
      }
      return;
    }
    if (m.type === "transcript_partial") {
      const bar = el("dictation-bar");
      const prev = el("dictation-preview");
      if (bar) bar.hidden = false;
      if (prev && m.full_text) prev.textContent = `Dictado acumulado: ${m.full_text.slice(-140)}`;
      return;
    }
    if (m.type === "dictation_mode_updated") {
      dictationModeOn = Boolean(m.enabled);
      el("btn-dictation-toggle")?.setAttribute("aria-pressed", String(dictationModeOn));
      if (el("dictation-bar")) el("dictation-bar").hidden = !dictationModeOn;
      return;
    }
    if (m.type === "proactive_event" && m.event) {
      showSystemToast(m.event.message || m.event.title || "Evento de SERAPH", "info");
      if (m.event.message) setSubtitle(m.event.message);
      return;
    }
    if (m.seq < seq || m.gen < gen) return;
    if (m.type === "reset") {
      labLockedForTurn = false;
      activeVisionRunId++;
      silence();
      hideSubtitleImmediately();
      activeInterventionId = m.turn || m.request_id || `gen-${m.gen}`;
      hasAudioInIntervention = false;
      setLifecycle("procesamiento");
      book.reset();
      gen = m.gen;
      busy = true;
      el("stop").hidden = false;
      el("stop").disabled = false;
      notice("");
      infoBanner("");
    }
    if (m.type === "mic_ready") { micReady = true; setLifecycle("escucha"); }
    if (m.type === "state") {
      statusText(m.value, m.visual_state);
      if (micReady && !micSpeechActive) {
        el("mic-status").textContent = m.value === "escuchando"
          ? (dictationModeOn ? "Dictado científico…" : "Escuchando…") : "";
      }
      if (m.value === "procesando" || m.value === "procesamiento") setLifecycle("procesamiento");
      else if (m.value === "escuchando" || m.value === "escucha") setLifecycle("escucha");
      if (m.value === "listo" || m.value === "reposo" || m.value === "escuchando") {
        busy = false;
        el("stop").hidden = !output.pending();
        el("stop").disabled = !output.pending();
      }
    }
    if (m.type === "transcript") addUserMessage(m.text);
    if (m.type === "subtitle") {
      lastSpokenFallbackText = m.text || "";
      const textOnly = !el("read")?.checked;
      if (!subtitleDrivenByAudio) {
        const pages = paginateVisualSubtitle(m.text || "");
        setSubtitle(pages[0] || "", { textOnly, interventionId: activeInterventionId });
        if (!textOnly && !output.pending() && !busy) scheduleSubtitleFadeOut(activeInterventionId);
      }
    }
    if (m.type === "tool_result" && m.summary) {
      if (_dedupWsEvent(`tool_result:${m.turn || ""}:${(m.summary || "").slice(0, 80)}`)) return;
      const box = document.createElement("article");
      box.className = "message assistant";
      const who = document.createElement("div");
      who.className = "who";
      who.textContent = "SERAPH";
      const body = document.createElement("div");
      body.className = "history-rich-content";
      body.textContent = m.summary;
      box.append(who, body);
      el("feed")?.prepend(box);
    }
    if (m.type === "ui_command") void handleUiCommand(m);
    if (m.type === "block") {
      if (_dedupWsEvent(`block:${m.response_id || m.turn}:${m.step?.id || ""}`)) return;
      book.block(m);
      if (!subtitleDrivenByAudio && !el("read")?.checked && m.step?.brief) {
        lastSpokenFallbackText = m.step.brief;
        const pages = paginateVisualSubtitle(m.step.brief);
        setSubtitle(pages[0] || "", { textOnly: true, interventionId: activeInterventionId });
      }
    }
    if (m.type === "answer" && m.card) {
      if (_dedupWsEvent(`answer:${m.card.id || m.turn}`)) return;
      if (m.visual_state) setVisualState(m.visual_state);
      book.answer(m.card);
      if (m.speech_text) {
        lastSpokenFallbackText = m.speech_text;
        const readChecked = el("read")?.checked !== false;
        // En modo solo texto, mostrar subtítulo completo paginado sin auto-ocultar prematuramente
        if (!readChecked) {
          const pages = paginateVisualSubtitle(m.speech_text);
          setSubtitle(pages[0] || "", { textOnly: true, interventionId: activeInterventionId });
        } else if (!subtitleDrivenByAudio && !output.pending() && !hasAudioInIntervention) {
          const firstSeg = (m.speech_segments && m.speech_segments[0]) || paginateVisualSubtitle(m.speech_text)[0] || "";
          setSubtitle(firstSeg, { textOnly: false, interventionId: activeInterventionId });
        }
      }
      void loadConversations();
    }
    if (m.type === "voice_fallback") {
      if (m.provider) updateVoicePill(m.provider);
      showSystemToast(m.message || "Conmutado a sintetizador de respaldo.", "info");
    }
    if (m.type === "voice_error") {
      updateVoicePill("text_only");
      setLifecycle("error_recuperable");
      // Respaldo del navegador SOLO para el texto aún NO emitido (jamás repetir lo ya reproducido por el servidor)
      const fallbackText = typeof m.remaining_text === "string"
        ? m.remaining_text.trim()
        : (!hasAudioInIntervention ? lastSpokenFallbackText : "");
      if (fallbackText && detectBrowserVoices().length > 0) {
        showSystemToast("Voz de servidor no disponible. Continuando con síntesis del navegador.", "info");
        void speakBrowserFallback(fallbackText, m.language || "es")
          .then(() => scheduleSubtitleFadeOut(activeInterventionId))
          .catch(() => { subtitleTextOnlyMode = true; });
      } else {
        subtitleTextOnlyMode = true;
        if (lastSpokenFallbackText && el("subtitle-bar")?.hidden) {
          const pages = paginateVisualSubtitle(lastSpokenFallbackText);
          setSubtitle(pages[0] || "", { textOnly: true, interventionId: activeInterventionId });
        }
        showSystemToast("Síntesis de voz no disponible temporalmente. Respuesta en texto.", "warn");
      }
    }
    if (m.type === "audio_segment_complete" && m.segment_id) {
      output.markSegmentComplete(m.segment_id);
    }
    if (m.type === "turn_audio_complete") {
      output.markTurnAudioComplete?.();
    }
    if (m.type === "audio") {
      hasAudioInIntervention = true;
      setLifecycle("preparacion_audio");
      output.enqueue(m);
    }
    if (m.type === "done") {
      busy = false;
      output.markTurnAudioComplete?.();
      if (!output.pending()) {
        idle();
        if (hasAudioInIntervention && !output.isPaused() && !subtitleTextOnlyMode) {
          scheduleSubtitleFadeOut(activeInterventionId);
        } else if (!subtitleTextOnlyMode && !el("subtitle-bar")?.hidden) {
          scheduleSubtitleFadeOut(activeInterventionId);
        }
      }
      void refreshMetrics();
    }
    if (m.type === "error") {
      silence();
      hideSubtitleImmediately();
      setLifecycle("error_recuperable");
      busy = false;
      el("stop").disabled = true;
      el("stop").hidden = true;
      notice(m.message);
    }
  };
  socket.onclose = () => {
    reconnectMic = Boolean(stream || acquiring);
    ready = false; silence(); releaseMic();
    el("send").disabled = el("mic").disabled = el("stop").disabled = true;
    el("connection").textContent = "Sin conexión";
    el("led").className = "";
    showSystemToast("Conexión perdida con el servidor. Reconectando…", "warn");
    setTimeout(connect, 1800);
  };
}

// ---------- Entrada de texto, visión en vivo y micrófono ----------
function isLiveVisionQuestion(text) {
  const norm = String(text || "")
    .normalize("NFD")
    .replace(/[\u0300-\u036f]/g, "")
    .toLowerCase()
    .trim();
  if (!norm || norm.length > 260) return false;
  if (/\b(?:explica|como\s+funciona|que\s+es\s+la\s+vision|programa|implementa)\b/.test(norm)) return false;
  return [
    /\bque\s+ves(?:\s+ahora|\s+aqui|\s+frente\s+a\s+ti)?\b/,
    /\bque\s+estas\s+viendo\b/,
    /\bque\s+(?:tengo|sostengo|llevo)\s+(?:aqui|en\s+la\s+mano|puesto)\b/,
    /\bque\s+hay\s+(?:aqui|frente\s+a\s+la\s+camara|alrededor|en\s+la\s+camara)\b/,
    /\b(?:describe|describeme|dime)\s+(?:lo\s+que\s+ves|que\s+ves|que\s+hay\s+aqui|como\s+me\s+veo)\b/,
    /\b(?:mira|observa)\s+(?:esto|aqui|la\s+camara)\b/,
    /\bque\s+cambio(?:\s+en\s+la\s+camara|\s+ahora)?\b/,
  ].some((rx) => rx.test(norm));
}

let activeVisionRunId = 0;

async function runLiveVisionQuery(question, { speak = true } = {}) {
  const q = (question || "¿Qué ves ahora?").trim();
  const runId = ++activeVisionRunId;
  // Cancelar cualquier audio/turno WebSocket previo para evitar superposición de dos voces
  output.stop();
  if (ready) {
    try { control("interrupt"); } catch {}
  }
  if (speak) {
    try { await unlockAudio(); } catch {}
  }
  busy = true;
  statusText("procesando", { state: "procesando", label: "Observando cámara…" });
  el("stop").hidden = false;
  el("stop").disabled = false;
  setSubtitle("Observando la cámara…", { textOnly: !speak });
  try {
    const out = await cameraControl.analyzeLiveQuestion(q, { speak });
    if (runId !== activeVisionRunId) return;
    if (!out.ok) {
      const errMsg = out.fullMessage || `${out.message || "No se pudo usar la cámara."} ${out.action || ""}`.trim();
      notice(errMsg);
      setSubtitle(errMsg, { textOnly: !speak });
      const box = document.createElement("article");
      box.className = "message assistant";
      box.innerHTML = `<div class="who">SERAPH · Cámara</div><div class="history-rich-content"></div>`;
      box.querySelector(".history-rich-content").textContent = errMsg;
      el("feed")?.prepend(box);
      if (speak) {
        try {
          const resp = await fetch("/api/tts/sample", {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify({ provider: el("tts-provider-select")?.value === "piper" ? "piper" : "edge", text: errMsg.slice(0, 300) }),
          });
          if (resp.ok) {
            const sample = await resp.json();
            if (sample?.data) await output.playSample(sample);
          }
        } catch {}
      }
      return;
    }
    const res = out.result;
    const spoken = res.speech_text || res.spoken || res.display_text || "";
    const disp = res.display_text || res.source || spoken;
    setSubtitle(spoken, { textOnly: !speak });
    if (res.card) {
      book.block({
        response_id: res.turn,
        question: q,
        math: res.card.math,
        card_type: "conversacion",
        open_pedagogy: false,
        step: res.card.steps?.[0],
      });
    }
    const box = document.createElement("article");
    box.className = "message assistant";
    const who = document.createElement("div");
    who.className = "who";
    who.textContent = "SERAPH · Visión";
    const body = document.createElement("div");
    body.className = "history-rich-content";
    box.append(who, body);
    el("feed")?.prepend(box);
    void renderUniversalContent(body, disp);
    if (speak && res.audio?.data) {
      updateVoicePill(res.audio.provider || "edge");
      await output.playSample(res.audio);
    }
  } finally {
    busy = false;
    idle();
    el("stop").hidden = !output.pending();
    el("stop").disabled = !output.pending();
  }
}

el("composer").onsubmit = async (e) => {
  e.preventDefault();
  const text = el("question").value.trim();
  if (!text || !ready) return;
  const speak = el("read").checked;
  if (speak) {
    try { await unlockAudio(); } catch {}
  }
  if (isLiveVisionQuestion(text)) {
    addUserMessage(text);
    el("question").value = "";
    document.body.classList.remove("composer-floating");
    await runLiveVisionQuery(text, { speak });
    return;
  }
  if (control("text", { text, speak, visible_equation: book.getVisibleEquationContext(), astro_state: lab.getAstroViewportSnapshot?.() || null, fluid_state: lab.getFluidStateSnapshot?.() || null, calculus_state: lab.getCalculusStateSnapshot?.() || null })) {
    addUserMessage(text);
    el("question").value = "";
    document.body.classList.remove("composer-floating");
    statusText("procesando");
    el("stop").hidden = false;
    el("stop").disabled = false;
  }
};

el("question").onkeydown = (e) => {
  if (e.key === "Enter" && !e.shiftKey && !e.isComposing) {
    e.preventDefault();
    el("composer").requestSubmit();
  }
};

el("stop").onclick = () => {
  activeVisionRunId++;
  control("interrupt");
  setLifecycle("interrupcion");
  hideSubtitleImmediately();
  setExpression({ intent: "reposo", intensity: 0.4, gazeTarget: "front" });
  idle();
};

async function openMic() {
  if (acquiring || !ready || stream) return;
  acquiring = true; el("mic").disabled = true;
  el("mic-status").textContent = "Solicitando micrófono…";
  const started = performance.now();
  try {
    if (!navigator.mediaDevices?.getUserMedia) throw Error("Este navegador necesita HTTPS o localhost para acceder al micrófono.");
    stream = await navigator.mediaDevices.getUserMedia({ audio: { channelCount: 1, echoCancellation: true, noiseSuppression: true, autoGainControl: true }, video: false });
    if (!ready) throw Error("Se perdió la conexión.");
    inputCtx = new AudioContext({ sampleRate: 16000 });
    if (inputCtx.sampleRate !== 16000) throw Error("Este navegador no admite entrada a 16 kHz.");
    await inputCtx.audioWorklet.addModule("/static/pcm.js");
    inputNode = new AudioWorkletNode(inputCtx, "pcm-seraph");
    // Conectar vía GainNode en 0 para evitar cualquier retorno acústico al altavoz
    const silentGain = inputCtx.createGain();
    silentGain.gain.value = 0;
    inputCtx.createMediaStreamSource(stream).connect(inputNode);
    inputNode.connect(silentGain);
    silentGain.connect(inputCtx.destination);
    // El audio con cancelación de eco llega también durante la reproducción.
    // Silero decide el inicio de voz en el servidor con el mismo pre-roll que en reposo.
    let micBacklog = false;
    inputNode.port.onmessage = ({ data }) => {
      if (!ready || !micReady || socket?.readyState !== WebSocket.OPEN) return;
      if (socket.bufferedAmount > 131072) {
        if (!micBacklog) {
          micBacklog = true;
          sendSubsystemMsg({type:"drop_partial_audio"});
          showSystemToast("Se saturó el audio. Se reanudará al vaciarse la cola. Repite la última frase.", "warn");
        }
        return;
      }
      if (micBacklog && socket.bufferedAmount > 16384) return;
      micBacklog = false;
      socket.send(data);
    };
    stream.getAudioTracks()[0].onended = () => { sendSubsystemMsg({ type: "mic_off" }); releaseMic(); el("mic-status").textContent = "Micrófono desconectado."; };
    await inputCtx.resume();
    void unlockAudio().catch(() => {});
    sendSubsystemMsg({ type: "mic_on" });
    el("mic").classList.add("recording");
    el("mic").setAttribute("aria-pressed", "true");
    el("mic-status").textContent = dictationModeOn ? "Dictado científico…" : "Escuchando…";
    deviceMetric("apertura_microfono", started);
  } catch (err) {
    deviceMetric("apertura_microfono", started, err);
    releaseMic();
    el("mic-status").textContent = ({
      NotFoundError: "Sin micrófono conectado.",
      NotAllowedError: "Permiso de micrófono denegado.",
      NotReadableError: "Micrófono ocupado.",
    })[err.name] || err.message;
  } finally {
    acquiring = false;
    el("mic").disabled = !ready;
  }
}

el("mic").onclick = async () => {
  if (stream && inputCtx?.state === "suspended") { await inputCtx.resume(); void unlockAudio(); return; }
  // DESACOPLADO (Prueba E): desactivar el micrófono JAMÁS silencia la voz ni cancela cálculos científicos en curso
  if (stream) {
    wantsMic = false;
    sendSubsystemMsg({ type: "mic_off" });
    releaseMic();
    el("mic-status").textContent = "";
    renderSubsystemBadges({ ..._latestSubsystems, audio_input: "MUTED" });
    return;
  }
  wantsMic = true; void unlockAudio().catch(() => {}); await openMic();
};

// ---------- Navegación de los 4 modos + barra inferior táctil ----------
for (const btn of document.querySelectorAll(".dock [data-mode-btn]")) {
  btn.onclick = () => {
    const mode = btn.dataset.modeBtn;
    const prevMode = getMode();
    toggleSheet(null, false);
    if (prevMode === "lab" && mode !== "lab") lab.leaveLabView();
    setMode(mode);
    if (mode === "lab") lab.enterLabView({ card: book.getActiveCard() });
    syncUniversalGestureContext({ mode });
    if (mode === "memory") void refreshMemoryAll();
  };
}
for (const btn of document.querySelectorAll("[data-sheet]")) {
  btn.onclick = () => {
    const opened = toggleSheet(btn.dataset.sheet);
    if (opened === "settings") {
      void refreshMetrics();
      void refreshAiStatus();
      updateBrowserVoicesUI();
    }
  };
}
for (const btn of document.querySelectorAll("[data-close-sheet]")) {
  btn.onclick = () => toggleSheet(null, false);
}

const coreBtn = el("core-info-btn");
const corePop = el("core-popover");
if (coreBtn && corePop) {
  coreBtn.onclick = () => {
    const show = corePop.hidden;
    corePop.hidden = !show;
    coreBtn.setAttribute("aria-expanded", String(show));
  };
  el("core-close").onclick = () => {
    corePop.hidden = true;
    coreBtn.setAttribute("aria-expanded", "false");
  };
}

const toggleComposerBtn = el("toggle-composer");
const composerWrap = el("composer-wrap");
if (toggleComposerBtn && composerWrap) {
  toggleComposerBtn.onclick = () => {
    if (getMode() !== "entity") {
      const floating = document.body.classList.toggle("composer-floating");
      composerWrap.hidden = !floating;
      toggleComposerBtn.setAttribute("aria-expanded", String(floating));
      if (floating) el("question").focus();
      return;
    }
    document.body.classList.remove("composer-floating");
    const show = composerWrap.hidden;
    composerWrap.hidden = !show;
    toggleComposerBtn.setAttribute("aria-expanded", String(show));
    if (show) el("question").focus();
  };
}

let idleControlsTimer;
function wakeControls() {
  document.body.classList.remove("controls-dimmed");
  el("dock-reopen").hidden = true;
  clearTimeout(idleControlsTimer);
  idleControlsTimer = setTimeout(() => {
    const noSheetOpen = Array.from(document.querySelectorAll(".sheet")).every((s) => s.hidden);
    const notTyping = document.activeElement !== el("question");
    if (getMode() === "entity" && noSheetOpen && notTyping && !busy) {
      document.body.classList.add("controls-dimmed");
      el("dock-reopen").hidden = false;
    }
  }, 18000);
}
for (const evt of ["pointerdown", "keydown", "touchstart"]) {
  window.addEventListener(evt, wakeControls, { passive: true });
}
el("dock-reopen").onclick = wakeControls;

// ---------- Modo Memoria: Conversaciones, Tarjetas, Simulaciones, Perfil de Juan y Papelera ----------
function activateMemoryTab(target) {
  for (const t of document.querySelectorAll(".mem-tab")) {
    const on = t.dataset.memTab === target;
    t.classList.toggle("active", on);
    t.setAttribute("aria-selected", String(on));
  }
  for (const pane of document.querySelectorAll(".mem-pane")) {
    pane.hidden = pane.id !== "mem-pane-" + target;
  }
  if (target === "conversations") void loadConversations();
  if (target === "cards") void book.loadSavedCards();
  if (target === "simulations") void loadSavedSimulations();
  if (target === "profile") { void loadProfile(); void loadStructuredProfile(); }
  if (target === "trash") void loadTrash();
}

for (const tab of document.querySelectorAll(".mem-tab")) {
  tab.onclick = () => activateMemoryTab(tab.dataset.memTab);
}

function renderConversationInHistory(conv) {
  const feed = el("feed");
  if (!feed) return;
  feed.replaceChildren();
  const msgs = conv.messages || [];
  if (!msgs.length) {
    const p = document.createElement("p");
    p.className = "hint";
    p.textContent = `Conversación «${conv.title}» sin mensajes aún.`;
    feed.append(p);
    return;
  }
  for (const m of [...msgs].reverse()) {
    const box = document.createElement("article");
    box.className = "message " + (m.role === "user" ? "user" : "assistant");
    const who = document.createElement("div");
    who.className = "who";
    who.textContent = m.role === "user" ? "Juan" : "SERAPH";
    const body = document.createElement("div");
    body.className = "history-rich-content";
    box.append(who, body);
    feed.append(box);
    void renderUniversalContent(body, (m.content || "").slice(0, 1200));
  }
}

async function loadConversations(q = "") {
  const host = el("memory-convs-list");
  if (!host) return;
  try {
    const url = q ? `/api/conversations?q=${encodeURIComponent(q)}` : "/api/conversations";
    const r = await fetch(url);
    if (!r.ok) throw Error(`HTTP ${r.status}`);
    const list = await r.json();
    host.replaceChildren();
    if (!list.length) {
      const p = document.createElement("p");
      p.className = "hint";
      p.textContent = q ? "Sin conversaciones coincidentes." : "Todavía no hay conversaciones guardadas.";
      host.append(p);
      return;
    }
    for (const c of list) {
      const row = document.createElement("div");
      row.className = "memory-row";
      const openBtn = document.createElement("button");
      openBtn.type = "button";
      openBtn.className = "memory-row-main";
      const title = document.createElement("span");
      title.className = "memory-row-title";
      title.textContent = c.topic ? `${c.title} · [${c.topic}]` : c.title;
      const arr = document.createElement("span");
      arr.className = "memory-row-arrow";
      arr.textContent = "›";
      openBtn.append(title, arr);
      openBtn.onclick = async () => {
        const res = await fetch(`/api/conversations/${c.id}`);
        if (res.ok) {
          const full = await res.json();
          renderConversationInHistory(full);
          activateMemoryTab("history");
        }
      };
      const delBtn = document.createElement("button");
      delBtn.type = "button";
      delBtn.className = "memory-row-del";
      delBtn.textContent = "✕";
      delBtn.title = "Enviar a la papelera recuperable";
      delBtn.onclick = async () => {
        await fetch(`/api/conversations/${c.id}`, { method: "DELETE" });
        void loadConversations();
        void loadTrash();
      };
      row.append(openBtn, delBtn);
      host.append(row);
    }
  } catch (err) {
    host.textContent = "No se pudieron cargar las conversaciones: " + err.message;
  }
}

el("btn-new-conv")?.addEventListener("click", async () => {
  await fetch("/api/conversations", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ title: "Nueva conversación" }),
  });
  void loadConversations();
  showSystemToast("Nueva conversación creada.", "info");
});
el("btn-refresh-convs")?.addEventListener("click", () => void loadConversations(el("memory-search")?.value || ""));

async function loadSavedSimulations() {
  const host = el("memory-sims-list");
  if (!host) return;
  try {
    const r = await fetch("/api/simulations");
    if (!r.ok) throw Error(`HTTP ${r.status}`);
    const list = await r.json();
    host.replaceChildren();
    if (!list.length) {
      const p = document.createElement("p");
      p.className = "hint";
      p.textContent = "Todavía no guardaste simulaciones científicas.";
      host.append(p);
      return;
    }
    for (const s of list) {
      const row = document.createElement("div");
      row.className = "memory-row";
      const openBtn = document.createElement("button");
      openBtn.type = "button";
      openBtn.className = "memory-row-main";
      openBtn.innerHTML = "";
      const t = document.createElement("span");
      t.className = "memory-row-title";
      t.textContent = `${s.title} · ${s.discipline}`;
      const a = document.createElement("span");
      a.className = "memory-row-arrow";
      a.textContent = "›";
      openBtn.append(t, a);
      openBtn.onclick = async () => {
        const res = await fetch(`/api/simulations/${s.id}`);
        if (res.ok) {
          const spec = await res.json();
          lab.setSimulation(spec);
          setMode("lab");
        }
      };
      const delBtn = document.createElement("button");
      delBtn.type = "button";
      delBtn.className = "memory-row-del";
      delBtn.textContent = "✕";
      delBtn.onclick = async () => {
        await fetch(`/api/simulations/${s.id}`, { method: "DELETE" });
        void loadSavedSimulations();
        void loadTrash();
      };
      row.append(openBtn, delBtn);
      host.append(row);
    }
  } catch {}
}

async function loadTrash() {
  const host = el("memory-trash-list");
  if (!host) return;
  try {
    const r = await fetch("/api/trash");
    if (!r.ok) return;
    const data = await r.json();
    const items = data.items || [];
    host.replaceChildren();
    if (!items.length) {
      const p = document.createElement("p");
      p.className = "hint";
      p.textContent = "La papelera está vacía.";
      host.append(p);
      return;
    }
    for (const it of items) {
      const row = document.createElement("div");
      row.className = "memory-row";
      const btn = document.createElement("button");
      btn.type = "button";
      btn.className = "memory-row-main";
      const lbl = document.createElement("span");
      lbl.className = "memory-row-title";
      lbl.textContent = `[${it.kind}] ${it.title}`;
      const act = document.createElement("span");
      act.className = "memory-row-arrow";
      act.textContent = "↺ Restaurar";
      act.style.fontSize = ".78rem";
      btn.append(lbl, act);
      btn.onclick = async () => {
        const res = await fetch(`/api/trash/${it.id}/restore`, { method: "POST" });
        if (res.ok) {
          showSystemToast(`Elemento restaurado: ${it.title}`, "info");
          void refreshMemoryAll();
        }
      };
      row.append(btn);
      host.append(row);
    }
  } catch {}
}

async function loadStructuredProfile() {
  const area = el("structured-profile-json");
  const st = el("structured-profile-status");
  if (!area) return;
  try {
    const r = await fetch("/api/profile/structured");
    if (!r.ok) throw Error(`HTTP ${r.status}`);
    const data = await r.json();
    area.value = JSON.stringify(data.profile || {}, null, 2);
    if (st) st.textContent = `Perfil cargado (rev. ${data.revision ?? 0}).`;
  } catch (err) {
    if (st) st.textContent = "Error al cargar perfil estructurado: " + err.message;
  }
}

el("reload-structured-profile")?.addEventListener("click", loadStructuredProfile);
el("save-structured-profile")?.addEventListener("click", async () => {
  const area = el("structured-profile-json");
  const st = el("structured-profile-status");
  if (!area) return;
  try {
    const parsed = JSON.parse(area.value);
    const r = await fetch("/api/profile/structured", {
      method: "PUT",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ profile: parsed }),
    });
    if (!r.ok) throw Error(`HTTP ${r.status}`);
    const saved = await r.json();
    if (st) st.textContent = `Perfil estructurado guardado (rev. ${saved.revision}).`;
    showSystemToast("Perfil de Juan actualizado.", "info");
  } catch (err) {
    if (st) st.textContent = "JSON inválido o error al guardar: " + err.message;
  }
});

async function refreshMemoryAll() {
  await Promise.allSettled([
    loadConversations(el("memory-search")?.value || ""),
    book.loadSavedCards(),
    loadSavedSimulations(),
    loadTrash(),
  ]);
}

el("memory-search")?.addEventListener("input", () => {
  const q = el("memory-search").value.trim();
  void loadConversations(q);
});

// ---------- Cámara + CapabilityRegistry Sync + SERAPH Reflex local (< 500 ms) ----------
const sensorStateCache = {
  camera_available: false,
  camera_active: false,
  camera_authorized: false,
  camera_device_label: "",
  camera_width: 0,
  camera_height: 0,
  camera_error: "",
  last_frame_at: 0,
  hand_tracking_available: true,
  gestures_enabled: false,
  reflex_enabled: false,
  gesture_fsm_state: "DISABLED",
  gesture_ui_status: "Cámara desconectada",
  gesture_delegate: "GPU",
  renderer_3d_state: "idle",
};

function pushSensorStatus(partial = {}) {
  Object.assign(sensorStateCache, partial);
  if (ready && socket?.readyState === WebSocket.OPEN) {
    try {
      socket.send(JSON.stringify({ type: "sensor_status", sensors: sensorStateCache }));
    } catch {}
  }
}

const cameraControl = configureCamera({
  render: (panel, result) => renderRichMath(panel, result),
  deviceMetric,
  onVisionResult: (result) => {
    if (result?.audio?.provider) updateVoicePill(result.audio.provider);
  },
});

let userDisabledReflexManually = false;

let gestureManager = null;

function resolveUniversalModuleId(ctx = {}) {
  const mode = ctx.mode || (typeof getMode === "function" ? getMode() : null) || document.body?.dataset?.mode || viewport?.dataset?.mode || "entity";
  if (mode !== "lab") return "entity";
  const tab = ctx.tab || lab?.getActiveTab?.() || "calculus";
  if (tab === "calculus") {
    const dom = ctx.calcDomain || lab?.getCalculusCtrl?.()?.getActiveDomain?.() || studioStore.activeCalcDomain || "differential";
    return dom;
  }
  return tab; // sim | cad | fluids | hil | astro | web
}

function syncUniversalGestureContext(ctx = {}) {
  if (!gestureManager) return;
  const moduleId = resolveUniversalModuleId(ctx);
  gestureManager.setActiveTarget({
    moduleId,
    objectId: ctx.objectId || null,
    autoAttachIfCameraOn: true,
    cameraActive: Boolean(cameraControl?.isActive?.()),
  });
}

let handPillStaleTimer = 0;

// Controlador global ÚNICO de visión y gestos 3D (reutiliza el mismo <video> de cameraControl)
const globalReflexCtrl = createGestureController({
  cameraControl,
  isVoiceActive: () => Boolean(micSpeechActive || busy || output.pending() > 0),
  onRotate: (delta) => gestureManager?.handleDragDelta?.(delta),
  onTwoHandZoom: (ev) => gestureManager?.handleTwoHandZoom?.(ev),
  onTwoHandPan: (ev) => gestureManager?.handleTwoHandPan?.(ev),
  onHandPose: (pose) => {
    gestureManager?.handleHandPose?.(pose);
    const pillTxt = el("pill-camera-text");
    if (pillTxt && cameraControl.isActive()) {
      clearTimeout(handPillStaleTimer);
      if (pose?.detected) {
        pillTxt.textContent = "Cámara · Mano detectada";
        handPillStaleTimer = setTimeout(() => {
          if (cameraControl.isActive() && el("pill-camera-text")) {
            el("pill-camera-text").textContent = "Cámara · Visión activa";
          }
        }, 650);
      } else {
        pillTxt.textContent = "Cámara · Visión activa";
      }
    }
  },
  onStateChange: (snap) => {
    gestureManager?.handleControllerState?.(snap);
    const st = el("reflex-status");
    if (st) {
      st.textContent = snap.enabled
        ? `Seguimiento de manos y gestos 3D activo · ${snap.uiStatus} (${snap.executionMode}/${snap.delegate})`
        : "Seguimiento de manos inactivo · La cámara solo se enciende bajo tu autorización y no guarda imágenes.";
    }
    pushSensorStatus({
      gestures_enabled: Boolean(gestureManager?.getStatus?.()?.universalEnabled),
      reflex_enabled: Boolean(snap.enabled),
      gesture_fsm_state: snap.fsmState,
      gesture_ui_status: snap.uiStatus,
      gesture_delegate: snap.delegate,
    });
  },
});
globalReflexCtrl.configure({ manipulationEnabled: false });

gestureManager = createGestureInteractionManager({
  gestureController: globalReflexCtrl,
  onStatusChange: (snap) => {
    const btn = el("lab-gesture-toggle");
    if (btn) {
      btn.classList.toggle("active", Boolean(snap.universalEnabled));
      btn.setAttribute("aria-pressed", String(Boolean(snap.universalEnabled)));
      btn.textContent = snap.universalEnabled ? "✋ Gestos 3D ON" : "✋ Gestos 3D";
    }
    try {
      lab.getSimScene3DCtrl?.()?.setGestureBadge?.(Boolean(snap.manipulationActive && snap.activeModuleId === "sim"));
    } catch {}
  },
});

// Registrar adaptadores: SOLO los módulos con motor 3D real (`sim3d`, `cad`, `holography`) admiten manipulación gestual.
gestureManager.registerAdapter("differential", { label: "Cálculo diferencial (2D)", is3DEngine: false, primaryDrag: "pan" });
gestureManager.registerAdapter("math_studio", { label: "Math Studio (2D)", is3DEngine: false, primaryDrag: "timeline" });
gestureManager.registerAdapter("multivariable", { label: "Cálculo multivariable (2D)", is3DEngine: false, primaryDrag: "pan" });
gestureManager.registerAdapter("fluids", { label: "Mecánica de fluidos (2D)", is3DEngine: false, primaryDrag: "pan" });
gestureManager.registerAdapter("hil", { label: "Robótica HIL (vídeo 2D)", is3DEngine: false, primaryDrag: "pan" });
gestureManager.registerAdapter("astro", { label: "Astronomía (2D)", is3DEngine: false, primaryDrag: "pan" });
gestureManager.registerAdapter("sim", {
  label: "Simulaciones científicas (3D unificado / 2D filtrado)",
  is3DEngine: () => Boolean(lab.isActiveSimulation3D?.()),
  primaryDrag: "rotate",
  supportsTimeline: true,
  handleEvent(ev) {
    const s3 = lab.getActive3DStageCtrl?.() || lab.getSimScene3DCtrl?.();
    if (!s3 || !lab.isActiveSimulation3D?.()) return { handled: false, reason: "requires_3d_engine" };
    if (ev.type === GESTURE_EVENTS.ROTATE) { (s3.applyManualRotation || s3.applyRotation)?.({ dYaw: ev.dYaw, dPitch: ev.dPitch, dRoll: ev.dRoll || 0 }); return { handled: true, detail: "rotate_sim_scene3d" }; }
    if (ev.type === GESTURE_EVENTS.ZOOM) { s3.applyZoom?.(ev.factor); return { handled: true, detail: "zoom_sim_scene3d" }; }
    if (ev.type === GESTURE_EVENTS.PAN) { s3.applyPan?.({ dx: ev.dx, dy: ev.dy }); return { handled: true, detail: "pan_sim_scene3d" }; }
    if (ev.type === GESTURE_EVENTS.SEEK_TIMELINE) { s3.seekTimeline?.(ev.deltaSec ?? ev.deltaNorm); return { handled: true, detail: "seek_sim_scene3d" }; }
    if (ev.type === GESTURE_EVENTS.PAUSE) { s3.setAnimationPaused?.(true); return { handled: true, detail: "pause_sim_scene3d" }; }
    if (ev.type === GESTURE_EVENTS.RESUME) { s3.setAnimationPaused?.(false); return { handled: true, detail: "resume_sim_scene3d" }; }
    return { handled: ev.type === GESTURE_EVENTS.GRAB || ev.type === GESTURE_EVENTS.RELEASE || ev.type === GESTURE_EVENTS.SELECT || ev.type === GESTURE_EVENTS.HIGHLIGHT };
  },
});

gestureManager.registerAdapter("sim3d", {
  label: "Simulación 3D",
  is3DEngine: true,
  primaryDrag: "rotate",
  supportsTimeline: true,
  handleEvent(ev) {
    const s3 = lab.getActive3DStageCtrl?.() || lab.getCalculusCtrl?.()?.getSim3DCtrl?.() || window.__SERAPH_UNIFIED_3D__ || window.__SERAPH_SIM3D__;
    if (!s3) return { handled: false, reason: "sim3d_not_mounted" };
    if (ev.type === GESTURE_EVENTS.ROTATE) { s3.applyManualRotation?.({ dYaw: ev.dYaw, dPitch: ev.dPitch, dRoll: ev.dRoll || 0 }); return { handled: true, detail: "rotate_3d" }; }
    if (ev.type === GESTURE_EVENTS.ZOOM) { s3.applyZoom?.(ev.factor); return { handled: true, detail: "zoom_3d" }; }
    if (ev.type === GESTURE_EVENTS.PAN) { s3.applyPan?.({ dx: ev.dx, dy: ev.dy }); return { handled: true, detail: "pan_3d" }; }
    if (ev.type === GESTURE_EVENTS.SEEK_TIMELINE) { s3.seekTimeline?.(ev.deltaSec ?? ev.deltaNorm); return { handled: true, detail: "seek_3d" }; }
    if (ev.type === GESTURE_EVENTS.PAUSE) { s3.setAnimationPaused?.(true); return { handled: true, detail: "pause_3d" }; }
    if (ev.type === GESTURE_EVENTS.RESUME) { s3.setAnimationPaused?.(false); return { handled: true, detail: "resume_3d" }; }
    return { handled: ev.type === GESTURE_EVENTS.GRAB || ev.type === GESTURE_EVENTS.RELEASE || ev.type === GESTURE_EVENTS.SELECT || ev.type === GESTURE_EVENTS.HIGHLIGHT };
  },
});
gestureManager.registerAdapter("cad", {
  label: "SERAPH CAD Studio",
  is3DEngine: true,
  primaryDrag: "rotate",
  supportsTimeline: true,
  handleEvent(ev) {
    const cad = lab.getCadCtrl?.() || window.__SERAPH_CAD__;
    if (!cad) return { handled: false, reason: "cad_not_mounted" };
    if (ev.type === GESTURE_EVENTS.ROTATE) { cad.applyRotation?.({ dYaw: ev.dYaw, dPitch: ev.dPitch, dRoll: ev.dRoll || 0 }); return { handled: true, detail: "rotate_cad" }; }
    if (ev.type === GESTURE_EVENTS.ZOOM) { cad.applyZoom?.(ev.factor); return { handled: true, detail: "zoom_cad" }; }
    if (ev.type === GESTURE_EVENTS.PAN) { cad.applyPan?.({ dx: ev.dx, dy: ev.dy }); return { handled: true, detail: "pan_cad" }; }
    if (ev.type === GESTURE_EVENTS.SEEK_TIMELINE) { cad.nudgeExplode?.(ev.deltaNorm); return { handled: true, detail: "explode_cad" }; }
    if (ev.type === GESTURE_EVENTS.SELECT) { cad.cycleSelection?.(); return { handled: true, detail: "select_part" }; }
    return { handled: ev.type === GESTURE_EVENTS.GRAB || ev.type === GESTURE_EVENTS.RELEASE || ev.type === GESTURE_EVENTS.HIGHLIGHT };
  },
});
gestureManager.registerAdapter("holography", {
  label: "Salida holográfica 3D",
  is3DEngine: true,
  primaryDrag: "rotate",
  supportsTimeline: true,
  handleEvent(ev) {
    if (window.__SERAPH_HOLOGRAM_SYNC__) {
      window.__SERAPH_HOLOGRAM_SYNC__.forwardGesture?.(ev);
      return { handled: true, detail: "hologram_sync" };
    }
    return { handled: false, reason: "hologram_sync_inactive" };
  },
});
window.__SERAPH_HOLOGRAM_SYNC__ = {
  channel: typeof BroadcastChannel !== "undefined" ? new BroadcastChannel("seraph-hologram-sync") : null,
  forwardGesture(ev) {
    try { this.channel?.postMessage({ type: "hologram_gesture", gesture: ev, ts: Date.now() }); } catch {}
  },
  setProjectionMode(mode) {
    try { this.channel?.postMessage({ type: "hologram_mode", mode, ts: Date.now() }); } catch {}
  },
};
window.__SERAPH_GESTURE_MANAGER__ = gestureManager;
if (typeof lab.attachGestureManager === "function") lab.attachGestureManager(gestureManager);

let _prevCamActiveForReflex = false;
cameraControl.onStateChange((cam) => {
  pushSensorStatus({
    camera_available: Boolean(cam.available),
    camera_active: Boolean(cam.active),
    camera_authorized: Boolean(cam.authorized),
    camera_device_label: cam.deviceLabel || "",
    camera_width: cam.width || 0,
    camera_height: cam.height || 0,
    camera_error: cam.error ? `${cam.error.summary}: ${cam.error.message}` : "",
    last_frame_at: cam.lastFrameAt || sensorStateCache.last_frame_at,
  });
  const camNow = Boolean(cam.active);
  const camJustTurnedOff = !camNow && _prevCamActiveForReflex;
  _prevCamActiveForReflex = camNow;
  // Privacidad intacta (inicia apagada); una vez el usuario enciende la cámara explícitamente,
  // el seguimiento de manos y los gestos 3D quedan listos sin pasos manuales extra.
  // Solo apagar el controlador si la cámara realmente pasó de encendida a apagada (nunca en eventos intermedios
  // como enumerate() o setGestureProfile() mientras se está iniciando).
  if (camNow) {
    if (!userDisabledReflexManually && !globalReflexCtrl.getState().enabled) {
      if (el("reflex-toggle")) el("reflex-toggle").checked = true;
      void globalReflexCtrl.setEnabled(true, { openCameraIfNeeded: false });
    }
    // Si ya estamos en una sección 3D (Simulación 3D, CAD Studio o Simulación con escena 3D), anexar gestos automáticamente
    gestureManager?.autoAttachIf3DAndCameraOn?.(true);
  } else if (camJustTurnedOff && globalReflexCtrl.getState().enabled) {
    if (el("reflex-toggle")) el("reflex-toggle").checked = false;
    void globalReflexCtrl.setEnabled(false);
  }
});

const reflexChk = el("reflex-toggle");
if (reflexChk) {
  reflexChk.onchange = async () => {
    const want = Boolean(reflexChk.checked);
    userDisabledReflexManually = !want;
    await globalReflexCtrl.setEnabled(want, { openCameraIfNeeded: true });
  };
}

window.__SERAPH_REFLEX__ = {
  controller: globalReflexCtrl,
  getSensorState: () => ({ ...sensorStateCache }),
  triggerSynthetic: (landmarks, ts, handed = "Right", conf = 0.92, allHands = null) =>
    globalReflexCtrl.processLandmarks(landmarks, ts, handed, conf, allHands),
};

// ---------- Configuración de Motor Cognitivo Híbrido (Gemini + Local) ----------
async function refreshAiStatus(discover = false) {
  try {
    const r = await fetch(`/api/ai/status${discover ? "?discover=true" : ""}`);
    if (!r.ok) return;
    const cog = await r.json();
    updateCognitivePill(cog);
    const models = cog.gemini?.discovered_models || [];
    const fastSel = el("ai-fast-model");
    const advSel = el("ai-adv-model");
    if (models.length && fastSel && advSel) {
      for (const m of models) {
        if (!Array.from(fastSel.options).some((o) => o.value === m)) {
          const o1 = document.createElement("option"); o1.value = o1.textContent = m; fastSel.append(o1);
          const o2 = document.createElement("option"); o2.value = o2.textContent = m; advSel.append(o2);
        }
      }
      fastSel.value = cog.gemini.fast_model;
      advSel.value = cog.gemini.advanced_model;
    }
  } catch {}
}

el("ai-mode-select")?.addEventListener("change", async () => {
  const mode = el("ai-mode-select").value;
  try {
    const r = await fetch("/api/ai/mode", {
      method: "PUT",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ mode }),
    });
    if (r.ok) {
      const cog = await r.json();
      updateCognitivePill(cog);
      showSystemToast(`Modo cognitivo: ${mode}.`, "info");
    }
  } catch {}
});

async function saveAiModels() {
  try {
    const r = await fetch("/api/ai/models", {
      method: "PUT",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        fast_model: el("ai-fast-model").value,
        advanced_model: el("ai-adv-model").value,
      }),
    });
    if (r.ok) updateCognitivePill(await r.json());
  } catch {}
}
el("ai-fast-model")?.addEventListener("change", saveAiModels);
el("ai-adv-model")?.addEventListener("change", saveAiModels);

el("ai-privacy-profile")?.addEventListener("change", async () => {
  try {
    await fetch("/api/ai/privacy", {
      method: "PUT",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ privacy_send_profile: el("ai-privacy-profile").checked }),
    });
  } catch {}
});

el("btn-probe-gemini")?.addEventListener("click", async () => {
  const out = el("full-diag-output");
  if (out) out.textContent = "Comprobando conectividad real con Gemini API…";
  try {
    const r = await fetch("/api/ai/probe", { method: "POST" });
    const d = await r.json();
    if (out) {
      out.textContent = `${d.ok ? "✓" : "✕"} ${d.detail} (${d.latency_ms} ms)\nModelos descubiertos: ${(d.models || []).slice(0, 12).join(", ") || "ninguno"}`;
    }
    showSystemToast(d.detail, d.ok ? "info" : "warn");
    await refreshAiStatus(false);
  } catch (err) {
    if (out) out.textContent = "Error comprobando Gemini: " + err.message;
  }
});

// ---------- Diagnóstico TTS estricto y null-safe + muestras desde Ajustes ----------
function updateBrowserVoicesUI() {
  const target = el("browser-voices-info");
  if (!target) return;
  const voices = detectBrowserVoices();
  const esVoices = voices.filter((v) => /^es/i.test(v.lang));
  if (!voices.length) {
    target.textContent = "Voces del navegador: ninguna voz instalada detectada.";
  } else if (esVoices.length) {
    target.textContent = `Voces en español del navegador (${esVoices.length}): ` + esVoices.slice(0, 4).map((v) => `${v.name} [${v.lang}]`).join(", ");
  } else {
    target.textContent = `Voces del navegador (${voices.length}, ninguna en español): ${voices[0].name} [${voices[0].lang}]`;
  }
}
if ("speechSynthesis" in window) {
  window.speechSynthesis.onvoiceschanged = updateBrowserVoicesUI;
}

const diagOut = el("tts-diag-output");
async function runTtsDiagnostics(network = true) {
  if (!diagOut) return;
  diagOut.textContent = "Consultando estado real de Fish Audio, Google Cloud TTS, Piper offline y voz local…";
  try {
    const resp = await fetch(`/api/tts/diagnostics?network=${network ? "true" : "false"}`);
    if (!resp.ok) throw Error(`El servidor respondió HTTP ${resp.status} en /api/tts/diagnostics.`);
    const d = await resp.json();
    const p = d?.providers || {};
    const fmt = (key, label) => {
      const info = p[key];
      if (!info) return `${label}: [sin datos]`;
      const lat = info.latency_ms ? ` · ${info.latency_ms} ms` : "";
      const err = info.last_error ? ` · último error: ${info.last_error}` : "";
      return `${label}: [${info.status || "desconocido"}] ${info.detail || info.reason || ""}${lat}${err}`;
    };
    const lines = [
      `Archivo .env: ${d?.env_file_exists ? "cargado" : "ausente"} · Activo: ${d?.active_provider || "desconocido"} · Orden: ${(d?.active_order || []).join(" → ")}`,
      "1. " + fmt("edge", "Voz neuronal nativa ES (Lorenzo/Álvaro)"),
      "2. " + fmt("gemini", "Google Gemini TTS (Charon gratis)"),
      "3. " + fmt("piper", "Piper offline"),
      "4. " + fmt("fish", "Fish Audio"),
      "5. " + fmt("google", "Google Cloud TTS"),
      "6. " + fmt("local", "Voz local OS"),
    ];
    diagOut.textContent = lines.join("\n");
    if (p.edge?.voice && el("edge-voice-select")) el("edge-voice-select").value = p.edge.voice;
    if (d?.active_provider) updateVoicePill(d.active_provider);
  } catch (err) {
    diagOut.textContent = "No se pudo consultar el diagnóstico TTS: " + err.message;
  }
}

async function auditionProvider(provider) {
  if (!diagOut) return;
  diagOut.textContent = `Sintetizando muestra con ${provider}…`;
  try { await unlockAudio(); } catch {}
  try {
    const voice = provider === "edge"
      ? (el("edge-voice-select")?.value || "")
      : ((provider === "google" || provider === "gemini") ? (el("google-voice-select")?.value || "") : "");
    const resp = await fetch("/api/tts/sample", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ provider, voice }),
    });
    const data = await resp.json();
    if (!resp.ok) {
      const detail = typeof data.detail === "object" ? `${data.detail.phase}: ${data.detail.detail}` : data.detail;
      throw Error(detail || `HTTP ${resp.status}`);
    }
    diagOut.textContent = `Síntesis OK (${data.provider} · ${data.voice}) · TTFA ${data.ttfa_ms} ms · reproduciendo…`;
    await output.playSample(data);
    updateVoicePill(data.provider);
    diagOut.textContent = `Muestra reproducida correctamente (${data.provider} · ${data.voice} · TTFA ${data.ttfa_ms} ms).`;
  } catch (err) {
    diagOut.textContent = `Fallo (${provider}): ${err.message}`;
  }
}

el("diag-tts").onclick = () => runTtsDiagnostics(true);
el("sample-edge")?.addEventListener("click", () => auditionProvider("edge"));
el("btn-voice-test-flow")?.addEventListener("click", () => {
  toggleSheet(null, false);
  setMode("entity");
  const q = el("question");
  if (q) {
    q.value = "Prueba de voz";
    el("composer")?.requestSubmit();
  }
});
el("sample-gemini")?.addEventListener("click", () => auditionProvider("gemini"));
el("sample-fish")?.addEventListener("click", () => auditionProvider("fish"));
el("sample-piper")?.addEventListener("click", () => auditionProvider("piper"));
el("sample-google")?.addEventListener("click", () => auditionProvider("google"));
el("edge-voice-select")?.addEventListener("change", async () => {
  try {
    const r = await fetch("/api/tts/voice", {
      method: "PUT",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ edge_voice: el("edge-voice-select").value }),
    });
    if (r.ok) {
      updateVoicePill("edge");
      showSystemToast(`Voz en español cambiada a ${el("edge-voice-select").selectedOptions[0]?.textContent?.split(" ")[0] || "seleccionada"}.`, "info");
    }
  } catch {}
});
el("google-voice-select").onchange = async () => {
  try {
    await fetch("/api/tts/voice", {
      method: "PUT",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ google_voice: el("google-voice-select").value }),
    });
  } catch {}
};
el("tts-provider-select")?.addEventListener("change", async () => {
  const prov = el("tts-provider-select").value;
  try {
    const r = await fetch("/api/tts/provider", {
      method: "PUT",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ provider: prov }),
    });
    if (r.ok) {
      showSystemToast(`Proveedor de voz configurado en «${prov}».`, "info");
      void runTtsDiagnostics(false);
    }
  } catch {}
});

// ---------- SERAPH Education Preview: Pedagogía Adaptativa y Modo Seguro de Clase ----------
async function refreshEducationState() {
  try {
    const r = await fetch("/api/education/state");
    if (!r.ok) return;
    const st = await r.json();
    if (el("edu-mode-select")) el("edu-mode-select").value = st.interaction_mode || "conversacional";
    if (el("edu-learner-select")) {
      const sel = el("edu-learner-select");
      const currentVals = new Set(Array.from(sel.options).map((o) => o.value));
      for (const lp of st.learners || []) {
        if (!currentVals.has(lp.learner_id)) {
          const opt = document.createElement("option");
          opt.value = lp.learner_id;
          opt.textContent = `${lp.name} (${lp.level})`;
          sel.append(opt);
        }
      }
      sel.value = st.active_learner_id || "juan_principal";
    }
    if (el("edu-level-select") && st.active_learner) el("edu-level-select").value = st.active_learner.level || "principiante";
    if (el("edu-safe-mode") && st.safe_mode) el("edu-safe-mode").checked = Boolean(st.safe_mode.enabled);
    if (el("edu-voice-policy") && st.safe_mode) el("edu-voice-policy").value = st.safe_mode.voice_policy || "auto_piper";
    if (el("edu-status-summary")) {
      const lp = st.active_learner || {};
      const safeLabel = st.safe_mode?.enabled ? ` · Modo Seguro (${st.safe_mode.voice_policy})` : "";
      el("edu-status-summary").textContent = `Modo: ${st.interaction_mode} · Interlocutor: ${lp.name || "Juan"} (${lp.level || "avanzado"})${safeLabel}`;
    }
  } catch {}
}

async function saveEducationState(patch) {
  try {
    const r = await fetch("/api/education/state", {
      method: "PUT",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(patch),
    });
    if (r.ok) {
      await refreshEducationState();
      showSystemToast("Configuración pedagógica actualizada.", "info");
    }
  } catch {}
}

el("edu-mode-select")?.addEventListener("change", () => saveEducationState({ interaction_mode: el("edu-mode-select").value }));
el("edu-learner-select")?.addEventListener("change", () => saveEducationState({ active_learner_id: el("edu-learner-select").value }));
el("edu-level-select")?.addEventListener("change", () => saveEducationState({ learner_level: el("edu-level-select").value }));
el("edu-safe-mode")?.addEventListener("change", () => saveEducationState({ safe_mode_enabled: el("edu-safe-mode").checked }));
el("edu-voice-policy")?.addEventListener("change", () => saveEducationState({ voice_policy: el("edu-voice-policy").value }));
void refreshEducationState();

// ---------- Diagnóstico Técnico Unificado + Controles 3D ----------
async function refreshFullDiagnostics() {
  const out = el("full-diag-output");
  try {
    const r = await fetch("/api/diagnostics/full?network=false");
    if (!r.ok) throw Error(`HTTP ${r.status}`);
    const d = await r.json();
    updateCognitivePill(d.cognitive);
    if (d.tts?.active_provider) updateVoicePill(d.tts.active_provider);
    const m = d.metrics || {};
    const rt = m.runtime || {};
    const errs = (m.recent_errors || []).slice(-4).map((e) => `  - [${e.etapa || e.stage || "etapa"}] ${e.detalle || e.detail || "sin detalle"} (id:${e.turno || e.turn || "-"})`).join("\n");
    const acts = (d.recent_actions || []).slice(0, 4).map((a) => `  - ${a.tool} (${a.permission})`).join("\n");
    const tempStr = m.cpu_temp_c !== null && m.cpu_temp_c !== undefined ? `${m.cpu_temp_c} °C` : "n/d";
    const lines = [
      `Cognitivo: ${d.cognitive?.active_provider} (${d.cognitive?.active_model}) · modo=${d.cognitive?.mode} · estado=${d.cognitive?.status}`,
      `Núcleo local: ${d.local_health?.available ? "activo" : "inactivo"} (${d.local_health?.model || "local"})`,
      `Voz activa: ${d.tts?.active_provider || "n/d"} · orden=${(d.tts?.active_order || []).join("→")}`,
      `Sistema: RAM ${m.memory_rss_mb ?? 0} MB · CPU ${m.cpu_load_pct ?? "n/d"}% · Temp ${tempStr} · etapa=${rt.stage || "reposo"}`,
      errs ? `Errores recientes:\n${errs}` : "Errores recientes: ninguno.",
      acts ? `Últimas herramientas autónomas:\n${acts}` : "Herramientas autónomas: sin ejecuciones recientes.",
    ];
    if (out) out.textContent = lines.join("\n");
  } catch (err) {
    if (out) out.textContent = "Error al leer diagnóstico técnico: " + err.message;
  }
}
el("btn-full-diag")?.addEventListener("click", refreshFullDiagnostics);

const profileSelect = el("graphics-profile");
const ringsSelect = el("rings-count");
const speedSlider = el("rings-speed");
const intensitySlider = el("rings-intensity");
if (profileSelect) {
  profileSelect.value = localStorage.getItem("seraph.graphicsProfile") || "auto";
  profileSelect.onchange = () => configureGraphics({ profile: profileSelect.value });
}
if (ringsSelect) {
  ringsSelect.value = localStorage.getItem("seraph.ringsCount") || "9";
  ringsSelect.onchange = () => configureGraphics({ ringCount: Number(ringsSelect.value) });
}
if (speedSlider) {
  speedSlider.value = localStorage.getItem("seraph.speedMultiplier") || "1.0";
  speedSlider.oninput = () => configureGraphics({ speedMultiplier: Number(speedSlider.value) });
}
if (intensitySlider) {
  intensitySlider.value = localStorage.getItem("seraph.intensityMultiplier") || "1.0";
  intensitySlider.oninput = () => configureGraphics({ intensityMultiplier: Number(intensitySlider.value) });
}

async function refreshMetrics() {
  try {
    const r = await fetch("/api/metrics");
    if (!r.ok) return;
    const m = await r.json();
    const ttfa = m.stages?.tiempo_primer_audio?.last_ms;
    const genMs = m.stages?.modelo_gemini?.last_ms || m.stages?.modelo_texto?.last_ms || m.stages?.herramienta_cientifica?.last_ms;
    const parts = [`RAM: ${m.memory_rss_mb} MB`];
    if (m.cpu_temp_c !== null && m.cpu_temp_c !== undefined) parts.push(`Temp: ${m.cpu_temp_c} °C`);
    if (genMs !== undefined) parts.push(`generación: ${genMs} ms`);
    if (ttfa !== undefined) parts.push(`TTFA: ${ttfa} ms`);
    el("server-metrics").textContent = "Telemetría · " + parts.join(" · ");
  } catch {}
}

// ---------- Ficha personal clásica ----------
let revision;
async function loadProfile() {
  try {
    const resp = await fetch("/api/profile");
    if (!resp.ok) throw Error();
    const p = await resp.json();
    el("note").value = p.note;
    revision = p.revision;
    el("note").disabled = el("save").disabled = false;
    el("saved").textContent = "Nota cargada.";
  } catch {
    el("saved").textContent = "No se pudo leer la nota.";
  }
}
el("reload").onclick = loadProfile;
el("save").onclick = async () => {
  el("save").disabled = true;
  try {
    const response = await fetch("/api/profile", {
      method: "PUT",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ note: el("note").value, revision }),
    });
    const result = await response.json();
    if (!response.ok) throw Error(typeof result.detail === "string" ? result.detail : "No se pudo guardar.");
    revision = result.revision;
    el("saved").textContent = "Nota guardada.";
  } catch (err) {
    el("saved").textContent = err.message;
  } finally {
    el("save").disabled = false;
  }
};

// ---------- Secuencia real de arranque (saludo UNA sola vez por sesión) ----------
async function runBootSequence() {
  const screen = el("boot-screen");
  const list = el("boot-list");
  if (!screen || !list) {
    document.body.classList.remove("booting");
    return;
  }
  setBootProgress(0.05);
  const tStart = performance.now();

  let bootData = null;
  try {
    const resp = await fetch("/api/boot-status");
    if (resp.ok) bootData = await resp.json();
  } catch {}

  if (bootData?.cognitive) updateCognitivePill(bootData.cognitive);
  if (bootData?.voice_active) updateVoicePill(bootData.voice_active);

  const subs = bootData?.subsystems || [
    { label: "Núcleo cognitivo SERAPH", ready: true, detail: "Inicializado" },
  ];
  list.replaceChildren();

  for (let i = 0; i < subs.length; i++) {
    const item = subs[i];
    const li = document.createElement("li");
    li.className = item.ready ? "boot-item ok" : "boot-item warn";
    li.textContent = `${item.ready ? "●" : "○"} ${item.label} — ${item.detail}`;
    list.append(li);
    setBootProgress(0.24 + ((i + 1) / subs.length) * 0.76);
    await new Promise((r) => setTimeout(r, 85));
  }

  const elapsed = performance.now() - tStart;
  if (elapsed < 700) await new Promise((r) => setTimeout(r, 700 - elapsed));

  setBootProgress(1.0);
  screen.classList.add("done");
  document.body.classList.remove("booting");
  setTimeout(() => { screen.hidden = true; }, 420);

  // Saludo inicial estrictamente UNA vez por sesión (nunca se repite en reconexiones o fallos)
  const alreadyGreeted = sessionStorage.getItem("seraph.greeted") === "1";
  if (!alreadyGreeted && bootData?.voice_greeting_available && el("read")?.checked) {
    sessionStorage.setItem("seraph.greeted", "1");
    const chosenProvider = bootData.voice_active === "fish" ? "fish" : "piper";
    try {
      await unlockAudio();
      const resp = await fetch("/api/tts/sample", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ provider: chosenProvider, text: "SERAPH en línea. ¿En qué trabajamos hoy?" }),
      });
      if (resp.ok) {
        const sample = await resp.json();
        setSubtitle("SERAPH en línea. ¿En qué trabajamos hoy?");
        void output.playSample(sample).catch(() => {});
      }
    } catch {
      setSubtitle("SERAPH en línea. Tocá el micrófono o escribí para comenzar.");
    }
  }
}

// ---------- Arranque ----------
el("mic").disabled = true;
setMode("entity");
connect();
loadProfile();
void loadStructuredProfile();
void loadConversations();
void refreshMetrics();
updateBrowserVoicesUI();
void runBootSequence();

fetch("/api/status").then((r) => r.json()).then((s) => {
  cameraControl.setEdge(s.camera_edge);
  if (s.cognitive) updateCognitivePill(s.cognitive);
  if (s.tts_active) updateVoicePill(s.tts_active);
  if (s.tts_override && el("tts-provider-select")) el("tts-provider-select").value = s.tts_override;
  if (s.appearance) applyAppearance(s.appearance);
  else {
    if (!localStorage.getItem("seraph.graphicsProfile") && s.graphics_profile && profileSelect) {
      profileSelect.value = s.graphics_profile;
      configureGraphics({ profile: s.graphics_profile });
    }
    if (!localStorage.getItem("seraph.ringsCount") && s.rings_count && ringsSelect) {
      ringsSelect.value = String(s.rings_count);
      configureGraphics({ ringCount: s.rings_count });
    }
  }
  window.__seraphSubtitleScale = applySubtitleScale;
  const labels = { chat: "Local", vision: "Visión", stt: "Transcripción", tts: "Voz" };
  el("providers").textContent = Object.entries(s.services || {}).map(([k, v]) => labels[k] + " · " + v.model + " · " + v.network).join("\n");
  el("tts-info").textContent = s.voice ? "Voz primaria · " + s.voice.provider + ". " + (s.voice.reason || "") : "";
}).catch(() => {});

window.addEventListener("pagehide", () => { releaseMic(); silence(); });
