/**
 * SERAPH Chronos — Temporizador Holográfico Inteligente.
 *
 * - Reloj monotónico real (`performance.now()`) completamente desacoplado del bucle visual RAF
 *   (jamás pierde precisión ante caídas de FPS ni cambios de pestaña).
 * - Persistencia activa a través de Math Studio, Laboratorio, Cámara y todas las vistas.
 * - Tres modos de visualización fluidos:
 *     1) `fullscreen`: pantalla completa holográfica con anillos orbitales SERAPH.
 *     2) `floating`: ventana flotante arrastrable y redimensionable sin obstruir el contenido matemático.
 *     3) `minimized`: píldora holográfica compacta con anillo de progreso en vivo.
 * - Transición suave y señal sonora armónica discreta al completar, coordinando la pregunta de voz con SERAPH.
 */

const STORAGE_KEY = "seraph.chronos.v1";

// Carga perezosa de Three.js para anillos orbitales 3D holográficos + partículas de profundidad +Z
let _threePromise = null;
function loadThreeAsync() {
  if (!_threePromise) {
    _threePromise = import("/static/vendor/three/three.module.js").catch(() => null);
  }
  return _threePromise;
}

function clamp(v, lo, hi) {
  return Math.max(lo, Math.min(hi, v));
}

function formatClock(secFloat) {
  const sTot = Math.max(0, Math.ceil(secFloat - 0.05));
  const h = Math.floor(sTot / 3600);
  const m = Math.floor((sTot % 3600) / 60);
  const s = sTot % 60;
  const pad = (n) => String(n).padStart(2, "0");
  return h > 0 ? `${pad(h)}:${pad(m)}:${pad(s)}` : `${pad(m)}:${pad(s)}`;
}

function playChronosCompleteChime() {
  try {
    const AudioCtx = window.AudioContext || window.webkitAudioContext;
    if (!AudioCtx) return;
    const ctx = new AudioCtx();
    const now = ctx.currentTime;
    const notes = [
      [523.25, 0.0, 0.55, 0.09],
      [659.25, 0.14, 0.55, 0.08],
      [783.99, 0.28, 0.65, 0.08],
      [1046.5, 0.44, 0.9, 0.07],
    ];
    for (const [freq, delay, dur, peak] of notes) {
      const osc = ctx.createOscillator();
      const gain = ctx.createGain();
      osc.type = "sine";
      osc.frequency.setValueAtTime(freq, now + delay);
      gain.gain.setValueAtTime(0.0001, now + delay);
      gain.gain.linearRampToValueAtTime(peak, now + delay + 0.025);
      gain.gain.exponentialRampToValueAtTime(0.0001, now + delay + dur);
      osc.connect(gain);
      gain.connect(ctx.destination);
      osc.start(now + delay);
      osc.stop(now + delay + dur + 0.04);
    }
    setTimeout(() => {
      try { ctx.close(); } catch {}
    }, 1700);
  } catch {}
}

function buildTicksMarkup() {
  let out = "";
  for (let i = 0; i < 60; i++) {
    const ang = (i * 6 - 90) * (Math.PI / 180);
    const major = i % 5 === 0;
    const r1 = major ? 113 : 117;
    const r2 = 122;
    const x1 = (130 + r1 * Math.cos(ang)).toFixed(1);
    const y1 = (130 + r1 * Math.sin(ang)).toFixed(1);
    const x2 = (130 + r2 * Math.cos(ang)).toFixed(1);
    const y2 = (130 + r2 * Math.sin(ang)).toFixed(1);
    out += `<line x1="${x1}" y1="${y1}" x2="${x2}" y2="${y2}" class="${major ? "chr-tick-major" : "chr-tick-minor"}" />`;
  }
  return out;
}

export function createChronosController({ onAction, onComplete } = {}) {
  let state = "idle"; // idle | running | paused | completed
  let timerId = "";
  let initialDurationS = 0;
  let totalDurationS = 0;
  let anchorRemainingS = 0;
  let anchorMonoMs = performance.now();
  let activityName = "Sesión activa";
  let purpose = "";
  let viewMode = "fullscreen"; // fullscreen (centro holográfico 3D) | floating | minimized
  let awaitingDecision = false;
  let completionMessage = "";
  let completedNotifiedId = "";
  let tiltTargetX = 0;
  let tiltTargetY = 0;
  let tiltCurX = 0;
  let tiltCurY = 0;
  let holo3d = null; // { renderer, scene, camera, rings, particles, cone, dispose }

  // Posición y tamaño persistentes de la ventana flotante
  let floatPos = { right: 20, top: 72, x: null, y: null };
  let floatWidth = 328;

  let host = null;
  let card = null;
  let refs = {};
  let rafId = 0;
  let watchdogId = 0;
  let lastPersistMs = 0;

  // --- Cálculo puramente monotónico del tiempo (desacoplado de FPS / RAF) ---
  function computeMetrics() {
    if (state === "idle") {
      return { remainingS: 0, elapsedS: 0, progressPct: 0, visualPhase: "idle" };
    }
    let rem = anchorRemainingS;
    if (state === "running") {
      const dtS = Math.max(0, (performance.now() - anchorMonoMs) / 1000.0);
      rem = Math.max(0, anchorRemainingS - dtS);
    }
    const tot = Math.max(1, totalDurationS);
    const elapsed = clamp(tot - rem, 0, tot);
    const pct = state === "completed" ? 100 : clamp((elapsed / tot) * 100, 0, 100);
    let visualPhase = state;
    if (state === "running") {
      if (rem <= Math.min(15, tot * 0.1)) visualPhase = "critical";
      else if (rem <= Math.min(60, tot * 0.22)) visualPhase = "warning";
    }
    return { remainingS: rem, elapsedS: elapsed, progressPct: pct, visualPhase };
  }

  function getSnapshot() {
    const m = computeMetrics();
    return {
      timer_id: timerId,
      state,
      initial_duration_s: initialDurationS,
      total_duration_s: totalDurationS,
      remaining_s: Number(m.remainingS.toFixed(3)),
      elapsed_s: Number(m.elapsedS.toFixed(3)),
      progress_pct: Number(m.progressPct.toFixed(1)),
      remaining_clock: formatClock(m.remainingS),
      elapsed_clock: formatClock(m.elapsedS),
      activity_name: activityName,
      purpose,
      view_mode: viewMode,
      awaiting_decision: awaitingDecision,
      visual_phase: m.visualPhase,
    };
  }

  function persistState() {
    try {
      const m = computeMetrics();
      sessionStorage.setItem(
        STORAGE_KEY,
        JSON.stringify({
          timerId,
          state,
          initialDurationS,
          totalDurationS,
          remainingS: m.remainingS,
          savedEpochMs: Date.now(),
          activityName,
          purpose,
          viewMode,
          awaitingDecision,
          completionMessage,
          completedNotifiedId,
          floatPos,
          floatWidth,
        })
      );
    } catch {}
  }

  function restoreFromSession() {
    try {
      const raw = sessionStorage.getItem(STORAGE_KEY);
      if (!raw) return;
      const d = JSON.parse(raw);
      if (!d || typeof d !== "object") return;
      if (d.floatPos && typeof d.floatPos === "object") floatPos = { ...floatPos, ...d.floatPos };
      if (Number.isFinite(Number(d.floatWidth))) floatWidth = clamp(Number(d.floatWidth), 252, 480);
      if (!d.state || d.state === "idle") return;
      timerId = String(d.timerId || "");
      initialDurationS = Number(d.initialDurationS) || 0;
      totalDurationS = Number(d.totalDurationS) || 0;
      activityName = String(d.activityName || "Sesión activa");
      purpose = String(d.purpose || "");
      viewMode = ["fullscreen", "floating", "minimized"].includes(d.viewMode) ? d.viewMode : "floating";
      awaitingDecision = Boolean(d.awaitingDecision);
      completionMessage = String(d.completionMessage || "");
      completedNotifiedId = String(d.completedNotifiedId || "");

      let rem = Math.max(0, Number(d.remainingS) || 0);
      if (d.state === "running" && Number.isFinite(Number(d.savedEpochMs))) {
        const dtS = Math.max(0, (Date.now() - Number(d.savedEpochMs)) / 1000.0);
        rem = Math.max(0, rem - dtS);
      }
      anchorRemainingS = rem;
      anchorMonoMs = performance.now();
      state = d.state === "running" && rem <= 0 ? "completed" : d.state;
      if (state === "completed") awaitingDecision = true;
      ensureMounted();
      syncDomLayout();
      startWatchdog();
      if (state !== "idle") startRaf();
    } catch {}
  }

  function applyFloatingBounds() {
    if (!card || viewMode !== "floating") return;
    const vw = window.innerWidth;
    const vh = window.innerHeight;
    const w = clamp(floatWidth, 252, Math.min(480, vw - 24));
    card.style.width = `${Math.round(w)}px`;
    if (floatPos.x !== null && floatPos.y !== null) {
      const cx = clamp(floatPos.x, 8, Math.max(8, vw - w - 8));
      const cy = clamp(floatPos.y, 56, Math.max(56, vh - 160));
      card.style.left = `${Math.round(cx)}px`;
      card.style.top = `${Math.round(cy)}px`;
      card.style.right = "auto";
    } else {
      card.style.left = "auto";
      card.style.right = `${floatPos.right ?? 20}px`;
      card.style.top = `${floatPos.top ?? 72}px`;
    }
  }

  function ensureMounted() {
    if (host && document.body.contains(host)) return;
    host = document.createElement("div");
    host.id = "seraph-chronos-host";
    host.className = "chronos-host";
    host.hidden = true;
    host.setAttribute("role", "region");
    host.setAttribute("aria-label", "SERAPH Chronos Temporizador Holográfico");

    const backdrop = document.createElement("div");
    backdrop.className = "chronos-backdrop";
    backdrop.onclick = () => {
      if (viewMode === "fullscreen") setModeLocal("floating");
    };

    card = document.createElement("section");
    card.id = "seraph-chronos-card";
    card.className = "chronos-card";

    card.innerHTML = `
      <header class="chronos-head" id="chronos-drag-handle" title="Arrastra para mover sin obstruir el laboratorio">
        <div class="chronos-brand">
          <span class="chronos-dot"></span>
          <span class="chronos-tag">SERAPH · CHRONOS</span>
          <span class="chronos-state-pill" id="chronos-state-pill">ACTIVO</span>
        </div>
        <div class="chronos-mode-btns">
          <button type="button" class="chr-icon-btn" id="chronos-btn-min" title="Minimizar">—</button>
          <button type="button" class="chr-icon-btn" id="chronos-btn-float" title="Ventana flotante">❐</button>
          <button type="button" class="chr-icon-btn" id="chronos-btn-full" title="Pantalla completa holográfica">⛶</button>
          <button type="button" class="chr-icon-btn chr-close" id="chronos-btn-stop" title="Terminar sesión">✕</button>
        </div>
      </header>

      <div class="chronos-body">
        <div class="chronos-3d-stage" id="chronos-3d-stage">
          <canvas class="chronos-3d-canvas" id="chronos-3d-canvas" aria-hidden="true"></canvas>
          <div class="chronos-holo-backplate" aria-hidden="true"></div>
          <div class="chronos-dial-wrap">
            <svg class="chronos-svg" viewBox="0 0 260 260" aria-hidden="true">
              <defs>
                <linearGradient id="chronosArcGrad" x1="0%" y1="0%" x2="100%" y2="100%">
                  <stop offset="0%" stop-color="#4df3e3" />
                  <stop offset="60%" stop-color="#7ef9ec" />
                  <stop offset="100%" stop-color="#f4c46b" />
                </linearGradient>
                <linearGradient id="chronosWarnGrad" x1="0%" y1="0%" x2="100%" y2="100%">
                  <stop offset="0%" stop-color="#f4c46b" />
                  <stop offset="100%" stop-color="#ff8a5b" />
                </linearGradient>
              </defs>
              <g class="chr-ticks">${buildTicksMarkup()}</g>
              <g class="chr-orbit-outer">
                <circle cx="130" cy="130" r="106" class="chr-ring-gold-dashed" />
                <circle cx="236" cy="130" r="3.2" class="chr-node-gold" />
                <circle cx="77" cy="221.8" r="2.6" class="chr-node-cyan" />
                <circle cx="77" cy="38.2" r="2.6" class="chr-node-gold" />
              </g>
              <g class="chr-orbit-inner">
                <circle cx="130" cy="130" r="76" class="chr-ring-cyan-thin" />
                <circle cx="206" cy="130" r="2.5" class="chr-node-cyan" />
                <circle cx="54" cy="130" r="2.5" class="chr-node-cyan" />
              </g>
              <circle cx="130" cy="130" r="92" class="chr-progress-track" />
              <circle cx="130" cy="130" r="92" class="chr-progress-arc" id="chronos-progress-arc"
                      transform="rotate(-90 130 130)" />
              <circle cx="130" cy="130" r="64" class="chr-core-halo" />
            </svg>
            <div class="chronos-center-readout">
              <div class="chronos-clock" id="chronos-clock">00:00</div>
              <div class="chronos-pct" id="chronos-pct">0%</div>
              <div class="chronos-elapsed" id="chronos-elapsed">Transcurrido 00:00</div>
            </div>
          </div>
        </div>

        <div class="chronos-info">
          <h3 class="chronos-activity" id="chronos-activity">Sesión activa</h3>
          <p class="chronos-purpose" id="chronos-purpose"></p>
          <p class="chronos-complete-banner" id="chronos-complete-banner" hidden></p>
        </div>

        <div class="chronos-actions" id="chronos-actions-live">
          <button type="button" class="chr-btn" id="chronos-btn-toggle">⏸ Pausar</button>
          <button type="button" class="chr-btn" id="chronos-btn-ext5">+5 min</button>
          <button type="button" class="chr-btn" id="chronos-btn-restart">↺ Reiniciar</button>
        </div>

        <div class="chronos-actions chronos-actions-done" id="chronos-actions-done" hidden>
          <button type="button" class="chr-btn chr-btn-gold" id="chronos-btn-done-ext5">+5 min</button>
          <button type="button" class="chr-btn chr-btn-gold" id="chronos-btn-done-ext10">+10 min</button>
          <button type="button" class="chr-btn" id="chronos-btn-done-restart">↺ Reiniciar</button>
          <button type="button" class="chr-btn chr-btn-danger" id="chronos-btn-done-finish">Terminar</button>
        </div>
      </div>

      <div class="chronos-mini-bar" id="chronos-mini-bar" hidden>
        <svg class="chronos-mini-svg" viewBox="0 0 36 36" aria-hidden="true">
          <circle cx="18" cy="18" r="14" class="chr-mini-track" />
          <circle cx="18" cy="18" r="14" class="chr-mini-arc" id="chronos-mini-arc" transform="rotate(-90 18 18)" />
        </svg>
        <div class="chronos-mini-meta">
          <strong class="chronos-mini-clock" id="chronos-mini-clock">00:00</strong>
          <span class="chronos-mini-name" id="chronos-mini-name">Sesión</span>
        </div>
        <button type="button" class="chr-icon-btn" id="chronos-mini-toggle" title="Pausar / Reanudar">⏸</button>
        <button type="button" class="chr-icon-btn" id="chronos-mini-expand" title="Expandir">❐</button>
      </div>

      <div class="chronos-resize-grip" id="chronos-resize-grip" title="Arrastra para redimensionar"></div>
    `;

    host.append(backdrop, card);
    document.body.append(host);

    refs = {
      dragHandle: card.querySelector("#chronos-drag-handle"),
      statePill: card.querySelector("#chronos-state-pill"),
      progressArc: card.querySelector("#chronos-progress-arc"),
      miniArc: card.querySelector("#chronos-mini-arc"),
      clock: card.querySelector("#chronos-clock"),
      pct: card.querySelector("#chronos-pct"),
      elapsed: card.querySelector("#chronos-elapsed"),
      activity: card.querySelector("#chronos-activity"),
      purpose: card.querySelector("#chronos-purpose"),
      completeBanner: card.querySelector("#chronos-complete-banner"),
      actionsLive: card.querySelector("#chronos-actions-live"),
      actionsDone: card.querySelector("#chronos-actions-done"),
      btnToggle: card.querySelector("#chronos-btn-toggle"),
      btnExt5: card.querySelector("#chronos-btn-ext5"),
      btnRestart: card.querySelector("#chronos-btn-restart"),
      btnDoneExt5: card.querySelector("#chronos-btn-done-ext5"),
      btnDoneExt10: card.querySelector("#chronos-btn-done-ext10"),
      btnDoneRestart: card.querySelector("#chronos-btn-done-restart"),
      btnDoneFinish: card.querySelector("#chronos-btn-done-finish"),
      btnMin: card.querySelector("#chronos-btn-min"),
      btnFloat: card.querySelector("#chronos-btn-float"),
      btnFull: card.querySelector("#chronos-btn-full"),
      btnStop: card.querySelector("#chronos-btn-stop"),
      miniBar: card.querySelector("#chronos-mini-bar"),
      miniClock: card.querySelector("#chronos-mini-clock"),
      miniName: card.querySelector("#chronos-mini-name"),
      miniToggle: card.querySelector("#chronos-mini-toggle"),
      miniExpand: card.querySelector("#chronos-mini-expand"),
      resizeGrip: card.querySelector("#chronos-resize-grip"),
      body: card.querySelector(".chronos-body"),
      stage3d: card.querySelector("#chronos-3d-stage"),
      canvas3d: card.querySelector("#chronos-3d-canvas"),
    };

    // Paralaje 3D estereoscópico interactivo (da la sensación de holograma emergiendo de la pantalla)
    card.addEventListener("pointermove", (e) => {
      if (viewMode === "minimized") return;
      const r = card.getBoundingClientRect();
      if (r.width < 10 || r.height < 10) return;
      const nx = ((e.clientX - r.left) / r.width) * 2 - 1;
      const ny = ((e.clientY - r.top) / r.height) * 2 - 1;
      tiltTargetY = clamp(nx * 10.5, -11, 11);
      tiltTargetX = clamp(-ny * 9.0, -10, 10);
    });
    card.addEventListener("pointerleave", () => {
      tiltTargetX = 0;
      tiltTargetY = 0;
    });

    // Inicializar proyector holográfico 3D Three.js (anillos giroscópicos + partículas proyectadas hacia +Z)
    void initHolo3D();

    const ARC_CIRC = 2 * Math.PI * 92;
    const MINI_CIRC = 2 * Math.PI * 14;
    refs.progressArc.style.strokeDasharray = `${ARC_CIRC.toFixed(2)}`;
    refs.miniArc.style.strokeDasharray = `${MINI_CIRC.toFixed(2)}`;
    refs.ARC_CIRC = ARC_CIRC;
    refs.MINI_CIRC = MINI_CIRC;

    // Botones de modo
    refs.btnMin.onclick = () => setModeLocal("minimized");
    refs.btnFloat.onclick = () => setModeLocal("floating");
    refs.btnFull.onclick = () => setModeLocal("fullscreen");
    refs.miniExpand.onclick = () => setModeLocal("floating");
    refs.btnStop.onclick = () => triggerAction("stop");

    // Botones de control temporal
    const onTogglePause = () => triggerAction(state === "paused" ? "resume" : "pause");
    refs.btnToggle.onclick = onTogglePause;
    refs.miniToggle.onclick = onTogglePause;
    refs.btnExt5.onclick = () => triggerAction("extend", { duration_s: 300 });
    refs.btnRestart.onclick = () => triggerAction("restart");
    refs.btnDoneExt5.onclick = () => triggerAction("extend", { duration_s: 300 });
    refs.btnDoneExt10.onclick = () => triggerAction("extend", { duration_s: 600 });
    refs.btnDoneRestart.onclick = () => triggerAction("restart");
    refs.btnDoneFinish.onclick = () => triggerAction("stop");

    // Arrastre fluido en modo flotante (sin obstruir el laboratorio)
    let dragInfo = null;
    refs.dragHandle.addEventListener("pointerdown", (e) => {
      if (viewMode !== "floating" || e.target.closest("button")) return;
      const rect = card.getBoundingClientRect();
      dragInfo = { startX: e.clientX, startY: e.clientY, origX: rect.left, origY: rect.top };
      refs.dragHandle.setPointerCapture(e.pointerId);
    });
    refs.dragHandle.addEventListener("pointermove", (e) => {
      if (!dragInfo) return;
      floatPos.x = dragInfo.origX + (e.clientX - dragInfo.startX);
      floatPos.y = dragInfo.origY + (e.clientY - dragInfo.startY);
      applyFloatingBounds();
    });
    const endDrag = () => {
      if (!dragInfo) return;
      dragInfo = null;
      persistState();
    };
    refs.dragHandle.addEventListener("pointerup", endDrag);
    refs.dragHandle.addEventListener("pointercancel", endDrag);

    // Redimensionado fluido en modo flotante
    let resizeInfo = null;
    refs.resizeGrip.addEventListener("pointerdown", (e) => {
      if (viewMode !== "floating") return;
      e.preventDefault();
      resizeInfo = { startX: e.clientX, startW: card.getBoundingClientRect().width };
      refs.resizeGrip.setPointerCapture(e.pointerId);
    });
    refs.resizeGrip.addEventListener("pointermove", (e) => {
      if (!resizeInfo) return;
      floatWidth = clamp(resizeInfo.startW + (e.clientX - resizeInfo.startX), 252, Math.min(480, window.innerWidth - 24));
      applyFloatingBounds();
    });
    const endResize = () => {
      if (!resizeInfo) return;
      resizeInfo = null;
      persistState();
    };
    refs.resizeGrip.addEventListener("pointerup", endResize);
    refs.resizeGrip.addEventListener("pointercancel", endResize);

    window.addEventListener("resize", () => {
      if (viewMode === "floating") applyFloatingBounds();
    });
    window.addEventListener("keydown", (e) => {
      if (e.key === "Escape" && state !== "idle" && viewMode === "fullscreen") {
        setModeLocal("floating");
      }
    });
  }

  function triggerAction(action, extra = {}) {
    if (action === "pause" && state === "running") {
      anchorRemainingS = computeMetrics().remainingS;
      anchorMonoMs = performance.now();
      state = "paused";
    } else if (action === "resume" && state === "paused") {
      anchorMonoMs = performance.now();
      state = "running";
    } else if (action === "extend") {
      const add = Number(extra.duration_s) || 300;
      const curRem = computeMetrics().remainingS;
      totalDurationS += add;
      anchorRemainingS = curRem + add;
      anchorMonoMs = performance.now();
      state = "running";
      awaitingDecision = false;
      completedNotifiedId = "";
    } else if (action === "restart") {
      const dur = initialDurationS > 0 ? initialDurationS : 300;
      totalDurationS = dur;
      anchorRemainingS = dur;
      anchorMonoMs = performance.now();
      state = "running";
      awaitingDecision = false;
      completedNotifiedId = "";
    } else if (action === "stop") {
      state = "idle";
      anchorRemainingS = 0;
      awaitingDecision = false;
      stopLoops();
    }
    syncDomLayout();
    renderVisualFrame();
    persistState();
    if (state !== "idle") {
      startWatchdog();
      startRaf();
    }
    try { onAction?.({ action, ...extra, snapshot: getSnapshot() }); } catch {}
  }

  function setModeLocal(nextMode) {
    if (!["fullscreen", "floating", "minimized"].includes(nextMode)) return;
    viewMode = nextMode;
    syncDomLayout();
    renderVisualFrame();
    persistState();
    try { onAction?.({ action: "set_mode", mode: viewMode, snapshot: getSnapshot() }); } catch {}
  }

  function syncDomLayout() {
    if (!host || !card) return;
    const active = state !== "idle";
    host.hidden = !active;
    if (!active) return;

    host.dataset.mode = viewMode;
    host.dataset.state = state;
    card.dataset.mode = viewMode;
    card.dataset.state = state;

    const isMini = viewMode === "minimized";
    refs.body.hidden = isMini;
    refs.dragHandle.hidden = isMini;
    refs.resizeGrip.hidden = viewMode !== "floating";
    refs.miniBar.hidden = !isMini;

    if (viewMode === "floating") {
      applyFloatingBounds();
    } else {
      card.style.left = "";
      card.style.top = "";
      card.style.right = "";
      card.style.width = "";
    }

    refs.activity.textContent = activityName || "Sesión activa";
    refs.miniName.textContent = activityName || "Sesión";
    const normStr = (s) => String(s || "").normalize("NFD").replace(/[\u0300-\u036f]/g, "").replace(/^(?:la|el|los|las)\s+/i, "").trim().toLowerCase();
    const purposeDistinct = Boolean(purpose && normStr(purpose) !== normStr(activityName));
    refs.purpose.textContent = purposeDistinct ? purpose : "";
    refs.purpose.hidden = !purposeDistinct;

    const isDone = state === "completed";
    refs.actionsLive.hidden = isDone;
    refs.actionsDone.hidden = !isDone;
    refs.completeBanner.hidden = !isDone;
    if (isDone) {
      refs.completeBanner.textContent =
        completionMessage ||
        `Tiempo completado (${activityName}). ¿Desea extender la sesión o darla por terminada?`;
    }

    refs.btnToggle.textContent = state === "paused" ? "▶ Reanudar" : "⏸ Pausar";
    refs.miniToggle.textContent = state === "paused" ? "▶" : "⏸";

    refs.btnMin.classList.toggle("is-active", viewMode === "minimized");
    refs.btnFloat.classList.toggle("is-active", viewMode === "floating");
    refs.btnFull.classList.toggle("is-active", viewMode === "fullscreen");
  }

  function handleCompletionIfNeeded() {
    if (state !== "running") return;
    const m = computeMetrics();
    if (m.remainingS <= 0.001) {
      state = "completed";
      anchorRemainingS = 0;
      anchorMonoMs = performance.now();
      awaitingDecision = true;
      if (viewMode === "minimized") viewMode = "floating";
      syncDomLayout();
      renderVisualFrame();
      persistState();
      if (completedNotifiedId !== timerId) {
        completedNotifiedId = timerId || `done-${Date.now()}`;
        playChronosCompleteChime();
        try { onComplete?.(getSnapshot()); } catch {}
      }
    }
  }

  async function initHolo3D() {
    if (holo3d || !refs.canvas3d) return;
    const THREE = await loadThreeAsync();
    if (!THREE || !refs.canvas3d) return;
    try {
      const renderer = new THREE.WebGLRenderer({ canvas: refs.canvas3d, alpha: true, antialias: true, powerPreference: "low-power" });
      renderer.setPixelRatio(Math.min(window.devicePixelRatio || 1, 1.5));
      renderer.setClearColor(0x000000, 0);

      const scene = new THREE.Scene();
      const camera = new THREE.PerspectiveCamera(42, 1, 0.1, 40);
      camera.position.set(0, 0, 5.4);

      const group = new THREE.Group();
      scene.add(group);

      // 3 anillos giroscópicos 3D inclinados que cruzan delante (+Z) y detrás (-Z) del dial
      const matCyan = new THREE.MeshBasicMaterial({ color: 0x4df3e3, transparent: true, opacity: 0.42, blending: THREE.AdditiveBlending, depthWrite: false });
      const matGold = new THREE.MeshBasicMaterial({ color: 0xf4c46b, transparent: true, opacity: 0.48, blending: THREE.AdditiveBlending, depthWrite: false });
      const matHalo = new THREE.MeshBasicMaterial({ color: 0x7ef9ec, transparent: true, opacity: 0.22, blending: THREE.AdditiveBlending, depthWrite: false });

      const ringOuter = new THREE.Mesh(new THREE.TorusGeometry(1.92, 0.018, 10, 72), matCyan);
      ringOuter.rotation.set(0.62, 0.35, 0);
      const ringMid = new THREE.Mesh(new THREE.TorusGeometry(1.56, 0.022, 10, 64), matGold);
      ringMid.rotation.set(-0.78, 0.45, 0.3);
      const ringFront = new THREE.Mesh(new THREE.TorusGeometry(1.24, 0.014, 10, 56), matHalo);
      ringFront.position.z = 0.55;
      ringFront.rotation.set(0.32, -0.52, 0);
      group.add(ringOuter, ringMid, ringFront);

      // Cono de proyección holográfica saliendo desde el fondo hacia el observador (+Z)
      const coneGeo = new THREE.ConeGeometry(2.15, 2.8, 32, 1, true);
      const coneMat = new THREE.MeshBasicMaterial({
        color: 0x4df3e3,
        transparent: true,
        opacity: 0.065,
        side: THREE.DoubleSide,
        blending: THREE.AdditiveBlending,
        depthWrite: false,
      });
      const cone = new THREE.Mesh(coneGeo, coneMat);
      cone.rotation.x = -Math.PI / 2;
      cone.position.z = -1.2;
      group.add(cone);

      // Partículas luminosas viajando hacia +Z (ilusión óptica de luz proyectada fuera de la pantalla)
      const pCount = 64;
      const pPos = new Float32Array(pCount * 3);
      for (let i = 0; i < pCount; i++) {
        const ang = Math.random() * Math.PI * 2;
        const rad = 0.55 + Math.random() * 1.65;
        pPos[i * 3] = Math.cos(ang) * rad;
        pPos[i * 3 + 1] = Math.sin(ang) * rad;
        pPos[i * 3 + 2] = -2.2 + Math.random() * 4.2;
      }
      const pGeo = new THREE.BufferGeometry();
      pGeo.setAttribute("position", new THREE.BufferAttribute(pPos, 3));
      const pMat = new THREE.PointsMaterial({
        color: 0x8df8ee,
        size: 0.055,
        transparent: true,
        opacity: 0.72,
        blending: THREE.AdditiveBlending,
        depthWrite: false,
      });
      const particles = new THREE.Points(pGeo, pMat);
      group.add(particles);

      holo3d = {
        renderer, scene, camera, group, ringOuter, ringMid, ringFront, cone, particles, pPos,
        matCyan, matGold, pMat, lastW: 0, lastH: 0,
        dispose() {
          try {
            renderer.dispose();
            pGeo.dispose();
            coneGeo.dispose();
          } catch {}
        },
      };
    } catch {
      holo3d = null;
    }
  }

  function stepHolo3D(visualPhase) {
    if (!refs.stage3d || viewMode === "minimized") return;
    const tSec = performance.now() * 0.001;
    // Respiración 3D sutil + paralaje suave del puntero
    const breathX = Math.sin(tSec * 0.9) * 2.4;
    const breathY = Math.cos(tSec * 0.7) * 3.0;
    const tx = tiltTargetX || breathX;
    const ty = tiltTargetY || breathY;
    tiltCurX += (tx - tiltCurX) * 0.1;
    tiltCurY += (ty - tiltCurY) * 0.1;
    refs.stage3d.style.transform = `rotateX(${tiltCurX.toFixed(2)}deg) rotateY(${tiltCurY.toFixed(2)}deg)`;

    if (!holo3d || !refs.canvas3d) return;
    const rect = refs.stage3d.getBoundingClientRect();
    const w = Math.max(180, Math.round(rect.width || 320));
    const h = Math.max(180, Math.round(rect.height || 320));
    if (w !== holo3d.lastW || h !== holo3d.lastH) {
      holo3d.lastW = w;
      holo3d.lastH = h;
      holo3d.renderer.setSize(w, h, false);
      holo3d.camera.aspect = w / h;
      holo3d.camera.updateProjectionMatrix();
    }

    const speed = state === "paused" ? 0.12 : (visualPhase === "critical" ? 1.85 : 1.0);
    holo3d.ringOuter.rotation.z += 0.009 * speed;
    holo3d.ringOuter.rotation.x = 0.62 + Math.sin(tSec * 0.6) * 0.14;
    holo3d.ringMid.rotation.z -= 0.013 * speed;
    holo3d.ringMid.rotation.y = 0.45 + Math.cos(tSec * 0.5) * 0.16;
    holo3d.ringFront.rotation.z += 0.016 * speed;
    holo3d.group.rotation.y = (tiltCurY * Math.PI) / 180 * 0.65;
    holo3d.group.rotation.x = (tiltCurX * Math.PI) / 180 * 0.65;

    const accentHex = visualPhase === "critical" ? 0xff8a5b : (visualPhase === "warning" || visualPhase === "completed" ? 0xf4c46b : 0x4df3e3);
    holo3d.matCyan.color.setHex(accentHex);
    holo3d.pMat.color.setHex(accentHex);

    // Flujo continuo de partículas hacia el frente (+Z) para sensación de proyección holográfica saliente
    const posAttr = holo3d.particles.geometry.attributes.position;
    const arr = holo3d.pPos;
    const dz = 0.018 * speed;
    for (let i = 0; i < arr.length; i += 3) {
      arr[i + 2] += dz;
      if (arr[i + 2] > 2.2) arr[i + 2] = -2.2;
    }
    posAttr.needsUpdate = true;
    holo3d.renderer.render(holo3d.scene, holo3d.camera);
  }

  function renderVisualFrame() {
    if (!host || state === "idle") return;
    const m = computeMetrics();
    const clk = formatClock(m.remainingS);
    const elap = formatClock(m.elapsedS);
    const frac = clamp(m.progressPct / 100, 0, 1);

    host.dataset.phase = m.visualPhase;
    card.dataset.phase = m.visualPhase;
    stepHolo3D(m.visualPhase);

    refs.clock.textContent = clk;
    refs.miniClock.textContent = clk;
    refs.pct.textContent = `${Math.round(m.progressPct)}%`;
    refs.elapsed.textContent = `Transcurrido ${elap}`;

    const offset = refs.ARC_CIRC * (1 - frac);
    refs.progressArc.style.strokeDashoffset = `${offset.toFixed(2)}`;
    refs.progressArc.style.stroke =
      m.visualPhase === "warning" || m.visualPhase === "critical"
        ? "url(#chronosWarnGrad)"
        : "url(#chronosArcGrad)";

    const miniOffset = refs.MINI_CIRC * (1 - frac);
    refs.miniArc.style.strokeDashoffset = `${miniOffset.toFixed(2)}`;

    const pillLabels = {
      running: "EN CURSO",
      warning: "TRAMO FINAL",
      critical: "FINALIZANDO",
      paused: "PAUSADO",
      completed: "COMPLETADO",
    };
    refs.statePill.textContent = pillLabels[m.visualPhase] || "ACTIVO";
  }

  function tickRaf() {
    if (state === "idle") {
      rafId = 0;
      return;
    }
    handleCompletionIfNeeded();
    renderVisualFrame();
    const now = performance.now();
    if (now - lastPersistMs > 2000) {
      lastPersistMs = now;
      persistState();
    }
    if (state === "running") {
      rafId = requestAnimationFrame(tickRaf);
    } else {
      rafId = 0;
    }
  }

  function startRaf() {
    if (!rafId) rafId = requestAnimationFrame(tickRaf);
  }

  function startWatchdog() {
    if (watchdogId) return;
    watchdogId = setInterval(() => {
      if (state === "running") {
        handleCompletionIfNeeded();
        if (document.hidden) renderVisualFrame();
      } else if (state === "idle") {
        stopLoops();
      }
    }, 250);
  }

  function stopLoops() {
    if (rafId) {
      cancelAnimationFrame(rafId);
      rafId = 0;
    }
    if (watchdogId) {
      clearInterval(watchdogId);
      watchdogId = 0;
    }
  }

  function applyServerState(payload) {
    if (!payload || typeof payload !== "object") return getSnapshot();
    const nextState = String(payload.state || "idle");
    if (nextState === "idle") {
      state = "idle";
      anchorRemainingS = 0;
      awaitingDecision = false;
      stopLoops();
      if (host) host.hidden = true;
      persistState();
      return getSnapshot();
    }
    ensureMounted();
    const prevId = timerId;
    timerId = String(payload.timer_id || timerId || `chr-${Date.now().toString(36)}`);
    if (timerId !== prevId || nextState === "running") {
      if (nextState !== "completed") completedNotifiedId = "";
    }
    initialDurationS = Number(payload.initial_duration_s) || initialDurationS || 60;
    totalDurationS = Number(payload.total_duration_s) || initialDurationS;
    anchorRemainingS = Math.max(0, Number(payload.remaining_s ?? totalDurationS));
    anchorMonoMs = performance.now();
    state = nextState;
    activityName = String(payload.activity_name || activityName || "Sesión activa");
    purpose = String(payload.purpose ?? purpose ?? "");
    if (["fullscreen", "floating", "minimized"].includes(payload.view_mode)) {
      viewMode = payload.view_mode;
    }
    awaitingDecision = Boolean(payload.awaiting_decision);
    completionMessage = String(payload.completion_message || "");

    syncDomLayout();
    renderVisualFrame();
    persistState();
    startWatchdog();
    if (state === "running") startRaf();
    return getSnapshot();
  }

  restoreFromSession();

  const api = {
    applyServerState,
    setMode: setModeLocal,
    getSnapshot,
    isActive: () => state !== "idle",
    destroy() {
      stopLoops();
      try { holo3d?.dispose?.(); } catch {}
      holo3d = null;
      host?.remove();
      host = null;
    },
  };
  if (typeof window !== "undefined") {
    window.__SERAPH_CHRONOS__ = api;
  }
  return api;
}
