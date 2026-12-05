/**
 * Controlador de la entidad visual SERAPH (escena WebGL única persistente)
 * y del panel desplegable de los 9 anillos cognitivos.
 */
import { mountOphanim, RING_LABELS } from "./ophanim.js";

const canvas = document.getElementById("droid");

let amplitude = () => 0;
let currentMode = "entity";
let visualState = {
  state: "reposo",
  label: "Reposo",
  active_rings: [],
  ring_weights: [0.24, 0.18, 0.20, 0.18, 0.18, 0.20, 0.18, 0.26, 0.22],
  intensity: 0.34,
  cognitive_layer: "reposo",
};

export function setMeter(readAmplitude) {
  amplitude = readAmplitude;
}

export function setVisualState(next) {
  if (!next) return;
  if (typeof next === "string") {
    visualState = { ...visualState, state: next };
  } else {
    visualState = { ...visualState, ...next };
  }
  updateRingHud();
}

function updateRingHud() {
  const hud = document.getElementById("ring-hud");
  if (!hud) return;
  const active = new Set(visualState.active_rings || []);
  const weights = visualState.ring_weights || [];
  hud.querySelectorAll(".ring-pill").forEach((pill, idx) => {
    const num = idx + 1;
    const isOn = active.has(num) || (weights[idx] || 0) >= 0.65;
    pill.classList.toggle("active", isOn);
  });
}

function mountRingHud() {
  const hud = document.getElementById("ring-hud");
  if (!hud || hud.childElementCount > 0) return;
  RING_LABELS.forEach((label, idx) => {
    const pill = document.createElement("span");
    pill.className = "ring-pill";
    pill.dataset.ring = String(idx + 1);
    pill.textContent = label;
    hud.append(pill);
  });
  updateRingHud();
}

export function setMode(mode) {
  const valid = ["entity", "pedagogy", "lab", "memory"];
  const next = valid.includes(mode) ? mode : "entity";
  currentMode = next;
  const stageShell = document.getElementById("viewport");
  if (stageShell) stageShell.dataset.mode = next;
  document.body.dataset.mode = next;

  // Actualizar botones activos de la barra inferior táctil
  for (const btn of document.querySelectorAll(".dock [data-mode-btn]")) {
    const isCurrent = btn.dataset.modeBtn === next;
    btn.classList.toggle("active", isCurrent);
    if (isCurrent) btn.setAttribute("aria-current", "page");
    else btn.removeAttribute("aria-current");
  }

  // Asegurar ajuste suave del viewport WebGL tras transición CSS sin reconstruir geometrías
  if (engine) {
    engine.setGazeTarget(next === "pedagogy" ? "card" : (next === "lab" ? "lab" : "front"));
    requestAnimationFrame(() => engine.resize());
    setTimeout(() => engine.resize(), 320);
  }
  return next;
}

export function getMode() {
  return currentMode;
}

export function setRendererSuspended(flag) {
  if (engine?.setSuspended) engine.setSuspended(Boolean(flag));
}

export function toggleSheet(name, forceOpen) {
  const sheets = document.querySelectorAll(".sheet");
  let opened = null;
  for (const sh of sheets) {
    const match = sh.id === "sheet-" + name;
    const shouldShow = match ? (forceOpen !== undefined ? forceOpen : sh.hidden) : false;
    sh.hidden = !shouldShow;
    if (shouldShow) opened = name;
  }
  for (const btn of document.querySelectorAll("[data-sheet]")) {
    const isOpen = btn.dataset.sheet === opened;
    btn.classList.toggle("active", isOpen);
    btn.setAttribute("aria-expanded", String(isOpen));
  }
  return opened;
}

mountRingHud();

const savedProfile = localStorage.getItem("seraph.graphicsProfile") || "auto";
const savedRings = Number(localStorage.getItem("seraph.ringsCount")) || 9;
const savedSpeed = Number(localStorage.getItem("seraph.speedMultiplier")) || 1.0;
const savedIntensity = Number(localStorage.getItem("seraph.intensityMultiplier")) || 1.0;

const engine = mountOphanim(
  canvas,
  () => {
    const domState = document.getElementById("state")?.dataset.state || "reposo";
    return { ...visualState, state: visualState.state || domState };
  },
  () => amplitude(),
  {
    profile: savedProfile,
    ringCount: savedRings,
    speedMultiplier: savedSpeed,
    intensityMultiplier: savedIntensity,
    onMetrics(sample) {
      const perfEl = document.getElementById("perf-summary");
      if (perfEl) {
        perfEl.textContent = `Gráficos · ${sample.profile} · ${sample.rings} anillos · ${sample.fps.toFixed(0)} FPS (${sample.frame_ms.toFixed(1)} ms)`;
      }
      fetch("/api/metrics", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(sample),
      }).catch(() => {});
    },
  }
);

export function setBootProgress(p) {
  if (engine) engine.setBootProgress(p);
}

export function setExpression(spec) {
  if (engine && spec) engine.setExpression(spec);
}

export function setGazeTarget(target) {
  if (engine && target) engine.setGazeTarget(target);
}

export function triggerBlink(kind = "full") {
  if (engine) engine.triggerBlink(kind);
}

export function configureGraphics({ profile, ringCount, speedMultiplier, intensityMultiplier, ringColor, eyeColor, background, scale, particleDensity, expressiveIntensity, blinkRate, dynamism } = {}) {
  if (!engine) return;
  if (profile) {
    localStorage.setItem("seraph.graphicsProfile", profile);
    engine.setProfile(profile);
  }
  if (ringCount !== undefined && ringCount !== null) {
    const n = Math.max(3, Math.min(9, Number(ringCount)));
    localStorage.setItem("seraph.ringsCount", String(n));
    engine.setRingCount(n);
    const hud = document.getElementById("ring-hud");
    if (hud) {
      hud.querySelectorAll(".ring-pill").forEach((el, idx) => {
        el.hidden = idx >= n;
      });
    }
    const badge = document.getElementById("core-info-btn");
    if (badge) {
      badge.textContent = `◎ ${n}`;
      badge.title = `Subsistemas de los ${n} anillos`;
    }
    const popTitle = document.querySelector("#core-popover .popover-head strong");
    if (popTitle) popTitle.textContent = `Núcleo cognitivo · ${n} anillos`;
  }
  if (speedMultiplier !== undefined) {
    const s = Math.max(0.15, Math.min(2.8, Number(speedMultiplier)));
    localStorage.setItem("seraph.speedMultiplier", String(s));
    engine.setSpeedMultiplier(s);
  }
  if (intensityMultiplier !== undefined) {
    const v = Math.max(0.2, Math.min(2.2, Number(intensityMultiplier)));
    localStorage.setItem("seraph.intensityMultiplier", String(v));
    engine.setIntensityMultiplier(v);
  }
  if (ringColor !== undefined) engine.setRingColor(ringColor);
  if (eyeColor !== undefined) engine.setEyeColor(eyeColor);
  if (background !== undefined) engine.setBackground(background);
  if (scale !== undefined) engine.setScale(scale);
  if (particleDensity !== undefined) engine.setParticleDensity(particleDensity);
  if (expressiveIntensity !== undefined) engine.setExpressiveIntensity(expressiveIntensity);
  if (blinkRate !== undefined) engine.setBlinkRate(blinkRate);
  if (dynamism !== undefined) engine.setDynamism(dynamism);
}

export function applyAppearance(cfg) {
  if (!cfg) return;
  configureGraphics({
    profile: cfg.quality,
    ringCount: cfg.ring_count,
    speedMultiplier: cfg.rotation_speed,
    intensityMultiplier: cfg.glow,
    ringColor: cfg.ring_color,
    eyeColor: cfg.eye_color,
    background: cfg.background,
    scale: cfg.scale,
    particleDensity: cfg.particle_density,
    expressiveIntensity: cfg.expressive_intensity,
    blinkRate: cfg.blink_rate,
    dynamism: cfg.dynamism,
  });
}
