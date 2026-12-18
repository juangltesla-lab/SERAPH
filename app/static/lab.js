/**
 * Modo Laboratorio contextual y generativo de SERAPH.
 *
 * - Construye simulaciones deterministas desde el backend (NumPy / RK4) ajustadas al tema
 *   en discusión o solicitadas por voz/herramientas (sin forzar demos desconectadas).
 * - Muestra ecuaciones gobernantes, hipótesis, dominio, método numérico, limitaciones,
 *   estado de validación y controles paramétricos interactivos en tiempo real.
 * - Permite guardar, reiniciar, pausar/reanudar, limpiar o eliminar simulaciones, y ofrece
 *   acceso secundario al catálogo de modelos científicos.
 */
import { appendSafeMathML, appendSafeSvg, renderDefinitionSymbol, renderUniversalMath, sanitizePlainCardText } from "./markdown_math.js";
import { renderFluidsWorkbench } from "./fluids_ui.js";
import { renderCalculusWorkbench } from "./calculus_ui.js";
import { mountCadStudio } from "./cad_studio_ui.js";
import { createHilBench } from "./hil.js";
import { mountLesson } from "./lesson_motion.js";
import { studioStore } from "./studio_store.js";

function el(tag, text, cls) {
  const n = document.createElement(tag);
  if (text !== undefined) n.textContent = text;
  if (cls) n.className = cls;
  return n;
}

async function api(path, method = "GET", body, { signal } = {}) {
  let resp;
  try {
    resp = await fetch(path, {
      method,
      headers: body ? { "Content-Type": "application/json", Accept: "application/json" } : { Accept: "application/json" },
      body: body ? JSON.stringify(body) : undefined,
      signal,
    });
  } catch (err) {
    if (err?.name === "AbortError") throw err;
    throw Error("No se pudo conectar con el servidor local del laboratorio.");
  }
  const ctype = (resp.headers.get("content-type") || "").toLowerCase();
  if (!ctype.includes("application/json")) {
    const raw = (await resp.text().catch(() => "")).trim().slice(0, 140);
    throw Error(
      resp.status >= 500
        ? "Error interno temporal del laboratorio. Tu conversación y demostración siguen intactas."
        : (raw || `El laboratorio devolvió una respuesta inesperada (HTTP ${resp.status}).`)
    );
  }
  let data;
  try {
    data = await resp.json();
  } catch {
    throw Error("El laboratorio devolvió un JSON incompleto. Intenta de nuevo.");
  }
  if (!resp.ok || (data?.ok === false && !data?.ambiguous && data?.status !== "no_coverage")) {
    const stageTag = data?.stage ? `[${data.stage}] ` : "";
    const msg = typeof data?.detail === "string"
      ? data.detail
      : (typeof data?.error === "string" ? data.error : `Error del laboratorio (HTTP ${resp.status}).`);
    const err = Error(stageTag + msg);
    err.stage = data?.stage || "";
    err.errorCode = data?.error_code || "";
    throw err;
  }
  return data;
}

const CONVERSATIONAL_STYLE_RE = /^\s*(?:d[ií](?:selo|melo|lo)|rep[ií]te|expl[ií]calo|cu[eé]ntalo|m[aá]s\s+(?:corto|po[eé]tico|sencillo|breve|formal|f[aá]cil)|contin[uú]a|sigue|otra vez)\b/i;

function isScientificTopic(text) {
  const s = (text || "").trim();
  if (!s || s.length < 4) return false;
  return !CONVERSATIONAL_STYLE_RE.test(s);
}

const CAT_LABELS = {
  physical: "Físico",
  numerical: "Numérico",
  visual: "Visual",
};

function sliderControl(param, onChange) {
  const ptype = String(param.type || "number").toLowerCase();
  const cat = CAT_LABELS[param.category] || "";
  const unit = param.unit || param.units || "";

  if (ptype === "select") {
    const wrap = el("label", undefined, "lab-slider lab-select-ctrl");
    const head = el("span", undefined, "lab-slider-head");
    head.append(el("span", param.label || param.key));
    if (cat) head.append(el("small", cat, "lab-control-cat"));
    const select = document.createElement("select");
    select.dataset.paramKey = param.key;
    for (const optDef of param.options || []) {
      const opt = document.createElement("option");
      if (typeof optDef === "object" && optDef !== null) {
        opt.value = String(optDef.value);
        opt.textContent = String(optDef.label || optDef.value);
      } else {
        opt.value = String(optDef);
        opt.textContent = String(optDef);
      }
      if (opt.value === String(param.value)) opt.selected = true;
      select.append(opt);
    }
    select.onchange = () => onChange(param.key, select.value);
    wrap.append(head, select);
    return wrap;
  }

  if (ptype === "boolean") {
    const wrap = el("label", undefined, "lab-slider lab-bool-ctrl");
    const row = el("span", undefined, "lab-slider-head");
    const chk = document.createElement("input");
    chk.type = "checkbox";
    chk.dataset.paramKey = param.key;
    chk.checked = Boolean(param.value);
    chk.onchange = () => onChange(param.key, chk.checked);
    const left = el("span", undefined, "lab-bool-left");
    left.append(chk, el("span", param.label || param.key));
    row.append(left);
    if (cat) row.append(el("small", cat, "lab-control-cat"));
    wrap.append(row);
    return wrap;
  }

  const wrap = el("label", undefined, "lab-slider");
  const head = el("span", undefined, "lab-slider-head");
  const labelText = unit ? `${param.label} (${unit})` : param.label;
  const rightMeta = el("span", undefined, "lab-slider-right");
  const val = el("strong", String(param.value));
  val.dataset.paramValueFor = param.key;
  rightMeta.append(val);
  if (cat) rightMeta.append(el("small", cat, "lab-control-cat"));
  head.append(el("span", labelText), rightMeta);
  const input = document.createElement("input");
  input.type = "range";
  input.dataset.paramKey = param.key;
  input.min = String(param.min);
  input.max = String(param.max);
  input.step = String(param.step);
  input.value = String(param.value);
  input.oninput = () => {
    val.textContent = input.value;
    const numVal = param.integer ? Math.round(Number(input.value)) : Number(input.value);
    onChange(param.key, numVal);
  };
  wrap.append(head, input);
  return wrap;
}

function mountScene3D(host, sceneData) {
  const wrap = el("div", undefined, "scene3d-wrap");
  const canvas = document.createElement("canvas");
  canvas.className = "scene3d-canvas";
  canvas.width = 640;
  canvas.height = 380;
  const readout = el("div", "Escena 3D (360° libre) · Arrastrá o activá la cámara para rotar con tu mano.", "scene3d-readout");
  wrap.append(canvas, readout);

  // Matriz ortonormal 3×3 (rotación libre 360° × 360° × 360° en X, Y y Z sin tope de 180° ni gimbal lock)
  let R = [1, 0, 0, 0, 1, 0, 0, 0, 1];
  let zoom = 1.0, opacityScale = 1.0, tNorm = 0.0;
  let dragging = false, lastX = 0, lastY = 0;
  let gestureActiveHint = false;
  let rotOpsCount = 0;

  function mulMat3(A, B) {
    return [
      A[0] * B[0] + A[1] * B[3] + A[2] * B[6], A[0] * B[1] + A[1] * B[4] + A[2] * B[7], A[0] * B[2] + A[1] * B[5] + A[2] * B[8],
      A[3] * B[0] + A[4] * B[3] + A[5] * B[6], A[3] * B[1] + A[4] * B[4] + A[5] * B[7], A[3] * B[2] + A[4] * B[5] + A[5] * B[8],
      A[6] * B[0] + A[7] * B[3] + A[8] * B[6], A[6] * B[1] + A[7] * B[4] + A[8] * B[7], A[6] * B[2] + A[7] * B[5] + A[8] * B[8],
    ];
  }
  function orthonormalize(M) {
    // Re-ortonormalización Gram-Schmidt sobre filas (rx, ry, rz)
    let r0 = [M[0], M[1], M[2]], r1 = [M[3], M[4], M[5]];
    const n0 = Math.hypot(r0[0], r0[1], r0[2]) || 1;
    r0 = [r0[0] / n0, r0[1] / n0, r0[2] / n0];
    const d01 = r0[0] * r1[0] + r0[1] * r1[1] + r0[2] * r1[2];
    r1 = [r1[0] - d01 * r0[0], r1[1] - d01 * r0[1], r1[2] - d01 * r0[2]];
    const n1 = Math.hypot(r1[0], r1[1], r1[2]) || 1;
    r1 = [r1[0] / n1, r1[1] / n1, r1[2] / n1];
    const r2 = [
      r0[1] * r1[2] - r0[2] * r1[1],
      r0[2] * r1[0] - r0[0] * r1[2],
      r0[0] * r1[1] - r0[1] * r1[0],
    ];
    return [r0[0], r0[1], r0[2], r1[0], r1[1], r1[2], r2[0], r2[1], r2[2]];
  }
  function applyIncrementalRotation(dYaw = 0, dPitch = 0, dRoll = 0) {
    if (Math.abs(dYaw) > 1e-6) {
      const c = Math.cos(dYaw), s = Math.sin(dYaw);
      // Giro alrededor de eje vertical de pantalla (rz)
      R = mulMat3([c, -s, 0, s, c, 0, 0, 0, 1], R);
    }
    if (Math.abs(dPitch) > 1e-6) {
      const c = Math.cos(dPitch), s = Math.sin(dPitch);
      // Giro alrededor de eje horizontal de pantalla (rx)
      R = mulMat3([1, 0, 0, 0, c, -s, 0, s, c], R);
    }
    if (Math.abs(dRoll) > 1e-6) {
      const c = Math.cos(dRoll), s = Math.sin(dRoll);
      // Giro axial alrededor del eje de profundidad (ry)
      R = mulMat3([c, 0, -s, 0, 1, 0, s, 0, c], R);
    }
    rotOpsCount++;
    if ((rotOpsCount % 16) === 0) R = orthonormalize(R);
  }
  let panX = 0;
  let panY = 0;
  function resetView() {
    R = [1, 0, 0, 0, 1, 0, 0, 0, 1];
    applyIncrementalRotation(0.72, 0.48, 0);
    zoom = 1.0;
    panX = 0;
    panY = 0;
    draw();
  }
  applyIncrementalRotation(0.72, 0.48, 0);

  const [cx, cy, cz] = sceneData.center || [0, 0, 0];
  const span = Math.max(sceneData.span || 4, 1);

  function project([x, y, z]) {
    const nx = (x - cx) / (span * 0.65);
    const ny = (y - cy) / (span * 0.65);
    const nz = (z - cz) / (span * 0.65);
    const rx = R[0] * nx + R[1] * ny + R[2] * nz;
    const ry = R[3] * nx + R[4] * ny + R[5] * nz;
    const rz = R[6] * nx + R[7] * ny + R[8] * nz;
    const dist = 4.6;
    const persp = (dist / Math.max(0.8, dist - ry)) * zoom * (Math.min(canvas.width, canvas.height) * 0.36);
    return { x: canvas.width * 0.5 + panX + rx * persp, y: canvas.height * 0.52 + panY - rz * persp, depth: ry };
  }

  function draw() {
    const ctx = canvas.getContext("2d");
    ctx.clearRect(0, 0, canvas.width, canvas.height);
    ctx.fillStyle = "#071218";
    ctx.fillRect(0, 0, canvas.width, canvas.height);

    // 1. Ejes cartesianos X, Y, Z
    const axLen = span * 0.58;
    const orig = project([0, 0, 0]);
    for (const [end, lbl, col] of [
      [[axLen, 0, 0], "X", "#f08f73"],
      [[0, axLen, 0], "Y", "#7dc5bd"],
      [[0, 0, axLen], "Z", "#e7bf7c"],
    ]) {
      const p = project(end);
      ctx.strokeStyle = col;
      ctx.lineWidth = 1.4;
      ctx.beginPath(); ctx.moveTo(orig.x, orig.y); ctx.lineTo(p.x, p.y); ctx.stroke();
      ctx.fillStyle = col;
      ctx.font = "12px Consolas, monospace";
      ctx.fillText(lbl, p.x + 5, p.y + 4);
    }

    // 2. Planos de referencia
    for (const pl of sceneData.planes || []) {
      const pts = (pl.corners || []).map(project);
      if (pts.length === 4) {
        ctx.fillStyle = pl.color || "#5ea8c4";
        ctx.globalAlpha = 0.16 * opacityScale;
        ctx.beginPath();
        ctx.moveTo(pts[0].x, pts[0].y);
        for (let i = 1; i < 4; i++) ctx.lineTo(pts[i].x, pts[i].y);
        ctx.closePath();
        ctx.fill();
        ctx.globalAlpha = 0.45 * opacityScale;
        ctx.strokeStyle = pl.color || "#5ea8c4";
        ctx.lineWidth = 1;
        ctx.stroke();
        ctx.globalAlpha = 1;
      }
    }

    // 3. Superficies 3D (malla wireframe + relleno semitransparente)
    for (const surf of sceneData.surfaces || []) {
      const grid = surf.grid || [];
      const rows = grid.length;
      const cols = rows ? grid[0].length : 0;
      const projected = grid.map((row) => row.map(project));
      ctx.strokeStyle = surf.color || "#7dc5bd";
      ctx.globalAlpha = Math.max(0.08, Math.min(0.95, (surf.opacity || 0.4) * opacityScale));
      ctx.lineWidth = 1.0;
      for (let j = 0; j < rows; j++) {
        ctx.beginPath();
        for (let i = 0; i < cols; i++) {
          const pt = projected[j][i];
          if (i === 0) ctx.moveTo(pt.x, pt.y); else ctx.lineTo(pt.x, pt.y);
        }
        ctx.stroke();
      }
      for (let i = 0; i < cols; i += 2) {
        ctx.beginPath();
        for (let j = 0; j < rows; j++) {
          const pt = projected[j][i];
          if (j === 0) ctx.moveTo(pt.x, pt.y); else ctx.lineTo(pt.x, pt.y);
        }
        ctx.stroke();
      }
      ctx.globalAlpha = 1;
    }

    // 4. Curvas de intersección 3D + punto móvil r(t)
    let activePointInfo = "";
    for (const curve of sceneData.curves || []) {
      const pts3 = curve.points || [];
      if (pts3.length < 2) continue;
      const pts2 = pts3.map(project);
      ctx.strokeStyle = curve.color || "#ff8f6b";
      ctx.lineWidth = 3.0;
      ctx.beginPath();
      pts2.forEach((p, idx) => { if (idx === 0) ctx.moveTo(p.x, p.y); else ctx.lineTo(p.x, p.y); });
      ctx.stroke();

      const pIdx = Math.min(pts3.length - 1, Math.max(0, Math.round(tNorm * (pts3.length - 1))));
      const p3 = pts3[pIdx];
      const p2 = pts2[pIdx];
      ctx.fillStyle = "#fff5d6";
      ctx.beginPath(); ctx.arc(p2.x, p2.y, 5.5, 0, Math.PI * 2); ctx.fill();
      ctx.strokeStyle = curve.color || "#ff8f6b";
      ctx.lineWidth = 2;
      ctx.stroke();
      const tVal = (curve.t_values || [])[pIdx] ?? tNorm;
      activePointInfo = `${curve.label}: t = ${Number(tVal).toFixed(2)} → (${p3[0].toFixed(2)}, ${p3[1].toFixed(2)}, ${p3[2].toFixed(2)})`;
    }

    // Leyenda compacta
    let ly = 20;
    ctx.font = "11px Consolas, monospace";
    for (const s of sceneData.surfaces || []) {
      ctx.fillStyle = s.color || "#7dc5bd";
      ctx.fillText("■ " + s.label, 14, ly); ly += 15;
    }
    for (const c of sceneData.curves || []) {
      ctx.fillStyle = c.color || "#ff8f6b";
      ctx.fillText("● " + c.label, 14, ly); ly += 15;
    }
    if (activePointInfo) {
      readout.textContent = gestureActiveHint ? `✋ Gestos 3D ON · ${activePointInfo}` : activePointInfo;
    } else {
      readout.textContent = gestureActiveHint
        ? "✋ Control gestual 3D activo (360° libre) · Pellizca con pulgar e índice para rotar la escena."
        : "Escena 3D (360° libre) · Arrastrá con ratón o encendé la cámara para rotar con gestos.";
    }
  }

  canvas.addEventListener("pointerdown", (e) => { dragging = true; lastX = e.clientX; lastY = e.clientY; canvas.setPointerCapture(e.pointerId); });
  canvas.addEventListener("pointermove", (e) => {
    if (!dragging) return;
    applyIncrementalRotation((e.clientX - lastX) * 0.012, (e.clientY - lastY) * 0.012, 0);
    lastX = e.clientX; lastY = e.clientY;
    draw();
  });
  canvas.addEventListener("pointerup", () => { dragging = false; });
  canvas.addEventListener("wheel", (e) => {
    e.preventDefault();
    zoom = Math.max(0.45, Math.min(2.4, zoom * (e.deltaY > 0 ? 0.92 : 1.08)));
    draw();
  }, { passive: false });

  // Controles táctiles de zoom, opacidad, reinicio 3D y parámetro angular t
  const ctrl = el("div", undefined, "lab-controls");
  ctrl.append(
    sliderControl({ key: "zoom", label: "Zoom", min: 0.5, max: 2.2, step: 0.05, value: 1.0 }, (_, v) => { zoom = v; draw(); }),
    sliderControl({ key: "opacity", label: "Opacidad superficies", min: 0.15, max: 1.8, step: 0.05, value: 1.0 }, (_, v) => { opacityScale = v; draw(); })
  );
  if ((sceneData.curves || []).length) {
    ctrl.append(
      sliderControl({ key: "t", label: "Parámetro angular t / r(t)", min: 0, max: 1, step: 0.01, value: 0 }, (_, v) => { tNorm = v; draw(); })
    );
  }
  const reset3dBtn = el("button", "↺ Restablecer 3D", "ghost-btn");
  reset3dBtn.type = "button";
  reset3dBtn.onclick = resetView;
  ctrl.append(reset3dBtn);
  wrap.append(ctrl);
  host.append(wrap);
  draw();

  return {
    applyRotation({ dYaw = 0, dPitch = 0, dRoll = 0 } = {}) {
      applyIncrementalRotation(Number(dYaw) || 0, Number(dPitch) || 0, Number(dRoll) || 0);
      draw();
    },
    applyZoom(factor = 1.0) {
      const f = Math.max(0.75, Math.min(1.35, Number(factor) || 1.0));
      zoom = Math.max(0.45, Math.min(2.4, zoom / f));
      draw();
    },
    applyPan({ dx = 0, dy = 0 } = {}) {
      panX = Math.max(-220, Math.min(220, panX + (Number(dx) || 0) * 180));
      panY = Math.max(-160, Math.min(160, panY + (Number(dy) || 0) * 180));
      draw();
    },
    seekTimeline(deltaNorm = 0) {
      if (!(sceneData.curves || []).length) return false;
      tNorm = Math.max(0, Math.min(1, tNorm + (Number(deltaNorm) || 0) * 0.25));
      draw();
      return true;
    },
    resetOrientation: resetView,
    setGestureBadge(active) {
      gestureActiveHint = Boolean(active);
      draw();
    },
    getOrientation() {
      return { matrix: R.slice(), zoom: Number(zoom.toFixed(3)) };
    },
  };
}

/**
 * Reproductor temporal continuo con interpolación suave independiente del paso Δt del integrador (Parte VIII, Sec. 30).
 * Optimizado con doble capa offscreen:
 * - `staticCanvas`: fondo, ejes, leyenda y órbitas guía dibujados UNA sola vez (blitting O(1)).
 * - `trailCanvas`: estelas incrementales dibujadas en O(N) por cuadro (solo se reconstruyen al hacer scrub o ciclo).
 * Mide y expone `first_draw_ms`, `avg_frame_ms` y `p95_frame_ms` en atributos de datos para diagnóstico reproducible.
 */
function mountSignalScan(host, sim) {
  appendSafeSvg(host, sim.svg);
  const svg = host.querySelector("svg");
  if (!svg) return null;
  const cursor = document.createElementNS("http://www.w3.org/2000/svg", "path");
  cursor.setAttribute("stroke", "#effffe");
  cursor.setAttribute("stroke-width", "2");
  svg.append(cursor);
  let raf = 0, elapsed = 0, last = 0;
  function tick(now) {
    if (last) elapsed += now - last;
    last = now;
    const x = 40 + 820 * ((elapsed / (1000 * sim.playback.duration)) % 1);
    cursor.setAttribute("d", `M${x} 38V185 M${x} 395V562`);
    raf = requestAnimationFrame(tick);
  }
  function setRunning(flag) {
    cancelAnimationFrame(raf);
    last = 0;
    if (flag) raf = requestAnimationFrame(tick);
  }
  setRunning(sim.running);
  return { setRunning, destroy() { setRunning(false); } };
}

function mountFourierPlayback(host, sim, { onFrameSync } = {}) {
  const frames = Array.isArray(sim?.playback?.frames) && sim.playback.frames.length
    ? sim.playback.frames
    : (Array.isArray(sim?.frames) ? sim.frames : []);
  const wrap = el("div", undefined, "fourier-playback-wrap");
  wrap.dataset.playbackMode = "fourier_svg_frames";
  wrap.dataset.simId = sim?.id || "";
  wrap.dataset.simVersion = String(sim?.version || 1);
  wrap.dataset.framesCount = String(frames.length);

  const svgStage = el("div", undefined, "fourier-svg-stage");
  if (sim?.svg) appendSafeSvg(svgStage, sim.svg);
  wrap.append(svgStage);

  const svgEl = svgStage.querySelector("svg");
  const reconCurve = svgEl?.querySelector('[data-fourier-role="recon-curve"]');
  const l2Dot = svgEl?.querySelector('[data-fourier-role="l2-dot"]');
  const statusLabel = svgEl?.querySelector('[data-fourier-role="status-label"]');

  const sweepActive = Boolean(sim?.playback?.sweep_active);
  const fps = Math.max(2, Math.min(24, Number(sim?.playback?.fps || 8)));
  const stepIntervalMs = Math.round(1000 / fps);
  const targetActiveK = Number(
    sim?.computed_metrics?.k_active
    ?? (sim?.parameters || []).find((p) => p.key === "K_modes")?.value
    ?? frames[frames.length - 1]?.k_modes
    ?? 24
  );

  let currentIdx = sweepActive
    ? 0
    : Math.max(0, frames.findIndex((f) => Number(f.k_modes) === Math.round(targetActiveK)));
  if (currentIdx < 0) currentIdx = Math.max(0, frames.length - 1);
  let playing = sweepActive && frames.length > 1;
  let sweepCompleted = !sweepActive;
  let framesRenderedCount = 0;
  let rafId = null;
  let lastTick = 0;

  // Barra de control interactiva de fotogramas de Fourier (Play/Pause, Scrubber K, Error L² en vivo)
  const bar = el("div", undefined, "fourier-playback-bar");
  bar.style.cssText = "display:flex;flex-wrap:wrap;align-items:center;gap:8px;margin-top:8px;padding:8px 10px;border-radius:10px;background:rgba(11,24,36,0.9);border:1px solid rgba(90,210,244,0.22);font-size:12px;color:#dbeafe;";
  const playBtn = el("button", playing ? "⏸ Pausar barrido" : "▶ Reproducir barrido K", "ghost-btn");
  playBtn.type = "button";
  playBtn.dataset.fourierAction = "toggle";

  const replayBtn = el("button", "↺ Reiniciar", "ghost-btn");
  replayBtn.type = "button";
  replayBtn.dataset.fourierAction = "replay";

  const scrub = document.createElement("input");
  scrub.type = "range";
  scrub.min = "0";
  scrub.max = String(Math.max(0, frames.length - 1));
  scrub.step = "1";
  scrub.value = String(currentIdx);
  scrub.dataset.fourierScrubber = "1";
  scrub.style.cssText = "flex:1;min-width:120px;accent-color:#f5c56b;";

  const readout = el("span", "", "fourier-playback-readout");
  readout.dataset.fourierReadout = "1";
  readout.style.cssText = "font-family:monospace;color:#7dc5bd;white-space:nowrap;";

  bar.append(playBtn, replayBtn, scrub, readout);
  wrap.append(bar);
  host.append(wrap);

  function applyFrame(idx, { syncSlider = true } = {}) {
    if (!frames.length) return;
    currentIdx = Math.max(0, Math.min(frames.length - 1, idx));
    const fr = frames[currentIdx];
    if (!fr) return;
    if (reconCurve && fr.svg_recon_points) {
      reconCurve.setAttribute("points", fr.svg_recon_points);
    }
    if (l2Dot && fr.svg_l2_cx != null && fr.svg_l2_cy != null) {
      l2Dot.setAttribute("cx", String(fr.svg_l2_cx));
      l2Dot.setAttribute("cy", String(fr.svg_l2_cy));
    }
    const pct = (Number(fr.l2_error || 0) * 100).toFixed(2);
    if (statusLabel) {
      statusLabel.textContent = `K=${fr.k_modes} modos · Error L²=${pct}%`;
    }
    scrub.value = String(currentIdx);
    readout.textContent = `Fotograma ${currentIdx + 1}/${frames.length} · K=${fr.k_modes} · L²=${pct}% · RMSE=${Number(fr.rmse || 0).toFixed(4)}`;
    wrap.dataset.currentFrame = String(currentIdx);
    wrap.dataset.currentK = String(fr.k_modes);
    wrap.dataset.currentL2 = String(fr.l2_error);
    framesRenderedCount += 1;
    if (syncSlider && typeof onFrameSync === "function") {
      try { onFrameSync(fr); } catch {}
    }
  }

  function tick(ts) {
    if (!playing) {
      rafId = null;
      return;
    }
    if (!lastTick) lastTick = ts;
    if (ts - lastTick >= stepIntervalMs) {
      lastTick = ts;
      if (currentIdx + 1 < frames.length) {
        applyFrame(currentIdx + 1, { syncSlider: true });
      } else {
        playing = false;
        sweepCompleted = true;
        playBtn.textContent = "▶ Reproducir barrido K";
        wrap.dataset.sweepCompleted = "1";
        rafId = null;
        return;
      }
    }
    rafId = requestAnimationFrame(tick);
  }

  playBtn.onclick = () => {
    if (playing) {
      playing = false;
      playBtn.textContent = "▶ Reproducir barrido K";
      if (rafId) { cancelAnimationFrame(rafId); rafId = null; }
    } else {
      if (currentIdx >= frames.length - 1) currentIdx = 0;
      playing = true;
      sweepCompleted = false;
      lastTick = 0;
      playBtn.textContent = "⏸ Pausar barrido";
      applyFrame(currentIdx, { syncSlider: true });
      rafId = requestAnimationFrame(tick);
    }
  };

  replayBtn.onclick = () => {
    currentIdx = 0;
    playing = frames.length > 1;
    sweepCompleted = false;
    lastTick = 0;
    playBtn.textContent = playing ? "⏸ Pausar barrido" : "▶ Reproducir barrido K";
    applyFrame(0, { syncSlider: true });
    if (rafId) { cancelAnimationFrame(rafId); rafId = null; }
    if (playing) rafId = requestAnimationFrame(tick);
  };

  scrub.oninput = () => {
    playing = false;
    playBtn.textContent = "▶ Reproducir barrido K";
    if (rafId) { cancelAnimationFrame(rafId); rafId = null; }
    applyFrame(Number(scrub.value || 0), { syncSlider: true });
  };

  applyFrame(currentIdx, { syncSlider: false });
  if (playing) {
    rafId = requestAnimationFrame(tick);
  }

  return {
    stop() {
      playing = false;
      if (rafId) { cancelAnimationFrame(rafId); rafId = null; }
    },
    setRunning(flag) {
      if (Boolean(flag) === playing) return;
      playBtn.click();
    },
    getState() {
      const fr = frames[currentIdx] || null;
      return {
        kind: "fourier_frames",
        framesCount: frames.length,
        currentIndex: currentIdx,
        kModes: fr ? Number(fr.k_modes) : targetActiveK,
        l2Error: fr ? Number(fr.l2_error) : null,
        playing,
        sweepActive,
        sweepCompleted,
        framesRenderedCount,
        renderedSvg: Boolean(svgEl),
        revision: Number(sim?.version || 1),
      };
    },
  };
}

function mountNBodyPlayback(host, playback, { initialRunning = true } = {}) {
  const tMount0 = performance.now();
  const wrap = el("div", undefined, "nbody-playback-wrap");
  wrap.dataset.playbackMode = "interpolated_raf";
  wrap.dataset.renderMode = "layered_incremental";
  const canvas = document.createElement("canvas");
  canvas.className = "nbody-playback-canvas";
  canvas.width = 580;
  canvas.height = 300;
  wrap.append(canvas);

  const w = canvas.width;
  const h = canvas.height;
  const times = Array.isArray(playback?.times) && playback.times.length >= 2 ? playback.times : [0, 1];
  const bodies = Array.isArray(playback?.bodies) ? playback.bodies : [];
  const tMax = Number(playback?.t_end || times[times.length - 1] || 1);
  const halfSpan = Math.max(0.5, Number(playback?.half_span || 2.0));
  const showTrails = playback?.show_trails !== false;
  const nFrames = times.length;
  const cx = w * 0.5;
  const cy = h * 0.5;
  const scale = Math.min(w - 72, h - 56) * 0.48 / halfSpan;
  const sx = (x) => cx + x * scale;
  const sy = (y) => cy - y * scale;

  // Pre-calcular coordenadas en píxeles una sola vez para eliminar multiplicaciones repetidas por cuadro
  const preBodies = bodies.map((b) => {
    const xs = b.xs || [];
    const ys = b.ys || [];
    const px = new Float32Array(xs.length);
    const py = new Float32Array(ys.length);
    for (let i = 0; i < xs.length; i++) {
      px[i] = sx(xs[i]);
      py[i] = sy(ys[i]);
    }
    return {
      name: String(b.name || "m"),
      mass: b.mass,
      color: b.color || "#e7bf7c",
      radius: Math.max(3.6, Math.min(9.5, Number(b.radius_px) || 5.2)),
      px,
      py,
      len: xs.length,
    };
  });

  // Capa 1 (estática): fondo + ejes + órbitas guía tenues + leyenda (renderizado 1 sola vez)
  const staticCanvas = document.createElement("canvas");
  staticCanvas.width = w;
  staticCanvas.height = h;
  const sctx = staticCanvas.getContext("2d");
  sctx.fillStyle = "#071218";
  sctx.fillRect(0, 0, w, h);
  sctx.strokeStyle = "#172d37";
  sctx.lineWidth = 1;
  sctx.beginPath();
  sctx.moveTo(28, cy); sctx.lineTo(w - 28, cy);
  sctx.moveTo(cx, 24); sctx.lineTo(cx, h - 24);
  sctx.stroke();

  if (showTrails) {
    for (const b of preBodies) {
      if (b.len < 2) continue;
      sctx.strokeStyle = b.color;
      sctx.globalAlpha = 0.18;
      sctx.lineWidth = 1.1;
      sctx.beginPath();
      sctx.moveTo(b.px[0], b.py[0]);
      for (let i = 1; i < b.len; i++) sctx.lineTo(b.px[i], b.py[i]);
      sctx.stroke();
    }
    sctx.globalAlpha = 1;
  }
  sctx.font = "10.5px Consolas, monospace";
  let lx = 14;
  for (const b of preBodies.slice(0, 5)) {
    sctx.fillStyle = b.color;
    const lbl = `${b.name.slice(0, 10)} (${b.mass})`;
    sctx.fillText("● " + lbl, lx, 16);
    lx += Math.min(130, lbl.length * 6.4 + 20);
  }

  // Capa 2 (estela incremental): solo dibuja los segmentos nuevos avanzados entre el último índice y el actual
  const trailCanvas = document.createElement("canvas");
  trailCanvas.width = w;
  trailCanvas.height = h;
  const tctx = trailCanvas.getContext("2d");
  let lastTrailIdx = -1;

  function rebuildTrailUpTo(idx) {
    tctx.clearRect(0, 0, w, h);
    if (!showTrails || idx <= 0) {
      lastTrailIdx = Math.max(0, idx);
      return;
    }
    tctx.lineWidth = 2.0;
    tctx.globalAlpha = 0.9;
    for (const b of preBodies) {
      if (b.len < 2) continue;
      const limit = Math.min(idx, b.len - 1);
      tctx.strokeStyle = b.color;
      tctx.beginPath();
      tctx.moveTo(b.px[0], b.py[0]);
      for (let i = 1; i <= limit; i++) tctx.lineTo(b.px[i], b.py[i]);
      tctx.stroke();
    }
    tctx.globalAlpha = 1;
    lastTrailIdx = idx;
  }

  function appendTrailStep(fromIdx, toIdx) {
    if (!showTrails || toIdx <= fromIdx) return;
    tctx.lineWidth = 2.0;
    tctx.globalAlpha = 0.9;
    for (const b of preBodies) {
      if (b.len < 2) continue;
      const a = Math.max(0, Math.min(fromIdx, b.len - 1));
      const z = Math.min(toIdx, b.len - 1);
      if (z <= a) continue;
      tctx.strokeStyle = b.color;
      tctx.beginPath();
      tctx.moveTo(b.px[a], b.py[a]);
      for (let i = a + 1; i <= z; i++) tctx.lineTo(b.px[i], b.py[i]);
      tctx.stroke();
    }
    tctx.globalAlpha = 1;
    lastTrailIdx = toIdx;
  }

  let playing = Boolean(initialRunning);
  let speed = 1.0;
  let simTime = 0.0;
  let rafId = 0;
  let lastWall = 0;
  let firstDrawRecorded = false;
  const frameDurations = [];

  const bar = el("div", undefined, "playback-bar");
  const playBtn = el("button", playing ? "⏸ Pausar" : "▶ Reproducir", "ghost-btn playback-btn");
  playBtn.type = "button";
  const speedSel = document.createElement("select");
  speedSel.className = "playback-speed";
  speedSel.setAttribute("aria-label", "Velocidad de reproducción");
  for (const sp of [0.25, 0.5, 1, 2, 4]) {
    const opt = document.createElement("option");
    opt.value = String(sp);
    opt.textContent = `${sp}×`;
    if (sp === 1) opt.selected = true;
    speedSel.append(opt);
  }
  speedSel.onchange = () => { speed = Number(speedSel.value) || 1.0; };

  const scrubber = document.createElement("input");
  scrubber.type = "range";
  scrubber.className = "playback-scrubber";
  scrubber.min = "0";
  scrubber.max = "1000";
  scrubber.value = "0";
  scrubber.setAttribute("aria-label", "Línea de tiempo física");

  const timeLbl = el("span", `t = 0.00 / ${tMax.toFixed(1)} · Δt=${playback?.dt_integrator ?? ""}`, "playback-time");
  bar.append(playBtn, speedSel, scrubber, timeLbl);
  wrap.append(bar);
  host.append(wrap);

  const ctx = canvas.getContext("2d");

  function findBracket(t) {
    let lo = 0;
    let hi = nFrames - 1;
    while (lo + 1 < hi) {
      const mid = (lo + hi) >> 1;
      if (times[mid] <= t) lo = mid;
      else hi = mid;
    }
    const span = Math.max(1e-9, times[hi] - times[lo]);
    const alpha = Math.max(0, Math.min(1, (t - times[lo]) / span));
    return { lo, hi, alpha };
  }

  function drawFrame(t) {
    const tf0 = performance.now();
    const { lo, hi, alpha } = findBracket(t);

    // Actualizar capa de estela de forma incremental O(N) en avance normal
    if (showTrails) {
      if (lastTrailIdx < 0 || lo < lastTrailIdx || (lo - lastTrailIdx) > 12) {
        rebuildTrailUpTo(lo);
      } else if (lo > lastTrailIdx) {
        appendTrailStep(lastTrailIdx, lo);
      }
    }

    // Blit rápido de capas pre-renderizadas + únicamente el segmento interpolado final + los N cuerpos
    ctx.drawImage(staticCanvas, 0, 0);
    if (showTrails) ctx.drawImage(trailCanvas, 0, 0);

    for (const b of preBodies) {
      if (b.len < 2) continue;
      const hiSafe = Math.min(hi, b.len - 1);
      const ix = b.px[lo] + (b.px[hiSafe] - b.px[lo]) * alpha;
      const iy = b.py[lo] + (b.py[hiSafe] - b.py[lo]) * alpha;

      if (showTrails && alpha > 0) {
        ctx.strokeStyle = b.color;
        ctx.globalAlpha = 0.9;
        ctx.lineWidth = 2.0;
        ctx.beginPath();
        ctx.moveTo(b.px[lo], b.py[lo]);
        ctx.lineTo(ix, iy);
        ctx.stroke();
        ctx.globalAlpha = 1;
      }

      ctx.fillStyle = b.color;
      ctx.beginPath(); ctx.arc(ix, iy, b.radius, 0, Math.PI * 2); ctx.fill();
      ctx.strokeStyle = "#fff5d6";
      ctx.lineWidth = 1.1;
      ctx.stroke();
    }

    timeLbl.textContent = `t = ${t.toFixed(2)} / ${tMax.toFixed(1)} · Δt=${playback?.dt_integrator ?? ""}`;
    scrubber.value = String(Math.round((t / Math.max(1e-6, tMax)) * 1000));

    const frameMs = performance.now() - tf0;
    if (!firstDrawRecorded) {
      firstDrawRecorded = true;
      wrap.dataset.firstDrawMs = (performance.now() - tMount0).toFixed(2);
    }
    frameDurations.push(frameMs);
    if (frameDurations.length > 90) frameDurations.shift();
    if (frameDurations.length % 10 === 1) {
      const avg = frameDurations.reduce((a, b) => a + b, 0) / frameDurations.length;
      const sorted = [...frameDurations].sort((a, b) => a - b);
      const p95 = sorted[Math.min(sorted.length - 1, Math.floor(sorted.length * 0.95))];
      wrap.dataset.avgFrameMs = avg.toFixed(3);
      wrap.dataset.p95FrameMs = p95.toFixed(3);
    }
  }

  function step(now) {
    if (!playing) {
      rafId = 0;
      return;
    }
    if (!lastWall) lastWall = now;
    const dtWall = Math.min(0.05, Math.max(0.0, (now - lastWall) / 1000));
    lastWall = now;
    const rate = (tMax / 12.0) * speed;
    simTime += dtWall * rate;
    if (simTime > tMax) {
      simTime = simTime % Math.max(1e-6, tMax);
      lastTrailIdx = -1;
    }
    drawFrame(simTime);
    rafId = requestAnimationFrame(step);
  }

  playBtn.onclick = () => {
    playing = !playing;
    playBtn.textContent = playing ? "⏸ Pausar" : "▶ Reproducir";
    lastWall = 0;
    if (playing && !rafId) rafId = requestAnimationFrame(step);
  };
  scrubber.oninput = () => {
    simTime = (Number(scrubber.value) / 1000) * tMax;
    lastTrailIdx = -1;
    drawFrame(simTime);
  };

  drawFrame(0);
  if (playing) rafId = requestAnimationFrame(step);

  return {
    setRunning(flag) {
      playing = Boolean(flag);
      playBtn.textContent = playing ? "⏸ Pausar" : "▶ Reproducir";
      lastWall = 0;
      if (playing && !rafId) rafId = requestAnimationFrame(step);
    },
    destroy() {
      playing = false;
      if (rafId) cancelAnimationFrame(rafId);
      rafId = 0;
    },
  };
}

// Cargador oficial de Aladin Lite v3.9.4 servido localmente por SERAPH (LGPL-3.0-or-later)
// Propaga rechazos reales de A.init, permite reintentar y diferencia 3 fallos:
// 1. library_load_error (descarga/carga del script)
// 2. viewer_init_error (fallo en A.init / WebGL / WASM)
// 3. tile_load_error (fallo del proveedor de imágenes del cielo HiPS)
const DEFAULT_ALADIN_SCRIPT_URL = "/static/vendor/aladin/aladin.js";
// URLs HiPS verificadas en NASA/IPAC IRSA (evitan caídas DNS/404 de alasky.cds.unistra.fr)
const SURVEY_HIPS_URLS = {
  "P/DSS2/color": "https://irsa.ipac.caltech.edu/data/hips/CDS/DSS2/color",
  "P/2MASS/color": "https://irsa.ipac.caltech.edu/data/hips/CDS/2MASS/Color",
  "P/allWISE/color": "https://irsa.ipac.caltech.edu/data/hips/CDS/AllWISE/RGB-W4-W2-W1",
  "P/SPHEREx/color": "https://irsa.ipac.caltech.edu/data/hips/SPHEREx/spherex_allsky_cube",
};
const SURVEY_METADATA = {
  "P/DSS2/color": {
    label: "Óptico DSS2",
    bands: "B / R / IR fotográfico (0.4–0.9 µm)",
    origin: "CDS / STScI vía NASA/IPAC IRSA HiPS",
    note: "Mosaico óptico visual RGB (no calibrado fotométricamente).",
  },
  "P/2MASS/color": {
    label: "2MASS NIR",
    bands: "J (1.25 µm), H (1.65 µm), Ks (2.17 µm)",
    origin: "2MASS / IPAC vía NASA/IPAC IRSA HiPS",
    note: "Infrarrojo cercano visual RGB (penetra polvo óptico; no sustituye fotometría calibrada).",
  },
  "P/allWISE/color": {
    label: "AllWISE MIR",
    bands: "W1 (3.4 µm), W2 (4.6 µm), W4 (22 µm)",
    origin: "NASA WISE / AllWISE vía NASA/IPAC IRSA HiPS",
    note: "Infrarrojo medio falso color RGB (polvo tibio y emisión PAH).",
  },
  "P/SPHEREx/color": {
    label: "SPHEREx 102 ch",
    bands: "LVF D1–D6 (0.75–5.0 µm)",
    origin: "NASA/IPAC IRSA SPHEREx All-Sky HiPS",
    note: "Vista HiPS de exploración SPHEREx; para espectro calibrado usar Mesa Kronox o FITS DR1/QR3.",
  },
};

function greatCircleSepDeg(ra1, dec1, ra2, dec2) {
  const r1 = (ra1 * Math.PI) / 180, d1 = (dec1 * Math.PI) / 180;
  const r2 = (ra2 * Math.PI) / 180, d2 = (dec2 * Math.PI) / 180;
  const cosSep = Math.sin(d1) * Math.sin(d2) + Math.cos(d1) * Math.cos(d2) * Math.cos(r1 - r2);
  return (Math.acos(Math.max(-1, Math.min(1, cosSep))) * 180) / Math.PI;
}

function formatAngularSep(deg) {
  if (!Number.isFinite(deg)) return "—";
  if (deg < 1 / 60) return `${(deg * 3600).toFixed(2)}″`;
  if (deg < 1) return `${(deg * 60).toFixed(2)}′ (${(deg * 3600).toFixed(1)}″)`;
  return `${deg.toFixed(4)}° (${(deg * 60).toFixed(2)}′)`;
}

let _aladinLoadPromise = null;
let _aladinLoadedUrl = "";
let _aladinModuleObj = null;

function makeAladinError(stage, message) {
  const err = new Error(message);
  err.aladinStage = stage;
  return err;
}

function loadAladinLiteLazy({ scriptUrl = "" } = {}) {
  const cfg = window.__seraphAladinConfig || {};
  const targetUrl = scriptUrl || cfg.scriptUrl || DEFAULT_ALADIN_SCRIPT_URL;
  if (_aladinModuleObj && typeof _aladinModuleObj.aladin === "function" && _aladinLoadedUrl === targetUrl && !_aladinLoadPromise) {
    return Promise.resolve(_aladinModuleObj);
  }
  if (_aladinLoadPromise && _aladinLoadedUrl === targetUrl) {
    return _aladinLoadPromise;
  }
  _aladinLoadedUrl = targetUrl;
  _aladinLoadPromise = (async () => {
    let A = null;
    try {
      // aladin-lite@3.9.4 se distribuye como ES Module oficial (`export default A`)
      const mod = await import(targetUrl);
      A = mod?.default || mod?.A || window.A || null;
    } catch (impErr) {
      _aladinLoadPromise = null;
      throw makeAladinError(
        "library_load_error",
        `No se pudo descargar o cargar la biblioteca Aladin Lite (${targetUrl}): ${impErr?.message || impErr}`
      );
    }
    if (!A || typeof A.aladin !== "function") {
      _aladinLoadPromise = null;
      throw makeAladinError("viewer_init_error", "La biblioteca Aladin Lite cargó pero no expuso el objeto A.aladin.");
    }
    if (A.init) {
      try {
        // Propagar explícitamente cualquier rechazo de A.init (jamás enmascararlo) y permitir reintentar
        await Promise.resolve(A.init);
      } catch (initErr) {
        _aladinLoadPromise = null;
        throw makeAladinError("viewer_init_error", `Error inicializando Aladin Lite (A.init / WASM / WebGL): ${initErr?.message || initErr}`);
      }
    }
    _aladinModuleObj = A;
    window.A = A;
    _aladinLoadPromise = null;
    return A;
  })();
  return _aladinLoadPromise;
}

async function probeHipsSurvey(surveyId, customHipsUrl = "") {
  const cfg = window.__seraphAladinConfig || {};
  const baseUrl = (customHipsUrl || cfg.hipsUrl || SURVEY_HIPS_URLS[surveyId] || "").replace(/\/+$/, "");
  if (!baseUrl) return { ok: true, url: "" };
  const ctrl = new AbortController();
  const timer = setTimeout(() => ctrl.abort(), 7000);
  try {
    const resp = await fetch(`${baseUrl}/properties`, { signal: ctrl.signal });
    clearTimeout(timer);
    if (!resp.ok) {
      return { ok: false, url: baseUrl, reason: `HTTP ${resp.status} en proveedor de imágenes HiPS (${baseUrl}).` };
    }
    return { ok: true, url: baseUrl };
  } catch (err) {
    clearTimeout(timer);
    return { ok: false, url: baseUrl, reason: `Proveedor de imágenes del cielo inaccesible (${baseUrl}): ${err?.message || "red"}` };
  }
}

function formatRaDecHmsDms(raDeg, decDeg) {
  if (!Number.isFinite(raDeg) || !Number.isFinite(decDeg)) return "";
  const raNorm = ((raDeg % 360) + 360) % 360;
  const raH = raNorm / 15;
  const rh = Math.floor(raH);
  const rm = Math.floor((raH - rh) * 60);
  const rs = ((raH - rh) * 60 - rm) * 60;
  const sign = decDeg >= 0 ? "+" : "−";
  const ad = Math.abs(decDeg);
  const dd = Math.floor(ad);
  const dm = Math.floor((ad - dd) * 60);
  const ds = ((ad - dd) * 60 - dm) * 60;
  return `${String(rh).padStart(2, "0")} h ${String(rm).padStart(2, "0")} min ${rs.toFixed(2).padStart(5, "0")} s, ${sign}${String(dd).padStart(2, "0")}° ${String(dm).padStart(2, "0")}′ ${ds.toFixed(1).padStart(4, "0")}″`;
}

// Identificador único por pestaña (sessionStorage jamás se comparte entre pestañas independientes)
const TAB_SESSION_ID = (() => {
  try {
    let id = sessionStorage.getItem("seraph.astroTabId");
    if (!id) {
      id = (typeof crypto !== "undefined" && crypto.randomUUID) ? crypto.randomUUID() : `tab-${Date.now()}-${Math.random().toString(36).slice(2, 8)}`;
      sessionStorage.setItem("seraph.astroTabId", id);
    }
    return id;
  } catch {
    return `tab-${Date.now()}`;
  }
})();

export function createLabController(container, { onBack, onReplay, onNotice, onCatalogChange, onAstroLayerConfirmed, onAstroStateSync, onFluidStateSync, onCalculusStateSync, isTeachingMode, onToggleTeachingMode, onSetRendererSuspended, onMountSim3D, onAudioInterrupt, onScientificPrompt, gestureManager, onLabContextChange } = {}) {
  let activeSimulation = null;
  let gestureMgr = gestureManager || null;
  let currentCard = null;
  let currentFocusedEq = null;
  let activeScientificTopic = "";
  let catalogCache = [];
  let updateTimer = null;
  let building = false;
  let paramRequestSeq = 0;
  let activeAbortCtrl = null;
  let liveParamValues = {};
  let liveRefs = {};
  let activeTab = studioStore.activeLabTab || "calculus"; // calculus | sim | fluids | hil | astro | web
  let activePlayback = null;
  let activeSimScene3DCtrl = null;
  let unifiedSimStageCtrl = null;
  let motionCtrl = null;
  let lastSim3dSlot = null;
  let simTabViewMode = "auto"; // "auto" | "unified3d" | "legacy"
  let gestureGroupEl = null;
  let calculusPayload = null;

  function isLegacySim3D(sim) {
    return Boolean(sim && sim.viz_type === "scene_3d" && sim.scene_3d);
  }

  function isSim3D(sim) {
    const unifiedMounted = Boolean(unifiedSimStageCtrl && container.querySelector("#sim-unified-3d-slot"));
    return unifiedMounted || isLegacySim3D(sim);
  }

  function detachUnifiedSimStage() {
    if (unifiedSimStageCtrl) {
      try {
        unifiedSimStageCtrl.detachFrom?.(lastSim3dSlot);
        const rEl = unifiedSimStageCtrl.getRootElement?.();
        if (rEl && lastSim3dSlot && rEl.parentElement === lastSim3dSlot) {
          rEl.remove();
        }
      } catch {}
    }
    lastSim3dSlot = null;
  }

  function syncLabGestureBarVisibility(tabNow, calcDomNow) {
    if (!gestureGroupEl) return;
    const is3DSection =
      tabNow === "cad" ||
      (tabNow === "calculus" && calcDomNow === "sim3d") ||
      (tabNow === "sim" && isSim3D(activeSimulation));
    gestureGroupEl.hidden = !is3DSection;
  }
  let calculusCtrl = null;
  let cadModelPayload = null;
  let cadCtrl = null;
  let fluidRev = 0;
  let fluidState = (() => {
    try {
      const raw = sessionStorage.getItem(`seraph.fluidState.${TAB_SESSION_ID}`);
      if (raw) return { tabId: TAB_SESSION_ID, ...JSON.parse(raw) };
    } catch {}
    return { tabId: TAB_SESSION_ID, mode: "1d", sim1d: null, fluid1d: null, previous1d: null, fluid2d: null, selectedComponent: null, flowUnit: "L/s", pressUnit: "kPa", pressRef: "absolute", probe2d: null, params2d: null };
  })();

  function compactFluid1dForSync(f1) {
    if (!f1 || typeof f1 !== "object") return null;
    return {
      config: f1.config || {},
      operating_point: f1.operating_point || {},
      npsh: f1.npsh || {},
      loss_breakdown: f1.loss_breakdown || {},
      valves: f1.valves || {},
      head_definitions: f1.head_definitions || {},
      ideal_vs_real: f1.ideal_vs_real || {},
      stations: f1.stations || [],
      selected_component: f1.selected_component || null,
      highlighted_components: f1.highlighted_components || [],
    };
  }

  function persistAndSyncFluid({ sync = true } = {}) {
    fluidRev += 1;
    const toStore = {
      mode: fluidState.mode,
      sim1d: fluidState.sim1d,
      fluid1d: fluidState.fluid1d,
      previous1d: fluidState.previous1d,
      fluid2d: fluidState.fluid2d,
      selectedComponent: fluidState.selectedComponent,
      flowUnit: fluidState.flowUnit,
      pressUnit: fluidState.pressUnit,
      pressRef: fluidState.pressRef,
      probe2d: fluidState.probe2d,
      params2d: fluidState.params2d,
    };
    try {
      sessionStorage.setItem(`seraph.fluidState.${TAB_SESSION_ID}`, JSON.stringify(toStore));
    } catch {}
    if (sync && onFluidStateSync) {
      onFluidStateSync({
        tab_id: TAB_SESSION_ID,
        rev: fluidRev,
        mode: fluidState.mode,
        selected_component: fluidState.selectedComponent,
        fluid_1d: compactFluid1dForSync(fluidState.fluid1d),
        fluid_2d: fluidState.fluid2d ? { case: fluidState.fluid2d.case, grid: fluidState.fluid2d.grid, numerics: fluidState.fluid2d.numerics, physical_params: fluidState.fluid2d.physical_params } : null,
      });
    }
  }
  let activeAstroState = { view: "", data: null, fits: null, requestId: "", kronox: null };
  let activeWebState = { view: "", data: null };
  let aladinInstance = null;
  let aladinHostEl = null;
  let aladinMountPromise = null;
  let pendingAladinCmd = null;
  let lastAladinState = null;
  let astroOverlaySeq = 0;
  let astroNavSeq = 0;
  let skipAutoAstroRestore = false;
  let refreshAstroDataCard = null;
  let lastNavResult = null;
  let activeAstroRequestId = "";
  let scienceLayerOpacity = 0.88;
  let scienceLayerColormap = "magma";
  let activeScienceLayerRef = null;
  let activeScienceMeta = null;
  let astroViewportRev = 0;
  let astroSyncTimer = null;
  let livePointerCoord = null;
  let lastValidPointerCoord = null;
  let activeSelectionObj = null;
  let activeBaseSurvey = "P/DSS2/color";
  let atlasInteractMode = "pan"; // pan | pick_point | pick_region | measure_dist
  let measureAnchorPt = null;
  let lastMeasureResult = null;
  let activeRegionRadiusArcmin = 3.0;
  // Gestor explícito de selecciones, mediciones y capas independientes de Aladin Lite v3.9.4 (FASE 5 · Sec. 13–14)
  let userSelections = [];
  let userMeasurements = [];
  let activeSelectionId = null;
  let selectionClearedFlag = false;
  let selectionSeq = 0;
  let gaiaOverlaySources = [];
  let activeFootprintPoly = [];
  let aladinLayers = {
    pointsCat: null,
    regionsOv: null,
    measureOv: null,
    measureCat: null,
    gaiaCat: null,
    footprintOv: null,
  };
  let layerVisibility = {
    points: true,
    regions: true,
    measurements: true,
    gaia: true,
    footprints: true,
  };
  const SPHEREX_LVF_BANDS = [
    { det: "D1", chMin: 1, chMax: 17, wMin: 0.75, wMax: 1.11, R: 41 },
    { det: "D2", chMin: 18, chMax: 34, wMin: 1.11, wMax: 1.64, R: 41 },
    { det: "D3", chMin: 35, chMax: 51, wMin: 1.64, wMax: 2.42, R: 41 },
    { det: "D4", chMin: 52, chMax: 68, wMin: 2.42, wMax: 3.82, R: 35 },
    { det: "D5", chMin: 69, chMax: 85, wMin: 3.82, wMax: 4.42, R: 110 },
    { det: "D6", chMin: 86, chMax: 102, wMin: 4.42, wMax: 5.00, R: 130 },
  ];
  function describeSpherexChannel(chNum) {
    const ch = Math.max(1, Math.min(102, Math.round(Number(chNum) || 1)));
    const b = SPHEREX_LVF_BANDS.find((x) => ch >= x.chMin && ch <= x.chMax) || SPHEREX_LVF_BANDS[0];
    const frac = (ch - b.chMin) / Math.max(1, b.chMax - b.chMin);
    const waveUm = b.wMin + frac * (b.wMax - b.wMin);
    return { channel: ch, detector: b.det, wave_um: Number(waveUm.toFixed(3)), resolving_power: b.R };
  }
  function ensureAladinLayerHandles(inst) {
    if (!inst || !window.A) return;
    if (!aladinLayers.pointsCat && window.A.catalog) {
      aladinLayers.pointsCat = window.A.catalog({ name: "Selecciones punto", color: "#e7bf7c", sourceSize: 14, shape: "plus" });
      inst.addCatalog(aladinLayers.pointsCat);
    }
    if (!aladinLayers.regionsOv && window.A.graphicOverlay) {
      aladinLayers.regionsOv = window.A.graphicOverlay({ color: "#e7bf7c", lineWidth: 2, name: "Regiones circulares" });
      inst.addOverlay(aladinLayers.regionsOv);
    }
    if (!aladinLayers.measureOv && window.A.graphicOverlay) {
      aladinLayers.measureOv = window.A.graphicOverlay({ color: "#58d5c9", lineWidth: 2, name: "Mediciones angulares" });
      inst.addOverlay(aladinLayers.measureOv);
    }
    if (!aladinLayers.measureCat && window.A.catalog) {
      aladinLayers.measureCat = window.A.catalog({ name: "Anclas regla angular", color: "#58d5c9", sourceSize: 12, shape: "cross" });
      inst.addCatalog(aladinLayers.measureCat);
    }
    if (!aladinLayers.gaiaCat && window.A.catalog) {
      aladinLayers.gaiaCat = window.A.catalog({ name: "Gaia DR3", color: "#7dc5bd", sourceSize: 10 });
      inst.addCatalog(aladinLayers.gaiaCat);
    }
    if (!aladinLayers.footprintOv && window.A.graphicOverlay) {
      aladinLayers.footprintOv = window.A.graphicOverlay({ color: "#7dc5bd", lineWidth: 1.5, name: "Footprint MAST" });
      inst.addOverlay(aladinLayers.footprintOv);
    }
  }
  function redrawManagedAladinLayers() {
    if (aladinInstance) {
      ensureAladinLayerHandles(aladinInstance);
      try { aladinLayers.pointsCat?.removeAll?.(); } catch {}
      try { aladinLayers.regionsOv?.removeAll?.(); } catch {}
      try { aladinLayers.measureOv?.removeAll?.(); } catch {}
      try { aladinLayers.measureCat?.removeAll?.(); } catch {}
      try { aladinLayers.gaiaCat?.removeAll?.(); } catch {}
      try { aladinLayers.footprintOv?.removeAll?.(); } catch {}

      if (layerVisibility.points && aladinLayers.pointsCat && window.A?.source) {
        const pts = userSelections
          .filter((s) => s.kind !== "region")
          .map((s) => window.A.source(s.ra_deg, s.dec_deg, { name: s.label || s.id }));
        if (pts.length) aladinLayers.pointsCat.addSources(pts);
      }
      if (layerVisibility.regions && aladinLayers.regionsOv && window.A?.circle) {
        for (const s of userSelections.filter((x) => x.kind === "region")) {
          const radDeg = (Number(s.radius_arcmin) || activeRegionRadiusArcmin) / 60.0;
          aladinLayers.regionsOv.add(window.A.circle(s.ra_deg, s.dec_deg, radDeg));
        }
      }
      if (layerVisibility.measurements) {
        if (aladinLayers.measureCat && window.A?.source) {
          const mPts = [];
          if (measureAnchorPt) mPts.push(window.A.source(measureAnchorPt.ra_deg, measureAnchorPt.dec_deg, { name: "Punto A" }));
          for (const m of userMeasurements) {
            mPts.push(window.A.source(m.a.ra_deg, m.a.dec_deg, { name: "A" }));
            mPts.push(window.A.source(m.b.ra_deg, m.b.dec_deg, { name: `B (${m.formatted})` }));
          }
          if (mPts.length) aladinLayers.measureCat.addSources(mPts);
        }
        if (aladinLayers.measureOv && window.A?.polyline) {
          for (const m of userMeasurements) {
            aladinLayers.measureOv.add(window.A.polyline([[m.a.ra_deg, m.a.dec_deg], [m.b.ra_deg, m.b.dec_deg]]));
          }
        }
      }
      if (layerVisibility.gaia && aladinLayers.gaiaCat && window.A?.source && gaiaOverlaySources.length) {
        const gPts = gaiaOverlaySources
          .filter((s) => s.ra_deg != null && s.dec_deg != null)
          .map((s) => window.A.source(Number(s.ra_deg), Number(s.dec_deg), {
            id: String(s.source_id || ""),
            Gmag: s.phot_g_mag,
            parallax_mas: s.parallax_mas,
          }));
        if (gPts.length) aladinLayers.gaiaCat.addSources(gPts);
      }
      if (layerVisibility.footprints && aladinLayers.footprintOv && window.A?.polyline && activeFootprintPoly.length >= 3) {
        aladinLayers.footprintOv.add(window.A.polyline([...activeFootprintPoly, activeFootprintPoly[0]]));
      }
    }
    if (liveRefs.aladinHost) {
      liveRefs.aladinHost.dataset.selectionsCount = String(userSelections.length);
      liveRefs.aladinHost.dataset.regionsCount = String(userSelections.filter((x) => x.kind === "region").length);
      liveRefs.aladinHost.dataset.measurementsCount = String(userMeasurements.length);
      liveRefs.aladinHost.dataset.selectionCleared = selectionClearedFlag ? "true" : "false";
    }
    renderSelectionContextPanel();
  }
  function addUserSelection(sel) {
    const id = `sel-${++selectionSeq}`;
    const item = {
      id,
      kind: sel.kind || (sel.radius_arcmin || sel.region_radius_arcmin ? "region" : "point"),
      ra_deg: Number(Number(sel.ra_deg).toFixed(6)),
      dec_deg: Number(Number(sel.dec_deg).toFixed(6)),
      radius_arcmin: sel.radius_arcmin ?? sel.region_radius_arcmin ?? null,
      label: sel.label || (sel.kind === "region" ? `Región r=${sel.radius_arcmin || activeRegionRadiusArcmin}′` : `Fuente #${selectionSeq}`),
      source: sel.source || "user_click",
    };
    userSelections.push(item);
    activeSelectionId = id;
    activeSelectionObj = { ...item };
    selectionClearedFlag = false;
    redrawManagedAladinLayers();
    captureLiveAladinSnapshot({ viewActive: true, flush: true });
    return item;
  }
  function removeSelectionById(id) {
    userSelections = userSelections.filter((s) => s.id !== id);
    if (activeSelectionId === id) {
      const next = userSelections[userSelections.length - 1] || null;
      activeSelectionId = next ? next.id : null;
      activeSelectionObj = next ? { ...next } : null;
      selectionClearedFlag = !next;
    }
    if (liveRefs.astroInteractStatus) {
      liveRefs.astroInteractStatus.textContent = userSelections.length
        ? `Selección eliminada. Quedan ${userSelections.length} selección(es) activa(s).`
        : "Todas las selecciones fueron eliminadas.";
    }
    redrawManagedAladinLayers();
    captureLiveAladinSnapshot({ viewActive: true, flush: true });
  }
  function clearAllSelections() {
    userSelections = [];
    activeSelectionId = null;
    activeSelectionObj = null;
    selectionClearedFlag = true;
    if (liveRefs.astroInteractStatus) liveRefs.astroInteractStatus.textContent = "Selecciones eliminadas del atlas y del contexto de SERAPH.";
    redrawManagedAladinLayers();
    captureLiveAladinSnapshot({ viewActive: true, flush: true });
  }
  function clearAllMeasurements() {
    userMeasurements = [];
    measureAnchorPt = null;
    lastMeasureResult = null;
    if (liveRefs.astroInteractStatus) liveRefs.astroInteractStatus.textContent = "Mediciones angulares eliminadas.";
    redrawManagedAladinLayers();
  }
  function clearAllOverlays() {
    userSelections = [];
    userMeasurements = [];
    gaiaOverlaySources = [];
    activeFootprintPoly = [];
    activeSelectionId = null;
    activeSelectionObj = null;
    measureAnchorPt = null;
    lastMeasureResult = null;
    selectionClearedFlag = true;
    if (liveRefs.astroInteractStatus) liveRefs.astroInteractStatus.textContent = "Todas las capas de selección, medición y catálogo limpiadas (fondo HiPS conservado).";
    redrawManagedAladinLayers();
    captureLiveAladinSnapshot({ viewActive: true, flush: true });
  }
  function renderSelectionContextPanel() {
    const panel = liveRefs.selectionPanel;
    if (!panel) return;
    panel.replaceChildren();

    // Fila 1: Visibilidad independiente por capa + radio circular + borrado por categoría
    const topRow = el("div", undefined, "astro-layer-toggles");
    for (const [key, label] of [
      ["points", "Puntos"],
      ["regions", "Regiones"],
      ["measurements", "Mediciones"],
      ["gaia", "Gaia DR3"],
      ["footprints", "Footprints"],
    ]) {
      const lbl = document.createElement("label");
      const cb = document.createElement("input");
      cb.type = "checkbox";
      cb.checked = Boolean(layerVisibility[key]);
      cb.dataset.layerToggle = key;
      cb.onchange = () => {
        layerVisibility[key] = cb.checked;
        redrawManagedAladinLayers();
      };
      lbl.append(cb, document.createTextNode(label));
      topRow.append(lbl);
    }
    const radSel = document.createElement("select");
    radSel.title = "Radio de región circular";
    radSel.style.width = "auto";
    for (const rVal of [1, 2, 3, 5, 10]) {
      const o = document.createElement("option");
      o.value = String(rVal);
      o.textContent = `Radio ${rVal}′`;
      if (rVal === activeRegionRadiusArcmin) o.selected = true;
      radSel.append(o);
    }
    radSel.onchange = () => { activeRegionRadiusArcmin = Number(radSel.value); };
    const clearMeasBtn = el("button", "Limpiar mediciones", "ghost-btn");
    clearMeasBtn.type = "button";
    clearMeasBtn.onclick = clearAllMeasurements;
    const clearAllBtn = el("button", "Limpiar todo", "ghost-btn");
    clearAllBtn.type = "button";
    clearAllBtn.onclick = clearAllOverlays;
    topRow.append(radSel, clearMeasBtn, clearAllBtn);
    panel.append(topRow);

    // Fila 2: Lista de selecciones individuales con borrado independiente (Test H & I)
    const listRow = el("div", undefined, "astro-sel-list");
    listRow.id = "seraph-selections-list";
    if (!userSelections.length) {
      listRow.append(el("span", "Sin selecciones activas (usa «⊕ Seleccionar fuente», «◯ Región circular» o Shift+clic en el atlas).", "lab-caption"));
    } else {
      for (const sel of userSelections) {
        const pill = el("span", undefined, "astro-sel-pill" + (sel.id === activeSelectionId ? " active" : ""));
        pill.dataset.selectionId = sel.id;
        const txt = document.createElement("span");
        const rPart = sel.kind === "region" ? ` · r=${sel.radius_arcmin || activeRegionRadiusArcmin}′` : "";
        txt.textContent = `${sel.kind === "region" ? "◯" : "⊕"} ${sel.label} (${sel.ra_deg.toFixed(4)}°, ${sel.dec_deg >= 0 ? "+" : ""}${sel.dec_deg.toFixed(4)}°${rPart})`;
        txt.onclick = () => {
          activeSelectionId = sel.id;
          activeSelectionObj = { ...sel };
          selectionClearedFlag = false;
          if (aladinInstance?.gotoRaDec) aladinInstance.gotoRaDec(sel.ra_deg, sel.dec_deg);
          renderSelectionContextPanel();
          captureLiveAladinSnapshot({ viewActive: true, flush: true });
        };
        const delX = document.createElement("button");
        delX.type = "button";
        delX.textContent = "✕";
        delX.title = "Eliminar solo esta selección";
        delX.dataset.deleteSelectionId = sel.id;
        delX.onclick = (e) => {
          e.stopPropagation();
          removeSelectionById(sel.id);
        };
        pill.append(txt, delX);
        listRow.append(pill);
      }
    }
    panel.append(listRow);

    // Fila 3: Acciones científicas contextuales reales sobre la selección activa o la mira
    const actRow = el("div", undefined, "astro-sel-actions");
    const getTargetPoint = () => activeSelectionObj || savedAstroViewport?.center || null;

    const btnSpec = el("button", "📈 Extraer espectro y gráfica", "secondary");
    btnSpec.type = "button";
    btnSpec.id = "btn-extract-region-spectrum";
    btnSpec.onclick = async () => {
      const pt = getTargetPoint();
      if (!pt || !Number.isFinite(Number(pt.ra_deg))) {
        if (onNotice) onNotice("Carga primero el atlas o selecciona una región.", "warn");
        return;
      }
      btnSpec.disabled = true;
      btnSpec.textContent = "Extrayendo espectro…";
      try {
        const radAs = pt.radius_arcmin ? Math.max(15, Math.min(120, Number(pt.radius_arcmin) * 60)) : 25;
        const spRes = await api("/api/astro/spectrum", "POST", {
          ra_deg: Number(pt.ra_deg),
          dec_deg: Number(pt.dec_deg),
          target: pt.label || "",
          radius_arcsec: radAs,
        });
        activeAstroState = { ...activeAstroState, view: "region_spectrum", data: spRes };
        if (liveRefs.astroInteractStatus) {
          liveRefs.astroInteractStatus.textContent = spRes.ok
            ? `SED fotométrica calibrada extraída: ${spRes.valid_channels}/${spRes.total_channels} bandas reales (${spRes.bunit}) · IRSA SPHEREx: ${spRes.spherex_irsa_count || 0} obs.`
            : (spRes.error || "Sin cobertura espectral calibrada en esta posición.");
        }
        render({ card: currentCard, focusedEquation: currentFocusedEq, simulation: activeSimulation });
      } catch (err) {
        if (onNotice) onNotice(err.message, "warn");
      } finally {
        btnSpec.disabled = false;
        btnSpec.textContent = "📈 Extraer espectro y gráfica";
      }
    };

    const btnGaiaCmd = el("button", "★ Gaia DR3 + CMD", "ghost-btn");
    btnGaiaCmd.type = "button";
    btnGaiaCmd.onclick = async () => {
      const pt = getTargetPoint();
      if (!pt || !Number.isFinite(Number(pt.ra_deg))) return;
      btnGaiaCmd.disabled = true;
      try {
        const radAm = pt.radius_arcmin ? Number(pt.radius_arcmin) : 5;
        const gRes = await api(`/api/astro/gaia?ra=${pt.ra_deg}&dec=${pt.dec_deg}&radius_arcmin=${radAm}&limit=30`);
        activeAstroState = { ...activeAstroState, view: "gaia", data: gRes };
        if (gRes?.ok && Array.isArray(gRes.sources)) {
          gaiaOverlaySources = gRes.sources;
          redrawManagedAladinLayers();
        }
        render({ card: currentCard, focusedEquation: currentFocusedEq, simulation: activeSimulation });
      } catch (err) {
        if (onNotice) onNotice(err.message, "warn");
      } finally {
        btnGaiaCmd.disabled = false;
      }
    };

    const btnIrsaSel = el("button", "🛰 SPHEREx / IRSA", "ghost-btn");
    btnIrsaSel.type = "button";
    btnIrsaSel.onclick = async () => {
      const pt = getTargetPoint();
      if (!pt || !Number.isFinite(Number(pt.ra_deg))) return;
      const irRes = await api(`/api/astro/irsa?ra=${pt.ra_deg}&dec=${pt.dec_deg}&collection=spherex_qr3`);
      activeAstroState = { ...activeAstroState, view: "irsa", data: irRes };
      render({ card: currentCard, focusedEquation: currentFocusedEq, simulation: activeSimulation });
    };

    const btnMastSel = el("button", "🔭 JWST / MAST", "ghost-btn");
    btnMastSel.type = "button";
    btnMastSel.onclick = async () => {
      const pt = getTargetPoint();
      if (!pt || !Number.isFinite(Number(pt.ra_deg))) return;
      const mRes = await api(`/api/astro/mast?ra=${pt.ra_deg}&dec=${pt.dec_deg}&mission=JWST`);
      activeAstroState = { ...activeAstroState, view: "mast", data: mRes };
      render({ card: currentCard, focusedEquation: currentFocusedEq, simulation: activeSimulation });
    };

    actRow.append(btnSpec, btnGaiaCmd, btnIrsaSel, btnMastSel);
    panel.append(actRow);
  }
  let savedAstroViewport = (() => {
    try {
      const raw = sessionStorage.getItem(`seraph.astroViewport.${TAB_SESSION_ID}`);
      return raw ? JSON.parse(raw) : null;
    } catch {
      return null;
    }
  })();
  let astroLayerState = {
    base_hips: "idle",
    science_fits_layer: "none",
    preview_panel: "idle",
  };

  function persistSavedViewport(snap) {
    if (!snap || !snap.center) return;
    savedAstroViewport = snap;
    try {
      sessionStorage.setItem(`seraph.astroViewport.${TAB_SESSION_ID}`, JSON.stringify(snap));
    } catch {}
  }

  function buildKronoxSummary() {
    const k = activeAstroState.kronox;
    if (!k) return null;
    return {
      active: Boolean(k.cube),
      dataset_id: k.cube?.dataset_id || "",
      seed: k.e1?.seed ? [k.e1.seed.x, k.e1.seed.y] : (k.userSelectedSeed || null),
      apA: k.userSelectedApA ? k.apA : null,
      apB: k.userSelectedApB ? k.apB : null,
      threshold: k.threshold,
      opacity: k.opacity,
      band_index: k.gIdx ?? 8,
    };
  }

  function updateLiveCoordRibbon(snap) {
    const box = liveRefs.aladinCoordBar;
    if (!box || !snap?.center) return;
    const c = snap.center;
    const parts = [
      `Mira (centro ICRS): AR ${Number(c.ra_deg).toFixed(5)}°, Dec ${Number(c.dec_deg) >= 0 ? "+" : ""}${Number(c.dec_deg).toFixed(5)}° (${c.hms_dms})`,
      `FoV ${(Number(snap.fov_deg || 0) * 60).toFixed(2)}'`,
    ];
    if (snap.pointer && Number.isFinite(snap.pointer.ra_deg)) {
      parts.push(`Puntero: AR ${Number(snap.pointer.ra_deg).toFixed(5)}°, Dec ${Number(snap.pointer.dec_deg).toFixed(5)}°`);
    }
    if (snap.selection && Number.isFinite(snap.selection.ra_deg)) {
      parts.push(`Selección: ${snap.selection.label || `${Number(snap.selection.ra_deg).toFixed(4)}°, ${Number(snap.selection.dec_deg).toFixed(4)}°`}`);
    }
    box.textContent = parts.join(" · ");
    if (liveRefs.aladinHost) {
      liveRefs.aladinHost.dataset.centerRa = Number(c.ra_deg).toFixed(6);
      liveRefs.aladinHost.dataset.centerDec = Number(c.dec_deg).toFixed(6);
      liveRefs.aladinHost.dataset.fovDeg = Number(snap.fov_deg || 0).toFixed(6);
      liveRefs.aladinHost.dataset.viewportRev = String(snap.rev || 0);
      liveRefs.aladinHost.dataset.baseSurvey = snap.base_survey || "";
      if (snap.selection && Number.isFinite(snap.selection.ra_deg)) {
        liveRefs.aladinHost.dataset.selectionRa = Number(snap.selection.ra_deg).toFixed(6);
        liveRefs.aladinHost.dataset.selectionDec = Number(snap.selection.dec_deg).toFixed(6);
      } else {
        delete liveRefs.aladinHost.dataset.selectionRa;
        delete liveRefs.aladinHost.dataset.selectionDec;
      }
      if (snap.pointer && Number.isFinite(snap.pointer.ra_deg)) {
        liveRefs.aladinHost.dataset.pointerRa = Number(snap.pointer.ra_deg).toFixed(6);
        liveRefs.aladinHost.dataset.pointerDec = Number(snap.pointer.dec_deg).toFixed(6);
      } else {
        delete liveRefs.aladinHost.dataset.pointerRa;
        delete liveRefs.aladinHost.dataset.pointerDec;
      }
    }
  }

  function isNumPair(v) {
    return Boolean(v && typeof v.length === "number" && v.length >= 2 && Number.isFinite(Number(v[0])) && Number.isFinite(Number(v[1])));
  }

  function firstFiniteNum(v) {
    if (v != null && typeof v.length === "number" && v.length >= 1) {
      const n = Number(v[0]);
      return Number.isFinite(n) ? n : NaN;
    }
    const n = Number(v);
    return Number.isFinite(n) ? n : NaN;
  }

  function normalizeSurveyId(rawId) {
    if (!rawId) return activeBaseSurvey || "P/DSS2/color";
    const s = String(rawId).trim();
    if (SURVEY_HIPS_URLS[s]) return s;
    if (s.startsWith("CDS/P/") && SURVEY_HIPS_URLS[s.slice(4)]) return s.slice(4);
    const low = s.toLowerCase();
    if (low.includes("2mass")) return "P/2MASS/color";
    if (low.includes("allwise") || low.includes("wise")) return "P/allWISE/color";
    if (low.includes("spherex")) return "P/SPHEREx/color";
    if (low.includes("dss2") || low.includes("dss")) return "P/DSS2/color";
    return activeBaseSurvey || s;
  }

  function updateSurveyButtonsUI(surveyId) {
    const canon = normalizeSurveyId(surveyId);
    const wrap = liveRefs.surveyBtnsWrap;
    if (wrap) {
      for (const btn of wrap.querySelectorAll("button[data-survey-id]")) {
        btn.classList.toggle("active", btn.dataset.surveyId === canon);
      }
    }
    const metaEl = liveRefs.surveyMetaBar;
    if (metaEl) {
      const m = SURVEY_METADATA[canon];
      metaEl.textContent = m
        ? `Relevamiento activo: ${m.label} · ${m.bands} · ${m.origin} — ${m.note}`
        : `Relevamiento activo: ${canon}`;
      metaEl.dataset.activeSurvey = canon;
    }
  }

  function captureLiveAladinSnapshot({ viewActive = true, flush = false, incrementRev = true } = {}) {
    let ra = null;
    let dec = null;
    let fovDeg = null;
    let survey = activeBaseSurvey || "P/DSS2/color";

    if (aladinInstance && typeof aladinInstance.getRaDec === "function") {
      try {
        const rd = aladinInstance.getRaDec();
        if (isNumPair(rd)) {
          ra = ((Number(rd[0]) % 360) + 360) % 360;
          dec = Number(rd[1]);
        }
      } catch {}
      try {
        const fv = aladinInstance.getFov?.();
        const fvNum = firstFiniteNum(fv);
        if (Number.isFinite(fvNum) && fvNum > 0) fovDeg = fvNum;
      } catch {}
      try {
        const baseL = aladinInstance.getBaseImageLayer?.();
        if (baseL?.id) survey = normalizeSurveyId(baseL.id);
      } catch {}
    }

    if (ra === null || dec === null) {
      if (savedAstroViewport?.center) {
        ra = savedAstroViewport.center.ra_deg;
        dec = savedAstroViewport.center.dec_deg;
        fovDeg = fovDeg ?? savedAstroViewport.fov_deg;
        survey = savedAstroViewport.base_survey || survey;
      } else if (lastAladinState && Number.isFinite(Number(lastAladinState.ra_deg)) && Number.isFinite(Number(lastAladinState.dec_deg))) {
        ra = ((Number(lastAladinState.ra_deg) % 360) + 360) % 360;
        dec = Number(lastAladinState.dec_deg);
        fovDeg = fovDeg ?? (Number(lastAladinState.fov_deg) || 0.6);
        survey = lastAladinState.survey || survey;
      } else {
        return savedAstroViewport;
      }
    }

    if (incrementRev) astroViewportRev += 1;
    const sci = activeScienceMeta
      ? {
          active: astroLayerState.science_fits_layer === "rendered",
          status: astroLayerState.science_fits_layer,
          obs_id: activeScienceMeta.obs_id || "",
          product_id: activeScienceMeta.product_id || "",
          proposal_id: activeScienceMeta.proposal_id || "",
          mission: activeScienceMeta.mission || "JWST",
          instrument: activeScienceMeta.instrument || "",
          filters: activeScienceMeta.filters || "",
          overlay_fits_url: activeScienceMeta.overlay_fits_url || "",
          preview_proxy_url: activeScienceMeta.preview_proxy_url || "",
          footprint: activeScienceMeta.footprint || [],
          opacity: scienceLayerOpacity,
          colormap: scienceLayerColormap,
        }
      : { active: false, status: astroLayerState.science_fits_layer || "none", obs_id: "" };

    const lastQueried = activeAstroState.data?.object_name || activeAstroState.data?.canonical_name || activeAstroState.data?.query || savedAstroViewport?.last_queried_object || "";
    const snap = {
      tab_id: TAB_SESSION_ID,
      rev: astroViewportRev,
      updated_at_ms: Date.now(),
      active_panel: activeTab === "astro" ? (viewActive ? "lab_astro" : "background") : `lab_${activeTab}`,
      view_active: Boolean(viewActive && activeTab === "astro" && aladinInstance),
      center: {
        ra_deg: Number(ra.toFixed(6)),
        dec_deg: Number(dec.toFixed(6)),
        hms_dms: formatRaDecHmsDms(ra, dec),
        frame: "ICRS",
      },
      fov_deg: Number((fovDeg || lastAladinState?.fov_deg || 0.6).toFixed(6)),
      pointer: livePointerCoord ? { ...livePointerCoord } : (lastValidPointerCoord ? { ...lastValidPointerCoord } : null),
      last_pointer: lastValidPointerCoord ? { ...lastValidPointerCoord } : null,
      selection: activeSelectionObj ? { ...activeSelectionObj } : null,
      selection_cleared: Boolean(selectionClearedFlag),
      selections_count: userSelections.length,
      base_survey: survey,
      science_layer: sci,
      layer_status: { ...astroLayerState },
      last_queried_object: lastQueried,
      kronox_state: buildKronoxSummary(),
    };
    persistSavedViewport(snap);
    updateLiveCoordRibbon(snap);
    if (fovDeg) updateScaleIndicator(fovDeg);

    if (onAstroStateSync) {
      if (flush) {
        clearTimeout(astroSyncTimer);
        astroSyncTimer = null;
        onAstroStateSync(snap);
      } else if (!astroSyncTimer) {
        astroSyncTimer = setTimeout(() => {
          astroSyncTimer = null;
          if (savedAstroViewport) onAstroStateSync(savedAstroViewport);
        }, 180);
      }
    }
    return snap;
  }

  function attachAladinListeners(inst, host) {
    if (!inst || !host || host.dataset.seraphListenersAttached === "1") return;
    host.dataset.seraphListenersAttached = "1";

    if (typeof inst.on === "function") {
      try {
        inst.on("positionChanged", () => {
          captureLiveAladinSnapshot({ viewActive: true, flush: false });
        });
        inst.on("zoomChanged", () => {
          captureLiveAladinSnapshot({ viewActive: true, flush: true });
        });
        inst.on("objectClicked", (obj) => {
          if (obj && Number.isFinite(Number(obj.ra)) && Number.isFinite(Number(obj.dec))) {
            addUserSelection({
              kind: "point",
              ra_deg: Number(obj.ra),
              dec_deg: Number(obj.dec),
              label: obj.data?.id || obj.data?.name || "Fuente seleccionada",
              source: "aladin_object_click",
            });
          }
        });
      } catch {}
    }

    let downPos = null;
    host.addEventListener("pointerdown", (ev) => {
      downPos = { x: ev.clientX, y: ev.clientY };
    }, { passive: true });

    host.addEventListener("pointermove", (ev) => {
      if (!aladinInstance || typeof aladinInstance.pix2world !== "function") return;
      const rect = host.getBoundingClientRect();
      const x = ev.clientX - rect.left;
      const y = ev.clientY - rect.top;
      if (x < 0 || y < 0 || x > rect.width || y > rect.height) return;
      try {
        const world = aladinInstance.pix2world(x, y, "icrs");
        if (isNumPair(world)) {
          const pRa = ((Number(world[0]) % 360) + 360) % 360;
          const pDec = Number(world[1]);
          const pt = {
            ra_deg: Number(pRa.toFixed(6)),
            dec_deg: Number(pDec.toFixed(6)),
            hms_dms: formatRaDecHmsDms(pRa, pDec),
            px: Number(x.toFixed(1)),
            py: Number(y.toFixed(1)),
            css_width: Math.round(rect.width),
            css_height: Math.round(rect.height),
            dpr: Number((window.devicePixelRatio || 1).toFixed(2)),
            timestamp_ms: Date.now(),
          };
          livePointerCoord = pt;
          lastValidPointerCoord = pt;
          if (savedAstroViewport) updateLiveCoordRibbon({ ...savedAstroViewport, pointer: livePointerCoord });
        }
      } catch {}
    }, { passive: true });

    host.addEventListener("mouseleave", () => {
      // Limpiar solo el hover efímero; conservar lastValidPointerCoord para «analiza lo que estoy señalando»
      livePointerCoord = null;
      if (savedAstroViewport) updateLiveCoordRibbon({ ...savedAstroViewport, pointer: null });
    }, { passive: true });

    host.addEventListener("pointerup", (ev) => {
      if (!downPos || !aladinInstance) return;
      const moved = Math.hypot(ev.clientX - downPos.x, ev.clientY - downPos.y);
      downPos = null;
      if (moved > 5) {
        // Fin de arrastre manual: volcar inmediatamente la posición final exacta al backend
        setTimeout(() => captureLiveAladinSnapshot({ viewActive: true, flush: true }), 40);
        return;
      }
      if (typeof aladinInstance.pix2world !== "function") return;
      const rect = host.getBoundingClientRect();
      const clickX = ev.clientX - rect.left;
      const clickY = ev.clientY - rect.top;
      try {
        const world = aladinInstance.pix2world(clickX, clickY, "icrs");
        if (!isNumPair(world)) return;
        const sRa = Number((((Number(world[0]) % 360) + 360) % 360).toFixed(6));
        const sDec = Number(Number(world[1]).toFixed(6));
        lastValidPointerCoord = {
          ra_deg: sRa,
          dec_deg: sDec,
          hms_dms: formatRaDecHmsDms(sRa, sDec),
          px: Number(clickX.toFixed(1)),
          py: Number(clickY.toFixed(1)),
          css_width: Math.round(rect.width),
          css_height: Math.round(rect.height),
          dpr: Number((window.devicePixelRatio || 1).toFixed(2)),
          timestamp_ms: Date.now(),
        };
        const shouldPick = ev.shiftKey || atlasInteractMode !== "pan";
        if (!shouldPick) {
          captureLiveAladinSnapshot({ viewActive: true, flush: true, incrementRev: false });
          return;
        }

        if (atlasInteractMode === "measure_dist") {
          if (!measureAnchorPt) {
            measureAnchorPt = { ra_deg: sRa, dec_deg: sDec };
            if (liveRefs.astroInteractStatus) {
              liveRefs.astroInteractStatus.textContent = `Medición: punto A fijado (${sRa.toFixed(5)}°, ${sDec >= 0 ? "+" : ""}${sDec.toFixed(5)}°). Haz clic en el punto B…`;
            }
            redrawManagedAladinLayers();
          } else {
            const sepDeg = greatCircleSepDeg(measureAnchorPt.ra_deg, measureAnchorPt.dec_deg, sRa, sDec);
            const sepStr = formatAngularSep(sepDeg);
            lastMeasureResult = { id: `m-${Date.now().toString(36)}`, a: measureAnchorPt, b: { ra_deg: sRa, dec_deg: sDec }, sep_deg: Number(sepDeg.toFixed(6)), formatted: sepStr };
            userMeasurements.push(lastMeasureResult);
            if (liveRefs.astroInteractStatus) {
              liveRefs.astroInteractStatus.textContent = `Separación angular A→B: ${sepStr} · A(${measureAnchorPt.ra_deg.toFixed(4)}°, ${measureAnchorPt.dec_deg.toFixed(4)}°) → B(${sRa.toFixed(4)}°, ${sDec.toFixed(4)}°)`;
            }
            measureAnchorPt = null;
            redrawManagedAladinLayers();
          }
          return;
        }

        if (atlasInteractMode === "pick_region") {
          addUserSelection({
            kind: "region",
            ra_deg: sRa,
            dec_deg: sDec,
            radius_arcmin: activeRegionRadiusArcmin,
            label: `Región circular r=${activeRegionRadiusArcmin}′`,
            source: "aladin_region_select",
          });
          if (liveRefs.astroInteractStatus) {
            liveRefs.astroInteractStatus.textContent = `Región circular seleccionada: AR ${sRa.toFixed(5)}°, Dec ${sDec >= 0 ? "+" : ""}${sDec.toFixed(5)}° · radio ${activeRegionRadiusArcmin}′`;
          }
          return;
        }

        // pick_point o Shift+clic
        addUserSelection({
          kind: "point",
          ra_deg: sRa,
          dec_deg: sDec,
          label: "Fuente / punto seleccionado",
          source: ev.shiftKey ? "aladin_shift_click" : "aladin_point_select",
        });
        if (liveRefs.astroInteractStatus) {
          liveRefs.astroInteractStatus.textContent = `Punto seleccionado: AR ${sRa.toFixed(5)}°, Dec ${sDec >= 0 ? "+" : ""}${sDec.toFixed(5)}° (${formatRaDecHmsDms(sRa, sDec)})`;
        }
      } catch {}
    }, { passive: true });
  }

  function updateAstroLayerBadges() {
    const bar = liveRefs.astroLayerBar;
    if (!bar) return;
    const items = [
      ["base_hips", "Fondo HiPS", astroLayerState.base_hips],
      ["science_fits_layer", "Capa científica WCS", astroLayerState.science_fits_layer],
      ["preview_panel", "Quicklook STScI", astroLayerState.preview_panel],
    ];
    bar.replaceChildren();
    const labels = {
      idle: "en espera",
      loading: "cargando…",
      ready: "activo ✓",
      rendered: "renderizada ✓",
      none: "sin capa",
      error: "error",
    };
    for (const [key, title, st] of items) {
      const pill = el("span", `${title}: ${labels[st] || st}`, "astro-layer-pill");
      pill.dataset.layer = key;
      pill.dataset.state = st;
      bar.append(pill);
    }
    if (liveRefs.aladinHost) {
      liveRefs.aladinHost.dataset.baseHipsStatus = astroLayerState.base_hips;
      liveRefs.aladinHost.dataset.scienceLayerStatus = astroLayerState.science_fits_layer;
    }
  }

  function updateScaleIndicator(fovDeg) {
    if (!liveRefs.scaleBadge || !Number.isFinite(fovDeg)) return;
    const fovArcmin = fovDeg * 60;
    const nativeScaleArcsec = activeScienceMeta?.instrument?.toUpperCase().includes("MIRI") ? 0.11 : 0.031;
    const canvasPx = liveRefs.aladinHost?.clientWidth || 500;
    const screenArcsecPerPx = (fovDeg * 3600) / Math.max(100, canvasPx);
    const overMagnified = screenArcsecPerPx < nativeScaleArcsec * 0.45;
    liveRefs.scaleBadge.textContent = overMagnified
      ? `FoV ${fovArcmin.toFixed(2)}' · zoom digital (> resolución nativa ${nativeScaleArcsec}"/px)`
      : `FoV ${fovArcmin.toFixed(2)}' · escala ${screenArcsecPerPx.toFixed(2)}"/px`;
  }

  function stopPlayback() {
    if (activePlayback) {
      try { activePlayback.destroy(); } catch {}
      activePlayback = null;
    }
  }

  function releaseAladin({ preserveSaved = true } = {}) {
    if (preserveSaved && aladinInstance) {
      captureLiveAladinSnapshot({ viewActive: false, flush: true });
    }
    aladinInstance = null;
    aladinMountPromise = null;
    aladinLayers = { pointsCat: null, regionsOv: null, measureOv: null, measureCat: null, gaiaCat: null, footprintOv: null };
    if (aladinHostEl) {
      aladinHostEl.dataset.seraphListenersAttached = "0";
      aladinHostEl.replaceChildren();
      aladinHostEl = null;
    }
    astroLayerState.base_hips = "idle";
  }

  function releaseHeavyResources() {
    motionCtrl?.destroy(); motionCtrl = null;
    hilBench.stop();
    stopPlayback();
    calculusCtrl?.suspendHeavy?.();
    if (cadCtrl) {
      try { cadCtrl.destroy(); } catch {}
      cadCtrl = null;
    }
    detachUnifiedSimStage();
    releaseAladin({ preserveSaved: true });
  }

  function setAladinDiag(status, message, { showRetry = false, retryCmd = null } = {}) {
    if (liveRefs.aladinDiagEl) {
      liveRefs.aladinDiagEl.dataset.aladinStatus = status;
      liveRefs.aladinDiagEl.replaceChildren();
      const badgeLabels = {
        idle: "En reposo (carga diferida)",
        loading: "Cargando Aladin Lite v3.9.4…",
        restoring: "Restaurando última vista guardada…",
        ready: "Atlas activo · Aladin Lite v3.9.4 (LGPL-3.0)",
        library_load_error: "Fallo 1/3 · Descarga de biblioteca",
        viewer_init_error: "Fallo 2/3 · Inicialización del visor (A.init/WebGL)",
        tile_load_error: "Fallo 3/3 · Proveedor de imágenes del cielo (HiPS)",
      };
      liveRefs.aladinDiagEl.append(el("span", `${badgeLabels[status] || status}${message ? " · " + message : ""}`));
      if (showRetry) {
        const retryBtn = el("button", "Reintentar atlas", "ghost-btn");
        retryBtn.type = "button";
        retryBtn.onclick = () => {
          releaseAladin();
          void applyAladinCommand(retryCmd || { command: "goto", target: "IC 1805" });
        };
        liveRefs.aladinDiagEl.append(" ", retryBtn);
      }
      const lic = document.createElement("a");
      lic.href = "/static/vendor/aladin/LICENSE";
      lic.target = "_blank";
      lic.rel = "noopener noreferrer";
      lic.textContent = "Licencia LGPL-3.0";
      liveRefs.aladinDiagEl.append(" · ", lic);
    }
  }

  async function ensureAladinMounted(host, initial = {}) {
    if (!host) return null;
    if (aladinInstance && aladinHostEl === host && document.body.contains(host)) return aladinInstance;
    if (aladinMountPromise && aladinHostEl === host) {
      return await aladinMountPromise;
    }
    releaseAladin({ preserveSaved: false });
    aladinHostEl = host;
    const mountNavSeq = astroNavSeq;
    const isRestoring = Boolean(initial._restoring);
    host.dataset.aladinStatus = isRestoring ? "restoring" : "loading";
    host.dataset.restoredFromSnapshot = isRestoring ? "true" : "false";
    host.replaceChildren(el("p", isRestoring ? "Restaurando última posición y capas en Aladin Lite…" : "Cargando Aladin Lite v3.9.4 local (carga diferida)…", "lab-caption"));
    setAladinDiag(isRestoring ? "restoring" : "loading", isRestoring ? "Rehidratando posición, zoom y capas de esta sesión" : "Inicializando biblioteca local");
    const surveyId = initial.survey || activeBaseSurvey || "P/DSS2/color";
    activeBaseSurvey = surveyId;

    const doMount = async () => {
      try {
        const A = await loadAladinLiteLazy({ scriptUrl: initial.scriptUrl || "" });
        if (aladinHostEl !== host) return null;
        host.replaceChildren();
        const initRa = (initial.ra_deg != null && Number.isFinite(Number(initial.ra_deg)))
          ? ((Number(initial.ra_deg) % 360) + 360) % 360
          : null;
        const initDec = (initial.dec_deg != null && Number.isFinite(Number(initial.dec_deg)))
          ? Math.max(-90, Math.min(90, Number(initial.dec_deg)))
          : null;
        // Priorizar coordenadas ICRS ya resueltas por SERAPH para evitar llamadas Sesame redundantes de Aladin
        const target = (initRa != null && initDec != null)
          ? `${initRa.toFixed(6)} ${initDec.toFixed(6)}`
          : (initial.target || "10.684708 41.268750");
        const cfg = window.__seraphAladinConfig || {};
        const hipsSurveyArg = initial.hipsUrl || cfg.hipsUrl || SURVEY_HIPS_URLS[surveyId] || surveyId;
        lastAladinState = {
          command: "goto",
          ra_deg: initRa ?? lastAladinState?.ra_deg,
          dec_deg: initDec ?? lastAladinState?.dec_deg,
          target: initial.target || lastAladinState?.target || "",
          survey: surveyId,
          fov_deg: Number(initial.fov_deg) || lastAladinState?.fov_deg || 0.6,
        };
        try {
          aladinInstance = A.aladin(host, {
            survey: hipsSurveyArg,
            fov: Number(initial.fov_deg) || 0.6,
            target,
            log: false,
            showCooGridControl: true,
            showSimbadPointerControl: true,
          });
        } catch (instErr) {
          throw makeAladinError("viewer_init_error", `No se pudo inicializar el visor WebGL/Aladin: ${instErr?.message || instErr}`);
        }
        attachAladinListeners(aladinInstance, host);
        // Verificar por separado si el proveedor de imágenes HiPS responde (Fallo 3/3)
        const tileCheck = await probeHipsSurvey(surveyId, initial.hipsUrl || cfg.hipsUrl || "");
        if (aladinHostEl !== host) return aladinInstance;
        if (!tileCheck.ok) {
          astroLayerState.base_hips = "error";
          host.dataset.aladinStatus = "tile_load_error";
          setAladinDiag("tile_load_error", `${tileCheck.reason} Los datos tabulares, FITS y coordenadas siguen operativos.`, { showRetry: true, retryCmd: initial });
        } else {
          astroLayerState.base_hips = "ready";
          host.dataset.aladinStatus = "ready";
          setAladinDiag("ready", `${isRestoring ? "Vista restaurada · " : ""}Relevamiento ${surveyId}`);
        }
        updateAstroLayerBadges();
        redrawManagedAladinLayers();
        if (astroNavSeq === mountNavSeq) {
          captureLiveAladinSnapshot({ viewActive: true, flush: true });
          setTimeout(() => {
            if (aladinInstance && aladinHostEl === host && astroNavSeq === mountNavSeq) {
              captureLiveAladinSnapshot({ viewActive: true, flush: true, incrementRev: false });
            }
          }, 220);
        }
        return aladinInstance;
      } catch (err) {
        const stage = err?.aladinStage || "viewer_init_error";
        astroLayerState.base_hips = "error";
        if (aladinHostEl === host) {
          host.dataset.aladinStatus = stage;
          host.replaceChildren(
            el("p", `[${stage}] ${err.message} Los datos tabulares de MAST/JWST, IRSA/SPHEREx, Gaia, Exoplanetas y FITS siguen operativos.`, "lab-caption")
          );
        }
        setAladinDiag(stage, err.message, { showRetry: true, retryCmd: initial });
        updateAstroLayerBadges();
        return null;
      } finally {
        if (aladinHostEl === host) aladinMountPromise = null;
      }
    };

    aladinMountPromise = doMount();
    return await aladinMountPromise;
  }

  function clearScienceOverlay(inst) {
    activeScienceLayerRef = null;
    activeScienceMeta = null;
    astroLayerState.science_fits_layer = "none";
    if (liveRefs.aladinHost) {
      liveRefs.aladinHost.dataset.layerConfirmed = "none";
      liveRefs.aladinHost.dataset.obsId = "";
      liveRefs.aladinHost.dataset.productId = "";
    }
    try {
      if (inst && typeof inst.removeImageLayer === "function") {
        inst.removeImageLayer("seraph_science_fits");
      } else if (inst && typeof inst.removeOverlayImageLayer === "function") {
        inst.removeOverlayImageLayer("seraph_science_fits");
      }
    } catch {}
    updateAstroLayerBadges();
  }

  async function applyAladinCommand(cmd) {
    if (!cmd) return { ok: false, error: "empty_command" };
    const myNavSeq = ++astroNavSeq;
    const reqId = cmd.request_id ? String(cmd.request_id) : `nav-${myNavSeq}-${Date.now().toString(36)}`;
    activeAstroRequestId = reqId;
    pendingAladinCmd = null;

    if (cmd.resolved_data && typeof cmd.resolved_data === "object") {
      activeAstroState = {
        view: "resolve",
        data: cmd.resolved_data,
        fits: null,
        requestId: reqId,
        kronox: activeAstroState.kronox,
      };
    }

    if (activeTab !== "astro" || !liveRefs.aladinHost || !document.body.contains(liveRefs.aladinHost)) {
      activeTab = "astro";
      skipAutoAstroRestore = true;
      try {
        render({ card: currentCard, focusedEquation: currentFocusedEq, simulation: activeSimulation });
      } finally {
        skipAutoAstroRestore = false;
      }
    } else if (cmd.resolved_data && typeof refreshAstroDataCard === "function") {
      refreshAstroDataCard();
    }

    const hostAtStart = liveRefs.aladinHost;
    const inst = await ensureAladinMounted(hostAtStart, cmd);
    if (myNavSeq !== astroNavSeq) {
      return { ok: false, superseded: true, nav_seq: myNavSeq };
    }
    if (!inst) {
      if (hostAtStart !== liveRefs.aladinHost) return { ok: false, superseded: true };
      if (cmd.command === "overlay_jwst_fits" && onAstroLayerConfirmed) {
        onAstroLayerConfirmed({
          request_id: reqId,
          obs_id: cmd.obs_id || "",
          product_id: cmd.product_id || "",
          layer_id: "seraph_science_fits",
          status: "error",
          error: "Aladin Lite no pudo inicializarse.",
        });
      }
      return { ok: false, error: "Aladin Lite no pudo inicializarse." };
    }
    try {
      if (cmd.clear_science_overlay) {
        clearScienceOverlay(inst);
      }
      if (cmd.survey && typeof inst.setImageSurvey === "function") {
        const cfg = window.__seraphAladinConfig || {};
        const canonSurvey = normalizeSurveyId(cmd.survey);
        activeBaseSurvey = canonSurvey;
        if (lastAladinState) lastAladinState.survey = canonSurvey;
        const hipsArg = cmd.hipsUrl || cfg.hipsUrl || SURVEY_HIPS_URLS[canonSurvey] || cmd.survey;
        inst.setImageSurvey(hipsArg);
        updateSurveyButtonsUI(canonSurvey);
        const tileCheck = await probeHipsSurvey(canonSurvey, cmd.hipsUrl || cfg.hipsUrl || "");
        if (myNavSeq !== astroNavSeq) return { ok: false, superseded: true, nav_seq: myNavSeq };
        if (!tileCheck.ok) {
          astroLayerState.base_hips = "error";
          if (liveRefs.aladinHost) liveRefs.aladinHost.dataset.aladinStatus = "tile_load_error";
          setAladinDiag("tile_load_error", tileCheck.reason, { showRetry: true, retryCmd: cmd });
        } else {
          astroLayerState.base_hips = "ready";
          if (liveRefs.aladinHost) liveRefs.aladinHost.dataset.aladinStatus = "ready";
          const sm = SURVEY_METADATA[canonSurvey];
          setAladinDiag("ready", `Relevamiento ${sm ? sm.label : canonSurvey}`);
        }
        updateAstroLayerBadges();
      }
      if (cmd.command === "mark_selection" && cmd.selection && Number.isFinite(Number(cmd.selection.ra_deg))) {
        const exists = userSelections.some(
          (s) => Math.abs(s.ra_deg - Number(cmd.selection.ra_deg)) < 1e-5 && Math.abs(s.dec_deg - Number(cmd.selection.dec_deg)) < 1e-5
        );
        if (!exists) {
          addUserSelection(cmd.selection);
        } else {
          activeSelectionObj = { ...cmd.selection };
          redrawManagedAladinLayers();
        }
      }
      if (cmd.command === "zoom_relative" && typeof inst.getFov === "function" && typeof inst.setFoV === "function") {
        const cur = inst.getFov();
        const curNum = firstFiniteNum(cur);
        const curDeg = Number.isFinite(curNum) && curNum > 0 ? curNum : 0.15;
        const nextFov = Math.max(0.005, Math.min(180, curDeg * (Number(cmd.factor) || 0.5)));
        inst.setFoV(nextFov);
        updateScaleIndicator(nextFov);
        const snap = captureLiveAladinSnapshot({ viewActive: true, flush: true });
        return { ok: true, fov_deg: nextFov, confirmed_hms_dms: snap?.center?.hms_dms || "", nav_seq: myNavSeq };
      }
      if (cmd.command === "set_fov" && cmd.fov_deg != null && typeof inst.setFoV === "function") {
        const clampedFov = Math.max(0.005, Math.min(180, Number(cmd.fov_deg)));
        inst.setFoV(clampedFov);
        updateScaleIndicator(clampedFov);
        const snap = captureLiveAladinSnapshot({ viewActive: true, flush: true });
        return { ok: true, fov_deg: clampedFov, confirmed_hms_dms: snap?.center?.hms_dms || "", nav_seq: myNavSeq };
      }
      let targetRa = null;
      let targetDec = null;
      if (cmd.ra_deg != null && cmd.dec_deg != null && Number.isFinite(Number(cmd.ra_deg)) && Number.isFinite(Number(cmd.dec_deg)) && typeof inst.gotoRaDec === "function") {
        const rawDec = Number(cmd.dec_deg);
        if (rawDec < -90 || rawDec > 90) {
          return { ok: false, error: `Declinación fuera de rango [-90°, +90°]: ${rawDec}°` };
        }
        targetRa = ((Number(cmd.ra_deg) % 360) + 360) % 360;
        targetDec = rawDec;
        inst.gotoRaDec(targetRa, targetDec);
        lastAladinState = {
          ...(lastAladinState || {}),
          ra_deg: targetRa,
          dec_deg: targetDec,
          target: cmd.target || lastAladinState?.target || "",
          fov_deg: cmd.fov_deg != null ? Number(cmd.fov_deg) : (lastAladinState?.fov_deg || 0.6),
        };
      } else if (cmd.target && typeof inst.gotoObject === "function") {
        inst.gotoObject(cmd.target);
        lastAladinState = { ...(lastAladinState || {}), target: cmd.target };
      }
      if (cmd.fov_deg != null && typeof inst.setFoV === "function") {
        const clampedFov = Math.max(0.005, Math.min(180, Number(cmd.fov_deg)));
        inst.setFoV(clampedFov);
        updateScaleIndicator(clampedFov);
      }
      if (liveRefs.aladinHost) {
        liveRefs.aladinHost.dataset.lastNavSeq = String(myNavSeq);
        liveRefs.aladinHost.dataset.lastNavRequestId = reqId;
        if (cmd.target) liveRefs.aladinHost.dataset.targetName = String(cmd.target);
      }
      let snap = null;
      if (cmd.command !== "overlay_jwst_fits") {
        snap = captureLiveAladinSnapshot({ viewActive: true, flush: true });
        setTimeout(() => {
          if (aladinInstance === inst && myNavSeq === astroNavSeq) {
            captureLiveAladinSnapshot({ viewActive: true, flush: true, incrementRev: false });
          }
        }, 180);
      }
      let confirmedRa = snap?.center?.ra_deg ?? targetRa;
      let confirmedDec = snap?.center?.dec_deg ?? targetDec;
      if (typeof inst.getRaDec === "function") {
        try {
          const rd = inst.getRaDec();
          if (isNumPair(rd)) {
            confirmedRa = Number((((Number(rd[0]) % 360) + 360) % 360).toFixed(6));
            confirmedDec = Number(Number(rd[1]).toFixed(6));
          }
        } catch {}
      }
      const sepErrorDeg = (targetRa != null && targetDec != null && confirmedRa != null && confirmedDec != null)
        ? greatCircleSepDeg(targetRa, targetDec, confirmedRa, confirmedDec)
        : 0;
      lastNavResult = {
        ok: true,
        nav_seq: myNavSeq,
        request_id: reqId,
        target: cmd.target || "",
        requested_ra_deg: targetRa,
        requested_dec_deg: targetDec,
        confirmed_ra_deg: confirmedRa,
        confirmed_dec_deg: confirmedDec,
        confirmed_hms_dms: (confirmedRa != null && confirmedDec != null) ? formatRaDecHmsDms(confirmedRa, confirmedDec) : "",
        sep_error_deg: Number(sepErrorDeg.toFixed(6)),
        fov_deg: snap?.fov_deg ?? (cmd.fov_deg != null ? Number(cmd.fov_deg) : null),
        timestamp_ms: Date.now(),
      };
      // Dibujar polígono de footprint s_region real en la capa gestionada si viene de MAST
      if (Array.isArray(cmd.footprint) && cmd.footprint.length >= 3) {
        activeFootprintPoly = cmd.footprint;
        redrawManagedAladinLayers();
      }
      if (cmd.command === "overlay_jwst_fits" && cmd.overlay_fits_url) {
        const mySeq = ++astroOverlaySeq;
        const reqId = String(cmd.request_id || activeAstroRequestId || "");
        const tStart = performance.now();
        astroLayerState.science_fits_layer = "loading";
        if (liveRefs.aladinHost) {
          liveRefs.aladinHost.dataset.layerConfirmed = "loading";
          liveRefs.aladinHost.dataset.requestId = reqId;
          liveRefs.aladinHost.dataset.obsId = cmd.obs_id || "";
          liveRefs.aladinHost.dataset.productId = cmd.product_id || "";
          liveRefs.aladinHost.dataset.proposalId = cmd.proposal_id || "";
          liveRefs.aladinHost.dataset.instrument = cmd.instrument || "";
          liveRefs.aladinHost.dataset.filter = cmd.filters || "";
          liveRefs.aladinHost.dataset.mission = cmd.mission || "JWST";
        }
        updateAstroLayerBadges();
        setAladinDiag("loading", `Cargando capa FITS/WCS ${cmd.mission || "JWST"} · ${cmd.instrument || ""} ${cmd.filters || ""}…`);

        const onFitsSuccess = (ra, dec, fov, imageLayer) => {
          // Descartar si el usuario cambió de objetivo o filtro mientras cargaba
          if (mySeq !== astroOverlaySeq) return;
          if (reqId && activeAstroRequestId && reqId !== activeAstroRequestId) return;
          const renderMs = Math.round(performance.now() - tStart);
          activeScienceLayerRef = imageLayer || null;
          activeScienceMeta = cmd;
          try {
            if (imageLayer && typeof imageLayer.setOpacity === "function") imageLayer.setOpacity(scienceLayerOpacity);
            if (imageLayer && typeof imageLayer.setColormap === "function") imageLayer.setColormap(scienceLayerColormap);
          } catch {}
          const useRa = Number.isFinite(Number(cmd.ra_deg)) ? Number(cmd.ra_deg) : Number(ra);
          const useDec = Number.isFinite(Number(cmd.dec_deg)) ? Number(cmd.dec_deg) : Number(dec);
          const useFov = Number.isFinite(Number(cmd.fov_deg)) ? Number(cmd.fov_deg) : Math.max(0.02, Number(fov || 0.09));
          if (Number.isFinite(useRa) && Number.isFinite(useDec)) inst.gotoRaDec(useRa, useDec);
          if (Number.isFinite(useFov)) {
            inst.setFoV(useFov);
            updateScaleIndicator(useFov);
          }
          astroLayerState.science_fits_layer = "rendered";
          if (liveRefs.aladinHost) {
            liveRefs.aladinHost.dataset.aladinStatus = "ready";
            liveRefs.aladinHost.dataset.layerConfirmed = "rendered";
            liveRefs.aladinHost.dataset.obsId = cmd.obs_id || "";
            liveRefs.aladinHost.dataset.productId = cmd.product_id || "";
            liveRefs.aladinHost.dataset.proposalId = cmd.proposal_id || "";
            liveRefs.aladinHost.dataset.instrument = cmd.instrument || "";
            liveRefs.aladinHost.dataset.filter = cmd.filters || "";
            liveRefs.aladinHost.dataset.mission = cmd.mission || "JWST";
          }
          setAladinDiag(
            "ready",
            `Capa WCS confirmada · ${cmd.mission || "JWST"} ${cmd.instrument || ""} ${cmd.filters || ""} (Prog. ${cmd.proposal_id || "—"}) · ${renderMs} ms`
          );
          updateAstroLayerBadges();
          captureLiveAladinSnapshot({ viewActive: true, flush: true });
          if (onAstroLayerConfirmed) {
            onAstroLayerConfirmed({
              request_id: reqId,
              obs_id: cmd.obs_id || "",
              product_id: cmd.product_id || "",
              proposal_id: cmd.proposal_id || "",
              mission: cmd.mission || "JWST",
              instrument: cmd.instrument || "",
              filters: cmd.filters || "",
              layer_id: "seraph_science_fits",
              status: "rendered",
              ra_deg: useRa,
              dec_deg: useDec,
              fov_deg: useFov,
              render_ms: renderMs,
            });
          }
        };

        const onFitsError = (err) => {
          if (mySeq !== astroOverlaySeq) return;
          const msg = String(err?.message || err || "No se pudo decodificar la capa FITS/WCS");
          astroLayerState.science_fits_layer = "error";
          if (liveRefs.aladinHost) {
            liveRefs.aladinHost.dataset.layerConfirmed = "error";
          }
          setAladinDiag("ready", `Fondo HiPS activo · Error en capa WCS: ${msg.slice(0, 120)}`);
          updateAstroLayerBadges();
          if (onNotice) onNotice(`Capa WCS ${cmd.obs_id}: ${msg}`, "warn");
          if (onAstroLayerConfirmed) {
            onAstroLayerConfirmed({
              request_id: reqId,
              obs_id: cmd.obs_id || "",
              product_id: cmd.product_id || "",
              layer_id: "seraph_science_fits",
              status: "error",
              error: msg,
            });
          }
        };

        try {
          if (typeof inst.displayFITS === "function") {
            inst.displayFITS(
              cmd.overlay_fits_url,
              {
                name: `${cmd.mission || "JWST"} ${cmd.instrument || ""} ${cmd.filters || ""}`.trim(),
                opacity: scienceLayerOpacity,
                colormap: scienceLayerColormap,
              },
              onFitsSuccess,
              onFitsError,
              "seraph_science_fits"
            );
          } else {
            onFitsError("Esta instancia de Aladin Lite no expone displayFITS.");
          }
        } catch (fitsEx) {
          onFitsError(fitsEx);
        }
      }
      if (cmd.command === "overlay_gaia" && Array.isArray(cmd.sources)) {
        gaiaOverlaySources = cmd.sources;
        redrawManagedAladinLayers();
      }
      pendingAladinCmd = null;
      return lastNavResult || { ok: true, nav_seq: myNavSeq, request_id: reqId };
    } catch (err) {
      setAladinDiag("viewer_init_error", err.message, { showRetry: true, retryCmd: cmd });
      if (onNotice) onNotice(`Atlas celeste: ${err.message}`, "warn");
      return { ok: false, error: err?.message || String(err), nav_seq: myNavSeq };
    }
  }

  async function captureObservatoryView() {
    if (activeTab !== "astro" || !liveRefs.aladinHost || !document.body.contains(liveRefs.aladinHost)) {
      activeTab = "astro";
      render({ card: currentCard, focusedEquation: currentFocusedEq, simulation: activeSimulation });
    }
    const inst = aladinInstance || (await ensureAladinMounted(liveRefs.aladinHost, savedAstroViewport?.center ? {
      ra_deg: savedAstroViewport.center.ra_deg,
      dec_deg: savedAstroViewport.center.dec_deg,
      fov_deg: savedAstroViewport.fov_deg || 0.6,
      survey: activeBaseSurvey || "P/DSS2/color",
    } : { target: "M31", ra_deg: 10.684708, dec_deg: 41.26875, fov_deg: 1.5, survey: activeBaseSurvey || "P/DSS2/color" }));
    if (!inst) {
      return { ok: false, error: "Aladin Lite no está inicializado." };
    }
    const snap = captureLiveAladinSnapshot({ viewActive: true, flush: true, incrementRev: false }) || savedAstroViewport;
    const center = snap?.center || { ra_deg: 10.684708, dec_deg: 41.26875, hms_dms: formatRaDecHmsDms(10.684708, 41.26875) };
    const fovDeg = Number(snap?.fov_deg || 0.6);
    const survey = snap?.base_survey || activeBaseSurvey || "P/DSS2/color";

    let wcsObj = null;
    try {
      if (typeof inst.getViewWCS === "function") {
        const rawWcs = inst.getViewWCS();
        if (rawWcs && typeof rawWcs === "object") {
          wcsObj = JSON.parse(JSON.stringify(rawWcs));
        }
      }
    } catch {}

    let imageDataUrl = null;
    let captureNote = "";
    try {
      if (typeof inst.getViewDataURL === "function") {
        const url = inst.getViewDataURL({ format: "image/jpeg" });
        if (typeof url === "string" && url.startsWith("data:image/")) {
          imageDataUrl = url;
        }
      }
    } catch (e) {
      captureNote = `getViewDataURL no disponible (${e?.message || "CORS"})`;
    }
    if (!imageDataUrl && aladinHostEl) {
      try {
        const canvas = aladinHostEl.querySelector("canvas");
        if (canvas && typeof canvas.toDataURL === "function") {
          const url = canvas.toDataURL("image/jpeg", 0.85);
          if (typeof url === "string" && url.startsWith("data:image/")) {
            imageDataUrl = url;
          }
        }
      } catch (e) {
        captureNote = captureNote || `Canvas WebGL restringido por CORS (${e?.message || "tainted"})`;
      }
    }

    let pointSource = "center";
    let targetPoint = { ra_deg: center.ra_deg, dec_deg: center.dec_deg, hms_dms: center.hms_dms, px: null, py: null };
    if (activeSelectionObj && Number.isFinite(Number(activeSelectionObj.ra_deg)) && Number.isFinite(Number(activeSelectionObj.dec_deg))) {
      pointSource = "selection";
      targetPoint = {
        ra_deg: Number(activeSelectionObj.ra_deg),
        dec_deg: Number(activeSelectionObj.dec_deg),
        hms_dms: formatRaDecHmsDms(Number(activeSelectionObj.ra_deg), Number(activeSelectionObj.dec_deg)),
        px: lastValidPointerCoord?.px ?? null,
        py: lastValidPointerCoord?.py ?? null,
      };
    } else if (lastValidPointerCoord && Number.isFinite(Number(lastValidPointerCoord.ra_deg))) {
      pointSource = "pointer";
      targetPoint = { ...lastValidPointerCoord };
    }

    return {
      ok: true,
      captured_at_ms: Date.now(),
      center,
      target: targetPoint,
      point_source: pointSource,
      fov_deg: fovDeg,
      survey,
      wcs: wcsObj,
      image_data_url: imageDataUrl,
      capture_note: captureNote,
    };
  }

  function renderAstroRegionReport(res, cap) {
    const box = liveRefs.astroRegionReport;
    if (!box) return;
    box.replaceChildren();
    if (!res?.ok) {
      box.hidden = false;
      box.append(el("p", `No se pudo analizar la región señalada: ${res?.error || "error"}`, "lab-caption"));
      return;
    }
    box.hidden = false;
    const c = res.coordinates || {};
    const srcLabel = cap?.point_source === "selection" ? "selección explícita" : (cap?.point_source === "pointer" ? "puntero sobre el cielo" : "centro del visor");
    const hdr = el("div", undefined, "astro-region-head");
    hdr.append(
      el("strong", `Análisis de región señalada (${srcLabel})`),
      el("span", `AR ${Number(c.ra_deg).toFixed(5)}°, Dec ${Number(c.dec_deg) >= 0 ? "+" : ""}${Number(c.dec_deg).toFixed(5)}° (${c.hms_dms || ""}) · FoV ${Number(c.fov_deg || 0).toFixed(3)}° · ${c.survey || ""}`, "lab-pill")
    );
    box.append(hdr);

    const sec1 = el("div", undefined, "astro-region-section");
    sec1.dataset.section = "visual_observation";
    sec1.append(el("strong", "1. Observación visual: "), el("span", res.visual_observation || "Sin captura visual directa."));
    box.append(sec1);

    const sec2 = el("div", undefined, "astro-region-section");
    sec2.dataset.section = "catalog_identification";
    sec2.append(el("strong", "2. Identificación catalográfica: "), el("span", res.catalog_identification?.summary || "Sin objeto catalogado en el radio inmediato."));
    box.append(sec2);

    const sec3 = el("div", undefined, "astro-region-section");
    sec3.dataset.section = "inference_and_caveats";
    const caveatsTxt = Array.isArray(res.inference_and_caveats) ? res.inference_and_caveats.join(" ") : String(res.inference_and_caveats || "");
    sec3.append(el("strong", "3. Inferencia y advertencias: "), el("span", caveatsTxt));
    box.append(sec3);
  }

  async function analyzeSelectedRegion(question = "Analiza la región celeste que estoy señalando.") {
    const cap = await captureObservatoryView();
    if (!cap?.ok) {
      if (liveRefs.astroInteractStatus) liveRefs.astroInteractStatus.textContent = cap?.error || "El atlas celeste no está listo.";
      return cap;
    }
    const tgt = cap.target;
    const roiArcmin = Number(Math.max(0.4, Math.min(18, (cap.fov_deg || 0.6) * 60 * 0.08)).toFixed(2));
    addUserSelection({
      kind: "region",
      ra_deg: tgt.ra_deg,
      dec_deg: tgt.dec_deg,
      radius_arcmin: roiArcmin,
      label: `ROI señalada (${tgt.hms_dms})`,
      source: "observatory_roi_analysis",
    });
    if (liveRefs.astroInteractStatus) {
      liveRefs.astroInteractStatus.textContent = `Analizando región (${cap.point_source}): AR ${tgt.ra_deg.toFixed(5)}°, Dec ${tgt.dec_deg >= 0 ? "+" : ""}${tgt.dec_deg.toFixed(5)}° (${tgt.hms_dms})…`;
    }
    try {
      const res = await api("/api/astro/analyze-region", "POST", {
        ra_deg: tgt.ra_deg,
        dec_deg: tgt.dec_deg,
        center_ra_deg: cap.center?.ra_deg,
        center_dec_deg: cap.center?.dec_deg,
        fov_deg: cap.fov_deg,
        survey: cap.survey,
        wcs: cap.wcs,
        pixel_x: tgt.px,
        pixel_y: tgt.py,
        captured_at_ms: cap.captured_at_ms,
        image_data_url: cap.image_data_url,
        point_source: cap.point_source,
        question,
      });
      renderAstroRegionReport(res, cap);
      if (liveRefs.astroInteractStatus && res?.ok) {
        liveRefs.astroInteractStatus.textContent = `Región analizada (${tgt.hms_dms}): ${res.catalog_identification?.summary || "Completado."}`;
      }
      return res;
    } catch (err) {
      const fail = { ok: false, error: err?.message || String(err) };
      renderAstroRegionReport(fail, cap);
      if (liveRefs.astroInteractStatus) liveRefs.astroInteractStatus.textContent = `Error analizando región: ${fail.error}`;
      return fail;
    }
  }

  function renderProvenanceRibbon(prov) {
    if (!prov || typeof prov !== "object") return null;
    const rib = el("div", undefined, "provenance-ribbon");
    const catLabels = {
      observational_real: "Observación real",
      observational_catalog: "Catálogo observacional real",
      observational_processed_preview: "Vista previa procesada (datos científicos intactos)",
      observational_ephemeris: "Efemérides reales ICRF/TDB",
      simulation: "Simulación numérica",
    };
    const cat = catLabels[prov.data_category] || prov.data_category || "Dato científico";
    const parts = [
      cat,
      prov.mission,
      prov.dataset,
      prov.data_release,
      prov.reference_frame,
      prov.retrieved_at_utc ? `Recuperado ${String(prov.retrieved_at_utc).slice(0, 19).replace("T", " ")} UTC` : "",
    ].filter(Boolean);
    rib.append(el("span", parts.join(" · ")));
    if (prov.source_url) {
      const a = document.createElement("a");
      a.href = prov.source_url;
      a.target = "_blank";
      a.rel = "noopener noreferrer";
      a.textContent = "Fuente oficial ↗";
      rib.append(" ", a);
    }
    return rib;
  }

  function syncSliderDomFromSim(sim) {
    if (!sim || !Array.isArray(sim.parameters)) return;
    for (const p of sim.parameters) {
      if (!p?.key) continue;
      liveParamValues[p.key] = p.value;
      const inp = container.querySelector(`[data-param-key="${CSS.escape(p.key)}"]`);
      if (inp) {
        if (inp.type === "checkbox") inp.checked = Boolean(p.value);
        else inp.value = String(p.value);
      }
      const valEl = container.querySelector(`[data-param-value-for="${CSS.escape(p.key)}"]`);
      if (valEl) valEl.textContent = String(p.value);
    }
  }

  function mountVisualInHost(svgHost, sim) {
    stopPlayback();
    activeSimScene3DCtrl = null;
    svgHost.replaceChildren();
    if (isLegacySim3D(sim)) {
      activeSimScene3DCtrl = mountScene3D(svgHost, sim.scene_3d);
    } else if (sim.playback?.kind === "signal_scan") {
      activePlayback = mountSignalScan(svgHost, sim);
    } else if (sim.playback?.kind === "nbody_2d") {
      activePlayback = mountNBodyPlayback(svgHost, sim.playback, { initialRunning: sim.running !== false });
    } else if (sim.kind === "fourier_generative" && Array.isArray(sim.frames) && sim.frames.length > 1) {
      activePlayback = mountFourierPlayback(svgHost, sim, {
        onFrameSync(fr) {
          if (!fr || fr.k_modes == null) return;
          liveParamValues.K_modes = fr.k_modes;
          const caption = svgHost.closest(".lab-sim-card")?.querySelector(".lab-caption") || liveRefs?.summaryEl;
          if (caption) caption.textContent = `${sim.title} · K = ${fr.k_modes} · Error relativo = ${(100 * fr.l2_error).toPrecision(3)} %`;
          const kInp = container.querySelector('[data-param-key="K_modes"]');
          if (kInp) kInp.value = String(fr.k_modes);
          const kVal = container.querySelector('[data-param-value-for="K_modes"]');
          if (kVal) kVal.textContent = String(fr.k_modes);
        },
      });
    } else if (sim.svg) {
      appendSafeSvg(svgHost, sim.svg);
    }
    // Detectar dinámicamente 3D vs 2D en la pestaña Simulación y notificar al gestor gestual
    syncLabGestureBarVisibility(activeTab, calculusCtrl?.getActiveDomain?.() || studioStore.activeCalcDomain);
    try {
      onLabContextChange?.({
        tab: activeTab,
        calcDomain: calculusCtrl?.getActiveDomain?.() || studioStore.activeCalcDomain,
        simIs3D: isSim3D(sim),
        objectId: sim?.id || null,
      });
    } catch {}
    if (activeSimScene3DCtrl && gestureMgr) {
      activeSimScene3DCtrl.setGestureBadge(Boolean(gestureMgr.getStatus?.()?.manipulationActive));
    }
  }

  async function ensureCatalog() {
    if (catalogCache.length) return catalogCache;
    try {
      const data = await api("/api/simulations/catalog");
      catalogCache = data.catalog || [];
    } catch {
      catalogCache = [];
    }
    return catalogCache;
  }

  function renderEquationTiles(eqGrid, sim) {
    eqGrid.replaceChildren();
    const eqCards = Array.isArray(sim.equation_cards) && sim.equation_cards.length
      ? sim.equation_cards
      : (sim.governing_equations || []).map((eq, idx) => ({ label: `Ecuación ${idx + 1}`, expr: eq, latex: eq }));
    for (const item of eqCards) {
      const tile = el("div", undefined, "lab-eq-tile");
      tile.append(el("span", item.label || "Ecuación", "lab-eq-label"));
      const exprWrap = el("div", undefined, "math-scroll-viewport lab-eq-expr");
      if (item.mathml) {
        const mathSpan = el("div", undefined, "lab-eq-math");
        appendSafeMathML(mathSpan, item.mathml, item.expr || item.latex || "");
        exprWrap.append(mathSpan);
      } else {
        const mathSpan = el("div", undefined, "lab-eq-math");
        const exprTxt = item.latex || item.expr || "";
        if (/[\\^_{}$]/.test(exprTxt)) {
          void renderUniversalMath(mathSpan, exprTxt, { block: false, fallbackText: exprTxt });
        } else {
          mathSpan.textContent = sanitizePlainCardText(exprTxt);
        }
        exprWrap.append(mathSpan);
      }
      tile.append(exprWrap);
      eqGrid.append(tile);
    }
  }

  function patchSimulationInPlace(updated) {
    if (!liveRefs.simId || liveRefs.simId !== updated.id) {
      render({ card: currentCard, focusedEquation: currentFocusedEq, simulation: updated });
      return;
    }
    if (liveRefs.summaryEl && updated.summary) liveRefs.summaryEl.textContent = updated.summary;
    if (liveRefs.valPill) liveRefs.valPill.textContent = updated.validation_status || "Verificado";
    if (liveRefs.rigorPill) liveRefs.rigorPill.textContent = updated.rigor_level || updated.numerical_method || "Cálculo determinista";
    if (liveRefs.verPill) liveRefs.verPill.textContent = `v${updated.version || 1}`;
    if (liveRefs.busyPill) liveRefs.busyPill.hidden = true;
    const simCardEl = container.querySelector(".lab-sim-card");
    if (simCardEl) {
      simCardEl.dataset.simVersion = String(updated.version || 1);
    }
    syncSliderDomFromSim(updated);
    if (liveRefs.svgHost) {
      mountVisualInHost(liveRefs.svgHost, updated);
    }
    if (liveRefs.eqGrid) renderEquationTiles(liveRefs.eqGrid, updated);
    if (liveRefs.icLine) {
      liveRefs.icLine.textContent = [updated.initial_conditions, updated.domain].filter(Boolean).join(" · ");
    }
    if (liveRefs.invariantsBar) {
      const cm = updated.computed_metrics || {};
      if (cm.rel_energy_drift !== undefined) {
        liveRefs.invariantsBar.hidden = false;
        liveRefs.invariantsBar.textContent =
          `Invariantes · N=${cm.n_bodies} (ℝ^${cm.state_dim}) · |ΔE/E₀|=${cm.rel_energy_drift} · |Δp|=${cm.momentum_drift} · |ΔL|=${cm.angular_momentum_drift}`;
      } else {
        liveRefs.invariantsBar.hidden = true;
      }
    }
  }

  async function generateForTopic(topic, parameters = {}) {
    if (building) return;
    building = true;
    try {
      const spec = await api("/api/simulations", "POST", { topic, parameters });
      activeSimulation = spec;
      liveParamValues = Object.fromEntries((spec.parameters || []).map((p) => [p.key, p.value]));
      if (isScientificTopic(spec.title || topic)) activeScientificTopic = spec.title || topic;
      render({ card: currentCard, focusedEquation: currentFocusedEq, simulation: spec });
      if (onNotice) onNotice(`Simulación lista: ${spec.title}`, "info");
    } catch (err) {
      if (err?.name !== "AbortError" && onNotice) onNotice(err.message, "warn");
    } finally {
      building = false;
    }
  }

  function scheduleParamUpdate(sim, key, value) {
    if (!sim) return;
    liveParamValues[key] = value;
    const params = { ...liveParamValues };
    clearTimeout(updateTimer);
    if (liveRefs.busyPill) liveRefs.busyPill.hidden = false;
    const mySeq = ++paramRequestSeq;
    updateTimer = setTimeout(async () => {
      if (activeAbortCtrl) {
        try { activeAbortCtrl.abort(); } catch {}
      }
      const ctrl = new AbortController();
      activeAbortCtrl = ctrl;
      try {
        const updated = await api(
          `/api/simulations/${sim.id}/parameters`,
          "POST",
          { kind: sim.kind, parameters: params, save: Boolean(sim.saved) },
          { signal: ctrl.signal }
        );
        // Descartar respuestas obsoletas si el usuario siguió ajustando controles
        if (mySeq !== paramRequestSeq) return;
        updated.running = sim.running !== false;
        activeSimulation = updated;
        for (const p of updated.parameters || []) liveParamValues[p.key] = p.value;
        patchSimulationInPlace(updated);
      } catch (err) {
        if (err?.name === "AbortError") return;
        if (liveRefs.busyPill) liveRefs.busyPill.hidden = true;
        if (onNotice) onNotice(err.message, "warn");
      }
    }, 85);
  }

  const hilBench = createHilBench();
  function render({ card = currentCard, focusedEquation = currentFocusedEq, simulation = activeSimulation, scientificTopic = undefined } = {}) {
    if (activeTab !== "hil") hilBench.stop();
    currentCard = card;
    currentFocusedEq = focusedEquation;
    activeSimulation = simulation;
    if (scientificTopic && isScientificTopic(scientificTopic)) {
      activeScientificTopic = scientificTopic;
    } else if (card?.scientific_topic && isScientificTopic(card.scientific_topic)) {
      activeScientificTopic = card.scientific_topic;
    } else if (card?.open_pedagogy && isScientificTopic(card.question)) {
      activeScientificTopic = card.question;
    }

    // Preservar siempre la posición y capas vivas de Aladin ANTES de reemplazar el DOM del Lab
    if (aladinInstance) {
      captureLiveAladinSnapshot({ viewActive: activeTab === "astro", flush: true });
      releaseAladin({ preserveSaved: false });
    }
    if (calculusCtrl) {
      try { calculusCtrl.destroy(); } catch {}
      calculusCtrl = null;
    }
    detachUnifiedSimStage();
    motionCtrl?.destroy(); motionCtrl = null;
    container.replaceChildren();
    container.classList.toggle("lab-host-calculus", activeTab === "calculus");
    container.classList.remove("lab-host-sim3d");
    stopPlayback();

    // Encabezado del laboratorio (compacto; se oculta automáticamente en Modo docente para maximizar la gráfica)
    const header = el("div", undefined, "lab-head" + (activeTab === "calculus" ? " lab-head-compact" : ""));
    const titleWrap = el("div");
    const hdrTitle =
      activeTab === "calculus"
        ? "SERAPH Calculus Laboratory"
        : activeTab === "cad"
          ? "SERAPH CAD Studio · Modelado Paramétrico B-Rep"
          : activeTab === "hil" ? "Banco de robótica HIL" : activeTab === "fluids"
          ? "Mecánica de Fluidos · Hidráulica 1D y Navier–Stokes 2D"
          : activeTab === "astro"
            ? "Investigación Astronómica y Atlas Celeste"
            : activeTab === "web"
              ? "Búsqueda Web Verificable y Navegador Controlado"
              : (activeSimulation?.title || activeScientificTopic || "Laboratorio generativo y análisis científico");
    titleWrap.append(
      el("span", activeTab === "calculus" ? "SERAPH · LABORATORIO MATEMÁTICO" : "SERAPH · LABORATORIO E INVESTIGACIÓN", "eyebrow"),
      el("h2", hdrTitle)
    );
    const actions = el("div", undefined, "lab-actions");

    // Pestañas integradas (Cálculo | Simulación | CAD Studio | Fluidos | Robótica HIL | Astronomía | Web)
    const tabs = el("div", undefined, "lab-tabs");
    for (const [tid, tlabel] of [["calculus", "Cálculo"], ["sim", "Simulación"], ["cad", "CAD Studio"], ["fluids", "Fluidos"], ["hil", "Robótica HIL"], ["astro", "Astronomía"], ["web", "Web"]]) {
      const tb = el("button", tlabel, "lab-tab-btn" + (activeTab === tid ? " active" : ""));
      tb.type = "button";
      tb.dataset.labTab = tid;
      tb.onclick = () => {
        if (activeTab === tid) return;
        if (activeTab === "astro") releaseAladin();
        if (activeTab === "cad" && cadCtrl) { try { cadCtrl.destroy(); } catch {} cadCtrl = null; }
        activeTab = tid;
        studioStore.saveSceneState({ activeLabTab: tid });
        render({ card: currentCard, focusedEquation: currentFocusedEq, simulation: activeSimulation });
      };
      tabs.append(tb);
    }
    actions.append(tabs);

    // Control gestual 3D: visible y admisible únicamente en motores 3D reales (Simulación 3D, CAD Studio y simulaciones 3D en Simulación)
    gestureGroupEl = null;
    if (gestureMgr) {
      const gSnap = gestureMgr.getStatus();
      const gWrap = el("div", undefined, "lab-gesture-pill-group");
      gestureGroupEl = gWrap;
      const gBtn = el("button", gSnap.universalEnabled ? "✋ Gestos 3D ON" : "✋ Gestos 3D", "lab-tab-btn lab-gesture-btn" + (gSnap.universalEnabled ? " active" : ""));
      gBtn.id = "lab-gesture-toggle";
      gBtn.type = "button";
      gBtn.setAttribute("aria-pressed", String(Boolean(gSnap.universalEnabled)));
      gBtn.title = "Control gestual 3D (activo automáticamente en escenas 3D si la cámara está encendida; filtrado en 2D)";
      gBtn.onclick = async () => {
        const curDom = calculusCtrl?.getActiveDomain?.() || studioStore.activeCalcDomain;
        const targetMod = activeTab === "cad" ? "cad" : (activeTab === "sim" ? "sim" : (curDom === "sim3d" ? "sim3d" : activeTab));
        gestureMgr.setActiveTarget({ moduleId: targetMod });
        const next = !gestureMgr.getStatus().universalEnabled;
        await gestureMgr.setUniversalEnabled(next, { openCameraIfNeeded: true, userInitiated: true });
        gBtn.classList.toggle("active", next);
        gBtn.setAttribute("aria-pressed", String(next));
        gBtn.textContent = next ? "✋ Gestos 3D ON" : "✋ Gestos 3D";
      };
      const tBtn = el("button", gSnap.timelineScrubMode ? "⏱ Línea ON" : "⏱ Línea", "lab-tab-btn lab-gesture-btn" + (gSnap.timelineScrubMode ? " active" : ""));
      tBtn.id = "lab-gesture-timeline-btn";
      tBtn.type = "button";
      tBtn.setAttribute("aria-pressed", String(Boolean(gSnap.timelineScrubMode)));
      tBtn.title = "Alternar arrastre de pinza hacia línea temporal 3D / explosión CAD";
      tBtn.onclick = () => {
        const next = !gestureMgr.getStatus().timelineScrubMode;
        gestureMgr.setTimelineScrubMode(next);
        tBtn.classList.toggle("active", next);
        tBtn.setAttribute("aria-pressed", String(next));
        tBtn.textContent = next ? "⏱ Línea ON" : "⏱ Línea";
      };
      gWrap.append(gBtn, tBtn);
      syncLabGestureBarVisibility(activeTab, calculusCtrl?.getActiveDomain?.() || studioStore.activeCalcDomain);
      actions.append(gWrap);
    }

    const backBtn = el("button", "◀ Regresar", "secondary");
    backBtn.type = "button";
    backBtn.onclick = () => {
      releaseHeavyResources();
      if (onBack) onBack();
    };
    actions.append(backBtn);
    if (card) {
      const repBtn = el("button", "Reproducir voz", "secondary");
      repBtn.type = "button";
      repBtn.onclick = () => onReplay && onReplay(card.id, null);
      actions.append(repBtn);
    }
    header.append(titleWrap, actions);
    container.append(header);
    try { onLabContextChange?.({ tab: activeTab, calcDomain: calculusCtrl?.getActiveDomain?.() || studioStore.activeCalcDomain }); } catch {}

    // ===== SERAPH CALCULUS LABORATORY (Diferencial, Multivariable, 3D + Módulos futuros) =====
    if (activeTab === "calculus") {
      calculusCtrl = renderCalculusWorkbench(container, {
        api,
        initialPayload: calculusPayload,
        onNotice,
        onAudioInterrupt,
        isTeachingMode: () => Boolean(isTeachingMode?.()),
        onToggleTeachingMode: (val) => onToggleTeachingMode?.(val),
        onSetRendererSuspended: (flag) => onSetRendererSuspended?.(flag),
        onMountSim3D,
        onSwitchSim3DToSim: () => {
          simTabViewMode = "unified3d";
          activeTab = "sim";
          studioStore.saveSceneState({ activeLabTab: "sim" });
          render({ card: currentCard, focusedEquation: currentFocusedEq, simulation: activeSimulation });
        },
        onDomainChange: (domId) => {
          syncLabGestureBarVisibility("calculus", domId);
          try { onLabContextChange?.({ tab: "calculus", calcDomain: domId }); } catch {}
        },
        onBack: () => {
          releaseHeavyResources();
          if (onBack) onBack();
        },
        onStateSync: (data) => {
          calculusPayload = data;
          if (onCalculusStateSync && data?.state) {
            onCalculusStateSync(data.state);
          }
        },
      });
      return;
    }

    // ===== PESTAÑA SERAPH CAD STUDIO (build123d / OCCT B-Rep) =====
    if (activeTab === "cad") {
      if (cadCtrl) { try { cadCtrl.destroy(); } catch {} cadCtrl = null; }
      const cadHost = el("div", undefined, "cad-stage-host");
      container.append(cadHost);
      cadCtrl = mountCadStudio(cadHost, {
        initialModel: cadModelPayload,
        gestureManager: gestureMgr,
        onNotice,
        onSetRendererSuspended,
      });
      return;
    }

    // ===== PESTAÑA FLUIDOS: HIDRÁULICA 1D Y NAVIER–STOKES 2D =====
    if (activeTab === "hil") {
      hilBench.mount(container);
      return;
    }
    if (activeTab === "fluids") {
      renderFluidsWorkbench(container, {
        fluidState,
        api,
        onNotice,
        onCatalogChange,
        onSaveSimulation: (saved) => { activeSimulation = saved; },
        onStateChange: ({ rerender = true, sync = true } = {}) => {
          persistAndSyncFluid({ sync });
          if (rerender) render({ card: currentCard, focusedEquation: currentFocusedEq, simulation: activeSimulation });
        },
      });
      return;
    }

    // ===== PESTAÑA 2: INVESTIGACIÓN ASTRONÓMICA REAL + ALADIN LITE LAZY-LOADED =====
    if (activeTab === "astro") {
      renderAstronomyTab(container);
      return;
    }

    // ===== PESTAÑA 3: BÚSQUEDA WEB VERIFICABLE Y VISOR CONTROLADO =====
    if (activeTab === "web") {
      renderWebTab(container);
      return;
    }

    // ===== PESTAÑA SIMULACIÓN CANÓNICA (Motor 3D compartido + Simulaciones 2D/clásicas) =====
    const hasShared3D = Boolean(studioStore.activeSci3DScene);
    const shouldMountUnified3D = Boolean(
      onMountSim3D && (
        simTabViewMode === "unified3d" ||
        (simTabViewMode === "auto" && (!activeSimulation || isLegacySim3D(activeSimulation)))
      )
    );

    if (onMountSim3D) {
      const modeBar = el("div", undefined, "lab-unified-sim-bar");
      const btn3d = el("button", "Motor 3D / Geometría", "lab-tab-btn" + (shouldMountUnified3D ? " active" : ""));
      btn3d.id = "sim-mode-unified3d-btn";
      btn3d.type = "button";
      btn3d.onclick = () => {
        simTabViewMode = "unified3d";
        render({ card: currentCard, focusedEquation: currentFocusedEq, simulation: activeSimulation });
      };
      const btn2d = el("button", "Simulaciones 2D / ODE", "lab-tab-btn" + (!shouldMountUnified3D ? " active" : ""));
      btn2d.id = "sim-mode-legacy-btn";
      btn2d.type = "button";
      btn2d.onclick = () => {
        simTabViewMode = "legacy";
        render({ card: currentCard, focusedEquation: currentFocusedEq, simulation: activeSimulation });
      };
      modeBar.append(btn3d, btn2d);
      if (hasShared3D && shouldMountUnified3D) {
        const badge = el("span", `Sincronizada: ${studioStore.activeSci3DScene.title || studioStore.activeSci3DScene.scene_id} · rev.${studioStore.activeSci3DScene.revision || 1}`, "lab-pill sim-sync-badge");
        badge.id = "sim-unified-sync-badge";
        modeBar.append(badge);
      }
      container.append(modeBar);
    }

    if (!shouldMountUnified3D && activeSimulation?.kind === "lesson_motion") {
      motionCtrl = mountLesson(container, activeSimulation);
      return;
    }
    if (shouldMountUnified3D) {
      titleWrap.querySelector("h2").textContent = studioStore.activeSci3DScene?.title || "Laboratorio científico 3D";
      container.classList.add("lab-host-sim3d");
      const sim3dSlot = el("div", undefined, "sim-unified-3d-slot");
      sim3dSlot.id = "sim-unified-3d-slot";
      container.append(sim3dSlot);
      lastSim3dSlot = sim3dSlot;
      unifiedSimStageCtrl = onMountSim3D(sim3dSlot, {
        viewId: "sim",
        onSetRendererSuspended,
        onSwitchLabView: () => {
          activeTab = "calculus";
          studioStore.saveSceneState({ activeLabTab: "calculus", activeCalcDomain: "sim3d" });
          render({ card: currentCard, focusedEquation: currentFocusedEq, simulation: activeSimulation });
        },
      });
      syncLabGestureBarVisibility("sim", studioStore.activeCalcDomain);
      try {
        onLabContextChange?.({
          tab: "sim",
          calcDomain: studioStore.activeCalcDomain,
          simIs3D: true,
          objectId: studioStore.activeSci3DScene?.scene_id || null,
        });
      } catch {}
      return;
    }

    // Barra contextual de generación de simulaciones + catálogo secundario
    const genBar = el("form", undefined, "lab-gen-bar");
    const topicInput = document.createElement("input");
    topicInput.type = "text";
    topicInput.placeholder = "Construye una simulación (ej. radiación de Hawking, esfera y plano, Van der Pol, FFT, órbita de Kepler)…";
    if (activeScientificTopic && !activeSimulation) topicInput.value = activeScientificTopic;
    const genBtn = el("button", "Construir simulación", "secondary");
    genBtn.type = "submit";
    genBar.onsubmit = (e) => {
      e.preventDefault();
      const q = topicInput.value.trim();
      if (q && !onScientificPrompt?.("Simula en el laboratorio: " + q)) void generateForTopic(q);
    };
    genBar.append(topicInput, genBtn);

    const catSelect = document.createElement("select");
    catSelect.style.width = "auto";
    catSelect.style.minWidth = "190px";
    const defOpt = document.createElement("option");
    defOpt.value = "";
    defOpt.textContent = "Explorar catálogo secundario…";
    catSelect.append(defOpt);
    void ensureCatalog().then((items) => {
      for (const item of items) {
        const opt = document.createElement("option");
        opt.value = item.kind;
        opt.textContent = `${item.title} · ${item.discipline}`;
        catSelect.append(opt);
      }
    });
    catSelect.onchange = () => {
      if (catSelect.value) {
        void generateForTopic(catSelect.value);
        catSelect.value = "";
      }
    };
    genBar.append(catSelect);
    container.append(genBar);

    const grid = el("div", undefined, "lab-grid");

    // 1. Ecuación ampliada si se solicitó
    if (focusedEquation) {
      const eqCard = el("section", undefined, "lab-card lab-equation-focus");
      eqCard.append(el("h3", "Ecuación ampliada"));
      const mathBox = el("div", undefined, "lab-big-math");
      appendSafeMathML(mathBox, focusedEquation.mathml, focusedEquation.latex || focusedEquation.source || "");
      eqCard.append(mathBox);
      if (focusedEquation.spoken) {
        eqCard.append(el("p", "Lectura natural: " + focusedEquation.spoken, "lab-caption"));
      }
      grid.append(eqCard);
    }

    // 2. Simulación científica determinista activa (si existe)
    liveRefs = {};
    if (activeSimulation) {
      const sim = activeSimulation;
      liveParamValues = Object.fromEntries((sim.parameters || []).map((p) => [p.key, p.value]));
      const simCard = el("section", undefined, "lab-card lab-sim-card");
      simCard.dataset.simId = sim.id || "";
      simCard.dataset.simVersion = String(sim.version || 1);

      const pills = el("div", undefined, "lab-meta-pills");
      const rigorPill = el("span", sim.rigor_level || sim.numerical_method || "Cálculo determinista", "lab-pill");
      const valPill = el("span", sim.validation_status || "Verificado", "lab-pill");
      const verPill = el("span", `v${sim.version || 1}`, "lab-pill");
      const busyPill = el("span", "Recalculando…", "lab-pill lab-busy-pill");
      busyPill.hidden = true;
      pills.append(
        el("span", sim.discipline || "Física", "lab-pill"),
        rigorPill,
        valPill,
        verPill,
        el("span", sim.running === false ? "Pausada" : "Activa", "lab-pill"),
        busyPill
      );
      simCard.append(pills);

      const summaryEl = el("p", sim.kind === "fourier_generative" ? sim.title : (sim.summary || ""), "lab-caption");
      if (sim.summary) simCard.append(summaryEl);

      const invariantsBar = el("div", "", "lab-invariants-bar");
      const cm = sim.computed_metrics || {};
      if (cm.rel_energy_drift !== undefined) {
        invariantsBar.textContent =
          `Invariantes · N=${cm.n_bodies} (ℝ^${cm.state_dim}) · |ΔE/E₀|=${cm.rel_energy_drift} · |Δp|=${cm.momentum_drift} · |ΔL|=${cm.angular_momentum_drift}`;
      } else {
        invariantsBar.hidden = true;
      }
      simCard.append(invariantsBar);

      const splitWrap = el("div", undefined, "lab-sim-split");
      const visualPane = el("div", undefined, "lab-sim-visual-pane");
      const svgHost = el("div", undefined, "lab-svg-host");
      liveRefs.summaryEl = summaryEl;
      mountVisualInHost(svgHost, sim);
      visualPane.append(svgHost);

      const ctrlPane = el("div", undefined, "lab-sim-ctrl-pane");
      // Controles paramétricos reactivos en tiempo real (físicos, numéricos y visuales)
      if (Array.isArray(sim.parameters) && sim.parameters.length) {
        const ctrlHost = el("div", undefined, "lab-controls");
        for (const p of sim.parameters) {
          ctrlHost.append(sliderControl(p, (k, v) => scheduleParamUpdate(activeSimulation || sim, k, v)));
        }
        ctrlPane.append(ctrlHost);
      }
      splitWrap.append(visualPane, ctrlPane);
      simCard.append(splitWrap);

      // Acciones de la simulación
      const simBtns = el("div", undefined, "actions");
      const saveBtn = el("button", sim.saved ? "Guardada ✓" : "Guardar simulación", "ghost-btn");
      saveBtn.type = "button";
      saveBtn.onclick = async () => {
        try {
          const saved = await api(`/api/simulations/${sim.id}/save`, "POST", activeSimulation || sim);
          activeSimulation = saved;
          saveBtn.textContent = "Guardada ✓";
          if (onNotice) onNotice("Simulación guardada en Memoria.", "info");
          if (onCatalogChange) onCatalogChange();
        } catch (err) {
          if (onNotice) onNotice(err.message, "warn");
        }
      };

      const pauseBtn = el("button", sim.running === false ? "▶ Reanudar" : "⏸ Pausar", "ghost-btn");
      pauseBtn.type = "button";
      pauseBtn.onclick = () => {
        const targetSim = activeSimulation || sim;
        targetSim.running = targetSim.running === false;
        render({ card: currentCard, focusedEquation: currentFocusedEq, simulation: targetSim });
      };

      const resetBtn = el("button", "↺ Reiniciar parámetros", "ghost-btn");
      resetBtn.type = "button";
      resetBtn.onclick = async () => {
        try {
          const resetSpec = await api(`/api/simulations/${sim.id}/reset`, "POST", { kind: sim.kind, save: Boolean(sim.saved) });
          activeSimulation = resetSpec;
          render({ card: currentCard, focusedEquation: currentFocusedEq, simulation: resetSpec });
          if (onNotice) onNotice("Parámetros restablecidos.", "info");
        } catch (err) {
          if (onNotice) onNotice(err.message, "warn");
        }
      };

      const clearBtn = el("button", "Limpiar espacio", "ghost-btn");
      clearBtn.type = "button";
      clearBtn.onclick = () => {
        activeSimulation = null;
        render({ card: currentCard, focusedEquation: currentFocusedEq, simulation: null });
      };

      const delBtn = el("button", "Eliminar simulación", "ghost-btn");
      delBtn.type = "button";
      delBtn.onclick = async () => {
        try {
          await api(`/api/simulations/${sim.id}`, "DELETE");
        } catch {}
        activeSimulation = null;
        render({ card: currentCard, focusedEquation: currentFocusedEq, simulation: null });
        if (onNotice) onNotice("Simulación eliminada (recuperable desde Papelera si estaba guardada).", "info");
        if (onCatalogChange) onCatalogChange();
      };

      simBtns.append(saveBtn, pauseBtn, resetBtn, clearBtn, delBtn);
      simCard.append(simBtns);

      // Rigor científico compacto con renderizado matemático universal KaTeX MathML
      const eqCards = Array.isArray(sim.equation_cards) && sim.equation_cards.length
        ? sim.equation_cards
        : (sim.governing_equations || []).map((eq, idx) => ({ label: `Ecuación ${idx + 1}`, expr: eq, latex: eq }));

      let eqGrid = null;
      let icLine = null;
      if (eqCards.length) {
        const mathDrawer = document.createElement("details");
        mathDrawer.className = "lab-math-drawer";
        mathDrawer.open = true;
        const mathSum = document.createElement("summary");
        mathSum.textContent = "Modelo matemático";
        mathDrawer.append(mathSum);

        eqGrid = el("div", undefined, "lab-eq-grid");
        renderEquationTiles(eqGrid, sim);
        mathDrawer.append(eqGrid);
        if (sim.initial_conditions || sim.domain) {
          icLine = el("p", [sim.initial_conditions, sim.domain].filter(Boolean).join(" · "), "lab-ic-line");
          mathDrawer.append(icLine);
        }
        simCard.append(mathDrawer);
      }

      liveRefs = { simId: sim.id, summaryEl, rigorPill, valPill, verPill, busyPill, svgHost, eqGrid, icLine, invariantsBar };

      // Hipótesis, método y limitaciones en panel desplegable secundario para no saturar verticalmente
      const hasMetaDetails = (sim.hypotheses?.length || sim.limitations?.length);
      if (hasMetaDetails) {
        const metaDrawer = document.createElement("details");
        metaDrawer.className = "lab-meta-drawer";
        const metaSum = document.createElement("summary");
        metaSum.textContent = "Hipótesis, método numérico y limitaciones";
        metaDrawer.append(metaSum);
        const detailsGrid = el("div", undefined, "lab-details-grid");

        if (sim.hypotheses?.length) {
          const hypBox = el("div", undefined, "lab-details-box");
          hypBox.append(el("h4", "Hipótesis y dominio"));
          if (sim.domain) hypBox.append(el("p", sim.domain, "lab-caption"));
          const ul = el("ul");
          for (const h of sim.hypotheses) ul.append(el("li", h));
          hypBox.append(ul);
          detailsGrid.append(hypBox);
        }

        if (sim.limitations?.length) {
          const limBox = el("div", undefined, "lab-details-box");
          limBox.append(el("h4", "Limitaciones del modelo"));
          const ul = el("ul");
          for (const l of sim.limitations) ul.append(el("li", l));
          limBox.append(ul);
          detailsGrid.append(limBox);
        }
        metaDrawer.append(detailsGrid);
        simCard.append(metaDrawer);
      }

      grid.append(simCard);
    } else if (!focusedEquation) {
      // Estado vacío limpio del laboratorio (Sección 26): jamás importar ecuaciones ni demos de otros temas
      const emptyCard = el("section", undefined, "lab-card lab-sim-card lab-empty-state");
      emptyCard.append(
        el("h3", "Espacio experimental vacío"),
        el("p", "No hay una simulación activa. Escribe un fenómeno físico o matemático arriba (por ejemplo: «oscilador amortiguado», «transferencia térmica 1D», «radiación de Hawking», «esfera y plano») o elige un experimento del catálogo secundario.", "lab-caption")
      );
      if (activeScientificTopic) {
        const ctxBtn = el("button", `Construir experimento para: «${activeScientificTopic.slice(0, 56)}»`, "secondary");
        ctxBtn.type = "button";
        ctxBtn.onclick = () => void generateForTopic(activeScientificTopic);
        emptyCard.append(ctxBtn);
      }
      grid.append(emptyCard);
    }

    // Sección 25: NO importar automáticamente ecuaciones, gráficas ni definiciones de conversaciones ajenas.
    container.append(grid);
  }

  function renderAstronomyTab(root) {
    const wb = el("div", undefined, "astro-workbench");

    // Barra rápida de consultas científicas reales (STScI MAST/JWST, CDS Sesame, IRSA/SPHEREx, Gaia DR3, Exoplanetas, JPL Horizons)
    const qForm = el("form", undefined, "lab-gen-bar astro-bar");
    const objInput = document.createElement("input");
    objInput.type = "text";
    objInput.placeholder = "Objeto, subregión o coordenadas (ej. Pilares de la Creación, Carina, M16, 274.700 -13.807, IC 1805)…";
    objInput.value = activeAstroState.data?.object_name || activeAstroState.data?.canonical_name || activeAstroState.data?.query || activeAstroState.data?.body || "";

    const srcSel = document.createElement("select");
    for (const [v, lbl] of [
      ["mast", "STScI MAST · James Webb (JWST)"],
      ["kronox", "Kronox · SPHEREx / E1 / E2 / Fotometría"],
      ["resolve", "CDS Sesame / SIMBAD"],
      ["irsa", "NASA IRSA / SPHEREx"],
      ["gaia", "ESA Gaia DR3"],
      ["exoplanets", "NASA Exoplanet Archive"],
      ["horizons", "NASA/JPL Horizons"],
    ]) {
      const o = document.createElement("option");
      o.value = v; o.textContent = lbl;
      const curView = (activeAstroState.view || "mast").startsWith("kronox") ? "kronox" : (activeAstroState.view || "mast");
      if (v === curView) o.selected = true;
      srcSel.append(o);
    }
    const runBtn = el("button", "Consultar archivo", "secondary");
    runBtn.type = "submit";
    const kronoxQuickBtn = el("button", "Mesa Kronox", "ghost-btn");
    kronoxQuickBtn.type = "button";
    kronoxQuickBtn.onclick = () => void runManualQuery("SPHEREx", "kronox");
    qForm.append(objInput, srcSel, runBtn, kronoxQuickBtn);

    async function runManualQuery(q, mode) {
      const myReqId = `ui-${Date.now().toString(36)}`;
      activeAstroRequestId = myReqId;
      runBtn.disabled = true;
      runBtn.textContent = "Consultando…";
      try {
        let data = null;
        if (mode === "kronox") {
          const [cube, assets] = await Promise.all([api("/api/astro/kronox/cube"), api("/api/astro/kronox/assets")]);
          data = { cube, assets, request_id: myReqId };
        } else if (mode === "mast") {
          data = await api(`/api/astro/mast?target=${encodeURIComponent(q)}&mission=JWST`);
          data.request_id = myReqId;
        } else if (mode === "resolve") {
          data = await api(`/api/astro/resolve?q=${encodeURIComponent(q)}`);
        } else if (mode === "exoplanets") {
          data = await api(`/api/astro/exoplanets?q=${encodeURIComponent(q)}`);
        } else if (mode === "horizons") {
          data = await api(`/api/astro/horizons?body=${encodeURIComponent(q)}`);
        } else if (mode === "irsa" || mode === "gaia") {
          const res = await api(`/api/astro/resolve?q=${encodeURIComponent(q)}`);
          if (res?.ok && res.ra_deg != null && res.dec_deg != null) {
            data = mode === "irsa"
              ? await api(`/api/astro/irsa?ra=${res.ra_deg}&dec=${res.dec_deg}&collection=spherex_qr3&target=${encodeURIComponent(res.canonical_name || q)}`)
              : await api(`/api/astro/gaia?ra=${res.ra_deg}&dec=${res.dec_deg}&radius_arcmin=5&target=${encodeURIComponent(res.canonical_name || q)}`);
            data.resolved_object = res;
          } else {
            data = res;
          }
        }
        // Descartar si el usuario lanzó otra consulta mientras esperaba
        if (activeAstroRequestId !== myReqId) return;
        // Limpiar FITS obsoleto de otro objetivo al cambiar de objeto
        activeAstroState = { view: mode, data, fits: null, requestId: myReqId };
        if (mode === "mast" && data?.ok && data?.selected?.overlay_fits_url && data?.status === "found") {
          const sel = data.selected;
          pendingAladinCmd = {
            command: "overlay_jwst_fits",
            request_id: myReqId,
            obs_id: sel.obs_id,
            product_id: sel.product_id,
            proposal_id: sel.proposal_id,
            instrument: sel.instrument,
            filters: sel.filters,
            mission: sel.mission || "JWST",
            target: data.object_name || q,
            ra_deg: sel.s_ra ?? data.ra_deg,
            dec_deg: sel.s_dec ?? data.dec_deg,
            fov_deg: data.resolved_object?.recommended_fov_deg || sel.recommended_fov_deg || 0.09,
            overlay_fits_url: sel.overlay_fits_url,
            preview_proxy_url: sel.preview_proxy_url,
            footprint: sel.footprint_polygon || [],
            survey: "P/DSS2/color",
          };
        } else if (data?.ra_deg != null && data?.dec_deg != null) {
          pendingAladinCmd = { command: "goto", request_id: myReqId, ra_deg: data.ra_deg, dec_deg: data.dec_deg, target: data.canonical_name || data.object_name || q, clear_science_overlay: true };
        } else if (data?.resolved_object?.ra_deg != null) {
          pendingAladinCmd = {
            command: mode === "gaia" ? "overlay_gaia" : "goto",
            request_id: myReqId,
            ra_deg: data.resolved_object.ra_deg,
            dec_deg: data.resolved_object.dec_deg,
            target: data.resolved_object.canonical_name || q,
            sources: data.sources || [],
            clear_science_overlay: true,
          };
        }
        if (aladinInstance && aladinHostEl && document.body.contains(aladinHostEl) && typeof refreshAstroDataCard === "function") {
          refreshAstroDataCard();
          if (pendingAladinCmd) {
            const cmdNow = pendingAladinCmd;
            pendingAladinCmd = null;
            await applyAladinCommand(cmdNow);
          }
        } else {
          render({ card: currentCard, focusedEquation: currentFocusedEq, simulation: activeSimulation });
        }
      } catch (err) {
        if (onNotice) onNotice(err.message, "warn");
      } finally {
        runBtn.disabled = false;
        runBtn.textContent = "Consultar archivo";
      }
    }

    qForm.onsubmit = async (e) => {
      e.preventDefault();
      const q = objInput.value.trim();
      if (!q) return;
      await runManualQuery(q, srcSel.value);
    };
    wb.append(qForm);

    const grid = el("div", undefined, "astro-grid");

    // Panel A: Atlas celeste interactivo Aladin Lite (carga diferida + estado por capa independiente)
    const atlasCard = el("section", undefined, "lab-card astro-atlas-card");
    const atlasHead = el("div", undefined, "astro-card-head");
    atlasHead.append(el("h3", "Atlas celeste Aladin Lite (WCS)"));
    const surveyBtns = el("div", undefined, "astro-quick-btns");
    liveRefs.surveyBtnsWrap = surveyBtns;
    for (const [label, survey] of [
      ["Óptico DSS2", "P/DSS2/color"],
      ["2MASS NIR", "P/2MASS/color"],
      ["AllWISE MIR", "P/allWISE/color"],
      ["SPHEREx 102 ch", "P/SPHEREx/color"],
    ]) {
      const sb = el("button", label, "ghost-btn astro-survey-btn" + (normalizeSurveyId(activeBaseSurvey) === survey ? " active" : ""));
      sb.type = "button";
      sb.dataset.surveyId = survey;
      sb.onclick = () => {
        activeBaseSurvey = survey;
        updateSurveyButtonsUI(survey);
        const curSnap = savedAstroViewport;
        void applyAladinCommand({
          command: "survey",
          survey,
          ra_deg: curSnap?.center?.ra_deg ?? lastAladinState?.ra_deg,
          dec_deg: curSnap?.center?.dec_deg ?? lastAladinState?.dec_deg,
          fov_deg: curSnap?.fov_deg ?? lastAladinState?.fov_deg,
        });
      };
      surveyBtns.append(sb);
    }
    const openAtlasBtn = el("button", "Cargar atlas", "ghost-btn");
    openAtlasBtn.type = "button";
    openAtlasBtn.onclick = () => {
      // Preservar siempre el relevamiento activo, posición y FoV (nunca revertir a DSS2)
      const baseCmd = pendingAladinCmd || (savedAstroViewport?.center ? {
        command: "goto",
        ra_deg: savedAstroViewport.center.ra_deg,
        dec_deg: savedAstroViewport.center.dec_deg,
        fov_deg: savedAstroViewport.fov_deg || 0.6,
        survey: activeBaseSurvey || savedAstroViewport.base_survey || "P/DSS2/color",
      } : lastAladinState);
      if (baseCmd) {
        void applyAladinCommand({ ...baseCmd, survey: activeBaseSurvey || baseCmd.survey || "P/DSS2/color" });
      } else if (objInput.value.trim()) {
        void runManualQuery(objInput.value.trim(), srcSel.value);
      } else {
        void applyAladinCommand({ command: "goto", ra_deg: 10.6847, dec_deg: 41.2687, fov_deg: 1.5, survey: activeBaseSurvey || "P/DSS2/color" });
      }
    };
    const fsBtn = el("button", "⛶ Pantalla completa", "ghost-btn");
    fsBtn.type = "button";
    fsBtn.onclick = () => {
      const isFs = atlasCard.classList.toggle("fullscreen");
      fsBtn.textContent = isFs ? "✕ Salir pantalla completa" : "⛶ Pantalla completa";
      setTimeout(() => { try { window.dispatchEvent(new Event("resize")); } catch {} }, 80);
    };
    surveyBtns.append(openAtlasBtn, fsBtn);
    atlasHead.append(surveyBtns);
    atlasCard.append(atlasHead);

    // Barra interactiva de selección, medición angular, Gaia DR3 e identificación inmediata
    const interactBar = el("div", undefined, "astro-quick-btns");
    interactBar.style.marginBottom = "6px";
    const modeButtons = [];
    for (const [mId, mLbl] of [
      ["pan", "Explorar"],
      ["pick_point", "⊕ Seleccionar fuente"],
      ["pick_region", "◯ Región circular"],
      ["measure_dist", "📏 Medir distancia"],
    ]) {
      const mb = el("button", mLbl, "ghost-btn astro-survey-btn" + (atlasInteractMode === mId ? " active" : ""));
      mb.type = "button";
      mb.dataset.interactMode = mId;
      mb.onclick = () => {
        atlasInteractMode = mId;
        measureAnchorPt = null;
        for (const b of modeButtons) b.classList.toggle("active", b.dataset.interactMode === mId);
        if (liveRefs.astroInteractStatus) {
          const hints = {
            pan: "Modo explorar: arrastra para mover el cielo (Shift+clic selecciona un punto).",
            pick_point: "Modo selección: haz clic sobre cualquier estrella o región en el atlas.",
            pick_region: `Modo región circular (r=${activeRegionRadiusArcmin}′): haz clic en el centro de la región.`,
            measure_dist: "Modo regla angular: haz clic en el punto A y luego en el punto B.",
          };
          liveRefs.astroInteractStatus.textContent = hints[mId] || "";
        }
      };
      modeButtons.push(mb);
      interactBar.append(mb);
    }

    const gaiaOverlayBtn = el("button", "+ Gaia DR3", "ghost-btn");
    gaiaOverlayBtn.type = "button";
    gaiaOverlayBtn.onclick = async () => {
      const snap = captureLiveAladinSnapshot({ viewActive: true, flush: false }) || savedAstroViewport;
      const ra = snap?.center?.ra_deg ?? 10.6847;
      const dec = snap?.center?.dec_deg ?? 41.2687;
      gaiaOverlayBtn.disabled = true;
      gaiaOverlayBtn.textContent = "Gaia…";
      try {
        const gData = await api(`/api/astro/gaia?ra=${ra}&dec=${dec}&radius_arcmin=8&limit=40`);
        if (gData?.ok && Array.isArray(gData.sources)) {
          await applyAladinCommand({ command: "overlay_gaia", ra_deg: ra, dec_deg: dec, sources: gData.sources });
          if (liveRefs.astroInteractStatus) {
            liveRefs.astroInteractStatus.textContent = `Capa Gaia DR3 superpuesta: ${gData.count} fuentes (${gData.reliable_3d_sources} con paralaje SNR ≥ 5).`;
          }
        }
      } catch (err) {
        if (onNotice) onNotice(err.message, "warn");
      } finally {
        gaiaOverlayBtn.disabled = false;
        gaiaOverlayBtn.textContent = "+ Gaia DR3";
      }
    };

    const identifyBtn = el("button", "Identificar mira/selección", "ghost-btn");
    identifyBtn.type = "button";
    identifyBtn.onclick = async () => {
      const snap = captureLiveAladinSnapshot({ viewActive: true, flush: true }) || savedAstroViewport;
      const pt = activeSelectionObj || snap?.center;
      if (!pt || !Number.isFinite(Number(pt.ra_deg))) return;
      identifyBtn.disabled = true;
      identifyBtn.textContent = "Identificando…";
      try {
        const fov = snap?.fov_deg || 0.25;
        const idRes = await api(`/api/astro/identify?ra=${pt.ra_deg}&dec=${pt.dec_deg}&fov_deg=${fov}`);
        if (idRes?.ok) {
          const top = idRes.top_candidate;
          if (top) {
            const aliasStr = Array.isArray(top.aliases) && top.aliases.length ? ` [${top.aliases.slice(0, 3).join(", ")}]` : "";
            const spStr = top.sp_type ? ` · ${top.sp_type}` : "";
            const magStr = top.vmag != null ? ` · V=${top.vmag}` : "";
            const distStr = top.approx_distance_ly ? ` · ~${top.approx_distance_ly} al` : "";
            const msg = `Identificado (${top.catalog}): ${top.main_id}${aliasStr} (${top.otype_label}${spStr}${magStr}${distStr}) a ${top.sep_arcsec}″. ${idRes.foreground_star_caveat || ""}`;
            if (liveRefs.astroInteractStatus) liveRefs.astroInteractStatus.textContent = msg;
          } else {
            if (liveRefs.astroInteractStatus) {
              liveRefs.astroInteractStatus.textContent = `Sin objeto catalogado dentro de ${idRes.search_radius_arcsec}″ en (${idRes.ra_deg}°, ${idRes.dec_deg}°).`;
            }
          }
        }
      } catch (err) {
        if (onNotice) onNotice(err.message, "warn");
      } finally {
        identifyBtn.disabled = false;
        identifyBtn.textContent = "Identificar mira/selección";
      }
    };

    const analyzePointerBtn = el("button", "🔍 Analizar lo que señalo", "secondary");
    analyzePointerBtn.type = "button";
    analyzePointerBtn.id = "astro-analyze-pointer-btn";
    analyzePointerBtn.onclick = async () => {
      analyzePointerBtn.disabled = true;
      analyzePointerBtn.textContent = "Analizando región…";
      try {
        await analyzeSelectedRegion("Analiza la región celeste que estoy señalando en el observatorio.");
      } finally {
        analyzePointerBtn.disabled = false;
        analyzePointerBtn.textContent = "🔍 Analizar lo que señalo";
      }
    };

    const clearSelBtn = el("button", "Limpiar selección", "ghost-btn");
    clearSelBtn.type = "button";
    clearSelBtn.id = "btn-clear-astro-selection";
    clearSelBtn.onclick = () => {
      clearAllSelections();
    };
    interactBar.append(gaiaOverlayBtn, identifyBtn, analyzePointerBtn, clearSelBtn);
    atlasCard.append(interactBar);

    const surveyMetaBar = el("div", "", "lab-caption");
    surveyMetaBar.id = "seraph-survey-meta";
    liveRefs.surveyMetaBar = surveyMetaBar;
    atlasCard.append(surveyMetaBar);
    updateSurveyButtonsUI(activeBaseSurvey);

    const astroInteractStatus = el("div", "", "lab-caption");
    astroInteractStatus.id = "seraph-astro-interact-status";
    liveRefs.astroInteractStatus = astroInteractStatus;
    atlasCard.append(astroInteractStatus);

    const astroRegionReport = el("div", undefined, "astro-status-box astro-region-report");
    astroRegionReport.id = "seraph-astro-region-report";
    astroRegionReport.hidden = true;
    liveRefs.astroRegionReport = astroRegionReport;
    atlasCard.append(astroRegionReport);

    // Estado independiente por capa: Fondo HiPS · Capa científica FITS/WCS · Vista previa STScI
    const layerBar = el("div", undefined, "astro-layer-bar");
    layerBar.id = "seraph-astro-layers";
    liveRefs.astroLayerBar = layerBar;
    atlasCard.append(layerBar);

    const aladinDiag = el("div", "", "provenance-ribbon aladin-diag");
    aladinDiag.id = "seraph-aladin-diag";
    aladinDiag.dataset.aladinStatus = "idle";
    atlasCard.append(aladinDiag);

    const aladinCoordBar = el("div", "", "lab-invariants-bar");
    aladinCoordBar.id = "seraph-aladin-coords";
    liveRefs.aladinCoordBar = aladinCoordBar;
    atlasCard.append(aladinCoordBar);

    const aladinHost = el("div", undefined, "aladin-stage");
    aladinHost.id = "seraph-aladin-lite";
    aladinHost.dataset.aladinStatus = "idle";
    aladinHost.dataset.layerConfirmed = astroLayerState.science_fits_layer;
    aladinHost.append(el("p", "Atlas en reposo para conservar memoria en Raspberry Pi 5. Pulsa «Consultar archivo» o pide a SERAPH una observación de James Webb o SPHEREx.", "lab-caption"));
    atlasCard.append(aladinHost);
    liveRefs.aladinHost = aladinHost;
    liveRefs.aladinDiagEl = aladinDiag;
    setAladinDiag("idle", "Biblioteca local v3.9.4 lista para carga diferida");
    updateAstroLayerBadges();
    if (savedAstroViewport?.center) updateLiveCoordRibbon(savedAstroViewport);

    // Controles de capa científica (opacidad, paleta y escala nativa vs zoom digital)
    const ovCtrl = el("div", undefined, "astro-overlay-controls");
    const opLbl = document.createElement("label");
    opLbl.textContent = "Opacidad capa WCS ";
    const opRange = document.createElement("input");
    opRange.type = "range"; opRange.min = "0"; opRange.max = "1"; opRange.step = "0.05";
    opRange.value = String(scienceLayerOpacity);
    opRange.oninput = () => {
      scienceLayerOpacity = Number(opRange.value);
      try { activeScienceLayerRef?.setOpacity?.(scienceLayerOpacity); } catch {}
      captureLiveAladinSnapshot({ viewActive: true, flush: false });
    };
    opLbl.append(opRange);

    const cmLbl = document.createElement("label");
    cmLbl.textContent = "Paleta ";
    const cmSel = document.createElement("select");
    for (const cm of ["magma", "inferno", "viridis", "grayscale", "heat"]) {
      const opt = document.createElement("option");
      opt.value = cm; opt.textContent = cm;
      if (cm === scienceLayerColormap) opt.selected = true;
      cmSel.append(opt);
    }
    cmSel.onchange = () => {
      scienceLayerColormap = cmSel.value;
      try { activeScienceLayerRef?.setColormap?.(scienceLayerColormap); } catch {}
      captureLiveAladinSnapshot({ viewActive: true, flush: true });
    };
    cmLbl.append(cmSel);

    const scaleBadge = el("span", "FoV —", "lab-pill");
    scaleBadge.id = "seraph-astro-scale";
    liveRefs.scaleBadge = scaleBadge;
    ovCtrl.append(opLbl, cmLbl, scaleBadge);
    atlasCard.append(ovCtrl);

    // Panel contextual de selecciones, gestión de capas y acciones científicas (FASE 5 · Sec. 13–14)
    const selectionPanel = el("div", undefined, "astro-sel-panel");
    selectionPanel.id = "seraph-astro-selection-panel";
    liveRefs.selectionPanel = selectionPanel;
    atlasCard.append(selectionPanel);
    renderSelectionContextPanel();

    grid.append(atlasCard);

    if (skipAutoAstroRestore) {
      // applyAladinCommand en curso montará/navegará directamente sin restaurar coordenadas antiguas
    } else if (pendingAladinCmd) {
      const cmdToRun = pendingAladinCmd;
      pendingAladinCmd = null;
      void applyAladinCommand(cmdToRun);
    } else if (activeAstroState.data?.ra_deg != null && activeAstroState.data?.dec_deg != null) {
      // Priorizar el objetivo activo recién consultado sobre cualquier savedAstroViewport anterior
      void applyAladinCommand({
        command: "goto",
        request_id: activeAstroState.requestId || `data-${Date.now().toString(36)}`,
        ra_deg: activeAstroState.data.ra_deg,
        dec_deg: activeAstroState.data.dec_deg,
        target: activeAstroState.data.canonical_name || activeAstroState.data.object_name || "",
        fov_deg: activeAstroState.data.fov_deg || activeAstroState.data.recommended_fov_deg || 0.9,
        survey: activeBaseSurvey || "P/DSS2/color",
      });
    } else if (activeAstroState.data?.resolved_object?.ra_deg != null && activeAstroState.data?.resolved_object?.dec_deg != null) {
      const ro = activeAstroState.data.resolved_object;
      void applyAladinCommand({
        command: "goto",
        request_id: activeAstroState.requestId || `data-${Date.now().toString(36)}`,
        ra_deg: ro.ra_deg,
        dec_deg: ro.dec_deg,
        target: ro.canonical_name || "",
        fov_deg: ro.recommended_fov_deg || 0.9,
        survey: activeBaseSurvey || "P/DSS2/color",
      });
    } else if (savedAstroViewport?.center?.ra_deg != null) {
      // Prioridad D: Restaurar automáticamente la última vista guardada de ESTA sesión (centro, zoom, fondo, capa WCS y selección)
      const sv = savedAstroViewport;
      const sl = sv.science_layer || {};
      if (sl.opacity != null) scienceLayerOpacity = Number(sl.opacity);
      if (sl.colormap) scienceLayerColormap = sl.colormap;
      if (sv.selection) activeSelectionObj = { ...sv.selection };
      const restoreCmd = (sl.active && sl.overlay_fits_url)
        ? {
            command: "overlay_jwst_fits",
            _restoring: true,
            request_id: `restore-${sv.rev}`,
            ra_deg: sv.center.ra_deg,
            dec_deg: sv.center.dec_deg,
            fov_deg: sv.fov_deg,
            survey: sv.base_survey || "P/DSS2/color",
            obs_id: sl.obs_id,
            product_id: sl.product_id,
            proposal_id: sl.proposal_id,
            mission: sl.mission,
            instrument: sl.instrument,
            filters: sl.filters,
            overlay_fits_url: sl.overlay_fits_url,
            preview_proxy_url: sl.preview_proxy_url,
            footprint: sl.footprint || [],
          }
        : {
            command: sv.selection ? "mark_selection" : "goto",
            _restoring: true,
            ra_deg: sv.center.ra_deg,
            dec_deg: sv.center.dec_deg,
            fov_deg: sv.fov_deg,
            survey: sv.base_survey || "P/DSS2/color",
            selection: sv.selection || null,
          };
      void applyAladinCommand(restoreCmd);
    }

    // Panel B: Datos observacionales reales + procedencia científica explícita (actualizable en sitio sin destruir Aladin)
    const dataCard = el("section", undefined, "lab-card astro-data-card");
    function renderDataCardContent() {
      dataCard.replaceChildren();
      const d = activeAstroState.data;
      const view = activeAstroState.view;

    if (!d) {
      dataCard.append(
        el("h3", "Archivos astronómicos conectados"),
        el("p", "Consulta en vivo STScI MAST (James Webb JWST / Hubble / HLSP con capa WCS en Aladin Lite), CDS Sesame/SIMBAD, VizieR, NASA/IPAC IRSA (SPHEREx / 2MASS / AllWISE + FITS Astropy), ESA Gaia DR3, NASA Exoplanet Archive y NASA/JPL Horizons.", "lab-caption")
      );
    } else {
      const provRib = renderProvenanceRibbon(d.provenance);
      if (provRib) dataCard.append(provRib);

      if (view === "mast") {
        if (d.ambiguous) {
          const box = el("div", undefined, "astro-status-box");
          box.append(el("h3", `Desambiguación requerida: «${d.query}»`), el("p", d.error, "lab-caption"));
          const btnRow = el("div", undefined, "actions");
          for (const cand of d.candidates || []) {
            const cb = el("button", cand.label, "ghost-btn");
            cb.type = "button";
            cb.onclick = () => {
              objInput.value = cand.query;
              void runManualQuery(cand.query, cand.kind === "solar_system" ? "horizons" : "mast");
            };
            btnRow.append(cb);
          }
          box.append(btnRow);
          dataCard.append(box);
        } else if (!d.ok) {
          const box = el("div", undefined, "astro-status-box");
          box.append(el("h3", "Archivo STScI MAST no disponible"), el("p", d.error || "Error consultando MAST.", "lab-caption"));
          dataCard.append(box);
        } else if (d.status === "no_coverage") {
          const box = el("div", undefined, "astro-status-box");
          box.append(
            el("h3", `Sin cobertura ${d.mission || "JWST"} en STScI MAST`),
            el("p", d.message || "No se hallaron observaciones calibradas públicas en esta posición.", "lab-caption")
          );
          const altRow = el("div", undefined, "actions");
          for (const alt of d.alternatives || []) {
            const ab = el("button", `${alt.mission} (otra misión)`, "ghost-btn");
            ab.type = "button";
            ab.title = alt.label;
            ab.onclick = () => {
              if (alt.survey) void applyAladinCommand({ command: "survey", survey: alt.survey, clear_science_overlay: true });
              else if (alt.action === "irsa") void runManualQuery(d.object_name || objInput.value.trim(), "irsa");
            };
            altRow.append(ab);
          }
          box.append(altRow);
          dataCard.append(box);
        } else if (d.status === "restricted") {
          const box = el("div", undefined, "astro-status-box");
          box.append(
            el("h3", `Observaciones ${d.mission} con acceso restringido`),
            el("p", d.status_note, "lab-caption")
          );
          dataCard.append(box);
        } else {
          const sel = d.selected || {};
          dataCard.append(
            el("h3", `STScI MAST · ${d.mission || "JWST"} · ${d.object_name || sel.target_name || "Campo"}`),
            el("p", `${d.status_note || ""} · ${d.image_count || 0} imágenes I2D · ${d.spectrum_count || 0} espectros · ${d.cached ? "caché" : `${d.elapsed_ms || 0} ms`}`, "lab-caption")
          );

          // Selector rápido de filtros e instrumentos (NIRCam ↔ MIRI) sin destruir Aladin Lite
          if (Array.isArray(d.images) && d.images.length) {
            const chipWrap = el("div", undefined, "astro-filter-chips");
            let activeObsId = sel.obs_id;
            const previewImgRef = { img: null, cap: null };
            const selectProduct = (item, btnEl) => {
              activeObsId = item.obs_id;
              d.selected = item;
              for (const c of chipWrap.children) c.classList.toggle("active", c === btnEl);
              if (previewImgRef.img && item.preview_proxy_url) {
                previewImgRef.img.src = item.preview_proxy_url;
                previewImgRef.img.alt = `Quicklook STScI MAST ${item.obs_id}`;
              }
              if (previewImgRef.cap) {
                previewImgRef.cap.textContent = `Producto oficial STScI: ${item.product_filename || item.obs_id} · Prog. ${item.proposal_id} · ${item.instrument} · ${item.filters} · ${item.data_rights}`;
              }
              void applyAladinCommand({
                command: "overlay_jwst_fits",
                request_id: activeAstroRequestId || `filt-${Date.now().toString(36)}`,
                obs_id: item.obs_id,
                product_id: item.product_id,
                proposal_id: item.proposal_id,
                instrument: item.instrument,
                filters: item.filters,
                mission: item.mission || "JWST",
                target: d.object_name || item.target_name,
                ra_deg: item.s_ra ?? d.ra_deg,
                dec_deg: item.s_dec ?? d.dec_deg,
                fov_deg: d.resolved_object?.recommended_fov_deg || item.recommended_fov_deg || 0.09,
                overlay_fits_url: item.overlay_fits_url,
                preview_proxy_url: item.preview_proxy_url,
                footprint: item.footprint_polygon || [],
              });
            };
            for (const imgObs of d.images.slice(0, 12)) {
              const chip = el("button", `${imgObs.instrument_short} ${imgObs.filters}`, "astro-filter-chip" + (imgObs.obs_id === activeObsId ? " active" : ""));
              chip.type = "button";
              chip.dataset.obsId = imgObs.obs_id;
              chip.dataset.instrument = imgObs.instrument_short;
              chip.dataset.filter = imgObs.filters;
              chip.onclick = () => selectProduct(imgObs, chip);
              chipWrap.append(chip);
            }
            dataCard.append(chipWrap);

            // Panel separado y acreditado de vista rápida STScI MAST (_i2d.jpg)
            if (sel.preview_proxy_url) {
              const pBox = el("div", undefined, "astro-preview-card");
              pBox.append(el("h4", "Vista previa oficial calibrada STScI MAST (panel acreditado separado)"));
              const pImg = document.createElement("img");
              pImg.src = sel.preview_proxy_url;
              pImg.alt = `Quicklook STScI MAST ${sel.obs_id}`;
              pImg.className = "astro-preview-img";
              pImg.onload = () => { astroLayerState.preview_panel = "ready"; updateAstroLayerBadges(); };
              pImg.onerror = () => { astroLayerState.preview_panel = "error"; updateAstroLayerBadges(); };
              const pCap = el("p", `Producto oficial STScI: ${sel.product_filename || sel.obs_id} · Prog. ${sel.proposal_id} · ${sel.instrument} · ${sel.filters} · ${sel.data_rights}`, "lab-caption");
              previewImgRef.img = pImg;
              previewImgRef.cap = pCap;
              pBox.append(pImg, pCap);
              dataCard.append(pBox);
            }
          }

          // Tabla completa separando obs_id, producto, instrumento, filtro, programa y tipo (imagen vs espectro)
          const tblWrap = el("div", undefined, "astro-table-wrap");
          const tbl = el("table", undefined, "astro-table");
          tbl.innerHTML = "<thead><tr><th>Prog.</th><th>Instrumento</th><th>Filtro</th><th>Tipo</th><th>Derechos</th><th>Acción</th></tr></thead><tbody></tbody>";
          const tb = tbl.querySelector("tbody");
          for (const obs of (d.observations || []).slice(0, 14)) {
            const tr = document.createElement("tr");
            tr.append(
              el("td", obs.proposal_id || "—"),
              el("td", obs.instrument || "—"),
              el("td", obs.filters || "—"),
              el("td", `${obs.dataproduct_type || ""} (${obs.subgroup || ""})`),
              el("td", obs.data_rights || "—", obs.is_public ? "astro-badge-ok" : "astro-badge-warn")
            );
            const tdAct = document.createElement("td");
            if (obs.is_public && obs.overlay_fits_url) {
              const bOv = el("button", "Ver WCS", "ghost-btn");
              bOv.type = "button";
              bOv.onclick = () => void applyAladinCommand({
                command: "overlay_jwst_fits",
                request_id: activeAstroRequestId || `tbl-${Date.now().toString(36)}`,
                obs_id: obs.obs_id,
                product_id: obs.product_id,
                proposal_id: obs.proposal_id,
                instrument: obs.instrument,
                filters: obs.filters,
                mission: obs.mission || "JWST",
                target: d.object_name || obs.target_name,
                ra_deg: obs.s_ra ?? d.ra_deg,
                dec_deg: obs.s_dec ?? d.dec_deg,
                fov_deg: obs.recommended_fov_deg || 0.09,
                overlay_fits_url: obs.overlay_fits_url,
                preview_proxy_url: obs.preview_proxy_url,
                footprint: obs.footprint_polygon || [],
              });
              tdAct.append(bOv);
            } else if (obs.mast_download_url) {
              const a = document.createElement("a");
              a.href = obs.mast_download_url;
              a.target = "_blank";
              a.rel = "noopener noreferrer";
              a.textContent = "MAST ↗";
              tdAct.append(a);
            } else {
              tdAct.textContent = "—";
            }
            tr.append(tdAct);
            tb.append(tr);
          }
          tblWrap.append(tbl);
          dataCard.append(tblWrap);
        }
      } else if (view && view.startsWith("kronox")) {
        // Mesa científica integrada Kronox: SPHEREx 102 ch + Compositor RGB + E1 + E2 + Fotometría WCS + Exportación
        const kState = activeAstroState.kronox || {
          cube: d.cube || null,
          assets: d.assets || null,
          e1: view === "kronox_e1" ? d : null,
          e2: view === "kronox_e2" ? d : null,
          sources: view === "kronox_sources" ? d : null,
          compare: view === "kronox_compare" ? d : null,
          photometry: view === "kronox_photometry" ? d : null,
          spectrum: view === "kronox_spectrum" ? d : null,
          uploadedFits: null,
          apA: { x: 96, y: 108, r_ap_px: 3.5 },
          apB: { x: 124, y: 114, r_ap_px: 3.5 },
          userSelectedSeed: null,
          userSelectedApA: false,
          userSelectedApB: false,
          clickMode: "e1",
          threshold: view === "kronox_e1" && d.threshold != null ? Number(d.threshold) : 0.72,
          opacity: 0.72,
          subspace: "all",
          e1Mode: "similarity",
          kClusters: 6,
          rIdx: 15, gIdx: 8, bIdx: 1, stretch: "asinh",
          pLow: 1.5, pHigh: 99.2, brightness: 0.0, contrast: 1.0,
          benchmark: null,
        };
        if (d.cube) kState.cube = d.cube;
        if (d.assets) kState.assets = d.assets;
        if (view === "kronox_e1") {
          kState.e1 = d;
          if (d.threshold != null) kState.threshold = Number(d.threshold);
          if (d.opacity != null) kState.opacity = Number(d.opacity);
          if (d.seed) kState.userSelectedSeed = [d.seed.x, d.seed.y];
        }
        if (view === "kronox_e2") kState.e2 = d;
        if (view === "kronox_sources") kState.sources = d;
        if (view === "kronox_compare") kState.compare = d;
        if (view === "kronox_photometry") kState.photometry = d;
        if (view === "kronox_spectrum") kState.spectrum = d;
        if (view === "kronox_rgb" && kState.cube && d.image_data_url) kState.cube.rgb_preview = d;
        if (view === "kronox_roi" && d.x != null && d.y != null) {
          if (d.slot === "apB") { kState.apB = { x: d.x, y: d.y, r_ap_px: d.r_ap_px || 3.5 }; kState.userSelectedApB = true; }
          else { kState.apA = { x: d.x, y: d.y, r_ap_px: d.r_ap_px || 3.5 }; kState.userSelectedApA = true; kState.userSelectedSeed = [d.x, d.y]; }
        }
        activeAstroState.kronox = kState;
        if (kState.cube) captureLiveAladinSnapshot({ viewActive: true, flush: true });

        dataCard.append(el("h3", "Mesa científica Kronox · SPHEREx 102 ch, E1 (64D), E2 Temporal y Fotometría WCS"));
        const cube = kState.cube;
        if (!cube) {
          const loadCubeBtn = el("button", "Cargar cubo SPHEREx V2 local", "secondary");
          loadCubeBtn.type = "button";
          loadCubeBtn.onclick = () => void runManualQuery("SPHEREx", "kronox");
          dataCard.append(el("p", "Pulsa para cargar el cubo SPHEREx calibrado (D1–D6) y habilitar el compositor RGB, E1, E2 y fotometría WCS.", "lab-caption"), loadCubeBtn);
        } else {
          dataCard.append(
            el("p", `${cube.field?.name || cube.dataset_id} · ${cube.shape?.join("×")} · ${cube.axis_separation?.spectral_axis || ""} · ${cube.axis_separation?.temporal_axis || ""}`, "lab-caption"),
            el("p", cube.channel_102_audit?.note || "", "lab-caption")
          );

          // Selector independiente de detectores SPHEREx D1–D6 + pares simultáneos + deslizador 102 canales LVF (FASE 7 · Sec. 17)
          const detStrip = el("div", undefined, "kronox-det-strip");
          detStrip.id = "seraph-kronox-detectors";
          const availWaves = (cube.wavelengths_um || []).map(Number);
          const findBandIdxForDet = (detCode) => {
            const spec = SPHEREX_LVF_BANDS.find((x) => x.det === detCode);
            if (!spec) return -1;
            const inRange = [];
            availWaves.forEach((w, idx) => {
              if (Number.isFinite(w) && w >= spec.wMin - 0.02 && w <= spec.wMax + 0.02) inRange.push(idx);
            });
            return inRange.length ? inRange[Math.floor(inRange.length / 2)] : -1;
          };
          for (const dInfo of SPHEREX_LVF_BANDS) {
            const bIdx = findBandIdxForDet(dInfo.det);
            const hasDet = bIdx >= 0;
            const dBtn = el("button", `${dInfo.det} (${dInfo.wMin}–${dInfo.wMax} µm)${hasDet ? "" : " · sin cob."}`, "kronox-det-btn" + (hasDet ? "" : " missing"));
            dBtn.type = "button";
            dBtn.dataset.detector = dInfo.det;
            dBtn.onclick = async () => {
              if (!hasDet) {
                if (onNotice) onNotice(`Detector ${dInfo.det}: SIN COBERTURA en este bundle local.`, "warn");
                return;
              }
              for (const b of detStrip.querySelectorAll(".kronox-det-btn")) b.classList.toggle("active", b === dBtn);
              kState.gIdx = bIdx;
              const r = await api("/api/astro/kronox/rgb", "POST", { r_idx: bIdx, g_idx: bIdx, b_idx: bIdx, stretch: kState.stretch });
              if (r?.image_data_url) { cube.rgb_preview = r; baseImg.src = r.image_data_url; }
            };
            detStrip.append(dBtn);
          }
          for (const [pLabel, dA, dB] of [["Par D1+D4", "D1", "D4"], ["Par D2+D5", "D2", "D5"], ["Par D3+D6", "D3", "D6"]]) {
            const iA = findBandIdxForDet(dA);
            const iB = findBandIdxForDet(dB);
            const pBtn = el("button", pLabel, "kronox-det-btn" + (iA >= 0 && iB >= 0 ? "" : " missing"));
            pBtn.type = "button";
            pBtn.onclick = async () => {
              if (iA < 0 || iB < 0) return;
              const r = await api("/api/astro/kronox/rgb", "POST", { r_idx: iB, g_idx: Math.round((iA + iB) / 2), b_idx: iA, stretch: kState.stretch });
              if (r?.image_data_url) { cube.rgb_preview = r; baseImg.src = r.image_data_url; }
            };
            detStrip.append(pBtn);
          }
          dataCard.append(detStrip);

          const ch102Row = el("div", undefined, "kronox-controls-row");
          const ch102Lbl = el("span", "", "lab-pill");
          ch102Lbl.id = "seraph-kronox-ch102-label";
          const ch102Slider = document.createElement("input");
          ch102Slider.type = "range"; ch102Slider.min = "1"; ch102Slider.max = "102"; ch102Slider.step = "1";
          ch102Slider.value = String(kState.lvfChannel || 42);
          ch102Slider.id = "seraph-kronox-ch102-slider";
          const updateCh102Label = (val) => {
            const info = describeSpherexChannel(val);
            const waves = cube.wavelengths_um || [];
            let nearestIdx = -1;
            let bestDiff = 99;
            waves.forEach((w, idx) => {
              const diff = Math.abs(Number(w) - info.wave_um);
              if (diff < bestDiff) { bestDiff = diff; nearestIdx = idx; }
            });
            const isGap = info.channel === 51 || info.channel === 52;
            const statusTxt = isGap
              ? "SIN COBERTURA (borde D3/D4)"
              : (bestDiff <= 0.22 && nearestIdx >= 0 ? `Banda bundle #${nearestIdx + 1} (${waves[nearestIdx]} µm)` : "Fuera de muestreo local");
            ch102Lbl.textContent = `Canal ${info.channel}/102 · ${info.detector} · λ=${info.wave_um} µm (R≈${info.resolving_power}) · ${statusTxt}`;
            return { info, nearestIdx, bestDiff };
          };
          updateCh102Label(ch102Slider.value);
          ch102Slider.oninput = () => {
            kState.lvfChannel = Number(ch102Slider.value);
            updateCh102Label(ch102Slider.value);
          };
          ch102Slider.onchange = async () => {
            const { nearestIdx, bestDiff } = updateCh102Label(ch102Slider.value);
            if (nearestIdx >= 0 && bestDiff <= 0.25) {
              kState.gIdx = nearestIdx;
              const r = await api("/api/astro/kronox/rgb", "POST", { r_idx: nearestIdx, g_idx: nearestIdx, b_idx: nearestIdx, stretch: kState.stretch });
              if (r?.image_data_url) { cube.rgb_preview = r; baseImg.src = r.image_data_url; }
            }
          };
          ch102Row.append("LVF 102 ch:", ch102Slider, ch102Lbl);
          dataCard.append(ch102Row);

          // Compositor RGB avanzado (R, G, B + stretch + percentiles + brillo/contraste + histograma)
          const rgbRow = el("div", undefined, "kronox-controls-row");
          const mkBandSel = (val) => {
            const s = document.createElement("select");
            (cube.band_names || []).forEach((bn, idx) => {
              const opt = document.createElement("option");
              opt.value = String(idx);
              opt.textContent = `${bn} (${cube.wavelengths_um?.[idx]} µm)`;
              if (idx === val) opt.selected = true;
              s.append(opt);
            });
            return s;
          };
          const sR = mkBandSel(kState.rIdx);
          const sG = mkBandSel(kState.gIdx);
          const sB = mkBandSel(kState.bIdx);
          const sSt = document.createElement("select");
          for (const st of ["asinh", "log", "linear", "sqrt"]) {
            const o = document.createElement("option"); o.value = st; o.textContent = st;
            if (st === kState.stretch) o.selected = true;
            sSt.append(o);
          }
          const applyRgbBtn = el("button", "Aplicar RGB", "ghost-btn");
          applyRgbBtn.type = "button";
          rgbRow.append("R:", sR, "G:", sG, "B:", sB, "Escala:", sSt, applyRgbBtn);
          dataCard.append(rgbRow);

          const rgbAdvRow = el("div", undefined, "kronox-controls-row");
          const pLoIn = document.createElement("input");
          pLoIn.type = "number"; pLoIn.min = "0"; pLoIn.max = "45"; pLoIn.step = "0.5"; pLoIn.value = String(kState.pLow ?? 1.5); pLoIn.style.width = "54px";
          const pHiIn = document.createElement("input");
          pHiIn.type = "number"; pHiIn.min = "55"; pHiIn.max = "100"; pHiIn.step = "0.5"; pHiIn.value = String(kState.pHigh ?? 99.2); pHiIn.style.width = "58px";
          const brIn = document.createElement("input");
          brIn.type = "range"; brIn.min = "-0.4"; brIn.max = "0.4"; brIn.step = "0.05"; brIn.value = String(kState.brightness ?? 0); brIn.style.width = "70px";
          const ctIn = document.createElement("input");
          ctIn.type = "range"; ctIn.min = "0.5"; ctIn.max = "2.2"; ctIn.step = "0.05"; ctIn.value = String(kState.contrast ?? 1.0); ctIn.style.width = "70px";
          rgbAdvRow.append("P_low%:", pLoIn, "P_high%:", pHiIn, "Brillo:", brIn, "Contraste:", ctIn);
          dataCard.append(rgbAdvRow);

          // Selector de subespacios E1 (64D / 32D SED / 24D Morf / 8D Flujo) y modos latentes (Similitud / K-NN / Sorpresa / PCA RGB)
          const subModeRow = el("div", undefined, "kronox-controls-row");
          const subBtns = [];
          for (const [sk, sl] of [["all", "64D"], ["sed", "32D SED"], ["morf", "24D Morf"], ["flux", "8D Flujo"]]) {
            const b = el("button", sl, "ghost-btn astro-survey-btn" + ((kState.subspace || "all") === sk ? " active" : ""));
            b.type = "button";
            b.dataset.subspace = sk;
            b.onclick = () => {
              kState.subspace = sk;
              for (const x of subBtns) x.classList.toggle("active", x.dataset.subspace === sk);
              const sx = kState.e1?.seed?.x ?? kState.apA.x ?? 110;
              const sy = kState.e1?.seed?.y ?? kState.apA.y ?? 110;
              void runE1At(sx, sy, kState.threshold);
            };
            subBtns.push(b);
            subModeRow.append(b);
          }
          const modeBtns = [];
          for (const [mk, ml] of [["similarity", "Similitud"], ["knn", "K-NN (2–10)"], ["surprise", "⚡ Sorpresa"], ["pca_rgb", "PCA RGB"]]) {
            const b = el("button", ml, "ghost-btn astro-survey-btn" + ((kState.e1Mode || "similarity") === mk ? " active" : ""));
            b.type = "button";
            b.dataset.e1Mode = mk;
            b.onclick = () => {
              kState.e1Mode = mk;
              for (const x of modeBtns) x.classList.toggle("active", x.dataset.e1Mode === mk);
              const sx = kState.e1?.seed?.x ?? kState.apA.x ?? 110;
              const sy = kState.e1?.seed?.y ?? kState.apA.y ?? 110;
              void runE1At(sx, sy, kState.threshold);
            };
            modeBtns.push(b);
            subModeRow.append(b);
          }
          const kSel = document.createElement("select");
          kSel.title = "Número de clases K-NN";
          for (let kv = 2; kv <= 10; kv++) {
            const o = document.createElement("option"); o.value = String(kv); o.textContent = `K=${kv}`;
            if (kv === (kState.kClusters || 6)) o.selected = true;
            kSel.append(o);
          }
          kSel.onchange = () => {
            kState.kClusters = Number(kSel.value);
            if (kState.e1Mode === "knn") {
              void runE1At(kState.e1?.seed?.x ?? 110, kState.e1?.seed?.y ?? 110, kState.threshold);
            }
          };
          subModeRow.append(kSel);
          dataCard.append(subModeRow);

          // Lienzo interactivo WCS (clic para semilla E1 / Apertura A / Apertura B)
          const clickModeRow = el("div", undefined, "kronox-controls-row");
          const cmSel = document.createElement("select");
          for (const [mv, ml] of [["e1", "Clic = Semilla E1"], ["apA", "Clic = Apertura A"], ["apB", "Clic = Apertura B"]]) {
            const o = document.createElement("option"); o.value = mv; o.textContent = ml;
            if (mv === kState.clickMode) o.selected = true;
            cmSel.append(o);
          }
          cmSel.onchange = () => { kState.clickMode = cmSel.value; };
          const thrLbl = el("span", `Umbral E1: ${kState.threshold.toFixed(2)}`, "lab-pill");
          const thrRange = document.createElement("input");
          thrRange.type = "range"; thrRange.min = "-0.5"; thrRange.max = "0.99"; thrRange.step = "0.01";
          thrRange.value = String(kState.threshold);
          clickModeRow.append(cmSel, thrLbl, thrRange);
          dataCard.append(clickModeRow);

          const stageWrap = el("div", undefined, "kronox-stage-wrap");
          stageWrap.id = "seraph-kronox-stage";
          const baseImg = document.createElement("img");
          baseImg.src = cube.rgb_preview?.image_data_url || "";
          baseImg.alt = "Cubo SPHEREx RGB calibrado";
          const ovImg = document.createElement("img");
          ovImg.alt = "Máscara de similitud E1";
          if (kState.e1?.overlay_png_data_url) ovImg.src = kState.e1.overlay_png_data_url;
          else ovImg.hidden = true;
          const mkA = el("div", undefined, "kronox-marker ap-a");
          const mkB = el("div", undefined, "kronox-marker ap-b");
          const placeMarkers = () => {
            const w = cube.shape?.[1] || 220;
            const h = cube.shape?.[0] || 220;
            mkA.style.left = `${(kState.apA.x / w) * 100}%`;
            mkA.style.top = `${(kState.apA.y / h) * 100}%`;
            mkB.style.left = `${(kState.apB.x / w) * 100}%`;
            mkB.style.top = `${(kState.apB.y / h) * 100}%`;
          };
          placeMarkers();
          stageWrap.append(baseImg, ovImg, mkA, mkB);
          dataCard.append(stageWrap);

          const kOut = el("div", undefined, "kronox-output-box");
          dataCard.append(kOut);

          const renderKronoxOut = () => {
            kOut.replaceChildren();
            if (kState.e1?.ok) {
              const e1 = kState.e1;
              if (e1.mode === "knn") {
                kOut.append(el("p", `K-NN (${e1.k_clusters} clases · ${e1.subspace_label}) · Semilla clase #${e1.seed?.class_id} · ${e1.elapsed_ms} ms`, "lab-invariants-bar"));
              } else if (e1.mode === "surprise") {
                kOut.append(el("p", `Sorpresa (${e1.subspace_label}) · z_semilla=${e1.seed?.surprise_z} · ≥3σ: ${e1.anomalous_pixels_ge_3z} px · ${e1.method_note || ""}`, "lab-invariants-bar"));
              } else if (e1.mode === "pca_rgb") {
                const ev = Array.isArray(e1.explained_variance_ratio_top3) && e1.explained_variance_ratio_top3.length ? ` · Var. PC1–3: ${e1.explained_variance_ratio_top3.map((v) => `${(v * 100).toFixed(1)}%`).join("/")}` : "";
                kOut.append(el("p", `PCA RGB (${e1.subspace_label}${ev}) · ${e1.elapsed_ms} ms`, "lab-invariants-bar"));
              } else {
                kOut.append(el(
                  "p",
                  `E1 (${e1.model} · ${e1.subspace_label || "64D"}) · Semilla (${e1.seed?.x}, ${e1.seed?.y}) RA ${e1.seed?.ra_deg}° Dec ${e1.seed?.dec_deg}° · Umbral ${e1.threshold} · ` +
                  `${e1.matched_pixels} px en ${e1.connected_regions_count} regiones (${e1.matched_area_arcsec2} arcsec²) · ${e1.reused_cached_map ? "Caché mapa ✓" : "Inferencia nueva"} (${e1.elapsed_ms} ms)`,
                  "lab-invariants-bar"
                ));
              }
              const refs = e1.reference_positions || kState.spectrum?.reference_positions || [];
              if (refs.length) {
                const rWrap = el("div", undefined, "lab-caption");
                rWrap.textContent = "10 Posiciones λ de referencia (NO detección confirmada): " +
                  refs.map((r) => `${r.label} ${r.wave_um}µm [${r.status}]`).join(" · ");
                kOut.append(rWrap);
              }
            }
            if (kState.benchmark?.ok) {
              const bm = kState.benchmark;
              kOut.append(el("p", `Auditoría Autoencoder vs PCA (${bm.sample_pixels} px): ${bm.objective_verdict}`, "lab-caption"));
            }
            if (kState.photometry?.ok) {
              const p = kState.photometry;
              const m = p.measurements || {};
              kOut.append(
                el("p", `Fotometría WCS (${p.center_sky?.ra_deg}°, ${p.center_sky?.dec_deg}°) · Brillo sup.: ${m.surface_brightness_net_mjy_sr} MJy/sr · Flujo banda: ${m.band_flux_mjy} mJy (SNR ${m.snr}) · mag AB: ${m.ab_magnitude ?? "—"}`, "lab-invariants-bar"),
                el("p", m.luminosity_note || "", "lab-caption")
              );
            }
            if (kState.spectrum?.ok && !kState.compare?.ok) {
              const spPts = (kState.spectrum.spectrum || []).filter((pt) => pt.flux_mjy_sr != null);
              if (spPts.length >= 2) {
                const allF = spPts.map((pt) => pt.flux_mjy_sr);
                const minF = Math.min(...allF), maxF = Math.max(...allF) || 1;
                const minW = spPts[0].wave_um, maxW = spPts[spPts.length - 1].wave_um || 5;
                const ptsStr = spPts.map((pt) => {
                  const sx = 24 + ((pt.wave_um - minW) / Math.max(0.1, maxW - minW)) * 280;
                  const sy = 128 - ((pt.flux_mjy_sr - minF) / Math.max(1e-6, maxF - minF)) * 105;
                  return `${sx.toFixed(1)},${sy.toFixed(1)}`;
                }).join(" ");
                const svgNs = "http://www.w3.org/2000/svg";
                const svg = document.createElementNS(svgNs, "svg");
                svg.setAttribute("viewBox", "0 0 320 148");
                svg.setAttribute("class", "kronox-spectrum-svg");
                const pLine = document.createElementNS(svgNs, "polyline");
                pLine.setAttribute("fill", "none"); pLine.setAttribute("stroke", "#e7bf7c"); pLine.setAttribute("stroke-width", "2"); pLine.setAttribute("points", ptsStr);
                const lbl = document.createElementNS(svgNs, "text");
                lbl.setAttribute("x", "8"); lbl.setAttribute("y", "14"); lbl.setAttribute("fill", "#bfeae3"); lbl.setAttribute("font-size", "10");
                lbl.textContent = `Espectro SPHEREx (${kState.spectrum.pixel?.x}, ${kState.spectrum.pixel?.y}) · ${kState.spectrum.bunit}`;
                svg.append(pLine, lbl);
                kOut.append(svg);
              }
            }
            if (kState.compare?.ok) {
              const c = kState.compare.comparison || {};
              kOut.append(el("p", `Comparación A vs B · A/B = ${c.flux_ratio_a_over_b} · ΔF = ${(Number(c.delta_flux_jy || 0) * 1e3).toFixed(3)} mJy (${c.significance_sigma}σ) · Δmag AB = ${c.delta_ab_mag_a_minus_b ?? "—"}`, "lab-invariants-bar"));
              // Gráfica SVG inline de ambos espectros calibrados A y B
              const spA = (kState.compare.spectra?.aperture_a?.spectrum || []).filter((pt) => pt.flux_mjy_sr != null);
              const spB = (kState.compare.spectra?.aperture_b?.spectrum || []).filter((pt) => pt.flux_mjy_sr != null);
              if (spA.length >= 2) {
                const allF = [...spA, ...spB].map((pt) => pt.flux_mjy_sr);
                const minF = Math.min(...allF), maxF = Math.max(...allF) || 1;
                const minW = spA[0].wave_um, maxW = spA[spA.length - 1].wave_um || 5;
                const toPts = (arr) => arr.map((pt) => {
                  const sx = 24 + ((pt.wave_um - minW) / Math.max(0.1, maxW - minW)) * 280;
                  const sy = 128 - ((pt.flux_mjy_sr - minF) / Math.max(1e-6, maxF - minF)) * 105;
                  return `${sx.toFixed(1)},${sy.toFixed(1)}`;
                }).join(" ");
                const svgNs = "http://www.w3.org/2000/svg";
                const svg = document.createElementNS(svgNs, "svg");
                svg.setAttribute("viewBox", "0 0 320 148");
                svg.setAttribute("class", "kronox-spectrum-svg");
                const pA = document.createElementNS(svgNs, "polyline");
                pA.setAttribute("fill", "none"); pA.setAttribute("stroke", "#e7bf7c"); pA.setAttribute("stroke-width", "2"); pA.setAttribute("points", toPts(spA));
                const pB = document.createElementNS(svgNs, "polyline");
                pB.setAttribute("fill", "none"); pB.setAttribute("stroke", "#7dc5bd"); pB.setAttribute("stroke-width", "2"); pB.setAttribute("points", toPts(spB));
                const lbl = document.createElementNS(svgNs, "text");
                lbl.setAttribute("x", "8"); lbl.setAttribute("y", "14"); lbl.setAttribute("fill", "#bfeae3"); lbl.setAttribute("font-size", "10");
                lbl.textContent = `Espectros SPHEREx (0.78–4.95 µm) · Oro=A · Cian=B (MJy/sr)`;
                svg.append(pA, pB, lbl);
                kOut.append(svg);
              }
            }
            if (kState.sources?.ok) {
              kOut.append(el("p", `Fuentes detectadas (${kState.sources.band?.name}): ${kState.sources.count} (umbral ${kState.sources.sigma_threshold}σ)` + (kState.sources.ambiguous_selection ? ` · ${kState.sources.disambiguation_note}` : ""), "lab-caption"));
            }
            if (kState.e2?.ok) {
              const e2 = kState.e2;
              const st = e2.difference_stats || {};
              const tm = e2.temporal_v1_bundle?.temporal_meta || {};
              const gateTxt = tm.time_gate != null ? ` · temporal-v1 gate=${Number(tm.time_gate).toFixed(4)} (drift/d=${tm.mean_drift_per_day})` : "";
              kOut.append(
                el("p", `E2 Temporal Modo ${e2.temporal_mode || "B"} (${e2.detector}, ${e2.epochs?.length || 0} épocas, ΔMJD=${st.delta_mjd_days} d) · máx |S|=${st.max_abs_significance_sigma}σ · ≥3σ: ${st.pixels_ge_3sigma} px${gateTxt} · ${e2.periodicity?.note || ""}`, "lab-invariants-bar")
              );
              if (e2.diff_map_png && e2.significance_map_png) {
                const pair = el("div", undefined, "kronox-dual-imgs");
                const i1 = document.createElement("img"); i1.src = e2.diff_map_png; i1.alt = "Mapa diferencia ΔF";
                const i2 = document.createElement("img"); i2.src = e2.significance_map_png; i2.alt = "Mapa significancia S/N";
                pair.append(i1, i2);
                kOut.append(pair);
              }
            }
            if (kState.uploadedFits?.ok) {
              const uf = kState.uploadedFits;
              const sb = uf.science_branch_calibrated || {};
              kOut.append(el("p", `FITS Multi-HDU (${uf.filename}, ${Math.round((uf.bytes || 0) / 1024)} KB) · Mediana calibrada: ${sb.median} ${sb.bunit} · Máscara DQ: ${sb.masked_quality_pixels} px · WCS: ${uf.wcs?.has_wcs ? "Sí ✓" : "No"}`, "lab-invariants-bar"));
            }
          };

          applyRgbBtn.onclick = async () => {
            kState.rIdx = Number(sR.value); kState.gIdx = Number(sG.value); kState.bIdx = Number(sB.value); kState.stretch = sSt.value;
            kState.pLow = Number(pLoIn.value); kState.pHigh = Number(pHiIn.value);
            kState.brightness = Number(brIn.value); kState.contrast = Number(ctIn.value);
            const r = await api("/api/astro/kronox/rgb", "POST", {
              r_idx: kState.rIdx, g_idx: kState.gIdx, b_idx: kState.bIdx, stretch: kState.stretch,
              p_low: kState.pLow, p_high: kState.pHigh, brightness: kState.brightness, contrast: kState.contrast,
            });
            if (r?.image_data_url) { cube.rgb_preview = r; baseImg.src = r.image_data_url; }
          };

          const runE1At = async (sx, sy, thr) => {
            const res = await api("/api/astro/kronox/e1", "POST", {
              seed_x: sx, seed_y: sy, threshold: thr, opacity: kState.opacity,
              subspace: kState.subspace || "all",
              mode: kState.e1Mode || "similarity",
              k_clusters: kState.kClusters || 6,
            });
            if (res?.ok) {
              kState.e1 = res;
              ovImg.src = res.overlay_png_data_url;
              ovImg.hidden = false;
              renderKronoxOut();
            }
          };

          thrRange.oninput = () => {
            kState.threshold = Number(thrRange.value);
            thrLbl.textContent = `Umbral E1: ${kState.threshold.toFixed(2)}`;
          };
          thrRange.onchange = () => {
            const sx = kState.e1?.seed?.x ?? 110;
            const sy = kState.e1?.seed?.y ?? 110;
            void runE1At(sx, sy, kState.threshold);
          };

          stageWrap.onclick = async (ev) => {
            const rect = stageWrap.getBoundingClientRect();
            const px = Math.round(((ev.clientX - rect.left) / rect.width) * (cube.shape?.[1] || 220));
            const py = Math.round(((ev.clientY - rect.top) / rect.height) * (cube.shape?.[0] || 220));
            if (kState.clickMode === "e1") {
              kState.userSelectedSeed = [px, py];
              await runE1At(px, py, kState.threshold);
            } else if (kState.clickMode === "apA") {
              kState.apA = { x: px, y: py, r_ap_px: 3.5 };
              kState.userSelectedApA = true;
              kState.userSelectedSeed = [px, py];
              placeMarkers();
              kState.photometry = await api("/api/astro/kronox/photometry", "POST", { x: px, y: py, r_ap_px: 3.5, band_index: kState.gIdx });
              renderKronoxOut();
            } else {
              kState.apB = { x: px, y: py, r_ap_px: 3.5 };
              kState.userSelectedApB = true;
              placeMarkers();
              kState.photometry = await api("/api/astro/kronox/photometry", "POST", { x: px, y: py, r_ap_px: 3.5, band_index: kState.gIdx });
              renderKronoxOut();
            }
            captureLiveAladinSnapshot({ viewActive: true, flush: true });
          };

          // Barra de acciones científicas Kronox (E1, E2, Fuentes, Comparar A/B, Subir FITS, Exportar)
          const actRow = el("div", undefined, "actions");
          const bE1 = el("button", "Ejecutar E1", "ghost-btn");
          bE1.type = "button";
          bE1.onclick = () => void runE1At(kState.apA.x, kState.apA.y, kState.threshold);
          const bAuto = el("button", "Auto-analizar región", "secondary");
          bAuto.type = "button";
          bAuto.onclick = async () => {
            const ar = await api("/api/astro/kronox/analyze_region", "POST", {
              x: kState.e1?.seed?.x ?? kState.apA.x,
              y: kState.e1?.seed?.y ?? kState.apA.y,
              threshold: kState.threshold,
              subspace: kState.subspace || "all",
            });
            if (ar?.ok) {
              kState.e1 = ar.e1; kState.spectrum = ar.spectrum; kState.photometry = ar.photometry;
              if (ar.e1?.overlay_png_data_url) { ovImg.src = ar.e1.overlay_png_data_url; ovImg.hidden = false; }
              renderKronoxOut();
            }
          };
          const bBench = el("button", "Auditar Autoencoder vs PCA", "ghost-btn");
          bBench.type = "button";
          bBench.onclick = async () => {
            kState.benchmark = await api("/api/astro/kronox/benchmark?sample_size=500");
            renderKronoxOut();
          };
          const e2ModeSel = document.createElement("select");
          e2ModeSel.title = "Modo temporal E2 (A: todas, B: detector fijo, C: canal fijo)";
          for (const [mVal, mTxt] of [["A", "E2 Modo A (Todas)"], ["B", "E2 Modo B (Det. fijo)"], ["C", "E2 Modo C (Canal fijo)"]]) {
            const o = document.createElement("option");
            o.value = mVal; o.textContent = mTxt;
            if (mVal === (kState.e2Mode || "B")) o.selected = true;
            e2ModeSel.append(o);
          }
          e2ModeSel.onchange = () => { kState.e2Mode = e2ModeSel.value; };
          const bE2 = el("button", "Análisis Temporal E2", "ghost-btn");
          bE2.type = "button";
          bE2.onclick = async () => {
            const modeParam = e2ModeSel.value || "B";
            kState.e2 = await api(`/api/astro/kronox/e2?detector=det1&mode=${encodeURIComponent(modeParam)}`);
            renderKronoxOut();
          };
          const bSrc = el("button", "Detectar fuentes", "ghost-btn");
          bSrc.type = "button";
          bSrc.onclick = async () => { kState.sources = await api("/api/astro/kronox/sources", "POST", { band_index: kState.gIdx, sigma_threshold: 4.0 }); renderKronoxOut(); };
          const bCmp = el("button", "Comparar A y B + Espectros", "secondary");
          bCmp.type = "button";
          bCmp.onclick = async () => { kState.compare = await api("/api/astro/kronox/compare", "POST", { ap1: kState.apA, ap2: kState.apB, band_index: kState.gIdx }); renderKronoxOut(); };

          const fileIn = document.createElement("input");
          fileIn.type = "file"; fileIn.accept = ".fits,.fit,.fts"; fileIn.hidden = true;
          fileIn.onchange = async () => {
            const f = fileIn.files?.[0];
            if (!f) return;
            const fd = new FormData();
            fd.append("file", f); fd.append("stretch", kState.stretch);
            const resp = await fetch("/api/astro/kronox/fits/upload", { method: "POST", body: fd });
            kState.uploadedFits = await resp.json();
            renderKronoxOut();
          };
          const bUp = el("button", "Subir FITS local", "ghost-btn");
          bUp.type = "button";
          bUp.onclick = () => fileIn.click();

          const exportFmt = async (fmt) => {
            const payload = {
              target: cube.field?.name || "SPHEREx",
              mission: "SPHEREx / Kronox",
              obs_id: cube.field?.id || cube.dataset_id,
              apertures: { A: kState.apA, B: kState.apB },
              photometry: kState.photometry,
              e1: kState.e1 ? { seed: kState.e1.seed, threshold: kState.e1.threshold, connected_regions_count: kState.e1.connected_regions_count, matched_area_arcsec2: kState.e1.matched_area_arcsec2 } : null,
              e2: kState.e2 ? { detector: kState.e2.detector, difference_stats: kState.e2.difference_stats, periodicity: kState.e2.periodicity } : null,
            };
            const resp = await fetch("/api/astro/kronox/report", {
              method: "POST",
              headers: { "Content-Type": "application/json" },
              body: JSON.stringify({ format: fmt, payload }),
            });
            const blob = await resp.blob();
            const a = document.createElement("a");
            a.href = URL.createObjectURL(blob);
            a.download = `seraph_observatory_report.${fmt}`;
            a.click();
            setTimeout(() => URL.revokeObjectURL(a.href), 1500);
          };
          const bExpJson = el("button", "Exportar JSON", "ghost-btn"); bExpJson.type = "button"; bExpJson.onclick = () => void exportFmt("json");
          const bExpMd = el("button", "Exportar MD", "ghost-btn"); bExpMd.type = "button"; bExpMd.onclick = () => void exportFmt("md");
          const bExpCsv = el("button", "Exportar CSV", "ghost-btn"); bExpCsv.type = "button"; bExpCsv.onclick = () => void exportFmt("csv");

          actRow.append(bE1, bAuto, bBench, e2ModeSel, bE2, bSrc, bCmp, bUp, fileIn, bExpJson, bExpCsv, bExpMd);
          dataCard.append(actRow);
          renderKronoxOut();
        }
      } else if (view === "region_spectrum") {
        // Panel de espectro / SED real de región seleccionada con gráfica vectorial SVG (FASE 3/7 · Sec. 18 y 25)
        dataCard.append(el("h3", `Espectro / SED de la región seleccionada · ${d.object_name || d.sky?.hms_dms || ""}`));
        const hdrChips = el("div", undefined, "sipe-mag-grid");
        for (const [lbl, val] of [
          ["Canales nominales SPHEREx", "102"],
          ["Intervalo nominal SPHEREx", "0,75–5 µm"],
          ["Instrumento / Fuentes", d.mode === "multiband_photometric_sed" ? (d.surveys_matched || []).join(" + ") || "Gaia/2MASS/AllWISE" : "SPHEREx"],
          ["Bandas calibradas medidas", `${d.valid_channels ?? "—"} / ${d.total_channels ?? "—"} (${d.bunit || "mJy"})`],
          ["Obs. NASA/IPAC SPHEREx", String(d.spherex_irsa_count ?? "—")],
        ]) {
          const chip = el("div", undefined, "sipe-mag-chip");
          chip.append(el("span", lbl, "sipe-mag-label"), el("strong", val, "sipe-mag-val"));
          hdrChips.append(chip);
        }
        dataCard.append(hdrChips);

        if (d.chart?.ok && d.chart?.svg) {
          const fig = el("figure", undefined, "sipe-chart-card");
          fig.id = "seraph-region-spectrum-chart";
          const svgWrap = el("div", undefined, "sipe-chart-svg-wrap");
          appendSafeSvg(svgWrap, d.chart.svg);
          fig.append(svgWrap);
          fig.append(el("figcaption", `${d.spectrum_kind || "Espectro calibrado"} · Unidades: ${d.bunit || "mJy"} · ${d.provenance?.mission || ""}`));
          dataCard.append(fig);
        } else if (d.error) {
          dataCard.append(el("p", d.error, "lab-caption"));
        }

        if (Array.isArray(d.spectrum) && d.spectrum.length) {
          const tblWrap = el("div", undefined, "astro-table-wrap");
          const tbl = el("table", undefined, "astro-table");
          tbl.innerHTML = `<thead><tr><th>Banda</th><th>λ (µm)</th><th>Mag</th><th>Flujo (${d.bunit || "mJy"})</th><th>±1σ</th><th>Estado</th></tr></thead><tbody></tbody>`;
          const tb = tbl.querySelector("tbody");
          for (const pt of d.spectrum) {
            const tr = document.createElement("tr");
            const fv = pt.flux_mjy ?? pt.flux_mjy_sr ?? pt.flux;
            const sv = pt.sigma_mjy ?? pt.sigma_mjy_sr ?? pt.sigma;
            tr.append(
              el("td", pt.band || "—"),
              el("td", pt.wave_um != null ? Number(pt.wave_um).toFixed(3) : "—"),
              el("td", pt.mag != null ? Number(pt.mag).toFixed(2) : "—"),
              el("td", fv != null ? Number(fv).toFixed(4) : "—"),
              el("td", sv != null ? Number(sv).toFixed(4) : "—"),
              el("td", pt.masked || fv == null ? "Sin dato" : "Medido ✓", pt.masked || fv == null ? "astro-badge-warn" : "astro-badge-ok")
            );
            tb.append(tr);
          }
          tblWrap.append(tbl);
          dataCard.append(tblWrap);
        }
        if (d.sed_caveat) {
          dataCard.append(el("p", d.sed_caveat, "lab-caption"));
        }
      } else if (view === "resolve" && d.ok) {
        dataCard.append(el("h3", `${d.canonical_name} (${d.object_type || "Objeto celeste"})`));
        dataCard.append(el("p", `RA: ${Number(d.ra_deg).toFixed(6)}° · Dec: ${Number(d.dec_deg).toFixed(6)}° · Marco: ${d.reference_frame || "ICRS"}`, "lab-invariants-bar"));
        if (d.subregion_note) dataCard.append(el("p", d.subregion_note, "lab-caption"));
        if (d.aliases?.length) dataCard.append(el("p", "Designaciones: " + d.aliases.slice(0, 6).join(", "), "lab-caption"));
        const quickRow = el("div", undefined, "actions");
        const bMast = el("button", "Buscar James Webb (MAST)", "secondary");
        bMast.type = "button";
        bMast.onclick = () => void runManualQuery(d.canonical_name || objInput.value.trim(), "mast");
        const bIrsa = el("button", "Buscar SPHEREx / IRSA", "ghost-btn");
        bIrsa.type = "button";
        bIrsa.onclick = () => void runManualQuery(d.canonical_name || objInput.value.trim(), "irsa");
        const bGaia = el("button", "Consultar Gaia DR3", "ghost-btn");
        bGaia.type = "button";
        bGaia.onclick = () => void runManualQuery(d.canonical_name || objInput.value.trim(), "gaia");
        quickRow.append(bMast, bIrsa, bGaia);
        dataCard.append(quickRow);
      } else if (view === "irsa" && d.ok) {
        dataCard.append(el("h3", `NASA/IPAC IRSA · ${d.collection} (${d.count} observaciones)`));
        const tblWrap = el("div", undefined, "astro-table-wrap");
        const tbl = el("table", undefined, "astro-table");
        tbl.innerHTML = "<thead><tr><th>Producto</th><th>Banda / λ</th><th>Det.</th><th>Acción</th></tr></thead><tbody></tbody>";
        const tb = tbl.querySelector("tbody");
        for (const obs of (d.observations || []).slice(0, 12)) {
          const tr = document.createElement("tr");
          tr.append(
            el("td", (obs.obs_id || obs.collection || "").slice(0, 32)),
            el("td", obs.wavelength_um || obs.energy_band || "—"),
            el("td", obs.detector != null ? `D${obs.detector}` : "—")
          );
          const tdAct = document.createElement("td");
          const fitsTarget = obs.cutout_url || obs.access_url;
          if (fitsTarget) {
            const btn = el("button", "Analizar FITS", "ghost-btn");
            btn.type = "button";
            btn.onclick = async () => {
              btn.disabled = true; btn.textContent = "Astropy…";
              try {
                const f = await api("/api/astro/fits", "POST", { url: fitsTarget, stretch: "asinh" });
                activeAstroState.fits = f;
                render({ card: currentCard, focusedEquation: currentFocusedEq, simulation: activeSimulation });
              } catch (err) {
                if (onNotice) onNotice(err.message, "warn");
                btn.disabled = false; btn.textContent = "Analizar FITS";
              }
            };
            tdAct.append(btn);
          } else {
            tdAct.textContent = "—";
          }
          tr.append(tdAct);
          tb.append(tr);
        }
        tblWrap.append(tbl);
        dataCard.append(tblWrap);
      } else if (view === "gaia" && d.ok) {
        dataCard.append(el("h3", `ESA Gaia DR3 · ${d.count} fuentes (${d.reliable_3d_sources} con paralaje SNR ≥ 5)`));
        if (d.cmd_chart?.ok && d.cmd_chart?.svg) {
          const fig = el("figure", undefined, "sipe-chart-card");
          const sw = el("div", undefined, "sipe-chart-svg-wrap");
          appendSafeSvg(sw, d.cmd_chart.svg);
          fig.append(sw, el("figcaption", "Diagrama Color–Magnitud (BP − RP vs G) · ESA Gaia DR3"));
          dataCard.append(fig);
        }
        const tblWrap = el("div", undefined, "astro-table-wrap");
        const tbl = el("table", undefined, "astro-table");
        tbl.innerHTML = "<thead><tr><th>Source ID (exacto 64-bit)</th><th>G mag</th><th>BP−RP</th><th>ϖ (mas)</th><th>μ (mas/año)</th><th>Distancia</th></tr></thead><tbody></tbody>";
        const tb = tbl.querySelector("tbody");
        for (const s of (d.sources || []).slice(0, 14)) {
          const tr = document.createElement("tr");
          tr.append(
            el("td", String(s.source_id || "")),
            el("td", s.phot_g_mag != null ? Number(s.phot_g_mag).toFixed(2) : "—"),
            el("td", s.bp_rp != null ? Number(s.bp_rp).toFixed(2) : "—"),
            el("td", s.parallax_mas != null ? `${Number(s.parallax_mas).toFixed(2)} ± ${Number(s.parallax_error_mas || 0).toFixed(2)}` : "—"),
            el("td", s.pm_total_mas_yr != null ? Number(s.pm_total_mas_yr).toFixed(2) : "—"),
            el("td", s.distance_reliable ? `${s.distance_pc_est} pc ✓` : "No invertible (SNR<5)", s.distance_reliable ? "astro-badge-ok" : "astro-badge-warn")
          );
          tb.append(tr);
        }
        tblWrap.append(tbl);
        dataCard.append(tblWrap);
      } else if (view === "exoplanets" && d.ok) {
        dataCard.append(el("h3", `NASA Exoplanet Archive · ${d.query} (${d.count} planetas)`));
        if (d.scientific_note) dataCard.append(el("p", d.scientific_note, "lab-caption"));
        const tblWrap = el("div", undefined, "astro-table-wrap");
        const tbl = el("table", undefined, "astro-table");
        tbl.innerHTML = "<thead><tr><th>Planeta</th><th>Período (d)</th><th>Radio (R⊕)</th><th>Masa (M⊕)</th><th>T_eq (K)</th></tr></thead><tbody></tbody>";
        const tb = tbl.querySelector("tbody");
        for (const p of (d.planets || []).slice(0, 12)) {
          const tr = document.createElement("tr");
          tr.append(
            el("td", p.pl_name || "—"),
            el("td", p.orbital_period_days != null ? Number(p.orbital_period_days).toFixed(2) : "—"),
            el("td", p.radius_earth != null ? Number(p.radius_earth).toFixed(2) : "—"),
            el("td", p.mass_earth != null ? Number(p.mass_earth).toFixed(2) : "—"),
            el("td", p.eq_temp_k != null ? String(Math.round(Number(p.eq_temp_k))) : "—")
          );
          tb.append(tr);
        }
        tblWrap.append(tbl);
        dataCard.append(tblWrap);
      } else if (view === "horizons" && d.ok) {
        const sv = d.state_vector || {};
        dataCard.append(el("h3", `NASA/JPL Horizons · ${d.body}`));
        dataCard.append(el("p", `Época TDB: ${sv.epoch_tdb} · Marco: ${d.reference_frame}`, "lab-caption"));
        dataCard.append(el("p", `r = (${(sv.position_au || []).map((v) => Number(v).toFixed(5)).join(", ")}) AU · |r| = ${sv.r_au} AU`, "lab-invariants-bar"));
        dataCard.append(el("p", `v = (${(sv.velocity_au_per_day || []).map((v) => Number(v).toFixed(6)).join(", ")}) AU/d · |v| = ${sv.v_au_per_day} AU/d`, "lab-invariants-bar"));
        const simBtn = el("button", "Simular órbita 1PN en Laboratorio", "secondary");
        simBtn.type = "button";
        simBtn.onclick = () => {
          activeTab = "sim";
          void generateForTopic("nbody_gravity", { physics_model: "compare_newton_1pn", n_bodies: 2, preset: "two_body_kepler" });
        };
        dataCard.append(simBtn);
      } else if (d.error) {
        dataCard.append(el("p", d.error, "lab-caption"));
      }
    }

    // Panel FITS procesado con Astropy (si el usuario inspeccionó un recorte)
    if (activeAstroState.fits?.ok) {
      const f = activeAstroState.fits;
      const fBox = el("div", undefined, "fits-preview-box");
      fBox.append(el("h4", `FITS Astropy · ${f.header?.instrument || f.header?.telescope || "Producto científico"} (${Math.round((f.bytes || 0) / 1024)} KB)`));
      const fProv = renderProvenanceRibbon(f.provenance);
      if (fProv) fBox.append(fProv);
      if (f.preview_data_url) {
        const img = document.createElement("img");
        img.src = f.preview_data_url;
        img.alt = "Vista previa FITS procesada con Astropy";
        img.className = "fits-preview-img";
        fBox.append(img);
      }
      const st = f.science_stats || {};
      fBox.append(el("p", `Escala visual: ${f.display_stretch} (datos científicos sin alterar) · Mediana: ${st.median} · P99: ${st.p99} · Calidad/Incertidumbre: ${f.has_quality_mask ? "Máscara ✓" : "Sin máscara"} / ${f.has_uncertainty_hdu ? "Varianza ✓" : "Sin varianza"}`, "lab-caption"));
      dataCard.append(fBox);
    }
    } // fin renderDataCardContent

    renderDataCardContent();
    refreshAstroDataCard = () => {
      if (!document.body.contains(dataCard)) return;
      const curD = activeAstroState.data;
      if (objInput && curD) {
        const nm = curD.canonical_name || curD.object_name || curD.query || curD.body || "";
        if (nm) objInput.value = nm;
      }
      renderDataCardContent();
    };

    grid.append(dataCard);
    wb.append(grid);
    root.append(wb);
  }

  function renderWebTab(root) {
    const wb = el("div", undefined, "web-workbench");
    const wForm = el("form", undefined, "lab-gen-bar");
    const wInput = document.createElement("input");
    wInput.type = "text";
    wInput.placeholder = "Buscar en internet o pegar una URL pública https://…";
    wInput.value = activeWebState.data?.query || activeWebState.data?.url || "";
    const wBtn = el("button", "Buscar / Abrir", "secondary");
    wBtn.type = "submit";
    wForm.append(wInput, wBtn);

    wForm.onsubmit = async (e) => {
      e.preventDefault();
      const val = wInput.value.trim();
      if (!val) return;
      wBtn.disabled = true;
      wBtn.textContent = "Consultando…";
      try {
        if (/^https?:\/\//i.test(val)) {
          const data = await api("/api/web/inspect", "POST", { url: val });
          activeWebState = { view: "page", data };
        } else {
          const data = await api("/api/web/search", "POST", { query: val });
          activeWebState = { view: "search", data };
        }
        render({ card: currentCard, focusedEquation: currentFocusedEq, simulation: activeSimulation });
      } catch (err) {
        if (onNotice) onNotice(err.message, "warn");
      } finally {
        wBtn.disabled = false;
        wBtn.textContent = "Buscar / Abrir";
      }
    };
    wb.append(wForm);

    const card = el("section", undefined, "lab-card web-panel-card");
    const d = activeWebState.data;
    if (!d) {
      card.append(
        el("h3", "Búsqueda externa y navegación controlada"),
        el("p", "Usa Gemini Grounding (o respaldo DuckDuckGo) con fuentes verificables y protección SSRF. Si un sitio bloquea iframe (X-Frame-Options/CSP), SERAPH ofrece apertura externa segura.", "lab-caption")
      );
    } else if (activeWebState.view === "page") {
      card.append(el("h3", d.title || d.url || "Página inspeccionada"));
      card.append(el("p", `HTTP ${d.http_status || "?"} · ${d.iframe_reason || ""} · Contenido externo no confiable aislado`, "lab-caption"));
      if (d.iframe_allowed && d.url) {
        const frame = document.createElement("iframe");
        frame.src = d.url;
        frame.className = "web-iframe-box";
        frame.setAttribute("sandbox", "allow-scripts allow-forms allow-popups");
        frame.setAttribute("referrerpolicy", "no-referrer");
        card.append(frame);
      } else {
        const ext = el("div", undefined, "web-external-card");
        ext.append(el("p", `Este sitio restringe carga en visor embebido (${d.iframe_reason || "política de seguridad del sitio"}).`, "lab-caption"));
        if (d.excerpt) ext.append(el("p", d.excerpt.slice(0, 420), "lab-caption"));
        if (d.url) {
          const link = document.createElement("a");
          link.href = d.url;
          link.target = "_blank";
          link.rel = "noopener noreferrer";
          link.className = "secondary";
          link.textContent = "Abrir en navegador externo ↗";
          ext.append(link);
        }
        card.append(ext);
      }
    } else {
      card.append(el("h3", `Resultados verificables · ${d.query || ""}`));
      if (d.provider) card.append(el("span", `Fuente: ${d.provider} · ${String(d.queried_at || "").slice(0, 19).replace("T", " ")} UTC`, "lab-pill"));
      if (d.summary) card.append(el("p", d.summary, "lab-caption"));
      const list = el("div", undefined, "web-results-list");
      for (const src of (d.sources || []).slice(0, 8)) {
        const row = el("div", undefined, "web-result-row");
        const a = document.createElement("a");
        a.href = src.url;
        a.target = "_blank";
        a.rel = "noopener noreferrer";
        a.textContent = src.title || src.url;
        const inspectBtn = el("button", "Inspeccionar", "ghost-btn");
        inspectBtn.type = "button";
        inspectBtn.onclick = async () => {
          const p = await api("/api/web/inspect", "POST", { url: src.url });
          activeWebState = { view: "page", data: p };
          render({ card: currentCard, focusedEquation: currentFocusedEq, simulation: activeSimulation });
        };
        row.append(a, inspectBtn);
        list.append(row);
      }
      card.append(list);
    }
    wb.append(card);
    root.append(wb);
  }

  return {
    render,
    setSimulation(spec) {
      if (spec?.kind === "fluid_circuit_1d" && spec.fluid_1d) {
        activeTab = "fluids";
        fluidState.mode = "1d";
        fluidState.sim1d = spec;
        fluidState.fluid1d = spec.fluid_1d;
        activeSimulation = spec;
        persistAndSyncFluid({ sync: true });
        render({ card: currentCard, focusedEquation: currentFocusedEq, simulation: spec });
        return;
      }
      if (spec?.kind === "fluid_navier_stokes_2d" && spec.fluid_2d) {
        activeTab = "fluids";
        fluidState.mode = "2d";
        fluidState.fluid2d = spec.fluid_2d;
        activeSimulation = spec;
        persistAndSyncFluid({ sync: true });
        render({ card: currentCard, focusedEquation: currentFocusedEq, simulation: spec });
        return;
      }
      activeTab = "sim";
      simTabViewMode = "legacy";
      activeSimulation = spec;
      render({ card: currentCard, focusedEquation: currentFocusedEq, simulation: spec });
    },
    setFluidView(mode, payload = {}) {
      activeTab = "fluids";
      fluidState.mode = mode || "1d";
      if (payload.simulation) {
        activeSimulation = payload.simulation;
        if (fluidState.mode === "1d") fluidState.sim1d = payload.simulation;
      }
      if (payload.fluid_1d) {
        fluidState.fluid1d = payload.fluid_1d;
        if (payload.fluid_1d.selected_component) fluidState.selectedComponent = payload.fluid_1d.selected_component;
      }
      if (payload.previous_1d !== undefined) fluidState.previous1d = payload.previous_1d;
      if (payload.fluid_2d) fluidState.fluid2d = payload.fluid_2d;
      persistAndSyncFluid({ sync: true });
      render({ card: currentCard, focusedEquation: currentFocusedEq, simulation: activeSimulation });
    },
    highlightFluidComponents(components = []) {
      if (!fluidState.fluid1d) return;
      fluidState.fluid1d.highlighted_components = Array.isArray(components) ? components : [];
      if (components[0]) fluidState.selectedComponent = components[0];
      persistAndSyncFluid({ sync: false });
      if (activeTab === "fluids") render({ card: currentCard, focusedEquation: currentFocusedEq, simulation: activeSimulation });
    },
    getFluidStateSnapshot() {
      if (!fluidState.fluid1d && !fluidState.fluid2d) return null;
      return {
        tab_id: TAB_SESSION_ID,
        rev: fluidRev,
        mode: fluidState.mode,
        selected_component: fluidState.selectedComponent,
        fluid_1d: compactFluid1dForSync(fluidState.fluid1d),
      };
    },
    setCalculusView(payload) {
      if (!payload || typeof payload !== "object") return;
      calculusPayload = payload;
      if (activeTab === "calculus" && calculusCtrl && container.querySelector(".calc-workbench")) {
        calculusCtrl.updatePayload(payload);
        return;
      }
      activeTab = "calculus";
      render({ card: currentCard, focusedEquation: currentFocusedEq, simulation: activeSimulation });
    },
    openCalculus() {
      if (activeTab === "calculus" && calculusCtrl && container.querySelector(".calc-workbench")) {
        calculusCtrl.syncTeachingUi?.();
        return;
      }
      activeTab = "calculus";
      render({ card: currentCard, focusedEquation: currentFocusedEq, simulation: activeSimulation });
    },
    setTeachingModeState(enabled) {
      calculusCtrl?.syncTeachingUi?.(Boolean(enabled));
    },
    getCalculusCtrl() {
      return calculusCtrl;
    },
    openSim3D() {
      if (activeTab !== "calculus" || !calculusCtrl || !container.querySelector(".calc-workbench")) {
        activeTab = "calculus";
        studioStore.saveSceneState({ activeLabTab: "calculus", activeCalcDomain: "sim3d" });
        render({ card: currentCard, focusedEquation: currentFocusedEq, simulation: activeSimulation });
      }
      return calculusCtrl?.openSim3D?.() || null;
    },
    openUnified3D(targetView = "sim", scenePayload = null, opts = {}) {
      const normalizedView = targetView === "sim3d" ? "sim3d" : "sim";
      if (scenePayload) {
        studioStore.setSci3DScene(scenePayload, {
          source: "lab_open_unified",
          preferredView: normalizedView,
        });
      }
      const wantSim = normalizedView === "sim";
      if (wantSim) {
        simTabViewMode = "unified3d";
        const slot = container.querySelector("#sim-unified-3d-slot");
        // leaveLabView desmonta el visor, pero conserva su contenedor vacío.
        // Reusar solo si el canvas sigue montado en la vista de destino.
        if (activeTab === "sim" && slot && slot === lastSim3dSlot
            && unifiedSimStageCtrl?.getRootElement?.()?.parentElement === slot) {
          unifiedSimStageCtrl.setActive(true);
          if (scenePayload) {
            unifiedSimStageCtrl.loadDynamicScene?.(scenePayload, {
              preserveCamera: Boolean(opts.preserveCamera),
              allowRollback: Boolean(opts.allowRollback),
            });
          }
          const badge = container.querySelector("#sim-unified-sync-badge");
          const current = unifiedSimStageCtrl.getDynamicScene?.();
          const heading = container.querySelector(".lab-head h2");
          if (heading && current) heading.textContent = current.title || "Laboratorio científico 3D";
          if (badge && current) badge.textContent = `Sincronizada: ${current.title || current.scene_id} · rev.${current.revision || 1}`;
          return unifiedSimStageCtrl;
        }
        if (activeTab === "astro") releaseAladin();
        activeTab = "sim";
        studioStore.saveSceneState({ activeLabTab: "sim" });
        render({ card: currentCard, focusedEquation: currentFocusedEq, simulation: activeSimulation });
        if (scenePayload && unifiedSimStageCtrl?.loadDynamicScene) {
          const cur = unifiedSimStageCtrl.getDynamicScene?.();
          if (!cur || cur.scene_id !== scenePayload.scene_id || Number(cur.revision || 0) !== Number(scenePayload.revision || 0)) {
            unifiedSimStageCtrl.loadDynamicScene(scenePayload, {
              preserveCamera: Boolean(opts.preserveCamera),
              allowRollback: Boolean(opts.allowRollback),
            });
          }
        }
        return unifiedSimStageCtrl;
      }
      const ctrl = this.openSim3D();
      if (scenePayload && ctrl?.loadDynamicScene) {
        ctrl.loadDynamicScene(scenePayload, {
          preserveCamera: Boolean(opts.preserveCamera),
          allowRollback: Boolean(opts.allowRollback),
        });
      }
      return ctrl;
    },
    getActive3DStageCtrl() {
      if (activeTab === "sim" && unifiedSimStageCtrl) return unifiedSimStageCtrl;
      if (activeTab === "calculus" && calculusCtrl?.getActiveDomain?.() === "sim3d") {
        return calculusCtrl.getSim3DCtrl?.() || null;
      }
      return unifiedSimStageCtrl || calculusCtrl?.getSim3DCtrl?.() || null;
    },
    openModule(moduleName = "sim3d") {
      const m = String(moduleName || "sim3d").toLowerCase().trim();
      if (m === "sim3d" || m === "3d" || m === "simulacion_3d") {
        return this.openSim3D();
      }
      if (m === "sim" || m === "simulation" || m === "simulacion") {
        if (studioStore.activeSci3DScene) simTabViewMode = "unified3d";
        if (activeTab === "astro") releaseAladin();
        activeTab = "sim";
        studioStore.saveSceneState({ activeLabTab: "sim" });
        render({ card: currentCard, focusedEquation: currentFocusedEq, simulation: activeSimulation });
        return unifiedSimStageCtrl || true;
      }
      if (m === "math_studio" || m === "mathstudio") {
        return this.openMathStudio(null);
      }
      if (m === "cad" || m === "cad_studio") {
        return this.openCadStudio(null);
      }
      if (m === "diferencial" || m === "multivariable" || m === "integral" || m === "vectorial" || m === "tensorial") {
        if (activeTab !== "calculus" || !calculusCtrl || !container.querySelector(".calc-workbench")) {
          activeTab = "calculus";
          render({ card: currentCard, focusedEquation: currentFocusedEq, simulation: activeSimulation });
        }
        calculusCtrl?.selectDomain?.(m);
        return calculusCtrl;
      }
      const tabMap = { sim: "sim", simulation: "sim", simulacion: "sim", fluids: "fluids", fluidos: "fluids", astro: "astro", astronomia: "astro", hil: "hil", robotica: "hil", web: "web" };
      const targetTab = tabMap[m] || "calculus";
      if (activeTab === "astro" && targetTab !== "astro") releaseAladin();
      activeTab = targetTab;
      studioStore.saveSceneState({ activeLabTab: targetTab });
      render({ card: currentCard, focusedEquation: currentFocusedEq, simulation: activeSimulation });
      return true;
    },
    openCadStudio(model = null) {
      if (model) cadModelPayload = model;
      if (activeTab === "cad" && cadCtrl) {
        if (model) cadCtrl.loadModel(model, { preserveCamera: false });
        return cadCtrl;
      }
      if (activeTab === "astro") releaseAladin();
      activeTab = "cad";
      studioStore.saveSceneState({ activeLabTab: "cad" });
      render({ card: currentCard, focusedEquation: currentFocusedEq, simulation: activeSimulation });
      return cadCtrl;
    },
    getCadCtrl: () => cadCtrl,
    openMathStudio(scenePayload = null, opts = {}) {
      const reqId = String(opts.request_id || scenePayload?.request_id || "");
      studioStore.saveSceneState({ activeLabTab: "calculus", activeCalcDomain: "math_studio" });
      studioStore.emitLifecycle("LAB_OPENED", reqId, { tab: "calculus", domain: "math_studio" });
      if (activeTab !== "calculus" || !calculusCtrl || !container.querySelector(".calc-workbench")) {
        activeTab = "calculus";
        render({ card: currentCard, focusedEquation: currentFocusedEq, simulation: activeSimulation });
      }
      calculusCtrl?.selectDomain?.("math_studio");
      if (scenePayload) {
        studioStore.enqueueCommand({
          action: "open_scene",
          payload: scenePayload,
          request_id: reqId,
          preserve_time: Boolean(opts.preserve_time || opts.preserveTime),
          morph: Boolean(opts.morph),
          auto_play: opts.auto_play !== false && opts.autoPlay !== false,
          start_time: opts.start_time ?? opts.startTime ?? null,
          seek_to_new_action: Boolean(opts.seek_to_new_action || opts.seekToNewAction),
        });
      }
      return calculusCtrl?.getMathStudioCtrl?.() || null;
    },
    controlMathTimeline(cmd = {}) {
      return studioStore.enqueueCommand({ action: "timeline", ...cmd });
    },
    getMathStudioCtrl() {
      return calculusCtrl?.getMathStudioCtrl?.() || null;
    },
    attachGestureManager(mgr) {
      gestureMgr = mgr;
    },
    getActiveTab() {
      return activeTab;
    },
    getSimulationStatus() {
      const sim = activeSimulation;
      const svgEl = container.querySelector(".lab-svg-host svg, .lab-svg-host canvas");
      const pbState = typeof activePlayback?.getState === "function" ? activePlayback.getState() : null;
      const domParams = {};
      for (const inp of container.querySelectorAll("[data-param-key]")) {
        const k = inp.dataset.paramKey;
        if (!k) continue;
        domParams[k] = inp.type === "checkbox" ? Boolean(inp.checked) : (inp.type === "range" ? Number(inp.value) : inp.value);
      }
      return {
        id: sim?.id || null,
        kind: sim?.kind || null,
        version: Number(sim?.version || 0),
        activeTab,
        visible: Boolean(svgEl && container.offsetParent !== null),
        renderedVisual: Boolean(svgEl),
        framesCount: Array.isArray(sim?.frames) ? sim.frames.length : 0,
        playback: pbState,
        domParams,
      };
    },
    getAladinInstance() {
      return aladinInstance;
    },
    nudgeActiveSlider(deltaNorm = 0) {
      const slider = container.querySelector('input[type="range"]:not(:disabled)');
      if (!slider) return false;
      const min = Number(slider.min ?? 0);
      const max = Number(slider.max ?? 100);
      const cur = Number(slider.value ?? min);
      const step = Number(slider.step || ((max - min) / 100));
      const next = Math.max(min, Math.min(max, cur + Number(deltaNorm || 0) * (max - min) * 0.2));
      const snapped = step > 0 ? Math.round(next / step) * step : next;
      slider.value = String(Number(snapped.toFixed(4)));
      slider.dispatchEvent(new Event("input", { bubbles: true }));
      slider.dispatchEvent(new Event("change", { bubbles: true }));
      return true;
    },
    cycleFluidHighlight() {
      const stations = fluidState?.fluid1d?.stations;
      if (!Array.isArray(stations) || !stations.length) return false;
      const names = stations.map((s) => s.id || s.name).filter(Boolean);
      if (!names.length) return false;
      const idx = Math.max(0, names.indexOf(fluidState.selectedComponent));
      const nextName = names[(idx + 1) % names.length];
      fluidState.selectedComponent = nextName;
      fluidState.fluid1d.highlighted_components = [nextName];
      persistAndSyncFluid({ sync: false });
      return nextName;
    },
    pauseAllAnimations() {
      stopPlayback();
      calculusCtrl?.pauseAllAnimations?.();
    },
    getCalculusStateSnapshot() {
      return calculusPayload?.state || null;
    },
    clearSimulation() {
      stopPlayback();
      activeSimulation = null;
      render({ card: currentCard, focusedEquation: currentFocusedEq, simulation: null });
    },
    setRunning(flag) {
      if (activeSimulation) {
        activeSimulation.running = Boolean(flag);
        if (activePlayback) activePlayback.setRunning(Boolean(flag));
        else render({ card: currentCard, focusedEquation: currentFocusedEq, simulation: activeSimulation });
      }
    },
    setAstroView(view, data) {
      activeTab = "astro";
      const reqId = String(data?.request_id || "");
      if (reqId) activeAstroRequestId = reqId;
      if (view === "fits") {
        activeAstroState = { ...activeAstroState, fits: data };
      } else if (view && view.startsWith("kronox")) {
        activeAstroState = { ...activeAstroState, view, data, requestId: reqId };
      } else {
        // Limpiar FITS obsoleto de objetivos previos al recibir una nueva vista astronómica
        activeAstroState = { view: view || "resolve", data, fits: null, requestId: reqId, kronox: activeAstroState.kronox };
      }
      // Si Aladin Lite ya está montado y vivo en el DOM, actualizar SOLO el panel de datos sin destruir la instancia WebGL
      if (aladinInstance && aladinHostEl && document.body.contains(aladinHostEl) && typeof refreshAstroDataCard === "function") {
        refreshAstroDataCard();
        return;
      }
      render({ card: currentCard, focusedEquation: currentFocusedEq, simulation: activeSimulation });
    },
    runAladinCommand(cmd) {
      return applyAladinCommand(cmd);
    },
    captureObservatoryView,
    analyzeSelectedRegion,
    getLastNavState() {
      return lastNavResult;
    },
    leaveLabView() {
      if (aladinInstance) {
        captureLiveAladinSnapshot({ viewActive: false, flush: true });
      }
      releaseHeavyResources();
    },
    enterLabView({ card = currentCard, focusedEquation = currentFocusedEq } = {}) {
      currentCard = card;
      currentFocusedEq = focusedEquation;
      // Si ya estamos en Astronomía con Aladin vivo en el DOM, NO destruir la instancia; solo reactivar el estado
      if (activeTab === "astro" && aladinInstance && aladinHostEl && document.body.contains(aladinHostEl)) {
        captureLiveAladinSnapshot({ viewActive: true, flush: true });
        return;
      }
      // Si ya estamos en Cálculo / Math Studio con el workbench vivo, NO destruirlo ni reiniciar estado
      if (activeTab === "calculus" && calculusCtrl && container.querySelector(".calc-workbench")) {
        calculusCtrl.syncTeachingUi?.();
        return;
      }
      render({ card, focusedEquation, simulation: activeSimulation });
    },
    getAstroViewportSnapshot() {
      if (aladinInstance) {
        return captureLiveAladinSnapshot({ viewActive: activeTab === "astro", flush: false, incrementRev: false });
      }
      return savedAstroViewport ? { ...savedAstroViewport, kronox_state: buildKronoxSummary() } : (activeAstroState.kronox?.cube ? { tab_id: TAB_SESSION_ID, rev: astroViewportRev, view_active: false, kronox_state: buildKronoxSummary() } : null);
    },
    setWebView(view, data) {
      activeTab = "web";
      activeWebState = { view: view || "search", data };
      render({ card: currentCard, focusedEquation: currentFocusedEq, simulation: activeSimulation });
    },
    releaseHeavyResources,
    getStored3DScene: () => studioStore.activeSci3DScene,
    getLesson: () => motionCtrl,
    getActiveSimulation: () => activeSimulation,
    isActiveSimulation3D: () => isSim3D(activeSimulation),
    getSimScene3DCtrl: () => unifiedSimStageCtrl || activeSimScene3DCtrl,
  };
}
