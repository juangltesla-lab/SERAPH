/**
 * SERAPH Differential Calculus Board — Pizarra didáctica interactiva minimalista (FASE 4 · Sec. 6 y 8).
 *
 * - Lienzo central amplio de alta precisión (curvas separadas en discontinuidades, recta tangente,
 *   recta secante animable h -> 0, puntos críticos/inflexión, asíntotas, Taylor, TVM y regiones).
 * - Superficie 3D interactiva automática para funciones multivariables f(x, y).
 * - Panel secundario limpio con ecuaciones renderizadas en KaTeX/MathML y pasos progresivos.
 * - Controles contextuales (parámetros libres, x0, h, animación, pantalla completa, restablecer).
 * - Sincronización bidireccional en vivo con el motor cognitivo y la voz de SERAPH.
 */
import { appendSafeMathML } from "./markdown_math.js";

function el(tag, text, cls) {
  const n = document.createElement(tag);
  if (text !== undefined) n.textContent = text;
  if (cls) n.className = cls;
  return n;
}

async function renderLatexInto(container, latex, block = false) {
  container.replaceChildren();
  if (!latex) return;
  try {
    const r = await fetch("/api/math/render", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ formulas: [{ latex, block }] }),
    });
    if (r.ok) {
      const d = await r.json();
      const mml = d?.results?.[0]?.mathml;
      if (mml) {
        appendSafeMathML(container, mml);
        return;
      }
    }
  } catch {}
  container.textContent = latex;
}

function drawPlot2D(canvas, payload, onPickX0) {
  const ctx = canvas.getContext("2d");
  const dpr = Math.min(window.devicePixelRatio || 1, 2);
  const cssW = Math.max(320, canvas.clientWidth || 720);
  const cssH = Math.max(260, canvas.clientHeight || 420);
  if (canvas.width !== Math.round(cssW * dpr) || canvas.height !== Math.round(cssH * dpr)) {
    canvas.width = Math.round(cssW * dpr);
    canvas.height = Math.round(cssH * dpr);
  }
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0);

  const pd = payload.plot_data || {};
  const num = payload.numeric || {};
  const st = payload.state || {};
  const xmin = Number(pd.xmin ?? -5);
  const xmax = Number(pd.xmax ?? 5);
  const ymin = Number(pd.ymin ?? -5);
  const ymax = Number(pd.ymax ?? 5);

  const padL = 48, padR = 18, padT = 18, padB = 34;
  const W = cssW - padL - padR;
  const H = cssH - padT - padB;

  const toX = (x) => padL + ((x - xmin) / Math.max(1e-9, xmax - xmin)) * W;
  const toY = (y) => padT + (1 - (y - ymin) / Math.max(1e-9, ymax - ymin)) * H;
  const fromX = (px) => xmin + ((px - padL) / Math.max(1, W)) * (xmax - xmin);

  // Fondo sobrio SERAPH
  ctx.fillStyle = "#061016";
  ctx.fillRect(0, 0, cssW, cssH);

  // Regiones resaltadas (crecimiento / decrecimiento / concavidad / intervalo)
  const hlInts = pd.highlighted_intervals || [];
  if (hlInts.length) {
    const kind = pd.highlight_kind || "";
    ctx.fillStyle = kind === "decreasing" || kind === "concave_down"
      ? "rgba(255, 138, 101, 0.12)"
      : "rgba(92, 224, 210, 0.13)";
    for (const [a, b] of hlInts) {
      const xa = Math.max(padL, toX(a));
      const xb = Math.min(padL + W, toX(b));
      if (xb > xa) ctx.fillRect(xa, padT, xb - xa, H);
    }
  }

  // Cuadrícula sutil y ejes coordenados
  ctx.strokeStyle = "rgba(125, 197, 189, 0.11)";
  ctx.lineWidth = 1;
  const xStep = Math.pow(10, Math.floor(Math.log10((xmax - xmin) / 6 || 1)));
  const niceX = ((xmax - xmin) / xStep > 10) ? xStep * 2 : xStep;
  const yStep = Math.pow(10, Math.floor(Math.log10((ymax - ymin) / 5 || 1)));
  const niceY = ((ymax - ymin) / yStep > 10) ? yStep * 2 : yStep;

  ctx.font = "11px ui-monospace, Consolas, monospace";
  ctx.fillStyle = "rgba(182, 214, 218, 0.62)";
  for (let gx = Math.ceil(xmin / niceX) * niceX; gx <= xmax + 1e-9; gx += niceX) {
    const px = toX(gx);
    ctx.beginPath(); ctx.moveTo(px, padT); ctx.lineTo(px, padT + H); ctx.stroke();
    ctx.fillText(Number(gx.toFixed(2)).toString(), px - 8, padT + H + 15);
  }
  for (let gy = Math.ceil(ymin / niceY) * niceY; gy <= ymax + 1e-9; gy += niceY) {
    const py = toY(gy);
    ctx.beginPath(); ctx.moveTo(padL, py); ctx.lineTo(padL + W, py); ctx.stroke();
    ctx.fillText(Number(gy.toFixed(2)).toString(), 6, py + 4);
  }

  // Ejes x=0, y=0
  ctx.strokeStyle = "rgba(182, 214, 218, 0.42)";
  ctx.lineWidth = 1.3;
  if (xmin <= 0 && xmax >= 0) {
    const px0 = toX(0);
    ctx.beginPath(); ctx.moveTo(px0, padT); ctx.lineTo(px0, padT + H); ctx.stroke();
  }
  if (ymin <= 0 && ymax >= 0) {
    const py0 = toY(0);
    ctx.beginPath(); ctx.moveTo(padL, py0); ctx.lineTo(padL + W, py0); ctx.stroke();
  }

  // Recorte al área del plano
  ctx.save();
  ctx.beginPath();
  ctx.rect(padL, padT, W, H);
  ctx.clip();

  // Asíntotas verticales y horizontales
  if (st.show_asymptotes !== false) {
    ctx.setLineDash([6, 5]);
    ctx.strokeStyle = "rgba(255, 118, 118, 0.55)";
    ctx.lineWidth = 1.25;
    for (const va of num.vertical_asymptotes || []) {
      const px = toX(va.x);
      ctx.beginPath(); ctx.moveTo(px, padT); ctx.lineTo(px, padT + H); ctx.stroke();
    }
    ctx.strokeStyle = "rgba(231, 191, 124, 0.45)";
    for (const ha of num.horizontal_asymptotes || []) {
      const py = toY(ha.y);
      ctx.beginPath(); ctx.moveTo(padL, py); ctx.lineTo(padL + W, py); ctx.stroke();
    }
    ctx.setLineDash([]);
  }

  const strokeSegments = (segments, color, width = 2.2, dash = []) => {
    if (!segments || !segments.length) return;
    ctx.strokeStyle = color;
    ctx.lineWidth = width;
    ctx.setLineDash(dash);
    for (const seg of segments) {
      if (seg.length < 2) continue;
      ctx.beginPath();
      ctx.moveTo(toX(seg[0][0]), toY(seg[0][1]));
      for (let i = 1; i < seg.length; i++) {
        ctx.lineTo(toX(seg[i][0]), toY(seg[i][1]));
      }
      ctx.stroke();
    }
    ctx.setLineDash([]);
  };

  // Curvas de comparación
  const cmpColors = ["#a78bfa", "#38bdf8", "#f472b6"];
  (pd.comparisons || []).forEach((c, idx) => strokeSegments(c.segments, cmpColors[idx % cmpColors.length], 1.8, [5, 3]));

  // Polinomio de Taylor
  if (num.taylor?.segments) {
    strokeSegments(num.taylor.segments, "#f59e0b", 1.9, [6, 4]);
  }

  // f''(x) y f'(x)
  if (st.show_second_derivative && pd.f2_segments?.length) {
    strokeSegments(pd.f2_segments, "#c084fc", 1.6, [3, 3]);
  }
  if (st.show_derivative && pd.f1_segments?.length) {
    strokeSegments(pd.f1_segments, "#e7bf7c", 2.0, [5, 3]);
  }

  // Función principal f(x) (sin puentes falsos ante discontinuidades)
  strokeSegments(pd.f_segments, "#67e8f9", 2.6, []);

  // Recta secante (cuando show_secant está activo)
  if (st.show_secant && num.secant?.line) {
    const sc = num.secant;
    strokeSegments([sc.line], "#fb923c", 2.0, [6, 3]);
    // Segundo punto (x0 + h, f(x0 + h))
    ctx.fillStyle = "#fb923c";
    ctx.beginPath();
    ctx.arc(toX(sc.x1), toY(sc.y1), 5.5, 0, Math.PI * 2);
    ctx.fill();
  }

  // Recta tangente (aproximación lineal)
  if (st.show_tangent && num.tangent?.line) {
    strokeSegments([num.tangent.line], "#34d399", 2.2, []);
  }

  // Teorema del Valor Medio / Rolle
  if (num.mvt?.hypotheses_met) {
    const mv = num.mvt;
    ctx.strokeStyle = "#f472b6";
    ctx.lineWidth = 1.8;
    ctx.beginPath();
    ctx.moveTo(toX(mv.a), toY(mv.fa));
    ctx.lineTo(toX(mv.b), toY(mv.fb));
    ctx.stroke();
    for (const cp of mv.c_points || []) {
      if (cp.fc == null) continue;
      ctx.fillStyle = "#f472b6";
      ctx.beginPath();
      ctx.arc(toX(cp.c), toY(cp.fc), 5.5, 0, Math.PI * 2);
      ctx.fill();
    }
  }

  // Puntos críticos e inflexión
  if (st.show_critical !== false) {
    for (const cp of num.critical_points || []) {
      ctx.fillStyle = cp.type === "maximo_local" ? "#fb7185" : (cp.type === "minimo_local" ? "#38bdf8" : "#facc15");
      ctx.beginPath();
      ctx.arc(toX(cp.x), toY(cp.y), 5.5, 0, Math.PI * 2);
      ctx.fill();
      ctx.strokeStyle = "#061016";
      ctx.lineWidth = 1.5;
      ctx.stroke();
    }
  }
  if (st.show_inflection) {
    for (const ip of num.inflection_points || []) {
      ctx.fillStyle = "#c084fc";
      ctx.beginPath();
      ctx.rect(toX(ip.x) - 4.5, toY(ip.y) - 4.5, 9, 9);
      ctx.fill();
    }
  }

  // Punto activo arrastrable (x0, f(x0))
  if (num.f_x0 != null) {
    const px = toX(num.x0);
    const py = toY(num.f_x0);
    ctx.fillStyle = "#34d399";
    ctx.beginPath();
    ctx.arc(px, py, 6.5, 0, Math.PI * 2);
    ctx.fill();
    ctx.strokeStyle = "#ffffff";
    ctx.lineWidth = 2;
    ctx.stroke();
  }
  ctx.restore();

  // Interacción directa con puntero: arrastrar x0 sobre la curva
  canvas.onpointerdown = (ev) => {
    canvas.setPointerCapture?.(ev.pointerId);
    const rect = canvas.getBoundingClientRect();
    const xv = Math.max(xmin, Math.min(xmax, fromX(ev.clientX - rect.left)));
    onPickX0(Number(xv.toFixed(3)));
  };
  canvas.onpointermove = (ev) => {
    if (ev.buttons !== 1) return;
    const rect = canvas.getBoundingClientRect();
    const xv = Math.max(xmin, Math.min(xmax, fromX(ev.clientX - rect.left)));
    onPickX0(Number(xv.toFixed(3)));
  };
}

function drawSurface3D(canvas, payload) {
  const ctx = canvas.getContext("2d");
  const dpr = Math.min(window.devicePixelRatio || 1, 2);
  const cssW = Math.max(320, canvas.clientWidth || 720);
  const cssH = Math.max(260, canvas.clientHeight || 420);
  canvas.width = Math.round(cssW * dpr);
  canvas.height = Math.round(cssH * dpr);
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  ctx.fillStyle = "#061016";
  ctx.fillRect(0, 0, cssW, cssH);

  const surf = payload.surface_3d || {};
  const xs = surf.x || [];
  const ys = surf.y || [];
  const zs = surf.z || [];
  if (!xs.length || !ys.length) return;

  const spanX = Math.max(1e-5, xs[xs.length - 1] - xs[0]);
  const spanY = Math.max(1e-5, ys[ys.length - 1] - ys[0]);
  let zMin = Infinity, zMax = -Infinity;
  for (const row of zs) for (const v of row) if (v != null && Number.isFinite(v)) { zMin = Math.min(zMin, v); zMax = Math.max(zMax, v); }
  const spanZ = Math.max(1e-5, zMax - zMin);

  const proj = (x, y, z) => {
    const nx = ((x - xs[0]) / spanX - 0.5) * 2;
    const ny = ((y - ys[0]) / spanY - 0.5) * 2;
    const nz = ((z - zMin) / spanZ - 0.5) * 1.4;
    const yaw = 0.68, pitch = 0.52;
    const rx = nx * Math.cos(yaw) - ny * Math.sin(yaw);
    const ry = (nx * Math.sin(yaw) + ny * Math.cos(yaw)) * Math.cos(pitch) - nz * Math.sin(pitch);
    const rz = (nx * Math.sin(yaw) + ny * Math.cos(yaw)) * Math.sin(pitch) + nz * Math.cos(pitch);
    const sc = Math.min(cssW, cssH) * 0.34;
    return [cssW * 0.5 + rx * sc, cssH * 0.54 - rz * sc, ry];
  };

  ctx.strokeStyle = "rgba(103, 232, 249, 0.58)";
  ctx.lineWidth = 1.1;
  for (let i = 0; i < ys.length; i++) {
    ctx.beginPath();
    let started = false;
    for (let j = 0; j < xs.length; j++) {
      const zv = zs[i]?.[j];
      if (zv == null) { started = false; continue; }
      const [px, py] = proj(xs[j], ys[i], zv);
      if (!started) { ctx.moveTo(px, py); started = true; } else ctx.lineTo(px, py);
    }
    ctx.stroke();
  }
  ctx.strokeStyle = "rgba(231, 191, 124, 0.36)";
  for (let j = 0; j < xs.length; j++) {
    ctx.beginPath();
    let started = false;
    for (let i = 0; i < ys.length; i++) {
      const zv = zs[i]?.[j];
      if (zv == null) { started = false; continue; }
      const [px, py] = proj(xs[j], ys[i], zv);
      if (!started) { ctx.moveTo(px, py); started = true; } else ctx.lineTo(px, py);
    }
    ctx.stroke();
  }
}

export function renderCalculusWorkbench(root, { api, initialPayload, onStateSync, onNotice }) {
  const wb = el("div", undefined, "calc-workbench");
  let payload = initialPayload || null;
  let animTimer = null;
  let debounceTimer = null;

  const stopAnim = () => {
    if (animTimer) { clearInterval(animTimer); animTimer = null; }
  };

  async function syncCompute(patch = {}, { syncWs = true } = {}) {
    const baseState = payload?.state || { expr: "x**2", x0: 1.0, h: 1.0, xmin: -5, xmax: 5 };
    const nextReq = { ...baseState, ...patch };
    try {
      const data = await api("/api/calculus/analyze", "POST", nextReq);
      payload = data;
      if (syncWs && onStateSync) onStateSync(data);
      paint();
    } catch (err) {
      if (onNotice) onNotice(err.message || "Expresión matemática no válida.", "warn");
    }
  }

  function startSecantAnim() {
    stopAnim();
    if (!payload?.state) return;
    let curH = Math.max(0.04, Math.abs(Number(payload.state.h ?? 1.5)));
    if (curH <= 0.08) curH = 2.0;
    animTimer = setInterval(() => {
      curH = Number((curH * 0.82).toFixed(4));
      if (curH <= 0.015) {
        curH = 0.015;
        stopAnim();
      }
      void syncCompute({ show_secant: true, show_tangent: true, h: curH, animation: { active: Boolean(animTimer), param: "h", from: 2.0, to: 0.015 } });
    }, 340);
  }

  function paint() {
    wb.replaceChildren();
    const st = payload?.state || { expr: "x**2", var: "x", x0: 1.0, h: 1.0, xmin: -5, xmax: 5, params: {}, show_derivative: true, show_tangent: true, show_secant: false, show_critical: true };
    const sym = payload?.symbolic || {};
    const num = payload?.numeric || {};

    // Barra superior minimalista: función arbitraria + pantalla completa + restablecer
    const bar = el("form", undefined, "calc-topbar");
    const exprInput = document.createElement("input");
    exprInput.type = "text";
    exprInput.className = "calc-expr-input";
    exprInput.placeholder = "Escribe cualquier función: x**3 - 3*x, sin(w*x)*exp(-0.2*x), 1/(x-1), x**2 - y**2…";
    exprInput.value = st.expr || "x**2";
    const goBtn = el("button", "Graficar", "primary");
    goBtn.type = "submit";
    const fsBtn = el("button", "Pantalla completa", "secondary");
    fsBtn.type = "button";
    fsBtn.onclick = () => {
      if (document.fullscreenElement) document.exitFullscreen?.();
      else wb.requestFullscreen?.().catch(() => wb.classList.toggle("calc-expanded"));
    };
    const resetBtn = el("button", "Restablecer", "ghost-btn");
    resetBtn.type = "button";
    resetBtn.onclick = () => {
      stopAnim();
      void syncCompute({ expr: "x**2", x0: 1.0, h: 1.0, xmin: -5, xmax: 5, ymin: null, ymax: null, show_derivative: true, show_second_derivative: false, show_tangent: true, show_secant: false, show_critical: true, show_inflection: false, taylor_order: 0, highlight_region: "none", compare_exprs: [], mvt_interval: null, params: {} });
    };
    bar.append(exprInput, goBtn, fsBtn, resetBtn);
    bar.onsubmit = (e) => {
      e.preventDefault();
      stopAnim();
      void syncCompute({ expr: exprInput.value.trim(), ymin: null, ymax: null });
    };
    wb.append(bar);

    // Distribución didáctica limpia: Lienzo amplio (izquierda) + Ecuaciones y pasos (derecha)
    const grid = el("div", undefined, "calc-grid");

    // 1. Lienzo central amplio
    const stageCard = el("div", undefined, "calc-stage-card");
    const canvas = document.createElement("canvas");
    canvas.className = "calc-canvas";
    canvas.setAttribute("aria-label", "Gráfica interactiva del motor de cálculo diferencial");
    stageCard.append(canvas);

    // Leyenda compacta y lectura instantánea en x0
    const legend = el("div", undefined, "calc-legend");
    const items = [["#67e8f9", "f(x)"]];
    if (st.show_derivative) items.push(["#e7bf7c", "f'(x)"]);
    if (st.show_second_derivative) items.push(["#c084fc", "f''(x)"]);
    if (st.show_tangent) items.push(["#34d399", "Tangente"]);
    if (st.show_secant) items.push(["#fb923c", "Secante"]);
    if (st.taylor_order > 0) items.push(["#f59e0b", `Taylor n=${st.taylor_order}`]);
    for (const [col, lbl] of items) {
      const chip = el("span", undefined, "calc-chip");
      const dot = el("i");
      dot.style.background = col;
      chip.append(dot, el("span", lbl));
      legend.append(chip);
    }
    if (num.f_x0 != null) {
      legend.append(el("span", `x₀=${num.x0} · f(x₀)=${num.f_x0} · f'(x₀)=${num.f1_x0 ?? "n/d"}`, "calc-readout"));
    }
    stageCard.append(legend);

    // Controles contextuales sobrios (x0, h cuando secante activa, parámetros libres si existen)
    const controls = el("div", undefined, "calc-controls");
    const toggles = el("div", undefined, "calc-toggles");
    const mkToggle = (label, active, onClick) => {
      const b = el("button", label, active ? "calc-pill active" : "calc-pill");
      b.type = "button";
      b.onclick = onClick;
      return b;
    };
    toggles.append(
      mkToggle("f'(x)", Boolean(st.show_derivative), () => void syncCompute({ show_derivative: !st.show_derivative })),
      mkToggle("f''(x)", Boolean(st.show_second_derivative), () => void syncCompute({ show_second_derivative: !st.show_second_derivative })),
      mkToggle("Tangente", Boolean(st.show_tangent), () => void syncCompute({ show_tangent: !st.show_tangent })),
      mkToggle("Secante", Boolean(st.show_secant), () => void syncCompute({ show_secant: !st.show_secant })),
      mkToggle("Críticos", st.show_critical !== false, () => void syncCompute({ show_critical: st.show_critical === false })),
      mkToggle("Inflexión", Boolean(st.show_inflection), () => void syncCompute({ show_inflection: !st.show_inflection })),
      mkToggle(animTimer ? "Pausar h→0" : "Animar h→0", Boolean(animTimer), () => {
        if (animTimer) { stopAnim(); paint(); } else startSecantAnim();
      }),
      mkToggle("Creciente", st.highlight_region === "increasing", () => void syncCompute({ highlight_region: st.highlight_region === "increasing" ? "none" : "increasing" })),
    );
    controls.append(toggles);

    const sliders = el("div", undefined, "calc-sliders");
    const addSlider = (label, min, max, step, val, onVal) => {
      const wrap = el("label", undefined, "calc-slider");
      const out = el("strong", String(val));
      const head = el("span", undefined, "calc-slider-head");
      head.append(el("span", label), out);
      const inp = document.createElement("input");
      inp.type = "range";
      inp.min = String(min); inp.max = String(max); inp.step = String(step); inp.value = String(val);
      inp.oninput = () => {
        out.textContent = inp.value;
        clearTimeout(debounceTimer);
        debounceTimer = setTimeout(() => onVal(Number(inp.value)), 60);
      };
      wrap.append(head, inp);
      sliders.append(wrap);
    };

    if (payload?.mode !== "multivariable_3d") {
      addSlider("Punto x₀ (o arrastra en la gráfica)", st.xmin ?? -5, st.xmax ?? 5, 0.05, st.x0 ?? 1, (v) => void syncCompute({ x0: v }));
      if (st.show_secant) {
        addSlider("Incremento h (secante → tangente)", 0.01, 2.5, 0.02, Math.abs(st.h ?? 1.0), (v) => void syncCompute({ h: v }));
      }
    }
    // Controles dinámicos SOLO para los parámetros libres realmente presentes en la expresión
    for (const [pk, pv] of Object.entries(st.params || {})) {
      addSlider(`Parámetro ${pk}`, -5, 5, 0.1, pv, (v) => void syncCompute({ params: { ...st.params, [pk]: v } }));
    }
    controls.append(sliders);
    stageCard.append(controls);

    // 2. Panel secundario: Ecuaciones KaTeX y desarrollo progresivo
    const sideCard = el("aside", undefined, "calc-side-card");
    sideCard.append(el("h4", "Desarrollo simbólico exacto", "calc-side-title"));
    if (payload?.verification_method) {
      sideCard.append(el("small", `${payload.verification_method} · ${payload.compute_ms ?? 0} ms`, "calc-meta"));
    }
    const stepsWrap = el("div", undefined, "calc-steps");
    for (const step of payload?.steps || []) {
      const box = el("div", undefined, "calc-step-box");
      box.append(el("div", step.title, "calc-step-title"));
      const mathEl = el("div", undefined, "calc-step-math");
      void renderLatexInto(mathEl, step.latex, true);
      box.append(mathEl);
      if (step.explanation) box.append(el("p", step.explanation, "calc-step-exp"));
      stepsWrap.append(box);
    }
    if (num.secant && st.show_secant) {
      const scBox = el("div", undefined, "calc-step-box");
      scBox.append(
        el("div", "Convergencia secante → tangente", "calc-step-title"),
        el("p", `h = ${num.secant.h} · m_sec = ${num.secant.slope} · m_tan = ${num.secant.tangent_slope} · |Δm| = ${num.secant.slope_error}`, "calc-step-exp")
      );
      stepsWrap.append(scBox);
    }
    if (num.taylor?.latex) {
      const tBox = el("div", undefined, "calc-step-box");
      tBox.append(el("div", `Aproximación de Taylor (orden ${num.taylor.order})`, "calc-step-title"));
      const tm = el("div", undefined, "calc-step-math");
      void renderLatexInto(tm, num.taylor.latex, true);
      tBox.append(tm);
      stepsWrap.append(tBox);
    }
    sideCard.append(stepsWrap);

    grid.append(stageCard, sideCard);
    wb.append(grid);

    // Dibujar en el siguiente frame para medir dimensiones reales del lienzo
    requestAnimationFrame(() => {
      if (!payload) return;
      if (payload.mode === "multivariable_3d") {
        drawSurface3D(canvas, payload);
      } else {
        drawPlot2D(canvas, payload, (newX0) => {
          clearTimeout(debounceTimer);
          debounceTimer = setTimeout(() => void syncCompute({ x0: newX0 }), 45);
        });
      }
    });
  }

  root.append(wb);
  if (payload) {
    paint();
    if (payload?.state?.animation?.active) {
      startSecantAnim();
    }
  } else {
    void syncCompute({ expr: "x**2", x0: 1.0, show_derivative: true, show_tangent: true }, { syncWs: false });
  }

  return {
    updatePayload(nextPayload) {
      stopAnim();
      payload = nextPayload;
      paint();
      if (nextPayload?.state?.animation?.active) {
        startSecantAnim();
      }
    },
    destroy() {
      stopAnim();
      clearTimeout(debounceTimer);
    },
  };
}
