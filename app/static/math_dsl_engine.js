/**
 * SERAPH MathSceneDSL Continuous Engine — Motor de Animación Matemática 60 FPS (Estilo 3Blue1Brown).
 *
 * - Evalúa el estado visual completo como función pura `evaluateSceneAt(scene, t)` para cualquier
 *   instante continuo `t ∈ [0, duration]` (sin saltos rígidos de diapositivas).
 * - Soporta las 18 primitivas declarativas autorizadas de MathSceneDSL.
 * - Morphing geométrico suave (450 ms `ease_in_out_cubic`) al actualizar parámetros sin reiniciar `t`.
 * - Sincronización audiovisual compartida: pausa/scrub detiene audio previo y sincroniza narración.
 * - Instrumentación real de FPS (`window.__SERAPH_STUDIO_PERF__`).
 */

function clamp(v, lo, hi) {
  return Math.max(lo, Math.min(hi, v));
}

function lerp(a, b, p) {
  return a + (b - a) * p;
}

export function applyEasing(p, name = "smoothstep") {
  const x = clamp(p, 0, 1);
  switch (name) {
    case "linear":
      return x;
    case "ease_in_out_cubic":
      return x < 0.5 ? 4 * x * x * x : 1 - Math.pow(-2 * x + 2, 3) / 2;
    case "ease_out_back": {
      const c1 = 1.70158;
      const c3 = c1 + 1;
      return clamp(1 + c3 * Math.pow(x - 1, 3) + c1 * Math.pow(x - 1, 2), 0, 1.15);
    }
    case "ease_out_expo":
      return x === 1 ? 1 : 1 - Math.pow(2, -10 * x);
    case "smoothstep":
    default:
      return x * x * (3 - 2 * x);
  }
}

function formatTickRational(v, denom = 1) {
  if (denom > 1) {
    const num = Math.round(v * denom);
    if (Math.abs(v - num / denom) < 1e-4) {
      if (num === 0) return "0";
      const gcd = (a, b) => (b === 0 ? a : gcd(b, a % b));
      const g = gcd(Math.abs(num), denom);
      const rn = num / g;
      const rd = denom / g;
      return rd === 1 ? String(rn) : `${rn}/${rd}`;
    }
  }
  if (Math.abs(v - Math.round(v)) < 1e-4) return String(Math.round(v));
  return v.toFixed(2).replace(/\.?0+$/, "");
}

/**
 * Función matemática pura: evalúa todas las primitivas del MathSceneDSL en el instante continuo `t`.
 */
export function evaluateSceneAt(scene, t) {
  if (!scene || !Array.isArray(scene.objects)) return [];
  const tl = Array.isArray(scene.timeline) ? scene.timeline : [];

  // Mapa de visibilidad inicial: si un objeto tiene un track `create`/`fade_in`/`draw_path`, empieza en 0
  const hasEntryTrack = new Set();
  for (const tr of tl) {
    if (["create", "fade_in", "draw_path"].includes(tr.action) && tr.target) {
      hasEntryTrack.add(tr.target);
    }
  }

  const states = new Map();
  for (const obj of scene.objects) {
    states.set(obj.id, {
      ...obj,
      _opacity: hasEntryTrack.has(obj.id) ? 0.0 : (obj.opacity ?? 1.0),
      _drawProgress: hasEntryTrack.has(obj.id) ? 0.0 : 1.0,
      _scale: 1.0,
      _rot: Number(obj.rotation || 0),
      _highlight: 0.0,
      _liveX: obj.x,
      _liveY: obj.y,
      _liveLabel: obj.label,
    });
  }

  for (const tr of tl) {
    const st = states.get(tr.target);
    if (!st) continue;
    const t0 = Number(tr.t_start) || 0;
    const t1 = Math.max(t0 + 0.001, Number(tr.t_end) || (t0 + 1));
    if (t < t0) continue;
    const rawP = clamp((t - t0) / (t1 - t0), 0, 1);
    const p = applyEasing(rawP, tr.easing || "smoothstep");

    switch (tr.action) {
      case "create":
        st._opacity = Math.max(st._opacity, clamp(rawP * 1.4, 0, 1) * (st.opacity ?? 1));
        st._drawProgress = Math.max(st._drawProgress, clamp(p, 0, 1));
        if (tr.easing === "ease_out_back") {
          st._scale = Math.max(0.05, p);
        }
        break;
      case "fade_in":
        st._opacity = Math.max(st._opacity, clamp(p, 0, 1) * (st.opacity ?? 1));
        st._drawProgress = Math.max(st._drawProgress, 1.0);
        break;
      case "fade_out":
        st._opacity = (1 - clamp(p, 0, 1)) * (st.opacity ?? 1);
        break;
      case "draw_path":
        st._opacity = Math.max(st._opacity, (st.opacity ?? 1));
        st._drawProgress = Math.max(st._drawProgress, clamp(p, 0, 1));
        break;
      case "move": {
        const pr = tr.props || {};
        const fx = pr.from_x !== undefined ? Number(pr.from_x) : Number(st._liveX ?? st.x ?? 0);
        const fy = pr.from_y !== undefined ? Number(pr.from_y) : Number(st._liveY ?? st.y ?? 0);
        const tx = pr.to_x !== undefined ? Number(pr.to_x) : fx;
        const ty = pr.to_y !== undefined ? Number(pr.to_y) : fy;
        st._liveX = lerp(fx, tx, clamp(p, 0, 1));
        st._liveY = lerp(fy, ty, clamp(p, 0, 1));
        if (rawP >= 0.99 && pr.end_label !== undefined) {
          st._liveLabel = pr.end_label;
        } else if (rawP > 0.01 && rawP < 0.99) {
          st._liveLabel = formatTickRational(st._liveX, st.frac_denom || 1);
        }
        break;
      }
      case "scale": {
        const pr = tr.props || {};
        st._scale = lerp(Number(pr.from ?? 1), Number(pr.to ?? 1.2), clamp(p, 0, 1));
        break;
      }
      case "rotate": {
        const pr = tr.props || {};
        st._rot = lerp(Number(pr.from ?? 0), Number(pr.to ?? Math.PI * 2), clamp(p, 0, 1));
        break;
      }
      case "highlight": {
        // Pulso suave senoidal que brilla en el centro del intervalo y retorna a reposo
        const pulse = Math.sin(rawP * Math.PI);
        st._highlight = Math.max(st._highlight, pulse);
        break;
      }
      case "set_prop": {
        if (rawP >= 0.5 && tr.props) {
          Object.assign(st, tr.props);
        }
        break;
      }
      default:
        break;
    }
  }

  return Array.from(states.values());
}

/**
 * Interpola suavemente entre dos snapshots evaluados cuando el usuario modifica parámetros
 * sin reiniciar la escena (ej. Prueba E: a = 4 -> a = 5).
 */
function blendEvaluatedStates(prevList, nextList, morphP) {
  if (!prevList || !prevList.length || morphP >= 1) return nextList;
  const p = applyEasing(morphP, "ease_in_out_cubic");
  const prevMap = new Map(prevList.map((o) => [o.id, o]));
  return nextList.map((nxt) => {
    const prv = prevMap.get(nxt.id);
    if (!prv || prv.type !== nxt.type) return nxt;
    const out = { ...nxt };
    for (const k of ["x", "y", "w", "h", "x1", "y1", "x2", "y2", "from_x", "from_y", "to_x", "to_y", "cx", "cy", "r", "_liveX", "_liveY"]) {
      if (Number.isFinite(Number(prv[k])) && Number.isFinite(Number(nxt[k]))) {
        out[k] = lerp(Number(prv[k]), Number(nxt[k]), p);
      }
    }
    return out;
  });
}

function drawArrowHead(ctx, x, y, angle, size = 10, color = "#34d399") {
  ctx.save();
  ctx.translate(x, y);
  ctx.rotate(angle);
  ctx.fillStyle = color;
  ctx.beginPath();
  ctx.moveTo(0, 0);
  ctx.lineTo(-size, -size * 0.48);
  ctx.lineTo(-size * 0.72, 0);
  ctx.lineTo(-size, size * 0.48);
  ctx.closePath();
  ctx.fill();
  ctx.restore();
}

function drawCurlyBrace(ctx, x1, y1, x2, y2, progress, color, label, flip = false) {
  if (progress <= 0.01) return;
  const dx = x2 - x1;
  const dy = y2 - y1;
  const len = Math.hypot(dx, dy);
  if (len < 6) return;
  const ang = Math.atan2(dy, dx);
  const drawLen = len * progress;
  const dir = flip ? -1 : 1;
  const baseAmp = Math.min(11, Math.max(5.5, len * 0.055));
  const amp = baseAmp * dir;

  ctx.save();
  ctx.translate(x1, y1);
  ctx.rotate(ang);
  ctx.strokeStyle = color;
  ctx.lineWidth = 2.4;
  ctx.lineCap = "round";

  // Llave elegante estilo 3Blue1Brown
  ctx.beginPath();
  ctx.moveTo(0, 0);
  ctx.quadraticCurveTo(0, amp, Math.min(drawLen * 0.25, 16), amp);
  ctx.lineTo(Math.max(0, drawLen * 0.5 - 10), amp);
  ctx.quadraticCurveTo(drawLen * 0.5, amp, drawLen * 0.5, amp * 1.9);
  ctx.quadraticCurveTo(drawLen * 0.5, amp, Math.min(drawLen, drawLen * 0.5 + 10), amp);
  ctx.lineTo(Math.max(drawLen * 0.5, drawLen - 16), amp);
  ctx.quadraticCurveTo(drawLen, amp, drawLen, 0);
  ctx.stroke();

  if (label && progress > 0.35) {
    ctx.globalAlpha *= clamp((progress - 0.35) / 0.45, 0, 1);
    const isVert = Math.abs(Math.sin(ang)) > 0.7;
    const midX = drawLen * 0.5;
    const midY = dir * (baseAmp * 1.9 + (isVert ? 32 : 16));
    ctx.rotate(-ang); // mantener texto horizontal legible
    const cosA = Math.cos(ang), sinA = Math.sin(ang);
    const lx = midX * cosA - midY * sinA;
    const ly = midX * sinA + midY * cosA;
    ctx.font = "700 12.5px 'JetBrains Mono', ui-monospace, monospace";
    const tw = ctx.measureText(label).width;
    ctx.fillStyle = "rgba(6, 17, 25, 0.92)";
    ctx.beginPath();
    ctx.roundRect(lx - tw / 2 - 7, ly - 10, tw + 14, 20, 6);
    ctx.fill();
    ctx.strokeStyle = color;
    ctx.lineWidth = 1.1;
    ctx.stroke();
    ctx.fillStyle = color;
    ctx.textAlign = "center";
    ctx.textBaseline = "middle";
    ctx.fillText(label, lx, ly);
  }
  ctx.restore();
}

export function createMathDslEngine(canvas, { onTimeUpdate, onMarkerChange, onCompleted, onFpsSample } = {}) {
  const ctx = canvas.getContext("2d");
  let scene = null;
  let currentTime = 0.0;
  let duration = 5.0;
  let playing = false;
  let speed = 1.0;
  let camera = { zoom: 1.0, panX: 0.0, panY: 0.0 };
  let rafId = 0;
  let lastRafMs = 0;
  let lastMarkerId = "";
  let completedFired = false;

  // Transición suave de morph cuando cambia un parámetro sin reiniciar `t`
  let morphPrevEval = null;
  let morphStartMs = 0;
  const MORPH_MS = 450;

  // Reloj audiovisual sincronizado opcional
  let syncSegment = null; // { t_start, t_end, audioDurationS, startedMs, waitingAudio }

  // Telemetría real de rendimiento
  const perf = {
    measuredFps: 60,
    avgFrameMs: 0,
    frameCount: 0,
    lastFrameMs: 0,
    _tsRing: [],
  };
  if (typeof window !== "undefined") {
    window.__SERAPH_STUDIO_PERF__ = perf;
  }

  function makeCoordMapper(cssW, cssH) {
    const vp = scene?.viewport || { xmin: -10, xmax: 10, ymin: -6, ymax: 6 };
    const padL = 44, padR = 44, padT = 32, padB = 34;
    const W = Math.max(120, cssW - padL - padR);
    const H = Math.max(90, cssH - padT - padB);
    const z = clamp(Number(camera.zoom) || 1.0, 0.25, 6.0);
    const cx = (vp.xmin + vp.xmax) * 0.5 + (Number(camera.panX) || 0);
    const cy = (vp.ymin + vp.ymax) * 0.5 + (Number(camera.panY) || 0);
    const halfX = ((vp.xmax - vp.xmin) * 0.5) / z;
    const halfY = ((vp.ymax - vp.ymin) * 0.5) / z;
    let xmin = cx - halfX, xmax = cx + halfX;
    let ymin = cy - halfY, ymax = cy + halfY;

    // Preservar relación de aspecto 1:1 para geometría y bloques algebraicos (cuadrados reales, círculos reales!)
    if (["algebra_blocks", "geometry_2d", "cartesian_2d"].includes(scene?.domain_kind)) {
      const worldAspect = (xmax - xmin) / Math.max(1e-6, ymax - ymin);
      const screenAspect = W / Math.max(1, H);
      if (screenAspect > worldAspect) {
        const extraX = ((ymax - ymin) * screenAspect - (xmax - xmin)) * 0.5;
        xmin -= extraX;
        xmax += extraX;
      } else {
        const extraY = ((xmax - xmin) / screenAspect - (ymax - ymin)) * 0.5;
        ymin -= extraY;
        ymax += extraY;
      }
    }

    const toX = (wx) => padL + ((wx - xmin) / Math.max(1e-6, xmax - xmin)) * W;
    const toY = (wy) => padT + (1 - (wy - ymin) / Math.max(1e-6, ymax - ymin)) * H;
    const scaleX = W / Math.max(1e-6, xmax - xmin);
    const scaleY = H / Math.max(1e-6, ymax - ymin);
    return { toX, toY, scaleX, scaleY, xmin, xmax, ymin, ymax, padL, padT, W, H };
  }

  function renderFrame(nowMs = performance.now()) {
    if (!canvas || !ctx) return;
    const t0 = performance.now();
    const dpr = Math.min(window.devicePixelRatio || 1, 2);
    const cssW = Math.max(320, canvas.clientWidth || 720);
    const cssH = Math.max(200, canvas.clientHeight || 390);
    if (canvas.width !== Math.round(cssW * dpr) || canvas.height !== Math.round(cssH * dpr)) {
      canvas.width = Math.round(cssW * dpr);
      canvas.height = Math.round(cssH * dpr);
    }
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);

    // Fondo profundo 3Blue1Brown
    const bgGrad = ctx.createRadialGradient(cssW * 0.5, cssH * 0.42, 40, cssW * 0.5, cssH * 0.5, cssW * 0.72);
    bgGrad.addColorStop(0, "#091b27");
    bgGrad.addColorStop(1, "#040d14");
    ctx.fillStyle = bgGrad;
    ctx.fillRect(0, 0, cssW, cssH);

    if (!scene) return;
    const map = makeCoordMapper(cssW, cssH);
    let evaluated = evaluateSceneAt(scene, currentTime);
    if (morphPrevEval) {
      const mp = clamp((nowMs - morphStartMs) / MORPH_MS, 0, 1);
      evaluated = blendEvaluatedStates(morphPrevEval, evaluated, mp);
      if (mp >= 1) morphPrevEval = null;
    }

    for (const obj of evaluated) {
      if (obj._opacity <= 0.005) continue;
      ctx.save();
      ctx.globalAlpha = clamp(obj._opacity, 0, 1);
      const prog = clamp(obj._drawProgress, 0, 1);
      const hi = obj._highlight || 0;

      if (obj.type === "grid") {
        const sx = Math.max(0.25, Number(obj.spacing_x) || 1);
        const sy = Math.max(0.25, Number(obj.spacing_y) || 1);
        ctx.strokeStyle = "rgba(125, 197, 189, 0.22)";
        ctx.lineWidth = 1;
        const x0 = Math.ceil(map.xmin / sx) * sx;
        for (let gx = x0; gx <= map.xmax; gx += sx) {
          const px = map.toX(gx);
          ctx.beginPath(); ctx.moveTo(px, map.padT); ctx.lineTo(px, map.padT + map.H); ctx.stroke();
        }
        const y0 = Math.ceil(map.ymin / sy) * sy;
        for (let gy = y0; gy <= map.ymax; gy += sy) {
          const py = map.toY(gy);
          ctx.beginPath(); ctx.moveTo(map.padL, py); ctx.lineTo(map.padL + map.W, py); ctx.stroke();
        }
      } else if (obj.type === "number_line") {
        const y = map.toY(Number(obj.y) || 0);
        const xL = map.toX(Number(obj.min ?? map.xmin));
        const xR = map.toX(Number(obj.max ?? map.xmax));
        const curR = lerp(xL, xR, prog);
        ctx.strokeStyle = obj.color || "#7fd8d0";
        ctx.lineWidth = 2.6;
        ctx.beginPath(); ctx.moveTo(xL, y); ctx.lineTo(curR, y); ctx.stroke();
        if (prog > 0.8) {
          drawArrowHead(ctx, curR + 2, y, 0, 9, obj.color || "#7fd8d0");
          drawArrowHead(ctx, xL - 2, y, Math.PI, 9, obj.color || "#7fd8d0");
        }
        const step = Math.max(0.125, Number(obj.tick_step) || 1);
        const denom = Number(obj.unit_denom) || 1;
        const startT = Math.ceil(Number(obj.min ?? map.xmin) / step) * step;
        const endT = Number(obj.max ?? map.xmax);
        ctx.font = "600 11.5px 'JetBrains Mono', ui-monospace, monospace";
        ctx.textAlign = "center";
        ctx.textBaseline = "top";
        for (let tv = startT; tv <= endT + 1e-6; tv += step) {
          const px = map.toX(tv);
          if (px > curR + 2) continue;
          const isZero = Math.abs(tv) < 1e-5;
          ctx.strokeStyle = isZero ? "#f4c46b" : "rgba(180,224,220,0.65)";
          ctx.lineWidth = isZero ? 2.6 : 1.4;
          const th = isZero ? 11 : 6;
          ctx.beginPath(); ctx.moveTo(px, y - th); ctx.lineTo(px, y + th); ctx.stroke();
          ctx.fillStyle = isZero ? "#f4c46b" : "#b8d9dd";
          ctx.fillText(formatTickRational(tv, denom), px, y + th + 4);
        }
      } else if (obj.type === "axes_2d") {
        const ox = map.toX(0), oy = map.toY(0);
        const xL = map.padL, xR = map.padL + map.W;
        const yT = map.padT, yB = map.padT + map.H;
        ctx.strokeStyle = "#7fd8d0";
        ctx.lineWidth = 2.0;
        if (oy >= yT && oy <= yB) {
          const curX = lerp(xL, xR, prog);
          ctx.beginPath(); ctx.moveTo(xL, oy); ctx.lineTo(curX, oy); ctx.stroke();
          if (prog > 0.85) drawArrowHead(ctx, curX, oy, 0, 8, "#7fd8d0");
        }
        if (ox >= xL && ox <= xR) {
          const curY = lerp(yB, yT, prog);
          ctx.beginPath(); ctx.moveTo(ox, yB); ctx.lineTo(ox, curY); ctx.stroke();
          if (prog > 0.85) drawArrowHead(ctx, ox, curY, -Math.PI / 2, 8, "#7fd8d0");
        }
        ctx.font = "600 12px 'JetBrains Mono', monospace";
        ctx.fillStyle = "#9fd8d2";
        if (obj.x_label && oy >= yT && oy <= yB) ctx.fillText(obj.x_label, xR - 14, oy - 12);
        if (obj.y_label && ox >= xL && ox <= xR) ctx.fillText(obj.y_label, ox + 12, yT + 14);
      } else if (obj.type === "rect") {
        const px = map.toX(Number(obj.x) || 0);
        const pyTop = map.toY((Number(obj.y) || 0) + (Number(obj.h) || 1));
        const pw = (Number(obj.w) || 1) * map.scaleX;
        const ph = (Number(obj.h) || 1) * map.scaleY;
        const sc = obj._scale || 1;
        const cx = px + pw * 0.5;
        const cy = pyTop + ph * 0.5;
        ctx.translate(cx, cy);
        ctx.scale(sc * prog, sc * prog);
        ctx.fillStyle = obj.fill || "rgba(77, 243, 227, 0.22)";
        ctx.strokeStyle = hi > 0.05 ? "#ffffff" : (obj.stroke || "#4df3e3");
        ctx.lineWidth = (Number(obj.width) || 2.2) + hi * 2.5;
        ctx.beginPath();
        ctx.roundRect(-pw * 0.5, -ph * 0.5, pw, ph, 7);
        ctx.fill();
        ctx.stroke();
        if (hi > 0.05) {
          ctx.save();
          ctx.globalAlpha = 0.25 * hi;
          ctx.strokeStyle = obj.stroke || "#4df3e3";
          ctx.lineWidth = (Number(obj.width) || 2.2) + 8 * hi;
          ctx.stroke();
          ctx.restore();
        }
        if (obj.label && prog > 0.45) {
          const maxTxtW = Math.max(18, pw - 10);
          ctx.fillStyle = "#f1f9fa";
          ctx.font = `700 ${Math.max(11, Math.min(18, Math.round(Math.min(pw, ph) * 0.17)))}px 'JetBrains Mono', monospace`;
          ctx.textAlign = "center";
          ctx.textBaseline = "middle";
          ctx.fillText(obj.label, 0, obj.sub_label ? -9 : 0, maxTxtW);
          if (obj.sub_label) {
            ctx.fillStyle = "#b5d6dc";
            ctx.font = "500 11.5px system-ui, sans-serif";
            ctx.fillText(obj.sub_label, 0, 11, maxTxtW);
          }
        }
      } else if (obj.type === "shaded_region" && Array.isArray(obj.points) && obj.points.length >= 3) {
        ctx.fillStyle = obj.fill || "rgba(77,243,227,0.24)";
        ctx.strokeStyle = obj.stroke || "#4df3e3";
        ctx.lineWidth = 1.6;
        ctx.beginPath();
        obj.points.forEach((pt, idx) => {
          const sx = map.toX(pt[0]), sy = map.toY(pt[1]);
          if (idx === 0) ctx.moveTo(sx, sy);
          else ctx.lineTo(sx, sy);
        });
        ctx.closePath();
        ctx.fill();
        ctx.stroke();
        if (obj.label) {
          const mid = obj.points[Math.floor(obj.points.length / 2)];
          ctx.fillStyle = "#e6fcf9";
          ctx.font = "700 13px 'JetBrains Mono', monospace";
          ctx.textAlign = "center";
          ctx.fillText(obj.label, map.toX(mid[0]), map.toY(mid[1] * 0.45));
        }
      } else if (obj.type === "polygon" && Array.isArray(obj.points) && obj.points.length >= 3) {
        const ptsPx = obj.points.map((p) => [map.toX(p[0]), map.toY(p[1])]);
        const n = ptsPx.length;
        const cx = ptsPx.reduce((a, p) => a + p[0], 0) / n;
        const cy = ptsPx.reduce((a, p) => a + p[1], 0) / n;
        const k = clamp(prog, 0, 1) * (obj._scale || 1);
        const scaled = ptsPx.map(([x, y]) => [cx + (x - cx) * k, cy + (y - cy) * k]);
        ctx.fillStyle = obj.fill || "rgba(244,196,107,0.22)";
        ctx.strokeStyle = hi > 0.05 ? "#ffffff" : (obj.stroke || "#f4c46b");
        ctx.lineWidth = (Number(obj.width) || 2.4) + hi * 2.2;
        ctx.beginPath();
        for (let i = 0; i < n; i++) {
          if (i === 0) ctx.moveTo(scaled[i][0], scaled[i][1]);
          else ctx.lineTo(scaled[i][0], scaled[i][1]);
        }
        ctx.closePath();
        ctx.fill();
        // Cuadrícula interna opcional para cuadrados de Pitágoras (4 vértices + grid_n)
        const gn = Math.round(Number(obj.grid_n) || 0);
        if (n === 4 && gn >= 2 && gn <= 12 && prog > 0.55) {
          ctx.save();
          ctx.strokeStyle = obj.stroke || "#4df3e3";
          ctx.globalAlpha *= 0.24 * clamp((prog - 0.55) / 0.45, 0, 1);
          ctx.lineWidth = 1.0;
          const [p0, p1, p2, p3] = scaled;
          for (let g = 1; g < gn; g++) {
            const f = g / gn;
            ctx.beginPath();
            ctx.moveTo(lerp(p0[0], p1[0], f), lerp(p0[1], p1[1], f));
            ctx.lineTo(lerp(p3[0], p2[0], f), lerp(p3[1], p2[1], f));
            ctx.moveTo(lerp(p0[0], p3[0], f), lerp(p0[1], p3[1], f));
            ctx.lineTo(lerp(p1[0], p2[0], f), lerp(p1[1], p2[1], f));
            ctx.stroke();
          }
          ctx.restore();
        }
        ctx.stroke();
        if (hi > 0.05) {
          ctx.save();
          ctx.globalAlpha = 0.24 * hi;
          ctx.strokeStyle = obj.stroke || "#f4c46b";
          ctx.lineWidth = (Number(obj.width) || 2.4) + 7 * hi;
          ctx.stroke();
          ctx.restore();
        }
        if (obj.label && prog > 0.45) {
          const spanPx = Math.hypot(scaled[1][0] - scaled[0][0], scaled[1][1] - scaled[0][1]);
          const maxTxtW = Math.max(24, spanPx * 0.92);
          const fontPx = Math.max(11, Math.min(18, Math.round(spanPx * 0.18)));
          if (gn >= 2) {
            const pillW = Math.min(spanPx * 0.9, Math.max(44, maxTxtW * 0.86));
            const pillH = obj.sub_label ? 34 : 20;
            ctx.save();
            ctx.fillStyle = "rgba(6, 17, 25, 0.76)";
            ctx.beginPath();
            ctx.roundRect(cx - pillW * 0.5, cy - pillH * 0.5, pillW, pillH, 6);
            ctx.fill();
            ctx.restore();
          }
          ctx.fillStyle = "#f4fdfc";
          ctx.font = `700 ${fontPx}px 'JetBrains Mono', monospace`;
          ctx.textAlign = "center";
          ctx.textBaseline = "middle";
          ctx.fillText(obj.label, cx, obj.sub_label ? cy - 7 : cy, maxTxtW);
          if (obj.sub_label) {
            ctx.fillStyle = "#c5e4e9";
            ctx.font = "500 11px system-ui, sans-serif";
            ctx.fillText(obj.sub_label, cx, cy + 9, maxTxtW);
          }
        }
      } else if (obj.type === "circle") {
        const cx = map.toX(Number(obj.cx) || 0);
        const cy = map.toY(Number(obj.cy) || 0);
        const pr = Math.max(2, (Number(obj.r) || 1) * map.scaleX);
        ctx.fillStyle = obj.fill || "rgba(77,243,227,0.08)";
        ctx.strokeStyle = obj.stroke || "#4df3e3";
        ctx.lineWidth = Number(obj.width) || 2.6;
        ctx.beginPath();
        ctx.arc(cx, cy, pr, 0, Math.PI * 2 * prog);
        if (prog > 0.96 && obj.fill) ctx.fill();
        ctx.stroke();
      } else if (obj.type === "arc") {
        const cx = map.toX(Number(obj.cx) || 0);
        const cy = map.toY(Number(obj.cy) || 0);
        const pr = Math.max(2, (Number(obj.r) || 0.8) * map.scaleX);
        const a0 = -((Number(obj.start_deg) || 0) * Math.PI) / 180;
        const a1 = -((Number(obj.end_deg) || 60) * Math.PI) / 180;
        ctx.strokeStyle = obj.stroke || "#ff7b6b";
        ctx.lineWidth = 2.6;
        ctx.beginPath();
        ctx.arc(cx, cy, pr, a0, lerp(a0, a1, prog), a1 < a0);
        ctx.stroke();
        if (obj.label && prog > 0.5) {
          const am = (a0 + a1) * 0.5;
          ctx.fillStyle = obj.stroke || "#ff7b6b";
          ctx.font = "700 12px 'JetBrains Mono', monospace";
          ctx.fillText(obj.label, cx + Math.cos(am) * (pr + 16), cy + Math.sin(am) * (pr + 16));
        }
      } else if (obj.type === "curve" && Array.isArray(obj.samples)) {
        const maxIdx = Math.max(2, Math.floor(obj.samples.length * prog));
        ctx.strokeStyle = obj.color || "#f4c46b";
        ctx.lineWidth = Number(obj.width) || 2.8;
        ctx.beginPath();
        let pen = false;
        for (let i = 0; i < maxIdx; i++) {
          const pt = obj.samples[i];
          if (!pt) { pen = false; continue; }
          const sx = map.toX(pt[0]), sy = map.toY(pt[1]);
          if (!pen) { ctx.moveTo(sx, sy); pen = true; }
          else ctx.lineTo(sx, sy);
        }
        ctx.stroke();
      } else if (obj.type === "segment" || obj.type === "vector") {
        const x1 = map.toX(Number(obj.x1) || 0), y1 = map.toY(Number(obj.y1) || 0);
        const x2 = map.toX(Number(obj.x2) || 0), y2 = map.toY(Number(obj.y2) || 0);
        const cx2 = lerp(x1, x2, prog), cy2 = lerp(y1, y2, prog);
        ctx.strokeStyle = obj.color || "#4df3e3";
        ctx.lineWidth = Number(obj.width) || 2.6;
        if (obj.dashed) ctx.setLineDash([6, 5]);
        ctx.beginPath(); ctx.moveTo(x1, y1); ctx.lineTo(cx2, cy2); ctx.stroke();
        ctx.setLineDash([]);
        if (obj.type === "vector" && prog > 0.15) {
          drawArrowHead(ctx, cx2, cy2, Math.atan2(y2 - y1, x2 - x1), 11, obj.color || "#4df3e3");
        }
        if (obj.label && prog > 0.55) {
          ctx.fillStyle = obj.color || "#e2f5f3";
          ctx.font = "700 12px 'JetBrains Mono', monospace";
          ctx.textAlign = "center";
          ctx.fillText(obj.label, (x1 + cx2) * 0.5, (y1 + cy2) * 0.5 - 10);
        }
      } else if (obj.type === "arrow") {
        const x1 = map.toX(Number(obj.from_x) || 0), y1 = map.toY(Number(obj.from_y) || 0);
        const x2 = map.toX(Number(obj.to_x) || 0), y2 = map.toY(Number(obj.to_y) || 0);
        const arcH = Number(obj.arc_height ?? 0.9) * map.scaleY;
        const cpx = (x1 + x2) * 0.5;
        const cpy = (y1 + y2) * 0.5 - arcH;
        const col = obj.color || "#34d399";
        ctx.strokeStyle = col;
        ctx.lineWidth = Number(obj.width) || 3.0;
        ctx.lineCap = "round";
        const steps = 42;
        const maxS = Math.max(1, Math.floor(steps * prog));
        let lastX = x1, lastY = y1, prevX = x1, prevY = y1;
        ctx.beginPath();
        ctx.moveTo(x1, y1);
        for (let i = 1; i <= maxS; i++) {
          const u = i / steps;
          const qx = (1 - u) * (1 - u) * x1 + 2 * (1 - u) * u * cpx + u * u * x2;
          const qy = (1 - u) * (1 - u) * y1 + 2 * (1 - u) * u * cpy + u * u * y2;
          ctx.lineTo(qx, qy);
          prevX = lastX; prevY = lastY;
          lastX = qx; lastY = qy;
        }
        ctx.stroke();
        if (prog > 0.1) {
          drawArrowHead(ctx, lastX, lastY, Math.atan2(lastY - prevY, lastX - prevX), 11, col);
        }
        if (obj.label && prog > 0.35) {
          const lx = cpx;
          const ly = (y1 + y2) * 0.5 - arcH * 0.58 - (arcH >= 0 ? 12 : -14);
          ctx.font = "700 13px 'JetBrains Mono', monospace";
          const tw = ctx.measureText(obj.label).width;
          ctx.fillStyle = "rgba(6, 17, 25, 0.9)";
          ctx.beginPath();
          ctx.roundRect(lx - tw / 2 - 7, ly - 10, tw + 14, 20, 6);
          ctx.fill();
          ctx.fillStyle = col;
          ctx.textAlign = "center";
          ctx.textBaseline = "middle";
          ctx.fillText(obj.label, lx, ly);
        }
      } else if (obj.type === "distance_indicator") {
        const x1 = map.toX(Number(obj.x1) || 0), y1 = map.toY(Number(obj.y1) || 0);
        const x2 = map.toX(Number(obj.x2) || 0), y2 = map.toY(Number(obj.y2) || 0);
        drawCurlyBrace(ctx, x1, y1, x2, y2, prog, obj.color || "#4df3e3", obj.label || obj.value_str || "", Boolean(obj.flip));
      } else if (obj.type === "point") {
        const px = map.toX(Number(obj._liveX ?? obj.x ?? 0));
        const py = map.toY(Number(obj._liveY ?? obj.y ?? 0));
        const rad = Math.max(3, (Number(obj.radius) || 8) * (obj._scale || 1));
        const col = obj.color || "#f4c46b";
        if (hi > 0.02) {
          ctx.beginPath();
          ctx.arc(px, py, rad + 10 + hi * 10, 0, Math.PI * 2);
          ctx.strokeStyle = col;
          ctx.lineWidth = 2.4;
          ctx.globalAlpha = clamp(hi * 0.75, 0, 1);
          ctx.stroke();
          ctx.globalAlpha = clamp(obj._opacity, 0, 1);
        }
        ctx.save();
        ctx.globalAlpha = 0.22;
        ctx.fillStyle = col;
        ctx.beginPath();
        ctx.arc(px, py, rad + 4.5 + hi * 3, 0, Math.PI * 2);
        ctx.fill();
        ctx.restore();
        ctx.fillStyle = col;
        ctx.beginPath();
        ctx.arc(px, py, rad, 0, Math.PI * 2);
        ctx.fill();
        ctx.strokeStyle = "#041018";
        ctx.lineWidth = 2;
        ctx.stroke();
        const lbl = obj._liveLabel ?? obj.label;
        if (lbl) {
          ctx.font = "700 13px 'JetBrains Mono', monospace";
          const tw = ctx.measureText(String(lbl)).width;
          const by = py - rad - 18;
          ctx.fillStyle = "rgba(6, 17, 25, 0.9)";
          ctx.beginPath();
          ctx.roundRect(px - tw / 2 - 6, by - 10, tw + 12, 20, 5);
          ctx.fill();
          ctx.fillStyle = col;
          ctx.textAlign = "center";
          ctx.textBaseline = "middle";
          ctx.fillText(String(lbl), px, by);
        }
      } else if (obj.type === "label" || obj.type === "latex") {
        const px = map.toX(Number(obj.x) || 0);
        const py = map.toY(Number(obj.y) || 0);
        const txt = String(obj.text || obj.text_fallback || obj.latex || "");
        if (txt) {
          ctx.font = `700 ${Number(obj.size) || 15}px 'JetBrains Mono', monospace`;
          const tw = ctx.measureText(txt).width;
          if (obj.bg) {
            ctx.fillStyle = obj.bg;
            ctx.beginPath();
            ctx.roundRect(px - tw / 2 - 12, py - 15, tw + 24, 30, 8);
            ctx.fill();
            ctx.strokeStyle = "rgba(244,196,107,0.35)";
            ctx.lineWidth = 1;
            ctx.stroke();
          }
          ctx.fillStyle = obj.color || "#f4c46b";
          ctx.textAlign = obj.align || "center";
          ctx.textBaseline = "middle";
          ctx.fillText(txt, px, py);
        }
      } else if (obj.type === "solid_3d" || obj.type === "surface_3d") {
        // Proyección isométrica 3D continua (cubo/prisma/superficie) con rotación suave por `t`
        const cx = map.toX(Number(obj.cx) || 0);
        const cy = map.toY(Number(obj.cy) || 0);
        const s = (Number(obj.size) || 1.6) * Math.min(map.scaleX, map.scaleY) * prog;
        const yaw = (Number(obj.yaw) || 0.65) + currentTime * 0.45;
        const pitch = Number(obj.pitch) || 0.42;
        const proj = (x, y, z) => {
          const rx = x * Math.cos(yaw) - z * Math.sin(yaw);
          const rz = x * Math.sin(yaw) + z * Math.cos(yaw);
          const ry = y * Math.cos(pitch) - rz * Math.sin(pitch);
          return [cx + rx * s, cy - ry * s];
        };
        const verts = [
          [-1, -1, -1], [1, -1, -1], [1, 1, -1], [-1, 1, -1],
          [-1, -1, 1], [1, -1, 1], [1, 1, 1], [-1, 1, 1],
        ].map(([x, y, z]) => proj(x, y, z));
        const edges = [[0,1],[1,2],[2,3],[3,0],[4,5],[5,6],[6,7],[7,4],[0,4],[1,5],[2,6],[3,7]];
        ctx.strokeStyle = obj.stroke || "#4df3e3";
        ctx.lineWidth = 2.2;
        for (const [a, b] of edges) {
          ctx.beginPath(); ctx.moveTo(verts[a][0], verts[a][1]); ctx.lineTo(verts[b][0], verts[b][1]); ctx.stroke();
        }
      }

      ctx.restore();
    }

    // Telemetría real de FPS
    const dtFrame = performance.now() - t0;
    perf.lastFrameMs = Number(dtFrame.toFixed(2));
    perf.avgFrameMs = perf.frameCount ? Number((perf.avgFrameMs * 0.9 + dtFrame * 0.1).toFixed(2)) : perf.lastFrameMs;
    perf.frameCount += 1;
    perf._tsRing.push(nowMs);
    while (perf._tsRing.length > 2 && (nowMs - perf._tsRing[0]) > 1000) {
      perf._tsRing.shift();
    }
    if (perf._tsRing.length >= 2) {
      const spanS = (perf._tsRing[perf._tsRing.length - 1] - perf._tsRing[0]) / 1000.0;
      if (spanS > 0.15) {
        perf.measuredFps = Number(((perf._tsRing.length - 1) / spanS).toFixed(1));
        onFpsSample?.(perf.measuredFps, perf.avgFrameMs);
      }
    }
  }

  function updateActiveMarker() {
    if (!scene?.markers?.length) return;
    let activeM = scene.markers[0];
    for (const m of scene.markers) {
      if (currentTime >= Number(m.t) - 0.35) activeM = m;
    }
    if (activeM && activeM.id !== lastMarkerId) {
      lastMarkerId = activeM.id;
      onMarkerChange?.(activeM);
    }
  }

  function tick(nowMs) {
    if (!playing && !morphPrevEval) {
      rafId = 0;
      return;
    }
    rafId = requestAnimationFrame(tick);
    const dtS = lastRafMs ? Math.min(0.05, Math.max(0, (nowMs - lastRafMs) / 1000.0)) : 0.016;
    lastRafMs = nowMs;

    if (playing) {
      if (syncSegment) {
        if (syncSegment.waitingAudio) {
          // Mantener escena en el punto de sincronización mientras llega el audio
          currentTime = syncSegment.t_start;
        } else {
          const elS = Math.max(0, (nowMs - syncSegment.startedMs) / 1000.0);
          const frac = clamp(elS / Math.max(0.25, syncSegment.audioDurationS), 0, 1);
          currentTime = lerp(syncSegment.t_start, syncSegment.t_end, frac);
          if (frac >= 1) syncSegment = null;
        }
      } else {
        currentTime = Math.min(duration, currentTime + dtS * speed);
        if (currentTime >= duration - 1e-4) {
          currentTime = duration;
          playing = false;
          if (!completedFired) {
            completedFired = true;
            onCompleted?.(currentTime);
          }
        }
      }
      updateActiveMarker();
      onTimeUpdate?.(currentTime, duration, playing);
    }
    renderFrame(nowMs);
  }

  function ensureLoop() {
    if (!rafId) {
      lastRafMs = performance.now();
      rafId = requestAnimationFrame(tick);
    }
  }

  return {
    setScene(nextScene, { preserveTime = false, morph = false, autoPlay = true, startTime = null } = {}) {
      if (!nextScene) return;
      if (morph && scene && scene.engine === "dsl_continuous") {
        morphPrevEval = evaluateSceneAt(scene, currentTime);
        morphStartMs = performance.now();
      } else {
        morphPrevEval = null;
      }
      scene = nextScene;
      duration = Math.max(1.0, Number(nextScene.duration) || 5.0);
      if (startTime !== null && Number.isFinite(Number(startTime))) {
        currentTime = clamp(Number(startTime), 0, duration);
      } else if (!preserveTime) {
        currentTime = 0.0;
      } else {
        currentTime = clamp(currentTime, 0, duration);
      }
      completedFired = false;
      lastMarkerId = "";
      updateActiveMarker();
      if (autoPlay) {
        playing = true;
        ensureLoop();
      } else {
        if (morphPrevEval) ensureLoop();
        renderFrame(performance.now());
      }
      onTimeUpdate?.(currentTime, duration, playing);
    },
    play() {
      if (!scene) return;
      if (currentTime >= duration - 0.02) currentTime = 0;
      completedFired = false;
      playing = true;
      ensureLoop();
      onTimeUpdate?.(currentTime, duration, playing);
    },
    pause() {
      playing = false;
      syncSegment = null;
      onTimeUpdate?.(currentTime, duration, playing);
      renderFrame(performance.now());
    },
    restart() {
      currentTime = 0;
      completedFired = false;
      syncSegment = null;
      playing = true;
      lastMarkerId = "";
      updateActiveMarker();
      ensureLoop();
      onTimeUpdate?.(currentTime, duration, playing);
    },
    seek(tSec) {
      if (!scene) return;
      syncSegment = null;
      currentTime = clamp(Number(tSec) || 0, 0, duration);
      completedFired = currentTime >= duration - 1e-4;
      updateActiveMarker();
      onTimeUpdate?.(currentTime, duration, playing);
      renderFrame(performance.now());
    },
    setSpeed(s) {
      speed = clamp(Number(s) || 1.0, 0.25, 3.0);
      return speed;
    },
    setCamera(partial = {}) {
      camera = { ...camera, ...partial };
      renderFrame(performance.now());
    },
    zoomBy(factor = 1.25) {
      camera.zoom = clamp((camera.zoom || 1.0) * (Number(factor) || 1.25), 0.35, 5.0);
      renderFrame(performance.now());
      return camera.zoom;
    },
    resetCamera() {
      camera = { zoom: 1.0, panX: 0.0, panY: 0.0 };
      renderFrame(performance.now());
    },
    syncNarrationHold(tStart) {
      syncSegment = { t_start: clamp(tStart, 0, duration), t_end: clamp(tStart, 0, duration), audioDurationS: 1, startedMs: performance.now(), waitingAudio: true };
      currentTime = syncSegment.t_start;
      playing = true;
      ensureLoop();
    },
    syncNarrationPlay(tStart, tEnd, audioDurationS) {
      syncSegment = {
        t_start: clamp(tStart, 0, duration),
        t_end: clamp(tEnd, 0, duration),
        audioDurationS: Math.max(0.4, Number(audioDurationS) || Math.max(0.8, tEnd - tStart)),
        startedMs: performance.now(),
        waitingAudio: false,
      };
      currentTime = syncSegment.t_start;
      playing = true;
      ensureLoop();
    },
    clearNarrationSync() {
      syncSegment = null;
    },
    renderNow: () => renderFrame(performance.now()),
    getState: () => ({
      currentTime,
      duration,
      playing,
      speed,
      camera: { ...camera },
      perf: { measuredFps: perf.measuredFps, avgFrameMs: perf.avgFrameMs, frameCount: perf.frameCount },
    }),
    destroy() {
      playing = false;
      if (rafId) cancelAnimationFrame(rafId);
      rafId = 0;
    },
  };
}
