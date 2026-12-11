/**
 * SERAPH Differential Calculus Engine — Pizarra Interactiva de Alto Rendimiento (60 FPS).
 *
 * Arquitectura de dos niveles desacoplada:
 * - Nivel A (local inmediato, ~60 FPS vía requestAnimationFrame): evaluador AST seguro en JS
 *   (cero eval / new Function), cuadrícula adaptativa de alto contraste, zoom centrado en el cursor,
 *   paneo libre, selección directa de puntos con ajuste opcional (snap), transformaciones en vivo,
 *   puntos laterales de límites, bandas épsilon-delta y motor unificado ParameterAnimator.
 * - Nivel B (SymPy simbólico asíncrono con debounce y control de secuencia AbortController):
 *   ecuaciones exactas en KaTeX/MathML, dominio/rango, paridad, periodicidad, límites exactos,
 *   puntos críticos/inflexión verificados, curvatura geométrica y sincronización bidireccional WS.
 *
 * Regla de oro de fluidez: el DOM de controles y sliders permanece SIEMPRE montado durante el arrastre;
 * jamás se destruye ni reconstruye el contenedor mientras el usuario interactúa.
 */
import { appendSafeMathML } from "./markdown_math.js";
import { mountMathStudio } from "./math_studio_ui.js";
import { studioStore } from "./studio_store.js";

function el(tag, text, cls) {
  const n = document.createElement(tag);
  if (text !== undefined) n.textContent = text;
  if (cls) n.className = cls;
  return n;
}

const _mathCache = new Map();

async function renderLatexInto(container, latex, block = false) {
  if (!latex) {
    container.replaceChildren();
    return;
  }
  const key = `${block ? "B" : "I"}:${latex}`;
  if (container.dataset.lastLatex === key) return;
  container.dataset.lastLatex = key;

  if (_mathCache.has(key)) {
    container.replaceChildren();
    appendSafeMathML(container, _mathCache.get(key));
    return;
  }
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
        if (_mathCache.size > 200) _mathCache.clear();
        _mathCache.set(key, mml);
        container.replaceChildren();
        appendSafeMathML(container, mml);
        return;
      }
    }
  } catch {}
  container.textContent = latex;
}

/* =========================================================================
 * 1. EVALUADOR AST SEGURO EN JAVASCRIPT (CERO eval / CERO new Function)
 *    Soporta expresiones arbitrarias, multiplicación implícita, parámetros
 *    y funciones definidas por partes: `x < 0: x**2; x >= 0: x + 1`.
 * ========================================================================= */

const SAFE_FUNCS = {
  sin: Math.sin,
  sen: Math.sin,
  cos: Math.cos,
  tan: Math.tan,
  sec: (v) => 1 / Math.cos(v),
  csc: (v) => 1 / Math.sin(v),
  cot: (v) => 1 / Math.tan(v),
  asin: Math.asin,
  arcsin: Math.asin,
  acos: Math.acos,
  arccos: Math.acos,
  atan: Math.atan,
  arctan: Math.atan,
  sinh: Math.sinh,
  cosh: Math.cosh,
  tanh: Math.tanh,
  exp: Math.exp,
  log: Math.log,
  ln: Math.log,
  sqrt: Math.sqrt,
  abs: Math.abs,
  Abs: Math.abs,
  sign: Math.sign,
  floor: Math.floor,
  ceiling: Math.ceil,
  ceil: Math.ceil,
};

function normalizeRawExpr(raw) {
  let s = String(raw || "").trim();
  s = s
    .replace(/−|–/g, "-")
    .replace(/×|·/g, "*")
    .replace(/÷/g, "/")
    .replace(/π/g, "pi")
    .replace(/ω/g, "omega")
    .replace(/α/g, "alpha")
    .replace(/β/g, "beta")
    .replace(/²/g, "**2")
    .replace(/³/g, "**3")
    .replace(/⁴/g, "**4")
    .replace(/≤/g, "<=")
    .replace(/≥/g, ">=")
    .replace(/\^/g, "**");
  s = s.replace(/^\s*(?:[fghsyFGH]\s*\([a-zA-Z,\s]+\)|y)\s*=(?!=)\s*/, "");
  return s.trim();
}

function tokenizeExpr(str) {
  const tokens = [];
  let i = 0;
  const n = str.length;
  while (i < n) {
    const ch = str[i];
    if (/\s/.test(ch)) { i++; continue; }
    if (/[0-9.]/.test(ch)) {
      let start = i;
      while (i < n && /[0-9.]/.test(str[i])) i++;
      if (i < n && (str[i] === "e" || str[i] === "E") && /[+-0-9]/.test(str[i + 1] || "")) {
        i++;
        if (str[i] === "+" || str[i] === "-") i++;
        while (i < n && /[0-9]/.test(str[i])) i++;
      }
      tokens.push({ t: "num", v: parseFloat(str.slice(start, i)) });
      continue;
    }
    if (/[A-Za-z_]/.test(ch)) {
      let start = i;
      while (i < n && /[A-Za-z0-9_]/.test(str[i])) i++;
      tokens.push({ t: "id", v: str.slice(start, i) });
      continue;
    }
    const two = str.slice(i, i + 2);
    if (two === "**") { tokens.push({ t: "op", v: "**" }); i += 2; continue; }
    if (["+", "-", "*", "/", "(", ")", ","].includes(ch)) {
      tokens.push({ t: ch === "(" || ch === ")" || ch === "," ? ch : "op", v: ch });
      i++;
      continue;
    }
    i++;
  }
  // Multiplicación implícita segura: `3x`, `2(x+1)`, `(x)(x+1)`, `2sin(x)`
  const out = [];
  for (let k = 0; k < tokens.length; k++) {
    const cur = tokens[k];
    const prev = out[out.length - 1];
    if (prev) {
      const prevIsVal = prev.t === "num" || prev.t === ")" || (prev.t === "id" && !SAFE_FUNCS[prev.v]);
      const curStartsVal = cur.t === "(" || cur.t === "id" || cur.t === "num";
      if (prevIsVal && curStartsVal) {
        out.push({ t: "op", v: "*" });
      }
    }
    out.push(cur);
  }
  return out;
}

function parseSingleExprAst(str) {
  const tokens = tokenizeExpr(str);
  let pos = 0;
  const peek = () => tokens[pos];
  const consume = () => tokens[pos++];

  function parseAdd() {
    let left = parseMul();
    while (peek()?.t === "op" && (peek().v === "+" || peek().v === "-")) {
      const op = consume().v;
      const right = parseMul();
      left = { k: "bin", op, l: left, r: right };
    }
    return left;
  }
  function parseMul() {
    let left = parseUnary();
    while (peek()?.t === "op" && (peek().v === "*" || peek().v === "/")) {
      const op = consume().v;
      const right = parseUnary();
      left = { k: "bin", op, l: left, r: right };
    }
    return left;
  }
  function parseUnary() {
    if (peek()?.t === "op" && (peek().v === "+" || peek().v === "-")) {
      const op = consume().v;
      const arg = parseUnary();
      return op === "-" ? { k: "neg", a: arg } : arg;
    }
    return parsePow();
  }
  function parsePow() {
    let base = parseAtom();
    if (peek()?.t === "op" && peek().v === "**") {
      consume();
      const exp = parseUnary();
      return { k: "bin", op: "**", l: base, r: exp };
    }
    return base;
  }
  function parseAtom() {
    const tk = peek();
    if (!tk) return { k: "num", v: NaN };
    if (tk.t === "num") { consume(); return { k: "num", v: tk.v }; }
    if (tk.t === "(") {
      consume();
      const inner = parseAdd();
      if (peek()?.t === ")") consume();
      return inner;
    }
    if (tk.t === "id") {
      consume();
      if (peek()?.t === "(") {
        consume();
        const args = [];
        if (peek()?.t !== ")") {
          args.push(parseAdd());
          while (peek()?.t === ",") { consume(); args.push(parseAdd()); }
        }
        if (peek()?.t === ")") consume();
        return { k: "call", fn: tk.v, args };
      }
      return { k: "var", name: tk.v };
    }
    consume();
    return { k: "num", v: NaN };
  }
  return parseAdd();
}

function evalAst(node, env) {
  if (!node) return NaN;
  switch (node.k) {
    case "num": return node.v;
    case "var":
      if (node.name === "pi") return Math.PI;
      if (node.name === "e" || node.name === "E") return Math.E;
      return Object.prototype.hasOwnProperty.call(env, node.name) ? env[node.name] : NaN;
    case "neg": return -evalAst(node.a, env);
    case "bin": {
      const a = evalAst(node.l, env);
      const b = evalAst(node.r, env);
      if (node.op === "+") return a + b;
      if (node.op === "-") return a - b;
      if (node.op === "*") return a * b;
      if (node.op === "/") return Math.abs(b) < 1e-15 ? NaN : a / b;
      if (node.op === "**") {
        if (a < 0 && !Number.isInteger(b)) return NaN;
        return Math.pow(a, b);
      }
      return NaN;
    }
    case "call": {
      const fn = SAFE_FUNCS[node.fn];
      if (!fn) return NaN;
      const v0 = evalAst(node.args[0], env);
      return fn(v0);
    }
    default: return NaN;
  }
}

function compileConditionFn(condStr, varName) {
  const c = condStr.trim().toLowerCase();
  if (["else", "otherwise", "si no", "en otro caso", "true", "resto"].includes(c)) {
    return { fn: () => true, breakpoints: [] };
  }
  const mDouble = condStr.match(/^\s*([^<>!=]+?)\s*(<=|<)\s*([a-zA-Z])\s*(<=|<)\s*([^<>!=]+?)\s*$/);
  if (mDouble) {
    const aAst = parseSingleExprAst(normalizeRawExpr(mDouble[1]));
    const bAst = parseSingleExprAst(normalizeRawExpr(mDouble[5]));
    const op1 = mDouble[2], op2 = mDouble[4];
    const bps = [evalAst(aAst, {}), evalAst(bAst, {})].filter(Number.isFinite);
    return {
      breakpoints: bps,
      fn: (env) => {
        const x = env[varName];
        const a = evalAst(aAst, env), b = evalAst(bAst, env);
        const ok1 = op1 === "<=" ? a <= x : a < x;
        const ok2 = op2 === "<=" ? x <= b : x < b;
        return ok1 && ok2;
      },
    };
  }
  const mRel = condStr.match(/^\s*([^<>!=]+?)\s*(<=|>=|==|!=|<|>)\s*([^<>!=]+?)\s*$/);
  if (!mRel) return { fn: () => false, breakpoints: [] };
  const lAst = parseSingleExprAst(normalizeRawExpr(mRel[1]));
  const rAst = parseSingleExprAst(normalizeRawExpr(mRel[3]));
  const op = mRel[2];
  const bps = [evalAst(lAst, {}), evalAst(rAst, {})].filter(Number.isFinite);
  return {
    breakpoints: bps,
    fn: (env) => {
      const l = evalAst(lAst, env), r = evalAst(rAst, env);
      if (op === "<") return l < r;
      if (op === "<=") return l <= r;
      if (op === ">") return l > r;
      if (op === ">=") return l >= r;
      if (op === "==") return Math.abs(l - r) < 1e-6;
      if (op === "!=") return Math.abs(l - r) >= 1e-6;
      return false;
    },
  };
}

function compileSafeEvaluator(rawExpr, varName = "x") {
  const raw = String(rawExpr || "").trim();
  const isPwHuman = raw.includes(":") && raw.includes(";");
  try {
    if (isPwHuman) {
      const parts = normalizeRawExpr(raw).split(";").map((s) => s.trim()).filter(Boolean);
      const branches = [];
      const breakpoints = [];
      for (const p of parts) {
        const idx = p.indexOf(":");
        if (idx < 0) continue;
        const cond = compileConditionFn(p.slice(0, idx), varName);
        const ast = parseSingleExprAst(p.slice(idx + 1).trim());
        branches.push({ cond: cond.fn, ast });
        for (const bp of cond.breakpoints) {
          if (!breakpoints.some((b) => Math.abs(b - bp) < 1e-6)) breakpoints.push(bp);
        }
      }
      return {
        ok: branches.length > 0,
        breakpoints,
        evalAt(xVal, params = {}, yVal = undefined) {
          const env = { ...params, [varName]: xVal };
          if (yVal !== undefined) env.y = yVal;
          for (const br of branches) {
            if (br.cond(env)) {
              const v = evalAst(br.ast, env);
              return Number.isFinite(v) ? v : NaN;
            }
          }
          return NaN;
        },
      };
    }
    const norm = normalizeRawExpr(raw);
    const ast = parseSingleExprAst(norm);
    return {
      ok: true,
      breakpoints: [],
      evalAt(xVal, params = {}, yVal = undefined) {
        const env = { ...params, [varName]: xVal };
        if (yVal !== undefined) env.y = yVal;
        const v = evalAst(ast, env);
        return Number.isFinite(v) ? v : NaN;
      },
    };
  } catch {
    return { ok: false, breakpoints: [], evalAt: () => NaN };
  }
}

function sampleLocalCurve(evalFn, xmin, xmax, yminClip, ymaxClip, singularities = [], nPoints = 460) {
  const segments = [];
  let cur = [];
  const ySpan = Math.max(4, ymaxClip - yminClip);
  const jumpLimit = Math.max(6, ySpan * 1.15);
  const dx = (xmax - xmin) / Math.max(1, nPoints - 1);
  for (let i = 0; i < nPoints; i++) {
    const x = xmin + i * dx;
    const y = evalFn(x);
    const ok = Number.isFinite(y) && y >= yminClip - ySpan * 1.2 && y <= ymaxClip + ySpan * 1.2;
    if (!ok) {
      if (cur.length >= 2) segments.push(cur);
      cur = [];
      continue;
    }
    if (cur.length) {
      const [px, py] = cur[cur.length - 1];
      const crossed = singularities.some((sx) => px < sx && sx < x);
      const jumped = Math.abs(y - py) > jumpLimit;
      if (crossed || jumped) {
        if (cur.length >= 2) segments.push(cur);
        cur = [[x, y]];
        continue;
      }
    }
    cur.push([x, y]);
  }
  if (cur.length >= 2) segments.push(cur);
  return segments;
}

function numDeriv1(fn, x) {
  const eps = 1e-4;
  const a = fn(x - eps), b = fn(x + eps);
  return Number.isFinite(a) && Number.isFinite(b) ? (b - a) / (2 * eps) : NaN;
}

function numDeriv2(fn, x) {
  const eps = 2e-3;
  const a = fn(x - eps), m = fn(x), b = fn(x + eps);
  return Number.isFinite(a) && Number.isFinite(m) && Number.isFinite(b) ? (a - 2 * m + b) / (eps * eps) : NaN;
}

function niceStep(span, targetTicks = 8) {
  const raw = Math.max(1e-9, span / Math.max(2, targetTicks));
  const pow = Math.pow(10, Math.floor(Math.log10(raw)));
  const norm = raw / pow;
  if (norm < 1.5) return 1 * pow;
  if (norm < 3.5) return 2 * pow;
  if (norm < 7.5) return 5 * pow;
  return 10 * pow;
}

function fmtTick(val, step) {
  if (Math.abs(val) < step * 1e-4) return "0";
  if (Math.abs(val) >= 1e5 || (Math.abs(val) > 0 && Math.abs(val) < 1e-3)) return val.toExponential(1);
  const dec = step >= 1 ? 0 : Math.min(4, Math.max(1, -Math.floor(Math.log10(step))));
  return Number(val.toFixed(dec)).toString();
}

function fmtNum(v, digits = 3, { minFixed = 0 } = {}) {
  if (v == null || !Number.isFinite(v)) return "n/d";
  if (Math.abs(v) < 1e-10) return minFixed > 0 ? (0).toFixed(minFixed) : "0";
  const absV = Math.abs(v);
  if (absV >= 1e5 || absV < Math.pow(10, -Math.max(3, digits))) {
    const expStr = v.toExponential(Math.max(1, Math.min(3, digits - 1)));
    return expStr.replace(/e([+-])(\d+)/, (_, s, e) => `×10^${s === "-" ? "−" : ""}${Number(e)}`);
  }
  const rounded = Number(v.toFixed(digits));
  if (minFixed > 0) {
    const raw = rounded.toString();
    const dot = raw.indexOf(".");
    if (dot === -1) return rounded.toFixed(minFixed);
    const fracLen = raw.length - dot - 1;
    return fracLen < minFixed ? rounded.toFixed(minFixed) : raw;
  }
  return rounded.toString();
}

/* =========================================================================
 * 2. MOTOR COMÚN DE ANIMACIÓN DE PARÁMETROS (Sec. 7 — desacoplado de SymPy)
 * ========================================================================= */
class ParameterAnimator {
  constructor({ onFrame, onFinish }) {
    this.onFrame = onFrame;
    this.onFinish = onFinish;
    this.active = false;
    this.param = "h";
    this.from = 2.0;
    this.to = 0.015;
    this.speed = 1.0;
    this.direction = "forward"; // forward | reverse | pingpong
    this.progress = 0; // 0..1
    this.durationMs = 4200;
    this._raf = 0;
    this._lastTs = 0;
    this._pingDir = 1;
  }

  configure(cfg = {}) {
    if (cfg.param !== undefined) this.param = String(cfg.param);
    if (cfg.from !== undefined) this.from = Number(cfg.from);
    if (cfg.to !== undefined) this.to = Number(cfg.to);
    if (cfg.speed !== undefined) this.speed = Math.max(0.1, Math.min(5, Number(cfg.speed)));
    if (cfg.direction !== undefined) this.direction = String(cfg.direction);
  }

  currentValue() {
    const t = Math.max(0, Math.min(1, this.progress));
    // Escala logarítmica suave para convergencia hacia 0 (h, deltas, épsilon)
    const isLogConvergence =
      ["h", "limit_deltas", "limit_delta_left", "limit_delta_right", "epsilon", "delta"].includes(this.param) &&
      this.from * this.to > 0 &&
      Math.abs(this.from) > 0 &&
      Math.abs(this.to) > 0;
    if (isLogConvergence) {
      const sign = this.from < 0 ? -1 : 1;
      const logA = Math.log10(Math.abs(this.from));
      const logB = Math.log10(Math.abs(this.to));
      return sign * Math.pow(10, logA + (logB - logA) * t);
    }
    return this.from + (this.to - this.from) * t;
  }

  setProgress(p) {
    this.progress = Math.max(0, Math.min(1, Number(p)));
    this.onFrame?.(this.param, this.currentValue(), this.progress);
  }

  play() {
    if (this.active) return;
    if (this.direction === "forward" && this.progress >= 0.999) this.progress = 0;
    if (this.direction === "reverse" && this.progress <= 0.001) this.progress = 1;
    this.active = true;
    this._lastTs = performance.now();
    this._pingDir = this.direction === "reverse" ? -1 : 1;
    const tick = (now) => {
      if (!this.active) return;
      const dt = Math.min(50, Math.max(0, now - this._lastTs));
      this._lastTs = now;
      const step = (dt / this.durationMs) * this.speed;
      if (this.direction === "pingpong") {
        this.progress += step * this._pingDir;
        if (this.progress >= 1) { this.progress = 1; this._pingDir = -1; }
        else if (this.progress <= 0) { this.progress = 0; this._pingDir = 1; }
      } else if (this.direction === "reverse") {
        this.progress = Math.max(0, this.progress - step);
        if (this.progress <= 0) {
          this.active = false;
          this.onFrame?.(this.param, this.currentValue(), this.progress);
          this.onFinish?.();
          return;
        }
      } else {
        this.progress = Math.min(1, this.progress + step);
        if (this.progress >= 1) {
          this.active = false;
          this.onFrame?.(this.param, this.currentValue(), this.progress);
          this.onFinish?.();
          return;
        }
      }
      this.onFrame?.(this.param, this.currentValue(), this.progress);
      this._raf = requestAnimationFrame(tick);
    };
    this._raf = requestAnimationFrame(tick);
  }

  pause() {
    if (!this.active) return;
    this.active = false;
    cancelAnimationFrame(this._raf);
    this.onFinish?.();
  }

  reset() {
    this.active = false;
    cancelAnimationFrame(this._raf);
    this.progress = this.direction === "reverse" ? 1 : 0;
    this.onFrame?.(this.param, this.currentValue(), this.progress);
    this.onFinish?.();
  }

  destroy() {
    this.active = false;
    cancelAnimationFrame(this._raf);
  }
}

/* =========================================================================
 * 3. RENDERIZADOR 2D DE ALTO CONTRASTE (CUADRÍCULA ADAPTATIVA + CAPAS)
 * ========================================================================= */
function drawCanvas2D(canvas, ctxObj) {
  const tStart = performance.now();
  const ctx = canvas.getContext("2d");
  const dpr = Math.min(window.devicePixelRatio || 1, 2);
  const cssW = Math.max(280, canvas.clientWidth || 720);
  const cssH = Math.max(200, canvas.clientHeight || 380);
  if (canvas.width !== Math.round(cssW * dpr) || canvas.height !== Math.round(cssH * dpr)) {
    canvas.width = Math.round(cssW * dpr);
    canvas.height = Math.round(cssH * dpr);
  }
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0);

  const { state, payload, localEval, auxEval, pointer, snapEnabled, precision = 3, teaching = false } = ctxObj;
  const pd = payload?.plot_data || {};
  const num = payload?.numeric || {};
  const xmin = Number(state.xmin ?? -5);
  const xmax = Number(state.xmax ?? 5);
  const ymin = Number(state.ymin ?? pd.ymin ?? -5);
  const ymax = Number(state.ymax ?? pd.ymax ?? 5);

  const padL = teaching ? 60 : 54, padR = 20, padT = 20, padB = teaching ? 40 : 34;
  const W = cssW - padL - padR;
  const H = cssH - padT - padB;
  const toX = (x) => padL + ((x - xmin) / Math.max(1e-9, xmax - xmin)) * W;
  const toY = (y) => padT + (1 - (y - ymin) / Math.max(1e-9, ymax - ymin)) * H;

  // Fondo sobrio SERAPH de alto contraste para proyección en clase
  ctx.fillStyle = "#061017";
  ctx.fillRect(0, 0, cssW, cssH);

  ctx.save();
  ctx.beginPath();
  ctx.rect(padL, padT, W, H);
  ctx.clip();

  // 1. Regiones resaltadas (creciente/decreciente/concavidad/intervalo)
  const hlInts = pd.highlighted_intervals || [];
  if (hlInts.length) {
    const kind = pd.highlight_kind || "";
    ctx.fillStyle = kind === "decreasing" || kind === "concave_down"
      ? "rgba(255, 138, 101, 0.13)"
      : "rgba(92, 224, 210, 0.14)";
    for (const [a, b] of hlInts) {
      const xa = Math.max(padL, toX(a));
      const xb = Math.min(padL + W, toX(b));
      if (xb > xa) ctx.fillRect(xa, padT, xb - xa, H);
    }
  }

  // 2. Bandas épsilon-delta (modo Límites)
  const limLab = payload?.limits_lab;
  const limA = limLab?.analysis;
  const ptLim = limA && limA.kind === "limit" && Number.isFinite(Number(limA.point)) ? Number(limA.point) : null;
  const Lval = limA && limA.bilateral_numeric != null ? Number(limA.bilateral_numeric) : null;
  if (state.lab_mode === "limits" && state.epsilon_delta_enabled && ptLim != null && Lval != null) {
    const eps = Math.max(1e-4, Number(state.epsilon || 0.5));
    const dlt = Math.max(1e-5, Number(state.delta || 0.25));
    // Banda horizontal L ± ε
    const yTop = toY(Lval + eps), yBot = toY(Lval - eps);
    ctx.fillStyle = "rgba(52, 211, 153, 0.12)";
    ctx.fillRect(padL, Math.min(yTop, yBot), W, Math.abs(yBot - yTop));
    ctx.strokeStyle = "rgba(52, 211, 153, 0.65)";
    ctx.lineWidth = 1.2;
    ctx.setLineDash([6, 4]);
    ctx.beginPath();
    ctx.moveTo(padL, yTop); ctx.lineTo(padL + W, yTop);
    ctx.moveTo(padL, yBot); ctx.lineTo(padL + W, yBot);
    ctx.stroke();
    // Banda vertical x0 ± δ
    const xL = toX(ptLim - dlt), xR = toX(ptLim + dlt);
    ctx.fillStyle = "rgba(231, 191, 124, 0.11)";
    ctx.fillRect(Math.min(xL, xR), padT, Math.abs(xR - xL), H);
    ctx.strokeStyle = "rgba(231, 191, 124, 0.72)";
    ctx.beginPath();
    ctx.moveTo(xL, padT); ctx.lineTo(xL, padT + H);
    ctx.moveTo(xR, padT); ctx.lineTo(xR, padT + H);
    ctx.stroke();
    ctx.setLineDash([]);
  }

  // 3. Cuadrícula adaptativa de ALTO CONTRASTE (secundaria fina + principal diferenciada)
  const majorX = niceStep(xmax - xmin, Math.max(5, Math.floor(W / 92)));
  const majorY = niceStep(ymax - ymin, Math.max(4, Math.floor(H / 68)));
  const minorX = majorX / 4;
  const minorY = majorY / 4;

  // Cuadrícula secundaria sutil (bien diferenciada de la principal)
  ctx.strokeStyle = "rgba(125, 197, 189, 0.085)";
  ctx.lineWidth = 0.75;
  ctx.beginPath();
  for (let gx = Math.ceil(xmin / minorX) * minorX; gx <= xmax; gx += minorX) {
    const px = toX(gx);
    ctx.moveTo(px, padT); ctx.lineTo(px, padT + H);
  }
  for (let gy = Math.ceil(ymin / minorY) * minorY; gy <= ymax; gy += minorY) {
    const py = toY(gy);
    ctx.moveTo(padL, py); ctx.lineTo(padL + W, py);
  }
  ctx.stroke();

  // Cuadrícula principal nítida para clase presencial
  ctx.strokeStyle = "rgba(138, 218, 210, 0.30)";
  ctx.lineWidth = 1.15;
  ctx.beginPath();
  for (let gx = Math.ceil(xmin / majorX) * majorX; gx <= xmax; gx += majorX) {
    const px = toX(gx);
    ctx.moveTo(px, padT); ctx.lineTo(px, padT + H);
  }
  for (let gy = Math.ceil(ymin / majorY) * majorY; gy <= ymax; gy += majorY) {
    const py = toY(gy);
    ctx.moveTo(padL, py); ctx.lineTo(padL + W, py);
  }
  ctx.stroke();

  // 4. Ejes cartesianos bien diferenciados de la cuadrícula
  ctx.strokeStyle = "rgba(235, 248, 247, 0.88)";
  ctx.lineWidth = teaching ? 2.3 : 2.0;
  if (xmin <= 0 && xmax >= 0) {
    const x0p = toX(0);
    ctx.beginPath(); ctx.moveTo(x0p, padT); ctx.lineTo(x0p, padT + H); ctx.stroke();
  }
  if (ymin <= 0 && ymax >= 0) {
    const y0p = toY(0);
    ctx.beginPath(); ctx.moveTo(padL, y0p); ctx.lineTo(padL + W, y0p); ctx.stroke();
  }

  // Diagonal y = x en transformación inversa
  if ((state.transform_enabled || state.lab_mode === "transformations") && state.transform_kind === "inverse") {
    ctx.strokeStyle = "rgba(203, 213, 225, 0.35)";
    ctx.lineWidth = 1.1;
    ctx.setLineDash([5, 5]);
    const a = Math.max(xmin, ymin), b = Math.min(xmax, ymax);
    ctx.beginPath(); ctx.moveTo(toX(a), toY(a)); ctx.lineTo(toX(b), toY(b)); ctx.stroke();
    ctx.setLineDash([]);
  }

  // 5. Asíntotas verticales y horizontales
  if (state.show_asymptotes !== false) {
    ctx.strokeStyle = "rgba(248, 113, 113, 0.65)";
    ctx.lineWidth = 1.3;
    ctx.setLineDash([7, 5]);
    for (const va of num.vertical_asymptotes || []) {
      if (va.kind === "discontinuidad_infinita_asintota_vertical") {
        const px = toX(va.x);
        ctx.beginPath(); ctx.moveTo(px, padT); ctx.lineTo(px, padT + H); ctx.stroke();
      }
    }
    ctx.strokeStyle = "rgba(251, 191, 36, 0.55)";
    for (const ha of num.horizontal_asymptotes || []) {
      const py = toY(ha.y);
      ctx.beginPath(); ctx.moveTo(padL, py); ctx.lineTo(padL + W, py); ctx.stroke();
    }
    ctx.setLineDash([]);
  }

  const drawSegs = (segs, color, width = 2.3, dash = []) => {
    if (!segs || !segs.length) return;
    ctx.strokeStyle = color;
    ctx.lineWidth = width;
    ctx.setLineDash(dash);
    for (const seg of segs) {
      if (!seg || seg.length < 2) continue;
      ctx.beginPath();
      ctx.moveTo(toX(seg[0][0]), toY(seg[0][1]));
      for (let i = 1; i < seg.length; i++) ctx.lineTo(toX(seg[i][0]), toY(seg[i][1]));
      ctx.stroke();
    }
    ctx.setLineDash([]);
  };

  // Singularidades conocidas para no conectar discontinuidades jamás en el muestreo local 60 FPS
  const singX = [
    ...(num.vertical_asymptotes || []).map((v) => v.x),
    ...(localEval?.breakpoints || []),
  ];
  const fFn = localEval?.ok ? (x) => localEval.evalAt(x, state.params || {}) : null;

  // 6. Curvas principales (evaluación local 60 FPS durante arrastre/zoom/animación; SymPy de respaldo)
  const fSegs = fFn ? sampleLocalCurve(fFn, xmin, xmax, ymin, ymax, singX, 480) : (pd.f_segments || []);

  // Comparaciones & Taylor multi-orden
  const compColors = ["#a78bfa", "#34d399", "#fb7185", "#f59e0b"];
  (pd.comparisons || []).forEach((cmp, idx) => drawSegs(cmp.segments, compColors[idx % compColors.length], 1.7, [5, 4]));
  if (num.taylor?.segments) drawSegs(num.taylor.segments, "#f59e0b", 2.0, [4, 4]);
  (num.taylor_comparisons || []).forEach((tc, idx) => drawSegs(tc.segments, compColors[idx % compColors.length], 1.9, [6, 3]));

  // Segunda derivada y primera derivada
  if (state.show_second_derivative) {
    const f2Segs = fFn ? sampleLocalCurve((x) => numDeriv2(fFn, x), xmin, xmax, ymin, ymax, singX, 340) : (pd.f2_segments || []);
    drawSegs(f2Segs, "#c084fc", teaching ? 2.2 : 1.9, [3, 4]);
  }
  if (state.show_derivative && state.lab_mode !== "transformations") {
    const f1Segs = fFn ? sampleLocalCurve((x) => numDeriv1(fFn, x), xmin, xmax, ymin, ymax, singX, 380) : (pd.f1_segments || []);
    drawSegs(f1Segs, "#e7bf7c", teaching ? 2.4 : 2.1, [7, 4]);
  }

  // Función original f(x) con mayor grosor y legibilidad de aula
  const isTransformMode = Boolean(state.transform_enabled || state.lab_mode === "transformations");
  drawSegs(fSegs, isTransformMode ? "rgba(103, 232, 249, 0.58)" : "#5eead4", isTransformMode ? 2.2 : (teaching ? 3.5 : 3.0), isTransformMode ? [6, 5] : []);

  // 7. Curva transformada g(x) en vivo (60 FPS local!)
  if (isTransformMode) {
    let gSegs = pd.g_segments || [];
    if (fFn) {
      const kind = state.transform_kind || "affine";
      const A = Number(state.transform_A ?? 1);
      const B = Number(state.transform_B ?? 1);
      const H = Number(state.transform_H ?? 0);
      const K = Number(state.transform_K ?? 0);
      const qFn = auxEval?.ok ? (x) => auxEval.evalAt(x, state.params || {}) : (x) => x * x;
      if (kind === "inverse") {
        gSegs = fSegs.map((seg) => seg.map(([sx, sy]) => [sy, sx]));
      } else {
        let gFn = null;
        if (kind === "affine") gFn = (x) => A * fFn(B * (x - H)) + K;
        else if (kind === "abs_outer") gFn = (x) => Math.abs(fFn(x));
        else if (kind === "abs_inner") gFn = (x) => fFn(Math.abs(x));
        else if (kind === "compose" || kind === "nonlinear_arg") gFn = (x) => fFn(qFn(x));
        else if (kind === "compose_outer") gFn = (x) => qFn(fFn(x));
        else if (kind === "sum") gFn = (x) => fFn(x) + qFn(x);
        else if (kind === "product") gFn = (x) => fFn(x) * qFn(x);
        else if (kind === "quotient") gFn = (x) => { const d = qFn(x); return Math.abs(d) < 1e-12 ? NaN : fFn(x) / d; };
        if (gFn) {
          const tSings = kind === "affine" && Math.abs(B) > 1e-9 ? singX.map((s) => s / B + H) : [];
          gSegs = sampleLocalCurve(gFn, xmin, xmax, ymin, ymax, tSings, 480);
        }
      }
    }
    drawSegs(gSegs, "#facc15", 2.9, []);
  }

  // 8. Recta tangente y secante calculadas localmente en vivo en x0 y x0 + h
  const x0 = Number(state.x0 ?? 1);
  const y0 = fFn ? fFn(x0) : num.f_x0;
  const mTan = fFn ? numDeriv1(fFn, x0) : num.f1_x0;
  if (state.show_tangent && Number.isFinite(y0) && Number.isFinite(mTan) && state.lab_mode !== "limits") {
    const span = (xmax - xmin) * 0.52;
    const xa = Math.max(xmin, x0 - span), xb = Math.min(xmax, x0 + span);
    drawSegs([[[xa, y0 + mTan * (xa - x0)], [xb, y0 + mTan * (xb - x0)]]], "#4ade80", teaching ? 2.6 : 2.3, [7, 5]);
  }
  if (state.show_secant && Number.isFinite(y0) && state.lab_mode !== "limits") {
    const rawH = Number(state.h ?? 0.8);
    const h = Math.abs(rawH) < 1e-5 ? (rawH >= 0 ? 1e-4 : -1e-4) : rawH;
    const x1 = x0 + h;
    const y1 = fFn ? fFn(x1) : num.secant?.y1;
    if (Number.isFinite(y1)) {
      const mSec = (y1 - y0) / h;
      const xa = Math.max(xmin, Math.min(x0, x1) - Math.abs(h) * 0.7 - (xmax - xmin) * 0.12);
      const xb = Math.min(xmax, Math.max(x0, x1) + Math.abs(h) * 0.7 + (xmax - xmin) * 0.12);
      drawSegs([[[xa, y0 + mSec * (xa - x0)], [xb, y0 + mSec * (xb - x0)]]], "#fb923c", 2.1, [7, 4]);
      ctx.fillStyle = "#fb923c";
      ctx.beginPath(); ctx.arc(toX(x1), toY(y1), 5.5, 0, Math.PI * 2); ctx.fill();
    }
  }

  // 9. Cuerda del Teorema de Rolle / Valor Medio
  if (num.mvt?.hypotheses_met) {
    const m = num.mvt;
    drawSegs([[[m.a, m.fa], [m.b, m.fb]]], "#f472b6", 2.0, [5, 4]);
    for (const cp of m.c_points || []) {
      if (cp.fc != null) {
        ctx.fillStyle = "#f472b6";
        ctx.beginPath(); ctx.arc(toX(cp.c), toY(cp.fc), 5.5, 0, Math.PI * 2); ctx.fill();
      }
    }
  }

  // 10. Puntos críticos y de inflexión verdaderos
  if (state.show_critical !== false) {
    for (const cp of num.critical_points || []) {
      ctx.fillStyle = cp.type === "maximo_local" ? "#fb7185" : cp.type === "minimo_local" ? "#34d399" : "#eab308";
      ctx.beginPath(); ctx.arc(toX(cp.x), toY(cp.y), 5.5, 0, Math.PI * 2); ctx.fill();
      ctx.strokeStyle = "#061016"; ctx.lineWidth = 1.4; ctx.stroke();
    }
  }
  if (state.show_inflection) {
    for (const ip of num.inflection_points || []) {
      const px = toX(ip.x), py = toY(ip.y);
      ctx.fillStyle = "#c084fc";
      ctx.fillRect(px - 4.5, py - 4.5, 9, 9);
      ctx.strokeStyle = "#061016"; ctx.lineWidth = 1.2; ctx.strokeRect(px - 4.5, py - 4.5, 9, 9);
    }
  }

  // 11. Círculos abiertos (huecos) y cerrados (valores definidos)
  for (const cc of pd.closed_circles || []) {
    ctx.fillStyle = "#67e8f9";
    ctx.beginPath(); ctx.arc(toX(cc.x), toY(cc.y), 5.5, 0, Math.PI * 2); ctx.fill();
    ctx.strokeStyle = "#ffffff"; ctx.lineWidth = 1.5; ctx.stroke();
  }
  for (const oc of pd.open_circles || []) {
    ctx.fillStyle = "#061016";
    ctx.beginPath(); ctx.arc(toX(oc.x), toY(oc.y), 6.0, 0, Math.PI * 2); ctx.fill();
    ctx.strokeStyle = "#f87171"; ctx.lineWidth = 2.2; ctx.stroke();
  }

  // 12. Puntos laterales aproximándose en el Laboratorio de Límites (izquierda y derecha)
  if (state.lab_mode === "limits" && ptLim != null) {
    // Línea guía vertical en el punto objetivo del límite
    ctx.strokeStyle = "rgba(148, 163, 184, 0.45)";
    ctx.lineWidth = 1.2;
    ctx.setLineDash([4, 4]);
    const pxLim = toX(ptLim);
    ctx.beginPath(); ctx.moveTo(pxLim, padT); ctx.lineTo(pxLim, padT + H); ctx.stroke();
    ctx.setLineDash([]);

    const dl = Math.max(1e-6, Math.abs(Number(state.limit_delta_left || 0.5)));
    const dr = Math.max(1e-6, Math.abs(Number(state.limit_delta_right || 0.5)));
    const xl = ptLim - dl, xr = ptLim + dr;
    const yl = fFn ? fFn(xl) : limLab?.live_left?.y;
    const yr = fFn ? fFn(xr) : limLab?.live_right?.y;
    if (Number.isFinite(yl)) {
      const pxl = toX(xl), pyl = toY(yl);
      ctx.strokeStyle = "rgba(56, 189, 248, 0.5)"; ctx.lineWidth = 1; ctx.setLineDash([3, 3]);
      ctx.beginPath(); ctx.moveTo(pxl, padT + H); ctx.lineTo(pxl, pyl); ctx.lineTo(padL, pyl); ctx.stroke();
      ctx.setLineDash([]);
      ctx.fillStyle = "#38bdf8";
      ctx.beginPath(); ctx.arc(pxl, pyl, 7, 0, Math.PI * 2); ctx.fill();
      ctx.strokeStyle = "#ffffff"; ctx.lineWidth = 1.8; ctx.stroke();
    }
    if (Number.isFinite(yr)) {
      const pxr = toX(xr), pyr = toY(yr);
      ctx.strokeStyle = "rgba(251, 146, 60, 0.5)"; ctx.lineWidth = 1; ctx.setLineDash([3, 3]);
      ctx.beginPath(); ctx.moveTo(pxr, padT + H); ctx.lineTo(pxr, pyr); ctx.lineTo(padL, pyr); ctx.stroke();
      ctx.setLineDash([]);
      ctx.fillStyle = "#fb923c";
      ctx.beginPath(); ctx.arc(pxr, pyr, 7, 0, Math.PI * 2); ctx.fill();
      ctx.strokeStyle = "#ffffff"; ctx.lineWidth = 1.8; ctx.stroke();
    }
  }

  // 13. Marcador arrastrable del punto x0 + líneas auxiliares + etiqueta flotante inteligente sin recortes
  let pointTagRect = null;
  if (Number.isFinite(y0) && state.lab_mode !== "limits") {
    const px = toX(x0), py = toY(y0);
    ctx.strokeStyle = "rgba(74, 222, 128, 0.48)";
    ctx.lineWidth = 1.25;
    ctx.setLineDash([4, 4]);
    ctx.beginPath();
    ctx.moveTo(px, padT + H); ctx.lineTo(px, py);
    ctx.moveTo(padL, py); ctx.lineTo(px, py);
    ctx.stroke();
    ctx.setLineDash([]);
    // Halo suave + punto activo de alto contraste
    ctx.fillStyle = "rgba(74, 222, 128, 0.24)";
    ctx.beginPath(); ctx.arc(px, py, teaching ? 12 : 10, 0, Math.PI * 2); ctx.fill();
    ctx.fillStyle = "#6ee7b7";
    ctx.beginPath(); ctx.arc(px, py, teaching ? 7.5 : 6.5, 0, Math.PI * 2); ctx.fill();
    ctx.strokeStyle = "#ffffff"; ctx.lineWidth = 2.2; ctx.stroke();

    // Etiqueta flotante junto al punto (evita recortes en bordes y colisión con la esquina superior izquierda)
    if (px >= padL - 2 && px <= padL + W + 2 && py >= padT - 2 && py <= padT + H + 2) {
      const tagTxt = `(${fmtNum(x0, precision, { minFixed: 2 })}, ${fmtNum(y0, precision)})`;
      ctx.font = `${teaching ? 13.5 : 12.5}px ui-monospace, Consolas, monospace`;
      const tw = ctx.measureText(tagTxt).width + 20;
      const th = teaching ? 28 : 25;
      let bx = px + 14;
      let by = py - th - 10;
      if (bx + tw > padL + W - 6) bx = px - tw - 14;
      if (by < padT + 6) by = py + 12;
      bx = Math.max(padL + 6, Math.min(padL + W - tw - 6, bx));
      by = Math.max(padT + 6, Math.min(padT + H - th - 6, by));
      pointTagRect = { x: bx, y: by, w: tw, h: th, txt: tagTxt };
    }
  }

  // 14. Cursor de coordenadas con líneas auxiliares horizontales y verticales
  if (pointer && pointer.inside) {
    const cx = toX(pointer.wx);
    const cy = toY(pointer.wy);
    ctx.strokeStyle = "rgba(231, 191, 124, 0.38)";
    ctx.lineWidth = 1;
    ctx.setLineDash([4, 4]);
    ctx.beginPath();
    ctx.moveTo(cx, padT); ctx.lineTo(cx, padT + H);
    ctx.moveTo(padL, cy); ctx.lineTo(padL + W, cy);
    ctx.stroke();
    ctx.setLineDash([]);
    if (Number.isFinite(pointer.curveY)) {
      const pcy = toY(pointer.curveY);
      ctx.fillStyle = "rgba(231, 191, 124, 0.95)";
      ctx.beginPath(); ctx.arc(cx, pcy, 4.5, 0, Math.PI * 2); ctx.fill();
    }
  }

  ctx.restore();

  // Etiqueta flotante del punto seleccionado (dibujada sobre el recorte para legibilidad total)
  if (pointTagRect) {
    const { x: bx, y: by, w: tw, h: th, txt } = pointTagRect;
    ctx.save();
    ctx.fillStyle = "rgba(11, 31, 41, 0.94)";
    ctx.strokeStyle = "rgba(110, 231, 183, 0.72)";
    ctx.lineWidth = 1.3;
    ctx.beginPath();
    if (ctx.roundRect) ctx.roundRect(bx, by, tw, th, 7);
    else ctx.rect(bx, by, tw, th);
    ctx.fill();
    ctx.stroke();
    ctx.font = `600 ${teaching ? 13.5 : 12.5}px ui-monospace, Consolas, monospace`;
    ctx.fillStyle = "#e8fff6";
    ctx.textAlign = "center";
    ctx.fillText(txt, bx + tw / 2, by + th * 0.68);
    ctx.restore();
  }

  // 15. Etiquetas numéricas grandes y legibles de ejes fuera del recorte
  ctx.font = `500 ${teaching ? 13.5 : 12.5}px ui-monospace, Consolas, monospace`;
  ctx.fillStyle = "rgba(224, 242, 244, 0.92)";
  ctx.textAlign = "center";
  for (let gx = Math.ceil(xmin / majorX) * majorX; gx <= xmax; gx += majorX) {
    const px = toX(gx);
    if (px >= padL + 14 && px <= padL + W - 14) {
      ctx.fillText(fmtTick(gx, majorX), px, padT + H + (teaching ? 22 : 19));
    }
  }
  ctx.textAlign = "right";
  for (let gy = Math.ceil(ymin / majorY) * majorY; gy <= ymax; gy += majorY) {
    const py = toY(gy);
    if (py >= padT + 10 && py <= padT + H - 6) {
      ctx.fillText(fmtTick(gy, majorY), padL - 9, py + 4.5);
    }
  }
  ctx.textAlign = "left";

  // Etiqueta flotante de cursor de coordenadas (evitando superposición con pointTagRect)
  if (pointer && pointer.inside) {
    const lbl = Number.isFinite(pointer.curveY)
      ? `(${fmtNum(pointer.wx, precision)}, ${fmtNum(pointer.wy, precision)}) · f(${fmtNum(pointer.wx, precision)}) = ${fmtNum(pointer.curveY, precision)}${snapEnabled ? " [Snap]" : ""}`
      : `(${fmtNum(pointer.wx, precision)}, ${fmtNum(pointer.wy, precision)})${snapEnabled ? " [Snap]" : ""}`;
    ctx.font = `${teaching ? 12.5 : 11.5}px ui-monospace, Consolas, monospace`;
    const tw = ctx.measureText(lbl).width + 18;
    const th = 24;
    let cxBox = padL + 8;
    const cyBox = padT + 6;
    if (pointTagRect && cxBox < pointTagRect.x + pointTagRect.w + 6 && cxBox + tw > pointTagRect.x - 6 && cyBox < pointTagRect.y + pointTagRect.h + 6 && cyBox + th > pointTagRect.y - 6) {
      cxBox = Math.max(padL + 8, padL + W - tw - 8);
    }
    ctx.fillStyle = "rgba(6, 18, 26, 0.90)";
    ctx.fillRect(cxBox, cyBox, tw, th);
    ctx.strokeStyle = "rgba(231, 191, 124, 0.52)";
    ctx.lineWidth = 1;
    ctx.strokeRect(cxBox, cyBox, tw, th);
    ctx.fillStyle = "#f4e5c3";
    ctx.fillText(lbl, cxBox + 9, cyBox + 16);
  }

  return {
    drawMs: performance.now() - tStart,
    padL, padR, padT, padB, W, H, xmin, xmax, ymin, ymax,
    majorX, majorY,
  };
}

function drawSurface3D(canvas, payload, rot = { yaw: 0.72, pitch: 0.56 }) {
  const tStart = performance.now();
  const ctx = canvas.getContext("2d");
  const dpr = Math.min(window.devicePixelRatio || 1, 2);
  const cssW = Math.max(360, canvas.clientWidth || 860);
  const cssH = Math.max(320, canvas.clientHeight || 540);
  if (canvas.width !== Math.round(cssW * dpr) || canvas.height !== Math.round(cssH * dpr)) {
    canvas.width = Math.round(cssW * dpr);
    canvas.height = Math.round(cssH * dpr);
  }
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  ctx.fillStyle = "#061016";
  ctx.fillRect(0, 0, cssW, cssH);

  const surf = payload?.surface_3d;
  if (!surf?.x?.length || !surf?.z?.length) return { drawMs: performance.now() - tStart };
  const xs = surf.x, ys = surf.y, zs = surf.z;
  const cx = cssW / 2, cy = cssH / 2 + 16;
  const scale = Math.min(cssW, cssH) * 0.068;
  const ca = Math.cos(rot.yaw), sa = Math.sin(rot.yaw);
  const cp = Math.cos(rot.pitch), sp = Math.sin(rot.pitch);

  let zMin = Infinity, zMax = -Infinity;
  for (const row of zs) for (const v of row) if (v != null) { if (v < zMin) zMin = v; if (v > zMax) zMax = v; }
  const zSpan = Math.max(1e-3, zMax - zMin);
  const proj = (x, y, z) => {
    const zn = ((z - zMin) / zSpan - 0.5) * 6.0;
    const rx = x * ca - y * sa;
    const ry = x * sa + y * ca;
    return [cx + rx * scale, cy + (ry * sp - zn * cp) * scale];
  };

  ctx.lineWidth = 1.15;
  for (let i = 0; i < ys.length; i++) {
    ctx.strokeStyle = "rgba(103, 232, 249, 0.56)";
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
  for (let j = 0; j < xs.length; j++) {
    ctx.strokeStyle = "rgba(231, 191, 124, 0.44)";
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
  ctx.fillStyle = "rgba(200, 228, 232, 0.78)";
  ctx.font = "11.5px ui-monospace, Consolas, monospace";
  ctx.fillText("Arrastra para rotar superficie 3D z = f(x, y)", 16, 22);
  return { drawMs: performance.now() - tStart };
}

/* =========================================================================
 * 4. COMPONENTE PRINCIPAL PERSISTENTE (DOM MONTADO + SLIDERS 60 FPS)
 * ========================================================================= */
const LAB_MODES = [
  ["explore", "Exploración"],
  ["transformations", "Transformaciones"],
  ["limits", "Límites"],
  ["derivatives", "Derivación"],
  ["optimization", "Optimización"],
  ["approximations", "Aproximaciones"],
  ["simulation", "Simulación"],
  ["multivariable", "3D"],
];

const TRANSFORM_KINDS = [
  ["affine", "A·f(B(x − H)) + K"],
  ["abs_outer", "|f(x)|"],
  ["abs_inner", "f(|x|)"],
  ["compose", "f(u(x))"],
  ["compose_outer", "u(f(x))"],
  ["inverse", "Inversa f⁻¹(x)"],
  ["sum", "f(x) + q(x)"],
  ["product", "f(x) · q(x)"],
  ["quotient", "f(x) / q(x)"],
  ["nonlinear_arg", "No lineal f(u(x))"],
];

const CALC_DOMAINS = [
  { id: "differential", label: "Diferencial", ready: true },
  { id: "math_studio", label: "Math Studio", ready: true },
  { id: "integral", label: "Integral", ready: false, desc: "Integración simbólica, áreas bajo la curva y sumas de Riemann planificadas para una próxima iteración." },
  { id: "multivariable", label: "Multivariable", ready: true },
  { id: "vectorial", label: "Vectorial", ready: false, desc: "Campos vectoriales 2D/3D, divergencia, rotacional e integrales de línea planificados." },
  { id: "tensorial", label: "Tensorial", ready: false, desc: "Álgebra tensorial, métricas y símbolos de Christoffel planificados para una etapa posterior." },
  { id: "sim3d", label: "Simulación 3D", ready: true },
];

export function renderCalculusWorkbench(root, { api, initialPayload, onStateSync, onNotice, isTeachingMode, onToggleTeachingMode, onSetRendererSuspended, onBack, onMountSim3D, onSwitchSim3DToSim, onAudioInterrupt, onDomainChange } = {}) {
  const wb = el("div", undefined, "calc-workbench");
  let payload = initialPayload || null;
  let state = {
    expr: "x**3 - 2*x",
    var: "x",
    lab_mode: "explore",
    params: {},
    x0: 1.5,
    h: 0.8,
    xmin: -5,
    xmax: 5,
    ymin: null,
    ymax: null,
    show_derivative: true,
    show_second_derivative: false,
    show_tangent: true,
    show_secant: false,
    show_critical: true,
    show_inflection: false,
    show_asymptotes: true,
    taylor_order: 0,
    taylor_orders: [],
    compare_exprs: [],
    highlight_region: "none",
    mvt_interval: null,
    opt_interval: null,
    transform_enabled: false,
    transform_kind: "affine",
    transform_A: 1,
    transform_B: 1,
    transform_H: 0,
    transform_K: 0,
    transform_aux_expr: "x**2",
    limit_point: "0",
    limit_delta_left: 0.5,
    limit_delta_right: 0.5,
    epsilon_delta_enabled: false,
    epsilon: 0.5,
    delta: 0.25,
    animation: { active: false, param: "h", from: 2.0, to: 0.015, speed: 1.0, direction: "forward" },
    physical_context: "",
    ...(initialPayload?.state || {}),
  };

  let localEval = compileSafeEvaluator(state.expr, state.var);
  let auxEval = compileSafeEvaluator(state.transform_aux_expr, state.var);
  let snapEnabled = false;
  let sidebarCollapsed = false;
  let symbolicExpanded = false;
  let animDrawerOpen = false;
  let precision = 3;
  let activeDomain = studioStore.activeCalcDomain || (state.lab_mode === "multivariable" ? "multivariable" : "differential");
  let splitRatio = 0.72;
  let pointer = { inside: false, wx: 0, wy: 0, curveY: NaN };
  let lastGeom = null;
  let rot3D = { yaw: 0.72, pitch: 0.56 };
  let sim3DCtrl = null;
  let mathStudioCtrl = null;

  // Control de secuencia y cancelación para Tier B (SymPy asíncrono)
  let reqSeq = 0;
  let inflightCtrl = null;
  let symDebounce = null;
  let rafPending = false;
  let isDraggingControl = false;

  // Telemetría real de rendimiento expuesta para auditoría empírica
  const perf = {
    drawSamples: [],
    lastDrawMs: 0,
    avgDrawMs: 0,
    estimatedFps: 60,
    backendCalls: 0,
    backendCallsDuringDrag: 0,
    frameTimestamps: [],
    measuredFps: 0,
  };
  window.__SERAPH_CALC_PERF__ = perf;

  // Referencias montadas persistentes
  const sliderRegistry = new Map();
  let lastControlSig = "";

  // ===== REGIÓN 1: ENCABEZADO SERAPH CALCULUS LABORATORY + DOMINIOS + ENTRADA =====
  const regionTop = el("header", undefined, "calc-region-top");

  const brandBar = el("div", undefined, "calc-brand-bar");
  const brandLeft = el("div", undefined, "calc-brand-left");
  const brandTitle = el("span", "SERAPH", "calc-brand-mark");
  const brandSub = el("span", "CALCULUS LABORATORY", "calc-brand-sub");
  brandLeft.append(brandTitle, brandSub);

  const domainBar = el("nav", undefined, "calc-domain-bar");
  domainBar.setAttribute("aria-label", "Dominios de SERAPH Calculus Laboratory");
  const domainBtns = new Map();
  for (const dom of CALC_DOMAINS) {
    const b = document.createElement("button");
    b.type = "button";
    b.className = "calc-domain-btn" + (dom.id === activeDomain ? " active" : "") + (!dom.ready ? " pending" : "");
    b.dataset.domainId = dom.id;
    b.append(el("span", dom.label));
    if (!dom.ready) b.append(el("small", "Pendiente", "calc-domain-badge"));
    b.onclick = () => selectDomain(dom.id);
    domainBtns.set(dom.id, b);
    domainBar.append(b);
  }

  const brandRight = el("div", undefined, "calc-brand-right");
  const teachingBtn = document.createElement("button");
  teachingBtn.type = "button";
  teachingBtn.id = "calc-teaching-btn";
  teachingBtn.className = "calc-teaching-btn";
  teachingBtn.innerHTML = `<i class="dot"></i><span>Modo docente</span>`;
  teachingBtn.onclick = () => onToggleTeachingMode?.();

  const precSel = document.createElement("select");
  precSel.className = "calc-select-sm calc-prec-select";
  precSel.title = "Precisión decimal de los indicadores";
  precSel.setAttribute("aria-label", "Precisión decimal");
  for (const d of [2, 3, 4]) {
    const o = document.createElement("option");
    o.value = String(d);
    o.textContent = `${d} dec`;
    if (d === precision) o.selected = true;
    precSel.append(o);
  }
  precSel.onchange = () => {
    precision = Number(precSel.value) || 3;
    updateLiveReadout();
    syncSliderValuesFromState();
    scheduleDraw();
  };

  const exitTeachingBtn = el("button", "◀ Salir", "calc-pill calc-exit-teaching-btn");
  exitTeachingBtn.type = "button";
  exitTeachingBtn.title = "Salir de Modo docente";
  exitTeachingBtn.onclick = () => onToggleTeachingMode?.(false);

  brandRight.append(precSel, teachingBtn, exitTeachingBtn);
  brandBar.append(brandLeft, domainBar, brandRight);

  const topbar = el("div", undefined, "calc-topbar");
  const exprForm = el("form", undefined, "calc-expr-form");
  const exprPrefix = el("label", "f(x) =", "calc-expr-prefix");
  exprPrefix.htmlFor = "calc-expr-input";
  const exprInput = document.createElement("input");
  exprInput.id = "calc-expr-input";
  exprInput.type = "text";
  exprInput.className = "calc-expr-input";
  exprInput.placeholder = "Ej.: x³ − 2x, sin(x)/x, exp(-0.2*x)*sin(2*x), x**2 - y**2…";
  exprInput.value = state.expr;
  const goBtn = el("button", "Graficar", "primary calc-btn-sm");
  goBtn.type = "submit";
  exprForm.append(exprPrefix, exprInput, goBtn);

  const topTools = el("div", undefined, "calc-top-tools");
  const subModeSel = document.createElement("select");
  subModeSel.className = "calc-select-sm calc-submode-select";
  subModeSel.title = "Submodo de cálculo diferencial";
  subModeSel.setAttribute("aria-label", "Submodo de cálculo");
  for (const [mid, mlabel] of LAB_MODES) {
    if (mid === "multivariable") continue;
    const o = document.createElement("option");
    o.value = mid;
    o.textContent = mlabel;
    if (mid === state.lab_mode) o.selected = true;
    subModeSel.append(o);
  }
  subModeSel.onchange = () => {
    if (activeDomain !== "differential") selectDomain("differential");
    switchMode(subModeSel.value);
  };
  const resetViewBtn = el("button", "Restablecer vista", "calc-pill");
  resetViewBtn.type = "button";
  const snapBtn = el("button", "Snap", "calc-pill");
  snapBtn.type = "button";
  snapBtn.title = "Ajustar selección a cuadrícula y puntos clave";
  const toggleSideBtn = el("button", "Panel ▶", "calc-pill");
  toggleSideBtn.type = "button";
  const fsBtn = el("button", "⛶", "calc-pill");
  fsBtn.type = "button";
  fsBtn.title = "Pantalla completa";
  fsBtn.setAttribute("aria-label", "Pantalla completa");
  topTools.append(subModeSel, resetViewBtn, snapBtn, toggleSideBtn, fsBtn);
  topbar.append(exprForm, topTools);

  regionTop.append(brandBar, topbar);

  // Compatibilidad con sincronización de submodos
  const modeBtns = new Map();

  // ===== REGIÓN 2: INDICADORES NUMÉRICOS EN TIEMPO REAL (TARJETAS KPI) =====
  const kpiBar = el("section", undefined, "calc-kpi-bar");
  kpiBar.setAttribute("aria-label", "Indicadores numéricos en tiempo real");
  const makeKpi = (id, titleText, initialVal, cls = "") => {
    const card = el("div", undefined, "calc-kpi-card" + (cls ? " " + cls : ""));
    card.dataset.kpi = id;
    const lbl = el("span", titleText, "calc-kpi-lbl");
    const val = el("strong", initialVal, "calc-kpi-val");
    const sub = el("small", "", "calc-kpi-sub");
    card.append(lbl, val, sub);
    kpiBar.append(card);
    return { card, lbl, val, sub };
  };
  const kpiX = makeKpi("x", "PUNTO ACTUAL", "x = 1.50");
  const kpiFx = makeKpi("fx", "VALOR", "f(x) = 0.375", "kpi-cyan");
  const kpiD1 = makeKpi("d1", "PENDIENTE", "f'(x) = 4.75", "kpi-gold");
  const kpiD2 = makeKpi("d2", "CONCAVIDAD", "f''(x) = 9", "kpi-violet");
  const kpiExtra = makeKpi("extra", "CURVATURA", "κ = —", "kpi-extra");

  // ===== REGIÓN 3 + 4: GRÁFICA CENTRAL + PANEL SIMBÓLICO PLEGABLE Y REDIMENSIONABLE =====
  const splitWrap = el("div", undefined, "calc-split");
  const stagePane = el("div", undefined, "calc-stage-card");
  const canvasWrap = el("div", undefined, "calc-canvas-wrap");
  const canvas = document.createElement("canvas");
  canvas.className = "calc-canvas";
  canvas.setAttribute("aria-label", "Gráfica interactiva de SERAPH Calculus Laboratory");
  canvasWrap.append(canvas);

  // Capa opcional para módulos futuros honestos (Integral / Vectorial / Tensorial)
  const pendingOverlay = el("div", undefined, "calc-pending-overlay");
  pendingOverlay.hidden = true;

  // Contenedor dedicado para Simulación 3D interactiva (Three.js + GestureController)
  const sim3DSlot = el("div", undefined, "calc-sim3d-slot");
  sim3DSlot.id = "calc-sim3d-slot";
  sim3DSlot.hidden = true;

  // Contenedor dedicado para SERAPH Math Studio (Catálogo 11 niveles + escenas interactivas SVG/SymPy)
  const mathStudioSlot = el("div", undefined, "calc-mathstudio-slot");
  mathStudioSlot.id = "calc-mathstudio-slot";
  mathStudioSlot.hidden = true;

  const legendBar = el("div", undefined, "calc-legend");
  const readoutBadge = el("span", "", "calc-readout");
  stagePane.append(canvasWrap, pendingOverlay, sim3DSlot, mathStudioSlot, legendBar);

  const splitter = el("div", undefined, "calc-splitter");
  splitter.title = "Arrastra para ajustar el ancho entre la gráfica y el panel simbólico";
  splitter.setAttribute("role", "separator");

  const sidePane = el("aside", undefined, "calc-side-card");
  const sideHeader = el("div", undefined, "calc-side-head");
  const sideTitleRow = el("div", undefined, "calc-side-title-row");
  const sideTitle = el("h4", "DESARROLLO SIMBÓLICO", "calc-side-title");
  const sideCollapseBtn = el("button", "✕", "calc-mini-icon");
  sideCollapseBtn.type = "button";
  sideCollapseBtn.title = "Plegar panel simbólico";
  sideCollapseBtn.onclick = () => { sidebarCollapsed = true; applyLayoutSplit(); };
  sideTitleRow.append(sideTitle, sideCollapseBtn);
  const sideMeta = el("small", "", "calc-meta");
  sideHeader.append(sideTitleRow, sideMeta);
  const sideBody = el("div", undefined, "calc-steps");
  const sideExpandBtn = el("button", "Expandir desarrollo", "calc-expand-btn");
  sideExpandBtn.type = "button";
  sideExpandBtn.onclick = () => {
    symbolicExpanded = !symbolicExpanded;
    sideExpandBtn.textContent = symbolicExpanded ? "Contraer desarrollo" : "Expandir desarrollo";
    updateSidebar();
  };
  sidePane.append(sideHeader, sideBody, sideExpandBtn);

  splitWrap.append(stagePane, splitter, sidePane);

  // ===== REGIÓN 5: BARRA INFERIOR PERSISTENTE DE CONTROLES Y SLIDERS =====
  const bottomBar = el("section", undefined, "calc-bottom-bar");
  bottomBar.setAttribute("aria-label", "Controles y deslizadores matemáticos");
  const controlsMount = el("div", undefined, "calc-controls");
  const animBarMount = el("div", undefined, "calc-anim-bar");
  animBarMount.hidden = true;
  bottomBar.append(controlsMount, animBarMount);

  wb.append(regionTop, kpiBar, splitWrap, bottomBar);
  root.append(wb);

  function syncTeachingUi(forced) {
    const active = forced !== undefined ? Boolean(forced) : Boolean(isTeachingMode?.());
    teachingBtn.classList.toggle("active", active);
    teachingBtn.setAttribute("aria-pressed", String(active));
    wb.classList.toggle("calc-teaching", active);
    scheduleDraw();
  }

  function selectDomain(domId) {
    const spec = CALC_DOMAINS.find((d) => d.id === domId);
    if (!spec) return;
    activeDomain = domId;
    studioStore.saveSceneState({ activeCalcDomain: domId });
    try { onDomainChange?.(domId); } catch {}
    for (const [id, btn] of domainBtns.entries()) {
      btn.classList.toggle("active", id === domId);
    }
    if (!spec.ready) {
      wb.classList.remove("calc-mode-sim3d");
      topbar.hidden = false;
      kpiBar.hidden = false;
      bottomBar.hidden = false;
      if (sim3DCtrl) sim3DCtrl.setActive?.(false);
      pendingOverlay.hidden = false;
      pendingOverlay.replaceChildren();
      const box = el("div", undefined, "calc-pending-card");
      box.append(
        el("span", "MÓDULO PLANIFICADO · PENDIENTE", "calc-pending-eyebrow"),
        el("h3", `Cálculo ${spec.label}`),
        el("p", spec.desc),
        (() => {
          const back = el("button", "Volver a Cálculo Diferencial", "primary calc-btn-sm");
          back.type = "button";
          back.onclick = () => selectDomain("differential");
          return back;
        })()
      );
      pendingOverlay.append(box);
      canvasWrap.hidden = true;
      sim3DSlot.hidden = true;
      mathStudioSlot.hidden = true;
      legendBar.hidden = true;
      return;
    }
    pendingOverlay.hidden = true;
    if (domId === "math_studio") {
      wb.classList.add("calc-mode-sim3d");
      topbar.hidden = true;
      canvasWrap.hidden = true;
      legendBar.hidden = true;
      sim3DSlot.hidden = true;
      if (sim3DCtrl) sim3DCtrl.setActive?.(false);
      mathStudioSlot.hidden = false;
      kpiBar.hidden = true;
      bottomBar.hidden = true;
      sidebarCollapsed = true;
      applyLayoutSplit();
      if (!mathStudioCtrl) {
        mathStudioCtrl = mountMathStudio(mathStudioSlot, {
          api,
          onNotice,
          onAudioInterrupt,
          onBridgeDomain: (targetDom) => selectDomain(targetDom || "differential"),
        });
      }
      return;
    }
    mathStudioSlot.hidden = true;
    if (domId === "sim3d") {
      wb.classList.add("calc-mode-sim3d");
      topbar.hidden = true;
      canvasWrap.hidden = true;
      legendBar.hidden = true;
      sim3DSlot.hidden = false;
      kpiBar.hidden = true;
      bottomBar.hidden = true;
      sidebarCollapsed = true;
      applyLayoutSplit();
      if (onMountSim3D) {
        sim3DCtrl = onMountSim3D(sim3DSlot, {
          expr: state.expr,
          onSetRendererSuspended,
          viewId: "sim3d",
          onSwitchLabView: onSwitchSim3DToSim,
        });
        const shared = studioStore.getSci3DState?.();
        if (shared?.scene && sim3DCtrl) {
          const cur = sim3DCtrl.getDynamicScene?.();
          if (!cur || cur.scene_id !== shared.scene.scene_id || (cur.revision || 0) !== (shared.scene.revision || 0)) {
            sim3DCtrl.loadDynamicScene?.(shared.scene, { preserveCamera: true });
          }
          if (shared.camera) sim3DCtrl.setCamera?.(shared.camera);
          if (shared.representationMode) sim3DCtrl.changeRepresentation?.(shared.representationMode, { syncBackend: false });
        }
      } else if (!onMountSim3D && !sim3DSlot.childElementCount) {
        // Visor 3D de respaldo usando el motor multivariable mientras se conecta el módulo 3D/gestual
        wb.classList.remove("calc-mode-sim3d");
        topbar.hidden = false;
        canvasWrap.hidden = false;
        sim3DSlot.hidden = true;
        kpiBar.hidden = false;
        bottomBar.hidden = false;
        switchMode("multivariable");
      }
      return;
    }
    wb.classList.remove("calc-mode-sim3d");
    topbar.hidden = false;
    if (sim3DCtrl) {
      sim3DCtrl.detachFrom?.(sim3DSlot);
    }
    sim3DSlot.hidden = true;
    canvasWrap.hidden = false;
    legendBar.hidden = false;
    kpiBar.hidden = false;
    bottomBar.hidden = false;
    if (domId === "multivariable") {
      exprPrefix.textContent = "z(x,y) =";
      switchMode("multivariable");
    } else {
      exprPrefix.textContent = "f(x) =";
      if (state.lab_mode === "multivariable") {
        state.expr = state.expr.includes("y") ? "x**3 - 2*x" : state.expr;
        exprInput.value = state.expr;
        switchMode("explore");
      } else {
        scheduleDraw();
      }
    }
  }

  function applyLayoutSplit() {
    if (sidebarCollapsed) {
      wb.classList.add("calc-side-collapsed");
      splitWrap.style.gridTemplateColumns = "minmax(0, 1fr)";
      toggleSideBtn.textContent = "Panel ◀";
    } else {
      wb.classList.remove("calc-side-collapsed");
      const pctLeft = Math.round(splitRatio * 100);
      splitWrap.style.gridTemplateColumns = `minmax(0, ${pctLeft}%) 8px minmax(240px, ${100 - pctLeft}%)`;
      toggleSideBtn.textContent = "Panel ▶";
    }
    scheduleDraw();
  }

  // ===== RENDERIZADO 60 FPS DESACOPLADO + TARJETAS KPI EN TIEMPO REAL =====
  function updateLiveReadout() {
    if (state.lab_mode === "multivariable" || payload?.mode === "multivariable_3d" || activeDomain === "multivariable") {
      const mv = payload?.multivariable_numeric;
      const x0m = mv?.x0 ?? Number(state.x0 ?? 0);
      const y0m = mv?.y0 ?? Number(state.params?.y0 ?? 0);
      kpiX.lbl.textContent = "PUNTO (x₀, y₀)";
      kpiX.val.textContent = `(${fmtNum(x0m, 2)}, ${fmtNum(y0m, 2)})`;
      kpiX.sub.textContent = "Dominio ℝ²";

      kpiFx.lbl.textContent = "SUPERFICIE z(x, y)";
      kpiFx.val.textContent = mv ? `z = ${fmtNum(mv.z0, precision)}` : `z = ${state.expr}`;
      kpiFx.sub.textContent = "";

      kpiD1.lbl.textContent = "GRADIENTE ∇f";
      kpiD1.val.textContent = mv ? `(${fmtNum(mv.gx, precision)}, ${fmtNum(mv.gy, precision)})` : "∇f = (∂f/∂x, ∂f/∂y)";
      kpiD1.sub.textContent = mv ? `‖∇f‖ = ${fmtNum(mv.grad_norm, precision)}` : "";

      kpiD2.lbl.textContent = "HESSIANO det(H)";
      kpiD2.val.textContent = mv ? `det(H) = ${fmtNum(mv.det_hessian, precision)}` : "H(x, y)";
      kpiD2.sub.textContent = mv?.classification || "";

      kpiExtra.card.hidden = false;
      kpiExtra.lbl.textContent = "PLANO TANGENTE";
      kpiExtra.val.textContent = mv?.tangent_plane_text || "Evaluando…";
      kpiExtra.sub.textContent = "";
      readoutBadge.textContent = mv
        ? `(x₀,y₀)=(${fmtNum(x0m, 2)}, ${fmtNum(y0m, 2)}) · z=${fmtNum(mv.z0, precision)} · ∇f=(${fmtNum(mv.gx, precision)}, ${fmtNum(mv.gy, precision)}) · det(H)=${fmtNum(mv.det_hessian, precision)}`
        : `z(x,y) = ${state.expr}`;
      return;
    }
    const x0 = Number(state.x0 ?? 1);
    const fFn = localEval?.ok ? (x) => localEval.evalAt(x, state.params || {}) : null;
    const symExactMatch = payload?.numeric && Math.abs(Number(payload.numeric.x0) - x0) < 1e-6;
    if (state.lab_mode === "transformations") {
      kpiX.lbl.textContent = "ESCALA";
      kpiX.val.textContent = `A=${fmtNum(state.transform_A, 2)} · B=${fmtNum(state.transform_B, 2)}`;
      kpiX.sub.textContent = "";
      kpiFx.lbl.textContent = "TRASLACIÓN";
      kpiFx.val.textContent = `H=${fmtNum(state.transform_H, 2)} · K=${fmtNum(state.transform_K, 2)}`;
      kpiFx.sub.textContent = "";
      kpiD1.lbl.textContent = "TRANSFORMACIÓN";
      kpiD1.val.textContent = state.transform_kind || "afín";
      kpiD1.sub.textContent = "";
      kpiD2.lbl.textContent = "FUNCIÓN BASE";
      kpiD2.val.textContent = state.expr;
      kpiD2.sub.textContent = "";
      kpiExtra.card.hidden = true;
      readoutBadge.textContent = `g(x): A=${fmtNum(state.transform_A, 2)} · B=${fmtNum(state.transform_B, 2)} · H=${fmtNum(state.transform_H, 2)} · K=${fmtNum(state.transform_K, 2)}`;
      return;
    }
    if (state.lab_mode === "limits") {
      const pt = Number(state.limit_point);
      const yl = Number.isFinite(pt) && fFn ? fFn(pt - Math.abs(state.limit_delta_left)) : NaN;
      const yr = Number.isFinite(pt) && fFn ? fFn(pt + Math.abs(state.limit_delta_right)) : NaN;
      kpiX.lbl.textContent = "PUNTO LÍMITE";
      kpiX.val.textContent = `x → ${state.limit_point}`;
      kpiX.sub.textContent = "";
      kpiFx.lbl.textContent = "IZQUIERDA (x⁻)";
      kpiFx.val.textContent = `f = ${fmtNum(yl, precision)}`;
      kpiFx.sub.textContent = `δ⁻ = ${fmtNum(state.limit_delta_left, 4)}`;
      kpiD1.lbl.textContent = "DERECHA (x⁺)";
      kpiD1.val.textContent = `f = ${fmtNum(yr, precision)}`;
      kpiD1.sub.textContent = `δ⁺ = ${fmtNum(state.limit_delta_right, 4)}`;
      const limA = payload?.limits_lab?.analysis;
      kpiD2.lbl.textContent = "LÍMITE BILATERAL";
      kpiD2.val.textContent = limA?.bilateral_numeric != null ? fmtNum(Number(limA.bilateral_numeric), precision) : (limA?.continuity || "evaluando");
      kpiD2.sub.textContent = limA?.continuity || "";
      kpiExtra.card.hidden = !state.epsilon_delta_enabled;
      if (state.epsilon_delta_enabled) {
        kpiExtra.lbl.textContent = "BANDAS ε–δ";
        kpiExtra.val.textContent = `ε=${fmtNum(state.epsilon, 3)} · δ=${fmtNum(state.delta, 3)}`;
        kpiExtra.sub.textContent = "";
      }
      readoutBadge.textContent = `x → ${state.limit_point} · f(x⁻)=${fmtNum(yl, precision)} · f(x⁺)=${fmtNum(yr, precision)}`;
      return;
    }

    const y0 = symExactMatch && payload.numeric.f_x0 != null ? Number(payload.numeric.f_x0) : (fFn ? fFn(x0) : NaN);
    const d1 = symExactMatch && payload.numeric.f1_x0 != null ? Number(payload.numeric.f1_x0) : (fFn ? numDeriv1(fFn, x0) : NaN);
    const d2 = symExactMatch && payload.numeric.f2_x0 != null ? Number(payload.numeric.f2_x0) : (fFn ? numDeriv2(fFn, x0) : NaN);
    const k = Number.isFinite(d1) && Number.isFinite(d2) ? Math.abs(d2) / Math.pow(1 + d1 * d1, 1.5) : NaN;

    kpiX.lbl.textContent = "PUNTO ACTUAL";
    kpiX.val.textContent = `x = ${fmtNum(x0, precision, { minFixed: 2 })}`;
    kpiX.sub.textContent = "";

    kpiFx.lbl.textContent = "VALOR";
    kpiFx.val.textContent = `f(x) = ${fmtNum(y0, precision)}`;
    kpiFx.sub.textContent = "";

    kpiD1.lbl.textContent = "PENDIENTE";
    kpiD1.val.textContent = `f'(x) = ${fmtNum(d1, precision)}`;
    kpiD1.sub.textContent = Number.isFinite(d1) ? (Math.abs(d1) < 1e-4 ? "Crítico" : d1 > 0 ? "Creciente ↗" : "Decreciente ↘") : "";

    kpiD2.lbl.textContent = "CONCAVIDAD";
    kpiD2.val.textContent = `f''(x) = ${fmtNum(d2, precision)}`;
    kpiD2.sub.textContent = Number.isFinite(d2) ? (Math.abs(d2) < 1e-4 ? "Inflexión" : d2 > 0 ? "Cóncava ↑" : "Cóncava ↓") : "";

    if (state.show_secant && fFn && Number.isFinite(y0)) {
      const h = Math.abs(state.h) < 1e-5 ? 1e-4 : state.h;
      const mSec = (fFn(x0 + h) - y0) / h;
      kpiExtra.card.hidden = false;
      kpiExtra.lbl.textContent = "SECANTE";
      kpiExtra.val.textContent = `m = ${fmtNum(mSec, precision)}`;
      kpiExtra.sub.textContent = `h = ${fmtNum(h, 3)}`;
      readoutBadge.textContent = `x=${fmtNum(x0, precision, { minFixed: 2 })} · m_sec=${fmtNum(mSec, precision)} (h=${fmtNum(h, 3)})`;
    } else {
      kpiExtra.card.hidden = false;
      kpiExtra.lbl.textContent = "CURVATURA";
      kpiExtra.val.textContent = `κ = ${fmtNum(k, precision)}`;
      kpiExtra.sub.textContent = "";
      readoutBadge.textContent = `x=${fmtNum(x0, precision, { minFixed: 2 })} · f=${fmtNum(y0, precision)} · f'=${fmtNum(d1, precision)} · f''=${fmtNum(d2, precision)}`;
    }
  }

  function drawNow() {
    rafPending = false;
    if (canvasWrap.hidden) return;
    const now = performance.now();
    perf.frameTimestamps.push(now);
    while (perf.frameTimestamps.length && now - perf.frameTimestamps[0] > 1000) perf.frameTimestamps.shift();
    perf.measuredFps = perf.frameTimestamps.length;

    const teaching = Boolean(isTeachingMode?.());
    let info;
    if (payload?.mode === "multivariable_3d" || state.lab_mode === "multivariable") {
      info = drawSurface3D(canvas, payload, rot3D);
    } else {
      info = drawCanvas2D(canvas, { state, payload, localEval, auxEval, pointer, snapEnabled, precision, teaching });
    }
    lastGeom = info;
    if (info?.drawMs != null) {
      perf.lastDrawMs = Number(info.drawMs.toFixed(2));
      perf.drawSamples.push(info.drawMs);
      if (perf.drawSamples.length > 60) perf.drawSamples.shift();
      const avg = perf.drawSamples.reduce((a, b) => a + b, 0) / perf.drawSamples.length;
      perf.avgDrawMs = Number(avg.toFixed(2));
      perf.estimatedFps = Math.min(60, Math.round(1000 / Math.max(16.6, avg)));
    }
    updateLiveReadout();
  }

  function scheduleDraw() {
    if (rafPending) return;
    rafPending = true;
    requestAnimationFrame(drawNow);
  }

  // ===== TIER B: SINCRONIZACIÓN SIMBÓLICA SYMPY CON ABORT + SECUENCIA =====
  async function syncSymbolicNow({ syncWs = true } = {}) {
    clearTimeout(symDebounce);
    if (inflightCtrl) inflightCtrl.abort();
    const ctrl = new AbortController();
    inflightCtrl = ctrl;
    const mySeq = ++reqSeq;
    perf.backendCalls += 1;
    if (isDraggingControl) perf.backendCallsDuringDrag += 1;

    try {
      const data = await api("/api/calculus/analyze", "POST", state, { signal: ctrl.signal });
      if (mySeq !== reqSeq) return; // Descartar respuestas obsoletas
      payload = data;
      // Preservar valores actuales si el usuario volvió a arrastrar mientras llegaba la respuesta
      if (!isDraggingControl && data?.state) {
        state = { ...state, ...data.state, xmin: state.xmin, xmax: state.xmax, ymin: state.ymin ?? data.plot_data?.ymin ?? null, ymax: state.ymax ?? data.plot_data?.ymax ?? null };
        if (state.ymin == null && data.plot_data?.ymin != null) state.ymin = data.plot_data.ymin;
        if (state.ymax == null && data.plot_data?.ymax != null) state.ymax = data.plot_data.ymax;
        localEval = compileSafeEvaluator(state.expr, state.var);
        auxEval = compileSafeEvaluator(state.transform_aux_expr, state.var);
      }
      if (syncWs && onStateSync) onStateSync(data);
      updateLegend();
      updateSidebar();
      ensureContextualControls();
      syncSliderValuesFromState();
      scheduleDraw();
    } catch (err) {
      if (err?.name === "AbortError") return;
      if (onNotice) onNotice(err.message || "Expresión matemática no válida.", "warn");
    }
  }

  function scheduleSymbolicSync(delayMs = 260) {
    clearTimeout(symDebounce);
    symDebounce = setTimeout(() => void syncSymbolicNow({ syncWs: true }), delayMs);
  }

  // ===== MOTOR UNIFICADO DE ANIMACIONES =====
  const animator = new ParameterAnimator({
    onFrame(param, val, progress) {
      applyParamLocally(param, val);
      const progInp = animBarMount.querySelector(".calc-anim-progress");
      if (progInp && document.activeElement !== progInp) progInp.value = String(Math.round(progress * 100));
      syncSliderValuesFromState();
      scheduleDraw();
    },
    onFinish() {
      state.animation = { ...state.animation, active: false };
      updateAnimBarState();
      void syncSymbolicNow({ syncWs: true });
    },
  });

  function applyParamLocally(param, val) {
    if (param === "x0") state.x0 = Number(val.toFixed(4));
    else if (param === "h") {
      state.show_secant = true;
      state.h = Math.abs(val) < 1e-4 ? (val >= 0 ? 1e-4 : -1e-4) : Number(val.toFixed(5));
    } else if (param === "A") { state.transform_enabled = true; state.transform_A = Number(val.toFixed(3)); }
    else if (param === "B") { state.transform_enabled = true; state.transform_B = Number(val.toFixed(3)); }
    else if (param === "H") { state.transform_enabled = true; state.transform_H = Number(val.toFixed(3)); }
    else if (param === "K") { state.transform_enabled = true; state.transform_K = Number(val.toFixed(3)); }
    else if (param === "limit_deltas") {
      const d = Math.max(1e-5, Math.abs(val));
      state.limit_delta_left = Number(d.toFixed(5));
      state.limit_delta_right = Number(d.toFixed(5));
    } else if (param === "limit_delta_left") state.limit_delta_left = Math.max(1e-5, Math.abs(val));
    else if (param === "limit_delta_right") state.limit_delta_right = Math.max(1e-5, Math.abs(val));
    else if (param === "epsilon") { state.epsilon_delta_enabled = true; state.epsilon = Math.max(1e-3, Math.abs(val)); }
    else if (param === "delta") { state.epsilon_delta_enabled = true; state.delta = Math.max(1e-4, Math.abs(val)); }
    else if (Object.prototype.hasOwnProperty.call(state.params || {}, param)) {
      state.params = { ...state.params, [param]: Number(val.toFixed(3)) };
    }
  }

  // ===== CONTROLES PERSISTENTES (SLIDER CONTINUO + INPUT NUMÉRICO DIRECTO) =====
  function createMountedSlider({ key, label, min, max, step, getVal, setVal, isLog = false, signedLog = false }) {
    const wrap = el("div", undefined, "calc-slider");
    const head = el("div", undefined, "calc-slider-head");
    const lbl = el("span", label, "calc-slider-lbl");

    const numGroup = el("div", undefined, "calc-slider-numgroup");
    let signBtn = null;
    if (signedLog) {
      signBtn = el("button", getVal() < 0 ? "− (Izq)" : "+ (Der)", "calc-sign-btn");
      signBtn.type = "button";
      signBtn.onclick = () => {
        const cur = getVal();
        setVal(-cur);
        signBtn.textContent = getVal() < 0 ? "− (Izq)" : "+ (Der)";
        syncSliderValuesFromState();
        scheduleDraw();
        scheduleSymbolicSync(120);
      };
      numGroup.append(signBtn);
    }

    const numInp = document.createElement("input");
    numInp.type = "number";
    numInp.className = "calc-num-input";
    numInp.step = isLog ? "0.001" : String(step);
    numInp.value = fmtNum(getVal(), isLog ? 5 : 3);
    numGroup.append(numInp);
    head.append(lbl, numGroup);

    const range = document.createElement("input");
    range.type = "range";
    range.className = "calc-range";
    range.dataset.sliderKey = key;
    if (isLog) {
      range.min = String(Math.log10(min));
      range.max = String(Math.log10(max));
      range.step = "0.005";
      range.value = String(Math.log10(Math.max(min, Math.abs(getVal()))));
    } else {
      range.min = String(min);
      range.max = String(max);
      range.step = String(step);
      range.value = String(getVal());
    }

    const applyFromRange = () => {
      let v;
      if (isLog) {
        const mag = Math.pow(10, Number(range.value));
        const sgn = signedLog && getVal() < 0 ? -1 : 1;
        v = sgn * mag;
      } else {
        v = Number(range.value);
      }
      setVal(v);
      numInp.value = fmtNum(v, isLog ? 5 : 3);
      scheduleDraw();
    };

    range.addEventListener("pointerdown", () => { isDraggingControl = true; });
    range.addEventListener("input", () => {
      isDraggingControl = true;
      applyFromRange();
    });
    const finishDrag = () => {
      if (!isDraggingControl) return;
      isDraggingControl = false;
      void syncSymbolicNow({ syncWs: true });
    };
    range.addEventListener("pointerup", finishDrag);
    range.addEventListener("change", () => {
      isDraggingControl = false;
      applyFromRange();
      void syncSymbolicNow({ syncWs: true });
    });

    numInp.addEventListener("change", () => {
      let v = Number(numInp.value);
      if (!Number.isFinite(v)) return;
      if (isLog && Math.abs(v) < min) v = (v < 0 ? -1 : 1) * min;
      setVal(v);
      if (signBtn) signBtn.textContent = v < 0 ? "− (Izq)" : "+ (Der)";
      range.value = isLog ? String(Math.log10(Math.max(min, Math.abs(v)))) : String(Math.max(min, Math.min(max, v)));
      scheduleDraw();
      void syncSymbolicNow({ syncWs: true });
    });

    wrap.append(head, range);
    sliderRegistry.set(key, {
      sync() {
        const v = getVal();
        if (!isLog && key === "x0") {
          const domMin = Number(state.xmin ?? min);
          const domMax = Number(state.xmax ?? max);
          if (Number.isFinite(domMin) && Number.isFinite(domMax) && domMax > domMin) {
            range.min = String(domMin);
            range.max = String(domMax);
          }
        }
        if (document.activeElement !== numInp) {
          numInp.value = isLog ? fmtNum(v, 5) : fmtNum(v, precision, { minFixed: key === "x0" ? 2 : 0 });
        }
        if (document.activeElement !== range) {
          const curMin = Number(range.min);
          const curMax = Number(range.max);
          range.value = isLog
            ? String(Math.log10(Math.max(min, Math.abs(v))))
            : String(Math.max(curMin, Math.min(curMax, v)));
        }
        if (signBtn) signBtn.textContent = v < 0 ? "− (Izq)" : "+ (Der)";
      },
    });
    return wrap;
  }

  function syncSliderValuesFromState() {
    for (const item of sliderRegistry.values()) item.sync();
  }

  function buildAnimBar() {
    animBarMount.replaceChildren();
    const row = el("div", undefined, "calc-anim-row");
    const paramSel = document.createElement("select");
    paramSel.className = "calc-select-sm";
    const opts = [
      ["h", "h (secante→tangente)"],
      ["x0", "Punto x₀"],
      ["A", "A (amplitud/reflexión)"],
      ["B", "B (frecuencia)"],
      ["H", "H (traslación X)"],
      ["K", "K (traslación Y)"],
      ["limit_deltas", "δ⁻ y δ⁺ → 0 (límites)"],
      ["epsilon", "Épsilon ε"],
      ["delta", "Delta δ"],
      ...Object.keys(state.params || {}).map((pk) => [pk, `Parámetro ${pk}`]),
    ];
    for (const [val, lbl] of opts) {
      const o = document.createElement("option");
      o.value = val; o.textContent = lbl;
      if (val === animator.param) o.selected = true;
      paramSel.append(o);
    }
    paramSel.onchange = () => {
      const p = paramSel.value;
      const defaults = {
        h: [2.0, 0.015], x0: [state.xmin * 0.7, state.xmax * 0.7],
        A: [-2.5, 2.5], B: [0.3, 3.0], H: [-3.0, 3.0], K: [-3.0, 3.0],
        limit_deltas: [1.2, 0.002], epsilon: [1.0, 0.05], delta: [0.8, 0.02],
      };
      const [f, t] = defaults[p] || [-3, 3];
      animator.configure({ param: p, from: f, to: t });
    };

    const playBtn = el("button", animator.active ? "Pausar" : "▶ Animar", "calc-pill calc-anim-play");
    playBtn.type = "button";
    playBtn.onclick = () => {
      if (animator.active) animator.pause();
      else animator.play();
      updateAnimBarState();
    };
    const rstBtn = el("button", "↺", "calc-pill");
    rstBtn.type = "button";
    rstBtn.title = "Reiniciar animación";
    rstBtn.onclick = () => { animator.reset(); updateAnimBarState(); };

    const dirSel = document.createElement("select");
    dirSel.className = "calc-select-sm";
    for (const [dv, dl] of [["forward", "Adelante"], ["reverse", "Atrás"], ["pingpong", "Ida y vuelta"]]) {
      const o = document.createElement("option");
      o.value = dv; o.textContent = dl;
      if (dv === animator.direction) o.selected = true;
      dirSel.append(o);
    }
    dirSel.onchange = () => animator.configure({ direction: dirSel.value });

    const spdSel = document.createElement("select");
    spdSel.className = "calc-select-sm";
    for (const s of [0.25, 0.5, 1, 2, 3]) {
      const o = document.createElement("option");
      o.value = String(s); o.textContent = `${s}×`;
      if (s === animator.speed) o.selected = true;
      spdSel.append(o);
    }
    spdSel.onchange = () => animator.configure({ speed: Number(spdSel.value) });

    const prog = document.createElement("input");
    prog.type = "range";
    prog.className = "calc-anim-progress";
    prog.min = "0"; prog.max = "100"; prog.value = String(Math.round(animator.progress * 100));
    prog.title = "Progreso manual de la animación";
    prog.addEventListener("input", () => {
      animator.pause();
      animator.setProgress(Number(prog.value) / 100);
      updateAnimBarState();
    });
    prog.addEventListener("change", () => void syncSymbolicNow({ syncWs: true }));

    row.append(el("span", "Animación:", "calc-anim-lbl"), paramSel, playBtn, rstBtn, dirSel, spdSel, prog);
    animBarMount.append(row);
  }

  function updateAnimBarState() {
    const b = animBarMount.querySelector(".calc-anim-play");
    if (b) {
      b.textContent = animator.active ? "⏸ Pausar" : "▶ Animar";
      b.classList.toggle("active", animator.active);
    }
  }

  // Reconstruye el deck de controles SOLO cuando cambia el modo o los parámetros libres (JAMÁS durante drag!)
  function ensureContextualControls() {
    const sig = [
      state.lab_mode,
      state.transform_kind,
      state.show_secant,
      state.epsilon_delta_enabled,
      Object.keys(state.params || {}).sort().join(","),
    ].join("|");
    if (sig === lastControlSig) {
      syncToggleStates();
      return;
    }
    lastControlSig = sig;
    sliderRegistry.clear();
    controlsMount.replaceChildren();

    const mode = state.lab_mode || "explore";
    const toggles = el("div", undefined, "calc-toggles");
    const sliders = el("div", undefined, "calc-sliders");

    const addPill = (id, label, activeFn, onClick) => {
      const b = el("button", label, activeFn() ? "calc-pill active" : "calc-pill");
      b.type = "button";
      b.dataset.pillId = id;
      b.onclick = () => {
        onClick();
        syncToggleStates();
        scheduleDraw();
        void syncSymbolicNow({ syncWs: true });
      };
      toggles.append(b);
    };

    if (mode === "explore" || mode === "derivatives") {
      addPill("tan", "Tangente", () => Boolean(state.show_tangent), () => { state.show_tangent = !state.show_tangent; });
      addPill("d1", "Derivada", () => Boolean(state.show_derivative), () => { state.show_derivative = !state.show_derivative; });
      addPill("d2", "f''(x)", () => Boolean(state.show_second_derivative), () => { state.show_second_derivative = !state.show_second_derivative; });
      addPill("sec", "Secante", () => Boolean(state.show_secant), () => { state.show_secant = !state.show_secant; ensureContextualControls(); });
      addPill("crit", "Críticos", () => state.show_critical !== false, () => { state.show_critical = state.show_critical === false; });
      addPill("infl", "Inflexión", () => Boolean(state.show_inflection), () => { state.show_inflection = !state.show_inflection; });

      sliders.append(createMountedSlider({
        key: "x0", label: "Punto de análisis", min: state.xmin, max: state.xmax, step: 0.01,
        getVal: () => state.x0, setVal: (v) => { state.x0 = v; },
      }));
      if (state.show_secant) {
        sliders.append(createMountedSlider({
          key: "h", label: "Incremento |h|", min: 0.0005, max: 3.0, step: 0.01,
          getVal: () => state.h, setVal: (v) => { state.h = v; }, isLog: true, signedLog: true,
        }));
      }
    } else if (mode === "transformations") {
      const kindSel = document.createElement("select");
      kindSel.className = "calc-select-sm";
      for (const [kv, kl] of TRANSFORM_KINDS) {
        const o = document.createElement("option");
        o.value = kv; o.textContent = kl;
        if (kv === state.transform_kind) o.selected = true;
        kindSel.append(o);
      }
      kindSel.onchange = () => {
        state.transform_kind = kindSel.value;
        state.transform_enabled = true;
        ensureContextualControls();
        scheduleDraw();
        void syncSymbolicNow({ syncWs: true });
      };
      toggles.append(el("span", "Tipo:", "calc-anim-lbl"), kindSel);

      if (state.transform_kind === "affine") {
        addPill("refX", "Reflejar eje X (−A)", () => state.transform_A < 0, () => { state.transform_A = -state.transform_A; syncSliderValuesFromState(); });
        addPill("refY", "Reflejar eje Y (−B)", () => state.transform_B < 0, () => { state.transform_B = -state.transform_B; syncSliderValuesFromState(); });
        addPill("rstTr", "Identidad (A=1,B=1,H=0,K=0)", () => false, () => {
          state.transform_A = 1; state.transform_B = 1; state.transform_H = 0; state.transform_K = 0;
          syncSliderValuesFromState();
        });
        sliders.append(
          createMountedSlider({ key: "A", label: "Amplitud / Reflexión X (A)", min: -4, max: 4, step: 0.05, getVal: () => state.transform_A, setVal: (v) => { state.transform_A = v; } }),
          createMountedSlider({ key: "B", label: "Frecuencia / Reflexión Y (B)", min: -4, max: 4, step: 0.05, getVal: () => state.transform_B, setVal: (v) => { state.transform_B = v; } }),
          createMountedSlider({ key: "H", label: "Traslación horizontal (H)", min: -6, max: 6, step: 0.05, getVal: () => state.transform_H, setVal: (v) => { state.transform_H = v; } }),
          createMountedSlider({ key: "K", label: "Traslación vertical (K)", min: -6, max: 6, step: 0.05, getVal: () => state.transform_K, setVal: (v) => { state.transform_K = v; } }),
        );
      } else if (["compose", "compose_outer", "sum", "product", "quotient", "nonlinear_arg"].includes(state.transform_kind)) {
        const auxForm = el("form", undefined, "calc-inline-form");
        const auxInp = document.createElement("input");
        auxInp.type = "text";
        auxInp.className = "calc-aux-input";
        auxInp.placeholder = "Expresión auxiliar u(x) o q(x): ej. x**2, sqrt(x), 1/x, sin(x)";
        auxInp.value = state.transform_aux_expr || "x**2";
        const auxBtn = el("button", "Aplicar", "calc-pill active");
        auxBtn.type = "submit";
        auxForm.append(el("span", "u(x) / q(x) =", "calc-anim-lbl"), auxInp, auxBtn);
        auxForm.onsubmit = (e) => {
          e.preventDefault();
          state.transform_aux_expr = auxInp.value.trim() || "x**2";
          auxEval = compileSafeEvaluator(state.transform_aux_expr, state.var);
          scheduleDraw();
          void syncSymbolicNow({ syncWs: true });
        };
        toggles.append(auxForm);
      }
    } else if (mode === "limits") {
      const ptForm = el("form", undefined, "calc-inline-form");
      const ptInp = document.createElement("input");
      ptInp.type = "text";
      ptInp.className = "calc-num-input";
      ptInp.style.width = "88px";
      ptInp.value = String(state.limit_point ?? "0");
      const ptBtn = el("button", "Evaluar x→a", "calc-pill active");
      ptBtn.type = "submit";
      ptForm.append(el("span", "Punto a:", "calc-anim-lbl"), ptInp, ptBtn);
      ptForm.onsubmit = (e) => {
        e.preventDefault();
        state.limit_point = ptInp.value.trim() || "0";
        scheduleDraw();
        void syncSymbolicNow({ syncWs: true });
      };
      toggles.append(ptForm);
      addPill("limInfP", "x → +∞", () => state.limit_point === "+oo", () => { state.limit_point = "+oo"; ptInp.value = "+oo"; });
      addPill("limInfN", "x → −∞", () => state.limit_point === "-oo", () => { state.limit_point = "-oo"; ptInp.value = "-oo"; });
      addPill("epsDelta", "Bandas ε–δ", () => Boolean(state.epsilon_delta_enabled), () => { state.epsilon_delta_enabled = !state.epsilon_delta_enabled; ensureContextualControls(); });

      sliders.append(
        createMountedSlider({ key: "dl", label: "Distancia izquierda δ⁻ (log)", min: 0.0001, max: 2.5, step: 0.01, getVal: () => state.limit_delta_left, setVal: (v) => { state.limit_delta_left = Math.abs(v); }, isLog: true }),
        createMountedSlider({ key: "dr", label: "Distancia derecha δ⁺ (log)", min: 0.0001, max: 2.5, step: 0.01, getVal: () => state.limit_delta_right, setVal: (v) => { state.limit_delta_right = Math.abs(v); }, isLog: true }),
      );
      if (state.epsilon_delta_enabled) {
        sliders.append(
          createMountedSlider({ key: "eps", label: "Tolerancia vertical ε (log)", min: 0.005, max: 3.0, step: 0.01, getVal: () => state.epsilon, setVal: (v) => { state.epsilon = Math.abs(v); }, isLog: true }),
          createMountedSlider({ key: "dlt", label: "Radio horizontal δ (log)", min: 0.001, max: 2.5, step: 0.01, getVal: () => state.delta, setVal: (v) => { state.delta = Math.abs(v); }, isLog: true }),
        );
      }
    } else if (mode === "optimization") {
      const ivForm = el("form", undefined, "calc-inline-form");
      const aInp = document.createElement("input"); aInp.type = "number"; aInp.step = "0.5"; aInp.className = "calc-num-input";
      aInp.value = String(state.mvt_interval?.[0] ?? -2);
      const bInp = document.createElement("input"); bInp.type = "number"; bInp.step = "0.5"; bInp.className = "calc-num-input";
      bInp.value = String(state.mvt_interval?.[1] ?? 2);
      const ivBtn = el("button", "Aplicar [a, b] (Extremos + TVM/Rolle)", "calc-pill active");
      ivBtn.type = "submit";
      ivForm.append(el("span", "Intervalo [a, b]:", "calc-anim-lbl"), aInp, bInp, ivBtn);
      ivForm.onsubmit = (e) => {
        e.preventDefault();
        const a = Number(aInp.value), b = Number(bInp.value);
        if (Number.isFinite(a) && Number.isFinite(b) && b > a) {
          state.mvt_interval = [a, b];
          state.opt_interval = [a, b];
          void syncSymbolicNow({ syncWs: true });
        }
      };
      toggles.append(ivForm);
      sliders.append(createMountedSlider({ key: "x0", label: "Punto x₀", min: state.xmin, max: state.xmax, step: 0.02, getVal: () => state.x0, setVal: (v) => { state.x0 = v; } }));
    } else if (mode === "approximations") {
      addPill("t135", "Comparar Taylor n=1,3,5", () => (state.taylor_orders || []).length > 1, () => {
        state.taylor_orders = (state.taylor_orders || []).length > 1 ? [] : [1, 3, 5];
      });
      sliders.append(
        createMountedSlider({ key: "x0", label: "Centro de expansión x₀", min: state.xmin, max: state.xmax, step: 0.05, getVal: () => state.x0, setVal: (v) => { state.x0 = v; } }),
        createMountedSlider({ key: "tord", label: "Orden de Taylor n", min: 1, max: 9, step: 1, getVal: () => Math.max(1, state.taylor_order || 3), setVal: (v) => { state.taylor_order = Math.round(v); } }),
      );
    } else if (mode === "simulation") {
      addPill("kin", "Cinemática s(t), v(t), a(t)", () => state.physical_context === "kinematics", () => {
        state.physical_context = state.physical_context === "kinematics" ? "" : "kinematics";
      });
      sliders.append(createMountedSlider({ key: "x0", label: "Instante t / x₀", min: state.xmin, max: state.xmax, step: 0.02, getVal: () => state.x0, setVal: (v) => { state.x0 = v; } }));
    }

    // Sliders dinámicos SOLO para parámetros libres presentes en la expresión
    for (const [pk, pv] of Object.entries(state.params || {})) {
      sliders.append(createMountedSlider({
        key: `p:${pk}`,
        label: `Parámetro ${pk}`,
        min: -6,
        max: 6,
        step: 0.05,
        getVal: () => Number(state.params[pk] ?? pv),
        setVal: (v) => { state.params = { ...state.params, [pk]: v }; },
      }));
    }

    // Controles rápidos de Zoom y Animación siempre accesibles en la barra persistente
    const zoomBy = (factor) => {
      const cx = (state.xmin + state.xmax) / 2;
      const curYmin = state.ymin ?? lastGeom?.ymin ?? -5;
      const curYmax = state.ymax ?? lastGeom?.ymax ?? 5;
      const cy = (curYmin + curYmax) / 2;
      const halfX = ((state.xmax - state.xmin) / 2) * factor;
      const halfY = ((curYmax - curYmin) / 2) * factor;
      if (halfX * 2 > 1e-4 && halfX * 2 < 1e5) {
        state.xmin = Number((cx - halfX).toFixed(5));
        state.xmax = Number((cx + halfX).toFixed(5));
        state.ymin = Number((cy - halfY).toFixed(5));
        state.ymax = Number((cy + halfY).toFixed(5));
        syncSliderValuesFromState();
        scheduleDraw();
        scheduleSymbolicSync(280);
      }
    };
    const zoomInBtn = el("button", "Zoom +", "calc-pill");
    zoomInBtn.type = "button";
    zoomInBtn.onclick = () => zoomBy(0.76);
    const zoomOutBtn = el("button", "Zoom −", "calc-pill");
    zoomOutBtn.type = "button";
    zoomOutBtn.onclick = () => zoomBy(1.32);
    const animToggleBtn = el("button", animDrawerOpen || animator.active ? "Animación ▾" : "▶ Animar", "calc-pill" + (animDrawerOpen || animator.active ? " active" : ""));
    animToggleBtn.type = "button";
    animToggleBtn.dataset.pillId = "animDrawer";
    animToggleBtn.onclick = () => {
      animDrawerOpen = !animDrawerOpen;
      animBarMount.hidden = !animDrawerOpen;
      animToggleBtn.classList.toggle("active", animDrawerOpen || animator.active);
      animToggleBtn.textContent = animDrawerOpen ? "Animación ▾" : "▶ Animar";
      scheduleDraw();
    };
    toggles.append(zoomInBtn, zoomOutBtn, animToggleBtn);

    controlsMount.append(sliders, toggles);
    syncToggleStates();
    buildAnimBar();
  }

  function syncToggleStates() {
    if (subModeSel && state.lab_mode && state.lab_mode !== "multivariable") {
      subModeSel.value = state.lab_mode;
    }
    const map = {
      d1: Boolean(state.show_derivative),
      d2: Boolean(state.show_second_derivative),
      tan: Boolean(state.show_tangent),
      sec: Boolean(state.show_secant),
      crit: state.show_critical !== false,
      infl: Boolean(state.show_inflection),
      inc: state.highlight_region === "increasing",
      dec: state.highlight_region === "decreasing",
      epsDelta: Boolean(state.epsilon_delta_enabled),
    };
    for (const btn of controlsMount.querySelectorAll("[data-pill-id]")) {
      const k = btn.dataset.pillId;
      if (Object.prototype.hasOwnProperty.call(map, k)) btn.classList.toggle("active", map[k]);
    }
  }

  function updateLegend() {
    legendBar.replaceChildren();
    if (state.lab_mode === "multivariable" || payload?.mode === "multivariable_3d" || activeDomain === "multivariable") {
      const mvItems = [
        ["#67e8f9", "z(x, y)"],
        ["#e7bf7c", "∇f(x, y)"],
        ["#34d399", "Plano tangente"],
        ["#c084fc", "Hessiano H"],
      ];
      for (const [col, lbl] of mvItems) {
        const chip = el("span", undefined, "calc-chip");
        const dot = el("i"); dot.style.background = col;
        chip.append(dot, el("span", lbl));
        legendBar.append(chip);
      }
      legendBar.append(readoutBadge);
      return;
    }
    const isTr = Boolean(state.transform_enabled || state.lab_mode === "transformations");
    const items = [[isTr ? "rgba(103,232,249,0.7)" : "#67e8f9", "f(x)"]];
    if (isTr) items.push(["#facc15", "g(x) transformada"]);
    if (state.show_derivative && !isTr) items.push(["#e7bf7c", "f'(x)"]);
    if (state.show_second_derivative) items.push(["#c084fc", "f''(x)"]);
    if (state.show_tangent && state.lab_mode !== "limits") items.push(["#34d399", "Tangente"]);
    if (state.show_secant && state.lab_mode !== "limits") items.push(["#fb923c", "Secante"]);
    if (state.lab_mode === "limits") items.push(["#38bdf8", "x₀ − δ⁻"], ["#fb923c", "x₀ + δ⁺"]);
    if (state.taylor_order > 0) items.push(["#f59e0b", `Taylor n=${state.taylor_order}`]);
    for (const [col, lbl] of items) {
      const chip = el("span", undefined, "calc-chip");
      const dot = el("i"); dot.style.background = col;
      chip.append(dot, el("span", lbl));
      legendBar.append(chip);
    }
    legendBar.append(readoutBadge);
  }

  function updateSidebar() {
    if (!payload) return;
    sideMeta.textContent = `${payload.verification_method || "SymPy + NumPy"} · ${payload.compute_ms ?? 0} ms`;
    sideBody.replaceChildren();

    const sym = payload.symbolic || {};
    const v = state.var || "x";
    // Bloques principales siempre claros y legibles (sin desbordar horizontalmente la aplicación)
    if (!symbolicExpanded && state.lab_mode !== "limits" && state.lab_mode !== "transformations" && state.lab_mode !== "multivariable") {
      const coreCards = [];
      if (sym.expr_latex) coreCards.push({ title: "Función original", latex: `f(${v}) = ${sym.expr_latex}` });
      if (sym.derivative_latex) coreCards.push({ title: "Primera derivada", latex: `f'(${v}) = ${sym.derivative_latex}` });
      if (sym.second_derivative_latex) coreCards.push({ title: "Segunda derivada", latex: `f''(${v}) = ${sym.second_derivative_latex}` });
      const tan = payload.numeric?.tangent;
      if (state.show_tangent && tan && tan.slope != null && tan.y0 != null) {
        const x0s = fmtNum(Number(tan.x0), precision);
        const y0s = fmtNum(Number(tan.y0), precision);
        const ms = fmtNum(Number(tan.slope), precision);
        coreCards.push({ title: "Recta tangente", latex: `L(${v}) = ${y0s} + (${ms})(${v} - ${x0s})` });
      }
      if (coreCards.length) {
        for (const c of coreCards) {
          const box = el("div", undefined, "calc-step-box calc-step-compact");
          box.append(el("div", c.title, "calc-step-title"));
          const mathEl = el("div", undefined, "calc-step-math");
          void renderLatexInto(mathEl, c.latex, true);
          box.append(mathEl);
          sideBody.append(box);
        }
        return;
      }
    }

    for (const step of payload.steps || []) {
      const box = el("div", undefined, "calc-step-box");
      box.append(el("div", step.title, "calc-step-title"));
      const mathEl = el("div", undefined, "calc-step-math");
      void renderLatexInto(mathEl, step.latex, true);
      box.append(mathEl);
      if (step.explanation) box.append(el("p", step.explanation, "calc-step-exp"));
      sideBody.append(box);
    }

    // Tabla dinámica de límites + comparación numérico vs simbólico + épsilon-delta
    const limLab = payload.limits_lab;
    if (limLab?.analysis) {
      const la = limLab.analysis;
      const tblBox = el("div", undefined, "calc-step-box");
      tblBox.append(el("div", "Tabla numérica de aproximación", "calc-step-title"));
      const rows = la.approach_table || [];
      if (rows.length) {
        const tbl = el("table", undefined, "calc-mini-table");
        if (la.kind === "limit_at_infinity") {
          tbl.innerHTML = "<thead><tr><th>x</th><th>f(x)</th></tr></thead><tbody></tbody>";
          const tb = tbl.querySelector("tbody");
          for (const r of rows) {
            const tr = document.createElement("tr");
            tr.append(el("td", String(r.x)), el("td", r.fx != null ? String(r.fx) : "n/d"));
            tb.append(tr);
          }
        } else {
          tbl.innerHTML = "<thead><tr><th>δ</th><th>f(a−δ)</th><th>f(a+δ)</th></tr></thead><tbody></tbody>";
          const tb = tbl.querySelector("tbody");
          for (const r of rows) {
            const tr = document.createElement("tr");
            tr.append(el("td", String(r.delta)), el("td", r.f_left != null ? String(r.f_left) : "n/d"), el("td", r.f_right != null ? String(r.f_right) : "n/d"));
            tb.append(tr);
          }
        }
        tblBox.append(tbl);
      }
      sideBody.append(tblBox);

      if (limLab.epsilon_delta) {
        const ed = limLab.epsilon_delta;
        const edBox = el("div", undefined, "calc-step-box");
        edBox.append(
          el("div", `Exploración ε–δ (${ed.all_sampled_within_epsilon ? "Muestras dentro de banda ✓" : "Fuera de banda ✕"})`, "calc-step-title"),
          el("p", `ε = ${ed.epsilon} · δ = ${ed.delta} · máx |f(x)−L| observado = ${ed.max_observed_error ?? "n/d"} (${ed.sampled_points} muestras).`, "calc-step-exp"),
          el("small", ed.formal_disclaimer, "calc-meta")
        );
        sideBody.append(edBox);
      }
    }

    // Extremos absolutos y TVM/Rolle (Optimización)
    const props = payload.properties;
    const num = payload.numeric || {};
    if (state.lab_mode === "optimization" && props?.absolute_extrema) {
      const ae = props.absolute_extrema;
      const optBox = el("div", undefined, "calc-step-box");
      optBox.append(
        el("div", `Extremos absolutos en [${ae.interval[0]}, ${ae.interval[1]}]`, "calc-step-title"),
        el("p", `Mínimo absoluto: (${ae.min?.x}, ${ae.min?.y}) [${ae.min?.source}] · Máximo absoluto: (${ae.max?.x}, ${ae.max?.y}) [${ae.max?.source}].`, "calc-step-exp")
      );
      if (num.mvt) {
        const m = num.mvt;
        optBox.append(el("p", m.hypotheses_met ? `Teorema de ${m.theorem}: pendiente media = ${m.average_slope}, puntos c = ${(m.c_points || []).map((p) => p.c).join(", ") || "ninguno"}.` : `${m.theorem}: ${m.reason}`, "calc-step-exp"));
      }
      sideBody.append(optBox);
    }

    // Convergencia secante → tangente
    if (num.secant && state.show_secant) {
      const scBox = el("div", undefined, "calc-step-box");
      scBox.append(
        el("div", "Convergencia secante → tangente", "calc-step-title"),
        el("p", `h = ${num.secant.h} · m_sec = ${num.secant.slope} · m_tan = ${num.secant.tangent_slope} · |Δm| = ${num.secant.slope_error}`, "calc-step-exp")
      );
      sideBody.append(scBox);
    }

    // Polinomios de Taylor (simple o comparados)
    if (num.taylor?.latex) {
      const tBox = el("div", undefined, "calc-step-box");
      tBox.append(el("div", `Polinomio de Taylor (orden ${num.taylor.order})`, "calc-step-title"));
      const tm = el("div", undefined, "calc-step-math");
      void renderLatexInto(tm, num.taylor.latex, true);
      tBox.append(tm);
      sideBody.append(tBox);
    }
    if ((num.taylor_comparisons || []).length) {
      const tcBox = el("div", undefined, "calc-step-box");
      tcBox.append(el("div", "Comparación de aproximaciones de Taylor", "calc-step-title"));
      for (const tc of num.taylor_comparisons) {
        tcBox.append(el("p", `Orden n=${tc.order}: error en x₀+0.5 = ${tc.error_at_x0_plus_0_5 ?? "n/d"}`, "calc-step-exp"));
      }
      sideBody.append(tcBox);
    }

    // Cinemática (Simulación)
    if (num.kinematics?.at_x0) {
      const k = num.kinematics.at_x0;
      const kBox = el("div", undefined, "calc-step-box");
      kBox.append(
        el("div", "Interpretación cinemática", "calc-step-title"),
        el("p", `t = ${k.t} s · s(t) = ${k.position_m} m · v(t) = ${k.velocity_m_s} m/s · a(t) = ${k.acceleration_m_s2} m/s²`, "calc-step-exp")
      );
      sideBody.append(kBox);
    }
  }

  function switchMode(mid) {
    animator.pause();
    state.lab_mode = mid;
    if (mid === "transformations") {
      state.transform_enabled = true;
    } else if (mid === "limits") {
      state.transform_enabled = false;
    } else if (mid === "derivatives") {
      state.transform_enabled = false;
      state.show_derivative = true;
      state.show_tangent = true;
    } else if (mid === "approximations") {
      state.transform_enabled = false;
      if (!state.taylor_order) state.taylor_order = 3;
      if (!state.taylor_orders?.length) state.taylor_orders = [1, 3, 5];
    } else if (mid === "simulation") {
      state.transform_enabled = false;
      state.physical_context = "kinematics";
    } else if (mid === "multivariable") {
      state.transform_enabled = false;
      if (!state.expr.includes("y")) {
        state.expr = "x**2 - y**2";
        exprInput.value = state.expr;
      }
    } else {
      state.transform_enabled = false;
    }
    localEval = compileSafeEvaluator(state.expr, state.var);
    ensureContextualControls();
    updateLegend();
    scheduleDraw();
    void syncSymbolicNow({ syncWs: true });
  }

  // ===== INTERACCIÓN DIRECTA SOBRE EL LIENZO (ZOOM CURSOR, PANEO, SELECCIÓN & ARRASTRE) =====
  let dragMode = null; // null | "x0" | "limL" | "limR" | "pan" | "rot3d"
  let dragStart = null;

  function clientToWorld(clientX, clientY) {
    const rect = canvas.getBoundingClientRect();
    const px = clientX - rect.left;
    const py = clientY - rect.top;
    const g = lastGeom;
    if (!g || !g.W) return { px, py, wx: 0, wy: 0, inside: false };
    const inside = px >= g.padL && px <= g.padL + g.W && py >= g.padT && py <= g.padT + g.H;
    let wx = g.xmin + ((px - g.padL) / g.W) * (g.xmax - g.xmin);
    let wy = g.ymax - ((py - g.padT) / g.H) * (g.ymax - g.ymin);
    if (snapEnabled && inside) {
      // Ajustar a puntos clave cercanos o graduación de cuadrícula
      const keyPts = [
        ...(payload?.numeric?.critical_points || []),
        ...(payload?.numeric?.inflection_points || []),
        ...(payload?.properties?.roots || []).map((r) => ({ x: r.x, y: 0 })),
      ];
      const tolX = (g.xmax - g.xmin) * 0.03;
      const near = keyPts.find((p) => Math.abs(p.x - wx) < tolX);
      if (near) {
        wx = near.x;
      } else {
        const snapStep = (g.majorX || 1) / 2;
        wx = Math.round(wx / snapStep) * snapStep;
      }
    }
    const curveY = localEval?.ok ? localEval.evalAt(wx, state.params || {}) : NaN;
    return { px, py, wx, wy, curveY, inside };
  }

  canvas.addEventListener("wheel", (e) => {
    if (payload?.mode === "multivariable_3d" || state.lab_mode === "multivariable") return;
    e.preventDefault();
    const pt = clientToWorld(e.clientX, e.clientY);
    if (!pt.inside) return;
    const factor = e.deltaY > 0 ? 1.15 : 1 / 1.15;
    const curYmin = state.ymin ?? lastGeom?.ymin ?? -5;
    const curYmax = state.ymax ?? lastGeom?.ymax ?? 5;
    const newXmin = pt.wx - (pt.wx - state.xmin) * factor;
    const newXmax = pt.wx + (state.xmax - pt.wx) * factor;
    const newYmin = pt.wy - (pt.wy - curYmin) * factor;
    const newYmax = pt.wy + (curYmax - pt.wy) * factor;
    if (newXmax - newXmin > 1e-4 && newXmax - newXmin < 1e5) {
      state.xmin = Number(newXmin.toFixed(5));
      state.xmax = Number(newXmax.toFixed(5));
      state.ymin = Number(newYmin.toFixed(5));
      state.ymax = Number(newYmax.toFixed(5));
      scheduleDraw();
      scheduleSymbolicSync(320);
    }
  }, { passive: false });

  canvas.addEventListener("pointerdown", (e) => {
    canvas.setPointerCapture(e.pointerId);
    if (payload?.mode === "multivariable_3d" || state.lab_mode === "multivariable") {
      dragMode = "rot3d";
      dragStart = { x: e.clientX, y: e.clientY, yaw: rot3D.yaw, pitch: rot3D.pitch };
      return;
    }
    const pt = clientToWorld(e.clientX, e.clientY);
    if (!pt.inside) return;
    const g = lastGeom;
    const toX = (x) => g.padL + ((x - g.xmin) / Math.max(1e-9, g.xmax - g.xmin)) * g.W;
    const toY = (y) => g.padT + (1 - (y - g.ymin) / Math.max(1e-9, g.ymax - g.ymin)) * g.H;

    // Detectar agarre directo sobre marcadores o sobre la curva
    if (state.lab_mode === "limits" && Number.isFinite(Number(state.limit_point))) {
      const a = Number(state.limit_point);
      const xl = a - state.limit_delta_left, xr = a + state.limit_delta_right;
      if (Math.abs(pt.px - toX(xl)) < 18) { dragMode = "limL"; isDraggingControl = true; return; }
      if (Math.abs(pt.px - toX(xr)) < 18) { dragMode = "limR"; isDraggingControl = true; return; }
    } else {
      const y0 = localEval?.ok ? localEval.evalAt(state.x0, state.params || {}) : payload?.numeric?.f_x0;
      const distX0 = Number.isFinite(y0) ? Math.hypot(pt.px - toX(state.x0), pt.py - toY(y0)) : 999;
      const distCurve = Number.isFinite(pt.curveY) ? Math.abs(pt.py - toY(pt.curveY)) : 999;
      if (distX0 < 20 || distCurve < 16) {
        dragMode = "x0";
        isDraggingControl = true;
        state.x0 = Number(pt.wx.toFixed(4));
        syncSliderValuesFromState();
        scheduleDraw();
        return;
      }
    }

    // Paneo libre al arrastrar el fondo (si solo fue un clic < 5 px, selecciona el punto x0 directamente!)
    dragMode = "pan";
    isDraggingControl = true;
    dragStart = {
      x: e.clientX,
      y: e.clientY,
      wx: pt.wx,
      moved: false,
      xmin: state.xmin,
      xmax: state.xmax,
      ymin: state.ymin ?? g.ymin,
      ymax: state.ymax ?? g.ymax,
    };
  });

  canvas.addEventListener("pointermove", (e) => {
    if (dragMode === "rot3d" && dragStart) {
      rot3D.yaw = dragStart.yaw + (e.clientX - dragStart.x) * 0.01;
      rot3D.pitch = Math.max(0.15, Math.min(1.4, dragStart.pitch + (e.clientY - dragStart.y) * 0.008));
      scheduleDraw();
      return;
    }
    const pt = clientToWorld(e.clientX, e.clientY);
    pointer = pt;
    if (dragMode === "x0") {
      state.x0 = Number(pt.wx.toFixed(4));
      syncSliderValuesFromState();
      scheduleDraw();
      return;
    }
    if (dragMode === "limL") {
      const a = Number(state.limit_point);
      state.limit_delta_left = Math.max(0.0005, Math.min(3.5, a - pt.wx));
      syncSliderValuesFromState();
      scheduleDraw();
      return;
    }
    if (dragMode === "limR") {
      const a = Number(state.limit_point);
      state.limit_delta_right = Math.max(0.0005, Math.min(3.5, pt.wx - a));
      syncSliderValuesFromState();
      scheduleDraw();
      return;
    }
    if (dragMode === "pan" && dragStart && lastGeom?.W) {
      if (Math.hypot(e.clientX - dragStart.x, e.clientY - dragStart.y) >= 5) dragStart.moved = true;
      if (!dragStart.moved) return;
      const dxWorld = ((e.clientX - dragStart.x) / lastGeom.W) * (dragStart.xmax - dragStart.xmin);
      const dyWorld = ((e.clientY - dragStart.y) / lastGeom.H) * (dragStart.ymax - dragStart.ymin);
      state.xmin = Number((dragStart.xmin - dxWorld).toFixed(4));
      state.xmax = Number((dragStart.xmax - dxWorld).toFixed(4));
      state.ymin = Number((dragStart.ymin + dyWorld).toFixed(4));
      state.ymax = Number((dragStart.ymax + dyWorld).toFixed(4));
      syncSliderValuesFromState();
      scheduleDraw();
      return;
    }
    scheduleDraw();
  });

  const endCanvasDrag = () => {
    if (!dragMode) return;
    const was = dragMode;
    const startSnap = dragStart;
    dragMode = null;
    dragStart = null;
    isDraggingControl = false;
    // Si fue un clic limpio en la gráfica (sin arrastrar), seleccionar ese punto x0 de inmediato
    if (was === "pan" && startSnap && !startSnap.moved && state.lab_mode !== "limits") {
      state.x0 = Number(startSnap.wx.toFixed(4));
      syncSliderValuesFromState();
      scheduleDraw();
    }
    if (was !== "rot3d") void syncSymbolicNow({ syncWs: true });
  };
  canvas.addEventListener("pointerup", endCanvasDrag);
  canvas.addEventListener("pointercancel", endCanvasDrag);
  canvas.addEventListener("pointerleave", () => {
    pointer = { inside: false, wx: 0, wy: 0, curveY: NaN };
    if (!dragMode) scheduleDraw();
  });

  // ===== SEPARADOR AJUSTABLE ENTRE GRÁFICA Y PANEL LATERAL =====
  let splitDragging = false;
  splitter.addEventListener("pointerdown", (e) => {
    splitDragging = true;
    splitter.setPointerCapture(e.pointerId);
  });
  splitter.addEventListener("pointermove", (e) => {
    if (!splitDragging) return;
    const rect = splitWrap.getBoundingClientRect();
    const r = (e.clientX - rect.left) / Math.max(300, rect.width);
    splitRatio = Math.max(0.55, Math.min(0.84, r));
    applyLayoutSplit();
  });
  splitter.addEventListener("pointerup", () => { splitDragging = false; });

  // ===== BOTONES DE BARRA SUPERIOR =====
  exprForm.onsubmit = (e) => {
    e.preventDefault();
    animator.pause();
    const nextExpr = exprInput.value.trim();
    if (!nextExpr) return;
    if (activeDomain !== "differential" && activeDomain !== "multivariable") {
      selectDomain(nextExpr.includes("y") ? "multivariable" : "differential");
    }
    state.expr = nextExpr;
    state.ymin = null;
    state.ymax = null;
    localEval = compileSafeEvaluator(state.expr, state.var);
    scheduleDraw();
    void syncSymbolicNow({ syncWs: true });
  };
  snapBtn.onclick = () => {
    snapEnabled = !snapEnabled;
    snapBtn.textContent = snapEnabled ? "Snap ✓" : "Snap";
    snapBtn.classList.toggle("active", snapEnabled);
    scheduleDraw();
  };
  resetViewBtn.onclick = () => {
    state.xmin = -5; state.xmax = 5; state.ymin = null; state.ymax = null;
    rot3D = { yaw: 0.72, pitch: 0.56 };
    syncSliderValuesFromState();
    void syncSymbolicNow({ syncWs: true });
  };
  toggleSideBtn.onclick = () => {
    sidebarCollapsed = !sidebarCollapsed;
    applyLayoutSplit();
  };
  fsBtn.onclick = () => {
    if (document.fullscreenElement) {
      document.exitFullscreen?.();
      wb.classList.remove("calc-expanded");
    } else {
      wb.requestFullscreen?.().catch(() => {
        wb.classList.toggle("calc-expanded");
        scheduleDraw();
      });
    }
  };
  const onFsChange = () => {
    fsBtn.classList.toggle("active", Boolean(document.fullscreenElement || wb.classList.contains("calc-expanded")));
    setTimeout(scheduleDraw, 60);
  };
  document.addEventListener("fullscreenchange", onFsChange);

  const ro = new ResizeObserver(() => scheduleDraw());
  ro.observe(canvasWrap);

  // Arranque inicial (restaurando dominio activo persistente, p.ej. Math Studio tras volver de otra pestaña)
  applyLayoutSplit();
  ensureContextualControls();
  updateLegend();
  syncTeachingUi();
  if (activeDomain === "math_studio" || activeDomain === "sim3d") {
    selectDomain(activeDomain);
  } else if (payload) {
    updateSidebar();
    scheduleDraw();
    if (payload?.state?.animation?.active) {
      animDrawerOpen = true;
      animBarMount.hidden = false;
      animator.configure(payload.state.animation);
      animator.play();
      updateAnimBarState();
    }
  } else {
    void syncSymbolicNow({ syncWs: false });
  }

  return {
    syncTeachingUi,
    selectDomain: (domId) => {
      selectDomain(domId);
      try { onDomainChange?.(domId); } catch {}
    },
    getActiveDomain: () => activeDomain,
    nudgeX0(deltaNorm = 0) {
      const span = Math.max(0.5, (state.xmax ?? 5) - (state.xmin ?? -5));
      const next = Math.max(state.xmin ?? -5, Math.min(state.xmax ?? 5, Number(state.x0 || 0) + Number(deltaNorm || 0) * span * 0.25));
      state.x0 = Number(next.toFixed(4));
      syncSliderValuesFromState();
      scheduleDraw();
      return state.x0;
    },
    panDomain(dxNorm = 0, dyNorm = 0) {
      const spanX = Math.max(0.5, (state.xmax ?? 5) - (state.xmin ?? -5));
      const shiftX = -Number(dxNorm || 0) * spanX * 0.22;
      state.xmin = Number(((state.xmin ?? -5) + shiftX).toFixed(4));
      state.xmax = Number(((state.xmax ?? 5) + shiftX).toFixed(4));
      if (state.ymin != null && state.ymax != null && Math.abs(dyNorm) > 1e-4) {
        const spanY = Math.max(0.5, state.ymax - state.ymin);
        const shiftY = Number(dyNorm || 0) * spanY * 0.22;
        state.ymin = Number((state.ymin + shiftY).toFixed(4));
        state.ymax = Number((state.ymax + shiftY).toFixed(4));
      }
      syncSliderValuesFromState();
      scheduleDraw();
      return true;
    },
    togglePlayPause() {
      if (activeDomain === "math_studio" && mathStudioCtrl) {
        const st = mathStudioCtrl.getState?.();
        mathStudioCtrl.playback?.(st?.playing ? "pause" : "play");
        return !st?.playing;
      }
      if (animator?.isPlaying?.()) {
        animator.pause();
        updateAnimBarState();
        return false;
      }
      animator?.play?.();
      updateAnimBarState();
      return true;
    },
    getSim3DSlot: () => sim3DSlot,
    getSim3DCtrl: () => sim3DCtrl,
    openSim3D() {
      selectDomain("sim3d");
      return sim3DCtrl;
    },
    getMathStudioCtrl: () => mathStudioCtrl,
    openMathStudio(scenePayload = null, opts = {}) {
      selectDomain("math_studio");
      if (scenePayload && mathStudioCtrl) {
        mathStudioCtrl.openScenePayload(scenePayload, opts);
      }
      return mathStudioCtrl;
    },
    toggleOverlay(field, value) {
      if (activeDomain !== "differential" && activeDomain !== "multivariable") {
        selectDomain("differential");
      }
      if (field && field in state) {
        state[field] = Boolean(value);
        ensureContextualControls();
        updateLegend();
        scheduleDraw();
        void syncSymbolicNow({ syncWs: true });
        return true;
      }
      return false;
    },
    zoomRelative(factor = 0.7) {
      const f = Number(factor) || 0.7;
      const cx = (state.xmin + state.xmax) * 0.5;
      const half = Math.max(0.25, Math.min(200, (state.xmax - state.xmin) * 0.5 * f));
      state.xmin = Number((cx - half).toFixed(4));
      state.xmax = Number((cx + half).toFixed(4));
      if (state.ymin != null && state.ymax != null) {
        const cy = (state.ymin + state.ymax) * 0.5;
        const hy = Math.max(0.25, (state.ymax - state.ymin) * 0.5 * f);
        state.ymin = Number((cy - hy).toFixed(4));
        state.ymax = Number((cy + hy).toFixed(4));
      }
      syncSliderValuesFromState();
      scheduleDraw();
      void syncSymbolicNow({ syncWs: true });
      return true;
    },
    resetView() {
      resetViewBtn.click();
      return true;
    },
    pauseAllAnimations() {
      animator.pause();
      updateAnimBarState();
      mathStudioCtrl?.pauseAll?.();
    },
    suspendHeavy() {
      sim3DCtrl?.setActive?.(false);
    },
    updatePayload(nextPayload) {
      if (!nextPayload || typeof nextPayload !== "object") return;
      payload = nextPayload;
      if (nextPayload.state) {
        const exprChanged = nextPayload.state.expr && nextPayload.state.expr !== state.expr;
        const prevDomain = { xmin: state.xmin, xmax: state.xmax, ymin: state.ymin, ymax: state.ymax };
        state = { ...state, ...nextPayload.state };
        // No reiniciar zoom/escala si la expresión es la misma y el servidor no solicitó explícitamente otro dominio
        if (!exprChanged && nextPayload.state.xmin === -5 && nextPayload.state.xmax === 5 && (prevDomain.xmin !== -5 || prevDomain.xmax !== 5)) {
          state.xmin = prevDomain.xmin;
          state.xmax = prevDomain.xmax;
          state.ymin = prevDomain.ymin;
          state.ymax = prevDomain.ymax;
        }
        if (state.ymin == null && nextPayload.plot_data?.ymin != null) state.ymin = nextPayload.plot_data.ymin;
        if (state.ymax == null && nextPayload.plot_data?.ymax != null) state.ymax = nextPayload.plot_data.ymax;
        exprInput.value = state.expr || exprInput.value;
        localEval = compileSafeEvaluator(state.expr, state.var);
        auxEval = compileSafeEvaluator(state.transform_aux_expr, state.var);
      }
      if (activeDomain !== "differential" && activeDomain !== "multivariable") {
        selectDomain(state.lab_mode === "multivariable" ? "multivariable" : "differential");
      }
      ensureContextualControls();
      syncSliderValuesFromState();
      updateLegend();
      updateSidebar();
      scheduleDraw();
      if (nextPayload?.state?.animation?.active) {
        animDrawerOpen = true;
        animBarMount.hidden = false;
        animator.configure(nextPayload.state.animation);
        animator.play();
        updateAnimBarState();
      } else if (animator.active && nextPayload?.state?.animation && !nextPayload.state.animation.active) {
        animator.pause();
        updateAnimBarState();
      }
    },
    destroy() {
      animator.destroy();
      // Preservar la instancia 3D compartida al cambiar de pestaña; solo desacoplar si aún reside en sim3DSlot
      try {
        sim3DCtrl?.detachFrom?.(sim3DSlot);
        const rEl = sim3DCtrl?.getRootElement?.();
        if (rEl && rEl.parentElement === sim3DSlot) rEl.remove();
      } catch {}
      try { mathStudioCtrl?.destroy?.(); } catch {}
      sim3DCtrl = null;
      mathStudioCtrl = null;
      clearTimeout(symDebounce);
      if (inflightCtrl) inflightCtrl.abort();
      ro.disconnect();
      document.removeEventListener("fullscreenchange", onFsChange);
    },
  };
}
