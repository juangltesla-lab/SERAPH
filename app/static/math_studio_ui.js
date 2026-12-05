/**
 * SERAPH Math Studio — Interfaz Interactiva de Escenas Matemáticas (Secciones 5, 6 y 7).
 *
 * - Soporta el catálogo completo de 11 niveles (honesto: distingue implementadas vs pendientes).
 * - Renderizado vectorial SVG de alto contraste a 60 FPS para Niveles 1–4 + Pitágoras + Balanza.
 * - Sliders paramétricos en tiempo real (cero llamadas al LLM durante el arrastre).
 * - Controles obligatorios: Anterior, Siguiente, Reproducir, Pausar, Reiniciar, Pantalla completa
 *   y Modo Presentación sin información técnica innecesaria.
 * - Sincronizado bidireccionalmente con FastCommandRouter y herramientas del asistente.
 */
import { appendSafeMathML } from "./markdown_math.js";

function el(tag, text, cls) {
  const n = document.createElement(tag);
  if (text !== undefined) n.textContent = text;
  if (cls) n.className = cls;
  return n;
}

function svgEl(tag, attrs = {}, text) {
  const n = document.createElementNS("http://www.w3.org/2000/svg", tag);
  for (const [k, v] of Object.entries(attrs)) {
    if (v !== undefined && v !== null) n.setAttribute(k, String(v));
  }
  if (text !== undefined) n.textContent = String(text);
  return n;
}

const _mathCache = new Map();
async function renderLatex(node, latex, block = false) {
  if (!node) return;
  if (!latex) {
    node.replaceChildren();
    return;
  }
  const key = `${block ? "B" : "I"}:${latex}`;
  if (node.dataset.lastLatex === key) return;
  node.dataset.lastLatex = key;
  if (_mathCache.has(key)) {
    node.replaceChildren();
    appendSafeMathML(node, _mathCache.get(key));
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
        node.replaceChildren();
        appendSafeMathML(node, mml);
        return;
      }
    }
  } catch {}
  node.textContent = latex;
}

// =========================================================================
// RENDERIZADORES VECTORIALES DE ALTO CONTRASTE (SVG 680x390 viewBox)
// =========================================================================

function drawSceneSvg(svg, scene, stepIndex, highlightOverride = "") {
  svg.replaceChildren();
  if (!scene || !scene.visual_spec) return;
  const spec = scene.visual_spec;
  const stepObj = scene.steps?.[stepIndex] || scene.steps?.[0] || {};
  const stage = stepObj.visual_state?.stage ?? stepIndex;
  const hiSet = new Set(stepObj.highlight_ids || []);
  if (highlightOverride) hiSet.add(highlightOverride);

  // Fondo uniforme oscuro de alto contraste
  svg.append(svgEl("rect", { x: 0, y: 0, width: 680, height: 390, rx: 10, fill: "#061119" }));

  switch (spec.renderer) {
    case "number_line":
      return renderNumberLine(svg, spec, stage);
    case "fractions":
      return renderFractions(svg, spec, stage);
    case "primes_venn":
      return renderPrimesVenn(svg, spec, stage);
    case "mult_div_grid":
      return renderMultDivGrid(svg, spec, stage);
    case "percent_grid":
      return renderPercentGrid(svg, spec, stage);
    case "expr_steps":
      return renderExprSteps(svg, spec, stage);
    case "exponent_blocks":
      return renderExponentBlocks(svg, spec, stage);
    case "radical_extract":
      return renderRadicalExtract(svg, spec, stage);
    case "binomial_square":
      return renderBinomialSquare(svg, spec, stage, hiSet);
    case "binomial_cube":
      return renderBinomialCube(svg, spec, stage);
    case "diff_squares":
      return renderDiffSquares(svg, spec, stage);
    case "rational_hole":
      return renderRationalHole(svg, spec, stage);
    case "poly_box":
      return renderPolyBox(svg, spec, stage);
    case "pythagoras":
      return renderPythagoras(svg, spec, stage, hiSet);
    case "balance":
      return renderBalance(svg, spec, stage);
    default:
      svg.append(svgEl("text", { x: 340, y: 195, "text-anchor": "middle", fill: "#cbd5e1", "font-size": 18 }, scene.name || "Escena matemática"));
  }
}

function renderNumberLine(svg, spec, stage) {
  const { min, max, a, eff_delta, result, op } = spec;
  const yAxis = 225;
  const xL = 42, xR = 638;
  const mapX = (v) => xL + ((v - min) / Math.max(1, max - min)) * (xR - xL);

  // Eje principal
  svg.append(svgEl("line", { x1: xL - 10, y1: yAxis, x2: xR + 10, y2: yAxis, stroke: "#94a3b8", "stroke-width": 2.6 }));
  const stepTick = (max - min) > 20 ? 2 : 1;
  for (let v = min; v <= max; v += stepTick) {
    const x = mapX(v);
    const isZero = v === 0;
    svg.append(svgEl("line", { x1: x, y1: yAxis - (isZero ? 14 : 7), x2: x, y2: yAxis + (isZero ? 14 : 7), stroke: isZero ? "#fbbf24" : "#64748b", "stroke-width": isZero ? 3 : 1.5 }));
    svg.append(svgEl("text", { x, y: yAxis + 28, "text-anchor": "middle", fill: isZero ? "#fbbf24" : "#cbd5e1", "font-size": isZero ? 14 : 11.5, "font-weight": isZero ? "700" : "500" }, v));
  }
  svg.append(svgEl("circle", { cx: mapX(0), cy: yAxis, r: 6, fill: "#fbbf24" }));
  svg.append(svgEl("text", { x: mapX(0), y: yAxis + 48, "text-anchor": "middle", fill: "#fbbf24", "font-size": 12 }, "Origen (0)"));

  if (stage >= 1) {
    const x0 = mapX(0), xA = mapX(a);
    const midX = (x0 + xA) / 2;
    svg.append(svgEl("path", { d: `M ${x0} ${yAxis - 10} Q ${midX} ${yAxis - 82} ${xA} ${yAxis - 12}`, fill: "none", stroke: "#38bdf8", "stroke-width": 3.5 }));
    svg.append(svgEl("circle", { cx: xA, cy: yAxis, r: 7.5, fill: "#38bdf8", stroke: "#ecfeff", "stroke-width": 2 }));
    svg.append(svgEl("text", { x: midX, y: yAxis - 56, "text-anchor": "middle", fill: "#7dd3fc", "font-size": 15, "font-weight": "700" }, `${a >= 0 ? "+" : ""}${a}`));
  }

  if (stage >= 2 && op !== "abs") {
    const xA = mapX(a), xRes = mapX(result);
    const midX = (xA + xRes) / 2;
    const arcY = yAxis - 132;
    svg.append(svgEl("path", { d: `M ${xA} ${yAxis - 12} Q ${midX} ${arcY} ${xRes} ${yAxis - 12}`, fill: "none", stroke: "#34d399", "stroke-width": 3.5, "stroke-dasharray": "7 4" }));
    svg.append(svgEl("circle", { cx: xRes, cy: yAxis, r: 9, fill: "#34d399", stroke: "#ecfdf5", "stroke-width": 2.2 }));
    svg.append(svgEl("text", { x: midX, y: arcY + 18, "text-anchor": "middle", fill: "#6ee7b7", "font-size": 15, "font-weight": "700" }, `${eff_delta >= 0 ? "+" : ""}${eff_delta}`));
  }

  if (stage >= 3 || (stage >= 2 && op === "abs")) {
    const x0 = mapX(0), xEnd = mapX(op === "abs" ? a : result);
    const yBr = yAxis + 76;
    svg.append(svgEl("line", { x1: x0, y1: yBr, x2: xEnd, y2: yBr, stroke: "#f59e0b", "stroke-width": 3 }));
    svg.append(svgEl("line", { x1: x0, y1: yBr - 8, x2: x0, y2: yBr + 8, stroke: "#f59e0b", "stroke-width": 2.4 }));
    svg.append(svgEl("line", { x1: xEnd, y1: yBr - 8, x2: xEnd, y2: yBr + 8, stroke: "#f59e0b", "stroke-width": 2.4 }));
    svg.append(svgEl("text", { x: (x0 + xEnd) / 2, y: yBr + 24, "text-anchor": "middle", fill: "#fde68a", "font-size": 14, "font-weight": "700" }, `Distancia al origen: |${op === "abs" ? a : result}| = ${Math.abs(op === "abs" ? a : result)}`));
  }
}

function renderFractions(svg, spec, stage) {
  const { n1, d1, n2, d2, lcm, eq1, eq2, raw_num, res_num, res_den, op } = spec;
  const barX = 110, barW = 460, barH = 54;

  function drawBar(y, num, den, color, label, subDen = 0) {
    svg.append(svgEl("text", { x: 24, y: y + 34, fill: "#e2e8f0", "font-size": 16, "font-weight": "700" }, label));
    const maxUnits = Math.max(1, Math.ceil(Math.max(num, 1) / den));
    const unitW = barW / maxUnits;
    const cellW = unitW / den;
    for (let i = 0; i < den * maxUnits; i++) {
      const filled = i < num;
      svg.append(svgEl("rect", {
        x: barX + i * cellW, y, width: Math.max(2, cellW - 1.5), height: barH, rx: 3,
        fill: filled ? color : "rgba(30,41,59,0.7)", stroke: "#94a3b8", "stroke-width": 1.4,
      }));
    }
    if (subDen > den && subDen % den === 0) {
      const subW = unitW / subDen;
      for (let j = 1; j < subDen * maxUnits; j++) {
        svg.append(svgEl("line", {
          x1: barX + j * subW, y1: y, x2: barX + j * subW, y2: y + barH,
          stroke: "#fbbf24", "stroke-width": 1.6, "stroke-dasharray": "4 3",
        }));
      }
    }
  }

  const showCommon = stage >= 1 && (op === "add" || op === "sub");
  const showEq = stage >= 2 && (op === "add" || op === "sub");

  drawBar(38, showEq ? eq1 : n1, showEq ? lcm : d1, "#0ea5e9", showEq ? `${eq1}/${lcm}` : `${n1}/${d1}`, showCommon && !showEq ? lcm : 0);
  drawBar(128, showEq ? eq2 : n2, showEq ? lcm : d2, "#f59e0b", showEq ? `${eq2}/${lcm}` : `${n2}/${d2}`, showCommon && !showEq ? lcm : 0);

  if (showCommon) {
    svg.append(svgEl("text", { x: 340, y: 215, "text-anchor": "middle", fill: "#fde68a", "font-size": 14, "font-weight": "600" }, `Denominador común: mcm(${d1}, ${d2}) = ${lcm}  ·  ${n1}/${d1} = ${eq1}/${lcm}  y  ${n2}/${d2} = ${eq2}/${lcm}`));
  }

  if (stage >= 3) {
    const finalNum = Math.max(0, raw_num);
    const finalDen = (op === "add" || op === "sub") ? lcm : res_den;
    drawBar(244, (op === "add" || op === "sub") ? finalNum : Math.max(0, res_num), finalDen, "#10b981", `${res_num}/${res_den}`);
    svg.append(svgEl("text", { x: 340, y: 334, "text-anchor": "middle", fill: "#6ee7b7", "font-size": 18, "font-weight": "700" },
      `Resultado exacto: ${res_num}/${res_den}  ≈  ${spec.decimal}`
    ));
  }
}

function renderPrimesVenn(svg, spec, stage) {
  const { a, b, factors_a, factors_b, gcd, lcm } = spec;
  const cx1 = 250, cx2 = 430, cy = 195, r = 128;
  svg.append(svgEl("circle", { cx: cx1, cy, r, fill: "rgba(14,165,233,0.18)", stroke: "#38bdf8", "stroke-width": 2.8 }));
  svg.append(svgEl("circle", { cx: cx2, cy, r, fill: "rgba(245,158,11,0.18)", stroke: "#fbbf24", "stroke-width": 2.8 }));
  svg.append(svgEl("text", { x: cx1 - 45, y: 52, "text-anchor": "middle", fill: "#7dd3fc", "font-size": 17, "font-weight": "700" }, `a = ${a}`));
  svg.append(svgEl("text", { x: cx2 + 45, y: 52, "text-anchor": "middle", fill: "#fde68a", "font-size": 17, "font-weight": "700" }, `b = ${b}`));

  const strA = Object.entries(factors_a).map(([p, e]) => (e > 1 ? `${p}^${e}` : p)).join(" · ");
  const strB = Object.entries(factors_b).map(([p, e]) => (e > 1 ? `${p}^${e}` : p)).join(" · ");
  svg.append(svgEl("text", { x: cx1 - 42, y: cy, "text-anchor": "middle", fill: "#e0f2fe", "font-size": 16, "font-weight": "600" }, strA));
  if (stage >= 1) {
    svg.append(svgEl("text", { x: cx2 + 42, y: cy, "text-anchor": "middle", fill: "#fef3c7", "font-size": 16, "font-weight": "600" }, strB));
  }
  if (stage >= 2) {
    svg.append(svgEl("rect", { x: 295, y: cy - 32, width: 90, height: 64, rx: 10, fill: "rgba(16,185,129,0.28)", stroke: "#34d399", "stroke-width": 2 }));
    svg.append(svgEl("text", { x: 340, y: cy - 6, "text-anchor": "middle", fill: "#a7f3d0", "font-size": 12, "font-weight": "700" }, "MCD"));
    svg.append(svgEl("text", { x: 340, y: cy + 20, "text-anchor": "middle", fill: "#ffffff", "font-size": 21, "font-weight": "700" }, gcd));
  }
  if (stage >= 3) {
    svg.append(svgEl("text", { x: 340, y: 356, "text-anchor": "middle", fill: "#fde68a", "font-size": 18, "font-weight": "700" }, `MCM(${a}, ${b}) = ${lcm}   ·   MCD × MCM = ${gcd * lcm} = ${a} × ${b}`));
  }
}

function renderMultDivGrid(svg, spec, stage) {
  const { a, b, prod, divisor, quotient, remainder } = spec;
  const cols = stage === 1 ? a : b;
  const rows = stage === 1 ? b : a;
  const cell = Math.min(36, Math.floor(460 / Math.max(1, cols)), Math.floor(250 / Math.max(1, rows)));
  const startX = (680 - cols * cell) / 2;
  const startY = 58;
  const palette = ["#0ea5e9", "#10b981", "#f59e0b", "#a855f7", "#ec4899", "#14b8a6", "#6366f1"];

  let idx = 0;
  for (let r = 0; r < rows; r++) {
    for (let c = 0; c < cols; c++) {
      let fill = "#0ea5e9";
      if (stage >= 2) {
        const grp = Math.floor(idx / divisor);
        fill = grp < quotient ? palette[grp % palette.length] : "#ef4444";
      }
      svg.append(svgEl("rect", {
        x: startX + c * cell + 2, y: startY + r * cell + 2, width: cell - 4, height: cell - 4, rx: 5,
        fill, stroke: "#e2e8f0", "stroke-width": 1.2, "fill-opacity": 0.82,
      }));
      idx++;
    }
  }
  const msg = stage >= 2
    ? `${prod} ÷ ${divisor} = ${quotient} grupos completos + residuo ${remainder} (rojo)`
    : `${rows} × ${cols} = ${prod} unidades cuadradas`;
  svg.append(svgEl("text", { x: 340, y: 354, "text-anchor": "middle", fill: "#e2e8f0", "font-size": 17, "font-weight": "700" }, msg));
}

function renderPercentGrid(svg, spec, stage) {
  const { part, whole, pct, decimal } = spec;
  const filled = Math.round(pct);
  const cell = 24, startX = 110, startY = 52;
  for (let i = 0; i < 100; i++) {
    const r = Math.floor(i / 10), c = i % 10;
    svg.append(svgEl("rect", {
      x: startX + c * cell, y: startY + r * cell, width: cell - 3, height: cell - 3, rx: 3,
      fill: i < filled ? "#10b981" : "#1e293b", stroke: "#475569", "stroke-width": 1,
    }));
  }
  svg.append(svgEl("text", { x: 495, y: 120, "text-anchor": "middle", fill: "#7dd3fc", "font-size": 22, "font-weight": "700" }, `${part} / ${whole}`));
  if (stage >= 1) {
    svg.append(svgEl("text", { x: 495, y: 180, "text-anchor": "middle", fill: "#fde68a", "font-size": 24, "font-weight": "700" }, `= ${decimal}`));
    svg.append(svgEl("text", { x: 495, y: 242, "text-anchor": "middle", fill: "#34d399", "font-size": 32, "font-weight": "800" }, `${pct}%`));
  }
}

function renderExprSteps(svg, spec, stage) {
  const rows = spec.rows || [];
  const startY = 34;
  const rowH = Math.min(54, Math.floor(330 / Math.max(1, rows.length)));
  rows.forEach((row, idx) => {
    if (idx > stage) return;
    const isCurrent = idx === stage;
    const y = startY + idx * rowH;
    svg.append(svgEl("rect", {
      x: 34, y, width: 612, height: rowH - 8, rx: 9,
      fill: isCurrent ? "rgba(245,158,11,0.18)" : "rgba(15,35,48,0.85)",
      stroke: isCurrent ? "#fbbf24" : "rgba(125,197,189,0.28)", "stroke-width": isCurrent ? 2.4 : 1.2,
    }));
    svg.append(svgEl("text", { x: 52, y: y + (rowH - 8) * 0.62, fill: isCurrent ? "#fef08a" : "#e2e8f0", "font-size": 16, "font-weight": isCurrent ? "700" : "500", "font-family": "monospace" }, row.expr));
    svg.append(svgEl("text", { x: 632, y: y + (rowH - 8) * 0.62, "text-anchor": "end", fill: isCurrent ? "#6ee7b7" : "#94a3b8", "font-size": 12.5 }, row.focus));
  });
}

function renderExponentBlocks(svg, spec, stage) {
  const { base, m, n, law } = spec;
  svg.append(svgEl("text", { x: 340, y: 42, "text-anchor": "middle", fill: "#fde68a", "font-size": 18, "font-weight": "700" },
    law === "quotient" ? `Cociente: ${base}^${m} ÷ ${base}^${n}  (a ≠ 0)` :
    law === "power" ? `Potencia de potencia: (${base}^${m})^${n}` :
    law === "zero_neg" ? `Exponente 0 y negativo: ${base}^0 = 1, ${base}^(-${n}) = 1/${base}^${n} (a ≠ 0)` :
    `Producto: ${base}^${m} · ${base}^${n} = ${base}^(${m}+${n})`
  ));

  const boxW = 54, boxH = 44, gap = 10;
  if (law === "product") {
    const total = m + n;
    const totalW = total * (boxW + gap) - gap;
    const sx = (680 - totalW) / 2;
    for (let i = 0; i < total; i++) {
      const isFirst = i < m;
      const x = sx + i * (boxW + gap);
      svg.append(svgEl("rect", {
        x, y: 120, width: boxW, height: boxH, rx: 8,
        fill: stage >= 1 ? "rgba(16,185,129,0.28)" : (isFirst ? "rgba(14,165,233,0.3)" : "rgba(245,158,11,0.3)"),
        stroke: stage >= 1 ? "#34d399" : (isFirst ? "#38bdf8" : "#fbbf24"), "stroke-width": 2.2,
      }));
      svg.append(svgEl("text", { x: x + boxW / 2, y: 148, "text-anchor": "middle", fill: "#fff", "font-size": 18, "font-weight": "700" }, base));
    }
    svg.append(svgEl("text", { x: 340, y: 225, "text-anchor": "middle", fill: "#7dd3fc", "font-size": 16, "font-weight": "700" },
      stage >= 1 ? `Total de factores: ${m} + ${n} = ${m + n}  ⇒  ${base}^${m + n} = ${Math.pow(base, m + n)}` : `${m} factores (azul) × ${n} factores (oro)`
    ));
  } else if (law === "quotient") {
    const topW = m * (boxW + gap) - gap;
    const botW = n * (boxW + gap) - gap;
    const sxTop = (680 - topW) / 2;
    const sxBot = (680 - botW) / 2;
    const cancelCount = Math.min(m, n);
    for (let i = 0; i < m; i++) {
      const canceled = stage >= 1 && i < cancelCount;
      svg.append(svgEl("rect", { x: sxTop + i * (boxW + gap), y: 92, width: boxW, height: boxH, rx: 8, fill: canceled ? "rgba(239,68,68,0.2)" : "rgba(14,165,233,0.3)", stroke: canceled ? "#f87171" : "#38bdf8", "stroke-width": 2 }));
      svg.append(svgEl("text", { x: sxTop + i * (boxW + gap) + boxW / 2, y: 120, "text-anchor": "middle", fill: canceled ? "#fca5a5" : "#fff", "font-size": 18, "font-weight": "700" }, base));
    }
    svg.append(svgEl("line", { x1: 120, y1: 158, x2: 560, y2: 158, stroke: "#cbd5e1", "stroke-width": 2.6 }));
    for (let i = 0; i < n; i++) {
      const canceled = stage >= 1 && i < cancelCount;
      svg.append(svgEl("rect", { x: sxBot + i * (boxW + gap), y: 178, width: boxW, height: boxH, rx: 8, fill: canceled ? "rgba(239,68,68,0.2)" : "rgba(245,158,11,0.3)", stroke: canceled ? "#f87171" : "#fbbf24", "stroke-width": 2 }));
      svg.append(svgEl("text", { x: sxBot + i * (boxW + gap) + boxW / 2, y: 206, "text-anchor": "middle", fill: canceled ? "#fca5a5" : "#fff", "font-size": 18, "font-weight": "700" }, base));
    }
    svg.append(svgEl("text", { x: 340, y: 280, "text-anchor": "middle", fill: "#6ee7b7", "font-size": 17, "font-weight": "700" }, `Resultado: ${base}^(${m} − ${n}) = ${base}^${m - n}`));
  } else if (law === "power") {
    for (let r = 0; r < n; r++) {
      const rowW = m * (boxW + gap) - gap;
      const sx = (680 - rowW) / 2;
      const y = 78 + r * 54;
      for (let c = 0; c < m; c++) {
        svg.append(svgEl("rect", { x: sx + c * (boxW + gap), y, width: boxW, height: 42, rx: 7, fill: "rgba(168,85,247,0.28)", stroke: "#c084fc", "stroke-width": 2 }));
        svg.append(svgEl("text", { x: sx + c * (boxW + gap) + boxW / 2, y: y + 27, "text-anchor": "middle", fill: "#fff", "font-size": 17, "font-weight": "700" }, base));
      }
    }
  } else {
    const exps = [3, 2, 1, 0, -1, -n];
    exps.forEach((e, i) => {
      const x = 62 + i * 96;
      const isHi = (stage === 0 && e === 0) || (stage >= 1 && e < 0);
      svg.append(svgEl("rect", { x, y: 120, width: 84, height: 86, rx: 9, fill: isHi ? "rgba(16,185,129,0.28)" : "rgba(15,35,48,0.85)", stroke: isHi ? "#34d399" : "#475569", "stroke-width": 2 }));
      svg.append(svgEl("text", { x: x + 42, y: 150, "text-anchor": "middle", fill: "#fde68a", "font-size": 16, "font-weight": "700" }, `${base}^${e}`));
      const vStr = e >= 0 ? String(Math.pow(base, e)) : `1/${Math.pow(base, -e)}`;
      svg.append(svgEl("text", { x: x + 42, y: 186, "text-anchor": "middle", fill: "#fff", "font-size": 15, "font-weight": "700" }, vStr));
    });
  }
  svg.append(svgEl("text", { x: 340, y: 356, "text-anchor": "middle", fill: "#fca5a5", "font-size": 13.5, "font-weight": "600" }, "Condición de dominio: cuando hay división, exponente 0 o negativo, la base debe cumplir a ≠ 0."));
}

function renderRadicalExtract(svg, spec, stage) {
  const { radicand, index, outside, perfect_part, inside, approx } = spec;
  const rSym = index === 3 ? "∛" : "√";
  svg.append(svgEl("rect", { x: 60, y: 40, width: 560, height: 74, rx: 12, fill: "rgba(14,165,233,0.16)", stroke: "#38bdf8", "stroke-width": 2.2 }));
  svg.append(svgEl("text", { x: 340, y: 86, "text-anchor": "middle", fill: "#e0f2fe", "font-size": 28, "font-weight": "800" }, `${rSym}(${radicand})`));

  if (stage >= 1) {
    svg.append(svgEl("rect", { x: 75, y: 148, width: 245, height: 84, rx: 12, fill: "rgba(16,185,129,0.22)", stroke: "#34d399", "stroke-width": 2.6 }));
    svg.append(svgEl("text", { x: 197, y: 180, "text-anchor": "middle", fill: "#a7f3d0", "font-size": 13, "font-weight": "700" }, index === 3 ? "CUBO PERFECTO EXTRAÍBLE" : "CUADRADO PERFECTO EXTRAÍBLE"));
    svg.append(svgEl("text", { x: 197, y: 214, "text-anchor": "middle", fill: "#fff", "font-size": 23, "font-weight": "800" }, `${rSym}(${perfect_part}) = ${rSym}(${outside}^${index})`));

    svg.append(svgEl("text", { x: 340, y: 198, "text-anchor": "middle", fill: "#fde68a", "font-size": 26, "font-weight": "700" }, "×"));

    svg.append(svgEl("rect", { x: 360, y: 148, width: 245, height: 84, rx: 12, fill: "rgba(245,158,11,0.18)", stroke: "#fbbf24", "stroke-width": 2.2 }));
    svg.append(svgEl("text", { x: 482, y: 180, "text-anchor": "middle", fill: "#fde68a", "font-size": 13, "font-weight": "700" }, "RESIDUO IRREDUCIBLE"));
    svg.append(svgEl("text", { x: 482, y: 214, "text-anchor": "middle", fill: "#fff", "font-size": 23, "font-weight": "800" }, `${rSym}(${inside})`));
  }

  if (stage >= 2) {
    const resStr = inside === 1 ? `${outside}` : (outside === 1 ? `${rSym}${radicand}` : `${outside}${rSym}${inside}`);
    svg.append(svgEl("rect", { x: 145, y: 266, width: 390, height: 82, rx: 12, fill: "rgba(16,185,129,0.28)", stroke: "#34d399", "stroke-width": 3 }));
    svg.append(svgEl("text", { x: 340, y: 312, "text-anchor": "middle", fill: "#ecfdf5", "font-size": 28, "font-weight": "800" }, `${rSym}${radicand}  =  ${resStr}`));
    if (stage >= 3) {
      svg.append(svgEl("text", { x: 340, y: 338, "text-anchor": "middle", fill: "#a7f3d0", "font-size": 13 }, `Verificado con SymPy  ≈  ${approx}`));
    }
  }
}

function renderBinomialSquare(svg, spec, stage, hiSet) {
  const { a, b, a2, ab, b2, total } = spec;
  const sidePx = 280;
  const sA = (a / (a + b)) * sidePx;
  const sB = sidePx - sA;
  const x0 = 195, y0 = 56;

  // Marco total (a+b)^2
  svg.append(svgEl("rect", { x: x0, y: y0, width: sidePx, height: sidePx, fill: "rgba(15,23,42,0.7)", stroke: "#64748b", "stroke-width": 1.6, "stroke-dasharray": "5 4" }));

  const regions = [
    { id: "square_a", minStage: 0, x: x0, y: y0, w: sA, h: sA, fill: "rgba(14,165,233,0.42)", stroke: "#38bdf8", lbl: `a² = ${a2}` },
    { id: "rectangle_ab_1", minStage: 1, x: x0 + sA, y: y0, w: sB, h: sA, fill: "rgba(245,158,11,0.40)", stroke: "#fbbf24", lbl: `ab = ${ab}` },
    { id: "rectangle_ab_2", minStage: 2, x: x0, y: y0 + sA, w: sA, h: sB, fill: "rgba(234,179,8,0.34)", stroke: "#f59e0b", lbl: `ab = ${ab}` },
    { id: "square_b", minStage: 3, x: x0 + sA, y: y0 + sA, w: sB, h: sB, fill: "rgba(168,85,247,0.45)", stroke: "#c084fc", lbl: `b² = ${b2}` },
  ];

  for (const r of regions) {
    if (stage < r.minStage) continue;
    const isHi = hiSet.has(r.id);
    svg.append(svgEl("rect", {
      x: r.x + 1, y: r.y + 1, width: Math.max(4, r.w - 2), height: Math.max(4, r.h - 2), rx: 4,
      fill: r.fill, stroke: isHi ? "#ffffff" : r.stroke, "stroke-width": isHi ? 3.2 : 2,
    }));
    if (r.w > 42 && r.h > 26) {
      svg.append(svgEl("text", { x: r.x + r.w / 2, y: r.y + r.h / 2 + 5, "text-anchor": "middle", fill: "#fff", "font-size": r.w < 75 ? 12 : 16, "font-weight": "700" }, r.lbl));
    }
  }

  // Cotas de lados a y b
  svg.append(svgEl("text", { x: x0 + sA / 2, y: y0 - 14, "text-anchor": "middle", fill: "#7dd3fc", "font-size": 15, "font-weight": "700" }, `a = ${a}`));
  svg.append(svgEl("text", { x: x0 + sA + sB / 2, y: y0 - 14, "text-anchor": "middle", fill: "#d8b4fe", "font-size": 15, "font-weight": "700" }, `b = ${b}`));
  svg.append(svgEl("text", { x: x0 - 18, y: y0 + sA / 2 + 5, "text-anchor": "end", fill: "#7dd3fc", "font-size": 15, "font-weight": "700" }, `a = ${a}`));
  svg.append(svgEl("text", { x: x0 - 18, y: y0 + sA + sB / 2 + 5, "text-anchor": "end", fill: "#d8b4fe", "font-size": 15, "font-weight": "700" }, `b = ${b}`));

  svg.append(svgEl("text", { x: 340, y: 370, "text-anchor": "middle", fill: "#6ee7b7", "font-size": 16, "font-weight": "700" },
    stage >= 4
      ? `(${a} + ${b})² = ${a2} + 2(${ab}) + ${b2} = ${total}`
      : `Área parcial visible · Total (a+b)² = ${total}`
  ));
}

function renderBinomialCube(svg, spec, stage) {
  const { a, b, a3, a2b, ab2, b3, total } = spec;
  // Vista isométrica esquemática de los 4 grupos de volumen
  const cards = [
    { min: 0, x: 42, y: 80, w: 140, h: 170, fill: "rgba(14,165,233,0.34)", stroke: "#38bdf8", title: "1 × a³", val: a3 },
    { min: 1, x: 196, y: 80, w: 140, h: 170, fill: "rgba(245,158,11,0.32)", stroke: "#fbbf24", title: "3 × a²b", val: Number((3 * a2b).toFixed(2)) },
    { min: 2, x: 350, y: 80, w: 140, h: 170, fill: "rgba(16,185,129,0.32)", stroke: "#34d399", title: "3 × ab²", val: Number((3 * ab2).toFixed(2)) },
    { min: 3, x: 504, y: 80, w: 134, h: 170, fill: "rgba(168,85,247,0.35)", stroke: "#c084fc", title: "1 × b³", val: b3 },
  ];
  for (const c of cards) {
    if (stage < c.min) continue;
    svg.append(svgEl("rect", { x: c.x, y: c.y, width: c.w, height: c.h, rx: 12, fill: c.fill, stroke: c.stroke, "stroke-width": 2.4 }));
    svg.append(svgEl("text", { x: c.x + c.w / 2, y: c.y + 62, "text-anchor": "middle", fill: "#fff", "font-size": 20, "font-weight": "800" }, c.title));
    svg.append(svgEl("text", { x: c.x + c.w / 2, y: c.y + 115, "text-anchor": "middle", fill: "#fef08a", "font-size": 22, "font-weight": "700" }, `= ${c.val}`));
  }
  svg.append(svgEl("text", { x: 340, y: 315, "text-anchor": "middle", fill: "#e2e8f0", "font-size": 17, "font-weight": "700" }, `(a + b)³ = (${a} + ${b})³ = ${total}  (8 bloques volumétricos)`));
}

function renderDiffSquares(svg, spec, stage) {
  const { a, b, diff } = spec;
  const s = 235;
  const sB = (b / a) * s;
  const sAmB = s - sB;
  const x0 = 160, y0 = 60;

  if (stage < 2) {
    // Rectángulo superior a × (a - b) + inferior (a - b) × b + esquina b × b
    svg.append(svgEl("rect", { x: x0, y: y0, width: s, height: sAmB, fill: "rgba(14,165,233,0.4)", stroke: "#38bdf8", "stroke-width": 2 }));
    svg.append(svgEl("rect", { x: x0, y: y0 + sAmB, width: sAmB, height: sB, fill: "rgba(16,185,129,0.4)", stroke: "#34d399", "stroke-width": 2 }));
    svg.append(svgEl("rect", {
      x: x0 + sAmB, y: y0 + sAmB, width: sB, height: sB,
      fill: stage === 0 ? "rgba(245,158,11,0.38)" : "rgba(239,68,68,0.16)",
      stroke: stage === 0 ? "#fbbf24" : "#f87171", "stroke-width": 2, "stroke-dasharray": stage === 1 ? "5 4" : "",
    }));
    svg.append(svgEl("text", { x: x0 + sAmB + sB / 2, y: y0 + sAmB + sB / 2 + 5, "text-anchor": "middle", fill: stage === 1 ? "#fca5a5" : "#fff", "font-size": 14, "font-weight": "700" }, stage === 1 ? "−b²" : "b²"));
  } else {
    // Reordenado como rectángulo (a + b) × (a - b)
    const scale = Math.min(460 / (a + b), 210 / Math.max(0.5, a - b));
    const w1 = a * scale, w2 = b * scale, h = (a - b) * scale;
    const rx = (680 - (w1 + w2)) / 2, ry = 100;
    svg.append(svgEl("rect", { x: rx, y: ry, width: w1, height: h, fill: "rgba(14,165,233,0.42)", stroke: "#38bdf8", "stroke-width": 2.2 }));
    svg.append(svgEl("rect", { x: rx + w1, y: ry, width: w2, height: h, fill: "rgba(16,185,129,0.42)", stroke: "#34d399", "stroke-width": 2.2 }));
    svg.append(svgEl("text", { x: rx + (w1 + w2) / 2, y: ry - 14, "text-anchor": "middle", fill: "#fde68a", "font-size": 16, "font-weight": "700" }, `Ancho: a + b = ${Number((a + b).toFixed(2))}`));
    svg.append(svgEl("text", { x: rx - 14, y: ry + h / 2 + 5, "text-anchor": "end", fill: "#7dd3fc", "font-size": 15, "font-weight": "700" }, `a−b=${Number((a - b).toFixed(2))}`));
  }
  svg.append(svgEl("text", { x: 340, y: 356, "text-anchor": "middle", fill: "#6ee7b7", "font-size": 17, "font-weight": "700" }, `a² − b² = (${a} − ${b})(${a} + ${b}) = ${diff}`));
}

function renderRationalHole(svg, spec, stage) {
  const { a, hole_x, hole_y } = spec;
  const xMin = -3, xMax = a + 5, yMin = -2, yMax = hole_y + 4;
  const padL = 62, padR = 30, padT = 32, padB = 56;
  const W = 680 - padL - padR, H = 390 - padT - padB;
  const sx = (x) => padL + ((x - xMin) / (xMax - xMin)) * W;
  const sy = (y) => padT + (1 - (y - yMin) / (yMax - yMin)) * H;

  // Cuadrícula
  for (let gx = Math.ceil(xMin); gx <= Math.floor(xMax); gx++) {
    svg.append(svgEl("line", { x1: sx(gx), y1: padT, x2: sx(gx), y2: padT + H, stroke: gx === 0 ? "#cbd5e1" : "rgba(148,163,184,0.18)", "stroke-width": gx === 0 ? 2 : 1 }));
    svg.append(svgEl("text", { x: sx(gx), y: padT + H + 18, "text-anchor": "middle", fill: "#94a3b8", "font-size": 11 }, gx));
  }
  for (let gy = Math.ceil(yMin); gy <= Math.floor(yMax); gy += 2) {
    svg.append(svgEl("line", { x1: padL, y1: sy(gy), x2: padL + W, y2: sy(gy), stroke: gy === 0 ? "#cbd5e1" : "rgba(148,163,184,0.18)", "stroke-width": gy === 0 ? 2 : 1 }));
    svg.append(svgEl("text", { x: padL - 10, y: sy(gy) + 4, "text-anchor": "end", fill: "#94a3b8", "font-size": 11 }, gy));
  }

  // Línea y = x + a con interrupción visual en (a, 2a)
  svg.append(svgEl("line", { x1: sx(xMin), y1: sy(xMin + a), x2: sx(xMax), y2: sy(xMax + a), stroke: "#38bdf8", "stroke-width": 3.4 }));

  // Línea vertical punteada x = a + HUECO ABIERTO (discontinuidad removible)
  svg.append(svgEl("line", { x1: sx(hole_x), y1: padT, x2: sx(hole_x), y2: padT + H, stroke: "#f87171", "stroke-width": 1.6, "stroke-dasharray": "5 4" }));
  svg.append(svgEl("circle", { cx: sx(hole_x), cy: sy(hole_y), r: 8.5, fill: "#061119", stroke: "#f87171", "stroke-width": 3.2 }));
  svg.append(svgEl("rect", { x: sx(hole_x) + 14, y: sy(hole_y) - 20, width: 195, height: 34, rx: 7, fill: "rgba(127,29,29,0.86)", stroke: "#f87171", "stroke-width": 1.6 }));
  svg.append(svgEl("text", { x: sx(hole_x) + 22, y: sy(hole_y) + 2, fill: "#fee2e2", "font-size": 13, "font-weight": "700" }, `Hueco (${hole_x}, ${hole_y}) · x ≠ ${hole_x}`));

  const banner = stage === 0
    ? `Dominio original obligatorio: x − ${a} ≠ 0  ⇒  x ≠ ${a}`
    : stage === 1
      ? `Factorizamos: (x − ${a})(x + ${a}) / (x − ${a}) — solo se cancelan FACTORES`
      : `Simplificada: y = x + ${a}, manteniendo x ≠ ${a}`;
  svg.append(svgEl("text", { x: 340, y: 374, "text-anchor": "middle", fill: "#fde68a", "font-size": 14, "font-weight": "700" }, banner));
}

function renderPolyBox(svg, spec, stage) {
  const { p, q, b_coef, c_coef } = spec;
  const x0 = 190, y0 = 76, w = 150, h = 105;
  const cells = [
    { x: x0, y: y0, lbl: "x²", fill: "rgba(14,165,233,0.35)", stroke: "#38bdf8" },
    { x: x0 + w, y: y0, lbl: `${q >= 0 ? "+" : ""}${q}x`, fill: "rgba(245,158,11,0.35)", stroke: "#fbbf24" },
    { x: x0, y: y0 + h, lbl: `${p >= 0 ? "+" : ""}${p}x`, fill: "rgba(245,158,11,0.35)", stroke: "#fbbf24" },
    { x: x0 + w, y: y0 + h, lbl: `${c_coef >= 0 ? "+" : ""}${c_coef}`, fill: "rgba(168,85,247,0.35)", stroke: "#c084fc" },
  ];
  svg.append(svgEl("text", { x: x0 + w / 2, y: y0 - 16, "text-anchor": "middle", fill: "#7dd3fc", "font-size": 17, "font-weight": "700" }, "x"));
  svg.append(svgEl("text", { x: x0 + 1.5 * w, y: y0 - 16, "text-anchor": "middle", fill: "#fde68a", "font-size": 17, "font-weight": "700" }, `${q >= 0 ? "+" : ""}${q}`));
  svg.append(svgEl("text", { x: x0 - 20, y: y0 + h / 2 + 6, "text-anchor": "end", fill: "#7dd3fc", "font-size": 17, "font-weight": "700" }, "x"));
  svg.append(svgEl("text", { x: x0 - 20, y: y0 + 1.5 * h + 6, "text-anchor": "end", fill: "#fde68a", "font-size": 17, "font-weight": "700" }, `${p >= 0 ? "+" : ""}${p}`));

  cells.forEach((c, idx) => {
    if (stage === 0 && idx > 1) return;
    svg.append(svgEl("rect", { x: c.x + 2, y: c.y + 2, width: w - 4, height: h - 4, rx: 8, fill: c.fill, stroke: c.stroke, "stroke-width": 2.2 }));
    svg.append(svgEl("text", { x: c.x + w / 2, y: c.y + h / 2 + 8, "text-anchor": "middle", fill: "#fff", "font-size": 22, "font-weight": "800" }, c.lbl));
  });
  if (stage >= 2) {
    svg.append(svgEl("text", { x: 340, y: 342, "text-anchor": "middle", fill: "#6ee7b7", "font-size": 19, "font-weight": "800" }, `= x² ${b_coef >= 0 ? "+" : ""} ${b_coef}x ${c_coef >= 0 ? "+" : ""} ${c_coef}`));
  }
}

function renderPythagoras(svg, spec, stage) {
  const { a, b, c, a2, b2, c2 } = spec;
  const side = 270;
  const sA = (a / (a + b)) * side;
  const sB = side - sA;
  const x0 = 205, y0 = 50;

  if (stage === 0) {
    // Un solo triángulo rectángulo grande
    const tx = 210, ty = 290;
    const sc = 220 / Math.max(a, b);
    const w = b * sc, h = a * sc;
    svg.append(svgEl("polygon", { points: `${tx},${ty} ${tx + w},${ty} ${tx},${ty - h}`, fill: "rgba(56,189,248,0.32)", stroke: "#38bdf8", "stroke-width": 3 }));
    svg.append(svgEl("rect", { x: tx, y: ty - 18, width: 18, height: 18, fill: "none", stroke: "#fbbf24", "stroke-width": 2 }));
    svg.append(svgEl("text", { x: tx - 14, y: ty - h / 2, "text-anchor": "end", fill: "#7dd3fc", "font-size": 17, "font-weight": "700" }, `a = ${a}`));
    svg.append(svgEl("text", { x: tx + w / 2, y: ty + 24, "text-anchor": "middle", fill: "#6ee7b7", "font-size": 17, "font-weight": "700" }, `b = ${b}`));
    svg.append(svgEl("text", { x: tx + w / 2 + 22, y: ty - h / 2 - 8, fill: "#fde68a", "font-size": 17, "font-weight": "700" }, `c ≈ ${c}`));
    return;
  }

  // Marco cuadrado (a+b)^2
  svg.append(svgEl("rect", { x: x0, y: y0, width: side, height: side, fill: "#0b1925", stroke: "#94a3b8", "stroke-width": 2 }));

  if (stage === 1) {
    // Configuración 1: 4 triángulos en las esquinas, hueco central c^2
    svg.append(svgEl("polygon", {
      points: `${x0 + sA},${y0} ${x0 + side},${y0 + sA} ${x0 + sB},${y0 + side} ${x0},${y0 + sB}`,
      fill: "rgba(245,158,11,0.38)", stroke: "#fbbf24", "stroke-width": 2.8,
    }));
    const tris = [
      `${x0},${y0} ${x0 + sA},${y0} ${x0},${y0 + sB}`,
      `${x0 + sA},${y0} ${x0 + side},${y0} ${x0 + side},${y0 + sA}`,
      `${x0 + side},${y0 + sA} ${x0 + side},${y0 + side} ${x0 + sB},${y0 + side}`,
      `${x0},${y0 + sB} ${x0 + sB},${y0 + side} ${x0},${y0 + side}`,
    ];
    for (const pts of tris) {
      svg.append(svgEl("polygon", { points: pts, fill: "rgba(56,189,248,0.34)", stroke: "#38bdf8", "stroke-width": 2 }));
    }
    svg.append(svgEl("text", { x: x0 + side / 2, y: y0 + side / 2 + 7, "text-anchor": "middle", fill: "#fef08a", "font-size": 22, "font-weight": "800" }, `c² = ${c2}`));
  } else {
    // Configuración 2 (reordenamiento): dos rectángulos de triángulos + cuadrados a^2 y b^2
    // Cuadrado a^2 arriba-izquierda, b^2 abajo-derecha
    svg.append(svgEl("rect", { x: x0, y: y0, width: sA, height: sA, fill: stage >= 3 ? "rgba(16,185,129,0.44)" : "rgba(16,185,129,0.18)", stroke: "#34d399", "stroke-width": 2.6 }));
    svg.append(svgEl("rect", { x: x0 + sA, y: y0 + sA, width: sB, height: sB, fill: stage >= 3 ? "rgba(168,85,247,0.44)" : "rgba(168,85,247,0.18)", stroke: "#c084fc", "stroke-width": 2.6 }));
    // 2 rectángulos (4 triángulos emparejados)
    svg.append(svgEl("polygon", { points: `${x0 + sA},${y0} ${x0 + side},${y0} ${x0 + sA},${y0 + sA}`, fill: "rgba(56,189,248,0.34)", stroke: "#38bdf8", "stroke-width": 2 }));
    svg.append(svgEl("polygon", { points: `${x0 + side},${y0} ${x0 + side},${y0 + sA} ${x0 + sA},${y0 + sA}`, fill: "rgba(56,189,248,0.24)", stroke: "#38bdf8", "stroke-width": 2 }));
    svg.append(svgEl("polygon", { points: `${x0},${y0 + sA} ${x0 + sA},${y0 + sA} ${x0},${y0 + side}`, fill: "rgba(56,189,248,0.34)", stroke: "#38bdf8", "stroke-width": 2 }));
    svg.append(svgEl("polygon", { points: `${x0 + sA},${y0 + sA} ${x0 + sA},${y0 + side} ${x0},${y0 + side}`, fill: "rgba(56,189,248,0.24)", stroke: "#38bdf8", "stroke-width": 2 }));

    svg.append(svgEl("text", { x: x0 + sA / 2, y: y0 + sA / 2 + 6, "text-anchor": "middle", fill: "#ecfdf5", "font-size": 17, "font-weight": "800" }, `a² = ${a2}`));
    svg.append(svgEl("text", { x: x0 + sA + sB / 2, y: y0 + sA + sB / 2 + 6, "text-anchor": "middle", fill: "#f3e8ff", "font-size": 17, "font-weight": "800" }, `b² = ${b2}`));
  }

  svg.append(svgEl("text", { x: 340, y: 362, "text-anchor": "middle", fill: "#fde68a", "font-size": 17, "font-weight": "800" },
    stage >= 3 ? `a² + b² = ${a2} + ${b2} = ${c2} = c²` : `Marco (a+b)² · 4 triángulos de área invariante 2ab`
  ));
}

function renderBalance(svg, spec, stage) {
  const { a, b, c, rhs_after_sub, x_sol } = spec;
  // Base y viga de la balanza
  svg.append(svgEl("polygon", { points: "340,260 300,320 380,320", fill: "#334155", stroke: "#94a3b8", "stroke-width": 2 }));
  svg.append(svgEl("line", { x1: 110, y1: 252, x2: 570, y2: 252, stroke: "#fbbf24", "stroke-width": 5, "stroke-linecap": "round" }));
  svg.append(svgEl("rect", { x: 80, y: 236, width: 200, height: 14, rx: 6, fill: "#475569" }));
  svg.append(svgEl("rect", { x: 400, y: 236, width: 200, height: 14, rx: 6, fill: "#475569" }));

  const leftText = stage === 0 ? `${a}x  +  ${b}` : (stage === 1 ? `${a}x` : "x");
  const rightText = stage === 0 ? `${c}` : (stage === 1 ? `${rhs_after_sub}` : `${x_sol}`);

  svg.append(svgEl("rect", { x: 108, y: 152, width: 144, height: 74, rx: 12, fill: "rgba(14,165,233,0.32)", stroke: "#38bdf8", "stroke-width": 2.4 }));
  svg.append(svgEl("text", { x: 180, y: 198, "text-anchor": "middle", fill: "#fff", "font-size": 24, "font-weight": "800" }, leftText));

  svg.append(svgEl("rect", { x: 428, y: 152, width: 144, height: 74, rx: 12, fill: "rgba(16,185,129,0.32)", stroke: "#34d399", "stroke-width": 2.4 }));
  svg.append(svgEl("text", { x: 500, y: 198, "text-anchor": "middle", fill: "#fff", "font-size": 24, "font-weight": "800" }, rightText));

  svg.append(svgEl("text", { x: 340, y: 198, "text-anchor": "middle", fill: "#fde68a", "font-size": 28, "font-weight": "800" }, "="));
  svg.append(svgEl("text", { x: 340, y: 360, "text-anchor": "middle", fill: "#e2e8f0", "font-size": 16, "font-weight": "700" },
    stage === 0 ? `Equilibrio inicial: ${a}x + ${b} = ${c}` : stage === 1 ? `Restamos ${b} en ambos platillos: ${a}x = ${rhs_after_sub}` : `Dividimos entre ${a}: x = ${x_sol}`
  ));
}


// =========================================================================
// MONTAJE PRINCIPAL DE SERAPH MATH STUDIO
// =========================================================================

export function mountMathStudio(container, { api, onBridgeDomain, onNotice } = {}) {
  container.replaceChildren();

  let catalog = null;
  let activeScene = null;
  let currentStep = 0;
  let playing = false;
  let playTimer = 0;
  let presentationMode = false;
  let highlightOverride = "";
  let paramDebounce = 0;
  let paramSeq = 0;
  let equationVisible = true;

  const root = el("div", undefined, "ms-workbench");

  // --- Barra superior del Math Studio (Selector, Catálogo 11 Niveles, Modo presentación, Pantalla completa) ---
  const topBar = el("div", undefined, "ms-topbar");
  const sceneSelect = document.createElement("select");
  sceneSelect.id = "ms-scene-select";
  sceneSelect.className = "ms-select";
  sceneSelect.setAttribute("aria-label", "Elegir escena matemática");

  const catalogBtn = el("button", "Catálogo (11 niveles)", "calc-pill");
  catalogBtn.id = "ms-catalog-btn";
  catalogBtn.type = "button";

  const presentBtn = el("button", "Modo presentación", "calc-pill");
  presentBtn.id = "ms-presentation-btn";
  presentBtn.type = "button";

  const fsBtn = el("button", "⛶ Pantalla completa", "calc-pill");
  fsBtn.id = "ms-fullscreen-btn";
  fsBtn.type = "button";

  topBar.append(sceneSelect, catalogBtn, presentBtn, fsBtn);

  // --- Barra de expresión matemática y paso actual ---
  const eqStrip = el("div", undefined, "ms-eq-strip");
  eqStrip.id = "ms-eq-strip";
  const stepBadge = el("span", "Paso 1 / 1", "ms-step-badge");
  stepBadge.id = "ms-step-badge";
  const stepTitle = el("strong", "Cargando escena…", "ms-step-title");
  stepTitle.id = "ms-step-title";
  const eqMath = el("div", "", "ms-eq-math");
  eqMath.id = "ms-eq-math";
  eqStrip.append(stepBadge, stepTitle, eqMath);

  // --- Área central: Representación SVG + Panel lateral simbólico/explicativo ---
  const mainGrid = el("div", undefined, "ms-main-grid");
  const stageBox = el("div", undefined, "ms-stage-box");
  const svg = svgEl("svg", { viewBox: "0 0 680 390", class: "ms-svg", preserveAspectRatio: "xMidYMid meet" });
  svg.id = "ms-stage-svg";
  const briefBar = el("div", "", "ms-brief-bar");
  briefBar.id = "ms-brief-bar";
  stageBox.append(svg, briefBar);

  const sideInfo = el("aside", undefined, "ms-side-info");
  const sideExprWrap = el("div", undefined, "ms-side-block");
  sideExprWrap.append(el("span", "EXPRESIONES VERIFICADAS (SYMPY)", "ms-lbl"));
  const verifiedList = el("div", undefined, "ms-verified-list");
  verifiedList.id = "ms-verified-list";
  sideExprWrap.append(verifiedList);

  const domainWrap = el("div", undefined, "ms-side-block ms-domain-block");
  domainWrap.append(el("span", "RESTRICCIONES DE DOMINIO", "ms-lbl"));
  const domainList = el("div", undefined, "ms-domain-list");
  domainList.id = "ms-domain-list";
  domainWrap.append(domainList);

  const metaWrap = el("div", undefined, "ms-side-block ms-tech-meta");
  const metaText = el("small", "", "ms-meta-text");
  metaWrap.append(metaText);

  sideInfo.append(sideExprWrap, domainWrap, metaWrap);
  mainGrid.append(stageBox, sideInfo);

  // --- Panel catálogo desplegable (11 niveles completos con estado honesto) ---
  const catalogDrawer = el("div", undefined, "ms-catalog-drawer");
  catalogDrawer.id = "ms-catalog-drawer";
  catalogDrawer.hidden = true;

  // --- Barra inferior persistente: Controles de reproducción + Sliders paramétricos en tiempo real ---
  const bottomBar = el("div", undefined, "ms-bottom-bar");
  const playbackRow = el("div", undefined, "ms-playback-row");
  const btnPrev = el("button", "◀ Anterior", "calc-pill");
  btnPrev.id = "ms-prev-btn"; btnPrev.type = "button";
  const btnNext = el("button", "Siguiente ▶", "calc-pill");
  btnNext.id = "ms-next-btn"; btnNext.type = "button";
  const btnPlay = el("button", "▶ Reproducir", "calc-pill");
  btnPlay.id = "ms-play-btn"; btnPlay.type = "button";
  const btnPause = el("button", "⏸ Pausar", "calc-pill");
  btnPause.id = "ms-pause-btn"; btnPause.type = "button";
  const btnRestart = el("button", "↺ Reiniciar", "calc-pill");
  btnRestart.id = "ms-restart-btn"; btnRestart.type = "button";
  playbackRow.append(btnPrev, btnNext, btnPlay, btnPause, btnRestart);

  const paramsRow = el("div", undefined, "ms-params-row");
  paramsRow.id = "ms-params-row";

  bottomBar.append(playbackRow, paramsRow);

  root.append(topBar, eqStrip, mainGrid, catalogDrawer, bottomBar);
  container.append(root);

  function stopPlayTimer() {
    playing = false;
    if (playTimer) {
      clearInterval(playTimer);
      playTimer = 0;
    }
    btnPlay.classList.remove("active");
  }

  function renderStepOnly() {
    if (!activeScene) return;
    const steps = activeScene.steps || [];
    currentStep = Math.max(0, Math.min(Math.max(0, steps.length - 1), currentStep));
    const st = steps[currentStep] || {};
    stepBadge.textContent = `Paso ${currentStep + 1} / ${Math.max(1, steps.length)}`;
    stepTitle.textContent = st.title || activeScene.name;
    briefBar.textContent = st.brief || activeScene.brief_explanation || "";
    eqStrip.hidden = !equationVisible;
    if (st.equation_latex) {
      void renderLatex(eqMath, st.equation_latex, false);
    } else {
      eqMath.textContent = st.equation_plain || "";
    }
    drawSceneSvg(svg, activeScene, currentStep, highlightOverride);
    btnPrev.disabled = currentStep <= 0;
    btnNext.disabled = currentStep >= steps.length - 1;
  }

  function rebuildParamControls(scene) {
    paramsRow.replaceChildren();
    const schema = scene?.parameters_schema || [];
    const vals = scene?.parameters || {};
    if (!schema.length) {
      paramsRow.append(el("span", "Escena demostrativa paso a paso sin parámetros libres.", "ms-no-params"));
      return;
    }
    for (const p of schema) {
      const curVal = vals[p.name] ?? p.default;
      const box = el("label", undefined, "ms-param-box");
      if (p.type === "select") {
        box.append(el("span", p.label, "ms-param-lbl"));
        const sel = document.createElement("select");
        sel.className = "calc-select-sm";
        sel.dataset.paramName = p.name;
        for (const [ov, ol] of p.options || []) {
          const o = new Option(ol, ov);
          if (String(ov) === String(curVal)) o.selected = true;
          sel.append(o);
        }
        sel.onchange = () => void applyParameterChange(p.name, sel.value);
        box.append(sel);
      } else {
        const head = el("span", undefined, "ms-param-head");
        const valOut = el("strong", String(curVal));
        head.append(el("span", p.label), valOut);
        const inp = document.createElement("input");
        inp.type = "range";
        inp.className = "calc-range";
        inp.dataset.paramName = p.name;
        inp.min = String(p.min);
        inp.max = String(p.max);
        inp.step = String(p.step);
        inp.value = String(curVal);
        inp.oninput = () => {
          const num = Number(inp.value);
          valOut.textContent = String(num);
          // Actualización inmediata local 60 FPS para escenas geométricas clave antes de confirmar con SymPy
          if (activeScene?.parameters) {
            activeScene.parameters[p.name] = num;
            if (activeScene.visual_spec?.renderer === "binomial_square") {
              const a = Number(activeScene.parameters.a);
              const b = Number(activeScene.parameters.b);
              Object.assign(activeScene.visual_spec, {
                a, b, a2: Number((a * a).toFixed(3)), ab: Number((a * b).toFixed(3)),
                b2: Number((b * b).toFixed(3)), total: Number(((a + b) ** 2).toFixed(3)),
              });
              drawSceneSvg(svg, activeScene, currentStep, highlightOverride);
            } else if (activeScene.visual_spec?.renderer === "pythagoras") {
              const a = Number(activeScene.parameters.a);
              const b = Number(activeScene.parameters.b);
              Object.assign(activeScene.visual_spec, {
                a, b, c: Number(Math.hypot(a, b).toFixed(4)),
                a2: Number((a * a).toFixed(3)), b2: Number((b * b).toFixed(3)), c2: Number((a * a + b * b).toFixed(3)),
              });
              drawSceneSvg(svg, activeScene, currentStep, highlightOverride);
            }
          }
          clearTimeout(paramDebounce);
          paramDebounce = setTimeout(() => void applyParameterChange(p.name, num), 90);
        };
        box.append(head, inp);
      }
      paramsRow.append(box);
    }
  }

  function renderSidePanels(scene) {
    verifiedList.replaceChildren();
    for (const ex of scene.verified_expressions || []) {
      const row = el("div", undefined, "ms-ver-item");
      row.append(el("small", ex.label, "ms-ver-lbl"));
      const m = el("div", "", "ms-ver-math");
      void renderLatex(m, ex.latex, false);
      row.append(m);
      verifiedList.append(row);
    }
    domainList.replaceChildren();
    for (const r of scene.domain_restrictions || []) {
      domainList.append(el("p", r, "ms-domain-line"));
    }
    metaText.textContent = `${scene.level_title || ""} · ${scene.educational_level || ""} · Prerrequisitos: ${(scene.prerequisites || []).join(", ") || "Ninguno"}`;
  }

  function applyBuiltScene(scene, { preserveParamsDom = false } = {}) {
    if (!scene || !scene.ok) return;
    if (scene.bridge_domain && onBridgeDomain) {
      onBridgeDomain(scene.bridge_domain);
      return;
    }
    activeScene = scene;
    highlightOverride = "";
    currentStep = Number.isInteger(scene.current_step) ? scene.current_step : 0;
    if (sceneSelect.value !== scene.scene_id && Array.from(sceneSelect.options).some((o) => o.value === scene.scene_id)) {
      sceneSelect.value = scene.scene_id;
    }
    if (!preserveParamsDom) rebuildParamControls(scene);
    renderSidePanels(scene);
    renderStepOnly();
  }

  async function loadSceneById(sceneId, parameters = {}, step = 0) {
    stopPlayTimer();
    const seq = ++paramSeq;
    try {
      const res = await api("/api/math-studio/scene", "POST", { scene_id: sceneId, parameters, step });
      if (seq !== paramSeq) return null;
      if (!res?.ok) {
        if (onNotice) onNotice(res?.error || "Escena no disponible.", "warn");
        return null;
      }
      applyBuiltScene(res);
      return res;
    } catch (err) {
      if (onNotice) onNotice(err?.message || "No se pudo cargar la escena matemática.", "warn");
      return null;
    }
  }

  async function applyParameterChange(name, value) {
    if (!activeScene) return;
    const seq = ++paramSeq;
    const nextParams = { ...(activeScene.parameters || {}), [name]: value };
    try {
      const res = await api("/api/math-studio/scene", "POST", {
        scene_id: activeScene.scene_id,
        parameters: nextParams,
        step: currentStep,
      });
      if (seq !== paramSeq || !res?.ok) return;
      applyBuiltScene(res, { preserveParamsDom: true });
    } catch {}
  }

  function buildCatalogDrawer(catData) {
    catalogDrawer.replaceChildren();
    const head = el("div", undefined, "ms-cat-head");
    head.append(
      el("strong", `Catálogo SERAPH Math Studio — ${catData.implemented_count} implementadas · ${catData.pending_count} registradas (pendientes)`),
      (() => {
        const close = el("button", "✕ Cerrar", "calc-pill");
        close.type = "button";
        close.onclick = () => { catalogDrawer.hidden = true; };
        return close;
      })()
    );
    catalogDrawer.append(head);

    const grid = el("div", undefined, "ms-cat-grid");
    const byLevel = new Map();
    for (const s of catData.scenes || []) {
      if (!byLevel.has(s.level)) byLevel.set(s.level, []);
      byLevel.get(s.level).push(s);
    }
    for (const [lvl, list] of byLevel.entries()) {
      const grp = el("div", undefined, "ms-cat-level");
      grp.append(el("h4", catData.levels?.[String(lvl)] || `Nivel ${lvl}`));
      for (const item of list) {
        const btn = el("button", undefined, "ms-cat-item " + (item.implemented ? "is-ready" : "is-pending"));
        btn.type = "button";
        btn.append(
          el("span", item.name, "ms-cat-name"),
          el("span", item.implemented ? "Lista" : "Pendiente", "ms-cat-badge")
        );
        btn.onclick = () => {
          if (!item.implemented) {
            if (onNotice) onNotice(`«${item.name}» está registrada en el catálogo y pendiente de implementación.`, "info");
            return;
          }
          catalogDrawer.hidden = true;
          void loadSceneById(item.scene_id);
        };
        grp.append(btn);
      }
      grid.append(grp);
    }
    catalogDrawer.append(grid);
  }

  async function initCatalog(initialSceneId = "binomial_square") {
    try {
      const data = await api("/api/math-studio/catalog", "GET");
      catalog = data;
      sceneSelect.replaceChildren();
      for (const s of (data.scenes || []).filter((x) => x.implemented)) {
        sceneSelect.append(new Option(`N${s.level} · ${s.name}`, s.scene_id));
      }
      buildCatalogDrawer(data);
      if (!activeScene) {
        await loadSceneById(initialSceneId);
      } else if (activeScene.scene_id) {
        sceneSelect.value = activeScene.scene_id;
      }
    } catch (err) {
      if (onNotice) onNotice("No se pudo cargar el catálogo de Math Studio: " + err.message, "warn");
    }
  }

  // Eventos de botones obligatorios (Sección 7)
  sceneSelect.onchange = () => void loadSceneById(sceneSelect.value);
  catalogBtn.onclick = () => { catalogDrawer.hidden = !catalogDrawer.hidden; };
  presentBtn.onclick = () => {
    presentationMode = !presentationMode;
    root.classList.toggle("ms-presentation", presentationMode);
    presentBtn.classList.toggle("active", presentationMode);
  };
  fsBtn.onclick = () => {
    if (document.fullscreenElement) {
      document.exitFullscreen?.();
    } else {
      root.requestFullscreen?.().catch(() => root.classList.toggle("ms-expanded"));
    }
  };

  btnPrev.onclick = () => { stopPlayTimer(); currentStep--; renderStepOnly(); };
  btnNext.onclick = () => { stopPlayTimer(); currentStep++; renderStepOnly(); };
  btnPause.onclick = () => stopPlayTimer();
  btnRestart.onclick = () => { stopPlayTimer(); currentStep = 0; renderStepOnly(); };
  btnPlay.onclick = () => {
    if (!activeScene?.steps?.length) return;
    stopPlayTimer();
    if (currentStep >= activeScene.steps.length - 1) currentStep = 0;
    playing = true;
    btnPlay.classList.add("active");
    renderStepOnly();
    playTimer = setInterval(() => {
      if (!activeScene || currentStep >= activeScene.steps.length - 1) {
        stopPlayTimer();
        return;
      }
      currentStep++;
      renderStepOnly();
    }, 2400);
  };

  void initCatalog("binomial_square");

  return {
    openScenePayload(payload) {
      stopPlayTimer();
      applyBuiltScene(payload);
    },
    openSceneById: loadSceneById,
    step(delta, forcedIdx) {
      stopPlayTimer();
      if (Number.isInteger(forcedIdx)) currentStep = forcedIdx;
      else currentStep += Number(delta) || 0;
      renderStepOnly();
    },
    playback(cmd) {
      if (cmd === "play") btnPlay.click();
      else if (cmd === "pause") stopPlayTimer();
      else if (cmd === "restart") btnRestart.click();
    },
    updateParameter: (name, value) => applyParameterChange(name, value),
    highlightElement(eid) {
      highlightOverride = String(eid || "");
      renderStepOnly();
    },
    setEquationVisible(vis, expr) {
      equationVisible = Boolean(vis);
      if (vis && expr) void renderLatex(eqMath, expr, false);
      renderStepOnly();
    },
    pauseAll: () => stopPlayTimer(),
    getState: () => ({
      scene_id: activeScene?.scene_id || "",
      current_step: currentStep,
      total_steps: activeScene?.steps?.length || 0,
      parameters: activeScene?.parameters || {},
      playing,
    }),
    destroy() {
      stopPlayTimer();
      clearTimeout(paramDebounce);
    },
  };
}
