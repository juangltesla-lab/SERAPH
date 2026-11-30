/**
 * Banco interactivo de Mecánica de Fluidos para el Laboratorio de SERAPH.
 *
 * Separación explícita:
 *  - Modo 1D: Hidráulica de circuitos (Bernoulli ideal y real, Darcy-Weisbach,
 *    bombas centrífugas, punto de operación, HGL/EGL, NPSH y comparación antes/después).
 *  - Modo 2D: Navier-Stokes laminar incompresible (canal de Poiseuille y cavidad
 *    cuadrada con tapa móvil), con sonda, líneas de corriente, trazadores visuales
 *    etiquetados, pausa preservando tiempo/campo y cancelación de trabajos obsoletos.
 */
import { appendSafeMathML, appendSafeSvg } from "./markdown_math.js";

function el(tag, text, cls) {
  const n = document.createElement(tag);
  if (text !== undefined) n.textContent = text;
  if (cls) n.className = cls;
  return n;
}

function colormapRGB(t, mode = "speed") {
  const x = Math.max(0, Math.min(1, t));
  if (mode === "pressure" || mode === "vorticity") {
    // Divergente azul-oscuro -> neutro -> coral/dorado
    if (x < 0.5) {
      const k = x * 2;
      return [Math.round(28 + 185 * k), Math.round(75 + 150 * k), Math.round(170 + 60 * k)];
    }
    const k = (x - 0.5) * 2;
    return [Math.round(213 + 35 * k), Math.round(225 - 125 * k), Math.round(230 - 155 * k)];
  }
  // Viridis/teal-gold oscuro para rapidez |u|
  const r = Math.round(10 + 235 * Math.pow(x, 1.35));
  const g = Math.round(28 + 195 * Math.sin(x * Math.PI * 0.78));
  const b = Math.round(52 + 140 * (1 - Math.abs(x - 0.35) * 1.4));
  return [Math.max(0, Math.min(255, r)), Math.max(0, Math.min(255, g)), Math.max(0, Math.min(255, b))];
}

function formatFlow(q_l_s, unit) {
  if (q_l_s == null || !Number.isFinite(Number(q_l_s))) return "—";
  const q = Number(q_l_s);
  if (unit === "m3/h") return `${(q * 3.6).toFixed(2)} m³/h`;
  if (unit === "m3/s") return `${(q * 1e-3).toFixed(5)} m³/s`;
  return `${q.toFixed(2)} L/s`;
}

function formatPressure(pAbsPa, pGaugePa, unit, ref) {
  const pa = ref === "absolute" ? Number(pAbsPa) : Number(pGaugePa);
  const tag = ref === "absolute" ? "abs" : "man.";
  if (!Number.isFinite(pa)) return "—";
  if (unit === "bar") return `${(pa / 1e5).toFixed(3)} bar ${tag}`;
  if (unit === "Pa") return `${pa.toFixed(1)} Pa ${tag}`;
  return `${(pa / 1e3).toFixed(2)} kPa ${tag}`;
}

export function renderFluidsWorkbench(
  root,
  { fluidState, api, onStateChange, onNotice, onSaveSimulation, onCatalogChange }
) {
  const wb = el("div", undefined, "fluid-workbench");
  wb.dataset.fluidMode = fluidState.mode || "1d";

  // Selector explícito: Hidráulica 1D vs Navier-Stokes 2D
  const topBar = el("div", undefined, "fluid-mode-bar");
  const modeBtns = el("div", undefined, "lab-tabs");
  for (const [mid, mlabel] of [
    ["1d", "Hidráulica 1D (Circuitos, Bombas y NPSH)"],
    ["2d", "Navier–Stokes 2D (Flujo Viscoso Laminar)"],
  ]) {
    const b = el("button", mlabel, "lab-tab-btn" + (fluidState.mode === mid ? " active" : ""));
    b.type = "button";
    b.dataset.fluidModeBtn = mid;
    b.onclick = () => {
      if (fluidState.mode === mid) return;
      fluidState.mode = mid;
      onStateChange({ rerender: true });
    };
    modeBtns.append(b);
  }
  topBar.append(modeBtns);
  wb.append(topBar);

  if (fluidState.mode === "2d") {
    renderNavierStokes2D(wb, { fluidState, api, onStateChange, onNotice });
  } else {
    renderHydraulics1D(wb, { fluidState, api, onStateChange, onNotice, onSaveSimulation, onCatalogChange });
  }

  root.append(wb);
}

// ============================================================================
// MODO 1: HIDRÁULICA 1D DE CIRCUITOS, BOMBAS Y NPSH
// ============================================================================

function renderHydraulics1D(wb, { fluidState, api, onStateChange, onNotice, onSaveSimulation, onCatalogChange }) {
  const f1 = fluidState.fluid1d;
  if (!f1) {
    const empty = el("section", undefined, "lab-card");
    empty.append(
      el("h3", "Hidráulica 1D · Circuitos, Bombas Centrífugas y NPSH"),
      el("p", "Construí un circuito de dos depósitos conectados por tubería, válvulas y bomba centrífuga (curvas didácticas explícitas), compará flujo ideal vs. real, inspeccioná HGL/EGL y calculá el margen de NPSH.", "lab-caption")
    );
    const btn = el("button", "Construir circuito 1D (dos depósitos + bomba)", "secondary");
    btn.type = "button";
    btn.dataset.fluidAction = "init_1d";
    btn.onclick = async () => {
      btn.disabled = true;
      btn.textContent = "Calculando circuito 1D…";
      try {
        const resp = await api("/api/fluids/1d/solve", "POST", { params: {} });
        fluidState.sim1d = resp.simulation;
        fluidState.fluid1d = resp.fluid_1d;
        fluidState.previous1d = null;
        fluidState.selectedComponent = resp.fluid_1d.loss_breakdown?.max_loss_component_id || "pump";
        onStateChange({ rerender: true, sync: true });
      } catch (err) {
        if (onNotice) onNotice(err.message, "warn");
        btn.disabled = false;
        btn.textContent = "Construir circuito 1D (dos depósitos + bomba)";
      }
    };
    empty.append(btn);
    wb.append(empty);
    return;
  }

  const cfg = f1.config || {};
  const op = f1.operating_point || {};
  const npsh = f1.npsh || {};
  const lb = f1.loss_breakdown || {};
  const hd = f1.head_definitions || {};
  const flowUnit = fluidState.flowUnit || cfg.flow_display_unit || "L/s";
  const pressUnit = fluidState.pressUnit || cfg.pressure_display_unit || "kPa";
  const pressRef = fluidState.pressRef || "absolute";

  // Cinta de modelo, hipótesis y dominio
  const metaPills = el("div", undefined, "lab-meta-pills");
  metaPills.append(
    el("span", "Modelo: Hidráulica 1D", "lab-pill"),
    el("span", `g = ${cfg.g_m_s2} m/s² · α = ${cfg.alpha}`, "lab-pill"),
    el("span", cfg.ideal_mode ? "Modo IDEAL (h_L = 0)" : "Modo REAL (Darcy–Weisbach + K)", "lab-pill"),
    el("span", `Curva bomba: ${cfg.pump_spec?.source || "didáctica"}`, "lab-pill"),
    el("span", `NPSH: ${npsh.npsh_basis || "NPSH3"}`, "lab-pill")
  );
  wb.append(metaPills);

  // Tarjeta principal: Esquema interactivo SVG + Gráficas HGL/EGL y Bomba vs Sistema
  const visGrid = el("div", undefined, "fluid-vis-grid");

  const schCard = el("section", undefined, "lab-card");
  schCard.dataset.fluidSchematic = "1";
  schCard.dataset.highlighted = (f1.highlighted_components || []).join(",");
  schCard.dataset.selectedComponent = fluidState.selectedComponent || f1.selected_component || "";
  schCard.append(el("h3", "Esquema hidráulico interactivo (clic en cualquier tramo, válvula o bomba)"));
  const schHost = el("div", undefined, "fluid-svg-wrap");
  appendSafeSvg(schHost, f1.schematic_svg || "");
  schHost.addEventListener("click", (ev) => {
    const g = ev.target?.closest?.("[data-fluid-id]");
    if (!g) return;
    const cid = g.getAttribute("data-fluid-id");
    if (!cid) return;
    fluidState.selectedComponent = cid;
    if (fluidState.fluid1d) fluidState.fluid1d.selected_component = cid;
    onStateChange({ rerender: true, sync: true });
  });
  schCard.append(schHost);

  // Inspector de sección seleccionada
  const stMap = Object.fromEntries((f1.stations || []).map((s) => [s.id, s]));
  const selId = fluidState.selectedComponent || f1.selected_component || lb.max_loss_component_id || "pump";
  const selSt = stMap[selId] || f1.stations?.[0];
  if (selSt) {
    const stCard = el("div", undefined, "fluid-station-card");
    stCard.dataset.inspectedStation = selSt.id;
    stCard.append(
      el("strong", `Sección seleccionada: ${selSt.label}`),
      el(
        "p",
        `Cota z = ${selSt.z_m.toFixed(2)} m · Presión = ${formatPressure(selSt.p_abs_pa, selSt.p_gauge_pa, pressUnit, pressRef)} · ` +
          `Velocidad V = ${selSt.v_m_s.toFixed(3)} m/s · HGL = ${selSt.hgl_m.toFixed(2)} m · EGL = ${selSt.egl_m.toFixed(2)} m · Pérdida local/tramo = ${selSt.h_loss_m.toFixed(3)} m`,
        "lab-caption"
      )
    );
    if (selSt.note) stCard.append(el("small", selSt.note));
    schCard.append(stCard);
  }
  visGrid.append(schCard);

  const chartCard = el("section", undefined, "lab-card");
  chartCard.append(el("h3", "Línea piezométrica (HGL), línea de energía (EGL) y punto de operación"));
  const chartHost = el("div", undefined, "fluid-svg-wrap");
  appendSafeSvg(chartHost, f1.charts_svg || "");
  chartCard.append(chartHost);

  // Resumen de las 4 cargas diferenciadas + NPSH
  const kpiRow = el("div", undefined, "fluid-kpi-grid");
  const kpis = [
    ["Caudal Q", op.ok ? formatFlow(op.q_l_s, flowUnit) : "Sin cruce", op.ok ? `${op.q_l_s.toFixed(2)} L/s · ${op.q_m3_h.toFixed(1)} m³/h` : op.reason],
    ["Punto de operación H", op.ok ? `${op.h_op_m.toFixed(2)} m` : "—", `Δz=${hd.geometric_lift_m} m · TDH=${hd.system_required_tdh_m} m · h_L=${hd.total_head_loss_m} m`],
    ["Potencia (hid. / eje)", op.ok ? `${op.hydraulic_power_kw.toFixed(2)} / ${op.shaft_power_kw != null ? op.shaft_power_kw.toFixed(2) : "—"} kW` : "—", op.eta != null ? `η = ${(op.eta * 100).toFixed(1)}%${op.bep_ratio_pct ? ` · ${op.bep_ratio_pct}% BEP` : ""}` : "Eficiencia no provista"],
    ["NPSH (disp. / req. / margen)", `${npsh.npsha_m.toFixed(2)} / ${npsh.npshr_m != null ? npsh.npshr_m.toFixed(2) : "—"} / ${npsh.margin_m != null ? (npsh.margin_m >= 0 ? "+" : "") + npsh.margin_m.toFixed(2) : "—"} m`, `Conc. depósito–brida: ${npsh.routes_agree ? "✓" : "revisar"} (${npsh.npsh_basis})`],
  ];
  for (const [kTitle, kVal, kSub] of kpis) {
    const kc = el("div", undefined, "fluid-kpi");
    kc.append(el("span", kTitle, "fluid-kpi-lbl"), el("strong", kVal, "fluid-kpi-val"), el("small", kSub));
    kpiRow.append(kc);
  }
  chartCard.append(kpiRow);
  visGrid.append(chartCard);
  wb.append(visGrid);

  // Comparación Antes vs Después (mismos ejes y unidades)
  if (f1.comparison) {
    const cmpCard = el("section", undefined, "lab-card fluid-cmp-card");
    cmpCard.dataset.fluidComparison = "active";
    cmpCard.append(el("h3", "Comparación Antes vs. Después (mismos ejes y unidades)"));
    const b = f1.comparison.before;
    const a = f1.comparison.after;
    const d = f1.comparison.delta;
    const tbl = document.createElement("table");
    tbl.className = "astro-table fluid-cmp-table";
    const rows = [
      ["Válvula de descarga", `${b.discharge_valve_opening_pct}%`, `${a.discharge_valve_opening_pct}%`, `${(a.discharge_valve_opening_pct - b.discharge_valve_opening_pct).toFixed(0)}%`],
      ["Válvula de aspiración", `${b.suction_valve_opening_pct}%`, `${a.suction_valve_opening_pct}%`, `${(a.suction_valve_opening_pct - b.suction_valve_opening_pct).toFixed(0)}%`],
      ["Caudal Q", `${b.q_l_s.toFixed(2)} L/s (${b.q_m3_h.toFixed(1)} m³/h)`, `${a.q_l_s.toFixed(2)} L/s (${a.q_m3_h.toFixed(1)} m³/h)`, `${d.q_l_s >= 0 ? "+" : ""}${d.q_l_s.toFixed(2)} L/s`],
      ["Carga de operación H_op", `${b.h_op_m.toFixed(2)} m`, `${a.h_op_m.toFixed(2)} m`, `${d.h_op_m >= 0 ? "+" : ""}${d.h_op_m.toFixed(2)} m`],
      ["NPSH disponible (NPSHa)", `${Number(b.npsha_m).toFixed(2)} m`, `${Number(a.npsha_m).toFixed(2)} m`, `${d.npsha_m >= 0 ? "+" : ""}${Number(d.npsha_m).toFixed(2)} m`],
      ["NPSH requerido (NPSHr)", b.npshr_m != null ? `${Number(b.npshr_m).toFixed(2)} m` : "—", a.npshr_m != null ? `${Number(a.npshr_m).toFixed(2)} m` : "—", d.npshr_m != null ? `${d.npshr_m >= 0 ? "+" : ""}${Number(d.npshr_m).toFixed(2)} m` : "—"],
      ["Margen de NPSH (NPSHa−NPSHr)", b.npsh_margin_m != null ? `${Number(b.npsh_margin_m).toFixed(2)} m` : "—", a.npsh_margin_m != null ? `${Number(a.npsh_margin_m).toFixed(2)} m` : "—", d.npsh_margin_m != null ? `${d.npsh_margin_m >= 0 ? "+" : ""}${Number(d.npsh_margin_m).toFixed(2)} m` : "—"],
    ];
    const thead = document.createElement("thead");
    const hr = document.createElement("tr");
    for (const h of ["Magnitud", "Antes", "Después", "Cambio (Δ)"]) hr.append(el("th", h));
    thead.append(hr);
    const tbody = document.createElement("tbody");
    for (const r of rows) {
      const tr = document.createElement("tr");
      for (const c of r) tr.append(el("td", c));
      tbody.append(tr);
    }
    tbl.append(thead, tbody);
    cmpCard.append(tbl);
    wb.append(cmpCard);
  }

  // Panel de controles interactivos + unidades + desglose de pérdidas
  const ctrlCard = el("section", undefined, "lab-card");
  ctrlCard.append(el("h3", "Parámetros del circuito 1D y unidades de visualización"));

  const unitRow = el("div", undefined, "kronox-controls-row");
  const uFlowSel = document.createElement("select");
  for (const u of ["L/s", "m3/h", "m3/s"]) {
    const o = el("option", `Caudal: ${u}`); o.value = u; if (u === flowUnit) o.selected = true; uFlowSel.append(o);
  }
  uFlowSel.onchange = () => { fluidState.flowUnit = uFlowSel.value; onStateChange({ rerender: true, sync: false }); };

  const uPressSel = document.createElement("select");
  for (const u of ["kPa", "bar", "Pa"]) {
    const o = el("option", `Presión: ${u}`); o.value = u; if (u === pressUnit) o.selected = true; uPressSel.append(o);
  }
  uPressSel.onchange = () => { fluidState.pressUnit = uPressSel.value; onStateChange({ rerender: true, sync: false }); };

  const uRefSel = document.createElement("select");
  for (const [rv, rl] of [["absolute", "Presión absoluta"], ["gauge", "Presión manométrica"]]) {
    const o = el("option", rl); o.value = rv; if (rv === pressRef) o.selected = true; uRefSel.append(o);
  }
  uRefSel.onchange = () => { fluidState.pressRef = uRefSel.value; onStateChange({ rerender: true, sync: false }); };
  unitRow.append(uFlowSel, uPressSel, uRefSel);
  ctrlCard.append(unitRow);

  let solveTimer = null;
  const triggerSolve = (patch, { keepPrevious = false, highlights = null } = {}) => {
    clearTimeout(solveTimer);
    solveTimer = setTimeout(async () => {
      const nextParams = { ...cfg, ...patch };
      if (highlights) nextParams.highlighted_components = highlights;
      const prevPayload = keepPrevious ? f1 : fluidState.previous1d;
      try {
        const resp = await api("/api/fluids/1d/solve", "POST", {
          params: nextParams,
          previous_result: prevPayload || null,
          sim_id: fluidState.sim1d?.id || null,
        });
        if (keepPrevious) fluidState.previous1d = f1;
        fluidState.sim1d = resp.simulation;
        fluidState.fluid1d = resp.fluid_1d;
        onStateChange({ rerender: true, sync: true });
      } catch (err) {
        if (onNotice) onNotice(err.message, "warn");
      }
    }, 110);
  };

  const sliders = el("div", undefined, "lab-controls");
  const defs = [
    ["discharge_valve_opening_pct", "Válvula descarga (%)", 10, 100, 5, cfg.discharge_valve_opening_pct, ["discharge_valve", "pump"]],
    ["suction_valve_opening_pct", "Válvula aspiración (%)", 15, 100, 5, cfg.suction_valve_opening_pct, ["suction_valve", "pump"]],
    ["pump_speed_rpm", "Velocidad bomba (rpm)", 900, 1800, 25, cfg.pump_speed_rpm, ["pump"]],
    ["z2_m", "Elevación depósito 2 (m)", 0, 28, 1, cfg.z2_m, ["reservoir_2"]],
    ["d_discharge_mm", "Diámetro descarga (mm)", 50, 200, 5, cfg.d_discharge_mm, ["discharge_pipe"]],
    ["l_discharge_m", "Longitud descarga (m)", 20, 400, 10, cfg.l_discharge_m, ["discharge_pipe"]],
    ["temperature_c", "Temperatura agua (°C)", 5, 85, 5, cfg.temperature_c, ["pump"]],
  ];
  for (const [key, label, min, max, step, val, hi] of defs) {
    const wrap = el("label", undefined, "lab-slider");
    const head = el("span", undefined, "lab-slider-head");
    const vEl = el("strong", String(val));
    head.append(el("span", label), vEl);
    const inp = document.createElement("input");
    inp.type = "range";
    inp.dataset.fluidParam = key;
    inp.min = String(min); inp.max = String(max); inp.step = String(step); inp.value = String(val);
    inp.oninput = () => {
      vEl.textContent = inp.value;
      const patch = { [key]: Number(inp.value) };
      if (key === "discharge_valve_opening_pct") patch.discharge_valve_k_override = null;
      if (key === "suction_valve_opening_pct") patch.suction_valve_k_override = null;
      triggerSolve(patch, { highlights: hi });
    };
    wrap.append(head, inp);
    sliders.append(wrap);
  }

  // Selector arreglo de bombas (single / series / parallel) y modo ideal
  const pumpSelWrap = el("label", undefined, "lab-slider lab-select-ctrl");
  pumpSelWrap.append(el("span", "Arreglo de bombas", "lab-slider-head"));
  const pSel = document.createElement("select");
  for (const [pv, pl] of [["single", "1 bomba (individual)"], ["series", "2 bombas en serie"], ["parallel", "2 bombas en paralelo"]]) {
    const o = el("option", pl); o.value = pv; if (pv === cfg.pump_config) o.selected = true; pSel.append(o);
  }
  pSel.onchange = () => triggerSolve({ pump_config: pSel.value, n_pumps: pSel.value === "single" ? 1 : 2 }, { highlights: ["pump"] });
  pumpSelWrap.append(pSel);
  sliders.append(pumpSelWrap);

  const idealWrap = el("label", undefined, "lab-slider lab-bool-ctrl");
  const idealChk = document.createElement("input");
  idealChk.type = "checkbox";
  idealChk.checked = Boolean(cfg.ideal_mode);
  idealChk.onchange = () => triggerSolve({ ideal_mode: idealChk.checked });
  idealWrap.append(idealChk, el("span", "Modo ideal (sin pérdidas h_L = 0)"));
  sliders.append(idealWrap);

  ctrlCard.append(sliders);

  const acts = el("div", undefined, "actions");
  const bPin = el("button", "Fijar como «Antes» para comparar", "ghost-btn");
  bPin.type = "button";
  bPin.onclick = () => {
    fluidState.previous1d = JSON.parse(JSON.stringify(f1));
    onStateChange({ rerender: true, sync: true });
    if (onNotice) onNotice("Escenario actual fijado como referencia «Antes». Modificá un parámetro para comparar.", "info");
  };
  const bClearCmp = el("button", "Quitar comparación", "ghost-btn");
  bClearCmp.type = "button";
  bClearCmp.disabled = !fluidState.previous1d;
  bClearCmp.onclick = () => {
    fluidState.previous1d = null;
    triggerSolve({}, { keepPrevious: false });
  };
  const bSave = el("button", fluidState.sim1d?.saved ? "Guardado ✓" : "Guardar simulación", "ghost-btn");
  bSave.type = "button";
  bSave.onclick = async () => {
    if (!fluidState.sim1d) return;
    try {
      const saved = await api(`/api/simulations/${fluidState.sim1d.id}/save`, "POST", fluidState.sim1d);
      fluidState.sim1d = saved;
      bSave.textContent = "Guardado ✓";
      if (onNotice) onNotice("Circuito hidráulico 1D guardado en Memoria.", "info");
      if (onCatalogChange) onCatalogChange();
      if (onSaveSimulation) onSaveSimulation(saved);
    } catch (err) {
      if (onNotice) onNotice(err.message, "warn");
    }
  };
  const bReset = el("button", "↺ Reiniciar", "ghost-btn");
  bReset.type = "button";
  bReset.onclick = async () => {
    fluidState.previous1d = null;
    const resp = await api("/api/fluids/1d/solve", "POST", { params: {} });
    fluidState.sim1d = resp.simulation;
    fluidState.fluid1d = resp.fluid_1d;
    onStateChange({ rerender: true, sync: true });
  };
  acts.append(bPin, bClearCmp, bSave, bReset);
  ctrlCard.append(acts);

  // Tabla compacta de pérdidas + hipótesis + ecuaciones KaTeX
  const lossDet = document.createElement("details");
  lossDet.className = "lab-math-drawer";
  lossDet.open = true;
  lossDet.append(el("summary", `Desglose de pérdidas de carga (Total: ${lb.total_loss_m?.toFixed(2) || 0} m) e hipótesis`));
  const lList = el("ul", undefined, "fluid-loss-list");
  for (const it of lb.items || []) {
    const li = el("li", `${it.label}: ${it.h_loss_m.toFixed(3)} m (${it.pct.toFixed(1)}%)`);
    if (it.id === lb.max_loss_component_id) li.className = "fluid-loss-max";
    lList.append(li);
  }
  lossDet.append(lList);
  for (const h of f1.hypotheses || []) lossDet.append(el("small", "• " + h));
  const eqBox = el("div", undefined, "lab-eq-grid");
  for (const eq of fluidState.sim1d?.equation_cards || []) {
    const tile = el("div", undefined, "lab-eq-tile");
    tile.append(el("span", eq.label || "Ecuación", "lab-eq-label"));
    const mb = el("div", undefined, "lab-eq-math");
    appendSafeMathML(mb, eq.mathml, eq.latex || eq.expr || "");
    tile.append(mb);
    eqBox.append(tile);
  }
  if (eqBox.children.length) lossDet.append(eqBox);
  ctrlCard.append(lossDet);

  wb.append(ctrlCard);
}

// ============================================================================
// MODO 2: NAVIER–STOKES 2D TRANSITORIO LAMINAR INCOMPRESIBLE
// ============================================================================

function renderNavierStokes2D(wb, { fluidState, api, onStateChange, onNotice }) {
  const f2 = fluidState.fluid2d;
  const p2 = fluidState.params2d || {
    case: "lid_driven_cavity",
    reynolds: 100,
    n: 33,
    dp_dx_neg_pa_m: 0.12,
    height_m: 0.01,
    fieldView: "speed",
    showStreamlines: true,
    showTracers: true,
    playbackSpeed: 1.0,
    paused: false,
  };
  fluidState.params2d = p2;

  const ctrlCard = el("section", undefined, "lab-card");
  ctrlCard.append(
    el("h3", "Navier–Stokes 2D · Flujo viscoso laminar newtoniano incompresible"),
    el("p", "Modelo 2D monofásico (malla escalonada MAC + proyección espectral exacta). No resuelve formación de burbujas (cavitación) ni flujo 3D en el impulsor.", "lab-caption")
  );

  const row = el("div", undefined, "kronox-controls-row");
  const caseSel = document.createElement("select");
  for (const [cv, cl] of [["lid_driven_cavity", "Cavidad cuadrada con tapa móvil"], ["poiseuille_channel", "Canal plano de Poiseuille"]]) {
    const o = el("option", cl); o.value = cv; if (cv === p2.case) o.selected = true; caseSel.append(o);
  }
  caseSel.onchange = () => { p2.case = caseSel.value; onStateChange({ rerender: true, sync: true }); };

  const reIn = document.createElement("input");
  reIn.type = "number"; reIn.min = "10"; reIn.max = "400"; reIn.step = "10"; reIn.value = String(p2.reynolds);
  reIn.style.width = "84px"; reIn.title = "Número de Reynolds (cavidad)";
  reIn.onchange = () => { p2.reynolds = Number(reIn.value) || 100; };

  const nSel = document.createElement("select");
  for (const nv of [21, 33, 49, 65]) {
    const o = el("option", `Malla ${nv}×${nv}`); o.value = String(nv); if (nv === Number(p2.n)) o.selected = true; nSel.append(o);
  }
  nSel.onchange = () => { p2.n = Number(nSel.value); };

  const fieldSel = document.createElement("select");
  for (const [fv, fl] of [["speed", "Campo: Velocidad |u|"], ["pressure", "Campo: Presión relativa p"], ["vorticity", "Campo: Vorticidad ω"]]) {
    const o = el("option", fl); o.value = fv; if (fv === p2.fieldView) o.selected = true; fieldSel.append(o);
  }
  fieldSel.onchange = () => { p2.fieldView = fieldSel.value; onStateChange({ rerender: true, sync: false }); };

  const bRun = el("button", fluidState.job2dRunning ? "Calculando 2D…" : "▶ Ejecutar Navier–Stokes 2D", "secondary");
  bRun.type = "button";
  bRun.disabled = Boolean(fluidState.job2dRunning);
  const bCancel = el("button", "Cancelar cálculo", "ghost-btn");
  bCancel.type = "button";
  bCancel.disabled = !fluidState.job2dId;
  const bConv = el("button", "Convergencia de malla (Poiseuille)", "ghost-btn");
  bConv.type = "button";

  const statusLine = el("p", fluidState.job2dStatusText || "Listo para ejecutar fuera del hilo de audio/chat.", "lab-caption");

  bRun.onclick = async () => {
    fluidState.job2dRunning = true;
    fluidState.job2dStatusText = "Lanzando cálculo 2D en hilo de trabajo…";
    onStateChange({ rerender: true, sync: false });
    try {
      const start = await api("/api/fluids/2d/run", "POST", {
        case: p2.case,
        params: {
          reynolds: p2.reynolds,
          n: p2.n,
          ny: p2.n,
          nx: Math.max(12, Math.round(p2.n / 2)),
          dp_dx_neg_pa_m: p2.dp_dx_neg_pa_m,
          height_m: p2.height_m,
        },
        session_key: fluidState.tabId || "default",
      });
      const jid = start.job_id;
      fluidState.job2dId = jid;
      const poll = async () => {
        if (fluidState.job2dId !== jid) return;
        const st = await api(`/api/fluids/2d/status/${jid}`);
        if (st.status === "running") {
          fluidState.job2dStatusText = `Paso ${st.progress?.step || 0}/${st.progress?.max_steps || "?"} · t_físico = ${Number(st.progress?.t_s || 0).toFixed(3)} s · max|∇·u| = ${st.progress?.max_div != null ? Number(st.progress.max_div).toExponential(2) : "—"}`;
          setTimeout(() => void poll(), 240);
          if (statusLine.isConnected) statusLine.textContent = fluidState.job2dStatusText;
        } else if (st.status === "completed" && st.result) {
          fluidState.job2dRunning = false;
          fluidState.job2dId = null;
          fluidState.fluid2d = st.result;
          fluidState.job2dStatusText = `Completado en ${st.result.numerics?.elapsed_ms} ms (${st.result.numerics?.steps_done} pasos, t_físico=${st.result.numerics?.t_phys_s} s).`;
          onStateChange({ rerender: true, sync: true });
        } else {
          fluidState.job2dRunning = false;
          fluidState.job2dId = null;
          fluidState.job2dStatusText = st.status === "cancelled" ? "Cálculo 2D cancelado limpiamente." : (st.error || `Estado: ${st.status}`);
          if (st.result) fluidState.fluid2d = st.result;
          onStateChange({ rerender: true, sync: false });
        }
      };
      void poll();
    } catch (err) {
      fluidState.job2dRunning = false;
      fluidState.job2dId = null;
      if (onNotice) onNotice(err.message, "warn");
      onStateChange({ rerender: true, sync: false });
    }
  };

  bCancel.onclick = async () => {
    if (!fluidState.job2dId) return;
    try {
      await api(`/api/fluids/2d/cancel/${fluidState.job2dId}`, "POST", {});
      fluidState.job2dRunning = false;
      fluidState.job2dId = null;
      fluidState.job2dStatusText = "Cálculo cancelado por el usuario.";
      onStateChange({ rerender: true, sync: false });
    } catch {}
  };

  bConv.onclick = async () => {
    bConv.disabled = true;
    bConv.textContent = "Midiendo convergencia…";
    try {
      const c = await api("/api/fluids/2d/convergence", "POST", { grids: [12, 24, 48] });
      fluidState.conv2d = c;
      onStateChange({ rerender: true, sync: false });
    } catch (err) {
      if (onNotice) onNotice(err.message, "warn");
    } finally {
      bConv.disabled = false;
      bConv.textContent = "Convergencia de malla (Poiseuille)";
    }
  };

  row.append(caseSel, el("span", "Re:"), reIn, nSel, fieldSel, bRun, bCancel, bConv);
  ctrlCard.append(row, statusLine);
  wb.append(ctrlCard);

  if (f2 && f2.fields) {
    const viewGrid = el("div", undefined, "fluid-vis-grid");
    const cCard = el("section", undefined, "lab-card");
    cCard.append(el("h3", `${f2.title} (${f2.grid.nx}×${f2.grid.ny}) · clic para ubicar sonda`));

    const canvas = document.createElement("canvas");
    canvas.className = "fluid-2d-canvas";
    canvas.width = 380;
    canvas.height = 310;
    cCard.append(canvas);

    // Controles de reproducción separados del Δt físico
    const playBar = el("div", undefined, "playback-bar");
    const bPause = el("button", p2.paused ? "▶ Reanudar" : "⏸ Pausar", "playback-btn");
    bPause.type = "button";
    bPause.onclick = () => {
      p2.paused = !p2.paused;
      bPause.textContent = p2.paused ? "▶ Reanudar" : "⏸ Pausar";
      onStateChange({ rerender: false, sync: true });
    };
    const spdSel = document.createElement("select");
    spdSel.className = "playback-speed";
    for (const s of [0.25, 0.5, 1.0, 2.0, 3.0]) {
      const o = el("option", `${s}×`); o.value = String(s); if (s === p2.playbackSpeed) o.selected = true; spdSel.append(o);
    }
    spdSel.onchange = () => { p2.playbackSpeed = Number(spdSel.value); };
    const chkStr = document.createElement("input");
    chkStr.type = "checkbox"; chkStr.checked = p2.showStreamlines !== false;
    chkStr.onchange = () => { p2.showStreamlines = chkStr.checked; };
    const chkTr = document.createElement("input");
    chkTr.type = "checkbox"; chkTr.checked = p2.showTracers !== false;
    chkTr.onchange = () => { p2.showTracers = chkTr.checked; };
    playBar.append(
      bPause,
      el("span", "Reproducción:", "playback-time"),
      spdSel,
      el("span", `Δt físico = ${f2.numerics.dt_phys_s} s · t = ${f2.numerics.t_phys_s} s`, "playback-time"),
      chkStr, el("span", "Líneas de corriente", "playback-time"),
      chkTr, el("span", "Trazadores visuales (no físicos)", "playback-time")
    );
    cCard.append(playBar);

    const probeOut = el("p", "Hacé clic sobre el campo para muestrear velocidad (u, v), presión relativa y vorticidad.", "lab-invariants-bar");
    if (fluidState.probe2d) {
      const pr = fluidState.probe2d;
      probeOut.textContent = `Sonda (${pr.x_m} m, ${pr.y_m} m): u=${pr.u_m_s} m/s, v=${pr.v_m_s} m/s, |u|=${pr.speed_m_s} m/s, p_rel=${pr.pressure_rel_pa} Pa, ω=${pr.vorticity_1_s} 1/s`;
    }
    cCard.append(probeOut);

    // Renderizar campo escalar + líneas de corriente + trazadores cinemáticos (con pausa limpia)
    const fieldArr = f2.fields[p2.fieldView] || f2.fields.speed;
    const uArr = f2.fields.u;
    const vArr = f2.fields.v;
    const psiArr = f2.fields.streamfunction;
    const ny = fieldArr.length;
    const nx = fieldArr[0].length;
    let fMin = Infinity, fMax = -Infinity;
    for (let j = 0; j < ny; j++) {
      for (let i = 0; i < nx; i++) {
        const val = fieldArr[j][i];
        if (val < fMin) fMin = val;
        if (val > fMax) fMax = val;
      }
    }
    const spanF = Math.max(fMax - fMin, 1e-12);
    const off = document.createElement("canvas");
    off.width = nx; off.height = ny;
    const octx = off.getContext("2d");
    const img = octx.createImageData(nx, ny);
    for (let j = 0; j < ny; j++) {
      for (let i = 0; i < nx; i++) {
        const [r, g, b] = colormapRGB((fieldArr[ny - 1 - j][i] - fMin) / spanF, p2.fieldView);
        const idx = (j * nx + i) * 4;
        img.data[idx] = r; img.data[idx + 1] = g; img.data[idx + 2] = b; img.data[idx + 3] = 255;
      }
    }
    octx.putImageData(img, 0, 0);

    // Inicializar o conservar trazadores visuales en memoria del estado
    if (!fluidState.tracers2d || fluidState.tracers2d.length !== 90) {
      fluidState.tracers2d = Array.from({ length: 90 }, (_, k) => ({
        x: ((k * 37) % 100) / 100,
        y: ((k * 53 + 11) % 100) / 100,
      }));
    }

    const drawFrame = () => {
      if (!canvas.isConnected) return;
      const ctx = canvas.getContext("2d");
      ctx.imageSmoothingEnabled = true;
      ctx.drawImage(off, 0, 0, canvas.width, canvas.height);

      // Líneas de corriente (vectores/contornos sobre ψ)
      if (p2.showStreamlines && psiArr) {
        ctx.strokeStyle = "rgba(255, 240, 200, 0.42)";
        ctx.lineWidth = 1.0;
        let pMin = Infinity, pMax = -Infinity;
        for (let j = 0; j < ny; j++) for (let i = 0; i < nx; i++) { if (psiArr[j][i] < pMin) pMin = psiArr[j][i]; if (psiArr[j][i] > pMax) pMax = psiArr[j][i]; }
        const nLev = 10;
        for (let l = 1; l < nLev; l++) {
          const iso = pMin + (l / nLev) * (pMax - pMin);
          ctx.beginPath();
          for (let j = 0; j < ny - 1; j++) {
            for (let i = 0; i < nx - 1; i++) {
              const a = psiArr[j][i], b = psiArr[j][i + 1], c = psiArr[j + 1][i];
              if ((a - iso) * (b - iso) < 0 || (a - iso) * (c - iso) < 0) {
                const px = ((i + 0.5) / nx) * canvas.width;
                const py = (1 - (j + 0.5) / ny) * canvas.height;
                ctx.moveTo(px, py);
                ctx.lineTo(px + 2.2, py + 2.2);
              }
            }
          }
          ctx.stroke();
        }
      }

      // Trazadores visuales (etiquetados explícitamente)
      if (p2.showTracers) {
        const scaleU = Math.max(f2.physical_params?.u_lid_m_s || f2.verification?.u_center_exact_m_s || 0.001, 1e-6);
        const stepVis = 0.014 * (p2.playbackSpeed || 1.0);
        ctx.fillStyle = "rgba(255, 224, 152, 0.88)";
        for (const tr of fluidState.tracers2d) {
          if (!p2.paused) {
            const ix = Math.min(nx - 1, Math.max(0, Math.floor(tr.x * nx)));
            const iy = Math.min(ny - 1, Math.max(0, Math.floor(tr.y * ny)));
            tr.x += (uArr[iy][ix] / scaleU) * stepVis;
            tr.y += (vArr[iy][ix] / scaleU) * stepVis;
            if (f2.case === "poiseuille_channel") {
              if (tr.x > 1) tr.x -= 1;
              if (tr.x < 0) tr.x += 1;
              tr.y = Math.max(0.02, Math.min(0.98, tr.y));
            } else if (tr.x < 0.01 || tr.x > 0.99 || tr.y < 0.01 || tr.y > 0.99) {
              tr.x = Math.random(); tr.y = Math.random();
            }
          }
          ctx.beginPath();
          ctx.arc(tr.x * canvas.width, (1 - tr.y) * canvas.height, 1.9, 0, Math.PI * 2);
          ctx.fill();
        }
      }

      // Marcador de sonda
      if (fluidState.probe2d) {
        const px = fluidState.probe2d.x_norm * canvas.width;
        const py = (1 - fluidState.probe2d.y_norm) * canvas.height;
        ctx.strokeStyle = "#ffd37a";
        ctx.lineWidth = 1.8;
        ctx.beginPath();
        ctx.arc(px, py, 6, 0, Math.PI * 2);
        ctx.stroke();
      }
      requestAnimationFrame(drawFrame);
    };
    requestAnimationFrame(drawFrame);

    canvas.onclick = (ev) => {
      const r = canvas.getBoundingClientRect();
      const xn = Math.max(0, Math.min(1, (ev.clientX - r.left) / r.width));
      const yn = Math.max(0, Math.min(1, 1 - (ev.clientY - r.top) / r.height));
      const ix = Math.min(nx - 1, Math.max(0, Math.round(xn * (nx - 1))));
      const iy = Math.min(ny - 1, Math.max(0, Math.round(yn * (ny - 1))));
      fluidState.probe2d = {
        x_norm: Number(xn.toFixed(4)),
        y_norm: Number(yn.toFixed(4)),
        x_m: Number((xn * f2.grid.lx_m).toFixed(5)),
        y_m: Number((yn * f2.grid.ly_m).toFixed(5)),
        u_m_s: uArr[iy][ix],
        v_m_s: vArr[iy][ix],
        speed_m_s: f2.fields.speed[iy][ix],
        pressure_rel_pa: f2.fields.pressure[iy][ix],
        vorticity_1_s: f2.fields.vorticity[iy][ix],
      };
      probeOut.textContent = `Sonda (${fluidState.probe2d.x_m} m, ${fluidState.probe2d.y_m} m): u=${fluidState.probe2d.u_m_s} m/s, v=${fluidState.probe2d.v_m_s} m/s, |u|=${fluidState.probe2d.speed_m_s} m/s, p_rel=${fluidState.probe2d.pressure_rel_pa} Pa, ω=${fluidState.probe2d.vorticity_1_s} 1/s`;
      onStateChange({ rerender: false, sync: true });
    };

    viewGrid.append(cCard);

    // Panel de diagnóstico numérico y referencias
    const diagCard = el("section", undefined, "lab-card");
    diagCard.append(el("h3", "Verificación numérica, divergencia y referencia"));
    const num = f2.numerics || {};
    diagCard.append(
      el("p", `Divergencia residual max|∇·u| = ${Number(num.max_divergence || 0).toExponential(2)} · Balance de masa = ${Number(num.mass_balance_error_m2_s || 0).toExponential(2)} m²/s`, "lab-invariants-bar"),
      el("p", `Poisson: ${num.poisson_method} · Pasos: ${num.steps_done} · Convergido: ${num.converged ? "Sí ✓" : "En evolución"} · Tiempo: ${num.elapsed_ms} ms`, "lab-caption")
    );
    if (f2.ghia_comparison) {
      const gh = f2.ghia_comparison;
      diagCard.append(
        el("p", `Referencia publicada (${gh.reference}, malla ${gh.grid}): L2(u) = ${gh.u_l2_error}, L∞(u) = ${gh.u_linf_error}, L2(v) = ${gh.v_l2_error}, L∞(v) = ${gh.v_linf_error}. Vórtice en (${gh.vortex_center_xy[0]}, ${gh.vortex_center_xy[1]}) vs ref. (${gh.vortex_center_ghia_ref[0]}, ${gh.vortex_center_ghia_ref[1]}). ψ_min = ${gh.psi_min} vs ${gh.psi_min_ghia_ref}.`, "lab-caption")
      );
    }
    if (f2.verification) {
      const vr = f2.verification;
      diagCard.append(
        el("p", `Poiseuille analítico: u_centro = ${vr.u_center_numeric_m_s.toFixed(6)} m/s (exacto ${vr.u_center_exact_m_s.toFixed(6)}), u_media = ${vr.u_mean_numeric_m_s.toFixed(6)} m/s (exacto ${vr.u_mean_exact_m_s.toFixed(6)}), error L2 relativo = ${vr.profile_rel_l2_pct}%, paredes = (${vr.wall_velocity_bot_m_s}, ${vr.wall_velocity_top_m_s}) m/s.`, "lab-caption")
      );
    }
    if (fluidState.conv2d?.rows) {
      const ctxt = fluidState.conv2d.rows.map((r) => `ny=${r.ny}: L2=${r.rel_l2_pct}%`).join(" · ");
      diagCard.append(el("p", `Convergencia por refinamiento (${fluidState.conv2d.monotone_convergence ? "monótona ✓" : "revisar"}): ${ctxt}`, "lab-invariants-bar"));
    }
    for (const h of f2.hypotheses || []) diagCard.append(el("small", "• " + h));
    viewGrid.append(diagCard);
    wb.append(viewGrid);
  }
}
