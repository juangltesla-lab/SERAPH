/**
 * Modo Pedagógico (1 tarjeta principal por paso con navegación, pausa, repetición,
 * expansión y sincronización con voz) + Modo Memoria (búsqueda y tarjetas guardadas).
 */
import { appendInlineMarkdown, appendSafeSvg, renderDefinitionSymbol, renderRichMath, sanitizePlainCardText } from "./markdown_math.js";

const byId = (name) => document.getElementById(name);

function node(tag, text, cls) {
  const item = document.createElement(tag);
  if (text !== undefined) item.textContent = text;
  if (cls) item.className = cls;
  return item;
}

async function api(path, method = "GET", body) {
  const response = await fetch(path, {
    method,
    headers: body ? { "Content-Type": "application/json" } : {},
    body: body ? JSON.stringify(body) : undefined,
  });
  const result = await response.json();
  if (!response.ok) throw Error(typeof result.detail === "string" ? result.detail : "No se pudo completar la operación.");
  return result;
}

const ROLE_LABELS = {
  datos: "DATOS E HIPÓTESIS",
  paso: "DESARROLLO CIENTÍFICO",
  resultado: "RESULTADO E INTERPRETACIÓN",
  comprobacion: "COMPROBACIÓN VERIFICADA",
};

const VALIDATION_BADGES = {
  verified: { label: "Verificado con SymPy / Pint", cls: "badge-verified" },
  partially_verified: { label: "Verificación dimensional", cls: "badge-partial" },
  contradiction_detected: { label: "Conflicto dimensional / físico", cls: "badge-contradiction" },
  unconfirmed: { label: "Sin confirmación simbólica", cls: "badge-unverified" },
  unverified: { label: "Sin verificación CAS", cls: "badge-unverified" },
  pending: { label: "En proceso", cls: "badge-unverified" },
};

export function notebook({ onReplay, onTogglePause, onOpenLab, onStepChange, onModeChange, isPaused }) {
  const pedagogyHost = byId("pedagogy-card-host");
  const memoryCardsHost = byId("memory-cards-list");
  const memoryHistoryHost = byId("feed");
  const memorySearch = byId("memory-search");

  let activeCard = null;
  let stepIndex = 0;
  let followSpeech = true;
  let liveAudioStepId = null;
  let activeEqId = "";
  let activeCodeLines = [];
  let showDefs = false;
  let expandedAll = false;
  let promptExpanded = false;
  let savedCache = [];

  function getVisibleEquationContext() {
    if (!activeCard?.steps?.length) return null;
    const step = activeCard.steps[Math.max(0, Math.min(stepIndex, activeCard.steps.length - 1))];
    if (!step) return null;
    const blockParts = (step.parts || []).filter((p) => p.block && p.latex);
    const chosen = (activeEqId && blockParts.find((p) => p.eq_id === activeEqId)) || blockParts[0] || (step.equations || [])[0];
    if (!chosen) {
      return { step_id: step.id, step_title: step.title || "", latex: "" };
    }
    return {
      step_id: step.id,
      step_title: step.title || "",
      eq_id: chosen.eq_id || chosen.id || "",
      latex: chosen.latex || "",
    };
  }

  function applyInteractiveHighlights() {
    // 1. Tarjeta activa en lectura
    for (const el of document.querySelectorAll("[data-step]")) {
      el.classList.toggle("reading", Boolean(liveAudioStepId) && el.dataset.step === liveAudioStepId);
    }
    // 2. Resaltado interactivo de ecuaciones (suave sobre la activa, atenuación sutil en secundarias)
    const eqEls = Array.from(pedagogyHost ? pedagogyHost.querySelectorAll(".math-display-wrap[data-eq-id]") : []);
    const hasMatch = Boolean(activeEqId) && eqEls.some((el) => el.dataset.eqId === activeEqId);
    for (const eqEl of eqEls) {
      const isActive = hasMatch && eqEl.dataset.eqId === activeEqId;
      eqEl.classList.toggle("eq-active", isActive);
      eqEl.classList.toggle("eq-dimmed", hasMatch && !isActive);
      if (isActive) {
        eqEl.scrollIntoView({ behavior: "smooth", block: "nearest", inline: "nearest" });
      }
    }
    // 3. Resaltado interactivo de líneas de código
    const lineSet = new Set(activeCodeLines || []);
    for (const ln of (pedagogyHost ? pedagogyHost.querySelectorAll(".code-line[data-line]") : [])) {
      ln.classList.toggle("is-highlighted", lineSet.has(Number(ln.dataset.line)));
    }
  }

  function notifyStep() {
    if (onStepChange) onStepChange(stepIndex, activeCard, getVisibleEquationContext());
  }

  function renderPedagogy() {
    if (!pedagogyHost) return;
    pedagogyHost.replaceChildren();

    if (!activeCard || !activeCard.steps?.length) {
      const empty = node("div", undefined, "pedagogy-empty");
      empty.append(
        node("span", "MODO PEDAGÓGICO", "eyebrow"),
        node("h2", "Listo para demostrar y explicar paso a paso"),
        node("p", "Preguntame sobre ecuaciones de Maxwell, derivadas parciales, EDOs, vectores o análisis dimensional para activar las tarjetas sincronizadas.")
      );
      pedagogyHost.append(empty);
      return;
    }

    const steps = activeCard.steps;
    stepIndex = Math.max(0, Math.min(stepIndex, steps.length - 1));
    const step = steps[stepIndex];
    const val = activeCard.validation || {};
    const badgeSpec = VALIDATION_BADGES[val.status || activeCard.status] || VALIDATION_BADGES.pending;

    const cardEl = node("article", undefined, "step-stage-card");
    cardEl.dataset.step = step.id;

    // Encabezado compacto: etapa + progreso + estado de seguimiento + verificación
    const topMeta = node("div", undefined, "step-card-top");
    const sectionTitle = sanitizePlainCardText(step.title || ROLE_LABELS[step.role] || "DESARROLLO");
    const roleTag = `${sectionTitle.toUpperCase()} · ${stepIndex + 1} / ${steps.length}`;
    topMeta.append(node("span", roleTag, "eyebrow"));

    const topRight = node("div", undefined, "step-card-top-right");
    const followBadge = node(
      "span",
      followSpeech ? "● Seguimiento automático" : "◎ Exploración manual",
      "follow-mode-pill " + (followSpeech ? "is-auto" : "is-manual")
    );
    followBadge.title = followSpeech
      ? "La pizarra avanza conforme SERAPH explica"
      : "Puedes revisar libremente sin que el audio te cambie de etapa";
    topRight.append(followBadge);

    if (val.status && val.status !== "conversational") {
      const badge = node("span", badgeSpec.label, "validation-badge " + badgeSpec.cls);
      topRight.append(badge);
    }
    topMeta.append(topRight);
    cardEl.append(topMeta);

    // Barra visual de progreso de la demostración
    if (steps.length > 1) {
      const prog = node("div", undefined, "board-progress-bar");
      const fill = node("div", undefined, "board-progress-fill");
      fill.style.width = `${Math.round(((stepIndex + 1) / steps.length) * 100)}%`;
      prog.append(fill);
      cardEl.append(prog);
    }

    // Pregunta / título compacto (acotado a 2 líneas por defecto para proteger el área de la pizarra) + índice desplegable
    const headRow = node("div", undefined, "step-head-row");
    const qText = String(activeCard.question || "").trim();
    const qPlain = sanitizePlainCardText(qText);
    const isLongPrompt = qPlain.length > 110 || qText.includes("\n");
    const titleWrap = node("div", undefined, "step-title-wrap");
    const titleEl = node(
      "h2",
      undefined,
      "step-card-title" + (isLongPrompt ? (promptExpanded ? " is-expanded" : " is-clamped") : "")
    );
    appendInlineMarkdown(titleEl, qText);
    titleEl.title = isLongPrompt && !promptExpanded ? qPlain : "";
    titleWrap.append(titleEl);
    if (isLongPrompt) {
      const promptBtn = node(
        "button",
        promptExpanded ? "Ocultar consulta ▴" : "Ver consulta completa ▾",
        "step-prompt-toggle"
      );
      promptBtn.type = "button";
      promptBtn.setAttribute("aria-expanded", String(promptExpanded));
      promptBtn.onclick = () => {
        promptExpanded = !promptExpanded;
        renderPedagogy();
      };
      titleWrap.append(promptBtn);
    }
    headRow.append(titleWrap);

    if (steps.length > 1) {
      const select = document.createElement("select");
      select.className = "step-index-select";
      select.setAttribute("aria-label", "Índice de etapas");
      steps.forEach((st, idx) => {
        const opt = document.createElement("option");
        opt.value = String(idx);
        opt.textContent = `${idx + 1}. ${sanitizePlainCardText(st.title || ROLE_LABELS[st.role] || "Sección")}`;
        if (idx === stepIndex) opt.selected = true;
        select.append(opt);
      });
      select.onchange = () => {
        followSpeech = false;
        stepIndex = Number(select.value);
        notifyStep();
        renderPedagogy();
      };
      headRow.append(select);
    }
    cardEl.append(headRow);

    // Botón para resincronizarse con el audio si el usuario está en exploración manual
    if (!followSpeech && liveAudioStepId && liveAudioStepId !== step.id) {
      const refollowBtn = node("button", "↻ Volver a seguir explicación", "btn-refollow");
      refollowBtn.type = "button";
      refollowBtn.onclick = () => {
        followSpeech = true;
        const liveIdx = steps.findIndex((s) => s.id === liveAudioStepId);
        if (liveIdx >= 0) stepIndex = liveIdx;
        notifyStep();
        renderPedagogy();
      };
      cardEl.append(refollowBtn);
    }

    // Cuerpo principal compacto con scroll interno localizado
    const bodyScroll = node("div", undefined, "step-card-body");

    // Resultado previo visible como contexto compacto al avanzar de etapa (Sección 6)
    if (!expandedAll && stepIndex > 0) {
      const prevStep = steps[stepIndex - 1];
      const prevEq = (prevStep.parts || []).find((p) => p.block && p.mathml);
      if (prevEq || prevStep.title) {
        const prevBox = document.createElement("details");
        prevBox.className = "prev-step-context";
        const sum = document.createElement("summary");
        sum.textContent = `Referencia etapa anterior (${stepIndex}. ${sanitizePlainCardText(prevStep.title || "Paso previo")})`;
        prevBox.append(sum);
        const prevInner = node("div", undefined, "prev-step-inner");
        if (prevEq) {
          const mathWrap = node("div", undefined, "math-scroll-viewport");
          renderRichMath(mathWrap, { parts: [prevEq] });
          prevInner.append(mathWrap);
        } else {
          const prevP = node("p");
          appendInlineMarkdown(prevP, (prevStep.brief || prevStep.spoken || "").slice(0, 180));
          prevInner.append(prevP);
        }
        prevBox.append(prevInner);
        bodyScroll.append(prevBox);
      }
    }

    if (expandedAll) {
      steps.forEach((st, idx) => {
        const sub = node("div", undefined, "expanded-step" + (idx === stepIndex ? " reading" : ""));
        sub.dataset.step = st.id;
        const h4 = node("h4");
        appendInlineMarkdown(h4, `Etapa ${idx + 1} · ${st.title || ROLE_LABELS[st.role] || "Desarrollo"}`);
        sub.append(h4);
        renderRichMath(sub, st, { onExpandEquation: (eq) => onOpenLab(activeCard, eq) });
        if (st.structured_card) renderStructuredScientificCard(sub, st.structured_card);
        bodyScroll.append(sub);
      });
    } else {
      const focusBox = node("div", undefined, "focused-step-content");
      focusBox.dataset.step = step.id;
      renderRichMath(focusBox, step, { onExpandEquation: (eq) => onOpenLab(activeCard, eq) });
      const sc = step.structured_card || (stepIndex === 0 ? activeCard.structured_card : null);
      if (sc) renderStructuredScientificCard(focusBox, sc);
      bodyScroll.append(focusBox);
    }

    // Panel desplegable de definiciones / magnitudes SI renderizadas con KaTeX
    if (showDefs && activeCard.definitions?.length) {
      const defsSec = node("section", undefined, "step-defs-drawer");
      defsSec.append(node("h3", "Magnitudes y símbolos"));
      const grid = node("div", undefined, "defs-grid");
      for (const def of activeCard.definitions) {
        const item = node("div", undefined, "def-item");
        const head = node("div", undefined, "def-head");
        renderDefinitionSymbol(head, def);
        head.append(node("strong", sanitizePlainCardText(def.name || ""), "def-name"), node("span", def.kind || "escalar", "def-kind"));
        item.append(head);
        if (def.meaning) {
          const mp = node("p", undefined, "def-meaning");
          appendInlineMarkdown(mp, def.meaning);
          item.append(mp);
        }
        if (def.units) item.append(node("small", "SI: " + def.units, "def-units"));
        grid.append(item);
      }
      defsSec.append(grid);
      bodyScroll.append(defsSec);
    }

    // Miniatura del diagrama SVG en el último paso o en vista expandida, con acceso directo a Laboratorio
    if ((expandedAll || stepIndex === steps.length - 1 || step.role === "resultado") && activeCard.visuals?.length) {
      const vis = activeCard.visuals[0];
      const fig = node("figure", undefined, "step-visual-preview");
      if (vis.title) fig.append(node("div", vis.title, "visual-title"));
      const svgWrap = node("div", undefined, "visual-svg-wrap");
      appendSafeSvg(svgWrap, vis.svg);
      fig.append(svgWrap);
      if (vis.caption) fig.append(node("figcaption", vis.caption));
      bodyScroll.append(fig);
    }

    // Alerta científica si hubo contradicción dimensional
    if (Array.isArray(val.contradictions) && val.contradictions.length && (stepIndex === steps.length - 1 || expandedAll)) {
      bodyScroll.append(node("p", "Alerta científica: " + val.contradictions.join(" "), "error"));
    }

    cardEl.append(bodyScroll);

    // Barra de controles táctiles de la tarjeta (≥ 44px)
    const navBar = node("div", undefined, "step-controls");

    const prevBtn = node("button", "◀ Anterior", "secondary touch-btn");
    prevBtn.type = "button";
    prevBtn.disabled = stepIndex <= 0;
    prevBtn.onclick = () => {
      followSpeech = false;
      stepIndex = Math.max(0, stepIndex - 1);
      notifyStep();
      renderPedagogy();
    };

    const replayBtn = node("button", "↺ Repetir paso", "secondary touch-btn");
    replayBtn.type = "button";
    replayBtn.disabled = Boolean(step.warning);
    replayBtn.onclick = () => onReplay(activeCard.id, step.id);

    const pauseBtn = node("button", isPaused() ? "▶ Reanudar" : "⏸ Pausar", "secondary touch-btn");
    pauseBtn.type = "button";
    pauseBtn.onclick = async () => {
      const nowPaused = await onTogglePause();
      pauseBtn.textContent = nowPaused ? "▶ Reanudar" : "⏸ Pausar";
    };

    const nextBtn = node("button", "Siguiente ▶", "secondary touch-btn");
    nextBtn.type = "button";
    nextBtn.disabled = stepIndex >= steps.length - 1;
    nextBtn.onclick = () => {
      followSpeech = false;
      stepIndex = Math.min(steps.length - 1, stepIndex + 1);
      notifyStep();
      renderPedagogy();
    };

    navBar.append(prevBtn, replayBtn, pauseBtn, nextBtn);

    const utilBar = node("div", undefined, "step-utils");
    if (activeCard.definitions?.length) {
      const defsBtn = node("button", showDefs ? "Ocultar símbolos" : `Símbolos (${activeCard.definitions.length})`, "ghost-btn");
      defsBtn.type = "button";
      defsBtn.onclick = () => { showDefs = !showDefs; renderPedagogy(); };
      utilBar.append(defsBtn);
    }

    const expandBtn = node("button", expandedAll ? "Vista paso a paso" : "Ver todos los pasos", "ghost-btn");
    expandBtn.type = "button";
    expandBtn.onclick = () => { expandedAll = !expandedAll; renderPedagogy(); };
    utilBar.append(expandBtn);

    const labBtn = node("button", "Laboratorio", "ghost-btn");
    labBtn.type = "button";
    labBtn.onclick = () => onOpenLab(activeCard, null);
    utilBar.append(labBtn);

    const saveBtn = node("button", activeCard._saved ? "Guardada ✓" : "Guardar tarjeta", "ghost-btn");
    saveBtn.type = "button";
    saveBtn.disabled = Boolean(activeCard._saved);
    saveBtn.onclick = async () => {
      try {
        await api("/api/cards/" + activeCard.id, "POST");
        activeCard._saved = true;
        saveBtn.textContent = "Guardada ✓";
        saveBtn.disabled = true;
        await loadSavedCards();
      } catch (err) {
        saveBtn.textContent = err.message;
      }
    };
    utilBar.append(saveBtn);

    cardEl.append(navBar, utilBar);
    pedagogyHost.append(cardEl);
    applyInteractiveHighlights();
  }

  // ---------- Modo Memoria: tarjetas guardadas + búsqueda ----------
  async function loadSavedCards() {
    if (!memoryCardsHost) return;
    try {
      savedCache = await api("/api/cards");
      drawMemoryCards(memorySearch?.value || "");
    } catch (err) {
      memoryCardsHost.replaceChildren(node("p", err.message, "error"));
    }
  }

  function drawMemoryCards(query = "") {
    if (!memoryCardsHost) return;
    const q = query.trim().toLowerCase();
    const filtered = savedCache.filter((c) => !q || (c.title || "").toLowerCase().includes(q));
    memoryCardsHost.replaceChildren();
    if (!filtered.length) {
      memoryCardsHost.append(node("p", q ? "Sin coincidencias en tarjetas guardadas." : "Todavía no guardaste tarjetas científicas.", "hint"));
      return;
    }
    for (const item of filtered) {
      const row = node("div", undefined, "memory-row");
      const openBtn = node("button", undefined, "memory-row-main");
      openBtn.type = "button";
      openBtn.append(node("span", sanitizePlainCardText(item.title), "memory-row-title"), node("span", "›", "memory-row-arrow"));
      openBtn.onclick = async () => {
        try {
          const card = await api("/api/cards/" + item.id);
          card._saved = true;
          activeCard = card;
          stepIndex = 0;
          followSpeech = false;
          expandedAll = false;
          promptExpanded = false;
          notifyStep();
          renderPedagogy();
          if (onModeChange) onModeChange("pedagogy");
        } catch (err) {
          row.append(node("small", err.message, "error"));
        }
      };
      const delBtn = node("button", "✕", "memory-row-del");
      delBtn.type = "button";
      delBtn.title = "Mover tarjeta a la papelera recuperable";
      delBtn.onclick = async () => {
        try {
          await api("/api/cards/" + item.id, "DELETE");
          await loadSavedCards();
        } catch (err) {
          row.append(node("small", err.message, "error"));
        }
      };
      row.append(openBtn, delBtn);
      memoryCardsHost.append(row);
    }
  }

  if (memorySearch) {
    memorySearch.oninput = () => {
      const q = memorySearch.value.trim().toLowerCase();
      drawMemoryCards(q);
      // También filtrar historial visible
      if (memoryHistoryHost) {
        for (const msg of memoryHistoryHost.querySelectorAll(".message")) {
          msg.hidden = Boolean(q) && !msg.textContent.toLowerCase().includes(q);
        }
      }
    };
  }

  function renderStructuredScientificCard(host, sc) {
    if (!sc || typeof sc !== "object") return;
    const wrap = node("div", undefined, "sipe-card-bundle");

    // 1. Magnitudes físicas clave (chips legibles)
    if (Array.isArray(sc.physical_magnitudes) && sc.physical_magnitudes.length) {
      const sec = node("section", undefined, "sipe-section");
      sec.append(node("h4", "Magnitudes físicas verificadas", "sipe-sec-title"));
      const grid = node("div", undefined, "sipe-mag-grid");
      for (const m of sc.physical_magnitudes) {
        const chip = node("div", undefined, "sipe-mag-chip");
        const valEl = node("strong", undefined, "sipe-mag-val");
        appendInlineMarkdown(valEl, m.value || "—");
        chip.append(node("span", sanitizePlainCardText(m.label || ""), "sipe-mag-label"), valEl);
        grid.append(chip);
      }
      sec.append(grid);
      wrap.append(sec);
    }

    // 2. Gráficas científicas vectoriales SVG (espectros, SED, CMD Gaia, histogramas E1)
    if (Array.isArray(sc.charts) && sc.charts.length) {
      const sec = node("section", undefined, "sipe-section");
      sec.append(node("h4", "Gráficas científicas", "sipe-sec-title"));
      for (const ch of sc.charts) {
        if (!ch?.svg) continue;
        const fig = node("figure", undefined, "sipe-chart-card");
        const svgHost = node("div", undefined, "sipe-chart-svg-wrap");
        appendSafeSvg(svgHost, ch.svg);
        fig.append(svgHost);
        if (ch.provenance || ch.units) {
          fig.append(node("figcaption", `${ch.title || "Gráfica"} · Unidades: ${ch.units || "—"} · ${ch.provenance || ""}`));
        }
        sec.append(fig);
      }
      wrap.append(sec);
    }

    // 3. Tablas científicas ordenadas (preservando IDs exactos como texto)
    if (Array.isArray(sc.tables) && sc.tables.length) {
      for (const tb of sc.tables) {
        if (!Array.isArray(tb.rows) || !tb.rows.length) continue;
        const sec = node("section", undefined, "sipe-section");
        sec.append(node("h4", tb.title || "Tabla científica", "sipe-sec-title"));
        const tWrap = node("div", undefined, "sipe-table-wrap");
        const table = document.createElement("table");
        table.className = "sipe-table";
        const thead = document.createElement("thead");
        const trH = document.createElement("tr");
        for (const h of (tb.headers || [])) trH.append(node("th", String(h)));
        thead.append(trH);
        const tbody = document.createElement("tbody");
        for (const row of tb.rows) {
          const tr = document.createElement("tr");
          for (const cell of row) {
            const td = node("td");
            appendInlineMarkdown(td, cell === null || cell === undefined ? "—" : String(cell));
            tr.append(td);
          }
          tbody.append(tr);
        }
        table.append(thead, tbody);
        tWrap.append(table);
        sec.append(tWrap);
        wrap.append(sec);
      }
    }

    // 4. Metodología, Fuentes y Limitaciones científicas explícitas
    const hasMeta = Boolean(sc.methodology) || (Array.isArray(sc.sources) && sc.sources.length) || (Array.isArray(sc.limitations) && sc.limitations.length);
    if (hasMeta) {
      const metaBox = node("section", undefined, "sipe-section sipe-meta-box");
      if (sc.methodology) {
        const mp = node("p", undefined, "sipe-meta-line");
        appendInlineMarkdown(mp, `Metodología: ${sc.methodology}`);
        metaBox.append(mp);
      }
      if (Array.isArray(sc.sources) && sc.sources.length) {
        metaBox.append(node("p", `Fuentes: ${sc.sources.join(" · ")}`, "sipe-meta-line"));
      }
      if (Array.isArray(sc.limitations) && sc.limitations.length) {
        const limUl = node("ul", undefined, "sipe-lim-list");
        for (const lm of sc.limitations) {
          const li = node("li");
          appendInlineMarkdown(li, lm);
          limUl.append(li);
        }
        metaBox.append(node("strong", "Limitaciones y alcance científico:", "sipe-lim-head"), limUl);
      }
      wrap.append(metaBox);
    }

    // 5. Datos técnicos expandibles (RAW_DATA aislado, nunca volcado como texto principal)
    if (sc.raw_data_expandable && Object.keys(sc.raw_data_expandable).length) {
      const det = document.createElement("details");
      det.className = "sipe-raw-details";
      det.append(node("summary", "Datos técnicos expandibles (JSON trazable · RAW_DATA)"));
      const pre = node("pre", JSON.stringify(sc.raw_data_expandable, null, 2), "sipe-raw-pre");
      det.append(pre);
      wrap.append(det);
    }

    if (wrap.childElementCount) host.append(wrap);
  }

  function block(m) {
    if (!activeCard || activeCard.id !== m.response_id) {
      activeCard = {
        id: m.response_id,
        question: m.question,
        steps: [],
        math: Boolean(m.math),
        card_type: m.card_type || "general",
        definitions: [],
        visuals: [],
        equations: [],
      };
      stepIndex = 0;
      followSpeech = true;
      showDefs = false;
      expandedAll = false;
      promptExpanded = false;
    }
    activeCard.math |= Boolean(m.math);
    if (m.card_type) activeCard.card_type = m.card_type;
    // Deduplicación estricta por step.id (Test G)
    const stepId = m.step?.id;
    const existingIdx = stepId ? activeCard.steps.findIndex((s) => s.id === stepId) : -1;
    if (existingIdx >= 0) {
      activeCard.steps[existingIdx] = m.step;
    } else {
      activeCard.steps.push(m.step);
    }
    if (m.step?.structured_card) activeCard.structured_card = m.step.structured_card;

    // Activar Modo Pedagógico SOLO cuando la respuesta lleva tarjetas de sustentación científica/técnica
    if (m.open_pedagogy === true) {
      if (onModeChange) onModeChange("pedagogy");
    }
    notifyStep();
    renderPedagogy();
  }

  function answer(card) {
    activeCard = card;
    if (stepIndex >= (card.steps?.length || 1)) stepIndex = 0;
    notifyStep();
    renderPedagogy();

    // Añadir entrada al historial en Modo Memoria
    if (memoryHistoryHost) {
      byId("empty")?.remove();
      const item = node("article", undefined, "message assistant memory-history-item");
      item.append(
        node("div", "SERAPH", "who"),
        node("p", sanitizePlainCardText(card.question || "").slice(0, 120), "memory-q"),
        node("p", sanitizePlainCardText(card.speech_text || card.steps[0]?.spoken || "").slice(0, 170), "memory-preview")
      );
      const btns = node("div", undefined, "memory-item-actions");
      const openBtn = node("button", "Abrir paso a paso", "secondary");
      openBtn.type = "button";
      openBtn.onclick = () => {
        activeCard = card;
        stepIndex = 0;
        followSpeech = false;
        notifyStep();
        renderPedagogy();
        if (onModeChange) onModeChange("pedagogy");
      };
      const repBtn = node("button", "Repetir voz", "secondary");
      repBtn.type = "button";
      repBtn.onclick = () => onReplay(card.id, null);
      btns.append(openBtn, repBtn);
      item.append(btns);
      memoryHistoryHost.prepend(item);
    }
  }

  function highlightStep(stepId) {
    liveAudioStepId = stepId || null;
    if (!activeCard?.steps?.length || !stepId) {
      activeEqId = "";
      activeCodeLines = [];
      applyInteractiveHighlights();
      return;
    }
    const idx = activeCard.steps.findIndex((s) => s.id === stepId);
    if (idx >= 0 && followSpeech && idx !== stepIndex) {
      stepIndex = idx;
      notifyStep();
      renderPedagogy();
      return;
    }
    if (idx >= 0 && !followSpeech && idx !== stepIndex) {
      // Refrescar solo para mostrar el botón "Volver a seguir explicación" si aún no estaba visible
      if (!pedagogyHost?.querySelector(".btn-refollow")) renderPedagogy();
      return;
    }
    applyInteractiveHighlights();
  }

  function highlightAudioSync(packet) {
    if (!packet) {
      liveAudioStepId = null;
      activeEqId = "";
      activeCodeLines = [];
      applyInteractiveHighlights();
      return;
    }
    liveAudioStepId = packet.step_id || null;
    activeEqId = packet.highlight_eq_id || "";
    activeCodeLines = Array.isArray(packet.highlight_code_lines) ? packet.highlight_code_lines : [];
    highlightStep(liveAudioStepId);
  }

  function focusStepIndex(idx) {
    if (!activeCard?.steps?.length) return;
    followSpeech = false;
    stepIndex = Math.max(0, Math.min(idx, activeCard.steps.length - 1));
    notifyStep();
    renderPedagogy();
  }

  function reset() {
    followSpeech = true;
    liveAudioStepId = null;
    activeEqId = "";
    activeCodeLines = [];
  }

  // Registro de aprendizaje dentro de Modo Memoria
  const learningHost = byId("learning");
  if (learningHost) {
    const form = node("form", undefined, "learning-form");
    const fields = {};
    const labels = {
      confirmed: "Conocimientos confirmados",
      difficulty: "Dificultades observadas",
      pending: "Temas pendientes",
    };
    let revision;
    for (const [key, text] of Object.entries(labels)) {
      const label = node("label", text);
      const area = node("textarea");
      area.maxLength = 1000;
      area.rows = 2;
      area.disabled = true;
      label.append(area);
      form.append(label);
      fields[key] = area;
    }
    const msg = node("small");
    msg.setAttribute("role", "status");
    const loadLearning = async () => {
      const data = await api("/api/learning");
      revision = data.revision;
      for (const key of Object.keys(fields)) {
        fields[key].value = data[key];
        fields[key].disabled = false;
      }
    };
    const submit = node("button", "Guardar registro", "secondary");
    const reloadBtn = node("button", "Recargar", "secondary");
    reloadBtn.type = "button";
    reloadBtn.onclick = () => loadLearning().catch((err) => { msg.textContent = err.message; });
    const actions = node("div", undefined, "actions");
    actions.append(submit, reloadBtn);
    form.append(actions, msg);
    form.onsubmit = async (e) => {
      e.preventDefault();
      if (revision === undefined) return;
      submit.disabled = true;
      try {
        const entries = Object.fromEntries(Object.entries(fields).map(([key, area]) => [key, area.value]));
        const saved = await api("/api/learning", "PUT", { ...entries, revision });
        revision = saved.revision;
        msg.textContent = "Registro guardado.";
      } catch (err) {
        msg.textContent = err.message;
      } finally {
        submit.disabled = false;
      }
    };
    learningHost.append(form);
    loadLearning().catch((err) => { msg.textContent = err.message; });
  }

  renderPedagogy();
  loadSavedCards();

  return {
    block,
    answer,
    reset,
    highlightStep,
    highlightAudioSync,
    focusStepIndex,
    getVisibleEquationContext,
    isFollowSpeech: () => followSpeech,
    setFollowSpeech(flag) {
      followSpeech = Boolean(flag);
      if (followSpeech && liveAudioStepId && activeCard?.steps?.length) {
        const idx = activeCard.steps.findIndex((s) => s.id === liveAudioStepId);
        if (idx >= 0) stepIndex = idx;
      }
      renderPedagogy();
    },
    loadSavedCards,
    setCard(card) {
      activeCard = card;
      stepIndex = 0;
      followSpeech = false;
      expandedAll = false;
      promptExpanded = false;
      notifyStep();
      renderPedagogy();
    },
    clearCards() {
      activeCard = null;
      stepIndex = 0;
      expandedAll = false;
      promptExpanded = false;
      renderPedagogy();
    },
    setExpanded(flag) {
      expandedAll = Boolean(flag);
      renderPedagogy();
    },
    getActiveCard: () => activeCard,
    getStepIndex: () => stepIndex,
    openLatestSaved: async () => {
      await loadSavedCards();
      if (savedCache.length) {
        const card = await api("/api/cards/" + savedCache[0].id);
        card._saved = true;
        activeCard = card;
        stepIndex = 0;
        renderPedagogy();
        return card;
      }
      return activeCard;
    },
  };
}
