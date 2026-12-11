/**
 * SERAPH CAD Studio UI (Fase 5 · Sección 6).
 *
 * Interfaz paramétrica B-Rep conectada al trabajador aislado build123d / OpenCascade OCCT:
 * - Construcción desde lenguaje natural y biblioteca de ejemplos paramétricos.
 * - Modificación interactiva de dimensiones sin perder orientación de cámara.
 * - Vista explosionada de ensamblajes, plano de sección transversal en tiempo real,
 *   medición de distancias punto a punto en mm (Raycaster), árbol de visibilidad de
 *   componentes, exportación STEP (B-Rep exacto) y STL, sincronización holográfica y
 *   adaptador directo para GestureInteractionManager.
 */
import * as THREE from "./vendor/three/three.module.js";
import { OrbitControls } from "./vendor/three/OrbitControls.js";
import {
  applyExplodeFactor,
  buildOrUpdateDynamicGroup,
  disposeObject3D,
} from "./sci3d_renderer.js";

function el(tag, text, cls) {
  const n = document.createElement(tag);
  if (text !== undefined) n.textContent = text;
  if (cls) n.className = cls;
  return n;
}

const QUICK_CAD_EXAMPLES = [
  { id: "raspberry_pi_case", label: "Carcasa Raspberry Pi", prompt: "Diseña una carcasa para Raspberry Pi" },
  { id: "four_hole_bracket", label: "Soporte 4 perforaciones", prompt: "Genera un soporte mecánico con cuatro perforaciones" },
  { id: "robotic_arm", label: "Brazo robótico articulado", prompt: "Construye un brazo robótico articulado" },
  { id: "holographic_capsule_joint", label: "Unión cápsula holográfica", prompt: "Diseña una pieza de unión para la cápsula holográfica" },
  { id: "hydraulic_conduit", label: "Conducto hidráulico", prompt: "Representa un conducto de una instalación hidráulica" },
];

export function mountCadStudio(container, { initialModel = null, gestureManager = null, onNotice, onSetRendererSuspended } = {}) {
  container.replaceChildren();
  let active = true;
  let manipulationMode = "object"; // "object" (rotación 360° libre por cuaterniones) | "orbit" (cámara orbital)
  let activeModel = initialModel || null;
  let explodeFactor = 0.0;
  let sectionEnabled = false;
  let sectionAxis = "y";
  let sectionOffset = 0.0;
  let measureMode = false;
  let measurePts = [];
  let selectedCompIdx = -1;
  let rebuildTimer = 0;
  let renderFrames = 0;
  let fpsWindowStart = performance.now();
  let currentFps = 0;
  const holoChannel = typeof BroadcastChannel !== "undefined" ? new BroadcastChannel("seraph-hologram-sync") : null;

  const root = el("div", undefined, "sim3d-workbench cad-workbench");
  const viewportWrap = el("div", undefined, "sim3d-viewport-wrap");
  const canvasHost = el("div", undefined, "sim3d-canvas-host");
  canvasHost.id = "cad-canvas-host";

  const hudTop = el("div", undefined, "sim3d-hud-top");
  const engineBadge = el("span", "CAD · build123d / OCCT B-Rep", "sim3d-status-pill");
  engineBadge.dataset.level = "detected";
  const metricsBadge = el("span", "Listo para diseñar", "sim3d-fsm-badge");
  metricsBadge.id = "cad-metrics-badge";
  const measureBadge = el("span", "Medición: inactiva", "sim3d-mode-badge");
  measureBadge.id = "cad-measure-badge";
  hudTop.append(engineBadge, metricsBadge, measureBadge);

  const hudBottom = el("div", undefined, "sim3d-hud-bottom");
  const disclaimerSpan = el(
    "span",
    "Geometría B-Rep (STEP/STL) ≠ simulación estructural/térmica/CFD · Ratón/gestos activos.",
    "sim3d-hint"
  );
  const fpsSpan = el("span", "Render CAD: -- FPS", "sim3d-perf");
  fpsSpan.id = "cad-perf-badge";
  hudBottom.append(disclaimerSpan, fpsSpan);

  viewportWrap.append(canvasHost, hudTop, hudBottom);

  // --- Panel derecho CAD Studio ---
  const panel = el("aside", undefined, "sim3d-panel cad-panel");
  panel.setAttribute("aria-label", "Controles de SERAPH CAD Studio");

  const panelHead = el("div", undefined, "sim3d-panel-head");
  panelHead.append(
    el("h3", "SERAPH CAD STUDIO"),
    el("small", "Modelado paramétrico B-Rep aislado · STEP / STL / Three.js", "sim3d-panel-sub")
  );

  // Botón de control gestual 3D directo para CAD Studio (comparte el único MediaPipe)
  const cadGestureBtn = el(
    "button",
    gestureManager?.getStatus?.()?.universalEnabled ? "Desactivar control gestual 3D" : "Activar control gestual 3D",
    "sim3d-toggle-btn" + (gestureManager?.getStatus?.()?.universalEnabled ? " active" : "")
  );
  cadGestureBtn.id = "cad-gesture-toggle";
  cadGestureBtn.type = "button";
  cadGestureBtn.setAttribute("aria-pressed", String(Boolean(gestureManager?.getStatus?.()?.universalEnabled)));
  cadGestureBtn.onclick = async () => {
    if (!gestureManager) return;
    gestureManager.setActiveTarget({ moduleId: "cad", objectId: activeModel?.model_id || null });
    const next = !gestureManager.getStatus().universalEnabled;
    await gestureManager.setUniversalEnabled(next, { openCameraIfNeeded: true });
    cadGestureBtn.classList.toggle("active", next);
    cadGestureBtn.setAttribute("aria-pressed", String(next));
    cadGestureBtn.textContent = next ? "Desactivar control gestual 3D" : "Activar control gestual 3D";
  };

  // Selector de modo de rotación 360° libre (sin límite 180°) + restablecer vista
  const rotModeRow = el("div", undefined, "sim3d-seg-row sim3d-ops-row");
  const cadModeObjBtn = el("button", "Rotar 360° libre", "sim3d-seg active");
  cadModeObjBtn.id = "cad-mode-object";
  cadModeObjBtn.type = "button";
  const cadModeOrbBtn = el("button", "Órbita cámara", "sim3d-seg");
  cadModeOrbBtn.id = "cad-mode-orbit";
  cadModeOrbBtn.type = "button";
  const cadResetViewBtn = el("button", "↺ Vista", "sim3d-seg");
  cadResetViewBtn.id = "cad-reset-view";
  cadResetViewBtn.type = "button";
  cadModeObjBtn.onclick = () => {
    manipulationMode = "object";
    cadModeObjBtn.classList.add("active");
    cadModeOrbBtn.classList.remove("active");
  };
  cadModeOrbBtn.onclick = () => {
    manipulationMode = "orbit";
    cadModeOrbBtn.classList.add("active");
    cadModeObjBtn.classList.remove("active");
  };
  cadResetViewBtn.onclick = () => {
    if (camera && controls) {
      camera.position.copy(DEFAULT_CAM);
      controls.target.copy(DEFAULT_TARGET);
      camera.lookAt(DEFAULT_TARGET);
      controls.update();
    }
    if (targetGroup) targetGroup.quaternion.identity();
    broadcastHologramSync("state");
  };
  rotModeRow.append(cadModeObjBtn, cadModeOrbBtn, cadResetViewBtn);

  // Prompt + ejemplos
  const promptSec = el("div", undefined, "sim3d-section sim3d-gen-sec");
  promptSec.append(el("span", "DISEÑO PARAMÉTRICO LIBRE (CUALQUIER PIEZA B-REP)", "sim3d-sec-lbl"));
  const promptRow = el("div", undefined, "sim3d-cam-row");
  const promptInp = document.createElement("input");
  promptInp.type = "text";
  promptInp.id = "cad-prompt-input";
  promptInp.className = "sim3d-select";
  promptInp.placeholder = "Ej: engranaje 20 dientes, disipador 8 aletas, dron, CubeSat 1U, tuerca M12…";
  const buildBtn = el("button", "Construir", "sim3d-seg active");
  buildBtn.id = "cad-build-btn";
  buildBtn.type = "button";
  promptRow.append(promptInp, buildBtn);

  const exWrap = el("div", undefined, "cad-examples-wrap");
  for (const ex of QUICK_CAD_EXAMPLES) {
    const b = el("button", ex.label, "sim3d-seg cad-ex-btn");
    b.type = "button";
    b.dataset.cadTemplate = ex.id;
    b.onclick = () => {
      promptInp.value = ex.prompt;
      void buildFromPrompt(ex.prompt);
    };
    exWrap.append(b);
  }
  promptSec.append(promptRow, exWrap);

  // Parámetros editables
  const paramsSec = el("div", undefined, "sim3d-section");
  paramsSec.append(el("span", "DIMENSIONES PARAMÉTRICAS (mm / °)", "sim3d-sec-lbl"));
  const paramsHost = el("div", undefined, "sim3d-dyn-params");
  paramsHost.id = "cad-params-host";
  paramsSec.append(paramsHost);

  // Inspección: explosión, sección transversal, medición, holograma
  const inspectSec = el("div", undefined, "sim3d-section");
  inspectSec.append(el("span", "INSPECCIÓN, SECCIÓN Y MEDICIÓN", "sim3d-sec-lbl"));

  function makeRange(id, label, min, max, step, val, onInput) {
    const wrap = el("label", undefined, "sim3d-range-row");
    const head = el("span", undefined, "sim3d-range-head");
    const out = el("strong", String(val));
    head.append(el("span", label), out);
    const inp = document.createElement("input");
    inp.type = "range";
    inp.id = id;
    inp.min = String(min);
    inp.max = String(max);
    inp.step = String(step);
    inp.value = String(val);
    inp.oninput = () => {
      out.textContent = Number(inp.value).toFixed(step < 0.1 ? 2 : 1);
      onInput(Number(inp.value));
    };
    wrap.append(head, inp);
    return { wrap, inp, out };
  }

  const explodeCtrl = makeRange("cad-explode-range", "Vista explosionada", 0, 1.5, 0.05, 0, (v) => {
    explodeFactor = v;
    if (cadGroup) applyExplodeFactor(cadGroup, explodeFactor);
    broadcastHologramSync("state");
  });

  const toolRow = el("div", undefined, "sim3d-seg-row sim3d-ops-row");
  const secBtn = el("button", "✂ Sección", "sim3d-seg");
  secBtn.id = "cad-section-btn";
  secBtn.type = "button";
  const secAxisSel = document.createElement("select");
  secAxisSel.id = "cad-section-axis";
  secAxisSel.className = "sim3d-select";
  secAxisSel.style.width = "64px";
  secAxisSel.append(new Option("Eje Y", "y"), new Option("Eje X", "x"), new Option("Eje Z", "z"));
  const measureBtn = el("button", "📏 Medir (mm)", "sim3d-seg");
  measureBtn.id = "cad-measure-btn";
  measureBtn.type = "button";
  const holoBtn = el("button", "◫ Holograma", "sim3d-seg");
  holoBtn.id = "cad-holo-btn";
  holoBtn.type = "button";
  toolRow.append(secBtn, secAxisSel, measureBtn, holoBtn);

  const secOffsetCtrl = makeRange("cad-section-offset", "Plano de corte", -2.5, 2.5, 0.05, 0, (v) => {
    sectionOffset = v;
    updateClippingPlane();
  });
  secOffsetCtrl.wrap.hidden = true;
  inspectSec.append(explodeCtrl.wrap, toolRow, secOffsetCtrl.wrap);

  // Árbol de componentes
  const compSec = el("div", undefined, "sim3d-section");
  compSec.append(el("span", "COMPONENTES DEL ENSAMBLAJE", "sim3d-sec-lbl"));
  const compList = el("div", undefined, "cad-comp-list");
  compList.id = "cad-comp-list";
  compSec.append(compList);

  // Exportación B-Rep STEP / STL
  const exportSec = el("div", undefined, "sim3d-section");
  exportSec.append(el("span", "EXPORTACIÓN CAD (B-REP EXACTO vs MALLA)", "sim3d-sec-lbl"));
  const expRow = el("div", undefined, "sim3d-seg-row");
  const stepLink = el("a", "⬇ STEP (B-Rep)", "sim3d-seg cad-export-link");
  stepLink.id = "cad-export-step";
  stepLink.href = "#";
  stepLink.setAttribute("download", "");
  const stlLink = el("a", "⬇ STL (Malla)", "sim3d-seg cad-export-link");
  stlLink.id = "cad-export-stl";
  stlLink.href = "#";
  stlLink.setAttribute("download", "");
  expRow.append(stepLink, stlLink);
  const metaNote = el("div", "Selecciona o dicta un diseño para generar el sólido paramétrico.", "sim3d-sci-meta");
  metaNote.id = "cad-meta-note";
  exportSec.append(expRow, metaNote);

  panel.append(panelHead, cadGestureBtn, rotModeRow, promptSec, paramsSec, inspectSec, compSec, exportSec);
  root.append(viewportWrap, panel);
  container.append(root);

  // --- Motor Three.js con plano de corte local y Raycaster ---
  let renderer = null;
  let scene = null;
  let camera = null;
  let controls = null;
  let targetGroup = null;
  let cadGroup = null;
  let measureGroup = null;
  let rafId = 0;
  const clipPlane = new THREE.Plane(new THREE.Vector3(0, -1, 0), 0);
  const raycaster = new THREE.Raycaster();
  const pointer = new THREE.Vector2();
  const DEFAULT_CAM = new THREE.Vector3(5.0, 4.0, 5.4);
  const DEFAULT_TARGET = new THREE.Vector3(0, 0, 0);

  try {
    renderer = new THREE.WebGLRenderer({ antialias: true, alpha: false, powerPreference: "default" });
    renderer.setPixelRatio(Math.min(window.devicePixelRatio || 1, 1.5));
    renderer.setClearColor(0x071018, 1);
    renderer.localClippingEnabled = true;
    renderer.domElement.className = "sim3d-webgl-canvas";
    canvasHost.append(renderer.domElement);

    scene = new THREE.Scene();
    camera = new THREE.PerspectiveCamera(42, 16 / 10, 0.1, 100);
    camera.position.copy(DEFAULT_CAM);

    controls = new OrbitControls(camera, renderer.domElement);
    controls.enableDamping = true;
    controls.dampingFactor = 0.08;
    controls.minDistance = 2.0;
    controls.maxDistance = 20.0;
    controls.target.copy(DEFAULT_TARGET);
    controls.update();

    scene.add(new THREE.AmbientLight(0xdbeafe, 0.78));
    const l1 = new THREE.DirectionalLight(0xffffff, 1.2);
    l1.position.set(6, 10, 8);
    scene.add(l1);
    const l2 = new THREE.DirectionalLight(0x38bdf8, 0.6);
    l2.position.set(-7, -3, -6);
    scene.add(l2);

    const grid = new THREE.GridHelper(8, 16, 0x334155, 0x162432);
    grid.position.y = -2.2;
    scene.add(grid);
    const axes = new THREE.AxesHelper(3.0);
    axes.position.y = -2.18;
    scene.add(axes);

    targetGroup = new THREE.Group();
    scene.add(targetGroup);
    measureGroup = new THREE.Group();
    targetGroup.add(measureGroup);
  } catch (err) {
    metaNote.textContent = "WebGL no disponible para CAD Studio: " + (err?.message || err);
  }

  function updateClippingPlane() {
    if (sectionAxis === "x") clipPlane.normal.set(-1, 0, 0);
    else if (sectionAxis === "z") clipPlane.normal.set(0, 0, -1);
    else clipPlane.normal.set(0, -1, 0);
    clipPlane.constant = sectionOffset;
    if (!cadGroup) return;
    cadGroup.traverse((obj) => {
      if (obj.isMesh && obj.material) {
        obj.material.clippingPlanes = sectionEnabled ? [clipPlane] : [];
        obj.material.needsUpdate = true;
      }
    });
  }

  function clearMeasurements() {
    measurePts = [];
    if (measureGroup) {
      while (measureGroup.children.length) {
        const c = measureGroup.children[0];
        measureGroup.remove(c);
        disposeObject3D(c);
      }
    }
    measureBadge.textContent = measureMode ? "Medición: haz clic en 2 puntos" : "Medición: inactiva";
  }

  function broadcastHologramSync(kind = "state") {
    if (!holoChannel || !camera || !controls || !targetGroup) return;
    try {
      const msg = {
        type: kind === "scene" ? "hologram_scene" : "hologram_transform",
        source: "cad",
        ts: Date.now(),
        cameraPos: [camera.position.x, camera.position.y, camera.position.z],
        cameraTarget: [controls.target.x, controls.target.y, controls.target.z],
        objectQuat: [targetGroup.quaternion.x, targetGroup.quaternion.y, targetGroup.quaternion.z, targetGroup.quaternion.w],
        explodeFactor,
      };
      if (kind === "scene" && activeModel) msg.scene = activeModel;
      holoChannel.postMessage(msg);
    } catch {}
  }

  function renderComponentTree(model) {
    compList.replaceChildren();
    const comps = model?.components || [];
    comps.forEach((c, idx) => {
      const row = el("div", undefined, "cad-comp-row");
      const chk = document.createElement("input");
      chk.type = "checkbox";
      chk.checked = true;
      chk.onchange = () => {
        const node = cadGroup?.children?.[idx];
        if (node) node.visible = chk.checked;
      };
      const sw = el("span", "", "cad-swatch");
      sw.style.background = c.color || "#38bdf8";
      const lbl = el("span", `${c.name} (${c.size_mm?.map((v) => Math.round(v)).join("×")} mm)`, "cad-comp-name");
      row.append(chk, sw, lbl);
      compList.append(row);
    });
  }

  function renderParamSliders(model) {
    paramsHost.replaceChildren();
    const params = model?.parameters || {};
    for (const [key, spec] of Object.entries(params)) {
      const val = Number(spec?.value ?? 10);
      const pmin = Number(spec?.min ?? 1);
      const pmax = Number(spec?.max ?? 100);
      const step = Number(spec?.step ?? 1);
      const lbl = `${spec?.label || key}${spec?.unit ? ` (${spec.unit})` : ""}`;
      const row = makeRange(`cad-param-${key}`, lbl, pmin, pmax, step, val, (nextVal) => {
        clearTimeout(rebuildTimer);
        rebuildTimer = setTimeout(() => {
          void mutateDimensions({ [key]: nextVal });
        }, 220);
      });
      paramsHost.append(row.wrap);
    }
  }

  function loadModel(model, { preserveCamera = false } = {}) {
    if (!model || !targetGroup) return false;
    activeModel = model;
    clearMeasurements();
    if (cadGroup) {
      targetGroup.remove(cadGroup);
      disposeObject3D(cadGroup);
      cadGroup = null;
    }
    if (!preserveCamera) {
      targetGroup.quaternion.identity();
      explodeFactor = 0;
      explodeCtrl.inp.value = "0";
      explodeCtrl.out.textContent = "0.00";
    }
    const { group } = buildOrUpdateDynamicGroup(null, model);
    cadGroup = group;
    targetGroup.add(cadGroup);
    applyExplodeFactor(cadGroup, explodeFactor);
    updateClippingPlane();

    renderParamSliders(model);
    renderComponentTree(model);

    const sz = model.overall_bbox_mm?.size || [0, 0, 0];
    metricsBadge.textContent = `${sz.map((x) => x.toFixed(1)).join(" × ")} mm · ${Math.round(model.total_volume_mm3 || 0)} mm³`;
    stepLink.href = model.exports?.step_url || "#";
    stepLink.setAttribute("download", `${model.model_id}.step`);
    stepLink.textContent = `⬇ STEP (${Math.max(1, Math.round((model.exports?.step_bytes || 0) / 1024))} KB)`;
    stlLink.href = model.exports?.stl_url || "#";
    stlLink.setAttribute("download", `${model.model_id}.stl`);
    stlLink.textContent = `⬇ STL (${Math.max(1, Math.round((model.exports?.stl_bytes || 0) / 1024))} KB)`;
    const srcTag = model.design_source === "gemini_generative_brep" || model.design_source === "gemini_generative_brep_repaired"
      ? "Diseño generativo IA + OCCT B-Rep"
      : (model.design_source === "parametric_procedural_brep" ? "Motor paramétrico libre OCCT B-Rep" : "OCCT B-Rep");
    metaNote.textContent = `${model.title} [${srcTag}] · ${model.components?.length || 1} pieza(s) · ${model.total_triangles || 0} triángulos · ${model.compute_ms || 0} ms. ${model.disclaimer || ""}`;

    broadcastHologramSync("scene");
    return true;
  }

  async function buildFromPrompt(promptText) {
    const q = String(promptText || promptInp.value || "").trim();
    if (!q) return null;
    buildBtn.disabled = true;
    metricsBadge.textContent = "Diseñando geometría B-Rep…";
    metaNote.textContent = "Formulando ensamblaje CAD paramétrico y compilando sólido exacto en OpenCascade…";
    try {
      const r = await fetch("/api/cad/build", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ prompt: q }),
      });
      const data = await r.json();
      if (!r.ok || !data?.model) throw new Error(data?.detail || "Error al generar modelo CAD.");
      loadModel(data.model, { preserveCamera: false });
      return data.model;
    } catch (err) {
      const msg = err?.message || String(err);
      metaNote.textContent = `Error CAD: ${msg}`;
      metricsBadge.textContent = "Error CAD";
      onNotice?.(msg, "error");
      return null;
    } finally {
      buildBtn.disabled = false;
    }
  }

  async function mutateDimensions(updates = {}) {
    if (!activeModel) return null;
    metricsBadge.textContent = "Recalculando B-Rep…";
    try {
      const r = await fetch("/api/cad/mutate", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ model_id: activeModel.model_id, parameters: updates }),
      });
      const data = await r.json();
      if (!r.ok || !data?.model) throw new Error(data?.detail || "No se pudo actualizar la dimensión CAD.");
      loadModel(data.model, { preserveCamera: true });
      return data.model;
    } catch (err) {
      onNotice?.(err?.message || String(err), "error");
      return null;
    }
  }

  // Medición de distancia punto a punto en mm sobre el sólido
  if (renderer?.domElement) {
    renderer.domElement.addEventListener("pointerdown", (ev) => {
      if (!measureMode || !cadGroup || !camera || !activeModel) return;
      const rect = renderer.domElement.getBoundingClientRect();
      pointer.x = ((ev.clientX - rect.left) / rect.width) * 2 - 1;
      pointer.y = -((ev.clientY - rect.top) / rect.height) * 2 + 1;
      raycaster.setFromCamera(pointer, camera);
      const hits = raycaster.intersectObjects(cadGroup.children, true);
      if (!hits.length) return;
      const localPt = targetGroup.worldToLocal(hits[0].point.clone());
      if (measurePts.length >= 2) clearMeasurements();
      measurePts.push(localPt);
      const dot = new THREE.Mesh(
        new THREE.SphereGeometry(0.06, 12, 10),
        new THREE.MeshBasicMaterial({ color: 0xfbbf24 })
      );
      dot.position.copy(localPt);
      measureGroup.add(dot);
      if (measurePts.length === 2) {
        const lineGeom = new THREE.BufferGeometry().setFromPoints(measurePts);
        measureGroup.add(new THREE.Line(lineGeom, new THREE.LineBasicMaterial({ color: 0xfbbf24 })));
        const unitsPerMm = Number(activeModel.vis_scale_units_per_mm) || 0.05;
        const distMm = measurePts[0].distanceTo(measurePts[1]) / unitsPerMm;
        measureBadge.textContent = `Distancia medida: ${distMm.toFixed(2)} mm`;
      } else {
        measureBadge.textContent = "Punto 1 marcado · elige punto 2";
      }
    });
  }

  buildBtn.onclick = () => void buildFromPrompt();
  promptInp.onkeydown = (ev) => {
    if (ev.key === "Enter") { ev.preventDefault(); void buildFromPrompt(); }
  };
  secBtn.onclick = () => {
    sectionEnabled = !sectionEnabled;
    secBtn.classList.toggle("active", sectionEnabled);
    secOffsetCtrl.wrap.hidden = !sectionEnabled;
    updateClippingPlane();
  };
  secAxisSel.onchange = () => {
    sectionAxis = secAxisSel.value;
    updateClippingPlane();
  };
  measureBtn.onclick = () => {
    measureMode = !measureMode;
    measureBtn.classList.toggle("active", measureMode);
    clearMeasurements();
  };
  holoBtn.onclick = () => {
    window.open("/hologram", "seraph_hologram_output", "width=1080,height=760,menubar=no,toolbar=no,location=no,status=no");
    setTimeout(() => broadcastHologramSync("scene"), 450);
  };
  if (holoChannel) {
    holoChannel.onmessage = (ev) => {
      if (ev?.data?.type === "hologram_request_sync" && activeModel) {
        broadcastHologramSync("scene");
      }
    };
  }
  controls?.addEventListener?.("change", () => broadcastHologramSync("state"));

  function resize() {
    if (!renderer || !camera) return;
    const rect = canvasHost.getBoundingClientRect();
    const w = Math.max(240, Math.floor(rect.width));
    const h = Math.max(200, Math.floor(rect.height));
    camera.aspect = w / h;
    camera.updateProjectionMatrix();
    renderer.setSize(w, h, false);
  }
  const ro = new ResizeObserver(resize);
  ro.observe(canvasHost);
  resize();

  const _spherical = new THREE.Spherical();
  const _offset = new THREE.Vector3();
  const _camUp = new THREE.Vector3();
  const _camRight = new THREE.Vector3();
  const _camForward = new THREE.Vector3();
  const _qYaw = new THREE.Quaternion();
  const _qPitch = new THREE.Quaternion();
  const _qRoll = new THREE.Quaternion();

  function applyRotation({ dYaw = 0, dPitch = 0, dRoll = 0 } = {}) {
    if (!camera || !controls || !targetGroup) return;
    if (manipulationMode === "object") {
      // Rotación libre 360° × 360° × 360° por cuaterniones (cero límite 180° en X, Y o Z)
      _camUp.set(0, 1, 0).applyQuaternion(camera.quaternion).normalize();
      _camRight.set(1, 0, 0).applyQuaternion(camera.quaternion).normalize();
      _camForward.set(0, 0, -1).applyQuaternion(camera.quaternion).normalize();
      _qYaw.setFromAxisAngle(_camUp, dYaw);
      _qPitch.setFromAxisAngle(_camRight, dPitch);
      _qRoll.setFromAxisAngle(_camForward, dRoll);
      targetGroup.quaternion.premultiply(_qYaw).premultiply(_qPitch).premultiply(_qRoll).normalize();
    } else {
      _offset.copy(camera.position).sub(controls.target);
      _spherical.setFromVector3(_offset);
      _spherical.theta -= dYaw;
      const desiredPhi = _spherical.phi - dPitch;
      const clampedPhi = Math.max(0.06, Math.min(Math.PI - 0.06, desiredPhi));
      const overflowPitch = clampedPhi - desiredPhi;
      _spherical.phi = clampedPhi;
      _offset.setFromSpherical(_spherical);
      camera.position.copy(controls.target).add(_offset);
      camera.lookAt(controls.target);
      controls.update();
      if (Math.abs(overflowPitch) > 1e-5 || Math.abs(dRoll) > 1e-5) {
        _camRight.set(1, 0, 0).applyQuaternion(camera.quaternion).normalize();
        _camForward.set(0, 0, -1).applyQuaternion(camera.quaternion).normalize();
        _qPitch.setFromAxisAngle(_camRight, overflowPitch);
        _qRoll.setFromAxisAngle(_camForward, dRoll);
        targetGroup.quaternion.premultiply(_qPitch).premultiply(_qRoll).normalize();
      }
    }
    broadcastHologramSync("state");
  }
  function applyZoom(factor = 1.0) {
    if (!camera || !controls) return false;
    const f = Math.max(0.75, Math.min(1.35, Number(factor) || 1.0));
    _offset.copy(camera.position).sub(controls.target);
    const minD = Math.max(1.8, controls.minDistance || 2.0);
    const maxD = Math.min(22.0, controls.maxDistance || 20.0);
    _offset.setLength(Math.max(minD, Math.min(maxD, _offset.length() * f)));
    camera.position.copy(controls.target).add(_offset);
    camera.lookAt(controls.target);
    controls.update();
    broadcastHologramSync("state");
    return true;
  }
  const _panDelta = new THREE.Vector3();
  function applyPan({ dx = 0, dy = 0 } = {}) {
    if (!camera || !controls) return false;
    const dist = Math.max(1.5, camera.position.distanceTo(controls.target));
    const scale = dist * 0.42;
    _camRight.set(1, 0, 0).applyQuaternion(camera.quaternion).normalize();
    _camUp.set(0, 1, 0).applyQuaternion(camera.quaternion).normalize();
    _panDelta.set(0, 0, 0)
      .addScaledVector(_camRight, -(Number(dx) || 0) * scale)
      .addScaledVector(_camUp, (Number(dy) || 0) * scale);
    const nextTarget = controls.target.clone().add(_panDelta);
    if (nextTarget.length() > 14.0) {
      nextTarget.setLength(14.0);
      _panDelta.copy(nextTarget).sub(controls.target);
    }
    controls.target.add(_panDelta);
    camera.position.add(_panDelta);
    camera.lookAt(controls.target);
    controls.update();
    broadcastHologramSync("state");
    return true;
  }

  function renderLoop() {
    if (!active || !renderer || !scene || !camera) { rafId = 0; return; }
    rafId = requestAnimationFrame(renderLoop);
    if (document.hidden) return;
    controls?.update();
    renderer.render(scene, camera);
    renderFrames++;
    const now = performance.now();
    if (now - fpsWindowStart >= 1000) {
      currentFps = Math.round((renderFrames * 1000) / (now - fpsWindowStart));
      renderFrames = 0;
      fpsWindowStart = now;
      fpsSpan.textContent = `Render CAD: ${currentFps} FPS`;
    }
  }

  let cadGestureStatusTimer = 0;
  if (gestureManager) {
    gestureManager.setActiveTarget({ moduleId: "cad", objectId: activeModel?.model_id || null });
    cadGestureStatusTimer = setInterval(() => {
      if (!active) return;
      const g = gestureManager.getStatus();
      const ctrlSnap = gestureManager.getController?.()?.getState?.();
      cadGestureBtn.classList.toggle("active", Boolean(g.universalEnabled));
      cadGestureBtn.setAttribute("aria-pressed", String(Boolean(g.universalEnabled)));
      cadGestureBtn.textContent = g.universalEnabled ? "Desactivar control gestual 3D" : "Activar control gestual 3D";
      if (g.universalEnabled && ctrlSnap) {
        engineBadge.textContent = `CAD 3D · ${ctrlSnap.uiStatus} (${ctrlSnap.fsmState} · Pinza ${ctrlSnap.pinchRatio.toFixed(2)})`;
        engineBadge.dataset.level = ctrlSnap.fsmState === "ROTATING" ? "manipulating" : (ctrlSnap.fsmState === "GRABBING" ? "detected" : "searching");
      } else {
        engineBadge.textContent = "CAD · build123d / OCCT B-Rep";
        engineBadge.dataset.level = "detected";
      }
    }, 200);
  }

  try { onSetRendererSuspended?.(true); } catch {}
  rafId = requestAnimationFrame(renderLoop);
  if (activeModel) {
    loadModel(activeModel, { preserveCamera: false });
  } else {
    void fetch("/api/cad/state")
      .then((r) => (r.ok ? r.json() : null))
      .then((d) => {
        if (d?.active) loadModel(d.active, { preserveCamera: false });
        else void buildFromPrompt(QUICK_CAD_EXAMPLES[1].prompt);
      })
      .catch(() => {});
  }

  const api = {
    loadModel,
    buildFromPrompt,
    mutateDimensions,
    applyRotation,
    applyZoom,
    applyPan,
    nudgeExplode(deltaNorm = 0) {
      explodeFactor = Math.max(0, Math.min(1.5, explodeFactor + Number(deltaNorm || 0) * 0.5));
      explodeCtrl.inp.value = explodeFactor.toFixed(2);
      explodeCtrl.out.textContent = explodeFactor.toFixed(2);
      if (cadGroup) applyExplodeFactor(cadGroup, explodeFactor);
      broadcastHologramSync("state");
      return explodeFactor;
    },
    cycleSelection() {
      const comps = activeModel?.components || [];
      if (!comps.length) return null;
      selectedCompIdx = (selectedCompIdx + 1) % comps.length;
      measureBadge.textContent = `Pieza: ${comps[selectedCompIdx].name}`;
      return comps[selectedCompIdx].id;
    },
    broadcastHologramSync,
    getModel: () => activeModel,
    getFps: () => currentFps,
    destroy() {
      active = false;
      if (rafId) { cancelAnimationFrame(rafId); rafId = 0; }
      if (cadGestureStatusTimer) { clearInterval(cadGestureStatusTimer); cadGestureStatusTimer = 0; }
      clearTimeout(rebuildTimer);
      ro.disconnect();
      try { holoChannel?.close?.(); } catch {}
      try { onSetRendererSuspended?.(false); } catch {}
      if (cadGroup) disposeObject3D(cadGroup);
      if (measureGroup) disposeObject3D(measureGroup);
      controls?.dispose?.();
      renderer?.dispose?.();
      renderer?.domElement?.remove?.();
      if (window.__SERAPH_CAD__ === api) delete window.__SERAPH_CAD__;
    },
  };
  window.__SERAPH_CAD__ = api;
  return api;
}
