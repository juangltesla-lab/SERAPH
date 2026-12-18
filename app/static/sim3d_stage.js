/**
 * SERAPH Simulación 3D + Panel de Control Gestual (FASE 3, FASE 4 y FASE 5).
 *
 * - Motor Three.js 0.187.0 (MIT) + OrbitControls locales bajo CSP estricta ('self').
 * - Dos objetos científicos seleccionables:
 *     1. Superficie matemática 3D interactiva (onda radial, silla de montar, campana, paraboloide).
 *     2. Pieza mecánica 3D articulada con marcadores de orientación (para probar rotación de objeto).
 * - Dos modos de manipulación independientes:
 *     1. Rotación orbital de cámara (sincronizada con OrbitControls).
 *     2. Rotación de objeto por cuaterniones (libre de gimbal lock).
 * - Control manual (ratón, rueda, teclado, táctil) siempre activo e independiente de los gestos.
 * - Suspende efectos decorativos pesados (Ophanim) mientras el visor 3D está visible.
 */
import * as THREE from "./vendor/three/three.module.js";
import { OrbitControls } from "./vendor/three/OrbitControls.js";
import {
  createGestureController,
  GESTURE_FSM,
  GESTURE_UI_STATUS,
  HAND_CONNECTIONS,
} from "./gesture_controller.js";
import {
  applyRepresentationMode,
  applyTemporalInterpolation,
  buildOrUpdateDynamicGroup,
  computeCameraFraming,
  disposeObject3D,
} from "./sci3d_renderer.js";
import { studioStore } from "./studio_store.js";
import { renderUniversalMath } from "./markdown_math.js";

function el(tag, text, cls) {
  const n = document.createElement(tag);
  if (text !== undefined) n.textContent = text;
  if (cls) n.className = cls;
  return n;
}

const SURFACE_PRESETS = {
  ripple: {
    label: "z = sin(√(x²+y²)) · Onda radial",
    fn: (x, y) => {
      const r = Math.hypot(x, y);
      return 1.35 * Math.sin(r * 1.45) / (1 + 0.14 * r);
    },
  },
  saddle: {
    label: "z = 0.25(x² − y²) · Paraboloide hiperbólico",
    fn: (x, y) => 0.22 * (x * x - y * y),
  },
  gaussian: {
    label: "z = 2.2·exp(−0.22(x²+y²)) · Campana gaussiana",
    fn: (x, y) => 2.2 * Math.exp(-0.22 * (x * x + y * y)),
  },
  paraboloid: {
    label: "z = 0.2(x² + y²) − 1.4 · Paraboloide elíptico",
    fn: (x, y) => 0.18 * (x * x + y * y) - 1.35,
  },
};

function buildSurfaceMesh(presetKey = "ripple") {
  const spec = SURFACE_PRESETS[presetKey] || SURFACE_PRESETS.ripple;
  const seg = 54;
  const span = 6.2;
  const geom = new THREE.PlaneGeometry(span, span, seg, seg);
  geom.rotateX(-Math.PI / 2);

  const pos = geom.attributes.position;
  const colors = new Float32Array(pos.count * 3);
  let minY = Infinity;
  let maxY = -Infinity;
  for (let i = 0; i < pos.count; i++) {
    const x = pos.getX(i);
    const z = pos.getZ(i);
    const y = spec.fn(x, z);
    pos.setY(i, y);
    if (y < minY) minY = y;
    if (y > maxY) maxY = y;
  }
  const dy = Math.max(1e-4, maxY - minY);
  const cLow = new THREE.Color(0x164e63);
  const cMid = new THREE.Color(0x38bdf8);
  const cHigh = new THREE.Color(0xfbbf24);
  const tmp = new THREE.Color();

  for (let i = 0; i < pos.count; i++) {
    const t = (pos.getY(i) - minY) / dy;
    if (t < 0.55) {
      tmp.copy(cLow).lerp(cMid, t / 0.55);
    } else {
      tmp.copy(cMid).lerp(cHigh, (t - 0.55) / 0.45);
    }
    colors[i * 3] = tmp.r;
    colors[i * 3 + 1] = tmp.g;
    colors[i * 3 + 2] = tmp.b;
  }
  geom.setAttribute("color", new THREE.BufferAttribute(colors, 3));
  geom.computeVertexNormals();

  const group = new THREE.Group();
  const mat = new THREE.MeshStandardMaterial({
    vertexColors: true,
    roughness: 0.38,
    metalness: 0.18,
    side: THREE.DoubleSide,
  });
  const mesh = new THREE.Mesh(geom, mat);
  group.add(mesh);

  const wireMat = new THREE.MeshBasicMaterial({
    color: 0x0b1620,
    wireframe: true,
    transparent: true,
    opacity: 0.24,
  });
  const wire = new THREE.Mesh(geom, wireMat);
  wire.scale.setScalar(1.002);
  group.add(wire);

  return group;
}

function buildMechanicalPiece() {
  const group = new THREE.Group();

  const metalBody = new THREE.MeshStandardMaterial({
    color: 0x38bdf8,
    metalness: 0.55,
    roughness: 0.28,
  });
  const brassAccent = new THREE.MeshStandardMaterial({
    color: 0xe8b86d,
    metalness: 0.65,
    roughness: 0.25,
  });
  const darkHousing = new THREE.MeshStandardMaterial({
    color: 0x1e293b,
    metalness: 0.45,
    roughness: 0.42,
  });

  // Núcleo toroidal mecánico
  const knot = new THREE.Mesh(new THREE.TorusKnotGeometry(1.12, 0.30, 96, 16, 2, 3), metalBody);
  group.add(knot);

  // Aro exterior calibrado con 4 pernos direccionales (facilitan apreciar giro en 3 ejes)
  const ring = new THREE.Mesh(new THREE.TorusGeometry(2.05, 0.085, 16, 64), brassAccent);
  ring.rotation.x = Math.PI / 2;
  group.add(ring);

  const hub = new THREE.Mesh(new THREE.CylinderGeometry(0.45, 0.45, 1.45, 24), darkHousing);
  group.add(hub);

  const pinColors = [0xef4444, 0x22c55e, 0x3b82f6, 0xf59e0b];
  for (let i = 0; i < 4; i++) {
    const angle = (i * Math.PI) / 2;
    const pin = new THREE.Mesh(
      new THREE.ConeGeometry(0.18, 0.52, 16),
      new THREE.MeshStandardMaterial({ color: pinColors[i], roughness: 0.3, metalness: 0.3 })
    );
    pin.position.set(Math.cos(angle) * 2.1, 0, Math.sin(angle) * 2.1);
    pin.rotation.z = -Math.PI / 2;
    pin.rotation.y = -angle;
    group.add(pin);
  }

  return group;
}

export function mountSim3DStage(container, { cameraControl, sharedGestureCtrl, gestureManager, onSetRendererSuspended, onReflex, onSensorSync, onNotice, onScientificPrompt, viewId = "sim", onSwitchLabView = null } = {}) {
  container.replaceChildren();

  let active = true;
  const instanceId = `sim3d-shared-${Date.now().toString(36)}-${Math.random().toString(36).slice(2, 6)}`;
  let currentHostContainer = container;
  let stageViewId = viewId === "sim3d" ? "sim3d" : "sim";
  let switchLabViewCb = typeof onSwitchLabView === "function" ? onSwitchLabView : null;
  let manipulationMode = "object"; // "object" (rotación 360° libre sin límite 180° / cuaterniones) | "orbit" (cámara orbital)
  let sceneKind = "surface";      // "dynamic" | "surface" | "piece"
  let surfacePreset = "ripple";
  let representationMode = studioStore.sci3DRepresentationMode || "solid";
  let showPreviewOverlay = false;
  let dynamicScenePayload = null;
  let dynamicUpdatedInPlace = false;
  let simTimelineNorm = Number(studioStore.sci3DTimeNorm || 0);
  let simPlaying = studioStore.sci3DPlaying !== false;
  let lastFrameWallMs = performance.now();
  let paramMutateTimer = 0;
  const holoChannel = typeof BroadcastChannel !== "undefined" ? new BroadcastChannel("seraph-hologram-sync") : null;

  // Estructura responsive de dos columnas (escritorio) o gráfico acotado + controles esenciales arriba y secundarios con scroll local (móvil)
  const root = el("div", undefined, "sim3d-workbench");
  root.dataset.instanceId = instanceId;

  // --- Columna izquierda: Escenario 3D Three.js ---
  const viewportWrap = el("div", undefined, "sim3d-viewport-wrap");
  const canvasHost = el("div", undefined, "sim3d-canvas-host");
  canvasHost.id = "sim3d-canvas-host";

  // Badge superior de estado discreto + modo activo
  const hudTop = el("div", undefined, "sim3d-hud-top");
  const statusPill = el("span", GESTURE_UI_STATUS.CAMERA_OFF, "sim3d-status-pill");
  statusPill.id = "sim3d-gesture-status";
  statusPill.dataset.level = "off";
  const fsmBadge = el("span", "FSM: DISABLED", "sim3d-fsm-badge");
  fsmBadge.id = "sim3d-fsm-badge";
  const availGestureBadge = el("span", "Gestos inactivos", "sim3d-avail-badge");
  availGestureBadge.id = "sim3d-available-gestures";
  const modeBadge = el("span", "Modo: Rotación 360° libre", "sim3d-mode-badge");
  hudTop.append(statusPill, fsmBadge, availGestureBadge, modeBadge);

  // Vista previa opcional del esqueleto de mano (desactivada por defecto para ahorrar CPU)
  const previewCard = el("div", undefined, "sim3d-preview-card");
  previewCard.id = "sim3d-preview-card";
  previewCard.hidden = true;
  const previewCanvas = document.createElement("canvas");
  previewCanvas.width = 220;
  previewCanvas.height = 165;
  previewCanvas.className = "sim3d-preview-canvas";
  const previewCtx = previewCanvas.getContext("2d");
  const previewMeta = el("div", "Pinza: —", "sim3d-preview-meta");
  previewCard.append(previewCanvas, previewMeta);

  // Barra inferior de telemetría de rendimiento real
  const hudBottom = el("div", undefined, "sim3d-hud-bottom");
  const hintSpan = el("span", "Ratón/rueda siempre activos · 1 mano (pinza): rotación 360° · 2 manos (pinzas): zoom y paneo.", "sim3d-hint");
  const perfSpan = el("span", "Render: -- FPS · Inferencia: inactiva", "sim3d-perf");
  perfSpan.id = "sim3d-perf-badge";
  hudBottom.append(hintSpan, perfSpan);

  viewportWrap.append(canvasHost, hudTop, previewCard, hudBottom);

  // --- Columna derecha: Espacio Unificado de Generación Científica 3D (Sección 8) ---
  const panel = el("aside", undefined, "sim3d-panel");
  panel.setAttribute("aria-label", "Laboratorio científico 3D unificado");

  const panelHead = el("div", undefined, "sim3d-panel-head");
  panelHead.append(
    el("h3", "LABORATORIO CIENTÍFICO 3D"),
    el("small", "Motor generativo unificado · herramientas contextuales · 360°", "sim3d-panel-sub")
  );

  // Botón principal opt-in Activar / Desactivar gestos
  const toggleBtn = el("button", "Activar control gestual", "sim3d-toggle-btn");
  toggleBtn.id = "sim3d-gesture-toggle";
  toggleBtn.type = "button";
  toggleBtn.setAttribute("aria-pressed", "false");

  // 1. Entrada de instrucciones + ejemplos rápidos opcionales (ya sin división redundante Superficie/Pieza)
  const genSec = el("div", undefined, "sim3d-section sim3d-gen-sec");
  genSec.append(el("span", "INSTRUCCIÓN O ECUACIÓN CIENTÍFICA", "sim3d-sec-lbl"));
  const genRow = el("div", undefined, "sim3d-gen-row");
  const dynPromptInp = document.createElement("input");
  dynPromptInp.type = "text";
  dynPromptInp.id = "sim3d-dynamic-prompt";
  dynPromptInp.className = "sim3d-select";
  dynPromptInp.placeholder = "Ej: z = x^2 + y^2, esfera de radio 3, cinta de Möbius, elipsoide 3,2,1…";
  const dynBuildBtn = el("button", "Generar", "sim3d-seg active");
  dynBuildBtn.id = "sim3d-build-btn";
  dynBuildBtn.type = "button";
  genRow.append(dynPromptInp, dynBuildBtn);

  const presetSel = document.createElement("select");
  presetSel.id = "sim3d-surface-preset";
  presetSel.className = "sim3d-select";
  const QUICK_EXAMPLES = [
    ["", "Ejemplos rápidos (opcional)…"],
    ["z = x^2 + y^2", "Paraboloide z = x² + y² (cálculo multivariable)"],
    ["Genera una esfera de radio 3", "Esfera paramétrica de radio R = 3"],
    ["Construye un elipsoide con semiejes 3, 2 y 1", "Elipsoide (a=3, b=2, c=1)"],
    ["Cinta de Möbius", "Cinta de Möbius (paramétrica no orientable)"],
    ["Genera un toro con radio mayor 2.4 y radio menor 0.75", "Toro paramétrico"],
    ["Helicoide minimal", "Helicoide paramétrico"],
    ["Giroide", "Superficie implícita Giroide F(x,y,z) = 0"],
    ["Campo vectorial (-y, x, 0.2*z)", "Campo vectorial 3D (div / rot / líneas)"],
    ["Simula tres cuerpos gravitacionales en 3D", "Sistema dinámico de 3 cuerpos (DOP853)"],
  ];
  for (const [val, lbl] of QUICK_EXAMPLES) {
    presetSel.append(new Option(lbl, val));
  }

  // 2. Herramientas contextuales (STRICTLY filtradas por `payload.compatible_tools`)
  const ctxHeader = el("span", "HERRAMIENTAS CONTEXTUALES", "sim3d-sec-lbl");
  const dynOpsRow = el("div", undefined, "sim3d-seg-row sim3d-ops-row sim3d-ctx-tools");
  const gradBtn = el("button", "∇ Gradiente", "sim3d-seg");
  gradBtn.id = "sim3d-grad-btn";
  gradBtn.type = "button";
  gradBtn.dataset.toolKey = "gradient";
  const levelBtn = el("button", "◎ Nivel", "sim3d-seg");
  levelBtn.id = "sim3d-level-btn";
  levelBtn.type = "button";
  levelBtn.dataset.toolKey = "level_curves";
  const normalsBtn = el("button", "↗ Normales", "sim3d-seg");
  normalsBtn.id = "sim3d-normals-btn";
  normalsBtn.type = "button";
  normalsBtn.dataset.toolKey = "normal_vectors";
  const fieldLinesBtn = el("button", "〰 Líneas", "sim3d-seg");
  fieldLinesBtn.id = "sim3d-fieldlines-btn";
  fieldLinesBtn.type = "button";
  fieldLinesBtn.dataset.toolKey = "field_lines";
  const secBtn = el("button", "✂ Sección", "sim3d-seg");
  secBtn.id = "sim3d-section-btn";
  secBtn.type = "button";
  secBtn.dataset.toolKey = "cross_section";
  const undoBtn = el("button", "↩ Anterior", "sim3d-seg");
  undoBtn.id = "sim3d-undo-btn";
  undoBtn.type = "button";
  const redoBtn = el("button", "↪ Rehacer", "sim3d-seg");
  redoBtn.id = "sim3d-redo-btn";
  redoBtn.type = "button";
  const holoBtn = el("button", "◫ Holograma", "sim3d-seg");
  holoBtn.id = "sim3d-holo-btn";
  holoBtn.type = "button";
  holoBtn.title = "Abrir ventana limpia sincronizada para salida holográfica";
  const switchViewBtn = el("button", stageViewId === "sim" ? "⇄ Simulación 3D" : "⇄ Simulación", "sim3d-seg");
  switchViewBtn.id = "sim3d-switch-view-btn";
  switchViewBtn.type = "button";
  switchViewBtn.title = "Abrir exactamente esta misma escena 3D en la otra vista sin perder cámara, parámetros ni objetos";
  switchViewBtn.hidden = typeof onSwitchLabView !== "function";
  dynOpsRow.append(gradBtn, levelBtn, normalsBtn, fieldLinesBtn, secBtn, undoBtn, redoBtn, holoBtn, switchViewBtn);

  // Selector unificado de modo de representación visual (sólido / malla / puntos / líneas / transparente)
  const repSec = el("div", undefined, "sim3d-rep-wrap");
  const repRow = el("div", undefined, "sim3d-seg-row sim3d-rep-row");
  repRow.id = "sim3d-rep-modes";
  const REP_MODES = [
    ["solid", "Sólido"],
    ["wireframe", "Malla"],
    ["points", "Puntos"],
    ["lines", "Líneas"],
    ["transparent", "Transparente"],
  ];
  const repBtns = new Map();
  for (const [mKey, mLbl] of REP_MODES) {
    const b = el("button", mLbl, "sim3d-seg" + (representationMode === mKey ? " active" : ""));
    b.type = "button";
    b.dataset.repMode = mKey;
    b.onclick = () => changeRepresentation(mKey, { syncBackend: Boolean(dynamicScenePayload) });
    repBtns.set(mKey, b);
    repRow.append(b);
  }
  repSec.append(el("span", "REPRESENTACIÓN VISUAL", "sim3d-sec-lbl"), repRow);

  // Control puntual de Plano Tangente + Gradiente en (x₀, y₀) (solo visible en superficies escalares)
  const tpRow = el("div", undefined, "sim3d-tp-row");
  tpRow.id = "sim3d-tangent-plane-row";
  tpRow.hidden = true;
  const tpXInp = document.createElement("input");
  tpXInp.type = "number";
  tpXInp.id = "sim3d-tp-x0";
  tpXInp.className = "sim3d-num-inp";
  tpXInp.step = "0.25";
  tpXInp.value = "1";
  tpXInp.placeholder = "x₀";
  const tpYInp = document.createElement("input");
  tpYInp.type = "number";
  tpYInp.id = "sim3d-tp-y0";
  tpYInp.className = "sim3d-num-inp";
  tpYInp.step = "0.25";
  tpYInp.value = "2";
  tpYInp.placeholder = "y₀";
  const tpBtn = el("button", "Plano tangente (x₀,y₀)", "sim3d-seg");
  tpBtn.id = "sim3d-tp-btn";
  tpBtn.type = "button";
  tpRow.append(el("span", "Punto:", "sim3d-tp-lbl"), tpXInp, tpYInp, tpBtn);

  // 3. Parámetros dinámicos (regenerados estrictamente por modelo activo; nunca heredados)
  const dynParamsWrap = el("div", undefined, "sim3d-dyn-params");
  dynParamsWrap.id = "sim3d-dynamic-params";

  // 4. Línea temporal continua (solo visible en modelos dependientes del tiempo / ODEs)
  const timelineWrap = el("div", undefined, "sim3d-timeline-wrap");
  timelineWrap.id = "sim3d-timeline-wrap";
  timelineWrap.hidden = true;
  const playBtn = el("button", "⏸", "sim3d-icon-btn");
  playBtn.id = "sim3d-play-btn";
  playBtn.type = "button";
  playBtn.title = "Pausar / Reanudar evolución temporal";
  const timelineRange = document.createElement("input");
  timelineRange.type = "range";
  timelineRange.id = "sim3d-timeline-range";
  timelineRange.min = "0";
  timelineRange.max = "1";
  timelineRange.step = "0.002";
  timelineRange.value = "0";
  const timelineLbl = el("span", "t = 0.00", "sim3d-timeline-lbl");
  timelineWrap.append(playBtn, timelineRange, timelineLbl);

  // 5. Panel de ecuaciones y diagnósticos matemáticos verificados
  const eqPanel = el("div", undefined, "sim3d-eq-panel");
  eqPanel.id = "sim3d-eq-panel";
  eqPanel.hidden = true;

  const sciMetaBox = el("div", "Listo para generar cualquier superficie explícita, paramétrica, implícita, campo vectorial o simulación ODE 3D.", "sim3d-sci-meta");
  sciMetaBox.id = "sim3d-sci-meta";

  // 5b. Panel técnico plegable opcional: código científico generado, intentos y salida del sandbox
  const codeDrawer = document.createElement("details");
  codeDrawer.className = "sim3d-advanced-drawer";
  codeDrawer.id = "sim3d-code-drawer";
  codeDrawer.hidden = true;
  const codeSummary = el("summary", "💻 Código científico generado (sandbox aislado)", "sim3d-adv-summary");
  const codeMetaLine = el("div", "", "sim3d-sci-meta");
  codeMetaLine.id = "sim3d-code-meta";
  const codePre = document.createElement("pre");
  codePre.id = "sim3d-generated-code";
  codePre.className = "sim3d-diag-out";
  codePre.style.maxHeight = "220px";
  codePre.style.overflow = "auto";
  codePre.style.whiteSpace = "pre";
  const ggbLinkBtn = el("button", "Abrir puente GeoGebra 3D", "sim3d-seg");
  ggbLinkBtn.type = "button";
  ggbLinkBtn.id = "sim3d-geogebra-btn";
  ggbLinkBtn.onclick = () => window.open("/geogebra-3d", "seraph_geogebra_3d", "width=1120,height=740");
  codeDrawer.append(codeSummary, codeMetaLine, codePre, ggbLinkBtn);

  // Compatibilidad interna silenciosa para callers legacy (sin botones redundantes en el DOM)
  const btnSurface = { classList: { add() {}, remove() {} }, click() { sceneKind = "surface"; rebuildActiveObject(); } };
  const btnPiece = { classList: { add() {}, remove() {} }, click() { sceneKind = "piece"; rebuildActiveObject(); } };

  // Selector compacto de modo de manipulación (360° libre / Órbita)
  const modeSec = el("div", undefined, "sim3d-section");
  modeSec.append(el("span", "ROTACIÓN 360°", "sim3d-sec-lbl"));
  const modeRow = el("div", undefined, "sim3d-seg-row");
  const btnObject = el("button", "Rotar objeto 360°", "sim3d-seg active");
  btnObject.type = "button";
  btnObject.id = "sim3d-mode-object";
  const btnOrbit = el("button", "Órbita cámara", "sim3d-seg");
  btnOrbit.type = "button";
  btnOrbit.id = "sim3d-mode-orbit";
  modeRow.append(btnObject, btnOrbit);
  modeSec.append(modeRow);

  // 6. Panel secundario plegable: sensibilidad, suavizado, zona muerta, cámara y diagnósticos
  const advDrawer = document.createElement("details");
  advDrawer.className = "sim3d-advanced-drawer";
  advDrawer.id = "sim3d-advanced-drawer";
  const advSummary = el("summary", "⚙ Ajustes avanzados, gestos y cámara", "sim3d-adv-summary");
  advDrawer.append(advSummary);

  const tuneSec = el("div", undefined, "sim3d-section");
  tuneSec.append(el("span", "ESTABILIDAD Y PRECISIÓN", "sim3d-sec-lbl"));

  function makeRangeRow(id, label, min, max, step, val, onInput) {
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
      out.textContent = Number(inp.value).toFixed(step < 0.05 ? 3 : 2);
      onInput(Number(inp.value));
    };
    wrap.append(head, inp);
    return { wrap, inp, out };
  }

  const sensCtrl = makeRangeRow("sim3d-sensitivity", "Sensibilidad", 0.3, 2.5, 0.05, 1.0, (v) => {
    gestureCtrl.configure({ sensitivity: v });
  });
  const smoothCtrl = makeRangeRow("sim3d-smoothing", "Suavizado (One Euro)", 0.1, 1.0, 0.05, 0.55, (v) => {
    gestureCtrl.configure({ smoothing: v });
  });
  const deadCtrl = makeRangeRow("sim3d-deadzone", "Zona muerta", 0.005, 0.04, 0.002, 0.012, (v) => {
    gestureCtrl.configure({ deadzone: v });
  });
  tuneSec.append(sensCtrl.wrap, smoothCtrl.wrap, deadCtrl.wrap);

  const camSec = el("div", undefined, "sim3d-section");
  camSec.append(el("span", "CÁMARA Y PERFIL COMPUTACIONAL", "sim3d-sec-lbl"));
  const camRow = el("div", undefined, "sim3d-cam-row");
  const camSel = document.createElement("select");
  camSel.id = "sim3d-camera-select";
  camSel.className = "sim3d-select";
  const camRefreshBtn = el("button", "↻", "sim3d-icon-btn");
  camRefreshBtn.type = "button";
  camRefreshBtn.title = "Actualizar lista de cámaras";
  camRow.append(camSel, camRefreshBtn);

  const perfRow = el("div", undefined, "sim3d-perf-grid");
  const delSel = document.createElement("select");
  delSel.id = "sim3d-delegate-select";
  delSel.className = "sim3d-select";
  delSel.append(new Option("Motor: GPU (rec. 43 ms)", "GPU"), new Option("Motor: CPU (respaldo)", "CPU"));
  delSel.value = "GPU";
  const hzSel = document.createElement("select");
  hzSel.id = "sim3d-hz-select";
  hzSel.className = "sim3d-select";
  hzSel.append(new Option("12 Hz", "12"), new Option("15 Hz (rec.)", "15"), new Option("20 Hz", "20"));
  hzSel.value = "15";
  perfRow.append(delSel, hzSel);

  const previewChkLabel = el("label", undefined, "sim3d-check-row");
  const previewChk = document.createElement("input");
  previewChk.type = "checkbox";
  previewChk.id = "sim3d-preview-toggle";
  previewChkLabel.append(previewChk, el("span", "Mostrar vista previa de seguimiento"));

  const diagBtnRow = el("div", undefined, "sim3d-seg-row");
  const benchBtn = el("button", "Benchmark CPU/GPU", "sim3d-seg");
  benchBtn.id = "sim3d-bench-btn";
  benchBtn.type = "button";
  const selfTestBtn = el("button", "Probar FSM gestual", "sim3d-seg");
  selfTestBtn.id = "sim3d-selftest-btn";
  selfTestBtn.type = "button";
  diagBtnRow.append(benchBtn, selfTestBtn);

  const diagOut = el("div", "", "sim3d-diag-out");
  diagOut.id = "sim3d-diag-out";
  diagOut.hidden = true;

  camSec.append(camRow, perfRow, previewChkLabel, diagBtnRow, diagOut);

  const actionRow = el("div", undefined, "sim3d-actions");
  const resetBtn = el("button", "↺ Restablecer orientación", "sim3d-reset-btn");
  resetBtn.id = "sim3d-reset-btn";
  resetBtn.type = "button";
  actionRow.append(resetBtn);

  advDrawer.append(tuneSec, camSec, actionRow);

  const errBox = el("div", "", "sim3d-error");
  errBox.hidden = true;

  const essentialSec = el("div", undefined, "sim3d-essential-bar");
  essentialSec.id = "sim3d-essential-controls";
  essentialSec.append(genRow, timelineWrap);

  const secondaryScroll = el("div", undefined, "sim3d-secondary-scroll");
  secondaryScroll.id = "sim3d-secondary-controls";
  const orientation = el("div");
  orientation.hidden=true;
  orientation.style.cssText="background:#081921;border:1px solid #26434c;padding:8px;border-radius:10px;margin-bottom:8px";
  const angles=el("div"), matrix=el("pre"), parts=el("details"), factors=el("pre");
  angles.style.cssText="font-size:12px;color:#ffd18a";
  matrix.style.cssText=factors.style.cssText="font:13px/1.4 monospace;color:#93e1d5;margin:6px 0;overflow-x:auto";
  parts.append(el("summary","Matrices de cada articulación"),factors);
  orientation.append(angles,matrix,parts);
  let armJoints=null, matrixTime=-1;
  function updateOrientation() {
    if (!armJoints || matrixTime===simTimelineNorm) return;
    matrixTime=simTimelineNorm;
    // El visor usa Y vertical. El sistema matemático muestra Z vertical.
    const [,a,b,c]=armJoints.map(node=>node.position);
    const yaw=Math.atan2(b.z-a.z,b.x-a.x);
    const tilt=(start,end)=>Math.atan2(end.y-start.y,Math.hypot(end.x-start.x,end.z-start.z));
    const shoulder=tilt(a,b), pitch=tilt(b,c), elbow=pitch-shoulder;
    const rz=q=>new THREE.Matrix4().makeRotationZ(q);
    const ry=q=>new THREE.Matrix4().makeRotationY(-q);
    const fmt=m=>[0,1,2].map(i=>"│"+[0,4,8].map(k=>{
      const n=m.elements[k+i];
      return (Math.abs(n)<.0005?0:n).toFixed(3).padStart(7);
    }).join(" ")+" │").join("\n");
    const base=rz(yaw), upper=ry(shoulder), fore=ry(elbow);
    angles.textContent=[yaw,shoulder,elbow].map((q,i)=>"q"+(i+1)+" "+(q*180/Math.PI).toFixed(1)+"°").join("   ·   ");
    matrix.textContent="R = Rz(q₁) Ry(−q₂) Ry(−q₃)\n"+fmt(base.clone().multiply(upper).multiply(fore));
    factors.textContent="Rz(q₁)\n"+fmt(base)+"\nRy(−q₂)\n"+fmt(upper)+"\nRy(−q₃)\n"+fmt(fore);
  }
  genSec.append(orientation,repSec, toggleBtn, presetSel, dynParamsWrap, ctxHeader, dynOpsRow, tpRow, eqPanel, sciMetaBox, codeDrawer);
  secondaryScroll.append(genSec, modeSec, advDrawer, errBox);

  panel.append(panelHead, essentialSec, secondaryScroll);
  root.append(viewportWrap, panel);
  container.append(root);

  // =========================================================================
  // MOTOR THREE.JS (WebGL ligero con pixelRatio limitado para Intel UHD)
  // =========================================================================
  let renderer = null;
  let scene = null;
  let camera = null;
  let controls = null;
  let targetGroup = null;
  let activeMeshGroup = null;
  let gridHelper = null;
  let axesHelper = null;
  let keyLight = null;
  let rimLight = null;
  let activeSceneBounds = {
    center: [0, 0, 0],
    radius: 2.5,
    near: 0.1,
    far: 120,
    minDistance: 2.4,
    maxDistance: 18,
    maxPanRadius: 14,
  };
  let rafId = 0;
  let webglAvailable = true;

  const DEFAULT_CAM_POS = new THREE.Vector3(5.2, 4.2, 5.6);
  const DEFAULT_TARGET = new THREE.Vector3(0, 0, 0);

  // Métricas reales de renderizado 3D y confirmación post-frame por revisión
  let renderFrames = 0;
  let totalRenderedFrames = 0;
  let lastRenderedSceneId = "";
  let lastRenderedRevision = 0;
  let pendingFrameWaiters = [];
  let renderFpsWindowStart = performance.now();
  let currentRenderFps = 0;

  function makeSciRequestId(prefix = "sci3d-ui") {
    return `${prefix}-${Date.now().toString(36)}-${Math.random().toString(36).slice(2, 7)}`;
  }

  function flushRenderedFrameWaiters() {
    if (!pendingFrameWaiters.length) return;
    const stillWaiting = [];
    for (const w of pendingFrameWaiters) {
      const sidOk = !w.sceneId || w.sceneId === lastRenderedSceneId;
      const revOk = !w.revision || lastRenderedRevision === w.revision;
      if (sidOk && revOk && totalRenderedFrames > w.afterFrame) {
        clearTimeout(w.timer);
        w.resolve({
          rendered: true,
          scene_id: lastRenderedSceneId,
          revision: lastRenderedRevision,
          frame_number: totalRenderedFrames,
        });
      } else {
        stillWaiting.push(w);
      }
    }
    pendingFrameWaiters = stillWaiting;
  }

  function waitNextRenderedFrame(expectedSceneId = "", expectedRevision = 0, { timeoutMs = 480 } = {}) {
    if (!renderer || !scene || !camera || !webglAvailable) {
      return Promise.resolve({
        rendered: false,
        reason: "no_webgl",
        scene_id: String(expectedSceneId || dynamicScenePayload?.scene_id || ""),
        revision: Number(expectedRevision || dynamicScenePayload?.revision || 0),
        frame_number: totalRenderedFrames,
      });
    }
    const targetSid = String(expectedSceneId || dynamicScenePayload?.scene_id || "");
    const targetRev = Number(expectedRevision || dynamicScenePayload?.revision || 0);
    const startFrame = totalRenderedFrames;
    // Si el bucle RAF está pausado o la pestaña oculta, forzar 1 frame síncrono en el siguiente RAF/microtarea
    if (!active || document.hidden || !rafId) {
      return new Promise((resolve) => {
        const execOnce = () => {
          try {
            controls?.update();
            renderer.render(scene, camera);
            totalRenderedFrames++;
            lastRenderedSceneId = String(dynamicScenePayload?.scene_id || targetSid);
            lastRenderedRevision = Number(dynamicScenePayload?.revision || targetRev);
            flushRenderedFrameWaiters();
            resolve({
              rendered: true,
              scene_id: lastRenderedSceneId,
              revision: lastRenderedRevision,
              frame_number: totalRenderedFrames,
            });
          } catch (err) {
            resolve({ rendered: false, reason: String(err?.message || err), scene_id: targetSid, revision: targetRev, frame_number: totalRenderedFrames });
          }
        };
        if (typeof requestAnimationFrame === "function" && !document.hidden) {
          requestAnimationFrame(execOnce);
        } else {
          setTimeout(execOnce, 0);
        }
      });
    }
    return new Promise((resolve) => {
      const waiter = {
        sceneId: targetSid,
        revision: targetRev,
        afterFrame: startFrame,
        resolve,
        timer: null,
      };
      waiter.timer = setTimeout(() => {
        pendingFrameWaiters = pendingFrameWaiters.filter((x) => x !== waiter);
        resolve({
          rendered: totalRenderedFrames > startFrame,
          reason: "frame_wait_timeout",
          scene_id: lastRenderedSceneId || targetSid,
          revision: lastRenderedRevision || targetRev,
          frame_number: totalRenderedFrames,
        });
      }, Math.max(80, Number(timeoutMs) || 480));
      pendingFrameWaiters.push(waiter);
    });
  }

  try {
    renderer = new THREE.WebGLRenderer({
      antialias: true,
      alpha: false,
      powerPreference: "default",
    });
    renderer.setPixelRatio(Math.min(window.devicePixelRatio || 1, 1.5));
    renderer.setClearColor(0x071018, 1);
    renderer.domElement.className = "sim3d-webgl-canvas";
    canvasHost.append(renderer.domElement);

    scene = new THREE.Scene();
    camera = new THREE.PerspectiveCamera(44, 16 / 10, 0.1, 100);
    camera.position.copy(DEFAULT_CAM_POS);

    controls = new OrbitControls(camera, renderer.domElement);
    controls.enableDamping = true;
    controls.dampingFactor = 0.08;
    controls.minDistance = 2.4;
    controls.maxDistance = 18;
    controls.target.copy(DEFAULT_TARGET);
    controls.update();

    // Iluminación científica clara de 3 puntos
    scene.add(new THREE.AmbientLight(0xdbeafe, 0.72));
    keyLight = new THREE.DirectionalLight(0xffffff, 1.15);
    keyLight.position.set(6, 10, 7);
    scene.add(keyLight);
    rimLight = new THREE.DirectionalLight(0x38bdf8, 0.55);
    rimLight.position.set(-7, 4, -6);
    scene.add(rimLight);

    // Cuadrícula de referencia y ejes cartesianos X/Y/Z (adaptables al tamaño físico real de la escena)
    gridHelper = new THREE.GridHelper(8, 16, 0x334155, 0x162432);
    gridHelper.position.y = -2.1;
    scene.add(gridHelper);
    axesHelper = new THREE.AxesHelper(3.4);
    axesHelper.position.y = -2.08;
    scene.add(axesHelper);

    targetGroup = new THREE.Group();
    scene.add(targetGroup);
  } catch (err) {
    webglAvailable = false;
    errBox.hidden = false;
    errBox.textContent = "WebGL no disponible para el visor 3D: " + (err?.message || err);
  }

  function adaptStageToSceneBounds({ preserveCamera = true } = {}) {
    if (!camera || !controls || !scene) return null;
    const framing = computeCameraFraming(activeMeshGroup || targetGroup, {
      fovDeg: camera.fov || 44,
      aspect: camera.aspect || 16 / 10,
    });
    activeSceneBounds = framing;

    // Ajustar siempre los planos de recorte y límites de zoom a la escala física real
    camera.near = framing.near;
    camera.far = framing.far;
    camera.updateProjectionMatrix();
    controls.minDistance = framing.minDistance;
    controls.maxDistance = framing.maxDistance;

    DEFAULT_TARGET.set(framing.center[0], framing.center[1], framing.center[2]);
    DEFAULT_CAM_POS.set(framing.cameraPosition[0], framing.cameraPosition[1], framing.cameraPosition[2]);

    // Actualizar referencias espaciales (cuadrícula y ejes) al dominio físico real
    if (gridHelper) {
      scene.remove(gridHelper);
      disposeObject3D(gridHelper);
    }
    gridHelper = new THREE.GridHelper(framing.gridSize, 16, 0x334155, 0x162432);
    gridHelper.position.set(framing.center[0], framing.gridY, framing.center[2]);
    scene.add(gridHelper);

    if (axesHelper) {
      scene.remove(axesHelper);
      disposeObject3D(axesHelper);
    }
    axesHelper = new THREE.AxesHelper(framing.axesSize);
    axesHelper.position.set(framing.center[0], framing.gridY + Math.max(0.02, framing.radius * 0.008), framing.center[2]);
    scene.add(axesHelper);

    if (keyLight) {
      keyLight.position.set(
        framing.center[0] + framing.radius * 2.4,
        framing.center[1] + framing.radius * 3.8,
        framing.center[2] + framing.radius * 2.6
      );
    }
    if (rimLight) {
      rimLight.position.set(
        framing.center[0] - framing.radius * 2.6,
        framing.center[1] + framing.radius * 1.6,
        framing.center[2] - framing.radius * 2.4
      );
    }

    if (!preserveCamera) {
      controls.target.copy(DEFAULT_TARGET);
      camera.position.copy(DEFAULT_CAM_POS);
      camera.lookAt(DEFAULT_TARGET);
      controls.update();
    } else {
      // Garantizar que el objetivo/cámara previos sigan dentro del nuevo rango de recorte
      const curDist = camera.position.distanceTo(controls.target);
      if (!Number.isFinite(curDist) || curDist < controls.minDistance * 0.5 || curDist > controls.maxDistance * 1.2) {
        controls.target.copy(DEFAULT_TARGET);
        camera.position.copy(DEFAULT_CAM_POS);
        camera.lookAt(DEFAULT_TARGET);
      }
      controls.update();
    }

    const cm = dynamicScenePayload?.coordinate_metadata || {};
    root.dataset.sceneRadius = String(Number(framing.radius.toFixed(4)));
    root.dataset.camNear = String(Number(camera.near.toFixed(5)));
    root.dataset.camFar = String(Number(camera.far.toFixed(2)));
    root.dataset.scaleExaggerated = String(Boolean(cm.scale_exaggerated));
    root.dataset.maskedTriangles = String(Number(cm.masked_triangles || 0));
    root.dataset.discontinuities = String(Number(cm.discontinuities_detected || 0));
    root.dataset.adaptiveRefined = String(Boolean(cm.adaptive_sampling?.refined));
    return framing;
  }

  function getCameraState() {
    if (!camera || !controls || !targetGroup) return null;
    return {
      position: [
        Number(camera.position.x.toFixed(4)),
        Number(camera.position.y.toFixed(4)),
        Number(camera.position.z.toFixed(4)),
      ],
      target: [
        Number(controls.target.x.toFixed(4)),
        Number(controls.target.y.toFixed(4)),
        Number(controls.target.z.toFixed(4)),
      ],
      quaternion: [
        Number(targetGroup.quaternion.x.toFixed(5)),
        Number(targetGroup.quaternion.y.toFixed(5)),
        Number(targetGroup.quaternion.z.toFixed(5)),
        Number(targetGroup.quaternion.w.toFixed(5)),
      ],
    };
  }

  function setCamera(camState = {}) {
    if (!camera || !controls || !targetGroup || !camState || typeof camState !== "object") return false;
    if (Array.isArray(camState.position) && camState.position.length >= 3) {
      camera.position.set(Number(camState.position[0]) || 0, Number(camState.position[1]) || 0, Number(camState.position[2]) || 0);
    }
    if (Array.isArray(camState.target) && camState.target.length >= 3) {
      controls.target.set(Number(camState.target[0]) || 0, Number(camState.target[1]) || 0, Number(camState.target[2]) || 0);
    }
    if (Array.isArray(camState.quaternion) && camState.quaternion.length >= 4) {
      targetGroup.quaternion.set(
        Number(camState.quaternion[0]) || 0,
        Number(camState.quaternion[1]) || 0,
        Number(camState.quaternion[2]) || 0,
        Number(camState.quaternion[3]) || 1
      ).normalize();
    }
    camera.lookAt(controls.target);
    controls.update();
    syncViewToStore();
    broadcastHologramSync("state");
    return true;
  }

  function syncViewToStore() {
    studioStore.setSci3DViewState(
      {
        camera: getCameraState(),
        representationMode,
        timeNorm: simTimelineNorm,
        playing: simPlaying,
        preferredView: stageViewId,
      },
      { source: stageViewId }
    );
  }

  function changeRepresentation(mode = "solid", { syncBackend = false } = {}) {
    const next = applyRepresentationMode(activeMeshGroup, mode);
    representationMode = next;
    for (const [k, btn] of repBtns.entries()) {
      btn.classList.toggle("active", k === next);
    }
    if (dynamicScenePayload) {
      dynamicScenePayload.representation_mode = next;
    }
    syncViewToStore();
    broadcastHologramSync("state");
    if (syncBackend && dynamicScenePayload) {
      void fetch("/api/sci3d/mutate", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ representation_mode: next }),
      }).catch(() => {});
    }
    return next;
  }

  function broadcastHologramSync(kind = "state") {
    if (!holoChannel || !camera || !controls || !targetGroup) return;
    try {
      const msg = {
        type: kind === "scene" ? "hologram_scene" : "hologram_transform",
        source: "sim3d",
        ts: Date.now(),
        cameraPos: [camera.position.x, camera.position.y, camera.position.z],
        cameraTarget: [controls.target.x, controls.target.y, controls.target.z],
        objectQuat: [targetGroup.quaternion.x, targetGroup.quaternion.y, targetGroup.quaternion.z, targetGroup.quaternion.w],
        simTimeNorm: simTimelineNorm,
        simPlaying,
        sceneKind,
        surfacePreset,
      };
      if (kind === "scene" && dynamicScenePayload) {
        msg.scene = dynamicScenePayload;
      }
      holoChannel.postMessage(msg);
    } catch {}
  }

  function renderDynamicControls(payload) {
    dynParamsWrap.replaceChildren();
    eqPanel.replaceChildren();
    const bodies=payload && activeMeshGroup?.getObjectByName("joints")?.userData?.spheres;
    armJoints=bodies?.length===4 && activeMeshGroup.getObjectByName("link_2") ? bodies : null;
    orientation.hidden=!armJoints;
    matrixTime=-1;
    updateOrientation();
    if (!payload) {
      timelineWrap.hidden = true;
      eqPanel.hidden = true;
      tpRow.hidden = true;
      gradBtn.hidden = true;
      levelBtn.hidden = true;
      normalsBtn.hidden = true;
      fieldLinesBtn.hidden = true;
      secBtn.hidden = true;
      return;
    }

    // Mostrar ÚNICAMENTE herramientas compatibles con el modelo activo (Sección 8)
    const compat = new Set(Array.isArray(payload.compatible_tools) ? payload.compatible_tools : []);
    gradBtn.hidden = !(compat.has("gradient") || compat.has("implicit_gradient"));
    gradBtn.textContent = compat.has("implicit_gradient") ? "∇F Gradiente" : "∇ Gradiente";
    levelBtn.hidden = !compat.has("level_curves");
    normalsBtn.hidden = !(compat.has("normal_vectors") || compat.has("tangent_vectors"));
    normalsBtn.textContent = compat.has("tangent_vectors") ? "↗ Tangentes/Normales" : "↗ Normales ∇F";
    fieldLinesBtn.hidden = !compat.has("field_lines");
    secBtn.hidden = !compat.has("cross_section");
    tpRow.hidden = !compat.has("tangent_plane");

    if (Array.isArray(payload.tangent_point) && payload.tangent_point.length >= 2) {
      tpXInp.value = String(payload.tangent_point[0]);
      tpYInp.value = String(payload.tangent_point[1]);
    }

    const params = payload.parameters || {};
    for (const [key, spec] of Object.entries(params)) {
      const val = Number(spec?.value ?? 1);
      const pmin = Number(spec?.min ?? val - 2);
      const pmax = Number(spec?.max ?? val + 2);
      const step = Number(spec?.step ?? 0.05);
      const lbl = `${spec?.label || key}${spec?.unit ? ` (${spec.unit})` : ""}`;
      const row = makeRangeRow(`sim3d-dyn-param-${key}`, lbl, pmin, pmax, step, Number(val.toFixed(3)), (nextVal) => {
        clearTimeout(paramMutateTimer);
        paramMutateTimer = setTimeout(() => {
          void mutateDynamicScene({ parameters: { [key]: nextVal } });
        }, 70);
      });
      dynParamsWrap.append(row.wrap);
    }

    const tl = payload.timeline || {};
    timelineWrap.hidden = !tl.enabled;
    if (tl.enabled) {
      const tVal = (tl.t_min || 0) + simTimelineNorm * ((tl.t_max || 1) - (tl.t_min || 0));
      timelineRange.value = String(simTimelineNorm.toFixed(3));
      timelineLbl.textContent = `t = ${tVal.toFixed(2)}`;
      playBtn.textContent = simPlaying ? "⏸" : "▶";
    }

    gradBtn.classList.toggle("active", Boolean(payload.show_gradient));
    levelBtn.classList.toggle("active", Boolean(payload.show_level_curves));
    normalsBtn.classList.toggle("active", Boolean(payload.show_normals));
    fieldLinesBtn.classList.toggle("active", payload.show_field_lines !== false);
    tpBtn.classList.toggle("active", Boolean(payload.show_tangent_plane));
    secBtn.classList.toggle("active", Boolean(payload.cross_section?.enabled));

    // Panel de ecuaciones y diagnósticos verificados
    const diag = payload.diagnostics || {};
    const d0 = diag.objects?.[0] || {};
    const eqs = payload.equations || {};
    const eqLines = [];
    if (eqs.latex) eqLines.push(["Modelo", eqs.latex]);
    if (eqs.gradient_latex && (compat.has("gradient") || compat.has("implicit_gradient"))) eqLines.push(["Gradiente", eqs.gradient_latex]);
    if (diag.gradient_at_point) {
      const gp = diag.gradient_at_point;
      eqLines.push(["∇z puntual", `∇z(${gp.x0}, ${gp.y0}) = (${gp.gx}, ${gp.gy}) · ‖∇z‖ = ${gp.norm}`]);
    }
    if (diag.tangent_plane) {
      eqLines.push(["Plano tangente", diag.tangent_plane.equation_text]);
    }
    if (diag.hessian_at_point) {
      const hp = diag.hessian_at_point;
      eqLines.push(["Hessiano", `det(H) = ${hp.det} · ${hp.classification}`]);
    }
    if (diag.surface_area !== undefined) {
      eqLines.push(["Geometría", `Área ≈ ${diag.surface_area} u² · K ≈ ${diag.gaussian_curvature_median} · H ≈ ${diag.mean_curvature_median}`]);
    }
    if (eqs.divergence_latex) eqLines.push(["Divergencia", eqs.divergence_latex]);
    if (eqs.curl_latex) eqLines.push(["Rotacional", eqs.curl_latex]);
    if (eqs.hamiltonian_latex) eqLines.push(["Hamiltoniano", eqs.hamiltonian_latex]);

    const cm = payload.coordinate_metadata || {};
    const unitLen = String(cm.units?.length || payload.units?.length || "u");
    if (cm.scale_exaggerated) {
      const sf = Array.isArray(cm.scale_factors) ? cm.scale_factors.join(":") : "personalizada";
      eqLines.push(["Escala", `⚠ Exagerada (${sf}) · ${cm.exaggeration_note || `unidades: ${unitLen}`}`]);
    } else if (cm.physical_bounds) {
      eqLines.push(["Coordenadas", `1:1:1 reales (${unitLen}) · radio envolvente ≈ ${cm.physical_bounds.radius} ${unitLen}`]);
    }
    if (Number(cm.masked_triangles || 0) > 0 || Number(cm.discontinuities_detected || 0) > 0) {
      eqLines.push([
        "Discontinuidades",
        `Representadas como huecos (${cm.masked_triangles || 0} triángulos omitidos · muestreo ${cm.adaptive_sampling?.refined ? "adaptativo refinado" : "estándar"})`,
      ]);
    }

    if (eqLines.length) {
      eqPanel.hidden = false;
      for (const [kLbl, valTxt] of eqLines) {
        const line = el("div", undefined, "sim3d-eq-line");
        line.append(el("span", kLbl, "sim3d-eq-key"));
        const rawV = String(valTxt);
        const valBox = el("div", undefined, "sim3d-eq-val");
        if (/[\\^_{}]/.test(rawV)) {
          void renderUniversalMath(valBox, rawV, { block: false, fallbackText: rawV });
        } else {
          valBox.textContent = rawV;
        }
        line.append(valBox);
        eqPanel.append(line);
      }
    } else {
      eqPanel.hidden = true;
    }

    const clsLabels = {
      geometric_representation: "Representación geométrica",
      mathematical_evaluation: "Evaluación matemática",
      numerical_solution: "Solución numérica",
      physical_simulation: "Simulación física",
      provisional_model: "Modelo provisional",
    };
    const clsTag = clsLabels[payload.classification] || "Modelo científico";
    const scaleTag = cm.scale_exaggerated
      ? ` · ⚠ Escala exagerada (${Array.isArray(cm.scale_factors) ? cm.scale_factors.join(":") : "sí"})`
      : ` · Escala 1:1:1 (${unitLen})`;
    const gapTag = Number(cm.masked_triangles || 0) > 0 ? ` · ${cm.masked_triangles} huecos` : "";
    const extraDiag = d0.relative_energy_drift !== undefined
      ? ` · |ΔE/E₀|=${d0.relative_energy_drift} · |ΔL|=${d0.angular_momentum_drift}`
      : (d0.triangle_count ? ` · ${d0.triangle_count} triángulos` : "");
    sciMetaBox.textContent =
      `${payload.title} [${clsTag}] · rev.${payload.revision || 1}${scaleTag}${gapTag} ` +
      `(${dynamicUpdatedInPlace ? "in-place" : "nueva malla"} · ${diag.compute_ms ?? 0} ms${extraDiag})`;

    const rtCode = payload.runtime_meta?.code || payload.spec?.runtime_code || "";
    if (rtCode) {
      codeDrawer.hidden = false;
      const attN = Array.isArray(payload.runtime_meta?.attempts) ? payload.runtime_meta.attempts.length : 1;
      const repLbl = payload.runtime_meta?.repaired ? " · autodepurado" : "";
      codeMetaLine.textContent = `Motor: ${payload.runtime_meta?.engine || "python_sandbox"} · intentos: ${attN}${repLbl} · aislado (sin red/credenciales)`;
      codePre.textContent = rtCode;
    } else {
      codeDrawer.hidden = true;
      codePre.textContent = "";
    }
  }

  function loadDynamicScene(payload, { preserveCamera = true, allowRollback = false } = {}) {
    if (!targetGroup || !payload || typeof payload !== "object") {
      return { ok: false, status: "error", scene_id: "", revision: 0, updatedInPlace: false, rebuiltReason: "invalid_payload" };
    }
    const incomingId = String(payload.scene_id || "");
    const incomingRev = Number(payload.revision || 1);
    const reqId = String(payload.request_id || "");
    const currentId = String(dynamicScenePayload?.scene_id || "");
    const currentRev = Number(dynamicScenePayload?.revision || 0);

    // Protección contra revisiones obsoletas (salvo rollback explícito de deshacer/rehacer)
    if (!allowRollback && currentId && incomingId === currentId && incomingRev < currentRev) {
      return {
        ok: false,
        status: "stale_revision",
        scene_id: incomingId,
        revision: incomingRev,
        current_revision: currentRev,
        request_id: reqId,
        updatedInPlace: false,
        rebuiltReason: "stale_revision",
      };
    }

    // Operación sin efecto confirmada sobre la misma revisión
    if (
      payload.edit_outcome === "no_op" &&
      currentId &&
      incomingId === currentId &&
      incomingRev === currentRev &&
      activeMeshGroup?.userData?.schema
    ) {
      return {
        ok: true,
        status: "no_op",
        scene_id: incomingId,
        revision: incomingRev,
        request_id: reqId,
        updatedInPlace: true,
        rebuiltReason: null,
      };
    }

    sceneKind = "dynamic";
    const prevIsDynamic = Boolean(activeMeshGroup?.userData?.schema);
    const { group, updatedInPlace, rebuiltReason } = buildOrUpdateDynamicGroup(prevIsDynamic ? activeMeshGroup : null, payload);
    dynamicUpdatedInPlace = updatedInPlace;
    if (!updatedInPlace) {
      if (activeMeshGroup) {
        targetGroup.remove(activeMeshGroup);
        disposeObject3D(activeMeshGroup);
      }
      if (!preserveCamera) {
        targetGroup.quaternion.identity();
        simTimelineNorm = 0;
      }
      activeMeshGroup = group;
      targetGroup.add(activeMeshGroup);
    }
    if (incomingId !== currentId && payload.timeline?.enabled) {
      simPlaying = true;
      simTimelineNorm = 0;
    }
    dynamicScenePayload = payload;
    if (payload.representation_mode) {
      representationMode = String(payload.representation_mode);
    }
    applyRepresentationMode(activeMeshGroup, representationMode);
    for (const [k, btn] of repBtns.entries()) {
      btn.classList.toggle("active", k === representationMode);
    }
    // Ajustar encuadre y planos de recorte (near/far) a los límites físicos reales de la escena
    adaptStageToSceneBounds({ preserveCamera: Boolean(preserveCamera || payload.camera_state) });
    if (payload.camera_state && !preserveCamera) {
      setCamera(payload.camera_state);
    }
    if (payload.timeline?.enabled) {
      applyTemporalInterpolation(activeMeshGroup, simTimelineNorm);
    }
    renderDynamicControls(payload);
    if (armJoints && incomingId !== currentId) {
      const d=Math.max(1, 1/Math.max(.45,camera.aspect));
      setCamera({position:[4.3*d,1.35+2.5*d,5.3*d],target:[0,1.35,0]});
      axesHelper?.position.set(0,0,0);
      gridHelper?.position.set(0,-.1,0);
    }
    const labHeading=root.closest(".lab-host-sim3d")?.querySelector(".lab-head h2");
    if (labHeading) labHeading.textContent=payload.title || "Laboratorio científico 3D";
    studioStore.setSci3DScene(payload, { source: stageViewId, preferredView: stageViewId });
    syncViewToStore();
    broadcastHologramSync("scene");
    return {
      ok: true,
      status: String(payload.edit_outcome || "effective_change"),
      scene_id: incomingId,
      revision: incomingRev,
      request_id: reqId,
      updatedInPlace,
      rebuiltReason,
    };
  }

  async function buildDynamicFromPrompt(promptText) {
    const q = String(promptText || dynPromptInp.value || "").trim();
    if (!q) return null;
    if (/\b(?:manim|fourier|proyecci[oó]n ortogonal|p[eé]ndulo|ecuaci[oó]n del calor|diferencia al cuadrado)\b/i.test(q)
        && onScientificPrompt?.("Simula en el laboratorio: " + q)) return null;
    dynBuildBtn.disabled = true;
    sciMetaBox.textContent = "Formulando y calculando geometría 3D en tiempo real…";
    try {
      const reqId = makeSciRequestId("build");
      const rPrev = await fetch("/api/sci3d/build", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ prompt: q, resolution: "preview", request_id: reqId }),
      });
      const dPrev = await rPrev.json();
      if (!rPrev.ok || !dPrev?.scene) throw new Error(dPrev?.detail || dPrev?.error || "Error al generar la escena 3D.");
      loadDynamicScene(dPrev.scene, { preserveCamera: false });

      if (dPrev.scene.runtime_meta?.code || dPrev.scene.spec?.runtime_code) {
        return dPrev.scene;
      }

      const rStd = await fetch("/api/sci3d/build", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          spec: dPrev.scene.spec,
          resolution: "standard",
          request_id: makeSciRequestId("refine"),
          scene_id: dPrev.scene.scene_id,
          expected_revision: dPrev.scene.revision,
        }),
      });
      if (rStd.ok) {
        const dStd = await rStd.json();
        if (dStd?.scene) loadDynamicScene(dStd.scene, { preserveCamera: true });
        return dStd?.scene || dPrev.scene;
      }
      return dPrev.scene;
    } catch (err) {
      const msg = err?.message || String(err);
      const preserved = dynamicScenePayload ? ` Se conserva «${dynamicScenePayload.title}».` : "";
      sciMetaBox.textContent = `No generado: ${msg}${preserved}`;
      onNotice?.(`${msg}${preserved}`, "error");
      return null;
    } finally {
      dynBuildBtn.disabled = false;
    }
  }

  async function mutateDynamicScene(patch = {}) {
    if (!dynamicScenePayload) return null;
    try {
      const body = {
        ...patch,
        request_id: makeSciRequestId("mut"),
        scene_id: dynamicScenePayload.scene_id,
        expected_revision: Number(dynamicScenePayload.revision || 1),
      };
      const r = await fetch("/api/sci3d/mutate", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(body),
      });
      const d = await r.json();
      if (r.status === 409 || d?.status === "stale_revision") {
        onNotice?.(d?.error || "Edición descartada por revisión obsoleta.", "info");
        return null;
      }
      if (!r.ok || !d?.scene) throw new Error(d?.detail || d?.error || "No se pudo actualizar el parámetro.");
      loadDynamicScene(d.scene, { preserveCamera: true });
      return d.scene;
    } catch (err) {
      onNotice?.(err?.message || String(err), "error");
      return null;
    }
  }

  async function undoDynamicScene() {
    try {
      const r = await fetch("/api/sci3d/undo", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          request_id: makeSciRequestId("undo"),
          scene_id: dynamicScenePayload?.scene_id || null,
          expected_revision: dynamicScenePayload ? Number(dynamicScenePayload.revision || 1) : null,
        }),
      });
      const d = await r.json();
      if (!r.ok || !d?.scene) throw new Error(d?.detail || d?.error || "Sin estado anterior.");
      loadDynamicScene(d.scene, { preserveCamera: true, allowRollback: true });
      return d.scene;
    } catch (err) {
      onNotice?.(err?.message || String(err), "info");
      return null;
    }
  }

  async function redoDynamicScene() {
    try {
      const r = await fetch("/api/sci3d/redo", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          request_id: makeSciRequestId("redo"),
          scene_id: dynamicScenePayload?.scene_id || null,
          expected_revision: dynamicScenePayload ? Number(dynamicScenePayload.revision || 1) : null,
        }),
      });
      const d = await r.json();
      if (!r.ok || !d?.scene) throw new Error(d?.detail || d?.error || "Sin estado para rehacer.");
      loadDynamicScene(d.scene, { preserveCamera: true, allowRollback: true });
      return d.scene;
    } catch (err) {
      onNotice?.(err?.message || String(err), "info");
      return null;
    }
  }

  function rebuildActiveObject() {
    if (!targetGroup) return;
    if (activeMeshGroup) {
      targetGroup.remove(activeMeshGroup);
      disposeObject3D(activeMeshGroup);
      activeMeshGroup = null;
    }
    dynamicScenePayload = null;
    renderDynamicControls(null);
    targetGroup.quaternion.identity();
    activeMeshGroup = sceneKind === "piece" ? buildMechanicalPiece() : buildSurfaceMesh(surfacePreset);
    targetGroup.add(activeMeshGroup);
    adaptStageToSceneBounds({ preserveCamera: false });
    broadcastHologramSync("state");
  }

  // Hidratar automáticamente desde el estado 3D unificado compartido (`studioStore`)
  // para conservar escena, objetos, parámetros, cámara, modo de representación y tiempo entre vistas.
  const sharedInit = studioStore.getSci3DState();
  if (sharedInit?.scene) {
    loadDynamicScene(sharedInit.scene, { preserveCamera: true });
    if (sharedInit.camera) setCamera(sharedInit.camera);
    if (sharedInit.representationMode) changeRepresentation(sharedInit.representationMode, { syncBackend: false });
  } else {
    rebuildActiveObject();
    // Comprobar de forma asíncrona si el backend ya tiene una escena científica activa
    void fetch("/api/sci3d/state")
      .then((r) => (r.ok ? r.json() : null))
      .then((d) => {
        if (active && !dynamicScenePayload && d?.scene) {
          loadDynamicScene(d.scene, { preserveCamera: true });
        }
      })
      .catch(() => {});
  }

  function resizeRenderer() {
    if (!renderer || !camera) return;
    const rect = canvasHost.getBoundingClientRect();
    if (rect.width < 10 || rect.height < 10) return;
    const w = Math.max(160, Math.floor(rect.width));
    const h = Math.max(140, Math.floor(rect.height));
    camera.aspect = w / h;
    camera.updateProjectionMatrix();
    renderer.setSize(w, h, false);
  }

  const ro = new ResizeObserver(() => resizeRenderer());
  ro.observe(canvasHost);
  resizeRenderer();

  // =========================================================================
  // APLICACIÓN DE ROTACIONES GESTUALES (360° LIBRE CON CUATERNIONES — CERO LÍMITE 180°)
  // =========================================================================
  const _spherical = new THREE.Spherical();
  const _offset = new THREE.Vector3();
  const _camUp = new THREE.Vector3();
  const _camRight = new THREE.Vector3();
  const _camForward = new THREE.Vector3();
  const _qYaw = new THREE.Quaternion();
  const _qPitch = new THREE.Quaternion();
  const _qRoll = new THREE.Quaternion();

  function applyGestureRotation({ dYaw = 0, dPitch = 0, dRoll = 0 } = {}) {
    if (!camera || !controls || !targetGroup) return;

    if (manipulationMode === "object") {
      // Rotación libre 360° × 360° × 360° sobre X, Y y Z relativos a la vista (cero gimbal lock, cero tope 180°)
      _camUp.set(0, 1, 0).applyQuaternion(camera.quaternion).normalize();
      _camRight.set(1, 0, 0).applyQuaternion(camera.quaternion).normalize();
      _camForward.set(0, 0, -1).applyQuaternion(camera.quaternion).normalize();
      _qYaw.setFromAxisAngle(_camUp, dYaw);
      _qPitch.setFromAxisAngle(_camRight, dPitch);
      _qRoll.setFromAxisAngle(_camForward, dRoll);
      targetGroup.quaternion.premultiply(_qYaw).premultiply(_qPitch).premultiply(_qRoll).normalize();
    } else {
      // Órbita cámara continua (azimut 360° + paso fluido sobre polos transfiriendo exceso a cuaternión)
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
  }

  function applyGestureZoom(factor = 1.0) {
    if (!camera || !controls) return false;
    const f = Math.max(0.75, Math.min(1.35, Number(factor) || 1.0));
    _offset.copy(camera.position).sub(controls.target);
    const curDist = Math.max(0.05, _offset.length());
    const minD = Math.max(0.05, controls.minDistance || activeSceneBounds.minDistance || 0.5);
    const maxD = Math.max(minD * 4.0, controls.maxDistance || activeSceneBounds.maxDistance || 120.0);
    const nextDist = Math.max(minD, Math.min(maxD, curDist * f));
    _offset.setLength(nextDist);
    camera.position.copy(controls.target).add(_offset);
    camera.lookAt(controls.target);
    controls.update();
    syncViewToStore();
    return true;
  }

  const _panDelta = new THREE.Vector3();
  function applyGesturePan({ dx = 0, dy = 0 } = {}) {
    if (!camera || !controls) return false;
    const dist = Math.max(0.25, camera.position.distanceTo(controls.target));
    const scale = dist * 0.42;
    _camRight.set(1, 0, 0).applyQuaternion(camera.quaternion).normalize();
    _camUp.set(0, 1, 0).applyQuaternion(camera.quaternion).normalize();
    _panDelta.set(0, 0, 0)
      .addScaledVector(_camRight, -(Number(dx) || 0) * scale)
      .addScaledVector(_camUp, (Number(dy) || 0) * scale);
    // Límites seguros de encuadre proporcionales al tamaño físico de la escena
    const baseCenter = new THREE.Vector3(
      activeSceneBounds.center?.[0] || 0,
      activeSceneBounds.center?.[1] || 0,
      activeSceneBounds.center?.[2] || 0
    );
    const maxPan = Math.max(14.0, activeSceneBounds.maxPanRadius || 14.0);
    const nextTarget = controls.target.clone().add(_panDelta);
    const relOffset = nextTarget.clone().sub(baseCenter);
    if (relOffset.length() > maxPan) {
      relOffset.setLength(maxPan);
      nextTarget.copy(baseCenter).add(relOffset);
      _panDelta.copy(nextTarget).sub(controls.target);
    }
    controls.target.add(_panDelta);
    camera.position.add(_panDelta);
    camera.lookAt(controls.target);
    controls.update();
    syncViewToStore();
    return true;
  }

  function resetOrientation() {
    if (camera && controls) {
      camera.position.copy(DEFAULT_CAM_POS);
      controls.target.copy(DEFAULT_TARGET);
      camera.lookAt(DEFAULT_TARGET);
      controls.update();
    }
    if (targetGroup) {
      targetGroup.quaternion.identity();
    }
    syncViewToStore();
  }

  // Dibujo de vista previa opcional del esqueleto de mano
  function drawTrackingPreview(landmarks, stateSnap) {
    if (!showPreviewOverlay || previewCard.hidden || !previewCtx) return;
    const w = previewCanvas.width;
    const h = previewCanvas.height;
    previewCtx.clearRect(0, 0, w, h);

    const video = cameraControl?.getVideoElement?.();
    if (video && video.readyState >= 2 && video.videoWidth > 0) {
      previewCtx.save();
      previewCtx.scale(-1, 1);
      previewCtx.drawImage(video, -w, 0, w, h);
      previewCtx.restore();
      previewCtx.fillStyle = "rgba(7, 16, 24, 0.35)";
      previewCtx.fillRect(0, 0, w, h);
    } else {
      previewCtx.fillStyle = "#0a131c";
      previewCtx.fillRect(0, 0, w, h);
    }

    const handsToDraw = gestureCtrl.getLastAllLandmarks?.();
    const list = (Array.isArray(handsToDraw) && handsToDraw.length)
      ? handsToDraw
      : (Array.isArray(landmarks) && landmarks.length >= 21 ? [landmarks] : []);
    if (list.length > 0) {
      const mirror = gestureCtrl.getConfig().mirrorX;
      const px = (pt) => (mirror ? (1 - pt.x) : pt.x) * w;
      const py = (pt) => pt.y * h;

      for (let hIdx = 0; hIdx < list.length; hIdx++) {
        const hand = list[hIdx];
        if (!Array.isArray(hand) || hand.length < 21) continue;
        previewCtx.strokeStyle = hIdx === 1
          ? "#fbbf24"
          : (stateSnap.fsmState === GESTURE_FSM.ROTATING ? "#34d399" : "#38bdf8");
        previewCtx.lineWidth = 1.8;
        for (const [a, b] of HAND_CONNECTIONS) {
          previewCtx.beginPath();
          previewCtx.moveTo(px(hand[a]), py(hand[a]));
          previewCtx.lineTo(px(hand[b]), py(hand[b]));
          previewCtx.stroke();
        }
        for (let i = 0; i < 21; i++) {
          previewCtx.fillStyle = (i === 4 || i === 8) ? "#fbbf24" : "#e2e8f0";
          previewCtx.beginPath();
          previewCtx.arc(px(hand[i]), py(hand[i]), (i === 4 || i === 8) ? 3.5 : 2.1, 0, Math.PI * 2);
          previewCtx.fill();
        }
      }
      previewMeta.textContent = `${list.length} mano(s) · Pinza: ${stateSnap.pinchRatio.toFixed(2)} · ${stateSnap.fsmState}`;
    } else {
      previewMeta.textContent = stateSnap.availableGestureLabel || stateSnap.uiStatus;
    }
  }

  function updateStatusUI(snap) {
    statusPill.textContent = snap.uiStatus;
    let level = "off";
    if (snap.uiStatus === GESTURE_UI_STATUS.MANIPULATING) level = "manipulating";
    else if (snap.uiStatus === GESTURE_UI_STATUS.DETECTED) level = "detected";
    else if (snap.uiStatus === GESTURE_UI_STATUS.LOST) level = "lost";
    else if (snap.uiStatus === GESTURE_UI_STATUS.SEARCHING && snap.enabled) level = "searching";
    statusPill.dataset.level = level;

    fsmBadge.textContent = `FSM: ${snap.fsmState}`;
    availGestureBadge.textContent = snap.availableGestureLabel || "Gestos inactivos";
    availGestureBadge.dataset.hands = String(Number(snap.detectedHandsCount || 0));
    const manipOn = gestureManager ? Boolean(gestureManager.getStatus().universalEnabled) : Boolean(snap.enabled);
    toggleBtn.textContent = manipOn ? "Desactivar control gestual" : "Activar control gestual";
    toggleBtn.classList.toggle("active", manipOn);
    toggleBtn.setAttribute("aria-pressed", String(manipOn));

    if (snap.error) {
      errBox.hidden = false;
      errBox.textContent = snap.error;
    } else if (webglAvailable) {
      errBox.hidden = true;
    }
    updatePerfLine(snap);
  }

  function updatePerfLine(snap = gestureCtrl?.getState?.()) {
    const fpsStr = currentRenderFps > 0 ? `${currentRenderFps} FPS` : "-- FPS";
    if (!snap || !snap.enabled) {
      const memStr = snap?.memoryMB ? ` · RAM JS ${snap.memoryMB} MB` : "";
      perfSpan.textContent = `Render: ${fpsStr} · Gestos en reposo (0% inferencia)${memStr}`;
      return;
    }
    const modeTag = snap.executionMode === "worker" ? "Worker" : (snap.executionMode === "main-thread" ? "Hilo" : "Cargando");
    const memStr = snap.memoryMB ? ` · ${snap.memoryMB} MB` : "";
    perfSpan.textContent = `Render: ${fpsStr} · Inf: ${snap.inferMs} ms (${snap.effectiveHz} Hz · ${modeTag}/${snap.delegate})${memStr}`;
  }

  const ownsGestureCtrl = !sharedGestureCtrl;
  const gestureCtrl = sharedGestureCtrl || createGestureController({
    cameraControl,
    onRotate: (delta) => applyGestureRotation(delta),
    onTwoHandZoom: (ev) => applyGestureZoom(1.0 - (ev?.dZoom || 0) * 1.4),
    onTwoHandPan: (ev) => applyGesturePan({ dx: ev?.dx || 0, dy: ev?.dy || 0 }),
    onReflex: (ev) => {
      try { onReflex?.(ev); } catch {}
    },
    onStateChange: (snap) => {
      updateStatusUI(snap);
      try {
        onSensorSync?.({
          gestures_enabled: Boolean(snap.enabled),
          reflex_enabled: Boolean(snap.enabled),
          gesture_fsm_state: snap.fsmState,
          gesture_ui_status: snap.uiStatus,
          gesture_delegate: snap.delegate,
        });
      } catch {}
    },
    onLandmarks: (lm, snap) => drawTrackingPreview(lm, snap),
    onTelemetry: (snap) => updatePerfLine(snap),
    onError: (msg) => {
      errBox.hidden = false;
      errBox.textContent = msg;
    },
  });
  let sharedStatusTimer = 0;
  if (!ownsGestureCtrl) {
    sharedStatusTimer = setInterval(() => {
      if (!active) return;
      const snap = gestureCtrl.getState();
      updateStatusUI(snap);
      if (showPreviewOverlay) drawTrackingPreview(gestureCtrl.getLastLandmarks(), snap);
    }, 220);
  }

  // Sincronizar selector de cámara con camera.js sin abrir streams duplicados
  const unsubCamUi = cameraControl?.onStateChange?.((camState) => {
    const devs = camState.devices || [{ deviceId: "", label: "Cámara predeterminada" }];
    const currentVal = camState.deviceId || "";
    camSel.replaceChildren();
    for (const d of devs) {
      const o = new Option(d.label, d.deviceId);
      if (d.deviceId === currentVal) o.selected = true;
      camSel.append(o);
    }
  });

  // Eventos de UI
  toggleBtn.onclick = () => {
    if (gestureManager) {
      gestureManager.setActiveTarget({ moduleId: "sim3d", objectId: dynamicScenePayload?.scene_id || null });
      const next = !gestureManager.getStatus().universalEnabled;
      void gestureManager.setUniversalEnabled(next, { openCameraIfNeeded: true });
      return;
    }
    const next = !gestureCtrl.getState().enabled;
    void gestureCtrl.setEnabled(next);
  };

  dynBuildBtn.onclick = () => void buildDynamicFromPrompt();
  dynPromptInp.onkeydown = (ev) => {
    if (ev.key === "Enter") {
      ev.preventDefault();
      void buildDynamicFromPrompt();
    }
  };
  gradBtn.onclick = () => {
    if (!dynamicScenePayload) {
      const msg = "Primero genera una superficie escalar z = f(x, y) o una superficie implícita F(x,y,z) = 0 para mostrar su gradiente.";
      sciMetaBox.textContent = msg;
      onNotice?.(msg, "info");
      return;
    }
    const compat = dynamicScenePayload.compatible_tools;
    if (Array.isArray(compat) && compat.length && !compat.includes("gradient")) {
      const msg = "El gradiente escalar no aplica a esta geometría; usa las herramientas compatibles del modelo activo.";
      sciMetaBox.textContent = msg;
      onNotice?.(msg, "info");
      return;
    }
    void mutateDynamicScene({ show_gradient: !dynamicScenePayload.show_gradient });
  };
  secBtn.onclick = () => {
    if (!dynamicScenePayload) {
      const msg = "Primero genera un modelo 3D compatible para aplicar una sección transversal.";
      sciMetaBox.textContent = msg;
      onNotice?.(msg, "info");
      return;
    }
    const enabled = !Boolean(dynamicScenePayload.cross_section?.enabled);
    void mutateDynamicScene({ cross_section: { enabled, axis: "y", value: 0.0 } });
  };
  levelBtn.onclick = () => {
    if (!dynamicScenePayload) return;
    void mutateDynamicScene({ show_level_curves: !dynamicScenePayload.show_level_curves });
  };
  normalsBtn.onclick = () => {
    if (!dynamicScenePayload) return;
    void mutateDynamicScene({ show_normals: !dynamicScenePayload.show_normals });
  };
  fieldLinesBtn.onclick = () => {
    if (!dynamicScenePayload) return;
    void mutateDynamicScene({ show_field_lines: dynamicScenePayload.show_field_lines === false });
  };
  tpBtn.onclick = () => {
    if (!dynamicScenePayload) return;
    const x0 = Number(tpXInp.value);
    const y0 = Number(tpYInp.value);
    if (!Number.isFinite(x0) || !Number.isFinite(y0)) return;
    void mutateDynamicScene({
      show_tangent_plane: true,
      tangent_point: [x0, y0],
      show_gradient: true,
      gradient_point: [x0, y0],
    });
  };
  undoBtn.onclick = () => void undoDynamicScene();
  redoBtn.onclick = () => void redoDynamicScene();
  switchViewBtn.onclick = () => {
    syncViewToStore();
    if (typeof switchLabViewCb === "function") {
      switchLabViewCb(stageViewId === "sim" ? "sim3d" : "sim");
    }
  };
  holoBtn.onclick = () => {
    window.open("/hologram", "seraph_hologram_output", "width=1080,height=760,menubar=no,toolbar=no,location=no,status=no");
    setTimeout(() => broadcastHologramSync("scene"), 450);
  };
  playBtn.onclick = () => {
    simPlaying = !simPlaying;
    playBtn.textContent = simPlaying ? "⏸" : "▶";
    syncViewToStore();
    broadcastHologramSync("state");
  };
  timelineRange.oninput = () => {
    simPlaying = false;
    playBtn.textContent = "▶";
    simTimelineNorm = Math.max(0, Math.min(1, Number(timelineRange.value) || 0));
    if (activeMeshGroup && dynamicScenePayload?.timeline?.enabled) {
      applyTemporalInterpolation(activeMeshGroup, simTimelineNorm);
      const tl = dynamicScenePayload.timeline;
      const tVal = (tl.t_min || 0) + simTimelineNorm * ((tl.t_max || 1) - (tl.t_min || 0));
      timelineLbl.textContent = `t = ${tVal.toFixed(2)}`;
    }
    syncViewToStore();
    broadcastHologramSync("state");
  };
  if (holoChannel) {
    holoChannel.onmessage = (ev) => {
      if (ev?.data?.type === "hologram_request_sync") {
        broadcastHologramSync("scene");
      }
    };
  }
  controls?.addEventListener?.("change", () => {
    syncViewToStore();
    broadcastHologramSync("state");
  });

  presetSel.onchange = () => {
    const chosen = String(presetSel.value || "").trim();
    if (!chosen) return;
    dynPromptInp.value = chosen;
    void buildDynamicFromPrompt(chosen);
    presetSel.value = "";
  };

  btnObject.onclick = () => {
    manipulationMode = "object";
    btnObject.classList.add("active");
    btnOrbit.classList.remove("active");
    modeBadge.textContent = "Modo: Rotación 360° libre";
  };
  btnOrbit.onclick = () => {
    manipulationMode = "orbit";
    btnOrbit.classList.add("active");
    btnObject.classList.remove("active");
    modeBadge.textContent = "Modo: Órbita cámara (360°)";
  };

  resetBtn.onclick = () => resetOrientation();

  camSel.onchange = () => {
    void cameraControl?.selectDevice?.(camSel.value);
  };
  camRefreshBtn.onclick = () => {
    void cameraControl?.enumerate?.(true);
  };
  delSel.onchange = () => {
    gestureCtrl.configure({ delegate: delSel.value });
  };
  hzSel.onchange = () => {
    gestureCtrl.configure({ targetHz: Number(hzSel.value) });
  };
  previewChk.onchange = () => {
    showPreviewOverlay = Boolean(previewChk.checked);
    previewCard.hidden = !showPreviewOverlay;
    if (showPreviewOverlay) {
      drawTrackingPreview(gestureCtrl.getLastLandmarks(), gestureCtrl.getState());
    }
  };

  benchBtn.onclick = async () => {
    benchBtn.disabled = true;
    diagOut.hidden = false;
    diagOut.textContent = "Ejecutando benchmark MediaPipe (640×480, CPU vs GPU, Worker vs Hilo)…";
    try {
      const res = await gestureCtrl.benchmarkDelegates({ frames: 10, width: 640, height: 480 });
      const lines = [];
      for (const [k, v] of Object.entries(res)) {
        if (v.ok) {
          lines.push(`${k}: ${v.avgInferMs} ms (p95 ${v.p95InferMs} ms, init ${v.initMs} ms, máx ${v.maxTheoreticalHz} Hz)`);
        } else {
          lines.push(`${k}: NO DISP (${String(v.error || "").slice(0, 52)})`);
        }
      }
      diagOut.textContent = lines.join("\n");
    } catch (err) {
      diagOut.textContent = "Error benchmark: " + (err?.message || err);
    } finally {
      benchBtn.disabled = false;
    }
  };

  function makeSyntheticHand(cx, cy, pinchGap, scale = 0.22) {
    const lm = Array.from({ length: 21 }, (_, idx) => ({ x: cx, y: cy + 0.05, z: 0 }));
    lm[0] = { x: cx, y: cy + scale, z: 0 };            // muñeca
    lm[9] = { x: cx, y: cy, z: 0 };                    // MCP medio -> handScale = scale
    lm[4] = { x: cx - pinchGap * 0.5, y: cy - 0.06, z: 0 }; // punta pulgar
    lm[8] = { x: cx + pinchGap * 0.5, y: cy - 0.06, z: 0 }; // punta índice
    lm[5] = { x: cx - 0.04, y: cy, z: 0 };
    lm[13] = { x: cx + 0.04, y: cy, z: 0 };
    lm[17] = { x: cx + 0.08, y: cy + 0.02, z: 0 };
    lm[12] = { x: cx, y: cy - 0.14, z: 0 };
    lm[16] = { x: cx + 0.05, y: cy - 0.12, z: 0 };
    lm[20] = { x: cx + 0.09, y: cy - 0.09, z: 0 };
    return lm;
  }

  selfTestBtn.onclick = async () => {
    selfTestBtn.disabled = true;
    diagOut.hidden = false;
    const wasEnabled = gestureCtrl.getState().enabled;
    const wasUniv = Boolean(gestureManager?.getStatus?.()?.universalEnabled);
    if (gestureManager) {
      gestureManager.setActiveTarget({ moduleId: "sim3d", objectId: dynamicScenePayload?.scene_id || null });
      if (!wasUniv) {
        await gestureManager.setUniversalEnabled(true, { openCameraIfNeeded: false, userInitiated: false });
      }
      gestureCtrl.configure({ manipulationEnabled: true });
    } else if (!wasEnabled) {
      await gestureCtrl.setEnabled(true, { openCameraIfNeeded: false });
    }
    resetOrientation();
    const startCam = camera ? camera.position.clone() : null;
    const startQuat = targetGroup ? targetGroup.quaternion.clone() : null;
    let ts = performance.now() + 100;
    const statesSeen = new Set();

    // 1. Mano abierta (TRACKING)
    for (let i = 0; i < 3; i++) {
      ts += 66;
      const r = gestureCtrl.processLandmarks(makeSyntheticHand(0.5, 0.5, 0.16), ts, "Right");
      statesSeen.add(r.fsmState);
    }
    // 2. Inicio de pinza (GRABBING -> cero rotación)
    ts += 66;
    const rGrab = gestureCtrl.processLandmarks(makeSyntheticHand(0.5, 0.5, 0.03), ts, "Right");
    statesSeen.add(rGrab.fsmState);

    // 3. Arrastre horizontal (derecha/izquierda) y vertical (ROTATING)
    let yawSum = 0;
    let pitchSum = 0;
    for (let i = 1; i <= 8; i++) {
      ts += 66;
      const r = gestureCtrl.processLandmarks(makeSyntheticHand(0.5 - i * 0.025, 0.5 - i * 0.012, 0.03), ts, "Right");
      statesSeen.add(r.fsmState);
      yawSum += r.dYaw;
      pitchSum += r.dPitch;
    }
    // Giro contrario
    let yawBack = 0;
    for (let i = 7; i >= 3; i--) {
      ts += 66;
      const r = gestureCtrl.processLandmarks(makeSyntheticHand(0.5 - i * 0.025, 0.5 - 8 * 0.012, 0.03), ts, "Right");
      yawBack += r.dYaw;
    }

    // 4. Soltar pinza -> debe detener rotación (dYaw === 0, dPitch === 0)
    ts += 66;
    const rRel = gestureCtrl.processLandmarks(makeSyntheticHand(0.42, 0.40, 0.16), ts, "Right");
    statesSeen.add(rRel.fsmState);

    // 5. Volver a pellizcar y provocar pérdida brusca de seguimiento
    ts += 66;
    gestureCtrl.processLandmarks(makeSyntheticHand(0.42, 0.40, 0.03), ts, "Right");
    ts += 66;
    const rLost = gestureCtrl.processLandmarks(null, ts, null);
    // 6. Re-adquisición lejana ya pellizcada -> debe producir CERO salto (0, 0)
    ts += 66;
    const rReacq = gestureCtrl.processLandmarks(makeSyntheticHand(0.82, 0.22, 0.03), ts, "Right");

    const camMoved = startCam && camera ? Number(camera.position.distanceTo(startCam).toFixed(3)) : 0;
    const quatMoved = startQuat && targetGroup ? Number(startQuat.angleTo(targetGroup.quaternion).toFixed(3)) : 0;
    const zeroJumpOk = rGrab.dYaw === 0 && rRel.dYaw === 0 && rLost.dYaw === 0 && rReacq.dYaw === 0 && rReacq.dPitch === 0;
    const dirOk = yawSum > 0.05 && yawBack < -0.02 && Math.abs(pitchSum) > 0.02;

    diagOut.textContent =
      `FSM: ${Array.from(statesSeen).join("→")} | ${zeroJumpOk && dirOk ? "PASS" : "CHECK"}\n` +
      `Δyaw(+): ${yawSum.toFixed(3)} rad · Δyaw(−): ${yawBack.toFixed(3)} rad · Δpitch: ${pitchSum.toFixed(3)} rad\n` +
      `Suelta=0: ${rRel.dYaw === 0} · Pérdida=${rLost.uiStatus} · Re-adq salto=0: ${rReacq.dYaw === 0 && rReacq.dPitch === 0}\n` +
      `Δcam: ${camMoved} · Δquat: ${quatMoved} rad · Render: ${currentRenderFps} FPS`;

    if (gestureManager) {
      if (!wasUniv) {
        await gestureManager.setUniversalEnabled(false, { openCameraIfNeeded: false, userInitiated: false });
      }
      if (!wasEnabled && gestureCtrl.getState().enabled) {
        await gestureCtrl.setEnabled(false, { openCameraIfNeeded: false });
      }
    } else if (!wasEnabled) {
      await gestureCtrl.setEnabled(false, { openCameraIfNeeded: false });
    }
    selfTestBtn.disabled = false;
  };

  // Bucle de renderizado 3D (independiente de la inferencia de gestos y de la integración numérica)
  function renderLoop() {
    if (!active || !renderer || !scene || !camera) {
      rafId = 0;
      return;
    }
    rafId = requestAnimationFrame(renderLoop);
    if (document.hidden) return;
    const nowFrame = performance.now();
    const dtSec = Math.min(0.1, Math.max(0.001, (nowFrame - lastFrameWallMs) / 1000.0));
    lastFrameWallMs = nowFrame;

    // Interpolación temporal fluida sobre frames numéricos verificados
    if (simPlaying && dynamicScenePayload?.timeline?.enabled && activeMeshGroup) {
      const dur = Math.max(2.0, Number(dynamicScenePayload.timeline.duration_s) || 6.0);
      simTimelineNorm = (simTimelineNorm + dtSec / dur) % 1.0;
      applyTemporalInterpolation(activeMeshGroup, simTimelineNorm);
      timelineRange.value = simTimelineNorm.toFixed(3);
      const tl = dynamicScenePayload.timeline;
      const tVal = (tl.t_min || 0) + simTimelineNorm * ((tl.t_max || 1) - (tl.t_min || 0));
      timelineLbl.textContent = `t = ${tVal.toFixed(2)}`;
      if ((renderFrames % 3) === 0) broadcastHologramSync("state");
    }

    updateOrientation();
    controls?.update();
    renderer.render(scene, camera);

    totalRenderedFrames++;
    if (dynamicScenePayload) {
      lastRenderedSceneId = String(dynamicScenePayload.scene_id || "");
      lastRenderedRevision = Number(dynamicScenePayload.revision || 1);
    }
    flushRenderedFrameWaiters();

    renderFrames++;
    const now = performance.now();
    if (now - renderFpsWindowStart >= 1000) {
      currentRenderFps = Math.round((renderFrames * 1000) / (now - renderFpsWindowStart));
      renderFrames = 0;
      renderFpsWindowStart = now;
      updatePerfLine();
    }
  }

  function setActive(flag) {
    const next = Boolean(flag);
    active = next;
    // Jamás pausar el GestureController global compartido al salir de Sim3D (rompería CAD Studio y Simulación)
    if (ownsGestureCtrl) {
      gestureCtrl.setVisible(next);
    } else if (next) {
      gestureCtrl.setVisible(true);
      gestureManager?.setActiveTarget?.({ moduleId: stageViewId });
    }
    // Suspender Ophanim cuando el visor 3D está activo para proteger Intel UHD Graphics y RAM
    try { onSetRendererSuspended?.(next); } catch {}
    try { onSensorSync?.({ renderer_3d_state: next ? "active" : "suspended" }); } catch {}
    if (next) {
      resizeRenderer();
      if (!rafId && renderer) {
        renderFrames = 0;
        renderFpsWindowStart = performance.now();
        rafId = requestAnimationFrame(renderLoop);
      }
    } else if (rafId) {
      cancelAnimationFrame(rafId);
      rafId = 0;
    }
  }

  setActive(true);
  updateStatusUI(gestureCtrl.getState());

  function attachTo(nextContainer, { viewId: nextViewId, onSwitchLabView: nextSwitchCb } = {}) {
    if (!nextContainer) return api;
    currentHostContainer = nextContainer;
    if (nextViewId === "sim" || nextViewId === "sim3d") {
      stageViewId = nextViewId;
    }
    if (nextSwitchCb !== undefined) {
      switchLabViewCb = typeof nextSwitchCb === "function" ? nextSwitchCb : null;
    }
    switchViewBtn.textContent = stageViewId === "sim" ? "⇄ Ver en Cálculo 3D" : "⇄ Ver en Simulación";
    switchViewBtn.hidden = typeof switchLabViewCb !== "function";
    if (root.parentElement !== nextContainer) {
      nextContainer.replaceChildren(root);
    }
    setActive(true);
    requestAnimationFrame(() => resizeRenderer());
    syncViewToStore();
    return api;
  }

  function detachFrom(ownerContainer) {
    if (ownerContainer && root.parentElement !== ownerContainer) {
      return false;
    }
    setActive(false);
    return true;
  }

  const api = {
    getInstanceId: () => instanceId,
    getRootElement: () => root,
    isCanvasMounted: () => Boolean(active && webglAvailable && renderer?.domElement?.isConnected
      && root.contains(renderer.domElement) && renderer.domElement.getClientRects().length
      && canvasHost.clientWidth > 0 && canvasHost.clientHeight > 0),
    attachTo,
    detachFrom,
    setActive,
    setGestureEnabled: (enabled) => (
      gestureManager
        ? gestureManager.setUniversalEnabled(Boolean(enabled))
        : gestureCtrl.setEnabled(Boolean(enabled))
    ),
    resetOrientation,
    applyManualRotation: (delta) => {
      applyGestureRotation(delta);
      syncViewToStore();
      broadcastHologramSync("state");
    },
    applyRotation: (delta) => {
      applyGestureRotation(delta);
      syncViewToStore();
      broadcastHologramSync("state");
    },
    applyZoom: (factor) => {
      const ok = applyGestureZoom(factor);
      broadcastHologramSync("state");
      return ok;
    },
    applyPan: (delta) => {
      const ok = applyGesturePan(delta);
      broadcastHologramSync("state");
      return ok;
    },
    changeRepresentation: (mode, opts) => changeRepresentation(mode, opts),
    getRepresentationMode: () => representationMode,
    setCamera,
    getCameraState,
    getCameraClippingAndBounds: () => ({
      near: camera ? Number(camera.near) : null,
      far: camera ? Number(camera.far) : null,
      minDistance: controls ? Number(controls.minDistance) : null,
      maxDistance: controls ? Number(controls.maxDistance) : null,
      sceneRadius: Number(activeSceneBounds.radius || 0),
      sceneCenter: [...(activeSceneBounds.center || [0, 0, 0])],
      position: camera ? [camera.position.x, camera.position.y, camera.position.z] : null,
      target: controls ? [controls.target.x, controls.target.y, controls.target.z] : null,
    }),
    getViewId: () => stageViewId,
    loadDynamicScene,
    waitNextRenderedFrame,
    async checkParticleMotion({ reveal = false, timeoutMs = 750 } = {}) {
      const group = activeMeshGroup;
      if (!group || !camera || !dynamicScenePayload?.timeline?.enabled) return false;
      if (reveal) {
        simPlaying = true;
        playBtn.textContent = "⏸";
        adaptStageToSceneBounds({preserveCamera:false});
      }
      const tracks = group.children.flatMap(c => c.userData?.spheres || []);
      if (!tracks.length) return false;
      const initial = tracks.map(s => s.position.clone());
      const end = performance.now() + timeoutMs;
      const first = renderFrames;
      do {
        await new Promise(resolve => setTimeout(resolve, 45));
        if (group !== activeMeshGroup || !group.visible) return false;
        if (renderFrames === first) continue;
        if (tracks.some((s,i) => {
          if (!s.visible || !s.parent?.visible || !s.material.visible || !s.material.opacity) return false;
          const clip = s.getWorldPosition(s.position.clone()).project(camera);
          return Math.max(Math.abs(clip.x),Math.abs(clip.y),Math.abs(clip.z)) <= 1 &&
            (!simPlaying || s.position.distanceToSquared(initial[i]) > 1e-12);
        })) return true;
      } while (performance.now() < end);
      return false;
    },
    getLastRenderedMeta: () => ({
      scene_id: lastRenderedSceneId,
      revision: lastRenderedRevision,
      frame_number: totalRenderedFrames,
    }),
    buildDynamicFromPrompt,
    mutateDynamicScene,
    undoDynamicScene,
    redoDynamicScene,
    getDynamicScene: () => dynamicScenePayload,
    wasUpdatedInPlace: () => dynamicUpdatedInPlace,
    seekTimeline(deltaSec = 0) {
      if (!dynamicScenePayload?.timeline?.enabled || !activeMeshGroup) return false;
      simPlaying = false;
      playBtn.textContent = "▶";
      const dur = Math.max(2.0, Number(dynamicScenePayload.timeline.duration_s) || 6.0);
      simTimelineNorm = Math.max(0, Math.min(1, simTimelineNorm + Number(deltaSec || 0) / dur));
      applyTemporalInterpolation(activeMeshGroup, simTimelineNorm);
      timelineRange.value = simTimelineNorm.toFixed(3);
      broadcastHologramSync("state");
      return true;
    },
    setAnimationPaused(paused) {
      simPlaying = !Boolean(paused);
      playBtn.textContent = simPlaying ? "⏸" : "▶";
      broadcastHologramSync("state");
      return !simPlaying;
    },
    getSceneTime() {
      const tl = dynamicScenePayload?.timeline;
      return {t:tl ? tl.t_min+(tl.t_max-tl.t_min)*simTimelineNorm : null, playing:simPlaying};
    },
    setSceneTime(tVal = 0, playing = null) {
      if (!dynamicScenePayload?.timeline?.enabled || !activeMeshGroup) return false;
      const tl = dynamicScenePayload.timeline;
      const span = Math.max(1e-5, (tl.t_max || 1) - (tl.t_min || 0));
      simTimelineNorm = Math.max(0, Math.min(1, (Number(tVal) - (tl.t_min || 0)) / span));
      if (playing !== null && playing !== undefined) {
        simPlaying = Boolean(playing);
        playBtn.textContent = simPlaying ? "⏸" : "▶";
      }
      applyTemporalInterpolation(activeMeshGroup, simTimelineNorm);
      timelineRange.value = simTimelineNorm.toFixed(3);
      timelineLbl.textContent = `t = ${Number(tVal).toFixed(2)}`;
      broadcastHologramSync("state");
      return true;
    },
    configureGestures(cfg = {}) {
      if (cfg.sensitivity !== undefined) {
        sensCtrl.inp.value = String(cfg.sensitivity);
        sensCtrl.out.textContent = Number(cfg.sensitivity).toFixed(2);
      }
      if (cfg.smoothing !== undefined) {
        smoothCtrl.inp.value = String(cfg.smoothing);
        smoothCtrl.out.textContent = Number(cfg.smoothing).toFixed(2);
      }
      if (cfg.deadzone !== undefined) {
        deadCtrl.inp.value = String(cfg.deadzone);
        deadCtrl.out.textContent = Number(cfg.deadzone).toFixed(3);
      }
      gestureCtrl.configure(cfg);
      return gestureCtrl.getState();
    },
    broadcastHologramSync,
    setManipulationMode(m) {
      if (m === "object") btnObject.click();
      else btnOrbit.click();
    },
    setSceneKind(k) {
      if (k === "piece") btnPiece.click();
      else btnSurface.click();
    },
    getOrientation() {
      return {
        mode: manipulationMode,
        sceneKind,
        cameraPos: camera ? { x: Number(camera.position.x.toFixed(4)), y: Number(camera.position.y.toFixed(4)), z: Number(camera.position.z.toFixed(4)) } : null,
        objectQuat: targetGroup ? {
          x: Number(targetGroup.quaternion.x.toFixed(5)),
          y: Number(targetGroup.quaternion.y.toFixed(5)),
          z: Number(targetGroup.quaternion.z.toFixed(5)),
          w: Number(targetGroup.quaternion.w.toFixed(5)),
        } : null,
        renderFps: currentRenderFps,
      };
    },
    getGestureState: () => gestureCtrl.getState(),
    processSyntheticLandmarks: (landmarks, ts, handedness, confidence, allHands) =>
      gestureCtrl.processLandmarks(landmarks, ts, handedness, confidence, allHands),
    benchmarkDelegates: (opts) => gestureCtrl.benchmarkDelegates(opts),
    destroy() {
      syncViewToStore();
      setActive(false);
      ro.disconnect();
      if (sharedStatusTimer) { clearInterval(sharedStatusTimer); sharedStatusTimer = 0; }
      clearTimeout(paramMutateTimer);
      try { holoChannel?.close?.(); } catch {}
      try { unsubCamUi?.(); } catch {}
      if (ownsGestureCtrl) gestureCtrl.destroy();
      if (activeMeshGroup) disposeObject3D(activeMeshGroup);
      if (controls) controls.dispose();
      if (renderer) {
        renderer.dispose();
        renderer.domElement.remove();
      }
      if (window.__SERAPH_SIM3D__ === api) delete window.__SERAPH_SIM3D__;
      if (window.__SERAPH_UNIFIED_3D__ === api) delete window.__SERAPH_UNIFIED_3D__;
    },
  };

  window.__SERAPH_SIM3D__ = api;
  window.__SERAPH_UNIFIED_3D__ = api;
  return api;
}
