/**
 * SERAPH Independent Holographic Output Bench (Fase 6 · Sección 11).
 *
 * Ventana de renderizado 3D completamente limpia (fondo negro puro, cero botones/menús):
 * - Comparte una única fuente de estado con Simulación 3D y CAD Studio mediante
 *   `BroadcastChannel("seraph-hologram-sync")` + hidratación inicial vía API REST:
 *   geometría (`seraph.sci3d.v1`), orientación (cuaternión), cámara, parámetros,
 *   tiempo de simulación, estado de animación, vista explosionada y gestos en vivo.
 * - Modos de proyección óptica preparados para la futura geometría de cápsula:
 *     1 = `single` (proyección limpia)
 *     2 = `mirror_h` (espejo horizontal para divisor 45° / Pepper's ghost)
 *     3 = `mirror_v` (inversión vertical para proyección superior)
 *     4 = `pepper_4way` (cuatro cámaras ortogonales sincronizadas en 1 solo WebGLRenderer)
 *   (Configurables vía `?mode=single|mirror_h|mirror_v|pepper_4way&scale=1.0` o teclas 1-4 / F).
 * - Nota técnica: prepara perfiles de proyección óptica sin presuponer hologramas volumétricos reales.
 */
import * as THREE from "./vendor/three/three.module.js";
import {
  applyExplodeFactor,
  applyTemporalInterpolation,
  buildOrUpdateDynamicGroup,
  computeCameraFraming,
  disposeObject3D,
} from "./sci3d_renderer.js";

const stage = document.getElementById("holo-stage");
const toast = document.getElementById("holo-hud-toast");
const params = new URLSearchParams(window.location.search);

const VALID_MODES = new Set(["single", "mirror_h", "mirror_v", "pepper_4way"]);
let projectionMode = VALID_MODES.has(params.get("mode")) ? params.get("mode") : "single";
const opticalScale = Math.max(0.4, Math.min(2.2, Number(params.get("scale")) || 1.0));
const offsetX = Math.max(-0.5, Math.min(0.5, Number(params.get("offset_x")) || 0));
const offsetY = Math.max(-0.5, Math.min(0.5, Number(params.get("offset_y")) || 0));

let activeScenePayload = null;
let activeMeshGroup = null;
let simTimeNorm = 0;
let simPlaying = true;
let explodeFactor = 0;
let syncCount = 0;
let lastSyncTs = 0;
let currentFps = 0;
let renderFrames = 0;
let fpsWindowStart = performance.now();
let lastFrameMs = performance.now();
let toastTimer = 0;

function showEphemeralNotice(msg) {
  if (!toast) return;
  toast.textContent = msg;
  toast.classList.add("show");
  clearTimeout(toastTimer);
  toastTimer = setTimeout(() => toast.classList.remove("show"), 1800);
}

// --- Único WebGLRenderer sobre fondo negro puro (#000000) ---
const renderer = new THREE.WebGLRenderer({ antialias: true, alpha: false, powerPreference: "default" });
renderer.setPixelRatio(Math.min(window.devicePixelRatio || 1, 1.5));
renderer.setClearColor(0x000000, 1);
stage.appendChild(renderer.domElement);

const scene = new THREE.Scene();
scene.background = new THREE.Color(0x000000);

const camera = new THREE.PerspectiveCamera(42, window.innerWidth / Math.max(1, window.innerHeight), 0.1, 100);
camera.position.set(5.2, 4.0, 5.4);
const camTarget = new THREE.Vector3(0, 0, 0);
camera.lookAt(camTarget);

// Iluminación limpia de alto contraste para proyección sobre vidrio/acrílico
scene.add(new THREE.AmbientLight(0xdbeafe, 0.85));
const keyLight = new THREE.DirectionalLight(0xffffff, 1.35);
keyLight.position.set(6, 10, 7);
scene.add(keyLight);
const rimLight = new THREE.DirectionalLight(0x38bdf8, 0.75);
rimLight.position.set(-7, 4, -6);
scene.add(rimLight);
const warmFill = new THREE.DirectionalLight(0xfbbf24, 0.35);
warmFill.position.set(0, -6, 5);
scene.add(warmFill);

const targetGroup = new THREE.Group();
targetGroup.scale.setScalar(opticalScale);
scene.add(targetGroup);

function applyMirrorCSS() {
  if (projectionMode === "mirror_h") {
    renderer.domElement.style.transform = `translate(${offsetX * 100}%, ${offsetY * 100}%) scaleX(-1)`;
  } else if (projectionMode === "mirror_v") {
    renderer.domElement.style.transform = `translate(${offsetX * 100}%, ${offsetY * 100}%) scaleY(-1)`;
  } else {
    renderer.domElement.style.transform = `translate(${offsetX * 100}%, ${offsetY * 100}%)`;
  }
}
applyMirrorCSS();

function loadScenePayload(payload) {
  if (!payload || typeof payload !== "object" || !Array.isArray(payload.geometries)) return false;
  const prevDynamic = Boolean(activeMeshGroup?.userData?.schema);
  const { group, updatedInPlace } = buildOrUpdateDynamicGroup(prevDynamic ? activeMeshGroup : null, payload);
  if (!updatedInPlace) {
    if (activeMeshGroup) {
      targetGroup.remove(activeMeshGroup);
      disposeObject3D(activeMeshGroup);
    }
    activeMeshGroup = group;
    targetGroup.add(activeMeshGroup);
  }
  activeScenePayload = payload;
  if (activeMeshGroup) {
    const fr = computeCameraFraming(activeMeshGroup, {
      fovDeg: camera.fov || 42,
      aspect: camera.aspect || 16 / 10,
    });
    camera.near = fr.near;
    camera.far = fr.far;
    camera.updateProjectionMatrix();
    if (!syncCount) {
      camTarget.set(fr.center[0], fr.center[1], fr.center[2]);
      camera.position.set(fr.cameraPosition[0], fr.cameraPosition[1], fr.cameraPosition[2]);
      camera.lookAt(camTarget);
    }
  }
  if (payload.timeline?.enabled) {
    applyTemporalInterpolation(activeMeshGroup, simTimeNorm);
  }
  applyExplodeFactor(activeMeshGroup, explodeFactor);
  return true;
}

function applyTransformState(msg) {
  if (!msg || typeof msg !== "object") return;
  if (Array.isArray(msg.cameraPos) && msg.cameraPos.length === 3) {
    camera.position.set(msg.cameraPos[0], msg.cameraPos[1], msg.cameraPos[2]);
  }
  if (Array.isArray(msg.cameraTarget) && msg.cameraTarget.length === 3) {
    camTarget.set(msg.cameraTarget[0], msg.cameraTarget[1], msg.cameraTarget[2]);
  }
  camera.lookAt(camTarget);
  if (Array.isArray(msg.objectQuat) && msg.objectQuat.length === 4) {
    targetGroup.quaternion.set(msg.objectQuat[0], msg.objectQuat[1], msg.objectQuat[2], msg.objectQuat[3]);
  }
  if (Number.isFinite(msg.simTimeNorm)) {
    simTimeNorm = Math.max(0, Math.min(1, Number(msg.simTimeNorm)));
    if (activeMeshGroup && activeScenePayload?.timeline?.enabled) {
      applyTemporalInterpolation(activeMeshGroup, simTimeNorm);
    }
  }
  if (typeof msg.simPlaying === "boolean") simPlaying = msg.simPlaying;
  if (Number.isFinite(msg.explodeFactor)) {
    explodeFactor = Number(msg.explodeFactor);
    if (activeMeshGroup) applyExplodeFactor(activeMeshGroup, explodeFactor);
  }
}

const _qY = new THREE.Quaternion();
const _qX = new THREE.Quaternion();
const _qZ = new THREE.Quaternion();
const _vUp = new THREE.Vector3(0, 1, 0);
const _vRight = new THREE.Vector3(1, 0, 0);
const _vFwd = new THREE.Vector3(0, 0, -1);

function applyGestureEvent(ev) {
  if (!ev) return;
  if (ev.type === "ROTATE") {
    _qY.setFromAxisAngle(_vUp, Number(ev.dYaw) || 0);
    _qX.setFromAxisAngle(_vRight, Number(ev.dPitch) || 0);
    _qZ.setFromAxisAngle(_vFwd, Number(ev.dRoll) || 0);
    targetGroup.quaternion.premultiply(_qY).premultiply(_qX).premultiply(_qZ).normalize();
  } else if (ev.type === "ZOOM") {
    const f = Math.max(0.75, Math.min(1.35, Number(ev.factor) || 1.0));
    camera.position.sub(camTarget).multiplyScalar(f).add(camTarget);
    camera.lookAt(camTarget);
  } else if (ev.type === "SEEK_TIMELINE" && activeScenePayload?.timeline?.enabled) {
    simPlaying = false;
    simTimeNorm = Math.max(0, Math.min(1, simTimeNorm + (Number(ev.deltaNorm) || 0) * 0.25));
    if (activeMeshGroup) applyTemporalInterpolation(activeMeshGroup, simTimeNorm);
  }
}

// --- Canal de sincronización en tiempo real ---
const channel = typeof BroadcastChannel !== "undefined" ? new BroadcastChannel("seraph-hologram-sync") : null;
if (channel) {
  channel.onmessage = (ev) => {
    const msg = ev?.data;
    if (!msg || typeof msg !== "object") return;
    if (msg.type === "hologram_scene") {
      syncCount++;
      lastSyncTs = Date.now();
      if (msg.scene) loadScenePayload(msg.scene);
      applyTransformState(msg);
    } else if (msg.type === "hologram_transform") {
      syncCount++;
      lastSyncTs = Date.now();
      applyTransformState(msg);
    } else if (msg.type === "hologram_gesture") {
      syncCount++;
      lastSyncTs = Date.now();
      applyGestureEvent(msg.gesture);
    } else if (msg.type === "hologram_mode" && VALID_MODES.has(msg.mode)) {
      projectionMode = msg.mode;
      applyMirrorCSS();
      showEphemeralNotice(`Proyección: ${projectionMode}`);
    }
  };
  // Solicitar estado inmediato al laboratorio principal
  channel.postMessage({ type: "hologram_request_sync", ts: Date.now() });
}

// Hidratación inicial de respaldo vía API REST si el usuario abre /hologram directamente
async function hydrateFromServer() {
  if (activeScenePayload) return;
  try {
    const rSci = await fetch("/api/sci3d/state");
    if (rSci.ok) {
      const d = await rSci.json();
      if (d?.active && !activeScenePayload) {
        loadScenePayload(d.active);
        return;
      }
    }
    const rCad = await fetch("/api/cad/state");
    if (rCad.ok) {
      const d = await rCad.json();
      if (d?.active && !activeScenePayload) {
        loadScenePayload(d.active);
      }
    }
  } catch {}
}
setTimeout(() => void hydrateFromServer(), 350);

// Atajos discretos de teclado (sin añadir botones ni Chrome visual al lienzo)
window.addEventListener("keydown", (ev) => {
  if (ev.key === "1") { projectionMode = "single"; applyMirrorCSS(); showEphemeralNotice("Modo 1: Proyección limpia"); }
  else if (ev.key === "2") { projectionMode = "mirror_h"; applyMirrorCSS(); showEphemeralNotice("Modo 2: Espejo horizontal (Pepper's Ghost)"); }
  else if (ev.key === "3") { projectionMode = "mirror_v"; applyMirrorCSS(); showEphemeralNotice("Modo 3: Inversión vertical"); }
  else if (ev.key === "4") { projectionMode = "pepper_4way"; applyMirrorCSS(); showEphemeralNotice("Modo 4: Pirámide 4 vistas ortogonales"); }
  else if (ev.key.toLowerCase() === "f") {
    if (!document.fullscreenElement) document.documentElement.requestFullscreen?.().catch(() => {});
    else document.exitFullscreen?.().catch(() => {});
  }
});

function resize() {
  const w = Math.max(160, window.innerWidth);
  const h = Math.max(160, window.innerHeight);
  camera.aspect = w / h;
  camera.updateProjectionMatrix();
  renderer.setSize(w, h, false);
}
window.addEventListener("resize", resize);
resize();

// Cámara auxiliar para los 4 cuadrantes de la pirámide óptica `pepper_4way`
const quadCam = new THREE.PerspectiveCamera(42, 1, 0.1, 100);
function renderPepperFourWay() {
  const w = renderer.domElement.clientWidth || window.innerWidth;
  const h = renderer.domElement.clientHeight || window.innerHeight;
  const side = Math.floor(Math.min(w, h) / 3);
  const cx = Math.floor(w / 2);
  const cy = Math.floor(h / 2);
  const radius = Math.max(3.0, camera.position.distanceTo(camTarget));
  const elev = camera.position.y - camTarget.y;

  renderer.setScissorTest(true);
  renderer.setViewport(0, 0, w, h);
  renderer.setScissor(0, 0, w, h);
  renderer.clear();

  const views = [
    // Arriba (frente), Abajo (atrás invertida), Izquierda (-90°), Derecha (+90°)
    { x: cx - Math.floor(side / 2), y: cy + Math.floor(side / 2), az: 0, up: [0, 1, 0] },
    { x: cx - Math.floor(side / 2), y: cy - Math.floor(side * 1.5), az: Math.PI, up: [0, -1, 0] },
    { x: cx - Math.floor(side * 1.5), y: cy - Math.floor(side / 2), az: -Math.PI / 2, up: [1, 0, 0] },
    { x: cx + Math.floor(side / 2), y: cy - Math.floor(side / 2), az: Math.PI / 2, up: [-1, 0, 0] },
  ];
  quadCam.aspect = 1;
  quadCam.updateProjectionMatrix();
  for (const v of views) {
    renderer.setViewport(v.x, v.y, side, side);
    renderer.setScissor(v.x, v.y, side, side);
    quadCam.position.set(
      camTarget.x + Math.sin(v.az) * radius,
      camTarget.y + elev,
      camTarget.z + Math.cos(v.az) * radius
    );
    quadCam.up.set(v.up[0], v.up[1], v.up[2]);
    quadCam.lookAt(camTarget);
    renderer.render(scene, quadCam);
  }
  renderer.setScissorTest(false);
}

function animate() {
  requestAnimationFrame(animate);
  if (document.hidden) return;
  const now = performance.now();
  const dt = Math.min(0.1, Math.max(0.001, (now - lastFrameMs) / 1000.0));
  lastFrameMs = now;

  if (simPlaying && activeScenePayload?.timeline?.enabled && activeMeshGroup) {
    const dur = Math.max(2.0, Number(activeScenePayload.timeline.duration_s) || 6.0);
    simTimeNorm = (simTimeNorm + dt / dur) % 1.0;
    applyTemporalInterpolation(activeMeshGroup, simTimeNorm);
  }

  if (projectionMode === "pepper_4way") {
    renderPepperFourWay();
  } else {
    renderer.setScissorTest(false);
    renderer.setViewport(0, 0, renderer.domElement.clientWidth || window.innerWidth, renderer.domElement.clientHeight || window.innerHeight);
    renderer.render(scene, camera);
  }

  renderFrames++;
  if (now - fpsWindowStart >= 1000) {
    currentFps = Math.round((renderFrames * 1000) / (now - fpsWindowStart));
    renderFrames = 0;
    fpsWindowStart = now;
  }
}
requestAnimationFrame(animate);

window.__SERAPH_HOLOGRAM_BENCH__ = {
  getState: () => ({
    projectionMode,
    sceneId: activeScenePayload?.scene_id || null,
    title: activeScenePayload?.title || null,
    syncCount,
    lastSyncTs,
    simTimeNorm: Number(simTimeNorm.toFixed(4)),
    simPlaying,
    explodeFactor,
    cameraPos: [Number(camera.position.x.toFixed(3)), Number(camera.position.y.toFixed(3)), Number(camera.position.z.toFixed(3))],
    objectQuat: [
      Number(targetGroup.quaternion.x.toFixed(4)),
      Number(targetGroup.quaternion.y.toFixed(4)),
      Number(targetGroup.quaternion.z.toFixed(4)),
      Number(targetGroup.quaternion.w.toFixed(4)),
    ],
    fps: currentFps,
  }),
  setProjectionMode(m) {
    if (!VALID_MODES.has(m)) return false;
    projectionMode = m;
    applyMirrorCSS();
    return true;
  },
};
