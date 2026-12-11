/**
 * SERAPH Hand Landmarker Web Worker (ESM Module Worker).
 *
 * Ejecuta MediaPipe Hand Landmarker (@mediapipe/tasks-vision 1.3.0, Apache-2.0)
 * fuera del hilo principal para mantener la interfaz y el renderizado Three.js fluidos.
 * Recibe ImageBitmap transferidos con cero copias y libera cada bitmap al terminar.
 */
import { FilesetResolver, HandLandmarker } from "./vendor/mediapipe/vision_bundle.mjs";

let landmarker = null;
let activeDelegate = "CPU";
let visionFileset = null;
let lastVideoTs = -1;

async function ensureLandmarker(delegate = "CPU") {
  const normalized = delegate === "GPU" ? "GPU" : "CPU";
  if (landmarker && activeDelegate === normalized) {
    return { delegate: activeDelegate, cached: true };
  }
  if (landmarker) {
    try { landmarker.close(); } catch {}
    landmarker = null;
  }
  const t0 = performance.now();
  if (!visionFileset) {
    // useModule = true selecciona vision_wasm_module_internal.{js,wasm} compatible con Module Worker
    visionFileset = await FilesetResolver.forVisionTasks("/static/vendor/mediapipe/wasm", true);
  }
  landmarker = await HandLandmarker.createFromOptions(visionFileset, {
    baseOptions: {
      modelAssetPath: "/static/vendor/mediapipe/hand_landmarker.task",
      delegate: normalized,
    },
    runningMode: "VIDEO",
    numHands: 2,
    minHandDetectionConfidence: 0.62,
    minHandPresenceConfidence: 0.62,
    minTrackingConfidence: 0.58,
  });
  activeDelegate = normalized;
  lastVideoTs = -1;
  return { delegate: activeDelegate, initMs: Number((performance.now() - t0).toFixed(2)), cached: false };
}

self.onmessage = async (event) => {
  const msg = event.data || {};
  const id = msg.id;

  if (msg.type === "init") {
    try {
      const info = await ensureLandmarker(msg.delegate || "CPU");
      self.postMessage({ type: "ready", id, ...info });
    } catch (err) {
      self.postMessage({
        type: "error",
        id,
        stage: "init",
        delegate: msg.delegate || "CPU",
        message: err?.message || String(err),
      });
    }
    return;
  }

  if (msg.type === "detect") {
    const bitmap = msg.bitmap;
    try {
      if (!landmarker) {
        await ensureLandmarker(msg.delegate || activeDelegate);
      }
      let ts = Math.round(Number(msg.timestampMs) || performance.now());
      if (ts <= lastVideoTs) ts = lastVideoTs + 1;
      lastVideoTs = ts;

      const t0 = performance.now();
      const res = landmarker.detectForVideo(bitmap, ts);
      const inferMs = performance.now() - t0;

      const allLandmarks = Array.isArray(res?.landmarks) ? res.landmarks : [];
      const allHandedness = Array.isArray(res?.handedness)
        ? res.handedness.map((h) => h?.[0]?.categoryName || null)
        : [];
      const allScores = Array.isArray(res?.handedness)
        ? res.handedness.map((h) => Number(h?.[0]?.score ?? 0))
        : [];
      const hand = allLandmarks[0] || null;
      const handedness = allHandedness[0] || null;
      const score = allScores[0] ?? 0;

      self.postMessage({
        type: "result",
        id,
        landmarks: hand,
        handedness,
        score,
        allLandmarks,
        allHandedness,
        allScores,
        detectedHandsCount: allLandmarks.length,
        inferMs: Number(inferMs.toFixed(2)),
        timestampMs: ts,
        delegate: activeDelegate,
      });
    } catch (err) {
      self.postMessage({
        type: "error",
        id,
        stage: "detect",
        delegate: activeDelegate,
        message: err?.message || String(err),
      });
    } finally {
      if (bitmap && typeof bitmap.close === "function") {
        try { bitmap.close(); } catch {}
      }
    }
    return;
  }

  if (msg.type === "dispose") {
    if (landmarker) {
      try { landmarker.close(); } catch {}
      landmarker = null;
    }
    lastVideoTs = -1;
    self.postMessage({ type: "disposed", id });
  }
};
