/**
 * SERAPH Isolated GestureController (FASE 3 & FASE 5).
 *
 * Módulo completamente independiente del motor 3D, de la conversación y del LLM:
 * - Usa MediaPipe Hand Landmarker (@mediapipe/tasks-vision 1.3.0, Apache-2.0) local.
 * - Reutiliza el único flujo <video> provisto por camera.js (cero conexiones duplicadas).
 * - Ejecuta inferencia desacoplada a 10–20 Hz (por defecto 15 Hz) preferentemente en Web Worker,
 *   con respaldo automático al hilo principal si el entorno/delegado lo requiere.
 * - Implementa One Euro Filter, normalización de pinza por tamaño aparente de mano,
 *   histéresis de agarre/suelta, deltas relativos con compensación espejo, zona muerta,
 *   limitador de velocidad angular y recuperación segura sin saltos ante pérdida de tracking.
 * - Máquina de estados explícita: DISABLED -> TRACKING -> GRABBING -> ROTATING -> TRACKING.
 * - Jamás dispara llamadas al LLM ni a la voz por fotograma.
 */

export const GESTURE_FSM = Object.freeze({
  DISABLED: "DISABLED",
  TRACKING: "TRACKING",
  GRABBING: "GRABBING",
  ROTATING: "ROTATING",
});

export const ACTUATOR_SAFETY_LIMITS = Object.freeze({
  maxAngularVelRadS: 2.2,
  maxForceRatio: 0.45,
  maxTravelDeg: 65,
  clampCommand({ velocityRadS = 0, forceRatio = 0, targetDeg = 0 } = {}) {
    return {
      velocityRadS: Math.max(-2.2, Math.min(2.2, Number(velocityRadS) || 0)),
      forceRatio: Math.max(0, Math.min(0.45, Number(forceRatio) || 0)),
      targetDeg: Math.max(-65, Math.min(65, Number(targetDeg) || 0)),
    };
  },
});

export const GESTURE_UI_STATUS = Object.freeze({
  CAMERA_OFF: "Cámara desconectada",
  SEARCHING: "Buscando mano",
  DETECTED: "Mano detectada",
  MANIPULATING: "Manipulación activa",
  LOST: "Seguimiento perdido",
});

/**
 * Filtro One Euro (Casiez et al., 2012): suavizado adaptativo de baja latencia.
 * Mantiene gran estabilidad en reposo y baja latencia durante movimientos intencionales.
 */
export class OneEuroFilter {
  constructor({ minCutoff = 1.4, beta = 0.08, dCutoff = 1.0 } = {}) {
    this.minCutoff = minCutoff;
    this.beta = beta;
    this.dCutoff = dCutoff;
    this._xPrev = null;
    this._dxPrev = 0;
    this._tPrev = null;
  }

  setParams({ minCutoff, beta, dCutoff } = {}) {
    if (Number.isFinite(minCutoff) && minCutoff > 0.05) this.minCutoff = minCutoff;
    if (Number.isFinite(beta) && beta >= 0) this.beta = beta;
    if (Number.isFinite(dCutoff) && dCutoff > 0.05) this.dCutoff = dCutoff;
  }

  reset() {
    this._xPrev = null;
    this._dxPrev = 0;
    this._tPrev = null;
  }

  _alpha(cutoff, dt) {
    const tau = 1.0 / (2.0 * Math.PI * Math.max(0.05, cutoff));
    return 1.0 / (1.0 + tau / Math.max(1e-4, dt));
  }

  filter(value, timestampSec) {
    if (this._xPrev === null || this._tPrev === null) {
      this._xPrev = value;
      this._dxPrev = 0;
      this._tPrev = timestampSec;
      return value;
    }
    const dt = Math.max(1e-3, Math.min(0.25, timestampSec - this._tPrev));
    this._tPrev = timestampSec;

    const dx = (value - this._xPrev) / dt;
    const aD = this._alpha(this.dCutoff, dt);
    const dxHat = aD * dx + (1 - aD) * this._dxPrev;
    this._dxPrev = dxHat;

    const cutoff = this.minCutoff + this.beta * Math.abs(dxHat);
    const aX = this._alpha(cutoff, dt);
    const xHat = aX * value + (1 - aX) * this._xPrev;
    this._xPrev = xHat;
    return xHat;
  }
}

export const HAND_CONNECTIONS = [
  [0, 1], [1, 2], [2, 3], [3, 4],
  [0, 5], [5, 6], [6, 7], [7, 8],
  [5, 9], [9, 10], [10, 11], [11, 12],
  [9, 13], [13, 14], [14, 15], [15, 16],
  [13, 17], [17, 18], [18, 19], [19, 20],
  [0, 17],
];

function clamp(v, lo, hi) {
  return Math.max(lo, Math.min(hi, v));
}

export function createGestureController({
  cameraControl,
  onRotate,
  onTwoHandZoom,
  onTwoHandPan,
  onHandPose,
  isVoiceActive,
  onStateChange,
  onLandmarks,
  onTelemetry,
  onError,
} = {}) {
  const config = {
    enabled: false,
    visible: true,
    manipulationEnabled: true, // Pinza 3D / control gestual tridimensional
    targetHz: 24,              // ~24 Hz (~41 ms ciclo)
    delegate: "GPU",           // "GPU" (Intel UHD) | "CPU" con respaldo automático
    preferWorker: true,
    mirrorX: true,
    sensitivity: 1.0,          // [0.3, 2.5]
    smoothing: 0.55,           // [0.1, 1.0] -> mapea a minCutoff del One Euro Filter
    deadzone: 0.008,           // radio en coords normalizadas [0.005, 0.04] — respuesta ágil al pellizcar
    pinchEnterRatio: 0.42,     // umbral entrada pinza normalizada por tamaño de mano
    pinchExitRatio: 0.54,      // histéresis de salida para evitar rebote
    minHandConfidence: 0.64,   // confianza mínima para confirmar seguimiento de mano
    autoContrast: true,        // asistencia ligera de contraste en poca luz
    baseGainRad: 6.8,          // rad por unidad normalizada de recorrido (~390° en barrido completo, sin tope artificial)
    maxStepRad: 0.28,          // tope angular por paso (protección contra saltos bruscos)
    maxAngularVel: 5.5,        // rad/s máximo (permite giros ágiles de 360° continuos)
    rollDeadzoneRad: 0.024,    // zona muerta suave para rotación axial (muñeca / eje Z)
  };

  let fsmState = GESTURE_FSM.DISABLED;
  let uiStatus = GESTURE_UI_STATUS.CAMERA_OFF;
  let hadHandRecently = false;
  let lostTimestamp = 0;

  // Filtros One Euro para punto de control (x, y), ángulo de muñeca (roll continuo sin salto ±π) y pinza
  const filterX = new OneEuroFilter({ minCutoff: 1.5, beta: 0.08 });
  const filterY = new OneEuroFilter({ minCutoff: 1.5, beta: 0.08 });
  const filterRoll = new OneEuroFilter({ minCutoff: 1.4, beta: 0.06 });
  const filterPinch = new OneEuroFilter({ minCutoff: 2.2, beta: 0.04 });

  // Estado de manipulación relativa
  let grabAnchor = null;     // { x, y, roll } al iniciar GRABBING
  let prevFiltered = null;   // { x, y, roll, tsSec } paso anterior en ROTATING
  let prevRawRoll = null;
  let unwrappedRoll = 0;
  let lastPinchRatio = 1.0;
  let lastLandmarks = null;
  let lastAllLandmarks = [];
  let detectedHandsCount = 0;
  let wasTwoHandActive = false;
  let lastHandedness = null;
  let lastProcessedTsMs = 0;

  // Continuidad de mano, iluminación y manipulación bimanual (zoom + pan)
  let consecutiveDetected = 0;
  let lastLightingSampleMs = 0;
  let activeLightingInfo = { luma: 120, contrast: 40, lightingProfile: "normal", softwareFilter: "none" };
  let prevTwoHandDist = null;
  let prevTwoHandCenter = null;
  let lastHandPose = null;   // { detected, confidence, x, y, handScale, tsMs }

  // Backend de inferencia (Worker o Hilo principal)
  let worker = null;
  let mainLandmarker = null;
  let mainFileset = null;
  let executionMode = "idle"; // "worker" | "main-thread" | "idle"
  let activeDelegate = config.delegate;
  let initPromise = null;
  let lastMainVideoTs = -1;

  // Planificador ligero desacoplado (cero cola acumulada)
  let loopTimer = 0;
  let inFlight = false;
  let msgSeq = 0;
  const pendingCalls = new Map();

  // Telemetría de rendimiento real
  let inferMsEma = 0;
  let lastInferMs = 0;
  let droppedFrames = 0;
  let inferCountWindow = 0;
  let inferWindowStart = performance.now();
  let effectiveInferHz = 0;
  let lastInitMs = 0;
  let lastErrorText = "";

  // Offscreen canvas de captura compacta (320x240 -> 2.25x más rápido en inferencia MediaPipe)
  const captureCanvas = document.createElement("canvas");
  captureCanvas.width = 320;
  captureCanvas.height = 240;
  const captureCtx = captureCanvas.getContext("2d", { willReadFrequently: false });

  function applySmoothingToFilters() {
    // smoothing 0.1 (muy responsivo) -> minCutoff 3.5; smoothing 1.0 (muy suave) -> minCutoff 0.45
    const s = clamp(Number(config.smoothing) || 0.55, 0.1, 1.0);
    const minCutoff = 3.8 - s * 3.35;
    const beta = 0.14 - s * 0.10;
    filterX.setParams({ minCutoff, beta });
    filterY.setParams({ minCutoff, beta });
    filterRoll.setParams({ minCutoff: Math.max(0.4, minCutoff * 0.85), beta });
    // La pinza ya cuenta con histéresis (0.36 / 0.48): usar corte ágil evita retardo al agarrar o soltar
    filterPinch.setParams({ minCutoff: 9.0, beta: 0.6 });
  }
  applySmoothingToFilters();

  function getMemoryMB() {
    const m = performance?.memory;
    if (!m || !Number.isFinite(m.usedJSHeapSize)) return null;
    return Number((m.usedJSHeapSize / (1024 * 1024)).toFixed(1));
  }

  function computeAvailableGestures() {
    if (!config.enabled) {
      return {
        availableGestures: [],
        availableGestureLabel: "Gestos inactivos",
      };
    }
    const camActive = Boolean(cameraControl?.isActive?.());
    if (!camActive && detectedHandsCount === 0) {
      return {
        availableGestures: [],
        availableGestureLabel: "Cámara apagada · 1 mano: rotar 360° · 2 manos: zoom/paneo",
      };
    }
    if (!config.manipulationEnabled) {
      return {
        availableGestures: [],
        availableGestureLabel: detectedHandsCount > 0
          ? `${detectedHandsCount} mano(s) · Vista sin manipulación 3D`
          : "Seguimiento pasivo (sin visor 3D activo)",
      };
    }
    if (detectedHandsCount >= 2) {
      return {
        availableGestures: ["zoom", "pan", "rotate_360"],
        availableGestureLabel: wasTwoHandActive
          ? "2 manos · Activo: Zoom y Paneo (dos pinzas)"
          : "2 manos · Disponible: Zoom y Paneo (dos pinzas)",
      };
    }
    if (detectedHandsCount === 1) {
      return {
        availableGestures: ["rotate_360"],
        availableGestureLabel: fsmState === GESTURE_FSM.ROTATING
          ? "1 mano · Activo: Rotación 360°"
          : "1 mano · Disponible: Rotación 360° (pinza)",
      };
    }
    return {
      availableGestures: [],
      availableGestureLabel: "0 manos · Muestra 1 mano (rotar) o 2 manos (zoom/paneo)",
    };
  }

  function snapshotState() {
    const avail = computeAvailableGestures();
    return {
      enabled: config.enabled,
      fsmState,
      uiStatus,
      detectedHandsCount,
      twoHandActive: wasTwoHandActive,
      availableGestures: avail.availableGestures,
      availableGestureLabel: avail.availableGestureLabel,
      pinchRatio: Number(lastPinchRatio.toFixed(3)),
      handedness: lastHandedness,
      cameraActive: Boolean(cameraControl?.isActive?.()),
      executionMode,
      delegate: activeDelegate,
      targetHz: config.targetHz,
      effectiveHz: Number(effectiveInferHz.toFixed(1)),
      inferMs: Number(inferMsEma.toFixed(1)),
      lastInferMs: Number(lastInferMs.toFixed(1)),
      initMs: lastInitMs,
      droppedFrames,
      memoryMB: getMemoryMB(),
      lastTimestampMs: lastProcessedTsMs,
      error: lastErrorText,
    };
  }

  function emitState(force = false) {
    const snap = snapshotState();
    try { onStateChange?.(snap); } catch {}
    if (force) {
      try { onTelemetry?.(snap); } catch {}
    }
  }

  function emitTelemetry() {
    try { onTelemetry?.(snapshotState()); } catch {}
  }

  function resetManipulationState({ resetFilters = true } = {}) {
    grabAnchor = null;
    prevFiltered = null;
    prevTwoHandDist = null;
    prevTwoHandCenter = null;
    wasTwoHandActive = false;
    if (resetFilters) {
      filterX.reset();
      filterY.reset();
      filterRoll.reset();
      filterPinch.reset();
      prevRawRoll = null;
      unwrappedRoll = 0;
    }
  }

  /**
   * Publica únicamente la pose filtrada de la mano para seguimiento visual.
   * Una mano abierta o levantada jamás dispara interrupciones, cambios de volumen ni High Five.
   */
  function emitTrackedHandPose(landmarks, handScale, nowMs, confidence = 0.92) {
    const cx = (landmarks[0].x + landmarks[5].x + landmarks[9].x + landmarks[17].x) * 0.25;
    const cy = (landmarks[0].y + landmarks[5].y + landmarks[9].y + landmarks[17].y) * 0.25;
    const rawConf = Number.isFinite(Number(confidence)) ? Number(confidence) : 0.85;
    const handConfidence = Number(clamp(rawConf, 0, 1).toFixed(3));
    const verifiedHandPresent = handConfidence >= config.minHandConfidence && handScale >= 0.045 && consecutiveDetected >= 2;
    const poseObj = {
      detected: verifiedHandPresent,
      confidence: handConfidence,
      x: Number(cx.toFixed(4)),
      y: Number(cy.toFixed(4)),
      handScale: Number(handScale.toFixed(4)),
      tsMs: nowMs,
    };
    lastHandPose = poseObj;
    try { onHandPose?.(poseObj); } catch {}
    return poseObj;
  }

  function setFsm(nextFsm, nextUi) {
    const changed = nextFsm !== fsmState || nextUi !== uiStatus;
    fsmState = nextFsm;
    uiStatus = nextUi;
    if (changed) emitState();
  }

  function handleCameraLost() {
    resetManipulationState({ resetFilters: true });
    lastLandmarks = null;
    lastAllLandmarks = [];
    detectedHandsCount = 0;
    lastHandPose = null;
    hadHandRecently = false;
    consecutiveDetected = 0;
    try { onHandPose?.({ detected: false, tsMs: performance.now() }); } catch {}
    if (!config.enabled) {
      setFsm(GESTURE_FSM.DISABLED, GESTURE_UI_STATUS.CAMERA_OFF);
    } else {
      setFsm(GESTURE_FSM.TRACKING, GESTURE_UI_STATUS.CAMERA_OFF);
    }
    try { onLandmarks?.(null, snapshotState()); } catch {}
  }

  // Suscribirse a cambios de la cámara compartida sin abrir jamás otro flujo
  const unsubCamera = cameraControl?.onStateChange?.((camState) => {
    if (!camState.active) {
      handleCameraLost();
    } else if (config.enabled && uiStatus === GESTURE_UI_STATUS.CAMERA_OFF) {
      setFsm(GESTURE_FSM.TRACKING, GESTURE_UI_STATUS.SEARCHING);
    } else {
      emitState();
    }
  });

  function terminateWorker() {
    if (worker) {
      try { worker.terminate(); } catch {}
      worker = null;
    }
    for (const [, pending] of pendingCalls.entries()) {
      try { pending.reject(new Error("Worker reiniciado")); } catch {}
    }
    pendingCalls.clear();
  }

  function closeMainLandmarker() {
    if (mainLandmarker) {
      try { mainLandmarker.close(); } catch {}
      mainLandmarker = null;
    }
    lastMainVideoTs = -1;
  }

  function callWorker(payload, transfer = []) {
    return new Promise((resolve, reject) => {
      if (!worker) {
        reject(new Error("Worker no inicializado"));
        return;
      }
      const id = ++msgSeq;
      pendingCalls.set(id, { resolve, reject });
      try {
        worker.postMessage({ ...payload, id }, transfer);
      } catch (err) {
        pendingCalls.delete(id);
        reject(err);
      }
    });
  }

  async function initWorker(delegate) {
    if (typeof Worker === "undefined" || typeof createImageBitmap === "undefined") {
      throw new Error("Web Worker o ImageBitmap no soportados en este navegador");
    }
    if (!worker) {
      worker = new Worker("/static/gesture_worker.js", { type: "module" });
      worker.onmessage = (ev) => {
        const data = ev.data || {};
        const p = pendingCalls.get(data.id);
        if (!p) return;
        pendingCalls.delete(data.id);
        if (data.type === "error") {
          p.reject(new Error(data.message || "Error en MediaPipe Worker"));
        } else {
          p.resolve(data);
        }
      };
      worker.onerror = (err) => {
        const msg = err?.message || "Fallo fatal en Web Worker gestual";
        for (const [, p] of pendingCalls.entries()) p.reject(new Error(msg));
        pendingCalls.clear();
      };
    }
    const res = await callWorker({ type: "init", delegate });
    executionMode = "worker";
    activeDelegate = res.delegate || delegate;
    if (Number.isFinite(res.initMs)) lastInitMs = res.initMs;
    return res;
  }

  async function initMainThread(delegate) {
    const normalized = delegate === "GPU" ? "GPU" : "CPU";
    const t0 = performance.now();
    const mp = await import("./vendor/mediapipe/vision_bundle.mjs");
    if (!mainFileset) {
      mainFileset = await mp.FilesetResolver.forVisionTasks("/static/vendor/mediapipe/wasm", false);
    }
    closeMainLandmarker();
    mainLandmarker = await mp.HandLandmarker.createFromOptions(mainFileset, {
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
    executionMode = "main-thread";
    activeDelegate = normalized;
    lastInitMs = Number((performance.now() - t0).toFixed(2));
    return { delegate: activeDelegate, initMs: lastInitMs, executionMode };
  }

  async function ensureBackendReady(forceReinit = false) {
    if (!forceReinit && (executionMode === "worker" && worker || executionMode === "main-thread" && mainLandmarker)) {
      if (activeDelegate === config.delegate) return true;
    }
    if (initPromise && !forceReinit) return initPromise;

    initPromise = (async () => {
      lastErrorText = "";
      const wantDelegate = config.delegate === "GPU" ? "GPU" : "CPU";
      if (config.preferWorker) {
        try {
          closeMainLandmarker();
          await initWorker(wantDelegate);
          emitState(true);
          return true;
        } catch (workerErr) {
          terminateWorker();
          // Si GPU falla en Worker (p.ej. sin WebGL2 OffscreenCanvas), intentamos en hilo principal
          try {
            await initMainThread(wantDelegate);
            emitState(true);
            return true;
          } catch (mainErr) {
            // Último respaldo: CPU en Worker o hilo principal
            if (wantDelegate === "GPU") {
              try {
                config.delegate = "CPU";
                await initWorker("CPU");
                lastErrorText = `GPU no disponible (${workerErr.message}); usando CPU.`;
                emitState(true);
                return true;
              } catch {
                try {
                  await initMainThread("CPU");
                  lastErrorText = `GPU no disponible; usando CPU en hilo principal.`;
                  emitState(true);
                  return true;
                } catch (cpuMainErr) {
                  lastErrorText = cpuMainErr?.message || mainErr?.message || workerErr?.message || "No se pudo iniciar Hand Landmarker";
                  try { onError?.(lastErrorText); } catch {}
                  emitState(true);
                  return false;
                }
              }
            }
            lastErrorText = mainErr?.message || workerErr?.message || "No se pudo iniciar Hand Landmarker";
            try { onError?.(lastErrorText); } catch {}
            emitState(true);
            return false;
          }
        }
      } else {
        terminateWorker();
        try {
          await initMainThread(wantDelegate);
          emitState(true);
          return true;
        } catch (err) {
          if (wantDelegate === "GPU") {
            try {
              config.delegate = "CPU";
              await initMainThread("CPU");
              lastErrorText = `GPU no disponible (${err.message}); usando CPU.`;
              emitState(true);
              return true;
            } catch (cpuErr) {
              lastErrorText = cpuErr?.message || err?.message || "No se pudo iniciar Hand Landmarker";
              try { onError?.(lastErrorText); } catch {}
              emitState(true);
              return false;
            }
          }
          lastErrorText = err?.message || "No se pudo iniciar Hand Landmarker";
          try { onError?.(lastErrorText); } catch {}
          emitState(true);
          return false;
        }
      }
    })();

    try {
      return await initPromise;
    } finally {
      initPromise = null;
    }
  }

  /**
   * Núcleo determinista de la FSM gestual.
   * Puede recibir landmarks reales de MediaPipe o landmarks sintéticos en pruebas automatizadas.
   * Retorna el paso procesado `{ fsmState, uiStatus, dYaw, dPitch, pinchRatio, hadJumpGuard }`.
   */
  function processLandmarks(landmarks, timestampMs = performance.now(), handedness = null, confidence = 0.92, allHands = null) {
    if (!config.enabled) {
      return { fsmState: GESTURE_FSM.DISABLED, uiStatus, dYaw: 0, dPitch: 0, dRoll: 0, dZoom: 0, panDx: 0, panDy: 0, pinchRatio: 1, hadJumpGuard: false };
    }

    const nowMs = Number.isFinite(timestampMs) ? timestampMs : performance.now();
    lastProcessedTsMs = nowMs;
    const tsSec = nowMs / 1000.0;
    lastHandedness = handedness || lastHandedness;

    // 1. PÉRDIDA DE SEGUIMIENTO O AUSENCIA DE MANO (recuperación limpia sin saltos)
    const validHands = Array.isArray(allHands)
      ? allHands.filter((h) => Array.isArray(h) && h.length >= 21)
      : (Array.isArray(landmarks) && landmarks.length >= 21 ? [landmarks] : []);
    const prevHandsCount = detectedHandsCount;
    detectedHandsCount = validHands.length;
    lastAllLandmarks = validHands;
    const primaryHand = (Array.isArray(landmarks) && landmarks.length >= 21) ? landmarks : (validHands[0] || null);

    if (!primaryHand) {
      lastLandmarks = null;
      prevTwoHandDist = null;
      prevTwoHandCenter = null;
      const wasManipulating = fsmState === GESTURE_FSM.GRABBING || fsmState === GESTURE_FSM.ROTATING || wasTwoHandActive;
      wasTwoHandActive = false;
      if (!lostTimestamp && (hadHandRecently || wasManipulating)) {
        lostTimestamp = nowMs;
      }
      consecutiveDetected = 0;
      if (wasManipulating || hadHandRecently) {
        resetManipulationState({ resetFilters: true });
        const elapsedLost = nowMs - (lostTimestamp || nowMs);
        if (elapsedLost < 2400) {
          setFsm(GESTURE_FSM.TRACKING, GESTURE_UI_STATUS.LOST);
        } else {
          hadHandRecently = false;
          lostTimestamp = 0;
          setFsm(GESTURE_FSM.TRACKING, GESTURE_UI_STATUS.SEARCHING);
        }
      } else {
        resetManipulationState({ resetFilters: true });
        setFsm(GESTURE_FSM.TRACKING, GESTURE_UI_STATUS.SEARCHING);
      }
      if (prevHandsCount !== 0) emitState();
      lastHandPose = { detected: false, confidence: 0, x: 0.5, y: 0.5, handScale: 0, tsMs: nowMs };
      try { onHandPose?.(lastHandPose); } catch {}
      try { onLandmarks?.(null, snapshotState()); } catch {}
      return { fsmState, uiStatus, detectedHandsCount: 0, dYaw: 0, dPitch: 0, dRoll: 0, dZoom: 0, panDx: 0, panDy: 0, pinchRatio: 1, hadJumpGuard: wasManipulating };
    }

    // 2. MANO(S) DETECTADA(S) — Normalización por tamaño aparente (muñeca[0] -> MCP medio[9])
    landmarks = primaryHand;
    lastLandmarks = landmarks;
    hadHandRecently = true;
    consecutiveDetected++;
    lostTimestamp = 0;

    // 2.1 Control bimanual 3D: zoom (separación entre pinzas) y paneo (traslación coordinada)
    let dZoom = 0;
    let panDx = 0;
    let panDy = 0;
    let twoHandActive = false;
    let twoHandJumpGuard = false;
    if (config.manipulationEnabled && validHands.length >= 2) {
      const h0 = validHands[0];
      const h1 = validHands[1];
      const c0x = (h0[4].x + h0[8].x) * 0.5;
      const c0y = (h0[4].y + h0[8].y) * 0.5;
      const c1x = (h1[4].x + h1[8].x) * 0.5;
      const c1y = (h1[4].y + h1[8].y) * 0.5;
      const s0 = Math.max(0.04, Math.hypot(h0[0].x - h0[9].x, h0[0].y - h0[9].y));
      const s1 = Math.max(0.04, Math.hypot(h1[0].x - h1[9].x, h1[0].y - h1[9].y));
      const p0 = Math.hypot(h0[4].x - h0[8].x, h0[4].y - h0[8].y) / s0;
      const p1 = Math.hypot(h1[4].x - h1[8].x, h1[4].y - h1[8].y) / s1;
      if (p0 < 0.55 && p1 < 0.55) {
        twoHandActive = true;
        const dist = Math.hypot(c1x - c0x, c1y - c0y);
        const midX = (c0x + c1x) * 0.5;
        const midY = (c0y + c1y) * 0.5;
        const sens = clamp(config.sensitivity, 0.3, 2.5);
        if (prevTwoHandDist === null || prevTwoHandCenter === null) {
          // Primer frame bimanual: fijar ancla sin emitir salto alguno
          twoHandJumpGuard = true;
        } else {
          const dDist = dist - prevTwoHandDist;
          if (Math.abs(dDist) >= 0.008) {
            dZoom = clamp(dDist * 2.8 * sens, -0.25, 0.25);
            if (Math.abs(dZoom) > 1e-4) {
              try { onTwoHandZoom?.({ dZoom, span: Number(dist.toFixed(4)), tsMs: nowMs }); } catch {}
            }
          }
          const rawDx = (midX - prevTwoHandCenter.x) * (config.mirrorX ? -1 : 1);
          const rawDy = (midY - prevTwoHandCenter.y);
          if (Math.hypot(rawDx, rawDy) >= 0.006) {
            panDx = clamp(rawDx * 2.2 * sens, -0.35, 0.35);
            panDy = clamp(rawDy * 2.2 * sens, -0.35, 0.35);
            if (Math.abs(panDx) > 1e-4 || Math.abs(panDy) > 1e-4) {
              try { onTwoHandPan?.({ dx: panDx, dy: panDy, midX, midY, tsMs: nowMs }); } catch {}
            }
          }
        }
        prevTwoHandDist = dist;
        prevTwoHandCenter = { x: midX, y: midY };
      } else {
        prevTwoHandDist = null;
        prevTwoHandCenter = null;
      }
    } else {
      prevTwoHandDist = null;
      prevTwoHandCenter = null;
    }

    // Guardia de pérdida/transición 2→1 manos: re-anclar filtros y FSM de 1 mano con CERO salto
    const exitedTwoHand = wasTwoHandActive && !twoHandActive;
    wasTwoHandActive = twoHandActive;
    if (exitedTwoHand) {
      resetManipulationState({ resetFilters: true });
      setFsm(GESTURE_FSM.TRACKING, GESTURE_UI_STATUS.DETECTED);
      emitState();
      try { onLandmarks?.(landmarks, snapshotState()); } catch {}
      return { fsmState, uiStatus, detectedHandsCount, dYaw: 0, dPitch: 0, dRoll: 0, dZoom: 0, panDx: 0, panDy: 0, pinchRatio: lastPinchRatio, hadJumpGuard: true };
    }
    if (prevHandsCount !== detectedHandsCount) {
      emitState();
    }

    const wrist = landmarks[0];
    const thumbTip = landmarks[4];
    const indexTip = landmarks[8];
    const middleMcp = landmarks[9];

    const handScale = Math.max(
      0.04,
      Math.hypot(wrist.x - middleMcp.x, wrist.y - middleMcp.y)
    );
    const pinchDist = Math.hypot(thumbTip.x - indexTip.x, thumbTip.y - indexTip.y);
    const rawPinchRatio = pinchDist / handScale;
    const pinchRatio = filterPinch.filter(rawPinchRatio, tsSec);
    lastPinchRatio = pinchRatio;

    // Punto de control estable: punto medio entre pulgar e índice + ángulo axial continuo (sin corte de 180°)
    const rawX = (thumbTip.x + indexTip.x) * 0.5;
    const rawY = (thumbTip.y + indexTip.y) * 0.5;
    const fx = filterX.filter(rawX, tsSec);
    const fy = filterY.filter(rawY, tsSec);
    const rawRoll = Math.atan2(middleMcp.y - wrist.y, middleMcp.x - wrist.x);
    if (prevRawRoll === null) {
      unwrappedRoll = rawRoll;
    } else {
      let deltaA = rawRoll - prevRawRoll;
      while (deltaA > Math.PI) deltaA -= 2 * Math.PI;
      while (deltaA < -Math.PI) deltaA += 2 * Math.PI;
      unwrappedRoll += deltaA;
    }
    prevRawRoll = rawRoll;
    const fRoll = filterRoll.filter(unwrappedRoll, tsSec);

    let dYaw = 0;
    let dPitch = 0;
    let dRoll = 0;
    let hadJumpGuard = false;

    // 2.5 Seguimiento pasivo de pose (CERO interrupciones ni High Five por palma abierta)
    emitTrackedHandPose(landmarks, handScale, nowMs, confidence);

    // Si estamos en modo bimanual (zoom / paneo), congelar rotación de 1 mano sin saltos al volver
    if (twoHandActive) {
      grabAnchor = null;
      prevFiltered = null;
      setFsm(GESTURE_FSM.ROTATING, GESTURE_UI_STATUS.MANIPULATING);
      try { onLandmarks?.(landmarks, snapshotState()); } catch {}
      return { fsmState, uiStatus, detectedHandsCount, dYaw: 0, dPitch: 0, dRoll: 0, dZoom, panDx, panDy, pinchRatio, hadJumpGuard: twoHandJumpGuard || true };
    }

    // 3. MÁQUINA DE ESTADOS EXPLÍCITA CON HISTÉRESIS DE PINZA (manipulación 3D)
    if (!config.manipulationEnabled) {
      setFsm(GESTURE_FSM.TRACKING, GESTURE_UI_STATUS.DETECTED);
      try { onLandmarks?.(landmarks, snapshotState()); } catch {}
      return { fsmState, uiStatus, dYaw: 0, dPitch: 0, dRoll: 0, dZoom: 0, panDx: 0, panDy: 0, pinchRatio, hadJumpGuard: false };
    }
    if (fsmState === GESTURE_FSM.DISABLED || fsmState === GESTURE_FSM.TRACKING) {
      if (pinchRatio < config.pinchEnterRatio) {
        // Inicio limpio de agarre: registrar punto de referencia SIN emitir rotación (cero saltos)
        grabAnchor = { x: fx, y: fy, roll: fRoll };
        prevFiltered = { x: fx, y: fy, roll: fRoll, tsSec };
        hadJumpGuard = true;
        setFsm(GESTURE_FSM.GRABBING, GESTURE_UI_STATUS.DETECTED);
      } else {
        grabAnchor = null;
        prevFiltered = null;
        setFsm(GESTURE_FSM.TRACKING, GESTURE_UI_STATUS.DETECTED);
      }
    } else if (fsmState === GESTURE_FSM.GRABBING) {
      if (pinchRatio > config.pinchExitRatio) {
        // Suelta de pinza antes de mover
        resetManipulationState({ resetFilters: false });
        setFsm(GESTURE_FSM.TRACKING, GESTURE_UI_STATUS.DETECTED);
      } else if (grabAnchor) {
        const distFromAnchor = Math.hypot(fx - grabAnchor.x, fy - grabAnchor.y);
        const rollFromAnchor = Math.abs(fRoll - (grabAnchor.roll ?? fRoll));
        if (distFromAnchor > config.deadzone || rollFromAnchor > config.rollDeadzoneRad * 2.2) {
          // Cruce limpio de zona muerta: iniciar ROTATING desde posición actual sin salto brusco
          prevFiltered = { x: fx, y: fy, roll: fRoll, tsSec };
          setFsm(GESTURE_FSM.ROTATING, GESTURE_UI_STATUS.MANIPULATING);
        } else {
          setFsm(GESTURE_FSM.GRABBING, GESTURE_UI_STATUS.DETECTED);
        }
      }
    } else if (fsmState === GESTURE_FSM.ROTATING) {
      if (pinchRatio > config.pinchExitRatio) {
        // Suelta de pinza: detener inmediatamente la rotación
        resetManipulationState({ resetFilters: false });
        setFsm(GESTURE_FSM.TRACKING, GESTURE_UI_STATUS.DETECTED);
      } else if (prevFiltered) {
        const dt = Math.max(0.008, Math.min(0.2, tsSec - prevFiltered.tsSec));
        const dxNorm = (fx - prevFiltered.x) * (config.mirrorX ? -1 : 1);
        const dyNorm = (fy - prevFiltered.y);
        const dRollRaw = (fRoll - (prevFiltered.roll ?? fRoll)) * (config.mirrorX ? 1 : -1);
        prevFiltered = { x: fx, y: fy, roll: fRoll, tsSec };

        const stepMag = Math.hypot(dxNorm, dyNorm);
        const sens = clamp(config.sensitivity, 0.2, 3.0);
        const gain = config.baseGainRad * sens;
        const maxVelStep = config.maxAngularVel * dt;
        const cap = Math.min(config.maxStepRad, maxVelStep);
        // Micro zona muerta para eliminar temblor fino
        if (stepMag >= config.deadzone * 0.12) {
          dYaw = clamp(dxNorm * gain, -cap, cap);
          dPitch = clamp(dyNorm * gain, -cap, cap);
        }
        if (Math.abs(dRollRaw) >= config.rollDeadzoneRad) {
          const sign = dRollRaw >= 0 ? 1 : -1;
          dRoll = clamp(sign * (Math.abs(dRollRaw) - config.rollDeadzoneRad) * 1.35 * sens, -cap, cap);
        }
        if (Math.abs(dYaw) > 1e-5 || Math.abs(dPitch) > 1e-5 || Math.abs(dRoll) > 1e-5) {
          try { onRotate?.({ dYaw, dPitch, dRoll, pinchRatio, fx, fy, dt }); } catch {}
        }
        setFsm(GESTURE_FSM.ROTATING, GESTURE_UI_STATUS.MANIPULATING);
      }
    }

    try { onLandmarks?.(landmarks, snapshotState()); } catch {}
    return { fsmState, uiStatus, detectedHandsCount, dYaw, dPitch, dRoll, dZoom, panDx, panDy, pinchRatio, hadJumpGuard };
  }

  function recordInferTelemetry(inferMs) {
    lastInferMs = inferMs;
    inferMsEma = inferMsEma ? (inferMsEma * 0.8 + inferMs * 0.2) : inferMs;
    inferCountWindow++;
    const now = performance.now();
    const elapsed = now - inferWindowStart;
    if (elapsed >= 1000) {
      effectiveInferHz = (inferCountWindow * 1000) / elapsed;
      inferCountWindow = 0;
      inferWindowStart = now;
      emitTelemetry();
    }
  }

  async function runSingleInferenceTick() {
    if (!config.enabled || !config.visible || document.hidden) return;
    if (inFlight) {
      droppedFrames++;
      return;
    }

    const video = cameraControl?.getVideoElement?.();
    const camOk = Boolean(cameraControl?.isActive?.() && video && video.readyState >= 2 && video.videoWidth > 0);
    if (!camOk) {
      handleCameraLost();
      return;
    }

    inFlight = true;
    try {
      const ok = await ensureBackendReady(false);
      if (!ok || !config.enabled) return;

      const tsMs = performance.now();

      if (executionMode === "worker" && worker) {
        // Muestreo ligero de iluminación cada ~1.2 s (cero sobrecarga por frame)
        if ((tsMs - lastLightingSampleMs) >= 1200 && cameraControl?.sampleLighting) {
          lastLightingSampleMs = tsMs;
          activeLightingInfo = cameraControl.sampleLighting();
        }
        // Escalar a máximo 320x240 (MediaPipe usa 192x192 internamente): 2.25x menos carga en hilo principal
        const vw = video.videoWidth;
        const vh = video.videoHeight;
        const targetW = Math.min(vw, 320);
        const targetH = Math.max(1, Math.round((vh / vw) * targetW));
        if (captureCanvas.width !== targetW || captureCanvas.height !== targetH) {
          captureCanvas.width = targetW;
          captureCanvas.height = targetH;
        }
        captureCtx.filter = config.autoContrast ? (activeLightingInfo.softwareFilter || "none") : "none";
        captureCtx.drawImage(video, 0, 0, targetW, targetH);
        captureCtx.filter = "none";
        const bitmap = await createImageBitmap(captureCanvas);
        const res = await callWorker(
          { type: "detect", bitmap, timestampMs: tsMs, delegate: activeDelegate },
          [bitmap]
        );
        if (!config.enabled) return;
        recordInferTelemetry(Number(res.inferMs) || 0);
        processLandmarks(res.landmarks, tsMs, res.handedness, Number(res.score) || 0.85, res.allLandmarks || null);
      } else if (executionMode === "main-thread" && mainLandmarker) {
        let mTs = Math.round(tsMs);
        if (mTs <= lastMainVideoTs) mTs = lastMainVideoTs + 1;
        lastMainVideoTs = mTs;
        const t0 = performance.now();
        const res = mainLandmarker.detectForVideo(video, mTs);
        const inferMs = performance.now() - t0;
        recordInferTelemetry(inferMs);
        const allLm = Array.isArray(res?.landmarks) ? res.landmarks : [];
        const hand = allLm[0] || null;
        const handed = res?.handedness?.[0]?.[0]?.categoryName || null;
        const score = Number(res?.handedness?.[0]?.[0]?.score) || 0.85;
        processLandmarks(hand, tsMs, handed, score, allLm);
      }
    } catch (err) {
      lastErrorText = err?.message || String(err);
      // Si el Worker falla en runtime (p.ej. pérdida de contexto), degradar limpio al hilo principal CPU
      if (executionMode === "worker") {
        terminateWorker();
        config.preferWorker = false;
        config.delegate = "CPU";
        executionMode = "idle";
      }
      try { onError?.(lastErrorText); } catch {}
      emitTelemetry();
    } finally {
      inFlight = false;
    }
  }

  function getAdaptiveIntervalMs() {
    const voiceNow = typeof isVoiceActive === "function" ? Boolean(isVoiceActive()) : false;
    const baseMs = Math.max(45, Math.round(1000 / clamp(config.targetHz, 10, 20)));
    if (hadHandRecently) {
      return voiceNow ? Math.max(80, baseMs) : Math.max(55, baseMs);
    }
    return voiceNow ? 165 : 120;
  }

  function scheduleNextTick() {
    if (!config.enabled || !config.visible) return;
    loopTimer = setTimeout(async () => {
      loopTimer = 0;
      await runSingleInferenceTick();
      if (config.enabled && config.visible) {
        scheduleNextTick();
      }
    }, getAdaptiveIntervalMs());
  }

  function startLoop() {
    stopLoop();
    scheduleNextTick();
  }

  function stopLoop() {
    if (loopTimer) {
      clearTimeout(loopTimer);
      loopTimer = 0;
    }
  }

  async function setEnabled(nextEnabled, { openCameraIfNeeded = true } = {}) {
    const want = Boolean(nextEnabled);
    if (want === config.enabled) {
      emitState(true);
      return config.enabled;
    }
    config.enabled = want;
    resetManipulationState({ resetFilters: true });
    lastLandmarks = null;
    hadHandRecently = false;
    lostTimestamp = 0;

    if (!want) {
      stopLoop();
      effectiveInferHz = 0;
      inferCountWindow = 0;
      try { await cameraControl?.setGestureProfile?.(false); } catch {}
      const camActive = Boolean(cameraControl?.isActive?.());
      setFsm(GESTURE_FSM.DISABLED, camActive ? GESTURE_UI_STATUS.SEARCHING : GESTURE_UI_STATUS.CAMERA_OFF);
      try { onLandmarks?.(null, snapshotState()); } catch {}
      emitState(true);
      return false;
    }

    // Activar perfil liviano 640x480 sobre el único flujo de cámara compartido
    try { await cameraControl?.setGestureProfile?.(true); } catch {}
    if (openCameraIfNeeded && cameraControl && !cameraControl.isActive()) {
      await cameraControl.open();
    }

    const camActive = Boolean(cameraControl?.isActive?.());
    setFsm(GESTURE_FSM.TRACKING, camActive ? GESTURE_UI_STATUS.SEARCHING : GESTURE_UI_STATUS.CAMERA_OFF);
    emitState(true);

    // Pre-cargar Hand Landmarker sin bloquear la UI
    void ensureBackendReady(false).then((ok) => {
      if (ok && config.enabled && config.visible) {
        startLoop();
      }
    });
    if (config.visible) startLoop();
    return true;
  }

  function setVisible(isVisible) {
    config.visible = Boolean(isVisible);
    if (!config.visible) {
      stopLoop();
      resetManipulationState({ resetFilters: true });
      if (config.enabled) {
        setFsm(GESTURE_FSM.TRACKING, GESTURE_UI_STATUS.SEARCHING);
      }
    } else if (config.enabled) {
      startLoop();
    }
  }

  function configure(partial = {}) {
    if (partial.sensitivity !== undefined) config.sensitivity = clamp(Number(partial.sensitivity) || 1.0, 0.2, 3.0);
    if (partial.smoothing !== undefined) {
      config.smoothing = clamp(Number(partial.smoothing) || 0.55, 0.1, 1.0);
      applySmoothingToFilters();
    }
    if (partial.deadzone !== undefined) config.deadzone = clamp(Number(partial.deadzone) || 0.012, 0.003, 0.06);
    if (partial.mirrorX !== undefined) config.mirrorX = Boolean(partial.mirrorX);
    if (partial.manipulationEnabled !== undefined) config.manipulationEnabled = Boolean(partial.manipulationEnabled);
    if (partial.autoContrast !== undefined) {
      config.autoContrast = Boolean(partial.autoContrast);
      void cameraControl?.applyLightingAssist?.(config.autoContrast);
    }
    if (partial.targetHz !== undefined) {
      config.targetHz = clamp(Math.round(Number(partial.targetHz) || 24), 10, 30);
      if (config.enabled && config.visible) startLoop();
    }
    if (partial.delegate !== undefined) {
      const nextDel = partial.delegate === "GPU" ? "GPU" : "CPU";
      if (nextDel !== config.delegate) {
        config.delegate = nextDel;
        if (config.enabled) {
          void ensureBackendReady(true);
        }
      }
    }
    if (partial.preferWorker !== undefined) {
      const nextW = Boolean(partial.preferWorker);
      if (nextW !== config.preferWorker) {
        config.preferWorker = nextW;
        if (config.enabled) {
          void ensureBackendReady(true);
        }
      }
    }
    emitState(true);
  }

  /**
   * Benchmark empírico real (FASE 5): compara inferencia de MediaPipe Hand Landmarker
   * en CPU vs GPU (y Worker vs Main-Thread) sobre un lienzo 640x480 en el hardware actual.
   */
  async function benchmarkDelegates({ frames = 12, width = 640, height = 480 } = {}) {
    const sample = document.createElement("canvas");
    sample.width = width;
    sample.height = height;
    const ctx = sample.getContext("2d");
    // Dibujar silueta estilizada con contraste suficiente para ejercitar el pipeline de detección completo
    ctx.fillStyle = "#16202a";
    ctx.fillRect(0, 0, width, height);
    ctx.fillStyle = "#d9a982";
    ctx.beginPath();
    ctx.ellipse(width * 0.5, height * 0.58, 52, 66, 0, 0, Math.PI * 2);
    ctx.fill();
    for (let i = -2; i <= 2; i++) {
      ctx.fillRect(width * 0.5 + i * 20 - 6, height * 0.28, 12, 70);
    }

    const results = {};
    const prevWorker = config.preferWorker;
    const prevDelegate = config.delegate;
    const wasRunning = Boolean(loopTimer);
    stopLoop();

    for (const mode of [
      { key: "worker_CPU", worker: true, delegate: "CPU" },
      { key: "worker_GPU", worker: true, delegate: "GPU" },
      { key: "main_CPU", worker: false, delegate: "CPU" },
      { key: "main_GPU", worker: false, delegate: "GPU" },
    ]) {
      try {
        config.preferWorker = mode.worker;
        config.delegate = mode.delegate;
        terminateWorker();
        closeMainLandmarker();
        executionMode = "idle";
        const tInit0 = performance.now();
        if (mode.worker) {
          await initWorker(mode.delegate);
        } else {
          await initMainThread(mode.delegate);
        }
        const initMs = Number((performance.now() - tInit0).toFixed(1));
        const times = [];
        let ts = Math.round(performance.now()) + 1000;
        for (let i = 0; i < frames; i++) {
          ts += 66;
          if (mode.worker) {
            const bm = await createImageBitmap(sample);
            const t0 = performance.now();
            const r = await callWorker({ type: "detect", bitmap: bm, timestampMs: ts, delegate: mode.delegate }, [bm]);
            times.push(Number(r.inferMs) || (performance.now() - t0));
          } else {
            const t0 = performance.now();
            mainLandmarker.detectForVideo(sample, ts);
            times.push(performance.now() - t0);
          }
        }
        // Descartar primer frame de warm-up al calcular media estable
        const steady = times.length > 2 ? times.slice(2) : times;
        const avgMs = steady.reduce((a, b) => a + b, 0) / Math.max(1, steady.length);
        const p95 = steady.slice().sort((a, b) => a - b)[Math.min(steady.length - 1, Math.floor(steady.length * 0.95))];
        results[mode.key] = {
          ok: true,
          delegate: mode.delegate,
          executionMode: mode.worker ? "worker" : "main-thread",
          initMs,
          firstFrameMs: Number((times[0] || 0).toFixed(1)),
          avgInferMs: Number(avgMs.toFixed(2)),
          p95InferMs: Number((p95 || 0).toFixed(2)),
          maxTheoreticalHz: Number((1000 / Math.max(1, avgMs)).toFixed(1)),
          memoryMB: getMemoryMB(),
        };
      } catch (err) {
        results[mode.key] = {
          ok: false,
          delegate: mode.delegate,
          executionMode: mode.worker ? "worker" : "main-thread",
          error: err?.message || String(err),
        };
      }
    }

    // Restaurar configuración previa
    terminateWorker();
    closeMainLandmarker();
    executionMode = "idle";
    config.preferWorker = prevWorker;
    config.delegate = prevDelegate;
    if (config.enabled) {
      await ensureBackendReady(true);
      if (wasRunning && config.visible) startLoop();
    }
    return results;
  }

  function onVisibilityChange() {
    if (document.hidden) {
      stopLoop();
      resetManipulationState({ resetFilters: true });
    } else if (config.enabled && config.visible) {
      startLoop();
    }
  }
  document.addEventListener("visibilitychange", onVisibilityChange);

  function destroy() {
    stopLoop();
    document.removeEventListener("visibilitychange", onVisibilityChange);
    try { unsubCamera?.(); } catch {}
    try { cameraControl?.setGestureProfile?.(false); } catch {}
    terminateWorker();
    closeMainLandmarker();
    config.enabled = false;
    fsmState = GESTURE_FSM.DISABLED;
  }

  return {
    setEnabled,
    setVisible,
    configure,
    processLandmarks,
    benchmarkDelegates,
    getConfig: () => ({ ...config }),
    getAdaptiveIntervalMs,
    getState: snapshotState,
    getLastLandmarks: () => lastLandmarks,
    getLastAllLandmarks: () => lastAllLandmarks,
    getLastHandPose: () => lastHandPose,
    destroy,
  };
}
