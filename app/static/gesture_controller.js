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

export const HIGH_FIVE_FSM = Object.freeze({
  IDLE: "IDLE",
  ARMED: "ARMED",
  APPROACHING: "APPROACHING",
  TRIGGERED: "TRIGGERED",
  COOLDOWN: "COOLDOWN",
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
  onReflex,
  onHandPose,
  isBusyForStop,
  isVoiceActive,
  onStateChange,
  onLandmarks,
  onTelemetry,
  onError,
} = {}) {
  const config = {
    enabled: false,
    visible: true,
    manipulationEnabled: true, // Pinza 3D
    reflexEnabled: true,       // SERAPH Reflex: High Five veloz + palma abierta (stop < 500 ms) + bajar mano (volumen)
    targetHz: 24,              // ~24 Hz (~41 ms ciclo) para respuesta orgánica inmediata en High Five
    delegate: "GPU",           // "GPU" (Intel UHD) | "CPU" con respaldo automático
    preferWorker: true,
    mirrorX: true,
    sensitivity: 1.0,          // [0.3, 2.5]
    smoothing: 0.55,           // [0.1, 1.0] -> mapea a minCutoff del One Euro Filter
    deadzone: 0.012,           // radio en coords normalizadas [0.005, 0.04]
    pinchEnterRatio: 0.36,     // umbral entrada pinza normalizada por tamaño de mano
    pinchExitRatio: 0.48,      // histéresis de salida para evitar rebote
    palmHoldMs: 280,           // confirmación temporal de palma abierta estática (< 500 ms)
    palmCooldownMs: 1800,      // enfriamiento anti-doble disparo
    swipeCooldownMs: 1500,     // enfriamiento para gesto descendente de volumen
    // Calibración experimental de High Five dinámico (Sección 5 — cero activación estática)
    hfMinConfidence: 0.80,     // confianza mínima MediaPipe (80%)
    hfWindowMinMs: 220,        // ventana mínima de trayectoria de aproximación
    hfWindowMaxMs: 850,        // historial temporal máximo (300–800 ms)
    hfMinScaleGrowth: 1.42,    // incremento de escala aparente mínimo (+42%, rango 40–60%)
    hfProximityThreshold: 0.155, // umbral de proximidad de palma aparente (~15.5% de altura de cuadro)
    hfMinConfirmFrames: 3,     // confirmación sostenida durante varios fotogramas
    hfCooldownMs: 1500,        // enfriamiento mínimo de 1.5 s
    hfWithdrawRatio: 0.78,     // rearme obligatorio tras retirar la mano (< 78% del pico)
    hfMaxLateralRatio: 0.65,   // rechaza saludo lateral y gesticulación explicativa
    baseGainRad: 4.4,          // rad por unidad normalizada de recorrido
    maxStepRad: 0.16,          // tope angular por paso (protección contra saltos)
    maxAngularVel: 3.0,        // rad/s máximo
  };

  let fsmState = GESTURE_FSM.DISABLED;
  let uiStatus = GESTURE_UI_STATUS.CAMERA_OFF;
  let hadHandRecently = false;
  let lostTimestamp = 0;

  // Filtros One Euro para punto de control (x, y) y razón de pinza
  const filterX = new OneEuroFilter({ minCutoff: 1.5, beta: 0.08 });
  const filterY = new OneEuroFilter({ minCutoff: 1.5, beta: 0.08 });
  const filterPinch = new OneEuroFilter({ minCutoff: 2.2, beta: 0.04 });

  // Estado de manipulación relativa
  let grabAnchor = null;     // { x, y } al iniciar GRABBING
  let prevFiltered = null;   // { x, y, tsSec } paso anterior en ROTATING
  let lastPinchRatio = 1.0;
  let lastLandmarks = null;
  let lastHandedness = null;

  // Estado SERAPH Reflex + FSM explícita High Five (IDLE -> ARMED -> APPROACHING -> TRIGGERED -> COOLDOWN -> IDLE)
  let palmStartMs = 0;
  let lastPalmFiredMs = -1e9;
  let lastSwipeFiredMs = -1e9;
  let lastHighFiveFiredMs = -1e9;
  let highFiveArmedUntilMs = 0;
  let highFiveFsm = HIGH_FIVE_FSM.IDLE;
  let hfBaselineScale = 0;
  let hfBaselineTimeMs = 0;
  let hfBaselineCenter = null;
  let hfPeakScale = 0;
  let hfApproachFrames = 0;
  let hfMustWithdraw = false;
  let hfCooldownUntilMs = 0;
  let lastHandPose = null;   // { detected, isOpenPalm, upright, x, y, handScale, hfState, tsMs }
  const scaleTrail = [];     // historial temporal { scale, x, y, tsMs } para trayectoria 300–800 ms
  let lastCentroid = null;   // { x, y, tsMs }
  const palmTrail = [];      // historial corto { x, y, tsMs } para descenso deliberado
  let lastReflexEvent = null;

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
    // La pinza ya cuenta con histéresis (0.36 / 0.48): usar corte ágil evita retardo al agarrar o soltar
    filterPinch.setParams({ minCutoff: 9.0, beta: 0.6 });
  }
  applySmoothingToFilters();

  function getMemoryMB() {
    const m = performance?.memory;
    if (!m || !Number.isFinite(m.usedJSHeapSize)) return null;
    return Number((m.usedJSHeapSize / (1024 * 1024)).toFixed(1));
  }

  function snapshotState() {
    return {
      enabled: config.enabled,
      fsmState,
      highFiveFsm,
      hfMustWithdraw,
      uiStatus,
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

  function resetHighFiveTrack({ clearWithdraw = false } = {}) {
    hfBaselineScale = 0;
    hfBaselineTimeMs = 0;
    hfBaselineCenter = null;
    hfApproachFrames = 0;
    if (clearWithdraw) {
      hfMustWithdraw = false;
      hfPeakScale = 0;
      if (highFiveFsm !== HIGH_FIVE_FSM.COOLDOWN) highFiveFsm = HIGH_FIVE_FSM.IDLE;
    } else if (highFiveFsm === HIGH_FIVE_FSM.ARMED || highFiveFsm === HIGH_FIVE_FSM.APPROACHING) {
      highFiveFsm = HIGH_FIVE_FSM.IDLE;
    }
  }

  function resetManipulationState({ resetFilters = true, handAbsent = false } = {}) {
    grabAnchor = null;
    prevFiltered = null;
    palmStartMs = 0;
    lastCentroid = null;
    palmTrail.length = 0;
    scaleTrail.length = 0;
    resetHighFiveTrack({ clearWithdraw: handAbsent });
    if (resetFilters) {
      filterX.reset();
      filterY.reset();
      filterPinch.reset();
    }
  }

  function armHighFive(durationMs = 7500) {
    highFiveArmedUntilMs = performance.now() + Math.max(1500, Number(durationMs) || 7500);
    resetHighFiveTrack({ clearWithdraw: true });
    return highFiveArmedUntilMs;
  }

  /**
   * Clasifica postura anatómica y trayectoria dinámica de aproximación de la mano (Sección 5):
   * - High Five FSM estricta: IDLE -> ARMED -> APPROACHING -> TRIGGERED -> COOLDOWN -> IDLE.
   *   Jamás dispara al levantar o sostener la palma estática, al saludar lateralmente, al alejar
   *   la mano ni al mantenerla cerca tras disparar (exige retirada obligatoria + cooldown 1.5 s).
   * - Jamás interpreta la coordenada Z relativa de MediaPipe como distancia métrica absoluta;
   *   estima la aproximación mediante la variación temporal del tamaño aparente 2D de la palma.
   * - Mutuamente excluyente con STOP (palma estática), saludo lateral y pinza 3D.
   */
  function evaluateReflexGestures(landmarks, handScale, pinchRatio, rawPinchRatio, nowMs, confidence = 0.92) {
    if (!config.reflexEnabled) return null;
    const wrist = landmarks[0];
    const indexMcp = landmarks[5];
    const middleMcp = landmarks[9];
    const middleTip = landmarks[12];
    const pinkyMcp = landmarks[17];
    const distW = (idx) => Math.hypot(landmarks[idx].x - wrist.x, landmarks[idx].y - wrist.y);

    // Tamaño aparente 2D de la palma (sin depender de la coordenada Z relativa de MediaPipe)
    const palmWidth = Math.hypot(indexMcp.x - pinkyMcp.x, indexMcp.y - pinkyMcp.y);
    const handSpan = Math.hypot(wrist.x - middleTip.x, wrist.y - middleTip.y);
    const apparentSize = Math.max(handScale, palmWidth * 1.18, handSpan * 0.54);

    const extendedCount = [
      [8, 6],   // índice
      [12, 10], // medio
      [16, 14], // anular
      [20, 18], // meñique
    ].filter(([tip, pip]) =>
      (distW(tip) - distW(pip)) >= 0.12 * handScale ||
      (landmarks[tip].y < landmarks[pip].y - 0.015 * Math.max(0.08, handScale))
    ).length;
    const strictExtended = [
      [8, 6], [12, 10], [16, 14], [20, 18],
    ].filter(([tip, pip]) => (distW(tip) - distW(pip)) >= 0.20 * handScale).length;
    const thumbSpread = Math.hypot(landmarks[4].x - landmarks[5].x, landmarks[4].y - landmarks[5].y) / Math.max(0.04, handScale);

    const cx = (landmarks[0].x + landmarks[5].x + landmarks[9].x + landmarks[17].x) * 0.25;
    const cy = (landmarks[0].y + landmarks[5].y + landmarks[9].y + landmarks[17].y) * 0.25;
    const isUpright = (middleTip.y < wrist.y + 0.04 * Math.max(0.08, handScale)) && (middleMcp.y < wrist.y);

    // Estimación de orientación frontal de la palma (ancho de palma respecto a altura evita manos de perfil)
    const palmAspect = palmWidth / Math.max(0.03, handScale);
    const palmFacingCamera = palmAspect >= 0.42;

    let speedNorm = 0;
    let lateralSpeedX = 0;
    if (lastCentroid && nowMs > lastCentroid.tsMs) {
      const dtS = Math.max(0.01, (nowMs - lastCentroid.tsMs) / 1000.0);
      speedNorm = Math.hypot(cx - lastCentroid.x, cy - lastCentroid.y) / dtS;
      lateralSpeedX = Math.abs(cx - lastCentroid.x) / dtS;
    }
    lastCentroid = { x: cx, y: cy, tsMs: nowMs };

    // Mano abierta disjunta de pinza 3D (< 0.36)
    const isOpenPalm = extendedCount >= 3 && rawPinchRatio > 0.48 && (thumbSpread > 0.24 || extendedCount === 4) && palmFacingCamera;
    const isOpenPalmStrict = strictExtended === 4 && thumbSpread > 0.34 && pinchRatio > 0.58 && palmFacingCamera;
    const confOk = Number(confidence) >= config.hfMinConfidence;

    // Historial temporal 300–800 ms para escala aparente y trayectoria lateral
    let scaleVel = 0;
    if (scaleTrail.length > 0) {
      const prevS = scaleTrail[scaleTrail.length - 1];
      const dtS = Math.max(0.012, (nowMs - prevS.tsMs) / 1000.0);
      scaleVel = (apparentSize - prevS.scale) / dtS;
    }
    scaleTrail.push({ scale: apparentSize, x: cx, y: cy, tsMs: nowMs });
    while (scaleTrail.length > 0 && (nowMs - scaleTrail[0].tsMs) > config.hfWindowMaxMs) {
      scaleTrail.shift();
    }

    // Detectar saludo lateral (oscilación horizontal / desplazamiento X dominante -> NO es High Five ni STOP)
    let lateralSpanX = 0;
    let xDirReversals = 0;
    if (scaleTrail.length >= 3) {
      let minX = cx, maxX = cx, prevDir = 0;
      for (let i = 1; i < scaleTrail.length; i++) {
        const dx = scaleTrail[i].x - scaleTrail[i - 1].x;
        minX = Math.min(minX, scaleTrail[i].x);
        maxX = Math.max(maxX, scaleTrail[i].x);
        if (Math.abs(dx) > 0.012) {
          const dir = dx > 0 ? 1 : -1;
          if (prevDir !== 0 && dir !== prevDir) xDirReversals++;
          prevDir = dir;
        }
      }
      lateralSpanX = maxX - minX;
    }
    const isLateralWave = (xDirReversals >= 1 && lateralSpanX >= 0.08) || (lateralSpeedX >= 0.72 && scaleVel < 0.14);

    // --- MÁQUINA DE ESTADOS HIGH FIVE: IDLE -> ARMED -> APPROACHING -> TRIGGERED -> COOLDOWN -> IDLE ---
    const voiceArmed = nowMs <= highFiveArmedUntilMs;
    let hfScaleGrowth = hfBaselineScale > 0.03 ? apparentSize / hfBaselineScale : 1.0;

    // 1. COOLDOWN y rearme obligatorio tras retirada de la mano
    if (highFiveFsm === HIGH_FIVE_FSM.COOLDOWN) {
      if (apparentSize <= hfPeakScale * config.hfWithdrawRatio) {
        hfMustWithdraw = false;
      }
      if (nowMs >= hfCooldownUntilMs && !hfMustWithdraw) {
        highFiveFsm = HIGH_FIVE_FSM.IDLE;
        hfPeakScale = 0;
        resetHighFiveTrack({ clearWithdraw: true });
      }
    } else if (hfMustWithdraw) {
      if (apparentSize <= hfPeakScale * config.hfWithdrawRatio) {
        hfMustWithdraw = false;
        hfPeakScale = 0;
        highFiveFsm = HIGH_FIVE_FSM.IDLE;
      }
    }

    let highFiveEvent = null;
    if (highFiveFsm !== HIGH_FIVE_FSM.COOLDOWN && !hfMustWithdraw) {
      if (!confOk || !isOpenPalm || !isUpright || isLateralWave) {
        // Postura inválida, baja confianza (< 80%) o saludo lateral -> volver limpio a IDLE
        resetHighFiveTrack({ clearWithdraw: false });
      } else if (highFiveFsm === HIGH_FIVE_FSM.IDLE) {
        // IDLE -> ARMED: palma abierta detectada inicialmente a distancia base moderada (no ya pegada)
        if (apparentSize >= 0.055 && apparentSize <= 0.23) {
          highFiveFsm = HIGH_FIVE_FSM.ARMED;
          hfBaselineScale = apparentSize;
          hfBaselineTimeMs = nowMs;
          hfBaselineCenter = { x: cx, y: cy };
          hfApproachFrames = 0;
        }
      } else if (highFiveFsm === HIGH_FIVE_FSM.ARMED) {
        // Si la mano se aleja o lleva demasiado tiempo estática, recalibrar la base sin disparar jamás
        if (apparentSize < hfBaselineScale * 0.96) {
          hfBaselineScale = apparentSize;
          hfBaselineTimeMs = nowMs;
          hfBaselineCenter = { x: cx, y: cy };
          hfApproachFrames = 0;
        } else if ((nowMs - hfBaselineTimeMs) > config.hfWindowMaxMs && apparentSize < hfBaselineScale * 1.15) {
          // Palma estática prolongada -> mantener ARMED con base fresca (NO disparar High Five)
          hfBaselineScale = apparentSize;
          hfBaselineTimeMs = nowMs;
          hfBaselineCenter = { x: cx, y: cy };
          hfApproachFrames = 0;
        } else if (scaleVel >= 0.12 && apparentSize >= hfBaselineScale * 1.08) {
          // ARMED -> APPROACHING: inicio claro de aproximación hacia la lente
          highFiveFsm = HIGH_FIVE_FSM.APPROACHING;
          hfApproachFrames = 1;
        }
      } else if (highFiveFsm === HIGH_FIVE_FSM.APPROACHING) {
        const dtApproach = nowMs - hfBaselineTimeMs;
        const deltaScale = apparentSize - hfBaselineScale;
        hfScaleGrowth = hfBaselineScale > 0.03 ? apparentSize / hfBaselineScale : 1.0;
        const lateralDrift = hfBaselineCenter
          ? Math.hypot(cx - hfBaselineCenter.x, cy - hfBaselineCenter.y)
          : 0;
        const lateralRatio = deltaScale > 0.005 ? (lateralDrift / Math.max(0.06, deltaScale * 3.0)) : 9.9;

        if (dtApproach > config.hfWindowMaxMs || scaleVel < -0.06 || apparentSize < hfBaselineScale * 1.02) {
          // Se detuvo, se alejó o expiró la ventana temporal -> volver a ARMED con base actual
          highFiveFsm = HIGH_FIVE_FSM.ARMED;
          hfBaselineScale = apparentSize;
          hfBaselineTimeMs = nowMs;
          hfBaselineCenter = { x: cx, y: cy };
          hfApproachFrames = 0;
        } else if (scaleVel >= 0.04) {
          hfApproachFrames++;
        }

        const minGrowth = voiceArmed ? Math.max(1.30, config.hfMinScaleGrowth - 0.10) : config.hfMinScaleGrowth;
        const minConfirm = Math.max(2, config.hfMinConfirmFrames);
        const trajectoryValid = lateralRatio <= config.hfMaxLateralRatio || lateralDrift <= 0.14;

        if (
          highFiveFsm === HIGH_FIVE_FSM.APPROACHING &&
          hfApproachFrames >= minConfirm &&
          dtApproach >= config.hfWindowMinMs * 0.5 &&
          hfScaleGrowth >= minGrowth &&
          apparentSize >= config.hfProximityThreshold &&
          trajectoryValid &&
          (nowMs - lastHighFiveFiredMs) >= config.hfCooldownMs
        ) {
          // APPROACHING -> TRIGGERED -> COOLDOWN (con rearme obligatorio tras retirada)
          highFiveFsm = HIGH_FIVE_FSM.TRIGGERED;
          lastHighFiveFiredMs = nowMs;
          highFiveArmedUntilMs = 0;
          hfPeakScale = apparentSize;
          hfMustWithdraw = true;
          hfCooldownUntilMs = nowMs + config.hfCooldownMs;
          palmStartMs = 0;
          palmTrail.length = 0;
          scaleTrail.length = 0;
          highFiveEvent = {
            type: "high_five",
            fsmState: HIGH_FIVE_FSM.TRIGGERED,
            armed: voiceArmed,
            approaching: true,
            heldMs: Math.round(dtApproach),
            confirmFrames: hfApproachFrames,
            confidence: Number(Number(confidence).toFixed(3)),
            x: cx,
            y: cy,
            baselineScale: Number(hfBaselineScale.toFixed(4)),
            handScale: Number(apparentSize.toFixed(4)),
            scaleGrowth: Number(hfScaleGrowth.toFixed(3)),
            scaleVel: Number(scaleVel.toFixed(3)),
            timestampMs: nowMs,
          };
          highFiveFsm = HIGH_FIVE_FSM.COOLDOWN;
          hfBaselineScale = 0;
          hfApproachFrames = 0;
        }
      }
    }

    const poseObj = {
      detected: true,
      isOpenPalm,
      approaching: highFiveFsm === HIGH_FIVE_FSM.APPROACHING,
      highFiveFsm,
      isLateralWave,
      upright: isUpright,
      confidence: Number(Number(confidence).toFixed(3)),
      x: Number(cx.toFixed(4)),
      y: Number(cy.toFixed(4)),
      handScale: Number(apparentSize.toFixed(4)),
      scaleGrowth: Number(hfScaleGrowth.toFixed(3)),
      tsMs: nowMs,
    };
    lastHandPose = poseObj;
    try { onHandPose?.(poseObj); } catch {}

    if (highFiveEvent) {
      lastReflexEvent = highFiveEvent;
      try { onReflex?.(highFiveEvent); } catch {}
      return highFiveEvent;
    }

    const busyNow = typeof isBusyForStop === "function" ? Boolean(isBusyForStop()) : true;

    // A. Gesto de interrupción: PALMA ABIERTA ESTÁTICA (mutuamente excluyente con High Five APPROACHING y saludo lateral)
    const isStableOpenPalm = isOpenPalmStrict && pinchRatio > 0.62 && speedNorm < 0.48 && Math.abs(scaleVel) < 0.09 && !isLateralWave && highFiveFsm !== HIGH_FIVE_FSM.APPROACHING;
    if (isStableOpenPalm && busyNow && !voiceArmed) {
      if (!palmStartMs) palmStartMs = nowMs;
      const heldMs = nowMs - palmStartMs;
      if (heldMs >= config.palmHoldMs && (nowMs - lastPalmFiredMs) >= config.palmCooldownMs) {
        lastPalmFiredMs = nowMs;
        palmStartMs = 0;
        palmTrail.length = 0;
        resetHighFiveTrack({ clearWithdraw: false });
        const ev = { type: "palm_stop", heldMs: Math.round(heldMs), timestampMs: nowMs };
        lastReflexEvent = ev;
        try { onReflex?.(ev); } catch {}
        return ev;
      }
    } else {
      palmStartMs = 0;
    }

    // B. Gesto descendente deliberado: mano abierta desplazándose verticalmente hacia abajo (excluyente con High Five APPROACHING)
    if (extendedCount >= 3 && pinchRatio > 0.55 && highFiveFsm !== HIGH_FIVE_FSM.APPROACHING && !isLateralWave) {
      palmTrail.push({ x: cx, y: cy, tsMs: nowMs });
      while (palmTrail.length > 0 && (nowMs - palmTrail[0].tsMs) > 650) {
        palmTrail.shift();
      }
      if (palmTrail.length >= 3 && (nowMs - lastSwipeFiredMs) >= config.swipeCooldownMs) {
        const first = palmTrail[0];
        const dtSpan = nowMs - first.tsMs;
        const dy = cy - first.y;
        const dx = Math.abs(cx - first.x);
        if (dtSpan >= 160 && dy >= 0.16 && dy >= 2.2 * Math.max(0.01, dx)) {
          lastSwipeFiredMs = nowMs;
          palmTrail.length = 0;
          palmStartMs = 0;
          resetHighFiveTrack({ clearWithdraw: false });
          const ev = { type: "volume_down", dy: Number(dy.toFixed(3)), spanMs: Math.round(dtSpan), timestampMs: nowMs };
          lastReflexEvent = ev;
          try { onReflex?.(ev); } catch {}
          return ev;
        }
      }
    } else {
      palmTrail.length = 0;
    }
    return null;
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
    lastHandPose = null;
    hadHandRecently = false;
    try { onHandPose?.({ detected: false, isOpenPalm: false, tsMs: performance.now() }); } catch {}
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
      numHands: 1,
      minHandDetectionConfidence: 0.55,
      minHandPresenceConfidence: 0.55,
      minTrackingConfidence: 0.55,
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
  function processLandmarks(landmarks, timestampMs = performance.now(), handedness = null, confidence = 0.92) {
    if (!config.enabled) {
      return { fsmState: GESTURE_FSM.DISABLED, highFiveFsm, uiStatus, dYaw: 0, dPitch: 0, pinchRatio: 1, hadJumpGuard: false };
    }

    const nowMs = Number.isFinite(timestampMs) ? timestampMs : performance.now();
    const tsSec = nowMs / 1000.0;
    lastHandedness = handedness || lastHandedness;

    // 1. PÉRDIDA DE SEGUIMIENTO O AUSENCIA DE MANO -> libera rearme obligatorio de High Five
    if (!Array.isArray(landmarks) || landmarks.length < 21) {
      lastLandmarks = null;
      const wasManipulating = fsmState === GESTURE_FSM.GRABBING || fsmState === GESTURE_FSM.ROTATING;
      if (wasManipulating || hadHandRecently) {
        resetManipulationState({ resetFilters: true, handAbsent: true });
        if (wasManipulating || (hadHandRecently && !lostTimestamp)) {
          lostTimestamp = nowMs;
        }
        const elapsedLost = nowMs - (lostTimestamp || nowMs);
        if (elapsedLost < 2400) {
          setFsm(GESTURE_FSM.TRACKING, GESTURE_UI_STATUS.LOST);
        } else {
          hadHandRecently = false;
          lostTimestamp = 0;
          setFsm(GESTURE_FSM.TRACKING, GESTURE_UI_STATUS.SEARCHING);
        }
      } else {
        resetManipulationState({ resetFilters: true, handAbsent: true });
        setFsm(GESTURE_FSM.TRACKING, GESTURE_UI_STATUS.SEARCHING);
      }
      if (highFiveFsm === HIGH_FIVE_FSM.COOLDOWN && nowMs >= hfCooldownUntilMs) {
        highFiveFsm = HIGH_FIVE_FSM.IDLE;
      }
      try { onLandmarks?.(null, snapshotState()); } catch {}
      return { fsmState, highFiveFsm, uiStatus, dYaw: 0, dPitch: 0, pinchRatio: 1, hadJumpGuard: wasManipulating };
    }

    // 2. MANO DETECTADA — Normalización por tamaño aparente (muñeca[0] -> MCP medio[9])
    lastLandmarks = landmarks;
    hadHandRecently = true;
    lostTimestamp = 0;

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

    // Punto de control estable: punto medio entre pulgar e índice filtrados con One Euro
    const rawX = (thumbTip.x + indexTip.x) * 0.5;
    const rawY = (thumbTip.y + indexTip.y) * 0.5;
    const fx = filterX.filter(rawX, tsSec);
    const fy = filterY.filter(rawY, tsSec);

    let dYaw = 0;
    let dPitch = 0;
    let hadJumpGuard = false;

    // 2.5 SERAPH REFLEX & HIGH FIVE (disjuntos de pinza 3D)
    const reflexEvent = evaluateReflexGestures(landmarks, handScale, pinchRatio, rawPinchRatio, nowMs, confidence);
    if (reflexEvent?.type === "palm_stop" || reflexEvent?.type === "high_five") {
      grabAnchor = null;
      prevFiltered = null;
      setFsm(GESTURE_FSM.TRACKING, GESTURE_UI_STATUS.DETECTED);
      try { onLandmarks?.(landmarks, snapshotState()); } catch {}
      return { fsmState, highFiveFsm, uiStatus, dYaw: 0, dPitch: 0, pinchRatio, hadJumpGuard: true, reflexEvent };
    }

    // 3. MÁQUINA DE ESTADOS EXPLÍCITA CON HISTÉRESIS DE PINZA (manipulación 3D)
    if (!config.manipulationEnabled) {
      setFsm(GESTURE_FSM.TRACKING, GESTURE_UI_STATUS.DETECTED);
      try { onLandmarks?.(landmarks, snapshotState()); } catch {}
      return { fsmState, uiStatus, dYaw: 0, dPitch: 0, pinchRatio, hadJumpGuard: false, reflexEvent };
    }
    if (fsmState === GESTURE_FSM.DISABLED || fsmState === GESTURE_FSM.TRACKING) {
      if (pinchRatio < config.pinchEnterRatio) {
        // Inicio limpio de agarre: registrar punto de referencia SIN emitir rotación (cero saltos)
        grabAnchor = { x: fx, y: fy };
        prevFiltered = { x: fx, y: fy, tsSec };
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
        if (distFromAnchor > config.deadzone) {
          // Cruce limpio de zona muerta: iniciar ROTATING desde posición actual sin salto brusco
          prevFiltered = { x: fx, y: fy, tsSec };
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
        prevFiltered = { x: fx, y: fy, tsSec };

        const stepMag = Math.hypot(dxNorm, dyNorm);
        // Micro zona muerta para eliminar temblor fino
        if (stepMag >= config.deadzone * 0.12) {
          const gain = config.baseGainRad * clamp(config.sensitivity, 0.2, 3.0);
          const maxVelStep = config.maxAngularVel * dt;
          const cap = Math.min(config.maxStepRad, maxVelStep);
          dYaw = clamp(dxNorm * gain, -cap, cap);
          dPitch = clamp(dyNorm * gain, -cap, cap);
          if (Math.abs(dYaw) > 1e-5 || Math.abs(dPitch) > 1e-5) {
            try { onRotate?.({ dYaw, dPitch, pinchRatio, fx, fy, dt }); } catch {}
          }
        }
        setFsm(GESTURE_FSM.ROTATING, GESTURE_UI_STATUS.MANIPULATING);
      }
    }

    try { onLandmarks?.(landmarks, snapshotState()); } catch {}
    return { fsmState, uiStatus, dYaw, dPitch, pinchRatio, hadJumpGuard, reflexEvent };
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
        // Escalar a máximo 320x240 (MediaPipe usa 192x192 internamente): 2.25x menos carga en hilo principal
        const vw = video.videoWidth;
        const vh = video.videoHeight;
        const targetW = Math.min(vw, 320);
        const targetH = Math.max(1, Math.round((vh / vw) * targetW));
        if (captureCanvas.width !== targetW || captureCanvas.height !== targetH) {
          captureCanvas.width = targetW;
          captureCanvas.height = targetH;
        }
        captureCtx.drawImage(video, 0, 0, targetW, targetH);
        const bitmap = await createImageBitmap(captureCanvas);
        const res = await callWorker(
          { type: "detect", bitmap, timestampMs: tsMs, delegate: activeDelegate },
          [bitmap]
        );
        if (!config.enabled) return;
        recordInferTelemetry(Number(res.inferMs) || 0);
        processLandmarks(res.landmarks, tsMs, res.handedness, Number(res.score) || 0.9);
      } else if (executionMode === "main-thread" && mainLandmarker) {
        let mTs = Math.round(tsMs);
        if (mTs <= lastMainVideoTs) mTs = lastMainVideoTs + 1;
        lastMainVideoTs = mTs;
        const t0 = performance.now();
        const res = mainLandmarker.detectForVideo(video, mTs);
        const inferMs = performance.now() - t0;
        recordInferTelemetry(inferMs);
        const hand = res?.landmarks?.[0] || null;
        const handed = res?.handedness?.[0]?.[0]?.categoryName || null;
        const score = Number(res?.handedness?.[0]?.[0]?.score) || 0.9;
        processLandmarks(hand, tsMs, handed, score);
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
    const now = performance.now();
    const armed = now <= highFiveArmedUntilMs;
    const voiceNow = typeof isVoiceActive === "function" ? Boolean(isVoiceActive()) : false;
    const baseMs = Math.max(45, Math.round(1000 / clamp(config.targetHz, 10, 20)));
    if (hadHandRecently || armed) {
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
    if (partial.reflexEnabled !== undefined) config.reflexEnabled = Boolean(partial.reflexEnabled);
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
    armHighFive,
    processLandmarks,
    benchmarkDelegates,
    getConfig: () => ({ ...config }),
    getAdaptiveIntervalMs,
    getState: snapshotState,
    getLastLandmarks: () => lastLandmarks,
    getLastHandPose: () => lastHandPose,
    destroy,
  };
}
