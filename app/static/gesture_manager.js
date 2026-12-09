/**
 * SERAPH GestureInteractionManager (Fase 2 · Sección 7).
 *
 * Controlador gestual universal independiente del módulo:
 * - Reutiliza el único MediaPipe Hand Landmarker + flujo compartido de cámara + One Euro Filter.
 * - Traduce movimiento de manos a eventos conceptuales:
 *     SELECT, ROTATE, PAN, ZOOM, HIGHLIGHT, GRAB, RELEASE, PAUSE, RESUME, SEEK_TIMELINE, HIGH_FIVE.
 * - Enruta cada evento EXCLUSIVAMENTE al adaptador del módulo/objeto activo e implementado.
 * - Mantiene los módulos pendientes (integral, vectorial, tensorial) marcados como no habilitados
 *   hasta disponer de implementación funcional.
 * - Nunca desactiva ratón, teclado ni controles manuales.
 */
import { GESTURE_FSM } from "./gesture_controller.js";

export const GESTURE_EVENTS = Object.freeze({
  SELECT: "SELECT",
  ROTATE: "ROTATE",
  PAN: "PAN",
  ZOOM: "ZOOM",
  HIGHLIGHT: "HIGHLIGHT",
  GRAB: "GRAB",
  RELEASE: "RELEASE",
  PAUSE: "PAUSE",
  RESUME: "RESUME",
  SEEK_TIMELINE: "SEEK_TIMELINE",
  HIGH_FIVE: "HIGH_FIVE",
});

export const PENDING_GESTURE_MODULES = Object.freeze(["integral", "vectorial", "tensorial"]);

/** Solo las secciones del laboratorio con motor de representación 3D admiten manipulación gestual. */
export const RENDER_3D_MODULES = Object.freeze(["sim3d", "cad", "holography"]);

export function createGestureInteractionManager({
  gestureController,
  onGlobalReflex,
  onEvent,
  onStatusChange,
} = {}) {
  const adapters = new Map();
  const recentEvents = [];
  let activeModuleId = "entity";
  let activeObjectId = null;
  let timelineScrubMode = false;
  let universalManipulationEnabled = false;
  let userExplicitlyDisabledUniversal = false;
  let prevFsm = GESTURE_FSM.DISABLED;
  let grabStartedAtMs = 0;
  let grabbedMoved = false;
  let lastHighlightMs = 0;
  let pauseToggledState = false;

  function isAdapter3D(adapter) {
    if (!adapter) return false;
    return typeof adapter.is3DEngine === "function"
      ? Boolean(adapter.is3DEngine())
      : Boolean(adapter.is3DEngine);
  }

  // Registrar módulos pendientes explícitamente deshabilitados (Sección 7)
  for (const pendingId of PENDING_GESTURE_MODULES) {
    adapters.set(pendingId, {
      id: pendingId,
      label: pendingId,
      implemented: false,
      primaryDrag: "pan",
      reason: "Módulo pendiente de implementación funcional",
      handleEvent: () => ({ handled: false, reason: "module_pending" }),
    });
  }

  function recordEvent(ev, result) {
    const entry = {
      ...ev,
      handled: Boolean(result?.handled),
      detail: result?.detail || result?.reason || "",
    };
    recentEvents.push(entry);
    if (recentEvents.length > 50) recentEvents.shift();
    try { onEvent?.(entry); } catch {}
    return entry;
  }

  function getActiveAdapter() {
    return adapters.get(activeModuleId) || null;
  }

  function emitStatus() {
    const snap = getStatus();
    try { onStatusChange?.(snap); } catch {}
    return snap;
  }

  function dispatchEvent(type, payload = {}) {
    const nowMs = Number.isFinite(payload.tsMs) ? payload.tsMs : performance.now();
    const ev = {
      type,
      moduleId: activeModuleId,
      objectId: activeObjectId,
      tsMs: Math.round(nowMs),
      ...payload,
    };

    // HIGH_FIVE siempre va al reflejo global (y opcionalmente al adaptador si escucha)
    if (type === GESTURE_EVENTS.HIGH_FIVE) {
      let res = { handled: true, detail: "global_reflex" };
      try {
        const gRes = onGlobalReflex?.(ev);
        if (gRes) res = { handled: true, detail: gRes.action || "high_five" };
      } catch {}
      return recordEvent(ev, res);
    }

    const adapter = getActiveAdapter();
    if (!adapter) {
      return recordEvent(ev, { handled: false, reason: "no_adapter_for_module" });
    }
    if (!adapter.implemented) {
      return recordEvent(ev, { handled: false, reason: "module_pending" });
    }
    if (!isAdapter3D(adapter)) {
      return recordEvent(ev, { handled: false, reason: "requires_3d_engine" });
    }
    try {
      const res = adapter.handleEvent?.(ev) || { handled: false };
      return recordEvent(ev, res);
    } catch (err) {
      return recordEvent(ev, { handled: false, reason: err?.message || "adapter_error" });
    }
  }

  function registerAdapter(moduleId, spec = {}) {
    const id = String(moduleId || "").trim();
    if (!id) throw new Error("registerAdapter requiere moduleId");
    const default3D = RENDER_3D_MODULES.includes(id);
    const is3DVal = typeof spec.is3DEngine === "function"
      ? spec.is3DEngine
      : (spec.is3DEngine !== undefined ? Boolean(spec.is3DEngine) : default3D);
    adapters.set(id, {
      id,
      label: String(spec.label || id),
      implemented: spec.implemented !== false,
      is3DEngine: is3DVal,
      primaryDrag: spec.primaryDrag || "rotate", // "rotate" | "pan" | "timeline"
      supportsTimeline: Boolean(spec.supportsTimeline),
      supportsZoom: spec.supportsZoom !== false,
      reason: spec.reason || "",
      handleEvent: typeof spec.handleEvent === "function" ? spec.handleEvent : (() => ({ handled: false })),
    });
    emitStatus();
    return id;
  }

  function syncControllerManipulation() {
    const adapter = getActiveAdapter();
    const is3D = isAdapter3D(adapter);
    const canManipulate = Boolean(
      universalManipulationEnabled &&
      adapter &&
      adapter.implemented &&
      is3D
    );
    if (gestureController?.configure) {
      const cfg = gestureController.getConfig?.();
      if (cfg && Boolean(cfg.manipulationEnabled) !== canManipulate) {
        gestureController.configure({ manipulationEnabled: canManipulate });
      }
      if (canManipulate) {
        gestureController.setVisible?.(true);
      }
    }
    return { adapter, is3D, canManipulate };
  }

  function setActiveTarget({ moduleId, objectId = null, autoAttachIfCameraOn = false, cameraActive = false } = {}) {
    const nextMod = String(moduleId || "entity").trim();
    activeModuleId = nextMod;
    activeObjectId = objectId;

    const adapter = getActiveAdapter();
    const is3D = isAdapter3D(adapter);
    // Anexar automáticamente el control gestual 3D cuando la cámara ya está encendida y entramos a una escena 3D
    if (autoAttachIfCameraOn && cameraActive && is3D && adapter?.implemented && !userExplicitlyDisabledUniversal && !universalManipulationEnabled) {
      universalManipulationEnabled = true;
      if (gestureController && !gestureController.getState?.().enabled) {
        void gestureController.setEnabled(true, { openCameraIfNeeded: false });
      }
    }

    syncControllerManipulation();
    emitStatus();
    return getStatus();
  }

  function autoAttachIf3DAndCameraOn(cameraActive = false) {
    const adapter = getActiveAdapter();
    const is3D = isAdapter3D(adapter);
    if (cameraActive && is3D && adapter?.implemented && !userExplicitlyDisabledUniversal) {
      universalManipulationEnabled = true;
      if (gestureController) {
        gestureController.setVisible?.(true);
        if (!gestureController.getState?.().enabled) {
          void gestureController.setEnabled(true, { openCameraIfNeeded: false });
        }
      }
    }
    syncControllerManipulation();
    return emitStatus();
  }

  async function setUniversalEnabled(enabled, { openCameraIfNeeded = true, userInitiated = true } = {}) {
    universalManipulationEnabled = Boolean(enabled);
    if (userInitiated) {
      userExplicitlyDisabledUniversal = !universalManipulationEnabled;
    }
    const { canManipulate } = syncControllerManipulation();
    if (gestureController) {
      gestureController.setVisible?.(true);
      gestureController.configure({ manipulationEnabled: canManipulate, reflexEnabled: true });
      if (universalManipulationEnabled && !gestureController.getState?.().enabled) {
        await gestureController.setEnabled(true, { openCameraIfNeeded });
      }
    }
    return emitStatus();
  }

  function setTimelineScrubMode(flag) {
    timelineScrubMode = Boolean(flag);
    return emitStatus();
  }

  // --- Conexión de callbacks del GestureController único ---
  function handleDragDelta({ dYaw = 0, dPitch = 0, dRoll = 0, fx = 0.5, fy = 0.5, pinchRatio = 0.3, dt = 0.05 } = {}) {
    grabbedMoved = true;
    const adapter = getActiveAdapter();
    if (!adapter || !adapter.implemented) return null;

    if (timelineScrubMode || adapter.primaryDrag === "timeline") {
      return dispatchEvent(GESTURE_EVENTS.SEEK_TIMELINE, {
        deltaNorm: dYaw,
        deltaSec: Number((dYaw * 2.2).toFixed(4)),
        dYaw,
        dPitch,
        dRoll,
        fx,
        fy,
        dt,
      });
    }
    if (adapter.primaryDrag === "pan") {
      return dispatchEvent(GESTURE_EVENTS.PAN, {
        dx: dYaw,
        dy: dPitch,
        dYaw,
        dPitch,
        dRoll,
        fx,
        fy,
        dt,
      });
    }
    return dispatchEvent(GESTURE_EVENTS.ROTATE, {
      dYaw,
      dPitch,
      dRoll,
      fx,
      fy,
      pinchRatio,
      dt,
    });
  }

  function handleTwoHandZoom({ dZoom = 0, span = 0, tsMs } = {}) {
    if (!universalManipulationEnabled) return null;
    if (Math.abs(dZoom) < 1e-4) return null;
    const factor = Math.max(0.75, Math.min(1.35, 1.0 - dZoom * 1.4));
    return dispatchEvent(GESTURE_EVENTS.ZOOM, {
      delta: Number(dZoom.toFixed(4)),
      factor: Number(factor.toFixed(4)),
      span,
      experimental: true,
      tsMs,
    });
  }

  function handleHandPose(pose) {
    if (!pose || !pose.detected || !universalManipulationEnabled) return;
    const nowMs = pose.tsMs || performance.now();
    // Emitir HIGHLIGHT discreto (~8 Hz) cuando la mano apunta sin pinza activa
    if (prevFsm === GESTURE_FSM.TRACKING && !pose.approaching && (nowMs - lastHighlightMs) >= 125) {
      lastHighlightMs = nowMs;
      const adapter = getActiveAdapter();
      if (adapter && adapter.implemented && activeModuleId !== "entity") {
        dispatchEvent(GESTURE_EVENTS.HIGHLIGHT, { x: pose.x, y: pose.y, tsMs: nowMs });
      }
    }
  }

  function handleControllerState(snap) {
    if (!snap) return;
    const nextFsm = snap.fsmState || GESTURE_FSM.DISABLED;
    const nowMs = Number.isFinite(snap.lastTimestampMs) && snap.lastTimestampMs > 0 ? snap.lastTimestampMs : performance.now();

    if (prevFsm !== nextFsm) {
      if (nextFsm === GESTURE_FSM.GRABBING) {
        grabStartedAtMs = nowMs;
        grabbedMoved = false;
        const pose = gestureController?.getLastHandPose?.();
        dispatchEvent(GESTURE_EVENTS.GRAB, { x: pose?.x ?? 0.5, y: pose?.y ?? 0.5, tsMs: nowMs });
      } else if (prevFsm === GESTURE_FSM.GRABBING && nextFsm === GESTURE_FSM.TRACKING) {
        const elapsed = nowMs - grabStartedAtMs;
        const pose = gestureController?.getLastHandPose?.();
        if (!grabbedMoved && elapsed >= 30 && elapsed <= 600) {
          dispatchEvent(GESTURE_EVENTS.SELECT, { x: pose?.x ?? 0.5, y: pose?.y ?? 0.5, holdMs: Math.round(elapsed), tsMs: nowMs });
        }
        dispatchEvent(GESTURE_EVENTS.RELEASE, { x: pose?.x ?? 0.5, y: pose?.y ?? 0.5, tsMs: nowMs });
      } else if (prevFsm === GESTURE_FSM.ROTATING && nextFsm !== GESTURE_FSM.ROTATING) {
        const pose = gestureController?.getLastHandPose?.();
        dispatchEvent(GESTURE_EVENTS.RELEASE, { x: pose?.x ?? 0.5, y: pose?.y ?? 0.5, tsMs: nowMs });
      }
      prevFsm = nextFsm;
    }
    emitStatus();
  }

  function handleReflex(ev) {
    if (!ev) return null;
    if (ev.type === "high_five") {
      return dispatchEvent(GESTURE_EVENTS.HIGH_FIVE, { rawEvent: ev, x: ev.x, y: ev.y, tsMs: ev.timestampMs });
    }
    if (ev.type === "palm_stop") {
      pauseToggledState = !pauseToggledState;
      // Siempre permitir reflejo global de interrupción + evento PAUSE/RESUME al módulo activo
      try { onGlobalReflex?.(ev); } catch {}
      return dispatchEvent(pauseToggledState ? GESTURE_EVENTS.PAUSE : GESTURE_EVENTS.RESUME, {
        rawEvent: ev,
        tsMs: ev.timestampMs,
      });
    }
    try { return onGlobalReflex?.(ev); } catch { return null; }
  }

  function getStatus() {
    const adapter = getActiveAdapter();
    const is3D = isAdapter3D(adapter);
    const ctrlState = gestureController?.getState?.() || {};
    return {
      universalEnabled: universalManipulationEnabled,
      timelineScrubMode,
      activeModuleId,
      activeObjectId,
      activeAdapterImplemented: Boolean(adapter?.implemented),
      activeAdapterIs3D: is3D,
      manipulationActive: Boolean(universalManipulationEnabled && adapter?.implemented && is3D),
      activeAdapterLabel: adapter?.label || activeModuleId,
      activePrimaryDrag: adapter?.primaryDrag || "none",
      fsmState: ctrlState.fsmState || GESTURE_FSM.DISABLED,
      highFiveFsm: ctrlState.highFiveFsm || "IDLE",
      uiStatus: ctrlState.uiStatus || "Cámara desconectada",
      adapters: Array.from(adapters.values()).map((a) => ({
        id: a.id,
        label: a.label,
        implemented: a.implemented,
        is3DEngine: isAdapter3D(a),
        primaryDrag: a.primaryDrag,
        supportsTimeline: Boolean(a.supportsTimeline),
      })),
    };
  }

  return {
    EVENTS: GESTURE_EVENTS,
    registerAdapter,
    setActiveTarget,
    autoAttachIf3DAndCameraOn,
    refreshTarget: () => { syncControllerManipulation(); return emitStatus(); },
    setUniversalEnabled,
    setTimelineScrubMode,
    dispatchEvent,
    handleDragDelta,
    handleTwoHandZoom,
    handleHandPose,
    handleControllerState,
    handleReflex,
    getStatus,
    getRecentEvents: () => recentEvents.slice(),
    getController: () => gestureController,
  };
}
