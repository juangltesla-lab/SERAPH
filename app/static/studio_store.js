/**
 * SERAPH Studio Store — Estado Central Persistente + Cola de Comandos + Ciclo de Vida Real.
 *
 * Garantiza (Secciones 1 y 6):
 * - El estado de Math Studio (escena activa, tiempo continuo `t`, reproducción, velocidad, cámara,
 *   zoom, parámetros, objetos visibles, segmento de narración) NUNCA se destruye al cambiar de pestaña.
 * - Cola persistente de comandos: si una instrucción llega antes de montarse Math Studio,
 *   se encola con su `request_id` y se ejecuta automáticamente al estar listo el lienzo.
 * - Secuencia estricta monotónica (`commandSeq`): respuestas asíncronas antiguas jamás sobrescriben
 *   una escena más reciente.
 * - Emisión real correlacionada por `request_id` de todos los eventos de ciclo de vida:
 *   COMMAND_RECEIVED -> LAB_OPENED -> STUDIO_READY -> SCENE_LOADED -> SCENE_VISIBLE ->
 *   ANIMATION_STARTED -> ANIMATION_COMPLETED | COMMAND_FAILED.
 */

const STORAGE_KEY = "seraph.studioState.v2";

class StudioStore {
  constructor() {
    this.activeLabTab = "calculus";          // calculus | sim | fluids | hil | astro | web
    this.activeCalcDomain = "differential";  // math_studio | differential | multivariable | sim3d
    this.activeScene = null;                 // Último payload MathSceneDSL o escena legacy
    this.sceneId = "";
    this.requestId = "";
    this.sceneVersion = 0;
    this.parameters = {};
    this.currentTime = 0.0;                  // Tiempo continuo global t ∈ [0, duration]
    this.duration = 5.0;
    this.isPlaying = false;
    this.playbackSpeed = 1.0;
    this.camera = { zoom: 1.0, panX: 0.0, panY: 0.0 };
    this.visibleObjects = {};
    this.activeNarrationIndex = -1;
    this.presentationMode = false;

    // Cola persistente de comandos pendientes antes del montaje del lienzo
    this.pendingQueue = [];
    this.commandSeq = 0;
    this.lifecycleLog = [];
    this._lifecycleListeners = new Set();
    this._studioReceiver = null;
    this._wsEmitter = null;
    this._restoreFromSession();
  }

  setWsEmitter(fn) {
    this._wsEmitter = typeof fn === "function" ? fn : null;
  }

  onLifecycle(fn) {
    if (typeof fn === "function") this._lifecycleListeners.add(fn);
    return () => this._lifecycleListeners.delete(fn);
  }

  emitLifecycle(stage, requestId = "", detail = {}) {
    const ev = {
      stage: String(stage),
      request_id: String(requestId || this.requestId || ""),
      scene_id: String(detail.scene_id || this.sceneId || ""),
      ts_ms: Date.now(),
      ...detail,
    };
    this.lifecycleLog.push(ev);
    if (this.lifecycleLog.length > 250) this.lifecycleLog.shift();
    for (const fn of this._lifecycleListeners) {
      try { fn(ev); } catch {}
    }
    if (this._wsEmitter) {
      try { this._wsEmitter(ev); } catch {}
    }
    return ev;
  }

  nextCommandSeq() {
    this.commandSeq += 1;
    return this.commandSeq;
  }

  isSeqCurrent(seq) {
    return seq >= this.commandSeq;
  }

  saveSceneState(partial = {}) {
    if (partial.activeLabTab !== undefined) this.activeLabTab = partial.activeLabTab;
    if (partial.activeCalcDomain !== undefined) this.activeCalcDomain = partial.activeCalcDomain;
    if (partial.activeScene !== undefined) {
      this.activeScene = partial.activeScene;
      this.sceneId = partial.activeScene?.scene_id || "";
      this.duration = Number(partial.activeScene?.duration) || this.duration || 5.0;
      this.parameters = { ...(partial.activeScene?.parameters || {}) };
    }
    if (partial.requestId !== undefined) this.requestId = String(partial.requestId || "");
    if (partial.currentTime !== undefined && Number.isFinite(Number(partial.currentTime))) {
      this.currentTime = Math.max(0, Number(partial.currentTime));
    }
    if (partial.duration !== undefined && Number.isFinite(Number(partial.duration)) && Number(partial.duration) > 0) {
      this.duration = Number(partial.duration);
    }
    if (partial.isPlaying !== undefined) this.isPlaying = Boolean(partial.isPlaying);
    if (partial.playbackSpeed !== undefined && Number.isFinite(Number(partial.playbackSpeed))) {
      this.playbackSpeed = Math.max(0.25, Math.min(3.0, Number(partial.playbackSpeed)));
    }
    if (partial.camera && typeof partial.camera === "object") {
      this.camera = { ...this.camera, ...partial.camera };
    }
    if (partial.visibleObjects && typeof partial.visibleObjects === "object") {
      this.visibleObjects = { ...partial.visibleObjects };
    }
    if (partial.activeNarrationIndex !== undefined) {
      this.activeNarrationIndex = Number(partial.activeNarrationIndex);
    }
    if (partial.presentationMode !== undefined) {
      this.presentationMode = Boolean(partial.presentationMode);
    }
    this._persistToSession();
  }

  registerStudioReceiver(fn) {
    this._studioReceiver = typeof fn === "function" ? fn : null;
    if (this._studioReceiver) {
      this.emitLifecycle("STUDIO_READY", this.requestId || "", { queue_depth: this.pendingQueue.length });
      this.flushQueue();
    }
  }

  unregisterStudioReceiver(fn) {
    if (!fn || this._studioReceiver === fn) {
      this._studioReceiver = null;
    }
  }

  enqueueCommand(cmd) {
    const reqId = String(cmd?.request_id || `req-${Date.now().toString(36)}-${this.commandSeq + 1}`);
    const seq = this.nextCommandSeq();
    const wrapped = { ...cmd, request_id: reqId, _seq: seq };
    this.requestId = reqId;
    this.emitLifecycle("COMMAND_RECEIVED", reqId, { action: cmd?.action || "" });

    if (this._studioReceiver) {
      try {
        return this._studioReceiver(wrapped);
      } catch (err) {
        this.emitLifecycle("COMMAND_FAILED", reqId, { error: err?.message || String(err) });
        return { ok: false, error: err?.message || String(err), request_id: reqId };
      }
    }
    this.pendingQueue.push(wrapped);
    if (this.pendingQueue.length > 32) this.pendingQueue.shift();
    return { ok: true, queued: true, request_id: reqId };
  }

  flushQueue() {
    if (!this._studioReceiver || !this.pendingQueue.length) return [];
    const batch = this.pendingQueue.splice(0, this.pendingQueue.length);
    const out = [];
    for (const cmd of batch) {
      try {
        out.push(this._studioReceiver(cmd));
      } catch (err) {
        this.emitLifecycle("COMMAND_FAILED", cmd.request_id, { error: err?.message || String(err) });
      }
    }
    return out;
  }

  getSnapshot() {
    return {
      activeLabTab: this.activeLabTab,
      activeCalcDomain: this.activeCalcDomain,
      sceneId: this.sceneId,
      requestId: this.requestId,
      sceneVersion: this.sceneVersion,
      parameters: { ...this.parameters },
      currentTime: Number(this.currentTime.toFixed(3)),
      duration: Number(this.duration.toFixed(3)),
      isPlaying: this.isPlaying,
      playbackSpeed: this.playbackSpeed,
      camera: { ...this.camera },
      activeNarrationIndex: this.activeNarrationIndex,
      presentationMode: this.presentationMode,
      pendingQueueCount: this.pendingQueue.length,
      hasActiveScene: Boolean(this.activeScene),
      recentLifecycle: this.lifecycleLog.slice(-16),
    };
  }

  _persistToSession() {
    try {
      const compact = {
        activeLabTab: this.activeLabTab,
        activeCalcDomain: this.activeCalcDomain,
        sceneId: this.sceneId,
        requestId: this.requestId,
        currentTime: this.currentTime,
        duration: this.duration,
        isPlaying: this.isPlaying,
        playbackSpeed: this.playbackSpeed,
        camera: this.camera,
        presentationMode: this.presentationMode,
        activeScene: this.activeScene,
      };
      sessionStorage.setItem(STORAGE_KEY, JSON.stringify(compact));
    } catch {}
  }

  _restoreFromSession() {
    try {
      const raw = sessionStorage.getItem(STORAGE_KEY);
      if (!raw) return;
      const d = JSON.parse(raw);
      if (!d || typeof d !== "object") return;
      if (d.activeLabTab) this.activeLabTab = d.activeLabTab;
      if (d.activeCalcDomain) this.activeCalcDomain = d.activeCalcDomain;
      if (d.activeScene && typeof d.activeScene === "object") {
        this.activeScene = d.activeScene;
        this.sceneId = d.sceneId || d.activeScene.scene_id || "";
        this.parameters = { ...(d.activeScene.parameters || {}) };
      }
      if (d.requestId) this.requestId = d.requestId;
      if (Number.isFinite(Number(d.currentTime))) this.currentTime = Number(d.currentTime);
      if (Number.isFinite(Number(d.duration)) && Number(d.duration) > 0) this.duration = Number(d.duration);
      if (typeof d.isPlaying === "boolean") this.isPlaying = d.isPlaying;
      if (Number.isFinite(Number(d.playbackSpeed))) this.playbackSpeed = Number(d.playbackSpeed);
      if (d.camera && typeof d.camera === "object") this.camera = { ...this.camera, ...d.camera };
      if (typeof d.presentationMode === "boolean") this.presentationMode = d.presentationMode;
    } catch {}
  }
}

export const studioStore = new StudioStore();
if (typeof window !== "undefined") {
  window.__SERAPH_STUDIO_STORE__ = studioStore;
}
