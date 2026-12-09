const el = (id) => document.getElementById(id);

const ERROR_GUIDANCE = {
  NotFoundError: {
    summary: "Sin cámara",
    message: "No se detectó ninguna cámara conectada en este equipo.",
    action: "Conecta tu cámara USB o verifica en el Administrador de dispositivos y pulsa «Buscar» en el panel Cámara.",
  },
  DevicesNotFoundError: {
    summary: "Sin cámara",
    message: "No se encontró ningún dispositivo de vídeo disponible.",
    action: "Conecta una cámara y pulsa «Buscar» en el panel Cámara.",
  },
  NotAllowedError: {
    summary: "Sin permiso",
    message: "El navegador denegó el permiso de acceso a la cámara.",
    action: "Haz clic en el ícono de candado o cámara en la barra de direcciones, elige «Permitir» y pulsa «Encender cámara».",
  },
  SecurityError: {
    summary: "Bloqueada",
    message: "El navegador bloqueó el acceso a la cámara por política de seguridad.",
    action: "Abre SERAPH desde http://127.0.0.1:8765 o localhost y autoriza el permiso de cámara.",
  },
  NotReadableError: {
    summary: "Ocupada",
    message: "La cámara está ocupada por otra aplicación o el controlador no entregó imagen.",
    action: "Cierra otras apps que usen la cámara (Zoom, Teams, OBS o Cámara de Windows) y pulsa «Encender cámara».",
  },
  OverconstrainedError: {
    summary: "No disponible",
    message: "La cámara seleccionada ya no está disponible con esa configuración.",
    action: "Elige «Cámara predeterminada» en el selector de dispositivo y pulsa «Encender cámara».",
  },
  AbortError: {
    summary: "Interrumpida",
    message: "Se interrumpió la conexión con la cámara.",
    action: "Vuelve a pulsar «Encender cámara» para reconectarla.",
  },
};

function describeCameraError(err) {
  const spec = ERROR_GUIDANCE[err?.name];
  if (spec) return { code: err.name, ...spec };
  return {
    code: err?.name || "CameraError",
    summary: "Error",
    message: err?.message || "No se pudo abrir la cámara.",
    action: "Verifica que la cámara esté conectada y libre, y vuelve a pulsar «Encender cámara».",
  };
}

export function configureCamera({ render, deviceMetric, onVisionResult }) {
  const devices = navigator.mediaDevices;
  const select = el("camera-select");
  const video = el("video");
  let stream = null;
  let opening = false;
  let taking = false;
  let edge = 960;
  let enumeration = 0;
  let access = 0;
  let timer = 0;
  let last = null;
  let lastError = null;
  let activeDeviceLabel = "";
  let gestureLightProfile = false;
  let lastDeviceList = [];
  let lastFrameAt = 0;
  let cameraAuthorized = false;
  let autoEnhanceLighting = true;
  let lastLightingInfo = { luma: 120, contrast: 40, lightingProfile: "normal", hwAssisted: false, softwareFilter: "none" };
  const stateListeners = new Set();

  function emitCameraState(stateKey = null, summaryLabel = null) {
    const active = Boolean(stream && video.readyState >= 2 && video.videoWidth > 0);
    const payload = {
      active,
      available: lastDeviceList.length > 1 || active,
      authorized: cameraAuthorized || active,
      stateKey: stateKey || (active ? "active" : (lastError ? "error" : "off")),
      summary: summaryLabel || (active ? "Activa" : (lastError?.summary || "Apagada")),
      deviceLabel: activeDeviceLabel,
      deviceId: select?.value || "",
      width: video.videoWidth || 0,
      height: video.videoHeight || 0,
      lastFrameAt,
      gestureProfile: gestureLightProfile,
      error: lastError,
      devices: lastDeviceList.slice(),
    };
    for (const fn of stateListeners) {
      try { fn(payload); } catch {}
    }
  }

  const sample = document.createElement("canvas");
  sample.width = 48;
  sample.height = 36;
  const pixels = sample.getContext("2d", { willReadFrequently: true });

  function updateIndicators(stateKey, summaryLabel, detailText) {
    if (el("camera-summary")) el("camera-summary").textContent = summaryLabel;
    const pill = el("pill-camera");
    const pillTxt = el("pill-camera-text");
    if (pill && pillTxt) {
      pill.dataset.status = stateKey;
      pillTxt.textContent = stateKey === "active" ? "Cámara · Activa" : `Cámara · ${summaryLabel}`;
      pill.title = detailText || summaryLabel;
    }
    const dockBtn = document.querySelector('[data-sheet="camera"]');
    if (dockBtn) {
      dockBtn.classList.toggle("cam-active", stateKey === "active");
      dockBtn.classList.toggle("cam-error", stateKey === "error");
    }
    emitCameraState(stateKey, summaryLabel);
  }

  function stopTracking() {
    clearInterval(timer);
    timer = 0;
    last = null;
    if (el("track-marker")) el("track-marker").hidden = true;
    if (el("tracking-status")) {
      el("tracking-status").textContent = el("track")?.checked
        ? "Seguimiento en espera de vídeo."
        : "Seguimiento local desactivado.";
    }
  }

  function track() {
    const camSheet = el("sheet-camera") || el("panel-camera");
    if (!stream || video.readyState < 2 || !video.videoWidth || !pixels || document.hidden || (camSheet && camSheet.hidden)) {
      last = null;
      if (el("track-marker")) el("track-marker").hidden = true;
      return;
    }
    pixels.drawImage(video, 0, 0, 48, 36);
    const rgba = pixels.getImageData(0, 0, 48, 36).data;
    const gray = new Uint8Array(48 * 36);
    let weight = 0, xWeighted = 0, yWeighted = 0, changed = 0;
    for (let i = 0; i < gray.length; i++) {
      gray[i] = (rgba[i * 4] + 2 * rgba[i * 4 + 1] + rgba[i * 4 + 2]) >> 2;
      const delta = last ? Math.abs(gray[i] - last[i]) : 0;
      if (delta > 25) {
        weight += delta;
        xWeighted += ((i % 48) + 0.5) * delta;
        yWeighted += (Math.floor(i / 48) + 0.5) * delta;
        changed++;
      }
    }
    last = gray;
    const visible = changed > 7 && changed < gray.length * 0.55;
    const marker = el("track-marker");
    if (!marker) return;
    marker.hidden = !visible;
    if (!visible) return;
    const scale = Math.min(video.clientWidth / video.videoWidth, video.clientHeight / video.videoHeight);
    const w = video.videoWidth * scale;
    const h = video.videoHeight * scale;
    marker.style.left = (video.clientWidth - w) / 2 + (w * xWeighted) / (48 * weight) + "px";
    marker.style.top = (video.clientHeight - h) / 2 + (h * yWeighted) / (36 * weight) + "px";
  }

  function startTracking() {
    stopTracking();
    if (stream && el("track")?.checked) {
      el("tracking-status").textContent = "Movimiento entre fotogramas · cálculo local.";
      timer = setInterval(track, 200);
    }
  }

  function off(message = "Apagada", errorSpec = null) {
    access++;
    if (stream) {
      for (const t of stream.getTracks()) {
        t.onended = null;
        t.stop();
      }
    }
    stream = null;
    activeDeviceLabel = "";
    lastError = errorSpec;
    video.srcObject = null;
    video.hidden = true;
    if (el("viewfinder")) el("viewfinder").hidden = false;
    el("cam-state").textContent = errorSpec ? `${errorSpec.message} ${errorSpec.action}` : message;
    el("capture").disabled = true;
    el("cam").textContent = "Encender cámara";
    stopTracking();
    if (errorSpec) {
      updateIndicators("error", errorSpec.summary, `${errorSpec.message} ${errorSpec.action}`);
    } else if (message.includes("Abriendo")) {
      updateIndicators("opening", "Abriendo…", message);
    } else {
      updateIndicators("off", "Apagada", "Cámara apagada. Pulsa «Cámara» para encenderla.");
    }
  }

  async function enumerate(report = false) {
    if (!devices?.enumerateDevices) {
      off("Este navegador no ofrece acceso a cámaras.", {
        code: "Unsupported",
        summary: "Sin soporte",
        message: "Este navegador no ofrece acceso a cámaras.",
        action: "Abre SERAPH en Chrome o Edge en http://127.0.0.1:8765.",
      });
      el("cam").disabled = true;
      return;
    }
    const version = ++enumeration;
    try {
      const found = (await devices.enumerateDevices()).filter((d) => d.kind === "videoinput");
      if (version !== enumeration) return;
      const chosen = select.value;
      const track = stream?.getVideoTracks()[0];
      const trackId = track?.getSettings?.().deviceId;
      if (track?.label) activeDeviceLabel = track.label;
      const options = [new Option("Cámara predeterminada", "")];
      lastDeviceList = [{ deviceId: "", label: "Cámara predeterminada" }];
      found.forEach((device, index) => {
        if (device.deviceId) {
          const lbl = device.label || "Cámara " + (index + 1);
          options.push(new Option(lbl, device.deviceId));
          lastDeviceList.push({ deviceId: device.deviceId, label: lbl });
        }
      });
      select.replaceChildren(...options);
      if (options.some((o) => o.value === chosen)) select.value = chosen;
      if (trackId && options.some((o) => o.value === trackId)) select.value = trackId;
      emitCameraState();
      if (stream && trackId && found.some((d) => d.deviceId) && !found.some((d) => d.deviceId === trackId)) {
        off("La cámara se desconectó.", {
          code: "Disconnected",
          summary: "Desconectada",
          message: "La cámara se desconectó mientras estaba en uso.",
          action: "Reconecta el cable USB, pulsa «Buscar» y luego «Encender cámara».",
        });
      } else if (report && !stream && !opening) {
        if (found.length) {
          el("cam-state").textContent = `${found.length} cámara(s) disponible(s) · apagada`;
        } else {
          el("cam-state").textContent = "Sin cámaras visibles. Conecta una cámara o revisa los permisos.";
        }
      }
    } catch {
      if (report && !stream) el("cam-state").textContent = "No se pudo consultar la lista de cámaras. Revisa los permisos del navegador.";
    }
  }

  async function open() {
    if (opening) return false;
    const started = performance.now();
    opening = true;
    el("cam").disabled = select.disabled = true;
    off("Abriendo cámara…");
    const version = access;
    try {
      const constraints = gestureLightProfile
        ? { width: { ideal: 640 }, height: { ideal: 480 }, frameRate: { ideal: 24, max: 30 } }
        : { width: { ideal: 1280 }, height: { ideal: 720 } };
      if (select.value) constraints.deviceId = { exact: select.value };
      const acquired = await devices.getUserMedia({ audio: false, video: constraints });
      if (version !== access) {
        acquired.getTracks().forEach((t) => t.stop());
        return false;
      }
      stream = acquired;
      video.srcObject = stream;
      const vTrack = stream.getVideoTracks()[0];
      activeDeviceLabel = vTrack?.label || "Cámara activa";
      vTrack.onended = () => {
        off("La cámara se desconectó.", {
          code: "Disconnected",
          summary: "Desconectada",
          message: "La cámara se desconectó.",
          action: "Reconecta la cámara y pulsa «Encender cámara».",
        });
        void enumerate();
      };
      await video.play();
      // Esperar brevemente hasta que llegue al menos un fotograma real con dimensiones válidas
      for (let i = 0; i < 20 && (!video.videoWidth || video.readyState < 2); i++) {
        await new Promise((r) => setTimeout(r, 50));
      }
      if (version !== access) return false;
      if (!video.videoWidth || !video.videoHeight) {
        throw new DOMException("La cámara se abrió pero no entregó ningún fotograma de vídeo.", "NotReadableError");
      }
      lastError = null;
      cameraAuthorized = true;
      video.hidden = false;
      if (el("viewfinder")) el("viewfinder").hidden = true;
      el("cam-state").textContent = `Activa · ${activeDeviceLabel} (${video.videoWidth}×${video.videoHeight})`;
      el("cam").textContent = "Apagar cámara";
      updateIndicators("active", "Activa", `Cámara activa: ${activeDeviceLabel} (${video.videoWidth}×${video.videoHeight})`);
      el("capture").disabled = taking;
      startTracking();
      deviceMetric("apertura_camara", started);
      await enumerate();
      return true;
    } catch (error) {
      if (version === access) {
        deviceMetric("apertura_camara", started, error);
        const spec = describeCameraError(error);
        off(spec.message, spec);
        await enumerate();
      }
      return false;
    } finally {
      opening = false;
      el("cam").disabled = select.disabled = false;
    }
  }

  async function captureFreshFrame() {
    if (!stream || video.readyState < 2 || !video.videoWidth || !video.videoHeight) {
      const opened = await open();
      if (!opened || !stream || video.readyState < 2 || !video.videoWidth) {
        const err = lastError || {
          code: "CameraOff",
          summary: "Apagada",
          message: "La cámara no está activa en este momento.",
          action: "Abre el panel «Cámara» en la barra inferior y pulsa «Encender cámara».",
        };
        return { ok: false, ...err };
      }
      // Dar 150 ms tras apertura para que el auto-exposición estabilice el primer fotograma real
      await new Promise((r) => setTimeout(r, 150));
    }

    const started = performance.now();
    const frame = document.createElement("canvas");
    const scale = Math.min(1, edge / Math.max(video.videoWidth, video.videoHeight));
    frame.width = Math.max(1, Math.round(video.videoWidth * scale));
    frame.height = Math.max(1, Math.round(video.videoHeight * scale));
    const ctx2d = frame.getContext("2d", { willReadFrequently: true });
    ctx2d.drawImage(video, 0, 0, frame.width, frame.height);

    // Comprobar que el fotograma no esté completamente negro o sin señal
    const probeW = 32, probeH = 24;
    const pCanvas = document.createElement("canvas");
    pCanvas.width = probeW;
    pCanvas.height = probeH;
    const pCtx = pCanvas.getContext("2d", { willReadFrequently: true });
    pCtx.drawImage(frame, 0, 0, probeW, probeH);
    const data = pCtx.getImageData(0, 0, probeW, probeH).data;
    let sum = 0, sumSq = 0;
    const totalPx = probeW * probeH;
    for (let i = 0; i < totalPx; i++) {
      const y = (data[i * 4] + 2 * data[i * 4 + 1] + data[i * 4 + 2]) * 0.25;
      sum += y;
      sumSq += y * y;
    }
    const mean = sum / totalPx;
    const std = Math.sqrt(Math.max(0, sumSq / totalPx - mean * mean));
    if (mean < 4 && std < 2) {
      return {
        ok: false,
        code: "InvalidFrame",
        summary: "Imagen negra",
        message: "La cámara está abierta, pero la imagen capturada salió completamente negra.",
        action: "Revisa si tiene tapa física, mejora la iluminación o selecciona otra cámara en el panel «Cámara».",
      };
    }

    const blob = await new Promise((resolve) => frame.toBlob(resolve, "image/jpeg", 0.86));
    if (!blob || blob.size < 256) {
      return {
        ok: false,
        code: "InvalidFrame",
        summary: "Sin imagen",
        message: "No se pudo codificar una captura JPEG válida desde la cámara.",
        action: "Vuelve a encender la cámara o prueba con otro dispositivo en la lista.",
      };
    }
    deviceMetric("captura_navegador", started);
    lastFrameAt = Date.now() / 1000;
    emitCameraState();
    return {
      ok: true,
      blob,
      width: frame.width,
      height: frame.height,
      deviceLabel: activeDeviceLabel,
      capturedAt: Date.now(),
    };
  }

  async function analyzeLiveQuestion(question, { speak = true } = {}) {
    if (taking) {
      return { ok: false, code: "Busy", message: "Ya estoy analizando una captura.", action: "Espera un segundo y vuelve a preguntar." };
    }
    taking = true;
    el("capture").disabled = true;
    const panel = el("vision");
    if (panel) {
      panel.hidden = false;
      panel.textContent = "Capturando fotograma actual y analizando…";
    }
    try {
      const snap = await captureFreshFrame();
      if (!snap.ok) {
        const fullErr = `${snap.message} ${snap.action}`;
        if (panel) panel.textContent = fullErr;
        return { ok: false, ...snap, fullMessage: fullErr };
      }
      const form = new FormData();
      form.set("image", snap.blob, `captura_${snap.capturedAt}.jpg`);
      form.set("question", (question || "¿Qué ves ahora?").trim());
      form.set("speak", speak ? "true" : "false");
      const response = await fetch("/api/vision", { method: "POST", body: form, cache: "no-store" });
      const result = await response.json();
      if (!response.ok) {
        const detail = typeof result.detail === "string" ? result.detail : "Falló el análisis visual en el servidor.";
        throw Error(detail);
      }
      if (panel) {
        panel.replaceChildren();
        render(panel, result);
      }
      if (onVisionResult) onVisionResult(result, snap);
      return { ok: true, result, snap };
    } catch (error) {
      const msg = error?.message || "No se pudo completar el análisis visual.";
      if (panel) panel.textContent = "Error visual: " + msg;
      return {
        ok: false,
        code: "VisionApiError",
        message: msg,
        action: "Revisa que el servidor y la clave de Gemini estén activos e inténtalo de nuevo.",
        fullMessage: `${msg} Revisa que el servidor y la clave de Gemini estén activos e inténtalo de nuevo.`,
      };
    } finally {
      taking = false;
      el("capture").disabled = !stream;
    }
  }

  el("cam").onclick = () => {
    if (stream) off();
    else void open();
  };
  select.onchange = () => {
    if (stream) void open();
  };
  el("refresh-cameras").onclick = () => void enumerate(true);
  devices?.addEventListener("devicechange", () => void enumerate(true));
  el("track").onchange = startTracking;
  el("photo-form").onsubmit = async (e) => {
    e.preventDefault();
    const q = el("visual-question").value.trim() || "¿Qué ves ahora?";
    const speak = Boolean(el("read")?.checked);
    await analyzeLiveQuestion(q, { speak });
  };

  // Privacidad (Sección 1): la cámara NUNCA se enciende sin autorización explícita del usuario;
  // al cargar solo enumeramos dispositivos disponibles y permanecemos apagados hasta que el usuario lo autorice.
  void enumerate(true);
  updateIndicators("off", "Apagada", "Cámara apagada. Pulsa «Cámara» para autorizar y encenderla.");
  window.addEventListener("pagehide", () => off());

  async function setGestureProfile(enabled) {
    const next = Boolean(enabled);
    if (next === gestureLightProfile) return;
    gestureLightProfile = next;
    const vTrack = stream?.getVideoTracks?.()[0];
    if (vTrack && typeof vTrack.applyConstraints === "function") {
      try {
        await vTrack.applyConstraints(
          next
            ? { width: { ideal: 640 }, height: { ideal: 480 }, frameRate: { ideal: 24, max: 30 } }
            : { width: { ideal: 1280 }, height: { ideal: 720 } }
        );
        // Esperar brevemente para reflejar la nueva resolución en las propiedades del vídeo
        await new Promise((r) => setTimeout(r, 80));
        if (video.videoWidth && video.videoHeight) {
          el("cam-state").textContent = `Activa · ${activeDeviceLabel} (${video.videoWidth}×${video.videoHeight})`;
          updateIndicators("active", "Activa", `Cámara activa: ${activeDeviceLabel} (${video.videoWidth}×${video.videoHeight})`);
        }
      } catch {
        // Si el driver no soporta applyConstraints en caliente, mantenemos el flujo único sin romperlo
      }
    }
    emitCameraState();
  }

  async function selectDevice(deviceId) {
    if (!select) return false;
    const target = String(deviceId || "");
    if (Array.from(select.options).some((o) => o.value === target)) {
      select.value = target;
    }
    if (stream) {
      return await open();
    }
    emitCameraState();
    return false;
  }

  function sampleLighting() {
    if (!stream || video.readyState < 2 || !video.videoWidth || !pixels) {
      return { ...lastLightingInfo };
    }
    try {
      pixels.drawImage(video, 0, 0, 48, 36);
      const rgba = pixels.getImageData(0, 0, 48, 36).data;
      const total = 48 * 36;
      let sum = 0;
      let sumSq = 0;
      for (let i = 0; i < total; i++) {
        const l = (rgba[i * 4] + 2 * rgba[i * 4 + 1] + rgba[i * 4 + 2]) * 0.25;
        sum += l;
        sumSq += l * l;
      }
      const luma = sum / total;
      const contrast = Math.sqrt(Math.max(0, sumSq / total - luma * luma));
      let lightingProfile = "normal";
      let softwareFilter = "none";
      if (luma < 68) {
        lightingProfile = "low";
        if (autoEnhanceLighting) softwareFilter = "contrast(1.18) brightness(1.12)";
      } else if (luma > 188 || (luma > 160 && contrast > 68)) {
        lightingProfile = "bright_ring";
        if (autoEnhanceLighting) softwareFilter = "contrast(1.06) brightness(0.94)";
      } else if (contrast < 24 && autoEnhanceLighting) {
        softwareFilter = "contrast(1.12)";
      }
      lastLightingInfo = {
        luma: Number(luma.toFixed(1)),
        contrast: Number(contrast.toFixed(1)),
        lightingProfile,
        hwAssisted: lastLightingInfo.hwAssisted,
        softwareFilter,
      };
    } catch {}
    return { ...lastLightingInfo };
  }

  async function applyLightingAssist(enable = true) {
    autoEnhanceLighting = Boolean(enable);
    const vTrack = stream?.getVideoTracks?.()[0];
    let hwAssisted = false;
    if (vTrack && typeof vTrack.getCapabilities === "function" && typeof vTrack.applyConstraints === "function") {
      try {
        const caps = vTrack.getCapabilities() || {};
        const adv = {};
        if (caps.exposureMode && Array.isArray(caps.exposureMode) && caps.exposureMode.includes("continuous")) {
          adv.exposureMode = "continuous";
        }
        if (autoEnhanceLighting && caps.contrast && Number.isFinite(caps.contrast.max)) {
          const mid = (Number(caps.contrast.min || 0) + Number(caps.contrast.max)) * 0.5;
          adv.contrast = Math.min(Number(caps.contrast.max), mid * 1.08);
        }
        if (Object.keys(adv).length > 0) {
          await vTrack.applyConstraints({ advanced: [adv] });
          hwAssisted = true;
        }
      } catch {
        // Controlador de cámara sin exposición/contraste por hardware: usar filtro ligero opcional en canvas 320x240
      }
    }
    lastLightingInfo = { ...lastLightingInfo, hwAssisted };
    return sampleLighting();
  }

  return {
    setEdge(value) {
      if (Number.isInteger(value) && value > 0) edge = value;
    },
    isActive: () => Boolean(stream && video.readyState >= 2 && video.videoWidth > 0),
    getVideoElement: () => video,
    getDevices: () => lastDeviceList.slice(),
    getSelectedDeviceId: () => select?.value || "",
    selectDevice,
    enumerate,
    setGestureProfile,
    sampleLighting,
    applyLightingAssist,
    getLightingInfo: () => ({ ...lastLightingInfo }),
    onStateChange(listener) {
      if (typeof listener !== "function") return () => {};
      stateListeners.add(listener);
      try {
        const active = Boolean(stream && video.readyState >= 2 && video.videoWidth > 0);
        listener({
          active,
          stateKey: active ? "active" : (lastError ? "error" : "off"),
          summary: active ? "Activa" : (lastError?.summary || "Apagada"),
          deviceLabel: activeDeviceLabel,
          deviceId: select?.value || "",
          width: video.videoWidth || 0,
          height: video.videoHeight || 0,
          gestureProfile: gestureLightProfile,
          error: lastError,
          devices: lastDeviceList.slice(),
        });
      } catch {}
      return () => stateListeners.delete(listener);
    },
    getStatus: () => ({
      active: Boolean(stream && video.readyState >= 2 && video.videoWidth > 0),
      deviceLabel: activeDeviceLabel,
      width: video.videoWidth || 0,
      height: video.videoHeight || 0,
      gestureProfile: gestureLightProfile,
      error: lastError,
    }),
    open,
    off,
    captureFreshFrame,
    analyzeLiveQuestion,
  };
}
