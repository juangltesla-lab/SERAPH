/**
 * Reproductor de audio progresivo PCM16 / WAV / MP3 con:
 * - Reloj real de reproducción basado en AudioContext.currentTime (se congela en pausa y reanuda exacto)
 * - Seguimiento dinámico de duración por segmento (jamás usa el primer paquete PCM de ~100 ms como duración total)
 * - Deduplicación estricta por (turn, gen, segment_id, packet_index) para eliminar diálogos repetidos
 * - Cancelación simultánea de WebAudio y Web Speech API en interrupciones
 */
export function detectBrowserVoices() {
  if (!("speechSynthesis" in window)) return [];
  const all = window.speechSynthesis.getVoices() || [];
  return all.map((v) => ({
    name: v.name,
    lang: v.lang,
    local: v.localService,
    default: v.default,
  }));
}

export function cancelBrowserFallback() {
  try {
    if ("speechSynthesis" in window) {
      window.speechSynthesis.cancel();
    }
  } catch {}
}

export function speakBrowserFallback(text, lang = "es") {
  return new Promise((resolve, reject) => {
    const clean = String(text || "").trim();
    if (!clean) {
      resolve({ voice: "none", lang, skipped: true });
      return;
    }
    if (!("speechSynthesis" in window)) {
      reject(Error("El navegador no soporta síntesis Web Speech."));
      return;
    }
    const voices = window.speechSynthesis.getVoices() || [];
    const prefix = new RegExp("^" + (lang || "es"), "i");
    const matched = voices.find((v) => prefix.test(v.lang)) || voices.find((v) => /^es/i.test(v.lang)) || voices[0];
    if (!matched) {
      reject(Error("No hay voces instaladas en este navegador/dispositivo."));
      return;
    }
    window.speechSynthesis.cancel();
    const utt = new SpeechSynthesisUtterance(clean);
    utt.voice = matched;
    utt.lang = matched.lang || (lang === "en" ? "en-US" : lang === "fr" ? "fr-FR" : "es-ES");
    utt.onend = () => resolve({ voice: matched.name, lang: matched.lang });
    utt.onerror = () => reject(Error("Falló la reproducción con la voz del navegador."));
    window.speechSynthesis.speak(utt);
  });
}

export function player({ gainValue, start, end, failure, drained, autoDuckEnabled = false }) {
  let ctx, gain, meter, samples, chain = Promise.resolve(), epoch = 0, count = 0, cursor = 0, current = null;
  let paused = false;
  let listeningHold = false;

  // Pausa reversible: conservar el reloj, nodos que ya suenan y paquetes futuros.
  async function holdForSpeech(hold) {
    if (hold) {
      if (!ctx || paused || !count || listeningHold) return;
      listeningHold = true;
      try { await ctx.suspend(); } catch { listeningHold = false; }
    } else if (listeningHold) {
      listeningHold = false;
      if (!paused && ctx?.state === "suspended") await ctx.resume();
    }
  }
  let ducked = false;
  let duckEnabled = Boolean(autoDuckEnabled);
  let duckRestoreTimer = null;
  let activeTurn = "";
  let activeGen = -1;
  let turnAudioComplete = false;
  let lastPlaybackEndedAt = 0;
  const sources = new Map();
  const completedSegments = new Set();
  const seenPacketKeys = new Set();
  const segmentProviders = new Map();
  // Metadatos temporales reales por segmento en AudioContext.currentTime
  const segmentMeta = new Map();

  async function ensureContext() {
    if (!ctx || ctx.state === "closed") {
      ctx = new AudioContext();
      gain = ctx.createGain();
      meter = ctx.createAnalyser();
      meter.fftSize = 256;
      samples = new Float32Array(meter.fftSize);
      gain.connect(meter);
      meter.connect(ctx.destination);
      volume();
    }
    if (ctx.state === "suspended" && !paused && !listeningHold) {
      await ctx.resume();
    }
    if (!paused && !listeningHold && ctx.state !== "running") {
      const err = new Error("El navegador bloqueó la reproducción automática hasta que interactúes con la pantalla.");
      err.playbackReason = "autoplay_blocked";
      throw err;
    }
  }

  async function unlock() {
    paused = false;
    await ensureContext();
  }

  function clearDuckTimer() {
    if (duckRestoreTimer) {
      clearTimeout(duckRestoreTimer);
      duckRestoreTimer = null;
    }
  }

  function applyGainImmediate(target, rampSec = 0.02) {
    if (!gain || !ctx) return;
    const clamped = Math.max(0, Math.min(1, Number(target) || 0));
    try {
      gain.gain.cancelScheduledValues?.(ctx.currentTime);
      gain.gain.setTargetAtTime(clamped, ctx.currentTime, Math.max(0.008, rampSec));
    } catch {
      gain.gain.value = clamped;
    }
  }

  function volume() {
    if (!duckEnabled) ducked = false;
    const base = Math.max(0, Math.min(1, Number(gainValue()) || 0));
    const target = base * (ducked && duckEnabled ? 0.25 : 1.0);
    applyGainImmediate(target, 0.02);
    return { configuredVolume: base, effectiveGain: target, ducked: Boolean(ducked && duckEnabled), autoDuckEnabled: duckEnabled, scope: "seraph_app" };
  }

  function setAutoDuckEnabled(enabled) {
    duckEnabled = Boolean(enabled);
    if (!duckEnabled && ducked) {
      unduck(80);
    }
    return duckEnabled;
  }

  function duck(factor = 0.25, rampMs = 55, { maxHoldMs = 1800 } = {}) {
    // Deshabilitado por defecto: jamás atenúa automáticamente por detecciones acústicas no confirmadas
    if (!duckEnabled) return false;
    ducked = true;
    clearDuckTimer();
    const base = Math.max(0, Math.min(1, Number(gainValue()) || 0));
    const target = Math.max(0, base * Math.max(0.1, Math.min(0.75, Number(factor) || 0.25)));
    applyGainImmediate(target, Math.max(0.01, rampMs / 3000));
    if (maxHoldMs > 0) {
      duckRestoreTimer = setTimeout(() => {
        duckRestoreTimer = null;
        if (ducked) unduck(120);
      }, maxHoldMs);
    }
    return true;
  }

  function unduck(rampMs = 120) {
    clearDuckTimer();
    const wasDucked = ducked;
    ducked = false;
    const base = Math.max(0, Math.min(1, Number(gainValue()) || 0));
    if (wasDucked || (gain && ctx && Math.abs((gain.gain.value ?? base) - base) > 0.015)) {
      applyGainImmediate(base, Math.max(0.015, rampMs / 3000));
    }
    return true;
  }

  function getAudioState() {
    const base = Math.max(0, Math.min(1, Number(gainValue()) || 0));
    return {
      configuredVolume: Number(base.toFixed(3)),
      effectiveGain: Number((gain ? gain.gain.value : base).toFixed(3)),
      muted: base <= 0.0001,
      ducked: Boolean(ducked && duckEnabled),
      autoDuckEnabled: duckEnabled,
      scope: "seraph_app",
    };
  }

  function amplitude() {
    if (!current || !meter || paused) return 0;
    meter.getFloatTimeDomainData(samples);
    let sum = 0;
    for (const sample of samples) sum += sample * sample;
    return Math.min(1, Math.sqrt(sum / samples.length) * 3.2);
  }

  async function togglePause() {
    if (!ctx) return false;
    if (ctx.state === "running") {
      await ctx.suspend();
      paused = true;
      return true;
    }
    if (ctx.state === "suspended") {
      paused = false;
      await ctx.resume();
      return false;
    }
    return false;
  }

  function stop() {
    listeningHold = false;
    epoch++;
    chain = Promise.resolve();
    count = 0;
    cursor = 0;
    paused = false;
    clearDuckTimer();
    ducked = false;
    // Restaurar SIEMPRE la ganancia configurada al detener para impedir que AudioContext quede atenuado
    volume();
    activeTurn = "";
    activeGen = -1;
    turnAudioComplete = false;
    lastPlaybackEndedAt = performance.now();
    cancelBrowserFallback();
    if (current) end("cancelado", current);
    current = null;
    completedSegments.clear();
    seenPacketKeys.clear();
    segmentProviders.clear();
    segmentMeta.clear();
    for (const [source, timer] of sources) {
      clearTimeout(timer);
      source.onended = null;
      try { source.stop(); } catch {}
      source.disconnect();
    }
    sources.clear();
  }

  function markSegmentComplete(segmentId) {
    if (!segmentId) return;
    const meta = segmentMeta.get(segmentId);
    if (meta) {
      meta.isComplete = true;
      if (meta.totalDuration > 0.15) {
        meta.syncMode = meta.wordTimestamps ? "word_timestamps" : "audio_clock_exact_duration";
      }
      // Si ya no quedan paquetes en vuelo de este segmento, ahora sí puede cerrarse con seguridad
      if (count === 0) {
        completedSegments.add(segmentId);
      }
    }
  }

  function markTurnAudioComplete() {
    turnAudioComplete = true;
    if (count === 0) {
      if (current?.segment_id) {
        completedSegments.add(current.segment_id);
        end("fin", current);
      }
      current = null;
      lastPlaybackEndedAt = performance.now();
      drained();
    }
  }

  function recentlyPlayed(tailMs = 400) {
    if (count > 0 && !paused) return true;
    return lastPlaybackEndedAt > 0 && (performance.now() - lastPlaybackEndedAt) < tailMs;
  }

  function getPlaybackClock() {
    if (!current || !ctx) {
      return {
        active: false,
        paused,
        segmentId: "",
        elapsed_s: 0,
        known_duration_s: 0,
        estimated_duration_s: 0,
        effective_duration_s: 0,
        sync_mode: "segment_estimated",
        word_timestamps: null,
        text: "",
      };
    }
    const segKey = current.segment_id || current.step_id || "";
    const meta = segmentMeta.get(segKey);
    const now = ctx.currentTime;
    const startTime = meta ? meta.startTime : now;
    const elapsed = Math.max(0, now - startTime);
    const knownDur = meta ? meta.totalDuration : 0;
    const estDur = meta ? meta.estimatedDuration : (Number(current.estimated_duration_s) || 2.5);
    let effectiveDur;
    let syncMode = meta?.syncMode || current.sync_mode || "segment_estimated";
    if (meta?.wordTimestamps && meta.wordTimestamps.length) {
      syncMode = "word_timestamps";
      const lastWord = meta.wordTimestamps[meta.wordTimestamps.length - 1];
      effectiveDur = Math.max(knownDur, Number(lastWord.end_s || lastWord.end || estDur));
    } else if (meta?.encoding === "file" || meta?.isComplete) {
      effectiveDur = Math.max(0.25, knownDur || estDur);
      syncMode = "audio_clock_exact_duration";
    } else {
      // Streaming PCM (Fish Audio): usar el máximo entre duración acumulada real y duración estimada de la frase completa
      // Jamás usar la duración de un único chunk PCM de ~100 ms como duración de la frase.
      effectiveDur = Math.max(estDur, knownDur, 0.8);
      syncMode = "segment_estimated";
    }
    return {
      active: true,
      paused,
      segmentId: segKey,
      turn: current.turn || activeTurn,
      gen: current.gen ?? activeGen,
      elapsed_s: elapsed,
      known_duration_s: knownDur,
      estimated_duration_s: estDur,
      effective_duration_s: effectiveDur,
      sync_mode: syncMode,
      word_timestamps: meta?.wordTimestamps || null,
      text: meta?.text || current.segment_text || "",
    };
  }

  async function decodePacket(packet) {
    const bytes = Uint8Array.from(atob(packet.data), (c) => c.charCodeAt(0));
    if (packet.encoding === "pcm16") {
      const view = new DataView(bytes.buffer);
      const buffer = ctx.createBuffer(1, bytes.length / 2, packet.sample_rate || 24000);
      const data = buffer.getChannelData(0);
      for (let i = 0; i < data.length; i++) data[i] = view.getInt16(i * 2, true) / 32768;
      return buffer;
    }
    try {
      return await ctx.decodeAudioData(bytes.buffer.slice(0));
    } catch (e) {
      const err = new Error("Error de reproducción: el navegador no pudo decodificar el audio recibido.");
      err.playbackReason = "decode_error";
      throw err;
    }
  }

  function enqueue(packet) {
    if (!packet || !packet.data) return;
    // Correlación estricta (turn, gen, segment_id, packet_index) para impedir duplicados en reintentos/conmutación
    const pktGen = typeof packet.gen === "number" ? packet.gen : -1;
    if (activeGen >= 0 && pktGen >= 0 && pktGen < activeGen) {
      return;
    }
    // Si llega audio de una generación NUEVA mientras aún suenan nodos viejos (o un playSample previo),
    // cancelar los nodos obsoletos para garantizar que JAMÁS hablen dos voces simultáneamente.
    if ((pktGen > activeGen && activeGen >= 0 && sources.size > 0) || (current?.step_id === "sample" && sources.size > 0)) {
      stop();
    }
    if (pktGen > activeGen) {
      activeGen = pktGen;
      turnAudioComplete = false;
    }
    if (packet.turn && packet.turn !== activeTurn) {
      activeTurn = packet.turn;
      turnAudioComplete = false;
    }
    const segId = packet.segment_id || packet.step_id || "";
    const pktIdx = packet.packet_index ?? (packet.encoding === "file" ? 1 : -1);
    if (segId) {
      // Si el segmento ya terminó de reproducirse en esta época, jamás volver a encolarlo (ni file ni pcm16)
      if (completedSegments.has(segId)) {
        return;
      }
      // Evitar mezclar paquetes de dos proveedores distintos para el mismo segment_id
      const prov = packet.provider || "";
      const prevProv = segmentProviders.get(segId);
      if (prevProv && prov && prevProv !== prov) {
        return;
      }
      if (prov && !prevProv) segmentProviders.set(segId, prov);
      // Deduplicar paquete exacto (segId + packet_index)
      if (pktIdx >= 0) {
        const pktKey = `${pktGen}:${segId}:${pktIdx}`;
        if (seenPacketKeys.has(pktKey)) {
          return;
        }
        seenPacketKeys.add(pktKey);
      }
    }

    const token = epoch;
    count++;
    const settled = () => {
      if (token === epoch && --count === 0) {
        lastPlaybackEndedAt = performance.now();
        const curKey = current?.segment_id || current?.step_id || "";
        const curMeta = curKey ? segmentMeta.get(curKey) : null;
        // REGLA CRÍTICA DE STREAMING PCM:
        // Jamás marcar un segmento streaming como completado solo porque un chunk de 100 ms terminó antes de llegar el siguiente.
        // Solo cerramos `completedSegments` si el servidor confirmó `audio_segment_complete` (meta.isComplete) o `encoding === "file"`.
        if (curKey && curMeta?.isComplete) {
          completedSegments.add(curKey);
          if (current) end("fin", current);
          current = null;
        } else if (turnAudioComplete) {
          if (curKey) completedSegments.add(curKey);
          if (current) end("fin", current);
          current = null;
        }
        // Solo avisar fin de turno si el servidor ya terminó de enviar el audio del turno (`turnAudioComplete`)
        if (turnAudioComplete) {
          drained();
        }
      }
    };
    chain = chain.then(async () => {
      if (token !== epoch) return;
      await ensureContext();
      if (token !== epoch) return;
      // Asegurar ganancia exacta configurada al iniciar reproducción de cada segmento
      if (!duckEnabled || !ducked) volume();
      const buffer = await decodePacket(packet);
      if (token !== epoch) return;
      const source = ctx.createBufferSource();
      source.buffer = buffer;
      source.connect(gain);
      // Pequeño colchón anti-jitter (45 ms) para evitar microcortes en streaming PCM16 de Fish Audio
      const when = Math.max(ctx.currentTime + 0.045, cursor);
      cursor = when + buffer.duration;

      const segKey = packet.segment_id || packet.step_id || "";
      let meta = segmentMeta.get(segKey);
      const isFirstOfSegment = !meta;
      if (!meta) {
        const estDur = Number(packet.estimated_duration_s) || Math.max(0.8, ((packet.segment_text || "").length) / 14.0);
        meta = {
          startTime: when,
          scheduledEndTime: when + buffer.duration,
          totalDuration: buffer.duration,
          estimatedDuration: estDur,
          encoding: packet.encoding || "file",
          isComplete: packet.encoding === "file",
          syncMode: packet.word_timestamps
            ? "word_timestamps"
            : (packet.encoding === "file" ? "audio_clock_exact_duration" : "segment_estimated"),
          wordTimestamps: Array.isArray(packet.word_timestamps) ? packet.word_timestamps : null,
          text: packet.segment_text || "",
        };
        segmentMeta.set(segKey, meta);
      } else {
        meta.totalDuration += buffer.duration;
        meta.scheduledEndTime = Math.max(meta.scheduledEndTime, when + buffer.duration);
      }

      const fireStartIfNeeded = () => {
        if (token !== epoch) return;
        const curKey = current ? (current.segment_id || current.step_id) : null;
        if (curKey !== segKey) {
          if (current) {
            if (current.segment_id) completedSegments.add(current.segment_id);
            end("fin", current);
          }
          current = packet;
          const mNow = segmentMeta.get(segKey);
          const effectiveDur = mNow?.encoding === "file"
            ? Number(mNow.totalDuration.toFixed(2))
            : Number(Math.max(mNow?.estimatedDuration || 0.8, mNow?.totalDuration || 0).toFixed(2));
          start({
            ...packet,
            duration_s: mNow?.encoding === "file" ? Number(buffer.duration.toFixed(2)) : effectiveDur,
            effective_duration_s: effectiveDur,
            sync_mode: mNow?.syncMode || packet.sync_mode || "segment_estimated",
          });
        } else {
          current = packet;
        }
      };

      const delayMs = Math.max(0, (when - ctx.currentTime) * 1000);
      const timer = setTimeout(fireStartIfNeeded, delayMs);
      sources.set(source, timer);
      source.onended = () => {
        clearTimeout(timer);
        sources.delete(source);
        source.disconnect();
        if (count === 1 && token === epoch && current) {
          const ck = current.segment_id || current.step_id || "";
          const cm = ck ? segmentMeta.get(ck) : null;
          // Jamás agregar `ck` a `completedSegments` mientras sigan llegando paquetes PCM del mismo segmento
          if (cm?.isComplete || turnAudioComplete) {
            if (ck) completedSegments.add(ck);
            end("fin", current);
          }
        }
        settled();
      };
      source.start(when);
      // Si es el primer paquete del segmento y arranca prácticamente de inmediato, disparar start sin espera
      if (isFirstOfSegment && delayMs <= 30 && !paused) {
        clearTimeout(timer);
        fireStartIfNeeded();
      }
    }).catch((err) => {
      if (token === epoch) {
        failure({
          phase: "playback",
          reason: err?.playbackReason || "audio_device",
          message: err?.message || "Error de reproducción de audio en el navegador.",
        });
        settled();
      }
    });
  }

  async function playSample(sample) {
    stop();
    const token = epoch;
    await ensureContext();
    if (token !== epoch) return;
    const buffer = await decodePacket(sample);
    if (token !== epoch) return;
    const source = ctx.createBufferSource();
    source.buffer = buffer;
    source.connect(gain);
    count++;
    current = { step_id: "sample", segment_id: "sample", provider: sample.provider };
    segmentMeta.set("sample", {
      startTime: ctx.currentTime,
      scheduledEndTime: ctx.currentTime + buffer.duration,
      totalDuration: buffer.duration,
      estimatedDuration: buffer.duration,
      encoding: "file",
      isComplete: true,
      syncMode: "audio_clock_exact_duration",
      wordTimestamps: null,
      text: "",
    });
    sources.set(source, null);
    start(current);
    return new Promise((resolve) => {
      source.onended = () => {
        sources.delete(source);
        try { source.disconnect(); } catch {}
        if (token === epoch) {
          count = Math.max(0, count - 1);
          lastPlaybackEndedAt = performance.now();
          current = null;
          segmentMeta.delete("sample");
          end("fin", { step_id: "sample" });
          if (count === 0) drained();
        }
        resolve();
      };
      source.start();
    });
  }

  return {
    unlock,
    enqueue,
    markSegmentComplete,
    markTurnAudioComplete,
    recentlyPlayed,
    getPlaybackClock,
    playSample,
    togglePause,
    holdForSpeech,
    stop,
    volume,
    duck,
    unduck,
    setAutoDuckEnabled,
    getAudioState,
    isDucked: () => Boolean(ducked && duckEnabled),
    isAutoDuckEnabled: () => duckEnabled,
    amplitude,
    pending: () => count,
    isPaused: () => paused,
    getCompletedSegments: () => Array.from(completedSegments),
  };
}
