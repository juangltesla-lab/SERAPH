"""Filtrado acústico ambiental local (DSP NumPy) e integridad acumulativa de transcripciones extensas.

Responsabilidades (Secciones 3 y 4):
- Distinguir localmente (< 5 ms, sin dependencias externas pesadas):
    * HUMAN_SPEECH (habla humana significativa)
    * BACKGROUND_NOISE (lavadora, ventilador, aire acondicionado, zumbido estacionario)
    * NONVERBAL_SOUND (tos, bostezo, respiración, golpe, clic, sonido breve)
    * SILENCE
- Reducción ligera de ruido estacionario (sustracción espectral suavizada) antes del STT.
- Buffer acumulativo de transcripción con IDs de segmento, marcas temporales y estados
  (`partial` | `finalized` | `confirmed`), soportando dictados científicos de 60–180 s
  sin truncar ni sobrescribir fragmentos anteriores.
- Segmentación inteligente por pausas de baja energía + fusión sin duplicados en fronteras.
- Detección de incertidumbre sobre ecuaciones para solicitar solo la aclaración puntual.
"""
from __future__ import annotations

import math
import re
import time
from dataclasses import asdict, dataclass, field
from typing import Any

import numpy as np

SAMPLE_RATE = 16000
BYTES_PER_SAMPLE = 2
FRAME_SAMPLES = 512  # 32 ms @ 16 kHz


@dataclass
class AudioClassification:
    category: str  # HUMAN_SPEECH | BACKGROUND_NOISE | NONVERBAL_SOUND | SILENCE
    is_speech: bool
    confidence: float
    duration_s: float
    voiced_s: float
    rms: float
    peak: float
    snr_db: float
    speech_band_ratio: float
    spectral_flatness: float
    zcr: float
    modulation_cv: float
    crest_factor: float
    reason: str = ""
    sound_type: str = ""  # mouse_click | keyboard_tap | chair_squeak | yawn_or_breath | stationary_noise | human_speech | silence

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


class AdaptiveNoiseFloor:
    """Rastreador ligero del piso de ruido ambiental (ventilador, lavadora, zumbido de sala)."""

    def __init__(self, initial_rms: float = 0.004) -> None:
        self.noise_rms: float = max(0.001, float(initial_rms))
        self._frames_seen: int = 0

    def update(self, frame_rms: float, *, is_voiced: bool = False) -> float:
        r = max(0.0005, float(frame_rms))
        self._frames_seen += 1
        if not is_voiced:
            alpha = 0.14 if self._frames_seen < 30 else 0.035
            self.noise_rms = (1.0 - alpha) * self.noise_rms + alpha * r
        elif r < self.noise_rms:
            self.noise_rms = 0.85 * self.noise_rms + 0.15 * r
        self.noise_rms = max(0.0012, min(0.06, self.noise_rms))
        return self.noise_rms


def classify_audio_segment(
    pcm: bytes,
    *,
    noise_floor_rms: float = 0.0035,
    vad_confidence: float | None = None,
    min_voiced_s: float = 0.24,
) -> AudioClassification:
    """Clasifica un segmento PCM16 16 kHz mono combinando energía, banda vocal, planitud,
    tasa de cruces por cero, modulación silábica y factor de cresta (no solo amplitud)."""
    n_samples = len(pcm) // BYTES_PER_SAMPLE
    duration_s = n_samples / SAMPLE_RATE if n_samples > 0 else 0.0
    if n_samples < int(SAMPLE_RATE * 0.12):
        return AudioClassification(
            category="SILENCE", is_speech=False, confidence=0.0, duration_s=round(duration_s, 3),
            voiced_s=0.0, rms=0.0, peak=0.0, snr_db=0.0, speech_band_ratio=0.0,
            spectral_flatness=1.0, zcr=0.0, modulation_cv=0.0, crest_factor=0.0,
            reason="segmento demasiado breve",
        )

    samples = np.frombuffer(pcm[: n_samples * 2], dtype="<i2").astype(np.float32) / 32768.0
    # Eliminar componente DC
    samples = samples - float(np.mean(samples))
    peak = float(np.max(np.abs(samples)))
    rms = float(np.sqrt(np.mean(samples * samples)))
    if peak < 0.012 or rms < 0.0024:
        return AudioClassification(
            category="SILENCE", is_speech=False, confidence=0.0, duration_s=round(duration_s, 3),
            voiced_s=0.0, rms=round(rms, 5), peak=round(peak, 4), snr_db=0.0,
            speech_band_ratio=0.0, spectral_flatness=1.0, zcr=0.0, modulation_cv=0.0,
            crest_factor=0.0, reason="amplitud en silencio",
        )

    crest = peak / max(rms, 1e-6)
    n_frames = max(1, n_samples // FRAME_SAMPLES)
    framed = samples[: n_frames * FRAME_SAMPLES].reshape(n_frames, FRAME_SAMPLES)
    frame_rms = np.sqrt(np.mean(framed * framed, axis=1))

    # Estimar piso de ruido local (percentil 15 de tramas) combinado con el piso adaptativo externo
    local_p15 = float(np.percentile(frame_rms, 15)) if n_frames >= 6 else noise_floor_rms
    eff_floor = max(0.0018, min(noise_floor_rms * 1.4, max(noise_floor_rms * 0.65, local_p15)))
    active_thresh = max(0.006, eff_floor * 1.95)
    active_mask = frame_rms >= active_thresh
    voiced_frames = int(np.sum(active_mask))
    voiced_s = voiced_frames * (FRAME_SAMPLES / SAMPLE_RATE)

    # Duración máxima de racha continua activa (clics de ratón / teclas producen micro-pulsos < 140 ms aislados)
    max_run = 0
    cur_run = 0
    for flag in active_mask:
        if flag:
            cur_run += 1
            if cur_run > max_run:
                max_run = cur_run
        else:
            cur_run = 0
    max_run_s = max_run * (FRAME_SAMPLES / SAMPLE_RATE)

    # Analizar espectro sobre las tramas activas (o todas si ninguna supera el umbral)
    active_frames = framed[active_mask] if voiced_frames >= 2 else framed
    active_rms = float(np.sqrt(np.mean(active_frames * active_frames)))
    snr_db = 20.0 * math.log10(max(active_rms, 1e-6) / max(eff_floor, 1e-6))

    # Coeficiente de variación temporal (habla humana tiene modulación silábica; ventilador/lavadora son estacionarios)
    rms_mean = float(np.mean(frame_rms))
    rms_std = float(np.std(frame_rms))
    mod_cv = rms_std / max(rms_mean, 1e-6)

    # Tasa de cruces por cero (respiración/siseo/ruido blanco tienen ZCR muy alta)
    signs = np.signbit(active_frames)
    zcr = float(np.mean(signs[:, 1:] != signs[:, :-1]))

    # Espectro promedio en tramas activas (ventana Hann)
    win = np.hanning(FRAME_SAMPLES).astype(np.float32)
    spec = np.abs(np.fft.rfft(active_frames * win, axis=1)) ** 2
    mean_pow = np.mean(spec, axis=0) + 1e-12
    freqs = np.fft.rfftfreq(FRAME_SAMPLES, d=1.0 / SAMPLE_RATE)

    total_pow = float(np.sum(mean_pow[1:]))  # excluir DC
    speech_mask = (freqs >= 240.0) & (freqs <= 3400.0)
    f0_f1_mask = (freqs >= 110.0) & (freqs <= 1100.0)
    squeak_hi_mask = (freqs >= 1600.0) & (freqs <= 5200.0)
    low_rumble_mask = (freqs >= 30.0) & (freqs < 200.0)
    high_hiss_mask = freqs > 3800.0
    speech_ratio = float(np.sum(mean_pow[speech_mask])) / max(total_pow, 1e-12)
    f0_f1_ratio = float(np.sum(mean_pow[f0_f1_mask])) / max(total_pow, 1e-12)
    squeak_hi_ratio = float(np.sum(mean_pow[squeak_hi_mask])) / max(total_pow, 1e-12)
    low_ratio = float(np.sum(mean_pow[low_rumble_mask])) / max(total_pow, 1e-12)
    high_ratio = float(np.sum(mean_pow[high_hiss_mask])) / max(total_pow, 1e-12)
    peak_bin_ratio = float(np.max(mean_pow[1:])) / max(total_pow, 1e-12)

    # Planitud espectral (Wiener entropy): 1.0 = ruido blanco, < 0.25 = voz armónica con formantes
    speech_pow = mean_pow[speech_mask]
    geo_mean = float(np.exp(np.mean(np.log(speech_pow))))
    arith_mean = float(np.mean(speech_pow))
    flatness = geo_mean / max(arith_mean, 1e-12)

    # Modulación de envolvente en banda silábica (2–10 Hz) sobre las tramas activas
    env_mod_score = mod_cv
    if len(frame_rms) >= 12:
        env = frame_rms - float(np.mean(frame_rms))
        env_fft = np.abs(np.fft.rfft(env)) ** 2
        env_freqs = np.fft.rfftfreq(len(env), d=FRAME_SAMPLES / SAMPLE_RATE)
        syl_mask = (env_freqs >= 1.5) & (env_freqs <= 10.0)
        env_tot = float(np.sum(env_fft[1:])) + 1e-12
        syl_ratio = float(np.sum(env_fft[syl_mask])) / env_tot
    else:
        syl_ratio = 0.5

    # 0.8 Clics de ratón y tecleo impulsivo (evaluar ANTES de ruido estacionario porque un clic es banda ancha plana)
    is_click_or_key = (
        (max_run_s < 0.14 and (crest > 5.0 or high_ratio > 0.22 or flatness > 0.26))
        or (crest > 7.5 and max_run_s < 0.20)
    )
    # A short steady sine can pass Silero. Require a single narrow peak throughout
    # the active segment, so a chime mixed with speech still goes to recognition.
    peak_bin = int(np.argmax(mean_pow[1:])) + 1
    tonal_power = float(mean_pow[peak_bin-1:peak_bin+2].sum()) / max(total_pow, 1e-12)
    notification = (0.06 <= voiced_s <= 0.85 and 520 <= freqs[peak_bin] <= 3300
                    and tonal_power > 0.965 and peak_bin_ratio > 0.46)
    if is_click_or_key or notification:
        s_type = "mouse_click" if (max_run_s <= 0.096 and voiced_frames <= 3) else "keyboard_tap"
        return AudioClassification(
            category="NONVERBAL_SOUND", is_speech=False, confidence=0.14,
            duration_s=round(duration_s, 3), voiced_s=round(voiced_s, 3),
            rms=round(rms, 5), peak=round(peak, 4), snr_db=round(snr_db, 1),
            speech_band_ratio=round(speech_ratio, 3), spectral_flatness=round(flatness, 3),
            zcr=round(zcr, 3), modulation_cv=round(mod_cv, 3), crest_factor=round(crest, 2),
            reason="tono breve de frecuencia estable" if notification else "clic de ratón, tecleo o sonido impulsivo breve",
            sound_type="notification_tone" if notification else s_type,
        )

    # Reglas compuestas (nunca basadas solo en amplitud):
    # 1. Ruido estacionario ambiental (lavadora, ventilador, motor, AC): baja modulación + espectro plano o retumbo grave
    is_stationary_noise = (
        (mod_cv < 0.22 and (flatness > 0.36 or low_ratio > 0.42))
        or (flatness > 0.58 and speech_ratio < 0.55)
        or (low_ratio > 0.58 and speech_ratio < 0.36)
        or (snr_db < 4.5 and mod_cv < 0.28)
    )
    if is_stationary_noise:
        return AudioClassification(
            category="BACKGROUND_NOISE", is_speech=False, confidence=0.12,
            duration_s=round(duration_s, 3), voiced_s=round(voiced_s, 3),
            rms=round(rms, 5), peak=round(peak, 4), snr_db=round(snr_db, 1),
            speech_band_ratio=round(speech_ratio, 3), spectral_flatness=round(flatness, 3),
            zcr=round(zcr, 3), modulation_cv=round(mod_cv, 3), crest_factor=round(crest, 2),
            reason="ruido estacionario o retumbo ambiental (ventilador/lavadora)",
            sound_type="stationary_noise",
        )

    # 1.5 Rechinido de silla / chillido tonal agudo de banda estrecha sin energía vocal fundamental F0/F1
    is_chair_squeak = (
        (squeak_hi_ratio > 0.62 and f0_f1_ratio < 0.14)
        or (peak_bin_ratio > 0.42 and f0_f1_ratio < 0.18 and squeak_hi_ratio > 0.45)
    )
    if is_chair_squeak:
        return AudioClassification(
            category="NONVERBAL_SOUND", is_speech=False, confidence=0.14,
            duration_s=round(duration_s, 3), voiced_s=round(voiced_s, 3),
            rms=round(rms, 5), peak=round(peak, 4), snr_db=round(snr_db, 1),
            speech_band_ratio=round(speech_ratio, 3), spectral_flatness=round(flatness, 3),
            zcr=round(zcr, 3), modulation_cv=round(mod_cv, 3), crest_factor=round(crest, 2),
            reason="rechinido de silla o tono agudo estrecho sin formantes vocales",
            sound_type="chair_squeak",
        )

    # 2. Clics de ratón, ráfagas breves de teclado, golpes o tos seca
    is_click_or_key = (
        (max_run_s < 0.14 and (crest > 5.2 or high_ratio > 0.25 or flatness > 0.26))
        or (crest > 7.5 and max_run_s < 0.20)
    )
    is_impulsive_or_cough = (
        is_click_or_key
        or (voiced_s < min_voiced_s)
        or (crest > 9.0 and voiced_s < 0.42)
        or (zcr > 0.28 and flatness > 0.32 and voiced_s < 0.70)
        or (high_ratio > 0.42 and speech_ratio < 0.48)
    )
    if is_impulsive_or_cough:
        s_type = "mouse_click" if (max_run_s <= 0.096 and crest > 5.5) else ("keyboard_tap" if is_click_or_key else "impulsive_cough")
        return AudioClassification(
            category="NONVERBAL_SOUND", is_speech=False, confidence=0.16,
            duration_s=round(duration_s, 3), voiced_s=round(voiced_s, 3),
            rms=round(rms, 5), peak=round(peak, 4), snr_db=round(snr_db, 1),
            speech_band_ratio=round(speech_ratio, 3), spectral_flatness=round(flatness, 3),
            zcr=round(zcr, 3), modulation_cv=round(mod_cv, 3), crest_factor=round(crest, 2),
            reason="clic de ratón, tecleo, golpe o sonido impulsivo no verbal" if is_click_or_key else "sonido breve, golpe, tos o respiración",
            sound_type=s_type,
        )

    # 3. Bostezo / suspiro prolongado monótono (sin modulación silábica clara y espectro muy plano o ultra-grave)
    is_yawn_or_breath = (
        (zcr > 0.24 and flatness > 0.38)
        or (duration_s >= 0.8 and mod_cv < 0.24 and syl_ratio < 0.26 and flatness > 0.18)
        or (speech_ratio < 0.30)
    )
    if is_yawn_or_breath:
        return AudioClassification(
            category="NONVERBAL_SOUND", is_speech=False, confidence=0.22,
            duration_s=round(duration_s, 3), voiced_s=round(voiced_s, 3),
            rms=round(rms, 5), peak=round(peak, 4), snr_db=round(snr_db, 1),
            speech_band_ratio=round(speech_ratio, 3), spectral_flatness=round(flatness, 3),
            zcr=round(zcr, 3), modulation_cv=round(mod_cv, 3), crest_factor=round(crest, 2),
            reason="bostezo, respiración o sonido no verbal sin articulación silábica",
            sound_type="yawn_or_breath",
        )

    # Combinar puntuación espectral + modulación + confianza de Silero VAD (si disponible)
    score = 0.0
    score += min(0.35, speech_ratio * 0.48)
    score += min(0.25, max(0.0, (0.45 - flatness) * 0.7))
    score += min(0.20, min(mod_cv, 0.9) * 0.28)
    score += min(0.20, max(0.0, (snr_db - 4.0) / 25.0))
    if vad_confidence is not None:
        score = 0.55 * score + 0.45 * float(vad_confidence)
    score = max(0.0, min(1.0, score))

    is_human = score >= 0.44 and voiced_s >= min_voiced_s and speech_ratio >= 0.30
    return AudioClassification(
        category="HUMAN_SPEECH" if is_human else "NONVERBAL_SOUND",
        is_speech=is_human,
        confidence=round(score, 3),
        duration_s=round(duration_s, 3),
        voiced_s=round(voiced_s, 3),
        rms=round(rms, 5),
        peak=round(peak, 4),
        snr_db=round(snr_db, 1),
        speech_band_ratio=round(speech_ratio, 3),
        spectral_flatness=round(flatness, 3),
        zcr=round(zcr, 3),
        modulation_cv=round(mod_cv, 3),
        crest_factor=round(crest, 2),
        reason="habla humana articulada" if is_human else "baja confianza vocal compuesta",
        sound_type="human_speech" if is_human else "nonverbal_low_conf",
    )


def reduce_stationary_noise(pcm: bytes, *, strength: float = 0.65) -> bytes:
    """Sustracción espectral ligera y segura (vectorizada con NumPy; atenúa ruido estacionario sin deformar consonantes)."""
    n_samples = len(pcm) // BYTES_PER_SAMPLE
    if n_samples < FRAME_SAMPLES * 6:
        return pcm
    try:
        x = np.frombuffer(pcm[: n_samples * 2], dtype="<i2").astype(np.float32) / 32768.0
        hop = FRAME_SAMPLES // 2
        win = np.hanning(FRAME_SAMPLES).astype(np.float32)
        n_frames = 1 + (n_samples - FRAME_SAMPLES) // hop
        if n_frames < 6:
            return pcm
        # Vista vectorizada sin copiar memoria (stride tricks) -> ~5x más rápida en audios de 30-120 s
        itemsize = x.strides[0]
        frames = np.lib.stride_tricks.as_strided(
            x,
            shape=(n_frames, FRAME_SAMPLES),
            strides=(hop * itemsize, itemsize),
        ) * win
        stft = np.fft.rfft(frames, axis=1)
        mag = np.abs(stft)
        phase = np.angle(stft)
        noise_profile = np.percentile(mag, 12, axis=0, keepdims=True)
        gain = np.maximum(0.18, 1.0 - strength * (noise_profile / (mag + 1e-8)))
        clean_frames = np.fft.irfft(mag * gain * np.exp(1j * phase), n=FRAME_SAMPLES, axis=1) * win
        out = np.zeros(n_samples, dtype=np.float32)
        wsum = np.zeros(n_samples, dtype=np.float32)
        win2 = win * win
        idx_base = (np.arange(n_frames)[:, None] * hop) + np.arange(FRAME_SAMPLES)[None, :]
        np.add.at(out, idx_base, clean_frames)
        np.add.at(wsum, idx_base, np.broadcast_to(win2, (n_frames, FRAME_SAMPLES)))
        mask = wsum > 1e-6
        out[mask] /= wsum[mask]
        out = np.clip(out * 32768.0, -32767.0, 32767.0).astype("<i2")
        return out.tobytes()
    except Exception:
        return pcm


def split_pcm_into_chunks(
    pcm: bytes,
    *,
    chunk_secs: float = 24.0,
    overlap_secs: float = 0.8,
) -> list[dict[str, Any]]:
    """Segmenta grabaciones largas (60–180 s) buscando fronteras de baja energía para nunca cortar palabras."""
    total_samples = len(pcm) // BYTES_PER_SAMPLE
    total_s = total_samples / SAMPLE_RATE
    if total_s <= chunk_secs + 3.0:
        return [{"index": 0, "start_ms": 0, "end_ms": int(total_s * 1000), "pcm": pcm}]

    samples = np.frombuffer(pcm[: total_samples * 2], dtype="<i2").astype(np.float32) / 32768.0
    target_step = int(chunk_secs * SAMPLE_RATE)
    overlap_samp = int(overlap_secs * SAMPLE_RATE)
    search_win = int(3.0 * SAMPLE_RATE)  # busca pausa en ±3 s alrededor del punto ideal

    chunks: list[dict[str, Any]] = []
    pos = 0
    idx = 0
    while pos < total_samples:
        ideal_end = pos + target_step
        if ideal_end >= total_samples - int(4.0 * SAMPLE_RATE):
            end = total_samples
        else:
            lo = max(pos + int(10.0 * SAMPLE_RATE), ideal_end - search_win)
            hi = min(total_samples - int(2.0 * SAMPLE_RATE), ideal_end + search_win)
            if hi > lo + FRAME_SAMPLES:
                region = samples[lo:hi]
                nf = len(region) // FRAME_SAMPLES
                f_rms = np.sqrt(np.mean(region[: nf * FRAME_SAMPLES].reshape(nf, FRAME_SAMPLES) ** 2, axis=1))
                min_i = int(np.argmin(f_rms))
                end = lo + min_i * FRAME_SAMPLES
            else:
                end = ideal_end
        slice_start = max(0, pos - (overlap_samp if idx > 0 else 0))
        chunk_pcm = pcm[slice_start * 2 : end * 2]
        chunks.append({
            "index": idx,
            "start_ms": int(slice_start * 1000 / SAMPLE_RATE),
            "end_ms": int(end * 1000 / SAMPLE_RATE),
            "pcm": chunk_pcm,
        })
        if end >= total_samples:
            break
        pos = end
        idx += 1
    return chunks


def _norm_tok(w: str) -> str:
    return re.sub(r"[^\wáéíóúñü]+", "", w.lower())


def merge_transcript_segments(
    texts: list[str],
    *,
    overlap_flags: list[bool] | None = None,
) -> str:
    """Une fragmentos ordenados eliminando SOLO solapamientos introducidos por el software (fronteras/reintentos),
    JAMÁS eliminando repeticiones verbales naturales pronunciadas por el usuario dentro de su discurso."""
    items: list[tuple[str, bool]] = []
    for idx, t in enumerate(texts):
        clean = re.sub(r"\s+", " ", str(t or "")).strip()
        if not clean:
            continue
        has_ov = True if overlap_flags is None else bool(overlap_flags[idx] if idx < len(overlap_flags) else True)
        items.append((clean, has_ov))
    if not items:
        return ""
    if len(items) == 1:
        return items[0][0]

    merged_words = items[0][0].split()
    for nxt, has_software_overlap in items[1:]:
        nxt_words = nxt.split()
        if not nxt_words:
            continue
        # Protección contra duplicación completa por reintento de red/chunk (si el segmento completo ya aparece
        # casi idéntico como prefijo o sufijo extenso >= 8 palabras en el buffer acumulado, no repetirlo)
        if len(nxt_words) >= 8 and len(merged_words) >= len(nxt_words):
            m_norm = [_norm_tok(w) for w in merged_words]
            n_norm = [_norm_tok(w) for w in nxt_words]
            # 1) Exactamente contenido al final (retransmisión del mismo bloque)
            if m_norm[-len(n_norm):] == n_norm:
                continue
            # 2) El nuevo bloque contiene íntegramente todo lo ya transcrito (típico cuando 'end' reenviaba 0..N)
            if len(n_norm) >= len(m_norm) and n_norm[: len(m_norm)] == m_norm:
                merged_words = nxt_words
                continue

        overlap = 0
        if has_software_overlap:
            # Solo recortar superposición de frontera cuando el chunker introdujo overlap físico en audio
            max_k = min(14, len(merged_words), len(nxt_words))
            for k in range(max_k, 0, -1):
                tail_norm = [_norm_tok(w) for w in merged_words[-k:]]
                head_norm = [_norm_tok(w) for w in nxt_words[:k]]
                if tail_norm == head_norm and any(tail_norm):
                    # Para k=1 (una sola palabra) exigir que no sea una repetición corta natural si k==1 y palabra <=3 letras
                    if k == 1 and len(tail_norm[0]) <= 3:
                        continue
                    overlap = k
                    break
        merged_words.extend(nxt_words[overlap:])
    return " ".join(merged_words).strip()


def detect_equation_uncertainty(text: str) -> dict[str, Any]:
    """Detecta lagunas o ambigüedades críticas en ecuaciones dictadas para pedir solo la aclaración puntual."""
    s = str(text or "").strip()
    if not s:
        return {"uncertain": False, "reasons": []}
    reasons: list[str] = []
    if re.search(r"\[(?:inaudible|ruido|confuso|\.\.\.)\]|\?\?\?", s, re.I):
        reasons.append("se detectó un tramo inaudible")
    if re.search(r"\b(?:igual\s+a|derivada\s+de|integral\s+de|l[ií]mite\s+cuando)\s*[.,;]?$", s, re.I):
        reasons.append("una expresión matemática quedó incompleta al final")
    if re.search(r"\b(campo|ecuaci[oó]n|f[oó]rmula|hamiltoniano|lagrangiano)\b", s, re.I) and re.search(
        r"\b(no\s+se\s+entendi[oó]|algo\s+as[ií]\s+como\s+\.{2,})\b", s, re.I
    ):
        reasons.append("un término de la fórmula es ambiguo")
    return {"uncertain": bool(reasons), "reasons": reasons}


@dataclass
class TranscriptSegment:
    segment_id: str
    index: int
    start_ms: int
    end_ms: int
    text: str
    status: str = "finalized"  # partial | finalized | confirmed
    confidence: float = 0.9
    utterance_id: str = ""
    has_software_overlap: bool = False
    created_at: float = field(default_factory=time.time)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


class CumulativeTranscriptBuffer:
    """Mantiene una transcripción acumulativa cronológica con IDs únicos por intervención y segmento.

    Garantías (Sección 3):
    - Separa estrictamente segmentos provisionales (`partial`) y definitivos (`finalized` / `confirmed`).
    - Reconstruye en orden cronológico por `(start_ms, index)` incluso si fragmentos asíncronos llegan fuera de orden.
    - Previene duplicaciones por reintentos mediante `(utterance_id, segment_id)` y rango `(start_ms, end_ms)`.
    - Jamás elimina repeticiones verbales naturales pronunciadas por el usuario dentro de un segmento.
    """

    def __init__(self) -> None:
        self.segments: list[TranscriptSegment] = []
        self.provisional_segments: dict[str, TranscriptSegment] = {}
        self.partial_text: str = ""
        self.dictation_mode: bool = False
        self.utterance_id: str = ""
        self.started_at_ms: int = 0
        self._seq: int = 0

    def start_utterance(self, utterance_id: str) -> None:
        """Inicia una intervención nueva descartando residuos obsoletos de turnos previos."""
        self.reset()
        self.utterance_id = str(utterance_id or "")
        self.started_at_ms = int(time.time() * 1000)

    def reset(self) -> None:
        self.segments.clear()
        self.provisional_segments.clear()
        self.partial_text = ""
        self.utterance_id = ""
        self.started_at_ms = 0
        self._seq = 0

    def set_partial(
        self,
        text: str,
        *,
        segment_id: str = "partial-live",
        start_ms: int = 0,
        end_ms: int = 0,
        utterance_id: str = "",
    ) -> TranscriptSegment | None:
        clean = re.sub(r"\s+", " ", str(text or "")).strip()
        self.partial_text = clean
        if not clean:
            self.provisional_segments.pop(segment_id, None)
            return None
        if utterance_id and self.utterance_id and utterance_id != self.utterance_id:
            return None
        seg = TranscriptSegment(
            segment_id=segment_id,
            index=len(self.segments),
            start_ms=int(start_ms),
            end_ms=int(end_ms),
            text=clean,
            status="partial",
            utterance_id=utterance_id or self.utterance_id,
            has_software_overlap=False,
        )
        self.provisional_segments[segment_id] = seg
        return seg

    def append_segment(
        self,
        text: str,
        *,
        start_ms: int = 0,
        end_ms: int = 0,
        status: str = "finalized",
        confidence: float = 0.9,
        segment_id: str = "",
        utterance_id: str = "",
        has_software_overlap: bool | None = None,
        index: int | None = None,
    ) -> TranscriptSegment | None:
        clean = re.sub(r"\s+", " ", str(text or "")).strip()
        if not clean:
            return None
        # Descartar fragmentos rezagados de una intervención anterior cancelada
        if utterance_id and self.utterance_id and utterance_id != self.utterance_id:
            return None
        if utterance_id and not self.utterance_id:
            self.utterance_id = utterance_id
        if not self.started_at_ms:
            self.started_at_ms = int(time.time() * 1000)

        if status == "partial":
            return self.set_partial(
                clean,
                segment_id=segment_id or f"partial-{self._seq + 1:03d}",
                start_ms=start_ms,
                end_ms=end_ms,
                utterance_id=utterance_id,
            )

        # Deduplicación estricta por ID de segmento (reintento idempotente)
        if segment_id:
            for existing in self.segments:
                if existing.segment_id == segment_id:
                    existing.text = clean
                    existing.end_ms = max(existing.end_ms, int(end_ms))
                    existing.status = status
                    self.provisional_segments.pop(segment_id, None)
                    return existing

        # Deduplicación estricta por ventana temporal idéntica de software (mismo rango start_ms..end_ms)
        if end_ms > start_ms:
            for existing in self.segments:
                if (
                    existing.end_ms > existing.start_ms
                    and abs(existing.start_ms - int(start_ms)) <= 250
                    and abs(existing.end_ms - int(end_ms)) <= 250
                ):
                    if len(clean) > len(existing.text):
                        existing.text = clean
                    return existing
        elif self.segments and self.segments[-1].text.strip().lower() == clean.lower() and abs(self.segments[-1].end_ms - int(end_ms)) < 400:
            return self.segments[-1]

        self._seq += 1
        seg_idx = int(index) if index is not None else (self._seq - 1)
        sid = segment_id or f"{self.utterance_id or 'seg'}-{self._seq:03d}"
        if has_software_overlap is None:
            # Si este chunk es adyacente/solapado al anterior en el tiempo, habilitar recorte de frontera de chunker
            prev_end = self.segments[-1].end_ms if self.segments else -1
            eff_overlap = bool(self.segments and (int(start_ms) <= prev_end + 150 or (start_ms == 0 and end_ms == 0)))
        else:
            eff_overlap = bool(has_software_overlap)
        seg = TranscriptSegment(
            segment_id=sid,
            index=seg_idx,
            start_ms=int(start_ms),
            end_ms=int(end_ms),
            text=clean,
            status=status,
            confidence=round(float(confidence), 3),
            utterance_id=utterance_id or self.utterance_id,
            has_software_overlap=eff_overlap,
        )
        self.segments.append(seg)
        self.provisional_segments.pop(sid, None)
        self.partial_text = ""
        return seg

    def ordered_segments(self) -> list[TranscriptSegment]:
        """Devuelve segmentos definitivos en orden cronológico estricto."""
        return sorted(self.segments, key=lambda s: (s.start_ms, s.index, s.created_at))

    def full_text(self, *, include_partial: bool = False) -> str:
        ordered = self.ordered_segments()
        parts = [s.text for s in ordered]
        ov_flags = [s.has_software_overlap for s in ordered]
        if include_partial and self.partial_text:
            parts.append(self.partial_text)
            ov_flags.append(False)
        return merge_transcript_segments(parts, overlap_flags=ov_flags)

    def confirm_and_drain(self) -> dict[str, Any]:
        ordered = self.ordered_segments()
        for s in ordered:
            s.status = "confirmed"
        text = self.full_text(include_partial=bool(not ordered and self.partial_text))
        snap = {
            "utterance_id": self.utterance_id,
            "text": text,
            "segments": [s.to_dict() for s in ordered],
            "segment_count": len(ordered),
            "uncertainty": detect_equation_uncertainty(text),
        }
        self.reset()
        return snap

    def snapshot(self) -> dict[str, Any]:
        ordered = self.ordered_segments()
        return {
            "utterance_id": self.utterance_id,
            "dictation_mode": self.dictation_mode,
            "segment_count": len(ordered),
            "segments": [s.to_dict() for s in ordered[-8:]],
            "provisional_count": len(self.provisional_segments),
            "partial_text": self.partial_text,
            "full_text": self.full_text(include_partial=True),
        }
