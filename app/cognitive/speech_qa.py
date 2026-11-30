"""SERAPH — Módulo de diagnóstico acústico y retro-transcripción STT (FASE 7 · Sección 14).

Diseñado EXCLUSIVAMENTE para modo diagnóstico / QA / pruebas automatizadas (cero sobrecarga
en el flujo normal de conversación).

Mide:
- Trazabilidad USSE (texto original -> SRE/normalización -> adaptación fonética -> proveedor).
- Integridad acústica del audio sintetizado (sample_rate, duración, pico, RMS, clipping, saltos).
- Retro-transcripción con STT local (Vosk es-ES/419) y métricas WER / CER / preservación de
  signos y números.
"""
from __future__ import annotations

import io
import math
import re
import struct
import time
import wave
from typing import Any

from .. import config
from ..fish import SAMPLE_RATE as FISH_SR, fish_pcm
from ..providers import Providers, local_transcript
from ..tts_manager import _piper_available, _synthesize_piper_wav
from .channel_guard import MessageChannel
from .usse import NarrationMode, usse


def _norm_words(text: str) -> list[str]:
    s = (text or "").lower()
    for a, b in (("á", "a"), ("é", "e"), ("í", "i"), ("ó", "o"), ("ú", "u"), ("ü", "u"), ("ñ", "n")):
        s = s.replace(a, b)
    s = re.sub(r"[^a-z0-9\s]", " ", s)
    return [w for w in s.split() if w]


def levenshtein(a: list | str, b: list | str) -> int:
    if len(a) < len(b):
        a, b = b, a
    prev = list(range(len(b) + 1))
    for i, x in enumerate(a, 1):
        curr = [i]
        for j, y in enumerate(b, 1):
            curr.append(min(prev[j] + 1, curr[j - 1] + 1, prev[j - 1] + (x != y)))
        prev = curr
    return prev[-1]


def compute_intelligibility_metrics(reference: str, hypothesis: str) -> dict[str, Any]:
    ref_w = _norm_words(reference)
    hyp_w = _norm_words(hypothesis)
    wer = round(levenshtein(ref_w, hyp_w) / max(1, len(ref_w)), 4)
    ref_c = " ".join(ref_w)
    hyp_c = " ".join(hyp_w)
    cer = round(levenshtein(ref_c, hyp_c) / max(1, len(ref_c)), 4)

    # Preservación de signos negativos y dígitos/números clave
    ref_neg = ref_w.count("menos")
    hyp_neg = hyp_w.count("menos")
    sign_preserved = (ref_neg == 0) or (hyp_neg >= ref_neg)

    ref_nums = [w for w in ref_w if w.isdigit()]
    hyp_num_set = set(hyp_w)
    nums_kept = sum(1 for n in ref_nums if n in hyp_num_set)
    num_accuracy = round(nums_kept / len(ref_nums), 3) if ref_nums else 1.0

    return {
        "wer": wer,
        "cer": cer,
        "ref_word_count": len(ref_w),
        "hyp_word_count": len(hyp_w),
        "sign_preserved": sign_preserved,
        "number_accuracy": num_accuracy,
        "intelligible": wer <= 0.35 and cer <= 0.18 and len(hyp_w) > 0,
    }


def analyze_wav_acoustics(wav_bytes: bytes) -> dict[str, Any]:
    """Inspecciona formato, duración, amplitud pico, RMS, clipping y saltos de continuidad."""
    with wave.open(io.BytesIO(wav_bytes), "rb") as wf:
        sr = wf.getframerate()
        ch = wf.getnchannels()
        sw = wf.getsampwidth()
        nframes = wf.getnframes()
        raw = wf.readframes(nframes)
    if sw != 2 or not raw:
        return {"valid": False, "sample_rate": sr, "channels": ch, "duration_s": 0.0}
    samples = struct.unpack(f"<{len(raw) // 2}h", raw)
    if ch > 1:
        samples = samples[::ch]
    n = len(samples)
    if n == 0:
        return {"valid": False, "sample_rate": sr, "channels": ch, "duration_s": 0.0}
    peak = max(abs(x) for x in samples)
    rms = math.sqrt(sum(x * x for x in samples) / n)
    clipped = sum(1 for x in samples if abs(x) >= 32760)
    max_jump = max((abs(samples[i] - samples[i - 1]) for i in range(1, n)), default=0)
    return {
        "valid": True,
        "sample_rate": sr,
        "channels": ch,
        "samples": n,
        "duration_s": round(n / max(1, sr), 3),
        "peak": peak,
        "rms": round(rms, 1),
        "clipped_samples": clipped,
        "max_sample_jump": max_jump,
        "silent": rms < 50.0,
    }


def wav_to_pcm16_16k(wav_bytes: bytes) -> bytes:
    with wave.open(io.BytesIO(wav_bytes), "rb") as wf:
        sr = wf.getframerate()
        ch = wf.getnchannels()
        raw = wf.readframes(wf.getnframes())
    samples = struct.unpack(f"<{len(raw) // 2}h", raw)
    if ch > 1:
        samples = samples[::ch]
    if sr == 16000:
        return struct.pack(f"<{len(samples)}h", *samples)
    ratio = sr / 16000.0
    n_out = int(len(samples) / ratio)
    out = [
        int(
            samples[int(i * ratio)]
            + (samples[min(int(i * ratio) + 1, len(samples) - 1)] - samples[int(i * ratio)])
            * (i * ratio - int(i * ratio))
        )
        for i in range(n_out)
    ]
    return struct.pack(f"<{len(out)}h", *out)


def pcm_to_wav_bytes(pcm: bytes, sr: int = FISH_SR) -> bytes:
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes(pcm)
    return buf.getvalue()


async def run_speech_qa(
    providers: Providers | None,
    text: str,
    *,
    provider: str = "fish",
    mode: str = "natural",
    lang: str = "es",
    run_tts: bool = True,
    run_stt: bool = True,
) -> dict[str, Any]:
    """Ejecuta una evaluación diagnóstica end-to-end (USSE -> TTS -> Acústica -> STT -> WER/CER)."""
    narration_mode = NarrationMode.EXACT_MATH if mode == "exact_math" else NarrationMode.NATURAL
    usse_res = usse.process(
        text,
        channel=MessageChannel.SPEECH_CONTENT,
        provider=provider,
        lang=lang,
        mode=narration_mode,
        detailed=(narration_mode == NarrationMode.EXACT_MATH),
        turn_id="qa",
        segment_id="qa-1",
        record_trace=True,
    )
    report: dict[str, Any] = {
        "ok": usse_res.passed,
        "provider": provider,
        "mode": usse_res.mode,
        "lang": lang,
        "input_text": text,
        "speech_text": usse_res.speech_text,
        "provider_text": usse_res.provider_text,
        "is_ssml": usse_res.is_ssml,
        "usse_latency_ms": usse_res.latency_ms,
        "math_formulas_processed": usse_res.math_formulas_processed,
        "sre_used_count": usse_res.sre_used_count,
        "phonetic_changes": usse_res.phonetic_changes,
        "artifacts_detected": usse_res.artifacts_detected,
        "recovery_step": usse_res.recovery_step,
        "acoustics": None,
        "stt_transcript": "",
        "intelligibility": None,
        "ttfa_ms": None,
        "synth_total_ms": None,
    }

    if not run_tts or not usse_res.provider_text:
        return report

    t0 = time.perf_counter()
    ttfa_ms: float | None = None
    wav_bytes = b""

    if provider == "fish":
        if providers is None or not config.TTS.key:
            report["tts_error"] = "Fish Audio no configurado."
            return report
        pcm_buf = bytearray()
        async for block in fish_pcm(providers.http, usse_res.provider_text, config.TTS.key):
            if ttfa_ms is None:
                ttfa_ms = round((time.perf_counter() - t0) * 1000, 1)
            pcm_buf.extend(block)
        wav_bytes = pcm_to_wav_bytes(bytes(pcm_buf), FISH_SR)
    elif provider == "piper":
        ok, reason = _piper_available()
        if not ok:
            report["tts_error"] = reason
            return report
        wav_bytes = _synthesize_piper_wav(usse_res.provider_text)
        ttfa_ms = round((time.perf_counter() - t0) * 1000, 1)
    elif provider in {"local", "windows"} and providers is not None:
        wav_bytes = await providers.local_speech(usse_res.provider_text)
        ttfa_ms = round((time.perf_counter() - t0) * 1000, 1)
    else:
        report["tts_error"] = f"Proveedor QA no soportado o no configurado: {provider}"
        return report

    report["ttfa_ms"] = ttfa_ms
    report["synth_total_ms"] = round((time.perf_counter() - t0) * 1000, 1)
    report["acoustics"] = analyze_wav_acoustics(wav_bytes)

    if run_stt and wav_bytes and (config.VOSK_PATH / "am/final.mdl").is_file():
        pcm_16k = wav_to_pcm16_16k(wav_bytes)
        hyp = local_transcript(pcm_16k)
        report["stt_transcript"] = hyp
        report["intelligibility"] = compute_intelligibility_metrics(usse_res.speech_text, hyp)

    return report
