"""Capa 7: Motor de síntesis de voz multilingüe conectado al Universal Scientific Speech Engine (USSE).

Compuerta única antes de cualquier proveedor TTS:
- TODO texto hablado pasa obligatoriamente por `usse.process(...)` (7 filtros + KaTeX/SRE +
  normalización lingüística universal + diccionario fonético por proveedor).
- Divide en oraciones completas (jamás parte palabras, decimales, siglas ni ecuaciones).
- Si Fish Audio se interrumpe a mitad de una explicación, recupera automáticamente en el
  siguiente segmento mediante el proveedor alternativo sin perder frases ni reiniciar.
"""
from __future__ import annotations

import time
from contextlib import aclosing
from typing import AsyncIterator

from ..blocks import split_speech_segments
from ..config import Fault
from ..telemetry import record
from ..tts_manager import tts_manager
from .channel_guard import MessageChannel
from .usse import NarrationMode, usse


def split_speech_clauses(text: str, limit: int = 380) -> list[str]:
    """Divide texto limpio en unidades lingüísticas completas para TTS (jamás por ancho visual ni mitad de palabra)."""
    return split_speech_segments(text, max_chars=limit)


class SpeechEngine:
    def __init__(self, providers):
        self.providers = providers

    async def synthesize_stream(
        self,
        speech_text: str,
        *,
        turn: str = "",
        turn_started: float = 0.0,
        lang: str = "es",
        context_mode: str = "general",
        detailed: bool = False,
        segment_prefix: str = "seg",
        base_order: int = 0,
        sync_meta: dict | None = None,
    ) -> AsyncIterator[dict]:
        """Procesa todo texto a través de USSE (compuerta única) y emite paquetes de audio sincronizados."""
        mode = NarrationMode.EXACT_MATH if detailed else NarrationMode.NATURAL
        active_prov = tts_manager.active_provider or "fish"

        # 1. Validación global de entrada vía USSE (convierte LaTeX con SRE + normaliza español antes de segmentar)
        top_res = usse.process(
            speech_text,
            channel=MessageChannel.SPEECH_CONTENT,
            provider=active_prov,
            lang=lang,
            context_mode=context_mode,
            mode=mode,
            detailed=detailed,
            turn_id=turn,
            segment_id=f"{segment_prefix}-pre",
            record_trace=False,
        )
        if not top_res.passed or not top_res.speech_text:
            record(turn, "validacion_voz", top_res.latency_ms, "warn", "usse_bloqueado_entrada")
            return

        clauses = split_speech_clauses(top_res.speech_text, limit=360)
        total = len(clauses)
        t0 = time.perf_counter()
        first_packet_recorded = False
        sync_extra = dict(sync_meta or {})

        for idx, raw_sentence in enumerate(clauses):
            seg_id = f"{segment_prefix}-{base_order + idx + 1}"
            # 2. Compuerta USSE obligatoria por segmento justo antes del proveedor TTS
            seg_res = usse.process(
                raw_sentence,
                channel=MessageChannel.SPEECH_CONTENT,
                provider=tts_manager.active_provider or active_prov,
                lang=lang,
                context_mode=context_mode,
                mode=mode,
                detailed=detailed,
                turn_id=turn,
                segment_id=seg_id,
                record_trace=True,
            )
            if not seg_res.passed or not seg_res.speech_text:
                record(turn, "validacion_voz", seg_res.latency_ms, "warn", f"segmento_descartado:{seg_id}")
                continue
            if seg_res.recovery_step > 0:
                record(turn, "reformulacion_voz", seg_res.latency_ms, "ok", f"seg:{seg_id}:rec={seg_res.recovery_step}")

            # Subtítulos muestran el texto lingüístico limpio; TTS recibe el texto validado (tts_manager adapta fonética por proveedor)
            subtitle_sentence = seg_res.speech_text
            tts_input_sentence = seg_res.speech_text

            prev_id = f"{segment_prefix}-{base_order + idx}" if (base_order + idx) > 0 else ""
            next_id = f"{segment_prefix}-{base_order + idx + 2}" if idx + 1 < total else ""
            est_dur = round(max(0.8, len(subtitle_sentence) / 14.0), 2)
            pkt_index = 0

            try:
                async with aclosing(tts_manager.stream_sentence(self.providers, tts_input_sentence, lang=lang)) as stream:
                    async for packet in stream:
                        if not first_packet_recorded:
                            first_packet_recorded = True
                            ttfa_synth = (time.perf_counter() - t0) * 1000
                            record(turn, "tiempo_primer_audio", ttfa_synth, "ok", packet.get("provider", ""))
                            if turn_started:
                                record(turn, "ttfa_desde_turno", (time.perf_counter() - turn_started) * 1000, "ok", packet.get("provider", ""))
                        pkt_index += 1
                        if pkt_index == 1:
                            record(
                                turn,
                                "audio_segment_start",
                                seg_res.latency_ms,
                                "ok",
                                f"seg={seg_id} pkt={pkt_index} prov={packet.get('provider', '')} enc={packet.get('encoding', '')} mode={mode.value}",
                            )
                        yield {
                            **packet,
                            **sync_extra,
                            "intervention_id": turn or segment_prefix,
                            "segment_id": seg_id,
                            "packet_index": pkt_index,
                            "segment_text": subtitle_sentence,
                            "segment_order": base_order + idx + 1,
                            "segment_total": base_order + total,
                            "prev_segment_id": prev_id,
                            "next_segment_id": next_id,
                            "estimated_duration_s": est_dur,
                            "narration_mode": mode.value,
                            "usse_latency_ms": seg_res.latency_ms,
                            "sync_mode": (
                                "word_timestamps"
                                if packet.get("word_timestamps")
                                else ("audio_clock_exact_duration" if packet.get("encoding") == "file" else "segment_estimated")
                            ),
                            "language": lang,
                        }
                yield {
                    "event": "segment_complete",
                    "intervention_id": turn or segment_prefix,
                    "segment_id": seg_id,
                    "packet_count": pkt_index,
                    "language": lang,
                }
            except Fault as exc:
                if getattr(exc, "mid_stream", False):
                    record(turn, "sintesis_recuperacion", 0.0, "warn", f"mid_stream_boundary:{seg_id} pkt={pkt_index}")
                    yield {
                        "event": "segment_complete",
                        "intervention_id": turn or segment_prefix,
                        "segment_id": seg_id,
                        "packet_count": pkt_index,
                        "mid_stream_cut": True,
                        "language": lang,
                    }
                    if idx + 1 < total:
                        continue
                    return
                exc.remaining_clauses = clauses[idx:]  # type: ignore[attr-defined]
                raise
