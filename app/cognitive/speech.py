"""Capa 7: Motor de síntesis de voz multilingüe y resiliente conectado a TTSManager.

- Valida `speech_text` según contexto (conversación, matemáticas, código) e idioma (es/en/fr).
- Divide en segmentos semánticos de 1-2 frases con metadatos completos para sincronización
  real de subtítulos en el reproductor (`segment_id`, `order`, `text`, `prev/next`, `language`).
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
from .verbal import has_forbidden_speech_artifacts, reformulate_speech_segment, validate_speech_text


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
        """Valida cada segmento antes de TTS (reformulando solo el segmento si hay artefactos)
        y produce paquetes de audio etiquetados con sincronización de tarjeta, ecuación y código."""
        safe_text, _ = reformulate_speech_segment(
            speech_text, context_mode=context_mode, lang=lang, detailed=detailed
        )
        if not safe_text:
            return

        clauses = split_speech_clauses(safe_text, limit=380)
        total = len(clauses)
        t0 = time.perf_counter()
        first_packet_recorded = False
        sync_extra = dict(sync_meta or {})

        for idx, raw_sentence in enumerate(clauses):
            # Validación estricta por segmento justo antes del proveedor TTS:
            # si hay cualquier artefacto prohibido, reformula únicamente este segmento.
            sentence, reformed = reformulate_speech_segment(
                raw_sentence, context_mode=context_mode, lang=lang, detailed=detailed
            )
            if not sentence or has_forbidden_speech_artifacts(sentence):
                record(turn, "validacion_voz", 0.0, "warn", f"segmento_descartado:{idx + 1}")
                continue
            if reformed:
                record(turn, "reformulacion_voz", 0.0, "ok", f"seg:{base_order + idx + 1}")

            seg_id = f"{segment_prefix}-{base_order + idx + 1}"
            prev_id = f"{segment_prefix}-{base_order + idx}" if (base_order + idx) > 0 else ""
            next_id = f"{segment_prefix}-{base_order + idx + 2}" if idx + 1 < total else ""
            est_dur = round(max(0.8, len(sentence) / 14.0), 2)
            pkt_index = 0

            try:
                async with aclosing(tts_manager.stream_sentence(self.providers, sentence, lang=lang)) as stream:
                    async for packet in stream:
                        if not first_packet_recorded:
                            first_packet_recorded = True
                            ttfa_synth = (time.perf_counter() - t0) * 1000
                            record(turn, "tiempo_primer_audio", ttfa_synth, "ok", packet.get("provider", ""))
                            if turn_started:
                                record(turn, "ttfa_desde_turno", (time.perf_counter() - turn_started) * 1000, "ok", packet.get("provider", ""))
                        pkt_index += 1
                        # Telemetría de correlación (solo metadatos, jamás texto ni audio ni credenciales)
                        if pkt_index == 1:
                            record(
                                turn,
                                "audio_segment_start",
                                0.0,
                                "ok",
                                f"seg={seg_id} pkt={pkt_index} prov={packet.get('provider', '')} enc={packet.get('encoding', '')}",
                            )
                        yield {
                            **packet,
                            **sync_extra,
                            "intervention_id": turn or segment_prefix,
                            "segment_id": seg_id,
                            "packet_index": pkt_index,
                            "segment_text": sentence,
                            "segment_order": base_order + idx + 1,
                            "segment_total": base_order + total,
                            "prev_segment_id": prev_id,
                            "next_segment_id": next_id,
                            "estimated_duration_s": est_dur,
                            "sync_mode": (
                                "word_timestamps"
                                if packet.get("word_timestamps")
                                else ("audio_clock_exact_duration" if packet.get("encoding") == "file" else "segment_estimated")
                            ),
                            "language": lang,
                        }
                # Notificar cierre real del segmento para fijar duración exacta en reproductor streaming PCM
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
                    # Marcar el segmento interrumpido como cerrado para que jamás se repita desde el inicio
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
                    # Si era la última cláusula de este bloque, dejar que el caller continúe con el siguiente bloque de la cola
                    return
                # Guardar el texto de las cláusulas aún NO emitidas en la excepción para respaldo sin duplicación
                exc.remaining_clauses = clauses[idx:]  # type: ignore[attr-defined]
                raise
