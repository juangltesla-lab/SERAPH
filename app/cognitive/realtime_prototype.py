"""SERAPH V4 — Prototipo independiente de evaluación de OpenAI Realtime API (Sección 13 · FASE 12).

Aislado deliberadamente de la ruta estable de SERAPH Education Preview:
- Permite evaluar latencia, VAD en servidor, interrupciones (barge-in) y ejecución de herramientas
  con contexto compartido de memoria y laboratorio sin afectar la versión de clase del sábado.
- Requiere `OPENAI_API_KEY` en `.env` y activación explícita.
"""
from __future__ import annotations

from typing import Any

import httpx

from .. import config
from .providers_openai import OPENAI_API_BASE, discover_openai_models


def build_realtime_session_config(
    *,
    instructions: str,
    tools: list[dict] | None = None,
    voice: str = "ash",
    model: str = "gpt-realtime",
) -> dict[str, Any]:
    """Construye la configuración de sesión compartiendo memoria, personalidad y herramientas científicas."""
    rt_tools = [
        {
            "type": "function",
            "name": t["name"],
            "description": t.get("description", ""),
            "parameters": t.get("parameters", {"type": "object", "properties": {}}),
        }
        for t in (tools or [])
    ]
    return {
        "model": model,
        "modalities": ["audio", "text"],
        "voice": voice,
        "instructions": instructions,
        "input_audio_format": "pcm16",
        "output_audio_format": "pcm16",
        "turn_detection": {
            "type": "server_vad",
            "threshold": 0.55,
            "prefix_padding_ms": 300,
            "silence_duration_ms": 550,
            "interrupt_response": True,
        },
        "tools": rt_tools,
    }


async def evaluate_realtime_availability(http: httpx.AsyncClient) -> dict[str, Any]:
    """Evalúa sin modificar la ruta principal si la cuenta tiene modelos Realtime disponibles."""
    key = (config.OPENAI_API_KEY or "").strip()
    if not key:
        return {
            "available": False,
            "integrated_in_education_preview": False,
            "reason": "OPENAI_API_KEY no configurada en .env. Prototipo aislado listo para pruebas cuando se agregue la clave.",
            "realtime_models": [],
            "architecture_notes": [
                "Transporte recomendado: WebRTC desde navegador o WebSocket servidor-servidor.",
                "Contexto compartido: inyecta perfil del interlocutor, estado de laboratorio y herramientas científicas.",
                "Política de estabilidad (Sec. 13): mantenido aislado fuera de SERAPH Education Preview.",
            ],
        }
    all_models = await discover_openai_models(http, api_key=key)
    rt_models = [m for m in all_models if "realtime" in m.lower()]
    return {
        "available": bool(rt_models),
        "integrated_in_education_preview": False,
        "realtime_models": rt_models,
        "recommended_model": rt_models[0] if rt_models else "",
        "session_endpoint": f"{OPENAI_API_BASE}/realtime/sessions",
        "reason": (
            f"Modelos Realtime descubiertos: {', '.join(rt_models[:4])}. Prototipo listo para pruebas aisladas."
            if rt_models
            else "La cuenta no lista modelos Realtime en /v1/models."
        ),
    }
