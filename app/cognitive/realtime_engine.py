"""Capa B — SERAPH Realtime Conversation Engine y clasificador de capas cognitivas.

Responsabilidades (Secciones 3B, 4, 6 y 9):
- Decidir qué capa atiende cada turno sin fragmentar la identidad de SERAPH:
    1) REFLEX: reflejos locales deterministas (High Five, STOP, Chronos, Math Studio rápido).
    2) REALTIME_CONVERSATION: charla natural, saludos, bromas, respuestas breves y multilingües
       de baja latencia (0.8–2.0 s), conservando íntegramente a Juan, memoria y personalidad SERAPH.
    3) SCIENTIFIC_COGNITION: matemáticas formales, física, simulaciones RK4, código, astronomía
       y herramientas científicas completas sin recortar profundidad ni precisión.
- Proveer un adaptador opcional no destructivo para Gemini Live API (`client.aio.live`, v1beta)
  conservando siempre el sistema de voz actual (Edge/Google/Piper) como ruta estable y respaldo.
"""
from __future__ import annotations

import asyncio
import re
import time
from typing import Any

from .. import config
from .multilingual import detect_language_info
from .pedagogy import PedagogyPlan

SCIENTIFIC_ESCALATION_RE = re.compile(
    r"\b(demuestra|demostraci[oó]n|teorema|deduce|derivad\w*|integral\w*|ecuaci[oó]n\s+diferencial|"
    r"runge[\s-]*kutta|rk4|tres\s+cuerpos|3\s+cuerpos|three[\s-]*body|gravitacional|simulaci[oó]n|simula\w*|"
    r"lagrang\w*|hamilton\w*|schr[oö]dinger|maxwell|navier|stokes|bernoulli|relatividad|lorentz|minkowski|"
    r"tensor\w*|m[eé]trica|matriz|autovalor|eigen\w*|fourier|laplace|bode|pid|rlc|circuito|algoritmo|"
    r"c[oó]digo|python|c\+\+|javascript|sql|aladin|nebulosa|galaxia|estrella|exoplaneta|gaia|simbad|jwst|"
    r"espectro|fotometr[ií]a|binomio|pit[aá]goras|recta\s+num[eé]rica|plano\s+cartesiano|fracci[oó]n|"
    r"prove|proof|theorem|derivative|integral|differential\s+equation|quantum|relativity|simulation|"
    r"beweise|ableitung|quanten|relativit[aä]t|berechne|d[eé]montre|calcule)\b",
    re.I,
)


def is_three_body_rk4_request(text: str) -> bool:
    q = (text or "").lower()
    has_bodies = bool(re.search(r"\b(tres\s+cuerpos|3\s+cuerpos|three[\s-]*body|drei[\s-]*k[oö]rper)\b", q))
    has_grav_or_rk4 = bool(re.search(r"\b(gravit\w*|runge[\s-]*kutta|rk4|[oó]rbit\w*|simul\w*)\b", q))
    return has_bodies and has_grav_or_rk4


def classify_cognitive_layer(
    text: str,
    *,
    fast_match: dict[str, Any] | None = None,
    plan: PedagogyPlan | None = None,
    has_tools: bool = False,
    active_science_context: bool = False,
) -> dict[str, Any]:
    """Determina la capa cognitiva óptima (REFLEX | REALTIME_CONVERSATION | SCIENTIFIC_COGNITION)."""
    lang_info = detect_language_info(text)
    if fast_match is not None:
        return {
            "layer": "REFLEX",
            "reason": f"fast_command:{fast_match.get('action', '')}",
            "language": lang_info["code"],
            "mixed_language": lang_info["mixed"],
            "escalated_from_realtime": False,
        }

    q = (text or "").strip()
    if is_three_body_rk4_request(q):
        return {
            "layer": "SCIENTIFIC_COGNITION",
            "reason": "three_body_rk4_simulation",
            "language": lang_info["code"],
            "mixed_language": lang_info["mixed"],
            "escalated_from_realtime": False,
        }

    # Auto-escalación al motor científico si aparecen temas complejos, herramientas, código, CAS o tarjetas
    needs_scientific = bool(
        SCIENTIFIC_ESCALATION_RE.search(q)
        or has_tools
        or (plan is not None and (plan.needs_cas or plan.needs_cards or plan.needs_lab or plan.is_code))
        or re.search(r"[=^\\]|\\frac|\\int|\\sum", q)
        or len(q) > 210
    )
    if needs_scientific:
        return {
            "layer": "SCIENTIFIC_COGNITION",
            "reason": "scientific_depth_or_tools_required",
            "language": lang_info["code"],
            "mixed_language": lang_info["mixed"],
            "escalated_from_realtime": True,
        }

    # Si hay contexto científico activo y el usuario hace seguimiento directo sobre él ("profundiza", "y la energía?", "demuestra el paso 2")
    if active_science_context and re.search(
        r"\b(energ[ií]a|momento|paso|ecuaci[oó]n|gr[aá]fica|trayectoria|resultado|deriva|error|profundiza|demuestra|verifica|energy|step|orbit|ergebnis)\b",
        q,
        re.I,
    ):
        return {
            "layer": "SCIENTIFIC_COGNITION",
            "reason": "active_scientific_followup",
            "language": lang_info["code"],
            "mixed_language": lang_info["mixed"],
            "escalated_from_realtime": True,
        }

    return {
        "layer": "REALTIME_CONVERSATION",
        "reason": "natural_low_latency_conversation",
        "language": lang_info["code"],
        "mixed_language": lang_info["mixed"],
        "escalated_from_realtime": False,
    }


class GeminiLiveAdapter:
    """Adaptador opcional y reversible para Gemini Live API (WebSocket bidireccional v1beta).

    Conserva la identidad SERAPH y la memoria compartida sin reemplazar el pipeline estable de voz.
    """

    PREFERRED_MODELS: tuple[str, ...] = (
        "gemini-3.1-flash-live-preview",
        "gemini-2.5-flash-native-audio-latest",
        "gemini-2.5-flash-native-audio-preview-12-2025",
    )

    def __init__(self) -> None:
        self.enabled: bool = False  # Opt-in explícito: nunca reemplaza el flujo estable por defecto
        self.discovered_models: list[str] = []
        self.selected_model: str = ""
        self.last_error: str = ""
        self.healthy: bool = True

    def discover_sync(self) -> dict[str, Any]:
        """Descubre modelos bidireccionales Gemini Live disponibles en la cuenta (v1beta)."""
        if not config.GEMINI_API_KEY:
            self.healthy = False
            self.last_error = "GEMINI_API_KEY no configurada."
            return self.status()
        try:
            from google import genai

            client = genai.Client(api_key=config.GEMINI_API_KEY, http_options={"api_version": "v1beta"})
            found: list[str] = []
            for m in client.models.list():
                acts = getattr(m, "supported_actions", []) or []
                nm = str(getattr(m, "name", "") or "").replace("models/", "")
                if "bidiGenerateContent" in acts or "live" in nm.lower() or "native-audio" in nm.lower():
                    if nm and nm not in found:
                        found.append(nm)
            self.discovered_models = found
            for pref in self.PREFERRED_MODELS:
                if pref in found:
                    self.selected_model = pref
                    break
            if not self.selected_model and found:
                self.selected_model = found[0]
            self.healthy = bool(self.selected_model)
            self.last_error = "" if self.healthy else "Sin modelos bidiGenerateContent listados."
        except Exception as exc:
            self.healthy = False
            self.last_error = f"{type(exc).__name__}: {str(exc)[:140]}"
        return self.status()

    async def send_realtime_text_turn(
        self,
        prompt: str,
        *,
        system_instruction: str,
        timeout_s: float = 8.0,
    ) -> dict[str, Any]:
        """Ejecuta un turno de baja latencia vía Gemini Live WebSocket si está habilitado, con fallo aislado."""
        if not config.GEMINI_API_KEY:
            return {"ok": False, "error": "GEMINI_API_KEY no configurada"}
        if not self.selected_model:
            await asyncio.to_thread(self.discover_sync)
        if not self.selected_model:
            return {"ok": False, "error": self.last_error or "Modelo Gemini Live no disponible"}

        t0 = time.perf_counter()
        try:
            from google import genai
            from google.genai import types

            client = genai.Client(api_key=config.GEMINI_API_KEY, http_options={"api_version": "v1beta"})
            cfg = types.LiveConnectConfig(
                response_modalities=["TEXT"],
                system_instruction=types.Content(parts=[types.Part.from_text(text=system_instruction)]),
            )
            chunks: list[str] = []
            async with asyncio.timeout(timeout_s):
                async with client.aio.live.connect(model=self.selected_model, config=cfg) as live_sess:
                    await live_sess.send_realtime_input(text=prompt)
                    async for msg in live_sess.receive():
                        sc = getattr(msg, "server_content", None)
                        if sc and getattr(sc, "model_turn", None):
                            for part in sc.model_turn.parts or []:
                                if getattr(part, "text", None):
                                    chunks.append(part.text)
                        if sc and getattr(sc, "turn_complete", False):
                            break
            text_out = "".join(chunks).strip()
            self.healthy = bool(text_out)
            return {
                "ok": bool(text_out),
                "text": text_out,
                "model": self.selected_model,
                "latency_ms": round((time.perf_counter() - t0) * 1000.0, 1),
            }
        except Exception as exc:
            self.healthy = False
            self.last_error = f"{type(exc).__name__}: {str(exc)[:140]}"
            return {"ok": False, "error": self.last_error}

    def status(self) -> dict[str, Any]:
        return {
            "transport": "gemini_live_v1beta" if self.enabled else "streaming_hybrid_default",
            "live_opt_in_enabled": self.enabled,
            "available": bool(self.selected_model or config.GEMINI_API_KEY),
            "selected_model": self.selected_model,
            "discovered_models": self.discovered_models[:8],
            "healthy": self.healthy,
            "fallback_voice_preserved": True,
            "last_error": self.last_error,
        }


gemini_live_adapter = GeminiLiveAdapter()
