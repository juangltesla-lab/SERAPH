"""Capa B — SERAPH Realtime Conversation Engine y clasificador de capas cognitivas.

Responsabilidades (Secciones 3B, 4, 6 y 9):
- Decidir qué capa atiende cada turno sin fragmentar la identidad de SERAPH:
    1) REFLEX: reflejos locales deterministas (STOP verbal, Chronos, Math Studio rápido, controles locales).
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

# Verbos de acción científica explícita (requieren cálculo, derivación, simulación, código u observatorio)
SCIENTIFIC_ACTION_RE = re.compile(
    r"\b(demuestra|demostraci[oó]n\s+formal|deduce|deriva(?:r|da)?(?:\s+el|\s+la|\s+las|\s+los|\s+de)?|"
    r"calcula(?:r|me)?|resuelve|integra(?:r|l\s+de)?|formula(?:r)?\s+(?:el|la|un|una)|linealiza\w*|"
    r"ecuaci[oó]n\s+diferencial|runge[\s-]*kutta|rk4|tres\s+cuerpos|3\s+cuerpos|three[\s-]*body|n[\s-]+cuerpos|"
    r"simulaci[oó]n|simula(?:r|me)?|contrasta\w*.*(?:newton|modelo|cuerpos|num[eé]ric)|"
    r"grafica(?:r|me)?|parametriza\w*|espacio\s+de\s+hilbert|espacio\s+de\s+fock|lagrangiano\s+de|"
    r"schr[oö]dinger|maxwell|navier[\s-]*stokes|bernoulli|transformada\s+de\s+(?:fourier|laplace)|"
    r"diagrama\s+de\s+bode|circuito\s+rlc|autovalor\w*|eigen\w*|matriz\s+de|tensor\s+de|"
    r"c[oó]digo|programa(?:r)?|script\s+en|python|c\+\+|javascript|sql|"
    r"aladin|nebulosa|galaxia|exoplaneta|gaia|simbad|jwst|fotometr[ií]a|espectro\s+de|"
    r"binomio\s+al\s+(?:cuadrado|cubo)|pit[aá]goras|recta\s+num[eé]rica|plano\s+cartesiano|"
    r"prove|proof|theorem|derive|derivative|integral|differential\s+equation|run\s+a\s+simulation|"
    r"beweise|ableitung|berechne|d[eé]montre|calcule)\b",
    re.I,
)

# Encuadre conversacional, emocional, social o de preparación estratégica (NO debe escalar por mención pasiva de física)
CONVERSATIONAL_CONTEXT_RE = re.compile(
    r"\b(c[oó]mo\s+(?:has\s+estado|est[aá]s|te\s+sientes|ves\s+eso|me\s+ves|la\s+ves)|"
    r"me\s+siento\s+(?:muy\s+)?(?:motivad|nervios|cansad|feliz|tranquil|preocupad|listo)|"
    r"estoy\s+(?:muy\s+)?(?:nervios|motivad|cansad|content|preocupad|listo)|"
    r"qu[eé]\s+tal\s+me\s+ve|ser[aá]\s+que\s+nos\s+da|vamos\s+a\s+trabajar|vamos\s+a\s+exponer|"
    r"qu[eé]\s+opinas|qu[eé]\s+dices|usted\s+qu[eé]\s+dice|nos\s+la\s+pueden\s+derrumbar|"
    r"no\s+la\s+pueden\s+derrumbar|por\s+qu[eé]\s+punto\s+se\s+pueden\s+meter|"
    r"te\s+(?:voy\s+a\s+llevar|llevo)\s+en\s+el\s+computador|me\s+lo\s+voy\s+a\s+llevar|"
    r"no\s+puedes?\s+meter\s+la\s+cucharada|ponerte\s+a\s+prueba|escane[aá]ndote|"
    r"hola|buenas|hey|qu[eé]\s+m[aá]s|parcero|parce|hermano|manito|papi|amigo|bro|"
    r"hello|hi\s+seraph|how\s+are\s+you|how\s+have\s+you\s+been|wie\s+geht|salut|bonjour)\b",
    re.I,
)

# Solicitudes de acción directa sobre la interfaz / laboratorio (recuperar o abrir simulación ya creada)
UI_LAB_ACTION_RE = re.compile(
    r"\b(mu[eé]strame\s+(?:la\s+simulaci[oó]n|eso\s+en\s+el\s+laboratorio|lo\s+que\s+hiciste)|"
    r"no\s+estoy\s+viendo\s+nada\s+en\s+el\s+laboratorio|"
    r"(?:dir[ií]gete|ve|ll[eé]vame|abre)\s+(?:al\s+|el\s+|ah[ií]\s+al\s+)?laboratorio|"
    r"show\s+me\s+the\s+simulation|open\s+the\s+lab)\b",
    re.I,
)

# Alias retrocompatible para pruebas existentes que importen SCIENTIFIC_ESCALATION_RE
SCIENTIFIC_ESCALATION_RE = SCIENTIFIC_ACTION_RE


def is_three_body_rk4_request(text: str) -> bool:
    q = (text or "").lower()
    has_bodies = bool(re.search(r"\b(tres\s+cuerpos|3\s+cuerpos|three[\s-]*body|drei[\s-]*k[oö]rper)\b", q))
    has_grav_or_rk4 = bool(re.search(r"\b(gravit\w*|runge[\s-]*kutta|rk4|[oó]rbit\w*|simul\w*)\b", q))
    return has_bodies and has_grav_or_rk4


def is_ui_lab_recovery_request(text: str) -> bool:
    """Detecta solicitudes de acción directa para mostrar/abrir una simulación en el laboratorio."""
    q = (text or "").strip()
    if not q:
        return False
    return bool(UI_LAB_ACTION_RE.search(q))


def classify_cognitive_layer(
    text: str,
    *,
    fast_match: dict[str, Any] | None = None,
    plan: PedagogyPlan | None = None,
    has_tools: bool = False,
    active_science_context: bool = False,
) -> dict[str, Any]:
    """Determina la capa cognitiva óptima (REFLEX | REALTIME_CONVERSATION | SCIENTIFIC_COGNITION)
    según la INTENCIÓN COMUNICATIVA REAL, jamás por simple presencia de palabras científicas o longitud."""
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
    if is_ui_lab_recovery_request(q):
        return {
            "layer": "REFLEX",
            "reason": "ui_lab_recovery_action",
            "language": lang_info["code"],
            "mixed_language": lang_info["mixed"],
            "escalated_from_realtime": False,
        }

    if is_three_body_rk4_request(q):
        return {
            "layer": "SCIENTIFIC_COGNITION",
            "reason": "three_body_rk4_simulation",
            "language": lang_info["code"],
            "mixed_language": lang_info["mixed"],
            "escalated_from_realtime": False,
        }

    has_explicit_science = bool(
        SCIENTIFIC_ACTION_RE.search(q)
        or re.search(r"[=^\\]|\\frac|\\int|\\sum", q)
        or (plan is not None and (plan.needs_cas or plan.is_code or plan.needs_lab or plan.intent in {"demostracion", "resolucion", "verificacion_dimensional"}))
    )
    # Preguntas de consejo/opinión sobre llevar o hablar de una simulación ("¿tú crees que conviene llevar una simulación?")
    # no son órdenes de ejecución ni derivación.
    if has_explicit_science and re.search(
        r"\b(?:t[uú]\s+crees\s+que\s+conviene|conviene\s+llevar|valdr[ií]a\s+la\s+pena\s+llevar|qu[eé]\s+te\s+parece\s+si\s+llevo)\b",
        q,
        re.I,
    ) and not re.search(r"\b(deriva|formula|calcula|resuelve|ejecuta|haz\s+una\s+simulaci[oó]n|simula\s+)\b", q, re.I):
        has_explicit_science = False
    has_conversational_frame = bool(CONVERSATIONAL_CONTEXT_RE.search(q))

    # 1. Si hay petición científica explícita (derivar, simular, contrastar numéricamente, demostrar, código, ecuaciones):
    # SIEMPRE preservar toda la profundidad y presupuesto del motor científico.
    if has_explicit_science:
        return {
            "layer": "SCIENTIFIC_COGNITION",
            "reason": "explicit_scientific_computation_or_derivation",
            "language": lang_info["code"],
            "mixed_language": lang_info["mixed"],
            "escalated_from_realtime": True,
        }

    # 2. Herramientas ejecutivas/operativas activas tienen prioridad sobre charla rápida para jamás dejar ciego al modelo
    if has_tools:
        return {
            "layer": "SCIENTIFIC_COGNITION",
            "reason": "tools_required",
            "language": lang_info["code"],
            "mixed_language": lang_info["mixed"],
            "escalated_from_realtime": True,
        }

    # 3. Si el encuadre es conversacional, emocional, preparatorio o de conferencia (p. ej. "estoy nervioso por exponer
    # nuestra hipótesis gravitacional en Palmira" o "qué tal nos ves para el jueves"): mantener ruta rápida contextual
    # CON identidad, personalidad y memoria de Juan, sin disparar derivaciones ni ensayos largos.
    if has_conversational_frame:
        return {
            "layer": "REALTIME_CONVERSATION",
            "reason": "contextual_conversational_intent",
            "language": lang_info["code"],
            "mixed_language": lang_info["mixed"],
            "escalated_from_realtime": False,
        }

    # 4. Ciencia estructurada con tarjetas pedagógicas
    if plan is not None and plan.needs_cards:
        return {
            "layer": "SCIENTIFIC_COGNITION",
            "reason": "structured_science_required",
            "language": lang_info["code"],
            "mixed_language": lang_info["mixed"],
            "escalated_from_realtime": True,
        }

    # 4. Seguimiento científico directo cuando hay una demostración o simulación activa
    if active_science_context and re.search(
        r"\b(energ[ií]a|momento|hamiltoniano|lagrangiano|paso\s+\d|ecuaci[oó]n|gr[aá]fica|trayectoria|deriva|error\s+relativo|profundiza|demuestra|verifica|energy|step|orbit|ergebnis)\b",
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
