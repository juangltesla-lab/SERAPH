"""FastCommandRouter, política de intención docente (TEACHING_ASSISTANT) y spotter local Vosk.

Objetivos (Secciones 3 y 4):
- Clasificar cada turno en: STOP | ACTION | SHORT_ANSWER | EXPLANATION | MULTISTEP_TASK.
- Resolver determinísticamente comandos frecuentes de aula sin invocar al LLM (< 50 ms).
- Detectar palabras de interrupción rápida («detente», «para», «silencio», «pausa», «siguiente paso»)
  localmente con Vosk gramaticalmente restringido (~25 ms offline) sin esperar los 4 s de silencio.
- Convertir expresiones matemáticas habladas en español («equis al cuadrado», «seno de equis»)
  a sintaxis SymPy segura para graficación directa inmediata.
"""
from __future__ import annotations

import json
import re
import threading
import unicodedata
from typing import Any

from .. import config
from .chronos import parse_chronos_command
from .conference_mode import parse_conference_command
from .settings_controller import parse_settings_fast_command
from ..neural_archive.tools import parse_archive_fast_command
from .math_scene_dsl import (
    compose_dsl_from_prompt,
    is_silent_only_request,
    mutate_active_dsl_scene,
)
from .multilingual import normalize_multilingual_intent

# ---------------------------------------------------------------------------
# 1. Normalización y clasificación de intención docente (Sección 3)
# ---------------------------------------------------------------------------

def _norm(text: str) -> str:
    clean = "".join(
        c for c in unicodedata.normalize("NFD", str(text or "").strip())
        if not unicodedata.combining(c)
    )
    clean = re.sub(r"^[¿¡\s]+", "", clean)
    clean = re.sub(r"^(?:hola\s+|oye\s+|ok\s+|bueno\s+|a\s+ver\s+)?(?:seraph|seraf|serap)\b\s*[,.:;!¡¿?]*\s*", "", clean, flags=re.I)
    clean = re.sub(r"^(?:por\s+favor\s*[,.:;]?\s*)+", "", clean, flags=re.I)
    clean = re.sub(r"(?:\s*[,.:;]?\s*por\s+favor)+$", "", clean, flags=re.I)
    return re.sub(r"[¿?¡!.,;]+$", "", clean).strip().lower()


ACTION_VERBS_RE = (
    r"\b(?:demuestra|demostracion|muestra|muestrame|ilustra|abre|abreme|visualiza|visualizacion|"
    r"representa|representacion|simula|simulame|simulacion|haz|hazme|pon|ponme|crea|construye|"
    r"genera|ensename|quiero\s+ver|vamos\s+a\s+ver|puedes\s+(?:hacer|mostrar|simular|abrir|poner)|"
    r"resuelve|suma|resta|grafica|dibuja|traza)\b"
)


def detect_math_studio_scene(text: str) -> dict[str, Any] | None:
    """Detecta de forma determinista cualquier escena implementada de SERAPH Math Studio.

    Funciona incluso con muletillas habladas («hazme la simulación, la representación del binomio al cuadrado»),
    variantes de STT y solicitudes largas o explicativas (para garantizar que la pizarra SIEMPRE se abra).
    """
    q = _norm(text)
    if not q:
        return None
    has_action = bool(re.search(ACTION_VERBS_RE, q))

    # 1. Binomio al cuadrado (a+b)^2
    if re.search(
        r"\b(?:binomio\s+(?:al\s+)?cuadrado|cuadrado\s+de\s+un\s+binomio|"
        r"(?:a\s*\+\s*b|a\s+mas\s+b)\s*(?:\^2|\*\*2|al\s+cuadrado))\b",
        q,
    ) or re.search(r"\(\s*a\s*\+\s*b\s*\)\s*(?:\^2|\*\*2|²|al\s+cuadrado)", q):
        return {
            "action": "open_math_scene",
            "scene_id": "binomial_square",
            "parameters": {"a": 3, "b": 2},
            "intent_class": "ACTION",
            "requires_ack": True,
            "reply": "Demostración geométrica del binomio al cuadrado lista en el primer paso.",
        }

    # 2. Binomio al cubo (a+b)^3
    if re.search(
        r"\b(?:binomio\s+(?:al\s+)?cubo|cubo\s+de\s+un\s+binomio|"
        r"(?:a\s*\+\s*b|a\s+mas\s+b)\s*(?:\^3|\*\*3|al\s+cubo))\b",
        q,
    ) or re.search(r"\(\s*a\s*\+\s*b\s*\)\s*(?:\^3|\*\*3|³|al\s+cubo)", q):
        return {
            "action": "open_math_scene",
            "scene_id": "binomial_cube",
            "parameters": {"a": 2, "b": 1},
            "intent_class": "ACTION",
            "requires_ack": True,
            "reply": "Binomio al cubo cargado en su primera etapa.",
        }

    # 3. Teorema de Pitágoras
    if re.search(r"\b(?:pitagoras|teorema\s+de\s+pitagoras)\b", q) and (has_action or len(q) <= 42):
        return {
            "action": "open_math_scene",
            "scene_id": "pythagorean_rearrangement",
            "parameters": {"a": 3, "b": 4},
            "intent_class": "ACTION",
            "requires_ack": True,
            "reply": "Demostración visual de Pitágoras abierta en el paso inicial.",
        }

    # 4. Diferencia de cuadrados
    if re.search(r"\b(?:diferencia\s+de\s+cuadrados|a\^2\s*-\s*b\^2|a\s+al\s+cuadrado\s+menos\s+b\s+al\s+cuadrado)\b", q):
        return {
            "action": "open_math_scene",
            "scene_id": "difference_of_squares",
            "parameters": {"a": 5, "b": 2},
            "intent_class": "ACTION",
            "requires_ack": True,
            "reply": "Diferencia de cuadrados abierta en el paso inicial.",
        }

    # 5. Recta numérica y enteros negativos
    if re.search(r"\b(?:enteros\s+negativos|recta\s+numerica)\b", q) and (has_action or len(q) <= 45):
        return {
            "action": "open_math_scene",
            "scene_id": "number_line_integers",
            "parameters": {"a": -3, "b": -5},
            "intent_class": "ACTION",
            "requires_ack": True,
            "reply": "Recta numérica con enteros negativos lista.",
        }

    # 6. Fracciones visuales / denominador común
    if re.search(r"\b(?:1/2\s*\+\s*1/3|un\s+medio\s+mas\s+un\s+tercio|denominador\s+comun|suma\s+de\s+fracciones|fracciones)\b", q) and (has_action or len(q) <= 45):
        return {
            "action": "open_math_scene",
            "scene_id": "fractions_visual",
            "parameters": {"n1": 1, "d1": 2, "n2": 1, "d2": 3, "op": "add"},
            "intent_class": "ACTION",
            "requires_ack": True,
            "reply": "Escena de fracciones con denominador común lista.",
        }

    # 7. Jerarquía de operaciones / paréntesis
    if re.search(r"\b(?:jerarquia\s+de\s+operaciones|orden\s+de\s+operaciones|uso\s+de\s+parentesis|parentesis\s+y\s+signos)\b", q):
        return {
            "action": "open_math_scene",
            "scene_id": "order_of_operations",
            "parameters": {"preset": "nested_neg"},
            "intent_class": "ACTION",
            "requires_ack": True,
            "reply": "Jerarquía de operaciones abierta en el paso inicial.",
        }

    # 8. Leyes de exponentes / potencias
    if re.search(r"\b(?:ley(?:es)?\s+de\s+(?:los\s+)?exponentes|ley(?:es)?\s+de\s+potencias)\b", q):
        return {
            "action": "open_math_scene",
            "scene_id": "exponent_laws",
            "parameters": {"base": 2, "m": 3, "n": 2, "law": "product"},
            "intent_class": "ACTION",
            "requires_ack": True,
            "reply": "Escena de leyes de exponentes lista.",
        }

    # 9. Simplificación de radicales
    m_rad = re.search(r"(?:simplifica\w*|radical\w*|escena|simula\w*|muestra\w*).*?(?:raiz(?:\s+cuadrada)?\s+de\s+|sqrt\s*\(\s*)(\d+)", q)
    if m_rad:
        return {
            "action": "open_math_scene",
            "scene_id": "radical_simplification",
            "parameters": {"radicand": int(m_rad.group(1))},
            "intent_class": "ACTION",
            "requires_ack": True,
            "reply": f"Simplificación de raíz de {m_rad.group(1)} lista.",
        }

    # 10. Simplificación racional con hueco de dominio
    if re.search(r"\(\s*x\s*(?:\^2|\*\*2|²)\s*-\s*9\s*\)\s*/\s*\(\s*x\s*-\s*3\s*\)|fraccion(?:es)?\s+algebraica|simplificacion\s+racional", q):
        return {
            "action": "open_math_scene",
            "scene_id": "rational_simplification",
            "parameters": {"a": 3},
            "intent_class": "ACTION",
            "requires_ack": True,
            "reply": "Simplificación racional con restricción de dominio lista.",
        }

    # 11. Balanza virtual de ecuaciones
    if re.search(r"\b(?:balanza\s+(?:virtual|de\s+ecuaciones|algebraica)|despeje\s+de\s+variables)\b", q):
        return {
            "action": "open_math_scene",
            "scene_id": "balance_equation",
            "parameters": {"a": 2, "b": 3, "c": 11},
            "intent_class": "ACTION",
            "requires_ack": True,
            "reply": "Balanza virtual de ecuaciones lista.",
        }

    # 12. Primos / MCM / MCD
    if re.search(r"\b(?:factorizacion\s+prima|minimo\s+comun\s+multiplo|maximo\s+comun\s+divisor|mcm\s+y\s+mcd)\b", q) and has_action:
        return {
            "action": "open_math_scene",
            "scene_id": "primes_lcm_gcd",
            "parameters": {"a": 12, "b": 18},
            "intent_class": "ACTION",
            "requires_ack": True,
            "reply": "Escena de factorización prima, MCM y MCD lista.",
        }

    # 13. Porcentajes y proporcionalidad
    if re.search(r"\b(?:porcentajes?\s+y\s+proporcionalidad|cuadricula\s+de\s+porcentaje)\b", q) and has_action:
        return {
            "action": "open_math_scene",
            "scene_id": "ratios_percentages",
            "parameters": {"percent": 35, "base": 200},
            "intent_class": "ACTION",
            "requires_ack": True,
            "reply": "Escena visual de porcentajes y proporcionalidad lista.",
        }

    # 14. Multiplicación / factorización de polinomios (modelo de áreas)
    if re.search(r"\b(?:factorizacion\s+de\s+polinomios|multiplicacion\s+de\s+polinomios|modelo\s+de\s+areas)\b", q) and has_action:
        return {
            "action": "open_math_scene",
            "scene_id": "polynomial_ops",
            "parameters": {"p": 2, "q": 3},
            "intent_class": "ACTION",
            "requires_ack": True,
            "reply": "Modelo geométrico de polinomios listo.",
        }

    return None


STOP_PATTERNS = re.compile(
    r"^(?:detente|deten(?:er)?(?:\s+todo|\s+la\s+explicacion|\s+la\s+voz)?|"
    r"para(?:\s+todo|\s+ya|\s+la\s+explicacion|\s+un\s+momento)?|"
    r"silencio|callate|basta|alto|cancela(?:r)?(?:\s+todo)?|interrumpe)$",
    re.I,
)

EXPLANATION_PATTERNS = re.compile(
    r"\b(explica(?:me)?\s+(?:detalladamente|a\s+fondo|paso\s+a\s+paso|por\s+que|como\s+funciona|la\s+demostracion|todo)|"
    r"desarrolla\s+(?:la\s+explicacion|en\s+detalle|completamente)|"
    r"profundiza|dame\s+una\s+explicacion\s+(?:extensa|detallada|completa)|"
    r"justifica\s+rigurosamente|demuestra\s+formalmente)\b",
    re.I,
)

MULTISTEP_CONNECTORS = re.compile(
    r"\b(y\s+(?:despues|luego|tambien|activa|muestra|grafica|analiza|simula|compara|busca|calcula)|"
    r"primero\s+.+\s+luego|ademas\s+(?:activa|muestra|grafica|calcula))\b",
    re.I,
)


_STEP_BREAK = re.compile(
    r"(?:[.;,]\s*|\s+(?:y|e|despu[eé]s|luego|adem[aá]s|finalmente)\s+)"
    r"(?:(?:y|despu[eé]s|luego|adem[aá]s|finalmente|por\s+[uú]ltimo|tambi[eé]n)[,\s]+)*"
    r"(?=(?:activa|desactiva|enciende|apaga|abre|cierra|sube|baja|ajusta|pon|pausa|reanuda|"
    r"muestra|mu[eé]stra\w*|representa|genera|crea|ilustra|dibuja|simula|grafica|a[nñ]ade|agrega|"
    r"explica\w*|expl[ií]ca\w*|calcula\w*|analiza\w*|deriva\w*|desarrolla\w*|compara\w*|"
    r"busca|enfoca|centra|encuentra|lista|recupera|guarda|cambia|mueve|desplaza|ajusta|anima|resuelve|demuestra|verifica|modifica|quiero|necesito)\b)", re.I,
)


def request_steps(text: str) -> list[str]:
    """Mantener las expresiones, coordenadas y unidades dentro de su propia instrucción."""
    if "\x60\x60\x60" in text or re.search(r"\b(?:si|cuando)\s+.+\b(?:entonces|solo si)\b", text, re.I):
        return [text]
    body = re.sub(r"^(?:(?:[¿¡\s]*)(?:seraph|seraf|oye|por favor|primero|para empezar)[,\s]+)+", "", text, flags=re.I)
    parts = [p.strip() for p in _STEP_BREAK.split(body) if p.strip()]
    if len(parts) < 2:
        return [text]
    parts[0] = re.sub(r"^(?:primero|para empezar)[,\s]+", "", parts[0], flags=re.I)
    return parts


def classify_teaching_intent(
    text: str,
    *,
    fast_match: dict[str, Any] | None = None,
    teaching_mode: bool = False,
    executive_state: Any = None,
) -> str:
    """Clasifica el turno en STOP | ACTION | SHORT_ANSWER | EXPLANATION | MULTISTEP_TASK."""
    q = _norm(text)
    if not q:
        return "SHORT_ANSWER"
    if STOP_PATTERNS.fullmatch(q):
        return "STOP"
    if fast_match is not None:
        return str(fast_match.get("intent_class") or "ACTION")
    if EXPLANATION_PATTERNS.search(q):
        return "EXPLANATION"
    if MULTISTEP_CONNECTORS.search(q):
        return "MULTISTEP_TASK"
    # Peticiones ejecutivas o referencias operativas activas (Secciones 2 y 3) jamás se degradan a SHORT_ANSWER
    from .executive_engine import is_executive_or_contextual_request
    if is_executive_or_contextual_request(text, executive_state):
        return "ACTION"
    # Peticiones imperativas cortas que disparan una herramienta concreta
    if re.match(
        r"^(?:grafica|dibuja|traza|abre|abrir|muestra|activa|desactiva|oculta|quita|cambia|ajusta|"
        r"pon|navega|ve\s+a|apunta\s+a|centra|enfoca|busca|captura|minimiza|maximiza|restaura|"
        r"analiza\s+lo\s+que\s+estoy\s+senalando|demuestra\s+geometricamente|ilustra|representa|simplifica)\b",
        q,
    ):
        return "ACTION"
    # En modo docente, cualquier pregunta ordinaria sin solicitud explícita de detalle -> SHORT_ANSWER
    if teaching_mode or len(q) <= 90:
        return "SHORT_ANSWER"
    return "EXPLANATION"


# ---------------------------------------------------------------------------
# 2. Conversión determinista de expresión matemática hablada en español -> SymPy
# ---------------------------------------------------------------------------

def spoken_spanish_to_expr(raw: str) -> str:
    """Convierte frases habladas («equis al cuadrado menos dos equis») a sintaxis SymPy segura."""
    s = _norm(raw)
    if not s:
        return ""
    # Quitar prefijos verbales
    s = re.sub(r"^(?:la\s+funcion\s+)?(?:f\s+de\s+x\s+igual\s+a\s+|y\s+igual\s+a\s+|f\s*\(\s*x\s*\)\s*=\s*|y\s*=\s*)", "", s)
    # Reemplazos léxicos españoles ordenados de mayor a menor longitud
    repls = [
        (r"\bequis\b", "x"),
        (r"\bi\s+griega\b|\bye\b", "y"),
        (r"\bal\s+cuadrado\b", "**2"),
        (r"\bal\s+cubo\b", "**3"),
        (r"\ba\s+la\s+(?:cuarta|cuatro|4)\b", "**4"),
        (r"\ba\s+la\s+(?:quinta|cinco|5)\b", "**5"),
        (r"\belevado\s+a\s+la\s+", "**"),
        (r"\belevado\s+a\s+", "**"),
        (r"\braiz\s+cuadrada\s+de\s+([a-z0-9.]+)", r"sqrt(\1)"),
        (r"\braiz\s+de\s+([a-z0-9.]+)", r"sqrt(\1)"),
        (r"\bseno\s+de\s+([a-z0-9.*+\-/^()]+)", r"sin(\1)"),
        (r"\bcoseno\s+de\s+([a-z0-9.*+\-/^()]+)", r"cos(\1)"),
        (r"\btangente\s+de\s+([a-z0-9.*+\-/^()]+)", r"tan(\1)"),
        (r"\blogaritmo\s+(?:natural\s+)?de\s+([a-z0-9.*+\-/^()]+)", r"log(\1)"),
        (r"\bexponencial\s+de\s+([a-z0-9.*+\-/^()]+)", r"exp(\1)"),
        (r"\bvalor\s+absoluto\s+de\s+([a-z0-9.*+\-/^()]+)", r"abs(\1)"),
        (r"\bmas\b", "+"),
        (r"\bmenos\b", "-"),
        (r"\bpor\b", "*"),
        (r"\bentre\b|\bdividido(?:\s+por|\s+entre)?\b|\bsobre\b", "/"),
        (r"\bpi\b", "pi"),
        (r"\buno\b", "1"),
        (r"\bdos\b", "2"),
        (r"\btres\b", "3"),
        (r"\bcuatro\b", "4"),
        (r"\bcinco\b", "5"),
        (r"\bseis\b", "6"),
        (r"\bsiete\b", "7"),
        (r"\bocho\b", "8"),
        (r"\bnueve\b", "9"),
        (r"\bdiez\b", "10"),
    ]
    for pat, rep in repls:
        s = re.sub(pat, rep, s)
    s = s.replace("^", "**").replace("²", "**2").replace("³", "**3").replace("−", "-")
    # Multiplicación implícita segura: `2 x` -> `2*x`, `2x` -> `2*x`
    s = re.sub(r"(\d)\s*x\b", r"\1*x", s)
    s = re.sub(r"\bx\s*\*\*\s*(\d)", r"x**\1", s)
    s = re.sub(r"\s+", " ", s).strip(" .,;:")
    return s


# ---------------------------------------------------------------------------
# 3. FastCommandRouter (Sección 4 — ejecución determinista sin LLM)
# ---------------------------------------------------------------------------

class FastCommandRouter:
    """Enrutador determinista de baja latencia para instrucciones frecuentes de aula."""

    def route(
        self,
        text: str,
        *,
        active_scene: dict[str, Any] | None = None,
        chronos_state: dict[str, Any] | None = None,
    ) -> dict[str, Any] | None:
        q = _norm(text)
        if not q:
            return None

        silent_only = is_silent_only_request(text)

        # A. STOP inmediato e intenciones operativas multilingües normalizadas (es, en, fr, de, it, pt, ja)
        if STOP_PATTERNS.fullmatch(q):
            return {
                "action": "hard_stop",
                "canonical_intent": "STOP",
                "intent_class": "STOP",
                "requires_ack": False,
                "reply": "",
            }
        multi_cmd = normalize_multilingual_intent(text)
        if multi_cmd is not None and multi_cmd.get("action") == "hard_stop":
            return multi_cmd

        # A0. Modo CONFERENCE / SILENT_LISTENING (exposición científica y silencio persistente — Secciones 7 y 12)
        conf_cmd = parse_conference_command(text)
        if conf_cmd is not None:
            return {
                **conf_cmd,
                "canonical_intent": "CONFERENCE_MODE",
                "intent_class": "ACTION",
                "requires_ack": True,
                "silent": silent_only,
                "reply": "" if silent_only else str(conf_cmd.get("reply") or ""),
            }

        # Las consultas explícitas de la bóveda tienen precedencia sobre el laboratorio.
        if re.search(r"\b(?:obsidiana?|ophanim|off?ani[mn]?|neural archive|boveda)\b", q):
            from app.system_agent import is_desktop_os_agent_enabled
            if is_desktop_os_agent_enabled():
                direct = parse_archive_fast_command(text)
                if direct and direct["tool_name"].startswith("archive."):
                    return direct

        from .lesson_motion import motion_command
        motion = motion_command(q)
        if motion:
            if motion["action"] == "sci3d_build":
                motion["prompt"] = text.strip()
            return {**motion, "silent": silent_only, "intent_class": "ACTION"}

        if re.search(r"\b(?:onda\s+electromagnetica|vector\s+de\s+poynting|taza\s+topologica)\b", q) and re.search(
            r"\b(?:muestr\w*|ilustr\w*|dibuj\w*|genera\w*|represent\w*|visualiza\w*|simula\w*|laboratorio|3d)\b", q
        ) and not re.search(r"\b(?:no\s+(?:quiero|muestres|dibujes)|2d|cad|codigo)\b", q):
            return {"action": "sci3d_build", "prompt": text.strip(), "intent_class": "ACTION",
                    "requires_ack": True, "silent": is_silent_only_request(text)}
        if len(q) > 420:
            return None

        # A0b. Apertura/recuperación directa del laboratorio y última simulación (Prueba 8 — sin 2 llamadas LLM)
        if re.search(
            r"\b(?:no\s+estoy\s+viendo\s+nada\s+en\s+el\s+laboratorio|"
            r"muestrame\s+(?:la\s+simulacion(?!\s+(?:de|del|sobre|para|con)\b)|eso\s+en\s+el\s+laboratorio|lo\s+que\s+(?:hiciste|simulaste|acab\w*\s+de\s+(?:hacer|realizar)))|"
            r"(?:dirigete|llevame|ve|abre)\s+(?:al\s+|el\s+|ahi\s+al\s+)?laboratorio(?:\s+y\s+muestra\w*)?|"
            r"show\s+me\s+the\s+simulation|open\s+the\s+lab)\b",
            q,
        ) and not re.search(r"\b(binomio|pitagoras|recta\s+numerica|fracciones|aladin|andromeda|orion)\b", q):
            return {
                "action": "show_active_simulation",
                "canonical_intent": "OPEN_LAB_SIMULATION",
                "intent_class": "ACTION",
                "requires_ack": True,
                "silent": silent_only,
                "reply": "" if silent_only else "Abriendo la simulación en el laboratorio ahora mismo.",
            }

        # A1. SERAPH Chronos — Temporizador holográfico por lenguaje natural (prioridad directa local)
        chronos_cmd = parse_chronos_command(text, chronos_state=chronos_state)
        if chronos_cmd is not None:
            if silent_only:
                chronos_cmd = dict(chronos_cmd, reply="", silent=True)
            return chronos_cmd

        # A2b. Otras intenciones operativas multilingües (pausa, continúa, volumen, paso siguiente/anterior en 7 idiomas)
        if multi_cmd is not None and multi_cmd.get("action") in {"pause_all", "resume_all", "studio_or_card_step", "volume_step"}:
            if silent_only:
                multi_cmd = dict(multi_cmd, reply="", silent=True)
            return multi_cmd

        # A3. Narración audiovisual sincronizada de la escena activa ("Explícalo", "Nárralo")
        if active_scene and active_scene.get("engine") == "dsl_continuous" and re.fullmatch(
            r"(?:ahora\s+)?(?:explicalo|explicamelo|explicala|explicamela|narralo|narra\s+la\s+escena|"
            r"explica(?:me)?\s+(?:esta\s+escena|lo\s+que\s+vemos|esto|esta\s+demostracion|la\s+animacion|"
            r"la\s+demostracion|pitagoras|el\s+teorema\s+de\s+pitagoras|el\s+binomio|la\s+recta|el\s+plano))(?:\s+paso\s+a\s+paso)?",
            q,
        ):
            return {
                "action": "narrate_active_scene",
                "intent_class": "EXPLANATION",
                "requires_ack": True,
                "reply": "",
            }

        # A4. Mutación incremental contextual sobre escena MathSceneDSL activa (PRUEBA E y Secciones 7-8)
        if active_scene and active_scene.get("engine") == "dsl_continuous":
            mut = mutate_active_dsl_scene(active_scene, text)
            if mut is not None:
                if mut.get("kind") == "timeline_control":
                    tl_extra = {k: v for k, v in mut.items() if k not in {"kind", "reply", "request_id"}}
                    return {
                        "action": "math_studio_timeline",
                        **tl_extra,
                        "intent_class": "ACTION",
                        "requires_ack": True,
                        "silent": silent_only,
                        "reply": "" if silent_only else str(mut.get("reply") or "Listo."),
                    }
                return {
                    "action": "mutate_dsl_scene",
                    "scene": mut["scene"],
                    "preserve_time": bool(mut.get("preserve_time", True)),
                    "morph": True,
                    "seek_to_new_action": bool(mut.get("seek_to_new_action", False)),
                    "intent_class": "ACTION",
                    "requires_ack": True,
                    "silent": silent_only,
                    "reply": "" if silent_only else str(mut.get("reply") or "Listo."),
                }

        # A5. SettingsController determinista (cámara, gestos 3D, sensibilidad, volumen, módulos, sensores)
        set_cmd = parse_settings_fast_command(text)
        if set_cmd is not None:
            return set_cmd

        # B. Pausa / Continúa / Navegación / Velocidad / Reinicio
        if re.fullmatch(r"pausa(?:r)?(?:\s+la\s+(?:animacion|explicacion|demostracion))?", q):
            return {"action": "pause_all", "intent_class": "ACTION", "requires_ack": True, "reply": "" if silent_only else "Pausado."}
        if re.fullmatch(r"(?:continua|continuar|sigue|reanuda|reanudar|reproduce|reproducir)(?:\s+(?:la\s+(?:animacion|explicacion|demostracion)|desde\s+donde\s+quedamos))?", q):
            return {"action": "resume_all", "intent_class": "ACTION", "requires_ack": True, "reply": "" if silent_only else "Seguimos."}
        if re.fullmatch(r"(?:siguiente\s+paso|avanza(?:\s+un\s+paso|\s+al\s+siguiente\s+paso)?|paso\s+siguiente|siguiente\s+etapa)", q):
            return {"action": "studio_or_card_step", "delta": 1, "intent_class": "ACTION", "requires_ack": True, "reply": "" if silent_only else "Siguiente."}
        if re.fullmatch(r"(?:paso\s+anterior|retrocede(?:\s+un\s+paso)?|anterior\s+paso|etapa\s+anterior|regresa\s+al\s+momento\s+anterior)", q):
            return {"action": "studio_or_card_step", "delta": -1, "intent_class": "ACTION", "requires_ack": True, "reply": "" if silent_only else "Anterior."}
        if re.fullmatch(r"(?:reinicia|reiniciar|empieza\s+de\s+nuevo|vuelve\s+al\s+inicio\s+de\s+la\s+animacion)(?:\s+(?:la\s+(?:animacion|escena|demostracion)))?", q):
            return {"action": "studio_restart", "intent_class": "ACTION", "requires_ack": True, "reply": "" if silent_only else "Reiniciado."}
        if re.search(r"\b(?:reduce\s+(?:la|su)\s+velocidad|mas\s+lento|mas\s+despacio|baja\s+(?:la|su)\s+velocidad)\b", q):
            return {"action": "adjust_speed", "factor": 0.55, "speed": 0.5, "intent_class": "ACTION", "requires_ack": True, "reply": "" if silent_only else "Velocidad reducida."}
        if re.search(r"\b(?:aumenta\s+(?:la|su)\s+velocidad|mas\s+rapido|acelera\s+(?:la\s+animacion|la\s+particula)?)\b", q):
            return {"action": "adjust_speed", "factor": 1.75, "speed": 1.5, "intent_class": "ACTION", "requires_ack": True, "reply": "" if silent_only else "Velocidad aumentada."}
        if re.search(r"\bvelocidad\s+normal\b", q):
            return {"action": "adjust_speed", "factor": 1.0, "speed": 1.0, "reset": True, "intent_class": "ACTION", "requires_ack": True, "reply": "" if silent_only else "Velocidad normal."}

        # C. Controles directos de cálculo (derivada, segunda derivada, tangente, secante, zoom, vista)
        if re.fullmatch(r"(?:activa|activar|muestra|mostrar|enciende|pon)\s+(?:la\s+)?(?:primera\s+)?derivada", q):
            return {"action": "calculus_toggle", "field": "show_derivative", "value": True, "intent_class": "ACTION", "requires_ack": True, "reply": "Primera derivada activada."}
        if re.fullmatch(r"(?:oculta|ocultar|desactiva|desactivar|quita|quitar|apaga)\s+(?:la\s+)?(?:primera\s+)?derivada", q):
            return {"action": "calculus_toggle", "field": "show_derivative", "value": False, "intent_class": "ACTION", "requires_ack": True, "reply": "Derivada oculta."}
        if re.fullmatch(r"(?:activa|activar|muestra|mostrar|pon)\s+(?:la\s+)?segunda\s+derivada", q):
            return {"action": "calculus_toggle", "field": "show_second_derivative", "value": True, "intent_class": "ACTION", "requires_ack": True, "reply": "Segunda derivada activada."}
        if re.fullmatch(r"(?:oculta|ocultar|desactiva|desactivar|quita)\s+(?:la\s+)?segunda\s+derivada", q):
            return {"action": "calculus_toggle", "field": "show_second_derivative", "value": False, "intent_class": "ACTION", "requires_ack": True, "reply": "Segunda derivada oculta."}
        if re.fullmatch(r"(?:muestra|mostrar|activa|activar|pon)\s+(?:la\s+)?(?:recta\s+)?tangente", q):
            return {"action": "calculus_toggle", "field": "show_tangent", "value": True, "intent_class": "ACTION", "requires_ack": True, "reply": "Tangente activada."}
        if re.fullmatch(r"(?:oculta|ocultar|desactiva|desactivar|quita)\s+(?:la\s+)?(?:recta\s+)?tangente", q):
            return {"action": "calculus_toggle", "field": "show_tangent", "value": False, "intent_class": "ACTION", "requires_ack": True, "reply": "Tangente oculta."}
        if re.fullmatch(r"(?:muestra|mostrar|activa|activar|pon)\s+(?:la\s+)?(?:recta\s+)?secante", q):
            return {"action": "calculus_toggle", "field": "show_secant", "value": True, "intent_class": "ACTION", "requires_ack": True, "reply": "Secante activada."}
        if re.fullmatch(r"(?:oculta|ocultar|desactiva|desactivar|quita)\s+(?:la\s+)?(?:recta\s+)?secante", q):
            return {"action": "calculus_toggle", "field": "show_secant", "value": False, "intent_class": "ACTION", "requires_ack": True, "reply": "Secante oculta."}
        if re.fullmatch(r"(?:amplia|ampliar|acerca|acercar|haz\s+zoom\s+en|zoom\s+mas)\s*(?:la\s+grafica|el\s+grafico)?", q):
            return {"action": "calculus_zoom", "factor": 0.65, "intent_class": "ACTION", "requires_ack": True, "reply": "Gráfica ampliada."}
        if re.fullmatch(r"(?:aleja|alejar|reduce\s+zoom|zoom\s+menos)\s*(?:la\s+grafica|el\s+grafico)?", q):
            return {"action": "calculus_zoom", "factor": 1.45, "intent_class": "ACTION", "requires_ack": True, "reply": "Vista alejada."}
        if re.fullmatch(r"(?:restablece|restablecer|reinicia|centra)\s+(?:la\s+)?vista(?:\s+de\s+la\s+grafica)?", q):
            return {"action": "reset_view", "intent_class": "ACTION", "requires_ack": True, "reply": "Vista restablecida."}

        # D. Volumen y rotación rápida 3D
        if re.fullmatch(r"(?:baja|bajar|reduce|reducir|disminuye)\s+(?:el\s+)?volumen", q):
            return {"action": "volume_step", "delta": -0.25, "intent_class": "ACTION", "requires_ack": True, "reply": "Volumen reducido."}
        if re.fullmatch(r"(?:sube|subir|aumenta|aumentar)\s+(?:el\s+)?volumen", q):
            return {"action": "volume_step", "delta": 0.25, "intent_class": "ACTION", "requires_ack": True, "reply": "Volumen aumentado."}
        if re.fullmatch(r"(?:silencia|silenciar|mutea|pon\s+en\s+silencio)\s+(?:el\s+)?(?:volumen|audio|sonido)", q):
            return {"action": "volume_step", "mute": True, "intent_class": "ACTION", "requires_ack": True, "reply": ""}
        m_rot = re.fullmatch(r"(?:rota(?:la|lo)?|rotar|gira(?:la|lo)?|girar)(?:\s+(?:el\s+|la\s+)?(?:objeto|modelo|superficie|pieza))?(?:\s+(?:a\s+la\s+|hacia\s+(?:la\s+|el\s+)?)?(derecha|izquierda|arriba|abajo))?", q)
        if m_rot:
            direction = (m_rot.group(1) or "derecha").lower()
            yaw, pitch = {"derecha": (0.45, 0.0), "izquierda": (-0.45, 0.0), "arriba": (0.0, -0.35), "abajo": (0.0, 0.35)}[direction]
            return {"action": "rotate_3d", "dYaw": yaw, "dPitch": pitch, "intent_class": "ACTION", "requires_ack": True, "reply": "Listo."}

        # D1.5. Órdenes directas de SERAPH Neural Archive — Ophanim
        archive_cmd = parse_archive_fast_command(text)
        if archive_cmd is not None:
            return archive_cmd

        # D2. Control de escena científica 3D dinámica, CAD generativo y salida holográfica (Secciones 3, 6, 10 y 11)
        if re.search(
            r"\b(?:disena|genera|construye|crea|modela|fabrica|haz(?:me)?|representa|abre)\b.*"
            r"\b(?:cad\s+studio|en\s+cad|modelo\s+cad|pieza\s+cad|pieza\s+parametrica|solido\s+cad|"
            r"carcasa|soporte\s+mecanico|cuatro\s+perforaciones|4\s+perforaciones|brazo\s+robotico|brazo\s+articulado|"
            r"capsula\s+holografica|conducto.*hidraulic\w*|engranaje|pinon|rueda\s+dentada|disipador|heatsink|"
            r"tuerca|perno|tornillo|helice|turbina|polea|cubesat|satelite\s+en\s+3d|dron|cuadricoptero|"
            r"caja\s+con\s+tapa|gabinete|tobera|boquilla|abrazadera|brida|rodamiento|valvula|chasis|cohete\s+en\s+cad)\b",
            q,
        ) and not re.search(r"\b(?:superficie|ecuacion|funcion|grafica|derivada|integral|taylor|newton)\b", q):
            return {
                "action": "cad_build",
                "prompt": text.strip(),
                "intent_class": "ACTION",
                "requires_ack": True,
                "reply": "Diseño CAD paramétrico listo en SERAPH CAD Studio.",
            }
        if re.search(r"\b(?:envia|abre|abrir|muestra|lanza|proyecta)\b.*\b(?:salida\s+holografica|ventana\s+holografica|banco\s+holografico|holograma\s+externo)\b", q):
            return {
                "action": "hologram_open",
                "intent_class": "ACTION",
                "requires_ack": True,
                "reply": "Salida holográfica independiente sincronizada.",
            }
        if re.fullmatch(r"(?:vuelve|regresa|volver|regresar)\s+al\s+estado\s+anterior|deshacer|deshaz(?:\s+el\s+ultimo\s+cambio)?", q):
            return {
                "action": "sci3d_undo",
                "intent_class": "ACTION",
                "requires_ack": True,
                "reply": "Estado anterior restaurado.",
            }
        if re.fullmatch(r"rehacer|rehaz(?:\s+el\s+ultimo\s+cambio)?", q):
            return {
                "action": "sci3d_redo",
                "intent_class": "ACTION",
                "requires_ack": True,
                "reply": "Cambio rehecho en la escena 3D.",
            }
        if re.search(r"\b(?:anade|agrega|pon|coloca)\s+(?:una\s+)?particula\b", q) and re.search(r"\b(?:recorra|sobre|superficie|cinta|mobius|toro|esfera|curva|trayectoria)\b", q):
            m_v = re.search(r"\bv\s*=\s*([+-]?\d+(?:[.,]\d+)?)", q)
            v_off = float(m_v.group(1).replace(",", ".")) if m_v else (0.25 if re.search(r"\b(?:borde|desplazada|fuera\s+del\s+centro|no\s+central)\b", q) else 0.0)
            return {
                "action": "sci3d_add_particle",
                "v_offset": v_off,
                "raw_text": text.strip(),
                "intent_class": "ACTION",
                "requires_ack": True,
                "reply": "Partícula añadida sobre la superficie sin reconstruir la escena.",
            }
        if re.search(r"\b(?:haz(?:la)?\s+(?:la\s+cinta\s+)?mas\s+ancha|ensancha\s+la\s+cinta|aumenta\s+el\s+ancho)\b", q):
            return {
                "action": "sci3d_adjust_width",
                "delta_factor": 1.5,
                "intent_class": "ACTION",
                "requires_ack": True,
                "reply": "Ancho aumentado y trayectorias dependientes actualizadas.",
            }
        if re.search(r"\b(?:haz(?:la)?\s+(?:la\s+cinta\s+)?mas\s+(?:angosta|estrecha|delgada)|reduce\s+el\s+ancho)\b", q):
            return {
                "action": "sci3d_adjust_width",
                "delta_factor": 0.65,
                "intent_class": "ACTION",
                "requires_ack": True,
                "reply": "Ancho reducido y trayectorias dependientes actualizadas.",
            }
        m_rep = re.search(
            r"\b(?:cambia(?:lo|la)?\s+a|modo|vista|pon(?:lo|la)?\s+en|muestra(?:lo|la)?\s+(?:como|en))\s+"
            r"(?:modo\s+)?(solido|malla|wireframe|alambre|puntos|lineas|transparente|cristal)\b",
            q,
        )
        if m_rep:
            rep_map = {"solido": "solid", "malla": "wireframe", "wireframe": "wireframe", "alambre": "wireframe", "puntos": "points", "lineas": "lines", "transparente": "transparent", "cristal": "transparent"}
            rmode = rep_map.get(m_rep.group(1), "solid")
            return {
                "action": "sci3d_representation",
                "mode": rmode,
                "intent_class": "ACTION",
                "requires_ack": True,
                "reply": f"Representación visual cambiada a {m_rep.group(1)}.",
            }
        if re.search(r"\b(?:haz|muestra(?:me)?|activa|pon)\s+(?:una\s+)?secci[oó]n\s+transversal\b", q):
            axis = "x" if re.search(r"\ben\s+x\b|\beje\s+x\b", q) else "y"
            m_val = re.search(r"(?:en\s+[xy]\s*=?\s*|valor\s+)([+-]?\d+(?:[.,]\d+)?)", q)
            val = float(m_val.group(1).replace(",", ".")) if m_val else 0.0
            return {
                "action": "sci3d_mutate",
                "cross_section": {"enabled": True, "axis": axis, "value": val},
                "intent_class": "ACTION",
                "requires_ack": True,
                "reply": f"Sección transversal en {axis} = {val:g} aplicada.",
            }
        if re.search(r"\b(?:muestra(?:me)?|activa|dibuja|calcula)\s+(?:el\s+)?(?:campo\s+)?gradiente\b", q) and not EXPLANATION_PATTERNS.search(q):
            m_pt = re.search(r"(?:en(?:\s+el\s+punto)?\s*)\(?\s*([+-]?\d+(?:[.,]\d+)?)\s*[,;]\s*([+-]?\d+(?:[.,]\d+)?)\s*\)?", q)
            pt = [float(m_pt.group(1).replace(",", ".")), float(m_pt.group(2).replace(",", "."))] if m_pt else None
            return {
                "action": "sci3d_mutate",
                "show_gradient": True,
                "gradient_point": pt,
                "intent_class": "ACTION",
                "requires_ack": True,
                "reply": f"Gradiente evaluado en ({pt[0]:g}, {pt[1]:g})." if pt else "Campo gradiente activado sobre la superficie.",
            }
        m_tplane = re.search(
            r"\b(?:muestra(?:me)?|dibuja|calcula|construye|traza)\s+(?:el\s+)?plano\s+tangente\b"
            r"(?:.*?(?:en(?:\s+el\s+punto)?\s*)\(?\s*([+-]?\d+(?:[.,]\d+)?)\s*[,;]\s*([+-]?\d+(?:[.,]\d+)?)\s*\)?)?",
            q,
        )
        if m_tplane and not EXPLANATION_PATTERNS.search(q):
            x0 = float(m_tplane.group(1).replace(",", ".")) if m_tplane.group(1) else 0.0
            y0 = float(m_tplane.group(2).replace(",", ".")) if m_tplane.group(2) else 0.0
            return {
                "action": "sci3d_mutate",
                "tangent_point": [x0, y0],
                "show_tangent_plane": True,
                "show_gradient": True,
                "intent_class": "ACTION",
                "requires_ack": True,
                "reply": f"Plano tangente en ({x0:g}, {y0:g}) activado.",
            }
        if re.search(r"\b(?:muestra(?:me)?|activa|dibuja)\s+(?:los\s+)?vectores?\s+(?:normales?|tangentes?)\b", q) and not EXPLANATION_PATTERNS.search(q):
            return {
                "action": "sci3d_mutate",
                "show_normals": True,
                "intent_class": "ACTION",
                "requires_ack": True,
                "reply": "Vectores tangentes y normales activados.",
            }
        if re.search(r"\b(?:muestra(?:me)?|activa|dibuja)\s+(?:las\s+)?curvas?\s+de\s+nivel\b", q) and not EXPLANATION_PATTERNS.search(q):
            return {
                "action": "sci3d_mutate",
                "show_level_curves": True,
                "intent_class": "ACTION",
                "requires_ack": True,
                "reply": "Curvas de nivel activadas.",
            }
        m_param3d = re.search(
            r"\b(?:cambia|ajusta|pon|modifica|sube|baja)\s+(?:(?:el|la)\s+)?(?:parametro\s+)?([a-zA-Z]\w{0,10})\s+(?:a|por|=|en)\s+([+-]?\d+(?:[.,]\d+)?)\b",
            q,
            re.I,
        )
        if m_param3d and not re.search(r"\b(?:binomio|pitagoras|recta|triangulo|cateto)\b", q):
            pname = m_param3d.group(1)
            pval = float(m_param3d.group(2).replace(",", "."))
            if pname.lower() not in {"a", "b"} or not re.search(r"\bsin\s+reiniciar\s+toda\s+la\s+demostracion\b", q):
                # Si ya hay una escena 3D dinámica activa, session.py muta esa escena sin reiniciarla
                return {
                    "action": "sci3d_mutate_param",
                    "param_name": pname,
                    "param_value": pval,
                    "raw_text": text,
                    "intent_class": "ACTION",
                    "requires_ack": True,
                    "reply": f"Parámetro {pname} actualizado a {pval:g}.",
                }
        if re.search(
            r"\b(?:genera|construye|grafica|muestra(?:me)?|crea|dibuja|simula|representa)\b.*"
            r"(?:\b(?:superficie\s+(?:parametrica|implicita|3d|matematica|minimal|de\s+enneper|explicita)|"
            r"cinta\s+de\s+m[oö]bius|m[oö]bius|helicoide|giroide|hiperboloide|sombrero\s+mexicano|"
            r"(?:excitacion\s+del\s+|potencial\s+(?:del?\s+)?)?(?:campo\s+de\s+)?higgs|"
            r"campo\s+(?:escalar\s+)?phi|campo\s+fi|"
            r"atractor\s+de\s+lorenz|toro(?:\s+parametrico)?|toroide|esfera|elipsoide|cilindro|cono|"
            r"paraboloide|silla\s+de\s+montar|botella\s+de\s+klein|enneper|"
            r"(?:un\s+)anillo(?:\s+(?:3d|geometrico|matematico|toroidal))?|"
            r"campo\s+vectorial)\b|\bz\s*(?:\(\s*x\s*,\s*y\s*\))?\s*=|\bf\s*\(\s*x\s*,\s*y\s*\)\s*=)",
            q,
        ) and not EXPLANATION_PATTERNS.search(q) and not re.search(r"\b(?:cad\s+studio|en\s+cad|pieza\s+cad|carcasa|soporte|engranaje)\b", q):
            return {
                "action": "sci3d_build",
                "prompt": text.strip(),
                "intent_class": "ACTION",
                "requires_ack": True,
                "reply": "Escena científica 3D generada en el laboratorio.",
            }

        # E. Observatorio astronómico rápido (navegación estable & análisis de puntero)
        if re.search(r"\b(?:analiza|explica|identifica|que\s+es)\s+(?:lo\s+que\s+estoy\s+senalando|esta\s+region|el\s+puntero|lo\s+senalado)\b", q):
            return {
                "action": "astro_analyze_pointer",
                "question": text.strip(),
                "intent_class": "ACTION",
                "requires_ack": True,
                "reply": "Analizando la región celeste señalada.",
            }
        m_astro = re.search(
            r"\b(?:navega\s+a|ve\s+a|apunta\s+a|muestra(?:me)?|enfoca|centra\s+en|llevame\s+a|ir\s+a)\s+"
            r"(?:(?:la|el|las|los)\s+)?"
            r"(?:(?:nebulosa|galaxia|estrella(?:\s+(?:doble|binaria))?|cumulo|sistema)\s+(?:de\s+)?)?"
            r"(m\s*\d+|albireo|andromeda|orion|mizar|alcor|sirio|sirius|pleyades|aguila|anillo|hercules|ic\s*\d+|ngc\s*\d+)\b",
            q,
        )
        if m_astro and not EXPLANATION_PATTERNS.search(q):
            return {
                "action": "astro_fast_goto",
                "target": m_astro.group(1).strip(),
                "intent_class": "ACTION",
                "requires_ack": True,
                "reply": f"Navegando hacia {m_astro.group(1).upper()}.",
            }

        # F0. Motor dinámico paramétrico MathSceneDSL (Pruebas A, B, C, D, F, I y construcciones arbitrarias)
        dsl_scene = compose_dsl_from_prompt(text)
        if dsl_scene is not None and dsl_scene.get("ok"):
            wants_narrate = (not silent_only) and bool(
                re.search(r"\b(?:y\s+explica(?:lo|melo)?|explica(?:lo|melo)?\s+paso\s+a\s+paso|narra(?:lo)?)\b", q)
            )
            vm = dsl_scene.get("verified_math") or {}
            if silent_only or wants_narrate:
                short_reply = ""
            elif dsl_scene.get("scene_id") == "dynamic_pythagoras" and {"a2", "b2", "c2"}.issubset(vm.keys()):
                a2_v = int(vm["a2"]) if float(vm["a2"]).is_integer() else vm["a2"]
                b2_v = int(vm["b2"]) if float(vm["b2"]).is_integer() else vm["b2"]
                c2_v = int(vm["c2"]) if float(vm["c2"]).is_integer() else vm["c2"]
                short_reply = f"Aquí está el teorema de Pitágoras: {a2_v} más {b2_v} igual a {c2_v}."
            elif "final_position" in vm:
                dist = vm.get("distance_to_origin")
                short_reply = f"Aquí está. Llegamos a {vm['final_position']}." if not dist else f"Aquí está. Llegamos a {vm['final_position']}; distancia al origen: {dist}."
            elif "total_area" in vm:
                tot = int(vm["total_area"]) if float(vm["total_area"]).is_integer() else vm["total_area"]
                short_reply = f"Aquí está. Área total: {tot}."
            elif "with_parentheses" in vm and "without_parentheses" in vm:
                short_reply = "Aquí está la comparación con y sin paréntesis."
            elif dsl_scene.get("scene_id") == "cartesian_2d":
                short_reply = "Plano cartesiano listo."
            else:
                short_reply = "Aquí está."
            return {
                "action": "open_dsl_scene",
                "scene": dsl_scene,
                "narrate_after": wants_narrate,
                "silent": silent_only,
                "intent_class": "ACTION",
                "requires_ack": True,
                "reply": short_reply,
            }

        # F. Escenas de biblioteca SERAPH Math Studio (fallback para escenas aún en SVG legacy)
        scene_cmd = self._match_math_studio_scene(q)
        if scene_cmd is not None:
            if silent_only:
                scene_cmd = dict(scene_cmd, reply="", silent=True)
            return scene_cmd

        # G. Graficación rápida directa ("Grafica equis al cuadrado", "Hazme la gráfica de x^3 - 2x", "Simula la función seno de equis")
        m_plot = re.search(
            r"(?:^|(?:hazme|ponme|muestrame|quiero\s+ver)\s+(?:la\s+)?)(?:grafica(?:me|r)?|dibuja(?:me)?|traza(?:me)?|(?:grafica|simulacion)\s+de(?:\s+la\s+funcion)?|simula(?:me)?\s+la\s+funcion)\s+(.+)$",
            q,
        )
        if m_plot and not re.search(r"\b(y\s+explica|detalladamente|paso\s+a\s+paso)\b", q) and not re.search(
            r"\b(esfera|elipsoide|toro|toroide|anillo|mobius|helicoide|giroide|cilindro|cono|paraboloide|hiperboloide|"
            r"taza|asa|topologic\w*|particula|geodesic\w*|schwarzschild|agujero\s+negro|temperatura|calor|3d|cad\b|"
            r"superficie|campo\s+escalar|campo\s+vectorial|campo\s+fisico|campo\s+phi|campo\s+fi|higgs|yukawa|"
            r"z\s*=|f\s*\(\s*x\s*,\s*y\s*\))\b",
            q,
        ):
            expr_cand = spoken_spanish_to_expr(m_plot.group(1))
            if expr_cand and len(expr_cand) <= 80 and not re.search(r"\b(estrellas|galaxia|nebulosa|aladin|binomio|pitagoras|fraccion|balanza|exponentes|y)\b", expr_cand):
                return {
                    "action": "fast_plot_function",
                    "expr": expr_cand,
                    "intent_class": "ACTION",
                    "requires_ack": True,
                    "reply": "Listo.",
                }

        return None

    def _match_math_studio_scene(self, q: str) -> dict[str, Any] | None:
        # Si piden explícitamente explicación extensa/detallada, dejamos pasar al LLM
        # (session.py igualmente abrirá la escena en Math Studio de forma determinista con detect_math_studio_scene)
        if EXPLANATION_PATTERNS.search(q):
            return None
        return detect_math_studio_scene(q)


fast_command_router = FastCommandRouter()


# ---------------------------------------------------------------------------
# 4. Spotter rápido offline con Vosk (gramática acotada para interrupción y comandos ágiles)
# ---------------------------------------------------------------------------

_VOSK_SPOT_LOCK = threading.Lock()
_VOSK_SPOT_MODEL: Any = None
_VOSK_SPOT_UNAVAILABLE = False

_FAST_WORDS = {
    "detente",
    "deten todo",
    "para todo",
    "silencio",
    "pausa",
    "callate",
    "continua",
    "siguiente paso",
    "paso anterior",
}

_PHRASE_COMMANDS = {
    "binomio al cuadrado",
    "binomio al cubo",
    "teorema de pitagoras",
    "diferencia de cuadrados",
    "recta numerica",
    "balanza virtual",
    "leyes de exponentes",
    "jerarquia de operaciones",
    "navega a andromeda",
    "navega a orion",
    "navega a albireo",
    "muestra andromeda",
    "muestra orion",
    "muestra albireo",
    "analiza lo que estoy senalando",
}

_FAST_GRAMMAR = json.dumps(sorted(_FAST_WORDS) + ["[unk]"], ensure_ascii=False)
_PHRASE_GRAMMAR = json.dumps(sorted(_PHRASE_COMMANDS | _FAST_WORDS) + ["[unk]"], ensure_ascii=False)


def _load_vosk_model():
    global _VOSK_SPOT_MODEL, _VOSK_SPOT_UNAVAILABLE
    if _VOSK_SPOT_UNAVAILABLE:
        return None
    try:
        from vosk import Model, SetLogLevel
    except Exception:
        _VOSK_SPOT_UNAVAILABLE = True
        return None
    with _VOSK_SPOT_LOCK:
        if _VOSK_SPOT_MODEL is None:
            if not (config.VOSK_PATH / "am/final.mdl").is_file():
                _VOSK_SPOT_UNAVAILABLE = True
                return None
            SetLogLevel(-1)
            _VOSK_SPOT_MODEL = Model(str(config.VOSK_PATH))
        return _VOSK_SPOT_MODEL


def spot_fast_command_vosk(pcm: bytes, *, extended: bool = False) -> str:
    """Reconoce comandos rápidos de aula offline (~25–45 ms) con compuerta acústica y confianza estricta.

    - Exige señal vocal real (`_pcm_has_clear_speech`) y confianza acústica por palabra >= 0.78
      para eliminar disparos falsos por ruido ambiental, respiración o preposiciones («para»).
    - En modo extendido (`extended=True`) SOLO acepta frases multipalabra inequívocas de `_PHRASE_COMMANDS`.
    """
    if not pcm:
        return ""
    from ..providers import _pcm_has_clear_speech

    if not _pcm_has_clear_speech(pcm):
        return ""
    model = _load_vosk_model()
    if model is None:
        return ""
    try:
        from vosk import KaldiRecognizer
        grammar = _PHRASE_GRAMMAR if extended else _FAST_GRAMMAR
        rec = KaldiRecognizer(model, 16000, grammar)
        rec.SetWords(True)
        rec.AcceptWaveform(pcm)
        parsed = json.loads(rec.FinalResult())
        text = str(parsed.get("text", "")).strip().lower()
        words = parsed.get("result") or []
    except Exception:
        return ""

    if not text:
        return ""

    def _words_confident(target_phrase: str) -> bool:
        target_toks = target_phrase.split()
        if not words:
            return False
        matched_confs = [
            float(w.get("conf", 0.0))
            for w in words
            if str(w.get("word", "")).strip().lower() in target_toks
        ]
        if len(matched_confs) < len(target_toks):
            return False
        avg_c = sum(matched_confs) / len(matched_confs)
        return avg_c >= 0.78 and min(matched_confs) >= 0.68

    if not extended:
        if "[unk]" in text:
            return ""
        if text in _FAST_WORDS and _words_confident(text):
            return text
        return ""

    # En modo extendido JAMÁS disparar palabras cortas de interrupción dentro de una oración con [unk]:
    # solo aceptar frases multipalabra inequívocas de `_PHRASE_COMMANDS` con alta confianza acústica.
    cleaned = re.sub(r"\[unk\]", " ", text).strip()
    cleaned = re.sub(r"\s+", " ", cleaned)
    for phrase in sorted(_PHRASE_COMMANDS, key=len, reverse=True):
        if len(phrase.split()) >= 2 and phrase in cleaned and _words_confident(phrase):
            return phrase
    return ""
