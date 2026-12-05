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

# ---------------------------------------------------------------------------
# 1. Normalización y clasificación de intención docente (Sección 3)
# ---------------------------------------------------------------------------

def _norm(text: str) -> str:
    clean = "".join(
        c for c in unicodedata.normalize("NFD", str(text or "").strip())
        if not unicodedata.combining(c)
    )
    clean = re.sub(r"^[¿¡\s]+", "", clean)
    clean = re.sub(r"^(?:hola\s+|oye\s+|ok\s+)?seraph\s*[,.:;!¡¿?]*\s*", "", clean, flags=re.I)
    return re.sub(r"[¿?¡!.,;]+$", "", clean).strip().lower()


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


def classify_teaching_intent(
    text: str,
    *,
    fast_match: dict[str, Any] | None = None,
    teaching_mode: bool = False,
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
    # Peticiones imperativas cortas que disparan una herramienta concreta
    if re.match(
        r"^(?:grafica|dibuja|traza|abre|muestra|activa|desactiva|oculta|quita|cambia|ajusta|"
        r"pon|navega|ve\s+a|apunta\s+a|centra|enfoca|busca|captura|analiza\s+lo\s+que\s+estoy\s+senalando|"
        r"demuestra\s+geometricamente|ilustra|representa|simplifica)\b",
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

    def route(self, text: str) -> dict[str, Any] | None:
        q = _norm(text)
        if not q or len(q) > 160:
            return None

        # A. STOP inmediato (máxima prioridad)
        if STOP_PATTERNS.fullmatch(q):
            return {
                "action": "hard_stop",
                "intent_class": "STOP",
                "requires_ack": False,
                "reply": "",
            }

        # B. Pausa / Continúa / Navegación de pasos / Reinicio
        if re.fullmatch(r"pausa(?:r)?(?:\s+la\s+(?:animacion|explicacion|demostracion))?", q):
            return {"action": "pause_all", "intent_class": "ACTION", "requires_ack": True, "reply": "Pausado."}
        if re.fullmatch(r"(?:continua|continuar|sigue|reanuda|reanudar|reproduce|reproducir)(?:\s+(?:la\s+(?:animacion|explicacion|demostracion)|desde\s+donde\s+quedamos))?", q):
            return {"action": "resume_all", "intent_class": "ACTION", "requires_ack": True, "reply": "Continuamos."}
        if re.fullmatch(r"(?:siguiente\s+paso|avanza(?:\s+un\s+paso|\s+al\s+siguiente\s+paso)?|paso\s+siguiente|siguiente\s+etapa)", q):
            return {"action": "studio_or_card_step", "delta": 1, "intent_class": "ACTION", "requires_ack": True, "reply": "Siguiente paso."}
        if re.fullmatch(r"(?:paso\s+anterior|retrocede(?:\s+un\s+paso)?|anterior\s+paso|etapa\s+anterior)", q):
            return {"action": "studio_or_card_step", "delta": -1, "intent_class": "ACTION", "requires_ack": True, "reply": "Paso anterior."}
        if re.fullmatch(r"(?:reinicia|reiniciar|empieza\s+de\s+nuevo|vuelve\s+al\s+inicio\s+de\s+la\s+animacion)(?:\s+(?:la\s+(?:animacion|escena|demostracion)))?", q):
            return {"action": "studio_restart", "intent_class": "ACTION", "requires_ack": True, "reply": "Reiniciado."}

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
        m_rot = re.fullmatch(r"(?:rota|rotar|gira|girar)\s+(?:el\s+)?(?:objeto|modelo|superficie|pieza)(?:\s+(?:a\s+la\s+|hacia\s+(?:la\s+|el\s+)?)?(derecha|izquierda|arriba|abajo))?", q)
        if m_rot:
            direction = (m_rot.group(1) or "derecha").lower()
            yaw, pitch = {"derecha": (0.45, 0.0), "izquierda": (-0.45, 0.0), "arriba": (0.0, -0.35), "abajo": (0.0, 0.35)}[direction]
            return {"action": "rotate_3d", "dYaw": yaw, "dPitch": pitch, "intent_class": "ACTION", "requires_ack": True, "reply": "Listo."}

        # E. Observatorio astronómico rápido (navegación estable & análisis de puntero)
        if re.search(r"\b(?:analiza|explica|identifica|que\s+es)\s+(?:lo\s+que\s+estoy\s+senalando|esta\s+region|el\s+puntero|lo\s+senalado)\b", q):
            return {
                "action": "astro_analyze_pointer",
                "question": text.strip(),
                "intent_class": "ACTION",
                "requires_ack": True,
                "reply": "Analizando la región celeste señalada.",
            }
        m_astro = re.fullmatch(
            r"(?:navega\s+a|ve\s+a|apunta\s+a|muestra|enfoca|centra\s+en)\s+"
            r"(?:(?:la|el|las|los)\s+)?"
            r"(?:(?:nebulosa|galaxia|estrella(?:\s+(?:doble|binaria))?|cumulo|sistema)\s+(?:de\s+)?)?"
            r"(m\s*\d+|albireo|andromeda|orion|mizar|alcor|sirio|sirius|pleyades|aguila|anillo|hercules|ic\s*\d+|ngc\s*\d+)",
            q,
        )
        if m_astro:
            return {
                "action": "astro_fast_goto",
                "target": m_astro.group(1).strip(),
                "intent_class": "ACTION",
                "requires_ack": True,
                "reply": f"Navegando hacia {m_astro.group(1).upper()}.",
            }

        # F. Graficación rápida directa ("Grafica equis al cuadrado", "Grafica x^3 - 2x")
        m_plot = re.match(r"^(?:grafica|graficar|dibuja|traza)\s+(.+)$", q)
        if m_plot and not re.search(r"\b(y\s+explica|detalladamente|paso\s+a\s+paso)\b", q):
            expr_cand = spoken_spanish_to_expr(m_plot.group(1))
            if expr_cand and len(expr_cand) <= 80 and not re.search(r"\b(estrellas|galaxia|nebulosa|aladin|binomio|pitagoras)\b", expr_cand):
                return {
                    "action": "fast_plot_function",
                    "expr": expr_cand,
                    "intent_class": "ACTION",
                    "requires_ack": True,
                    "reply": "Listo.",
                }

        # F. Escenas de SERAPH Math Studio (apertura instantánea sin monólogo)
        scene_cmd = self._match_math_studio_scene(q)
        if scene_cmd is not None:
            return scene_cmd

        return None

    def _match_math_studio_scene(self, q: str) -> dict[str, Any] | None:
        # Si piden explícitamente explicación extensa/detallada, dejar que pase a EXPLANATION o ejecutar escena + explicar
        if EXPLANATION_PATTERNS.search(q):
            return None

        if re.search(r"\b(binomio\s+al\s+cuadrado|\(\s*a\s*\+\s*b\s*\)\s*(?:\^2|\*\*2|al\s+cuadrado))\b", q):
            return {
                "action": "open_math_scene",
                "scene_id": "binomial_square",
                "parameters": {"a": 3, "b": 2},
                "intent_class": "ACTION",
                "requires_ack": True,
                "reply": "Demostración geométrica del binomio al cuadrado lista en el primer paso.",
            }
        if re.search(r"\b(binomio\s+al\s+cubo|\(\s*a\s*\+\s*b\s*\)\s*(?:\^3|\*\*3|al\s+cubo))\b", q):
            return {
                "action": "open_math_scene",
                "scene_id": "binomial_cube",
                "parameters": {"a": 2, "b": 1},
                "intent_class": "ACTION",
                "requires_ack": True,
                "reply": "Binomio al cubo cargado en su primera etapa.",
            }
        if re.search(r"\b(pitagoras|teorema\s+de\s+pitagoras)\b", q) and re.search(r"\b(demuestra|muestra|ilustra|abre|visualiza|representa)\b", q):
            return {
                "action": "open_math_scene",
                "scene_id": "pythagorean_rearrangement",
                "parameters": {"a": 3, "b": 4},
                "intent_class": "ACTION",
                "requires_ack": True,
                "reply": "Demostración visual de Pitágoras abierta en el paso inicial.",
            }
        if re.search(r"\b(diferencia\s+de\s+cuadrados|a\^2\s*-\s*b\^2)\b", q) and re.search(r"\b(demuestra|muestra|ilustra|abre|representa)\b", q):
            return {
                "action": "open_math_scene",
                "scene_id": "difference_of_squares",
                "parameters": {"a": 5, "b": 2},
                "intent_class": "ACTION",
                "requires_ack": True,
                "reply": "Diferencia de cuadrados abierta en el paso inicial.",
            }
        if re.search(r"\b(enteros\s+negativos|recta\s+numerica)\b", q) and re.search(r"\b(representa|muestra|ilustra|suma|resta|abre)\b", q):
            return {
                "action": "open_math_scene",
                "scene_id": "number_line_integers",
                "parameters": {"a": -3, "b": -5},
                "intent_class": "ACTION",
                "requires_ack": True,
                "reply": "Recta numérica con enteros negativos lista.",
            }
        if re.search(r"\b(1/2\s*\+\s*1/3|un\s+medio\s+mas\s+un\s+tercio|denominador\s+comun|fracciones)\b", q) and re.search(r"\b(ilustra|muestra|representa|suma|abre)\b", q):
            return {
                "action": "open_math_scene",
                "scene_id": "fractions_visual",
                "parameters": {"n1": 1, "d1": 2, "n2": 1, "d2": 3, "op": "add"},
                "intent_class": "ACTION",
                "requires_ack": True,
                "reply": "Escena de fracciones con denominador común lista.",
            }
        if re.search(r"\b(jerarquia\s+de\s+operaciones|parentesis|orden\s+de\s+operaciones)\b", q) and re.search(r"\b(resuelve|muestra|ilustra|abre|representa|paso)\b", q):
            return {
                "action": "open_math_scene",
                "scene_id": "order_of_operations",
                "parameters": {"preset": "nested_neg"},
                "intent_class": "ACTION",
                "requires_ack": True,
                "reply": "Jerarquía de operaciones abierta en el paso inicial.",
            }
        if re.search(r"\b(ley(?:es)?\s+de\s+exponentes|ley\s+de\s+potencias)\b", q) and re.search(r"\b(demuestra|muestra|ilustra|abre|representa)\b", q):
            return {
                "action": "open_math_scene",
                "scene_id": "exponent_laws",
                "parameters": {"base": 2, "m": 3, "n": 2, "law": "product"},
                "intent_class": "ACTION",
                "requires_ack": True,
                "reply": "Escena de leyes de exponentes lista.",
            }
        m_rad = re.search(r"(?:simplifica|radical)\s+(?:la\s+)?(?:raiz(?:\s+cuadrada)?\s+de\s+|sqrt\s*\(\s*)(\d+)", q)
        if m_rad:
            return {
                "action": "open_math_scene",
                "scene_id": "radical_simplification",
                "parameters": {"radicand": int(m_rad.group(1))},
                "intent_class": "ACTION",
                "requires_ack": True,
                "reply": f"Simplificación de raíz de {m_rad.group(1)} lista.",
            }
        if re.search(r"\(\s*x\s*(?:\^2|\*\*2|²)\s*-\s*9\s*\)\s*/\s*\(\s*x\s*-\s*3\s*\)|fraccion(?:es)?\s+algebraica", q):
            return {
                "action": "open_math_scene",
                "scene_id": "rational_simplification",
                "parameters": {"a": 3},
                "intent_class": "ACTION",
                "requires_ack": True,
                "reply": "Simplificación racional con restricción de dominio lista.",
            }
        if re.search(r"\b(balanza\s+(?:virtual|de\s+ecuaciones)|despeje\s+de\s+variables)\b", q):
            return {
                "action": "open_math_scene",
                "scene_id": "balance_equation",
                "parameters": {"a": 2, "b": 3, "c": 11},
                "intent_class": "ACTION",
                "requires_ack": True,
                "reply": "Balanza virtual de ecuaciones lista.",
            }
        return None


fast_command_router = FastCommandRouter()


# ---------------------------------------------------------------------------
# 4. Spotter rápido offline con Vosk (gramática acotada para interrupción < 500 ms)
# ---------------------------------------------------------------------------

_VOSK_SPOT_LOCK = threading.Lock()
_VOSK_SPOT_MODEL: Any = None
_VOSK_SPOT_UNAVAILABLE = False

_FAST_GRAMMAR = json.dumps(
    [
        "detente",
        "para",
        "silencio",
        "pausa",
        "callate",
        "alto",
        "continua",
        "siguiente paso",
        "paso anterior",
        "reinicia",
        "[unk]",
    ],
    ensure_ascii=False,
)


def spot_fast_command_vosk(pcm: bytes) -> str:
    """Reconoce únicamente palabras clave de interrupción/control rápido en ~20–45 ms offline.

    Devuelve el comando limpio si coincide de forma exacta (p. ej. 'detente', 'para', 'silencio')
    o cadena vacía si el audio corresponde a una frase normal (`[unk]`).
    """
    global _VOSK_SPOT_MODEL, _VOSK_SPOT_UNAVAILABLE
    if _VOSK_SPOT_UNAVAILABLE or not pcm:
        return ""
    try:
        from vosk import KaldiRecognizer, Model, SetLogLevel
    except Exception:
        _VOSK_SPOT_UNAVAILABLE = True
        return ""

    with _VOSK_SPOT_LOCK:
        if _VOSK_SPOT_MODEL is None:
            if not (config.VOSK_PATH / "am/final.mdl").is_file():
                _VOSK_SPOT_UNAVAILABLE = True
                return ""
            SetLogLevel(-1)
            _VOSK_SPOT_MODEL = Model(str(config.VOSK_PATH))
        model = _VOSK_SPOT_MODEL

    try:
        rec = KaldiRecognizer(model, 16000, _FAST_GRAMMAR)
        rec.AcceptWaveform(pcm)
        text = str(json.loads(rec.FinalResult()).get("text", "")).strip().lower()
    except Exception:
        return ""

    if not text or "[unk]" in text:
        return ""
    if text in {"detente", "para", "silencio", "pausa", "callate", "alto", "continua", "siguiente paso", "paso anterior", "reinicia"}:
        return text
    return ""
