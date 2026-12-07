"""Capa 9: Motor de expresión visual.

Traduce estados reales de los subsistemas del backend a pesos de activación
para los 9 anillos cognitivos del núcleo 3D (sin fingir actividad neuronal).
"""
from .schema import RING_IDENTITIES, VisualState

# Mapa de estados reales del backend -> etiqueta UI, intensidad y pesos de los 9 anillos:
# 1: percepción, 2: memoria, 3: lenguaje, 4: razonamiento lógico, 5: razonamiento matemático,
# 6: conocimiento científico, 7: pedagogía, 8: personalidad, 9: integración y respuesta.
STATE_PROFILES: dict[str, tuple[str, float, list[float], str]] = {
    "reposo": (
        "Reposo",
        0.34,
        [0.24, 0.18, 0.20, 0.18, 0.18, 0.20, 0.18, 0.26, 0.22],
        "reposo",
    ),
    "listo": (
        "Reposo",
        0.34,
        [0.24, 0.18, 0.20, 0.18, 0.18, 0.20, 0.18, 0.26, 0.22],
        "reposo",
    ),
    "escucha": (
        "Escuchando",
        0.62,
        [0.95, 0.35, 0.72, 0.25, 0.18, 0.20, 0.22, 0.30, 0.30],
        "percepcion",
    ),
    "escuchando": (
        "Escuchando",
        0.62,
        [0.95, 0.35, 0.72, 0.25, 0.18, 0.20, 0.22, 0.30, 0.30],
        "percepcion",
    ),
    "recuperacion_memoria": (
        "Consultando memoria",
        0.68,
        [0.35, 0.96, 0.42, 0.48, 0.25, 0.45, 0.58, 0.42, 0.38],
        "memoria",
    ),
    "procesamiento": (
        "Procesando",
        0.78,
        [0.45, 0.52, 0.68, 0.92, 0.65, 0.72, 0.64, 0.58, 0.60],
        "razonamiento_logico",
    ),
    "procesando": (
        "Procesando",
        0.78,
        [0.45, 0.52, 0.68, 0.92, 0.65, 0.72, 0.64, 0.58, 0.60],
        "razonamiento_logico",
    ),
    "validacion_matematica": (
        "Validando matemática y física",
        0.92,
        [0.32, 0.40, 0.42, 0.88, 1.00, 0.96, 0.54, 0.35, 0.62],
        "validacion_matematica",
    ),
    "generacion": (
        "Estructurando explicación",
        0.84,
        [0.34, 0.48, 0.86, 0.76, 0.66, 0.72, 0.92, 0.85, 0.94],
        "pedagogia_y_lenguaje",
    ),
    "hablando": (
        "Hablando",
        0.82,
        [0.40, 0.36, 0.96, 0.46, 0.42, 0.52, 0.78, 0.86, 0.98],
        "sintesis_voz",
    ),
    "curiosidad": (
        "Curioso",
        0.74,
        [0.86, 0.54, 0.62, 0.76, 0.48, 0.72, 0.60, 0.78, 0.64],
        "expresividad",
    ),
    "sorpresa": (
        "Sorprendido",
        0.90,
        [0.98, 0.42, 0.70, 0.65, 0.40, 0.55, 0.45, 0.94, 0.88],
        "expresividad",
    ),
    "humor": (
        "Divertido",
        0.82,
        [0.52, 0.48, 0.88, 0.50, 0.36, 0.44, 0.62, 0.98, 0.84],
        "expresividad",
    ),
    "high_five": (
        "High Five",
        0.96,
        [0.95, 0.38, 0.82, 0.48, 0.40, 0.45, 0.55, 1.00, 0.98],
        "reflex",
    ),
    "interrumpido": (
        "Interrumpido",
        0.78,
        [1.00, 0.28, 0.40, 0.72, 0.30, 0.32, 0.35, 0.62, 0.82],
        "reflex",
    ),
    "error": (
        "Error",
        0.48,
        [0.80, 0.30, 0.45, 0.75, 0.55, 0.40, 0.30, 0.25, 0.85],
        "diagnostico_error",
    ),
}

# Mapa canónico Sección 10 (10 estados expresivos SERAPH inspirados en Reachy Mini, sobre identidad Ophanim)
EXPRESSIVE_STATES: dict[str, str] = {
    "IDLE": "reposo",
    "LISTENING": "escuchando",
    "THINKING": "procesando",
    "SPEAKING": "hablando",
    "CURIOUS": "curiosidad",
    "SURPRISED": "sorpresa",
    "AMUSED": "humor",
    "HIGH_FIVE": "high_five",
    "INTERRUPTED": "interrumpido",
    "SCIENTIFIC_PROCESSING": "validacion_matematica",
}


def select_micro_expression(text: str, *, event_kind: str = "") -> dict | None:
    """Selector ligero local de microrreacciones expresivas (0 llamadas al LLM, < 1 ms).

    Inspirado en la selección contextual de gestos durante el habla de Reachy Mini,
    adaptado al ojo central y los 9 anillos orbitales de SERAPH.
    """
    import re

    ek = (event_kind or "").strip().upper()
    if ek == "HIGH_FIVE":
        return {"state": "HIGH_FIVE", "intent": "high_five", "intensity": 0.96, "gazeTarget": "front", "durationMs": 2200}
    if ek == "INTERRUPTED":
        return {"state": "INTERRUPTED", "intent": "interrumpido", "intensity": 0.82, "gazeTarget": "front", "durationMs": 850}
    if ek == "SCIENTIFIC_PROCESSING":
        return {"state": "SCIENTIFIC_PROCESSING", "intent": "concentracion", "intensity": 0.90, "gazeTarget": "equation", "durationMs": 2600}

    q = str(text or "").strip().lower()
    if not q:
        return None
    if re.search(r"\b(jaja|haha|broma|chiste|gracioso|divertid|chimba|parcero|socio|funny|joke|lol|lustig|witz)\b", q):
        return {"state": "AMUSED", "intent": "humor", "intensity": 0.84, "gazeTarget": "front", "durationMs": 2200}
    if re.search(r"\b(wow|guau|incre[ií]ble|asombros|sorprend|whoa|amazing|unglaublich|すごい|驚)\b|!{2,}", q):
        return {"state": "SURPRISED", "intent": "sorpresa", "intensity": 0.88, "gazeTarget": "front", "durationMs": 1700}
    if re.search(r"\b(por\s+qu[eé]|c[oó]mo\s+funciona|interesante|hip[oó]tesis|curios|wonder|why|how\s+does|warum|interessant|pourquoi)\b|\?", q):
        return {"state": "CURIOUS", "intent": "curiosidad", "intensity": 0.78, "gazeTarget": "think_up_right", "durationMs": 2100}
    if re.search(r"\b(demostr|teorema|derivada|integral|runge|kutta|gravitacional|relatividad|cu[aá]ntic|ecuaci[oó]n|sympy|eigen)\b", q):
        return {"state": "SCIENTIFIC_PROCESSING", "intent": "concentracion", "intensity": 0.86, "gazeTarget": "equation", "durationMs": 2400}
    return None


def build_visual_state(
    state: str,
    *,
    math_active: bool = False,
    science_active: bool = False,
    pedagogy_active: bool = False,
    memory_active: bool = False,
    layer: str | None = None,
) -> VisualState:
    mapped = EXPRESSIVE_STATES.get(str(state or "").upper(), state)
    canonical = mapped if mapped in STATE_PROFILES else "reposo"
    label, intensity, base_weights, default_layer = STATE_PROFILES[canonical]
    weights = list(base_weights)
    if memory_active:
        weights[1] = max(weights[1], 0.85)
    if math_active:
        weights[4] = max(weights[4], 0.95)
    if science_active:
        weights[5] = max(weights[5], 0.92)
    if pedagogy_active:
        weights[6] = max(weights[6], 0.88)
    active = [idx + 1 for idx, weight in enumerate(weights) if weight >= 0.65]
    return VisualState(
        state=canonical,
        label=label,
        active_rings=active,
        ring_weights=[round(w, 2) for w in weights],
        intensity=round(intensity, 2),
        cognitive_layer=layer or default_layer,
    )


def ring_catalog() -> list[dict]:
    return [dict(item) for item in RING_IDENTITIES]
