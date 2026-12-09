"""Capa 3: Clasificación flexible de intenciones, idioma y activación selectiva de recursos.

Sustituye la estructura científica rígida obligatoria por interpretación contextual:
- Distingue 12 intenciones combinables sin llamadas extra al LLM.
- Decide selectivamente si activar CAS/SymPy, tarjetas de sustentación, laboratorio o perfil.
- Detecta idioma principal de la conversación (es, en, fr) ignorando código y términos técnicos.
"""
from __future__ import annotations

import re
from dataclasses import asdict, dataclass, field

# Palabras funcionales frecuentes por idioma (ignora tokens técnicos como zip, rar, python, import)
_EN_MARKERS = re.compile(
    r"\b(the|what|how|why|where|when|explain|tell|can|could|would|should|please|about|with|from|this|that|your|our|mission|vision|hello|hi|thanks|thank|write|calculate|prove|show|between)\b",
    re.I,
)
_FR_MARKERS = re.compile(
    r"\b(bonjour|salut|merci|pourquoi|comment|quel|quelle|quels|quelles|peux|pouvez|explique|expliquer|notre|votre|avec|dans|pour|une|des|les|est-ce|qu'est|démontre|calcule|bonjour|bonsoir|parle|français)\b",
    re.I,
)
_ES_MARKERS = re.compile(
    r"\b(hola|gracias|qué|cómo|por qué|cuál|cuáles|explica|explicame|demuestra|calcula|nuestra|nuestro|misión|visión|sobre|para|una|unos|unas|los|las|con|sin|puedes|quiero|necesito|dime|háblame|parametriza|intersección)\b",
    re.I,
)


from .multilingual import detect_language_code


def detect_language(text: str) -> str:
    """Detecta el idioma principal (es, en, fr, de, it, pt, ja) ignorando bloques de código y extensiones."""
    return detect_language_code(text, fallback="es")


@dataclass
class PedagogyPlan:
    intent: str  # intención primaria compatible con contratos previos
    level: str  # intuitivo | principiante | fundamental | intermedio | universitario | formal | avanzado | investigacion
    intents: list[str] = field(default_factory=list)
    language: str = "es"
    discipline: str = "general"
    epistemic_note: str = ""
    prerequisites: list[str] = field(default_factory=list)
    common_misconceptions: list[str] = field(default_factory=list)
    check_question: str = ""
    card_type: str = "general"
    stages_applied: list[str] = field(default_factory=list)
    # Activación selectiva (Sección 14) y control de los 3 canales (Sección 4)
    needs_cas: bool = False
    needs_cards: bool = False
    needs_lab: bool = False
    needs_profile_context: bool = False
    needs_project_context: bool = False
    is_code: bool = False

    def to_dict(self) -> dict:
        return asdict(self)


def infer_level(question: str, learning_memory: dict | None = None) -> str:
    q = question.lower()
    if re.search(r"\b(intuitiv[oa]|intuici[oó]n|sin ecuaciones|conceptualmente|intuitively)\b", q):
        return "intuitivo"
    if re.search(r"\b(principiante|desde cero|b[aá]sico|no entiendo|sencillo|para alguien que empieza|beginner|from scratch)\b", q):
        return "principiante"
    if re.search(r"\b(investigaci[oó]n|paper|estado del arte|abierto|frontera|research)\b", q):
        return "investigacion"
    if re.search(r"\b(formal|axi[oó]matic|riguros[oa]|teorema|variedad|simpl[eé]ctic|topolog[ií]a|residuos|covarian)\b", q):
        return "formal"
    if re.search(r"\b(tensor|lagrangian|hamiltonian|schr[oö]dinger|dirac|hilbert|teor[ií]a de cuerdas|gauge|lorentz|minkowski)\b", q):
        return "avanzado"
    return "universitario"


def infer_discipline(question: str) -> str:
    q = question.lower()
    if re.search(r"schr[oö]dinger|cu[aá]ntic|quantum|hilbert|dirac|ket|bra|operador|esp[ií]n|t[uú]nel", q):
        return "Mecánica cuántica"
    if re.search(r"lorentz|minkowski|relatividad|relativity|espacio-tiempo|m[eé]trica|kerr|schwarzschild|hawking|agujero[s]?\s+negro|geod[eé]sic|einstein", q):
        return "Relatividad"
    if re.search(r"maxwell|electromagnet|faraday|amp[eè]re|gauss|campo el[eé]ctrico|magn[eé]tico", q):
        return "Electromagnetismo"
    if re.search(r"lagrang|hamilton|euler-lagrange|simpl[eé]ctic|variacional|p[eé]ndulo|bernoulli|fluido|newton", q):
        return "Mecánica clásica y analítica"
    if re.search(r"cuerdas|string theory|gauge|campos|part[ií]culas|supersimetr|gravedad cu[aá]ntica", q):
        return "Física teórica"
    if re.search(r"bode|pid|espacio de estados|estabilidad|transferencia|control|rob[oó]tic|cinem[aá]tic|filtro|fourier|laplace", q):
        return "Control, señales y robótica"
    if re.search(r"rlc|circuito|kirchhoff|impedancia|transistor|amplificador|electr[oó]nic", q):
        return "Ingeniería eléctrica y electrónica"
    if re.search(r"python|algoritmo|c[oó]digo|script|funci[oó]n|bucle|archivo|\.zip|\.rar|c\+\+|javascript|sql|api|clase", q):
        return "Programación y computación"
    if re.search(r"paraboloide|cilindro|esfera|plano|parametriza|intersecci[oó]n|superficie|curva|gradiente|rotacional|divergencia|variedad|topolog|residuos|derivada|integral|matriz|vectorial|ecuaci[oó]n diferencial|l[ií]mite", q):
        return "Matemáticas"
    return "general"


def classify_pedagogy(question: str, learning_memory: dict | None = None) -> PedagogyPlan:
    """Clasificador flexible multi-intención con activación selectiva de módulos."""
    q = question.strip().lower()
    lang = detect_language(question)
    level = infer_level(question, learning_memory)
    discipline = infer_discipline(question)

    epistemic_note = ""
    if "schr" in q and ("hamilton" in q or "demuestr" in q or "deduc" in q or "prove" in q):
        epistemic_note = (
            "Distinción epistemológica: la ecuación de Schrödinger no se deduce únicamente de la mecánica "
            "hamiltoniana clásica sin introducir postulados cuánticos (E → iħ∂/∂t, p → -iħ∇ y superposición)."
        )
    elif "cuerdas" in q or "string theory" in q or "théorie des cordes" in q or "gravedad cu" in q:
        epistemic_note = (
            "Distinción epistemológica: la teoría de cuerdas es un marco teórico-matemático sin confirmación experimental directa hasta hoy."
        )

    # ---------- Detección de intenciones combinables ----------
    intents: list[str] = []

    is_project = bool(re.search(
        r"\b(nuestra\s+visi[oó]n|nuestra\s+misi[oó]n|visi[oó]n\s+y\s+misi[oó]n|misi[oó]n\s+y\s+visi[oó]n|"
        r"objetivo\s+del\s+proyecto|qu[eé]\s+es\s+seraph|qui[eé]n\s+eres|para\s+qu[eé]\s+existes|nuestro\s+proyecto|"
        r"our\s+mission|our\s+vision|notre\s+mission|notre\s+vision)\b",
        q,
    ))
    is_philosophical = bool(re.search(
        r"\b(filosof[ií]a|sentido|prop[oó]sito|consciencia|conciencia|[eé]tica|futuro\s+de\s+la\s+ciencia|"
        r"evoluci[oó]n|humanidad|significado\s+de|qu[eé]\s+opinas|piensas\s+que|reflexi[oó]n|philosophy|meaning)\b",
        q,
    ))
    is_personal = bool(re.search(
        r"\b(me\s+siento|estoy\s+(?:muy\s+)?(?:cansad|nervios|motivad|preocupad|content)|tengo\s+miedo|mi\s+carrera|"
        r"qu[eé]\s+me\s+aconsejas|c[oó]mo\s+ves\s+(?:mi|eso)|c[oó]mo\s+(?:has\s+estado|te\s+sientes)|"
        r"mi\s+vida|motivaci[oó]n|qu[eé]\s+tal\s+me\s+ve|nos\s+da\s+para\s+prepararlo|"
        r"no\s+puedes?\s+meter\s+la\s+cucharada|me\s+lo\s+voy\s+a\s+llevar)\b",
        q,
    ))
    is_casual = bool(re.fullmatch(
        r"[\s¿¡]*(?:(?:hola|hey|buenas|oye)\s*,?\s*)?(?:seraph\s*,?\s*)?(?:amigo\s*,?\s*)?(?:hola|hey|buenas|buenos\s+d[ií]as|buenas\s+tardes|buenas\s+noches|hello|hi|bonjour|salut|"
        r"hallo|guten\s+(?:tag|morgen|abend)|ciao|buongiorno|ol[aá]|oi|tudo\s+bem|como\s+vai|wie\s+geht(?:'s|\s+es\s+dir)?|"
        r"how\s+are\s+you|how\s+have\s+you\s+been|what's\s+up|c[oó]mo\s+(?:est[aá]s|has\s+estado(?:\s+t[uú])?)|todo\s+bien|qu[eé]\s+(?:tal|m[aá]s)|"
        r"gracias|thank\s+you|thanks|merci|danke|grazie|obrigad[oa]|listo|perfecto|ok|vale|entendido|こんにちは|ありがとう|"
        r"(?:antes\s+de\s+eso[,\s]+)?(?:primero\s+que\s+todo[,\s]+)?quiero\s+saber\s+c[oó]mo\s+has\s+estado(?:\s+t[uú])?)[\s!?.。！？]*",
        q,
    ))
    is_code = bool(re.search(
        r"\b(python|c[oó]digo|algoritmo|script|programa|programar|funci[oó]n\s+en|clase\s+en|bucle|compil|"
        r"archivo[s]?|\.zip|\.rar|\.csv|\.json|c\+\+|javascript|typescript|rust|verilog|matlab|bash|sql|regex)\b",
        q,
    ))
    is_dim_check = bool(re.search(
        r"\b(dimensional|unidades\s+de|homogeneidad)\b|f\s*=\s*m\s*\*?\s*v\b|e\s*=\s*m\s*\*?\s*c\b",
        q,
    ))
    is_formal_proof = bool(re.search(
        r"\b(demuestra|demostraci[oó]n|deduce|deducci[oó]n|teorema|prueba\s+que|prove\s+that|démontre)\b",
        q,
    ))
    is_math_solve = bool(re.search(
        r"\b(calcula|resuelve|integral|derivada|l[ií]mite|ecuaci[oó]n\s+diferencial|y''|d\^2y|d2y/dx2|"
        r"producto\s+vectorial|producto\s+cruz|parametriza|parametrizaci[oó]n|intersecci[oó]n|matriz|determinante|"
        r"autovalor|eigenvalue|gradiente|rotacional|divergencia|serie\s+de|transformada|solve|integrate|differentiate)\b",
        q,
    ))
    is_lab_visual = bool(re.search(
        r"\b(grafica|gr[aá]fica|visualiza|visualizaci[oó]n|dibuja|representa(?:r)?\s+(?:la|el|en|gr[aá]ficamente)|"
        r"simula|simulaci[oó]n|diagrama|superficie|paraboloide|cilindro|esfera|plano\s+desplazado|curva\s+param[eé]trica|"
        r"campo\s+vectorial|espacio\s+de\s+fases|bode|plot|graph|visualize|3d)\b",
        q,
    ))
    is_conceptual = bool(re.search(
        r"\b(expl[ií]ca(?:me|nos|le)?|qu[eé]\s+es|c[oó]mo\s+funciona|diferencia\s+entre|por\s+qu[eé]|describe(?:me)?|desarrolla|explain|what\s+is|how\s+does|explique|qu'est-ce)\b",
        q,
    ))

    if is_casual:
        intents.append("conversacion_cotidiana")
    if is_project:
        intents.append("discusion_proyecto")
    if is_philosophical:
        intents.append("conversacion_filosofica")
    if is_personal:
        intents.append("reflexion_personal")
    if is_code:
        intents.append("programacion")
    if is_formal_proof:
        intents.append("demostracion_formal")
    if is_math_solve or is_dim_check:
        intents.append("resolucion_matematica")
    if is_lab_visual:
        intents.append("experimentacion_cientifica")
    if is_conceptual and not is_project and not is_philosophical:
        intents.append("ensenanza_conceptual")
    if not intents:
        if len(q) <= 85 and not re.search(r"[=^\\]", q):
            intents.append("conversacion_cotidiana")
        else:
            intents.append("consulta_tecnica_breve")

    # ---------- Rutas CAS verificadas existentes (solo cuando realmente aplican) ----------
    if is_dim_check and not is_code:
        return PedagogyPlan(
            intent="verificacion_dimensional",
            level=level,
            intents=intents,
            language=lang,
            discipline=discipline,
            prerequisites=["Magnitudes fundamentales del SI (L, M, T, I, Θ)"],
            common_misconceptions=["Confundir igualdad numérica con homogeneidad dimensional"],
            check_question="¿Qué factor físico habría que incorporar para restaurar la homogeneidad dimensional?",
            card_type="ecuaciones",
            stages_applied=["identificacion", "desarrollo", "comprobacion"],
            needs_cas=True,
            needs_cards=True,
            needs_lab=False,
        )

    if re.search(r"maxwell", q) and re.search(r"luz|onda|velocidad|propagaci", q) and "covarian" not in q:
        return PedagogyPlan(
            intent="demostracion",
            level=level,
            intents=intents or ["demostracion_formal"],
            language=lang,
            discipline="Electromagnetismo",
            prerequisites=["Divergencia y rotacional", "Identidad del doble rotacional"],
            common_misconceptions=["Confundir el número de onda k (1/m) con la velocidad c (m/s)"],
            check_question="Si la onda viajara en un dieléctrico con permitividad relativa mayor que uno, ¿cómo cambiaría su rapidez?",
            card_type="demostracion",
            stages_applied=["hipotesis", "desarrollo", "interpretacion_fisica", "comprobacion"],
            needs_cas=True,
            needs_cards=True,
            needs_lab=is_lab_visual,
        )

    if re.search(r"ecuaci[oó]n diferencial|segundo orden|y''|d\^2y|d2y/dx2", q):
        return PedagogyPlan(
            intent="resolucion",
            level=level,
            intents=intents,
            language=lang,
            discipline="Matemáticas",
            prerequisites=["Ecuación característica y raíces complejas"],
            common_misconceptions=["Omitir una de las dos constantes arbitrarias en orden 2"],
            check_question="¿Por qué una EDO de segundo orden requiere dos condiciones iniciales?",
            card_type="demostracion",
            stages_applied=["datos", "desarrollo", "comprobacion"],
            needs_cas=True,
            needs_cards=True,
            needs_lab=is_lab_visual,
        )

    if re.search(r"derivada parcial|parciales", q) and re.search(r"principiante|desde cero|qu[eé]\s+es|explica|intuitiv", q):
        return PedagogyPlan(
            intent="explicacion_conceptual",
            level=level,
            intents=intents,
            language=lang,
            discipline="Matemáticas",
            prerequisites=["Derivada ordinaria como pendiente"],
            common_misconceptions=["Derivar todas las variables simultáneamente"],
            check_question="Si f(x, y) = x²y, ¿qué resulta al derivar parcialmente respecto a y?",
            card_type="definicion",
            stages_applied=["intuicion", "ejemplo", "comprobacion"],
            needs_cas=True,
            needs_cards=True,
            needs_lab=is_lab_visual,
        )

    if re.search(r"producto vectorial|producto cruz", q):
        return PedagogyPlan(
            intent="demostracion",
            level=level,
            intents=intents,
            language=lang,
            discipline="Matemáticas",
            prerequisites=["Determinante 3×3"],
            common_misconceptions=["Suponer conmutatividad (a×b = −b×a)"],
            check_question="¿Cuánto vale el producto vectorial de dos vectores paralelos?",
            card_type="diagrama",
            stages_applied=["definicion", "calculo", "comprobacion"],
            needs_cas=True,
            needs_cards=True,
            needs_lab=is_lab_visual,
        )

    # ---------- Conversación natural, filosófica, personal o de proyecto (0 tarjetas, 0 SymPy) ----------
    if any(i in intents for i in ("conversacion_cotidiana", "discusion_proyecto", "conversacion_filosofica", "reflexion_personal")) and not (
        is_code or is_math_solve or is_formal_proof or is_lab_visual
    ):
        primary = intents[0]
        return PedagogyPlan(
            intent=primary,
            level=level,
            intents=intents,
            language=lang,
            discipline="general",
            epistemic_note=epistemic_note,
            card_type="conversacion",
            stages_applied=[],
            needs_cas=False,
            needs_cards=False,
            needs_lab=False,
            needs_profile_context=is_personal or is_project,
            needs_project_context=is_project or is_philosophical,
            is_code=False,
        )

    # ---------- Programación (sin validación dimensional, tarjetas limpias con código) ----------
    if is_code:
        return PedagogyPlan(
            intent="programacion",
            level=level,
            intents=intents,
            language=lang,
            discipline="Programación y computación",
            epistemic_note=epistemic_note,
            card_type="codigo",
            stages_applied=[],
            needs_cas=False,
            needs_cards=True,
            needs_lab=is_lab_visual,
            needs_profile_context=False,
            needs_project_context=is_project,
            is_code=True,
        )

    # ---------- Matemáticas / Demostración / Experimentación científica ----------
    needs_cas = bool(re.search(r"\b(integra|deriva|l[ií]mite|simplifica|resuelve|cu[aá]nto\s+es)\b", q) and not is_lab_visual and not re.search(r"paraboloide|cilindro|esfera|parametriza|schr[oö]dinger", q))
    needs_cards = bool(is_math_solve or is_formal_proof or is_lab_visual or (is_conceptual and discipline != "general"))
    primary = (
        "demostracion" if is_formal_proof
        else "resolucion" if is_math_solve
        else "experimentacion_cientifica" if is_lab_visual
        else "explicacion_conceptual" if is_conceptual
        else "consulta_tecnica_breve"
    )
    return PedagogyPlan(
        intent=primary,
        level=level,
        intents=intents,
        language=lang,
        discipline=discipline,
        epistemic_note=epistemic_note,
        card_type="demostracion" if (is_formal_proof or is_math_solve) else ("diagrama" if is_lab_visual else "resumen"),
        stages_applied=[],
        needs_cas=needs_cas,
        needs_cards=needs_cards,
        needs_lab=is_lab_visual,
        needs_profile_context=False,
        needs_project_context=is_project,
        is_code=False,
    )
