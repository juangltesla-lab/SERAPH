"""SERAPH — Universal Scientific Speech Engine (USSE).

Compuerta única y obligatoria entre el razonamiento / herramientas y cualquier proveedor TTS.
Arquitectura transversal (FASE 2, 4 y 5 · Secciones 6, 7, 8, 9, 11 y 16):

1. Separación estricta de representación dual (`display_text`, `equations`, `speech_text`, etc.).
2. Dos modos explícitos de narración matemática:
   - `NarrationMode.NATURAL` (predeterminado): explica significado físico/matemático sin recitar
     40 índices crudos ni caer en muletillas vacías.
   - `NarrationMode.EXACT_MATH`: lectura semántica completa vía KaTeX -> MathML -> SRE cuando
     el usuario solicita leer una ecuación, sus índices o una demostración paso a paso.
3. Pipeline de 7 filtros obligatorios antes de TTS:
   - Filtro 1: Clasificación de contenido y canal (`SPEECH_CONTENT` únicamente).
   - Filtro 2: Análisis matemático real (KaTeX + Speech Rule Engine).
   - Filtro 3: Interpretación semántica fiel al contexto (Natural vs Exacto).
   - Filtro 4: Normalización lingüística universal en español latinoamericano (números,
     decimales con coma, fracciones, unidades, siglas, química, astronomía, coordenadas, Unicode).
   - Filtro 5: Adaptación fonética por proveedor (texto plano verificado para Fish/Piper/OS;
     SSML IPA estrictamente para Google Cloud TTS).
   - Filtro 6: Detección de artefactos técnicos residuales (LaTeX, JSON, HTML/XML, código,
     claves snake_case, marcadores internos, palabras cortadas).
   - Filtro 7: Validación de integridad semántica y recuperación segura en 4 pasos (jamás
     envía texto corrupto al sintetizador).
4. Guardia de Integridad Científica (Sección 16): impide afirmar simulaciones ejecutadas,
   renormalización demostrada o eliminación de singularidades sin cálculo/simulación real.
5. Buffer circular de trazas A->I para auditoría técnica en `/api/speech/diagnostics`.
"""
from __future__ import annotations

import re
import time
import unicodedata
from collections import deque
from dataclasses import dataclass, field
from enum import Enum
from typing import Any

from .channel_guard import ChannelEnvelope, MessageChannel, authorize_for_tts, strip_tool_and_raw_artifacts
from .math_repr import latex_to_speech_via_sre, summarize_complex_equation_natural
from .phonetic_dict import apply_phonetic_adaptation
from .scientific_normalizer import decimal_to_spanish, int_to_spanish, normalize_scientific_spanish
from .verbal import has_forbidden_speech_artifacts, validate_speech_text


class NarrationMode(str, Enum):
    NATURAL = "natural"
    EXACT_MATH = "exact_math"


_EXACT_MATH_TRIGGERS = re.compile(
    r"\b(?:"
    r"l[eé]eme\s+(?:la\s+|esa\s+|esta\s+)?ecuaci[oó]n(?:\s+completa)?|"
    r"lee\s+(?:la\s+|esa\s+|esta\s+)?(?:ecuaci[oó]n|f[oó]rmula|expresi[oó]n)|"
    r"explica\s+cada\s+t[eé]rmino|"
    r"lee\s+los\s+[ií]ndices|"
    r"t[eé]rmino\s+(?:por|a)\s+t[eé]rmino|"
    r"s[ií]mbolo\s+(?:por|a)\s+s[ií]mbolo|"
    r"desarrolla\s+(?:la\s+)?demostraci[oó]n\s+paso\s+a\s+paso|"
    r"modo\s+matem[aá]tico\s+exacto|"
    r"lectura\s+exacta"
    r")\b",
    re.I,
)


def detect_narration_mode(user_question: str = "", *, detailed: bool = False) -> NarrationMode:
    """Determina si el turno usa Modo Natural (predeterminado) o Modo Matemático Exacto."""
    if detailed:
        return NarrationMode.EXACT_MATH
    if user_question and _EXACT_MATH_TRIGGERS.search(user_question):
        return NarrationMode.EXACT_MATH
    return NarrationMode.NATURAL


# ---------- Filtro 4: Normalización lingüística universal complementaria ----------

_CHEMICAL_FORMULAS: tuple[tuple[re.Pattern, str], ...] = (
    (re.compile(r"\bH[₂2]O\b"), "agua, H dos O"),
    (re.compile(r"\bCO[₂2]\b"), "dióxido de carbono, C O dos"),
    (re.compile(r"\bH[₂2]CO[₃3]\b"), "ácido carbónico, H dos C O tres"),
    (re.compile(r"\bH[₂2]SO[₄4]\b"), "ácido sulfúrico, H dos S O cuatro"),
    (re.compile(r"\bCH[₄4]\b"), "metano, C H cuatro"),
    (re.compile(r"\bNH[₃3]\b"), "amoníaco, N H tres"),
    (re.compile(r"\bO[₂2]\b"), "oxígeno molecular, O dos"),
    (re.compile(r"\bH[₂2]\b"), "hidrógeno molecular, H dos"),
    (re.compile(r"\bN[₂2]\b"), "nitrógeno molecular, N dos"),
    (re.compile(r"\bNaCl\b"), "cloruro de sodio"),
    (re.compile(r"\bFe[²2]\+"), "hierro dos positivo"),
    (re.compile(r"\bFe[³3]\+"), "hierro tres positivo"),
    (re.compile(r"\bCa[²2]\+"), "calcio dos positivo"),
)

_UNITS_MAP: tuple[tuple[re.Pattern, str], ...] = (
    (re.compile(r"(?<=\d)\s*m\s*/\s*s[²2]\b"), " metros por segundo al cuadrado"),
    (re.compile(r"(?<=\d)\s*m\s*/\s*s\b"), " metros por segundo"),
    (re.compile(r"(?<=\d)\s*km\s*/\s*s\b"), " kilómetros por segundo"),
    (re.compile(r"(?<=\d)\s*km\s*/\s*h\b"), " kilómetros por hora"),
    (re.compile(r"(?<=\d)\s*m[³3]\s*/\s*h\b"), " metros cúbicos por hora"),
    (re.compile(r"(?<=\d)\s*m[³3]\s*/\s*s\b"), " metros cúbicos por segundo"),
    (re.compile(r"(?<=\d)\s*L\s*/\s*s\b"), " litros por segundo"),
    (re.compile(r"(?<=\d)\s*L\s*/\s*min\b"), " litros por minuto"),
    (re.compile(r"(?<=\d)\s*kg\s*/\s*m[³3]\b"), " kilogramos por metro cúbico"),
    (re.compile(r"(?<=\d)\s*g\s*/\s*cm[³3]\b"), " gramos por centímetro cúbico"),
    (re.compile(r"(?<=\d)\s*μm\b"), " micrómetros"),
    (re.compile(r"(?<=\d)\s*um\b"), " micrómetros"),
    (re.compile(r"(?<=\d)\s*nm\b"), " nanómetros"),
    (re.compile(r"(?<=\d)\s*Å\b"), " ángstroms"),
    (re.compile(r"(?<=\d)\s*GeV\b"), " gigaelectronvoltios"),
    (re.compile(r"(?<=\d)\s*MeV\b"), " megaelectronvoltios"),
    (re.compile(r"(?<=\d)\s*TeV\b"), " teraelectronvoltios"),
    (re.compile(r"(?<=\d)\s*keV\b"), " kiloelectronvoltios"),
    (re.compile(r"(?<=\d)\s*eV\b"), " electronvoltios"),
    (re.compile(r"(?<=\d)\s*MPa\b"), " megapascales"),
    (re.compile(r"(?<=\d)\s*kPa\b"), " kilopascales"),
    (re.compile(r"(?<=\d)\s*Pa\b"), " pascales"),
    (re.compile(r"(?<=\d)\s*GHz\b"), " gigahercios"),
    (re.compile(r"(?<=\d)\s*MHz\b"), " megahercios"),
    (re.compile(r"(?<=\d)\s*kHz\b"), " kilohercios"),
    (re.compile(r"(?<=\d)\s*Hz\b"), " hercios"),
    (re.compile(r"(?<=\d)\s*kW\b"), " kilovatios"),
    (re.compile(r"(?<=\d)\s*MW\b"), " megavatios"),
    (re.compile(r"(?<=\d)\s*W\b"), " vatios"),
    (re.compile(r"(?<=\d)\s*kJ\b"), " kiloyuls"),
    (re.compile(r"(?<=\d)\s*Mpc\b"), " megapársecs"),
    (re.compile(r"(?<=\d)\s*kpc\b"), " kilopársecs"),
    (re.compile(r"(?<=\d)\s*pc\b"), " pársecs"),
    (re.compile(r"(?<=\d)\s*K\b(?![\w-])"), " kelvin"),
    (re.compile(r"(?<=\d)\s*M_?[☉⊙]"), " masas solares"),
    (re.compile(r"(?<=\d)\s*L_?[☉⊙]"), " luminosidades solares"),
    (re.compile(r"(?<=\d)\s*R_?[☉⊙]"), " radios solares"),
)

_ACRONYMS_ES: tuple[tuple[re.Pattern, str], ...] = (
    (re.compile(r"\bJWST\b"), "telescopio espacial James Webb"),
    (re.compile(r"\bNPSHa\b"), "ene pe ese hache disponible"),
    (re.compile(r"\bNPSHr\b"), "ene pe ese hache requerido"),
    (re.compile(r"\bNPSH\b"), "ene pe ese hache"),
    (re.compile(r"\bICRS\b"), "sistema de referencia celeste internacional"),
    (re.compile(r"\bWCS\b"), "sistema de coordenadas astronómicas"),
    (re.compile(r"\bFITS\b"), "archivo FITS"),
    (re.compile(r"\bSED\b"), "distribución espectral de energía"),
    (re.compile(r"\bR\s*CrB\b|\bRCrB\b"), "tipo R Coronae Borealis"),
    (re.compile(r"\bpH\b"), "pe hache"),
    (re.compile(r"\bFOV\b|\bFoV\b"), "campo de visión"),
)

_UNICODE_MATH_EXTRA: tuple[tuple[str, str], ...] = (
    ("⇌", " en equilibrio reversible con "),
    ("⇔", " si y solo si "),
    ("⇒", " implica "),
    ("→", " tiende a "),
    ("←", " proviene de "),
    ("∀", " para todo "),
    ("∄", " no existe "),
    ("∃", " existe "),
    ("∅", " conjunto vacío "),
    ("∈", " pertenece a "),
    ("∉", " no pertenece a "),
    ("⊆", " subconjunto de "),
    ("⊇", " superconjunto de "),
    ("⊂", " contenido en "),
    ("⊃", " contiene a "),
    ("∪", " unión "),
    ("∩", " intersección "),
    ("∝", " es proporcional a "),
    ("≡", " es idéntico a "),
    ("≈", " es aproximadamente igual a "),
    ("≠", " distinto de "),
    ("≤", " menor o igual que "),
    ("≥", " mayor o igual que "),
    ("±", " más o menos "),
    ("∓", " menos o más "),
    ("∞", " infinito "),
    ("ℏ", " hache barra "),
    ("□", " operador de Alembert "),
    ("◻", " operador de Alembert "),
    ("∇", " nabla "),
    ("∂", " derivada parcial "),
    ("∑", " sumatoria "),
    ("∏", " productoria "),
    ("∭", " integral triple "),
    ("∬", " integral doble "),
    ("∮", " integral de contorno "),
    ("∫", " integral "),
    ("√", " raíz cuadrada de "),
    ("⊗", " producto tensorial "),
    ("⊕", " suma directa "),
    ("⊥", " perpendicular a "),
    ("∥", " paralelo a "),
    ("∠", " ángulo "),
    ("∘", " compuesto con "),
    ("·", " por "),
    ("×", " por "),
    ("÷", " dividido entre "),
)


def disambiguate_ambiguous_characters(text: str, *, lang: str = "es") -> str:
    """Desambiguador contextual de caracteres (Sección 3):
    Distingue guion tipográfico de signo negativo, resta, rango numérico, prima de derivada vs
    minutos/segundos de arco, y superíndices/subíndices según el entorno sintáctico real.
    """
    s = text or ""
    if not s or lang != "es":
        return s

    # 1. Guion largo (—) o en-dash espaciado ( – ) en prosa -> pausa de coma, JAMÁS "menos"
    s = re.sub(r"\s*[—]\s*", ", ", s)
    s = re.sub(r"(?<=[A-Za-zÀ-ÖØ-öø-ÿ])\s+[–]\s+(?=[A-Za-zÀ-ÖØ-öø-ÿ])", ", ", s)

    # 2. Rango numérico con en-dash (ej. "2–5", "10–20") -> "de 2 a 5" (antes de tratar signos negativos)
    s = re.sub(r"(?<![\d.,-])(\d+(?:[.,]\d+)?)\s*–\s*(\d+(?:[.,]\d+)?)(?![\d.,])", r"de \1 a \2", s)

    # 3. Prima de derivada vs minutos/segundos de arco:
    #    Tras letra de función (f'(x), f''(x), f′(x), g″(x), y') -> derivada prima / segunda
    #    (Cuando sigue a un dígito como 50′ o 13.7″ NO se toca aquí; lo maneja el normalizador de coordenadas)
    _fn_spoken = {"f": "efe", "g": "ge", "h": "hache", "p": "pe", "q": "cu", "r": "erre", "s": "ese", "y": "ye", "F": "efe", "G": "ge", "H": "hache"}
    _var_spoken = {"x": "equis", "y": "ye", "z": "zeta", "t": "te", "u": "u", "v": "ve", "w": "doble ve", "n": "ene", "k": "ka", "h": "hache", "a": "a", "b": "be"}
    _small_num = {"0": "cero", "1": "uno", "2": "dos", "3": "tres", "4": "cuatro", "5": "cinco", "6": "seis", "7": "siete", "8": "ocho", "9": "nueve", "10": "diez"}
    _ord_pow = {"2": "al cuadrado", "3": "al cubo", "4": "a la cuarta", "5": "a la quinta", "6": "a la sexta"}

    def _fn_call_repl(m: re.Match, suffix: str = "") -> str:
        fn = _fn_spoken.get(m.group(1), m.group(1))
        arg = _var_spoken.get(m.group(2), m.group(2))
        mid = f" {suffix}" if suffix else ""
        return f"{fn}{mid} de {arg}"

    s = re.sub(r"\b([fghypqrFGH])(?:'{3}|‴)\s*\(\s*([xyztuv])\s*\)", lambda m: _fn_call_repl(m, "tercera"), s)
    s = re.sub(r"\b([fghypqrFGH])(?:'{2}|″)\s*\(\s*([xyztuv])\s*\)", lambda m: _fn_call_repl(m, "segunda"), s)
    s = re.sub(r"\b([fghypqrFGH])(?:'|′)\s*\(\s*([xyztuv])\s*\)", lambda m: _fn_call_repl(m, "prima"), s)
    s = re.sub(r"\b([fghypqrFGH])(?:'{3}|‴)\s*\(", r"\1 tercera de (", s)
    s = re.sub(r"\b([fghypqrFGH])(?:'{2}|″)\s*\(", r"\1 segunda de (", s)
    s = re.sub(r"\b([fghypqrFGH])(?:'|′)\s*\(", r"\1 prima de (", s)
    s = re.sub(r"\b([fghypqrFGH])(?:'{2}|″)(?=\s*(?:=|,|\.|;|$|\s))", r"\1 segunda", s)
    s = re.sub(r"\b([fghypqrFGH])(?:'|′)(?=\s*(?:=|,|\.|;|$|\s))", r"\1 prima", s)
    # Notación funcional simple f(x), g(x), h(t) -> "efe de equis" (evita pausas bruscas por paréntesis en TTS)
    s = re.sub(r"\b([fghpqsFGH])\s*\(\s*([xyztuv])\s*\)", lambda m: _fn_call_repl(m, ""), s)

    # 3b. Potencias en sintaxis Python/SymPy (x**3), caret (x^3) y Unicode (x³) -> español natural sin "ele3"
    def _pow_repl(m: re.Match) -> str:
        base_raw = m.group(1)
        sign = (m.group(2) or "").strip()
        exp_raw = m.group(3).strip()
        base = _var_spoken.get(base_raw, base_raw)
        if sign in {"-", "−"}:
            exp_w = _small_num.get(exp_raw, _var_spoken.get(exp_raw, exp_raw))
            return f"{base} a la menos {exp_w}"
        if exp_raw in _ord_pow:
            return f"{base} {_ord_pow[exp_raw]}"
        exp_w = _small_num.get(exp_raw, _var_spoken.get(exp_raw, exp_raw))
        return f"{base} a la {exp_w}"

    s = re.sub(r"\b([xyztuvabce])\s*(?:\*\*|\^)\s*\{?\s*\(?\s*([−-])?\s*(\d+|[nmkxyzt])\s*\)?\s*\}?", _pow_repl, s)
    s = re.sub(r"\b(\d+)\s*\*\s*([xyztuv])\b", lambda m: f"{_small_num.get(m.group(1), m.group(1))} {_var_spoken.get(m.group(2), m.group(2))}", s)
    s = re.sub(r"\b(\d)([xyzt])\b", lambda m: f"{_small_num.get(m.group(1), m.group(1))} {_var_spoken.get(m.group(2), m.group(2))}", s)
    # Superíndices Unicode antes de resta binaria para que "x³ - 3x" -> "equis al cubo menos tres equis"
    sup_neg = {"⁻¹": " a la menos uno", "⁻²": " a la menos dos", "⁻³": " a la menos tres"}
    for k, v in sup_neg.items():
        if k in s:
            s = s.replace(k, v)
    s = re.sub(r"\b([xyztuv])²", lambda m: f"{_var_spoken.get(m.group(1), m.group(1))} al cuadrado", s)
    s = re.sub(r"\b([xyztuv])³", lambda m: f"{_var_spoken.get(m.group(1), m.group(1))} al cubo", s)
    s = re.sub(r"([A-Za-z)\]])²", r"\1 al cuadrado", s)
    s = re.sub(r"([A-Za-z)\]])³", r"\1 al cubo", s)

    # 4. Resta binaria explícita entre expresiones o números espaciados ("4.41 - 4", "f(x) - g(x)", "x - 2")
    #    Preserva intactos los guiones compuestos sin espacios ("espacio-tiempo", "ácido-base", "Euler-Lagrange")!
    s = re.sub(r"(?<=[0-9)\]])\s+[−-]\s+(?=[0-9A-Za-z(])", " menos ", s)
    s = re.sub(r"(?<=\b[xyztuvabcdfgh])\s+[−-]\s+(?=[0-9A-Za-z(])", " menos ", s)
    s = re.sub(r"\b(equis|cubo|cuadrado|cuarta|quinta|prima|segunda)\s+[−-]\s+(?=[0-9A-Za-z(])", r"\1 menos ", s)
    s = re.sub(r"(?<=[0-9])\s*−\s*(?=[0-9])", " menos ", s)

    # 5. Signo negativo unario delante de números o variables ("-5", "−20", "(-2)", "= -3.5", "x^-2")
    s = re.sub(r"\^\s*\{?\s*[−-]\s*(\d+)\s*\}?", lambda m: f" a la menos {_small_num.get(m.group(1), m.group(1))}", s)
    s = re.sub(r"(?:(?<=^)|(?<=[\s(,;:=]))[−-]\s*(\d+(?:[.,]\d+)?)", r"menos \1", s)

    # 5b. Signo "=" suelto en expresiones -> "igual a"
    s = re.sub(r"\s*=\s*", " igual a ", s)

    # 6. Subíndices simples en texto suelto (x_0 -> "x sub 0", v_0 -> "v sub 0") sin tocar snake_case de palabras
    s = re.sub(r"\b([A-Za-z])_(\d+)\b", r"\1 sub \2", s)

    # 7b. Frases de exponentes propensas a enredarse en Fish Audio ("x elevado a 3" -> "equis al cubo", "elevado a 4" -> "a la cuarta")
    s = re.sub(r"\belevado\s+a(?:\s+la)?\s+2\b", "al cuadrado", s, flags=re.I)
    s = re.sub(r"\belevado\s+a(?:\s+la)?\s+3\b", "al cubo", s, flags=re.I)
    s = re.sub(r"\belevado\s+a(?:\s+la)?\s+4\b", "a la cuarta", s, flags=re.I)
    s = re.sub(r"\belevado\s+a(?:\s+la)?\s+5\b", "a la quinta", s, flags=re.I)
    s = re.sub(r"\belevado\s+a(?:\s+la)?\s+([6-9]|10)\b", lambda m: f"a la {_small_num.get(m.group(1), m.group(1))}", s, flags=re.I)
    s = re.sub(r"\belevado\s+a(?:\s+la)?\s+menos\s+(\d)\b", lambda m: f"a la menos {_small_num.get(m.group(1), m.group(1))}", s, flags=re.I)
    s = re.sub(r"\belevado\s+a(?:\s+la)?\s+n\b", "a la ene", s, flags=re.I)
    # Variable "x" aislada en contexto matemático -> "equis" para pronunciación limpia en español
    s = re.sub(r"\bx\b(?=\s+(?:al\s+(?:cuadrado|cubo)|a\s+la|igual|tiende|menos|m[aá]s|sub|entre|por|vale|es)\b|\s*[,.;:?)]|$)", "equis", s)
    s = re.sub(r"\b(de|en|para|cuando|menos|m[aá]s|igual\s+a|entre|por|sobre|respecto\s+a|dos|tres|cuatro|cinco|seis|siete|ocho|nueve|uno|\d+)\s+x\b", r"\1 equis", s)
    s = re.sub(r"\bl[ií]mite\s+l[ií]mite\b", "límite", s, flags=re.I)
    s = re.sub(r"\bl[ií]mite\s+sobre\s+", "límite cuando ", s, flags=re.I)

    return s

_ASTRO_CATALOG_RE = re.compile(
    r"\b(NGC|IC|MESSIER|HIP|HD|HR|TYC|PSR|SGR|GW|GRB|ABELL|ARP|UGC|PGC|WISE|2MASS)\s*([0-9]+[A-Za-z]?)\b",
    re.I,
)
_MESSIER_SHORT_RE = re.compile(r"\bM\s*([1-9][0-9]{0,2})\b")

# Patrones de artefactos residuales (Filtro 6)
_RESIDUAL_ARTIFACT_PATTERNS: tuple[tuple[str, re.Pattern], ...] = (
    ("raw_latex_cmd", re.compile(r"\\(?:frac|sqrt|sum|int|iint|iiint|oint|partial|nabla|Box|left|right|begin|end|mathcal|mathrm|mathbf|mathbb|vec|hat|bar|tilde|dot|cdot|times|pm|leq|geq|neq|approx|equiv|infty|alpha|beta|gamma|delta|epsilon|theta|lambda|mu|nu|xi|pi|rho|sigma|tau|phi|varphi|psi|Psi|Phi|omega|Omega|Gamma|Delta|Lambda|Sigma|hbar|rangle|langle|ket|bra)\b")),
    ("raw_latex_delim", re.compile(r"\\\[|\\\]|\\\(|\\\)|\$\$")),
    ("raw_sub_sup_braces", re.compile(r"[_^]\{[^}]+\}")),
    ("tool_xml", re.compile(r"</?(?:tool_code|tool_output|function_call|function_response)\b", re.I)),
    ("internal_cue", re.compile(r"\[\[(?:PASO|STEP|EQ|CODE|LAB|HIGHLIGHT|EXPR):[^\]]*\]\]|<<<(?:VOZ|FIN_VOZ|PIZARRA|FIN_PIZARRA)>>>", re.I)),
    ("code_fence", re.compile(r"```")),
    ("json_leak", re.compile(r'\{\s*"[a-zA-Z0-9_]{2,}"\s*:')),
    ("traceback", re.compile(r"Traceback\s*\(most recent call last\)|HTTP\s+50\d|Internal Server Error", re.I)),
    ("snake_case_leak", re.compile(r"\b[a-z]{2,}_[a-z0-9_]{2,}\b")),
    ("html_tag_leak", re.compile(r"</?(?:div|span|script|style|table|tr|td|details|summary|math|mrow|mi|mo|mn|mfrac)\b", re.I)),
    ("sre_typography_leak", re.compile(r"\b(?:negrita\s+de\s+pizarra|empezar\s+fracci[oó]n|finalizar\s+fracci[oó]n|l[ií]nea\s+base|modificando\s+superior)\b", re.I)),
    ("spelled_word_leak", re.compile(r"(?:^|\s)(?:[A-Za-z]\s+){4,}[A-Za-z](?:\s|$)")),
    ("markdown_table_pipe", re.compile(r"\s\|\s")),
)

_SSML_TAG_RE = re.compile(r"</?(?:speak|phoneme|sub|break|prosody|say-as)\b", re.I)

# Delimitadores LaTeX para Filtro 2
_LATEX_BLOCK_RE = re.compile(r"\\\[([\s\S]*?)\\\]|\$\$([\s\S]*?)\$\$")
_LATEX_INLINE_RE = re.compile(r"\\\(([\s\S]*?)\\\)|(?<![\\$])\$(?![\s$])([^$\n]+?)(?<![\s\\])\$(?!\d)")


@dataclass
class USSEResult:
    """Salida estructurada y auditable del Universal Scientific Speech Engine."""

    speech_text: str  # Texto lingüístico limpio (sin SSML, apto para subtítulos y auditoría)
    provider_text: str  # Texto final adaptado exactamente para el proveedor TTS elegido
    provider: str
    lang: str
    mode: str
    is_ssml: bool = False
    passed: bool = True
    recovery_step: int = 0
    artifacts_detected: list[str] = field(default_factory=list)
    phonetic_changes: list[dict] = field(default_factory=list)
    math_formulas_processed: int = 0
    sre_used_count: int = 0
    latency_ms: float = 0.0
    stages: dict[str, str] = field(default_factory=dict)


# Ring buffer de auditoría A -> I para /api/speech/diagnostics
_SPEECH_TRACES: deque[dict[str, Any]] = deque(maxlen=120)


def record_speech_trace(trace: dict[str, Any]) -> None:
    _SPEECH_TRACES.append(trace)


def get_recent_speech_traces(limit: int = 25) -> list[dict[str, Any]]:
    items = list(_SPEECH_TRACES)
    return items[-max(1, min(limit, 120)):]


def _normalize_astronomy_identifiers(text: str) -> str:
    """Normaliza designaciones astronómicas (NGC 1027, M 16, Sgr A*) sin deformarlas."""
    s = re.sub(r"\bSgr\s*A\s*\*", "Sagitario A estrella", text)
    s = re.sub(r"\bM\s*16\b", "Messier dieciséis", s)
    s = re.sub(r"\bM\s*101\b", "Messier ciento uno", s)
    s = re.sub(r"\bM\s*31\b", "Messier treinta y uno", s)
    s = re.sub(r"\bM\s*42\b", "Messier cuarenta y dos", s)
    s = re.sub(r"\bM\s*87\b", "Messier ochenta y siete", s)

    def _cat_repl(m: re.Match) -> str:
        prefix = m.group(1).upper()
        num = m.group(2)
        spoken_num = int_to_spanish(int(num)) if num.isdigit() and int(num) < 100000 else num
        if prefix == "NGC":
            return f"N G C, {spoken_num}"
        if prefix == "IC":
            return f"I C, {spoken_num}"
        if prefix == "PSR":
            return f"púlsar {num}"
        if prefix == "HD":
            return f"H D, {spoken_num}"
        if prefix == "HIP":
            return f"Hipparcos {spoken_num}"
        return f"{prefix} {spoken_num}"

    s = _ASTRO_CATALOG_RE.sub(_cat_repl, s)
    s = _MESSIER_SHORT_RE.sub(lambda m: f"Messier {int_to_spanish(int(m.group(1)))}", s)
    return s


def _normalize_universal_spanish_linguistics(text: str, *, lang: str = "es") -> str:
    """Filtro 4: normalización determinística en español latinoamericano transversal a todas las ciencias."""
    s = unicodedata.normalize("NFC", text or "").strip()
    if not s:
        return ""
    # Eliminar invisibles, enlaces Markdown, URLs y marcas de formato (#, viñetas, barras de formato)
    s = s.replace("\u00ad", "").replace("\u200b", "").replace("\ufeff", "")
    s = re.sub(r"([A-Za-zÀ-ÖØ-öø-ÿ])-\s*[\r\n]+\s*([a-zà-öø-ÿ])", r"\1\2", s)
    s = re.sub(r"!?\[([^\]]+)\]\(([^)]+)\)", r"\1", s)
    s = re.sub(r"https?://\S+", "", s, flags=re.I)
    s = re.sub(r"(?m)^\s*#{1,6}\s+", "", s)
    s = re.sub(r"(?m)^\s*[-*•+]\s+", "", s)
    s = re.sub(r"#", " ", s)

    if lang != "es":
        return re.sub(r"\s{2,}", " ", s).strip()

    # 0. Temperaturas con signo («−5 °C» -> «menos cinco grados Celsius», «37.5 °F» -> «treinta y siete coma cinco grados Fahrenheit»)
    s = re.sub(
        r"(?:(?<=^)|(?<=[\s(,;:=]))([+−–-]?\s*\d+(?:[.,]\d+)?)\s*°\s*C\b",
        lambda m: f"{decimal_to_spanish(m.group(1).replace(' ', ''))} grados Celsius",
        s,
    )
    s = re.sub(
        r"(?:(?<=^)|(?<=[\s(,;:=]))([+−–-]?\s*\d+(?:[.,]\d+)?)\s*°\s*F\b",
        lambda m: f"{decimal_to_spanish(m.group(1).replace(' ', ''))} grados Fahrenheit",
        s,
    )
    # Porcentajes («95 %» / «95%» -> «95 por ciento»)
    s = re.sub(r"(?<=\d)\s*%", " por ciento", s)

    # 1. Fórmulas químicas frecuentes antes de tocar dígitos
    for pat, rep in _CHEMICAL_FORMULAS:
        s = pat.sub(rep, s)

    # 2. Unidades científicas con exponentes y razones
    for pat, rep in _UNITS_MAP:
        s = pat.sub(rep, s)

    # 3. Siglas científicas frecuentes
    for pat, rep in _ACRONYMS_ES:
        s = pat.sub(rep, s)

    # 4. Catálogos astronómicos (p. ej. IC 1805 -> «I C, mil ochocientos cinco»)
    s = _normalize_astronomy_identifiers(s)

    # 5. Desambiguación contextual de caracteres (guion vs negativo vs resta vs rango vs prima) + Unicode matemático
    s = disambiguate_ambiguous_characters(s, lang=lang)
    for sym, spoken in _UNICODE_MATH_EXTRA:
        if sym in s:
            s = s.replace(sym, spoken)

    # 6. Normalizador científico existente (coordenadas RA/Dec, decimales con coma, notación científica, negativos)
    s = normalize_scientific_spanish(s)

    # 7. Signo menos delante de números residuales y decimales con punto restantes
    s = re.sub(r"(?:(?<=^)|(?<=[\s(,;:=]))[−-]\s*(\d+(?:[.,]\d+)?)", r"menos \1", s)
    s = re.sub(r"(?<![.\d])(\d+)\.(\d+)(?![.\d])", r"\1 coma \2", s)

    # 8. Limpiar símbolos Unicode desconocidos no pronunciables (sin inventar pronunciaciones) y artefactos tipográficos
    s = re.sub(r"[\u2190-\u23ff\u25a0-\u27ef\u2900-\u2bff\U0001d400-\U0001d7ff]", " ", s)
    s = re.sub(r"\s*\|\s*", ". ", s)
    s = re.sub(r"\bnegrita\s+de\s+pizarra\b", "", s, flags=re.I)
    # Reagrupar SOLO deletreos reales (>= 5 letras) sin juntar conjunciones/variables matemáticas como "a n y x"
    def _safe_unspell(m: re.Match) -> str:
        toks = m.group(1).split()
        if len(toks) < 5 or any(t.lower() in {"y", "x"} for t in toks[:4]):
            return m.group(1)
        return "".join(toks)

    s = re.sub(
        r"(?:^|(?<=\s))([A-Za-z](?:\s+[a-z]){4,})(?=\s|[.,;:!?]|$)",
        _safe_unspell,
        s,
    )
    s = re.sub(r"(?<!\w)\*+|\*+(?!\w)", " ", s)
    # Barras de formato entre palabras ("texto/otra cosa" -> "texto o otra cosa") sin tocar unidades ya expandidas
    s = re.sub(r"(?<=[A-Za-zÀ-ÖØ-öø-ÿ])\s*/\s*(?=[A-Za-zÀ-ÖØ-öø-ÿ])", " o ", s)
    s = re.sub(r"\s+([,.;:!?])", r"\1", s)
    s = re.sub(r"\.{2,}", ".", s)
    s = re.sub(r"\s{2,}", " ", s).strip()
    return s


def _detect_residual_artifacts(text: str, *, allow_ssml: bool = False) -> list[str]:
    """Filtro 6: detecta cualquier residuo técnico que jamás debe enviarse al sintetizador."""
    hits: list[str] = []
    if not text:
        return hits
    for name, rx in _RESIDUAL_ARTIFACT_PATTERNS:
        m = rx.search(text)
        if m:
            hits.append(f"{name}:{m.group(0)[:32]}")
    if not allow_ssml and _SSML_TAG_RE.search(text):
        hits.append("ssml_tag_in_plain_provider")
    for extra in has_forbidden_speech_artifacts(text):
        hits.append(f"forbidden:{extra[:24]}")
    return hits


def _strip_residual_artifacts_emergency(text: str) -> str:
    """Paso de reconstrucción segura (Filtro 7) cuando un artefacto sobrevive a los filtros 2–5."""
    s, _ = strip_tool_and_raw_artifacts(text, preserve_user_code=False)
    s = re.sub(r"</?(?:speak|phoneme|sub|break|prosody|say-as|div|span|details|summary|math|mrow|mi|mo|mn|mfrac)[^>]*>", " ", s, flags=re.I)
    s = re.sub(r"```[\s\S]*?```", " ", s)
    s = re.sub(r"\\[A-Za-z]+", " ", s)
    s = re.sub(r"\\[\[\]()]", " ", s)
    s = re.sub(r"\$\$?", " ", s)
    s = re.sub(r"[{}<>`*_#\\|~^]", " ", s)
    # Limpiar claves snake_case residuales (distance_arcsec -> distance arcsec)
    s = re.sub(r"\b([a-z]{2,})_([a-z0-9_]{2,})\b", lambda m: m.group(0).replace("_", " "), s)
    s = re.sub(r"\s+([,.;:!?])", r"\1", s)
    s = re.sub(r"\s{2,}", " ", s).strip()
    return s


class SymbolContextRegistry:
    r"""Registro contextual de significados físicos y matemáticos de símbolos para verbalización fiel (Sección 15).

    Permite pronunciar un mismo símbolo según el modelo activo:
    - En Relatividad General: `R` -> «el escalar de Ricci», `R_{\mu\nu}` -> «el tensor de Ricci».
    - En Geometría 3D: `R` -> «el radio erre».
    - En Mecánica / Rotaciones: `R` -> «la matriz de rotación».
    """

    DOMAIN_TABLES: dict[str, dict[str, str]] = {
        "general_relativity": {
            r"R_{\mu\nu}": "el tensor de Ricci",
            r"R^{\mu\nu}": "el tensor de Ricci contravariante",
            r"g_{\mu\nu}": "el tensor métrico",
            r"g^{\mu\nu}": "la métrica inversa",
            r"T_{\mu\nu}": "el tensor de energía-momento",
            r"T^{\mu\nu}": "el tensor de energía-momento",
            r"G_{\mu\nu}": "el tensor de Einstein",
            r"\Lambda": "la constante cosmológica",
            r"R": "el escalar de Ricci",
        },
        "geometry_3d": {
            r"R": "el radio erre",
            r"r": "el radio menor",
            r"\nabla f": "el gradiente de efe",
            r"\nabla z": "el gradiente de zeta",
        },
        "mechanics_rotation": {
            r"R": "la matriz de rotación",
            r"\omega": "la velocidad angular omega",
            r"\tau": "el torque tau",
        },
        "field_theory": {
            r"\mathcal{L}": "la densidad lagrangiana",
            r"\phi": "el campo escalar fi",
            r"\varphi": "el campo escalar fi",
            r"H": "el hamiltoniano",
            r"S": "la acción",
        },
    }

    @classmethod
    def infer_domain(cls, text: str, context_hint: str = "") -> str:
        blob = f"{context_hint} {text}".lower()
        if re.search(r"\b(ricci|einstein|relatividad\s+general|curvatura\s+escalar|tensor\s+m[eé]trico|schwarzschild|g_\{?\\?mu|r_\{?\\?mu)\b", blob):
            return "general_relativity"
        if re.search(r"\b(matriz\s+de\s+rotaci[oó]n|rotaci[oó]n\s+ortogonal|so\(3\)|cuaterni[oó]n|cuerpo\s+r[ií]gido|torque)\b", blob):
            return "mechanics_rotation"
        if re.search(r"\b(esfera|elipsoide|toro|toroide|cilindro|cono|radio\s+mayor|radio\s+menor|circunferencia|m[oö]bius)\b", blob):
            return "geometry_3d"
        if re.search(r"\b(lagrangian\w*|hamiltonian\w*|densidad\s+lagrangiana|acci[oó]n|campo\s+escalar)\b", blob):
            return "field_theory"
        return ""

    @classmethod
    def resolve_table(
        cls,
        *,
        text: str = "",
        symbol_context: dict[str, str] | None = None,
        context_hint: str = "",
    ) -> dict[str, str]:
        table: dict[str, str] = {}
        dom = cls.infer_domain(text, context_hint=context_hint)
        if dom and dom in cls.DOMAIN_TABLES:
            table.update(cls.DOMAIN_TABLES[dom])
        if isinstance(symbol_context, dict):
            for k, v in symbol_context.items():
                if str(k).strip() and str(v).strip():
                    table[str(k).strip()] = str(v).strip()
        return table

    @classmethod
    def apply_to_speech(
        cls,
        text: str,
        *,
        symbol_context: dict[str, str] | None = None,
        context_hint: str = "",
        exact_math: bool = False,
    ) -> str:
        """Sustituye símbolos científicos aislados por su significado físico contextual (sin alterar texto común)."""
        if exact_math or not text:
            return text
        table = cls.resolve_table(text=text, symbol_context=symbol_context, context_hint=context_hint)
        if not table:
            return text
        out = text
        # 1. Reemplazar expresiones LaTeX completas entre delimitadores inline ($R$, \(R_{\mu\nu}\), $\mathcal{L}$)
        for sym, spoken in sorted(table.items(), key=lambda kv: -len(kv[0])):
            esc = re.escape(sym)
            # Evitar duplicar si la descripción contextual ya aparece justo antes (ej. "la matriz de rotación $R$")
            sp_core = re.sub(r"^(?:el|la|los|las)\s+", "", spoken, flags=re.I).strip()
            def _sub_delim(m: re.Match, _sp: str = spoken, _core: str = sp_core, _sym: str = sym) -> str:
                prefix = out[max(0, m.start() - len(_core) - 18):m.start()].lower()
                if _core and _core.lower() in prefix:
                    return f" {_sym} " if len(_sym) == 1 else " "
                return f" {_sp} "
            out = re.sub(rf"(?<!\\)\$\s*{esc}\s*\$", _sub_delim, out)
            out = re.sub(rf"\\\(\s*{esc}\s*\\\)", _sub_delim, out)
        # 2. Reemplazar símbolos simples aislados (como "donde R mide...") sin lookbehind variable
        for sym, spoken in sorted(table.items(), key=lambda kv: -len(kv[0])):
            if re.fullmatch(r"[A-Za-z]", sym):
                out = re.sub(
                    rf"\b(donde|con|valor\s+de|par[aá]metro)\s+{re.escape(sym)}\b",
                    lambda m, _sp=spoken: f"{m.group(1)} {_sp}",
                    out,
                )
        return out


symbol_context_registry = SymbolContextRegistry()


class UniversalScientificSpeechEngine:
    """Motor Universal de Habla Científica (USSE) — compuerta única antes de cualquier TTS."""

    def process(
        self,
        raw_text: str,
        *,
        channel: MessageChannel | str = MessageChannel.SPEECH_CONTENT,
        provider: str = "fish",
        lang: str = "es",
        context_mode: str = "general",
        mode: NarrationMode | str = NarrationMode.NATURAL,
        detailed: bool = False,
        symbol_context: dict[str, str] | None = None,
        context_hint: str = "",
        turn_id: str = "",
        segment_id: str = "",
        record_trace: bool = True,
    ) -> USSEResult:
        t0 = time.perf_counter()
        eff_lang = (lang or "es").lower()[:2]
        eff_prov = (provider or "fish").strip().lower()
        eff_mode = (
            NarrationMode.EXACT_MATH
            if (detailed or mode == NarrationMode.EXACT_MATH or str(mode) == "exact_math")
            else NarrationMode.NATURAL
        )
        exact_math = eff_mode == NarrationMode.EXACT_MATH

        # ---------- FILTRO 1: Clasificación de contenido y autorización de canal ----------
        if isinstance(channel, str):
            try:
                chan_enum = MessageChannel(channel)
            except ValueError:
                chan_enum = MessageChannel.INTERNAL_LOG
        else:
            chan_enum = channel

        env = ChannelEnvelope(
            channel=chan_enum,
            payload=raw_text or "",
            turn_id=turn_id,
            execution_id=segment_id,
        )
        authorized = authorize_for_tts(env, full_precision=False)
        if not authorized:
            ms = round((time.perf_counter() - t0) * 1000, 2)
            res = USSEResult(
                speech_text="",
                provider_text="",
                provider=eff_prov,
                lang=eff_lang,
                mode=eff_mode.value,
                passed=False,
                artifacts_detected=[f"blocked_channel:{chan_enum.value}"],
                latency_ms=ms,
                stages={"raw": (raw_text or "")[:300]},
            )
            if record_trace:
                record_speech_trace({
                    "ts": time.time(),
                    "turn_id": turn_id,
                    "segment_id": segment_id,
                    "provider": eff_prov,
                    "mode": eff_mode.value,
                    "passed": False,
                    "artifacts": res.artifacts_detected,
                    "latency_ms": ms,
                })
            return res

        if eff_lang == "es":
            authorized = re.sub(r"(?<=\d)(?=m\s*/\s*s(?:²|\^|2))", " ", authorized)
            # Interpretar las unidades antes de que SRE convierta la barra en una palabra.
            authorized = re.sub(
                r"(?<![A-Za-z])(?:\\(?:text|mathrm)\s*\{\s*)?m\s*/\s*s(?:\s*\})?\s*(?:²|\^\s*\{?2\}?|2)(?!\w)",
                "metros por segundo al cuadrado", authorized,
            )
            authorized = re.sub(r"\bm\s+barra(?:\s+oblicua)?\s+s\s+al\s+cuadrado\b",
                                "metros por segundo al cuadrado", authorized, flags=re.I)
        stage_raw = symbol_context_registry.apply_to_speech(
            authorized,
            symbol_context=symbol_context,
            context_hint=context_hint or context_mode,
            exact_math=exact_math,
        )
        formulas_processed = 0
        sre_used = 0

        # ---------- FILTROS 2 y 3: Análisis matemático real (KaTeX + SRE) e interpretación semántica ----------
        def _replace_math(match: re.Match, *, is_block: bool) -> str:
            nonlocal formulas_processed, sre_used
            latex_body = next((g for g in match.groups() if g is not None), "").strip()
            if not latex_body:
                return " "
            formulas_processed += 1
            if eff_lang == "es" and latex_body.endswith("metros por segundo al cuadrado"):
                unit = "metros por segundo al cuadrado"
                value = latex_body.removesuffix(unit).rstrip(" ,\\;~")
                # No enviar las palabras de la unidad al lector de símbolos matemáticos.
                if not value:
                    return f" {unit} "
                value = re.sub(r"(?<=\d)\s*\\times\s*(?=10\s*\^)", r"\\cdot ", value)
                latex_body = value
                suffix = " " + unit
            else:
                suffix = ""
            try:
                spoken_math, meta = latex_to_speech_via_sre(
                    latex_body,
                    block=is_block,
                    locale=eff_lang,
                    exact_mode=exact_math,
                )
                if meta.get("sre_ok"):
                    sre_used += 1
                if spoken_math:
                    if suffix:
                        spoken_math = re.sub(r"(?<=\d) (?:punto|cruz) (?=10\b)", " por ", spoken_math)
                    return f" {spoken_math}{suffix} "
            except Exception:
                pass
            return " " + summarize_complex_equation_natural(latex_body, None, lang=eff_lang) + suffix + " "

        stage_math = _LATEX_BLOCK_RE.sub(lambda m: _replace_math(m, is_block=True), stage_raw)
        stage_math = _LATEX_INLINE_RE.sub(lambda m: _replace_math(m, is_block=False), stage_math)

        # Preservar potencias Python/SymPy (x**3 -> x^3) antes de que el filtro Markdown elimine ** de negritas
        stage_math = re.sub(r"\b([A-Za-z0-9)])\*\*(\(?\s*[+-]?\s*[A-Za-z0-9]+\s*\)?)", r"\1^\2", stage_math)

        # Limpieza estructural del canal verbal (markdown, backticks, monedas, etc.)
        stage_validated, _ = validate_speech_text(
            stage_math,
            context_mode=context_mode,
            lang=eff_lang,
            detailed=exact_math,
        )

        # ---------- FILTRO 4: Normalización lingüística universal (español latinoamericano) ----------
        stage_ling = _normalize_universal_spanish_linguistics(stage_validated, lang=eff_lang)

        # ---------- FILTRO 5: Adaptación fonética controlada por proveedor ----------
        provider_for_phon = "google_ssml" if eff_prov == "google_ssml" else eff_prov
        stage_phon, phon_changes = apply_phonetic_adaptation(
            stage_ling,
            provider=provider_for_phon,
            lang=eff_lang,
        )
        is_ssml = provider_for_phon == "google_ssml" and stage_phon.startswith("<speak>")

        # ---------- FILTRO 6 y 7: Detección de artefactos residuales + recuperación segura en 4 pasos ----------
        artifacts = _detect_residual_artifacts(stage_phon, allow_ssml=is_ssml)
        recovery_step = 0
        final_provider_text = stage_phon
        final_speech_text = stage_ling

        if artifacts:
            # Paso 1: Reconstrucción eliminando artefactos residuales
            recovery_step = 1
            reconstructed = _strip_residual_artifacts_emergency(stage_ling)
            reconstructed = _normalize_universal_spanish_linguistics(reconstructed, lang=eff_lang)
            reconstructed_phon, phon_changes = apply_phonetic_adaptation(
                reconstructed, provider=provider_for_phon, lang=eff_lang
            )
            # Paso 2: Re-validar
            rem_artifacts = _detect_residual_artifacts(reconstructed_phon, allow_ssml=is_ssml)
            if not rem_artifacts and reconstructed_phon:
                final_speech_text = reconstructed
                final_provider_text = reconstructed_phon
            else:
                # Paso 3: Versión semántica más simple (solo cláusulas limpias alfanuméricas)
                recovery_step = 3
                clean_clauses = [
                    c.strip()
                    for c in re.split(r"(?<=[.!?;])\s+", reconstructed)
                    if c.strip() and not _detect_residual_artifacts(c, allow_ssml=False)
                ]
                if clean_clauses:
                    final_speech_text = " ".join(clean_clauses)
                    final_provider_text, phon_changes = apply_phonetic_adaptation(
                        final_speech_text, provider=provider_for_phon, lang=eff_lang
                    )
                else:
                    # Paso 4: Mantener en pantalla y explicar limitación sin enviar jamás texto corrupto
                    recovery_step = 4
                    final_speech_text = (
                        "La expresión técnica completa está visible en pantalla; te explico su sentido principal."
                        if eff_lang == "es"
                        else "The complete technical expression is displayed on screen."
                    )
                    final_provider_text = (
                        f"<speak>{final_speech_text}</speak>" if is_ssml else final_speech_text
                    )

        # Verificación final de integridad semántica (jamás texto vacío si había contenido útil)
        passed = bool(final_provider_text.strip()) and not _detect_residual_artifacts(
            final_provider_text, allow_ssml=is_ssml
        )
        ms = round((time.perf_counter() - t0) * 1000, 2)

        result = USSEResult(
            speech_text=final_speech_text,
            provider_text=final_provider_text,
            provider=eff_prov,
            lang=eff_lang,
            mode=eff_mode.value,
            is_ssml=is_ssml,
            passed=passed,
            recovery_step=recovery_step,
            artifacts_detected=artifacts,
            phonetic_changes=phon_changes,
            math_formulas_processed=formulas_processed,
            sre_used_count=sre_used,
            latency_ms=ms,
            stages={
                "stage_raw": stage_raw[:400],
                "stage_math": stage_math[:400],
                "stage_linguistic": stage_ling[:400],
                "stage_phonetic": final_provider_text[:400],
            },
        )
        if record_trace:
            record_speech_trace({
                "ts": time.time(),
                "turn_id": turn_id,
                "segment_id": segment_id,
                "provider": eff_prov,
                "mode": eff_mode.value,
                "passed": passed,
                "recovery_step": recovery_step,
                "math_formulas": formulas_processed,
                "sre_used": sre_used,
                "phonetic_count": len(phon_changes),
                "artifacts": artifacts,
                "latency_ms": ms,
                "speech_preview": final_speech_text[:200],
                "provider_preview": final_provider_text[:200],
            })
        return result


# ---------- Guardia de Integridad Científica (Sección 16) ----------

_FAKE_SIMULATION_CLAIMS = re.compile(
    r"(?:"
    r"los\s+resultados\s+de\s+la\s+simulaci[oó]n\s+que\s+acabo\s+de\s+ejecutar|"
    r"he\s+(?:procesado|simulado|corrido|ejecutado)\s+(?:esta\s+visi[oó]n|este\s+modelo|esta\s+hip[oó]tesis|la\s+simulaci[oó]n)\s+(?:a\s+trav[eé]s\s+del\s+laboratorio|en\s+el\s+laboratorio|num[eé]ricamente)?|"
    r"la\s+simulaci[oó]n\s+(?:muestra|confirma|demuestra|revela)\s+que|"
    r"mis\s+simulaciones\s+(?:muestran|confirman|demuestran)|"
    r"al\s+ejecutar\s+la\s+simulaci[oó]n\s+obtuve|"
    r"he\s+verificado\s+computacionalmente"
    r")",
    re.I,
)

_UNVERIFIED_BREAKTHROUGH_CLAIMS = re.compile(
    r"(?:"
    r"(?:he\s+demostrado|demostramos|queda\s+demostrado|se\s+demuestra\s+definitivamente)\s+que\s+(?:la\s+gravedad\s+es\s+renormalizable|las\s+singularidades\s+desaparecen|se\s+elimina(?:n)?\s+las?\s+singularidad)|"
    r"(?:evita|elimina)\s+(?:por\s+completo\s+)?las\s+singularidades\s+de\s+la\s+relatividad\s+general|"
    r"confirma\s+que\s+(?:la\s+gravedad\s+es\s+renormalizable|explica\s+la\s+debilidad\s+de\s+la\s+gravedad|es\s+compatible\s+con\s+(?:la\s+)?materia\s+oscura\s+fr[ií]a)|"
    r"prueba\s+(?:definitivamente\s+)?la\s+cuantizaci[oó]n\s+de\s+la\s+gravedad"
    r")",
    re.I,
)


def audit_scientific_integrity(
    text: str,
    *,
    executed_tools: list[str] | None = None,
    has_real_simulation: bool = False,
) -> tuple[str, list[str]]:
    """Sección 16 — Guardia de Integridad Científica.

    Impide que SERAPH afirme haber ejecutado simulaciones, probado la renormalización de la
    gravedad, eliminado singularidades o validado compatibilidad con materia oscura sin haber
    ejecutado realmente una herramienta de cálculo/simulación verificable.
    """
    src = (text or "").strip()
    if not src:
        return src, []
    tools = list(executed_tools or [])
    ran_real_sim = has_real_simulation or any(
        t.startswith(("simulation.", "fluid.", "math.", "cas.")) for t in tools
    )
    violations: list[str] = []
    out = src

    if not ran_real_sim and _FAKE_SIMULATION_CLAIMS.search(out):
        violations.append("unexecuted_simulation_claim")
        out = _FAKE_SIMULATION_CLAIMS.sub(
            "en este planteamiento teórico preliminar (sin simulación numérica ejecutada aún)",
            out,
        )

    if not ran_real_sim and _UNVERIFIED_BREAKTHROUGH_CLAIMS.search(out):
        violations.append("unverified_breakthrough_claim")

    if violations:
        epistemic_note = (
            "\n\n*(Nota de rigor científico: en este turno no se ejecutó ninguna simulación numérica "
            "ni demostración formal de renormalización, eliminación de singularidades o compatibilidad "
            "con materia oscura. Lo expuesto corresponde a una formulación exploratoria de tu hipótesis "
            "teórica y debe distinguirse de resultados establecidos o calculados.)*"
        )
        if "Nota de rigor científico" not in out:
            out = out + epistemic_note
    return out, violations


usse = UniversalScientificSpeechEngine()
