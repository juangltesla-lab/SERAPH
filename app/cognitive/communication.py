"""SERAPH V4 — Universal Communication Engine (Secciones 7, 8 y 9).

Separa estructuralmente cualquier contenido en categorías tipadas:
  - PROSE, MATH, TABLE, CODE, DATA, METADATA, TOOL_RESULT, UNKNOWN

Garantiza dos contratos fundamentales:
1. Contrato de Doble Representación Semántica (`DualTurnResponse` / `TurnSection`):
   el contenido visual (`display`) y la narración oral (`narration`) comparten hechos,
   signos, valores y conclusiones, pero la voz NUNCA se construye recitando ciegamente
   un documento visual de LaTeX, tablas Markdown o código.
2. Red de seguridad universal (`extract_natural_narration_from_visual`):
   si un modelo (por ejemplo local o ante una orden como «solo matemáticas») omite el canal
   `<<<VOZ>>>`, este motor extrae ÚNICAMENTE la prosa explicativa coherente y los títulos
   conceptuales de las secciones — jamás envía una sopa de operadores o índices LaTeX al TTS.
"""
from __future__ import annotations

import re
from dataclasses import asdict, dataclass, field
from enum import Enum
from typing import Any


class ContentCategory(str, Enum):
    PROSE = "prose"
    MATH = "math"
    TABLE = "table"
    CODE = "code"
    DATA = "data"
    METADATA = "metadata"
    TOOL_RESULT = "tool_result"
    UNKNOWN = "unknown"


@dataclass
class VisualReference:
    kind: str  # "step" | "equation" | "plot" | "variable" | "code" | "lab"
    target_id: str
    label: str = ""


@dataclass
class TurnSection:
    section_id: str
    title: str
    display: dict[str, Any] = field(default_factory=dict)
    narration: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class DualTurnResponse:
    turn_id: str
    language: str = "es-CO"
    interaction_mode: str = "conversacional"
    sections: list[TurnSection] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "turn_id": self.turn_id,
            "language": self.language,
            "interaction_mode": self.interaction_mode,
            "sections": [s.to_dict() for s in self.sections],
        }


_DISPLAY_MATH_RE = re.compile(r"\\\[[\s\S]*?\\\]|\$\$[\s\S]*?\$\$")
_INLINE_MATH_RE = re.compile(r"\\\(([\s\S]*?)\\\)|(?<![\\$])\$(?![\s$])([^$\n]+?)(?<![\s\\])\$(?!\d)")
_FENCED_CODE_RE = re.compile(r"```[\s\S]*?```")
_TABLE_LINE_RE = re.compile(r"^\s*\|.*\|\s*$")
_TABLE_SEP_RE = re.compile(r"^\s*\|[\s:\-|]+\|\s*$")
_HEADING_RE = re.compile(r"^\s*#{1,6}\s+(.+?)\s*$")
_JSON_LIKE_RE = re.compile(r'^\s*[\{\[][\s\S]*"[A-Za-z0-9_]+"[\s\S]*[\}\]]\s*$')
_TOOL_XML_RE = re.compile(r"</?(?:tool_code|tool_output|function_call|function_response)\b", re.I)

# Símbolos simples seguros para verbalizar en línea dentro de prosa natural
_SAFE_INLINE_SYMBOLS: dict[str, str] = {
    r"\phi": "fi",
    r"\varphi": "fi",
    r"\Phi": "fi mayúscula",
    r"\psi": "psí",
    r"\Psi": "psí mayúscula",
    r"\alpha": "alfa",
    r"\beta": "beta",
    r"\gamma": "gamma",
    r"\delta": "delta",
    r"\Delta": "delta mayúscula",
    r"\epsilon": "épsilon",
    r"\varepsilon": "épsilon",
    r"\theta": "teta",
    r"\lambda": "lamda",
    r"\Lambda": "lamda mayúscula",
    r"\mu": "mu",
    r"\nu": "nu",
    r"\xi": "ksi",
    r"\pi": "pi",
    r"\rho": "ro",
    r"\sigma": "sigma",
    r"\tau": "tau",
    r"\omega": "omega",
    r"\Omega": "omega mayúscula",
    r"\hbar": "hache barra",
    r"\Box": "operador de Alembert",
    r"\nabla": "nabla",
    r"\mathcal{L}": "la densidad lagrangiana",
    r"\mathcal{H}": "la densidad hamiltoniana",
    r"\mathbb{R}": "los números reales",
    r"\mathbb{C}": "los números complejos",
    r"\mathbb{Z}": "los números enteros",
    r"\mathbb{N}": "los números naturales",
    r"\mathbb{Q}": "los números racionales",
    r"\mathbb{M}^4": "el espacio-tiempo de Minkowski",
    r"\infty": "infinito",
}


def classify_content_block(block: str) -> ContentCategory:
    """Clasifica estructuralmente un bloque arbitrario en una de las categorías universales."""
    s = (block or "").strip()
    if not s:
        return ContentCategory.METADATA
    if _TOOL_XML_RE.search(s):
        return ContentCategory.TOOL_RESULT
    if s.startswith("```") and s.endswith("```"):
        return ContentCategory.CODE
    if _JSON_LIKE_RE.match(s):
        return ContentCategory.DATA
    lines = [ln for ln in s.splitlines() if ln.strip()]
    if lines and all(_TABLE_LINE_RE.match(ln) for ln in lines):
        return ContentCategory.TABLE
    stripped_math = _DISPLAY_MATH_RE.sub("", s).strip()
    if not stripped_math and _DISPLAY_MATH_RE.search(s):
        return ContentCategory.MATH
    # Detectar densidad extrema de comandos LaTeX (>40% del bloque)
    tex_cmds = re.findall(r"\\[A-Za-z]+|[_^]\{[^}]+\}", s)
    if len(tex_cmds) >= 5 and len(" ".join(tex_cmds)) > len(s) * 0.35:
        return ContentCategory.MATH
    if re.search(r"[A-Za-zÁÉÍÓÚáéíóúÑñ]{3,}", s):
        return ContentCategory.PROSE
    return ContentCategory.UNKNOWN


def _clean_inline_math_for_natural_prose(latex_body: str) -> str:
    """En prosa natural, verbaliza solo símbolos o expresiones breves sin inyectar sopa tensorial ni muletillas."""
    body = (latex_body or "").strip()
    if not body:
        return ""
    if body in _SAFE_INLINE_SYMBOLS:
        return _SAFE_INLINE_SYMBOLS[body]
    # Variables simples con argumentos cortos: \phi(x), f(x), f'(x), V(\phi), m^2, x^2
    if re.fullmatch(r"\\?(?:phi|varphi|psi|Psi|Phi)\s*\([^)]{1,14}\)", body):
        sym = "psí" if "psi" in body.lower() else "fi"
        return f"el campo {sym}"
    if re.fullmatch(r"[A-Za-z]'?\([xyzt]\)", body):
        if "'" in body:
            return f"la derivada de {body[0]}"
        return f"{body[0]} de {body[-2]}"
    if re.fullmatch(r"[A-Za-z]", body):
        return body
    if re.fullmatch(r"[A-Za-z]\^\{?2\}?", body):
        return f"{body[0]} al cuadrado"
    if re.fullmatch(r"[A-Za-z]\^\{?3\}?", body):
        return f"{body[0]} al cubo"
    if re.fullmatch(r"\\hbar\s*=\s*c\s*=\s*1", body):
        return "hache barra igual a ce igual a uno"
    # Si contiene símbolos complejos, tensores, derivadas parciales largas o texto en modo matemático: omitir de la lectura inline
    # para que la prosa alrededor fluya de forma natural sin leer tipografía ni índices crudos.
    if len(body) > 18 or re.search(r"\\(?:frac|partial|nabla|int|sum|prod|begin|mathbb|mathcal|text|left|right|Gamma|Lambda)|_\{[^}]{2,}\}", body):
        return ""
    # Expresión breve simple (ej. a + b = 0, x > 0)
    simple = body
    for k, v in _SAFE_INLINE_SYMBOLS.items():
        simple = simple.replace(k, f" {v} ")
    simple = simple.replace("=", " igual a ").replace("+", " más ").replace("-", " menos ").replace("^2", " al cuadrado")
    simple = re.sub(r"[\\{}^_]", " ", simple)
    return re.sub(r"\s{2,}", " ", simple).strip()


_MD_LINK_RE = re.compile(r"!?\[([^\]]+)\]\(([^)]+)\)")
_BARE_URL_RE = re.compile(r"https?://\S+", re.I)
_BULLET_CONTINUATION_RE = re.compile(
    r"^(?:tambi[eé]n|se\s+conoce|es\s+|son\s+|est[aá]n?\s+|tiene[n]?\s+|fue\s+|posee[n]?|"
    r"contiene[n]?|mide[n]?|presenta[n]?|alcanza[n]?|forma[n]?|corresponde[n]?|se\s+encuentra|"
    r"se\s+ubica|se\s+caracteriza|pertenece|incluye|permite|sirve|act[uú]a|muestra)\b",
    re.I,
)
_FEM_NOUN_PREFIX_RE = re.compile(
    r"^(?:nebulosa|galaxia|estrella|derivada|ecuaci[oó]n|f[oó]rmula|constante|temperatura|"
    r"c[aá]mara|funci[oó]n|integral|curva|regla|ley|teor[ií]a|onda|energ[ií]a|velocidad|aceleraci[oó]n|fuerza|masa)\b",
    re.I,
)
_MASC_NOUN_PREFIX_RE = re.compile(
    r"^(?:p[uú]lsar|l[ií]mite|planeta|agujero|c[uú]mulo|telescopio|motor|campo|vector|teorema|espectro|sistema|observatorio|sat[eé]lite)\b",
    re.I,
)


def _strip_markdown_links_and_urls(text: str) -> str:
    s = _MD_LINK_RE.sub(lambda m: m.group(1).strip(), text or "")
    s = _BARE_URL_RE.sub("", s)
    return s


def _naturalize_heading_subject(heading: str, *, lang: str = "es") -> str:
    h = heading.strip(" .:-")
    if not h or lang != "es":
        return h
    low = h.lower()
    if re.match(r"^(?:el|la|los|las|un|una)\s+", low):
        return h
    if _FEM_NOUN_PREFIX_RE.match(h):
        return "La " + h[0].lower() + h[1:]
    if _MASC_NOUN_PREFIX_RE.match(h):
        return "El " + h[0].lower() + h[1:]
    return h


def extract_natural_narration_from_visual(markdown_text: str, *, lang: str = "es") -> str:
    """Extrae una narración oral natural, breve y conversacional a partir de contenido visual Markdown/LaTeX
    cuando el modelo no produjo un bloque `<<<VOZ>>>` explícito.

    Garantías:
    - En pantalla se conservan encabezados, listas, enlaces y LaTeX; en audio NUNCA se pronuncian
      marcas de formato (`##`, `-`, `*`, `/`, URLs), tablas ni bloques de código.
    - Integra encabezados con su primer elemento de lista cuando forman una frase continua
      (p. ej. `## Nebulosa del Corazón` + `- También se conoce como IC 1805`
      -> `La nebulosa del Corazón también se conoce como IC 1805.`).
    """
    src = (markdown_text or "").strip()
    if not src:
        return ""

    # 1. Extraer títulos reales de las secciones para orientación visual coherente
    headings: list[str] = []
    for ln in src.splitlines():
        mh = _HEADING_RE.match(ln)
        if mh:
            h_clean = _strip_markdown_links_and_urls(mh.group(1))
            h_clean = _INLINE_MATH_RE.sub(lambda m: _clean_inline_math_for_natural_prose(m.group(1) or m.group(2) or ""), h_clean)
            h_clean = re.sub(r"[*_`#]", "", h_clean)
            h_clean = re.sub(r"^\d+\.\s*", "", h_clean).strip(" .:-")
            if h_clean and len(h_clean) <= 85:
                headings.append(h_clean)

    # 2. Eliminar bloques que jamás deben leerse en voz alta automáticamente: código, display math, detalles auxiliares, tablas
    work = _FENCED_CODE_RE.sub("\n", src)
    work = re.sub(r"<details>[\s\S]*?</details>", "\n", work, flags=re.I)
    work = _DISPLAY_MATH_RE.sub("\n", work)

    prose_lines: list[str] = []
    pending_heading: str | None = None
    for raw_ln in work.splitlines():
        ln = raw_ln.strip()
        if not ln:
            continue
        if _TABLE_LINE_RE.match(ln) or _TABLE_SEP_RE.match(ln):
            pending_heading = None
            continue
        if re.fullmatch(r"[-_*]{3,}", ln):
            pending_heading = None
            continue
        mh = _HEADING_RE.match(ln)
        if mh:
            h_clean = _strip_markdown_links_and_urls(mh.group(1))
            h_clean = _INLINE_MATH_RE.sub(lambda m: _clean_inline_math_for_natural_prose(m.group(1) or m.group(2) or ""), h_clean)
            h_clean = re.sub(r"[*_`#]", "", h_clean)
            h_clean = re.sub(r"^\d+\.\s*", "", h_clean).strip(" .:-")
            pending_heading = h_clean if (h_clean and len(h_clean) <= 85) else None
            continue

        is_bullet = bool(re.match(r"^(?:[-*•+]|\d+[.)])\s+", ln))
        # Limpiar enlaces Markdown y URLs antes de cualquier análisis
        ln = _strip_markdown_links_and_urls(ln)
        # Limpiar matemáticas inline sin inyectar sopa simbólica
        ln = _INLINE_MATH_RE.sub(
            lambda m: " " + _clean_inline_math_for_natural_prose(m.group(1) or m.group(2) or "") + " ",
            ln,
        )
        # Limpiar formato Markdown y paréntesis vacíos dejados al omitir ecuaciones largas
        ln = re.sub(r"^(?:[-*•+]|\d+[.)])\s+", "", ln)
        ln = re.sub(r"\*\*([^*]+)\*\*", r"\1", ln)
        ln = re.sub(r"(?<!\w)\*([^*\n]+)\*(?!\w)", r"\1", ln)
        ln = re.sub(r"`([^`]+)`", r"\1", ln)
        ln = re.sub(r"#+", " ", ln)
        ln = re.sub(r"\(\s*[,;:]*\s*\)", "", ln)
        ln = re.sub(r"\[\s*[,;:]*\s*\]", "", ln)
        ln = re.sub(r"\s+([,.;:])", r"\1", ln)
        ln = re.sub(r"\s{2,}", " ", ln).strip()

        # Descartar líneas residuales que quedaron como etiquetas vacías ("Ecuación de movimiento:" o "Donde:")
        if not ln or ln.endswith(":"):
            continue
        if len(ln) < 10 and not is_bullet:
            continue
        if classify_content_block(ln) != ContentCategory.PROSE:
            continue

        # Integrar encabezado con el primer punto de lista si forman una oración natural
        if pending_heading:
            subj = _naturalize_heading_subject(pending_heading, lang=lang)
            if is_bullet and _BULLET_CONTINUATION_RE.match(ln):
                ln = f"{subj} {ln[0].lower()}{ln[1:]}"
            pending_heading = None

        if ln and ln[-1] not in ".!?":
            ln += "."
        prose_lines.append(ln)

    # 3. Seleccionar hasta 4 oraciones/párrafos explicativos limpios para una narración ágil (sin monólogos eternos)
    if prose_lines:
        combined = " ".join(prose_lines)
        sentences = [s.strip() for s in re.split(r"(?<=[.!?])\s+", combined) if len(s.strip()) >= 8]
        # Evitar que una respuesta visual de 5000 chars genere 3 minutos de lectura monótona
        if len(sentences) > 6:
            chosen = sentences[:4]
            if headings:
                sec_list = ", ".join(headings[:4])
                tail = (
                    f"En la pizarra organicé el desarrollo completo en las secciones de {sec_list}. "
                    "Indícame en qué paso o ecuación quieres profundizar."
                    if lang == "es"
                    else f"The full derivation is organized on the board into {sec_list}. Tell me which step you want to explore."
                )
                chosen.append(tail)
            return " ".join(chosen).strip()
        return " ".join(sentences).strip()

    # 4. Si el documento era breve sin bloques matemáticos/código/tablas (p. ej. "Detente." o "Listo.")
    if not headings and not _DISPLAY_MATH_RE.search(src) and not _FENCED_CODE_RE.search(src):
        short_clean = _strip_markdown_links_and_urls(src)
        short_clean = re.sub(r"[*_`#]", "", short_clean).strip()
        if short_clean and classify_content_block(short_clean) == ContentCategory.PROSE:
            return short_clean

    # 5. Si el documento era estrictamente matemático sin prosa (p. ej. "solo matemáticas")
    if headings:
        sec_list = ", ".join(headings[:4])
        if lang == "es":
            return (
                f"Tienes en la pizarra el desarrollo formal organizado en {sec_list}. "
                "Puedes pedirme que explique cualquier paso o que lea una ecuación término por término."
            )
        return f"The formal derivation is displayed on the board under {sec_list}. Ask me to explain any step or read an equation in detail."

    return (
        "Tienes el desarrollo matemático estructurado en la pizarra. Indícame qué parte deseas analizar en detalle."
        if lang == "es"
        else "The mathematical derivation is displayed on the board. Let me know which part you want to explore."
    )


def build_dual_turn_response(
    *,
    turn_id: str,
    rendered_steps: list[dict],
    synced_segments: list[dict],
    speech_text: str,
    language: str = "es-CO",
    interaction_mode: str = "conversacional",
) -> DualTurnResponse:
    """Empaqueta la respuesta del turno en el contrato estructurado de Doble Representación (Sección 7)."""
    by_step_narration: dict[str, list[dict]] = {}
    for seg in synced_segments or []:
        sid = str(seg.get("step_id") or "")
        if sid:
            by_step_narration.setdefault(sid, []).append(seg)

    sections: list[TurnSection] = []
    for idx, st in enumerate(rendered_steps or [], start=1):
        sid = str(st.get("id") or f"section_{idx}")
        segs = by_step_narration.get(sid, [])
        narr_text = " ".join(str(s.get("spoken") or "").strip() for s in segs if s.get("spoken")).strip()
        if not narr_text:
            narr_text = str(st.get("brief") or st.get("spoken") or "").strip()
        if not narr_text and idx == 1:
            narr_text = speech_text
        refs: list[dict] = []
        for s in segs:
            if s.get("highlight_eq_id"):
                refs.append({"kind": "equation", "target_id": s["highlight_eq_id"]})
            if s.get("lab_focus"):
                refs.append({"kind": "lab", "target_id": s["lab_focus"]})
        sc = st.get("structured_card") if isinstance(st.get("structured_card"), dict) else {}
        sections.append(
            TurnSection(
                section_id=sid,
                title=str(st.get("title") or f"Sección {idx}"),
                display={
                    "content": st.get("source", ""),
                    "equations": st.get("equations", []),
                    "tables": sc.get("tables", []),
                    "plots": sc.get("charts", []),
                },
                narration={
                    "language": language,
                    "text": narr_text,
                    "references": refs,
                },
            )
        )
    return DualTurnResponse(
        turn_id=turn_id,
        language=language,
        interaction_mode=interaction_mode,
        sections=sections,
    )
