"""FASE 1 — Aislamiento estricto de canales de información y compuerta TTS (SERAPH V3 · Sec. 6 y 10).

Separa arquitectónicamente los canales internos de los canales orientados al usuario:
  - INTERNAL_LOG      : solo depuración y telemetría (jamás usuario/TTS).
  - TOOL_CALL         : invocación de herramientas (jamás usuario/TTS).
  - TOOL_RESULT       : salida de herramientas para orquestador/SIPE (jamás usuario/TTS).
  - RAW_DATA          : datos técnicos completos bajo demanda / expandibles (jamás TTS).
  - TASK_PROGRESS     : estado resumido de ejecución en curso (UI discreta).
  - SCIENTIFIC_RESULT : resultado estructurado procesado por SIPE.
  - DISPLAY_CONTENT   : tarjetas, tablas, ecuaciones KaTeX y gráficas SVG.
  - SPEECH_CONTENT    : ÚNICO canal autorizado para el sintetizador de voz (TTS).
  - FINAL_RESPONSE    : conclusión consolidada del turno.
  - ERROR             : errores controlados comprensibles.

Además actúa como defensa en profundidad contra bloques contaminados (<tool_code>,
<tool_output>, volcados JSON, stdout Python, claves internas snake_case, identificadores
Gaia de 19 dígitos y secuencias de decimales largas) antes de que alcancen DISPLAY o TTS.
"""
from __future__ import annotations

import re
import time
from dataclasses import dataclass, field
from enum import Enum
from typing import Any


class MessageChannel(str, Enum):
    INTERNAL_LOG = "INTERNAL_LOG"
    TOOL_CALL = "TOOL_CALL"
    TOOL_RESULT = "TOOL_RESULT"
    RAW_DATA = "RAW_DATA"
    TASK_PROGRESS = "TASK_PROGRESS"
    SCIENTIFIC_RESULT = "SCIENTIFIC_RESULT"
    DISPLAY_CONTENT = "DISPLAY_CONTENT"
    SPEECH_CONTENT = "SPEECH_CONTENT"
    FINAL_RESPONSE = "FINAL_RESPONSE"
    ERROR = "ERROR"


# Lista blanca explícita de canales autorizados para el sintetizador de voz (TTS)
TTS_AUTHORIZED_CHANNELS: frozenset[MessageChannel] = frozenset({
    MessageChannel.SPEECH_CONTENT,
})

# Lista blanca de canales visibles directamente en el diálogo principal del usuario
USER_DISPLAY_CHANNELS: frozenset[MessageChannel] = frozenset({
    MessageChannel.DISPLAY_CONTENT,
    MessageChannel.FINAL_RESPONSE,
    MessageChannel.TASK_PROGRESS,
    MessageChannel.ERROR,
})


@dataclass
class ChannelEnvelope:
    channel: MessageChannel
    payload: Any
    turn_id: str = ""
    execution_id: str = ""
    seq: int = 0
    created_at: float = field(default_factory=time.time)
    metadata: dict[str, Any] = field(default_factory=dict)


# Patrones estructurales de contaminación interna / llamadas alucinadas por el LLM
_TAG_BLOCK_RE = re.compile(
    r"<\s*(?:tool_code|tool_output|function_call|function_response|tool_call|tool_result|system_log|debug)\b[^>]*>[\s\S]*?<\s*/\s*(?:tool_code|tool_output|function_call|function_response|tool_call|tool_result|system_log|debug)\s*>",
    re.I,
)
_UNCLOSED_TAG_RE = re.compile(
    r"<\s*(?:tool_code|tool_output|function_call|function_response)\b[^>]*>[\s\S]*$",
    re.I,
)
_FENCED_TOOL_OR_DUMP_RE = re.compile(
    r"```(?:tool_code|tool_output|json|python)?\s*\n([\s\S]*?)```",
    re.I,
)
_PYTHON_TOOL_PRINT_RE = re.compile(
    r"^\s*(?:print\s*\(\s*)?(?:astro|fluid|sim|kronox|gaia|simbad|mast|irsa|tool_registry)\.[A-Za-z0-9_]+\s*\([^\n]*\)\s*\)?\s*$",
    re.M | re.I,
)
_RAW_JSON_ARRAY_DUMP_RE = re.compile(
    r"\[\s*\{\s*\"(?:ID|id|designation|source_id|ra|RA|parallax|pmra|Distance_arcsec|obs_id|main_id)\"[\s\S]*?\}\s*\]",
    re.I,
)
_RAW_JSON_OBJECT_DUMP_RE = re.compile(
    r"\{\s*\"(?:ID|id|designation|source_id|ra|RA|parallax|pmra|Distance_arcsec|obs_id|main_id)\"[\s\S]*?\}",
    re.I,
)
# Frases donde el modelo SOLO promete que va a ejecutar algo o afirma haber ejecutado acciones sin herramientas reales
_PROMISE_WITHOUT_ACTION_RE = re.compile(
    r"\b(?:"
    r"perm[ií]t[ae]me\s+(?:obtener|consultar|buscar|revisar|verificar|analizar|acceder|simular|graficar|cargar|abrir|mostrar|ejecutar)|"
    r"voy\s+a\s+(?:obtener|consultar|buscar|revisar|verificar|realizar|ejecutar|analizar|simular|graficar|trazar|cargar|abrir|mostrar|minimizar|maximizar|restaurar|enfocar|crear|guardar|lanzar|iniciar)\b|"
    r"proceder[eé]\s+a\s+(?:consultar|buscar|analizar|obtener|realizar|simular|graficar|ejecutar|abrir|mostrar|minimizar|enfocar|crear|guardar)|"
    r"ejecutando\s+motor\s+num[eé]rico|"
    r"necesito\s+(?:obtener\s+el\s+estado|las\s+coordenadas\s+exactas\s+de\s+la\s+regi[oó]n\s+que\s+est[aá]s?\s+se[nñ]alando)"
    r")\b",
    re.I,
)

# Afirmaciones de efecto externo ejecutado sin respaldo de herramientas (Sección 5)
_UNVERIFIED_EXTERNAL_ACTION_CLAIM_RE = re.compile(
    r"\b(?:"
    r"(?:he\s+abierto|abr[ií]|ya\s+est[aá]\s+abiert[oa]|qued[oó]\s+abiert[oa])\s+(?:el\s+archivo|la\s+nota|el\s+documento|las?\s+notas|los\s+archivos|obsidian|el\s+bloc\s+de\s+notas|la\s+aplicaci[oó]n|la\s+ventana)|"
    r"(?:he\s+(?:creado|guardado|modificado|eliminado|borrado|minimizado|maximizado|restaurado|enfocado|lanzado|iniciado))\s+(?:el\s+archivo|la\s+nota|el\s+documento|la\s+ventana|el\s+nodo|la\s+aplicaci[oó]n)"
    r")\b",
    re.I,
)

# Claves técnicas crudas que jamás deben leerse literalmente en voz alta
_INTERNAL_KEY_SPEECH_MAP: tuple[tuple[re.Pattern[str], str], ...] = (
    (re.compile(r"\bdistance_arcsec\b", re.I), "separación angular en segundos de arco"),
    (re.compile(r"\bdistance_lightyear\b", re.I), "distancia en años luz"),
    (re.compile(r"\bdistance_note\b", re.I), ""),
    (re.compile(r"\bparallax_error\b", re.I), "incertidumbre de la paralaje"),
    (re.compile(r"\bparallax_over_error\b", re.I), "relación señal a ruido de la paralaje"),
    (re.compile(r"\bpmra_error\b", re.I), "incertidumbre del movimiento propio en ascensión recta"),
    (re.compile(r"\bpmdec_error\b", re.I), "incertidumbre del movimiento propio en declinación"),
    (re.compile(r"\b(?:pmra|PMRA)\b"), "movimiento propio en ascensión recta"),
    (re.compile(r"\b(?:pmdec|PMDEC)\b"), "movimiento propio en declinación"),
    (re.compile(r"\b(?:phot_g_mean_mag|mag_g)\b", re.I), "magnitud en banda G de Gaia"),
    (re.compile(r"\bmag_bp\b", re.I), "magnitud fotométrica en la banda azul de Gaia"),
    (re.compile(r"\bmag_rp\b", re.I), "magnitud fotométrica en la banda roja de Gaia"),
    (re.compile(r"\bbp_rp\b", re.I), "índice de color azul menos rojo"),
    (re.compile(r"\b(?:radius_arcmin|radius_arcsec)\b", re.I), "radio de búsqueda"),
    (re.compile(r"\b(?:tool_output|tool_code|identifier_output|stdout|stderr)\b", re.I), ""),
    (re.compile(r"\b(?:null|None|NaN)\b"), "sin dato disponible"),
)

# Identificadores Gaia DR3 muy largos (16–20 dígitos) que nunca deben leerse dígito por dígito en voz
_LONG_GAIA_ID_RE = re.compile(r"\bGaia\s+DR3\s+\d{12,22}\b", re.I)
_LONG_BARE_ID_RE = re.compile(r"(?<!\d)\d{13,22}(?!\d)")
# Decimales excesivamente largos (>4 decimales) en narración verbal corriente
_EXCESSIVE_DECIMAL_RE = re.compile(r"(?<!\d)(-?\d+)\.(\d{5,})(?!\d)")


def _looks_like_raw_tool_dump(code_body: str) -> bool:
    """Detecta bloques cercados que en realidad son volcados de API/JSON o llamadas falsas a herramientas."""
    low = (code_body or "").lower()
    if any(tok in low for tok in (
        "astro.simbad", "astro.gaia", "astro.irsa", "astro.mast",
        '"distance_arcsec"', '"parallax_error"', '"pmra_error"', '"source_id"',
        '"designation": "gaia', '"distance_lightyear"', '"obs_id":', '"phot_g_mean_mag"',
        "tool_output", "tool_code",
    )):
        return True
    # Listas numéricas gigantes tipo array de 50+ floats crudos
    if len(re.findall(r"\b\d+\.\d{3,}\b", code_body)) >= 18:
        return True
    return False


def detect_hallucinated_tool_or_empty_promise(text: str, *, executed_tools_count: int = 0) -> dict[str, bool]:
    """Detecta si el LLM simuló ejecutar herramientas en texto o solo anunció una intención sin actuar."""
    s = text or ""
    has_fake_tags = bool(_TAG_BLOCK_RE.search(s) or _UNCLOSED_TAG_RE.search(s))
    has_fake_py = bool(_PYTHON_TOOL_PRINT_RE.search(s))
    has_raw_json = bool(_RAW_JSON_ARRAY_DUMP_RE.search(s) or _RAW_JSON_OBJECT_DUMP_RE.search(s))
    has_fenced_dump = False
    for m in _FENCED_TOOL_OR_DUMP_RE.finditer(s):
        if _looks_like_raw_tool_dump(m.group(1)):
            has_fenced_dump = True
            break
    # Promesa vacía o afirmación ejecutiva falsa: el modelo anunció/afirmó una acción pero NO ejecutó ninguna herramienta
    clean_len = len(re.sub(r"\s+", " ", s).strip())
    is_empty_promise = (
        executed_tools_count == 0
        and bool(_PROMISE_WITHOUT_ACTION_RE.search(s))
        and clean_len < 650
    )
    has_unverified_claim = (
        executed_tools_count == 0
        and bool(_UNVERIFIED_EXTERNAL_ACTION_CLAIM_RE.search(s))
    )
    return {
        "has_fake_tool_syntax": has_fake_tags or has_fake_py or has_raw_json or has_fenced_dump,
        "is_empty_promise": is_empty_promise,
        "has_unverified_action_claim": has_unverified_claim,
        "needs_autonomous_recovery": (
            has_fake_tags or has_fake_py or has_raw_json or has_fenced_dump or is_empty_promise or has_unverified_claim
        ),
    }


def strip_tool_and_raw_artifacts(text: str, *, preserve_user_code: bool = False) -> tuple[str, list[str]]:
    """Elimina cualquier artefacto de ejecución interna (<tool_code>, <tool_output>, JSON crudo, print(astro.*))."""
    if not text:
        return "", []
    removed: list[str] = []
    s = text

    if _TAG_BLOCK_RE.search(s):
        removed.append("xml_tool_block")
        s = _TAG_BLOCK_RE.sub("\n", s)
    if _UNCLOSED_TAG_RE.search(s):
        removed.append("unclosed_xml_tool_block")
        s = _UNCLOSED_TAG_RE.sub("\n", s)

    def _filter_fence(m: re.Match) -> str:
        body = m.group(1)
        if _looks_like_raw_tool_dump(body):
            removed.append("fenced_raw_dump")
            return "\n"
        return m.group(0) if preserve_user_code else m.group(0)

    s = _FENCED_TOOL_OR_DUMP_RE.sub(_filter_fence, s)

    if _PYTHON_TOOL_PRINT_RE.search(s):
        removed.append("python_tool_print")
        s = _PYTHON_TOOL_PRINT_RE.sub("", s)

    if _RAW_JSON_ARRAY_DUMP_RE.search(s):
        removed.append("raw_json_array")
        s = _RAW_JSON_ARRAY_DUMP_RE.sub("", s)

    if _RAW_JSON_OBJECT_DUMP_RE.search(s):
        removed.append("raw_json_object")
        s = _RAW_JSON_OBJECT_DUMP_RE.sub("", s)

    # Limpiar líneas que son únicamente secuencias crudas de números flotantes (ej. array de longitudes de onda)
    cleaned_lines: list[str] = []
    numeric_run = 0
    for ln in s.splitlines():
        if re.fullmatch(r"\s*[\[\]{},]?\s*-?\d+(?:\.\d+)?\s*,?\s*[\[\]{}]?\s*", ln):
            numeric_run += 1
            if numeric_run >= 4:
                if "numeric_array_lines" not in removed:
                    removed.append("numeric_array_lines")
                continue
        else:
            numeric_run = 0
        cleaned_lines.append(ln)

    s = "\n".join(cleaned_lines)
    s = re.sub(r"\n{3,}", "\n\n", s).strip()
    return s, removed


def sanitize_for_speech_channel(
    text: str,
    *,
    full_precision: bool = False,
) -> tuple[str, list[str]]:
    """Convierte texto limpio en SPEECH_CONTENT seguro para TTS (sin código, sin JSON, sin snake_case, sin IDs de 19 dígitos)."""
    stripped, removed = strip_tool_and_raw_artifacts(text, preserve_user_code=False)
    if not stripped:
        return "", removed

    # Eliminar bloques cercados de código por completo en el canal de voz
    s = re.sub(r"```[\s\S]*?```", " ", stripped)
    # Quitar líneas de tablas Markdown crudas (| col1 | col2 |) para que TTS no lea tuberías ni cientos de filas
    table_lines = [ln for ln in s.splitlines() if ln.strip().startswith("|") and ln.strip().endswith("|")]
    if len(table_lines) >= 3:
        removed.append("markdown_table_omitted_from_speech")
        kept = [ln for ln in s.splitlines() if not (ln.strip().startswith("|") and ln.strip().endswith("|"))]
        s = "\n".join(kept)

    # Reemplazar claves técnicas y abreviaturas internas por español natural
    for pat, rep in _INTERNAL_KEY_SPEECH_MAP:
        if pat.search(s):
            removed.append("internal_key_replaced")
            s = pat.sub(rep, s)

    # Evitar que TTS lea identificadores Gaia de 19 dígitos dígito por dígito
    if _LONG_GAIA_ID_RE.search(s):
        removed.append("gaia_long_id_summarized")
        s = _LONG_GAIA_ID_RE.sub("una fuente catalogada de Gaia DR3", s)
    if _LONG_BARE_ID_RE.search(s):
        removed.append("long_numeric_id_omitted")
        s = _LONG_BARE_ID_RE.sub("el identificador catalogado", s)

    # Redondear decimales excesivamente largos (>4 decimales) en narración hablada ordinaria
    if not full_precision:
        def _round_spoken_decimal(m: re.Match) -> str:
            try:
                val = float(m.group(0))
                if abs(val) >= 10.0:
                    return f"{val:.2f}"
                if abs(val) >= 0.1:
                    return f"{val:.2f}"
                return f"{val:.3f}"
            except ValueError:
                return m.group(0)
        s = _EXCESSIVE_DECIMAL_RE.sub(_round_spoken_decimal, s)

    # Evitar lectura de snake_case residual como "sub"
    s = re.sub(r"\b([a-z]{2,})_([a-z]{2,})(?:_([a-z]{2,}))?\b", lambda m: " ".join(p for p in m.groups() if p), s)
    s = re.sub(r"\s{2,}", " ", s).strip()
    return s, list(dict.fromkeys(removed))


def authorize_for_tts(envelope: ChannelEnvelope, *, full_precision: bool = False) -> str | None:
    """Compuerta estricta de entrada al TTS: rechaza cualquier canal fuera de SPEECH_CONTENT."""
    if not isinstance(envelope, ChannelEnvelope):
        return None
    if envelope.channel not in TTS_AUTHORIZED_CHANNELS:
        return None
    if not isinstance(envelope.payload, str) or not envelope.payload.strip():
        return None
    clean_text, _ = sanitize_for_speech_channel(envelope.payload, full_precision=full_precision)
    return clean_text or None
