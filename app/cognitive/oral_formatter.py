"""Formateador de Comunicación Oral Limpia de SERAPH (Executive Intelligence Core V2 · Sección 14).

Separa estrictamente:
- Representación documental / tarjeta escrita: conserva `rel_path`, `note_id`, rutas,
  ecuaciones LaTeX, metadatos y trazabilidad exacta.
- Narración oral para TTS: lenguaje natural, claro, breve y verificable que JAMÁS lee en voz alta:
  - extensiones `.md`, `.py`, `.json`, `.sqlite3`, `.fits`
  - identificadores internos (`cnc-930347a3`, `research-...`, `ms-...`, `tx-...`, `req-...`, `goal-...`)
  - rutas de carpetas (`05_Research/...`, `02_Physics/...`, `C:\\...`)
  - nombres internos de herramientas (`archive.open_note`, `astro.query_irsa`, `os.launch_app`)
  - JSON crudo, URLs con tokens o LaTeX/código sin formato (salvo petición explícita).
"""
from __future__ import annotations

import re
from typing import Any

# Rutas completas de bóveda o Windows (con o sin comillas/paréntesis)
_VAULT_REL_PATH_RE = re.compile(
    r"(?:\(\s*)?(?:[0-9]{2}_[A-Za-zÁÉÍÓÚáéíóúÑñ0-9_\- ]+[/\\])+[^<>:\"|?*\n()\[\]{}]+?\.(?:md|base|canvas|json|py|txt)(?:\s*\))?",
    re.I,
)
_WIN_ABS_PATH_RE = re.compile(
    r"(?:\(\s*)?[A-Za-z]:\\[^\n()\[\]{}\"']+?(?:\.[A-Za-z0-9]{1,8})?(?:\s*\))?",
)
# Identificadores internos (note_id, project_id, request_id, tx_id, hashes)
_INTERNAL_ID_RE = re.compile(
    r"(?:\(\s*(?:id|note_id|project_id|request_id|goal_id|tx_id|hwnd)\s*=\s*[^)]+\))|"
    r"\b(?:cnc|ms|res|prj|cmp|ses|ctr|hyp|eq|thm|prf|dec|tsk|evd|na|req|goal|act|tx|sci3d)-[a-z0-9\-]{4,}\b|"
    r"\bresearch-[a-z0-9\-]{6,}\b",
    re.I,
)
# Nombres internos de herramientas (`archive.open_note`, `astro.query_irsa`, etc.)
_INTERNAL_TOOL_RE = re.compile(
    r"`?\b(?:archive|astro|os|simulation|sci3d|scene|calculus|math_studio|runtime|appearance|animation|personality|memory|gesture|timer|reminder|agenda|chronos|envmap|governor|permissions)\.[a-z0-9_]+\b`?",
    re.I,
)
# Bloques JSON o diccionarios crudos
_JSON_BLOCK_RE = re.compile(r"```(?:json|python|bash|sh|yaml)?[\s\S]*?```", re.I)
_INLINE_JSON_RE = re.compile(r"\{[^{}\n]{8,}\}")
# URLs y tokens
_URL_RE = re.compile(r"https?://\S+|obsidian://\S+", re.I)
# Extensiones de archivo que no deben pronunciarse literalmente
_FILE_EXT_RE = re.compile(r"\.(?:md|markdown|json|yaml|yml|sqlite3?|fits|csv|tsv|py|ts|js|html)\b", re.I)
# Guiones bajos técnicos
_SNAKE_UNDERSCORE_RE = re.compile(r"([A-Za-zÁÉÍÓÚáéíóúÑñ0-9])_([A-Za-zÁÉÍÓÚáéíóúÑñ0-9])")
# Paréntesis vacíos o remanentes tras limpieza
_EMPTY_PARENS_RE = re.compile(r"\(\s*[,;:\-·\s]*\)")
# Comandos LaTeX crudos cuando no se pidió dictado técnico
_RAW_LATEX_CMD_RE = re.compile(r"\\(?:mathbf|mathrm|text|left|right|quad|qquad|cdot|times|frac|int|sum|sqrt|alpha|beta|gamma|delta|phi|psi|omega|sigma|mu|lambda|pi|theta)\b")


def user_requested_technical_reading(user_text: str) -> bool:
    q = str(user_text or "").lower()
    return bool(re.search(
        r"\b(?:dime\s+la\s+ruta|cu[aá]l\s+es\s+la\s+ruta|nombre\s+exacto\s+del\s+archivo|dime\s+el\s+id|"
        r"lee\s+el\s+c[oó]digo|dicta\s+el\s+latex|en\s+latex|dime\s+el\s+json|muestra\s+el\s+json)\b",
        q,
    ))


def format_for_speech(
    text: str,
    *,
    user_text: str = "",
    preserve_technical: bool = False,
) -> str:
    """Transforma un texto técnico o documental en narración oral limpia y natural para TTS (Sección 14)."""
    src = str(text or "").strip()
    if not src:
        return ""
    if preserve_technical or user_requested_technical_reading(user_text):
        # Aún así limpiar guiones bajos sueltos y tokens sensibles
        out = re.sub(r"token=[^&\s]+", "token omitido", src, flags=re.I)
        return re.sub(r"\s{2,}", " ", out).strip()

    out = src
    # 1. Eliminar bloques de código/JSON y URLs/tokens
    out = _JSON_BLOCK_RE.sub("", out)
    out = _INLINE_JSON_RE.sub("", out)
    out = _URL_RE.sub("", out)

    # 2. Reemplazar rutas de bóveda o Windows por nada (conservando el título natural si ya está en la frase)
    out = _VAULT_REL_PATH_RE.sub("", out)
    out = _WIN_ABS_PATH_RE.sub("", out)

    # 3. Eliminar IDs internos (`cnc-930347a3`, `research-...`, `(id=...)`)
    out = _INTERNAL_ID_RE.sub("", out)

    # 4. Eliminar nombres de herramientas internas
    out = _INTERNAL_TOOL_RE.sub("", out)

    # 5. Quitar extensiones `.md`, `.json`, `.fits` cuando quedan en nombres sueltos
    out = _FILE_EXT_RE.sub("", out)

    # 6. Quitar marcas Markdown/backticks y guiones bajos técnicos
    out = out.replace("`", "")
    out = re.sub(r"\*\*([^*]+)\*\*", r"\1", out)
    out = re.sub(r"__([^_]+)__", r"\1", out)
    out = _SNAKE_UNDERSCORE_RE.sub(r"\1 \2", out)

    # 7. Limpiar fragmentos de LaTeX crudo no solicitados
    out = _RAW_LATEX_CMD_RE.sub(" ", out)
    out = out.replace("$$", " ").replace("$", "")

    # 8. Limpiar paréntesis vacíos, preposiciones colgadas («en .», «en y», «con .») y espacios redundantes
    out = _EMPTY_PARENS_RE.sub("", out)
    out = re.sub(r"\s{2,}", " ", out)
    out = re.sub(r"\b(?:en|con|de|desde|mediante)\s+(?=(?:y|e|o|u)\b|[.,;:!?](?:\s|$))", "", out, flags=re.I)
    out = re.sub(r"\b(?:en|de|con|ruta|archivo|id)\s*(?=[.,;:!?](?:\s|$))", "", out, flags=re.I)
    out = re.sub(r"\s+([.,;:!?])", r"\1", out)
    out = re.sub(r"([.,;:!?])\1+", r"\1", out)
    out = re.sub(r"\s{2,}", " ", out).strip()
    out = re.sub(r"^[,;:\-·\s]+", "", out).strip()
    return out


def build_dual_channel_reply(
    *,
    written_text: str,
    spoken_override: str = "",
    user_text: str = "",
) -> dict[str, Any]:
    """Devuelve explícitamente ambos canales: escrito/documental completo y narración oral limpia."""
    spoken = format_for_speech(spoken_override or written_text, user_text=user_text)
    return {
        "written_text": str(written_text or "").strip(),
        "spoken_text": spoken or "Listo.",
    }
