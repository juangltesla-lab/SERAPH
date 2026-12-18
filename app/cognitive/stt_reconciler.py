"""Reconciliación contextual de STT y coherencia semántica de SERAPH (V3 · Sección 13).

Responsabilidades:
1. Reconciliar errores frecuentes de reconocimiento de voz usando:
   - dominio activo,
   - entidades reales disponibles en memoria operativa / bóveda,
   - nombres científicos y astronómicos conocidos,
   - historial reciente y parámetros numéricos activos,
   - hipótesis alternativas de transcripción cuando el proveedor STT las entregue.
2. Distinguir explícitamente entre:
   - `orthographic_repairs` (corrección ortográfica / fonética de nombres propios y tartamudeos ASR),
   - `semantic_interpretations` (vínculo contextual sin alterar el texto del usuario),
   - `meaning_modifications` (BLOQUEADAS para números, ecuaciones o conceptos científicos ambiguos).
3. Preservar SIEMPRE `raw_transcript` verbatim para auditoría.
4. Operar en < 2 ms sin introducir llamadas adicionales al LLM.
"""
from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass, field
from typing import Any


def _fold_stt(text: str) -> str:
    nfd = unicodedata.normalize("NFD", str(text or "").lower())
    return "".join(c for c in nfd if not unicodedata.combining(c))


# Reparaciones ortográficas/fonéticas inequívocas de nombres propios y comandos ASR (cero alteración de números/ecuaciones)
_PROPER_NOUN_REPAIRS: tuple[tuple[re.Pattern[str], str, str], ...] = (
    (re.compile(r"\b(?:neurosal|neuro\s*sal|neural\s+arcai\w*|euler\s+archive|euro\s+archive|nural\s+archive)\b", re.I), "Neural Archive", "proper_noun_archive"),
    (re.compile(r"\b(?:ofanim|offani|ofani|ofanin|ophanin|ofan[ií]n)\b", re.I), "Ophanim", "proper_noun_ophanim"),
    (re.compile(r"\bobsidiana\b", re.I), "Obsidian", "proper_noun_obsidian"),
    (re.compile(r"\b(?:spitser|espitzer|espitcer|spicer)\b", re.I), "Spitzer", "proper_noun_mission"),
    (re.compile(r"\b(?:furier|furies|fourie)\b", re.I), "Fourier", "proper_noun_math"),
    (re.compile(r"\bmoebius\b", re.I), "Möbius", "proper_noun_math"),
    (re.compile(r"\b(?:seraf|ceraf|serap)\b", re.I), "SERAPH", "proper_noun_seraph"),
    # Corrupción fonética observada en producción (Sección 13): «Llámeme a la nebulosa...» -> «Llévame a la nebulosa...»
    (re.compile(r"\bll[aá]meme\s+(?=(?:a\s+la\s+|al\s+|a\s+)(?:nebulosa|galaxia|estrella|observatorio|b[oó]veda|obsidian|laboratorio|m\d+|ic\s*\d+|ngc\s*\d+))", re.I), "Llévame ", "asr_verb_navigation"),
    (re.compile(r"\bll[aá]mame\s+(?=(?:a\s+la\s+|al\s+|a\s+)(?:nebulosa|galaxia|estrella|observatorio|b[oó]veda|obsidian|laboratorio|m\d+|ic\s*\d+|ngc\s*\d+))", re.I), "Llévame ", "asr_verb_navigation"),
    # Corrupción ASR observada en V2: «no lo vean en la simulación» -> «no lo veo en la simulación»
    (re.compile(r"\bno\s+(?:lo|la)\s+vean\s+(?=(?:en\s+la\s+simulaci[oó]n|en\s+el\s+laboratorio|en\s+pantalla))", re.I), "no lo veo ", "asr_verb_visibility"),
    # Inflexión verbal ASR observada en Sección 13: «Establezcas sus fundamentos...» -> «Establece sus fundamentos...»
    (re.compile(r"^establezcas\b", re.I), "Establece", "asr_verb_imperative"),
)

# Duplicación de palabras por corte/tartamudeo ASR («nebulosa nebulosa del corazón» -> «nebulosa del corazón»)
# Nota: excluye números y símbolos matemáticos para no alterar expresiones numéricas.
_ASR_STUTTER_RE = re.compile(
    r"\b([A-Za-zÁÉÍÓÚáéíóúÜüÑñ]{4,})\s+\1\b",
    re.I,
)

# Catálogo ligero de nombres científicos comunes para interpretación semántica (sin reescribir el texto)
_KNOWN_SCIENTIFIC_ALIASES: dict[str, dict[str, str]] = {
    "nebulosa del corazon": {"domain": "astronomy", "canonical": "IC 1805", "label": "Nebulosa del Corazón (IC 1805)"},
    "heart nebula": {"domain": "astronomy", "canonical": "IC 1805", "label": "Heart Nebula (IC 1805)"},
    "nebulosa de orion": {"domain": "astronomy", "canonical": "M42", "label": "Nebulosa de Orión (M42)"},
    "galaxia del molinete": {"domain": "astronomy", "canonical": "M101", "label": "Galaxia del Molinete (M101)"},
    "pinwheel galaxy": {"domain": "astronomy", "canonical": "M101", "label": "Pinwheel Galaxy (M101)"},
    "pilares de la creacion": {"domain": "astronomy", "canonical": "M16", "label": "Pilares de la Creación (M16)"},
}

# Patrón que identifica presencia de números, ecuaciones o unidades (protegido contra alteración silenciosa)
_PROTECTED_MATH_RE = re.compile(
    r"(?:\d+(?:[.,]\d+)?\s*(?:hz|khz|mhz|ghz|nm|um|mm|cm|m|km|kg|ev|mev|gev|k|rad|deg|s|ms)?|"
    r"[=<>±×÷^]|\\(?:frac|int|sum|partial|sigma|phi|omega|alpha|beta))",
    re.I,
)


@dataclass
class SttReconciliationResult:
    raw_transcript: str
    reconciled_text: str
    changed: bool = False
    orthographic_repairs: list[dict[str, str]] = field(default_factory=list)
    semantic_interpretations: list[dict[str, Any]] = field(default_factory=list)
    protected_tokens_preserved: bool = True
    selected_alternative_index: int | None = None
    active_domain: str = ""

    def to_audit_dict(self) -> dict[str, Any]:
        return {
            "raw_transcript": self.raw_transcript,
            "reconciled_text": self.reconciled_text,
            "changed": self.changed,
            "orthographic_repairs": list(self.orthographic_repairs),
            "semantic_interpretations": list(self.semantic_interpretations),
            "protected_tokens_preserved": self.protected_tokens_preserved,
            "selected_alternative_index": self.selected_alternative_index,
            "active_domain": self.active_domain,
        }


def _numeric_signature(text: str) -> list[str]:
    """Extrae la secuencia exacta de números/operadores para garantizar que jamás se alteran silenciosamente."""
    return re.findall(r"\d+(?:[.,]\d+)?", str(text or ""))


def _score_alternative(candidate: str, *, active_domain: str, entity_hints: list[str]) -> float:
    q = _fold_stt(candidate)
    score = 0.0
    for hint in entity_hints:
        h = _fold_stt(hint)
        if len(h) >= 4 and h in q:
            score += 2.0
    if active_domain == "astronomy" and any(k in q for k in ("nebulosa", "galaxia", "ic 1805", "m101", "spitzer", "aladin", "observatorio")):
        score += 1.5
    elif active_domain == "archive" and any(k in q for k in ("neural archive", "ophanim", "obsidian", "investigacion", "proyecto", "fotonica")):
        score += 1.5
    elif active_domain == "lab" and any(k in q for k in ("fourier", "espectral", "pulso", "sigma", "modos", "componentes", "simulacion")):
        score += 1.5
    return score


def reconcile_stt_transcript(
    raw_text: str,
    *,
    exec_state: Any = None,
    alternatives: list[str] | None = None,
    input_source: str = "voice",
) -> SttReconciliationResult:
    """Reconcilia transcripciones STT usando contexto operativo sin modificar números/ecuaciones ni llamar al LLM."""
    raw = str(raw_text or "").strip()
    if not raw:
        return SttReconciliationResult(raw_transcript="", reconciled_text="")

    # Solo aplicar reparaciones ASR agresivas si viene de voz (o si contiene errores propios conocidos de ASR)
    active_domain = ""
    entity_hints: list[str] = []
    if exec_state is not None:
        active_domain = str(getattr(exec_state, "_recent_domain", "") or "")
        for src in (
            getattr(exec_state, "active_project", None),
            getattr(exec_state, "active_document", None),
            getattr(exec_state, "active_simulation", None),
            getattr(exec_state, "last_entity", None),
        ):
            if isinstance(src, dict):
                t = str(src.get("title") or "").strip()
                if t:
                    entity_hints.append(t)

    working = raw
    orig_nums = _numeric_signature(raw)
    selected_alt_idx: int | None = None
    repairs: list[dict[str, str]] = []
    semantics: list[dict[str, Any]] = []

    # 1. Evaluar hipótesis alternativas de transcripción (solo si conservan exactamente los mismos números)
    if alternatives and len(alternatives) > 1:
        base_score = _score_alternative(working, active_domain=active_domain, entity_hints=entity_hints)
        best_score = base_score
        for idx, alt in enumerate(alternatives):
            alt_s = str(alt or "").strip()
            if not alt_s or alt_s == working:
                continue
            if _numeric_signature(alt_s) != orig_nums:
                continue  # Jamás elegir una alternativa que altere números silenciosamente
            sc = _score_alternative(alt_s, active_domain=active_domain, entity_hints=entity_hints)
            if sc >= best_score + 1.5:
                best_score = sc
                working = alt_s
                selected_alt_idx = idx
                repairs.append({"kind": "stt_alternative_selected", "from": raw, "to": alt_s})

    if input_source == "voice":
        from .speech_hypotheses import restore_terms
        restored = restore_terms(working, entity_hints)
        if restored != working:
            repairs.append({"kind": "contextual_phonetics", "from": working, "to": restored})
            working = restored

    # 2. Reparaciones ortográficas/fonéticas verificadas de nombres propios y errores ASR conocidos
    for pat, repl, tag in _PROPER_NOUN_REPAIRS:
        if pat.search(working):
            updated = pat.sub(repl, working)
            if updated != working:
                repairs.append({"kind": tag, "from": working, "to": updated})
                working = updated

    # 3. Eliminar repetición inmediata de tartamudeo ASR (p. ej. «nebulosa nebulosa del corazón»)
    if input_source == "voice" or _ASR_STUTTER_RE.search(working):
        deduped = _ASR_STUTTER_RE.sub(r"\1", working)
        if deduped != working:
            repairs.append({"kind": "asr_stutter_dedup", "from": working, "to": deduped})
            working = deduped

    # 4. Invariante de seguridad: comprobar que la firma numérica nunca cambió
    preserved_nums = _numeric_signature(working) == orig_nums
    if not preserved_nums:
        # Abortar cualquier cambio que haya tocado números o constantes
        working = raw
        repairs = []
        preserved_nums = True

    # 5. Interpretaciones semánticas contextuales (enriquecen metadatos SIN reescribir las palabras del usuario)
    folded = _fold_stt(working)
    for alias_k, info in _KNOWN_SCIENTIFIC_ALIASES.items():
        if alias_k in folded:
            semantics.append({
                "kind": "known_scientific_entity",
                "mention": alias_k,
                "canonical": info["canonical"],
                "label": info["label"],
                "domain": info["domain"],
            })

    if "cerebro" in folded and any(k in folded for k in ("enfocado", "investigacion", "verlo", "muestra", "desde")):
        active_proj = getattr(exec_state, "active_project", None) if exec_state is not None else None
        semantics.append({
            "kind": "ophanim_brain_reference",
            "surface": "neural-brain",
            "resolved_project_id": (active_proj or {}).get("note_id") if isinstance(active_proj, dict) else None,
            "resolved_project_title": (active_proj or {}).get("title") if isinstance(active_proj, dict) else None,
            "domain": "archive",
        })

    return SttReconciliationResult(
        raw_transcript=raw,
        reconciled_text=working,
        changed=(working != raw),
        orthographic_repairs=repairs,
        semantic_interpretations=semantics,
        protected_tokens_preserved=preserved_nums,
        selected_alternative_index=selected_alt_idx,
        active_domain=active_domain,
    )
