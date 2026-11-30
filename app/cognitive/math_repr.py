"""Capa 5: Motor de representación matemática.

Convierte texto con fórmulas LaTeX en doble canal:
- Canal visual: partes estructuradas con MathML (KaTeX) y lista `equations`.
- Canal verbal: traducción natural en español validada sin comandos LaTeX ni MathSpeak.
"""
from __future__ import annotations

import asyncio
import json
import re
import subprocess

from ..config import ROOT, Fault
from .verbal import has_forbidden_speech_artifacts, latex_to_natural_spanish_checked, validate_speech_text

# Los bloques de código y el código en línea se mantienen literales.
TOKENS = re.compile(
    r"(\x60{3}[\s\S]*?\x60{3}|\x60[^\x60\n]*\x60|\\\[[\s\S]*?\\\]|\\\([\s\S]*?\\\)|"
    r"(?<!\\)\$\$[\s\S]*?(?<!\\)\$\$|(?<![\\$])\$(?![\s$])[^$\n]*?(?<![\s\\])\$(?!\d))"
)
RAW_TEX = re.compile(r"\\(?:[A-Za-z]+|[()[\]])|[_^]\{|\$\$|(?<!\\)\$(?=[A-Za-z\\({])")
DERIVATIVE_LINE = re.compile(r"d/d([xyzt])\(([0-9xyzt +*/^²³-]+)\)\s*=\s*([0-9xyzt +*/^²³-]+)")

# Reparador de pseudo-LaTeX sin delimitar (ej. T^(phi)_mu_nu, g_mu_nu, partial_mu, phi^2) fuera de código
_PSEUDO_LATEX_PATTERNS = (
    (re.compile(r"(?<![\\A-Za-z0-9_])T\^\((?:\\?phi|φ)\)_\\?mu_?\\?nu\b"), lambda _m: r"\(T_{\mu\nu}^{(\phi)}\)"),
    (re.compile(r"(?<![\\A-Za-z0-9_])T_\\?mu_?\\?nu\^\((?:\\?phi|φ)\)"), lambda _m: r"\(T_{\mu\nu}^{(\phi)}\)"),
    (re.compile(r"(?<![\\A-Za-z0-9_])([GgRT])_\\?mu_?\\?nu\b"), lambda m: rf"\({m.group(1)}_{{\mu\nu}}\)"),
    (re.compile(r"(?<![\\A-Za-z0-9_])([GgRT])\^\\?mu_?\\?nu\b"), lambda m: rf"\({m.group(1)}^{{\mu\nu}}\)"),
    (re.compile(r"(?<![\\A-Za-z0-9_])partial_([a-z]|mu|nu|alpha|beta|gamma|lambda|sigma)\b"), lambda m: rf"\(\partial_{{{'\\' + m.group(1) if len(m.group(1)) > 1 else m.group(1)}}}\)" ),
    (re.compile(r"(?<![\\A-Za-z0-9_])nabla_([a-z]|mu|nu|alpha|beta|gamma|lambda|sigma)\b"), lambda m: rf"\(\nabla_{{{'\\' + m.group(1) if len(m.group(1)) > 1 else m.group(1)}}}\)" ),
    (re.compile(r"(?<![\\A-Za-z0-9_])(phi|psi|theta|lambda|omega|sigma|rho|alpha|beta|gamma)\^([0-9n+-]+)\b"), lambda m: rf"\(\\{m.group(1)}^{{{m.group(2)}}}\)"),
)


def _auto_wrap_pseudo_latex(source: str) -> str:
    """Convierte notaciones tipo programación (T^(phi)_mu_nu, g_mu_nu, partial_mu, phi^2) en LaTeX delimitado, respetando código y math existente."""
    if not source:
        return source
    out_chunks: list[str] = []
    for chunk in TOKENS.split(source):
        if not chunk:
            continue
        if TOKENS.fullmatch(chunk):
            out_chunks.append(chunk)
            continue
        repaired = chunk
        for pat, rep in _PSEUDO_LATEX_PATTERNS:
            repaired = pat.sub(rep, repaired)
        out_chunks.append(repaired)
    return "".join(out_chunks)


def render_mathml_batch(formulas: list[dict]) -> list[dict]:
    try:
        run = subprocess.run(
            ["node", str(ROOT / "app/math.cjs")],
            input=json.dumps([{"latex": f["latex"], "block": f["block"]} for f in formulas]),
            text=True,
            encoding="utf-8",
            capture_output=True,
            timeout=20,
            check=True,
        )
        return json.loads(run.stdout)
    except (OSError, subprocess.SubprocessError, ValueError) as exc:
        raise Fault("No se pudo iniciar el renderizador matemático KaTeX. Revisá Node y las dependencias npm.") from exc


async def enrich_definitions(definitions: list[dict]) -> list[dict]:
    """Renderiza símbolos y unidades matemáticas de cada definición con KaTeX MathML."""
    if not definitions:
        return []
    formulas = []
    indices = []
    for idx, item in enumerate(definitions):
        sym = (item.get("symbol") or "").strip()
        if sym:
            formulas.append({"latex": sym, "block": False})
            indices.append((idx, "symbol_mathml"))
    if not formulas:
        return definitions
    try:
        rendered = await asyncio.to_thread(render_mathml_batch, formulas)
        enriched = [dict(d) for d in definitions]
        for (idx, field_name), res in zip(indices, rendered, strict=True):
            if res.get("valid") and res.get("mathml"):
                enriched[idx][field_name] = res["mathml"]
        return enriched
    except Fault:
        return definitions


async def represent(source: str, *, spoken_override: str | None = None) -> dict:
    """Construye la representación visual (MathML + equations) y verbal natural."""
    source = _auto_wrap_pseudo_latex(source)
    parts: list[dict] = []
    formulas: list[dict] = []
    for chunk in TOKENS.split(source):
        if not chunk:
            continue
        bare = DERIVATIVE_LINE.fullmatch(chunk.strip())
        if bare:
            latex = bare[0].replace("²", "^{2}").replace("³", "^{3}")
            item = {"source": chunk, "latex": latex, "block": False}
            parts.append(item)
            formulas.append(item)
            continue
        if not TOKENS.fullmatch(chunk) or chunk.startswith(chr(96)):
            parts.append({"text": chunk})
            continue
        block = chunk.startswith((r"\[", "$$"))
        trim = 1 if chunk.startswith("$") and not block else 2
        item = {"source": chunk, "latex": chunk[trim:-trim], "block": block}
        parts.append(item)
        formulas.append(item)

    warning = ""
    equations: list[dict] = []
    block_eq_counter = 0
    if formulas:
        try:
            rendered_list = await asyncio.to_thread(render_mathml_batch, formulas)
            for item, rendered in zip(formulas, rendered_list, strict=True):
                item["mathml"] = rendered.get("mathml", "")
                if item.get("block"):
                    block_eq_counter += 1
                    item["eq_id"] = f"eq-{block_eq_counter}"
                if not rendered.get("valid"):
                    item["speech"] = ""
                    warning = "Una fórmula no admite lectura fiable. Revisá su fuente LaTeX."
                else:
                    speech, unknown_cmds = latex_to_natural_spanish_checked(item["latex"])
                    if unknown_cmds:
                        item["speech"] = ""
                        item["uninterpreted_commands"] = unknown_cmds
                        warning = (
                            f"Una fórmula contiene notación ({', '.join(unknown_cmds[:3])}) "
                            "sin lectura verbal fiable; se conserva en pantalla para no alterar su significado."
                        )
                    else:
                        speech, remaining = validate_speech_text(speech, detailed=True)
                        if not speech or remaining:
                            item["speech"] = ""
                            warning = "Una fórmula no pudo convertirse a lenguaje verbal limpio."
                        else:
                            item["speech"] = speech
                            equations.append({
                                "id": item.get("eq_id", ""),
                                "latex": item["latex"],
                                "mathml": item["mathml"],
                                "spoken": speech,
                                "block": item["block"],
                            })
        except Fault as exc:
            warning = str(exc)

    if any(RAW_TEX.search(part.get("text", "")) for part in parts):
        warning = "La notación matemática quedó sin delimitar o validar. Revisá la fuente antes de leerla en voz alta."

    if warning:
        spoken = ""
    elif spoken_override:
        spoken, remaining = validate_speech_text(spoken_override)
        if remaining:
            warning = "El canal verbal contenía residuos de formato matemático."
            spoken = ""
    else:
        raw_spoken = " ".join(p.get("text", p.get("speech", "")).strip() for p in parts).strip()
        spoken, remaining = validate_speech_text(raw_spoken)
        if remaining or has_forbidden_speech_artifacts(spoken):
            warning = "El canal verbal contenía residuos de formato matemático."
            spoken = ""

    return {
        "source": source,
        "parts": parts,
        "spoken": spoken,
        "speech_text": spoken,
        "equations": equations,
        "warning": warning,
    }
