"""Segmentación semántica de tarjetas, segmentos de voz y extracción de especificaciones visuales.

Separa estrictamente:
- `split_blocks` / `label_block`: conservado para compatibilidad con límites incrementales.
- `build_semantic_cards`: agrupa el contenido en unidades semánticas de conocimiento (0 tarjetas
  en conversación normal, 1-2 en consultas técnicas, 2-6 en ejercicios universitarios), nunca
  creando tarjetas vacías ni fragmentos aislados como «O bien».
- `split_speech_segments`: divide el canal conversacional en segmentos breves y fluidos (1-2
  oraciones, ~100-230 caracteres) para TTS de baja latencia y subtítulos sincronizados reales.
- `extract_viz_block`: extrae especificaciones JSON ```seraph-viz ... ``` para el laboratorio universal.
"""
from __future__ import annotations

import json
import re
import unicodedata

PAIRS = {r"\(": r"\)", r"\[": r"\]", "$$": "$$", "$": "$", chr(96) * 3: chr(96) * 3, chr(96): chr(96)}
MARKS = re.compile(r"\\[()[\]]|(?<!\\)\$\$|(?<!\\)\$|\x60{3}|\x60|\n|(?<=[.!?]) +")
ROLE = re.compile(r"^(?:[#*\s-]*)(Datos(?: e hipótesis)?|Hipótesis|Paso(?:\s+\d+)?|Resultado|Comprobaci[oó]n|Restricciones)\s*[*:|.—-]+\s*", re.I)
MATH = re.compile(r"(?:integral|derivada|ecuaci[oó]n|l[ií]mite|fracci[oó]n|calcula|resolv[eé]|resuelv|dimensional|simplific|parametriza|intersecci[oó]n)", re.I)
VIZ_BLOCK_RE = re.compile(r"```seraph-viz\s*([\s\S]*?)```", re.I)
VOZ_BLOCK_RE = re.compile(r"<<<VOZ>>>([\s\S]*?)<<<FIN_VOZ>>>", re.I)
PIZARRA_BLOCK_RE = re.compile(r"<<<PIZARRA>>>([\s\S]*?)<<<FIN_PIZARRA>>>", re.I)
SYNC_CUE_RE = re.compile(r"\[\[(PASO|STEP|EQ|CODE|LAB|HIGHLIGHT|EXPR):([^\]]*)\]\]", re.I)
_FENCED_OR_INLINE_CODE_RE = re.compile(r"(```[\s\S]*?```|`[^`\n]+`)")


def _parse_expr_payload(val: str) -> dict:
    parts_e = [p.strip() for p in (val or "").split("|")]
    intent = (parts_e[0] or "hablando").lower()
    try:
        intensity = max(0.1, min(1.5, float(parts_e[1]))) if len(parts_e) > 1 and parts_e[1] else 0.75
    except ValueError:
        intensity = 0.75
    gaze = (parts_e[2] if len(parts_e) > 2 else "") or ""
    return {"intent": intent, "intensity": intensity, "gaze_target": gaze}


def strip_internal_cues(text: str) -> tuple[str, list[dict]]:
    """Elimina marcadores internos [[EXPR:...]], [[PASO:...]], [[EQ:...]], etc. fuera de bloques de código.

    Conserva:
    - Las señales estructuradas `expression_cues` para el ojo 3D.
    - La notación científica / LaTeX, el Markdown y los bloques de código intencionales.
    """
    if not text:
        return "", []
    cues: list[dict] = []
    segments = _FENCED_OR_INLINE_CODE_RE.split(text)
    out_parts: list[str] = []
    for idx, seg in enumerate(segments):
        if idx % 2 == 1:
            # Código intencional (fenced o inline): preservar intacto
            out_parts.append(seg)
            continue
        def _repl(m: re.Match) -> str:
            kind = m.group(1).upper()
            val = m.group(2).strip()
            if kind == "EXPR":
                cues.append(_parse_expr_payload(val))
            return ""
        cleaned = SYNC_CUE_RE.sub(_repl, seg)
        # Limpiar espacios redundantes horizontales dejados por la etiqueta, preservando saltos de línea
        cleaned = re.sub(r"[ \t]{2,}", " ", cleaned)
        cleaned = re.sub(r"(?m)^[ \t]+(?=[A-Za-zÀ-ÖØ-öø-ÿ¿¡])", "", cleaned)
        out_parts.append(cleaned)
    return "".join(out_parts).strip(), cues


class StreamingCueFilter:
    """Filtro incremental para streaming que limpia [[EXPR:...]] / [[PASO:...]] incluso divididos entre 2+ fragmentos."""

    _PARTIAL_PREFIX_RE = re.compile(r"\[\[(?:[A-Za-z]{0,12}(?::[^\]]{0,72})?)?\]?$")

    def __init__(self) -> None:
        self._pending = ""
        self._in_fence = False

    def _toggle_fences(self, s: str) -> None:
        if s.count("```") % 2 == 1:
            self._in_fence = not self._in_fence

    def feed(self, chunk: str) -> tuple[str, list[dict]]:
        if not chunk:
            return "", []
        buf = self._pending + chunk
        self._pending = ""
        cues: list[dict] = []

        if self._in_fence:
            if "```" in buf:
                head, rest = buf.split("```", 1)
                self._in_fence = False
                clean_rest, cues_rest = self.feed(rest)
                return head + "```" + clean_rest, cues_rest
            return buf, []

        # Si hay inicio de bloque ``` fuera de código, procesar antes del bloque
        if "```" in buf:
            head, rest = buf.split("```", 1)
            h_clean, h_cues = self.feed(head)
            self._in_fence = True
            r_clean, r_cues = self.feed(rest)
            return h_clean + "```" + r_clean, h_cues + r_cues

        # Extraer etiquetas completas primero
        def _repl(m: re.Match) -> str:
            if m.group(1).upper() == "EXPR":
                cues.append(_parse_expr_payload(m.group(2).strip()))
            return ""

        buf = SYNC_CUE_RE.sub(_repl, buf)

        # Retener cola si termina en posible inicio de marcador [[... aún no cerrado
        if buf.endswith("[") and not buf.endswith(r"\["):
            self._pending = "["
            buf = buf[:-1]
        else:
            m_tail = self._PARTIAL_PREFIX_RE.search(buf)
            if m_tail and m_tail.start() >= 0 and not (m_tail.start() > 0 and buf[m_tail.start() - 1] == "\\"):
                # Solo retener si comienza con '[[' (evita retener corchetes comunes)
                if m_tail.group(0).startswith("[["):
                    self._pending = m_tail.group(0)
                    buf = buf[:m_tail.start()]
        return buf, cues

    def flush(self) -> tuple[str, list[dict]]:
        if not self._pending:
            return "", []
        rem = self._pending
        self._pending = ""
        if self._in_fence:
            return rem, []
        # Si quedó un marcador completo o huérfano [[EXPR:... sin cerrar al interrumpirse el stream, limpiarlo
        if re.match(r"^\[\[(?:PASO|STEP|EQ|CODE|LAB|HIGHLIGHT|EXPR):?", rem, re.I):
            return "", []
        return rem, []


def extract_dual_channels(raw_text: str) -> tuple[str | None, str]:
    """Separa el canal verbal (`<<<VOZ>>>...<<<FIN_VOZ>>>`) del canal científico (`<<<PIZARRA>>>...<<<FIN_PIZARRA>>>`).

    - Si el modelo emitió ambos canales, devuelve `(voz_text, pizarra_markdown)` con `pizarra_markdown`
      libre de marcadores internos `[[EXPR:...]]` / `[[PASO:...]]`.
    - Si emitió solo texto normal (charla cotidiana o modelo local), devuelve `(None, clean_text)`.
    """
    text = (raw_text or "").strip()
    m_voz = VOZ_BLOCK_RE.search(text)
    m_piz = PIZARRA_BLOCK_RE.search(text)
    if m_voz:
        voz = m_voz.group(1).strip()
        if m_piz:
            pizarra = m_piz.group(1).strip()
        else:
            pizarra = (text[:m_voz.start()] + "\n" + text[m_voz.end():]).strip()
            pizarra = re.sub(r"<<<(?:PIZARRA|FIN_PIZARRA)>>>", "", pizarra, flags=re.I).strip()
        pizarra_clean, _ = strip_internal_cues(pizarra or voz)
        return voz, pizarra_clean
    if m_piz:
        pizarra = m_piz.group(1).strip()
        outside = (text[:m_piz.start()] + "\n" + text[m_piz.end():]).strip()
        pizarra_clean, _ = strip_internal_cues(pizarra)
        return (outside or None), pizarra_clean
    # Limpiar etiquetas huérfanas y marcadores internos en respuestas de un solo canal
    cleaned = re.sub(r"<<<(?:VOZ|FIN_VOZ|PIZARRA|FIN_PIZARRA)>>>", "", text, flags=re.I).strip()
    cleaned_no_cues, _ = strip_internal_cues(cleaned)
    return None, cleaned_no_cues


def parse_synced_speech_segments(
    voz_text: str,
    steps: list[dict],
    *,
    max_chars: int = 380,
) -> list[dict]:
    """Asocia cada segmento de narración verbal con su tarjeta (`step_id`), ecuación (`highlight_eq_id`),
    líneas de código (`highlight_code_lines`) y pista expresiva (`expression_cue`) mediante cues explícitos
    `[[PASO:k]]` / `[[EQ:k]]` / `[[EXPR:intent|intensity|gaze]]` o correspondencia semántica progresiva."""
    if not voz_text or not steps:
        return []

    # Dividir respetando marcadores [[PASO:k]] / [[EQ:k]] / [[CODE:a-b]] / [[EXPR:...]]
    tokens = re.split(r"(\[\[(?:PASO|STEP|EQ|CODE|LAB|EXPR):[^\]]+\]\])", voz_text)
    cur_step_idx = 0
    cur_eq_idx: int | None = None
    cur_code_lines: list[int] = []
    cur_lab_focus = ""
    cur_expr_cue: dict | None = None
    raw_chunks: list[dict] = []

    for tok in tokens:
        if not tok:
            continue
        m = SYNC_CUE_RE.fullmatch(tok.strip())
        if m:
            kind = m.group(1).upper()
            val = m.group(2).strip()
            if kind in {"PASO", "STEP"}:
                num = re.search(r"\d+", val)
                if num:
                    cur_step_idx = max(0, min(len(steps) - 1, int(num.group(0)) - 1))
                    cur_eq_idx = None
                    cur_code_lines = []
            elif kind == "EQ":
                num = re.search(r"\d+", val)
                if num:
                    cur_eq_idx = max(0, int(num.group(0)) - 1)
            elif kind == "CODE":
                nums = [int(n) for n in re.findall(r"\d+", val)]
                if len(nums) == 1:
                    cur_code_lines = [nums[0]]
                elif len(nums) >= 2:
                    cur_code_lines = list(range(nums[0], min(nums[1], nums[0] + 25) + 1))
            elif kind == "LAB":
                cur_lab_focus = val
            elif kind == "EXPR":
                parts_e = [p.strip() for p in val.split("|")]
                intent = (parts_e[0] or "hablando").lower()
                try:
                    intensity = max(0.1, min(1.5, float(parts_e[1]))) if len(parts_e) > 1 and parts_e[1] else 0.75
                except ValueError:
                    intensity = 0.75
                gaze = (parts_e[2] if len(parts_e) > 2 else "") or ""
                cur_expr_cue = {"intent": intent, "intensity": intensity, "gaze_target": gaze}
            continue

        for seg in split_vocal_units(tok, max_chars=max_chars):
            if seg.strip():
                raw_chunks.append({
                    "text": seg.strip(),
                    "step_idx": cur_step_idx,
                    "eq_idx": cur_eq_idx,
                    "code_lines": list(cur_code_lines),
                    "lab_focus": cur_lab_focus,
                    "expression_cue": dict(cur_expr_cue) if cur_expr_cue else None,
                    "explicit_step": bool(SYNC_CUE_RE.search(voz_text)),
                })

    if not raw_chunks:
        return []

    # Si el modelo no incluyó marcadores [[PASO:k]], distribuir semánticamente sobre las tarjetas en orden
    has_explicit_steps = bool(re.search(r"\[\[(?:PASO|STEP):\d+\]\]", voz_text, re.I))
    total_chunks = len(raw_chunks)
    total_steps = len(steps)
    out: list[dict] = []
    for idx, ch in enumerate(raw_chunks):
        s_idx = ch["step_idx"] if has_explicit_steps else min(total_steps - 1, int((idx * total_steps) / max(1, total_chunks)))
        step = steps[s_idx]
        step_eqs = [p.get("eq_id") for p in step.get("parts", []) if p.get("block") and p.get("eq_id")]
        eq_id = ""
        if ch["eq_idx"] is not None:
            all_eqs = [p.get("eq_id") for st in steps for p in st.get("parts", []) if p.get("block") and p.get("eq_id")]
            if ch["eq_idx"] < len(all_eqs):
                eq_id = all_eqs[ch["eq_idx"]]
        elif step_eqs:
            eq_id = step_eqs[idx % len(step_eqs)]

        expr = ch.get("expression_cue")
        if not expr:
            gaze_default = "equation" if eq_id else ("lab" if ch["lab_focus"] else ("card" if total_steps > 0 and step.get("title") != "Conversación" else "front"))
            expr = {"intent": "concentracion" if eq_id else "hablando", "intensity": 0.68, "gaze_target": gaze_default}

        out.append({
            "id": step["id"],
            "step_id": step["id"],
            "step_index": s_idx,
            "spoken": ch["text"],
            "brief": ch["text"],
            "highlight_eq_id": eq_id,
            "highlight_code_lines": ch["code_lines"],
            "lab_focus": ch["lab_focus"],
            "expression_cue": expr,
            "warning": "",
        })
    return out


def split_blocks(text: str, final: bool):
    output = []
    close = None
    start = 0
    for m in MARKS.finditer(text):
        token = m.group()
        if close:
            if token == close:
                close = None
        elif token in PAIRS:
            close = PAIRS[token]
        elif token == "\n" or (token.isspace() and m.start() - start >= 55):
            part = text[start:m.start()].strip()
            if part:
                output.append(part)
            start = m.end()
    tail = text[start:]
    if final and not close and tail.strip():
        output.append(tail.strip())
        tail = ""
    return output, tail


def label_block(text):
    found = ROLE.match(text)
    if not found:
        return "paso", text
    label = found[1].lower()
    role = (
        "datos" if label.startswith(("datos", "hipótesis"))
        else "resultado" if label == "resultado"
        else "comprobacion" if label.startswith(("comp", "restric"))
        else "paso"
    )
    return role, text[found.end():] or text


def extract_viz_block(text: str) -> tuple[str, dict | None]:
    """Extrae y retira el bloque ```seraph-viz ... ``` del texto Markdown."""
    m = VIZ_BLOCK_RE.search(text)
    if not m:
        return text, None
    raw_json = m.group(1).strip()
    cleaned = (text[:m.start()] + text[m.end():]).strip()
    try:
        spec = json.loads(raw_json)
        if isinstance(spec, dict) and spec.get("engine"):
            return cleaned, spec
    except Exception:
        pass
    return cleaned, None


def _infer_card_role(title: str, body: str) -> str:
    low = (title + " " + body[:120]).lower()
    if any(k in low for k in ("planteamiento", "datos", "hipótesis", "postulado", "contexto", "modelo")):
        return "datos"
    if any(k in low for k in ("resultado", "solución", "conclusión", "parametrización final", "interpretación")):
        return "resultado"
    if any(k in low for k in ("comprobación", "verificación", "prueba", "ejemplo de uso", "salida")):
        return "comprobacion"
    return "paso"


def _clean_heading_title(raw: str) -> str:
    t = re.sub(r"^#{1,6}\s+", "", raw).strip()
    t = re.sub(r"\*\*([^*]+)\*\*", r"\1", t)
    return t.strip(" :—-")[:90]


def build_semantic_cards(markdown_text: str, *, needs_cards: bool, is_code: bool = False) -> list[dict]:
    """Agrupa un texto Markdown en tarjetas semánticas de conocimiento (nunca por frases sueltas).

    Reglas:
    - Si `needs_cards` es False (conversación cotidiana, filosófica, proyecto), retorna [].
    - Agrupa por encabezados `##` / `###` fuera de bloques de código cercados.
    - Si no hay encabezados, agrupa párrafos lógicos en 1 a 4 tarjetas coherentes.
    - Fusiona automáticamente fragmentos breves o conectores («O bien», «Por tanto») con su tarjeta vecina.
    """
    if not needs_cards:
        return []
    text = markdown_text.strip()
    if not text:
        return []

    lines = text.splitlines()
    sections: list[dict] = []
    cur_title = ""
    cur_lines: list[str] = []
    in_code = False

    def flush():
        nonlocal cur_title, cur_lines
        body = "\n".join(cur_lines).strip()
        if body or cur_title:
            sections.append({"title": cur_title, "content": body})
        cur_title = ""
        cur_lines = []

    for line in lines:
        stripped = line.strip()
        if stripped.startswith("```"):
            in_code = not in_code
            cur_lines.append(line)
            continue
        if not in_code and re.match(r"^#{2,3}\s+.+$", stripped):
            flush()
            cur_title = _clean_heading_title(stripped)
            continue
        cur_lines.append(line)
    flush()

    # Si no hubo encabezados ##/###, agrupar por párrafos respetando bloques de código y ecuaciones
    if len(sections) <= 1 and not sections[0]["title"]:
        raw_body = sections[0]["content"]
        # Si es código o texto corto/medio, 1 sola tarjeta limpia basta
        if is_code or len(raw_body) <= 950:
            title = "Implementación y explicación" if is_code else "Desarrollo"
            return [{"title": title, "role": "paso", "content": raw_body}]
        # Agrupar párrafos en unidades de ~550-900 caracteres sin partir bloques ``` o \[...\]
        paragraphs: list[str] = []
        buf: list[str] = []
        in_fence = False
        in_math_blk = False
        for line in raw_body.splitlines():
            st = line.strip()
            if st.startswith("```"):
                in_fence = not in_fence
            if r"\[" in st and r"\]" not in st:
                in_math_blk = True
            elif r"\]" in st:
                in_math_blk = False
            if not st and not in_fence and not in_math_blk:
                if buf:
                    paragraphs.append("\n".join(buf).strip())
                    buf = []
            else:
                buf.append(line)
        if buf:
            paragraphs.append("\n".join(buf).strip())

        grouped: list[str] = []
        acc = ""
        for p in paragraphs:
            if not acc:
                acc = p
            elif len(acc) + len(p) <= 780 or len(p) < 90:
                acc = acc + "\n\n" + p
            else:
                grouped.append(acc)
                acc = p
        if acc:
            grouped.append(acc)
        # Limitar a máximo 6 tarjetas para ejercicios habituales fusionando colas cortas
        while len(grouped) > 6:
            grouped[-2] = grouped[-2] + "\n\n" + grouped[-1]
            grouped.pop()
        return [
            {
                "title": f"Sección {idx}",
                "role": "datos" if idx == 1 else ("resultado" if idx == len(grouped) else "paso"),
                "content": body,
            }
            for idx, body in enumerate(grouped, start=1)
        ]

    # Fusionar secciones vacías, solo-título o micro-fragmentos ("O bien", etc.) con su vecina
    merged: list[dict] = []
    for sec in sections:
        body = sec["content"].strip()
        title = sec["title"].strip()
        if not body and not title:
            continue
        # Si una sección no tiene cuerpo (solo encabezado), combinarla con la siguiente en la próxima iteración
        if not body and title:
            merged.append({"title": title, "content": ""})
            continue
        if merged and not merged[-1]["content"]:
            merged[-1]["content"] = (f"**{title}**\n\n{body}" if title else body)
            continue
        # Si es un fragmento diminuto (<65 caracteres y sin bloque de código/ecuación), fusionar con la anterior
        has_rich = ("```" in body) or (r"\[" in body) or ("$$" in body)
        if merged and len(body) < 65 and not has_rich:
            prefix = f"\n\n**{title}**\n" if title else "\n\n"
            merged[-1]["content"] = (merged[-1]["content"] + prefix + body).strip()
            continue
        merged.append({"title": title or f"Sección {len(merged) + 1}", "content": body})

    # Limpiar posibles tarjetas remanentes sin cuerpo
    final_cards = []
    for idx, sec in enumerate(merged, start=1):
        content = sec["content"].strip()
        if not content:
            continue
        title = sec["title"] or f"Sección {idx}"
        final_cards.append({
            "title": title,
            "role": _infer_card_role(title, content),
            "content": content,
        })
    return final_cards


def _normalize_vocal_orthography(text: str) -> str:
    """Normaliza NFC y elimina guiones suaves/de salto de línea que fragmentan palabras en ES/EN/FR."""
    s = unicodedata.normalize("NFC", text or "")
    s = s.replace("\u00ad", "").replace("\u200b", "").replace("\ufeff", "")
    # Unir palabras partidas por guion al final de línea ("defin-\ní" -> "definí", "dial-\néctico" -> "dialéctico")
    s = re.sub(r"([A-Za-zÀ-ÖØ-öø-ÿ])-\s*[\r\n]+\s*([a-zà-öø-ÿ])", r"\1\2", s)
    return re.sub(r"\s+", " ", s).strip()


def extract_complete_vocal_prefix(buf: str, *, min_chars: int = 180) -> tuple[str, str]:
    """Extrae únicamente un prefijo lingüístico COMPLETO de un buffer de streaming LLM.

    Causa raíz corregida (Sección 2):
    Antes, al detectar `\\n\\n` dentro de `speech_buf`, se vaciaba TODO el buffer incluso si el
    chunk del modelo contenía el inicio de la palabra siguiente (`"...\\n\\ndial"` + `"éctico"`).
    Ahora SOLO se extrae hasta la frontera exacta (último `\\n\\n` o último `[.!?]\\s+`),
    conservando siempre el resto intacto en `tail` hasta completar la palabra y la oración.
    """
    if not buf:
        return "", ""
    # 1. Preferir frontera exacta de párrafo (`\n\n`): devolver todo ANTES del último `\n\n`,
    #    manteniendo intacto en `tail` cualquier inicio de palabra/frase posterior.
    para_matches = list(re.finditer(r"\r?\n\s*\r?\n", buf))
    if para_matches:
        last_para = para_matches[-1]
        prefix = buf[:last_para.start()].strip()
        tail = buf[last_para.end():]
        if prefix:
            return prefix, tail

    # 2. Si superamos el umbral mínimo, cortar ÚNICAMENTE tras fin de oración completo
    #    seguido de espacio/salto de línea (nunca en mitad de palabra, abreviatura ni decimales 3.14).
    if len(buf) >= min_chars:
        sent_matches = [
            m for m in re.finditer(r"(?<!\d)[.!?](?:[\"'»)\]]*)\s+", buf)
            if not re.search(r"\b(?:Dr|Dra|Sr|Sra|Prof|Prog|Fig|Ref|ej|p\. ej|etc|vs|aprox|min|seg|obs|cat|vol|no)\.$", buf[:m.start() + 1], re.I)
        ]
        if sent_matches:
            last_sent = sent_matches[-1]
            prefix = buf[:last_sent.end()].strip()
            tail = buf[last_sent.end():]
            if len(prefix) >= 40:
                return prefix, tail

    return "", buf


def verify_vocal_integrity(original_text: str, units: list[str]) -> bool:
    """Comprueba que la concatenación de unidades vocales conserve exactamente las mismas palabras sin partir ninguna."""
    norm_orig = _normalize_vocal_orthography(original_text)
    norm_joined = _normalize_vocal_orthography(" ".join(units))
    return norm_orig == norm_joined and norm_orig.split() == norm_joined.split()


def split_vocal_units(speech_text: str, *, max_chars: int = 380) -> list[str]:
    """Segmentación VOCAL única e independiente de la pantalla y de los subtítulos visuales.

    Garantías estrictas (Secciones 2-5):
    - Divide únicamente por unidades lingüísticas completas (oraciones, cláusulas o espacios entre palabras).
    - JAMÁS corta una palabra, carácter acentuado (ES/EN/FR), secuencia Unicode ni expresión verbalizada.
    - Nunca usa límites visuales (ancho de pantalla, líneas de subtítulo o tamaño de fuente).
    """
    clean = _normalize_vocal_orthography(speech_text)
    if not clean:
        return []
    # Dividir por fronteras de oración reales (. ! ?) sin partir decimales, coordenadas ni abreviaturas comunes
    raw_sentences = re.split(
        r"(?<!\bDr)(?<!\bProg)(?<!\bFig)(?<!\bRef)(?<!\bej)(?<!\bvs)(?<!\betc)(?<!\d)(?<=[.!?])\s+(?=[A-ZÀ-ÖØ-Þ¿¡0-9«\"'(])",
        clean,
    )
    units: list[str] = []
    current = ""

    def _split_long_sentence_on_word_boundary(sentence: str, limit: int) -> list[str]:
        parts: list[str] = []
        rem = sentence.strip()
        while len(rem) > limit:
            # 1) Preferir puntuación natural de cláusula antes del límite
            cut = -1
            for sep in ("; ", ": ", ", ", " — ", " - "):
                idx = rem.rfind(sep, max(40, limit // 3), limit)
                if idx > cut:
                    cut = idx + len(sep)
            # 2) Si no hay puntuación, cortar en el último espacio ANTES del límite (nunca dentro de una palabra)
            if cut < 0:
                sp = rem.rfind(" ", 1, limit + 1)
                if sp > 0:
                    cut = sp
            # 3) Si una sola palabra supera el límite, buscar el primer espacio DESPUÉS del límite (no partirla jamás)
            if cut < 0:
                sp_after = rem.find(" ", limit)
                if sp_after > 0:
                    cut = sp_after
                else:
                    break
            piece = rem[:cut].strip()
            if piece:
                parts.append(piece)
            rem = rem[cut:].strip()
        if rem:
            parts.append(rem)
        return parts

    for sent in raw_sentences:
        s = sent.strip()
        if not s:
            continue
        if len(s) > max_chars:
            if current:
                units.append(current)
                current = ""
            units.extend(_split_long_sentence_on_word_boundary(s, max_chars))
            continue
        if not current:
            current = s
        elif len(current) + 1 + len(s) <= max_chars:
            current = current + " " + s
        else:
            units.append(current)
            current = s
    if current:
        units.append(current)
    return units


def split_speech_segments(speech_text: str, *, max_chars: int = 380) -> list[str]:
    """Alias compatible hacia `split_vocal_units` (nunca fragmenta palabras)."""
    return split_vocal_units(speech_text, max_chars=max_chars)
