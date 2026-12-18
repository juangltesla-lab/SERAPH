"""Draft text separately from choosing an action, file and revision."""
import re
import json

from ..cognitive.grounded_requests import fold


def _goal_count(q):
    numbers = "cero uno dos tres cuatro cinco seis siete ocho nueve diez".split()
    match = re.search(r"\b(\d+|" + "|".join(numbers[1:]) + r")\s+objetivos?\b", q)
    if match:
        return int(match[1]) if match[1].isdigit() else numbers.index(match[1])
    return 1 if "objetivo" in q else 0


def _clean_goals(raw):
    if isinstance(raw, str):
        raw = raw.splitlines()
    clean = {}
    for item in raw if isinstance(raw, list) else []:
        if isinstance(item, dict):
            item = item.get("objetivo") or item.get("texto")
        if not isinstance(item, str):
            continue
        item = re.sub(r"^\s*(?:[-*•]|\d+[.)])\s*", "", item).strip()
        if item and item not in ("...", "…"):
            clean.setdefault(fold(item).rstrip("."), item)
    return list(clean.values())


def _optical_model(q):
    """Offline derivation from the two-arm intensity law, only for supported sensors."""
    if not re.search(r"\bmach[ -]zehnder\b", q) or not re.search(r"sensor|medir|detec|deforma|temperatura", q):
        return None
    if re.search(r"\b(?:cuantic\w*|no lineal|biosensor|polarizacion|modulador|espectrometr\w*)\b", q):
        return None
    # Write sensitivities symbolically. No invented optical powers or performance targets.
    variable, symbol, delta = "diferencia de camino óptico", "D", "1"
    if re.search(r"deformacion|tension mecanica|estiramiento", q):
        variable, symbol, delta = "deformación mecánica", r"\varepsilon", r"L(n+\partial n/\partial\varepsilon)"
    elif "temperatura" in q:
        variable, symbol, delta = "temperatura", "T", r"L(\partial n/\partial T+n\alpha)"
    topic = "Sensores ópticos con interferómetros de Mach-Zehnder"
    if symbol != "D":
        topic += " para medir " + variable
    body = (
        "### Fundamentos físicos\n\n"
        "En un Mach-Zehnder, la luz se divide entre una rama de medida y una de referencia. "
        "Al recombinarse, la diferencia de camino óptico $D=n_1L_1-n_2L_2$ determina el desfase "
        r"$\phi=2\pi D/\lambda+\phi_0$. Para luz coherente, polarizaciones alineadas y potencias "
        r"constantes en el puerto observado, $I=I_1+I_2+2\sqrt{I_1 I_2}\cos\phi$."
        "\n\n### Sensibilidad local\n\n"
        f"Para medir {variable} con referencia fija y longitud de onda constante, "
        rf"$dI/d{symbol}=-(4\pi/\lambda)\sqrt{{I_1 I_2}}\sin\phi\,dD/d{symbol}$, "
        rf"con $dD/d{symbol}={delta}$ en primera aproximación. "
        + ("Aquí $L$ es la longitud inicial del tramo sensible y $n$ su índice efectivo. " if symbol != "D" else "")
        + (r"$\alpha$ es el coeficiente de expansión lineal. " if symbol == "T" else "")
        + "La pendiente es máxima en valor absoluto en cuadratura. Una sola lectura de intensidad "
          "no determina la fase de forma única fuera del intervalo calibrado."
    )
    return {"titulo":topic, "texto":body, "objetivos":[
        f"Calibrar la relación entre {variable} y desfase con una referencia independiente.",
        "Medir la pendiente de intensidad en cuadratura y contrastarla con la sensibilidad calculada.",
        "Cuantificar la incertidumbre y la deriva mediante mediciones repetidas con entrada constante.",
        "Delimitar el intervalo de medida sin ambigüedad mediante un barrido de fase.",
        "Comparar la visibilidad de las franjas para distintos balances de potencia entre las ramas."],
        "conceptos":[]}


async def _draft_fields(request, existing, local_only):
    from ..cognitive.semantic_planner import _call_gemini_structured_json, _extract_json_object, StructuredUnavailable
    from ..cognitive.local_reasoning import local_json
    count = 0 if existing else _goal_count(fold(request))
    minimum = count or (0 if existing else 3)
    schema = {"type":"object", "properties":{
        "titulo":{"type":"string"}, "texto":{"type":"string"},
        "objetivos":{"type":"array","items":{"type":"string"}},
        "conceptos":{"type":"array","items":{"type":"string"}}},
        "required":["texto"] if existing else ["titulo","texto","objetivos"]}
    basis = _optical_model(fold(request)) if not existing else None
    task = ("Redacta únicamente la sección nueva de " + existing if existing else
            f"Propón un título concreto, fundamentos físicos y {minimum} objetivos distintos en infinitivo.")
    prompt = (task + " JSON en español. texto contiene solo el desarrollo, sin enumerar los objetivos. "
        "Sin rutas, enlaces, órdenes ni cifras inventadas. conceptos incluye solo vínculos solicitados. "
        'Formato {"titulo":"...","texto":"...","objetivos":["..."],"conceptos":[]}. '
        "Máximo 150 palabras. Solicitud:\n" + request)
    draft, provider_down = {}, local_only
    if not provider_down:
        try:
            raw = await _call_gemini_structured_json(prompt, timeout_s=6, schema=schema, report_failure=True)
            draft = _extract_json_object(raw) or {}
        except StructuredUnavailable:
            provider_down = True
    def valid_field(key):
        value = draft.get(key)
        if key == "conceptos":
            return isinstance(value, list) and all(isinstance(v, str) for v in value)
        return isinstance(value, str) and len(value.strip()) >= (45 if key == "texto" else 1)

    def complete():
        return (valid_field("texto") and (existing or valid_field("titulo"))
                and len(_clean_goals(draft.get("objetivos"))) >= count)

    if not complete() and not provider_down:
        partial = {k:draft[k] for k in schema["properties"] if k in draft}
        try:
            repair = _extract_json_object(await _call_gemini_structured_json(
                prompt + "\nRepara el JSON incompleto. Conserva lo válido y completa los campos faltantes. "
                + json.dumps(partial, ensure_ascii=False)[:2200], timeout_s=5, schema=schema, report_failure=True)) or {}
            for key in ("texto", "titulo", "conceptos"):
                if not valid_field(key):
                    draft[key] = repair.get(key)
            draft["objetivos"] = _clean_goals(draft.get("objetivos")) + _clean_goals(repair.get("objetivos"))
        except StructuredUnavailable:
            provider_down = True
    if not complete():
        # Never overwrite a valid section or throw away a usable objective.
        extra = basis or (_extract_json_object(await local_json(prompt, tokens=340, timeout=56, schema=schema)) or {})
        for key in ("texto","titulo","conceptos"):
            if not valid_field(key):
                draft[key] = extra.get(key)
        draft["objetivos"] = _clean_goals(draft.get("objetivos")) + _clean_goals(extra.get("objetivos"))
        if not draft.get("texto") and provider_down:
            raise ValueError("No obtuve un borrador del proveedor ni del modelo local. Conservo la solicitud.")
    if not valid_field("texto") or (not existing and not valid_field("titulo")):
        raise ValueError("No recibí un borrador completo. Conservé los documentos sin cambios.")
    draft["objetivos"] = _clean_goals(draft.get("objetivos"))[:count or None]
    return draft


def title_matches(rows, query, *, projects=False):
    def tokens(value):
        return re.findall(r"[a-z0-9]+", fold(value))

    wanted = tokens(query)
    if not wanted:
        return []
    matches = [r for r in rows if set(wanted) <= set(tokens(r["title"]))]
    if projects:
        matches = [r for r in matches if r["rel_path"].startswith("05_Research/") or r.get("entity_type") == "research-project"]
    return [r for r in matches if tokens(r["title"]) == wanted] or matches


async def research_draft(request, *, existing="", model="", local_only=False):
    q = fold(request)
    if model == "single_slit" and not existing:
        return ("Difracción de Fraunhofer por una rendija",
                "### Modelo de campo lejano\n\nPara una rendija de ancho $a$ iluminada uniformemente "
                "con longitud de onda $\\lambda$, a distancia $L$ de la pantalla, "
                "$I(y)/I_0=(\\sin\\beta/\\beta)^2$, donde "
                "$\\beta=\\pi a\\sin(\\arctan(y/L))/\\lambda$. En el centro se toma el límite unitario.\n\n"
                "### Conclusiones del modelo\n\nLa amplitud es proporcional a la transformada de Fourier "
                "de la apertura rectangular. El primer mínimo cumple $a\\sin\\theta=\\lambda$. "
                "Para ángulos pequeños el ancho del máximo central es aproximadamente $2L\\lambda/a$. "
                "Aumentar el ancho de la rendija lo estrecha. Son predicciones del modelo.",
                ["Fourier"] if "fourier" in q else [])
    obj = await _draft_fields(request, existing, local_only)
    topic = str(obj.get("titulo") or "").strip()
    body = str(obj.get("texto") or "").strip()
    goals = obj.get("objetivos") or []
    links = obj.get("conceptos") or []
    if not isinstance(goals, list) or not isinstance(links, list):
        raise ValueError("No se pudo validar la estructura del borrador.")
    goals = list(dict.fromkeys(x.strip() for x in goals if isinstance(x, str) and x.strip()))
    if not existing and len(goals) < _goal_count(q):
        raise ValueError("Faltan objetivos en el borrador. No se creó un proyecto incompleto.")
    if len(body) < 45 or (not existing and (not topic or len(topic) > 145 or re.search(r"[\n/\\]", topic))):
        raise ValueError("No recibí un borrador completo. Conservé los documentos sin cambios.")
    if goals and not existing:
        body += "\n\n### Objetivos\n\n" + "\n".join(f"{i}. {x}" for i, x in enumerate(goals, 1))
    if re.search(r"\[\[|\]\(|<\w|obsidian://", body + topic, re.I):
        raise ValueError("El borrador contiene enlaces o código sin verificar.")
    requested_links = [x for x in links if isinstance(x, str) and fold(x) in q and x.strip()][:6]
    if re.search(r"vincul|enla[cz]|relacion|conect", q):
        for term in ("interferencia", "coherencia óptica", "Fourier"):
            if fold(term) in q and not any(fold(term) in fold(x) for x in requested_links):
                requested_links.append(term)
    return topic, body, requested_links


async def apply_draft(engine, args, ctx, *, append):
    from ..cognitive.semantic_planner import normalize_stt_concepts
    request = args["draft_from_request"]
    pending = getattr(ctx.get("executive_state"), "pending_research", None) or {}
    resuming = (args.get("resume_pending") and request == pending.get("request")
                and args.get("domain") == pending.get("domain") and
                re.search(r"\b(?:anot|guard|registr|escrib|reintenta)\w*", fold(ctx.get("user_text",""))))
    if not ctx.get("active_goal") or not request or (not resuming and request != normalize_stt_concepts(ctx.get("user_text", "").strip())):
        raise ValueError("La solicitud cambió durante la planificación.")
    current = engine.read_note(args["note_id"])["note"] if append else {}
    if append and not current["rel_path"].startswith("05_Research/"):
        raise ValueError("El destino no es un proyecto de investigación.")
    topic, body, concepts = await research_draft(
        request, existing=current.get("title", ""), model=args.get("model", ""),
        local_only=bool(getattr(ctx.get("session"), "privacy_local_only", False)))
    rows = engine.indexer.title_catalog()
    links, unresolved = [], []
    for concept in concepts:
        found = [r for r in title_matches(rows, concept) if r["note_id"] != current.get("note_id")]
        if len(found) == 1:
            r = found[0]
            links.append(f"[[{r['rel_path'].removesuffix('.md')}|{r['title']}]]")
        else:
            unresolved.append(concept)
    if links:
        body += "\n\n### Conexiones\n\n" + "\n".join("- " + x for x in links)
    if append:
        result = current if body in current["body"] else engine.update_note(
            current["note_id"], {"append": body}, expected_revision=current["revision"], actor="seraph")
    else:
        # A rephrased title can have a different slug. Avoid duplicating a similarly named project.
        def significant(title):
            return set(re.findall(r"[a-z0-9]{4,}", fold(title))) - {"para", "investigacion", "sobre", "mediante"}
        wanted = significant(topic)
        similar = [r for r in rows if r["rel_path"].endswith("/Overview.md")
                   and r["rel_path"].startswith("05_Research/")
                   and len(wanted & significant(r["title"])) >= max(4, len(wanted)*0.75)]
        if len(similar) > 1:
            raise ValueError("Hay varios proyectos similares. Necesito el título para evitar duplicados.")
        result = (dict(similar[0], already_exists=True) if similar else
                  engine.create_research_line(topic, domain=args["domain"], description=body, actor="seraph"))
    note = engine.read_note(result["note_id"])["note"]
    _, text, _ = engine.vault_io.read_text(note["rel_path"])
    saved = body in text and body in note["body"]
    if not saved and not result.get("already_exists"):
        raise ValueError("No se pudo verificar el contenido en disco y en el índice. Revisa el proyecto antes de reintentar.")
    summary = (("Sección verificada" if append else "Proyecto verificado") if saved else
               "El proyecto ya existía. Conservé su contenido anterior sin añadir el borrador")
    summary += f" en «{note['title']}»."
    if unresolved:
        summary += " Sin coincidencia única para vincular " + ", ".join(unresolved) + "."
    data = {k: note[k] for k in ("note_id", "title", "rel_path", "revision", "domain")}
    data.update(ok=True, indexed=True, file_exists_on_disk=True, content_verified=saved, missing_links=unresolved)
    return data, summary
