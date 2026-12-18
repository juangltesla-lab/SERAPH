"""Compose explicit targets before attempting to resolve elliptical commands."""
import re
import unicodedata


def fold(text):
    text = "".join(c for c in unicodedata.normalize("NFD", text.lower()) if not unicodedata.combining(c))
    return re.sub(r"\s+", " ", text).strip()


def model_for(text):
    q = fold(text)
    if re.search(r"\b(?:fraunhofer|difraccion)\b", q) and re.search(r"\b(?:rendija|ranura)\b", q):
        if not re.search(r"\b(?:doble|dos|varias|multiples)\s+(?:rendijas?|ranuras?)", q):
            return "single_slit"
    if re.search(r"\bchirp\b|frecuencia.{0,60}(?:cuadratic|linealmente)|(?:modulacion|barrido).{0,25}cuadratic", q):
        return "chirp"
    if re.search(r"\b(?:fourier|fft|espectro|transformada)\b", q) and re.search(r"\bgaussian[oa]s?\b", q):
        return "fourier_generative"
    return ""


def mentions_document(text, state):
    q = fold(text)
    return bool(re.search(r"\b(?:abr[aeoi]\w*|muestra\w*|mostra\w*|busca\w*|guardamos|vistazo)\b", q)
                or (state._recent_domain == "archive" and re.search(r"\bahora\b.{1,70}\btambien\b", q)))


def lookup_topic(text):
    """Personal information retrieval is independent of opening a document."""
    query = fold(text)
    if not re.search(r"\b(?:consult\w*|localiz\w*|busc\w*|averigu\w*|revis\w*|encontr\w*|cuales|tengo|tenemos|hay)\b",query):
        return ""
    # Strip the negative layout instruction before checking for other requested effects.
    query = re.sub(r"\bsin (?:necesidad de )?(?:abrir|mostrar|modificar)\w*\b", "",query)
    if re.search(r"\b(?:no|nunca|abre\w*|abrir\w*|muestra\w*|modific\w*|actualiz\w*|redact\w*|escrib\w*|crea\w*|simul\w*|guardame|anade\w*|luego|despues)\b",query):
        return ""
    match = re.search(r"\b(?:mis|nuestros|nuestras|los|las)\s+(?:apuntes|notas|documentos|investigaciones|proyectos)\s+"
                      r"(?:acerca de|sobre|de|relacionados? con)\s+(.+)", query)
    if not match:
        return ""
    topic = re.split(r"[?.!;,]|\s+en (?:mi archivo|mi boveda|obsidian|neural archive)\b", match[1])[0].strip()
    return topic if topic and " y " not in topic else ""


def window_pair(q):
    """Resolve the two applications independently of the requested layout."""
    if re.search(r"\b(?:nunca|no|sin)\s+(?:que |lo |la )?(?:abr|pon|acom|colo|muev|quier)", q):
        return None
    layout = re.search(r"\b(?:al lado|junt[oa]s? (?:a|en|con)|lado a lado|a la (?:derecha|izquierda)|"
                       r"en paralelo|(?:divide|comparte|reparte|mitad).{0,22}pantalla|en la otra mitad)\b", q)
    launch = re.search(r"\b(?:abr(?:e\w*|ir\w*)|inicia\w*|lanza\w*|pon\w*|coloca\w*|acomoda\w*|organiza\w*|situ[aá]\w*)\b", q)
    if not layout or not launch:
        return None
    apps = [("notepad", r"\b(?:bloc?k? de notas?|notepad|blog de notas?)\b"),
            ("obsidian", r"\bobsidian\b"), ("vscode", r"\b(?:vs ?code|visual studio code)\b"),
            ("matlab", r"\bmatlab\b"), ("seraph", r"\b(?:tu (?:ventana|interfaz)|seraph)\b")]
    matches = sorted((m.start(), key) for key, pat in apps if (m := re.search(pat, q)))
    active = [key for _, key in matches if key != "seraph"]
    if not active or len(active) > 2 or (len(active) == 1 and min(pos for pos, key in matches if key != "seraph") >= layout.start()):
        return None
    target, other = active[0], active[1] if len(active) > 1 else "seraph"
    left, right = (target, other) if "izquierda" in q else (other, target)
    return target, left, right


def archive_followup(q, state):
    """A request to see an unsuccessful write must not resolve to a stale scene."""
    if not state or not (getattr(state, "pending_research", None) or state._recent_domain == "archive"):
        return False
    if re.search(r"\b(?:laboratorio|simulacion|grafica|particula|escena|ventana|superficie|aplicacion|carpeta|programa)\b", q):
        return False
    return bool(re.search(r"\b(?:no (?:la|lo) veo|abr(?:e|i|ir)(?:lo|la)|muestramel[oa]|"
                          r"(?:lo|la) puedes (?:abrir|mostrar)|no (?:se )?(?:abrio|aparece)|reintenta\w*)\b", q))


def mentioned_title(q, rows):
    """Use contiguous fragments of real titles, with later corrections taking precedence."""
    from difflib import SequenceMatcher
    stop = set("sobre para investigacion proyecto archivo nota neural archive seraph de del la en el y".split())
    q = re.sub(r"\bsuperficies electromagneticas\b", "metasuperficies electromagneticas", q)
    words = re.findall(r"[a-z0-9]+", re.split(r"\b(?:sino|mejor|disculpa|ahora)\b", q)[-1])
    hits = []
    for row in rows:
        title = re.findall(r"[a-z0-9]+", fold(row["title"]))
        if not (set(title) & set(words)) - stop:
            continue
        for i, j, n in SequenceMatcher(None, words, title, autojunk=False).get_matching_blocks():
            part = words[i:i+n]
            while part and part[-1] in stop:
                part.pop()
            if part and (len(set(part) - stop) >= 2 or part == title or (len(part[0]) >= 7 and j == 0 and part[0] not in stop)):
                hits.append((len(part), i, " ".join(part)))
    return max(hits)[2] if hits else ""


def reconcile_effects(text, actions, state, allowed):
    """Hydrate missing prerequisites and reconcile stale LLM arguments with live artifacts."""
    from .semantic_planner import normalize_stt_concepts
    q = fold(text)
    active = state.canonical_lab_artifact or state.active_simulation or {}
    names = [a["tool_name"] for a in actions]
    topic = lookup_topic(text)
    if topic and (not allowed or "archive.search" in allowed):
        # The subject of an explicit lookup comes from the request. A model may
        # echo a placeholder, invent a filter, or offer to open a result as well.
        return [{"tool_name":"archive.search", "title":"Consultar los documentos solicitados",
                 "args":{"query":topic, "limit":8}}]
    pair = window_pair(q)
    if pair and "os.launch_app" in names and "os.arrange_side_by_side" not in names:
        if allowed and "os.arrange_side_by_side" not in allowed:
            return None
        launch = actions[names.index("os.launch_app")]
        launch["action_id"] = launch.get("action_id") or "launch"
        actions.append({"tool_name":"os.arrange_side_by_side", "title":"Distribuir las ventanas",
                        "depends_on":[launch["action_id"]], "args":{"left_target":pair[1],"right_target":pair[2]}})
    for act in actions:
        name, args = act["tool_name"], act.setdefault("args", {})
        if name == "archive.create_research_line" and re.search(r"objetivo|fundamento|hipotesis", q):
            act["args"] = {"draft_from_request":normalize_stt_concepts(text),
                           "domain":args.get("domain") or ("photonics" if re.search("foton|photon|optic",q) else "research")}
            act["timeout_s"] = 75
        if name == "simulation.update_parameters" and active and "simulation.create" not in names:
            if active.get("renderer") == "webgl_3d":
                if re.search(r"\b(?:particula|movil|marcador)\b", q) and (not allowed or "scene.add_particle" in allowed):
                    act["tool_name"] = "scene.add_particle"
                    act["args"] = {"ensure_visible":True, "scene_id":active.get("scene_id"),
                                   "expected_revision":active.get("revision")}
                else:
                    return None
            else:
                args["simulation_id"] = active.get("simulation_id") or active.get("scene_id")
                args["expected_revision"] = active.get("revision")
        if name == "sci3d.generate_parametric_surface" and "enneper" in q and (not allowed or "sci3d.generate_scientific_scene" in allowed):
            act["tool_name"] = "sci3d.generate_scientific_scene"
            act["args"] = {"prompt":normalize_stt_concepts(text)}
        if name.startswith(("runtime.", "simulation.", "sci3d.", "scene.")) and archive_followup(q, state):
            return None
    return actions


def control_operations(q, active):
    """Resolve edits from the live labels, including controls unknown at build time."""
    controls = [c for c in active.get("controls", []) if c.get("key")]
    if not controls or active.get("renderer") != "svg_2d":
        return []
    if re.search(r"\b(?:no|sin|como|por que|simula\w*|crea\w*|nueva|grafica|proyecto|obsidian|genera\w*|progresiv\w*)\b", q):
        return []
    # Every clause needs a unique, compatible control. Otherwise let the
    # semantic planner resolve the entire request with the full contract.
    factor = {"duplica":"double","triplica":"multiply","mitad":"halve"}
    value_words = "cero uno dos tres cuatro cinco seis siete ocho nueve diez".split()
    ops = []
    for clause in re.split(r"\s+(?:y|luego|despues)\s+|[,;]\s+", q):
        if not clause.strip() or clause.strip() in {"por favor","porfa","ahora"}:
            continue
        verb = re.search(r"\b(duplica|triplica|mitad|ajusta|cambia|deja|fija|pon|lleva|sube|baja|incrementa|aumenta|reduce|disminuye)\b",clause)
        if not verb:
            return []
        matches = []
        for ctrl in controls:
            label = re.sub(r"\([^)]*\)", "", fold(ctrl.get("label") or "")).strip()
            tags = {w for w in label.split() if len(w)>2}
            key = fold(ctrl["key"])
            if ((tags and tags.issubset(set(re.findall(r"\w+",clause)))) or
                (len(key)>1 and re.search(r"\b"+re.escape(key)+r"\b",clause))):
                matches.append(ctrl)
        if len(matches) != 1:
            return []
        ctrl = matches[0]
        op = "halve" if "mitad" in clause else factor.get(verb[1], "set")
        values = re.findall(r"(?<![\w.])(-?\d+(?:[.,]\d+)?|"+"|".join(value_words)+r")\b",clause)
        if op != "set":
            if values:
                return []
            ops.append(dict(op=op,param=ctrl["key"],value=3 if op=="multiply" else None))
            continue
        if len(values) != 1 or "%" in clause:
            return []
        magnitude = values[0]
        unit = re.search(r"\b(hz|khz|mhz|s|ms|m|cm|nm|mm|µm|segundos?|metros?|hercios?)\b",clause)
        if unit and not str(ctrl.get("unit","")).lower() == re.sub(r"segundos?", "s", re.sub(r"metros?", "m", re.sub(r"hercios?", "hz",unit[1]))):
            return []
        if re.search(r"\b(?:en|por)\s+"+re.escape(magnitude)+r"\b",clause):
            if verb[1] in {"sube","incrementa","aumenta"}:
                op = "increment"
            if verb[1] in {"baja","reduce","disminuye"}:
                op = "decrement"
        elif verb[1] in {"sube","baja","aumenta","incrementa","reduce","disminuye"} and not re.search(r"\b(?:a|hasta)\s+"+re.escape(magnitude),clause):
            return []
        value = value_words.index(magnitude) if magnitude in value_words else float(magnitude.replace(",","."))
        ops.append(dict(op=op,param=ctrl["key"],value=value))
    return ops


def compose(q, raw, state, *, nested=False):
    """Return intent + dependency graph. Never infer a write from a bare topic."""
    steps = []

    def step(name, title, args, *, bind=False):
        if name == "archive.open_note":
            args["require_visible"] = True
        prev = steps[-1]["action_id"] if steps else ""
        steps.append(dict(action_id=f"s{len(steps)+1}", title=title, tool_name=name,
                          args=args, max_retries=0, depends_on=[prev] if prev else [],
                          timeout_s=75 if args.get("draft_from_request") else 15,
                          from_step=prev if bind else ""))

    if re.search(r"\b(?:no|nunca)\s+(?:(?:quiero|necesito)\s+que\s+)?(?:abr|ejecut|crees|generes|modifi|guardes|registr|anad|simul)", q):
        return None
    topic = lookup_topic(raw)
    if topic:
        step("archive.search", "Localizar los documentos solicitados", {"query":topic, "limit":8})
        return "archive_search", steps
    if not nested:
        parts = re.split(r"\s*(?:[,;.]\s*|\s+)(?:y\s+)?(?:luego|despu[eé]s|a continuaci[oó]n|finalmente)\s*[, ]\s*", raw, flags=re.I)
        if len(parts)>1 and all(parts):
            plans = [compose(fold(p),p,state,nested=True) for p in parts]
            if all(plans) and all(i in {"lab_build_simulation","windows_control","archive_open_document"} for i,_ in plans):
                # Only concatenate self-contained tasks. Pronouns, dependent
                # edits and writes must be resolved against actual tool outputs.
                if not any(a["tool_name"]=="archive.open_note" and not a.get("from_step") for _,seq in plans for a in seq):
                    for _, seq in plans:
                        for action in seq:
                            step(action["tool_name"],action["title"],action["args"],bind=bool(action.get("from_step")))
                    return "compound_workflow", steps
    pair = window_pair(q)
    if pair:
        target, left, right = pair
        step("os.launch_app", "Abrir la aplicación", {"app_name": target})
        step("os.arrange_side_by_side", "Colocar ambas ventanas", {"left_target": left, "right_target": right})
        return "windows_control", steps

    active = (state.canonical_lab_artifact or state.active_simulation or {}) if state else {}
    if active.get("scientific_kind"):
        active = dict(active, kind=active["scientific_kind"])
    project = state.active_project if state else None
    last = state.last_entity if state else None
    wants_visual = re.search(r"\b(?:visualiz\w+|quiero ver|verlo|genera\w*|muestra\w*|mostra\w*|representa\w*|simula\w*|laboratorio|grafica\w*|dibuja\w*|ejecut\w*|constru\w*|animacion|coloca)\b", q)
    create = re.search(r"\b(?:crea(?:r|me)?|estructura\w*|organiza\w*|registra\w*|guarda\w*|inicia\w*|anade\w*)\b.{0,110}\b(?:investigacion(?:es)?|proyecto)\b", q)
    present = re.search(r"\b(?:abr[aei]\w*|muestra\w*|mostra\w*|dejame (?:viendo|abiert\w*)|echarle un vistazo|ver (?:la|el) (?:nota|documento))\b", q)
    model = model_for(q)
    if not create and re.search(r"\b(?:derivada|deriva|diferencia)\b",q) and "concav" in q:
        math = re.search(r"\b(?:derivada de|deriva)\s+(.+?)(?:,?\s+y\s+|[;.])",q)
        if math and not re.search(r"\b(?:integral|obsidian|investigacion|otro|otra|tramos)\b",q):
            from .fast_router import spoken_spanish_to_expr
            expr = spoken_spanish_to_expr(math[1])
            if "x" in expr and re.fullmatch(r"(?:x|pi|sin|cos|tan|sqrt|log|exp|abs|[\d.+*/()\s-])+", expr):
                step("calculus.analyze_function","Calcular derivadas y concavidad",
                     {"expr":expr,"show_tangent":"tangente" in q,"animate_tangent":"anim" in q})
                return "lab_build_simulation", steps
    edits = control_operations(q,active)
    if edits and not create:
        step("simulation.update_parameters", "Aplicar los cambios a los controles visibles",
             {"operations":edits, "simulation_id":active.get("simulation_id"),"expected_revision":active.get("revision")})
        return "lab_modify_simulation", steps
    pending = getattr(state, "pending_research", None)
    followup = archive_followup(q, state)
    save_reference = bool(re.search(r"\b(?:anot\w+|guard\w+|registr\w+|escrib\w+)\b", q)
                          and re.search(r"\b(?:esto|eso|lo|la|mism[ao]|anterior|guardal[oa]|anotal[oa])\b", q)
                          and re.search(r"\b(?:obsidian|neural archive|fotonic[ao]|photonics|boveda)\b", q))
    if pending and not create and (save_reference or (followup and "reintenta" in q)):
        step("archive.create_research_line", "Retomar la investigación pendiente",
             {"resume_pending": True, "domain": pending["domain"], "draft_from_request": pending["request"]})
        if present or pending.get("show"):
            step("archive.open_note", "Mostrar la investigación", {}, bind=True)
        return "compound_workflow", steps
    if (followup and not create and not re.search(r"\b(?:grafo|cerebro|linea de tiempo|timeline|ophanim|brain)\b", q)
            and not mentioned_title(q, getattr(state, "title_catalog", ()))):
        if pending:
            step("archive.open_note", "Comprobar el proyecto pendiente", {"pending_only": True})
            return "archive_open_document", steps
        doc = next((d for d in (last, state.active_document, project) if d and d.get("note_id")), None)
        if doc:
            step("archive.open_note", "Mostrar el documento reciente", {"note_id":doc["note_id"]})
            return "archive_open_document", steps
    if (active.get("renderer") == "webgl_3d" and re.search(r"\b(?:particula|movil|marcador)\b", q)
            and re.search(r"\b(?:falta|no (?:veo|aparece|se ve|distingo|encuentro|sale)|donde esta|muestra\w*|agrega\w*|pon|anade\w*)\b", q)
            and not re.search(r"\b(?:otra|nueva|enneper|helicoide|mobius|klein|toroide|genera\w*|construye)\b", q)):
        step("scene.add_particle", "Localizar o añadir la partícula de la superficie",
             {"ensure_visible":True, "scene_id":active["scene_id"], "expected_revision":active.get("revision"),
              "motion_regime":"surface_constrained"})
        return "lab_diagnose_visibility", steps
    # Only choose a function if the user explicitly delegates the choice.
    if (re.search(r"\bfuncion\b", q) and re.search(r"\b(?:la que sea|la que quieras|cualquiera|elige tu)\b", q)
            and "inflexion" in q and "tangente" in q and "concav" in q
            and not re.search(r"=|\b(?:3d|superficie|campo|proyecto|obsidian|sin animar|no muestres|no quiero)\b", q)):
        step("calculus.analyze_function", "Analizar la curva y su tangente",
             {"expr": "x**2 * exp(-x**2)", "xmin": -3., "xmax": 3.,
              "show_tangent": True, "animate_tangent": bool(re.search(r"varios puntos|anim|deslizador", q))})
        return "lab_build_simulation", steps
    if (wants_visual or ("3d" in q or "tres dimensiones" in q) and "particula" in q) and re.search(r"\b(?:superficie|cinta|banda|helicoide|toroide)\b", q) and re.search(
        r"\b(?:enneper|helicoide|mobius|klein|toroide)\b", q
    ) and not re.search(r"\b(?:nudo|interseccion)\b", q):
        step("sci3d.generate_scientific_scene", "Construir la superficie en 3D", {"prompt": raw, "open_lab": True})
        return "lab_build_simulation", steps
    if wants_visual and model and (model != "fourier_generative" or not re.search(r"\b(?:ajusta|reduce|duplica|modifica|aumenta)\b", q)):
        args = {"prompt": raw, "kind": model}
        if model == "fourier_generative" and re.search(r"progresiv|reconstr\w* .{0,12}paso a paso|animacion", q):
            args["parameters"] = {"_sweep_from": 1, "_sweep_to": 24}
        step("simulation.create", "Calcular y mostrar el modelo", args)
        if not create:
            return "lab_build_simulation", steps

    if create and re.search(r"\b(?:fotonic[ao]|photonic[as]|neural archive|obsidian|mis investigaciones)\b", q) and (
        steps or re.search(r"\b(?:fundamentos|objetivos|hipotesis|ecuaciones)\b", q)
    ):
        domain = "photonics" if re.search(r"\b(?:fotonic[ao]|photonic[as]|optic[ao]s?)\b", q) else "research"
        step("archive.create_research_line", "Documentar la investigación",
             {"domain": domain, "draft_from_request": raw, "model": model if steps else ""})
        if present:
            step("archive.open_note", "Mostrar el documento creado", {}, bind=True)
        return "compound_workflow", steps

    if active.get("kind") == "fourier_generative" and not create and re.search(r"\b(?:componentes?|modos?|pulso|ancho|espectrales)\b", q):
        # Resolve multiple edits in utterance order against the current artifact.
        ops = []
        for match in re.finditer(r"\b(reduc\w*|baj\w*|aument\w*|sube|lleva\w*|pon\w*)\b[^.;\n]{0,58}?\b(?:a|hasta|en)\s+(cinco|cien|\d+)\b", q):
            if not re.search(r"componentes?|modos?|espectrales", q) or re.search(r"ancho|amplitud|centro", match[0]):
                continue
            value = int({"cinco": "5", "cien": "100"}.get(match[2], match[2]))
            sweep = re.search(r"progresiv|gradual|barrido", match[0])
            if sweep:
                start = ops[-1]["value"] if ops and "value" in ops[-1] else (active.get("parameters") or {}).get("K_modes")
                if start is None:
                    start = ((state.canonical_lab_artifact or {}).get("parameters") or {}).get("K_modes")
                if isinstance(start, (float, int)):
                    ops.append({"op":"sweep", "param":"K_modes", "from":start, "to":value})
            else:
                ops.append({"op":"set", "param":"K_modes", "value":value})
        scale = re.search(r"\b(duplica|reduce a la mitad)\w* .{0,20}ancho del (primer|segundo) pulso", q)
        if scale:
            ops.append({"op":"double" if scale[1] == "duplica" else "halve", "param":"sigma1" if scale[2] == "primer" else "sigma2"})
        if ops:
            step("simulation.update_parameters", "Aplicar cambios solicitados", {"operations":ops, "simulation_id":active.get("scene_id")})
            return "lab_modify_simulation", steps

    if active.get("kind") == "chirp":
        reverse = re.search(r"\binv(?:ert|iert|irs)\w*.{0,30}(?:tiempo|temporal|senal)", q)
        overlay = re.search(r"\bsuperpo\w+.{0,25}(?:ambas|senales|original)", q)
        if reverse or overlay:
            params = {"reverse": 1, "overlay": int(bool(overlay or re.search(r"compar|conserv|original|ambas", q)))}
            if re.search(r"reproduc|anima", q):
                params["play"] = 1
            step("simulation.update_parameters", "Invertir la señal temporal", {"parameters": params, "simulation_id": active.get("simulation_id") or active.get("scene_id")})
            return "lab_modify_simulation", steps

    if (active.get("kind") in {"chirp", "single_slit", "fourier_generative"}
            and state._recent_domain == "lab" and re.search(r"\b(?:no (?:lo|la) veo|no se ve|no aparece)\b", q)
            and not re.search(r"\b(?:nota|obsidian|proyecto|archivo)\b", q)):
        step("simulation.open", "Volver a mostrar la simulación actual", {})
        return "lab_diagnose_visibility", steps

    # Resolve a spoken subject against titles, never against the first RAG passage.
    archive_ctx = state and (state.active_document or state.active_project or state.last_search_results)
    if state and state._recent_domain == "archive" and re.search(r"\b(?:no la veo abierta|no se abrio|no la has abierto)\b", q):
        if (last or {}).get("note_id") and not create:
            step("archive.open_note", "Reintentar la apertura del último documento", {"note_id": last["note_id"]})
            return "archive_open_document", steps
    if project and project.get("note_id") and re.search(r"\b(?:anad\w*|agrega\w*|incorpora\w*)\b.{0,35}\bseccion\b", q) and (
        (last or {}).get("note_id") == project["note_id"]
    ) and not re.search(r"\b(?:otra|nueva) investigacion\b", q):
        step("archive.update_note", "Añadir sección a la investigación", {"note_id": project["note_id"], "draft_from_request": raw})
        if present or "investigacion" in q:
            step("archive.open_note", "Mostrar la investigación actualizada", {}, bind=True)
        return "compound_workflow", steps

    browse = bool(present or re.search(r"\b(?:busca\w*|un vistazo|donde la guardamos)\b", q) or
                  (archive_ctx and re.search(r"\bahora\b.{1,60}\btambien\b", q)))
    if browse and not re.search(r"\b(?:simulacion|laboratorio|timeline|linea de tiempo|grafo|cerebro|nodo|todas|archivos|notas|apuntes|ventana)\b", q):
        topic = mentioned_title(q, getattr(state, "title_catalog", ()))
        if topic:
            step("archive.search", "Localizar por título", {"query": topic, "titles_only": True, "prefer_project": "investigacion" in q})
            step("archive.open_note", "Abrir el resultado inequívoco", {}, bind=True)
            return "archive_open_document", steps
        if project and project.get("note_id") and present and re.search(r"\b(?:abrirla|abrela|muestramela|(?:la|lo) puedes (?:abrir|mostrar)|(?:esa|la) investigacion)\b", q):
            if not last or last.get("note_id") == project["note_id"] or "investigacion" in q:
                step("archive.open_note", "Mostrar el proyecto reciente", {"note_id": project["note_id"]})
                return "archive_open_document", steps
    return None
