"""Planificador Semántico General Estructurado de SERAPH (Executive Intelligence Core V2 · Secciones 1.1, 2, 3 y 13).

Sustituye la dependencia fundamental de reglas rígidas frase-por-frase por:
1. Normalización fonética/conceptual de términos del dominio (corrige corrupciones STT como
   «Euler Archive» → «Neural Archive», «no lo vean» → «no lo veo», «Offani» → «Ophanim»).
2. Un esquema validado `SemanticExecutivePlan` de 13 campos obligatorios:
   goal_id, original_request, resolved_intent, referenced_entities, required_capabilities,
   constraints, expected_artifacts, expected_visual_state, actions, dependencies,
   success_criteria, confidence, ambiguities.
3. Planificación híbrida de dos niveles:
   - Nivel semántico LLM con generación JSON estructurada y validación estricta (cuando hay
     proveedor disponible y el enrutador rápido no resolvió completamente la intención).
   - Intérprete composicional de marcos semánticos (offline, determinista y de baja latencia)
     que combina ejes generales (intención + entidad en memoria operativa + superficie + queja/corrección),
     generalizando a formulaciones inéditas sin acumular expresiones regulares por frase.
4. Compuerta obligatoria de pertinencia (`ToolPertinenceGuard`) sobre cada acción planificada.
   JAMÁS expone razonamiento privado; mantiene únicamente un registro operativo resumido.
"""
from __future__ import annotations

import json
import re
import unicodedata
from dataclasses import dataclass, field
from typing import Any
from uuid import uuid4

from .executive_engine import (
    ExecutiveAction,
    ExecutiveGoal,
    ExecutiveGoalState,
    ExecutiveOperationalState,
)
from .tool_pertinence import tool_pertinence_guard


# ---------------------------------------------------------------------------
# 1. Normalización fonética/STT de conceptos propios de SERAPH
# ---------------------------------------------------------------------------

_STT_DOMAIN_NORMALIZATIONS: tuple[tuple[re.Pattern[str], str], ...] = (
    (re.compile(r"\babroas\b", re.I), "abras"),
    (re.compile(r"\bincertidom\s+bre\b", re.I), "incertidumbre"),
    (re.compile(r"\binterfer\s+encias\b", re.I), "interferencias"),
    (re.compile(r"\b(superficie\s+(?:minimal\s+)?(?:de\s+)?)(?:n\s+per|en[eé]\s*per|en\s+per)\b", re.I), r"\1Enneper"),
    (re.compile(r"\bmach[ -]zender\b", re.I), "Mach-Zehnder"),
    (re.compile(r"\bneural chip\b", re.I), "neural archive"),
    (re.compile(r"\b(?:euler|euro|neura|nural|new\s+ral)\s+archive\b", re.I), "neural archive"),
    (re.compile(r"\b(?:ofanim|offani|ofani|ofanin|ophanin|ofan[ií]n)\b", re.I), "ophanim"),
    (re.compile(r"\bobsidiana\b", re.I), "obsidian"),
    (re.compile(r"\b(?:spitser|espitzer|espitcer|spicer)\b", re.I), "spitzer"),
    (re.compile(r"\b(?:furier|furies|fourie)\b", re.I), "fourier"),
    (re.compile(r"\bmoebius\b", re.I), "möbius"),
    (re.compile(r"\b(?:seraf|ceraf|serap)\b", re.I), "seraph"),
    # Corrupción frecuente de STT en español coloquial: «no lo vean en la simulación» por «no lo veo en la simulación»
    (re.compile(r"\bno\s+(?:lo|la)\s+vean\s+(?:en\s+la\s+simulaci[oó]n|en\s+el\s+laboratorio|en\s+pantalla)\b", re.I), "no lo veo en la simulación"),
)


def normalize_stt_concepts(text: str) -> str:
    out = str(text or "").strip()
    from .speech_hypotheses import restore_terms
    out = restore_terms(out)
    for pat, repl in _STT_DOMAIN_NORMALIZATIONS:
        out = pat.sub(repl, out)
    return out


def _fold_plain(text: str) -> str:
    clean = "".join(
        c for c in unicodedata.normalize("NFD", normalize_stt_concepts(text))
        if not unicodedata.combining(c)
    )
    clean = re.sub(r"^[¿¡\s]+", "", clean)
    return re.sub(r"[¿?¡!.,;]+$", "", clean).strip().lower()


# ---------------------------------------------------------------------------
# 2. Esquema validado SemanticExecutivePlan (13 campos · Sección 2)
# ---------------------------------------------------------------------------

VALID_INTENTS: frozenset[str] = frozenset({
    "conversation",
    "archive_navigate_entity",
    "archive_open_document",
    "archive_search",
    "archive_timeline_filtered",
    "archive_open_view",
    "archive_create_or_link",
    "lab_build_simulation",
    "lab_run_pending",
    "lab_diagnose_visibility",
    "lab_modify_simulation",
    "astronomy_query",
    "windows_control",
    "resume_interrupted",
    "cancel_goal",
    "compound_workflow",
})


@dataclass
class SemanticExecutivePlan:
    goal_id: str
    original_request: str
    resolved_intent: str
    referenced_entities: list[dict[str, Any]] = field(default_factory=list)
    required_capabilities: list[str] = field(default_factory=list)
    constraints: list[str] = field(default_factory=list)
    expected_artifacts: list[str] = field(default_factory=list)
    expected_visual_state: dict[str, Any] = field(default_factory=dict)
    actions: list[dict[str, Any]] = field(default_factory=list)
    dependencies: list[dict[str, str]] = field(default_factory=list)
    success_criteria: list[str] = field(default_factory=list)
    confidence: float = 0.75
    ambiguities: list[str] = field(default_factory=list)
    planner_source: str = "semantic_frame"  # semantic_frame | llm_structured

    def to_dict(self) -> dict[str, Any]:
        return {
            "goal_id": self.goal_id,
            "original_request": self.original_request,
            "resolved_intent": self.resolved_intent,
            "referenced_entities": list(self.referenced_entities),
            "required_capabilities": list(self.required_capabilities),
            "constraints": list(self.constraints),
            "expected_artifacts": list(self.expected_artifacts),
            "expected_visual_state": dict(self.expected_visual_state),
            "actions": list(self.actions),
            "dependencies": list(self.dependencies),
            "success_criteria": list(self.success_criteria),
            "confidence": round(float(self.confidence), 3),
            "ambiguities": list(self.ambiguities),
            "planner_source": self.planner_source,
        }

    def to_executive_goal(self, *, request_id: str = "") -> ExecutiveGoal | None:
        if not self.actions:
            return None
        req_id = request_id or f"req-{uuid4().hex[:10]}"
        exec_actions: list[ExecutiveAction] = []
        id_map: dict[str, str] = {}
        for idx, act in enumerate(self.actions, 1):
            local_id = str(act.get("action_id") or f"s{idx}")
            full_id = f"{req_id}-{local_id}" if not local_id.startswith(req_id) else local_id
            id_map[local_id] = full_id
        for idx, act in enumerate(self.actions, 1):
            local_id = str(act.get("action_id") or f"s{idx}")
            full_id = id_map[local_id]
            deps = [id_map.get(str(d), str(d)) for d in (act.get("depends_on") or [])]
            fstep = str(act.get("from_step") or "")
            if fstep in id_map:
                fstep = id_map[fstep]
            exec_actions.append(
                ExecutiveAction(
                    action_id=full_id,
                    title=str(act.get("title") or act.get("tool_name") or f"Paso {idx}"),
                    tool_name=str(act.get("tool_name") or ""),
                    args=dict(act.get("args") or {}),
                    depends_on=deps,
                    from_step=fstep,
                    candidate_index=int(act.get("candidate_index", 0) or 0),
                    success_criteria=str(act.get("success_criteria") or "tool_ok_and_verified"),
                    max_retries=int(act.get("max_retries", 1) if act.get("max_retries") is not None else 1),
                    timeout_s=float(act.get("timeout_s", 15.0) or 15.0),
                )
            )
        return ExecutiveGoal(
            goal_id=self.goal_id,
            request_id=req_id,
            original_request=self.original_request,
            objective=f"{self.resolved_intent}: {self.original_request[:110]}",
            actions=exec_actions,
            status=ExecutiveGoalState.PLANNED,
        )


def validate_semantic_plan(
    plan: SemanticExecutivePlan,
    *,
    user_text: str = "",
) -> tuple[bool, list[str]]:
    """Valida el esquema de 13 campos y filtra cualquier acción impertinente (P0.1)."""
    errors: list[str] = []
    if not plan.goal_id:
        errors.append("missing_goal_id")
    if not plan.original_request:
        errors.append("missing_original_request")
    if plan.resolved_intent not in VALID_INTENTS:
        errors.append(f"invalid_intent:{plan.resolved_intent}")
    if not (0.0 <= float(plan.confidence) <= 1.0):
        plan.confidence = max(0.0, min(1.0, float(plan.confidence)))

    # Verificar pertinencia de cada acción planificada contra el texto real del usuario
    filtered_actions: list[dict[str, Any]] = []
    q = user_text or plan.original_request
    for act in plan.actions:
        tname = str(act.get("tool_name") or "").strip()
        if not tname:
            errors.append("empty_tool_name")
            continue
        verdict = tool_pertinence_guard.evaluate(
            tname,
            dict(act.get("args") or {}),
            user_text=q,
        )
        if not verdict.allowed:
            errors.append(f"impertinent_action_blocked:{tname}:{verdict.reason}")
            continue
        filtered_actions.append(act)
    plan.actions = filtered_actions
    return (len(errors) == 0), errors


# ---------------------------------------------------------------------------
# 3. Extracción composicional de marcos semánticos (ejes generales, NO regex por frase)
# ---------------------------------------------------------------------------

def _pick_primary_archive_entity(state: ExecutiveOperationalState | None) -> dict[str, Any] | None:
    if state is None:
        return None
    if state.active_project and (state.active_project.get("note_id") or state.active_project.get("rel_path")):
        return dict(state.active_project)
    if state.last_entity and state.last_entity.get("kind") in {"note", "project"}:
        return dict(state.last_entity)
    if state.active_document and (state.active_document.get("note_id") or state.active_document.get("rel_path")):
        return dict(state.active_document)
    if state.last_search_results:
        return dict(state.last_search_results[0])
    if state.interrupted_context:
        for k in ("active_project", "last_entity"):
            ent = state.interrupted_context.get(k)
            if isinstance(ent, dict) and (ent.get("note_id") or ent.get("rel_path") or ent.get("id")):
                return dict(ent)
    return None


def _pick_simulation_target(state: ExecutiveOperationalState | None) -> dict[str, Any] | None:
    if state is None:
        return None
    if state.pending_simulation_spec:
        return dict(state.pending_simulation_spec)
    if state.canonical_lab_artifact and state.canonical_lab_artifact.get("visibility"):
        return {**(state.active_simulation or {}), **state.canonical_lab_artifact}
    if state.active_simulation:
        return dict(state.active_simulation)
    if state.interrupted_context:
        for k in ("pending_simulation_spec", "active_simulation"):
            sim = state.interrupted_context.get(k)
            if isinstance(sim, dict):
                return dict(sim)
    return None


def _has_operational_context(state: ExecutiveOperationalState | None) -> bool:
    if state is None:
        return False
    return bool(
        state.active_project
        or state.last_entity
        or state.active_document
        or state.last_search_results
        or state.active_window
        or state.active_simulation
        or state.pending_simulation_spec
        or state.interrupted_context
        or state.pending_choice
        or state.last_failed_action
        or (state.active_goal and state.active_goal.pending_actions())
    )


def _extract_torus_knot_pq(folded: str) -> tuple[int, int] | None:
    """Detecta referencias generales a nudos/topologías toroidales T(p,q), (2,3), 2,3, trébol."""
    if not re.search(r"\b(?:topolog[ií]a|nudo|toro|toroidal|t\s*\(|tr[eé]bol|trefoil)\b", folded):
        return None
    m = re.search(r"(?:t\s*\(\s*(\d+)\s*[,;:\s]\s*(\d+)\s*\)|(?:topolog[ií]a|nudo(?:\s+toroidal)?)\s*(?:\(\s*)?(\d+)\s*[,;:\s]\s*(\d+)\s*\)?)", folded)
    if m:
        p = int(m.group(1) or m.group(3))
        q = int(m.group(2) or m.group(4))
        if 1 <= p <= 12 and 1 <= q <= 12:
            return (p, q)
    if re.search(r"\b(?:tr[eé]bol|trefoil)\b", folded):
        return (2, 3)
    return None


def _detect_astronomy_request(text: str, folded: str) -> tuple[str, str] | None:
    """Detecta consultas astronómicas reales con objeto + telescopio/misión/catálogo."""
    m_obj = re.search(r"\b(m\s*\d{1,3}|messier\s*\d{1,3}|ngc\s*\d{1,4}|ic\s*\d{1,4}|galaxia\s+del\s+molinete|pinwheel|andromeda|m31|m42|m87|cygnus\s*x-?1)\b", folded)
    m_mis = re.search(r"\b(spitzer|irsa|simbad|gaia|vizier|mast|jwst|james\s+webb|hubble|spherex|2mass|allwise|aladin)\b", folded)
    if not (m_obj or (m_mis and re.search(r"\b(?:observacion|dato|espectro|imagen|catalogo|consulta|busca|localiza|ubica)\b", folded))):
        return None
    target = (m_obj.group(1) if m_obj else "").strip()
    if target in {"galaxia del molinete", "pinwheel"}:
        target = "M101"
    elif re.match(r"^m\s*\d+$", target):
        target = re.sub(r"\s+", "", target).upper()
    elif re.match(r"^messier\s*(\d+)$", target):
        target = "M" + re.sub(r"^messier\s*", "", target)
    else:
        target = target.upper()
    mission = (m_mis.group(1) if m_mis else "").strip().lower()
    if mission == "james webb":
        mission = "jwst"
    return (target, mission)


def infer_semantic_plan_local(
    text: str,
    state: ExecutiveOperationalState | None = None,
) -> SemanticExecutivePlan | None:
    """Intérprete semántico composicional (ejes generales: intención + entidad + superficie + corrección).

    Devuelve un `SemanticExecutivePlan` validado para cualquier solicitud ejecutiva,
    contextual, visual, científica o de continuidad — incluyendo formulaciones inéditas,
    corrupciones STT y quejas sobre resultados ausentes. Devuelve `None` para conversación
    puramente discursiva sin intención ejecutiva.
    """
    raw = str(text or "").strip()
    if not raw:
        return None
    norm_text = normalize_stt_concepts(raw)
    q = _fold_plain(norm_text)
    if not q:
        return None

    # Respetar preguntas puramente instructivas («¿cómo puedo hacer X?») o negaciones puras («no abras X»)
    if re.match(r"^como\s+(?:puedo|se\s+puede|hago\s+para)\b", q):
        return None
    if re.match(r"^(?:no|nunca|jamas)\s+(?:abras?|abrir|minimices?|cierres?|elimines?|borres?|crees?|ejecutes?)\b", q):
        return None

    gid = f"goal-{uuid4().hex[:8]}"
    from .grounded_requests import compose
    composed = compose(q, norm_text, state)
    if composed:
        intent, steps = composed
        plan = SemanticExecutivePlan(
            goal_id=gid, original_request=raw, resolved_intent=intent, actions=steps,
            planner_source="grounded", confidence=0.96,
            required_capabilities=list(dict.fromkeys(s["tool_name"].split(".")[0] for s in steps)),
            dependencies=[{"from": d, "to": s["action_id"]} for s in steps for d in s["depends_on"]],
            success_criteria=["verify_each_requested_effect"],
        )
        ok, _ = validate_semantic_plan(plan, user_text=raw)
        if ok and len(plan.actions) == len(steps):
            return plan
    archive_ent = _pick_primary_archive_entity(state)
    sim_ent = _pick_simulation_target(state)
    has_ctx = _has_operational_context(state)

    # ------------------------------------------------------------------
    # EJE 1: Descarte de interrupción accidental + reanudación de contexto
    #        Ej: «Tranquilo, que fue una captura de pantalla. Continúa en lo que ibas»
    #        Paráfrasis: «No pasa nada, se me fue un clic; sigue con lo anterior»
    # ------------------------------------------------------------------
    has_resume_signal = bool(re.search(
        r"\b(?:continua|sigue(?:\s+en\s+lo\s+que\s+ibas|\s+con\s+lo\s+(?:anterior|tuyo|que\s+estabamos))?|"
        r"retoma(?:lo)?|prosigue|reanuda|vuelve\s+a\s+lo\s+que\s+(?:ibas|estabamos))\b",
        q,
    ))
    has_incidental_dismissal = bool(re.search(
        r"\b(?:tranquil[oa]|no\s+pasa\s+nada|no\s+te\s+preocupes|fue\s+(?:una?\s+)?(?:captura|error|accidente|sin\s+querer|clic)|"
        r"ignora\s+(?:eso|la\s+captura)|olvida\s+(?:eso|la\s+interrupcion)|falsa\s+alarma)\b",
        q,
    ))
    if has_resume_signal and (has_incidental_dismissal or has_ctx):
        actions: list[dict[str, Any]] = []
        refs: list[dict[str, Any]] = []
        caps: list[str] = []
        expected_vis: dict[str, Any] = {}
        # 1a. Reanudar acciones pendientes del objetivo interrumpido si existen
        if state is not None and state.active_goal and state.active_goal.pending_actions():
            for idx, pa in enumerate(state.active_goal.pending_actions(), 1):
                actions.append({
                    "action_id": pa.action_id,
                    "title": pa.title,
                    "tool_name": pa.tool_name,
                    "args": dict(pa.args),
                    "depends_on": list(pa.depends_on),
                    "from_step": pa.from_step,
                    "candidate_index": pa.candidate_index,
                    "success_criteria": pa.success_criteria,
                })
            caps.append("executive_continuity")
        # 1b. Si había simulación pendiente, reanudarla
        elif sim_ent is not None and (sim_ent.get("prompt") or sim_ent.get("scene_id")):
            refs.append(sim_ent)
            caps.extend(["lab", "simulation"])
            actions.append({
                "action_id": "s1",
                "title": "Reanudar visualización científica pendiente",
                "tool_name": "runtime.execute_scientific_model",
                "args": {"prompt": str(sim_ent.get("prompt") or sim_ent.get("title") or "reanudar simulación")},
                "success_criteria": "simulation_rendered",
            })
            expected_vis = {"surface": "lab", "visible": True}
        # 1c. Si había proyecto/nota en foco, conservar/enfocar sin tocar apariencia
        elif archive_ent is not None:
            refs.append(archive_ent)
            caps.extend(["archive", "ophanim"])
            target = archive_ent.get("note_id") or archive_ent.get("rel_path") or archive_ent.get("title")
            actions.append({
                "action_id": "s1",
                "title": f"Retomar enfoque sobre «{archive_ent.get('title') or target}»",
                "tool_name": "archive.focus_node",
                "args": {"target": target, "mode": "ophanim"},
                "success_criteria": "focus_confirmed",
            })
            expected_vis = {"surface": "obsidian_ophanim", "selected_id": target}
        # 1d. Si había ventana Windows activa, enfocarla sin mutar apariencia
        elif state is not None and state.active_window:
            wt = state.active_window.get("hwnd") or state.active_window.get("process") or state.active_window.get("title")
            refs.append(dict(state.active_window))
            caps.append("windows")
            actions.append({
                "action_id": "s1",
                "title": f"Retomar ventana activa «{wt}»",
                "tool_name": "os.control_window",
                "args": {"target": wt, "action": "focus"},
                "success_criteria": "window_verified",
            })
            expected_vis = {"surface": "windows", "window": wt}
        # 1e. Si solo hubo descarte de interrupción accidental con Ophanim/estado previo, consultar contexto sin efectos secundarios
        elif has_incidental_dismissal and state is not None:
            caps.append("continuity")
            actions.append({
                "action_id": "s1",
                "title": "Verificar contexto activo tras falsa interrupción (sin modificar apariencia)",
                "tool_name": "archive.get_workspace_context",
                "args": {},
                "success_criteria": "context_verified",
            })
        plan = SemanticExecutivePlan(
            goal_id=gid,
            original_request=raw,
            resolved_intent="resume_interrupted",
            referenced_entities=refs,
            required_capabilities=caps or ["continuity"],
            constraints=["no_appearance_mutation", "no_unrequested_side_effects", "preserve_previous_context"],
            expected_artifacts=[],
            expected_visual_state=expected_vis,
            actions=actions,
            dependencies=[],
            success_criteria=["context_resumed_without_side_effects"],
            confidence=0.92 if (actions or has_incidental_dismissal) else 0.72,
        )
        validate_semantic_plan(plan, user_text=raw)
        if state is not None:
            state.record_decision("semantic_plan", f"resume_interrupted actions={len(plan.actions)}", goal_id=gid)
        return plan

    # ------------------------------------------------------------------
    # EJE 2: Vistas de Ophanim 3D — «muestra mi cerebro» (neural-brain)
    #        y cronología contextual filtrada («línea de tiempo en Obsidian»)
    # ------------------------------------------------------------------
    wants_brain_view = bool(re.search(
        r"\b(?:muestra(?:me)?|abre(?:me)?|pon(?:me)?|cambia\s+a|ver|volver\s+a)\s+"
        r"(?:(?:mi|el|la)\s+)?(?:cerebro(?:\s+neuronal)?|neural\s+brain|red\s+neuronal(?:\s+de\s+mi\s+cerebro)?|grafo\s+cerebral)\b",
        q,
    ))
    wants_timeline_view = bool(re.search(
        r"\b(?:linea\s+de\s+tiempo|cronologia|timeline|evolucion\s+(?:de\s+es[ao]|del\s+proyecto|de\s+la\s+investigacion))\b",
        q,
    ))
    complains_global_timeline = bool(
        wants_timeline_view
        and re.search(r"\b(?:no\s+se\s+ve\s+la\s+evolucion|se\s+ve\s+(?:basicamente\s+)?la\s+linea\s+de\s+tiempo\s+de\s+todo|muestra\s+todo|sin\s+filtrar|no\s+esta\s+filtrada)\b", q)
    )

    if wants_brain_view:
        # Ej: «Pues aquí no se ve la evolución de esa, sino que se ve básicamente la línea de tiempo de todo. Muestra mi cerebro»
        refs = [archive_ent] if archive_ent else []
        ctx_payload: dict[str, Any] = {}
        if archive_ent and (archive_ent.get("note_id") or archive_ent.get("id")):
            ctx_payload["focus_id"] = archive_ent.get("note_id") or archive_ent.get("id")
        actions = [
            {
                "action_id": "s1",
                "title": "Abrir vista Neural Brain (mi cerebro) en Ophanim 3D",
                "tool_name": "archive.open_view",
                "args": {"view_id": "neural-brain", "context": ctx_payload},
                "success_criteria": "view_confirmed",
            }
        ]
        constraints = ["verify_view_mode_neural_brain"]
        if complains_global_timeline:
            constraints.append("acknowledge_previous_timeline_was_global")
        plan = SemanticExecutivePlan(
            goal_id=gid,
            original_request=raw,
            resolved_intent="archive_open_view",
            referenced_entities=refs,
            required_capabilities=["archive", "ophanim"],
            constraints=constraints,
            expected_artifacts=[],
            expected_visual_state={"surface": "obsidian_ophanim", "view_id": "neural-brain", **ctx_payload},
            actions=actions,
            dependencies=[],
            success_criteria=["ophanim_view_neural_brain_visible"],
            confidence=0.94,
        )
        validate_semantic_plan(plan, user_text=raw)
        if state is not None:
            state.record_decision("semantic_plan", "archive_open_view -> neural-brain", goal_id=gid)
        return plan

    if wants_timeline_view and (
        re.search(r"\b(?:muestra|muestrame|abre|abreme|pon|ver|filtra|filtrar|obsidian|ophanim|evolucion)\b", q)
        or complains_global_timeline
    ):
        # Ej: «Okay, no, muéstramela, entonces muéstramela la línea de tiempo en en Obsidian»
        refs = [archive_ent] if archive_ent else []
        flt: dict[str, Any] = {}
        if archive_ent:
            if archive_ent.get("kind") == "project" or str(archive_ent.get("note_id") or "").startswith("research-"):
                flt["project_id"] = archive_ent.get("note_id") or archive_ent.get("id")
            elif archive_ent.get("note_id"):
                flt["note_id"] = archive_ent.get("note_id")
            if archive_ent.get("domain"):
                flt["domain"] = archive_ent.get("domain")
            if archive_ent.get("title"):
                flt["title"] = archive_ent.get("title")
        actions = []
        deps = []
        if flt:
            actions.append({
                "action_id": "s1",
                "title": "Consultar cronología filtrada real en Neural Archive",
                "tool_name": "archive.get_timeline",
                "args": {k: v for k, v in flt.items() if k in {"project_id", "note_id", "domain"}},
                "success_criteria": "timeline_filter_verified",
            })
            actions.append({
                "action_id": "s2",
                "title": "Abrir vista Timeline filtrada en Ophanim 3D",
                "tool_name": "archive.open_view",
                "args": {"view_id": "timeline", "context": {"filter": flt}},
                "depends_on": ["s1"],
                "success_criteria": "timeline_view_filtered_visible",
            })
            deps.append({"from": "s1", "to": "s2"})
        else:
            actions.append({
                "action_id": "s1",
                "title": "Abrir vista Timeline en Ophanim 3D",
                "tool_name": "archive.open_view",
                "args": {"view_id": "timeline", "context": {}},
                "success_criteria": "view_confirmed",
            })
        plan = SemanticExecutivePlan(
            goal_id=gid,
            original_request=raw,
            resolved_intent="archive_timeline_filtered",
            referenced_entities=refs,
            required_capabilities=["archive", "ophanim"],
            constraints=["filter_by_active_entity_if_present", "never_fabricate_retrospective_dates"],
            expected_artifacts=[],
            expected_visual_state={"surface": "obsidian_ophanim", "view_id": "timeline", "filter": flt},
            actions=actions,
            dependencies=deps,
            success_criteria=["timeline_real_events_loaded", "ophanim_timeline_visible"],
            confidence=0.92,
        )
        validate_semantic_plan(plan, user_text=raw)
        if state is not None:
            state.record_decision("semantic_plan", f"archive_timeline_filtered filter={flt}", goal_id=gid)
        return plan

    # ------------------------------------------------------------------
    # EJE 3: Navegación contextual a entidad en Neural Archive / Obsidian
    #        Ej: «Llévame a eso desde el Euler Archive en Obsidian. Quiero ver dónde lo ubicaste»
    #        Ej: «Pero quiero verlo, pues yo pensé que ya lo habías añadido»
    # ------------------------------------------------------------------
    mentions_archive_surface = bool(re.search(r"\b(?:obsidian|neural\s+archive|ophanim|boveda|grafo)\b", q))
    wants_locate_or_see_entity = bool(re.search(
        r"\b(?:llevame|ll[eé]vame|donde\s+(?:(?:me\s+)?(?:lo|la|los|las)\s+)?(?:ubicaste|pusiste|guardaste|metiste|dejaste|anadiste|quedo|esta|aparece|dejamos)|"
        r"quiero\s+ver(?:lo|la|los|las)?|pense\s+que\s+ya\s+(?:(?:lo|la|los|las)\s+)?(?:habias\s+(?:anadido|creado|agregado|puesto|guardado)|estaba)|"
        r"muestra(?:me)?\s+(?:donde|eso|es[ao]\s+(?:investigacion|proyecto|nota)|lo\s+que\s+(?:creaste|anadiste|guardaste)))\b",
        q,
    ))
    lab_target = bool(re.search(r"\b(?:laboratorio|simulacion|espectrograma|3d)\b", q))
    if not lab_target and ((mentions_archive_surface and wants_locate_or_see_entity) or (wants_locate_or_see_entity and archive_ent is not None and not sim_ent)):
        if archive_ent is not None:
            nid = archive_ent.get("note_id") or archive_ent.get("id") or ""
            rel = archive_ent.get("rel_path") or ""
            title = archive_ent.get("title") or nid or rel
            actions = [
                {
                    "action_id": "s1",
                    "title": f"Enfocar «{title}» en Ophanim 3D",
                    "tool_name": "archive.focus_node",
                    "args": {"target": nid or title, "mode": "ophanim"},
                    "success_criteria": "focus_confirmed",
                }
            ]
            deps = []
            if rel or nid:
                actions.append({
                    "action_id": "s2",
                    "title": f"Abrir «{title}» en Obsidian",
                    "tool_name": "archive.open_note",
                    "args": {"note_id": nid, "rel_path": rel, "preserve_ophanim": True},
                    "depends_on": ["s1"],
                    "success_criteria": "note_open_confirmed",
                })
                deps.append({"from": "s1", "to": "s2"})
            plan = SemanticExecutivePlan(
                goal_id=gid,
                original_request=raw,
                resolved_intent="archive_navigate_entity",
                referenced_entities=[archive_ent],
                required_capabilities=["archive", "ophanim"],
                constraints=["use_only_verified_entity_ids", "preserve_ophanim_view"],
                expected_artifacts=[rel] if rel else [],
                expected_visual_state={"surface": "obsidian_ophanim", "selected_id": nid, "active_file": rel},
                actions=actions,
                dependencies=deps,
                success_criteria=["node_focused_in_ophanim", "note_visible_in_obsidian"],
                confidence=0.91,
            )
            validate_semantic_plan(plan, user_text=raw)
            if state is not None:
                state.record_decision("semantic_plan", f"archive_navigate_entity target={nid or rel}", goal_id=gid)
            return plan
        # Sin entidad verificada en memoria: buscar en bóveda en lugar de inventar o decir "ya estaba"
        plan = SemanticExecutivePlan(
            goal_id=gid,
            original_request=raw,
            resolved_intent="archive_search",
            referenced_entities=[],
            required_capabilities=["archive"],
            constraints=["never_invent_documents"],
            expected_artifacts=[],
            expected_visual_state={"surface": "obsidian_ophanim"},
            actions=[
                {
                    "action_id": "s1",
                    "title": "Listar notas recientes reales en Neural Archive",
                    "tool_name": "archive.list_notes",
                    "args": {"limit": 8},
                    "success_criteria": "search_results_checked",
                }
            ],
            dependencies=[],
            success_criteria=["real_vault_state_verified"],
            confidence=0.78,
            ambiguities=["no_verified_entity_in_operational_memory"],
        )
        validate_semantic_plan(plan, user_text=raw)
        return plan

    # ------------------------------------------------------------------
    # EJE 4: Queja de visibilidad en simulación / laboratorio
    #        Ej: «No, pero no lo vean en la simulación» / «No aparece nada en el laboratorio»
    # ------------------------------------------------------------------
    complains_missing_sim = bool(re.search(
        r"\b(?:no\s+(?:lo|la)\s+veo|no\s+se\s+ve|no\s+aparece|no\s+cargo|esta\s+vaci[oa]|en\s+blanco|no\s+salio)\b",
        q,
    )) and (
        bool(re.search(r"\b(?:simulacion|laboratorio|grafica|pantalla|visor|3d|modelo|curva|superficie|escena)\b", q))
        or (state is not None and state._recent_domain == "lab" and not state.pending_research
            and state.resolve_domain_for_utterance(text) != "archive")
    )
    if complains_missing_sim and not re.search(r"\b(?:invierte|superpon\w*|compar\w*|duplica\w*|nueva|otro|otra)\b", q):
        prompt_to_run = ""
        refs = []
        if sim_ent:
            refs.append(sim_ent)
            prompt_to_run = str(sim_ent.get("prompt") or sim_ent.get("title") or "")
        actions = []
        if prompt_to_run:
            actions.append({
                "action_id": "s1",
                "title": f"Diagnosticar y recargar renderizado visible de «{prompt_to_run[:60]}»",
                "tool_name": "runtime.execute_scientific_model",
                "args": {"prompt": prompt_to_run, "force_render": True},
                "success_criteria": "simulation_rendered",
            })
        else:
            actions.append({
                "action_id": "s1",
                "title": "Diagnosticar estado visible del laboratorio de simulación",
                "tool_name": "scene.get_active_scene",
                "args": {},
                "success_criteria": "visibility_diagnosed",
            })
        plan = SemanticExecutivePlan(
            goal_id=gid,
            original_request=raw,
            resolved_intent="lab_diagnose_visibility",
            referenced_entities=refs,
            required_capabilities=["lab", "simulation"],
            constraints=["verify_visible_render", "no_false_visible_claim"],
            expected_artifacts=[],
            expected_visual_state={"surface": "lab", "visible": True, "reloaded": True},
            actions=actions,
            dependencies=[],
            success_criteria=["simulation_visibility_recovered_or_diagnosed"],
            confidence=0.90,
            ambiguities=[] if prompt_to_run else ["no_active_simulation_spec_in_memory"],
        )
        validate_semantic_plan(plan, user_text=raw)
        if state is not None:
            state.record_decision("semantic_plan", f"lab_diagnose_visibility prompt={prompt_to_run[:50]}", goal_id=gid)
        return plan

    # ------------------------------------------------------------------
    # EJE 5: Ejecutar / correr simulación o modelo pendiente
    #        Ej: «Correlo, por favor, quiero verlo»
    # ------------------------------------------------------------------
    wants_run_pending = bool(re.search(
        r"\b(?:corre(?:lo|la)?|ejecuta(?:lo|la)?|lanza(?:lo|la)?|pon(?:lo|la)\s+a\s+(?:correr|andar|funcionar)|dale\s+play|arranca(?:lo|la)?)\b",
        q,
    )) and (
        sim_ent is not None
        or (state is not None and state._recent_domain == "lab")
        or bool(re.search(r"\b(?:quiero\s+ver(?:lo|la)?|simulacion|modelo|laboratorio)\b", q))
    )
    new_subject = bool(re.search(r"\b(?:una?\s+(?:senal|superficie|curva|modelo|pendulo|grafica|onda|simulacion\s+de)|transformada\s+de|nudo\s+toroidal|ecuacion\s+de)\b", q))
    if wants_run_pending and not new_subject and not re.search(r"\b(?:bloc\s+de\s+notas|notepad|obsidian|vs\s*code|matlab|powershell)\b", q):
        prompt_to_run = str((sim_ent or {}).get("prompt") or (sim_ent or {}).get("title") or "")
        refs = [sim_ent] if sim_ent else []
        actions = []
        if prompt_to_run:
            actions.append({
                "action_id": "s1",
                "title": f"Ejecutar y renderizar «{prompt_to_run[:60]}» en el laboratorio",
                "tool_name": "runtime.execute_scientific_model",
                "args": {"prompt": prompt_to_run, "open_lab": True},
                "success_criteria": "simulation_rendered",
            })
        elif state is not None and state.active_goal and state.active_goal.pending_actions():
            for pa in state.active_goal.pending_actions():
                actions.append({
                    "action_id": pa.action_id,
                    "title": pa.title,
                    "tool_name": pa.tool_name,
                    "args": dict(pa.args),
                    "success_criteria": pa.success_criteria,
                })
        else:
            actions.append({
                "action_id": "s1",
                "title": "Inspeccionar escena o simulación activa para ejecutarla",
                "tool_name": "scene.get_active_scene",
                "args": {},
                "success_criteria": "scene_checked",
            })
        plan = SemanticExecutivePlan(
            goal_id=gid,
            original_request=raw,
            resolved_intent="lab_run_pending",
            referenced_entities=refs,
            required_capabilities=["lab", "simulation"],
            constraints=["verify_visible_render", "no_template_substitution"],
            expected_artifacts=[],
            expected_visual_state={"surface": "lab", "visible": True},
            actions=actions,
            dependencies=[],
            success_criteria=["pending_model_executed_and_visible"],
            confidence=0.89 if actions else 0.70,
            ambiguities=[] if actions else ["missing_pending_simulation_spec"],
        )
        validate_semantic_plan(plan, user_text=raw)
        if state is not None:
            state.record_decision("semantic_plan", f"lab_run_pending actions={len(plan.actions)}", goal_id=gid)
        return plan

    # ------------------------------------------------------------------
    # EJE 6: Geometría 3D / topología toroidal T(p,q) y simulación científica generativa
    #        Ej: «Analicemos una una topología 2,3, por ejemplo. De las muestras en el laboratorio»
    #        Ej: «Simula la transformada de Fourier de dos pulsos gaussianos desplazados en el tiempo»
    # ------------------------------------------------------------------
    pq = _extract_torus_knot_pq(q)
    wants_lab_or_visual = bool(re.search(
        r"\b(?:laboratorio|muestra(?:s|me|lo|la)?|simul(?:a|ar|acion|emos)|visualiz(?:a|ar|acion)|grafic(?:a|ar)|renderiz(?:a|ar)|construy(?:e|amos)|genera(?:r)?|traza(?:r)?|en\s+3d|quiero\s+ver)\b",
        q,
    ))
    if pq is not None and (wants_lab_or_visual or re.search(r"\b(?:analicemos|analiza|estudiemos|exploremos)\b", q)):
        p, q_k = pq
        canonical_prompt = f"Nudo toroidal T({p},{q_k}) en 3D con tubo paramétrico y marco de Frenet-Serret"
        spec = {
            "kind": "torus_knot_3d",
            "p": p,
            "q": q_k,
            "title": f"Nudo toroidal T({p},{q_k})",
            "prompt": canonical_prompt,
            "dimensionality": 3,
        }
        if state is not None:
            state.set_pending_simulation(spec)
        plan = SemanticExecutivePlan(
            goal_id=gid,
            original_request=raw,
            resolved_intent="lab_build_simulation",
            referenced_entities=[spec],
            required_capabilities=["lab_3d", "simulation", "scientific_runtime"],
            constraints=["no_template_substitution", "declare_curve_vs_tube_representation", "verify_visible_render"],
            expected_artifacts=[f"torus_knot_{p}_{q_k}"],
            expected_visual_state={"surface": "lab_3d", "scene_kind": "torus_knot_3d", "p": p, "q": q_k, "visible": True},
            actions=[
                {
                    "action_id": "s1",
                    "title": f"Construir y renderizar nudo toroidal T({p},{q_k}) en el laboratorio 3D",
                    "tool_name": "runtime.execute_scientific_model",
                    "args": {"prompt": canonical_prompt, "kind": "torus_knot_3d", "p": p, "q": q_k, "open_lab": True},
                    "success_criteria": "simulation_rendered",
                }
            ],
            dependencies=[],
            success_criteria=["parametric_torus_knot_verified", "scene_visible_in_lab_3d"],
            confidence=0.93,
        )
        validate_semantic_plan(plan, user_text=raw)
        if state is not None:
            state.record_decision("semantic_plan", f"lab_build_simulation torus_knot T({p},{q_k})", goal_id=gid)
        return plan

    wants_fourier_generative = bool(
        re.search(r"\b(?:fourier|fft|espectro|descomposicion\s+espectral)\b", q)
        and re.search(r"\b(?:pulso|pulsos|gaussian[oa]s?|aperiodic[oa]|paquete\s+de\s+ondas|escalon|cuadrad[oa]|triangul|chirp|amortiguad|desplazad)\b", q)
        and wants_lab_or_visual
    )
    if wants_fourier_generative:
        spec = {
            "kind": "fourier_generative",
            "title": "Descomposición generativa de Fourier",
            "prompt": norm_text,
            "dimensionality": 2,
        }
        if state is not None:
            state.set_pending_simulation(spec)
        plan = SemanticExecutivePlan(
            goal_id=gid,
            original_request=raw,
            resolved_intent="lab_build_simulation",
            referenced_entities=[spec],
            required_capabilities=["simulation", "scientific_runtime"],
            constraints=["no_two_sinusoids_substitution", "distinguish_ft_dft_fft", "verify_visible_render"],
            expected_artifacts=["fourier_decomposition"],
            expected_visual_state={"surface": "lab_sim", "scene_kind": "fourier_generative", "visible": True},
            actions=[
                {
                    "action_id": "s1",
                    "title": "Construir simulación generativa de transformada de Fourier",
                    "tool_name": "simulation.create",
                    "args": {"prompt": norm_text, "kind": "fourier_generative"},
                    "success_criteria": "simulation_rendered",
                }
            ],
            dependencies=[],
            success_criteria=["fourier_spectrum_and_reconstruction_verified", "simulation_visible"],
            confidence=0.94,
        )
        validate_semantic_plan(plan, user_text=raw)
        if state is not None:
            state.record_decision("semantic_plan", "lab_build_simulation fourier_generative", goal_id=gid)
        return plan

    # ------------------------------------------------------------------
    # EJE 7: Consultas astronómicas reales (objeto + misión/IRSA/Spitzer)
    # ------------------------------------------------------------------
    astro = _detect_astronomy_request(norm_text, q)
    if astro is not None and re.search(r"\b(?:localiza|ubica|consulta|busca|observacion|datos|irsa|spitzer|espectro|imagen|muestra)\b", q):
        target, mission = astro
        actions = []
        deps = []
        if target:
            actions.append({
                "action_id": "s1",
                "title": f"Resolver coordenadas y catálogo de {target}",
                "tool_name": "astro.resolve_object",
                "args": {"name": target},
                "success_criteria": "target_resolved",
            })
        if mission in {"spitzer", "irsa", "spherex", "2mass", "allwise"} or "irsa" in q:
            q_mission = mission if mission and mission != "irsa" else ""
            actions.append({
                "action_id": "s2" if target else "s1",
                "title": f"Consultar observaciones reales de {q_mission or 'IRSA'} para {target or 'región activa'}",
                "tool_name": "astro.query_irsa",
                "args": {"target": target, "mission": q_mission, "strict_mission": bool(q_mission)},
                "depends_on": ["s1"] if target else [],
                "success_criteria": "irsa_verified_without_substitution",
            })
            if target:
                deps.append({"from": "s1", "to": "s2"})
        if actions:
            plan = SemanticExecutivePlan(
                goal_id=gid,
                original_request=raw,
                resolved_intent="astronomy_query",
                referenced_entities=[{"kind": "astronomy", "target": target, "mission": mission}],
                required_capabilities=["astronomy", "irsa"],
                constraints=["no_silent_mission_substitution", "no_synthetic_observations"],
                expected_artifacts=[],
                expected_visual_state={"surface": "astronomy", "target": target, "mission": mission},
                actions=actions,
                dependencies=deps,
                success_criteria=["real_astronomy_evidence_obtained"],
                confidence=0.91,
            )
            validate_semantic_plan(plan, user_text=raw)
            if state is not None:
                state.record_decision("semantic_plan", f"astronomy_query target={target} mission={mission}", goal_id=gid)
            return plan

    return None


# ---------------------------------------------------------------------------
# 4. Planificador LLM estructurado (Nivel 1 — cuando providers está disponible)
# ---------------------------------------------------------------------------

_LLM_PLANNER_SCHEMA_PROMPT = """Eres el planificador ejecutivo semántico de SERAPH.
Tu trabajo NO es responder al usuario, sino emitir EXCLUSIVAMENTE un JSON válido (sin markdown ni texto extra)
con el plan estructurado mínimo y pertinente para cumplir la solicitud real del usuario.

Reglas críticas:
1. JAMÁS incluyas herramientas de apariencia (`appearance.*`, `animation.*`) salvo que el usuario pida explícitamente cambiar colores, fondo, avatar o estética de SERAPH.
2. JAMÁS inventes `note_id`, `rel_path`, nombres de archivo ni claves de parámetros que no figuren en el estado operativo o manifiesto proporcionado.
3. Si el usuario solo conversa o hace una pregunta conceptual pura sin pedir acciones sobre Obsidian, Windows, Laboratorio o Astronomía, devuelve `resolved_intent: "conversation"` y `actions: []`.
4. Distingue abrir una nota Markdown (`archive.open_note`) de enfocar un nodo en Ophanim (`archive.focus_node`) y de abrir una vista (`archive.open_view` con `ophanim`, `neural-brain`, `timeline`, `graph`, `research-tree`). Si el usuario dice «quiero verlo desde tu cerebro» o «muéstrame tu cerebro», usa `archive.open_view` con `view_id: "neural-brain"`.
5. Si el usuario pide línea de tiempo de un proyecto específico, pasa `filter` con `project_id` a `archive.get_timeline` y `archive.open_view`.
6. Si pide observaciones de Spitzer u otra misión específica, usa `astro.query_irsa` con `strict_mission: true`. Si pide ir a un objeto celeste (ej. IC 1805 / Nebulosa del Corazón), prioriza abrir/centrar el observatorio (`astro.resolve_target` / `astro.goto_target`) sin bloquear por descargas lentas.
7. Para modificar una simulación activa en el Laboratorio, usa `simulation.update_parameters` (o `sci3d.update_scene_parameter`) con EXCLUSIVAMENTE las claves exactas del `[Contrato de parámetros del artefacto activo]` y/o la lista `operations` (`set`, `increment`, `decrement`, `multiply`, `divide`, `double`, `halve`, `sweep`, `animate`, `compare`, `reset`). Ejemplo: `{"operations": [{"op": "set", "param": "K_modes", "value": 5}]}` o `{"operations": [{"op": "sweep", "param": "K_modes", "from": 5, "to": 100}]}` o `{"operations": [{"op": "double", "param": "sigma1"}]}`. JAMÁS inventes nombres de parámetros.
8. Si la solicitud tiene múltiples subobjetivos (p. ej. crear un proyecto en Fotónica y abrirlo en Obsidian), conserva TODOS los pasos en `actions` con `depends_on` y `from_step` (p. ej. `s1: archive.create_research_line` -> `s2: archive.open_note` con `depends_on: ["s1"]`, `from_step: "s1"`).
9. No arrastres proyectos de otro dominio (como metasuperficies en Archive) a una modificación científica del Laboratorio (como Fourier).
10. La mención de un objeto científico nuevo prevalece sobre «ejecútalo» o «muéstralo». Conserva todas las condiciones del usuario en el prompt. Solo modifica el artefacto previo si corresponde al mismo objeto. Si solicita construir, comprobar, guardar y mostrar, enlaza esas acciones en orden. Nunca sustituyas abrir por leer ni ejecutar por consultar el estado.

Esquema JSON obligatorio:
{
  "resolved_intent": "conversation|archive_navigate_entity|archive_open_document|archive_search|archive_timeline_filtered|archive_open_view|archive_create_or_link|lab_build_simulation|lab_run_pending|lab_diagnose_visibility|lab_modify_simulation|astronomy_query|windows_control|resume_interrupted|cancel_goal|compound_workflow",
  "referenced_entities": [],
  "required_capabilities": [],
  "constraints": [],
  "expected_artifacts": [],
  "expected_visual_state": {},
  "actions": [
    {"action_id": "s1", "title": "...", "tool_name": "...", "args": {}, "depends_on": [], "from_step": "", "success_criteria": "..."}
  ],
  "dependencies": [],
  "success_criteria": [],
  "confidence": 0.0,
  "ambiguities": []
}
"""


_CACHED_GENAI_CLIENT: Any = None
_CACHED_GENAI_KEY: str = ""


def _get_reusable_genai_client(api_key: str) -> Any:
    global _CACHED_GENAI_CLIENT, _CACHED_GENAI_KEY
    if _CACHED_GENAI_CLIENT is not None and _CACHED_GENAI_KEY == api_key:
        return _CACHED_GENAI_CLIENT
    from google import genai
    _CACHED_GENAI_CLIENT = genai.Client(api_key=api_key)
    _CACHED_GENAI_KEY = api_key
    return _CACHED_GENAI_CLIENT


_TRIVIAL_CONVERSATION_RE = re.compile(
    r"^(?:hola|buenos\s+dias|buenas\s+tardes|buenas\s+noches|que\s+tal|como\s+estas|"
    r"gracias|muchas\s+gracias|ok|okey|okay|vale|listo|perfecto|genial|excelente|entendido|"
    r"claro|si|no|jaja+|hasta\s+luego|chao|adios)(?:\s+seraph|\s+bro|\s+amigo|\s+jefe)?$",
    re.I,
)

_ACTION_OR_CONTEXT_SIGNAL_RE = re.compile(
    r"\b(?:abre\w*|abrir|muestra\w*|muestr\w*|ense[nñ]\w*|busca\w*|crea\w*|registr\w*|"
    r"guarda\w*|agrega\w*|a[nñ]ad\w*|vincul\w*|enlaz\w*|enfoca\w*|centra\w*|llevame|"
    r"navega\w*|filtra\w*|minimiza\w*|maximiza\w*|restaura\w*|cierra\w*|organiza\w*|"
    r"ejecuta\w*|corr\w*|simul\w*|grafic\w*|traza\w*|dibuja\w*|modela\w*|anim\w*|"
    r"reduc\w*|disminu\w*|aument\w*|sub\w*|baj\w*|duplic\w*|triplic\w*|doble|mitad|"
    r"multiplica\w*|divid\w*|cambia\w*|ajust\w*|modific\w*|pon(?:lo|la|le|me)?|"
    r"progresiv\w*|gradual\w*|barrido|compara\w*|restablec\w*|reinici\w*|"
    r"component\w*|espectral\w*|modos?|pulso\w*|ancho|sigma\d*|frecuenci\w*|amplitud\w*|"
    r"cerebro|ophanim|obsidian|boveda|archive|linea\s+de\s+tiempo|cronologia|timeline|"
    r"nebulosa|galaxia|estrella|spitzer|jwst|aladin|observatorio|ic\s*\d+|ngc\s*\d+|\bm\d{1,3}\b|"
    r"ventana|bloc\s+de\s+notas|notepad|vscode|matlab|"
    r"no\s+lo\s+veo|no\s+se\s+ve|no\s+aparece|todavia\s+no|pense\s+que\s+ya|"
    r"donde\s+lo\s+ubicaste|continua|retoma|en\s+lo\s+que\s+ibas|ese\s+mismo|el\s+anterior|cualquiera)\b",
    re.I,
)


def should_invoke_semantic_planner(
    text: str,
    state: ExecutiveOperationalState | None = None,
    *,
    fast_cmd: dict[str, Any] | None = None,
    local_plan: SemanticExecutivePlan | None = None,
) -> tuple[bool, str]:
    """Decide selectivamente si activar el planificador semántico LLM (V3 · Secciones 2 y 11).

    Evita añadir una llamada semántica obligatoria a saludos o preguntas conceptuales puras,
    pero la activa siempre que exista intención operativa, modificación de artefacto activo,
    referencia implícita, queja de resultado ausente o acción compuesta sin certeza local >= 0.85.
    """
    q = _fold_plain(text)
    if not q or len(q) < 2:
        return False, "empty"
    if _TRIVIAL_CONVERSATION_RE.match(q):
        return False, "trivial_greeting_or_ack"
    if fast_cmd is not None and fast_cmd.get("action") in {
        "hard_stop", "conference_mode", "silent_listening_mode", "chronos",
        "pause_speech", "resume_speech", "repeat_step", "next_step", "prev_step",
    }:
        return False, "deterministic_control_fast_cmd"
    if local_plan is not None and local_plan.confidence >= 0.85 and local_plan.actions:
        return False, "high_confidence_local_plan"

    # Negación explícita o pregunta puramente instructiva («¿cómo puedo abrir...?»)
    if re.match(r"^(?:no|nunca|jamas)\s+(?:abras?|abrir|minimices?|cierres?|elimines?|borres?|crees?|ejecutes?)\b", q):
        return False, "explicit_negation"
    if re.match(r"^(?:como\s+(?:puedo|se\s+puede|hago\s+para)|que\s+es\s+(?:un|una|el|la)\s+|por\s+que\s+|cual\s+es\s+la\s+definicion\s+de)\b", q):
        # A menos que pregunte por notas/proyectos/estado real de SERAPH
        if not re.search(r"\b(?:nota|notas|proyecto|boveda|obsidian|ophanim|simulacion|laboratorio|archivo|ventana)\b", q):
            return False, "pure_conceptual_question"

    has_active_sim = bool(
        state is not None and (state.canonical_lab_artifact or state.active_simulation or state.pending_simulation_spec)
    )
    has_active_ctx = bool(
        state is not None and (
            has_active_sim
            or state.active_document
            or state.active_project
            or state.last_search_results
            or state.active_window
            or state.last_failed_action
            or (state.active_goal and state.active_goal.pending_actions())
        )
    )

    if re.search(r"\b(?:mi|mis|nuestro|nuestra|nuestros|nuestras)\s+(?:apuntes?|notas?|documentos?|boveda|archivos?|investigaciones|proyectos?)\b", q):
        return True, "personal_artifact_reference"
    if _ACTION_OR_CONTEXT_SIGNAL_RE.search(q):
        return True, "semantic_action_or_artifact_signal"

    # Si hay contexto operativo activo de simulación y el usuario expresa un deseo/ajuste/comparación
    # o menciona números (dígitos o palabras en español) sobre la escena activa (V3 · Sección 2)
    if has_active_sim:
        if (
            re.search(r"\b\d+(?:[.,]\d+)?\b", q)
            or re.search(
                r"\b(?:uno|dos|tres|cuatro|cinco|seis|siete|ocho|nueve|diez|quince|veinte|treinta|cuarenta|cincuenta|cien|doscientos|"
                r"armonic\w*|resolucion|error|reconstrucci\w*|gordo|delgado|angosto|ancho|estrecho|alto|bajo|"
                r"mas\s+|menos\s+|solo\s+con|apenas|quedarm\w*|deja\w*|subiendo|bajando|poco\s+a\s+poco)\b",
                q,
            )
            or len(q.split()) <= 10
        ):
            if not re.match(r"^(?:que|quien|cuando|donde|por\s+que|como)\b", q):
                return True, "active_simulation_contextual_followup"

    if has_active_ctx and len(q.split()) <= 8 and re.search(r"\b(?:ese|esa|eso|aqui|alla|ahi|tambien|ahora|mejor|otra\s+vez|de\s+nuevo)\b", q):
        return True, "active_context_short_followup"

    return False, "conversational_direct"


def _extract_json_object(raw: str) -> dict[str, Any] | None:
    s = str(raw or "").strip()
    if not s:
        return None
    s = re.sub(r"^```(?:json)?\s*|\s*```$", "", s, flags=re.I).strip()
    try:
        obj = json.loads(s)
        return obj if isinstance(obj, dict) else None
    except Exception:
        pass
    m = re.search(r"\{[\s\S]*\}", s)
    if not m:
        return None
    try:
        obj = json.loads(m.group(0))
        return obj if isinstance(obj, dict) else None
    except Exception:
        return None


class StructuredUnavailable(RuntimeError):
    """Expose an error category without leaking provider responses or credentials."""


_structured_resume = 0.0


async def _call_gemini_structured_json(prompt: str, *, timeout_s: float = 5.0,
                                       schema=None, report_failure=False) -> str:
    """Llama directamente a Gemini en modo JSON estructurado reutilizando cliente HTTP (V3 · Sec. 2 y 11)."""
    import asyncio
    import time
    global _structured_resume
    try:
        from .. import config
        api_key = getattr(config, "GEMINI_API_KEY", "") or ""
        if not api_key or _structured_resume > time.monotonic():
            raise StructuredUnavailable("unavailable")
        from google.genai import types
        model_name = getattr(config, "GEMINI_MODEL_FAST", "") or "gemini-2.5-flash"

        def _sync_call() -> str:
            client = _get_reusable_genai_client(api_key)
            resp = client.models.generate_content(
                model=model_name,
                contents=prompt,
                config=types.GenerateContentConfig(
                    response_mime_type="application/json",
                    response_schema=schema,
                    temperature=0.05,
                    max_output_tokens=1600,
                    thinking_config=types.ThinkingConfig(thinking_budget=0) if model_name.startswith("gemini-2.5-flash") else None,
                ),
            )
            return str(getattr(resp, "text", "") or "").strip()

        return await asyncio.wait_for(asyncio.to_thread(_sync_call), timeout=timeout_s)
    except Exception as exc:
        from ..telemetry import record
        code = str(getattr(exc, "code", "") or ("timeout" if isinstance(exc, TimeoutError) else type(exc).__name__))
        if code in {"429","503"}:
            _structured_resume = time.monotonic() + (75 if code == "429" else 15)
        record("structured", "provider_json", 0, "warn", code)
        if report_failure:
            raise StructuredUnavailable(code) from exc
        return ""


async def _local_action_plan(text, tools, state, domain):
    """Keep the CPU prompt small and ground it in the registered tool schemas."""
    from .local_reasoning import local_json
    from ..tools import tool_registry
    tokens = set(re.findall(r"\w{4,}", _fold_plain(text)))
    ranks = []
    for name in tools:
        spec = tool_registry._tools.get(name)
        if spec is None:
            continue
        description = str(spec.description or "")
        overlap = len(tokens & set(re.findall(r"\w{4,}", _fold_plain(description))))
        prefix = name.split(".")[0]
        relevant = prefix in {"archive":["archive"], "windows":["os"], "lab":["sci3d","simulation","scene"]}.get(domain, [])
        keys = list((getattr(spec, "parameters", {}) or {}).get("properties", {}))
        ranks.append((overlap + int(relevant), name, ",".join(keys[:7])))
    if not ranks:
        return ""
    choices = sorted(ranks, key=lambda x: -x[0])[:9]
    active = state.canonical_lab_artifact or state.active_simulation or {}
    control_keys = list((active.get("parameters") or {}))[:10]
    catalog = "\n".join(f"{name}({keys})" for _, name, keys in choices)
    hint = ("Para consultar apuntes propios busca con archive.search. Copia en query solo el asunto solicitado. "
            if any(name == "archive.search" for _, name, _ in choices) else "")
    prompt = (
        f'Elige herramientas en orden. {hint}'
        'Respeta negaciones. No inventes rutas ni datos. JSON '
        '{"actions":[{"tool_name":"nombre","args":{"clave":"valor"}}]}\n'
        f'{catalog}\nControles: {control_keys}. Petición: {text}\nJSON:')
    return await local_json(prompt, tokens=210, timeout=63)


async def plan_with_llm(
    text: str,
    state: ExecutiveOperationalState,
    providers: Any = None,
    *,
    available_tools: list[str] | None = None,
    capability_manifest_block: str = "",
    active_artifact_contract: dict[str, Any] | None = None,
    target_domain: str = "",
    local_only: bool = False,
    timeout_s: float = 5.0,
) -> SemanticExecutivePlan | None:
    """Planificador semántico estructurado vía LLM con manifiesto de capacidades y contrato dinámico (V3 · Sec. 2-4)."""
    gen_fn = None
    if providers is not None:
        gen_fn = (
            getattr(providers, "complete_json_fast", None)
            or getattr(providers, "generate_short", None)
            or getattr(providers, "quick_complete", None)
        )

    eff_domain = target_domain or state.resolve_domain_for_utterance(text)
    ctx_str = state.build_prompt_context(target_domain=eff_domain) or "(Sin entidades activas en memoria operativa todavía)"
    tools_hint = ", ".join((available_tools or [])[:45])
    contract_block = ""
    if isinstance(active_artifact_contract, dict) and active_artifact_contract.get("parameters"):
        p_lines = []
        for it in active_artifact_contract["parameters"][:12]:
            rng = f" rango=[{it['min']}..{it['max']}]" if it.get("min") is not None and it.get("max") is not None else ""
            unit = f" unidad={it['unit']}" if it.get("unit") else ""
            p_lines.append(f"  - {it['key']}: valor_actual={it.get('value')}{unit}{rng} ({it.get('label', it['key'])})")
        contract_block = (
            f"\n[Contrato de parámetros del artefacto activo «{active_artifact_contract.get('title') or active_artifact_contract.get('artifact_id')}»]:\n"
            + "\n".join(p_lines)
            + f"\n  Operaciones admitidas: {', '.join(active_artifact_contract.get('allowed_ops') or [])}\n"
        )
    manifest_section = (
        f"[Manifiesto de capacidades contextuales]:\n{capability_manifest_block}\n\n"
        if capability_manifest_block
        else (f"[Herramientas autorizadas]: {tools_hint}\n\n" if tools_hint else "")
    )
    prompt = (
        f"{_LLM_PLANNER_SCHEMA_PROMPT}\n\n"
        f"[Dominio operativo inferido]: {eff_domain or 'general'}\n"
        f"[Estado operativo verificado]:\n{ctx_str}\n"
        f"{contract_block}\n"
        f"{manifest_section}"
        f"[Solicitud del usuario]: {normalize_stt_concepts(text)}\nJSON:"
    )
    raw_out = ""
    try:
        import asyncio
        if local_only:
            pass
        elif gen_fn is not None:
            raw_out = str(await asyncio.wait_for(gen_fn(prompt), timeout=timeout_s) or "")
        else:
            raw_out = await _call_gemini_structured_json(prompt, timeout_s=timeout_s)
    except Exception:
        raw_out = ""
    if not raw_out and available_tools and providers is not None and (gen_fn is None or local_only):
        raw_out = await _local_action_plan(text, available_tools, state, eff_domain)

    parsed = _extract_json_object(str(raw_out or ""))
    if not parsed:
        return None
    intent = str(parsed.get("resolved_intent") or "conversation").strip()
    if intent not in VALID_INTENTS:
        return None

    # Filtrar contra herramientas autorizadas si se proporcionó lista cerrada de capacidades
    allowed_set = set(available_tools or [])
    if any(not isinstance(parsed.get(k, []), list) for k in (
            "actions", "referenced_entities", "required_capabilities", "constraints",
            "expected_artifacts", "dependencies", "success_criteria", "ambiguities")):
        return None
    if not isinstance(parsed.get("expected_visual_state", {}), dict):
        return None
    try:
        confidence = float(parsed.get("confidence", .78))
    except (TypeError, ValueError, OverflowError):
        return None
    if not 0 <= confidence <= 1:
        return None
    raw_actions = parsed.get("actions", [])
    if any(not isinstance(a, dict) or not a.get("tool_name") for a in raw_actions):
        return None
    filtered_actions: list[dict[str, Any]] = []
    for act in raw_actions:
        tname = str(act.get("tool_name") or "").replace("__", ".")
        if not isinstance(act.get("args", {}), dict):
            return None
        act = {**act, "tool_name": tname, "args":dict(act.get("args", {}))}
        if allowed_set and tname not in allowed_set:
            return None
        filtered_actions.append(act)

    # Review the effects of the proposed plan, not the prose of the model.
    from .grounded_requests import reconcile_effects
    filtered_actions = reconcile_effects(text, filtered_actions, state, allowed_set)
    if filtered_actions is None:
        return None
    # Bind dependent operations to the actual output even if the model copied an old ID.
    previous = ""
    show_document = bool(re.search(
        r"\b(?:muestra\w*|abr\w*|dejame viendo|quiero ver)\b.{0,50}\b(?:obsidian|documento|nota|proyecto)\b",
        _fold_plain(text)))
    if (show_document and filtered_actions and filtered_actions[-1]["tool_name"] in
            {"archive.create_research_line", "archive.create_note", "archive.update_note"}
            and (not allowed_set or "archive.open_note" in allowed_set)):
        filtered_actions.append({"tool_name":"archive.open_note", "args":{}, "title":"Mostrar el documento resultante"})
    writes = {"archive.create_research_line", "archive.create_note", "archive.update_note"}
    seen = set()
    for i, act in enumerate(filtered_actions, 1):
        name = act["tool_name"]
        ident = str(act.get("action_id") or f"s{i}")
        act["action_id"] = ident
        if ident in seen or not isinstance(act.get("args", {}), dict):
            return None
        if name in writes:
            previous = ident
            act["max_retries"] = 0
        if previous and show_document and name == "archive.open_note" and not act.get("from_step"):
            act["from_step"] = previous
        if name == "archive.open_note":
            act.setdefault("args", {})["require_visible"] = True
        if not isinstance(act.get("depends_on", []), list):
            return None
        deps = list(act.get("depends_on") or [])
        if act.get("from_step") and act["from_step"] not in deps:
            deps.append(act["from_step"])
        if any(not isinstance(d, str) or d not in seen for d in deps):
            return None
        act["depends_on"] = deps
        seen.add(ident)
    if filtered_actions and intent == "conversation":
        intent = "compound_workflow"

    plan = SemanticExecutivePlan(
        goal_id=f"goal-{uuid4().hex[:8]}",
        original_request=text.strip(),
        resolved_intent=intent,
        referenced_entities=list(parsed.get("referenced_entities") or []),
        required_capabilities=[str(x) for x in (parsed.get("required_capabilities") or [])],
        constraints=[str(x) for x in (parsed.get("constraints") or [])],
        expected_artifacts=[str(x) for x in (parsed.get("expected_artifacts") or [])],
        expected_visual_state=dict(parsed.get("expected_visual_state") or {}),
        actions=filtered_actions,
        dependencies=list(parsed.get("dependencies") or []),
        success_criteria=[str(x) for x in (parsed.get("success_criteria") or [])],
        confidence=confidence,
        ambiguities=[str(x) for x in (parsed.get("ambiguities") or [])],
        planner_source="llm_structured",
    )
    ok, errs = validate_semantic_plan(plan, user_text=text)
    state.record_decision(
        "llm_semantic_plan",
        f"intent={plan.resolved_intent} actions={len(plan.actions)} valid={ok}",
        goal_id=plan.goal_id,
        metadata={"errors": errs[:4], "domain": eff_domain},
    )
    if plan.resolved_intent == "conversation" and not plan.actions:
        return plan
    return plan if ok and (plan.actions or plan.ambiguities) else None


class SemanticPlanner:
    """Fachada unificada de planificación semántica general (síncrona y asíncrona · V3 Sección 2)."""

    def plan_sync(
        self,
        text: str,
        state: ExecutiveOperationalState | None = None,
    ) -> SemanticExecutivePlan | None:
        return infer_semantic_plan_local(text, state)

    async def plan_async(
        self,
        text: str,
        state: ExecutiveOperationalState,
        *,
        providers: Any = None,
        available_tools: list[str] | None = None,
        capability_manifest_block: str = "",
        active_artifact_contract: dict[str, Any] | None = None,
        target_domain: str = "",
        fast_cmd: dict[str, Any] | None = None,
        allow_llm_fallback: bool = True,
        force_llm: bool = False,
        local_only: bool = False,
        timeout_s: float = 5.0,
    ) -> SemanticExecutivePlan | None:
        """Ejecuta resolución local inmediata y escala al planificador LLM cuando la certeza local < 0.85."""
        local = infer_semantic_plan_local(text, state)
        if not force_llm and local is not None and local.confidence >= 0.85 and local.actions:
            return local
        if not allow_llm_fallback:
            return local
        invoke_llm, _reason = (True, "forced") if force_llm else should_invoke_semantic_planner(
            text, state, fast_cmd=fast_cmd, local_plan=local
        )
        if not invoke_llm:
            return local
        llm_plan = await plan_with_llm(
            text,
            state,
            providers,
            available_tools=available_tools,
            capability_manifest_block=capability_manifest_block,
            active_artifact_contract=active_artifact_contract,
            target_domain=target_domain,
            local_only=local_only,
            timeout_s=timeout_s,
        )
        if llm_plan is not None and (llm_plan.actions or llm_plan.resolved_intent == "conversation" or llm_plan.ambiguities):
            return llm_plan
        return local


semantic_planner = SemanticPlanner()
