"""Registro de herramientas `archive.*` en el ToolRegistry de SERAPH (Sección 11).

Permite invocar todas las operaciones de Neural Archive por voz o texto natural,
ejecutar realmente la herramienta, verificar su resultado y confirmar éxito o fallo.
"""
from __future__ import annotations

import re
from typing import Any

from .engine import NeuralArchiveEngine, get_neural_archive_engine

ARCHIVE_QUERY_RE = re.compile(
    r"\b(neural\s+archive|ophanim|obsidian|b[oó]veda|archivo\s+neural|"
    r"campo\s+(?:phi|fi|Φ)|proyecto\s+(?:phi|fi|Φ)|"
    r"[aá]rbol\s+(?:de\s+)?(?:investigaci[oó]n|competencias|trabajo|phi|fi|Φ)|"
    r"prerrequisitos?|competencias?|hitos?|contradicci[oó]n(?:es)?|"
    r"registra(?:r)?\s+(?:esta\s+|la\s+)?(?:deducci[oó]n|sesi[oó]n|contradicci[oó]n|nota|evidencia|avances?)|"
    r"busca(?:r)?\s+(?:todas?\s+las?\s+)?notas?|notas?\s+relacionadas?|"
    r"d[oó]nde\s+nos\s+quedamos|sesi[oó]n\s+de\s+estudio|tareas?\s+pendientes?|"
    r"enfoca(?:r)?\s+(?:el\s+)?(?:c[uú]mulo|nodo|dominio)|"
    r"neural\s+brain|cerebro\s+neuronal|knowledge\s+universe|universo\s+del?\s+conocimiento|"
    r"l[ií]nea\s+temporal|timeline|knowledge\s+graph|grafo\s+(?:de\s+conocimiento|cognitivo))\b",
    re.I,
)


def _eng(ctx: dict[str, Any]) -> NeuralArchiveEngine:
    custom = ctx.get("archive_engine")
    if isinstance(custom, NeuralArchiveEngine):
        return custom
    return get_neural_archive_engine(start_watcher=True)


def _wrap(res: dict[str, Any], summary: str, *, ui_events: list[dict[str, Any]] | None = None) -> dict[str, Any]:
    return {
        "ok": bool(res.get("ok", True)),
        "summary": summary,
        "data": res,
        "ui_events": list(ui_events or []),
    }


def register_neural_archive_tools(registry: Any, ToolSpec: Any) -> None:
    """Registra el conjunto completo de herramientas `archive.*` en SERAPH."""

    async def h_search(args: dict[str, Any], ctx: dict[str, Any]) -> dict[str, Any]:
        e = _eng(ctx)
        q = str(args.get("query") or "")
        flt = args.get("filters") if isinstance(args.get("filters"), dict) else None
        lim = int(args.get("limit") or 10)
        res = e.search(q, filters=flt, limit=lim)
        rag = e.build_rag_context(q, filters=flt, max_passages=min(4, lim))
        data = {**res, "rag_passages": rag["passages"], "rag_context_block": rag["context_block"]}
        return _wrap(data, f"Encontradas {res.get('count', 0)} notas en Neural Archive para «{q}».")

    async def h_read_note(args: dict[str, Any], ctx: dict[str, Any]) -> dict[str, Any]:
        res = _eng(ctx).read_note(str(args.get("note_id") or ""))
        return _wrap(res, f"Nota leída: {res['note']['title']} ({res['note']['rel_path']}).")

    async def h_create_note(args: dict[str, Any], ctx: dict[str, Any]) -> dict[str, Any]:
        data = args.get("data") if isinstance(args.get("data"), dict) else args
        res = _eng(ctx).create_note(data, actor="seraph", idempotency_key=args.get("idempotency_key"))
        return _wrap(res, f"Nota creada en {res['rel_path']} (id={res['note_id']}).")

    async def h_update_note(args: dict[str, Any], ctx: dict[str, Any]) -> dict[str, Any]:
        changes = args.get("changes") if isinstance(args.get("changes"), dict) else {
            k: v for k, v in args.items() if k not in {"note_id", "expected_revision", "idempotency_key"}
        }
        res = _eng(ctx).update_note(
            str(args.get("note_id") or ""),
            changes,
            expected_revision=args.get("expected_revision"),
            actor="seraph",
            idempotency_key=args.get("idempotency_key"),
        )
        return _wrap(res, f"Nota {res['note_id']} actualizada (rev={res['revision']}).")

    async def h_link_entities(args: dict[str, Any], ctx: dict[str, Any]) -> dict[str, Any]:
        res = _eng(ctx).link_entities(
            str(args.get("source_id") or ""),
            str(args.get("target_id") or ""),
            str(args.get("relation") or "related_to"),
            justification=str(args.get("justification") or ""),
            ai_proposed=bool(args.get("ai_proposed", True)),
            actor="seraph",
        )
        return _wrap(res, f"Relación {res['source_id']} -[{res['relation']}]-> {res['target_id']} registrada.")

    async def h_get_project(args: dict[str, Any], ctx: dict[str, Any]) -> dict[str, Any]:
        res = _eng(ctx).get_project(str(args.get("project_id") or "project-phi"))
        return _wrap(res, f"Proyecto {res['title']} ({res['counts']['milestones']} hitos).")

    async def h_get_project_tree(args: dict[str, Any], ctx: dict[str, Any]) -> dict[str, Any]:
        res = _eng(ctx).get_project_tree(str(args.get("project_id") or "project-phi"))
        return _wrap(res, f"Árbol de investigación {res['title']} ({len(res['nodes'])} hitos).")

    async def h_create_milestone(args: dict[str, Any], ctx: dict[str, Any]) -> dict[str, Any]:
        data = args.get("data") if isinstance(args.get("data"), dict) else {
            k: v for k, v in args.items() if k not in {"project_id", "idempotency_key"}
        }
        res = _eng(ctx).create_milestone(
            str(args.get("project_id") or "project-phi"),
            data,
            actor="seraph",
            idempotency_key=args.get("idempotency_key"),
        )
        return _wrap(res, f"Hito {res['milestone_id']} creado en {res['project_id']}.")

    async def h_update_milestone(args: dict[str, Any], ctx: dict[str, Any]) -> dict[str, Any]:
        res = _eng(ctx).update_milestone(
            str(args.get("milestone_id") or ""),
            status=args.get("status"),
            evidence=args.get("evidence"),
            validated=args.get("validated"),
            human_reviewed=bool(args.get("human_reviewed", False)),
            weight=args.get("weight"),
            note_append=str(args.get("note_append") or ""),
            expected_revision=args.get("expected_revision"),
            actor="seraph",
        )
        return _wrap(res, f"Hito {res['milestone_id']} actualizado a estado {res['status']}.")

    async def h_get_progress(args: dict[str, Any], ctx: dict[str, Any]) -> dict[str, Any]:
        res = _eng(ctx).get_progress(str(args.get("project_id") or "project-phi"))
        return _wrap(res, f"Progreso ponderado de {res['title']}: {res['progress_pct']} %.")

    async def h_record_session(args: dict[str, Any], ctx: dict[str, Any]) -> dict[str, Any]:
        sdata = args.get("session_data") if isinstance(args.get("session_data"), dict) else args
        res = _eng(ctx).record_session(
            sdata,
            actor="seraph",
            confirmed=bool(args.get("confirmed", True)),
            idempotency_key=args.get("idempotency_key"),
        )
        return _wrap(res, f"Sesión registrada: {res.get('title') or res.get('status')}.")

    async def h_register_contradiction(args: dict[str, Any], ctx: dict[str, Any]) -> dict[str, Any]:
        cdata = args.get("data") if isinstance(args.get("data"), dict) else {
            k: v for k, v in args.items() if k != "project_id"
        }
        res = _eng(ctx).register_contradiction(str(args.get("project_id") or "project-phi"), cdata, actor="seraph")
        return _wrap(res, f"Contradicción registrada ({res['contradiction_id']}).")

    async def h_get_learning_deps(args: dict[str, Any], ctx: dict[str, Any]) -> dict[str, Any]:
        res = _eng(ctx).get_learning_dependencies(str(args.get("concept_id") or ""))
        return _wrap(res, f"Dependencias de aprendizaje consultadas para {args.get('concept_id')}.")

    async def h_find_related(args: dict[str, Any], ctx: dict[str, Any]) -> dict[str, Any]:
        res = _eng(ctx).find_related_concepts(str(args.get("concept_id") or ""), hops=int(args.get("hops") or 2))
        return _wrap(res, f"Conceptos relacionados obtenidos para {args.get('concept_id')}.")

    async def h_get_pending_tasks(args: dict[str, Any], ctx: dict[str, Any]) -> dict[str, Any]:
        res = _eng(ctx).get_pending_tasks(project=args.get("project"))
        return _wrap(res, f"{res.get('count', 0)} tareas pendientes encontradas en Neural Archive.")

    async def h_open_view(args: dict[str, Any], ctx: dict[str, Any]) -> dict[str, Any]:
        res = _eng(ctx).open_view(
            str(args.get("view_id") or "ophanim"),
            args.get("context") if isinstance(args.get("context"), dict) else {},
        )
        return _wrap(res, f"Vista {res['view_id']} solicitada en Obsidian Ophanim.")

    async def h_reopen_milestone(args: dict[str, Any], ctx: dict[str, Any]) -> dict[str, Any]:
        res = _eng(ctx).reopen_milestone(
            str(args.get("milestone_id") or ""),
            reason=str(args.get("reason") or ""),
            target_status=str(args.get("status") or "needs-reformulation"),
            actor="seraph",
        )
        return _wrap(res, f"Hito {res['milestone_id']} reabierto ({res['status']}).")

    async def h_focus_node(args: dict[str, Any], ctx: dict[str, Any]) -> dict[str, Any]:
        res = _eng(ctx).focus_node(
            str(args.get("target") or args.get("node_id") or ""),
            mode=args.get("mode"),
            domain=args.get("domain"),
            actor="seraph",
        )
        return _wrap(res, f"Enfoque 3D solicitado sobre «{res.get('title') or res.get('target')}» en Ophanim.")

    async def h_get_workspace_context(args: dict[str, Any], ctx: dict[str, Any]) -> dict[str, Any]:
        res = _eng(ctx).get_workspace_context()
        return _wrap(res, f"Contexto actual de Ophanim: modo={res.get('mode')}, nodo={res.get('selected_id') or 'ninguno'}.")

    tools = [
        ToolSpec(
            name="archive.search",
            family="archive",
            permission="reversible",
            description="Busca notas, conceptos, ecuaciones, hitos o sesiones en SERAPH Neural Archive (búsqueda híbrida FTS5 + semántica + grafo).",
            parameters={
                "type": "object",
                "properties": {
                    "query": {"type": "string", "description": "Consulta textual o conceptual."},
                    "filters": {"type": "object", "description": "Filtros opcionales: domain, entity_type, project, status."},
                    "limit": {"type": "integer", "description": "Número máximo de resultados (por defecto 10)."},
                },
                "required": ["query"],
            },
            handler=h_search,
        ),
        ToolSpec(
            name="archive.read_note",
            family="archive",
            permission="reversible",
            description="Lee el contenido completo, metadatos YAML, revisión y relaciones de una nota en Neural Archive por ID, ruta relativa o título.",
            parameters={
                "type": "object",
                "properties": {"note_id": {"type": "string"}},
                "required": ["note_id"],
            },
            handler=h_read_note,
        ),
        ToolSpec(
            name="archive.create_note",
            family="archive",
            permission="reversible",
            description="Crea una nueva nota canónica Markdown con ID persistente, propiedades YAML validadas y procedencia en Neural Archive.",
            parameters={
                "type": "object",
                "properties": {
                    "title": {"type": "string"},
                    "type": {"type": "string", "description": "concept, equation, theorem, proof, hypothesis, deduction, task, competency, evidence, decision, etc."},
                    "domain": {"type": "string", "description": "physics, mathematics, engineering, research, projects, academic, library, cognitive-memory, seraph-memory."},
                    "project": {"type": "string"},
                    "body": {"type": "string"},
                    "epistemic_status": {"type": "string"},
                    "provenance": {"type": "string"},
                    "references": {"type": "array", "items": {"type": "string"}},
                },
                "required": ["title"],
            },
            handler=h_create_note,
        ),
        ToolSpec(
            name="archive.update_note",
            family="archive",
            permission="reversible",
            description="Actualiza metadatos o añade contenido a una nota existente verificando `expected_revision` (escritura atómica con respaldo).",
            parameters={
                "type": "object",
                "properties": {
                    "note_id": {"type": "string"},
                    "changes": {"type": "object"},
                    "expected_revision": {"type": "string"},
                },
                "required": ["note_id", "changes"],
            },
            handler=h_update_note,
        ),
        ToolSpec(
            name="archive.link_entities",
            family="archive",
            permission="reversible",
            description="Crea una relación semántica explícita (requires, depends_on, derives_from, supports, contradicts, applies_to, belongs_to, references, extends, supersedes, related_to).",
            parameters={
                "type": "object",
                "properties": {
                    "source_id": {"type": "string"},
                    "target_id": {"type": "string"},
                    "relation": {"type": "string"},
                    "justification": {"type": "string"},
                    "ai_proposed": {"type": "boolean"},
                },
                "required": ["source_id", "target_id", "relation"],
            },
            handler=h_link_entities,
        ),
        ToolSpec(
            name="archive.get_project",
            family="archive",
            permission="reversible",
            description="Obtiene el estado real, hitos, contradicciones, cuestiones abiertas y avance ponderado de una investigación o proyecto (p. ej. project-phi).",
            parameters={
                "type": "object",
                "properties": {"project_id": {"type": "string"}},
                "required": ["project_id"],
            },
            handler=h_get_project,
        ),
        ToolSpec(
            name="archive.get_project_tree",
            family="archive",
            permission="reversible",
            description="Devuelve el árbol dirigido completo de etapas, hitos, dependencias y contradicciones de una investigación.",
            parameters={
                "type": "object",
                "properties": {"project_id": {"type": "string"}},
                "required": ["project_id"],
            },
            handler=h_get_project_tree,
        ),
        ToolSpec(
            name="archive.create_milestone",
            family="archive",
            permission="reversible",
            description="Añade un nuevo hito con peso positivo y dependencias acíclicas al árbol de una investigación.",
            parameters={
                "type": "object",
                "properties": {
                    "project_id": {"type": "string"},
                    "title": {"type": "string"},
                    "weight": {"type": "number"},
                    "dependencies": {"type": "array", "items": {"type": "string"}},
                    "objective": {"type": "string"},
                    "criteria": {"type": "string"},
                },
                "required": ["project_id", "title"],
            },
            handler=h_create_milestone,
        ),
        ToolSpec(
            name="archive.update_milestone",
            family="archive",
            permission="reversible",
            description="Actualiza estado, evidencias o notas de un hito de investigación (sin validar sin evidencias ni revisión humana).",
            parameters={
                "type": "object",
                "properties": {
                    "milestone_id": {"type": "string"},
                    "status": {"type": "string"},
                    "evidence": {"type": "array", "items": {"type": "string"}},
                    "validated": {"type": "boolean"},
                    "human_reviewed": {"type": "boolean"},
                    "note_append": {"type": "string"},
                    "expected_revision": {"type": "string"},
                },
                "required": ["milestone_id"],
            },
            handler=h_update_milestone,
        ),
        ToolSpec(
            name="archive.get_progress",
            family="archive",
            permission="reversible",
            description="Calcula el avance ponderado P = 100 * sum(w_i*v_i)/sum(w_i) de una investigación a partir de hitos validados con evidencia.",
            parameters={
                "type": "object",
                "properties": {"project_id": {"type": "string"}},
                "required": ["project_id"],
            },
            handler=h_get_progress,
        ),
        ToolSpec(
            name="archive.record_session",
            family="archive",
            permission="reversible",
            description="Registra una sesión de estudio o trabajo científico separando lo dicho por el usuario, lo generado por SERAPH y fuentes verificables.",
            parameters={
                "type": "object",
                "properties": {
                    "topic": {"type": "string"},
                    "summary": {"type": "string"},
                    "concepts": {"type": "array", "items": {"type": "string"}},
                    "equations": {"type": "array", "items": {"type": "string"}},
                    "deductions": {"type": "array", "items": {"type": "string"}},
                    "decisions": {"type": "array", "items": {"type": "string"}},
                    "hypotheses": {"type": "array", "items": {"type": "string"}},
                    "open_problems": {"type": "array", "items": {"type": "string"}},
                    "tasks": {"type": "array", "items": {"type": "string"}},
                    "project": {"type": "string"},
                    "user_stated": {"type": "array", "items": {"type": "string"}},
                    "seraph_generated": {"type": "array", "items": {"type": "string"}},
                    "verified_sources": {"type": "array", "items": {"type": "string"}},
                },
                "required": ["topic"],
            },
            handler=h_record_session,
        ),
        ToolSpec(
            name="archive.register_contradiction",
            family="archive",
            permission="reversible",
            description="Registra una contradicción o restricción científica en un proyecto y reabre los hitos afectados si correspondiera.",
            parameters={
                "type": "object",
                "properties": {
                    "project_id": {"type": "string"},
                    "title": {"type": "string"},
                    "description": {"type": "string"},
                    "scope": {"type": "string"},
                    "affected_milestones": {"type": "array", "items": {"type": "string"}},
                    "sources": {"type": "array", "items": {"type": "string"}},
                },
                "required": ["project_id", "title"],
            },
            handler=h_register_contradiction,
        ),
        ToolSpec(
            name="archive.get_learning_dependencies",
            family="archive",
            permission="reversible",
            description="Consulta la ruta ordenada de prerrequisitos y competencias faltantes para estudiar un concepto o disciplina.",
            parameters={
                "type": "object",
                "properties": {"concept_id": {"type": "string"}},
                "required": ["concept_id"],
            },
            handler=h_get_learning_deps,
        ),
        ToolSpec(
            name="archive.find_related_concepts",
            family="archive",
            permission="reversible",
            description="Encuentra relaciones semánticas explícitas y conceptos vecinos en el grafo cognitivo para una entidad.",
            parameters={
                "type": "object",
                "properties": {
                    "concept_id": {"type": "string"},
                    "hops": {"type": "integer"},
                },
                "required": ["concept_id"],
            },
            handler=h_find_related,
        ),
        ToolSpec(
            name="archive.get_pending_tasks",
            family="archive",
            permission="reversible",
            description="Lista tareas pendientes reales extraídas de las notas y proyectos de Neural Archive.",
            parameters={
                "type": "object",
                "properties": {"project": {"type": "string"}},
            },
            handler=h_get_pending_tasks,
        ),
        ToolSpec(
            name="archive.open_view",
            family="archive",
            permission="reversible",
            description="Abre una vista en Obsidian Ophanim (ophanim, neural-brain, knowledge-universe, research-tree, competency-tree, timeline, note) con contexto opcional.",
            parameters={
                "type": "object",
                "properties": {
                    "view_id": {"type": "string", "description": "ophanim | neural-brain | knowledge-universe | research-tree | competency-tree | timeline | note"},
                    "context": {"type": "object", "description": "p. ej. {project_id, domain, note_id, rel_path}"},
                },
                "required": ["view_id"],
            },
            handler=h_open_view,
        ),
        ToolSpec(
            name="archive.reopen_milestone",
            family="archive",
            permission="reversible",
            description="Reabre un hito validado o en revisión de una investigación registrando el motivo y recalculando el avance ponderado.",
            parameters={
                "type": "object",
                "properties": {
                    "milestone_id": {"type": "string"},
                    "reason": {"type": "string"},
                    "status": {"type": "string", "description": "needs-reformulation | in-progress | pending | blocked"},
                },
                "required": ["milestone_id"],
            },
            handler=h_reopen_milestone,
        ),
        ToolSpec(
            name="archive.focus_node",
            family="archive",
            permission="reversible",
            description="Enfoca la cámara 3D de Ophanim sobre un nodo, entidad, investigación o cúmulo de dominio (p. ej. matemáticas, física, project-phi).",
            parameters={
                "type": "object",
                "properties": {
                    "target": {"type": "string", "description": "ID de nodo, título o dominio."},
                    "mode": {"type": "string", "description": "Modo opcional a activar."},
                    "domain": {"type": "string", "description": "Dominio opcional."},
                },
                "required": ["target"],
            },
            handler=h_focus_node,
        ),
        ToolSpec(
            name="archive.get_workspace_context",
            family="archive",
            permission="reversible",
            description="Consulta qué vista, dominio, investigación y entidad tiene seleccionada actualmente el usuario en Obsidian Ophanim.",
            parameters={"type": "object", "properties": {}},
            handler=h_get_workspace_context,
        ),
    ]
    for spec in tools:
        registry.register(spec)


def _fold_text(text: str) -> str:
    import unicodedata

    clean = "".join(c for c in unicodedata.normalize("NFD", str(text or "").strip()) if not unicodedata.combining(c))
    clean = re.sub(r"^[¿¡\s]+", "", clean)
    clean = re.sub(r"^(?:hola\s+|oye\s+|ok\s+)?seraph\s*[,.:;!¡¿?]*\s*", "", clean, flags=re.I)
    return re.sub(r"[¿?¡!.,;]+$", "", clean).strip().lower()


def parse_archive_fast_command(text: str) -> dict[str, Any] | None:
    """Enruta determinísticamente órdenes directas de Neural Archive por voz o texto."""
    q = _fold_text(text)
    if not q:
        return None

    # 1. Abrir árbol de competencias (por dominio opcional)
    m_comp_open = re.search(
        r"\b(?:abre|abreme|muestra|muestrame|ver|ir\s+al?)\s+(?:el\s+)?[aá]rbol\s+de\s+competencias(?:\s+de\s+([a-záéíóúñ\s]+))?",
        q,
    )
    if m_comp_open:
        dom_raw = (m_comp_open.group(1) or "").strip()
        dom_map = {
            "matematicas": "mathematics", "matematica": "mathematics",
            "fisica": "physics", "ingenieria": "engineering",
            "investigacion": "research", "proyectos": "projects",
            "formacion": "academic", "academico": "academic",
        }
        dom = dom_map.get(dom_raw.split()[0], None) if dom_raw else None
        return {
            "action": "archive_tool",
            "tool_name": "archive.open_view",
            "tool_args": {"view_id": "competency-tree", "context": {"domain": dom} if dom else {}},
            "intent_class": "ACTION",
            "requires_ack": False,
        }

    # 2. Abrir vistas 3D / Árboles / Timeline
    if re.search(r"\b(?:abre|abreme|muestra|muestrame|actualiza)\s+(?:el\s+)?(?:[aá]rbol\s+de\s+investigaci[oó]n(?:\s+(?:del?\s+)?(?:campo\s+)?(?:phi|fi))?|proyecto\s+(?:phi|fi))\b", q):
        return {
            "action": "archive_tool",
            "tool_name": "archive.open_view",
            "tool_args": {"view_id": "research-tree", "context": {"project_id": "project-phi"}},
            "intent_class": "ACTION",
            "requires_ack": False,
        }
    if re.search(r"\b(?:abre|abreme|muestra|muestrame)\s+(?:el\s+)?(?:neural\s+archive|ophanim|panel\s+ophanim|boveda\s+en\s+obsidian)\b", q):
        return {
            "action": "archive_tool",
            "tool_name": "archive.open_view",
            "tool_args": {"view_id": "ophanim", "context": {}},
            "intent_class": "ACTION",
            "requires_ack": False,
        }
    if re.search(r"\b(?:abre|abreme|muestra|muestrame)\s+(?:el\s+)?(?:neural\s+brain|cerebro\s+neuronal|knowledge\s+graph|grafo\s+(?:de\s+conocimiento|cognitivo))\b", q):
        return {
            "action": "archive_tool",
            "tool_name": "archive.open_view",
            "tool_args": {"view_id": "neural-brain", "context": {}},
            "intent_class": "ACTION",
            "requires_ack": False,
        }
    if re.search(r"\b(?:abre|abreme|muestra|muestrame)\s+(?:el\s+)?(?:knowledge\s+universe|universo\s+(?:del?\s+)?conocimiento)\b", q):
        return {
            "action": "archive_tool",
            "tool_name": "archive.open_view",
            "tool_args": {"view_id": "knowledge-universe", "context": {}},
            "intent_class": "ACTION",
            "requires_ack": False,
        }
    if re.search(r"\b(?:abre|abreme|muestra|muestrame)\s+(?:la\s+|el\s+)?(?:linea\s+temporal|timeline)\b", q):
        return {
            "action": "archive_tool",
            "tool_name": "archive.open_view",
            "tool_args": {"view_id": "timeline", "context": {}},
            "intent_class": "ACTION",
            "requires_ack": False,
        }

    # 2b. Enfocar cúmulo o nodo en Ophanim 3D
    m_focus = re.search(r"\b(?:enfoca|centra|ir\s+al?)\s+(?:el\s+)?(?:cumulo\s+de\s+|dominio\s+de\s+|nodo\s+de\s+|nodo\s+|cumulo\s+)?(.+)$", q)
    if m_focus and re.search(r"\b(cumulo|nodo|dominio|matematicas|fisica|ingenieria|investigacion|proyectos|phi|fi|ophanim|gravitacion)\b", q):
        return {
            "action": "archive_tool",
            "tool_name": "archive.focus_node",
            "tool_args": {"target": m_focus.group(1).strip()},
            "intent_class": "ACTION",
            "requires_ack": False,
        }

    # 2c. Recuperar última sesión de estudio
    if re.search(r"\b(?:recupera|muestrame|cual\s+fue|abre)\s+(?:nuestra\s+|la\s+)?ultima\s+sesion(?:\s+de\s+estudio)?\b", q):
        return {
            "action": "archive_tool",
            "tool_name": "archive.search",
            "tool_args": {"query": "", "filters": {"entity_type": "study-session"}, "limit": 3},
            "intent_class": "ACTION",
            "requires_ack": False,
        }

    # 3. Buscar notas o conocimiento aprendido en Neural Archive
    m_search = re.search(
        r"\b(?:busca|buscar|encuentra|muestrame)\s+(?:todas?\s+las?\s+notas?|las?\s+notas?|todo\s+lo\s+que\s+hemos\s+aprendido)\s+(?:relacionadas?\s+con|sobre|de)\s+(.+)$",
        q,
    )
    if m_search:
        return {
            "action": "archive_tool",
            "tool_name": "archive.search",
            "tool_args": {"query": m_search.group(1).strip(), "limit": 8},
            "intent_class": "ACTION",
            "requires_ack": False,
        }

    # 4. Consultar prerrequisitos / ruta de aprendizaje
    m_prereq = re.search(
        r"\b(?:que\s+)?prerrequisitos?\s+(?:necesito\s+para\s+(?:estudiar|aprender|entender)\s+|de\s+|para\s+)(.+)$",
        q,
    )
    if m_prereq:
        return {
            "action": "archive_tool",
            "tool_name": "archive.get_learning_dependencies",
            "tool_args": {"concept_id": m_prereq.group(1).strip()},
            "intent_class": "ACTION",
            "requires_ack": False,
        }

    # 5. Progreso del proyecto Phi
    if re.search(r"\b(?:progreso|avance|estado|hitos)\s+(?:del?\s+)?(?:proyecto\s+|campo\s+)?(?:phi|fi)\b", q):
        return {
            "action": "archive_tool",
            "tool_name": "archive.get_progress",
            "tool_args": {"project_id": "project-phi"},
            "intent_class": "ACTION",
            "requires_ack": False,
        }

    # 6. Tareas pendientes en Neural Archive
    if re.search(r"\b(?:tareas?\s+pendientes?)\b.*\b(?:archive|boveda|obsidian|phi|fi|archivo|investigacion)\b|\b(?:muestrame|cuales\s+son)\s+(?:mis\s+|las\s+)?tareas?\s+pendientes?\b", q):
        return {
            "action": "archive_tool",
            "tool_name": "archive.get_pending_tasks",
            "tool_args": {},
            "intent_class": "ACTION",
            "requires_ack": False,
        }

    return None


def execute_archive_fast_command(cmd: dict[str, Any], engine: NeuralArchiveEngine | None = None) -> dict[str, Any]:
    """Ejecuta realmente la herramienta de Neural Archive y devuelve confirmación verificable."""
    eng = engine or get_neural_archive_engine(start_watcher=True)
    tname = str(cmd.get("tool_name") or "")
    args = dict(cmd.get("tool_args") or {})
    try:
        if tname == "archive.open_view":
            res = eng.open_view(str(args.get("view_id") or "ophanim"), args.get("context"))
            conn_msg = "abierta en Obsidian" if res["obsidian_connected"] else "encolada para abrirse al conectar Obsidian"
            return {"ok": True, "result": res, "reply": f"Vista {res['view_id']} de Neural Archive {conn_msg}."}
        if tname == "archive.focus_node":
            res = eng.focus_node(str(args.get("target") or ""), mode=args.get("mode"), domain=args.get("domain"))
            if not res.get("ok"):
                return {"ok": False, "result": res, "reply": f"No encontré el nodo o cúmulo «{args.get('target')}» en Neural Archive."}
            conn_msg = "enfocado en Obsidian Ophanim" if res["obsidian_connected"] else "encolado para enfocar al conectar Obsidian"
            return {"ok": True, "result": res, "reply": f"Cúmulo/nodo «{res['title']}» {conn_msg}."}
        if tname == "archive.get_workspace_context":
            res = eng.get_workspace_context()
            return {"ok": True, "result": res, "reply": f"Ophanim está en modo {res.get('mode')} (nodo activo: {res.get('selected_title') or res.get('selected_id') or 'ninguno'})."}
        if tname == "archive.search":
            flt = args.get("filters") if isinstance(args.get("filters"), dict) else None
            res = eng.search(str(args.get("query") or ""), filters=flt, limit=int(args.get("limit") or 8))
            hits = res.get("results") or []
            if not hits:
                return {"ok": True, "result": res, "reply": f"No encontré notas sobre «{args.get('query')}» en Neural Archive."}
            top_titles = ", ".join(h["title"] for h in hits[:4])
            return {"ok": True, "result": res, "reply": f"Encontré {len(hits)} notas en Neural Archive: {top_titles}."}
        if tname == "archive.get_learning_dependencies":
            res = eng.get_learning_dependencies(str(args.get("concept_id") or ""))
            if not res.get("ok"):
                return {"ok": False, "result": res, "reply": res.get("error") or "No encontré esa competencia registrada."}
            route = " → ".join(n["title"] for n in res.get("ordered_route") or [])
            miss = len(res.get("missing_prerequisites") or [])
            return {"ok": True, "result": res, "reply": f"Ruta de prerrequisitos: {route}. Prerrequisitos pendientes sin validar: {miss}."}
        if tname == "archive.get_progress":
            res = eng.get_progress(str(args.get("project_id") or "project-phi"))
            pct = res.get("progress_pct")
            pct_s = f"{pct:.1f} %" if pct is not None else "sin peso definido"
            return {
                "ok": True,
                "result": res,
                "reply": (
                    f"{res['title']}: {res['validated_milestones']} de {res['total_milestones']} hitos validados con evidencia "
                    f"({pct_s} de cumplimiento de ruta)."
                ),
            }
        if tname == "archive.get_pending_tasks":
            res = eng.get_pending_tasks(project=args.get("project"))
            cnt = int(res.get("count") or 0)
            if cnt == 0:
                return {"ok": True, "result": res, "reply": "No hay tareas pendientes marcadas en Neural Archive."}
            sample = "; ".join(t["text"] for t in res["tasks"][:3])
            return {"ok": True, "result": res, "reply": f"Tienes {cnt} tareas pendientes en Neural Archive: {sample}."}
        return {"ok": False, "result": {}, "reply": f"Acción de Neural Archive no soportada: {tname}."}
    except Exception as exc:
        return {"ok": False, "result": {"error": str(exc)}, "reply": f"No pude ejecutar la operación en Neural Archive: {exc}"}

