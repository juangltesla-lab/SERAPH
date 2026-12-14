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
    r"[aá]rbol\s+(?:de\s+)?(?:investigaci[oó]n|competencias|trabajo|phi|fi|Φ|c[aá]lculo\s+tensorial)|"
    r"prerrequisitos?|competencias?|hitos?|contradicci[oó]n(?:es)?|"
    r"l[ií]nea\s+de\s+investigaci[oó]n|gravedad\s+cu[aá]ntica|teor[ií]a\s+cu[aá]ntica\s+de\s+campos|"
    r"spherex|astral\s+sentinels|banco\s+hologr[aá]fico|frey\s+l[aá]ser|solidcraft|"
    r"investigaciones?\s+(?:que\s+he\s+dejado\s+)?suspendidas?|prioriz(?:a|ar)|enfoque\s+de\s+estudio|"
    r"transformada\s+de\s+laplace|relaciona(?:r)?\s+.+\s+con\s+|vincula(?:r)?\s+.+\s+con\s+|"
    r"registra(?:r)?\s+(?:esta\s+|este\s+|la\s+|los\s+)?(?:deducci[oó]n|sesi[oó]n|contradicci[oó]n|nota|evidencia|avances?|experimento|demostraci[oó]n)|"
    r"a[nñ]ade\s+(?:esta\s+|este\s+)?(?:demostraci[oó]n|nota|evidencia)|"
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
        res = _eng(ctx).get_learning_dependencies(
            str(args.get("concept_id") or ""),
            domain_filter=args.get("domain_filter"),
        )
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

    async def h_create_research_line(args: dict[str, Any], ctx: dict[str, Any]) -> dict[str, Any]:
        res = _eng(ctx).create_research_line(
            str(args.get("topic") or ""),
            domain=str(args.get("domain") or "research"),
            secondary_domains=args.get("secondary_domains"),
            status=str(args.get("status") or "exploratory-interest"),
            description=str(args.get("description") or ""),
            prerequisites=args.get("prerequisites"),
            actor="seraph",
            idempotency_key=args.get("idempotency_key"),
        )
        return _wrap(res, f"Línea de investigación «{res['title']}» disponible en {res['rel_path']} ({res['status']}).")

    async def h_list_by_state(args: dict[str, Any], ctx: dict[str, Any]) -> dict[str, Any]:
        res = _eng(ctx).list_entities_by_state(
            str(args.get("state") or "suspended"),
            entity_type=args.get("entity_type"),
            domain=args.get("domain"),
            limit=int(args.get("limit") or 60),
        )
        return _wrap(res, f"{res['count']} entidades encontradas en estado «{res['state']}».")

    async def h_get_domain_overview(args: dict[str, Any], ctx: dict[str, Any]) -> dict[str, Any]:
        res = _eng(ctx).get_domain_overview()
        return _wrap(res, f"Resumen interdisciplinario de {len(res['domains'])} macro-dominios cognitivos.")

    async def h_prioritize_focus(args: dict[str, Any], ctx: dict[str, Any]) -> dict[str, Any]:
        res = _eng(ctx).prioritize_focus()
        return _wrap(res, res["recommendation"])

    # --- 18 herramientas de Autoridad Cognitiva Integral (Sección 27.6) ---
    async def h_create_domain(args: dict[str, Any], ctx: dict[str, Any]) -> dict[str, Any]:
        res = _eng(ctx).authority.create_domain(
            str(args.get("name") or args.get("title") or ""),
            domain=str(args.get("domain") or "research"),
            parent_domain=args.get("parent_domain"),
            secondary_domains=args.get("secondary_domains"),
            description=str(args.get("description") or ""),
            status=str(args.get("status") or "pending-study"),
            entity_type=str(args.get("entity_type") or "discipline"),
            actor="seraph",
        )
        return _wrap(res, f"Rama/dominio «{res['title']}» disponible en {res['rel_path']}.")

    async def h_expand_branch(args: dict[str, Any], ctx: dict[str, Any]) -> dict[str, Any]:
        res = _eng(ctx).authority.expand_branch(
            str(args.get("branch_id") or ""),
            items=list(args.get("items") or []),
            actor="seraph",
        )
        return _wrap(res, f"Rama {res['branch_id']} expandida con {len(res['created_ids'])} entidades (tx={res['tx_id']}).")

    async def h_move_branch(args: dict[str, Any], ctx: dict[str, Any]) -> dict[str, Any]:
        res = _eng(ctx).authority.move_branch(
            str(args.get("branch_id") or ""),
            str(args.get("target_folder") or ""),
            target_domain=args.get("target_domain"),
            actor="seraph",
        )
        return _wrap(res, f"Rama {res['branch_id']} trasladada a {res['target_folder']} ({len(res['moved'])} archivos).")

    async def h_merge_branches(args: dict[str, Any], ctx: dict[str, Any]) -> dict[str, Any]:
        res = _eng(ctx).authority.merge_branches(
            str(args.get("source_branch_id") or ""),
            str(args.get("target_branch_id") or ""),
            archive_source=bool(args.get("archive_source", True)),
            actor="seraph",
        )
        return _wrap(res, f"Rama {res['source_branch']} fusionada en {res['target_branch']} (tx={res['tx_id']}).")

    async def h_split_branch(args: dict[str, Any], ctx: dict[str, Any]) -> dict[str, Any]:
        res = _eng(ctx).authority.split_branch(
            str(args.get("branch_id") or ""),
            list(args.get("formulations") or []),
            actor="seraph",
        )
        return _wrap(res, f"Investigación {res['parent_branch']} dividida en {len(res['created_branches'])} formulaciones independientes.")

    async def h_analyze_dependencies(args: dict[str, Any], ctx: dict[str, Any]) -> dict[str, Any]:
        res = _eng(ctx).authority.analyze_dependencies(str(args.get("entity_id") or args.get("branch_id") or ""))
        return _wrap(res, f"Dependencias epistemológicas de «{res['title']}»: {len(res['upstream_foundations'])} fundamentos, {len(res['downstream_dependents'])} dependientes.")

    async def h_find_consistent_frontier(args: dict[str, Any], ctx: dict[str, Any]) -> dict[str, Any]:
        res = _eng(ctx).authority.find_consistent_frontier(str(args.get("branch_id") or args.get("project_id") or "project-phi"))
        return _wrap(res, f"Frontera consistente de «{res['title']}»: {len(res['frontier'])} nodos consistentes, {res['inconsistent_count']} inconsistentes.")

    async def h_propose_pruning(args: dict[str, Any], ctx: dict[str, Any]) -> dict[str, Any]:
        res = _eng(ctx).authority.propose_pruning(
            str(args.get("branch_id") or ""),
            reason=str(args.get("reason") or ""),
            keep_established_foundations=bool(args.get("keep_established_foundations", True)),
        )
        return _wrap(
            res,
            f"Propuesta de poda sobre «{res['title']}»: {len(res['prune_candidates'])} entidades a archivar, {len(res['preserved_foundations'])} fundamentos conservados (tx={res['tx_id']}).",
        )

    async def h_preview_transaction(args: dict[str, Any], ctx: dict[str, Any]) -> dict[str, Any]:
        plan = args.get("plan") if isinstance(args.get("plan"), dict) else args
        res = _eng(ctx).authority.preview_transaction(plan)
        return _wrap(res, f"Transacción {res['tx_id']} simulada ({res['affected_entities_count']} entidades afectadas).")

    async def h_apply_transaction(args: dict[str, Any], ctx: dict[str, Any]) -> dict[str, Any]:
        tx_or_plan = args.get("tx_id") or args.get("plan") or args
        res = _eng(ctx).authority.apply_transaction(
            tx_or_plan,
            confirm_destructive=bool(args.get("confirm_destructive", False)),
            actor="seraph",
        )
        return _wrap(res, f"Transacción {res['tx_id']} aplicada con verificación y respaldo ({res['affected_entities_count']} entidades).")

    async def h_invalidate_claim(args: dict[str, Any], ctx: dict[str, Any]) -> dict[str, Any]:
        res = _eng(ctx).authority.invalidate_claim(
            str(args.get("claim_id") or ""),
            reason=str(args.get("reason") or ""),
            contradicted_by=args.get("contradicted_by"),
            actor="seraph",
        )
        dep_n = res["dependents_review"]["dependents_count"]
        return _wrap(res, f"Afirmación {res['claim_id']} invalidada; {dep_n} dependientes evaluados diferenciadamente.")

    async def h_review_dependents(args: dict[str, Any], ctx: dict[str, Any]) -> dict[str, Any]:
        res = _eng(ctx).authority.review_dependents(
            str(args.get("claim_id") or ""),
            apply_updates=bool(args.get("apply_updates", False)),
            actor="seraph",
        )
        return _wrap(res, f"Revisión epistemológica de {res['dependents_count']} dependientes de {res['claim_id']}.")

    async def h_reformulate_research(args: dict[str, Any], ctx: dict[str, Any]) -> dict[str, Any]:
        res = _eng(ctx).authority.reformulate_research(
            str(args.get("project_id") or args.get("branch_id") or "project-phi"),
            new_title=str(args.get("new_title") or ""),
            rationale=str(args.get("rationale") or ""),
            from_frontier_ids=args.get("from_frontier_ids"),
            actor="seraph",
        )
        return _wrap(res, f"Investigación reformulada en «{res['new_project_id']}» conservando {len(res['frontier_preserved'])} nodos consistentes.")

    async def h_archive_branch(args: dict[str, Any], ctx: dict[str, Any]) -> dict[str, Any]:
        res = _eng(ctx).authority.archive_branch(
            str(args.get("branch_id") or ""),
            reason=str(args.get("reason") or ""),
            keep_established_foundations=bool(args.get("keep_established_foundations", True)),
            actor="seraph",
        )
        return _wrap(
            res,
            f"Rama {res['branch_id']} archivada de forma reversible ({len(res['archived_entities'])} archivadas, {len(res['preserved_foundations'])} fundamentos conservados, tx={res['tx_id']}).",
        )

    async def h_restore_branch(args: dict[str, Any], ctx: dict[str, Any]) -> dict[str, Any]:
        res = _eng(ctx).authority.restore_branch(str(args.get("branch_id") or args.get("tx_id") or ""), actor="seraph")
        return _wrap(res, f"Rama restaurada ({len(res.get('restored_files') or [])} archivos recuperados).")

    async def h_delete_branch(args: dict[str, Any], ctx: dict[str, Any]) -> dict[str, Any]:
        res = _eng(ctx).authority.delete_branch(
            str(args.get("branch_id") or ""),
            reason=str(args.get("reason") or ""),
            keep_established_foundations=bool(args.get("keep_established_foundations", True)),
            confirm_destructive=bool(args.get("confirm_destructive", False)),
            actor="seraph",
        )
        msg = res.get("message") or f"Rama {res['branch_id']} eliminada con respaldo restaurable (tx={res['tx_id']})."
        return _wrap(res, msg)

    async def h_rollback_transaction(args: dict[str, Any], ctx: dict[str, Any]) -> dict[str, Any]:
        res = _eng(ctx).authority.rollback_transaction(str(args.get("tx_id") or ""), actor="seraph")
        return _wrap(res, f"Rollback completado para transacción {res['tx_id']}.")

    async def h_get_epistemic_history(args: dict[str, Any], ctx: dict[str, Any]) -> dict[str, Any]:
        res = _eng(ctx).authority.get_epistemic_history(entity_id=args.get("entity_id"), limit=int(args.get("limit") or 50))
        return _wrap(res, f"Historial epistemológico consultado ({res['count']} registros).")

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
                "properties": {
                    "concept_id": {"type": "string"},
                    "domain_filter": {"type": "string", "description": "Filtro opcional (p. ej. mathematics, physics)."},
                },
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
        ToolSpec(
            name="archive.create_research_line",
            family="archive",
            permission="reversible",
            description="Abre dinámicamente una nueva línea de investigación científica (p. ej. gravedad cuántica) con estado inicial honesto y sin resultados inventados.",
            parameters={
                "type": "object",
                "properties": {
                    "topic": {"type": "string"},
                    "domain": {"type": "string"},
                    "secondary_domains": {"type": "array", "items": {"type": "string"}},
                    "status": {"type": "string"},
                    "description": {"type": "string"},
                    "prerequisites": {"type": "array", "items": {"type": "string"}},
                },
                "required": ["topic"],
            },
            handler=h_create_research_line,
        ),
        ToolSpec(
            name="archive.list_by_state",
            family="archive",
            permission="reversible",
            description="Lista entidades por estado independiente (exploratory-interest, pending-study, in-training, in-application, active-research, demonstrated-competency, blocked, suspended, completed, discarded).",
            parameters={
                "type": "object",
                "properties": {
                    "state": {"type": "string"},
                    "entity_type": {"type": "string"},
                    "domain": {"type": "string"},
                },
                "required": ["state"],
            },
            handler=h_list_by_state,
        ),
        ToolSpec(
            name="archive.get_domain_overview",
            family="archive",
            permission="reversible",
            description="Devuelve indicadores diferenciados de los 12 macro-dominios cognitivos sin porcentaje global arbitrario de conocimiento.",
            parameters={"type": "object", "properties": {}},
            handler=h_get_domain_overview,
        ),
        ToolSpec(
            name="archive.prioritize_focus",
            family="archive",
            permission="reversible",
            description="Analiza frentes activos, investigaciones suspendidas y prerrequisitos de mayor impacto para evitar dispersión.",
            parameters={"type": "object", "properties": {}},
            handler=h_prioritize_focus,
        ),
        # 18 herramientas de Autoridad Cognitiva Integral (Sección 27.6)
        ToolSpec(
            name="archive.create_domain",
            family="archive",
            permission="reversible",
            description="Crea una nueva rama estructural (dominio, disciplina o subdisciplina) vinculada al grafo cognitivo.",
            parameters={
                "type": "object",
                "properties": {
                    "name": {"type": "string"},
                    "domain": {"type": "string"},
                    "parent_domain": {"type": "string"},
                    "secondary_domains": {"type": "array", "items": {"type": "string"}},
                    "description": {"type": "string"},
                    "status": {"type": "string"},
                },
                "required": ["name"],
            },
            handler=h_create_domain,
        ),
        ToolSpec(
            name="archive.expand_branch",
            family="archive",
            permission="reversible",
            description="Expande una rama existente incorporando múltiples conceptos, hipótesis o competencias en una transacción reversible.",
            parameters={
                "type": "object",
                "properties": {
                    "branch_id": {"type": "string"},
                    "items": {"type": "array", "items": {"type": "object"}},
                },
                "required": ["branch_id", "items"],
            },
            handler=h_expand_branch,
        ),
        ToolSpec(
            name="archive.move_branch",
            family="archive",
            permission="reversible",
            description="Mueve una rama completa (raíz y entidades hijas) a una nueva ubicación y dominio con pre-snapshots para rollback.",
            parameters={
                "type": "object",
                "properties": {
                    "branch_id": {"type": "string"},
                    "target_folder": {"type": "string"},
                    "target_domain": {"type": "string"},
                },
                "required": ["branch_id", "target_folder"],
            },
            handler=h_move_branch,
        ),
        ToolSpec(
            name="archive.merge_branches",
            family="archive",
            permission="reversible",
            description="Fusiona dos ramas relacionadas preservando trazabilidad mediante relación `supersedes` y archivado seguro.",
            parameters={
                "type": "object",
                "properties": {
                    "source_branch_id": {"type": "string"},
                    "target_branch_id": {"type": "string"},
                    "archive_source": {"type": "boolean"},
                },
                "required": ["source_branch_id", "target_branch_id"],
            },
            handler=h_merge_branches,
        ),
        ToolSpec(
            name="archive.split_branch",
            family="archive",
            permission="reversible",
            description="Divide una investigación en dos o más formulaciones independientes vinculadas mediante `derives_from`.",
            parameters={
                "type": "object",
                "properties": {
                    "branch_id": {"type": "string"},
                    "formulations": {"type": "array", "items": {"type": "object"}},
                },
                "required": ["branch_id", "formulations"],
            },
            handler=h_split_branch,
        ),
        ToolSpec(
            name="archive.analyze_dependencies",
            family="archive",
            permission="reversible",
            description="Analiza dependencias epistemológicas aguas arriba y aguas abajo (`depends_on`, `assumes`, `derives_from`, `independently_supported_by`).",
            parameters={"type": "object", "properties": {"entity_id": {"type": "string"}}, "required": ["entity_id"]},
            handler=h_analyze_dependencies,
        ),
        ToolSpec(
            name="archive.find_consistent_frontier",
            family="archive",
            permission="reversible",
            description="Localiza la última frontera de resultados consistentes de una investigación antes de nodos invalidados o contradichos.",
            parameters={"type": "object", "properties": {"branch_id": {"type": "string"}}, "required": ["branch_id"]},
            handler=h_find_consistent_frontier,
        ),
        ToolSpec(
            name="archive.propose_pruning",
            family="archive",
            permission="reversible",
            description="Simula una poda cognitiva diferenciando fundamentos científicos establecidos a conservar de hipótesis específicas a retirar.",
            parameters={
                "type": "object",
                "properties": {
                    "branch_id": {"type": "string"},
                    "reason": {"type": "string"},
                    "keep_established_foundations": {"type": "boolean"},
                },
                "required": ["branch_id"],
            },
            handler=h_propose_pruning,
        ),
        ToolSpec(
            name="archive.preview_transaction",
            family="archive",
            permission="reversible",
            description="Previsualiza una transacción cognitiva multi-archivo, sus revisiones, impacto y reversibilidad.",
            parameters={"type": "object", "properties": {"plan": {"type": "object"}}, "required": ["plan"]},
            handler=h_preview_transaction,
        ),
        ToolSpec(
            name="archive.apply_transaction",
            family="archive",
            permission="reversible",
            description="Aplica una transacción cognitiva previsualizada con pre-snapshots y compensación automática ante fallo.",
            parameters={
                "type": "object",
                "properties": {
                    "tx_id": {"type": "string"},
                    "confirm_destructive": {"type": "boolean"},
                },
                "required": ["tx_id"],
            },
            handler=h_apply_transaction,
        ),
        ToolSpec(
            name="archive.invalidate_claim",
            family="archive",
            permission="reversible",
            description="Invalida una hipótesis o deducción y ejecuta revisión epistemológica diferenciada sobre sus dependientes.",
            parameters={
                "type": "object",
                "properties": {
                    "claim_id": {"type": "string"},
                    "reason": {"type": "string"},
                    "contradicted_by": {"type": "string"},
                },
                "required": ["claim_id", "reason"],
            },
            handler=h_invalidate_claim,
        ),
        ToolSpec(
            name="archive.review_dependents",
            family="archive",
            permission="reversible",
            description="Evalúa dependientes de una premisa distinguiendo resultados conservados por base independiente de pendientes de revisión.",
            parameters={
                "type": "object",
                "properties": {
                    "claim_id": {"type": "string"},
                    "apply_updates": {"type": "boolean"},
                },
                "required": ["claim_id"],
            },
            handler=h_review_dependents,
        ),
        ToolSpec(
            name="archive.reformulate_research",
            family="archive",
            permission="reversible",
            description="Reformula parcialmente una investigación desde su última frontera consistente preservando fundamentos válidos.",
            parameters={
                "type": "object",
                "properties": {
                    "project_id": {"type": "string"},
                    "new_title": {"type": "string"},
                    "rationale": {"type": "string"},
                    "from_frontier_ids": {"type": "array", "items": {"type": "string"}},
                },
                "required": ["project_id"],
            },
            handler=h_reformulate_research,
        ),
        ToolSpec(
            name="archive.archive_branch",
            family="archive",
            permission="trashable",
            description="Retira una rama al archivo histórico restaurable preservando fundamentos científicos generales establecidos.",
            parameters={
                "type": "object",
                "properties": {
                    "branch_id": {"type": "string"},
                    "reason": {"type": "string"},
                    "keep_established_foundations": {"type": "boolean"},
                },
                "required": ["branch_id"],
            },
            handler=h_archive_branch,
        ),
        ToolSpec(
            name="archive.restore_branch",
            family="archive",
            permission="reversible",
            description="Restaura una rama previamente archivada a su ubicación original y al grafo activo.",
            parameters={"type": "object", "properties": {"branch_id": {"type": "string"}}, "required": ["branch_id"]},
            handler=h_restore_branch,
        ),
        ToolSpec(
            name="archive.delete_branch",
            family="archive",
            permission="destructive",
            description="Elimina una rama de la bóveda SOLO con autorización explícita (`confirm_destructive=true`), preservando fundamentos y respaldo.",
            parameters={
                "type": "object",
                "properties": {
                    "branch_id": {"type": "string"},
                    "reason": {"type": "string"},
                    "confirm_destructive": {"type": "boolean"},
                },
                "required": ["branch_id"],
            },
            handler=h_delete_branch,
        ),
        ToolSpec(
            name="archive.rollback_transaction",
            family="archive",
            permission="reversible",
            description="Revierte completamente una transacción cognitiva aplicada restaurando todos los pre-snapshots exactos.",
            parameters={"type": "object", "properties": {"tx_id": {"type": "string"}}, "required": ["tx_id"]},
            handler=h_rollback_transaction,
        ),
        ToolSpec(
            name="archive.get_epistemic_history",
            family="archive",
            permission="reversible",
            description="Consulta el historial auditable de decisiones cognitivas, podas, invalidaciones, reformulaciones y rollbacks.",
            parameters={
                "type": "object",
                "properties": {
                    "entity_id": {"type": "string"},
                    "limit": {"type": "integer"},
                },
            },
            handler=h_get_epistemic_history,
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

    # 1. Abrir o actualizar árbol de competencias (por dominio opcional)
    m_comp_open = re.search(
        r"\b(?:abre|abreme|muestra|muestrame|actualiza|ver|ir\s+al?)\s+(?:el\s+|mi\s+)?[aá]rbol\s+de\s+competencias(?:\s+cient[ií]ficas)?(?:\s+de\s+([a-záéíóúñ\s]+))?",
        q,
    )
    if m_comp_open:
        dom_raw = (m_comp_open.group(1) or "").strip()
        dom_map = {
            "matematicas": "mathematics", "matematica": "mathematics",
            "fisica": "physics", "ingenieria": "engineering",
            "astronomia": "astronomy", "electronica": "electronics",
            "computacion": "computing", "ia": "ai", "fotonica": "photonics",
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

    # 1b. Abrir nueva línea o rama de investigación (Secciones 26 y 27.4)
    m_new_res = re.search(
        r"\b(?:abre|abreme|crea|inicia|abrir)\s+(?:una\s+)?(?:nueva\s+)?(?:linea|rama)\s+de\s+investigacion\s+(?:sobre|de|en)\s+(.+)$",
        q,
    )
    if m_new_res:
        topic = m_new_res.group(1).strip()
        return {
            "action": "archive_tool",
            "tool_name": "archive.create_research_line",
            "tool_args": {"topic": topic, "status": "exploratory-interest"},
            "intent_class": "ACTION",
            "requires_ack": False,
        }

    # 1b2. Poda cognitiva: "Retira la formulación original de Phi, pero conserva gravitación" (Sección 27.4)
    m_prune = re.search(
        r"\b(?:retira|archiva|poda|descarta)\s+(?:la\s+formulacion\s+original\s+de\s+|la\s+rama\s+de\s+|el\s+proyecto\s+)?([a-z0-9\s\-]+?)(?:,\s*pero\s+conserva.+|\s+pero\s+conserva.+|$)",
        q,
    )
    if m_prune and re.search(r"\b(phi|fi|formulacion|rama|investigacion|poda)\b", q):
        target_b = m_prune.group(1).strip()
        branch_key = "project-phi" if re.search(r"\b(phi|fi)\b", target_b) else target_b
        return {
            "action": "archive_tool",
            "tool_name": "archive.propose_pruning",
            "tool_args": {"branch_id": branch_key, "reason": text.strip(), "keep_established_foundations": True},
            "intent_class": "ACTION",
            "requires_ack": False,
        }

    # 1b3. Reformular investigación desde frontera consistente (Sección 27.4)
    if re.search(r"\breformula\s+(?:el\s+proyecto|la\s+investigacion|el\s+campo\s+(?:phi|fi))\b", q):
        return {
            "action": "archive_tool",
            "tool_name": "archive.reformulate_research",
            "tool_args": {"project_id": "project-phi", "rationale": text.strip()},
            "intent_class": "ACTION",
            "requires_ack": False,
        }

    # 1b4. Dividir investigación en dos formulaciones (Sección 27.4)
    if re.search(r"\bdivide\s+(?:esta\s+investigacion|el\s+proyecto(?:\s+phi)?)\s+en\s+dos\s+formulaciones\b", q):
        return {
            "action": "archive_tool",
            "tool_name": "archive.split_branch",
            "tool_args": {
                "branch_id": "project-phi",
                "formulations": [
                    {"title": "Formulación A (Variacional)"},
                    {"title": "Formulación B (Covariante)"},
                ],
            },
            "intent_class": "ACTION",
            "requires_ack": False,
        }

    # 1b5. Ruta de formación para comprender un formalismo (Sección 27.4)
    m_route = re.search(
        r"\b(?:construye|muestra|muestrame)\s+una\s+ruta\s+de\s+formacion\s+para\s+(?:comprender|entender|estudiar)\s+(?:el\s+|la\s+)?(.+)$",
        q,
    )
    if m_route:
        return {
            "action": "archive_tool",
            "tool_name": "archive.get_learning_dependencies",
            "tool_args": {"concept_id": m_route.group(1).strip()},
            "intent_class": "ACTION",
            "requires_ack": False,
        }

    # 1c. Consultar investigaciones o proyectos suspendidos / por estado (Sección 25 y 26)
    if re.search(r"\b(?:muestra|muestrame|cuales\s+son|lista|listar)\s+(?:las\s+|los\s+|mis\s+)?(?:investigaciones|proyectos|lineas)\s+(?:que\s+he\s+dejado\s+|en\s+estado\s+)?(?:suspendid[oa]s?|pausad[oa]s?)\b", q):
        return {
            "action": "archive_tool",
            "tool_name": "archive.list_by_state",
            "tool_args": {"state": "suspended"},
            "intent_class": "ACTION",
            "requires_ack": False,
        }

    # 1d. Priorizar áreas / guía anti-dispersión (Sección 25)
    if re.search(r"\b(?:que\s+debo\s+priorizar|como\s+priorizar|guia\s+de\s+enfoque|evitar\s+dispersion|prioriza\s+mis\s+areas)\b", q):
        return {
            "action": "archive_tool",
            "tool_name": "archive.prioritize_focus",
            "tool_args": {},
            "intent_class": "ACTION",
            "requires_ack": False,
        }

    # 1e. Relacionar o vincular dos entidades (Sección 26)
    m_link = re.search(
        r"\b(?:relaciona|vincula|conecta)\s+(?:la\s+|el\s+|los\s+|las\s+|este\s+|esta\s+)?(.+?)\s+con\s+(?:mis\s+estudios\s+de\s+|el\s+proyecto\s+de\s+|el\s+proyecto\s+|la\s+|el\s+)?(.+)$",
        q,
    )
    if m_link:
        return {
            "action": "archive_tool",
            "tool_name": "archive.link_entities",
            "tool_args": {
                "source_query": m_link.group(1).strip(),
                "target_query": m_link.group(2).strip(),
                "relation": "applies_to" if "estudios" in q or "control" in q else "related_to",
                "justification": f"Relación solicitada por instrucción natural: {text.strip()[:140]}",
            },
            "intent_class": "ACTION",
            "requires_ack": False,
        }

    # 1f. Añadir demostración a un árbol / competencia (Sección 26)
    m_proof = re.search(
        r"\b(?:anade|agrega|registra)\s+(?:esta\s+)?demostracion\s+(?:al\s+arbol\s+de\s+|en\s+el\s+arbol\s+de\s+|a\s+|en\s+)(.+)$",
        q,
    )
    if m_proof:
        target_area = m_proof.group(1).strip()
        return {
            "action": "archive_tool",
            "tool_name": "archive.create_note",
            "tool_args": {
                "title": f"Demostración ({target_area})",
                "type": "proof",
                "domain": "mathematics",
                "target_link": target_area,
                "status": "in-progress",
                "epistemic_status": "deduction",
                "body": f"# Demostración ({target_area})\n\nRegistro abierto a partir de instrucción natural. Pendiente de completar enunciado, pasos formales y revisión.\n",
            },
            "intent_class": "ACTION",
            "requires_ack": False,
        }

    # 1g. Registrar experimento (p. ej. experimento de óptica) (Sección 26)
    m_exp = re.search(r"\bregistra\s+(?:este\s+|un\s+)?experimento\s+(?:de\s+|sobre\s+)?(.+)$", q)
    if m_exp:
        area = m_exp.group(1).strip()
        dom = "photonics" if re.search(r"optic|laser|fotonic|hologr|luz", area) else "electronics" if re.search(r"circuito|esp32|fpga|sensor|emg", area) else "physics"
        return {
            "action": "archive_tool",
            "tool_name": "archive.create_note",
            "tool_args": {
                "title": f"Experimento de {area}",
                "type": "experiment",
                "domain": dom,
                "status": "in-progress",
                "epistemic_status": "experimental-result",
                "body": f"# Experimento de {area}\n\n## Montaje y parámetros\nPendiente de documentar instrumentos, incertidumbre y mediciones reales.\n\n## Observaciones\nSin mediciones fabricadas.\n",
            },
            "intent_class": "ACTION",
            "requires_ack": False,
        }

    # 1h. Registrar avances del banco holográfico u otro proyecto (Sección 26)
    m_adv = re.search(r"\bregistra\s+(?:los\s+)?avances?\s+(?:del?\s+|en\s+)(.+)$", q)
    if m_adv:
        proj_q = m_adv.group(1).strip()
        return {
            "action": "archive_tool",
            "tool_name": "archive.update_note",
            "tool_args": {
                "target_query": proj_q,
                "append": f"### Registro de avance solicitado\n\nAvance señalado por el usuario sobre «{proj_q}». Pendiente de detallar mediciones, pruebas o rediseños observados.",
            },
            "intent_class": "ACTION",
            "requires_ack": False,
        }

    # 1i. Recuperar desarrollos (p. ej. SPHEREx / NASA Space Apps) (Sección 26)
    m_rec = re.search(r"\b(?:recupera|recuperar|muestra|muestrame)\s+(?:nuestros\s+|los\s+)?desarrollos?\s+(?:de\s+|sobre\s+)?(.+)$", q)
    if m_rec:
        return {
            "action": "archive_tool",
            "tool_name": "archive.search",
            "tool_args": {"query": m_rec.group(1).strip(), "limit": 8, "focus_top": True},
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
    if m_focus and re.search(r"\b(cumulo|nodo|dominio|matematicas|fisica|astronomia|ingenieria|electronica|computacion|ia|fotonica|neurociencia|investigacion|proyectos|formacion|biblioteca|phi|fi|ophanim|gravitacion|spherex)\b", q):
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

    # 4. Consultar prerrequisitos / qué matemáticas necesito dominar antes de estudiar X (Sección 26)
    m_math_pre = re.search(
        r"\bque\s+matematicas\s+(?:necesito|debo)\s+(?:dominar|estudiar|saber)\s+(?:antes\s+de\s+(?:estudiar|ver|abordar)\s+|para\s+(?:estudiar\s+)?)(.+)$",
        q,
    )
    if m_math_pre:
        return {
            "action": "archive_tool",
            "tool_name": "archive.get_learning_dependencies",
            "tool_args": {"concept_id": m_math_pre.group(1).strip(), "domain_filter": "mathematics"},
            "intent_class": "ACTION",
            "requires_ack": False,
        }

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

    # 7. Enrutamiento Desktop OS / Resource Governor / Digital Environment Map (solo perfil Desktop, nunca Droid)
    try:
        from app.system_agent import is_desktop_os_agent_enabled
        if is_desktop_os_agent_enabled():
            from app.system_agent.tools import parse_system_fast_command
            sys_cmd = parse_system_fast_command(text)
            if sys_cmd is not None:
                return {
                    "action": "archive_tool",
                    "tool_name": sys_cmd["tool_name"],
                    "tool_args": sys_cmd.get("tool_args", {}),
                    "intent_class": "ACTION",
                    "requires_ack": False,
                    "system_dispatch": True,
                }
    except Exception:
        pass

    return None


def _resolve_entity_flexible(eng: NeuralArchiveEngine, query: str) -> dict[str, Any] | None:
    q = str(query or "").strip()
    if not q:
        return None
    direct = eng.indexer.get_note(q)
    if direct is not None:
        return direct
    qf = _fold_text(q)
    quick_aliases = {
        "transformada de laplace": "comp-fourier-laplace",
        "laplace": "comp-fourier-laplace",
        "control": "comp-control-theory",
        "teoria de control": "comp-control-theory",
        "calculo tensorial": "comp-tensor-calculus",
        "banco holografico": "project-holographic-bench",
        "spherex": "project-astral-sentinels-spherex",
        "analisis astronomico": "project-astral-sentinels-spherex",
        "proyecto de analisis astronomico": "project-astral-sentinels-spherex",
        "frey laser": "project-frey-laser",
        "campo phi": "project-phi",
    }
    for ak, aid in quick_aliases.items():
        if ak in qf:
            found = eng.indexer.get_note(aid)
            if found is not None:
                return found
    hits = eng.search(q, limit=1, emit_events=False).get("results") or []
    if hits:
        return eng.indexer.get_note(hits[0]["note_id"])
    return None


def execute_archive_fast_command(cmd: dict[str, Any], engine: NeuralArchiveEngine | None = None) -> dict[str, Any]:
    """Ejecuta realmente la herramienta de Neural Archive (o System Agent Desktop si aplica) con confirmación verificable."""
    tname = str(cmd.get("tool_name") or "")
    if tname.startswith(("os.", "envmap.", "governor.", "permissions.")):
        from app.system_agent import is_desktop_os_agent_enabled
        if not is_desktop_os_agent_enabled():
            return {"ok": False, "result": {}, "reply": "La capa de inteligencia de sistema Desktop está desactivada en este perfil."}
        from app.system_agent.agent import get_system_agent
        from app.system_agent.tools import execute_system_fast_command
        ag = get_system_agent(archive_engine=engine)
        return execute_system_fast_command(cmd, agent=ag)

    eng = engine or get_neural_archive_engine(start_watcher=True)
    args = dict(cmd.get("tool_args") or {})
    try:
        if tname == "archive.open_view":
            eng.sync_incremental()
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
        if tname == "archive.create_research_line":
            res = eng.create_research_line(
                str(args.get("topic") or ""),
                domain=str(args.get("domain") or "research"),
                secondary_domains=args.get("secondary_domains"),
                status=str(args.get("status") or "exploratory-interest"),
                actor="seraph",
            )
            eng.focus_node(res["project_id"])
            verb = "ya existía" if res.get("already_exists") else "abierta"
            return {
                "ok": True,
                "result": res,
                "reply": f"Línea de investigación «{res['title']}» {verb} en {res['rel_path']} (estado: {res['status']}, sin resultados inventados).",
            }
        if tname == "archive.list_by_state":
            res = eng.list_entities_by_state(str(args.get("state") or "suspended"))
            items = res.get("items") or []
            if not items:
                return {"ok": True, "result": res, "reply": f"No tienes elementos registrados en estado «{res['state']}»."}
            titles = ", ".join(it["title"] for it in items[:6])
            return {"ok": True, "result": res, "reply": f"Tienes {len(items)} registros en estado «{res['state']}»: {titles}."}
        if tname == "archive.prioritize_focus":
            res = eng.prioritize_focus()
            top_b = ", ".join(b["title"] for b in (res.get("high_leverage_prerequisites") or [])[:3])
            extra = f" Prerrequisitos de mayor impacto: {top_b}." if top_b else ""
            return {"ok": True, "result": res, "reply": f"{res['recommendation']}{extra}"}
        if tname == "archive.propose_pruning":
            res = eng.authority.propose_pruning(
                str(args.get("branch_id") or "project-phi"),
                reason=str(args.get("reason") or ""),
                keep_established_foundations=bool(args.get("keep_established_foundations", True)),
            )
            return {
                "ok": True,
                "result": res,
                "reply": (
                    f"Plan de poda cognitiva listo ({res['tx_id']}) sobre «{res['title']}»: "
                    f"{len(res['prune_candidates'])} entidades a archivar y {len(res['preserved_foundations'])} fundamentos generales conservados."
                ),
            }
        if tname == "archive.reformulate_research":
            res = eng.authority.reformulate_research(
                str(args.get("project_id") or "project-phi"),
                rationale=str(args.get("rationale") or ""),
                actor="seraph",
            )
            return {
                "ok": True,
                "result": res,
                "reply": f"Investigación reformulada en «{res['new_project_id']}» desde {len(res['frontier_preserved'])} nodos consistentes (tx={res['tx_id']}).",
            }
        if tname == "archive.split_branch":
            res = eng.authority.split_branch(
                str(args.get("branch_id") or "project-phi"),
                list(args.get("formulations") or []),
                actor="seraph",
            )
            names = ", ".join(b["title"] for b in res["created_branches"])
            return {"ok": True, "result": res, "reply": f"Investigación dividida en formulaciones independientes: {names} (tx={res['tx_id']})."}
        if tname == "archive.link_entities":
            src = _resolve_entity_flexible(eng, str(args.get("source_id") or args.get("source_query") or ""))
            dst = _resolve_entity_flexible(eng, str(args.get("target_id") or args.get("target_query") or ""))
            if src is None or dst is None:
                missing = args.get("source_query") if src is None else args.get("target_query")
                return {
                    "ok": False,
                    "result": {"source_found": src is not None, "target_found": dst is not None},
                    "reply": f"No encontré en Neural Archive la entidad «{missing}» para vincularla. Indica su nombre exacto o créala primero.",
                }
            res = eng.link_entities(
                src["note_id"],
                dst["note_id"],
                str(args.get("relation") or "related_to"),
                justification=str(args.get("justification") or ""),
                ai_proposed=False,
                verified=True,
                actor="seraph",
            )
            return {
                "ok": True,
                "result": res,
                "reply": f"Relación registrada en Neural Archive: «{src['title']}» -[{res['relation']}]-> «{dst['title']}».",
            }
        if tname == "archive.create_note":
            target_link = str(args.pop("target_link", "") or "").strip()
            res = eng.create_note(args, actor="seraph")
            linked_msg = ""
            if target_link:
                dst = _resolve_entity_flexible(eng, target_link)
                if dst is not None:
                    eng.link_entities(res["note_id"], dst["note_id"], "applies_to", justification="Vinculado desde instrucción directa", ai_proposed=False, verified=True, actor="seraph")
                    linked_msg = f" y vinculado a «{dst['title']}»"
            eng.focus_node(res["note_id"])
            return {"ok": True, "result": res, "reply": f"Registro «{res['title']}» creado en {res['rel_path']}{linked_msg}."}
        if tname == "archive.update_note":
            tq = str(args.get("note_id") or args.get("target_query") or "")
            found = _resolve_entity_flexible(eng, tq)
            if found is None:
                return {"ok": False, "result": {}, "reply": f"No encontré la nota o proyecto «{tq}» para registrar avances."}
            changes = {k: v for k, v in args.items() if k not in {"note_id", "target_query"}}
            res = eng.update_note(found["note_id"], changes, actor="seraph")
            eng.focus_node(found["note_id"])
            return {"ok": True, "result": res, "reply": f"Actualizado «{found['title']}» en Neural Archive (rev {res['revision']})."}
        if tname == "archive.search":
            flt = args.get("filters") if isinstance(args.get("filters"), dict) else None
            res = eng.search(str(args.get("query") or ""), filters=flt, limit=int(args.get("limit") or 8))
            hits = res.get("results") or []
            if not hits:
                return {"ok": True, "result": res, "reply": f"No encontré notas sobre «{args.get('query')}» en Neural Archive."}
            if args.get("focus_top"):
                eng.focus_node(hits[0]["note_id"])
            top_titles = ", ".join(h["title"] for h in hits[:4])
            return {"ok": True, "result": res, "reply": f"Encontré {len(hits)} notas en Neural Archive: {top_titles}."}
        if tname == "archive.get_learning_dependencies":
            dom_f = args.get("domain_filter")
            res = eng.get_learning_dependencies(str(args.get("concept_id") or ""), domain_filter=dom_f)
            if not res.get("ok"):
                return {"ok": False, "result": res, "reply": res.get("error") or "No encontré esa competencia registrada."}
            if dom_f == "mathematics" and res.get("math_prerequisites"):
                math_list = " → ".join(n["title"] for n in res["math_prerequisites"])
                miss_m = sum(1 for n in res["math_prerequisites"] if not n["acquired"])
                return {
                    "ok": True,
                    "result": res,
                    "reply": f"Matemáticas previas para {res['target']['title']}: {math_list}. Pendientes de evidenciar dominio: {miss_m}.",
                }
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

