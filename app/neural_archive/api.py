"""API HTTP local y WebSocket bidireccional de SERAPH Neural Archive.

Seguridad (Sección 12 y 15):
- Accesible únicamente en loopback local (`127.0.0.1` / `::1`) y autenticada mediante
  token local (`X-Seraph-Archive-Token` o `Authorization: Bearer ...` o `?token=...` en WS).
- No expone secretos ni claves externas.
- Devuelve códigos HTTP claros: 401/403 (seguridad/ruta), 404 (no encontrado),
  409 (revisión obsoleta), 422 (esquema inválido), 428 (confirmación destructiva requerida).
"""
from __future__ import annotations

import asyncio
import json
from typing import Any

from fastapi import APIRouter, Depends, HTTPException, Query, Request, WebSocket, WebSocketDisconnect
from fastapi.responses import JSONResponse

from .engine import NeuralArchiveEngine, get_neural_archive_engine
from .vault_io import DestructiveConfirmationRequired, PathSecurityError, StaleNoteRevisionError

router = APIRouter(tags=["neural-archive"])

_CUSTOM_ENGINE: NeuralArchiveEngine | None = None


def set_archive_router_engine(engine: NeuralArchiveEngine | None) -> None:
    """Permite inyectar un motor aislado en pruebas unitarias/integración."""
    global _CUSTOM_ENGINE
    _CUSTOM_ENGINE = engine


def _get_engine() -> NeuralArchiveEngine:
    if _CUSTOM_ENGINE is not None:
        return _CUSTOM_ENGINE
    return get_neural_archive_engine(start_watcher=True)


def _require_local_auth(request: Request, engine: NeuralArchiveEngine = Depends(_get_engine)) -> NeuralArchiveEngine:
    host = (request.client.host if request.client else "") or ""
    if host not in {"127.0.0.1", "::1", "localhost", "testclient"}:
        raise HTTPException(status_code=403, detail="Neural Archive API solo acepta conexiones locales (loopback).")
    tok = request.headers.get("x-seraph-archive-token") or request.headers.get("authorization") or request.query_params.get("token")
    if not engine.auth.verify(tok):
        raise HTTPException(status_code=401, detail="Token local de Neural Archive ausente o inválido.")
    return engine


def _handle_archive_exc(exc: Exception) -> JSONResponse:
    if isinstance(exc, StaleNoteRevisionError):
        return JSONResponse(status_code=409, content=exc.to_dict())
    if isinstance(exc, PathSecurityError):
        return JSONResponse(status_code=403, content={"ok": False, "error": str(exc)})
    if isinstance(exc, DestructiveConfirmationRequired):
        return JSONResponse(status_code=428, content={"ok": False, "status": "confirmation_required", "error": str(exc)})
    if isinstance(exc, FileNotFoundError):
        return JSONResponse(status_code=404, content={"ok": False, "error": str(exc)})
    if isinstance(exc, FileExistsError):
        return JSONResponse(status_code=409, content={"ok": False, "error": str(exc)})
    if isinstance(exc, ValueError):
        return JSONResponse(status_code=422, content={"ok": False, "error": str(exc)})
    return JSONResponse(status_code=500, content={"ok": False, "error": str(exc)})


@router.get("/api/archive/health")
async def archive_health(engine: NeuralArchiveEngine = Depends(_require_local_auth)) -> dict[str, Any]:
    return {
        "ok": True,
        "vault_name": engine.vault_root.name,
        "vault_exists": engine.vault_root.is_dir(),
        "obsidian_connected": engine.events.obsidian_connected,
        "embeddings": engine.embeddings.status(),
    }


@router.get("/api/archive/dashboard")
def archive_dashboard(engine: NeuralArchiveEngine = Depends(_require_local_auth)) -> dict[str, Any]:
    return engine.get_dashboard_summary()


@router.get("/api/archive/startup-brief")
def archive_startup_brief(engine: NeuralArchiveEngine = Depends(_require_local_auth)) -> dict[str, Any]:
    return engine.get_startup_brief()


@router.get("/api/archive/graph")
def archive_graph(
    domain: str | None = Query(default=None),
    include_index_boiler: bool = Query(default=False),
    include_archived: bool = Query(default=False),
    max_nodes: int = Query(default=400, ge=10, le=1500),
    engine: NeuralArchiveEngine = Depends(_require_local_auth),
) -> dict[str, Any]:
    return engine.indexer.get_graph_snapshot(
        domain=domain,
        include_templates=False,
        include_index_boiler=include_index_boiler,
        include_archived=include_archived,
        max_nodes=max_nodes,
    )


@router.get("/api/archive/timeline")
def archive_timeline(
    limit: int = Query(default=80, ge=1, le=300),
    project_id: str | None = Query(default=None),
    note_id: str | None = Query(default=None),
    domain: str | None = Query(default=None),
    entity_type: str | None = Query(default=None),
    relation: str | None = Query(default=None),
    date_from: str | None = Query(default=None),
    date_to: str | None = Query(default=None),
    status: str | None = Query(default=None),
    engine: NeuralArchiveEngine = Depends(_require_local_auth),
) -> dict[str, Any]:
    return engine.get_timeline(
        limit=limit,
        project_id=project_id,
        note_id=note_id,
        domain=domain,
        entity_type=entity_type,
        relation=relation,
        date_from=date_from,
        date_to=date_to,
        status=status,
    )


@router.post("/api/archive/sync")
def archive_sync(
    body: dict[str, Any] | None = None,
    engine: NeuralArchiveEngine = Depends(_require_local_auth),
) -> dict[str, Any]:
    force = bool((body or {}).get("force_full", False))
    res = engine.sync_incremental(force_full=force)
    if res.get("added") or res.get("updated") or res.get("deleted") or force:
        engine.events.publish("vault_changed", res)
    return res


@router.post("/api/archive/search")
def archive_search(
    body: dict[str, Any],
    engine: NeuralArchiveEngine = Depends(_require_local_auth),
) -> Any:
    try:
        return engine.search(
            str(body.get("query") or ""),
            filters=body.get("filters") if isinstance(body.get("filters"), dict) else None,
            limit=int(body.get("limit") or 12),
        )
    except Exception as exc:
        return _handle_archive_exc(exc)


@router.get("/api/archive/notes/active")
async def archive_get_active_note_endpoint(
    engine: NeuralArchiveEngine = Depends(_require_local_auth),
) -> Any:
    try:
        return await asyncio.to_thread(engine.get_active_note)
    except Exception as exc:
        return _handle_archive_exc(exc)


@router.get("/api/archive/notes/{note_id:path}")
async def archive_read_note(
    note_id: str,
    engine: NeuralArchiveEngine = Depends(_require_local_auth),
) -> Any:
    try:
        return engine.read_note(note_id)
    except Exception as exc:
        return _handle_archive_exc(exc)


@router.post("/api/archive/notes")
async def archive_create_note(
    body: dict[str, Any],
    engine: NeuralArchiveEngine = Depends(_require_local_auth),
) -> Any:
    try:
        return engine.create_note(
            body,
            actor=str(body.get("actor") or "obsidian-user"),
            idempotency_key=body.get("idempotency_key"),
        )
    except Exception as exc:
        return _handle_archive_exc(exc)


@router.patch("/api/archive/notes/{note_id:path}")
async def archive_update_note(
    note_id: str,
    body: dict[str, Any],
    engine: NeuralArchiveEngine = Depends(_require_local_auth),
) -> Any:
    try:
        changes = body.get("changes") if isinstance(body.get("changes"), dict) else body
        return engine.update_note(
            note_id,
            changes,
            expected_revision=body.get("expected_revision"),
            actor=str(body.get("actor") or "obsidian-user"),
            idempotency_key=body.get("idempotency_key"),
        )
    except Exception as exc:
        return _handle_archive_exc(exc)


@router.post("/api/archive/relations")
async def archive_link_entities(
    body: dict[str, Any],
    engine: NeuralArchiveEngine = Depends(_require_local_auth),
) -> Any:
    try:
        src = str(body.get("source_id") or body.get("source") or "")
        dst = str(body.get("target_id") or body.get("target") or "")
        return engine.link_entities(
            src,
            dst,
            str(body.get("relation") or "related_to"),
            justification=str(body.get("justification") or ""),
            ai_proposed=bool(body.get("ai_proposed", False)),
            verified=body.get("verified"),
            actor=str(body.get("actor") or "obsidian-user"),
        )
    except Exception as exc:
        return _handle_archive_exc(exc)


@router.get("/api/archive/projects")
async def archive_list_projects(engine: NeuralArchiveEngine = Depends(_require_local_auth)) -> dict[str, Any]:
    return {"ok": True, "projects": engine.list_projects()}


@router.get("/api/archive/projects/{project_id}")
async def archive_get_project(project_id: str, engine: NeuralArchiveEngine = Depends(_require_local_auth)) -> Any:
    try:
        return engine.get_project(project_id)
    except Exception as exc:
        return _handle_archive_exc(exc)


@router.get("/api/archive/projects/{project_id}/tree")
def archive_get_project_tree(project_id: str, engine: NeuralArchiveEngine = Depends(_require_local_auth)) -> Any:
    try:
        return engine.get_project_tree(project_id)
    except Exception as exc:
        return _handle_archive_exc(exc)


@router.post("/api/archive/projects/{project_id}/milestones")
async def archive_create_milestone(
    project_id: str,
    body: dict[str, Any],
    engine: NeuralArchiveEngine = Depends(_require_local_auth),
) -> Any:
    try:
        return engine.create_milestone(
            project_id,
            body,
            actor=str(body.get("actor") or "obsidian-user"),
            idempotency_key=body.get("idempotency_key"),
        )
    except Exception as exc:
        return _handle_archive_exc(exc)


@router.patch("/api/archive/milestones/{milestone_id}")
async def archive_update_milestone(
    milestone_id: str,
    body: dict[str, Any],
    engine: NeuralArchiveEngine = Depends(_require_local_auth),
) -> Any:
    try:
        return engine.update_milestone(
            milestone_id,
            status=body.get("status"),
            evidence=body.get("evidence"),
            validated=body.get("validated"),
            human_reviewed=bool(body.get("human_reviewed", True)),
            weight=body.get("weight"),
            note_append=str(body.get("note_append") or ""),
            expected_revision=body.get("expected_revision"),
            actor=str(body.get("actor") or "obsidian-user"),
        )
    except Exception as exc:
        return _handle_archive_exc(exc)


@router.post("/api/archive/projects/{project_id}/contradictions")
async def archive_register_contradiction(
    project_id: str,
    body: dict[str, Any],
    engine: NeuralArchiveEngine = Depends(_require_local_auth),
) -> Any:
    try:
        return engine.register_contradiction(project_id, body, actor=str(body.get("actor") or "obsidian-user"))
    except Exception as exc:
        return _handle_archive_exc(exc)


@router.get("/api/archive/competencies")
def archive_competency_tree(
    domain: str | None = Query(default=None),
    engine: NeuralArchiveEngine = Depends(_require_local_auth),
) -> dict[str, Any]:
    return engine.get_competency_tree(domain=domain)


@router.get("/api/archive/competencies/{concept_id}/dependencies")
async def archive_learning_deps(
    concept_id: str,
    domain_filter: str | None = Query(default=None),
    engine: NeuralArchiveEngine = Depends(_require_local_auth),
) -> dict[str, Any]:
    return engine.get_learning_dependencies(concept_id, domain_filter=domain_filter)


@router.get("/api/archive/domains")
async def archive_domain_overview(engine: NeuralArchiveEngine = Depends(_require_local_auth)) -> dict[str, Any]:
    return engine.get_domain_overview()


@router.get("/api/archive/focus-guidance")
async def archive_focus_guidance(engine: NeuralArchiveEngine = Depends(_require_local_auth)) -> dict[str, Any]:
    return engine.prioritize_focus()


@router.get("/api/archive/states/{state}")
async def archive_list_by_state(
    state: str,
    entity_type: str | None = Query(default=None),
    domain: str | None = Query(default=None),
    engine: NeuralArchiveEngine = Depends(_require_local_auth),
) -> dict[str, Any]:
    return engine.list_entities_by_state(state, entity_type=entity_type, domain=domain)


@router.post("/api/archive/research-lines")
async def archive_create_research_line(
    body: dict[str, Any],
    engine: NeuralArchiveEngine = Depends(_require_local_auth),
) -> Any:
    try:
        return engine.create_research_line(
            str(body.get("topic") or ""),
            domain=str(body.get("domain") or "research"),
            secondary_domains=body.get("secondary_domains"),
            status=str(body.get("status") or "exploratory-interest"),
            description=str(body.get("description") or ""),
            prerequisites=body.get("prerequisites"),
            actor=str(body.get("actor") or "obsidian-user"),
            idempotency_key=body.get("idempotency_key"),
        )
    except Exception as exc:
        return _handle_archive_exc(exc)


# --- Endpoints de Autoridad Cognitiva Integral y Poda (Sección 27) ---
@router.post("/api/archive/branches")
async def archive_create_domain_branch(body: dict[str, Any], engine: NeuralArchiveEngine = Depends(_require_local_auth)) -> Any:
    try:
        return engine.authority.create_domain(
            str(body.get("name") or body.get("title") or ""),
            domain=str(body.get("domain") or "research"),
            parent_domain=body.get("parent_domain"),
            secondary_domains=body.get("secondary_domains"),
            description=str(body.get("description") or ""),
            status=str(body.get("status") or "pending-study"),
            entity_type=str(body.get("entity_type") or "discipline"),
            actor=str(body.get("actor") or "obsidian-user"),
        )
    except Exception as exc:
        return _handle_archive_exc(exc)


@router.post("/api/archive/branches/{branch_id}/expand")
async def archive_expand_branch(branch_id: str, body: dict[str, Any], engine: NeuralArchiveEngine = Depends(_require_local_auth)) -> Any:
    try:
        return engine.authority.expand_branch(branch_id, items=list(body.get("items") or []), actor=str(body.get("actor") or "obsidian-user"))
    except Exception as exc:
        return _handle_archive_exc(exc)


@router.post("/api/archive/branches/{branch_id}/move")
async def archive_move_branch(branch_id: str, body: dict[str, Any], engine: NeuralArchiveEngine = Depends(_require_local_auth)) -> Any:
    try:
        return engine.authority.move_branch(
            branch_id,
            str(body.get("target_folder") or ""),
            target_domain=body.get("target_domain"),
            actor=str(body.get("actor") or "obsidian-user"),
        )
    except Exception as exc:
        return _handle_archive_exc(exc)


@router.post("/api/archive/branches/merge")
async def archive_merge_branches(body: dict[str, Any], engine: NeuralArchiveEngine = Depends(_require_local_auth)) -> Any:
    try:
        return engine.authority.merge_branches(
            str(body.get("source_branch_id") or ""),
            str(body.get("target_branch_id") or ""),
            archive_source=bool(body.get("archive_source", True)),
            actor=str(body.get("actor") or "obsidian-user"),
        )
    except Exception as exc:
        return _handle_archive_exc(exc)


@router.post("/api/archive/branches/{branch_id}/split")
async def archive_split_branch(branch_id: str, body: dict[str, Any], engine: NeuralArchiveEngine = Depends(_require_local_auth)) -> Any:
    try:
        return engine.authority.split_branch(branch_id, list(body.get("formulations") or []), actor=str(body.get("actor") or "obsidian-user"))
    except Exception as exc:
        return _handle_archive_exc(exc)


@router.get("/api/archive/epistemic/{entity_id}/dependencies")
async def archive_epistemic_dependencies(entity_id: str, engine: NeuralArchiveEngine = Depends(_require_local_auth)) -> Any:
    try:
        return engine.authority.analyze_dependencies(entity_id)
    except Exception as exc:
        return _handle_archive_exc(exc)


@router.get("/api/archive/epistemic/{branch_id}/frontier")
async def archive_consistent_frontier(branch_id: str, engine: NeuralArchiveEngine = Depends(_require_local_auth)) -> Any:
    try:
        return engine.authority.find_consistent_frontier(branch_id)
    except Exception as exc:
        return _handle_archive_exc(exc)


@router.post("/api/archive/epistemic/{claim_id}/invalidate")
async def archive_invalidate_claim(claim_id: str, body: dict[str, Any], engine: NeuralArchiveEngine = Depends(_require_local_auth)) -> Any:
    try:
        return engine.authority.invalidate_claim(
            claim_id,
            reason=str(body.get("reason") or ""),
            contradicted_by=body.get("contradicted_by"),
            actor=str(body.get("actor") or "obsidian-user"),
        )
    except Exception as exc:
        return _handle_archive_exc(exc)


@router.get("/api/archive/epistemic/{claim_id}/dependents")
async def archive_review_dependents(claim_id: str, apply_updates: bool = Query(default=False), engine: NeuralArchiveEngine = Depends(_require_local_auth)) -> Any:
    try:
        return engine.authority.review_dependents(claim_id, apply_updates=apply_updates)
    except Exception as exc:
        return _handle_archive_exc(exc)


@router.post("/api/archive/branches/{project_id}/reformulate")
async def archive_reformulate_research(project_id: str, body: dict[str, Any], engine: NeuralArchiveEngine = Depends(_require_local_auth)) -> Any:
    try:
        return engine.authority.reformulate_research(
            project_id,
            new_title=str(body.get("new_title") or ""),
            rationale=str(body.get("rationale") or ""),
            from_frontier_ids=body.get("from_frontier_ids"),
            actor=str(body.get("actor") or "obsidian-user"),
        )
    except Exception as exc:
        return _handle_archive_exc(exc)


@router.post("/api/archive/pruning/propose")
async def archive_propose_pruning(body: dict[str, Any], engine: NeuralArchiveEngine = Depends(_require_local_auth)) -> Any:
    try:
        return engine.authority.propose_pruning(
            str(body.get("branch_id") or ""),
            reason=str(body.get("reason") or ""),
            keep_established_foundations=bool(body.get("keep_established_foundations", True)),
        )
    except Exception as exc:
        return _handle_archive_exc(exc)


@router.post("/api/archive/branches/{branch_id}/archive")
async def archive_branch_endpoint(branch_id: str, body: dict[str, Any] | None = None, engine: NeuralArchiveEngine = Depends(_require_local_auth)) -> Any:
    p = body or {}
    try:
        return engine.authority.archive_branch(
            branch_id,
            reason=str(p.get("reason") or ""),
            keep_established_foundations=bool(p.get("keep_established_foundations", True)),
            actor=str(p.get("actor") or "obsidian-user"),
        )
    except Exception as exc:
        return _handle_archive_exc(exc)


@router.post("/api/archive/branches/{branch_id}/restore")
async def archive_restore_branch(branch_id: str, body: dict[str, Any] | None = None, engine: NeuralArchiveEngine = Depends(_require_local_auth)) -> Any:
    p = body or {}
    try:
        return engine.authority.restore_branch(branch_id, actor=str(p.get("actor") or "obsidian-user"))
    except Exception as exc:
        return _handle_archive_exc(exc)


@router.post("/api/archive/branches/{branch_id}/delete")
async def archive_delete_branch(branch_id: str, body: dict[str, Any] | None = None, engine: NeuralArchiveEngine = Depends(_require_local_auth)) -> Any:
    p = body or {}
    try:
        return engine.authority.delete_branch(
            branch_id,
            reason=str(p.get("reason") or ""),
            keep_established_foundations=bool(p.get("keep_established_foundations", True)),
            confirm_destructive=bool(p.get("confirm_destructive", False)),
            actor=str(p.get("actor") or "obsidian-user"),
        )
    except Exception as exc:
        return _handle_archive_exc(exc)


@router.post("/api/archive/transactions/preview")
async def archive_preview_tx(body: dict[str, Any], engine: NeuralArchiveEngine = Depends(_require_local_auth)) -> Any:
    try:
        return engine.authority.preview_transaction(body)
    except Exception as exc:
        return _handle_archive_exc(exc)


@router.post("/api/archive/transactions/{tx_id}/apply")
async def archive_apply_tx(tx_id: str, body: dict[str, Any] | None = None, engine: NeuralArchiveEngine = Depends(_require_local_auth)) -> Any:
    p = body or {}
    try:
        return engine.authority.apply_transaction(
            tx_id,
            confirm_destructive=bool(p.get("confirm_destructive", False)),
            actor=str(p.get("actor") or "obsidian-user"),
        )
    except Exception as exc:
        return _handle_archive_exc(exc)


@router.post("/api/archive/transactions/{tx_id}/rollback")
async def archive_rollback_tx(tx_id: str, body: dict[str, Any] | None = None, engine: NeuralArchiveEngine = Depends(_require_local_auth)) -> Any:
    p = body or {}
    try:
        return engine.authority.rollback_transaction(tx_id, actor=str(p.get("actor") or "obsidian-user"))
    except Exception as exc:
        return _handle_archive_exc(exc)


@router.get("/api/archive/epistemic-history")
async def archive_epistemic_history(
    entity_id: str | None = Query(default=None),
    limit: int = Query(default=60, ge=1, le=300),
    engine: NeuralArchiveEngine = Depends(_require_local_auth),
) -> dict[str, Any]:
    return engine.authority.get_epistemic_history(entity_id=entity_id, limit=limit)


@router.post("/api/archive/competencies/{competency_id}/evidence")
async def archive_competency_evidence(
    competency_id: str,
    body: dict[str, Any],
    engine: NeuralArchiveEngine = Depends(_require_local_auth),
) -> Any:
    try:
        return engine.competencies.record_competency_evidence(
            competency_id,
            evidence=str(body.get("evidence") or ""),
            evaluation=str(body.get("evaluation") or ""),
            validate_if_reviewed=bool(body.get("validate_if_reviewed", False)),
            actor=str(body.get("actor") or "obsidian-user"),
        )
    except Exception as exc:
        return _handle_archive_exc(exc)


@router.post("/api/archive/sessions")
async def archive_record_session(
    body: dict[str, Any],
    engine: NeuralArchiveEngine = Depends(_require_local_auth),
) -> Any:
    try:
        return engine.record_session(
            body,
            actor=str(body.get("actor") or "obsidian-user"),
            confirmed=bool(body.get("confirmed", True)),
            idempotency_key=body.get("idempotency_key"),
        )
    except Exception as exc:
        return _handle_archive_exc(exc)


@router.get("/api/archive/sessions/pending")
async def archive_pending_sessions(engine: NeuralArchiveEngine = Depends(_require_local_auth)) -> dict[str, Any]:
    return {"ok": True, "pending": engine.sessions.list_pending_confirmations()}


@router.post("/api/archive/sessions/pending/{pending_id}/confirm")
async def archive_confirm_pending_session(
    pending_id: str,
    engine: NeuralArchiveEngine = Depends(_require_local_auth),
) -> Any:
    try:
        return engine.sessions.confirm_pending_session(pending_id)
    except Exception as exc:
        return _handle_archive_exc(exc)


@router.post("/api/archive/embeddings/enable")
async def archive_enable_embeddings(
    body: dict[str, Any] | None = None,
    engine: NeuralArchiveEngine = Depends(_require_local_auth),
) -> dict[str, Any]:
    payload = body or {}
    return engine.enable_neural_embeddings(download=bool(payload.get("download", False)))


@router.post("/api/archive/embeddings/unload")
async def archive_unload_embeddings(
    engine: NeuralArchiveEngine = Depends(_require_local_auth),
) -> dict[str, Any]:
    return engine.unload_neural_embeddings()


@router.get("/api/archive/tasks")
async def archive_pending_tasks(
    project: str | None = Query(default=None),
    engine: NeuralArchiveEngine = Depends(_require_local_auth),
) -> dict[str, Any]:
    return engine.get_pending_tasks(project=project)


@router.post("/api/archive/open-view")
async def archive_open_view(
    body: dict[str, Any],
    engine: NeuralArchiveEngine = Depends(_require_local_auth),
) -> dict[str, Any]:
    return engine.open_view(
        str(body.get("view_id") or "ophanim"),
        body.get("context") if isinstance(body.get("context"), dict) else {},
    )


@router.get("/api/archive/events")
async def archive_recent_events(
    since_seq: int = Query(default=0),
    limit: int = Query(default=60),
    engine: NeuralArchiveEngine = Depends(_require_local_auth),
) -> dict[str, Any]:
    return engine.get_recent_events(since_seq=since_seq, limit=limit)


@router.get("/api/archive/diagnostics")
async def archive_diagnostics(engine: NeuralArchiveEngine = Depends(_require_local_auth)) -> dict[str, Any]:
    return engine.get_diagnostics()


@router.get("/api/archive/workspace-context")
async def archive_get_workspace_context(engine: NeuralArchiveEngine = Depends(_require_local_auth)) -> dict[str, Any]:
    return engine.get_workspace_context()


@router.post("/api/archive/workspace-context")
async def archive_update_workspace_context(
    body: dict[str, Any],
    engine: NeuralArchiveEngine = Depends(_require_local_auth),
) -> dict[str, Any]:
    return engine.update_workspace_context(body, source=str(body.get("source") or "obsidian"))


@router.post("/api/archive/focus")
async def archive_focus_node(
    body: dict[str, Any],
    engine: NeuralArchiveEngine = Depends(_require_local_auth),
) -> dict[str, Any]:
    return engine.focus_node(
        str(body.get("target") or body.get("node_id") or ""),
        mode=body.get("mode"),
        domain=body.get("domain"),
        actor=str(body.get("actor") or "seraph"),
    )


@router.post("/api/archive/milestones/{milestone_id}/reopen")
async def archive_reopen_milestone(
    milestone_id: str,
    body: dict[str, Any] | None = None,
    engine: NeuralArchiveEngine = Depends(_require_local_auth),
) -> Any:
    payload = body or {}
    try:
        return engine.reopen_milestone(
            milestone_id,
            reason=str(payload.get("reason") or ""),
            target_status=str(payload.get("status") or "needs-reformulation"),
            actor=str(payload.get("actor") or "obsidian-user"),
        )
    except Exception as exc:
        return _handle_archive_exc(exc)


@router.post("/api/archive/obsidian-event")
def archive_obsidian_event(
    body: dict[str, Any],
    engine: NeuralArchiveEngine = Depends(_require_local_auth),
) -> dict[str, Any]:
    """Recibe notificaciones reactivas del plugin Obsidian (create/modify/delete/rename/move) y reindexa al instante."""
    return engine.notify_obsidian_vault_event(
        str(body.get("event") or "modify"),
        str(body.get("rel_path") or ""),
        old_path=str(body.get("old_path") or ""),
        correlation_id=str(body.get("correlation_id") or ""),
    )


@router.post("/api/archive/notes/open")
async def archive_open_note_endpoint(
    body: dict[str, Any],
    engine: NeuralArchiveEngine = Depends(_require_local_auth),
) -> Any:
    try:
        return await asyncio.to_thread(
            engine.open_note,
            str(body.get("target") or ""),
            note_id=str(body.get("note_id") or ""),
            rel_path=str(body.get("rel_path") or ""),
            request_id=str(body.get("request_id") or ""),
            action_id=str(body.get("action_id") or ""),
            preserve_ophanim=bool(body.get("preserve_ophanim", True)),
            wait_ack_s=float(body.get("wait_ack_s") or 2.5),
            actor=str(body.get("actor") or "seraph"),
        )
    except Exception as exc:
        return _handle_archive_exc(exc)


@router.post("/api/archive/notes/open-ack")
def archive_note_open_ack_endpoint(
    body: dict[str, Any],
    engine: NeuralArchiveEngine = Depends(_require_local_auth),
) -> dict[str, Any]:
    return engine.events.record_note_open_ack(body, source="obsidian")


@router.post("/api/archive/notes/active-report")
def archive_active_note_report_endpoint(
    body: dict[str, Any],
    engine: NeuralArchiveEngine = Depends(_require_local_auth),
) -> dict[str, Any]:
    return engine.events.record_active_note_report(body, source="obsidian")


async def serve_archive_ws(websocket: WebSocket) -> None:
    engine = _get_engine()
    host = (websocket.client.host if websocket.client else "") or ""
    tok = websocket.query_params.get("token") or websocket.headers.get("x-seraph-archive-token")
    client_kind = (websocket.query_params.get("client") or "obsidian").lower()
    try:
        since_seq = int(websocket.query_params.get("since_seq") or 0)
    except ValueError:
        since_seq = 0
    if host not in {"127.0.0.1", "::1", "localhost", "testclient"} or not engine.auth.verify(tok):
        await websocket.close(code=4401)
        return

    await websocket.accept()
    loop = asyncio.get_running_loop()
    is_obs = client_kind == "obsidian"
    engine.events.publish("seraph.connected", {"client": client_kind, "obsidian_connected": True if is_obs else engine.events.obsidian_connected}, source=client_kind)
    q = engine.events.subscribe(loop, is_obsidian=is_obs)
    try:
        await websocket.send_json(
            {
                "type": "hello",
                "vault_name": engine.vault_root.name,
                "obsidian_connected": engine.events.obsidian_connected,
                "current_seq": engine.events.current_seq,
                "last_sync_utc": engine.events.last_sync_utc,
                "embeddings": engine.embeddings.status(),
                "workspace_context": engine.events.get_workspace_context(),
            }
        )
        # Reconciliación incremental tras desconexión
        if since_seq > 0:
            for missed in engine.events.replay_since(since_seq, limit=60):
                await websocket.send_json(missed)
        if is_obs:
            for pending in engine.events.drain_pending_commands():
                await websocket.send_json(pending)

        async def _sender() -> None:
            while True:
                msg = await q.get()
                await websocket.send_json(msg)

        async def _receiver() -> None:
            while True:
                raw = await websocket.receive_text()
                try:
                    data = json.loads(raw)
                except json.JSONDecodeError:
                    continue
                mtype = str(data.get("type") or "")
                if mtype == "ping":
                    await websocket.send_json({"type": "pong", "seq": engine.events.current_seq})
                elif mtype == "vault_event":
                    await asyncio.to_thread(
                        engine.notify_obsidian_vault_event,
                        str(data.get("event") or "modify"),
                        str(data.get("rel_path") or ""),
                        old_path=str(data.get("old_path") or ""),
                        correlation_id=str(data.get("correlation_id") or ""),
                    )
                elif mtype == "workspace_context":
                    patch = data.get("context") if isinstance(data.get("context"), dict) else data
                    engine.update_workspace_context(patch, source=client_kind)
                elif mtype == "note_open_ack":
                    ack = data.get("ack") if isinstance(data.get("ack"), dict) else data
                    engine.events.record_note_open_ack(ack, source=client_kind)
                elif mtype == "active_note_report":
                    rep = data.get("report") if isinstance(data.get("report"), dict) else data
                    engine.events.record_active_note_report(rep, source=client_kind)

        send_task = asyncio.create_task(_sender())
        recv_task = asyncio.create_task(_receiver())
        done, pending_tasks = await asyncio.wait({send_task, recv_task}, return_when=asyncio.FIRST_COMPLETED)
        for t in pending_tasks:
            t.cancel()
        for t in done:
            try:
                t.result()
            except WebSocketDisconnect:
                pass
    except WebSocketDisconnect:
        pass
    finally:
        engine.events.unsubscribe(loop, q, is_obsidian=is_obs)
        engine.events.publish("seraph.disconnected", {"client": client_kind, "obsidian_connected": engine.events.obsidian_connected}, source=client_kind)


# Montaje condicional de la capa Desktop OS (Secciones 28–32), estrictamente aislada del perfil Droid
try:
    from app.system_agent import is_desktop_os_agent_enabled as _desktop_os_enabled
    if _desktop_os_enabled():
        from app.system_agent.api import router as _system_agent_router
        router.include_router(_system_agent_router)
except Exception:
    pass
