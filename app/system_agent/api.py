"""API HTTP local autenticada para SERAPH System Agent, Digital Environment Map, Resource Governor y Permisos (Secciones 28–32)."""
from __future__ import annotations

from typing import Any

from fastapi import APIRouter, Depends, HTTPException, Query, Request
from fastapi.responses import JSONResponse

from app.neural_archive.engine import NeuralArchiveEngine

from .agent import SeraphSystemAgent, get_system_agent
from .permissions import PermissionDeniedError

router = APIRouter(tags=["seraph-system-agent"])

_CUSTOM_AGENT: SeraphSystemAgent | None = None


def set_system_agent_router_instance(agent: SeraphSystemAgent | None) -> None:
    global _CUSTOM_AGENT
    _CUSTOM_AGENT = agent


def _require_system_auth(request: Request) -> SeraphSystemAgent:
    from app.neural_archive.api import _get_engine as _get_archive_engine

    host = (request.client.host if request.client else "") or ""
    if host not in {"127.0.0.1", "::1", "localhost", "testclient"}:
        raise HTTPException(status_code=403, detail="System Agent API solo acepta conexiones loopback locales.")
    arch: NeuralArchiveEngine = _get_archive_engine()
    tok = request.headers.get("x-seraph-archive-token") or request.headers.get("authorization") or request.query_params.get("token")
    if not arch.auth.verify(tok):
        raise HTTPException(status_code=401, detail="Token local ausente o inválido.")
    if _CUSTOM_AGENT is not None:
        return _CUSTOM_AGENT
    return get_system_agent(archive_engine=arch)


def _handle_sys_exc(exc: Exception) -> JSONResponse:
    if isinstance(exc, PermissionDeniedError):
        return JSONResponse(status_code=403, content=exc.to_dict())
    if isinstance(exc, FileNotFoundError):
        return JSONResponse(status_code=404, content={"ok": False, "error": str(exc)})
    if isinstance(exc, FileExistsError):
        return JSONResponse(status_code=409, content={"ok": False, "error": str(exc)})
    if isinstance(exc, ValueError):
        return JSONResponse(status_code=422, content={"ok": False, "error": str(exc)})
    return JSONResponse(status_code=500, content={"ok": False, "error": str(exc)})


# --- Descubrimiento, ventanas, apps y workspaces (Sección 28) ---
@router.get("/api/system/capabilities")
async def sys_capabilities(agent: SeraphSystemAgent = Depends(_require_system_auth)) -> Any:
    try:
        return agent.apps.discover_capabilities()
    except Exception as exc:
        return _handle_sys_exc(exc)


@router.get("/api/system/windows")
async def sys_windows(agent: SeraphSystemAgent = Depends(_require_system_auth)) -> Any:
    try:
        return agent.apps.list_windows()
    except Exception as exc:
        return _handle_sys_exc(exc)


@router.get("/api/system/processes")
async def sys_processes(limit: int = Query(default=25, ge=1, le=120), agent: SeraphSystemAgent = Depends(_require_system_auth)) -> Any:
    try:
        return agent.apps.list_running_apps(limit=limit)
    except Exception as exc:
        return _handle_sys_exc(exc)


@router.post("/api/system/apps/launch")
async def sys_launch_app(body: dict[str, Any], agent: SeraphSystemAgent = Depends(_require_system_auth)) -> Any:
    try:
        return agent.apps.launch_app(
            str(body.get("app_name") or ""),
            args=body.get("args"),
            cwd=body.get("cwd"),
            origin=str(body.get("origin") or "user"),
        )
    except Exception as exc:
        return _handle_sys_exc(exc)


@router.post("/api/system/windows/control")
async def sys_control_window(body: dict[str, Any], agent: SeraphSystemAgent = Depends(_require_system_auth)) -> Any:
    try:
        return agent.apps.control_window(
            body.get("target") or "",
            str(body.get("action") or "focus"),
            bounds=body.get("bounds"),
            origin=str(body.get("origin") or "user"),
        )
    except Exception as exc:
        return _handle_sys_exc(exc)


@router.get("/api/system/windows/active")
async def sys_active_window(agent: SeraphSystemAgent = Depends(_require_system_auth)) -> Any:
    try:
        return agent.apps.get_active_window()
    except Exception as exc:
        return _handle_sys_exc(exc)


@router.post("/api/system/windows/side-by-side")
async def sys_side_by_side(body: dict[str, Any], agent: SeraphSystemAgent = Depends(_require_system_auth)) -> Any:
    try:
        return agent.apps.arrange_side_by_side(
            body.get("left_target") or "",
            body.get("right_target") or "",
            ratio=float(body.get("ratio") or 0.5),
            origin=str(body.get("origin") or "user"),
        )
    except Exception as exc:
        return _handle_sys_exc(exc)


@router.post("/api/system/documents/open")
async def sys_open_document(body: dict[str, Any], agent: SeraphSystemAgent = Depends(_require_system_auth)) -> Any:
    try:
        return agent.apps.open_document(
            str(body.get("path") or ""),
            origin=str(body.get("origin") or "user"),
        )
    except Exception as exc:
        return _handle_sys_exc(exc)


@router.get("/api/system/workspaces")
async def sys_list_workspaces(agent: SeraphSystemAgent = Depends(_require_system_auth)) -> Any:
    try:
        return agent.apps.list_workspaces()
    except Exception as exc:
        return _handle_sys_exc(exc)


@router.post("/api/system/workspaces/save")
async def sys_save_workspace(body: dict[str, Any], agent: SeraphSystemAgent = Depends(_require_system_auth)) -> Any:
    try:
        return agent.apps.save_workspace(
            str(body.get("name") or "default"),
            archive_project=str(body.get("archive_project") or ""),
            archive_mode=str(body.get("archive_mode") or "ophanim"),
            notes=str(body.get("notes") or ""),
            origin=str(body.get("origin") or "user"),
        )
    except Exception as exc:
        return _handle_sys_exc(exc)


@router.post("/api/system/workspaces/restore")
async def sys_restore_workspace(body: dict[str, Any], agent: SeraphSystemAgent = Depends(_require_system_auth)) -> Any:
    try:
        return agent.apps.restore_workspace(str(body.get("name") or "default"), origin=str(body.get("origin") or "user"))
    except Exception as exc:
        return _handle_sys_exc(exc)


# --- Sistema de archivos autorizado (Sección 28.3) ---
@router.post("/api/system/files/index")
async def sys_index_files(agent: SeraphSystemAgent = Depends(_require_system_auth)) -> Any:
    try:
        return agent.files.index_authorized_roots()
    except Exception as exc:
        return _handle_sys_exc(exc)


@router.post("/api/system/files/search")
async def sys_search_files(body: dict[str, Any], agent: SeraphSystemAgent = Depends(_require_system_auth)) -> Any:
    try:
        return agent.files.search_files(
            str(body.get("query") or ""),
            ext=body.get("ext"),
            content_pattern=body.get("content_pattern"),
            root=body.get("root"),
            limit=int(body.get("limit") or 40),
            origin=str(body.get("origin") or "user"),
        )
    except Exception as exc:
        return _handle_sys_exc(exc)


@router.post("/api/system/files/read")
async def sys_read_file(body: dict[str, Any], agent: SeraphSystemAgent = Depends(_require_system_auth)) -> Any:
    try:
        return agent.files.read_authorized_file(str(body.get("path") or ""), origin=str(body.get("origin") or "user"))
    except Exception as exc:
        return _handle_sys_exc(exc)


@router.post("/api/system/files/organize")
async def sys_organize_folder(body: dict[str, Any], agent: SeraphSystemAgent = Depends(_require_system_auth)) -> Any:
    try:
        return agent.files.organize_folder(
            str(body.get("folder") or ""),
            dry_run=bool(body.get("dry_run", True)),
            origin=str(body.get("origin") or "user"),
        )
    except Exception as exc:
        return _handle_sys_exc(exc)


@router.get("/api/system/files/duplicates")
async def sys_find_duplicates(root: str | None = Query(default=None), agent: SeraphSystemAgent = Depends(_require_system_auth)) -> Any:
    try:
        return agent.files.find_duplicates(root=root)
    except Exception as exc:
        return _handle_sys_exc(exc)


@router.post("/api/system/scripts/run")
async def sys_run_script(body: dict[str, Any], agent: SeraphSystemAgent = Depends(_require_system_auth)) -> Any:
    try:
        return agent.apps.run_authorized_python_script(
            str(body.get("script_path") or ""),
            args=body.get("args"),
            timeout_s=float(body.get("timeout_s") or 30.0),
            explicit_approval=bool(body.get("explicit_approval", False)),
            origin=str(body.get("origin") or "user"),
        )
    except Exception as exc:
        return _handle_sys_exc(exc)


@router.post("/api/system/coordinate")
async def sys_coordinate(body: dict[str, Any], agent: SeraphSystemAgent = Depends(_require_system_auth)) -> Any:
    try:
        return agent.coordinate_scientific_task(
            str(body.get("objective") or ""),
            query=str(body.get("query") or ""),
            run_script=body.get("run_script"),
            record_project=body.get("record_project"),
            explicit_approval=bool(body.get("explicit_approval", False)),
            origin=str(body.get("origin") or "user"),
        )
    except Exception as exc:
        return _handle_sys_exc(exc)


# --- SERAPH Digital Environment Map (Sección 29) ---
@router.get("/api/env-map")
async def env_map_snapshot(
    kind: str | None = Query(default=None),
    project_id: str | None = Query(default=None),
    agent: SeraphSystemAgent = Depends(_require_system_auth),
) -> Any:
    return agent.env_map.get_map_snapshot(kind=kind, project_id=project_id)


@router.post("/api/env-map/refresh")
async def env_map_refresh(body: dict[str, Any] | None = None, agent: SeraphSystemAgent = Depends(_require_system_auth)) -> Any:
    p = body or {}
    return agent.env_map.refresh_map(reindex_files=bool(p.get("reindex_files", True)))


@router.get("/api/env-map/projects/{query}")
async def env_map_project(query: str, agent: SeraphSystemAgent = Depends(_require_system_auth)) -> Any:
    return agent.env_map.get_project_digital_context(query)


# --- SERAPH Resource Governor (Sección 30) ---
@router.get("/api/governor/telemetry")
async def gov_telemetry(
    top_processes: int = Query(default=8, ge=1, le=25),
    include_gpu: bool = Query(default=True),
    agent: SeraphSystemAgent = Depends(_require_system_auth),
) -> Any:
    try:
        return agent.governor.get_telemetry(top_processes=top_processes, include_gpu=include_gpu)
    except Exception as exc:
        return _handle_sys_exc(exc)


@router.post("/api/governor/profile")
async def gov_set_profile(body: dict[str, Any], agent: SeraphSystemAgent = Depends(_require_system_auth)) -> Any:
    try:
        return agent.governor.set_profile(str(body.get("profile") or "research"), origin=str(body.get("origin") or "user"))
    except Exception as exc:
        return _handle_sys_exc(exc)


@router.post("/api/governor/release")
async def gov_release(body: dict[str, Any] | None = None, agent: SeraphSystemAgent = Depends(_require_system_auth)) -> Any:
    p = body or {}
    try:
        return agent.governor.release_unneeded_resources(origin=str(p.get("origin") or "user"))
    except Exception as exc:
        return _handle_sys_exc(exc)


@router.post("/api/governor/priority")
async def gov_priority(body: dict[str, Any], agent: SeraphSystemAgent = Depends(_require_system_auth)) -> Any:
    try:
        return agent.governor.set_safe_priority(
            str(body.get("priority") or "normal"),
            pid=body.get("pid"),
            origin=str(body.get("origin") or "user"),
        )
    except Exception as exc:
        return _handle_sys_exc(exc)


# --- Panel de Permisos y Autoridad Operativa (Sección 31) ---
@router.get("/api/permissions")
async def perm_get(agent: SeraphSystemAgent = Depends(_require_system_auth)) -> dict[str, Any]:
    return {"ok": True, "policy": agent.permissions.get_policy()}


@router.get("/api/permissions/audit")
async def perm_audit(limit: int = Query(default=80, ge=1, le=300), agent: SeraphSystemAgent = Depends(_require_system_auth)) -> dict[str, Any]:
    return {"ok": True, "entries": agent.permissions.get_audit_log(limit=limit)}


@router.post("/api/permissions/read-only")
async def perm_readonly(body: dict[str, Any], agent: SeraphSystemAgent = Depends(_require_system_auth)) -> dict[str, Any]:
    return {"ok": True, "policy": agent.permissions.set_read_only(bool(body.get("enabled", True)))}


@router.post("/api/permissions/pause")
async def perm_pause(body: dict[str, Any], agent: SeraphSystemAgent = Depends(_require_system_auth)) -> dict[str, Any]:
    return {"ok": True, "policy": agent.permissions.set_automations_paused(bool(body.get("paused", True)))}


@router.post("/api/permissions/emergency-stop")
async def perm_emergency(body: dict[str, Any], agent: SeraphSystemAgent = Depends(_require_system_auth)) -> dict[str, Any]:
    return {"ok": True, "policy": agent.permissions.trigger_emergency_stop(bool(body.get("active", True)))}


@router.post("/api/permissions/roots/add")
async def perm_add_root(body: dict[str, Any], agent: SeraphSystemAgent = Depends(_require_system_auth)) -> Any:
    try:
        return agent.permissions.add_authorized_root(str(body.get("folder") or ""))
    except Exception as exc:
        return _handle_sys_exc(exc)


@router.post("/api/permissions/grant")
async def perm_grant(body: dict[str, Any], agent: SeraphSystemAgent = Depends(_require_system_auth)) -> Any:
    try:
        return {"ok": True, "policy": agent.permissions.grant_persistent(str(body.get("action") or ""))}
    except Exception as exc:
        return _handle_sys_exc(exc)


@router.post("/api/permissions/revoke")
async def perm_revoke(body: dict[str, Any], agent: SeraphSystemAgent = Depends(_require_system_auth)) -> Any:
    try:
        return {"ok": True, "policy": agent.permissions.revoke_action(str(body.get("action") or ""))}
    except Exception as exc:
        return _handle_sys_exc(exc)
