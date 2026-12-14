"""Registro de herramientas Desktop `os.*`, `envmap.*`, `governor.*` y `permissions.*` en SERAPH (Secciones 28–32)."""
from __future__ import annotations

import re
import unicodedata
from typing import Any

from . import is_desktop_os_agent_enabled
from .agent import SeraphSystemAgent, get_system_agent


def _agent(ctx: dict[str, Any]) -> SeraphSystemAgent:
    custom = ctx.get("system_agent")
    if isinstance(custom, SeraphSystemAgent):
        return custom
    arch = ctx.get("archive_engine")
    return get_system_agent(archive_engine=arch)


def _wrap(res: dict[str, Any], summary: str) -> dict[str, Any]:
    return {"ok": bool(res.get("ok", True)), "summary": summary, "data": res, "ui_events": []}


def register_system_agent_tools(registry: Any, ToolSpec: Any) -> None:
    """Registra herramientas de la capa OS Desktop (nunca activas en perfil Droid)."""
    if not is_desktop_os_agent_enabled():
        return

    async def h_discover(args: dict[str, Any], ctx: dict[str, Any]) -> dict[str, Any]:
        res = _agent(ctx).apps.discover_capabilities()
        avail = [k for k, v in res["tools"].items() if v.get("available")]
        return _wrap(res, f"Capacidades descubiertas en Windows: {', '.join(avail)}.")

    async def h_search_files(args: dict[str, Any], ctx: dict[str, Any]) -> dict[str, Any]:
        res = _agent(ctx).files.search_files(
            str(args.get("query") or ""),
            ext=args.get("ext"),
            content_pattern=args.get("content_pattern"),
            root=args.get("root"),
            limit=int(args.get("limit") or 30),
        )
        return _wrap(res, f"{res['count']} archivos autorizados encontrados para «{res['query']}».")

    async def h_read_file(args: dict[str, Any], ctx: dict[str, Any]) -> dict[str, Any]:
        res = _agent(ctx).files.read_authorized_file(str(args.get("path") or ""))
        return _wrap(res, f"Archivo leído: {res['name']} ({res['size_bytes']} bytes).")

    async def h_create_file(args: dict[str, Any], ctx: dict[str, Any]) -> dict[str, Any]:
        res = _agent(ctx).files.create_file(str(args.get("path") or ""), str(args.get("content") or ""), overwrite=bool(args.get("overwrite", False)))
        return _wrap(res, f"Archivo creado en {res['path']}.")

    async def h_organize(args: dict[str, Any], ctx: dict[str, Any]) -> dict[str, Any]:
        res = _agent(ctx).files.organize_folder(str(args.get("folder") or ""), dry_run=bool(args.get("dry_run", True)))
        mode = "simulación" if res["dry_run"] else "aplicada"
        return _wrap(res, f"Organización ({mode}) de {res['folder']}: {res['planned_moves']} movimientos.")

    async def h_dups(args: dict[str, Any], ctx: dict[str, Any]) -> dict[str, Any]:
        res = _agent(ctx).files.find_duplicates(root=args.get("root"))
        return _wrap(res, f"{res['duplicate_groups_count']} grupos de archivos duplicados detectados.")

    async def h_list_windows(args: dict[str, Any], ctx: dict[str, Any]) -> dict[str, Any]:
        res = _agent(ctx).apps.list_windows()
        return _wrap(res, f"{res['count']} ventanas activas enumeradas.")

    async def h_list_procs(args: dict[str, Any], ctx: dict[str, Any]) -> dict[str, Any]:
        res = _agent(ctx).apps.list_running_apps(limit=int(args.get("limit") or 15))
        return _wrap(res, f"Top {len(res['processes'])} procesos por consumo de RAM.")

    async def h_launch_app(args: dict[str, Any], ctx: dict[str, Any]) -> dict[str, Any]:
        res = _agent(ctx).apps.launch_app(str(args.get("app_name") or ""), args=args.get("args"), cwd=args.get("cwd"))
        if res.get("ok") and res.get("window_verified"):
            msg = f"Aplicación «{res.get('window_title') or res.get('app')}» abierta y verificada en Windows."
        elif res.get("ok"):
            msg = f"Aplicación {res.get('app')} iniciada (PID {res.get('pid')})."
        else:
            msg = str(res.get("error") or f"No pude verificar la apertura de {args.get('app_name')}.")
        return _wrap(res, msg)

    async def h_control_win(args: dict[str, Any], ctx: dict[str, Any]) -> dict[str, Any]:
        res = _agent(ctx).apps.control_window(args.get("target") or "", str(args.get("action") or "focus"), bounds=args.get("bounds"))
        if res.get("ok") and res.get("verified"):
            msg = f"Ventana «{res.get('title')}»: {res.get('action')} verificado (estado: {res.get('window_state')})."
        else:
            msg = str(res.get("error") or f"No pude confirmar {args.get('action')} en la ventana.")
        return _wrap(res, msg)

    async def h_open_doc(args: dict[str, Any], ctx: dict[str, Any]) -> dict[str, Any]:
        res = _agent(ctx).apps.open_document(str(args.get("path") or ""))
        return _wrap(res, f"Documento real abierto en Windows: {res.get('opened')}.")

    async def h_active_win(args: dict[str, Any], ctx: dict[str, Any]) -> dict[str, Any]:
        res = _agent(ctx).apps.get_active_window()
        msg = f"Ventana activa: «{res.get('title')}» ({res.get('process')})." if res.get("ok") else str(res.get("error"))
        return _wrap(res, msg)

    async def h_side_by_side(args: dict[str, Any], ctx: dict[str, Any]) -> dict[str, Any]:
        res = _agent(ctx).apps.arrange_side_by_side(
            args.get("left_target") or "",
            args.get("right_target") or "",
            ratio=float(args.get("ratio") or 0.5),
        )
        if res.get("ok"):
            lt = (res.get("left") or {}).get("title") or args.get("left_target")
            rt = (res.get("right") or {}).get("title") or args.get("right_target")
            msg = f"Ventanas ubicadas lado a lado y verificadas: «{lt}» a la izquierda y «{rt}» a la derecha."
        else:
            msg = str(res.get("error") or "No pude posicionar ambas ventanas lado a lado.")
        return _wrap(res, msg)

    async def h_save_ws(args: dict[str, Any], ctx: dict[str, Any]) -> dict[str, Any]:
        res = _agent(ctx).apps.save_workspace(
            str(args.get("name") or "default"),
            archive_project=str(args.get("archive_project") or ""),
            archive_mode=str(args.get("archive_mode") or "ophanim"),
        )
        return _wrap(res, f"Espacio de trabajo «{res['name']}» guardado ({res['windows_captured']} ventanas).")

    async def h_restore_ws(args: dict[str, Any], ctx: dict[str, Any]) -> dict[str, Any]:
        res = _agent(ctx).apps.restore_workspace(str(args.get("name") or "default"))
        return _wrap(res, f"Espacio de trabajo «{res['name']}» restaurado ({len(res['repositioned_windows'])} ventanas).")

    async def h_run_py(args: dict[str, Any], ctx: dict[str, Any]) -> dict[str, Any]:
        res = _agent(ctx).apps.run_authorized_python_script(
            str(args.get("script_path") or ""),
            args=args.get("args"),
            timeout_s=float(args.get("timeout_s") or 30.0),
            explicit_approval=bool(args.get("explicit_approval", False)),
        )
        return _wrap(res, f"Script {res['script']} finalizó con código {res['returncode']} en {res['elapsed_ms']} ms.")

    async def h_coord(args: dict[str, Any], ctx: dict[str, Any]) -> dict[str, Any]:
        res = _agent(ctx).coordinate_scientific_task(
            str(args.get("objective") or ""),
            query=str(args.get("query") or ""),
            run_script=args.get("run_script"),
            record_project=args.get("record_project"),
            explicit_approval=bool(args.get("explicit_approval", False)),
        )
        return _wrap(res, f"Flujo coordinado completado: {len(res['archive_hits'])} notas y {len(res['file_hits'])} archivos locales.")

    async def h_env_refresh(args: dict[str, Any], ctx: dict[str, Any]) -> dict[str, Any]:
        res = _agent(ctx).env_map.refresh_map(reindex_files=bool(args.get("reindex_files", True)))
        return _wrap(res, f"Mapa digital actualizado en {res['elapsed_ms']} ms.")

    async def h_env_proj(args: dict[str, Any], ctx: dict[str, Any]) -> dict[str, Any]:
        res = _agent(ctx).env_map.get_project_digital_context(str(args.get("query") or ""))
        return _wrap(res, f"Contexto digital de «{res['query']}»: {len(res['archive_notes'])} notas, {len(res['matching_files'])} archivos.")

    async def h_gov_tel(args: dict[str, Any], ctx: dict[str, Any]) -> dict[str, Any]:
        res = _agent(ctx).governor.get_telemetry(top_processes=int(args.get("top_processes") or 8))
        return _wrap(res, f"RAM libre {res['memory']['available_mb']} MB ({res['memory']['percent']}%), CPU {res['cpu']['percent']}%, perfil {res['profile']}.")

    async def h_gov_prof(args: dict[str, Any], ctx: dict[str, Any]) -> dict[str, Any]:
        res = _agent(ctx).governor.set_profile(str(args.get("profile") or "research"))
        return _wrap(res, f"Perfil operativo activado: {res['spec']['label']} (Ophanim={res['spec']['ophanim_quality']}).")

    async def h_gov_rel(args: dict[str, Any], ctx: dict[str, Any]) -> dict[str, Any]:
        res = _agent(ctx).governor.release_unneeded_resources()
        return _wrap(res, f"Recursos propios liberados ({res['freed_mb']} MB); Runtime sigue operativo.")

    async def h_perm_pol(args: dict[str, Any], ctx: dict[str, Any]) -> dict[str, Any]:
        pol = _agent(ctx).permissions.get_policy()
        return _wrap({"ok": True, "policy": pol}, f"Nivel autónomo máximo: {pol['max_autonomous_level']}, solo lectura={pol['read_only_mode']}, emergencia={pol['emergency_stop']}.")

    specs = [
        ToolSpec("os.discover_capabilities", "Descubre herramientas científicas y APIs realmente instaladas en Windows.", "reversible", {"type": "object", "properties": {}}, h_discover, family="system"),
        ToolSpec("os.search_files", "Busca archivos autorizados fuera de Obsidian por nombre, extensión o contenido (p. ej. Runge-Kutta).", "reversible", {"type": "object", "properties": {"query": {"type": "string"}, "ext": {"type": "string"}, "content_pattern": {"type": "string"}, "limit": {"type": "integer"}}}, h_search_files, family="system"),
        ToolSpec("os.read_file", "Lee un archivo dentro de ubicaciones autorizadas excluyendo credenciales y secretos.", "reversible", {"type": "object", "properties": {"path": {"type": "string"}}, "required": ["path"]}, h_read_file, family="system"),
        ToolSpec("os.create_file", "Crea un archivo de texto dentro de una ubicación autorizada.", "reversible", {"type": "object", "properties": {"path": {"type": "string"}, "content": {"type": "string"}, "overwrite": {"type": "boolean"}}, "required": ["path", "content"]}, h_create_file, family="system"),
        ToolSpec("os.organize_folder", "Clasifica documentos y scripts de una carpeta autorizada (soporta dry_run).", "reversible", {"type": "object", "properties": {"folder": {"type": "string"}, "dry_run": {"type": "boolean"}}, "required": ["folder"]}, h_organize, family="system"),
        ToolSpec("os.find_duplicates", "Detecta archivos duplicados por SHA-256 en ubicaciones autorizadas.", "reversible", {"type": "object", "properties": {"root": {"type": "string"}}}, h_dups, family="system"),
        ToolSpec("os.list_windows", "Lista ventanas visibles en Windows con sus coordenadas y procesos.", "reversible", {"type": "object", "properties": {}}, h_list_windows, family="system"),
        ToolSpec("os.list_running_apps", "Lista procesos en ejecución ordenados por consumo de RAM.", "reversible", {"type": "object", "properties": {"limit": {"type": "integer"}}}, h_list_procs, family="system"),
        ToolSpec("os.launch_app", "Abre una aplicación instalada realmente en Windows (Bloc de notas/notepad, VS Code, Obsidian, MATLAB si está instalado, etc.) y verifica la ventana.", "reversible", {"type": "object", "properties": {"app_name": {"type": "string"}, "args": {"type": "array", "items": {"type": "string"}}, "cwd": {"type": "string"}}, "required": ["app_name"]}, h_launch_app, family="system"),
        ToolSpec("os.control_window", "Organiza y verifica ventanas Win32 (focus, restore, minimize, maximize, move_resize, request_close vía WM_CLOSE).", "reversible", {"type": "object", "properties": {"target": {"type": "string"}, "action": {"type": "string"}, "bounds": {"type": "object"}}, "required": ["target", "action"]}, h_control_win, family="system"),
        ToolSpec("os.open_document", "Abre un documento real dentro de ubicaciones autorizadas usando su aplicación asociada en Windows.", "reversible", {"type": "object", "properties": {"path": {"type": "string"}}, "required": ["path"]}, h_open_doc, family="system"),
        ToolSpec("os.get_active_window", "Identifica la ventana y aplicación actualmente activas en primer plano en Windows.", "reversible", {"type": "object", "properties": {}}, h_active_win, family="system"),
        ToolSpec("os.arrange_side_by_side", "Coloca dos ventanas reales de Windows lado a lado en el escritorio y verifica sus coordenadas finales.", "reversible", {"type": "object", "properties": {"left_target": {"type": "string"}, "right_target": {"type": "string"}, "ratio": {"type": "number"}}, "required": ["left_target", "right_target"]}, h_side_by_side, family="system"),
        ToolSpec("os.save_workspace", "Guarda el estado actual de ventanas y contexto de Neural Archive como espacio de trabajo nombrado.", "reversible", {"type": "object", "properties": {"name": {"type": "string"}, "archive_project": {"type": "string"}}, "required": ["name"]}, h_save_ws, family="system"),
        ToolSpec("os.restore_workspace", "Restaura un espacio de trabajo previamente guardado.", "reversible", {"type": "object", "properties": {"name": {"type": "string"}}, "required": ["name"]}, h_restore_ws, family="system"),
        ToolSpec("os.run_python_script", "Ejecuta un script Python ubicado en rutas autorizadas con captura verificable.", "admin", {"type": "object", "properties": {"script_path": {"type": "string"}, "args": {"type": "array", "items": {"type": "string"}}, "explicit_approval": {"type": "boolean"}}, "required": ["script_path"]}, h_run_py, family="system"),
        ToolSpec("os.coordinate_scientific_task", "Orquesta búsqueda en Neural Archive, mapa digital, ejecución autorizada y registro documental.", "reversible", {"type": "object", "properties": {"objective": {"type": "string"}, "query": {"type": "string"}, "run_script": {"type": "string"}, "record_project": {"type": "string"}}, "required": ["objective"]}, h_coord, family="system"),
        ToolSpec("envmap.refresh", "Actualiza el SERAPH Digital Environment Map y reconcilia archivos movidos o faltantes.", "reversible", {"type": "object", "properties": {"reindex_files": {"type": "boolean"}}}, h_env_refresh, family="system"),
        ToolSpec("envmap.get_project_context", "Recupera todos los archivos, scripts, simulaciones y notas de un proyecto en el computador.", "reversible", {"type": "object", "properties": {"query": {"type": "string"}}, "required": ["query"]}, h_env_proj, family="system"),
        ToolSpec("governor.get_telemetry", "Monitoriza RAM, CPU, GPU, disco, procesos top y working set de SERAPH.", "reversible", {"type": "object", "properties": {"top_processes": {"type": "integer"}}}, h_gov_tel, family="system"),
        ToolSpec("governor.set_profile", "Activa un perfil operativo (standby, academic, research, engineering, performance, cinematic).", "reversible", {"type": "object", "properties": {"profile": {"type": "string"}}, "required": ["profile"]}, h_gov_prof, family="system"),
        ToolSpec("governor.release_resources", "Libera recursos de motores pesados de SERAPH (ONNX/cachés) manteniendo Runtime activo.", "reversible", {"type": "object", "properties": {}}, h_gov_rel, family="system"),
        ToolSpec("permissions.get_policy", "Consulta la política de permisos en 5 niveles, ubicaciones autorizadas y controles de seguridad.", "reversible", {"type": "object", "properties": {}}, h_perm_pol, family="system"),
    ]
    for sp in specs:
        registry.register(sp)


def _fold(text: str) -> str:
    clean = "".join(c for c in unicodedata.normalize("NFD", str(text or "").strip()) if not unicodedata.combining(c))
    clean = re.sub(r"^(?:hola\s+|oye\s+)?seraph\s*[,.:;!¡¿?]*\s*", "", clean, flags=re.I)
    return re.sub(r"[¿?¡!.,;]+$", "", clean).strip().lower()


def parse_system_fast_command(text: str) -> dict[str, Any] | None:
    """Enruta determinísticamente comandos naturales de System Agent y Resource Governor (Secciones 28.6 y 30.4)."""
    if not is_desktop_os_agent_enabled():
        return None
    q = _fold(text)
    if not q:
        return None

    if re.search(r"\b(?:procesos?\s+(?:que\s+)?estan\s+consumiendo\s+mas\s+recursos|consumo\s+de\s+(?:ram|cpu|recursos)|telemetria\s+del\s+sistema)\b", q):
        return {"action": "system_tool", "tool_name": "governor.get_telemetry", "tool_args": {"top_processes": 8}}

    if re.search(r"\blibera\s+(?:los\s+)?recursos\s+(?:utilizados\s+por\s+tus\s+motores|de\s+tus\s+motores|que\s+no\s+necesitamos)\b", q):
        return {"action": "system_tool", "tool_name": "governor.release_resources", "tool_args": {}}

    m_prof = re.search(r"\b(?:activa|cambia\s+al?|pon)\s+(?:el\s+)?perfil\s+(?:operativo\s+)?(standby|reposo|academic|academico|research|investigacion|engineering|ingenieria|performance|rendimiento|cinematic|cinematico)\b", q)
    if m_prof:
        return {"action": "system_tool", "tool_name": "governor.set_profile", "tool_args": {"profile": m_prof.group(1)}}

    m_rk = re.search(r"\bbusca\s+(?:las\s+)?simulaciones\s+que\s+contienen\s+(?:el\s+metodo\s+)?(.+)$", q)
    if m_rk:
        return {"action": "system_tool", "tool_name": "os.search_files", "tool_args": {"query": "", "content_pattern": m_rk.group(1).strip(), "limit": 20}}

    m_rec = re.search(r"\brecupera\s+todo\s+lo\s+relacionado\s+con\s+(?:nuestra\s+|nuestro\s+|la\s+|el\s+)?(.+)$", q)
    if m_rec:
        return {"action": "system_tool", "tool_name": "envmap.get_project_context", "tool_args": {"query": m_rec.group(1).strip()}}

    m_sws = re.search(r"\bguarda\s+(?:el\s+estado\s+de\s+)?(?:este\s+espacio\s+de\s+trabajo|esta\s+sesion\s+de\s+investigacion)(?:\s+como\s+([a-z0-9_\s\-]+))?", q)
    if m_sws:
        return {"action": "system_tool", "tool_name": "os.save_workspace", "tool_args": {"name": (m_sws.group(1) or "investigacion").strip()}}

    m_rws = re.search(r"\brestaura\s+(?:mi\s+|el\s+)?espacio\s+de\s+trabajo\s+(.+)$", q)
    if m_rws:
        return {"action": "system_tool", "tool_name": "os.restore_workspace", "tool_args": {"name": m_rws.group(1).strip()}}

    return None


def execute_system_fast_command(cmd: dict[str, Any], agent: SeraphSystemAgent | None = None) -> dict[str, Any]:
    ag = agent or get_system_agent()
    tname = str(cmd.get("tool_name") or "")
    args = dict(cmd.get("tool_args") or {})
    try:
        if tname == "governor.get_telemetry":
            res = ag.governor.get_telemetry(top_processes=int(args.get("top_processes") or 8), include_gpu=False)
            top3 = ", ".join(f"{p['name']} ({p['rss_mb']} MB)" for p in res["top_processes"][:3])
            return {"ok": True, "result": res, "reply": f"RAM libre: {res['memory']['available_mb']} MB · CPU: {res['cpu']['percent']}% · Top procesos: {top3}."}
        if tname == "governor.release_resources":
            res = ag.governor.release_unneeded_resources()
            return {"ok": True, "result": res, "reply": f"Recursos propios liberados ({res['freed_mb']} MB); SERAPH Runtime permanece disponible."}
        if tname == "governor.set_profile":
            res = ag.governor.set_profile(str(args.get("profile") or "research"))
            return {"ok": True, "result": res, "reply": f"Perfil operativo cambiado a {res['spec']['label']} (Ophanim {res['spec']['ophanim_quality']})."}
        if tname == "os.search_files":
            res = ag.files.search_files(str(args.get("query") or ""), content_pattern=args.get("content_pattern"), limit=int(args.get("limit") or 20))
            names = ", ".join(f["name"] for f in res["files"][:4]) or "ninguno"
            return {"ok": True, "result": res, "reply": f"Encontré {res['count']} archivos autorizados coincidentes: {names}."}
        if tname == "envmap.get_project_context":
            res = ag.env_map.get_project_digital_context(str(args.get("query") or ""))
            return {"ok": True, "result": res, "reply": f"Contexto digital para «{res['query']}»: {len(res['archive_notes'])} notas en Neural Archive y {len(res['matching_files'])} archivos locales."}
        if tname == "os.save_workspace":
            res = ag.apps.save_workspace(str(args.get("name") or "investigacion"))
            return {"ok": True, "result": res, "reply": f"Espacio de trabajo «{res['name']}» guardado ({res['windows_captured']} ventanas)."}
        if tname == "os.restore_workspace":
            res = ag.apps.restore_workspace(str(args.get("name") or "investigacion"))
            return {"ok": True, "result": res, "reply": f"Espacio de trabajo «{res['name']}» restaurado ({len(res['repositioned_windows'])} ventanas reposicionadas)."}
        return {"ok": False, "result": {}, "reply": f"Comando de sistema no soportado: {tname}"}
    except Exception as exc:
        return {"ok": False, "result": {"error": str(exc)}, "reply": f"Operación detenida por seguridad o error: {exc}"}
