"""SERAPH Unified Scientific 3D Tools (Fase 1 · Sección 6).

Unifica el motor generativo manual (`/api/sci3d/*`) y las instrucciones por voz /
Gemini Function Calling bajo el MISMO servicio de validación y compilación
(`app.cognitive.scientific_scene`) y el MISMO almacén compartido de sesión.

Todas las herramientas devuelven confirmación estructurada:
  1. Validación de especificación / expresiones.
  2. Ejecución numérica y simbólica real (NumPy / SymPy / SciPy).
  3. Generación verificada de mallas / geometrías.
  4. Evento `sci3d_load` con `request_id`, `revision` y `require_ack=True`.
"""
from __future__ import annotations

import asyncio
import copy
import math
from typing import Any
from uuid import uuid4

from .scientific_scene import (
    ScientificSceneSessionStore,
    StaleSceneRevisionError,
    UnresolvedScientificSceneError,
    build_scene_from_prompt,
    build_scene_from_prompt_async,
    compile_scientific_scene,
    normalize_math_expr,
)


def get_shared_sci3d_store(ctx: dict[str, Any]) -> ScientificSceneSessionStore:
    """Obtiene el almacén 3D compartido entre voz, herramientas LLM y endpoints REST manuales."""
    session = ctx.get("session")
    store = None
    if session is not None:
        store = getattr(session, "_sci3d_store", None)
        if store is None:
            app_state = getattr(session, "app_state", None)
            if app_state is None and getattr(session, "socket", None) is not None:
                app_state = getattr(getattr(session.socket, "app", None), "state", None)
            if app_state is not None:
                store = getattr(app_state, "sci3d_store", None)
                if store is None:
                    store = ScientificSceneSessionStore()
                    app_state.sci3d_store = store
            else:
                store = ScientificSceneSessionStore()
            session._sci3d_store = store
        return store

    app_state = ctx.get("app_state")
    if app_state is not None:
        store = getattr(app_state, "sci3d_store", None)
        if store is None:
            store = ScientificSceneSessionStore()
            app_state.sci3d_store = store
        return store

    return ScientificSceneSessionStore()


def _normalize_parameters_dict(raw_params: dict[str, Any] | None) -> dict[str, dict[str, Any]]:
    out: dict[str, dict[str, Any]] = {}
    if not isinstance(raw_params, dict):
        return out
    for k, v in raw_params.items():
        name = str(k).strip()
        if not name:
            continue
        if isinstance(v, dict) and "value" in v:
            val = float(v["value"])
            out[name] = {
                "value": val,
                "min": float(v.get("min", round(val - max(2.0, abs(val)), 2))),
                "max": float(v.get("max", round(val + max(2.0, abs(val)), 2))),
                "step": float(v.get("step", 0.05)),
                "label": str(v.get("label") or name),
            }
        else:
            val = float(v)
            lo = 0.1 if (name.lower() in {"r", "radius", "radio", "a", "b", "c"} and val > 0) else round(val - max(2.0, abs(val)), 2)
            hi = round(max(val * 2.5, val + 3.0), 2)
            out[name] = {"value": val, "min": lo, "max": hi, "step": 0.05, "label": name}
    return out


def _scene_geometry_stats(payload: dict[str, Any]) -> dict[str, Any]:
    geoms = payload.get("geometries") or []
    total_verts = 0
    total_tris = 0
    kinds: list[str] = []
    for g in geoms:
        if not isinstance(g, dict):
            continue
        kinds.append(str(g.get("kind") or "unknown"))
        v = g.get("vertices") or []
        idx = g.get("indices") or []
        total_verts += len(v) // 3
        total_tris += len(idx) // 3
    return {
        "geometry_count": len(geoms),
        "kinds": kinds,
        "vertices": total_verts,
        "triangles": total_tris,
    }


def _surface_with_motion(payload, request):
    """Complete the requested geometry before publishing it, never swap the active store on failure."""
    from .grounded_requests import fold
    import re
    q = fold(request)
    spec = payload.get("spec") or {}
    if (not re.search(r"\b(?:particula|movil|esfera pequena)\b", q)
            or re.search(r"\b(?:sin|quita\w*|elimina\w*|oculta\w*|no quiero)\b.{0,25}\bparticula\b", q)):
        return payload
    surfaces = [o for o in spec.get("objects", []) if o.get("type") in {"parametric_surface", "explicit_surface"}]
    if len(surfaces) != 1 or not re.search(r"superficie|sobre ella|contenida|recorr|trayectoria", q):
        return payload
    if not any(o.get("type") == "particle_motion" for o in spec["objects"]):
        if re.search(r"\b(?:geodesica|fuerza|gravedad|lagrangiano|aceleracion|edo)\b", q):
            raise ValueError("Falta la dinámica solicitada. Conservé la escena anterior.")
        spec = copy.deepcopy(spec)
        spec["objects"].append({"id":"surface_runner", "type":"particle_motion",
                                "motion_regime":"surface_constrained", "parent_object_id":surfaces[0]["id"],
                                "emit_particle":True, "color":"#ffbe57", "radius":0.17})
        payload = compile_scientific_scene(spec)
    if not (payload.get("timeline") or {}).get("enabled"):
        raise ValueError("La trayectoria no produjo una animación.")
    for g in payload.get("geometries", []):
        if g.get("kind") != "particles":
            continue
        frames = g.get("frames") or []
        track = [tuple(f["positions"][0]) for f in frames if f.get("positions")]
        if len(set(track)) > 1 and all(len(p) == 3 and all(math.isfinite(x) for x in p) for p in track):
            return payload
    raise ValueError("La partícula no presentó desplazamiento. Conservé la escena anterior.")


def _wrap_scene_result(
    payload: dict[str, Any],
    *,
    summary: str,
    preserve_camera: bool = False,
    open_lab: bool = True,
    extra_ui: dict[str, Any] | None = None,
    request_id: str | None = None,
    expected_revision: int | None = None,
) -> dict[str, Any]:
    req_id = str(request_id or payload.get("request_id") or f"sci3d-{uuid4().hex[:10]}")
    rev = int(payload.get("revision") or 1)
    edit_outcome = str(payload.get("edit_outcome") or "effective_change")
    stamped = dict(payload, request_id=req_id, edit_outcome=edit_outcome)
    stats = _scene_geometry_stats(stamped)
    ui_ev: dict[str, Any] = {
        "action": "sci3d_load",
        "scene": stamped,
        "verify_motion": any(o.get("type") == "particle_motion" and o.get("emit_particle", True)
                             for o in (stamped.get("spec") or {}).get("objects", []))
                         and bool((stamped.get("timeline") or {}).get("enabled")) and open_lab,
        "request_id": req_id,
        "revision": rev,
        "expected_revision": expected_revision,
        "edit_outcome": edit_outcome,
        "scene_id": stamped.get("scene_id"),
        "preserve_camera": preserve_camera,
        "open_lab": open_lab,
        "require_ack": True,
    }
    if extra_ui:
        ui_ev.update(extra_ui)
    final_summary = summary
    if edit_outcome == "no_op":
        final_summary = f"Sin cambios efectivos ({stamped.get('no_op_reason') or 'estado ya vigente'}) en {stamped.get('title', 'la escena activa')} (rev.{rev})."
    return {
        "ok": True,
        "status": edit_outcome,
        "summary": final_summary,
        "data": {
            "status": edit_outcome,
            "scene_id": stamped.get("scene_id"),
            "revision": rev,
            "expected_revision": expected_revision,
            "request_id": req_id,
            "title": stamped.get("title"),
            "representation_type": stamped.get("representation_type") or (stamped.get("spec") or {}).get("representation_type"),
            "parameters": stamped.get("parameters") or {},
            "equations": stamped.get("equations") or {},
            "diagnostics": stamped.get("diagnostics") or {},
            "compatible_tools": stamped.get("compatible_tools") or [],
            "confirmation": {
                "validated": True,
                "executed": True,
                "generated": stats["geometry_count"] > 0,
                "status": edit_outcome,
                "request_id": req_id,
                "revision": rev,
                **stats,
            },
            "scene": stamped,
        },
        "ui_events": [ui_ev],
    }


def _extract_version_envelope(args: dict[str, Any]) -> tuple[str, str | None, int | None]:
    req_id = str(args.get("request_id") or f"sci3d-{uuid4().hex[:10]}")
    sid = str(args["scene_id"]).strip() if args.get("scene_id") is not None else None
    exp = int(args["expected_revision"]) if args.get("expected_revision") is not None else None
    return req_id, sid, exp


def _stale_tool_response(exc: StaleSceneRevisionError) -> dict[str, Any]:
    return {
        "ok": False,
        "status": "stale_revision",
        "summary": str(exc),
        "data": exc.to_dict(),
        "ui_events": [],
    }


def register_sci3d_tools(registry: Any, ToolSpec: Any) -> None:
    """Registra el conjunto completo de herramientas 3D científicas unificadas (Sección 6)."""

    async def h_generate_scientific_scene(args: dict[str, Any], ctx: dict[str, Any]) -> dict[str, Any]:
        store = get_shared_sci3d_store(ctx)
        resolution = str(args.get("resolution") or "standard")
        spec = args.get("specification")
        prompt = str(args.get("prompt") or args.get("description") or "").strip()
        try:
            if isinstance(spec, dict) and spec.get("objects"):
                if args.get("title") and not spec.get("title"):
                    spec = dict(spec, title=str(args["title"]))
                compiled = await asyncio.to_thread(compile_scientific_scene, spec, resolution=resolution)
            elif prompt:
                compiled = await build_scene_from_prompt_async(prompt, resolution=resolution)
            else:
                return {
                    "ok": False,
                    "summary": "Se requiere una especificación matemática (`specification`) o una descripción explícita (`prompt`) para construir la escena 3D.",
                    "data": {"error": "missing_specification"},
                    "ui_events": [],
                }
            compiled = await asyncio.to_thread(_surface_with_motion, compiled, ctx.get("user_text") or prompt)
            store.set_scene(compiled)
            return _wrap_scene_result(
                compiled,
                summary=f"Escena científica generada y validada: {compiled.get('title', 'Escena 3D')} (rev.{compiled.get('revision', 1)}).",
                preserve_camera=False,
            )
        except UnresolvedScientificSceneError as exc:
            return {
                "ok": False,
                "summary": str(exc),
                "data": {
                    "error": str(exc),
                    "reason": exc.reason,
                    "missing_info": exc.missing_info,
                    "request_analysis": exc.analysis,
                    "requires_clarification": exc.reason in {"needs_clarification", "undefined_physical_field"},
                    "requires_analogy_authorization": exc.reason == "analogy_authorization_required",
                    "preserved_previous": store.active_payload is not None,
                },
                "ui_events": [],
            }
        except Exception as exc:
            return {
                "ok": False,
                "summary": f"No se pudo generar la escena científica solicitada: {exc}. Se conserva la escena anterior intacta.",
                "data": {"error": str(exc), "preserved_previous": store.active_payload is not None},
                "ui_events": [],
            }

    async def h_generate_parametric_surface(args: dict[str, Any], ctx: dict[str, Any]) -> dict[str, Any]:
        from .semantic_planner import normalize_stt_concepts
        import re
        request = normalize_stt_concepts(ctx.get("user_text") or args.get("title") or "")
        if re.search(r"\benneper\b", request, re.I) and not re.search(r"[xyz]\s*=", request, re.I):
            return await h_generate_scientific_scene({"prompt":request}, ctx)
        store = get_shared_sci3d_store(ctx)
        x_expr = normalize_math_expr(str(args.get("x_expr") or "").strip())
        y_expr = normalize_math_expr(str(args.get("y_expr") or "").strip())
        z_expr = normalize_math_expr(str(args.get("z_expr") or "").strip())
        if not (x_expr and y_expr and z_expr):
            return {"ok": False, "summary": "Faltan las expresiones paramétricas x(u,v), y(u,v) y z(u,v).", "ui_events": []}
        u_range = args.get("u_range") or [0.0, 2.0 * math.pi]
        v_range = args.get("v_range") or [0.0, math.pi]
        params = _normalize_parameters_dict(args.get("parameters"))
        title = str(args.get("title") or "Superficie paramétrica r(u, v)")
        spec: dict[str, Any] = {
            "title": title,
            "representation_type": "parametric_surface",
            "epistemic_status": "pure_math",
            "equations": {"latex": str(args.get("latex") or rf"\mathbf{{r}}(u,v)=({x_expr},\;{y_expr},\;{z_expr})")},
            "parameters": params,
            "show_normals": bool(args.get("show_normals", False)),
            "objects": [{
                "id": "param_surface_0",
                "type": "parametric_surface",
                "name": title,
                "x_expr": x_expr,
                "y_expr": y_expr,
                "z_expr": z_expr,
                "u_range": [float(u_range[0]), float(u_range[1])],
                "v_range": [float(v_range[0]), float(v_range[1])],
            }],
        }
        try:
            compiled = await asyncio.to_thread(compile_scientific_scene, spec, resolution=str(args.get("resolution") or "standard"))
            compiled = await asyncio.to_thread(_surface_with_motion, compiled, request)
            store.set_scene(compiled)
            return _wrap_scene_result(compiled, summary=f"Superficie paramétrica generada: {compiled['title']}.")
        except Exception as exc:
            return {"ok": False, "summary": f"No se pudo compilar la superficie paramétrica: {exc}", "data": {"error": str(exc)}, "ui_events": []}

    async def h_generate_implicit_surface(args: dict[str, Any], ctx: dict[str, Any]) -> dict[str, Any]:
        store = get_shared_sci3d_store(ctx)
        expr = normalize_math_expr(str(args.get("expr") or args.get("expression") or "").strip())
        if not expr:
            return {"ok": False, "summary": "Se requiere la expresión implícita F(x,y,z) = 0.", "ui_events": []}
        dom = args.get("domain") or [-2.6, 2.6]
        params = _normalize_parameters_dict(args.get("parameters"))
        title = str(args.get("title") or f"Superficie implícita {expr} = 0")
        spec: dict[str, Any] = {
            "title": title,
            "representation_type": "implicit_surface",
            "epistemic_status": "pure_math",
            "equations": {"latex": str(args.get("latex") or f"{expr} = 0")},
            "parameters": params,
            "objects": [{
                "id": "implicit_surface_0",
                "type": "implicit_surface",
                "name": title,
                "expr": expr,
                "domain": [float(dom[0]), float(dom[1])],
            }],
        }
        try:
            compiled = await asyncio.to_thread(compile_scientific_scene, spec, resolution=str(args.get("resolution") or "standard"))
            store.set_scene(compiled)
            return _wrap_scene_result(compiled, summary=f"Superficie implícita generada: {compiled['title']}.")
        except Exception as exc:
            return {"ok": False, "summary": f"No se pudo extraer la isosuperficie implícita: {exc}", "data": {"error": str(exc)}, "ui_events": []}

    async def h_generate_scalar_field(args: dict[str, Any], ctx: dict[str, Any]) -> dict[str, Any]:
        store = get_shared_sci3d_store(ctx)
        expr = normalize_math_expr(str(args.get("expr") or args.get("expression") or "").strip())
        if not expr:
            return {"ok": False, "summary": "Se requiere una expresión matemática explícita z = f(x, y) para construir el campo escalar.", "ui_events": []}
        dom_x = args.get("domain_x") or args.get("domain") or [-3.2, 3.2]
        dom_y = args.get("domain_y") or args.get("domain") or [-3.2, 3.2]
        params = _normalize_parameters_dict(args.get("parameters"))
        title = str(args.get("title") or f"Campo escalar z(x, y) = {expr}")
        obj: dict[str, Any] = {
            "id": "scalar_field_0",
            "type": "explicit_surface",
            "name": title,
            "expr": expr,
            "domain_x": [float(dom_x[0]), float(dom_x[1])],
            "domain_y": [float(dom_y[0]), float(dom_y[1])],
        }
        if args.get("t_range"):
            tr = args["t_range"]
            obj["t_range"] = [float(tr[0]), float(tr[1])]
        spec: dict[str, Any] = {
            "title": title,
            "representation_type": "scalar_field",
            "epistemic_status": "pure_math",
            "parameters": params,
            "show_gradient": bool(args.get("show_gradient", False)),
            "show_level_curves": bool(args.get("show_level_curves", False)),
            "objects": [obj],
        }
        if isinstance(args.get("tangent_point"), (list, tuple)) and len(args["tangent_point"]) >= 2:
            spec["tangent_point"] = [float(args["tangent_point"][0]), float(args["tangent_point"][1])]
        try:
            compiled = await asyncio.to_thread(compile_scientific_scene, spec, resolution=str(args.get("resolution") or "standard"))
            store.set_scene(compiled)
            return _wrap_scene_result(compiled, summary=f"Campo escalar z(x, y) = {expr} generado y verificado en 3D.")
        except Exception as exc:
            return {"ok": False, "summary": f"No se pudo compilar el campo escalar: {exc}", "data": {"error": str(exc)}, "ui_events": []}

    async def h_generate_vector_field(args: dict[str, Any], ctx: dict[str, Any]) -> dict[str, Any]:
        store = get_shared_sci3d_store(ctx)
        fx = normalize_math_expr(str(args.get("fx") or "").strip())
        fy = normalize_math_expr(str(args.get("fy") or "").strip())
        fz = normalize_math_expr(str(args.get("fz") or "0").strip())
        if not (fx and fy):
            return {"ok": False, "summary": "Se requieren las componentes fx, fy (y opcionalmente fz) del campo vectorial.", "ui_events": []}
        dom = args.get("domain") or [-2.5, 2.5]
        params = _normalize_parameters_dict(args.get("parameters"))
        title = str(args.get("title") or f"Campo vectorial F = ({fx}, {fy}, {fz})")
        spec: dict[str, Any] = {
            "title": title,
            "representation_type": "vector_field",
            "epistemic_status": "pure_math",
            "equations": {"latex": str(args.get("latex") or rf"\mathbf{{F}}(x,y,z)=({fx},\;{fy},\;{fz})")},
            "parameters": params,
            "objects": [{
                "id": "vector_field_0",
                "type": "vector_field",
                "name": title,
                "fx": fx,
                "fy": fy,
                "fz": fz,
                "domain": [float(dom[0]), float(dom[1])],
            }],
        }
        try:
            compiled = await asyncio.to_thread(compile_scientific_scene, spec, resolution=str(args.get("resolution") or "standard"))
            store.set_scene(compiled)
            return _wrap_scene_result(compiled, summary=f"Campo vectorial 3D generado: {compiled['title']}.")
        except Exception as exc:
            return {"ok": False, "summary": f"No se pudo compilar el campo vectorial: {exc}", "data": {"error": str(exc)}, "ui_events": []}

    async def h_update_scene_parameter(args: dict[str, Any], ctx: dict[str, Any]) -> dict[str, Any]:
        store = get_shared_sci3d_store(ctx)
        if store.active_payload is None:
            return {"ok": False, "summary": "No hay una escena 3D activa cuyo parámetro se pueda actualizar.", "ui_events": []}
        req_id, sid, exp_rev = _extract_version_envelope(args)
        updates: dict[str, float] = {}
        if isinstance(args.get("parameters"), dict):
            for k, v in args["parameters"].items():
                updates[str(k)] = float(v)
        if args.get("name") is not None and args.get("value") is not None:
            updates[str(args["name"])] = float(args["value"])
        if not updates:
            return {"ok": False, "summary": "Indica el nombre y el nuevo valor del parámetro a actualizar.", "ui_events": []}
        try:
            has_rt = bool(
                (store.active_payload.get("runtime_meta") or {}).get("code")
                or (store.active_payload.get("spec") or {}).get("runtime_code")
            )
            if has_rt:
                from .scientific_runtime import scientific_runtime
                compiled = await scientific_runtime.recompute_scene_with_params(
                    store.active_payload,
                    updates,
                    request_id=req_id,
                    scene_id=sid,
                    expected_revision=exp_rev,
                )
                if compiled.get("edit_outcome") != "no_op":
                    compiled = store.set_scene(compiled, request_id=req_id, edit_outcome="effective_change")
            else:
                compiled = await asyncio.to_thread(
                    store.update_parameter,
                    updates,
                    request_id=req_id,
                    scene_id=sid,
                    expected_revision=exp_rev,
                )
            desc = ", ".join(f"{k}={v:g}" for k, v in updates.items())
            return _wrap_scene_result(
                compiled,
                summary=f"Parámetros actualizados ({desc}) en {compiled['title']}.",
                preserve_camera=True,
                request_id=req_id,
                expected_revision=exp_rev,
            )
        except StaleSceneRevisionError as exc:
            return _stale_tool_response(exc)
        except Exception as exc:
            return {"ok": False, "summary": f"No se pudo actualizar el parámetro: {exc}", "data": {"error": str(exc)}, "ui_events": []}

    async def h_add_scene_object(args: dict[str, Any], ctx: dict[str, Any]) -> dict[str, Any]:
        store = get_shared_sci3d_store(ctx)
        req_id, sid, exp_rev = _extract_version_envelope(args)
        obj_spec = args.get("specification") or args.get("object")
        if not isinstance(obj_spec, dict) or not (obj_spec.get("type") or obj_spec.get("kind")):
            return {"ok": False, "summary": "Se requiere un objeto con `type` válido para añadir a la escena 3D.", "ui_events": []}
        try:
            compiled = await asyncio.to_thread(store.add_object, obj_spec, request_id=req_id, scene_id=sid, expected_revision=exp_rev)
            oid = (compiled.get("spec") or {}).get("objects", [{}])[-1].get("id", "objeto")
            return _wrap_scene_result(compiled, summary=f"Objeto '{oid}' añadido a {compiled['title']} sin perder la geometría existente.", preserve_camera=True, request_id=req_id, expected_revision=exp_rev)
        except StaleSceneRevisionError as exc:
            return _stale_tool_response(exc)
        except Exception as exc:
            return {"ok": False, "summary": f"No se pudo añadir el objeto a la escena: {exc}", "data": {"error": str(exc)}, "ui_events": []}

    async def h_remove_scene_object(args: dict[str, Any], ctx: dict[str, Any]) -> dict[str, Any]:
        store = get_shared_sci3d_store(ctx)
        if store.active_payload is None:
            return {"ok": False, "summary": "No hay una escena 3D activa.", "ui_events": []}
        req_id, sid, exp_rev = _extract_version_envelope(args)
        oid = str(args.get("object_id") or args.get("id") or "").strip()
        try:
            compiled = await asyncio.to_thread(store.remove_object, oid, request_id=req_id, scene_id=sid, expected_revision=exp_rev)
            return _wrap_scene_result(compiled, summary=f"Objeto '{oid}' eliminado de la escena.", preserve_camera=True, request_id=req_id, expected_revision=exp_rev)
        except StaleSceneRevisionError as exc:
            return _stale_tool_response(exc)
        except Exception as exc:
            return {"ok": False, "summary": str(exc), "ui_events": []}

    async def h_show_gradient(args: dict[str, Any], ctx: dict[str, Any]) -> dict[str, Any]:
        store = get_shared_sci3d_store(ctx)
        if store.active_payload is None:
            return {
                "ok": False,
                "summary": "No hay una superficie escalar o función implícita activa sobre la cual calcular el gradiente.",
                "ui_events": [],
            }
        compat = set(store.active_payload.get("compatible_tools") or [])
        if compat and "gradient" not in compat:
            return {
                "ok": False,
                "summary": f"El gradiente escalar no aplica al modelo activo ({store.active_payload.get('title', 'actual')}). Herramientas compatibles: {', '.join(sorted(compat))}.",
                "data": {"compatible_tools": sorted(compat)},
                "ui_events": [],
            }
        enabled = bool(args.get("enabled", True))
        pt = None
        if args.get("point_x") is not None and args.get("point_y") is not None:
            pt = [float(args["point_x"]), float(args["point_y"])]
        elif isinstance(args.get("point"), (list, tuple)) and len(args["point"]) >= 2:
            pt = [float(args["point"][0]), float(args["point"][1])]
        try:
            next_spec = copy.deepcopy(store.active_payload["spec"])
            next_spec["show_gradient"] = enabled
            if pt is not None:
                next_spec["gradient_point"] = pt
            next_spec["scene_id"] = store.active_payload["scene_id"]
            next_spec["revision"] = int(store.active_payload.get("revision") or 1) + 1
            compiled = await asyncio.to_thread(compile_scientific_scene, next_spec)
            store.set_scene(compiled)
            grad_info = (compiled.get("diagnostics") or {}).get("gradient_at_point") or {}
            if grad_info:
                gx, gy = grad_info.get("gx"), grad_info.get("gy")
                px, py = grad_info.get("x0"), grad_info.get("y0")
                msg = f"Gradiente en ({px:g}, {py:g}) calculado y visible: ∇f = ({gx:g}, {gy:g})."
            else:
                msg = "Campo gradiente activado sobre la superficie activa." if enabled else "Campo gradiente ocultado."
            return _wrap_scene_result(compiled, summary=msg, preserve_camera=True)
        except Exception as exc:
            return {"ok": False, "summary": f"No se pudo mostrar el gradiente: {exc}", "ui_events": []}

    async def h_show_tangent_plane(args: dict[str, Any], ctx: dict[str, Any]) -> dict[str, Any]:
        store = get_shared_sci3d_store(ctx)
        if store.active_payload is None:
            return {"ok": False, "summary": "No hay una superficie escalar activa para construir el plano tangente.", "ui_events": []}
        compat = set(store.active_payload.get("compatible_tools") or [])
        if compat and "tangent_plane" not in compat:
            return {
                "ok": False,
                "summary": f"El plano tangente explícito z(x,y) no aplica al modelo activo ({store.active_payload.get('title', 'actual')}).",
                "data": {"compatible_tools": sorted(compat)},
                "ui_events": [],
            }
        enabled = bool(args.get("enabled", True))
        if isinstance(args.get("point"), (list, tuple)) and len(args["point"]) >= 2:
            x0, y0 = float(args["point"][0]), float(args["point"][1])
        else:
            x0 = float(args.get("x0", args.get("x", 0.0)))
            y0 = float(args.get("y0", args.get("y", 0.0)))
        try:
            next_spec = copy.deepcopy(store.active_payload["spec"])
            next_spec["tangent_point"] = [x0, y0] if enabled else None
            next_spec["show_tangent_plane"] = enabled
            if enabled:
                next_spec["show_gradient"] = True
                next_spec["gradient_point"] = [x0, y0]
            next_spec["scene_id"] = store.active_payload["scene_id"]
            next_spec["revision"] = int(store.active_payload.get("revision") or 1) + 1
            compiled = await asyncio.to_thread(compile_scientific_scene, next_spec)
            store.set_scene(compiled)
            tp = (compiled.get("diagnostics") or {}).get("tangent_plane") or {}
            eq_str = tp.get("equation_text") or ""
            msg = f"Plano tangente en ({x0:g}, {y0:g}) visible: {eq_str}." if (enabled and eq_str) else (
                f"Plano tangente en ({x0:g}, {y0:g}) activado." if enabled else "Plano tangente ocultado."
            )
            return _wrap_scene_result(compiled, summary=msg, preserve_camera=True)
        except Exception as exc:
            return {"ok": False, "summary": f"No se pudo calcular el plano tangente: {exc}", "ui_events": []}

    async def h_show_normal_vectors(args: dict[str, Any], ctx: dict[str, Any]) -> dict[str, Any]:
        store = get_shared_sci3d_store(ctx)
        if store.active_payload is None:
            return {"ok": False, "summary": "No hay una superficie 3D activa para mostrar vectores normales.", "ui_events": []}
        enabled = bool(args.get("enabled", True))
        try:
            next_spec = copy.deepcopy(store.active_payload["spec"])
            next_spec["show_normals"] = enabled
            if args.get("u0") is not None and args.get("v0") is not None:
                next_spec["normal_point"] = [float(args["u0"]), float(args["v0"])]
            next_spec["scene_id"] = store.active_payload["scene_id"]
            next_spec["revision"] = int(store.active_payload.get("revision") or 1) + 1
            compiled = await asyncio.to_thread(compile_scientific_scene, next_spec)
            store.set_scene(compiled)
            return _wrap_scene_result(
                compiled,
                summary="Vectores tangentes y normales activados sobre la superficie." if enabled else "Vectores normales ocultados.",
                preserve_camera=True,
            )
        except Exception as exc:
            return {"ok": False, "summary": f"No se pudieron calcular los vectores normales: {exc}", "ui_events": []}

    async def h_show_cross_section(args: dict[str, Any], ctx: dict[str, Any]) -> dict[str, Any]:
        store = get_shared_sci3d_store(ctx)
        if store.active_payload is None:
            return {"ok": False, "summary": "No hay una escena 3D activa para aplicar una sección transversal.", "ui_events": []}
        axis = str(args.get("axis") or args.get("plane") or "y").lower().strip()
        if axis not in {"x", "y", "z"}:
            axis = "y"
        value = float(args.get("value", 0.0))
        enabled = bool(args.get("enabled", True))
        try:
            compiled = await asyncio.to_thread(
                store.mutate,
                cross_section={"enabled": enabled, "axis": axis, "value": value},
            )
            msg = f"Sección transversal en {axis} = {value:g} activada." if enabled else "Sección transversal desactivada."
            return _wrap_scene_result(compiled, summary=msg, preserve_camera=True)
        except Exception as exc:
            return {"ok": False, "summary": f"No se pudo aplicar la sección transversal: {exc}", "ui_events": []}

    async def h_set_scene_time(args: dict[str, Any], ctx: dict[str, Any]) -> dict[str, Any]:
        store = get_shared_sci3d_store(ctx)
        t_val = float(args.get("t", 0.0))
        playing = args.get("playing", False)
        current = store.active_payload or {}
        timeline = current.get("timeline") or {}
        if not timeline.get("enabled") or not timeline["t_min"] <= t_val <= timeline["t_max"]:
            return {"ok":False, "summary":"No hay una línea temporal activa compatible con ese instante.", "ui_events":[]}
        return {
            "ok": True,
            "summary": f"Instante temporal ajustado a t = {t_val:g}.",
            "data": {"t": t_val, "playing": playing, "scene_id": (store.active_payload or {}).get("scene_id")},
            "ui_events": [{
                "action": "sci3d_set_time", "scene_id":current["scene_id"], "revision":current.get("revision",1),
                "t": t_val,
                "playing": playing,
                "open_lab": True,
                "require_ack": True,
            }],
        }

    async def h_open_laboratory(args: dict[str, Any], ctx: dict[str, Any]) -> dict[str, Any]:
        module = str(args.get("module") or "sim").strip().lower()
        return {
            "ok": True,
            "summary": f"Laboratorio abierto en el módulo «{module}».",
            "data": {"module": module},
            "ui_events": [{
                "action": "open_lab_module",
                "module": module,
                "open_lab": True,
                "require_ack": True,
            }],
        }

    async def h_get_active_scene(args: dict[str, Any], ctx: dict[str, Any]) -> dict[str, Any]:
        store = get_shared_sci3d_store(ctx)
        if store.active_payload is None:
            return {"ok": True, "summary": "No hay ninguna escena 3D activa en este momento.", "data": {"active": None}, "ui_events": []}
        p = store.active_payload
        return {
            "ok": True,
            "summary": f"Escena activa: {p.get('title')} (rev.{p.get('revision', 1)}, parámetros: {list((p.get('parameters') or {}).keys())}).",
            "data": {
                "active": {
                    "scene_id": p.get("scene_id"),
                    "revision": p.get("revision", 1),
                    "title": p.get("title"),
                    "representation_type": p.get("representation_type") or (p.get("spec") or {}).get("representation_type"),
                    "parameters": p.get("parameters") or {},
                    "equations": p.get("equations") or {},
                    "diagnostics": p.get("diagnostics") or {},
                    "compatible_tools": p.get("compatible_tools") or [],
                }
            },
            "ui_events": [],
        }

    async def h_get_available_tools(args: dict[str, Any], ctx: dict[str, Any]) -> dict[str, Any]:
        tools = [t for t in registry.list_tools() if t.get("available")]
        sci_tools = [t["name"] for t in tools if t.get("family") in {"sci3d", "calculus", "simulation", "fluids", "astronomy"}]
        return {
            "ok": True,
            "summary": f"Herramientas científicas activas ({len(sci_tools)}): {', '.join(sci_tools[:18])}.",
            "data": {"tools": tools, "scientific_tools": sci_tools},
            "ui_events": [],
        }

    specs = [
        ToolSpec(
            "sci3d.generate_scientific_scene",
            "Genera y valida cualquier escena científica 3D (esfera, elipsoide, toro, cinta de Möbius, helicoide, giroide, superficies z=f(x,y), paramétricas, implícitas, campos escalares/vectoriales o sistemas dinámicos) usando el mismo motor del Laboratorio 3D.",
            "reversible",
            {
                "type": "object",
                "properties": {
                    "prompt": {"type": "string", "description": "Descripción matemática/geométrica exacta solicitada por el usuario."},
                    "specification": {"type": "object", "description": "Especificación declarativa ScientificSceneSpec opcional con `objects`, `parameters`, `title`."},
                    "title": {"type": "string"},
                    "resolution": {"type": "string", "enum": ["preview", "standard", "high"]},
                },
            },
            h_generate_scientific_scene,
            family="sci3d",
            timeout_s=24.0,
        ),
        ToolSpec(
            "sci3d.generate_parametric_surface",
            "Construye y renderiza en 3D una superficie paramétrica exacta r(u,v) = (x(u,v), y(u,v), z(u,v)) con parámetros y dominios personalizados.",
            "reversible",
            {
                "type": "object",
                "properties": {
                    "x_expr": {"type": "string", "description": "Expresión Python segura para x(u,v), ej. 'R*sin(v)*cos(u)'."},
                    "y_expr": {"type": "string", "description": "Expresión Python segura para y(u,v)."},
                    "z_expr": {"type": "string", "description": "Expresión Python segura para z(u,v)."},
                    "u_range": {"type": "array", "items": {"type": "number"}, "description": "Dominio [u_min, u_max]."},
                    "v_range": {"type": "array", "items": {"type": "number"}, "description": "Dominio [v_min, v_max]."},
                    "parameters": {"type": "object", "description": "Parámetros numéricos, ej. {'R': 3.0}."},
                    "title": {"type": "string"},
                    "latex": {"type": "string"},
                    "show_normals": {"type": "boolean"},
                },
                "required": ["x_expr", "y_expr", "z_expr"],
            },
            h_generate_parametric_surface,
            family="sci3d",
        ),
        ToolSpec(
            "sci3d.generate_implicit_surface",
            "Extrae y renderiza en 3D una superficie implícita F(x,y,z) = 0 mediante isosuperficie verificada.",
            "reversible",
            {
                "type": "object",
                "properties": {
                    "expr": {"type": "string", "description": "Expresión F(x,y,z) cuya isosuperficie F=0 se extrae."},
                    "domain": {"type": "array", "items": {"type": "number"}, "description": "Dominio cúbico [min, max]."},
                    "parameters": {"type": "object"},
                    "title": {"type": "string"},
                    "latex": {"type": "string"},
                },
                "required": ["expr"],
            },
            h_generate_implicit_surface,
            family="sci3d",
        ),
        ToolSpec(
            "sci3d.generate_scalar_field",
            "Genera una superficie/campo escalar explícito z = f(x,y) (o z(x,y,t)) con derivadas parciales simbólicas, gradiente, plano tangente y curvas de nivel opcionales.",
            "reversible",
            {
                "type": "object",
                "properties": {
                    "expr": {"type": "string", "description": "Expresión explícita f(x,y) o f(x,y,t), ej. 'x**2 + y**2'."},
                    "domain_x": {"type": "array", "items": {"type": "number"}},
                    "domain_y": {"type": "array", "items": {"type": "number"}},
                    "t_range": {"type": "array", "items": {"type": "number"}},
                    "parameters": {"type": "object"},
                    "title": {"type": "string"},
                    "show_gradient": {"type": "boolean"},
                    "show_level_curves": {"type": "boolean"},
                    "tangent_point": {"type": "array", "items": {"type": "number"}, "description": "Punto [x0, y0] para plano tangente."},
                },
                "required": ["expr"],
            },
            h_generate_scalar_field,
            family="sci3d",
        ),
        ToolSpec(
            "sci3d.generate_vector_field",
            "Genera un campo vectorial tridimensional F(x,y,z) = (fx, fy, fz) con flechas 3D y cálculo simbólico de divergencia y rotacional.",
            "reversible",
            {
                "type": "object",
                "properties": {
                    "fx": {"type": "string"},
                    "fy": {"type": "string"},
                    "fz": {"type": "string"},
                    "domain": {"type": "array", "items": {"type": "number"}},
                    "parameters": {"type": "object"},
                    "title": {"type": "string"},
                },
                "required": ["fx", "fy"],
            },
            h_generate_vector_field,
            family="sci3d",
        ),
        ToolSpec(
            "sci3d.update_scene_parameter",
            "Actualiza uno o más parámetros de la escena 3D activa sin reconstruir ni perder la vista.",
            "reversible",
            {
                "type": "object",
                "properties": {
                    "name": {"type": "string"},
                    "value": {"type": "number"},
                    "parameters": {"type": "object"},
                },
            },
            h_update_scene_parameter,
            family="sci3d",
        ),
        ToolSpec(
            "sci3d.add_scene_object",
            "Añade un nuevo objeto matemático compatible a la escena 3D activa.",
            "reversible",
            {"type": "object", "properties": {"specification": {"type": "object"}}, "required": ["specification"]},
            h_add_scene_object,
            family="sci3d",
        ),
        ToolSpec(
            "sci3d.remove_scene_object",
            "Elimina un objeto concreto por id de la escena 3D activa.",
            "reversible",
            {"type": "object", "properties": {"object_id": {"type": "string"}}, "required": ["object_id"]},
            h_remove_scene_object,
            family="sci3d",
        ),
        ToolSpec(
            "sci3d.show_gradient",
            "Muestra o evalúa el vector/campo gradiente sobre el campo escalar o superficie implícita activa (solo si es matemáticamente compatible).",
            "reversible",
            {
                "type": "object",
                "properties": {
                    "enabled": {"type": "boolean"},
                    "point_x": {"type": "number"},
                    "point_y": {"type": "number"},
                    "point": {"type": "array", "items": {"type": "number"}},
                },
            },
            h_show_gradient,
            family="sci3d",
        ),
        ToolSpec(
            "sci3d.show_tangent_plane",
            "Calcula y muestra en 3D el plano tangente exacto de z = f(x,y) en un punto (x0, y0).",
            "reversible",
            {
                "type": "object",
                "properties": {
                    "x0": {"type": "number"},
                    "y0": {"type": "number"},
                    "point": {"type": "array", "items": {"type": "number"}},
                    "enabled": {"type": "boolean"},
                },
            },
            h_show_tangent_plane,
            family="sci3d",
        ),
        ToolSpec(
            "sci3d.show_normal_vectors",
            "Muestra vectores tangentes y normales locales sobre una superficie paramétrica o implícita.",
            "reversible",
            {
                "type": "object",
                "properties": {
                    "enabled": {"type": "boolean"},
                    "u0": {"type": "number"},
                    "v0": {"type": "number"},
                },
            },
            h_show_normal_vectors,
            family="sci3d",
        ),
        ToolSpec(
            "sci3d.show_cross_section",
            "Activa o ajusta una sección transversal sobre el plano x, y o z en la escena 3D activa.",
            "reversible",
            {
                "type": "object",
                "properties": {
                    "axis": {"type": "string", "enum": ["x", "y", "z"]},
                    "value": {"type": "number"},
                    "enabled": {"type": "boolean"},
                },
            },
            h_show_cross_section,
            family="sci3d",
        ),
        ToolSpec(
            "sci3d.set_scene_time",
            "Controla el tiempo t y reproducción de animaciones científicas 3D dependientes del tiempo.",
            "reversible",
            {"type": "object", "properties": {"t": {"type": "number"}, "playing": {"type": "boolean"}}, "required": ["t"]},
            h_set_scene_time,
            family="sci3d",
        ),
        ToolSpec(
            "sci3d.open_laboratory",
            "Abre directamente un módulo específico del Laboratorio de SERAPH (sim3d, multivariable, diferencial, math_studio, cad, sim, fluids, astro).",
            "reversible",
            {"type": "object", "properties": {"module": {"type": "string"}}, "required": ["module"]},
            h_open_laboratory,
            family="sci3d",
        ),
        ToolSpec(
            "sci3d.get_active_scene",
            "Inspecciona la escena 3D actualmente cargada en el laboratorio, sus parámetros, ecuaciones y herramientas compatibles.",
            "reversible",
            {"type": "object", "properties": {}},
            h_get_active_scene,
            family="sci3d",
        ),
        ToolSpec(
            "sci3d.get_available_tools",
            "Descubre dinámicamente las herramientas científicas reales disponibles en el motor actual de SERAPH.",
            "reversible",
            {"type": "object", "properties": {}},
            h_get_available_tools,
            family="sci3d",
        ),
    ]

    # --- Herramientas del SERAPH Scientific Runtime y motores externos (Secciones 5 y 6) ---
    async def h_runtime_execute_model(args: dict[str, Any], ctx: dict[str, Any]) -> dict[str, Any]:
        from .scientific_runtime import scientific_runtime

        store = get_shared_sci3d_store(ctx)
        prompt = str(args.get("prompt") or args.get("description") or "").strip()
        if not prompt:
            return {"ok": False, "summary": "Se requiere la descripción del modelo científico a programar y ejecutar.", "ui_events": []}
        try:
            res = await scientific_runtime.synthesize_and_execute(
                prompt,
                existing_scene=store.active_payload,
                inputs=args.get("inputs") if isinstance(args.get("inputs"), dict) else None,
                max_attempts=min(3, max(1, int(args.get("max_attempts") or 3))),
            )
            if not res.get("ok") or not isinstance(res.get("scene"), dict):
                return {
                    "ok": False,
                    "summary": f"La ejecución científica falló tras {len(res.get('attempts') or [])} intento(s): {res.get('error', 'error desconocido')}. No se inventaron resultados ni se sustituyó la escena.",
                    "data": {"error": res.get("error"), "attempts": res.get("attempts"), "code": res.get("code", "")},
                    "ui_events": [],
                }
            scene = res["scene"]
            store.set_scene(scene)
            rep_note = " (reparado automáticamente tras error inicial)" if res.get("repaired") else ""
            return _wrap_scene_result(
                scene,
                summary=f"Modelo científico ejecutado en sandbox aislado{rep_note}: {scene.get('title', 'Escena 3D')} (rev.{scene.get('revision', 1)}).",
                preserve_camera=False,
            )
        except UnresolvedScientificSceneError as exc:
            return {
                "ok": False,
                "summary": str(exc),
                "data": {
                    "error": str(exc),
                    "reason": exc.reason,
                    "missing_info": exc.missing_info,
                    "request_analysis": exc.analysis,
                    "requires_clarification": exc.reason in {"needs_clarification", "undefined_physical_field"},
                    "requires_analogy_authorization": exc.reason == "analogy_authorization_required",
                },
                "ui_events": [],
            }
        except Exception as exc:
            return {
                "ok": False,
                "summary": f"No se pudo formular o ejecutar el modelo científico: {exc}. Se conserva la escena anterior.",
                "data": {"error": str(exc)},
                "ui_events": [],
            }

    async def h_runtime_execute_code(args: dict[str, Any], ctx: dict[str, Any]) -> dict[str, Any]:
        from .scientific_runtime import scientific_runtime

        store = get_shared_sci3d_store(ctx)
        code = str(args.get("code") or "").strip()
        if not code:
            return {"ok": False, "summary": "Se requiere código Python científico que asigne el diccionario `RESULT`.", "ui_events": []}
        res = await scientific_runtime.execute_code_to_scene(
            code,
            inputs=args.get("inputs") if isinstance(args.get("inputs"), dict) else None,
            prompt=str(args.get("prompt") or "Ejecución directa de código científico"),
            max_attempts=min(3, max(1, int(args.get("max_attempts") or 2))),
        )
        if not res.get("ok") or not isinstance(res.get("scene"), dict):
            return {
                "ok": False,
                "summary": f"Error en sandbox aislado ({res.get('error_type', 'Error')}): {res.get('error', '')}",
                "data": {"error": res.get("error"), "attempts": res.get("attempts"), "code": res.get("code", "")},
                "ui_events": [],
            }
        scene = res["scene"]
        store.set_scene(scene)
        return _wrap_scene_result(
            scene,
            summary=f"Código científico validado y renderizado en 3D: {scene.get('title', 'Modelo 3D')}.",
            preserve_camera=False,
        )

    async def h_runtime_get_code(args: dict[str, Any], ctx: dict[str, Any]) -> dict[str, Any]:
        from .scientific_runtime import scientific_runtime

        store = get_shared_sci3d_store(ctx)
        sid = str(args.get("scene_id") or (store.active_payload.get("scene_id") if store.active_payload else "") or "")
        rec = scientific_runtime.get_latest_record(sid or None)
        if not rec:
            return {"ok": False, "summary": "No hay código científico registrado todavía en esta sesión.", "data": {"record": None}, "ui_events": []}
        return {
            "ok": True,
            "summary": f"Código registrado ({rec['run_id']}, motor={rec['engine']}, ok={rec['ok']}, {len(rec['code'].splitlines())} líneas).",
            "data": {"record": rec},
            "ui_events": [],
        }

    async def h_runtime_geogebra_eval(args: dict[str, Any], ctx: dict[str, Any]) -> dict[str, Any]:
        from .geogebra_bridge import geogebra_bridge

        raw_cmds = args.get("commands")
        if isinstance(raw_cmds, str):
            cmds = [c.strip() for c in raw_cmds.splitlines() if c.strip()]
        elif isinstance(raw_cmds, list):
            cmds = [str(c).strip() for c in raw_cmds if str(c).strip()]
        elif args.get("command"):
            cmds = [str(args["command"]).strip()]
        else:
            cmds = []
        try:
            batch = geogebra_bridge.queue_commands(
                cmds,
                reset_first=bool(args.get("reset_first", False)),
                title=str(args.get("title") or "Construcción GeoGebra 3D"),
            )
            return {
                "ok": True,
                "summary": f"Comandos enviados a GeoGebra 3D ({len(batch['commands'])} comandos): {', '.join(batch['commands'][:3])}.",
                "data": {"batch": batch, "status": geogebra_bridge.status()},
                "ui_events": [{"action": "geogebra_eval", "batch": batch, "open_window": bool(args.get("open_window", True)), "require_ack": True}],
            }
        except Exception as exc:
            return {"ok": False, "summary": f"Comando GeoGebra 3D rechazado: {exc}", "ui_events": []}

    async def h_runtime_manim_generate(args: dict[str, Any], ctx: dict[str, Any]) -> dict[str, Any]:
        from .manim_runner import manim_runner

        store = get_shared_sci3d_store(ctx)
        res = await manim_runner.render_dynamic_scene(
            scene_or_spec=store.active_payload if not args.get("script_code") else None,
            script_code=args.get("script_code"),
        )
        ok = bool(res.get("ok") and res.get("video_path"))
        note = res.get("video_path") or res.get("error") or "Script Manim generado."
        return {
            "ok": ok,
            "summary": f"Manim: {note}",
            "data": res,
            "ui_events": [],
        }

    specs.extend([
        ToolSpec(
            "runtime.execute_scientific_model",
            "Formula, programa en Python (NumPy/SciPy/SymPy), ejecuta en sandbox aislado, autodepura y muestra en 3D CUALQUIER modelo científico o geométrico nuevo sin depender de plantillas.",
            "reversible",
            {
                "type": "object",
                "properties": {
                    "prompt": {"type": "string", "description": "Descripción completa del modelo geométrico, físico, ODE, geodésico o de partículas."},
                    "inputs": {"type": "object", "description": "Parámetros iniciales opcionales."},
                    "max_attempts": {"type": "integer"},
                },
                "required": ["prompt"],
            },
            h_runtime_execute_model,
            family="sci3d",
        ),
        ToolSpec(
            "runtime.execute_python_code",
            "Ejecuta código Python científico directo (NumPy/SciPy/SymPy) dentro del sandbox OS aislado y visualiza `RESULT` en el laboratorio 3D.",
            "reversible",
            {
                "type": "object",
                "properties": {
                    "code": {"type": "string", "description": "Código Python que asigna `RESULT` en formato `seraph.sci3d.v1`."},
                    "inputs": {"type": "object"},
                    "prompt": {"type": "string"},
                },
                "required": ["code"],
            },
            h_runtime_execute_code,
            family="sci3d",
        ),
        ToolSpec(
            "runtime.get_generated_code",
            "Consulta el código científico Python generado, sus parámetros, intentos de depuración y resultados registrados.",
            "reversible",
            {"type": "object", "properties": {"scene_id": {"type": "string"}}},
            h_runtime_get_code,
            family="sci3d",
        ),
        ToolSpec(
            "runtime.geogebra_eval",
            "Ejecuta comandos geométricos en GeoGebra 3D (`ggbApplet.evalCommand`) e inspecciona los objetos resultantes.",
            "reversible",
            {
                "type": "object",
                "properties": {
                    "commands": {"type": "array", "items": {"type": "string"}},
                    "command": {"type": "string"},
                    "reset_first": {"type": "boolean"},
                    "open_window": {"type": "boolean"},
                },
            },
            h_runtime_geogebra_eval,
            family="sci3d",
        ),
        ToolSpec(
            "runtime.manim_generate",
            "Sintetiza dinámicamente un script Manim (`ThreeDScene`, `Surface`, `ParametricFunction`, `ValueTracker`) y lo renderiza fuera del hilo principal si Manim está instalado.",
            "reversible",
            {"type": "object", "properties": {"script_code": {"type": "string"}}},
            h_runtime_manim_generate,
            family="sci3d",
        ),
    ])

    # --- Operaciones incrementales completas sobre la escena 3D unificada (Secciones 8 y 9) ---
    async def h_scene_inspect(args: dict[str, Any], ctx: dict[str, Any]) -> dict[str, Any]:
        store = get_shared_sci3d_store(ctx)
        info = store.inspect_scene()
        if not info.get("active"):
            return {"ok": True, "summary": "No hay ninguna escena 3D activa para inspeccionar.", "data": info, "ui_events": []}
        obj_ids = [o.get("id") for o in (info.get("objects") or [])]
        return {
            "ok": True,
            "summary": f"Escena «{info['title']}» (rev.{info['revision']}, modo={info['representation_mode']}, objetos={obj_ids}, parámetros={list((info.get('parameters') or {}).keys())}).",
            "data": info,
            "ui_events": [],
        }

    async def h_scene_update(args: dict[str, Any], ctx: dict[str, Any]) -> dict[str, Any]:
        store = get_shared_sci3d_store(ctx)
        req_id, sid, exp_rev = _extract_version_envelope(args)
        patch = args.get("patch") if isinstance(args.get("patch"), dict) else args
        try:
            compiled = await asyncio.to_thread(store.update_scene, patch, request_id=req_id, scene_id=sid, expected_revision=exp_rev)
            return _wrap_scene_result(compiled, summary=f"Escena actualizada (rev.{compiled.get('revision', 1)}): {compiled.get('title')}.", preserve_camera=True, request_id=req_id, expected_revision=exp_rev)
        except StaleSceneRevisionError as exc:
            return _stale_tool_response(exc)
        except Exception as exc:
            return {"ok": False, "summary": f"No se pudo actualizar la escena: {exc}", "ui_events": []}

    async def h_scene_modify_object(args: dict[str, Any], ctx: dict[str, Any]) -> dict[str, Any]:
        store = get_shared_sci3d_store(ctx)
        req_id, sid, exp_rev = _extract_version_envelope(args)
        oid = str(args.get("object_id") or args.get("id") or "").strip()
        patch = args.get("patch") if isinstance(args.get("patch"), dict) else {k: v for k, v in args.items() if k not in {"object_id", "id", "request_id", "scene_id", "expected_revision"}}
        try:
            compiled = await asyncio.to_thread(store.modify_object, oid, patch, request_id=req_id, scene_id=sid, expected_revision=exp_rev)
            return _wrap_scene_result(compiled, summary=f"Objeto '{oid}' modificado (rev.{compiled.get('revision', 1)}).", preserve_camera=True, request_id=req_id, expected_revision=exp_rev)
        except StaleSceneRevisionError as exc:
            return _stale_tool_response(exc)
        except Exception as exc:
            return {"ok": False, "summary": f"No se pudo modificar el objeto '{oid}': {exc}", "ui_events": []}

    async def h_scene_add_particle(args: dict[str, Any], ctx: dict[str, Any]) -> dict[str, Any]:
        store = get_shared_sci3d_store(ctx)
        req_id, sid, exp_rev = _extract_version_envelope(args)
        pspec = copy.deepcopy(args.get("particle") if isinstance(args.get("particle"), dict) else args)
        try:
            if pspec.pop("ensure_visible", False):
                objects = ((store.active_payload or {}).get("spec") or {}).get("objects", [])
                particles = [o for o in objects if o.get("type") == "particle_motion"]
                surfaces = [o for o in objects if o.get("type") in {"parametric_surface", "explicit_surface"}]
                if len(particles)>1 or (not particles and len(surfaces)!=1):
                    return {"ok":False, "summary":"¿Sobre cuál de los objetos quieres ver la partícula?"}
                if particles:
                    compiled = await asyncio.to_thread(store.modify_object, particles[0]["id"],
                        {"radius":max(.22, float(particles[0].get("radius") or 0)), "color":"#ffdf55",
                         "emit_particle":True}, request_id=req_id, scene_id=sid, expected_revision=exp_rev)
                    return _wrap_scene_result(compiled, summary="Resalté la partícula en la trayectoria existente.",
                                              request_id=req_id, expected_revision=exp_rev,
                                              extra_ui={"reveal_particle":True})
                pspec = {"motion_regime":"surface_constrained", "parent_object_id":surfaces[0]["id"],
                         "radius":.22, "color":"#ffdf55"}
            compiled = await asyncio.to_thread(store.add_particle, pspec, request_id=req_id, scene_id=sid, expected_revision=exp_rev)
            pdiag = next((d for d in reversed((compiled.get("diagnostics") or {}).get("objects") or []) if d.get("kind") == "particle_motion"), {})
            regime = pdiag.get("motion_regime", pspec.get("motion_regime", "surface_constrained"))
            extra = f" · periodo={pdiag['closed_period']}" if pdiag.get("closed_period") else ""
            return _wrap_scene_result(
                compiled,
                summary=f"Partícula y trayectoria añadidas ({regime}{extra}) conservando la geometría existente (rev.{compiled.get('revision', 1)}).",
                preserve_camera=True,
                request_id=req_id,
                expected_revision=exp_rev,
            )
        except StaleSceneRevisionError as exc:
            return _stale_tool_response(exc)
        except Exception as exc:
            return {"ok": False, "summary": f"No se pudo añadir la partícula: {exc}", "ui_events": []}

    async def h_scene_add_trajectory(args: dict[str, Any], ctx: dict[str, Any]) -> dict[str, Any]:
        store = get_shared_sci3d_store(ctx)
        req_id, sid, exp_rev = _extract_version_envelope(args)
        tspec = copy.deepcopy(args.get("trajectory") if isinstance(args.get("trajectory"), dict) else args)
        try:
            compiled = await asyncio.to_thread(store.add_trajectory, tspec, request_id=req_id, scene_id=sid, expected_revision=exp_rev)
            return _wrap_scene_result(compiled, summary=f"Trayectoria añadida a {compiled.get('title')} (rev.{compiled.get('revision', 1)}).", preserve_camera=True, request_id=req_id, expected_revision=exp_rev)
        except StaleSceneRevisionError as exc:
            return _stale_tool_response(exc)
        except Exception as exc:
            return {"ok": False, "summary": f"No se pudo añadir la trayectoria: {exc}", "ui_events": []}

    async def h_scene_change_representation(args: dict[str, Any], ctx: dict[str, Any]) -> dict[str, Any]:
        store = get_shared_sci3d_store(ctx)
        req_id, sid, exp_rev = _extract_version_envelope(args)
        mode = str(args.get("mode") or args.get("representation_mode") or "solid").strip()
        try:
            compiled = await asyncio.to_thread(store.change_representation, mode, request_id=req_id, scene_id=sid, expected_revision=exp_rev)
            applied = compiled.get("representation_mode", mode)
            outcome = str(compiled.get("edit_outcome") or "effective_change")
            return {
                "ok": True,
                "status": outcome,
                "summary": (
                    f"Sin cambios: el modo visual ya era «{applied}» (rev.{compiled.get('revision', 1)})."
                    if outcome == "no_op"
                    else f"Representación visual cambiada a «{applied}» (rev.{compiled.get('revision', 1)})."
                ),
                "data": {"status": outcome, "request_id": req_id, "scene_id": compiled.get("scene_id"), "revision": compiled.get("revision"), "representation_mode": applied},
                "ui_events": [{"action": "sci3d_representation", "mode": applied, "request_id": req_id, "scene_id": compiled.get("scene_id"), "revision": compiled.get("revision"), "edit_outcome": outcome, "open_lab": True, "require_ack": True}],
            }
        except StaleSceneRevisionError as exc:
            return _stale_tool_response(exc)
        except Exception as exc:
            return {"ok": False, "summary": f"No se pudo cambiar la representación: {exc}", "ui_events": []}

    async def h_scene_set_camera(args: dict[str, Any], ctx: dict[str, Any]) -> dict[str, Any]:
        store = get_shared_sci3d_store(ctx)
        cam = args.get("camera") if isinstance(args.get("camera"), dict) else args
        try:
            saved = store.set_camera(cam)
            return {
                "ok": True,
                "status": "effective_change",
                "summary": "Cámara 3D actualizada.",
                "data": {"camera": saved},
                "ui_events": [{"action": "sci3d_camera", "camera": saved, "open_lab": True, "require_ack": True}],
            }
        except Exception as exc:
            return {"ok": False, "summary": f"No se pudo actualizar la cámara: {exc}", "ui_events": []}

    async def h_scene_undo(args: dict[str, Any], ctx: dict[str, Any]) -> dict[str, Any]:
        store = get_shared_sci3d_store(ctx)
        req_id, sid, exp_rev = _extract_version_envelope(args)
        try:
            compiled = await asyncio.to_thread(store.undo, request_id=req_id, scene_id=sid, expected_revision=exp_rev)
            return _wrap_scene_result(compiled, summary=f"Deshacer aplicado: restaurada rev.{compiled.get('revision', 1)} de {compiled.get('title')}.", preserve_camera=True, request_id=req_id, expected_revision=exp_rev)
        except StaleSceneRevisionError as exc:
            return _stale_tool_response(exc)
        except Exception as exc:
            return {"ok": False, "summary": str(exc), "ui_events": []}

    async def h_scene_redo(args: dict[str, Any], ctx: dict[str, Any]) -> dict[str, Any]:
        store = get_shared_sci3d_store(ctx)
        req_id, sid, exp_rev = _extract_version_envelope(args)
        try:
            compiled = await asyncio.to_thread(store.redo, request_id=req_id, scene_id=sid, expected_revision=exp_rev)
            return _wrap_scene_result(compiled, summary=f"Rehacer aplicado: restaurada rev.{compiled.get('revision', 1)} de {compiled.get('title')}.", preserve_camera=True, request_id=req_id, expected_revision=exp_rev)
        except StaleSceneRevisionError as exc:
            return _stale_tool_response(exc)
        except Exception as exc:
            return {"ok": False, "summary": str(exc), "ui_events": []}

    specs.extend([
        ToolSpec("scene.create_scene", "Crea una nueva escena científica 3D declarativa o a partir de descripción.", "reversible", {
            "type": "object", "properties": {"prompt": {"type": "string"}, "specification": {"type": "object"}, "title": {"type": "string"}},
        }, h_generate_scientific_scene, family="sci3d"),
        ToolSpec("scene.get_active_scene", "Devuelve la escena 3D activa actual.", "reversible", {"type": "object", "properties": {}}, h_get_active_scene, family="sci3d"),
        ToolSpec("scene.inspect_scene", "Inspecciona detalladamente todos los objetos, IDs, parámetros, regímenes de partículas, modo de representación, cámara e historial undo/redo de la escena 3D activa.", "reversible", {"type": "object", "properties": {}}, h_scene_inspect, family="sci3d"),
        ToolSpec("scene.update_scene", "Actualiza propiedades globales o parámetros de la escena 3D activa sin perder objetos.", "reversible", {
            "type": "object", "properties": {"patch": {"type": "object"}, "parameters": {"type": "object"}, "representation_mode": {"type": "string"}, "title": {"type": "string"}},
        }, h_scene_update, family="sci3d"),
        ToolSpec("scene.add_object", "Añade un nuevo objeto matemático a la escena 3D activa preservando los existentes.", "reversible", {
            "type": "object", "properties": {"specification": {"type": "object"}, "object": {"type": "object"}},
        }, h_add_scene_object, family="sci3d"),
        ToolSpec("scene.modify_object", "Modifica un objeto concreto por su `object_id` y recalcula trayectorias dependientes.", "reversible", {
            "type": "object", "properties": {"object_id": {"type": "string"}, "patch": {"type": "object"}}, "required": ["object_id", "patch"],
        }, h_scene_modify_object, family="sci3d"),
        ToolSpec("scene.remove_object", "Elimina un objeto concreto por `object_id` de la escena 3D activa.", "reversible", {
            "type": "object", "properties": {"object_id": {"type": "string"}}, "required": ["object_id"],
        }, h_remove_scene_object, family="sci3d"),
        ToolSpec("scene.add_particle", "Añade una partícula y su trayectoria a la escena 3D activa diferenciando régimen: prescribed_parametric, surface_constrained, ode_integration, force_field o geodesic.", "reversible", {
            "type": "object", "properties": {
                "motion_regime": {"type": "string", "enum": ["prescribed_parametric", "surface_constrained", "ode_integration", "force_field", "geodesic"]},
                "parent_object_id": {"type": "string"},
                "v_offset": {"type": "number"},
                "speed": {"type": "number"},
                "mass": {"type": "number"},
                "initial_position": {"type": "array", "items": {"type": "number"}},
                "initial_velocity": {"type": "array", "items": {"type": "number"}},
                "force_expr": {"type": "array", "items": {"type": "string"}},
                "ode_expr": {"type": "array", "items": {"type": "string"}},
                "x_expr": {"type": "string"}, "y_expr": {"type": "string"}, "z_expr": {"type": "string"},
                "name": {"type": "string"}, "color": {"type": "string"},
            },
        }, h_scene_add_particle, family="sci3d"),
        ToolSpec("scene.add_trajectory", "Añade una trayectoria 3D (curva paramétrica, restringida a superficie, EDO o geodésica) sin perder objetos existentes.", "reversible", {
            "type": "object", "properties": {
                "motion_regime": {"type": "string"}, "parent_object_id": {"type": "string"}, "v_offset": {"type": "number"},
                "x_expr": {"type": "string"}, "y_expr": {"type": "string"}, "z_expr": {"type": "string"}, "t_range": {"type": "array", "items": {"type": "number"}}, "color": {"type": "string"},
            },
        }, h_scene_add_trajectory, family="sci3d"),
        ToolSpec("scene.update_parameter", "Actualiza uno o más parámetros de la escena 3D activa (recalcula también geometrías de runtime Python y trayectorias dependientes).", "reversible", {
            "type": "object", "properties": {"name": {"type": "string"}, "value": {"type": "number"}, "parameters": {"type": "object"}},
        }, h_update_scene_parameter, family="sci3d"),
        ToolSpec("scene.change_representation", "Cambia la representación visual 3D entre solid, wireframe, points, lines y transparent sin reconstruir la geometría.", "reversible", {
            "type": "object", "properties": {"mode": {"type": "string", "enum": ["solid", "wireframe", "points", "lines", "transparent"]}}, "required": ["mode"],
        }, h_scene_change_representation, family="sci3d"),
        ToolSpec("scene.set_camera", "Ajusta la posición, objetivo o cuaternión de la cámara 3D unificada.", "reversible", {
            "type": "object", "properties": {
                "position": {"type": "array", "items": {"type": "number"}},
                "target": {"type": "array", "items": {"type": "number"}},
                "quaternion": {"type": "array", "items": {"type": "number"}},
            },
        }, h_scene_set_camera, family="sci3d"),
        ToolSpec("scene.set_simulation_time", "Controla el tiempo t y reproducción de la simulación 3D activa.", "reversible", {
            "type": "object", "properties": {"t": {"type": "number"}, "playing": {"type": "boolean"}}, "required": ["t"],
        }, h_set_scene_time, family="sci3d"),
        ToolSpec("scene.undo", "Deshace la última edición de la escena 3D activa.", "reversible", {"type": "object", "properties": {}}, h_scene_undo, family="sci3d"),
        ToolSpec("scene.redo", "Rehace una edición deshecha de la escena 3D activa.", "reversible", {"type": "object", "properties": {}}, h_scene_redo, family="sci3d"),
    ])
    for s in specs:
        registry.register(s)
