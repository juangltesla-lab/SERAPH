"""Herramientas de SERAPH Math Studio registradas para Function Calling (Sección 5).

Expone las 12 operaciones estándar del laboratorio matemático sincronizadas con el frontend:
- math_studio.open_math_scene
- math_studio.next_step
- math_studio.previous_step
- math_studio.play_animation
- math_studio.pause_animation
- math_studio.restart_animation
- math_studio.update_parameter
- math_studio.highlight_element
- math_studio.show_equation
- math_studio.hide_equation
- math_studio.set_viewport
- math_studio.reset_view
"""
from __future__ import annotations

from typing import Any

from .math_studio import math_scene_registry


def register_math_studio_tools(registry, ToolSpec):
    def _get_session_scene(ctx: dict[str, Any]) -> dict[str, Any] | None:
        session = ctx.get("session")
        return getattr(session, "math_studio_scene", None) if session is not None else None

    def _set_session_scene(ctx: dict[str, Any], payload: dict[str, Any] | None):
        session = ctx.get("session")
        if session is not None:
            session.math_studio_scene = payload

    async def open_math_scene(args: dict[str, Any], ctx: dict[str, Any]) -> dict[str, Any]:
        scene_id = str(args.get("scene_id") or "binomial_square").strip()
        params = args.get("parameters") if isinstance(args.get("parameters"), dict) else {}
        step = int(args.get("step", 0))
        payload = math_scene_registry.build_scene(scene_id, params, step=step)
        if not payload.get("ok"):
            return {"ok": False, "error": payload.get("error", "Escena no disponible."), "pending": bool(payload.get("pending"))}
        _set_session_scene(ctx, payload)
        return {
            "ok": True,
            "data": {"scene": payload},
            "summary": f"Escena «{payload['name']}» abierta en el paso 1 de {max(1, len(payload.get('steps', [])))}.",
            "ui_events": [
                {
                    "type": "ui_command",
                    "action": "math_studio_open",
                    "payload": payload,
                    "open_lab": True,
                }
            ],
        }

    async def step_nav(delta: int, ctx: dict[str, Any]) -> dict[str, Any]:
        scene = _get_session_scene(ctx)
        if not scene or not scene.get("steps"):
            return {
                "ok": True,
                "summary": "Siguiente paso enviado." if delta > 0 else "Paso anterior enviado.",
                "ui_events": [{"type": "ui_command", "action": "math_studio_step", "delta": delta}],
            }
        nxt = max(0, min(len(scene["steps"]) - 1, int(scene.get("current_step", 0)) + delta))
        scene["current_step"] = nxt
        step_obj = scene["steps"][nxt]
        return {
            "ok": True,
            "current_step": nxt,
            "step": step_obj,
            "summary": f"Paso {nxt + 1}/{len(scene['steps'])}: {step_obj['title']}.",
            "ui_events": [{"type": "ui_command", "action": "math_studio_step", "delta": delta, "step_index": nxt}],
        }

    async def next_step(args: dict[str, Any], ctx: dict[str, Any]) -> dict[str, Any]:
        return await step_nav(1, ctx)

    async def previous_step(args: dict[str, Any], ctx: dict[str, Any]) -> dict[str, Any]:
        return await step_nav(-1, ctx)

    async def play_animation(args: dict[str, Any], ctx: dict[str, Any]) -> dict[str, Any]:
        return {
            "ok": True,
            "summary": "Reproducción de la animación iniciada.",
            "ui_events": [{"type": "ui_command", "action": "math_studio_playback", "command": "play"}],
        }

    async def pause_animation(args: dict[str, Any], ctx: dict[str, Any]) -> dict[str, Any]:
        return {
            "ok": True,
            "summary": "Animación pausada.",
            "ui_events": [{"type": "ui_command", "action": "math_studio_playback", "command": "pause"}],
        }

    async def restart_animation(args: dict[str, Any], ctx: dict[str, Any]) -> dict[str, Any]:
        scene = _get_session_scene(ctx)
        if scene:
            scene["current_step"] = 0
        return {
            "ok": True,
            "summary": "Animación reiniciada al primer paso.",
            "ui_events": [{"type": "ui_command", "action": "math_studio_playback", "command": "restart"}],
        }

    async def update_parameter(args: dict[str, Any], ctx: dict[str, Any]) -> dict[str, Any]:
        name = str(args.get("name") or "").strip()
        value = args.get("value")
        scene = _get_session_scene(ctx)
        if not name:
            return {"ok": False, "error": "Indica el nombre del parámetro."}
        if scene and scene.get("scene_id"):
            next_params = dict(scene.get("parameters") or {})
            next_params[name] = value
            rebuilt = math_scene_registry.build_scene(scene["scene_id"], next_params, step=scene.get("current_step", 0))
            if rebuilt.get("ok"):
                _set_session_scene(ctx, rebuilt)
                return {
                    "ok": True,
                    "scene": rebuilt,
                    "summary": f"Parámetro {name} actualizado a {value}.",
                    "ui_events": [{"type": "ui_command", "action": "math_studio_open", "payload": rebuilt, "open_lab": True}],
                }
        return {
            "ok": True,
            "summary": f"Parámetro {name} ajustado a {value}.",
            "ui_events": [{"type": "ui_command", "action": "math_studio_param", "name": name, "value": value}],
        }

    async def highlight_element(args: dict[str, Any], ctx: dict[str, Any]) -> dict[str, Any]:
        eid = str(args.get("element_id") or "").strip()
        return {
            "ok": True,
            "summary": f"Elemento {eid} resaltado.",
            "ui_events": [{"type": "ui_command", "action": "math_studio_highlight", "element_id": eid}],
        }

    async def show_equation(args: dict[str, Any], ctx: dict[str, Any]) -> dict[str, Any]:
        expr = str(args.get("expression") or "").strip()
        return {
            "ok": True,
            "summary": "Ecuación mostrada en pizarra.",
            "ui_events": [{"type": "ui_command", "action": "math_studio_equation", "visible": True, "expression": expr}],
        }

    async def hide_equation(args: dict[str, Any], ctx: dict[str, Any]) -> dict[str, Any]:
        return {
            "ok": True,
            "summary": "Ecuación oculta.",
            "ui_events": [{"type": "ui_command", "action": "math_studio_equation", "visible": False}],
        }

    async def set_viewport(args: dict[str, Any], ctx: dict[str, Any]) -> dict[str, Any]:
        return {
            "ok": True,
            "summary": "Encuadre actualizado.",
            "ui_events": [
                {
                    "type": "ui_command",
                    "action": "math_studio_viewport",
                    "xmin": args.get("xmin"),
                    "xmax": args.get("xmax"),
                    "ymin": args.get("ymin"),
                    "ymax": args.get("ymax"),
                    "zoom": args.get("zoom"),
                }
            ],
        }

    async def reset_view(args: dict[str, Any], ctx: dict[str, Any]) -> dict[str, Any]:
        return {
            "ok": True,
            "summary": "Vista restablecida.",
            "ui_events": [{"type": "ui_command", "action": "reset_view"}],
        }

    specs = [
        ToolSpec(
            name="math_studio.open_math_scene",
            family="calculus",
            description="Abre una escena matemática interactiva verificada del MathSceneRegistry (ej. binomial_square, pythagorean_rearrangement, fractions_visual, number_line_integers, order_of_operations, exponent_laws, radical_simplification, rational_simplification, balance_equation).",
            permission="reversible",
            parameters={
                "type": "object",
                "properties": {
                    "scene_id": {"type": "string"},
                    "parameters": {"type": "object"},
                    "step": {"type": "integer"},
                },
                "required": ["scene_id"],
            },
            handler=open_math_scene,
        ),
        ToolSpec(
            name="math_studio.next_step",
            family="calculus",
            description="Avanza al siguiente paso de la escena matemática interactiva activa.",
            permission="reversible",
            parameters={"type": "object", "properties": {}},
            handler=next_step,
        ),
        ToolSpec(
            name="math_studio.previous_step",
            family="calculus",
            description="Retrocede al paso anterior de la escena matemática interactiva activa.",
            permission="reversible",
            parameters={"type": "object", "properties": {}},
            handler=previous_step,
        ),
        ToolSpec(
            name="math_studio.play_animation",
            family="calculus",
            description="Reproduce progresivamente los pasos de la escena matemática activa.",
            permission="reversible",
            parameters={"type": "object", "properties": {}},
            handler=play_animation,
        ),
        ToolSpec(
            name="math_studio.pause_animation",
            family="calculus",
            description="Pausa la animación matemática activa.",
            permission="reversible",
            parameters={"type": "object", "properties": {}},
            handler=pause_animation,
        ),
        ToolSpec(
            name="math_studio.restart_animation",
            family="calculus",
            description="Reinicia la animación matemática al primer paso.",
            permission="reversible",
            parameters={"type": "object", "properties": {}},
            handler=restart_animation,
        ),
        ToolSpec(
            name="math_studio.update_parameter",
            family="calculus",
            description="Actualiza un parámetro en tiempo real de la escena matemática activa (ej. a, b, radicand, n1, d1).",
            permission="reversible",
            parameters={
                "type": "object",
                "properties": {
                    "name": {"type": "string"},
                    "value": {},
                },
                "required": ["name", "value"],
            },
            handler=update_parameter,
        ),
        ToolSpec(
            name="math_studio.highlight_element",
            family="calculus",
            description="Resalta una región o elemento específico en la escena matemática activa.",
            permission="reversible",
            parameters={
                "type": "object",
                "properties": {"element_id": {"type": "string"}},
                "required": ["element_id"],
            },
            handler=highlight_element,
        ),
        ToolSpec(
            name="math_studio.show_equation",
            family="calculus",
            description="Muestra o destaca una expresión matemática sobre la pizarra del Math Studio.",
            permission="reversible",
            parameters={
                "type": "object",
                "properties": {"expression": {"type": "string"}},
                "required": ["expression"],
            },
            handler=show_equation,
        ),
        ToolSpec(
            name="math_studio.hide_equation",
            family="calculus",
            description="Oculta la barra de ecuación destacada en el Math Studio.",
            permission="reversible",
            parameters={"type": "object", "properties": {}},
            handler=hide_equation,
        ),
        ToolSpec(
            name="math_studio.set_viewport",
            family="calculus",
            description="Ajusta el rango visible o zoom del laboratorio matemático.",
            permission="reversible",
            parameters={
                "type": "object",
                "properties": {
                    "xmin": {"type": "number"},
                    "xmax": {"type": "number"},
                    "ymin": {"type": "number"},
                    "ymax": {"type": "number"},
                    "zoom": {"type": "number"},
                },
            },
            handler=set_viewport,
        ),
        ToolSpec(
            name="math_studio.reset_view",
            family="calculus",
            description="Restablece la vista por defecto del laboratorio matemático.",
            permission="reversible",
            parameters={"type": "object", "properties": {}},
            handler=reset_view,
        ),
    ]
    for sp_item in specs:
        registry.register(sp_item)
