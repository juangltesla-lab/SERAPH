"""Herramientas registradas de SERAPH Chronos para Function Calling (familia `temporal`).

Expone:
- chronos.start_timer(duration, purpose, mode)
- chronos.pause_timer()
- chronos.resume_timer()
- chronos.extend_timer(duration)
- chronos.get_timer_status()
- chronos.minimize_timer(mode)
- chronos.stop_timer()
- chronos.restart_timer()
"""
from __future__ import annotations

from typing import Any

from .chronos import (
    ChronosTimer,
    format_spoken_duration,
    parse_spanish_duration_seconds,
)


def _ensure_session_chronos(ctx: dict[str, Any]) -> ChronosTimer:
    session = ctx.get("session")
    if session is not None:
        ch = getattr(session, "chronos", None)
        if isinstance(ch, ChronosTimer):
            return ch
        ch = ChronosTimer()
        session.chronos = ch
        return ch
    return ChronosTimer()


def _coerce_duration_seconds(raw: Any, default_s: float = 300.0) -> float:
    if isinstance(raw, (int, float)) and raw > 0:
        # Si viene un entero pequeño sin texto (p.ej. duration=15 en minutos vs segundos):
        # aceptar `duration_seconds` explícito en segundos; para `duration` numérico asumir segundos si >= 60 o si es llamado desde API,
        # y parsear strings como "15 minutos" / "90 segundos".
        return float(raw)
    if isinstance(raw, str) and raw.strip():
        parsed, _ = parse_spanish_duration_seconds(raw)
        if parsed is not None:
            return parsed
        try:
            v = float(raw.strip())
            if v > 0:
                return v
        except ValueError:
            pass
    return default_s


def register_chronos_tools(registry, ToolSpec):
    async def start_timer(args: dict[str, Any], ctx: dict[str, Any]) -> dict[str, Any]:
        ch = _ensure_session_chronos(ctx)
        if args.get("duration_seconds") is not None:
            dur_s = float(args["duration_seconds"])
        elif args.get("duration_minutes") is not None:
            dur_s = float(args["duration_minutes"]) * 60.0
        else:
            raw_d = args.get("duration")
            if isinstance(raw_d, (int, float)) and raw_d <= 180 and not args.get("in_seconds"):
                # En llamadas LLM `start_timer(duration=15, purpose=...)` suele venir en minutos
                dur_s = float(raw_d) * 60.0
            else:
                dur_s = _coerce_duration_seconds(raw_d, 900.0)
        purpose = str(args.get("purpose") or "").strip()
        activity_name = str(args.get("activity_name") or "").strip()
        mode = str(args.get("mode") or "floating").strip().lower()
        snap = ch.start(dur_s, purpose=purpose, activity_name=activity_name, mode=mode)
        dur_txt = format_spoken_duration(snap["total_duration_s"])
        ctx_str = f" para {snap['purpose']}" if snap["purpose"] else ""
        return {
            "ok": True,
            "data": {"chronos": snap},
            "summary": f"SERAPH Chronos iniciado: {dur_txt}{ctx_str}.",
            "ui_events": [{"type": "ui_command", "action": "chronos_update", "chronos": snap}],
        }

    async def pause_timer(args: dict[str, Any], ctx: dict[str, Any]) -> dict[str, Any]:
        ch = _ensure_session_chronos(ctx)
        snap = ch.pause()
        return {
            "ok": True,
            "data": {"chronos": snap},
            "summary": f"Contador pausado en {snap['remaining_clock']}.",
            "ui_events": [{"type": "ui_command", "action": "chronos_update", "chronos": snap}],
        }

    async def resume_timer(args: dict[str, Any], ctx: dict[str, Any]) -> dict[str, Any]:
        ch = _ensure_session_chronos(ctx)
        snap = ch.resume()
        return {
            "ok": True,
            "data": {"chronos": snap},
            "summary": f"Contador reanudado ({snap['remaining_clock']} restantes).",
            "ui_events": [{"type": "ui_command", "action": "chronos_update", "chronos": snap}],
        }

    async def extend_timer(args: dict[str, Any], ctx: dict[str, Any]) -> dict[str, Any]:
        ch = _ensure_session_chronos(ctx)
        if args.get("duration_seconds") is not None:
            delta_s = float(args["duration_seconds"])
        elif args.get("duration_minutes") is not None:
            delta_s = float(args["duration_minutes"]) * 60.0
        else:
            raw_d = args.get("duration")
            if isinstance(raw_d, (int, float)) and raw_d <= 120:
                delta_s = float(raw_d) * 60.0
            else:
                delta_s = _coerce_duration_seconds(raw_d, 300.0)
        snap = ch.extend(delta_s)
        return {
            "ok": True,
            "data": {"chronos": snap},
            "summary": f"Añadidos {format_spoken_duration(delta_s)}. Tiempo restante: {snap['remaining_clock']}.",
            "ui_events": [{"type": "ui_command", "action": "chronos_update", "chronos": snap}],
        }

    async def get_timer_status(args: dict[str, Any], ctx: dict[str, Any]) -> dict[str, Any]:
        ch = _ensure_session_chronos(ctx)
        snap = ch.status()
        return {
            "ok": True,
            "data": {"chronos": snap},
            "summary": ch.spoken_status(),
            "ui_events": [],
        }

    async def minimize_timer(args: dict[str, Any], ctx: dict[str, Any]) -> dict[str, Any]:
        ch = _ensure_session_chronos(ctx)
        mode = str(args.get("mode") or "minimized").strip().lower()
        snap = ch.set_mode(mode if mode in {"minimized", "floating", "fullscreen"} else "minimized")
        return {
            "ok": True,
            "data": {"chronos": snap},
            "summary": f"Modo de visualización de Chronos cambiado a {snap['view_mode']}.",
            "ui_events": [{"type": "ui_command", "action": "chronos_update", "chronos": snap}],
        }

    async def stop_timer(args: dict[str, Any], ctx: dict[str, Any]) -> dict[str, Any]:
        ch = _ensure_session_chronos(ctx)
        snap = ch.stop()
        return {
            "ok": True,
            "data": {"chronos": snap},
            "summary": "Sesión y contador terminados.",
            "ui_events": [{"type": "ui_command", "action": "chronos_update", "chronos": snap}],
        }

    async def restart_timer(args: dict[str, Any], ctx: dict[str, Any]) -> dict[str, Any]:
        ch = _ensure_session_chronos(ctx)
        snap = ch.restart()
        return {
            "ok": True,
            "data": {"chronos": snap},
            "summary": f"Contador reiniciado a {snap['remaining_clock']}.",
            "ui_events": [{"type": "ui_command", "action": "chronos_update", "chronos": snap}],
        }

    specs = [
        ToolSpec(
            name="chronos.start_timer",
            family="temporal",
            description="Inicia el temporizador holográfico SERAPH Chronos con duración (ej. '15 minutos' o duration_seconds) y propósito/actividad.",
            permission="reversible",
            parameters={
                "type": "object",
                "properties": {
                    "duration": {"type": "string", "description": "Duración en español o segundos (ej. '15 minutos', '20 minutos', '90 segundos')."},
                    "duration_seconds": {"type": "number"},
                    "purpose": {"type": "string", "description": "Propósito o nombre de la actividad."},
                    "activity_name": {"type": "string"},
                    "mode": {"type": "string", "enum": ["floating", "fullscreen", "minimized"]},
                },
            },
            handler=start_timer,
        ),
        ToolSpec(
            name="chronos.pause_timer",
            family="temporal",
            description="Pausa el temporizador holográfico SERAPH Chronos activo.",
            permission="reversible",
            parameters={"type": "object", "properties": {}},
            handler=pause_timer,
        ),
        ToolSpec(
            name="chronos.resume_timer",
            family="temporal",
            description="Reanuda el temporizador SERAPH Chronos pausado.",
            permission="reversible",
            parameters={"type": "object", "properties": {}},
            handler=resume_timer,
        ),
        ToolSpec(
            name="chronos.extend_timer",
            family="temporal",
            description="Añade tiempo extra al temporizador SERAPH Chronos (ej. '5 minutos' o duration_seconds).",
            permission="reversible",
            parameters={
                "type": "object",
                "properties": {
                    "duration": {"type": "string"},
                    "duration_seconds": {"type": "number"},
                },
            },
            handler=extend_timer,
        ),
        ToolSpec(
            name="chronos.get_timer_status",
            family="temporal",
            description="Consulta el tiempo restante, transcurrido, porcentaje y estado del temporizador SERAPH Chronos.",
            permission="reversible",
            parameters={"type": "object", "properties": {}},
            handler=get_timer_status,
        ),
        ToolSpec(
            name="chronos.minimize_timer",
            family="temporal",
            description="Cambia el modo visual de SERAPH Chronos (por defecto 'minimized', o 'floating'/'fullscreen').",
            permission="reversible",
            parameters={
                "type": "object",
                "properties": {"mode": {"type": "string", "enum": ["minimized", "floating", "fullscreen"]}},
            },
            handler=minimize_timer,
        ),
        ToolSpec(
            name="chronos.stop_timer",
            family="temporal",
            description="Finaliza y cierra el temporizador SERAPH Chronos y la sesión actual.",
            permission="reversible",
            parameters={"type": "object", "properties": {}},
            handler=stop_timer,
        ),
        ToolSpec(
            name="chronos.restart_timer",
            family="temporal",
            description="Reinicia el temporizador SERAPH Chronos a su duración original.",
            permission="reversible",
            parameters={"type": "object", "properties": {}},
            handler=restart_timer,
        ),
    ]
    for sp in specs:
        registry.register(sp)
