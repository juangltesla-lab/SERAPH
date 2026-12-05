"""Herramientas de percepción visual y control gestual (Sección 1).

Expone las 6 operaciones exigidas en el registro de herramientas del LLM:
- camera.get_sensor_status()
- camera.capture_camera_frame()
- camera.analyze_camera_frame(question)
- gesture.get_hand_tracking_state()
- gesture.enable_gestures(mode)
- gesture.disable_gestures()
"""
from __future__ import annotations

from typing import Any

from .capabilities import capability_registry, get_capability_snapshot


def register_perception_tools(registry, ToolSpec):
    async def get_sensor_status(args: dict[str, Any], ctx: dict[str, Any]) -> dict[str, Any]:
        session = ctx.get("session")
        snap = get_capability_snapshot(session=session, tool_registry=registry)
        s = snap["sensors"]
        cam_desc = (
            f"activa ({s['camera_device_label'] or 'webcam'} {s['camera_resolution']['width']}×{s['camera_resolution']['height']})"
            if s["camera_active"]
            else f"inactiva ({s['camera_error'] or 'requiere autorización del usuario'})"
        )
        return {
            "ok": True,
            "data": {
                "sensors": s,
                "multimodal_model_available": snap["multimodal_model_available"],
                "math_engine": snap["math_engine"],
                "renderer_3d": snap["renderer_3d"],
                "voice": snap["voice"],
            },
            "summary": (
                f"Cámara {cam_desc}; seguimiento de manos MediaPipe disponible "
                f"(gestos={'activos' if s['gestures_enabled'] else 'desactivados'}, "
                f"Reflex={'activo' if s['reflex_enabled'] else 'desactivado'}, FSM={s['gesture_fsm_state']}); "
                f"modelo multimodal={'disponible' if snap['multimodal_model_available'] else 'no configurado'}."
            ),
        }

    async def capture_camera_frame(args: dict[str, Any], ctx: dict[str, Any]) -> dict[str, Any]:
        session = ctx.get("session")
        s = capability_registry.sensor_snapshot(session=session)
        if not s.get("camera_active"):
            return {
                "ok": False,
                "camera_active": False,
                "error": (
                    "La cámara no está autorizada ni activa todavía. Por privacidad solo se enciende bajo "
                    "autorización del usuario desde el panel «Cámara»."
                ),
                "ui_events": [{"type": "ui_command", "action": "open_sheet", "sheet": "camera"}],
            }
        return {
            "ok": True,
            "camera_active": True,
            "summary": "Solicitud de captura de fotograma en vivo enviada a la cámara autorizada (sin almacenamiento permanente).",
            "ui_events": [{"type": "ui_command", "action": "capture_frame_only"}],
        }

    async def analyze_camera_frame(args: dict[str, Any], ctx: dict[str, Any]) -> dict[str, Any]:
        session = ctx.get("session")
        question = str(args.get("question") or "¿Qué ves ahora en la cámara?").strip()
        s = capability_registry.sensor_snapshot(session=session)
        if not s.get("camera_active"):
            return {
                "ok": False,
                "camera_active": False,
                "error": (
                    "La cámara está apagada o no autorizada. Pulsa «Encender cámara» en el panel Cámara para analizar la imagen."
                ),
                "ui_events": [{"type": "ui_command", "action": "open_sheet", "sheet": "camera"}],
            }
        return {
            "ok": True,
            "camera_active": True,
            "summary": "Analizando el fotograma actual de la cámara con el modelo multimodal.",
            "ui_events": [{"type": "ui_command", "action": "capture_and_analyze", "question": question}],
        }

    async def get_hand_tracking_state(args: dict[str, Any], ctx: dict[str, Any]) -> dict[str, Any]:
        session = ctx.get("session")
        s = capability_registry.sensor_snapshot(session=session)
        return {
            "ok": True,
            "data": {
                "hand_tracking_available": bool(s.get("hand_tracking_available", True)),
                "gestures_enabled": bool(s.get("gestures_enabled")),
                "reflex_enabled": bool(s.get("reflex_enabled")),
                "fsm_state": s.get("gesture_fsm_state") or "DISABLED",
                "ui_status": s.get("gesture_ui_status") or "Cámara desconectada",
                "delegate": s.get("gesture_delegate") or "GPU",
            },
            "summary": (
                f"Seguimiento de manos MediaPipe disponible (motor {s.get('gesture_delegate', 'GPU')}). "
                f"Gestos 3D: {'activos' if s.get('gestures_enabled') else 'desactivados'}, "
                f"SERAPH Reflex: {'activo' if s.get('reflex_enabled') else 'desactivado'}, "
                f"estado: {s.get('gesture_ui_status')}."
            ),
        }

    async def enable_gestures(args: dict[str, Any], ctx: dict[str, Any]) -> dict[str, Any]:
        mode = str(args.get("mode") or "all").lower()
        return {
            "ok": True,
            "summary": "Control gestual y SERAPH Reflex activados.",
            "ui_events": [{"type": "ui_command", "action": "gesture_control", "enabled": True, "mode": mode}],
        }

    async def disable_gestures(args: dict[str, Any], ctx: dict[str, Any]) -> dict[str, Any]:
        return {
            "ok": True,
            "summary": "Control gestual y seguimiento de manos desactivados.",
            "ui_events": [{"type": "ui_command", "action": "gesture_control", "enabled": False}],
        }

    specs = [
        ToolSpec(
            name="camera.get_sensor_status",
            family="perception",
            description="Consulta el estado real y actualizado del CapabilityRegistry: cámara disponible/activa, último fotograma, seguimiento de manos, gestos, renderizador 3D, motor matemático, observatorio y voz.",
            permission="reversible",
            parameters={"type": "object", "properties": {}},
            handler=get_sensor_status,
        ),
        ToolSpec(
            name="camera.capture_camera_frame",
            family="perception",
            description="Captura un fotograma actualizado desde la cámara previamente autorizada por el usuario (no almacena imágenes en disco).",
            permission="reversible",
            parameters={"type": "object", "properties": {}},
            handler=capture_camera_frame,
        ),
        ToolSpec(
            name="camera.analyze_camera_frame",
            family="perception",
            description="Captura el fotograma actual de la cámara autorizada y lo analiza con el modelo multimodal para responder una pregunta visual.",
            permission="reversible",
            parameters={
                "type": "object",
                "properties": {"question": {"type": "string", "description": "Pregunta visual sobre la escena actual."}},
            },
            handler=analyze_camera_frame,
        ),
        ToolSpec(
            name="gesture.get_hand_tracking_state",
            family="perception",
            description="Devuelve el estado real del seguimiento local de manos (MediaPipe Hand Landmarker), estado FSM y si los gestos/SERAPH Reflex están habilitados.",
            permission="reversible",
            parameters={"type": "object", "properties": {}},
            handler=get_hand_tracking_state,
        ),
        ToolSpec(
            name="gesture.enable_gestures",
            family="perception",
            description="Habilita el seguimiento gestual local (SERAPH Vision / Reflex y rotación 3D con pinza).",
            permission="reversible",
            parameters={
                "type": "object",
                "properties": {"mode": {"type": "string", "enum": ["all", "reflex", "3d"]}},
            },
            handler=enable_gestures,
        ),
        ToolSpec(
            name="gesture.disable_gestures",
            family="perception",
            description="Desactiva el seguimiento gestual local y suspende la inferencia de manos para liberar recursos.",
            permission="reversible",
            parameters={"type": "object", "properties": {}},
            handler=disable_gestures,
        ),
    ]
    for s in specs:
        registry.register(s)
