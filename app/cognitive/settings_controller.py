"""SERAPH Authorized SettingsController & Functional Autonomy (Fase 6 · Sección 13).

Expone de forma segura, auditada y verificable las configuraciones autorizadas de SERAPH
tanto al motor de voz local (`FastCommandRouter`) como a Gemini Function Calling (`ToolRegistry`).

Política de seguridad estricta:
- PERMITIDO (con confirmación real `ui_ack` del frontend):
  * cámara ON/OFF (respetando siempre permisos reales del navegador; jamás finge activación)
  * gestos 3D ON/OFF, sensibilidad (0.3–2.5), suavizado (0.1–1.0) y zona muerta (0.005–0.04)
  * volumen de audio (0–100%) / silenciar voz
  * modo conferencia, modo SILENT_LISTENING, modo docente
  * abrir módulos concretos del Laboratorio
  * consultar tareas activas y estado real de sensores
- PROHIBIDO (rechazado con PermissionError):
  * modificar `.env`, claves API, credenciales, tokens, contraseñas o permisos del sistema operativo.
"""
from __future__ import annotations

import re
import unicodedata
from typing import Any

from .capabilities import capability_registry

FORBIDDEN_SETTING_RE = re.compile(
    r"(?:\.env|api[_\s-]*key|gemini[_\s-]*key|openai[_\s-]*key|fish[_\s-]*key|"
    r"secret|credential|credencial|password|contrasena|token|chmod|sudo|registry|permisos?\s+del\s+sistema)",
    re.I,
)

ALLOWED_MODULES = {
    "diferencial": "diferencial",
    "calculo": "diferencial",
    "calculo diferencial": "diferencial",
    "multivariable": "multivariable",
    "calculo multivariable": "multivariable",
    "math studio": "math_studio",
    "math_studio": "math_studio",
    "simulacion 3d": "sim3d",
    "sim3d": "sim3d",
    "3d": "sim3d",
    "laboratorio 3d": "sim3d",
    "cad": "cad",
    "cad studio": "cad",
    "simulacion": "sim",
    "sim": "sim",
    "fluidos": "fluids",
    "fluids": "fluids",
    "astronomia": "astro",
    "observatorio": "astro",
    "aladin": "astro",
    "astro": "astro",
    "robotica": "hil",
    "hil": "hil",
    "web": "web",
}


def _fold(text: str) -> str:
    clean = "".join(
        c for c in unicodedata.normalize("NFD", str(text or "").strip())
        if not unicodedata.combining(c)
    )
    clean = re.sub(r"^[¿¡\s]+", "", clean)
    clean = re.sub(r"^(?:hola\s+|oye\s+|hey\s+|ok(?:ay)?\s+)?seraph\s*[,.:;!¡¿?]*\s*", "", clean, flags=re.I)
    return re.sub(r"[¿?¡!.,;]+$", "", clean).strip().lower()


def assert_setting_authorized(setting_name: str, value: Any = None) -> None:
    """Bloquea cualquier intento de tocar secretos, `.env`, credenciales o permisos del SO."""
    combined = f"{setting_name} {value}"
    if FORBIDDEN_SETTING_RE.search(combined):
        raise PermissionError(
            "Operación rechazada por seguridad: SERAPH no tiene autorización para modificar "
            "claves API, archivos `.env`, credenciales ni permisos del sistema operativo."
        )


class SettingsController:
    """Controlador central de configuraciones y sensores autorizados por sesión."""

    def clamp_gesture_params(
        self,
        *,
        sensitivity: float | None = None,
        smoothing: float | None = None,
        deadzone: float | None = None,
    ) -> dict[str, float]:
        out: dict[str, float] = {}
        if sensitivity is not None:
            out["sensitivity"] = round(max(0.3, min(2.5, float(sensitivity))), 3)
        if smoothing is not None:
            out["smoothing"] = round(max(0.1, min(1.0, float(smoothing))), 3)
        if deadzone is not None:
            out["deadzone"] = round(max(0.005, min(0.04, float(deadzone))), 4)
        return out

    def normalize_volume(self, *, volume: float | None = None, percent: float | None = None) -> float:
        if percent is not None:
            v = float(percent) / 100.0
        elif volume is not None:
            v = float(volume)
            if v > 1.0:
                v = v / 100.0
        else:
            v = 0.8
        return round(max(0.0, min(1.0, v)), 3)

    def normalize_module(self, raw_module: str) -> str:
        k = _fold(raw_module)
        return ALLOWED_MODULES.get(k, "sim3d")

    def runtime_status(self, ctx: dict[str, Any]) -> dict[str, Any]:
        session = ctx.get("session")
        sensors = capability_registry.sensor_snapshot(session)
        tasks = session.task_manager.snapshot() if (session is not None and hasattr(session, "task_manager")) else {"active_count": 0, "tasks": []}
        conf = session.conference.snapshot() if (session is not None and hasattr(session, "conference")) else {"enabled": False, "silent_listening": False}
        sci_store = getattr(session, "_sci3d_store", None) if session is not None else None
        active_3d = sci_store.active_payload.get("title") if (sci_store and sci_store.active_payload) else None
        return {
            "sensors": {
                "camera_available": bool(sensors.get("camera_available")),
                "camera_active": bool(sensors.get("camera_active")),
                "camera_authorized": bool(sensors.get("camera_authorized")),
                "camera_device_label": sensors.get("camera_device_label") or "",
                "gestures_enabled": bool(sensors.get("gestures_enabled")),
                "gesture_fsm_state": sensors.get("gesture_fsm_state") or "DISABLED",
                "renderer_3d_state": sensors.get("renderer_3d_state") or "idle",
            },
            "tasks": {
                "active_count": int(tasks.get("active_count", 0)),
                "manager_state": tasks.get("manager_state", "IDLE"),
                "active_titles": [t.get("objective", "")[:80] for t in (tasks.get("tasks") or []) if t.get("state") in {"PENDING", "RUNNING", "VERIFYING", "PAUSED"}],
            },
            "modes": {
                "conference": bool(conf.get("enabled")),
                "silent_listening": bool(conf.get("silent_listening")),
                "silent_work": bool(conf.get("silent_work")),
                "audio_output_muted": bool(getattr(session, "_audio_output_muted", False)) if session is not None else False,
                "teaching_mode": bool(getattr(session, "teaching_mode", False)) if session is not None else False,
            },
            "active_3d_scene": active_3d,
        }


settings_controller = SettingsController()


def parse_settings_fast_command(text: str) -> dict[str, Any] | None:
    """Enrutador determinista rápido para comandos autorizados de cámara, gestos, sensibilidad, volumen y estado."""
    q = _fold(text)
    if not q or len(q) > 200:
        return None

    # Bloqueo explícito de seguridad si piden tocar .env / API keys / credenciales
    if FORBIDDEN_SETTING_RE.search(q) and re.search(r"\b(?:cambia|modifica|edita|borra|escribe|pon|configura|actualiza|muestra)\b", q):
        return {
            "action": "settings_denied",
            "intent_class": "ACTION",
            "requires_ack": False,
            "reply": "Por seguridad no tengo autorización para modificar claves API, archivos .env, credenciales ni permisos del sistema.",
        }

    # 1. Cámara ON / OFF (sin confundir con "¿qué ves en la cámara?")
    q = re.sub(r"^(?:ok(?:ay)?[,\s]+)?(?:puedes|podrias)\s+(?:ir\s+)?", "", q)
    q = re.sub(r"[,\s]+por favor[?.!]*$", "", q)
    if re.fullmatch(r"(?:activa(?:r)?|enciende|encender|encendiendo|activando|prende|prender|abre|abrir|habilita(?:r)?)\s+(?:la\s+)?camara", q):
        return {
            "action": "settings_apply",
            "setting": "camera",
            "value": True,
            "intent_class": "ACTION",
            "requires_ack": True,
            "reply": "Cámara activa.",
        }
    if re.fullmatch(r"(?:apaga(?:r)?|desactiva(?:r)?|cierra|cerrar|deshabilita(?:r)?)\s+(?:la\s+)?camara", q):
        return {
            "action": "settings_apply",
            "setting": "camera",
            "value": False,
            "intent_class": "ACTION",
            "requires_ack": True,
            "reply": "Cámara apagada.",
        }

    # 1b. Micrófono ON / OFF
    if re.fullmatch(r"(?:activa(?:r)?|enciende|encender|prende|habilita(?:r)?)\s+(?:el\s+)?microfono", q):
        return {
            "action": "settings_apply",
            "setting": "mic",
            "value": True,
            "intent_class": "ACTION",
            "requires_ack": True,
            "reply": "Micrófono activado.",
        }
    if re.fullmatch(r"(?:apaga(?:r)?|desactiva(?:r)?|silencia(?:r)?|deshabilita(?:r)?)\s+(?:el\s+)?microfono", q):
        return {
            "action": "settings_apply",
            "setting": "mic",
            "value": False,
            "intent_class": "ACTION",
            "requires_ack": True,
            "reply": "Micrófono desactivado.",
        }

    # 2. Gestos 3D ON / OFF
    if re.search(r"^(?:activa(?:r)?|enciende|habilita(?:r)?)\s+(?:los\s+|el\s+(?:control\s+de\s+|control\s+)?)?gestos?(?:\s+3d|\s+gestual(?:es)?)?$", q):
        return {
            "action": "settings_apply",
            "setting": "gestures",
            "value": True,
            "intent_class": "ACTION",
            "requires_ack": True,
            "reply": "Control gestual 3D activado.",
        }
    if re.search(r"^(?:desactiva(?:r)?|apaga(?:r)?|deshabilita(?:r)?|quita(?:r)?)\s+(?:los\s+|el\s+(?:control\s+de\s+|control\s+)?)?gestos?(?:\s+3d|\s+gestual(?:es)?)?$", q):
        return {
            "action": "settings_apply",
            "setting": "gestures",
            "value": False,
            "intent_class": "ACTION",
            "requires_ack": True,
            "reply": "Control gestual 3D desactivado.",
        }

    # 3. Sensibilidad y suavizado de gestos
    m_sens = re.search(
        r"\b(?:ajusta|cambia|pon|fija|establece|configura)\s+(?:la\s+)?sensibilidad(?:\s+de\s+(?:los\s+)?gestos?)?\s+(?:a|en|=)\s*(\d+(?:[.,]\d+)?)",
        q,
    )
    if m_sens:
        val = settings_controller.clamp_gesture_params(sensitivity=float(m_sens.group(1).replace(",", ".")))["sensitivity"]
        return {
            "action": "settings_apply",
            "setting": "gesture_params",
            "value": {"sensitivity": val},
            "intent_class": "ACTION",
            "requires_ack": True,
            "reply": f"Sensibilidad gestual ajustada a {val:g}.",
        }
    if re.search(r"\b(?:sube|aumenta|incrementa)\s+(?:la\s+)?sensibilidad(?:\s+(?:gestual|de\s+(?:los\s+)?gestos?))?\b", q):
        return {
            "action": "settings_apply",
            "setting": "gesture_params",
            "value": {"sensitivity_delta": 0.25},
            "intent_class": "ACTION",
            "requires_ack": True,
            "reply": "Sensibilidad gestual aumentada.",
        }
    if re.search(r"\b(?:baja|reduce|disminuye)\s+(?:la\s+)?sensibilidad(?:\s+(?:gestual|de\s+(?:los\s+)?gestos?))?\b", q):
        return {
            "action": "settings_apply",
            "setting": "gesture_params",
            "value": {"sensitivity_delta": -0.25},
            "intent_class": "ACTION",
            "requires_ack": True,
            "reply": "Sensibilidad gestual reducida.",
        }
    m_smooth = re.search(
        r"\b(?:ajusta|cambia|pon|fija)\s+(?:el\s+)?suavizado(?:\s+de\s+(?:los\s+)?gestos?)?\s+(?:a|en|=)\s*(\d+(?:[.,]\d+)?)",
        q,
    )
    if m_smooth:
        val = settings_controller.clamp_gesture_params(smoothing=float(m_smooth.group(1).replace(",", ".")))["smoothing"]
        return {
            "action": "settings_apply",
            "setting": "gesture_params",
            "value": {"smoothing": val},
            "intent_class": "ACTION",
            "requires_ack": True,
            "reply": f"Suavizado gestual ajustado a {val:g}.",
        }

    # 4. Volumen exacto en porcentaje (alcance explícito: aplicación SERAPH, separado de navegador y SO)
    m_vol = re.search(r"\b(?:pon|ajusta|fija|cambia|sube|baja)\s+(?:el\s+)?volumen(?:\s+de\s+seraph)?\s+(?:al?|en)\s*(\d{1,3})\s*%?", q)
    if m_vol:
        pct = max(0, min(100, int(m_vol.group(1))))
        return {
            "action": "settings_apply",
            "setting": "volume",
            "value": round(pct / 100.0, 3),
            "intent_class": "ACTION",
            "requires_ack": True,
            "reply": f"Volumen de SERAPH al {pct} por ciento (independiente del navegador y del sistema operativo).",
        }
    if re.search(r"\b(?:pon|sube)\s+(?:el\s+)?volumen\s+al\s+maximo\b", q):
        return {
            "action": "settings_apply",
            "setting": "volume",
            "value": 1.0,
            "intent_class": "ACTION",
            "requires_ack": True,
            "reply": "Volumen de SERAPH al cien por ciento (el volumen del navegador y del sistema operativo no se modifican).",
        }

    # 5. Abrir módulo concreto del laboratorio (respetando Simulación vs Simulación 3D sin desviar a Diferencial)
    m_mod = re.search(
        r"^(?:abre|abrir|ve\s+a|ir\s+a|muestra(?:me)?|entra\s+a)\s+(?:el\s+|la\s+)?"
        r"(?:modulo\s+(?:de\s+)?)?(simulacion\s+3d|laboratorio\s+3d|simulacion|cad\s+studio|cad|math\s+studio|"
        r"calculo\s+multivariable|multivariable|calculo\s+diferencial|diferencial|fluidos|astronomia|observatorio|robotica)$",
        q,
    )
    if m_mod:
        mod = settings_controller.normalize_module(m_mod.group(1))
        return {
            "action": "open_lab_module",
            "module": mod,
            "intent_class": "ACTION",
            "requires_ack": True,
            "reply": f"Abriendo {m_mod.group(1)}.",
        }

    # 6. Consultar tareas activas o estado real de sensores
    if re.search(r"\b(?:que\s+tareas\s+(?:estan\s+activas|tienes\s+activas|hay\s+activas)|estado\s+de\s+(?:las\s+tareas|los\s+sensores)|como\s+estan\s+los\s+sensores)\b", q):
        return {
            "action": "settings_query_status",
            "intent_class": "SHORT_ANSWER",
            "requires_ack": False,
            "reply": "",
        }

    return None


def register_settings_tools(registry: Any, ToolSpec: Any) -> None:
    """Registra las herramientas autorizadas del SettingsController en ToolRegistry."""

    async def h_set_camera(args: dict[str, Any], ctx: dict[str, Any]) -> dict[str, Any]:
        enabled = bool(args.get("enabled", True))
        return {
            "ok": True,
            "summary": "Solicitud de activación de cámara enviada (sujeta a permiso real del navegador)." if enabled else "Cámara apagada (confirmación solicitada).",
            "data": {"setting": "camera", "enabled": enabled},
            "ui_events": [{"action": "settings_apply", "setting": "camera", "value": enabled, "require_ack": True}],
        }

    async def h_set_microphone(args: dict[str, Any], ctx: dict[str, Any]) -> dict[str, Any]:
        enabled = bool(args.get("enabled", True))
        return {
            "ok": True,
            "summary": "Micrófono activado." if enabled else "Micrófono desactivado.",
            "data": {"setting": "mic", "enabled": enabled},
            "ui_events": [{"action": "settings_apply", "setting": "mic", "value": enabled, "require_ack": True}],
        }

    async def h_set_animations(args: dict[str, Any], ctx: dict[str, Any]) -> dict[str, Any]:
        paused = bool(args.get("paused", False))
        return {
            "ok": True,
            "summary": "Animaciones pausadas." if paused else "Animaciones reanudadas.",
            "data": {"setting": "animations", "paused": paused},
            "ui_events": [{"action": "settings_apply", "setting": "animations", "paused": paused, "require_ack": True}],
        }

    async def h_set_gestures(args: dict[str, Any], ctx: dict[str, Any]) -> dict[str, Any]:
        enabled = bool(args.get("enabled", True))
        return {
            "ok": True,
            "summary": "Control gestual 3D activado." if enabled else "Control gestual 3D desactivado.",
            "data": {"setting": "gestures", "enabled": enabled},
            "ui_events": [{"action": "settings_apply", "setting": "gestures", "value": enabled, "require_ack": True}],
        }

    async def h_set_gesture_params(args: dict[str, Any], ctx: dict[str, Any]) -> dict[str, Any]:
        params = settings_controller.clamp_gesture_params(
            sensitivity=args.get("sensitivity"),
            smoothing=args.get("smoothing"),
            deadzone=args.get("deadzone"),
        )
        if not params:
            return {"ok": False, "summary": "Indica sensibilidad, suavizado o zona muerta a ajustar.", "ui_events": []}
        desc = ", ".join(f"{k}={v:g}" for k, v in params.items())
        return {
            "ok": True,
            "summary": f"Parámetros gestuales actualizados ({desc}).",
            "data": {"setting": "gesture_params", "params": params},
            "ui_events": [{"action": "settings_apply", "setting": "gesture_params", "value": params, "require_ack": True}],
        }

    async def h_set_volume(args: dict[str, Any], ctx: dict[str, Any]) -> dict[str, Any]:
        muted = args.get("muted")
        if muted is True:
            session = ctx.get("session")
            if session is not None:
                session._audio_output_muted = True
            return {
                "ok": True,
                "summary": "Audio silenciado.",
                "data": {"setting": "volume", "muted": True},
                "ui_events": [{"action": "settings_apply", "setting": "volume", "value": 0.0, "muted": True, "require_ack": True}],
            }
        vol = settings_controller.normalize_volume(volume=args.get("volume"), percent=args.get("percent"))
        pct = int(round(vol * 100))
        return {
            "ok": True,
            "summary": f"Solicitud enviada para ajustar el volumen interno de SERAPH al {pct}% (no modifica el volumen del navegador ni del sistema operativo; sujeto a confirmación de la interfaz).",
            "data": {"setting": "volume", "volume": vol, "percent": pct, "scope": "seraph_app"},
            "ui_events": [{"action": "settings_apply", "setting": "volume", "value": vol, "muted": False, "require_ack": True}],
        }

    async def h_set_conference_mode(args: dict[str, Any], ctx: dict[str, Any]) -> dict[str, Any]:
        enabled = bool(args.get("enabled", True))
        silent_work = bool(args.get("silent_work", False))
        session = ctx.get("session")
        conf = {}
        if session is not None and hasattr(session, "conference"):
            conf = session.conference.configure(enabled=enabled, silent_work=silent_work)
        return {
            "ok": True,
            "summary": "Modo conferencia activado." if enabled else "Modo conferencia desactivado.",
            "data": {"conference": conf},
            "ui_events": [{"action": "settings_apply", "setting": "conference_mode", "value": conf or {"enabled": enabled, "silent_work": silent_work}, "require_ack": True}],
        }

    async def h_set_silent_listening(args: dict[str, Any], ctx: dict[str, Any]) -> dict[str, Any]:
        enabled = bool(args.get("enabled", True))
        session = ctx.get("session")
        conf = {}
        if session is not None and hasattr(session, "conference"):
            conf = session.conference.configure(silent_listening=enabled)
        return {
            "ok": True,
            "summary": "Escucha silenciosa activada: permaneceré callado hasta que vuelvas a dirigirte a mí." if enabled else "Escucha silenciosa desactivada: volvemos a conversación normal.",
            "data": {"silent_listening": enabled, "conference": conf},
            "ui_events": [{"action": "settings_apply", "setting": "silent_listening", "value": enabled, "conference": conf, "require_ack": True}],
        }

    async def h_set_teaching_mode(args: dict[str, Any], ctx: dict[str, Any]) -> dict[str, Any]:
        enabled = bool(args.get("enabled", True))
        session = ctx.get("session")
        if session is not None:
            session.teaching_mode = enabled
        return {
            "ok": True,
            "summary": "Modo docente activado." if enabled else "Modo docente desactivado.",
            "data": {"teaching_mode": enabled},
            "ui_events": [{"action": "teaching_mode", "enabled": enabled}],
        }

    async def h_open_module(args: dict[str, Any], ctx: dict[str, Any]) -> dict[str, Any]:
        mod = settings_controller.normalize_module(str(args.get("module") or "sim3d"))
        return {
            "ok": True,
            "summary": f"Abriendo el módulo «{mod}» en el Laboratorio.",
            "data": {"module": mod},
            "ui_events": [{"action": "open_lab_module", "module": mod, "open_lab": True, "require_ack": True}],
        }

    async def h_get_runtime_status(args: dict[str, Any], ctx: dict[str, Any]) -> dict[str, Any]:
        st = settings_controller.runtime_status(ctx)
        s = st["sensors"]
        t = st["tasks"]
        m = st["modes"]
        cam_txt = "activa" if s["camera_active"] else "apagada"
        gest_txt = "activos" if s["gestures_enabled"] else "inactivos"
        sil_txt = " · escucha silenciosa activa" if m["silent_listening"] else ""
        return {
            "ok": True,
            "summary": f"Cámara {cam_txt}, gestos 3D {gest_txt}, tareas activas: {t['active_count']}{sil_txt}.",
            "data": st,
            "ui_events": [],
        }

    specs = [
        ToolSpec("settings.set_camera", "Activa o desactiva la cámara del usuario respetando permisos reales del navegador.", "reversible",
                 {"type": "object", "properties": {"enabled": {"type": "boolean"}}, "required": ["enabled"]}, h_set_camera, family="settings"),
        ToolSpec("settings.set_gestures", "Activa o desactiva el control gestual 3D.", "reversible",
                 {"type": "object", "properties": {"enabled": {"type": "boolean"}}, "required": ["enabled"]}, h_set_gestures, family="settings"),
        ToolSpec("settings.set_gesture_params", "Ajusta sensibilidad (0.3-2.5), suavizado (0.1-1.0) y zona muerta (0.005-0.04) del control gestual 3D.", "reversible",
                 {"type": "object", "properties": {"sensitivity": {"type": "number"}, "smoothing": {"type": "number"}, "deadzone": {"type": "number"}}}, h_set_gesture_params, family="settings"),
        ToolSpec("settings.set_volume", "Ajusta el volumen de audio (0-1 o porcentaje 0-100) o silencia la voz.", "reversible",
                 {"type": "object", "properties": {"volume": {"type": "number"}, "percent": {"type": "number"}, "muted": {"type": "boolean"}}}, h_set_volume, family="settings"),
        ToolSpec("settings.set_conference_mode", "Activa o desactiva el modo CONFERENCE.", "reversible",
                 {"type": "object", "properties": {"enabled": {"type": "boolean"}, "silent_work": {"type": "boolean"}}, "required": ["enabled"]}, h_set_conference_mode, family="settings"),
        ToolSpec("settings.set_silent_listening", "Activa o desactiva el modo persistente SILENT_LISTENING (permanecer callado hasta ser invocado explícitamente).", "reversible",
                 {"type": "object", "properties": {"enabled": {"type": "boolean"}}, "required": ["enabled"]}, h_set_silent_listening, family="settings"),
        ToolSpec("settings.set_teaching_mode", "Activa o desactiva el modo docente.", "reversible",
                 {"type": "object", "properties": {"enabled": {"type": "boolean"}}, "required": ["enabled"]}, h_set_teaching_mode, family="settings"),
        ToolSpec("settings.set_microphone", "Activa o desactiva la captura de micrófono respetando permisos reales del navegador.", "reversible",
                 {"type": "object", "properties": {"enabled": {"type": "boolean"}}, "required": ["enabled"]}, h_set_microphone, family="settings"),
        ToolSpec("settings.set_animations", "Pausa o reanuda las animaciones activas en 3D y Math Studio.", "reversible",
                 {"type": "object", "properties": {"paused": {"type": "boolean"}}, "required": ["paused"]}, h_set_animations, family="settings"),
        ToolSpec("settings.open_module", "Abre un módulo específico del laboratorio (diferencial, multivariable, math_studio, sim3d, cad, sim, fluids, astro).", "reversible",
                 {"type": "object", "properties": {"module": {"type": "string"}}, "required": ["module"]}, h_open_module, family="settings"),
        ToolSpec("settings.get_runtime_status", "Consulta el estado real de sensores, cámara, gestos, tareas activas y modos de escucha.", "reversible",
                 {"type": "object", "properties": {}}, h_get_runtime_status, family="settings"),
    ]
    for s in specs:
        registry.register(s)
