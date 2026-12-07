"""Registro dinámico de capacidades reales de SERAPH (CapabilityRegistry · Sección 1).

Almacena y expone en tiempo real al LLM y al frontend el estado VERÍDICO de:
- Cámara disponible, activa, resolución, último fotograma recibido y su antigüedad.
- Seguimiento de manos disponible (MediaPipe Hand Landmarker local) y si los gestos/Reflex están habilitados.
- Modelo multimodal disponible (Gemini Vision).
- Motor matemático (SymPy + SERAPH Math Studio) y herramientas astronómicas (Aladin Lite v3.9.4).
- Estado del renderizador 3D y estado de voz (proveedor TTS, STT, tiempo de silencio).

Impide que SERAPH niegue falsamente tener cámara o percepción gestual cuando existen,
y también impide que afirme ver imágenes cuando la cámara no está autorizada o activa.
"""
from __future__ import annotations

import os
import platform
import time
from typing import Any

from .. import config
from ..tts_manager import tts_manager
from .llm_adapter import cognitive_router
from .math_studio import math_scene_registry
from .manim_runner import manim_runner


_SERVICE_HEALTH: dict[str, dict[str, Any]] = {
    "simbad_tap": {"status": "available", "detail": "Harvard CfA / CDS SIMBAD TAP", "updated_at": 0.0},
    "vizier_atnf": {"status": "available", "detail": "Harvard CfA / CDS VizieR", "updated_at": 0.0},
    "mast_stsci": {"status": "available", "detail": "STScI MAST (JWST/HST)", "updated_at": 0.0},
    "irsa_spherex": {"status": "available", "detail": "NASA/IPAC IRSA SIA2/TAP (SPHEREx)", "updated_at": 0.0},
    "gaia_dr3": {"status": "available", "detail": "ESA Gaia DR3 TAP", "updated_at": 0.0},
    "exoplanet_archive": {"status": "available", "detail": "NASA Exoplanet Archive", "updated_at": 0.0},
    "jpl_horizons": {"status": "available", "detail": "NASA/JPL Horizons", "updated_at": 0.0},
}

_STATIC_LIB_CACHE: dict[str, bool] | None = None
_KRONOX_ASSET_CACHE: tuple[float, dict[str, Any]] | None = None


class CapabilityRegistry:
    """Registro vivo de sensores y subsistemas sincronizado con el navegador y el backend."""

    def __init__(self):
        self._sensor_state: dict[str, Any] = {
            "camera_available": False,
            "camera_active": False,
            "camera_device_label": "",
            "camera_width": 0,
            "camera_height": 0,
            "camera_error": "",
            "camera_authorized": False,
            "last_frame_at": 0.0,
            "last_frame_source": "",
            "hand_tracking_available": True,   # MediaPipe Hand Landmarker 1.3.0 local en vendor/mediapipe
            "gestures_enabled": False,
            "reflex_enabled": False,
            "gesture_fsm_state": "DISABLED",
            "gesture_ui_status": "Cámara desconectada",
            "gesture_delegate": "GPU",
            "renderer_3d_state": "idle",       # idle | active | suspended
            "updated_at": 0.0,
        }

    def update_sensor_state(self, updates: dict[str, Any] | None) -> dict[str, Any]:
        if not isinstance(updates, dict):
            return self.sensor_snapshot()
        allowed = set(self._sensor_state.keys()) - {"updated_at"}
        for k, v in updates.items():
            if k in allowed and v is not None:
                self._sensor_state[k] = v
        self._sensor_state["updated_at"] = time.time()
        return self.sensor_snapshot()

    def mark_frame_received(self, *, source: str = "webcam", width: int = 0, height: int = 0) -> None:
        now = time.time()
        self._sensor_state["last_frame_at"] = now
        self._sensor_state["last_frame_source"] = source
        if width > 0:
            self._sensor_state["camera_width"] = int(width)
        if height > 0:
            self._sensor_state["camera_height"] = int(height)
        if source == "webcam":
            self._sensor_state["camera_active"] = True
            self._sensor_state["camera_available"] = True
            self._sensor_state["camera_authorized"] = True
        self._sensor_state["updated_at"] = now

    def sensor_snapshot(self, session: Any = None) -> dict[str, Any]:
        # Combinar estado global con estado específico de la sesión si existe
        base = dict(self._sensor_state)
        sess_state = getattr(session, "sensor_state", None) if session is not None else None
        if isinstance(sess_state, dict):
            for k, v in sess_state.items():
                if v is not None:
                    base[k] = v
        last_ts = float(base.get("last_frame_at") or 0.0)
        age_s = round(max(0.0, time.time() - last_ts), 2) if last_ts > 0 else None
        base["last_frame_age_s"] = age_s
        return base


capability_registry = CapabilityRegistry()


def report_service_status(service_id: str, ok: bool, detail: str = "") -> None:
    """Actualiza el estado operativo real de un servicio científico externo."""
    _SERVICE_HEALTH[service_id] = {
        "status": "available" if ok else "temporarily_unavailable",
        "detail": detail or _SERVICE_HEALTH.get(service_id, {}).get("detail", service_id),
        "updated_at": time.time(),
    }


def _check_scientific_libs() -> dict[str, bool]:
    """Verifica disponibilidad de librerías científicas con find_spec (< 1 ms, sin importar torch/astropy/sympy en frío)."""
    import importlib.util

    global _STATIC_LIB_CACHE
    if _STATIC_LIB_CACHE is not None:
        return _STATIC_LIB_CACHE
    libs: dict[str, bool] = {}
    for mod in ("numpy", "sympy", "astropy", "pint", "scipy", "onnxruntime", "torch", "vosk"):
        try:
            libs[mod] = importlib.util.find_spec(mod) is not None
        except Exception:
            libs[mod] = False
    _STATIC_LIB_CACHE = libs
    return libs


def _cached_kronox_assets() -> dict[str, Any]:
    global _KRONOX_ASSET_CACHE
    now = time.time()
    if _KRONOX_ASSET_CACHE is not None and (now - _KRONOX_ASSET_CACHE[0]) < 120.0:
        return _KRONOX_ASSET_CACHE[1]
    try:
        from .kronox_science import discover_kronox_assets
        assets = discover_kronox_assets()
    except Exception as exc:
        assets = {"ok": False, "error": str(exc)}
    _KRONOX_ASSET_CACHE = (now, assets)
    return assets


def get_capability_snapshot(session: Any = None, tool_registry: Any = None) -> dict[str, Any]:
    """Construye la fotografía estructurada y verificable de capacidades actuales de SERAPH."""
    libs = _check_scientific_libs()
    kronox = _cached_kronox_assets()
    cog = cognitive_router.status_snapshot(profile=getattr(session, "profile", None) if session else None)
    sensors = capability_registry.sensor_snapshot(session=session)
    math_cat = math_scene_registry.list_catalog()

    tools_by_family: dict[str, list[str]] = {}
    unavailable_tools: list[str] = []
    if tool_registry is not None and hasattr(tool_registry, "_tools"):
        for t in tool_registry._tools.values():
            if t.available:
                tools_by_family.setdefault(t.family, []).append(t.name)
            else:
                unavailable_tools.append(t.name)

    astro_vp = getattr(session, "astro_viewport_state", None) if session else None
    obs_status = {
        "aladin_lite_integrated": True,
        "aladin_version": "3.9.4",
        "view_active": bool(astro_vp and astro_vp.get("view_active")),
        "has_saved_viewport": bool(astro_vp and astro_vp.get("center")),
        "center": (astro_vp or {}).get("center"),
        "base_survey": (astro_vp or {}).get("base_survey") or "P/DSS2/color",
        "science_layer": (astro_vp or {}).get("science_layer") or {"active": False, "status": "none"},
        "selection": (astro_vp or {}).get("selection"),
        "pointer": (astro_vp or {}).get("pointer"),
        "kronox_v2_available": bool((kronox.get("bundles") or {}).get("spherex_v2_interactive", {}).get("available")),
        "kronox_temporal_available": bool((kronox.get("bundles") or {}).get("spherex_temporal_v1", {}).get("available")),
        "kronox_local_fits": int(kronox.get("local_fits_count") or 0),
    }

    fluid_st = getattr(session, "fluid_state", None) if session else None
    silence_secs = float(getattr(session, "silence_timeout_secs", 4.0) if session else 4.0)
    multimodal_ok = bool(getattr(config, "GEMINI_API_KEY", ""))

    return {
        "timestamp": time.time(),
        "sensors": {
            "camera_available": bool(sensors.get("camera_available")),
            "camera_active": bool(sensors.get("camera_active")),
            "camera_authorized": bool(sensors.get("camera_authorized")),
            "camera_device_label": sensors.get("camera_device_label") or "",
            "camera_resolution": {
                "width": int(sensors.get("camera_width") or 0),
                "height": int(sensors.get("camera_height") or 0),
            },
            "camera_error": sensors.get("camera_error") or "",
            "last_frame_at": sensors.get("last_frame_at") or 0.0,
            "last_frame_age_s": sensors.get("last_frame_age_s"),
            "hand_tracking_available": bool(sensors.get("hand_tracking_available", True)),
            "gestures_enabled": bool(sensors.get("gestures_enabled")),
            "reflex_enabled": bool(sensors.get("reflex_enabled")),
            "gesture_fsm_state": sensors.get("gesture_fsm_state") or "DISABLED",
            "gesture_ui_status": sensors.get("gesture_ui_status") or "Cámara desconectada",
            "gesture_delegate": sensors.get("gesture_delegate") or "GPU",
        },
        "multimodal_model_available": multimodal_ok,
        "math_engine": {
            "available": bool(libs.get("sympy")),
            "math_studio_implemented": math_cat["implemented_count"],
            "math_studio_total": math_cat["total"],
            "manim_available": manim_runner.status()["available"],
        },
        "renderer_3d": {
            "engine": "Three.js 0.187.0 + OrbitControls",
            "state": sensors.get("renderer_3d_state") or "idle",
        },
        "hardware": {
            "system": platform.system(),
            "machine": platform.machine(),
            "cpu_count": os.cpu_count() or 1,
            "is_arm64": "arm" in platform.machine().lower() or "aarch64" in platform.machine().lower(),
        },
        "scientific_libraries": libs,
        "cognitive": {
            "active_provider": cog.get("active_provider"),
            "active_model": cog.get("active_model"),
            "mode": cog.get("mode"),
            "gemini_configured": multimodal_ok,
            "local_configured": bool(getattr(config, "OLLAMA_URL", "") or getattr(config, "LOCAL_MODEL", "")),
        },
        "voice": {
            "active_provider": tts_manager.active_provider,
            "manual_override": tts_manager.manual_override,
            "silence_timeout_secs": silence_secs,
            "stt_provider": "gemini_audio_llm + vosk_fast_spotter",
            "fish_configured": bool(getattr(config, "FISH_API_KEY", "") or os.getenv("FISH_API_KEY")),
        },
        "observatory": obs_status,
        "fluids_lab": {
            "available": True,
            "engines": ["hydraulics_1d", "navier_stokes_2d"],
            "active_mode": (fluid_st or {}).get("mode"),
        },
        "astronomical_services": dict(_SERVICE_HEALTH),
        "tools_available_count": sum(len(v) for v in tools_by_family.values()),
        "tools_by_family": tools_by_family,
        "tools_unavailable": unavailable_tools,
    }


def build_capability_prompt_block(session: Any = None, tool_registry: Any = None) -> str:
    """Genera un bloque verídico de capacidades actuales (CapabilityRegistry) para el LLM."""
    snap = get_capability_snapshot(session=session, tool_registry=tool_registry)
    obs = snap["observatory"]
    sens = snap["sensors"]
    libs = snap["scientific_libraries"]
    avail_libs = [k for k, v in libs.items() if v]
    unavail_svcs = [k for k, v in snap["astronomical_services"].items() if v.get("status") != "available"]

    # Estado VERÍDICO de cámara y visión (Sección 1)
    if sens["camera_active"]:
        res_w = sens["camera_resolution"]["width"]
        res_h = sens["camera_resolution"]["height"]
        age = sens["last_frame_age_s"]
        age_txt = f", último fotograma analizado hace {age:.1f} s" if age is not None else ", lista para capturar bajo demanda"
        cam_line = (
            f"- Percepción visual (Cámara): ACTIVA y autorizada ({sens['camera_device_label'] or 'webcam'}, "
            f"{res_w}×{res_h}{age_txt}). Modelo multimodal Gemini Vision: {'disponible' if snap['multimodal_model_available'] else 'no configurado'}. "
            "Usa `camera.analyze_camera_frame` o `camera.capture_camera_frame` cuando te pidan observar la escena. "
            "JAMÁS digas que no tienes cámara ni que no puedes ver."
        )
    else:
        reason = sens["camera_error"] or ("apagada en espera de autorización del usuario" if sens["camera_available"] else "desconectada o sin permiso aún")
        cam_line = (
            f"- Percepción visual (Cámara): INACTIVA actualmente ({reason}), aunque la infraestructura multimodal "
            f"({'Gemini Vision listo' if snap['multimodal_model_available'] else 'sin clave multimodal'}) SÍ existe en SERAPH. "
            "NO afirmes que estás viendo imágenes ahora mismo ni niegues que SERAPH tenga soporte de cámara; "
            "consulta `camera.get_sensor_status` o indica al usuario cómo autorizar/encender la cámara en el panel Cámara."
        )

    gest_line = (
        f"- Seguimiento local de manos (SERAPH Vision / Reflex): MediaPipe Hand Landmarker local DISPONIBLE "
        f"(motor {sens['gesture_delegate']}), estado actual: gestos 3D={'ACTIVOS' if sens['gestures_enabled'] else 'desactivados'}, "
        f"Reflex={'ACTIVO' if sens['reflex_enabled'] else 'desactivado'}, FSM={sens['gesture_fsm_state']}. "
        "Puedes consultar `gesture.get_hand_tracking_state` o activar/desactivar con `gesture.enable_gestures` / `gesture.disable_gestures`. "
        "No digas que careces de seguimiento gestual; tampoco afirmes ver gestos si está desactivado."
    )

    vp_note = "listo para abrir bajo demanda"
    if obs["has_saved_viewport"]:
        c = obs["center"] or {}
        vp_note = (
            f"{'abierto y activo' if obs['view_active'] else 'con última vista guardada'} en "
            f"AR {c.get('ra_deg')}°, Dec {c.get('dec_deg')}°, relevamiento {obs['base_survey']}"
        )

    lines = [
        "\n[REGISTRO DINÁMICO DE CAPACIDADES DE SERAPH (CapabilityRegistry — fuente de verdad)]:",
        cam_line,
        gest_line,
        f"- Motor matemático y SERAPH Math Studio: SymPy activo, {snap['math_engine']['math_studio_implemented']} escenas interactivas listas "
        f"(catálogo total {snap['math_engine']['math_studio_total']} en 11 niveles), Cálculo Diferencial 60 FPS y Three.js 3D ({snap['renderer_3d']['state']}).",
        f"- Observatorio astronómico integrado: Aladin Lite v{obs['aladin_version']} ({vp_note}), MAST/JWST, IRSA/SPHEREx, Gaia DR3, SIMBAD/VizieR, JPL Horizons.",
        f"- Voz activa: {snap['voice']['active_provider']} (silencio fin de turno: {snap['voice']['silence_timeout_secs']} s) | "
        f"Motor cognitivo: {snap['cognitive']['active_provider']} ({snap['cognitive']['active_model']}) | Bibliotecas: {', '.join(avail_libs)}.",
    ]
    if unavail_svcs:
        lines.append(f"- Servicios astronómicos degradados recientemente: {', '.join(unavail_svcs)}.")
    lines.append(
        "- Regla de veracidad estricta: jamás afirmes ver algo sin imagen real recibida, jamás niegues capacidades reales registradas arriba, "
        "y jamás confirmes una acción que no hayas ejecutado con herramienta."
    )
    return "\n".join(lines)
