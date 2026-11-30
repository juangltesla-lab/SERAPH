"""Registro dinámico de capacidades reales de SERAPH (Fase 1 · Sección 4).

Informa en tiempo real al modelo y al frontend sobre:
- Herramientas disponibles, operativas, deshabilitadas o temporalmente indisponibles.
- Estado vivo del observatorio integrado (Aladin Lite v3.9.4, relevamientos, capa WCS, Kronox).
- Estado de los servicios astronómicos (SIMBAD/VizieR CfA, MAST, IRSA/SPHEREx, Gaia, Horizons).
- Estado de los motores cognitivos (Gemini + local), proveedores vocales (Fish/Google/Piper),
  paquetes científicos (SymPy, NumPy, Astropy, Pint) y hardware del equipo (PC vs ARM64 RPi5).

Previene que SERAPH afirme erróneamente «Como soy una IA no puedo abrir Aladin Lite» o
declare haber ejecutado una consulta sin confirmación real de herramienta.
"""
from __future__ import annotations

import os
import platform
import time
from typing import Any

from .. import config
from ..tts_manager import tts_manager
from .llm_adapter import cognitive_router


# Registro ligero de salud de servicios externos actualizado al ejecutarse cada consulta real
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


def report_service_status(service_id: str, ok: bool, detail: str = "") -> None:
    """Actualiza el estado operativo real de un servicio científico externo."""
    _SERVICE_HEALTH[service_id] = {
        "status": "available" if ok else "temporarily_unavailable",
        "detail": detail or _SERVICE_HEALTH.get(service_id, {}).get("detail", service_id),
        "updated_at": time.time(),
    }


def _check_scientific_libs() -> dict[str, bool]:
    global _STATIC_LIB_CACHE
    if _STATIC_LIB_CACHE is not None:
        return _STATIC_LIB_CACHE
    libs: dict[str, bool] = {}
    for mod in ("numpy", "sympy", "astropy", "pint", "scipy", "onnxruntime", "torch"):
        try:
            __import__(mod)
            libs[mod] = True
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
        "kronox_v2_available": bool((kronox.get("bundles") or {}).get("spherex_v2_interactive", {}).get("available")),
        "kronox_temporal_available": bool((kronox.get("bundles") or {}).get("spherex_temporal_v1", {}).get("available")),
        "kronox_local_fits": int(kronox.get("local_fits_count") or 0),
    }

    fluid_st = getattr(session, "fluid_state", None) if session else None

    return {
        "timestamp": time.time(),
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
            "gemini_configured": bool(getattr(config, "GEMINI_API_KEY", "")),
            "local_configured": bool(getattr(config, "OLLAMA_URL", "") or getattr(config, "LOCAL_MODEL", "")),
        },
        "voice": {
            "active_provider": tts_manager.active_provider,
            "manual_override": tts_manager.manual_override,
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
    """Genera un bloque compacto de capacidades operativas reales para inyectar en el prompt del sistema."""
    snap = get_capability_snapshot(session=session, tool_registry=tool_registry)
    obs = snap["observatory"]
    libs = snap["scientific_libraries"]
    avail_libs = [k for k, v in libs.items() if v]
    unavail_svcs = [k for k, v in snap["astronomical_services"].items() if v.get("status") != "available"]

    vp_note = "listo para abrir bajo demanda"
    if obs["has_saved_viewport"]:
        c = obs["center"] or {}
        vp_note = (
            f"{'abierto y activo' if obs['view_active'] else 'con última vista guardada'} en "
            f"AR {c.get('ra_deg')}°, Dec {c.get('dec_deg')}°, relevamiento {obs['base_survey']}"
        )

    lines = [
        "\n[REGISTRO DINÁMICO DE CAPACIDADES OPERATIVAS DE SERAPH (estado real del sistema)]:",
        f"- Observatorio digital integrado: Aladin Lite v{obs['aladin_version']} (WCS, DSS2/2MASS/AllWISE/SPHEREx) SÍ está integrado directamente en tu interfaz Lab ({vp_note}). "
        "NUNCA digas «como soy una IA no puedo abrir Aladin Lite ni mostrarte imágenes en pantalla»; en su lugar ejecuta las herramientas `astro.*` correspondientes.",
        f"- Archivos y ciencia integrados: STScI MAST (JWST/HST), NASA/IPAC IRSA (SPHEREx D1–D6, 102 canales), ESA Gaia DR3, CDS Sesame/SIMBAD/VizieR, JPL Horizons; "
        f"Mesa Kronox local ({'activa: bundle V2 64D + temporal-v1 + ' + str(obs['kronox_local_fits']) + ' FITS' if obs['kronox_v2_available'] else 'en modo IRSA en vivo'}).",
        f"- Laboratorios y cálculo real: Motor de Mecánica de Fluidos (Hidráulica 1D + Navier–Stokes 2D), Simulaciones físicas (N-cuerpos 1PN, cuántica, relatividad, RLC, control), "
        f"bibliotecas operativas: {', '.join(avail_libs)}.",
        f"- Voz activa: {snap['voice']['active_provider']} | Motor cognitivo: {snap['cognitive']['active_provider']} ({snap['cognitive']['active_model']}).",
    ]
    if unavail_svcs:
        lines.append(f"- Servicios temporalmente degradados/indisponibles en pruebas recientes: {', '.join(unavail_svcs)}.")
    lines.append(
        "- Regla de veracidad operativa: distingue estrictamente entre «voy a ejecutar», «estoy ejecutando», «se ejecutó correctamente» y «falló». "
        "JAMÁS afirmes haber consultado un catálogo, verificado un cálculo o mostrado una capa si no existe confirmación real de herramienta en este turno."
    )
    return "\n".join(lines)
