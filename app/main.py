import asyncio
import copy
import io
import json
import mimetypes
import os
import re
import time
import webbrowser

mimetypes.add_type("application/wasm", ".wasm")
mimetypes.add_type("text/javascript", ".mjs")
mimetypes.add_type("application/octet-stream", ".task")
from contextlib import asynccontextmanager
from typing import Any, Literal
from urllib.parse import urlsplit
from uuid import uuid4

import httpx
from fastapi import FastAPI, File, Form, HTTPException, Request, UploadFile, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse, JSONResponse, Response
from fastapi.staticfiles import StaticFiles
from PIL import Image, UnidentifiedImageError
from pydantic import BaseModel, Field
from starlette.middleware.trustedhost import TrustedHostMiddleware

from . import config
from .cognitive import (
    catalog_simulations,
    cognitive_router,
    compile_visualization_spec,
    compose_simulation_with_llm,
    create_simulation,
    infer_dynamic_viz_from_question,
    is_conversational_modifier,
    ring_catalog,
    update_dynamic_simulation,
)
from .cognitive.event_engine import EventEngine, SeraphEvent
from .cognitive.gestures import GestureEngine
from .cognitive.pedagogy import classify_pedagogy
from .cognitive.personality import build_persona_prompt
from .cognitive.temporal import TemporalService
from .cognitive.astronomy import (
    FUTURE_INTEGRATIONS,
    SPHEREX_DETECTORS,
    astro_cache_stats,
    build_jwst_wcs_overlay_fits,
    discover_irsa_collections,
    fetch_and_inspect_fits,
    fetch_mast_preview_jpeg,
    identify_objects_at_coordinates,
    query_exoplanets,
    query_gaia_region,
    query_horizons_vectors,
    query_irsa_observations,
    query_mast_observations,
    query_multiband_sed_vizier,
    query_vizier_catalog,
    resolve_astronomical_object,
)
from .cognitive.viz_science import render_cmd_svg, render_histogram_svg, render_spectrum_svg
from .cognitive.kronox_science import (
    analyze_kronox_region_auto,
    aperture_photometry_in_bundle,
    benchmark_kronox_autoencoder,
    build_scientific_report,
    compare_two_apertures,
    compose_spherex_rgb,
    detect_sources_in_bundle,
    discover_kronox_assets,
    extract_spherex_spectrum,
    get_spherex_cube_summary,
    inspect_local_or_uploaded_fits,
    run_e1_similarity,
    run_e2_temporal,
)
from .cognitive.web_access import inspect_public_url, web_search_external
from .cognitive.validation import audit_llm_response
from .cognitive.verbal import validate_speech_text
from .cognitive.viz_engine import enrich_simulation_math, reset_dynamic_simulation
from .cognitive.math_repr import render_mathml_batch
from .config import Fault
from .fish import probe_account, voice_status
from .maths import present
from .providers import Providers, jpeg_url
from .session import Session, _safe_represent
from .storage import Profile
from .telemetry import latency_report, log, metrics_snapshot, record, record_frontend_metrics, setup_log, timing
from .tools import tool_registry
from .tts_manager import prewarm_fast_tts_cache, tts_manager
from .cognitive.math_studio import math_scene_registry
from .cognitive.manim_runner import manim_runner
from .cognitive.capabilities import capability_registry, get_capability_snapshot
from .cognitive.scientific_scene import (
    ScientificSceneSessionStore,
    build_scene_from_prompt,
    compile_scientific_scene,
)
from .cognitive.scientific_sandbox import (
    detect_scientific_backends,
    run_with_controlled_debug,
)
from .cognitive.cad_studio import (
    CAD_EXAMPLES,
    CadSessionStore,
    build_cad_from_prompt,
    cad_engine_status,
    parse_cad_prompt,
    run_cad_worker,
)
from .neural_archive.api import router as archive_router
from .neural_archive.engine import get_neural_archive_engine


@asynccontextmanager
async def lifespan(app: FastAPI):
    setup_log(config.DATA)
    app.state.profile = Profile(config.DATA / "perfil.sqlite3")
    app.state.temporal = TemporalService(app.state.profile)
    app.state.events = EventEngine(app.state.temporal, app.state.profile)
    app.state.gestures = GestureEngine(app.state.profile)
    app.state.sci3d_store = ScientificSceneSessionStore()
    app.state.cad_store = CadSessionStore()
    try:
        app.state.neural_archive = get_neural_archive_engine(start_watcher=True)
    except Exception:
        app.state.neural_archive = None
    app.state.events.start()
    async with httpx.AsyncClient(timeout=config.TIMEOUT, trust_env=False) as http:
        app.state.providers = Providers(http)
        discover_task = asyncio.create_task(cognitive_router.discover_gemini_models(http)) if config.GEMINI_API_KEY else None
        prewarm_task = asyncio.create_task(prewarm_fast_tts_cache())

        async def _prewarm_engines():
            # Pre-calentamiento en segundo plano: elimina carga fría de Smart Turn v3 (~3.7 s) y cliente Gemini persistente
            try:
                from .cognitive.turn_detector import smart_turn_endpointer
                await asyncio.to_thread(smart_turn_endpointer._ensure_loaded)
            except Exception:
                pass
            if config.GEMINI_API_KEY:
                try:
                    cognitive_router._get_gemini_client()
                except Exception:
                    pass
            # Precalentar worker matemático Node.js oculto y caché vectorial caliente de Neural Archive (V3 · Sec. 11 y 14)
            try:
                from .cognitive.math_repr import prewarm_math_worker
                await asyncio.to_thread(prewarm_math_worker)
            except Exception:
                pass
            try:
                if app.state.neural_archive is not None and hasattr(app.state.neural_archive, "embeddings"):
                    await asyncio.to_thread(app.state.neural_archive.embeddings.warmup_hot_cache)
            except Exception:
                pass

        warmup_engines_task = asyncio.create_task(_prewarm_engines())
        if os.environ.get("SERAPH_ABRIR") == "1":
            asyncio.get_running_loop().call_later(0.5, webbrowser.open, f"http://127.0.0.1:{config.PORT}")
        try:
            yield
        finally:
            await app.state.events.stop()
            try:
                if getattr(app.state, "neural_archive", None) is not None:
                    app.state.neural_archive.stop_watcher()
            except Exception:
                pass
            try:
                from .cognitive.cad_studio import _cad_worker_pool
                _cad_worker_pool.stop()
            except Exception:
                pass
            for bg_t in (discover_task, prewarm_task, warmup_engines_task):
                if bg_t and not bg_t.done():
                    bg_t.cancel()
            for handler in list(log.handlers):
                log.removeHandler(handler)
                handler.close()


app = FastAPI(title="SERAPH", docs_url=None, redoc_url=None, lifespan=lifespan)
app.add_middleware(TrustedHostMiddleware, allowed_hosts=["localhost", "127.0.0.1"])
app.include_router(archive_router)
static = config.ROOT / "app/static"
app.mount("/static", StaticFiles(directory=static), name="static")


def same_origin(headers):
    origin = headers.get("origin")
    if origin is None:
        return True
    parsed = urlsplit(origin)
    return parsed.scheme in {"http", "https"} and parsed.netloc == headers.get("host")


@app.middleware("http")
async def local_browser(request: Request, call_next):
    origin = request.headers.get("origin")
    is_archive_obsidian = request.url.path.startswith("/api/archive/") and (
        origin is None
        or origin in {"app://obsidian.md", "app://obsidian.md/", "capacitor://localhost", "null", ""}
        or str(origin).startswith("app://obsidian.md")
    )
    if is_archive_obsidian and request.method == "OPTIONS":
        return Response(
            status_code=204,
            headers={
                "Access-Control-Allow-Origin": origin if origin and origin != "null" else "app://obsidian.md",
                "Access-Control-Allow-Methods": "GET, POST, PATCH, DELETE, OPTIONS",
                "Access-Control-Allow-Headers": "Content-Type, Authorization, X-Seraph-Archive-Token",
                "Access-Control-Max-Age": "600",
            },
        )
    if request.method not in {"GET", "HEAD"} and not same_origin(request.headers) and not is_archive_obsidian:
        return JSONResponse({"detail": "Origen no permitido."}, status_code=403)
    size = request.headers.get("content-length", "0")
    if not size.isdigit() or int(size) > 16_000_000:
        return JSONResponse({"detail": "Solicitud demasiado grande (límite 16 MB)."}, status_code=413)
    response = await call_next(request)
    if is_archive_obsidian and origin:
        response.headers["Access-Control-Allow-Origin"] = origin if origin != "null" else "app://obsidian.md"
        response.headers["Vary"] = "Origin"
    response.headers["X-Content-Type-Options"] = "nosniff"
    response.headers["Referrer-Policy"] = "no-referrer"
    response.headers["Cache-Control"] = "no-store"
    if request.url.path == "/geogebra-3d":
        response.headers["Content-Security-Policy"] = (
            "default-src 'self' https://www.geogebra.org https://cdn.geogebra.org; "
            "script-src 'self' 'unsafe-inline' 'unsafe-eval' 'wasm-unsafe-eval' https://www.geogebra.org https://cdn.geogebra.org; "
            "style-src 'self' 'unsafe-inline' https://www.geogebra.org https://cdn.geogebra.org; "
            "img-src 'self' blob: data: https://www.geogebra.org https://cdn.geogebra.org; "
            "connect-src 'self' blob: data: https://www.geogebra.org https://cdn.geogebra.org; "
            "worker-src 'self' blob: https://www.geogebra.org https://cdn.geogebra.org; "
            "object-src 'none'; frame-ancestors 'self'; base-uri 'none'"
        )
    else:
        response.headers["Content-Security-Policy"] = (
            "default-src 'self'; "
            "script-src 'self' 'wasm-unsafe-eval'; "
            "style-src 'self' 'unsafe-inline'; "
            "img-src 'self' blob: data: https://*.cds.unistra.fr https://cds.unistra.fr https://alasky.cds.unistra.fr https://alaskybis.cds.unistra.fr https://irsa.ipac.caltech.edu https://hips.astron.nl; "
            "media-src 'self' blob:; "
            "worker-src 'self' blob:; "
            "connect-src 'self' data: blob: ws://127.0.0.1:* ws://localhost:* https://*.cds.unistra.fr https://cds.unistra.fr https://alasky.cds.unistra.fr https://alaskybis.cds.unistra.fr https://irsa.ipac.caltech.edu https://hips.astron.nl; "
            "frame-src https: http:; "
            "object-src 'none'; frame-ancestors 'none'; base-uri 'none'"
        )
    return response


@app.get("/")
async def index():
    return FileResponse(static / "index.html")


@app.get("/hologram")
async def hologram_output():
    return FileResponse(static / "hologram.html")


@app.get("/geogebra-3d")
async def geogebra_3d_poc():
    return FileResponse(static / "geogebra_3d.html")


@app.get("/api/status")
async def status(request: Request):
    voice = voice_status()
    services = {}
    for name, service in (("chat", config.CHAT), ("vision", config.VISION), ("stt", config.STT), ("tts", config.TTS)):
        host = urlsplit(service.url).hostname
        network = "En este PC" if service.kind in {"local", "windows", "vosk"} or host in {"localhost", "127.0.0.1", "::1"} else "Red del proveedor"
        if service.kind == "fish" or (service.kind == "compatible" and host == "api.openai.com"):
            network = "Internet"
        services[name] = {
            "model": service.model if service.kind in {"local", "compatible", "fish"} else service.kind,
            "network": network,
        }
    cog = cognitive_router.status_snapshot(profile=request.app.state.profile)
    return {
        "chat": config.CHAT.kind,
        "vision": config.VISION.kind,
        "stt": config.STT.kind,
        "tts": config.TTS.kind,
        "tts_active": tts_manager.active_provider,
        "tts_override": tts_manager.manual_override,
        "cognitive": cog,
        "camera_edge": config.CAMERA_EDGE,
        "voice": voice,
        "services": services,
        "rings": ring_catalog(),
        "rings_count": request.app.state.profile.read_appearance_config().get("ring_count", config.RINGS_COUNT),
        "graphics_profile": config.GRAPHICS_PROFILE,
        "appearance": request.app.state.profile.read_appearance_config(),
        "personality": request.app.state.profile.read_personality_config(),
        "time": request.app.state.temporal.now() if hasattr(request.app.state, "temporal") else {},
        "gestures": request.app.state.gestures.hardware_status() if hasattr(request.app.state, "gestures") else {"status": "hardware_pending"},
        "features": {
            "vision": config.ENABLE_VISION,
            "voice_input": config.ENABLE_VOICE_INPUT,
            "cas": config.ENABLE_CAS,
            "tts_fallback": config.TTS_FALLBACK,
            "gemini": bool(config.GEMINI_API_KEY),
            "tools": True,
            "simulations": True,
        },
    }


@app.get("/api/capabilities")
async def capabilities_endpoint():
    """Devuelve el registro dinámico de capacidades operativas reales de SERAPH."""
    from .cognitive.capabilities import get_capability_snapshot
    return get_capability_snapshot(session=None, tool_registry=tool_registry)


@app.get("/api/voice/probe")
async def voice_probe(request: Request, synthesize: bool = False):
    try:
        return await probe_account(request.app.state.providers.http, synthesize=synthesize)
    except Fault as exc:
        raise HTTPException(getattr(exc, "provider_status", None) or 502, str(exc)) from exc


@app.get("/api/boot-status")
async def boot_status(request: Request):
    """Devuelve el estado REAL de inicialización de los subsistemas para la pantalla de arranque."""
    mem_ok = True
    try:
        await asyncio.to_thread(request.app.state.profile.read)
    except Exception:
        mem_ok = False

    local_h = await cognitive_router.local_health(request.app.state.providers.http)
    gemini_cfg = bool(config.GEMINI_API_KEY)
    cog_snap = cognitive_router.status_snapshot(profile=request.app.state.profile)

    llm_ok = gemini_cfg or local_h.get("available", False)
    if gemini_cfg and local_h.get("available"):
        llm_detail = f"Gemini ({cog_snap['gemini']['fast_model']}) + Local listo"
    elif gemini_cfg:
        llm_detail = f"Gemini ({cog_snap['gemini']['fast_model']}) · local inactivo"
    elif local_h.get("available"):
        llm_detail = f"Núcleo local ({local_h.get('model')}) listo"
    else:
        llm_detail = "Sin motor LLM conectado (CAS científico activo)"

    tts_diag = await tts_manager.diagnose_all(request.app.state.providers.http, check_network=False)
    providers_map = tts_diag.get("providers") or {}
    piper_ready = bool((providers_map.get("piper") or {}).get("available"))
    fish_ready = bool((providers_map.get("fish") or {}).get("configured"))
    stt_ready = config.STT.kind != "vosk" or (config.VOSK_PATH / "am/final.mdl").is_file()

    subsystems = [
        {"id": "core", "label": "Núcleo cognitivo SERAPH", "ready": True, "detail": "9 capas + 47 herramientas"},
        {"id": "llm", "label": "Motor híbrido (Gemini + Local)", "ready": llm_ok, "detail": llm_detail},
        {"id": "cas", "label": "Validación SymPy · NumPy · Pint", "ready": config.ENABLE_CAS, "detail": "Operativo" if config.ENABLE_CAS else "Desactivado"},
        {"id": "memory", "label": "Memoria persistente SQLite", "ready": mem_ok, "detail": "Conectada" if mem_ok else "Error de lectura"},
        {"id": "voice", "label": "Sistema redundante de voz", "ready": fish_ready or piper_ready, "detail": "Fish Audio + Piper offline" if (fish_ready and piper_ready) else ("Piper offline" if piper_ready else "Fish Audio")},
        {"id": "stt", "label": "Reconocimiento de voz", "ready": stt_ready, "detail": "Vosk local" if (stt_ready and config.STT.kind == "vosk") else ("API STT" if stt_ready else "Modelo Vosk ausente")},
    ]
    return {
        "ready": True,
        "subsystems": subsystems,
        "cognitive": cog_snap,
        "voice_active": tts_diag.get("active_provider", "piper"),
        "voice_greeting_available": fish_ready or piper_ready,
    }


# ==============================================================================
# MOTOR COGNITIVO HÍBRIDO (GEMINI API + RESPLADO LOCAL) Y DIAGNÓSTICO COMPLETO
# ==============================================================================

@app.get("/api/ai/status")
async def ai_status(request: Request, discover: bool = False):
    if discover:
        await cognitive_router.discover_gemini_models(request.app.state.providers.http, force=False)
    snap = cognitive_router.status_snapshot(profile=request.app.state.profile)
    snap["local_health"] = await cognitive_router.local_health(request.app.state.providers.http)
    return snap


class AIModeRequest(BaseModel):
    mode: Literal["auto", "local", "gemini", "advanced"]


@app.put("/api/ai/mode")
async def set_ai_mode(body: AIModeRequest, request: Request):
    try:
        cognitive_router.set_mode(body.mode)
        return cognitive_router.status_snapshot(profile=request.app.state.profile)
    except Fault as exc:
        raise HTTPException(422, str(exc)) from exc


class AIModelsRequest(BaseModel):
    fast_model: str | None = Field(default=None, max_length=120)
    advanced_model: str | None = Field(default=None, max_length=120)


@app.put("/api/ai/models")
async def set_ai_models(body: AIModelsRequest, request: Request):
    cognitive_router.set_models(fast_model=body.fast_model, advanced_model=body.advanced_model)
    return cognitive_router.status_snapshot(profile=request.app.state.profile)


class AIPrivacyRequest(BaseModel):
    privacy_send_profile: bool


@app.put("/api/ai/privacy")
async def set_ai_privacy(body: AIPrivacyRequest, request: Request):
    cognitive_router.privacy_send_profile = body.privacy_send_profile
    return cognitive_router.status_snapshot(profile=request.app.state.profile)


@app.post("/api/ai/probe")
async def ai_probe(request: Request):
    """Comprueba la conectividad real con Gemini, descubre modelos y mide latencia."""
    t0 = time.perf_counter()
    if not config.GEMINI_API_KEY:
        return {"ok": False, "detail": "GEMINI_API_KEY no configurada en .env.", "models": [], "latency_ms": 0.0}
    models = await cognitive_router.discover_gemini_models(request.app.state.providers.http, force=True)
    latency_ms = round((time.perf_counter() - t0) * 1000, 1)
    if models:
        cognitive_router.reset_circuit()
        return {
            "ok": True,
            "detail": f"Gemini conectado ({len(models)} modelos disponibles).",
            "models": models,
            "fast_model": cognitive_router.fast_model,
            "advanced_model": cognitive_router.advanced_model,
            "latency_ms": latency_ms,
        }
    return {
        "ok": False,
        "detail": "No se pudo consultar el catálogo de modelos de Gemini. Verificá conexión o clave.",
        "models": [],
        "latency_ms": latency_ms,
    }


@app.get("/api/diagnostics/full")
async def full_diagnostics(request: Request, network: bool = False):
    cog = cognitive_router.status_snapshot(profile=request.app.state.profile)
    local_h = await cognitive_router.local_health(request.app.state.providers.http)
    tts_d = await tts_manager.diagnose_all(request.app.state.providers.http, check_network=network)
    metrics = metrics_snapshot()
    actions = await asyncio.to_thread(request.app.state.profile.list_action_log, 25)
    return {
        "cognitive": cog,
        "local_health": local_h,
        "tts": tts_d,
        "metrics": metrics,
        "recent_actions": actions,
    }


# ==============================================================================
# VOZ / TTS (DIAGNÓSTICO NULL-SAFE + MUESTRA + OVERRIDE DE PROVEEDOR)
# ==============================================================================

@app.get("/api/tts/diagnostics")
async def tts_diagnostics(request: Request, network: bool = True):
    return await tts_manager.diagnose_all(request.app.state.providers.http, check_network=network)


class TTSSampleRequest(BaseModel):
    provider: Literal["edge", "fish", "gemini", "google", "openai", "piper", "local"] = "edge"
    voice: str = Field(default="", max_length=80)
    text: str = Field(
        default="Hola, soy SERAPH. Esta es mi prueba de voz en español: consonantes claras, volumen estable y pausas breves. La nebulosa del Corazón también se conoce como I C, mil ochocientos cinco, con temperaturas de menos cinco grados Celsius.",
        min_length=1,
        max_length=320,
    )


@app.post("/api/tts/sample")
async def tts_sample(body: TTSSampleRequest, request: Request):
    try:
        return await tts_manager.synthesize_sample(
            request.app.state.providers,
            provider=body.provider,
            voice=body.voice,
            text=body.text,
        )
    except Fault as exc:
        raise HTTPException(
            getattr(exc, "provider_status", None) or 502,
            {"phase": "synthesis", "provider": body.provider, "detail": str(exc)},
        ) from exc


class TTSVoicePreference(BaseModel):
    google_voice: str | None = Field(default=None, min_length=3, max_length=80)
    edge_voice: str | None = Field(default=None, min_length=3, max_length=80)


@app.put("/api/tts/voice")
async def set_tts_voice(body: TTSVoicePreference):
    if body.edge_voice:
        allowed_edge = {v["id"] for v in config.EDGE_TTS_VOICES}
        if body.edge_voice not in allowed_edge:
            raise HTTPException(422, "Voz neuronal en español no reconocida.")
        tts_manager.preferred_edge_voice = body.edge_voice
    if body.google_voice:
        allowed = {v["id"] for v in config.GOOGLE_TTS_VOICES}
        if body.google_voice not in allowed:
            raise HTTPException(422, "Voz de Google Cloud TTS no reconocida.")
        tts_manager.preferred_google_voice = body.google_voice
    return {
        "edge_voice": tts_manager.preferred_edge_voice,
        "google_voice": tts_manager.preferred_google_voice,
    }


class TTSProviderPreference(BaseModel):
    provider: Literal["auto", "edge", "fish", "gemini", "google", "openai", "piper", "local"] = "auto"


@app.put("/api/tts/provider")
async def set_tts_provider(body: TTSProviderPreference):
    chosen = tts_manager.set_provider_override(body.provider)
    return {"provider": chosen, "manual_override": tts_manager.manual_override}


# ==============================================================================
# REGISTRO DE HERRAMIENTAS AUTÓNOMAS Y AUDITORÍA
# ==============================================================================

@app.get("/api/tools")
async def list_tools():
    return {"tools": tool_registry.list_tools()}


class ToolExecuteRequest(BaseModel):
    name: str = Field(min_length=2, max_length=80)
    args: dict[str, Any] = Field(default_factory=dict)
    execution_id: str | None = Field(default=None, max_length=64)
    confirmed: bool = False


@app.post("/api/tools/execute")
async def execute_tool(body: ToolExecuteRequest, request: Request):
    ctx = {"profile": request.app.state.profile, "providers": request.app.state.providers, "session": None}
    return await tool_registry.execute(
        body.name,
        body.args,
        ctx,
        execution_id=body.execution_id,
        confirmed=body.confirmed,
    )


@app.get("/api/tools/log")
async def tool_action_log(request: Request, limit: int = 40):
    return {"actions": await asyncio.to_thread(request.app.state.profile.list_action_log, min(limit, 100))}


# ==============================================================================
# CONVERSACIONES, TARJETAS, SIMULACIONES, PAPELERA Y PERFIL ESTRUCTURADO DE JUAN
# ==============================================================================

@app.get("/api/conversations")
def list_conversations(request: Request, q: str = "", include_archived: bool = False):
    if q.strip():
        return request.app.state.profile.search_conversations(q.strip())
    return request.app.state.profile.list_conversations(include_archived=include_archived)


class ConversationCreate(BaseModel):
    title: str = Field(default="Nueva conversación", max_length=140)
    topic: str = Field(default="", max_length=120)


@app.post("/api/conversations")
def create_conversation(body: ConversationCreate, request: Request):
    return request.app.state.profile.create_conversation(body.title, body.topic)


@app.get("/api/conversations/{conv_id}")
def get_conversation(conv_id: str, request: Request):
    conv = request.app.state.profile.get_conversation(conv_id)
    if conv is None:
        raise HTTPException(404, "Conversación no encontrada.")
    return conv


class ConversationPatch(BaseModel):
    title: str | None = Field(default=None, max_length=140)
    archived: bool | None = None


@app.patch("/api/conversations/{conv_id}")
def patch_conversation(conv_id: str, body: ConversationPatch, request: Request):
    ok = False
    if body.title is not None and body.title.strip():
        ok |= request.app.state.profile.rename_conversation(conv_id, body.title.strip())
    if body.archived is not None:
        ok |= request.app.state.profile.archive_conversation(conv_id, body.archived)
    if not ok:
        raise HTTPException(404, "No se pudo actualizar la conversación.")
    return request.app.state.profile.get_conversation(conv_id)


@app.delete("/api/conversations/{conv_id}")
def delete_conversation(conv_id: str, request: Request):
    if not request.app.state.profile.delete_conversation(conv_id, to_trash=True):
        raise HTTPException(404, "Conversación no encontrada.")
    return {"deleted": True, "recoverable": True}


@app.get("/api/simulations/catalog")
def simulations_catalog():
    return {"catalog": catalog_simulations()}


@app.get("/api/simulations")
def list_simulations(request: Request):
    return request.app.state.profile.list_simulations()


class SimulationCreateRequest(BaseModel):
    topic: str = Field(min_length=1, max_length=240)
    parameters: dict[str, Any] = Field(default_factory=dict)
    save: bool = False


def _lab_error_response(
    status_code: int,
    error_code: str,
    detail: str,
    *,
    stage: str = "",
    suggestions: list[str] | None = None,
) -> JSONResponse:
    return JSONResponse(
        status_code=status_code,
        content={
            "ok": False,
            "stage": stage or "spec_validation",
            "error_code": error_code,
            "detail": detail,
            "suggestions": suggestions or [
                "Radiación de Hawking (modelo de Schwarzschild)",
                "Intersección de esfera y plano desplazado",
                "Oscilador de Van der Pol / sistema de Lorenz / Lotka-Volterra",
                "EDO personalizada: dx1/dt = x2, dx2/dt = -x1 - 0.3*x2",
            ],
            "recoverable": True,
        },
    )


async def _resolve_simulation(topic: str, parameters: dict[str, Any], providers, *, sim_id: str | None = None) -> dict[str, Any] | None:
    """Resuelve una solicitud de simulación fuera del event loop (asyncio.to_thread) para no bloquear subtítulos ni interrupciones."""
    spec = await asyncio.to_thread(infer_dynamic_viz_from_question, topic, parameters, sim_id=sim_id)
    if spec is not None:
        return spec
    try:
        return await asyncio.to_thread(create_simulation, topic, parameters, sim_id=sim_id)
    except ValueError:
        pass
    if providers is not None:
        composed = await compose_simulation_with_llm(topic, providers, parameters, sim_id=sim_id)
        if composed is not None:
            return composed
    return None


@app.post("/api/simulations")
async def create_simulation_endpoint(body: SimulationCreateRequest, request: Request):
    topic = body.topic.strip()
    if is_conversational_modifier(topic):
        return _lab_error_response(
            422,
            "non_scientific_topic",
            f"«{topic}» es una instrucción conversacional de estilo, no un fenómeno científico simulable. Indica el fenómeno físico o matemático que deseas modelar.",
            stage="spec_validation",
        )
    try:
        spec = await _resolve_simulation(topic, body.parameters, getattr(request.app.state, "providers", None))
        if spec is None:
            return _lab_error_response(
                422,
                "simulation_not_composable",
                f"No fue posible compilar automáticamente un modelo numérico seguro para «{topic}». Especifica las ecuaciones, el sistema dinámico o elige uno de los motores genéricos.",
                stage="spec_validation",
            )
        if body.save:
            spec = await asyncio.to_thread(request.app.state.profile.save_simulation, spec)
        request.app.state.last_lab_simulation = spec
        # Sincronizar edición manual de sliders hacia el estado operativo canónico de todas las sesiones activas (V3 · Sec. 5)
        for sess in list(getattr(request.app.state, "active_sessions", []) or []):
            try:
                sess.active_simulation = spec
                if hasattr(sess, "_ensure_executive"):
                    sess._ensure_executive().sync_canonical_lab_artifact(
                        spec,
                        visibility=True,
                        last_verified_revision=spec.get("version"),
                    )
            except Exception:
                pass
        return spec
    except ValueError as exc:
        return _lab_error_response(
            422,
            getattr(exc, "code", "invalid_simulation_spec"),
            str(exc),
            stage=getattr(exc, "stage", "spec_validation"),
        )
    except Exception as exc:
        record("lab-api", "simulacion_crear", 0.0, "error", f"{type(exc).__name__}: {str(exc)[:160]}")
        return _lab_error_response(
            500,
            "simulation_runtime_error",
            f"Error interno al construir la simulación ({type(exc).__name__}). La conversación y demostración siguen intactas.",
            stage="integration",
        )


class DynamicVizRequest(BaseModel):
    spec: dict[str, Any] | None = None
    topic: str = Field(default="", max_length=400)
    parameters: dict[str, Any] = Field(default_factory=dict)


@app.post("/api/lab/visualize")
async def dynamic_visualize_endpoint(body: DynamicVizRequest, request: Request):
    try:
        if body.spec:
            spec = await asyncio.to_thread(compile_visualization_spec, body.spec, param_overrides=body.parameters)
            request.app.state.last_lab_simulation = spec
            return spec
        if body.topic.strip():
            if is_conversational_modifier(body.topic.strip()):
                return _lab_error_response(422, "non_scientific_topic", "Indica un fenómeno científico o una ecuación para visualizar.", stage="spec_validation")
            spec = await _resolve_simulation(body.topic.strip(), body.parameters, getattr(request.app.state, "providers", None))
            if spec is not None:
                request.app.state.last_lab_simulation = spec
                return spec
            return _lab_error_response(422, "simulation_not_composable", f"No se pudo componer una visualización para «{body.topic.strip()}».", stage="spec_validation")
        return _lab_error_response(422, "missing_input", "Proporciona una especificación `spec` o un tema científico `topic`.", stage="spec_validation")
    except ValueError as exc:
        return _lab_error_response(422, getattr(exc, "code", "invalid_spec"), str(exc), stage=getattr(exc, "stage", "spec_validation"))
    except Exception as exc:
        record("lab-api", "laboratorio_viz", 0.0, "error", f"{type(exc).__name__}: {str(exc)[:160]}")
        return _lab_error_response(500, "viz_runtime_error", f"No se pudo renderizar la visualización ({type(exc).__name__}).", stage="render")


@app.get("/api/simulations/{sim_id}")
def get_simulation(sim_id: str, request: Request):
    spec = request.app.state.profile.get_simulation(sim_id)
    if spec is None:
        raise HTTPException(404, "Simulación no encontrada.")
    return spec


class SimulationParamsRequest(BaseModel):
    kind: str = Field(min_length=1, max_length=80)
    parameters: dict[str, Any] = Field(default_factory=dict)
    save: bool = False


@app.post("/api/simulations/{sim_id}/parameters")
def update_simulation_parameters(sim_id: str, body: SimulationParamsRequest, request: Request):
    try:
        spec = update_dynamic_simulation(sim_id, body.parameters)
        if spec is None:
            spec = infer_dynamic_viz_from_question(body.kind, body.parameters, sim_id=sim_id)
        if spec is None:
            spec = create_simulation(body.kind, body.parameters, sim_id=sim_id)
        spec = enrich_simulation_math(spec)
        if body.save:
            spec = request.app.state.profile.save_simulation(spec)
        request.app.state.last_lab_simulation = spec
        # Sincronizar edición manual de sliders hacia el estado operativo canónico de todas las sesiones activas (V3 · Sec. 5)
        for sess in list(getattr(request.app.state, "active_sessions", []) or []):
            try:
                sess.active_simulation = spec
                if hasattr(sess, "_ensure_executive"):
                    sess._ensure_executive().sync_canonical_lab_artifact(
                        spec,
                        visibility=True,
                        last_verified_revision=spec.get("version"),
                    )
            except Exception:
                pass
        return spec
    except ValueError as exc:
        return _lab_error_response(422, "invalid_parameters", str(exc))
    except Exception as exc:
        record("lab-api", "simulacion_params", 0.0, "error", f"{type(exc).__name__}: {str(exc)[:160]}")
        return _lab_error_response(500, "parameter_update_error", f"No se pudieron actualizar los parámetros ({type(exc).__name__}).")


class SimulationResetRequest(BaseModel):
    kind: str = Field(default="", max_length=80)
    save: bool = False


@app.post("/api/simulations/{sim_id}/reset")
def reset_simulation_endpoint(sim_id: str, body: SimulationResetRequest, request: Request):
    try:
        spec = reset_dynamic_simulation(sim_id)
        if spec is None and body.kind:
            spec = infer_dynamic_viz_from_question(body.kind, {}, sim_id=sim_id)
        if spec is None and body.kind:
            spec = create_simulation(body.kind, {}, sim_id=sim_id)
        if spec is None:
            return _lab_error_response(404, "simulation_not_found", "No se encontró el modelo base para restablecer.")
        spec = enrich_simulation_math(spec)
        if body.save:
            spec = request.app.state.profile.save_simulation(spec)
        request.app.state.last_lab_simulation = spec
        # Sincronizar edición manual de sliders hacia el estado operativo canónico de todas las sesiones activas (V3 · Sec. 5)
        for sess in list(getattr(request.app.state, "active_sessions", []) or []):
            try:
                sess.active_simulation = spec
                if hasattr(sess, "_ensure_executive"):
                    sess._ensure_executive().sync_canonical_lab_artifact(
                        spec,
                        visibility=True,
                        last_verified_revision=spec.get("version"),
                    )
            except Exception:
                pass
        return spec
    except ValueError as exc:
        return _lab_error_response(422, "reset_error", str(exc))


class MathRenderItem(BaseModel):
    latex: str = Field(min_length=1, max_length=1200)
    block: bool = True


class MathRenderRequest(BaseModel):
    formulas: list[MathRenderItem] = Field(min_length=1, max_length=32)


@app.post("/api/math/render")
async def render_math_universal_endpoint(body: MathRenderRequest):
    """Renderizador matemático universal KaTeX MathML reutilizable por cualquier vista del sistema."""
    try:
        items = [{"latex": f.latex, "block": f.block} for f in body.formulas]
        rendered = await asyncio.to_thread(render_mathml_batch, items)
        return {"ok": True, "results": rendered}
    except Fault as exc:
        return JSONResponse(status_code=503, content={"ok": False, "detail": str(exc)})


@app.post("/api/simulations/{sim_id}/save")
def save_simulation_endpoint(sim_id: str, spec: dict[str, Any], request: Request):
    spec["id"] = sim_id
    return request.app.state.profile.save_simulation(spec)


@app.delete("/api/simulations/{sim_id}")
def delete_simulation_endpoint(sim_id: str, request: Request):
    ok = request.app.state.profile.delete_simulation(sim_id, to_trash=True)
    return {"deleted": ok, "recoverable": ok}


@app.get("/api/trash")
def list_trash(request: Request):
    return {"items": request.app.state.profile.list_trash()}


@app.post("/api/trash/{trash_id}/restore")
def restore_trash(trash_id: str, request: Request):
    res = request.app.state.profile.restore_from_trash(trash_id)
    if res is None:
        raise HTTPException(404, "Elemento no encontrado en la papelera.")
    return {"restored": True, **res}


@app.get("/api/profile/structured")
def get_structured_profile(request: Request):
    return request.app.state.profile.read_structured_profile()


class StructuredProfileUpdate(BaseModel):
    profile: dict[str, Any]


@app.put("/api/profile/structured")
def put_structured_profile(body: StructuredProfileUpdate, request: Request):
    return request.app.state.profile.save_structured_profile(body.profile)


# ==============================================================================
# MÉTRICAS, EVENTOS DE DISPOSITIVO, PERFIL LEGACY, APRENDIZAJE Y TARJETAS
# ==============================================================================

class GraphicsMetrics(BaseModel):
    fps: float = Field(ge=0, le=240, allow_inf_nan=False)
    frame_ms: float = Field(ge=0, le=10000, allow_inf_nan=False)
    profile: Literal["auto", "embedded", "rpi5", "eco", "balanced", "desktop", "high"] = "auto"
    rings: int = Field(ge=3, le=9)
    dpr: float = Field(ge=0.5, le=4.0, allow_inf_nan=False)


@app.get("/api/metrics")
async def get_metrics():
    return metrics_snapshot()


@app.get("/api/latency")
async def get_latency_report():
    return {"ok": True, **latency_report()}


@app.get("/api/capabilities")
async def get_capabilities():
    return {"ok": True, **get_capability_snapshot(tool_registry=tool_registry)}


@app.get("/api/astro/search-type")
async def api_astro_search_type(object_type: str = "binary_star", limit: int = 8):
    from .cognitive.observatory_tools import search_curated_by_type
    items = search_curated_by_type(object_type, limit=max(1, min(15, limit)))
    return {"ok": True, "object_type": object_type, "count": len(items), "objects": items}


class AstroRegionAnalyzeRequest(BaseModel):
    ra_deg: float
    dec_deg: float
    center_ra_deg: float | None = None
    center_dec_deg: float | None = None
    fov_deg: float = 0.6
    survey: str = "P/DSS2/color"
    wcs: dict[str, Any] | None = None
    pixel_x: float | None = None
    pixel_y: float | None = None
    captured_at_ms: int | None = None
    image_data_url: str | None = None
    point_source: str = "pointer"
    question: str = "Analiza la región celeste que estoy señalando."


@app.post("/api/astro/analyze-region")
async def api_astro_analyze_region(req: AstroRegionAnalyzeRequest, request: Request):
    """Percepción multimodal del observatorio Aladin Lite (Sección 9 — 10 pasos).

    Diferencia estrictamente:
    1) Observación visual de la captura actual (sin inventar fotometría calibrada desde PNG/JPEG).
    2) Identificación catalográfica real (SIMBAD/VizieR/Gaia/catálogo ICRS).
    3) Inferencia científica y advertencias (estrellas visualmente próximas ≠ binaria confirmada).
    """
    from .cognitive.observatory_tools import (
        VERIFIED_OBSERVATORY_CATALOG,
        angular_sep_deg,
        normalize_icrs_coords,
    )

    try:
        coords = normalize_icrs_coords(req.ra_deg, req.dec_deg, ra_unit="degrees")
    except ValueError as exc:
        raise HTTPException(422, str(exc)) from exc

    # Verificar frescura temporal de la captura
    now_ms = int(time.time() * 1000)
    age_s = round(max(0.0, (now_ms - int(req.captured_at_ms)) / 1000.0), 2) if req.captured_at_ms else 0.0
    if req.captured_at_ms and age_s > 120.0:
        raise HTTPException(409, f"La captura astronómica es obsoleta ({age_s} s). Captura nuevamente la vista actual de Aladin Lite.")

    # 1. Consulta real de catálogos astronómicos (SIMBAD/VizieR/Gaia)
    http_client = request.app.state.providers.http
    catalog_res: dict[str, Any] = {}
    try:
        catalog_res = await identify_objects_at_coordinates(
            http_client,
            coords["ra_deg"],
            coords["dec_deg"],
            fov_deg=max(0.01, min(15.0, float(req.fov_deg or 0.6))),
        )
    except Exception as exc:
        catalog_res = {"ok": False, "error": str(exc), "candidates": []}

    # Enriquecer con notas astrofísicas curadas si estamos muy cerca (< 0.35°) de un objeto de referencia (ej. Albireo, M31, M42)
    curated_matches = []
    for key, item in VERIFIED_OBSERVATORY_CATALOG.items():
        sep = angular_sep_deg(coords["ra_deg"], coords["dec_deg"], item["ra_deg"], item["dec_deg"])
        if sep <= max(0.35, float(req.fov_deg or 0.6) * 0.6):
            curated_matches.append({
                "id": key,
                "canonical_name": item["canonical_name"],
                "otype": item["otype"],
                "sep_arcsec": round(sep * 3600.0, 2),
                "components": item.get("components"),
                "notes": item.get("notes", ""),
            })
    curated_matches.sort(key=lambda x: x["sep_arcsec"])

    # 2. Análisis multimodal real si llega captura de imagen de Aladin Lite y Gemini está configurado
    has_image = bool(req.image_data_url and req.image_data_url.startswith("data:image/"))
    visual_obs = ""
    inference_notes = ""
    multimodal_used = False

    if has_image and config.GEMINI_API_KEY:
        try:
            top_cands = (catalog_res.get("candidates") or [])[:5]
            cand_summary = "; ".join(
                f"{c.get('main_id')} ({c.get('otype_label', c.get('otype', ''))}, sep={c.get('sep_arcsec')}″)"
                for c in top_cands
            ) or "Sin coincidencias directas en el radio inmediato"
            curated_summary = "; ".join(
                f"{c['canonical_name']} (sep={c['sep_arcsec']}″): {c['notes']}" for c in curated_matches[:2]
            )
            prompt = (
                "Analiza esta captura REAL en vivo del visor astronómico Aladin Lite.\n"
                f"- Región señalada (ICRS): AR {coords['ra_deg']}°, Dec {coords['dec_deg']}° ({coords['hms_dms']}).\n"
                f"- Centro visor: AR {req.center_ra_deg}°, Dec {req.center_dec_deg}°, FoV {req.fov_deg}°, capa {req.survey}.\n"
                f"- WCS disponible: {'Sí' if req.wcs else 'No (solo captura RGB de pantalla)'}.\n"
                f"- Candidatos de catálogo (SIMBAD/VizieR/Gaia): {cand_summary}.\n"
                + (f"- Referencia astrofísica: {curated_summary}.\n" if curated_summary else "")
                + f"- Pregunta del usuario: {req.question}\n"
                "REGLAS ESTRICTAS:\n"
                "1) Describe primero únicamente lo visible en la imagen (brillo aparente, morfología, densidad estelar, color cualitativo).\n"
                "2) No inventes objetos que no estén en la imagen o el catálogo.\n"
                "3) Nunca confundas estrellas visualmente próximas con un sistema binario físico confirmado sin paralaje/órbita.\n"
                "4) Nunca inferas fotometría calibrada ni flujos físicos a partir de una captura de pantalla RGB.\n"
                "Responde en 2 párrafos breves y claros en español."
            )
            sys_p = "Eres SERAPH Observatory, astrofísico riguroso. Separas estrictamente observación visual, catálogo e inferencia."
            header_b64, _, b64_payload = req.image_data_url.partition(",")
            mime = "image/jpeg"
            if "image/png" in header_b64.lower():
                mime = "image/png"
            elif "image/webp" in header_b64.lower():
                mime = "image/webp"
            import base64 as _b64
            img_bytes = _b64.b64decode(b64_payload)
            v_tokens: list[str] = []
            async for chunk in cognitive_router.stream_response(
                providers=request.app.state.providers,
                question=prompt,
                context="",
                history=[],
                system_prompt=sys_p,
                images=[(img_bytes, mime)],
                turn=f"astro-{uuid4().hex[:8]}",
                profile=request.app.state.profile,
            ):
                if chunk.kind == "token" and chunk.text:
                    v_tokens.append(chunk.text)
            visual_obs = "".join(v_tokens).strip()
            if not visual_obs:
                visual_obs = await request.app.state.providers.answer(
                    prompt, "", [], image=req.image_data_url, system_prompt=sys_p
                )
            multimodal_used = bool(visual_obs)
        except Exception as exc:
            visual_obs = f"Captura recibida ({req.survey}), pero el modelo multimodal devolvió aviso temporal: {str(exc)[:120]}."
    elif has_image:
        visual_obs = f"Captura de pantalla en vivo recibida desde Aladin Lite ({req.survey}, FoV {req.fov_deg}°), sin clave multimodal configurada para inspección visual automática."
    else:
        visual_obs = (
            f"El lienzo WebGL de Aladin Lite ({req.survey}, FoV {req.fov_deg}°) no pudo exportarse como imagen directa "
            "(restricción CORS del proveedor HiPS); el análisis se fundamenta en coordenadas WCS/pix2world y catálogos reales."
        )

    caveats = [
        "Una captura RGB de pantalla de Aladin Lite sirve para inspección morfológica cualitativa; para fotometría o flujos calibrados se requieren datos FITS científicos + WCS.",
        "Estrellas visualmente cercanas en proyección celeste NO confirman un sistema binario gravitacional sin comprobar paralaje, movimiento propio o solución orbital (p. ej. Gaia DR3).",
    ]
    if req.wcs:
        caveats.append("Metadatos WCS del visor adjuntados en esta captura.")
    else:
        caveats.append("Sin encabezado WCS FITS en esta captura rápida; las coordenadas provienen de `pix2world` ICRS.")

    top_cand = catalog_res.get("top_candidate")
    cat_lines = []
    if top_cand:
        cat_lines.append(
            f"Principal ({top_cand.get('catalog', 'SIMBAD/VizieR')}): {top_cand.get('main_id')} "
            f"({top_cand.get('otype_label') or top_cand.get('otype')}) a {top_cand.get('sep_arcsec')}″."
        )
    for cm in curated_matches[:2]:
        cat_lines.append(f"Referencia verificada: {cm['canonical_name']} ({cm['otype']}, a {cm['sep_arcsec']}″). {cm['notes']}")
    if not cat_lines:
        cat_lines.append("Sin objeto brillante catalogado dentro del radio inmediato de búsqueda.")

    inference_notes = " ".join(caveats)
    formatted_md = (
        f"### Análisis de región señalada (ICRS)\n"
        f"- **Coordenadas:** AR `{coords['ra_deg']}°`, Dec `{coords['dec_deg']}°` (`{coords['hms_dms']}`) · FoV `{req.fov_deg}°` · Capa `{req.survey}`\n"
        f"- **1. Observación visual:** {visual_obs}\n"
        f"- **2. Identificación catalográfica:** {' '.join(cat_lines)}\n"
        f"- **3. Inferencia y advertencias:** {inference_notes}"
    )

    return {
        "ok": True,
        "coordinates": {
            **coords,
            "center_ra_deg": req.center_ra_deg,
            "center_dec_deg": req.center_dec_deg,
            "fov_deg": req.fov_deg,
            "survey": req.survey,
            "wcs_available": bool(req.wcs),
            "wcs": req.wcs,
            "captured_at_ms": req.captured_at_ms or now_ms,
            "capture_age_s": age_s,
            "has_image": has_image,
            "multimodal_used": multimodal_used,
        },
        "visual_observation": visual_obs,
        "catalog_identification": {
            "top_candidate": top_cand,
            "candidates": (catalog_res.get("candidates") or [])[:8],
            "curated_matches": curated_matches[:3],
            "summary": " ".join(cat_lines),
        },
        "inference_and_caveats": caveats,
        "formatted_markdown": formatted_md,
    }


@app.get("/api/math-studio/catalog")
async def get_math_studio_catalog(only_implemented: bool = False):
    cat = math_scene_registry.list_catalog(only_implemented=only_implemented)
    return {"ok": True, **cat, "manim": manim_runner.status()}


class MathSceneRequest(BaseModel):
    scene_id: str = Field(min_length=1, max_length=80)
    parameters: dict[str, Any] = Field(default_factory=dict)
    step: int = Field(default=0, ge=0, le=30)


@app.post("/api/math-studio/scene")
async def build_math_studio_scene(req: MathSceneRequest):
    from .cognitive.math_scene_dsl import (
        build_dynamic_binomial_square_scene,
        build_dynamic_cartesian_scene,
        build_dynamic_number_line_scene,
        build_dynamic_pythagoras_scene,
    )

    t0 = time.perf_counter()
    sid = req.scene_id.strip()
    p = req.parameters or {}
    if sid == "number_line_integers":
        res = await asyncio.to_thread(
            build_dynamic_number_line_scene,
            start=p.get("a", 0),
            displacements=[p.get("b", 4)],
            domain=(-10.0, 10.0),
            show_distance=True,
        )
    elif sid == "binomial_square":
        res = await asyncio.to_thread(
            build_dynamic_binomial_square_scene,
            a=p.get("a", 4),
            b=p.get("b", 3),
        )
    elif sid == "pythagorean_rearrangement":
        res = await asyncio.to_thread(
            build_dynamic_pythagoras_scene,
            a=p.get("a", 3),
            b=p.get("b", 4),
        )
    elif sid == "cartesian_plane":
        res = await asyncio.to_thread(
            build_dynamic_cartesian_scene,
            kind=str(p.get("kind") or "vectors_sum"),
            params=p or {"ux": 3, "uy": 2, "vx": -1, "vy": 4},
        )
    else:
        res = await asyncio.to_thread(math_scene_registry.build_scene, sid, p, step=req.step)
    ms = round((time.perf_counter() - t0) * 1000.0, 2)
    res["compute_ms"] = ms
    record("math_studio", "math_studio_scene", ms, "ok" if res.get("ok") else "error", sid)
    return res


class MathDslComposeRequest(BaseModel):
    prompt: str = Field(default="", max_length=600)
    dsl: dict[str, Any] | None = None


@app.post("/api/math-studio/compose")
async def compose_math_studio_dsl(req: MathDslComposeRequest):
    from .cognitive.math_scene_dsl import compose_dsl_from_prompt, validate_and_compile_dsl

    t0 = time.perf_counter()
    if req.dsl and isinstance(req.dsl, dict):
        res = await asyncio.to_thread(validate_and_compile_dsl, req.dsl)
    else:
        res = await asyncio.to_thread(compose_dsl_from_prompt, req.prompt)
        if res is None:
            res = {"ok": False, "error": "No se reconoció una construcción determinista; usa el agente conversacional o envía dsl."}
    ms = round((time.perf_counter() - t0) * 1000.0, 2)
    res["compute_ms"] = ms
    record("math_studio", "math_studio_compose", ms, "ok" if res.get("ok") else "error", str(res.get("scene_id") or ""))
    return res


class MathDslMutateRequest(BaseModel):
    scene: dict[str, Any]
    instruction: str = Field(default="", max_length=400)
    parameters: dict[str, Any] = Field(default_factory=dict)
    param_name: str = Field(default="", max_length=64)
    param_value: Any = None


@app.post("/api/math-studio/mutate")
async def mutate_math_studio_dsl(req: MathDslMutateRequest):
    from .cognitive.math_scene_dsl import apply_direct_dsl_parameters, mutate_active_dsl_scene

    t0 = time.perf_counter()
    instr = req.instruction.strip()
    mut = None
    if not instr and req.parameters and not req.param_name:
        mut = await asyncio.to_thread(apply_direct_dsl_parameters, req.scene, req.parameters)
    if mut is None:
        if not instr and req.param_name:
            instr = f"cambia {req.param_name} por {req.param_value} sin reiniciar"
        mut = await asyncio.to_thread(mutate_active_dsl_scene, req.scene, instr)
    if mut is None and req.parameters:
        mut = await asyncio.to_thread(apply_direct_dsl_parameters, req.scene, req.parameters)
    ms = round((time.perf_counter() - t0) * 1000.0, 2)
    if mut is None:
        return {"ok": False, "error": "No se pudo mutar la escena activa con esos parámetros.", "compute_ms": ms}
    record("math_studio", "math_studio_mutate", ms, "ok", str((mut.get("scene") or {}).get("scene_id") or ""))
    return {"ok": True, **mut, "compute_ms": ms}


@app.get("/api/math-studio/lifecycle")
async def get_math_studio_lifecycle(limit: int = 80):
    events = list(getattr(app.state, "studio_lifecycle_log", []) or [])
    counts: dict[str, int] = {}
    for ev in events:
        st = str(ev.get("stage") or "UNKNOWN")
        counts[st] = counts.get(st, 0) + 1
    return {
        "ok": True,
        "total_events": len(events),
        "stage_counts": counts,
        "events": events[-max(1, min(limit, 300)):],
    }


@app.get("/api/chronos/status")
async def get_chronos_status():
    snap = getattr(app.state, "last_chronos_status", None)
    return {
        "ok": True,
        "chronos": snap or {"state": "idle", "remaining_s": 0.0, "remaining_clock": "00:00", "view_mode": "floating"},
    }


@app.get("/api/observability/metrics")
async def get_observability_metrics():
    """Métricas estructuradas de observabilidad (SERAPH V3 · Sec. 31)."""
    import os
    snap = metrics_snapshot()
    rss_mb = None
    try:
        import psutil
        rss_mb = round(psutil.Process(os.getpid()).memory_info().rss / (1024 * 1024), 1)
    except Exception:
        rss_mb = None
    recent = snap.get("recent", [])
    return {
        "ok": True,
        "process_pid": os.getpid(),
        "memory_rss_mb": rss_mb,
        "runtime_state": snap.get("runtime_state", {}),
        "stages": snap.get("stages", {}),
        "tts_guard_blocks": sum(1 for r in recent if r.get("stage") == "tts_channel_guard"),
        "autonomous_recoveries": sum(1 for r in recent if r.get("stage") == "autonomous_recovery"),
        "astro_services": astro_cache_stats(),
        "total_recorded_events": len(recent),
    }


@app.post("/api/metrics", status_code=204)
async def post_metrics(sample: GraphicsMetrics):
    record_frontend_metrics(sample.fps, sample.frame_ms, sample.profile, sample.rings, sample.dpr)


class DeviceEvent(BaseModel):
    stage: Literal["apertura_microfono", "apertura_camara", "captura_navegador"]
    ms: float = Field(ge=0, le=3_600_000, allow_inf_nan=False)
    result: Literal["ok", "error"]
    detail: str = Field(default="", pattern=r"^[A-Za-z]{0,48}$")


@app.post("/api/device-event", status_code=204)
async def device_event(event: DeviceEvent):
    record(uuid4().hex[:12], event.stage, event.ms, event.result, event.detail)


class ProfileUpdate(BaseModel):
    note: str = Field(max_length=2000)
    revision: int = Field(ge=0)


class LearningUpdate(BaseModel):
    confirmed: str = Field(max_length=1000)
    difficulty: str = Field(max_length=1000)
    pending: str = Field(max_length=1000)
    revision: int = Field(ge=0)


@app.get("/api/learning")
def read_learning(request: Request):
    return request.app.state.profile.read_learning()


@app.put("/api/learning")
def edit_learning(update: LearningUpdate, request: Request):
    saved = request.app.state.profile.save_learning(update.model_dump(exclude={"revision"}), update.revision)
    if saved is None:
        raise HTTPException(409, "El registro cambió en otra pestaña. Recargalo antes de guardar.")
    return saved


@app.get("/api/cards")
def list_cards(request: Request):
    return request.app.state.profile.list_cards()


@app.get("/api/cards/{card_id}")
def get_card(card_id: str, request: Request):
    card = request.app.state.profile.find_card(card_id)
    if card is None:
        raise HTTPException(404, "La tarjeta no está disponible.")
    return card


@app.post("/api/cards/{card_id}")
def save_card(card_id: str, request: Request):
    if not request.app.state.profile.save_card(card_id):
        raise HTTPException(404, "Esta respuesta salió del historial temporal.")
    return {"saved": True}


class CardTitle(BaseModel):
    title: str = Field(min_length=1, max_length=140)


@app.patch("/api/cards/{card_id}")
def rename_card(card_id: str, change: CardTitle, request: Request):
    if not change.title.strip():
        raise HTTPException(422, "Escribí un título.")
    if not request.app.state.profile.rename_card(card_id, change.title.strip()):
        raise HTTPException(404, "La tarjeta aún no está guardada.")
    return {"title": change.title.strip()}


@app.delete("/api/cards/{card_id}")
def delete_card(card_id: str, request: Request):
    ok = request.app.state.profile.delete_card(card_id, to_trash=True)
    if not ok:
        raise HTTPException(404, "Tarjeta no encontrada.")
    return {"deleted": True, "recoverable": True}


@app.get("/api/profile")
def read_profile(request: Request):
    return request.app.state.profile.read()


@app.put("/api/profile")
def write_profile(update: ProfileUpdate, request: Request):
    with timing(uuid4().hex[:12], "memoria_escritura"):
        saved = request.app.state.profile.save(update.note, update.revision)
        if saved is None:
            raise HTTPException(409, "Otra pestaña cambió la ficha. Recargala antes de guardar.")
        return saved


# ==============================================================================
# VISIÓN MULTIMODAL POR CÁMARA FÍSICA BAJO DEMANDA (/api/vision)
# ==============================================================================

@app.post("/api/vision")
async def vision(
    request: Request,
    image: UploadFile = File(),
    question: str = Form(min_length=1, max_length=1500),
    speak: bool = Form(default=False),
):
    """Captura bajo demanda desde la cámara física: valida el fotograma real, consulta Gemini multimodal y separa pantalla/audio."""
    if not config.ENABLE_VISION:
        raise HTTPException(503, "El módulo de visión está desactivado en la configuración actual (SERAPH_ENABLE_VISION=0).")
    turn = uuid4().hex[:12]
    try:
        with timing(turn, "captura_jpeg"):
            raw = await image.read(2_000_001)
            if len(raw) > 2_000_000 or not question.strip():
                raise Fault("Envía una pregunta y una captura de cámara de hasta 2 MB.")
            photo_url = await asyncio.to_thread(jpeg_url, raw)
            # Verificar que la imagen no sea un fotograma completamente negro o uniforme sin contenido
            def _check_frame_signal(data: bytes) -> dict:
                import io as _io
                import numpy as _np
                from PIL import Image as _Image
                with _Image.open(_io.BytesIO(data)) as im:
                    w, h = im.size
                    gray = _np.asarray(im.convert("L"), dtype=_np.float32)
                mean_luma = float(gray.mean())
                std_luma = float(gray.std())
                if mean_luma < 4.0 and std_luma < 2.0:
                    raise Fault(
                        "La cámara envió un fotograma completamente negro o sin señal. "
                        "Revisa si la cámara tiene cubierta física, mejora la iluminación o selecciona otro dispositivo en «Cámara»."
                    )
                return {"width": w, "height": h, "mean_luma": round(mean_luma, 1), "std_luma": round(std_luma, 1)}

            frame_meta = await asyncio.to_thread(_check_frame_signal, raw)
            capability_registry.mark_frame_received(
                source="webcam",
                width=int(frame_meta.get("width") or 0),
                height=int(frame_meta.get("height") or 0),
            )
    except Fault as exc:
        raise HTTPException(422, str(exc)) from exc
    finally:
        await image.close()

    q_clean = question.strip()
    plan = classify_pedagogy(q_clean)
    system_prompt = (
        build_persona_prompt(level=plan.level, depth_note=plan.epistemic_note, plan=plan)
        + "\nInstrucciones de observación por cámara física en vivo:\n"
        "- Responde PRIMERO de forma directa, natural y breve a lo que pregunta el usuario basándote ÚNICAMENTE en ESTA captura actual.\n"
        "- Describe claramente lo que ves en la escena (objetos sostenidos o visibles, colores, ropa, persona, texto, ecuaciones, circuitos o entorno).\n"
        "- No recicles descripciones anteriores ni inventes detalles borrosos; si algo no se distingue bien, indícalo con claridad y sugiere acercarlo o mejorar la luz.\n"
        "- Si usas listas o formato en pantalla, entrega primero la explicación oral breve y fluida en `<<<VOZ>>>...<<<FIN_VOZ>>>` (sin Markdown ni URLs) y luego el detalle visual en `<<<PIZARRA>>>...<<<FIN_PIZARRA>>>`."
    )
    tokens: list[str] = []
    llm_meta: dict[str, Any] = {}
    try:
        with timing(turn, "modelo_vision"):
            async for chunk in cognitive_router.stream_response(
                providers=request.app.state.providers,
                question=q_clean,
                context="",
                history=[],
                system_prompt=system_prompt,
                images=[(raw, "image/jpeg")],
                turn=turn,
                profile=request.app.state.profile,
            ):
                if chunk.kind == "token" and chunk.text:
                    tokens.append(chunk.text)
                elif chunk.kind == "meta":
                    llm_meta = chunk.meta
        reply = "".join(tokens).strip()
        if not reply:
            reply = await request.app.state.providers.answer(q_clean, "", [], image=photo_url)

        from .blocks import extract_dual_channels, strip_internal_cues
        from .cognitive.channel_guard import MessageChannel
        from .cognitive.communication import extract_natural_narration_from_visual
        from .cognitive.usse import NarrationMode, usse

        explicit_voz, display_md = extract_dual_channels(reply)
        display_md, _ = strip_internal_cues(display_md)
        spoken_raw = explicit_voz if explicit_voz else extract_natural_narration_from_visual(display_md, lang=plan.language)
        u_vis = usse.process(
            spoken_raw,
            channel=MessageChannel.SPEECH_CONTENT,
            provider=tts_manager.active_provider or "edge",
            lang=plan.language,
            mode=NarrationMode.NATURAL,
            turn_id=turn,
            segment_id=f"{turn}-vis",
            record_trace=False,
        )
        speech_clean = u_vis.speech_text or spoken_raw

        with timing(turn, "matematicas"):
            rendered = await _safe_represent(display_md, spoken_override=speech_clean, turn=turn, lang=plan.language)
        step = dict(rendered, id=turn + "-1", role="paso", title="Observación visual", brief=speech_clean)
        card = {
            "id": turn,
            "title": q_clean[:95],
            "question": q_clean,
            "math": any("latex" in p for p in rendered["parts"]),
            "open_pedagogy": False,
            "steps": [step],
            "display_text": display_md,
            "speech_text": speech_clean,
            "llm": llm_meta,
            "frame": frame_meta,
            "status": "pending",
        }
        request.app.state.profile.remember(card)

        audio_packet = None
        if speak and speech_clean:
            try:
                async for pkt in tts_manager.stream_sentence(request.app.state.providers, speech_clean, lang=plan.language):
                    audio_packet = pkt
                    break
            except Exception as exc:
                record(turn, "vision_tts", 0, "warn", str(exc)[:140])

        return {
            "turn": turn,
            "card": card,
            "llm": llm_meta,
            "frame": frame_meta,
            "display_text": display_md,
            "speech_text": speech_clean,
            "audio": audio_packet,
            **rendered,
        }
    except Fault as exc:
        raise HTTPException(502, str(exc)) from exc


# ==============================================================================
# RELOJ, PLANIFICADOR PERSISTENTE, PERSONALIDAD, APARIENCIA, MEMORIA Y GESTOS
# ==============================================================================

@app.get("/api/time")
def get_time_endpoint(request: Request):
    return request.app.state.temporal.now()


class TimezoneBody(BaseModel):
    timezone: str = Field(min_length=2, max_length=80)


@app.post("/api/time/timezone")
def set_timezone_endpoint(body: TimezoneBody, request: Request):
    try:
        return request.app.state.temporal.set_timezone(body.timezone)
    except ValueError as exc:
        raise HTTPException(422, str(exc)) from exc


@app.get("/api/schedule")
def list_schedule_endpoint(request: Request, kind: str | None = None, status: str | None = None, today_only: bool = False):
    return {"events": request.app.state.temporal.list_events(kind=kind, status=status, today_only=today_only)}


class ScheduleCreateBody(BaseModel):
    kind: Literal["timer", "reminder", "event"] = "reminder"
    description: str = Field(min_length=1, max_length=300)
    when: str = Field(min_length=1, max_length=120)
    priority: Literal["low", "normal", "high", "urgent"] = "normal"
    recurrence: str = Field(default="", max_length=40)


@app.post("/api/schedule")
def create_schedule_endpoint(body: ScheduleCreateBody, request: Request):
    parsed = request.app.state.temporal.parse_natural_time(body.when)
    if not parsed.get("ok"):
        return JSONResponse(status_code=422, content={"ok": False, "detail": parsed.get("detail", "Hora no interpretable.")})
    ev = request.app.state.temporal.create_event(
        kind=body.kind,
        description=body.description,
        scheduled_at=parsed["scheduled_at"],
        priority=body.priority,
        recurrence=body.recurrence,
    )
    return {"ok": True, "event": ev}


@app.delete("/api/schedule/{event_id}")
def delete_schedule_endpoint(event_id: str, request: Request):
    if not request.app.state.temporal.delete_event(event_id):
        raise HTTPException(404, "Evento programado no encontrado.")
    return {"deleted": True}


@app.get("/api/personality")
def get_personality_endpoint(request: Request):
    return request.app.state.profile.read_personality_config()


@app.patch("/api/personality")
def patch_personality_endpoint(body: dict[str, Any], request: Request):
    return request.app.state.profile.update_personality_config(body)


@app.get("/api/appearance")
def get_appearance_endpoint(request: Request):
    return {
        "appearance": request.app.state.profile.read_appearance_config(),
        "presets": request.app.state.profile.list_appearance_presets(),
    }


@app.patch("/api/appearance")
def patch_appearance_endpoint(body: dict[str, Any], request: Request):
    return request.app.state.profile.update_appearance_config(body)


@app.post("/api/appearance/reset")
def reset_appearance_endpoint(request: Request):
    return request.app.state.profile.reset_appearance_config()


class PresetBody(BaseModel):
    name: str = Field(min_length=1, max_length=48)


@app.post("/api/appearance/presets")
def save_preset_endpoint(body: PresetBody, request: Request):
    return request.app.state.profile.save_appearance_preset(body.name)


@app.post("/api/appearance/presets/{name}/load")
def load_preset_endpoint(name: str, request: Request):
    cfg = request.app.state.profile.load_appearance_preset(name)
    if not cfg:
        raise HTTPException(404, "Preset visual no encontrado.")
    return cfg


@app.get("/api/memories")
def list_memories_endpoint(request: Request, query: str = "", category: str = "", include_inactive: bool = False):
    return {"memories": request.app.state.profile.query_memories(query=query, category=category, include_inactive=include_inactive)}


class MemoryRecordBody(BaseModel):
    category: str = "user"
    content: str = Field(min_length=1, max_length=1200)
    epistemic_type: str = "user_provided"
    key: str = ""
    reviewed: bool = False


@app.post("/api/memories")
def create_memory_endpoint(body: MemoryRecordBody, request: Request):
    return request.app.state.profile.record_memory(
        category=body.category,
        content=body.content,
        epistemic_type=body.epistemic_type,
        mem_key=body.key,
        reviewed=body.reviewed,
    )


class MemoryCorrectBody(BaseModel):
    target: str = Field(min_length=1, max_length=160)
    new_content: str = Field(min_length=1, max_length=1200)
    category: str = ""
    epistemic_type: str = "user_provided"


@app.post("/api/memories/correct")
def correct_memory_endpoint(body: MemoryCorrectBody, request: Request):
    return request.app.state.profile.correct_memory(
        old_query_or_id=body.target,
        new_content=body.new_content,
        category=body.category,
        epistemic_type=body.epistemic_type,
    )


@app.delete("/api/memories/{memory_id}")
def delete_memory_endpoint(memory_id: str, request: Request):
    if not request.app.state.profile.delete_memory(memory_id):
        raise HTTPException(404, "Registro de memoria no encontrado.")
    return {"deleted": True}


@app.get("/api/memories/export")
def export_memories_endpoint(request: Request):
    return {"examples": request.app.state.profile.export_reviewed_examples()}


@app.get("/api/gestures")
def list_gestures_endpoint(request: Request):
    return {
        "hardware": request.app.state.gestures.hardware_status(),
        "gestures": request.app.state.gestures.list_gestures(),
    }


# --- SERAPH Generative Scientific Engine 3D (Fases 3 y 4 · Secciones 3 y 5) ---
@app.get("/api/sci3d/state")
def get_sci3d_state_endpoint(request: Request):
    store = getattr(request.app.state, "sci3d_store", None)
    return {
        "ok": True,
        "active": store.active_payload if store else None,
        "scene": store.active_payload if store else None,
        "inspect": store.inspect_scene() if store else {"active": False},
        "history_depth": len(store.history) if store else 0,
        "redo_depth": len(store.redo_stack) if store else 0,
    }


def _sci3d_envelope_response(
    payload: dict[str, Any],
    *,
    request_id: str | None = None,
    expected_revision: int | None = None,
) -> dict[str, Any]:
    req_id = str(request_id or payload.get("request_id") or f"sci3d-{uuid4().hex[:10]}")
    status = str(payload.get("edit_outcome") or "effective_change")
    return {
        "ok": True,
        "status": status,
        "request_id": req_id,
        "scene_id": str(payload.get("scene_id") or ""),
        "revision": int(payload.get("revision") or 1),
        "expected_revision": expected_revision,
        "no_op_reason": str(payload.get("no_op_reason") or ""),
        "scene": payload,
    }


@app.post("/api/sci3d/build")
async def build_sci3d_scene_endpoint(body: dict[str, Any], request: Request):
    from .cognitive.scientific_scene import StaleSceneRevisionError, build_scene_from_prompt_async
    store = getattr(request.app.state, "sci3d_store", None)
    if store is None:
        store = request.app.state.sci3d_store = ScientificSceneSessionStore()
    b = body or {}
    resolution = str(b.get("resolution") or "standard")
    req_id = str(b.get("request_id") or f"sci3d-{uuid4().hex[:10]}")
    scene_id = b.get("scene_id")
    exp_rev = int(b["expected_revision"]) if b.get("expected_revision") is not None else None
    try:
        if isinstance(b.get("spec"), dict):
            if scene_id is not None or exp_rev is not None:
                store._validate_version_guard(scene_id=scene_id, expected_revision=exp_rev, request_id=req_id)
            payload = await asyncio.to_thread(compile_scientific_scene, b["spec"], resolution=resolution)
        else:
            prompt = str(b.get("prompt") or "").strip()
            if not prompt:
                raise ValueError("Se requiere `prompt` o `spec` para construir la escena 3D.")
            # Paridad incremental directa en el cuadro manual: si ya hay escena activa y el usuario pide
            # añadir partícula, ensanchar o acelerar, modificar la escena activa sin destruir su geometría.
            low_p = prompt.lower()
            if store.active_payload is not None and re.search(r"\b(?:a[nñ]ad\w*|agreg\w*|pon|coloc\w*)\s+(?:una\s+)?part[ií]cula\b", low_p):
                v_off = 0.35 if re.search(r"\b(?:borde|desplazada|fuera\s+del\s+centro|no\s+central)\b", low_p) else 0.0
                m_v = re.search(r"\bv\s*=\s*([+-]?\d+(?:[.,]\d+)?)", low_p)
                if m_v:
                    v_off = float(m_v.group(1).replace(",", "."))
                payload = await asyncio.to_thread(
                    store.add_particle,
                    {"motion_regime": "surface_constrained", "v_offset": v_off, "speed": 1.0, "name": "Partícula sobre superficie"},
                    resolution=resolution,
                    request_id=req_id,
                    scene_id=scene_id,
                    expected_revision=exp_rev,
                )
                return _sci3d_envelope_response(payload, request_id=req_id, expected_revision=exp_rev)
            if store.active_payload is not None and re.search(r"\b(?:haz(?:la)?\s+(?:la\s+cinta\s+)?m[aá]s\s+ancha|ensancha|aumenta\s+el\s+ancho)\b", low_p):
                params_cur = store.active_payload.get("parameters") or {}
                w_key = next((k for k in ("w", "width", "ancho", "r") if k in params_cur), "w")
                cur_w = float((params_cur.get(w_key) or {}).get("value", 1.4))
                payload = await asyncio.to_thread(
                    store.update_parameter,
                    {w_key: round(min(4.5, cur_w * 1.5), 2)},
                    resolution=resolution,
                    request_id=req_id,
                    scene_id=scene_id,
                    expected_revision=exp_rev,
                )
                return _sci3d_envelope_response(payload, request_id=req_id, expected_revision=exp_rev)
            payload = await build_scene_from_prompt_async(
                prompt,
                resolution=resolution,
                existing_scene=store.active_payload,
            )
        stamped = store.set_scene(payload, request_id=req_id, edit_outcome="effective_change")
        return _sci3d_envelope_response(stamped, request_id=req_id, expected_revision=exp_rev)
    except StaleSceneRevisionError as exc:
        return JSONResponse(status_code=409, content=exc.to_dict())
    except ValueError as exc:
        raise HTTPException(422, str(exc)) from exc


@app.post("/api/sci3d/mutate")
async def mutate_sci3d_scene_endpoint(body: dict[str, Any], request: Request):
    from .cognitive.scientific_scene import StaleSceneRevisionError
    store = getattr(request.app.state, "sci3d_store", None)
    if store is None or store.active_payload is None:
        raise HTTPException(404, "No hay una escena 3D dinámica activa para modificar.")
    b = body or {}
    req_id = str(b.get("request_id") or f"sci3d-{uuid4().hex[:10]}")
    scene_id = b.get("scene_id")
    exp_rev = int(b["expected_revision"]) if b.get("expected_revision") is not None else None
    try:
        param_updates = b.get("parameters") or b.get("param_updates")
        has_runtime_code = bool(
            (store.active_payload.get("runtime_meta") or {}).get("code")
            or (store.active_payload.get("spec") or {}).get("runtime_code")
        )
        if has_runtime_code and isinstance(param_updates, dict) and param_updates:
            from .cognitive.scientific_runtime import scientific_runtime
            payload = await scientific_runtime.recompute_scene_with_params(
                store.active_payload,
                param_updates,
                request_id=req_id,
                scene_id=scene_id,
                expected_revision=exp_rev,
            )
            if payload.get("edit_outcome") != "no_op":
                payload = store.set_scene(payload, request_id=req_id, edit_outcome="effective_change")
            return _sci3d_envelope_response(payload, request_id=req_id, expected_revision=exp_rev)
        payload = store.mutate(
            param_updates=param_updates,
            show_gradient=b.get("show_gradient"),
            gradient_point=b.get("gradient_point"),
            show_tangent_plane=b.get("show_tangent_plane"),
            tangent_point=b.get("tangent_point"),
            show_normals=b.get("show_normals"),
            show_level_curves=b.get("show_level_curves"),
            show_field_lines=b.get("show_field_lines"),
            cross_section=b.get("cross_section"),
            representation_mode=b.get("representation_mode"),
            resolution=str(b.get("resolution") or "standard"),
            request_id=req_id,
            scene_id=scene_id,
            expected_revision=exp_rev,
        )
        return _sci3d_envelope_response(payload, request_id=req_id, expected_revision=exp_rev)
    except StaleSceneRevisionError as exc:
        return JSONResponse(status_code=409, content=exc.to_dict())
    except ValueError as exc:
        raise HTTPException(422, str(exc)) from exc


@app.post("/api/sci3d/undo")
def undo_sci3d_scene_endpoint(request: Request, body: dict[str, Any] | None = None):
    from .cognitive.scientific_scene import StaleSceneRevisionError
    store = getattr(request.app.state, "sci3d_store", None)
    if store is None:
        raise HTTPException(404, "No hay historial 3D disponible.")
    b = body if isinstance(body, dict) else {}
    req_id = str(b.get("request_id") or f"sci3d-{uuid4().hex[:10]}")
    scene_id = b.get("scene_id")
    exp_rev = int(b["expected_revision"]) if b.get("expected_revision") is not None else None
    try:
        payload = store.undo(request_id=req_id, scene_id=scene_id, expected_revision=exp_rev)
        return _sci3d_envelope_response(payload, request_id=req_id, expected_revision=exp_rev)
    except StaleSceneRevisionError as exc:
        return JSONResponse(status_code=409, content=exc.to_dict())
    except ValueError as exc:
        raise HTTPException(404, str(exc)) from exc


@app.post("/api/sci3d/redo")
def redo_sci3d_scene_endpoint(request: Request, body: dict[str, Any] | None = None):
    from .cognitive.scientific_scene import StaleSceneRevisionError
    store = getattr(request.app.state, "sci3d_store", None)
    if store is None:
        raise HTTPException(404, "No hay historial 3D disponible.")
    b = body if isinstance(body, dict) else {}
    req_id = str(b.get("request_id") or f"sci3d-{uuid4().hex[:10]}")
    scene_id = b.get("scene_id")
    exp_rev = int(b["expected_revision"]) if b.get("expected_revision") is not None else None
    try:
        payload = store.redo(request_id=req_id, scene_id=scene_id, expected_revision=exp_rev)
        return _sci3d_envelope_response(payload, request_id=req_id, expected_revision=exp_rev)
    except StaleSceneRevisionError as exc:
        return JSONResponse(status_code=409, content=exc.to_dict())
    except ValueError as exc:
        raise HTTPException(404, str(exc)) from exc


@app.post("/api/sci3d/edit")
async def edit_sci3d_scene_endpoint(body: dict[str, Any], request: Request):
    """Endpoint unificado de edición incremental con `request_id`, `scene_id` y `expected_revision`."""
    from .cognitive.scientific_scene import StaleSceneRevisionError
    store = getattr(request.app.state, "sci3d_store", None)
    if store is None:
        store = request.app.state.sci3d_store = ScientificSceneSessionStore()
    b = body or {}
    op = str(b.get("op") or "").strip().lower()
    args = b.get("args") if isinstance(b.get("args"), dict) else b
    req_id = str(b.get("request_id") or args.get("request_id") or f"sci3d-{uuid4().hex[:10]}")
    scene_id = b.get("scene_id") if b.get("scene_id") is not None else args.get("scene_id")
    raw_exp = b.get("expected_revision") if b.get("expected_revision") is not None else args.get("expected_revision")
    exp_rev = int(raw_exp) if raw_exp is not None else None
    try:
        if op == "inspect_scene":
            return {"ok": True, "request_id": req_id, "inspect": store.inspect_scene()}
        if op == "get_active_scene":
            return {"ok": True, "request_id": req_id, "scene": store.get_active_scene()}
        if op == "create_scene":
            from .cognitive.scientific_scene import build_scene_from_prompt_async
            if isinstance(args.get("specification"), dict):
                payload = await asyncio.to_thread(store.create_scene, args["specification"], request_id=req_id)
            else:
                payload = await build_scene_from_prompt_async(str(args.get("prompt") or ""), existing_scene=store.active_payload)
                payload = store.set_scene(payload, request_id=req_id, edit_outcome="effective_change")
            return _sci3d_envelope_response(payload, request_id=req_id, expected_revision=exp_rev)
        if op == "set_camera":
            return {"ok": True, "status": "effective_change", "request_id": req_id, "camera": store.set_camera(args.get("camera") or args)}
        if op == "set_simulation_time":
            return {"ok": True, "status": "effective_change", "request_id": req_id, "time": store.set_simulation_time(float(args.get("t", 0.0)), playing=args.get("playing"))}
        if op == "update_parameter":
            updates = args.get("parameters") if isinstance(args.get("parameters"), dict) else {str(args.get("name")): float(args.get("value"))}
            has_rt = bool(
                store.active_payload
                and ((store.active_payload.get("runtime_meta") or {}).get("code") or (store.active_payload.get("spec") or {}).get("runtime_code"))
            )
            if has_rt:
                from .cognitive.scientific_runtime import scientific_runtime
                payload = await scientific_runtime.recompute_scene_with_params(
                    store.active_payload,
                    updates,
                    request_id=req_id,
                    scene_id=scene_id,
                    expected_revision=exp_rev,
                )
                if payload.get("edit_outcome") != "no_op":
                    payload = store.set_scene(payload, request_id=req_id, edit_outcome="effective_change")
                return _sci3d_envelope_response(payload, request_id=req_id, expected_revision=exp_rev)
        res = await asyncio.to_thread(
            store.apply_operation,
            op,
            args,
            request_id=req_id,
            scene_id=scene_id,
            expected_revision=exp_rev,
            resolution=str(b.get("resolution") or args.get("resolution") or "standard"),
        )
        return res
    except StaleSceneRevisionError as exc:
        return JSONResponse(status_code=409, content=exc.to_dict())
    except ValueError as exc:
        raise HTTPException(422, str(exc)) from exc


@app.get("/api/sci3d/backends")
def sci3d_backends_endpoint():
    return {"ok": True, "backends": detect_scientific_backends()}


@app.post("/api/sci3d/sandbox/run")
async def run_sci3d_sandbox_endpoint(body: dict[str, Any]):
    code = str((body or {}).get("code") or "")
    inputs = (body or {}).get("inputs") if isinstance((body or {}).get("inputs"), dict) else {}
    timeout_s = float((body or {}).get("timeout_s") or 10.0)
    max_attempts = int((body or {}).get("max_attempts") or 2)
    res = await run_with_controlled_debug(
        code,
        inputs=inputs,
        timeout_s=timeout_s,
        max_attempts=max_attempts,
    )
    return res


# --- SERAPH Scientific Runtime, GeoGebra 3D PoC y Manim Dinámico (Secciones 5 y 6) ---
@app.get("/api/runtime/status")
def runtime_status_endpoint():
    from .cognitive.geogebra_bridge import geogebra_bridge
    from .cognitive.manim_runner import manim_runner
    from .cognitive.scientific_runtime import scientific_runtime

    return {
        "ok": True,
        "runtime": scientific_runtime.status(),
        "geogebra": geogebra_bridge.status(),
        "manim": manim_runner.status(),
        "backends": detect_scientific_backends(),
    }


@app.get("/api/runtime/code")
def runtime_code_endpoint(scene_id: str | None = None, limit: int = 10):
    from .cognitive.scientific_runtime import scientific_runtime

    return {
        "ok": True,
        "latest": scientific_runtime.get_latest_record(scene_id),
        "history": scientific_runtime.list_records(limit=limit),
    }


@app.post("/api/runtime/execute")
async def runtime_execute_endpoint(body: dict[str, Any], request: Request):
    from .cognitive.scientific_runtime import scientific_runtime

    store = getattr(request.app.state, "sci3d_store", None)
    if store is None:
        store = request.app.state.sci3d_store = ScientificSceneSessionStore()
    b = body or {}
    code = str(b.get("code") or "").strip()
    prompt = str(b.get("prompt") or "").strip()
    inputs = b.get("inputs") if isinstance(b.get("inputs"), dict) else {}
    max_attempts = min(3, max(1, int(b.get("max_attempts") or 3)))
    try:
        if code:
            res = await scientific_runtime.execute_code_to_scene(
                code,
                inputs=inputs,
                prompt=prompt or "Código científico directo",
                max_attempts=max_attempts,
                use_llm_fixer=bool(b.get("use_llm_fixer", True)),
            )
        elif prompt:
            res = await scientific_runtime.synthesize_and_execute(
                prompt,
                existing_scene=store.active_payload,
                inputs=inputs,
                max_attempts=max_attempts,
            )
        else:
            raise ValueError("Se requiere `prompt` o `code` para ejecutar en SERAPH Scientific Runtime.")
        if res.get("ok") and isinstance(res.get("scene"), dict):
            store.set_scene(res["scene"])
        return res
    except ValueError as exc:
        raise HTTPException(422, str(exc)) from exc


@app.post("/api/runtime/geogebra/eval")
def runtime_geogebra_eval_endpoint(body: dict[str, Any]):
    from .cognitive.geogebra_bridge import geogebra_bridge

    b = body or {}
    cmds = b.get("commands") if isinstance(b.get("commands"), list) else ([b["command"]] if b.get("command") else [])
    try:
        batch = geogebra_bridge.queue_commands(cmds, reset_first=bool(b.get("reset_first", False)), title=str(b.get("title") or ""))
        return {"ok": True, "batch": batch, "status": geogebra_bridge.status()}
    except ValueError as exc:
        raise HTTPException(422, str(exc)) from exc


@app.post("/api/runtime/geogebra/inspect")
def runtime_geogebra_inspect_endpoint(body: dict[str, Any]):
    from .cognitive.geogebra_bridge import geogebra_bridge

    b = body or {}
    res = geogebra_bridge.record_inspection(
        request_id=str(b.get("request_id") or ""),
        objects=b.get("objects") if isinstance(b.get("objects"), list) else [],
    )
    return {"ok": True, **res}


@app.get("/api/lessons/{key}.mp4")
def lesson_video(key: str):
    from .cognitive.manim_runner import CACHE_DIR
    if not re.fullmatch(r"[0-9a-f]{24}", key):
        raise HTTPException(404)
    video = CACHE_DIR / f"lesson_{key}.mp4"
    if not video.is_file():
        raise HTTPException(404)
    return FileResponse(video, media_type="video/mp4")


@app.post("/api/runtime/manim/generate")
async def runtime_manim_generate_endpoint(body: dict[str, Any], request: Request):
    from .cognitive.manim_runner import manim_runner

    store = getattr(request.app.state, "sci3d_store", None)
    b = body or {}
    res = await manim_runner.render_dynamic_scene(
        scene_or_spec=b.get("spec") or (store.active_payload if store else None),
        script_code=b.get("script_code"),
    )
    return res


# --- SERAPH CAD Studio (Fase 5 · Sección 6 · build123d / OpenCascade B-Rep) ---
@app.get("/api/cad/status")
def cad_status_endpoint():
    return {"ok": True, "cad": cad_engine_status(), "examples": list(CAD_EXAMPLES.keys())}


@app.get("/api/cad/state")
def cad_state_endpoint(request: Request):
    store = getattr(request.app.state, "cad_store", None)
    return {"ok": True, "active": store.active_model if store else None}


@app.post("/api/cad/build")
async def cad_build_endpoint(body: dict[str, Any], request: Request):
    store = getattr(request.app.state, "cad_store", None)
    if store is None:
        store = request.app.state.cad_store = CadSessionStore()
    try:
        if isinstance((body or {}).get("spec"), dict):
            spec = dict(body["spec"])
            model = await run_cad_worker(spec)
        else:
            prompt = str((body or {}).get("prompt") or "").strip()
            if not prompt:
                raise ValueError("Se requiere `prompt` o `spec` para diseñar el modelo CAD.")
            use_ai = (body or {}).get("use_ai", True) is not False
            model = await build_cad_from_prompt(prompt, use_ai=use_ai)
        store.register(model)
        return {"ok": True, "model": model}
    except ValueError as exc:
        raise HTTPException(422, str(exc)) from exc
    except RuntimeError as exc:
        raise HTTPException(500, str(exc)) from exc


@app.post("/api/cad/mutate")
async def cad_mutate_endpoint(body: dict[str, Any], request: Request):
    store = getattr(request.app.state, "cad_store", None)
    if store is None or store.active_model is None:
        raise HTTPException(404, "No hay un modelo CAD activo para modificar.")
    try:
        base = store.models.get(str((body or {}).get("model_id") or "")) or store.active_model
        spec = copy.deepcopy(base["spec"])
        spec["revision"] = int(base.get("revision") or 1) + 1
        updates = (body or {}).get("parameters") or {}
        params = spec.get("parameters") or {}
        for k, val in updates.items():
            if k in params and isinstance(params[k], dict):
                params[k]["value"] = float(val)
            else:
                params[k] = {"value": float(val), "min": 1.0, "max": 500.0, "step": 1.0, "unit": "mm", "label": k}
        spec["parameters"] = params
        model = await run_cad_worker(spec, model_id=base["model_id"])
        store.register(model)
        return {"ok": True, "model": model}
    except ValueError as exc:
        raise HTTPException(422, str(exc)) from exc
    except RuntimeError as exc:
        raise HTTPException(500, str(exc)) from exc


@app.get("/api/cad/export/{model_id}/{fmt}")
def cad_export_endpoint(model_id: str, fmt: str, request: Request):
    if fmt.lower() not in {"step", "stp", "stl"}:
        raise HTTPException(400, "Formato CAD no soportado. Usa 'step' o 'stl'.")
    store = getattr(request.app.state, "cad_store", None)
    path = store.get_export_path(model_id, fmt) if store else None
    if not path or not path.is_file():
        raise HTTPException(404, "Archivo de exportación CAD no encontrado.")
    ext = "step" if fmt.lower() in {"step", "stp"} else "stl"
    media = "application/step" if ext == "step" else "model/stl"
    return FileResponse(str(path), media_type=media, filename=f"{model_id}.{ext}")


@app.post("/api/gestures")
def upsert_gesture_endpoint(body: dict[str, Any], request: Request):
    try:
        return request.app.state.gestures.upsert_gesture(body)
    except ValueError as exc:
        raise HTTPException(422, str(exc)) from exc


class GestureSimBody(BaseModel):
    gesture_id: str = Field(min_length=1, max_length=60)
    confidence: float = 0.9
    hold_ms: int = 500
    context: str = "speaking"


@app.post("/api/gestures/simulate")
async def simulate_gesture_endpoint(body: GestureSimBody, request: Request):
    res = request.app.state.gestures.evaluate_observation(
        gesture_id=body.gesture_id,
        confidence=body.confidence,
        hold_ms=body.hold_ms,
        context=body.context,
        simulated=True,
    )
    if res.get("triggered"):
        ev = SeraphEvent(
            source="gesture",
            kind="gesture_detected",
            title=res["name"],
            message=f"Gesto simulado detectado: {res['name']} → {res['action']}.",
            priority="high",
            speak=False,
            payload={"gesture": dict(res), "gesture_action": res["action"]},
        )
        res["dispatched"] = await request.app.state.events.emit(ev)
    return res


@app.get("/api/events/status")
def events_status_endpoint(request: Request):
    return {
        **request.app.state.events.status(),
        "contextual_suggestion": request.app.state.events.build_contextual_suggestion(),
    }


@app.post("/api/events/tick")
async def events_tick_endpoint(request: Request):
    fired = await request.app.state.events.tick_once()
    return {"fired": fired}


# ==============================================================================
# INFRAESTRUCTURA DE INVESTIGACIÓN ASTRONÓMICA (IRSA/SPHEREx, Gaia, Exoplanets, CDS, Horizons)
# ==============================================================================

@app.get("/api/astro/status")
def astro_status_endpoint(request: Request):
    import importlib.util
    return {
        "ok": True,
        "astropy_available": bool(importlib.util.find_spec("astropy")),
        "active_archives": [
            "STScI MAST (JWST / HST / HLSP — CAOM v0 + WCS Overlay)",
            "CDS Sesame / SIMBAD / NED / VizieR + Subregion Catalog",
            "NASA/IPAC IRSA (SIA2 + TAP + SPHEREx/2MASS/WISE)",
            "ESA Gaia Archive (DR3 TAP/ADQL)",
            "NASA Exoplanet Archive (TAP pscomppars/ps)",
            "NASA/JPL Horizons (State Vectors & Ephemerides)",
            "CDS Aladin Lite v3.9.4 (local vendored, LGPL-3.0, lazy-loaded)",
        ],
        "cache_stats": astro_cache_stats(),
        "last_layer_confirmation": getattr(request.app.state, "last_astro_confirmation", None),
        "spherex_detectors": SPHEREX_DETECTORS,
        "planned_integrations": FUTURE_INTEGRATIONS,
    }


@app.get("/api/astro/mast")
async def astro_mast_endpoint(
    request: Request,
    target: str = "",
    ra: float | None = None,
    dec: float | None = None,
    radius_deg: float = 0.08,
    mission: str = "JWST",
    instrument: str = "",
    filters: str = "",
    product_type: str = "image",
    hlsp: str = "",
    limit: int = 30,
):
    obj_name = target
    preferred_proposals: list[str] = []
    resolved = None
    if (ra is None or dec is None) and target:
        resolved = await resolve_astronomical_object(request.app.state.providers.http, target, mission_hint=mission)
        if resolved.get("ambiguous"):
            return JSONResponse(status_code=200, content=resolved)
        if not resolved.get("ok"):
            return JSONResponse(status_code=422, content=resolved)
        ra, dec = resolved["ra_deg"], resolved["dec_deg"]
        obj_name = resolved.get("canonical_name", target)
        preferred_proposals = list(resolved.get("preferred_proposals") or [])
        if resolved.get("search_radius_deg") and radius_deg == 0.08:
            radius_deg = float(resolved["search_radius_deg"])
    if ra is None or dec is None:
        return JSONResponse(status_code=422, content={"ok": False, "error": "Indica `target` o coordenadas `ra` y `dec`."})
    res = await query_mast_observations(
        request.app.state.providers.http,
        ra_deg=float(ra),
        dec_deg=float(dec),
        radius_deg=radius_deg,
        mission=mission,
        instrument=instrument,
        filters=filters,
        product_type=product_type,
        hlsp=hlsp,
        preferred_proposals=preferred_proposals,
        object_name=obj_name,
        limit=limit,
    )
    if resolved:
        res["resolved_object"] = resolved
    return res


@app.get("/api/astro/jwst/overlay.fits")
async def astro_jwst_overlay_fits(
    request: Request,
    obs_id: str,
    data_uri: str,
    jpeg_uri: str,
    max_edge: int = 768,
):
    """Entrega un archivo FITS con WCS oficial STScI (_i2d.fits Range) y píxeles calibrados _i2d.jpg para Aladin Lite."""
    try:
        edge = max(256, min(1024, int(max_edge)))
        fits_bytes, meta = await build_jwst_wcs_overlay_fits(
            request.app.state.providers.http,
            obs_id=obs_id,
            data_uri=data_uri,
            jpeg_uri=jpeg_uri,
            max_edge=edge,
        )
        return Response(
            content=fits_bytes,
            media_type="application/fits",
            headers={
                "Cache-Control": "public, max-age=1800",
                "X-Seraph-Obs-Id": obs_id,
                "X-Seraph-WCS-Source": "STScI-i2d-header",
                "X-Seraph-Overlay-Cached": "1" if meta.get("cached") else "0",
            },
        )
    except ValueError as exc:
        raise HTTPException(422, str(exc)) from exc
    except Exception as exc:
        raise HTTPException(502, f"No se pudo construir la capa FITS/WCS JWST: {str(exc)[:160]}") from exc


@app.get("/api/astro/jwst/preview.jpg")
async def astro_jwst_preview_jpg(request: Request, uri: str):
    """Proxy acreditado del quicklook oficial STScI MAST (_i2d.jpg) para el panel de vista previa separado."""
    try:
        jpg_bytes = await fetch_mast_preview_jpeg(request.app.state.providers.http, uri)
        return Response(
            content=jpg_bytes,
            media_type="image/jpeg",
            headers={"Cache-Control": "public, max-age=1800", "X-Seraph-Source": "STScI-MAST"},
        )
    except ValueError as exc:
        raise HTTPException(422, str(exc)) from exc
    except Exception as exc:
        raise HTTPException(502, f"No se pudo obtener la vista previa oficial MAST: {str(exc)[:140]}") from exc


@app.get("/api/astro/fits/proxy")
async def astro_fits_proxy(request: Request, url: str):
    """Proxy SSRF-seguro para superponer archivos FITS científicos pequeños (<= 15 MB) directamente en Aladin Lite."""
    parsed = urlsplit(url)
    allowed_hosts = ("irsa.ipac.caltech.edu", "mast.stsci.edu", "archive.stsci.edu", "alasky.cds.unistra.fr", "gea.esac.esa.int")
    if parsed.scheme not in {"https", "http"} or not any(parsed.netloc.lower().endswith(h) for h in allowed_hosts):
        raise HTTPException(422, f"Dominio FITS no autorizado: {parsed.netloc}")
    chunks = bytearray()
    try:
        async with request.app.state.providers.http.stream("GET", url, timeout=22.0, follow_redirects=True) as resp:
            if resp.status_code != 200:
                raise HTTPException(502, f"Archivo remoto devolvió HTTP {resp.status_code}")
            async for chunk in resp.aiter_bytes(65536):
                chunks.extend(chunk)
                if len(chunks) > 15 * 1024 * 1024:
                    raise HTTPException(413, "El FITS excede 15 MB (límite Raspberry Pi 5).")
        return Response(content=bytes(chunks), media_type="application/fits", headers={"Cache-Control": "public, max-age=600"})
    except HTTPException:
        raise
    except Exception as exc:
        raise HTTPException(502, f"Error descargando FITS remoto: {str(exc)[:140]}") from exc


@app.get("/api/astro/resolve")
async def astro_resolve_endpoint(request: Request, q: str):
    return await resolve_astronomical_object(request.app.state.providers.http, q)


@app.get("/api/astro/identify")
async def astro_identify_endpoint(
    request: Request,
    ra: float,
    dec: float,
    fov_deg: float = 0.15,
    fov: float | None = None,
    radius_arcsec: float | None = None,
    check_pulsar: bool = False,
):
    return await identify_objects_at_coordinates(
        request.app.state.providers.http,
        ra_deg=ra,
        dec_deg=dec,
        fov_deg=fov if fov is not None else fov_deg,
        radius_arcsec=radius_arcsec,
        check_pulsar=check_pulsar,
    )


@app.get("/api/astro/irsa")
async def astro_irsa_endpoint(
    request: Request,
    ra: float | None = None,
    dec: float | None = None,
    target: str = "",
    radius_deg: float = 0.15,
    collection: str = "spherex_qr3",
    detector: int | None = None,
    limit: int = 16,
):
    obj_name = target
    if (ra is None or dec is None) and target:
        res = await resolve_astronomical_object(request.app.state.providers.http, target)
        if not res.get("ok"):
            return JSONResponse(status_code=422, content=res)
        ra, dec = res["ra_deg"], res["dec_deg"]
        obj_name = res.get("canonical_name", target)
    if ra is None or dec is None:
        return JSONResponse(status_code=422, content={"ok": False, "error": "Indica `target` o coordenadas `ra` y `dec`."})
    return await query_irsa_observations(
        request.app.state.providers.http,
        ra_deg=ra, dec_deg=dec, radius_deg=radius_deg, collection=collection, detector=detector, max_records=limit, object_name=obj_name,
    )


@app.get("/api/astro/irsa/discover")
async def astro_irsa_discover_endpoint(request: Request, keyword: str = "spherex"):
    return await discover_irsa_collections(request.app.state.providers.http, keyword=keyword)


class FitsInspectBody(BaseModel):
    url: str = Field(default="", max_length=1200)
    fits_url: str = Field(default="", max_length=1200)
    stretch: Literal["linear", "log", "asinh", "sqrt"] = "asinh"


@app.post("/api/astro/fits")
async def astro_fits_endpoint(body: FitsInspectBody, request: Request):
    target_url = (body.url or body.fits_url or "").strip()
    if len(target_url) < 8:
        raise HTTPException(422, "Indica `url` (o `fits_url`) del archivo FITS a analizar.")
    return await fetch_and_inspect_fits(request.app.state.providers.http, target_url, stretch=body.stretch)


@app.get("/api/astro/gaia")
async def astro_gaia_endpoint(
    request: Request,
    ra: float | None = None,
    dec: float | None = None,
    target: str = "",
    radius_arcmin: float = 5.0,
    limit: int = 20,
):
    obj_name = target
    if (ra is None or dec is None) and target:
        res = await resolve_astronomical_object(request.app.state.providers.http, target)
        if not res.get("ok"):
            return JSONResponse(status_code=422, content=res)
        ra, dec = res["ra_deg"], res["dec_deg"]
        obj_name = res.get("canonical_name", target)
    if ra is None or dec is None:
        return JSONResponse(status_code=422, content={"ok": False, "error": "Indica `target` o `ra` y `dec`."})
    out = await query_gaia_region(
        request.app.state.providers.http, ra_deg=ra, dec_deg=dec, radius_arcmin=radius_arcmin, limit=limit, object_name=obj_name,
    )
    if out.get("ok") and out.get("sources"):
        cmd_svg = render_cmd_svg(out["sources"], title=f"Diagrama Color–Magnitud · {obj_name or f'({ra:.3f}, {dec:+.3f})'}")
        if cmd_svg.get("ok"):
            out["cmd_chart"] = cmd_svg
    return out


class AstroRegionSpectrumBody(BaseModel):
    ra_deg: float | None = None
    dec_deg: float | None = None
    target: str = ""
    radius_arcsec: float = Field(default=25.0, ge=5.0, le=300.0)


@app.post("/api/astro/spectrum")
async def astro_region_spectrum_endpoint(body: AstroRegionSpectrumBody, request: Request):
    """Extrae una SED fotométrica calibrada real (Gaia DR3 + 2MASS + AllWISE en mJy) + cobertura SPHEREx IRSA + gráfica SVG."""
    ra = body.ra_deg
    dec = body.dec_deg
    obj_name = body.target.strip()
    if (ra is None or dec is None) and obj_name:
        res = await resolve_astronomical_object(request.app.state.providers.http, obj_name)
        if not res.get("ok"):
            return JSONResponse(status_code=422, content=res)
        ra, dec = float(res["ra_deg"]), float(res["dec_deg"])
        obj_name = res.get("canonical_name") or obj_name
    if ra is None or dec is None:
        return JSONResponse(status_code=422, content={"ok": False, "error": "Indica `ra_deg`/`dec_deg` o `target`."})
    http = request.app.state.providers.http
    sed_res, irsa_res = await asyncio.gather(
        query_multiband_sed_vizier(http, ra_deg=float(ra), dec_deg=float(dec), radius_arcsec=body.radius_arcsec, object_name=obj_name),
        query_irsa_observations(http, ra_deg=float(ra), dec_deg=float(dec), radius_deg=0.12, collection="spherex_qr3", object_name=obj_name),
    )
    spherex_count = int(irsa_res.get("count") or 0) if isinstance(irsa_res, dict) and irsa_res.get("ok") else 0
    sed_res["spherex_irsa_count"] = spherex_count
    sed_res["spherex_detector_coverage"] = irsa_res.get("detector_coverage") if isinstance(irsa_res, dict) else {}
    if sed_res.get("ok"):
        sed_res["chart"] = render_spectrum_svg(
            sed_res["spectrum"],
            title=f"Espectro / SED calibrado · {sed_res['object_name']}",
            subtitle=f"ICRS AR {sed_res['sky']['ra_deg']}°, Dec {sed_res['sky']['dec_deg']}° · {sed_res['valid_channels']}/{sed_res['total_channels']} bandas reales · IRSA SPHEREx: {spherex_count} obs.",
            x_label="Longitud de onda (µm)",
            y_label="Densidad de flujo Fν",
            units="mJy",
            provenance="VizieR CfA (Gaia DR3 + 2MASS + AllWISE)",
            gap_threshold_um=3.8,
        )
    return sed_res


@app.get("/api/astro/exoplanets")
async def astro_exoplanets_endpoint(request: Request, q: str, table: str = "pscomppars", limit: int = 12):
    return await query_exoplanets(request.app.state.providers.http, query=q, table=table, limit=limit)


@app.get("/api/astro/vizier")
async def astro_vizier_endpoint(request: Request, ra: float, dec: float, radius_arcmin: float = 5.0, catalog: str = "II/246/out", limit: int = 15):
    return await query_vizier_catalog(request.app.state.providers.http, ra_deg=ra, dec_deg=dec, radius_arcmin=radius_arcmin, catalog=catalog, limit=limit)


@app.get("/api/astro/horizons")
async def astro_horizons_endpoint(request: Request, body: str = "Mars", center: str = "500@10", epoch: str = ""):
    return await query_horizons_vectors(request.app.state.providers.http, body=body, center=center, epoch_utc=epoch)


# ==============================================================================
# MESA CIENTÍFICA KRONOX (SPHEREx 102 ch, FITS multi-HDU, E1, E2, Fotometría WCS)
# ==============================================================================

@app.get("/api/astro/kronox/assets")
async def kronox_assets_endpoint():
    return await asyncio.to_thread(discover_kronox_assets)


@app.get("/api/astro/kronox/cube")
async def kronox_cube_endpoint():
    try:
        return await asyncio.to_thread(get_spherex_cube_summary)
    except FileNotFoundError as exc:
        raise HTTPException(404, str(exc)) from exc


class KronoxRgbBody(BaseModel):
    r_idx: int = Field(default=15, ge=0, le=101)
    g_idx: int = Field(default=8, ge=0, le=101)
    b_idx: int = Field(default=1, ge=0, le=101)
    stretch: Literal["linear", "log", "asinh", "sqrt"] = "asinh"
    p_low: float = Field(default=1.5, ge=0.0, le=49.0)
    p_high: float = Field(default=99.2, ge=50.0, le=100.0)
    brightness: float = Field(default=0.0, ge=-0.5, le=0.5)
    contrast: float = Field(default=1.0, ge=0.25, le=3.0)


@app.post("/api/astro/kronox/rgb")
async def kronox_rgb_endpoint(body: KronoxRgbBody):
    return await asyncio.to_thread(
        compose_spherex_rgb,
        r_idx=body.r_idx,
        g_idx=body.g_idx,
        b_idx=body.b_idx,
        stretch=body.stretch,
        p_low=body.p_low,
        p_high=body.p_high,
        brightness=body.brightness,
        contrast=body.contrast,
    )


class KronoxSpectrumBody(BaseModel):
    x: float | None = None
    y: float | None = None
    ra_deg: float | None = None
    dec_deg: float | None = None
    radius_px: float = Field(default=2.5, ge=0.5, le=20.0)
    subtract_zodi: bool = True


@app.post("/api/astro/kronox/spectrum")
async def kronox_spectrum_endpoint(body: KronoxSpectrumBody):
    return await asyncio.to_thread(
        extract_spherex_spectrum,
        x=body.x, y=body.y, ra_deg=body.ra_deg, dec_deg=body.dec_deg,
        radius_px=body.radius_px, subtract_zodi=body.subtract_zodi,
    )


class KronoxE1Body(BaseModel):
    seed_x: int | None = None
    seed_y: int | None = None
    ra_deg: float | None = None
    dec_deg: float | None = None
    threshold: float = Field(default=0.72, ge=-1.0, le=0.999)
    opacity: float = Field(default=0.72, ge=0.0, le=1.0)
    dataset: Literal["v2", "temporal"] = "v2"
    subspace: Literal["all", "sed", "morf", "flux"] = "all"
    mode: Literal["similarity", "knn", "surprise", "pca_rgb"] = "similarity"
    k_clusters: int = Field(default=6, ge=2, le=10)


@app.post("/api/astro/kronox/e1")
async def kronox_e1_endpoint(body: KronoxE1Body):
    return await asyncio.to_thread(
        run_e1_similarity,
        seed_x=body.seed_x, seed_y=body.seed_y, ra_deg=body.ra_deg, dec_deg=body.dec_deg,
        threshold=body.threshold, opacity=body.opacity, dataset=body.dataset,
        subspace=body.subspace, mode=body.mode, k_clusters=body.k_clusters,
    )


@app.get("/api/astro/kronox/e2")
async def kronox_e2_endpoint(detector: str = "det1", x: int | None = None, y: int | None = None, mode: str = "B"):
    return await asyncio.to_thread(run_e2_temporal, detector=detector, x=x, y=y, mode=mode)


@app.get("/api/astro/kronox/benchmark")
async def kronox_benchmark_endpoint(sample_size: int = 500):
    return await asyncio.to_thread(benchmark_kronox_autoencoder, sample_size=max(100, min(1500, sample_size)))


class KronoxAutoRegionBody(BaseModel):
    x: int | None = None
    y: int | None = None
    ra_deg: float | None = None
    dec_deg: float | None = None
    threshold: float = Field(default=0.80, ge=-1.0, le=0.999)
    subspace: Literal["all", "sed", "morf", "flux"] = "all"


@app.post("/api/astro/kronox/analyze_region")
async def kronox_analyze_region_endpoint(body: KronoxAutoRegionBody):
    return await asyncio.to_thread(
        analyze_kronox_region_auto,
        x=body.x, y=body.y, ra_deg=body.ra_deg, dec_deg=body.dec_deg,
        threshold=body.threshold, subspace=body.subspace,
    )


class KronoxSourcesBody(BaseModel):
    band_index: int = Field(default=8, ge=0, le=101)
    sigma_threshold: float = Field(default=4.0, ge=1.5, le=20.0)
    max_sources: int = Field(default=20, ge=1, le=60)
    near_x: float | None = None
    near_y: float | None = None
    search_radius_px: float = Field(default=14.0, ge=2.0, le=60.0)


@app.post("/api/astro/kronox/sources")
async def kronox_sources_endpoint(body: KronoxSourcesBody):
    return await asyncio.to_thread(
        detect_sources_in_bundle,
        band_index=body.band_index, sigma_threshold=body.sigma_threshold,
        max_sources=body.max_sources, near_x=body.near_x, near_y=body.near_y,
        search_radius_px=body.search_radius_px,
    )


class KronoxPhotometryBody(BaseModel):
    x: float
    y: float
    r_ap_px: float = Field(default=3.5, ge=1.0, le=20.0)
    r_in_px: float = Field(default=5.5, ge=2.0, le=30.0)
    r_out_px: float = Field(default=8.5, ge=3.5, le=45.0)
    band_index: int = Field(default=8, ge=0, le=101)


@app.post("/api/astro/kronox/photometry")
async def kronox_photometry_endpoint(body: KronoxPhotometryBody):
    return await asyncio.to_thread(
        aperture_photometry_in_bundle,
        x=body.x, y=body.y, r_ap_px=body.r_ap_px,
        r_in_px=body.r_in_px, r_out_px=body.r_out_px, band_index=body.band_index,
    )


class KronoxCompareBody(BaseModel):
    ap1: dict[str, Any]
    ap2: dict[str, Any]
    band_index: int = Field(default=8, ge=0, le=101)


@app.post("/api/astro/kronox/compare")
async def kronox_compare_endpoint(body: KronoxCompareBody):
    return await asyncio.to_thread(compare_two_apertures, ap1=body.ap1, ap2=body.ap2, band_index=body.band_index)


@app.post("/api/astro/kronox/fits/upload")
async def kronox_fits_upload_endpoint(file: UploadFile = File(), stretch: str = Form(default="asinh")):
    try:
        raw = await file.read(15 * 1024 * 1024 + 1)
        if len(raw) > 15 * 1024 * 1024:
            raise HTTPException(413, "El archivo FITS supera 15 MB (límite Raspberry Pi 5).")
        return await asyncio.to_thread(inspect_local_or_uploaded_fits, raw, filename=file.filename or "upload.fits", stretch=stretch)
    except HTTPException:
        raise
    except Exception as exc:
        raise HTTPException(422, f"No se pudo analizar el archivo FITS: {str(exc)[:160]}") from exc
    finally:
        await file.close()


class KronoxReportBody(BaseModel):
    format: Literal["json", "csv", "md"] = "json"
    payload: dict[str, Any] = Field(default_factory=dict)


@app.post("/api/astro/kronox/report")
async def kronox_report_endpoint(body: KronoxReportBody):
    content, media = await asyncio.to_thread(build_scientific_report, body.payload, fmt=body.format)
    ext = body.format
    return Response(
        content=content.encode("utf-8"),
        media_type=media,
        headers={"Content-Disposition": f'attachment; filename="seraph_observatory_report.{ext}"'},
    )


# ==============================================================================
# MOTOR DE MECÁNICA DE FLUIDOS (HIDRÁULICA 1D + NAVIER–STOKES 2D)
# ==============================================================================

from .cognitive.fluids_1d import (
    build_fluid_1d_simulation_spec,
    solve_circuit_1d,
    solve_ideal_bernoulli,
)
from .cognitive.fluids_2d import (
    build_fluid_2d_simulation_spec,
    fluid_2d_jobs,
    run_poiseuille_mesh_convergence,
    sample_probe_2d,
)


class Fluid1DSolveBody(BaseModel):
    params: dict[str, Any] = Field(default_factory=dict)
    previous_result: dict[str, Any] | None = None
    sim_id: str | None = None
    save: bool = False


@app.post("/api/fluids/1d/solve")
async def fluid_1d_solve_endpoint(body: Fluid1DSolveBody, request: Request):
    try:
        spec = await asyncio.to_thread(
            build_fluid_1d_simulation_spec,
            body.params,
            sim_id=body.sim_id,
            previous_result=body.previous_result,
        )
        spec = enrich_simulation_math(spec)
        if body.save:
            spec = await asyncio.to_thread(request.app.state.profile.save_simulation, spec)
        request.app.state.last_lab_simulation = spec
        return {"ok": True, "simulation": spec, "fluid_1d": spec["fluid_1d"]}
    except ValueError as exc:
        raise HTTPException(422, str(exc)) from exc


class FluidBernoulliBody(BaseModel):
    rho: float = 1000.0
    g: float = 9.81
    alpha1: float = 1.0
    alpha2: float = 1.0
    z1_m: float = 0.0
    z2_m: float = 0.0
    p1_pa: float | None = 101325.0
    p2_pa: float | None = None
    v1_m_s: float | None = None
    v2_m_s: float | None = None
    d1_m: float | None = None
    d2_m: float | None = None
    q_m3_s: float | None = None
    pressure_ref: str = "absolute"
    p_atm_pa: float = 101325.0


@app.post("/api/fluids/1d/bernoulli")
async def fluid_bernoulli_endpoint(body: FluidBernoulliBody):
    try:
        return await asyncio.to_thread(solve_ideal_bernoulli, **body.model_dump())
    except ValueError as exc:
        raise HTTPException(422, str(exc)) from exc


class Fluid2DRunBody(BaseModel):
    case: Literal["lid_driven_cavity", "poiseuille_channel"] = "lid_driven_cavity"
    params: dict[str, Any] = Field(default_factory=dict)
    session_key: str = Field(default="default", max_length=64)
    sync: bool = False


@app.post("/api/fluids/2d/run")
async def fluid_2d_run_endpoint(body: Fluid2DRunBody, request: Request):
    try:
        if body.sync:
            p = dict(body.params)
            p["case"] = body.case
            spec = await asyncio.to_thread(build_fluid_2d_simulation_spec, p)
            spec = enrich_simulation_math(spec)
            request.app.state.last_lab_simulation = spec
            return {"ok": True, "status": "completed", "simulation": spec, "result": spec["fluid_2d"]}
        status = fluid_2d_jobs.start_job(body.case, body.params, session_key=body.session_key)
        return status
    except ValueError as exc:
        raise HTTPException(422, str(exc)) from exc


@app.get("/api/fluids/2d/status/{job_id}")
async def fluid_2d_status_endpoint(job_id: str):
    return fluid_2d_jobs.get_status(job_id)


@app.post("/api/fluids/2d/cancel/{job_id}")
async def fluid_2d_cancel_endpoint(job_id: str):
    return fluid_2d_jobs.cancel(job_id)


class Fluid2DProbeBody(BaseModel):
    job_id: str | None = None
    x_norm: float = Field(ge=0.0, le=1.0)
    y_norm: float = Field(ge=0.0, le=1.0)


@app.post("/api/fluids/2d/probe")
async def fluid_2d_probe_endpoint(body: Fluid2DProbeBody, request: Request):
    res = None
    if body.job_id:
        st = fluid_2d_jobs.get_status(body.job_id)
        res = st.get("result")
    if res is None:
        last_sim = getattr(request.app.state, "last_lab_simulation", None)
        if isinstance(last_sim, dict) and last_sim.get("fluid_2d"):
            res = last_sim["fluid_2d"]
    if not res:
        raise HTTPException(404, "No hay un campo 2D de Navier–Stokes activo para muestrear.")
    return {"ok": True, "probe": sample_probe_2d(res, body.x_norm, body.y_norm)}


class Fluid2DConvBody(BaseModel):
    height_m: float = 0.01
    mu: float = 0.001
    rho: float = 1000.0
    dp_dx_neg_pa_m: float = 0.12
    grids: list[int] = Field(default_factory=lambda: [12, 24, 48])


@app.post("/api/fluids/2d/convergence")
async def fluid_2d_convergence_endpoint(body: Fluid2DConvBody):
    grids = tuple(max(8, min(64, int(g))) for g in body.grids[:4])
    return await asyncio.to_thread(
        run_poiseuille_mesh_convergence,
        height_m=body.height_m,
        mu=body.mu,
        rho=body.rho,
        dp_dx_neg_pa_m=body.dp_dx_neg_pa_m,
        grids=grids,
    )


# ==============================================================================
# BÚSQUEDA EXTERNA SEGURA Y NAVEGADOR CONTROLADO (Secciones 27-29)
# ==============================================================================

class WebSearchBody(BaseModel):
    query: str = Field(min_length=2, max_length=400)
    urls: list[str] = Field(default_factory=list)


@app.post("/api/web/search")
async def web_search_endpoint(body: WebSearchBody, request: Request):
    return await web_search_external(
        request.app.state.providers.http,
        body.query,
        urls=body.urls or None,
        profile=request.app.state.profile,
    )


class WebInspectBody(BaseModel):
    url: str = Field(min_length=4, max_length=1200)


@app.post("/api/web/inspect")
async def web_inspect_endpoint(body: WebInspectBody, request: Request):
    return await inspect_public_url(request.app.state.providers.http, body.url)


class SpeechQABody(BaseModel):
    text: str = Field(min_length=1, max_length=2500)
    provider: str = Field(default="fish", pattern=r"^(fish|piper|google|local|windows)$")
    mode: str = Field(default="natural", pattern=r"^(natural|exact_math)$")
    lang: str = Field(default="es", pattern=r"^(es|en|fr)$")
    run_tts: bool = True
    run_stt: bool = True


class EducationStateUpdate(BaseModel):
    interaction_mode: str | None = None
    active_learner_id: str | None = None
    learner_level: str | None = None
    learner_discipline: str | None = None
    safe_mode_enabled: bool | None = None
    voice_policy: str | None = None


class LearnerUpsertBody(BaseModel):
    learner_id: str = Field(min_length=1, max_length=40)
    name: str = Field(min_length=1, max_length=80)
    level: str = "principiante"
    discipline: str = "general"
    goals: list[str] | None = None
    activate: bool = True


class LearnerFeedbackBody(BaseModel):
    learner_id: str | None = None
    concept: str = Field(min_length=1, max_length=100)
    understood: bool
    note: str = ""


class CalculusAnalyzeBody(BaseModel):
    expr: str = Field(default="x**2", min_length=1, max_length=360)
    var: str = Field(default="x", max_length=4)
    lab_mode: str = "explore"
    params: dict[str, float] = Field(default_factory=dict)
    x0: float = 1.0
    h: float = 1.0
    xmin: float = -5.0
    xmax: float = 5.0
    ymin: float | None = None
    ymax: float | None = None
    show_derivative: bool = True
    show_second_derivative: bool = False
    show_tangent: bool = True
    show_secant: bool = False
    show_critical: bool = True
    show_inflection: bool = False
    show_asymptotes: bool = True
    taylor_order: int = 0
    taylor_orders: list[int] = Field(default_factory=list)
    compare_exprs: list[str] = Field(default_factory=list)
    highlight_region: str = "none"
    mvt_interval: list[float] | None = None
    opt_interval: list[float] | None = None
    transform_enabled: bool = False
    transform_kind: str = "affine"
    transform_A: float = 1.0
    transform_B: float = 1.0
    transform_H: float = 0.0
    transform_K: float = 0.0
    transform_aux_expr: str = "x**2"
    limit_point: str = "0"
    limit_delta_left: float = 0.5
    limit_delta_right: float = 0.5
    epsilon_delta_enabled: bool = False
    epsilon: float = 0.5
    delta: float = 0.25
    animation: dict[str, Any] = Field(default_factory=dict)
    physical_context: str = ""
    rev: int = 0


class CalculusLimitBody(BaseModel):
    expr: str = Field(min_length=1, max_length=260)
    point: str | float = 0.0
    direction: str = "+-"
    var: str = "x"
    params: dict[str, float] = Field(default_factory=dict)


class CalculusDerivativeBody(BaseModel):
    expr: str = Field(default="x**2", max_length=260)
    var: str = "x"
    order: int = Field(default=1, ge=1, le=6)
    point: float | None = None
    params: dict[str, float] = Field(default_factory=dict)
    implicit_equation: str = ""


@app.post("/api/calculus/analyze")
async def calculus_analyze_endpoint(body: CalculusAnalyzeBody):
    from .cognitive.calculus_engine import CalculusWorkbenchState, analyze_and_build_workbench

    try:
        st = CalculusWorkbenchState(
            expr=body.expr,
            var=body.var,
            lab_mode=body.lab_mode,
            params=dict(body.params),
            x0=body.x0,
            h=body.h,
            xmin=body.xmin,
            xmax=body.xmax,
            ymin=body.ymin,
            ymax=body.ymax,
            show_derivative=body.show_derivative,
            show_second_derivative=body.show_second_derivative,
            show_tangent=body.show_tangent,
            show_secant=body.show_secant,
            show_critical=body.show_critical,
            show_inflection=body.show_inflection,
            show_asymptotes=body.show_asymptotes,
            taylor_order=body.taylor_order,
            taylor_orders=list(body.taylor_orders),
            compare_exprs=list(body.compare_exprs),
            highlight_region=body.highlight_region,
            mvt_interval=list(body.mvt_interval) if body.mvt_interval else None,
            opt_interval=list(body.opt_interval) if body.opt_interval else None,
            transform_enabled=body.transform_enabled,
            transform_kind=body.transform_kind,
            transform_A=body.transform_A,
            transform_B=body.transform_B,
            transform_H=body.transform_H,
            transform_K=body.transform_K,
            transform_aux_expr=body.transform_aux_expr,
            limit_point=str(body.limit_point),
            limit_delta_left=body.limit_delta_left,
            limit_delta_right=body.limit_delta_right,
            epsilon_delta_enabled=body.epsilon_delta_enabled,
            epsilon=body.epsilon,
            delta=body.delta,
            animation=dict(body.animation) if body.animation else {"active": False, "param": "h", "from": 2.0, "to": 0.02, "speed": 1.0, "direction": "forward"},
            physical_context=body.physical_context,
            rev=body.rev,
        )
        return await asyncio.to_thread(analyze_and_build_workbench, st)
    except ValueError as exc:
        raise HTTPException(422, str(exc)) from exc


@app.post("/api/calculus/limit")
async def calculus_limit_endpoint(body: CalculusLimitBody):
    from .cognitive.calculus_engine import compute_limit_analysis

    try:
        return await asyncio.to_thread(
            compute_limit_analysis, body.expr, point=body.point, direction=body.direction, var=body.var, params=body.params
        )
    except ValueError as exc:
        raise HTTPException(422, str(exc)) from exc


@app.post("/api/calculus/derivative")
async def calculus_derivative_endpoint(body: CalculusDerivativeBody):
    from .cognitive.calculus_engine import compute_derivative_analysis

    try:
        return await asyncio.to_thread(
            compute_derivative_analysis,
            body.expr,
            var=body.var,
            order=body.order,
            point=body.point,
            params=body.params,
            implicit_equation=body.implicit_equation,
        )
    except ValueError as exc:
        raise HTTPException(422, str(exc)) from exc


@app.get("/api/education/state")
def get_education_state():
    from .cognitive.adaptive_pedagogy import education_manager

    return education_manager.snapshot()


@app.put("/api/education/state")
def put_education_state(body: EducationStateUpdate):
    from .cognitive.adaptive_pedagogy import education_manager

    snap = education_manager.update_state(
        interaction_mode=body.interaction_mode,
        active_learner_id=body.active_learner_id,
        learner_level=body.learner_level,
        learner_discipline=body.learner_discipline,
        safe_mode_enabled=body.safe_mode_enabled,
        voice_policy=body.voice_policy,
    )
    # Aplicar política inmediata del modo seguro de clase sobre TTSManager si corresponde
    if snap["safe_mode"]["enabled"] and snap["safe_mode"]["voice_policy"] == "piper_only":
        tts_manager.set_provider_override("piper")
    elif not snap["safe_mode"]["enabled"] and tts_manager.manual_override == "piper":
        tts_manager.set_provider_override("auto")
    return snap


@app.post("/api/education/learner")
def upsert_education_learner(body: LearnerUpsertBody):
    from .cognitive.adaptive_pedagogy import education_manager

    return education_manager.upsert_learner(
        learner_id=body.learner_id,
        name=body.name,
        level=body.level,
        discipline=body.discipline,
        goals=body.goals,
        activate=body.activate,
    )


@app.post("/api/education/feedback")
def record_education_feedback(body: LearnerFeedbackBody):
    from .cognitive.adaptive_pedagogy import education_manager

    return education_manager.record_explicit_feedback(
        learner_id=body.learner_id,
        concept=body.concept,
        understood=body.understood,
        note=body.note,
    )


@app.get("/api/cognitive/providers")
async def cognitive_providers_status(request: Request, refresh: bool = False):
    snap = cognitive_router.status_snapshot(profile=request.app.state.profile)
    if refresh:
        await cognitive_router.discover_gemini_models(request.app.state.providers.http, force=True)
        await cognitive_router.discover_openai_models_cached(request.app.state.providers.http, force=True)
        snap = cognitive_router.status_snapshot(profile=request.app.state.profile)
    return snap


@app.get("/api/realtime/prototype-status")
async def realtime_prototype_status(request: Request):
    from .cognitive.realtime_prototype import evaluate_realtime_availability

    return await evaluate_realtime_availability(request.app.state.providers.http)


class TurnProfileBody(BaseModel):
    profile: str = Field(default="auto", max_length=40)


@app.get("/api/cognitive/architecture")
async def cognitive_architecture_status(request: Request):
    """Expone la arquitectura cognitiva híbrida de 3 capas, detección de turno Smart Turn v3,
    motor multilingüe (7+ idiomas), expresividad de 10 estados y perfil de recursos."""
    from .cognitive.hybrid_orchestrator import detect_hardware_profile
    from .cognitive.multilingual import SUPPORTED_LANGUAGES
    from .cognitive.realtime_engine import gemini_live_adapter
    from .cognitive.turn_detector import smart_turn_endpointer
    from .cognitive.visual_state import EXPRESSIVE_STATES

    last_snap = getattr(request.app.state, "last_hybrid_snapshot", None)
    if isinstance(last_snap, dict):
        base = dict(last_snap)
    else:
        base = {
            "entity": "SERAPH (single unified identity across 3 cognitive layers)",
            "active_layer": "REFLEX",
            "last_routing": {},
            "layers": {
                "A_reflex": {
                    "name": "SERAPH Reflex Engine",
                    "scope": "3D pinch/zoom/pan gestures, multilingual STOP/PAUSE/RESUME, Chronos, Math Studio fast DSL",
                    "target_latency_ms": "100-300",
                    "healthy": True,
                },
                "B_realtime": {
                    "name": "SERAPH Realtime Conversation Engine",
                    "scope": "Low-latency natural conversation, greetings, jokes, 7+ languages, barge-in, auto-escalation",
                    "target_ttfa_s": "0.8-2.0",
                    "healthy": True,
                    "gemini_live": gemini_live_adapter.status(),
                },
                "C_scientific": {
                    "name": "SERAPH Scientific Cognition Engine",
                    "scope": "SymPy CAS, RK4 3-body & physics simulations, Math Studio, Calculus Lab, Aladin Lite, Fluids, Code",
                    "healthy": True,
                },
            },
            "turn_detection": smart_turn_endpointer.status(),
            "hardware": detect_hardware_profile(),
            "subsystems": {
                "reflex_engine": {"ok": True, "detail": "Local determinista activo"},
                "realtime_engine": {"ok": True, "detail": "Streaming híbrido activo"},
                "scientific_engine": {"ok": True, "detail": "SymPy + NumPy + herramientas científicas activas"},
                "vision_camera": {"ok": True, "detail": "Aislada en navegador/worker"},
            },
            "background_tasks": [],
            "latest_scientific_results": [],
        }
    base["ok"] = True
    base["supported_languages"] = list(SUPPORTED_LANGUAGES.keys())
    base["expressive_states"] = list(EXPRESSIVE_STATES)
    base["default_turn_profile"] = getattr(request.app.state, "default_turn_profile", "auto")
    base["active_tts_provider"] = tts_manager.active_provider
    return base


@app.post("/api/cognitive/turn-profile")
async def set_default_turn_profile(body: TurnProfileBody, request: Request):
    from .cognitive.turn_detector import smart_turn_endpointer

    resolved = smart_turn_endpointer.resolve_profile(body.profile)
    request.app.state.default_turn_profile = resolved["name"]
    return {
        "ok": True,
        "profile": resolved["name"],
        "config": resolved,
        "turn_detection": smart_turn_endpointer.status(),
    }


class ConferenceModeBody(BaseModel):
    enabled: bool = True
    silent_work: bool = False
    topic: str = Field(default="", max_length=140)


@app.get("/api/conference/status")
async def conference_mode_status(request: Request):
    """Expone el estado actual del modo CONFERENCE (Sección 7)."""
    snap = getattr(request.app.state, "last_hybrid_snapshot", None) or {}
    conf = snap.get("conference") or getattr(request.app.state, "conference_defaults", None) or {
        "enabled": False,
        "mode": "NORMAL",
        "silent_work": False,
        "ptt_active": False,
        "topic": "Exposición científica",
        "ignored_count": 0,
        "interventions_count": 0,
        "passive_notes_count": 0,
        "ready_results": [],
        "unseen_results_count": 0,
    }
    return {"ok": True, "conference": conf}


@app.post("/api/conference/mode")
async def set_conference_mode_defaults(body: ConferenceModeBody, request: Request):
    conf = {
        "enabled": bool(body.enabled),
        "mode": "CONFERENCE" if body.enabled else "NORMAL",
        "silent_work": bool(body.silent_work),
        "topic": body.topic or "Exposición científica",
    }
    request.app.state.conference_defaults = conf
    return {"ok": True, "conference": conf}


@app.get("/api/tasks")
async def active_tasks_status(request: Request):
    """Expone el estado persistente del CognitiveTaskManager y los 4 subsistemas desacoplados."""
    snap = getattr(request.app.state, "last_hybrid_snapshot", None) or {}
    return {
        "ok": True,
        "subsystems": snap.get("subsystems_decoupled") or {
            "audio_input": "IDLE",
            "cognitive": "IDLE",
            "tools": "IDLE",
            "audio_output": "IDLE",
            "dictation_mode": False,
            "active_tasks_count": 0,
        },
        "tasks": snap.get("tasks_snapshot") or {
            "manager_state": "IDLE",
            "active_task_id": None,
            "active_count": 0,
            "tasks": [],
        },
    }


@app.get("/api/speech/diagnostics")
def speech_diagnostics(limit: int = 25):
    from .cognitive.phonetic_dict import all_phonetic_entries
    from .cognitive.usse import get_recent_speech_traces
    from .telemetry import metrics_snapshot

    tel = metrics_snapshot()
    return {
        "ok": True,
        "engine": "USSE V4 (Dual Semantic + Universal Communication + KaTeX/SRE + Phonetic Adapters)",
        "active_provider": tts_manager.active_provider,
        "provider_order": tts_manager.provider_order(),
        "fish_model": config.FISH_MODEL,
        "fish_reference_id": config.FISH_REFERENCE_ID,
        "phonetic_entries_count": len(all_phonetic_entries()),
        "latency_stages": tel.get("stages", {}),
        "traces": get_recent_speech_traces(limit=limit),
    }


@app.post("/api/speech/qa")
async def speech_qa_endpoint(body: SpeechQABody, request: Request):
    from .cognitive.speech_qa import run_speech_qa

    return await run_speech_qa(
        request.app.state.providers,
        body.text,
        provider=body.provider,
        mode=body.mode,
        lang=body.lang,
        run_tts=body.run_tts,
        run_stt=body.run_stt,
    )


# ==============================================================================
# WEBSOCKET PRINCIPAL
# ==============================================================================

@app.get("/api/hil/ports")
def hil_ports():
    from serial.tools.list_ports import comports
    return {"ports": [{"device": p.device, "description": p.description} for p in comports()]}


@app.websocket("/ws/hil")
async def hil_socket(socket: WebSocket):
    if not same_origin(socket.headers):
        await socket.close(code=1008)
        return
    from .hil.api import serve
    await serve(socket)


@app.websocket("/ws/archive")
async def archive_socket(socket: WebSocket):
    from .neural_archive.api import serve_archive_ws
    await serve_archive_ws(socket)


@app.websocket("/ws")
async def chat(socket: WebSocket):
    if not same_origin(socket.headers):
        await socket.close(code=1008)
        return
    await socket.accept()
    session = Session(socket, socket.app.state.providers, socket.app.state.profile)
    session.app_state = socket.app.state
    session.turn_profile = getattr(socket.app.state, "default_turn_profile", "auto")
    session.temporal = getattr(socket.app.state, "temporal", None)
    session.events = getattr(socket.app.state, "events", None)
    session.gestures = getattr(socket.app.state, "gestures", None)
    if session.events is not None:
        session.events.register_session(session)
    try:
        await session.send("ready")
        while True:
            message = await socket.receive()
            if message["type"] == "websocket.disconnect":
                break
            try:
                if message.get("bytes") is not None:
                    await session.audio(message["bytes"])
                else:
                    raw = message["text"]
                    if len(raw) > 20000:
                        raise ValueError("Mensaje demasiado largo.")
                    action = json.loads(raw)
                    if not isinstance(action, dict):
                        raise ValueError("Formato de mensaje incorrecto.")
                    await session.control(action)
            except (ValueError, Fault) as exc:
                record(session.turn, "entrada", 0, "error", type(exc).__name__)
                await session.send("error", message=str(exc))
    except WebSocketDisconnect:
        pass
    finally:
        if session.events is not None:
            session.events.unregister_session(session)
        await session.close()
