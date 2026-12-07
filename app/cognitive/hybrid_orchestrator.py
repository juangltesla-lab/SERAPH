"""Orquestador Cognitivo Híbrido de 3 Capas + Aislamiento Computacional y Tareas Científicas Concurrentes.

Capas unificadas bajo una sola entidad (SERAPH):
  A) SERAPH Reflex Engine — reacciones inmediatas locales (< 100–300 ms).
  B) SERAPH Realtime Conversation Engine — conversación fluida multilingüe de baja latencia.
  C) SERAPH Scientific Cognition Engine — razonamiento profundo, SymPy, simulaciones RK4, astronomía y herramientas.

Garantías (Secciones 4 y 11):
- Estado compartido (identidad, personalidad, memoria, herramientas, sensores, tareas y resultados científicos).
- Concurrencia segura: una simulación científica pesada (p. ej. 3 cuerpos RK4) se ejecuta en segundo plano
  sin bloquear preguntas breves ni cambios de idioma, y entrega su resultado sin superposición de voz.
- Aislamiento de fallos: si falla la cámara o el motor conversacional en tiempo real, el núcleo científico
  permanece 100 % operativo.
- Gobernanza de recursos compatible con portátil de desarrollo y Raspberry Pi 5 (8 GB).
"""
from __future__ import annotations

import asyncio
import os
import platform
import time
from dataclasses import asdict, dataclass, field
from typing import Any, Awaitable, Callable
from uuid import uuid4

from .realtime_engine import classify_cognitive_layer, gemini_live_adapter
from .turn_detector import smart_turn_endpointer


def detect_hardware_profile() -> dict[str, Any]:
    """Detecta si ejecutamos en Raspberry Pi 5 / ARM embebido o portátil de desarrollo."""
    arch = (platform.machine() or "").lower()
    cpus = os.cpu_count() or 4
    is_arm = "arm" in arch or "aarch64" in arch
    env_prof = os.getenv("SERAPH_PERF_PROFILE", "").strip().lower()
    if env_prof in {"rpi5", "embedded", "balanced", "desktop"}:
        profile = env_prof
    elif is_arm or cpus <= 4:
        profile = "rpi5" if is_arm else "balanced"
    else:
        profile = "desktop"
    max_bg = 1 if profile in {"rpi5", "embedded"} else 2
    return {
        "profile": profile,
        "arch": arch,
        "cpu_count": cpus,
        "max_concurrent_science_jobs": max_bg,
        "smart_turn_idle_unload_s": 300.0 if profile in {"rpi5", "embedded"} else 900.0,
    }


@dataclass
class BackgroundScienceTask:
    task_id: str
    title: str
    kind: str
    status: str = "queued"  # queued | running | completed | failed | cancelled
    created_at: float = field(default_factory=time.time)
    started_at: float = 0.0
    finished_at: float = 0.0
    duration_ms: float = 0.0
    summary: str = ""
    result: dict[str, Any] | None = None
    error: str = ""

    def to_public_dict(self) -> dict[str, Any]:
        d = asdict(self)
        # No duplicar trayectorias enormes en snapshots de estado
        if isinstance(d.get("result"), dict):
            d["result_metrics"] = d["result"].get("metrics") or {}
            d["result_title"] = d["result"].get("title") or self.title
            d.pop("result", None)
        return d


class ResourceGovernor:
    """Gestiona cuotas de concurrencia, salud de subsistemas y suspensión de modelos inactivos."""

    def __init__(self) -> None:
        self.hw = detect_hardware_profile()
        self.subsystem_health: dict[str, dict[str, Any]] = {
            "reflex_engine": {"ok": True, "detail": "Local determinista activo"},
            "realtime_engine": {"ok": True, "detail": "Streaming híbrido activo"},
            "scientific_engine": {"ok": True, "detail": "SymPy + NumPy + herramientas científicas activas"},
            "vision_camera": {"ok": True, "detail": "Aislada en navegador/worker"},
        }

    def mark_subsystem(self, name: str, ok: bool, detail: str = "") -> None:
        if name not in self.subsystem_health:
            self.subsystem_health[name] = {}
        self.subsystem_health[name] = {"ok": bool(ok), "detail": detail, "updated_at": time.time()}

    def can_use_scientific_core(self) -> bool:
        """El núcleo científico permanece operativo incluso si fallan cámara o motor realtime (Prueba J)."""
        return bool(self.subsystem_health.get("scientific_engine", {}).get("ok", True))

    def maintain_idle_resources(self) -> dict[str, Any]:
        unloaded_st = smart_turn_endpointer.unload_if_idle(self.hw["smart_turn_idle_unload_s"])
        return {"smart_turn_unloaded": unloaded_st, "profile": self.hw["profile"]}


class HybridCognitiveOrchestrator:
    """Orquestador central que une las 3 capas de SERAPH compartiendo contexto, memoria y herramientas."""

    def __init__(self, core_orchestrator, providers, profile) -> None:
        self.core = core_orchestrator
        self.providers = providers
        self.profile = profile
        self.governor = ResourceGovernor()
        self._sem = asyncio.Semaphore(self.governor.hw["max_concurrent_science_jobs"])
        self._bg_tasks: dict[str, BackgroundScienceTask] = {}
        self._bg_handles: dict[str, asyncio.Task] = {}
        self.latest_scientific_results: list[dict[str, Any]] = []
        self.active_layer: str = "REFLEX"
        self.last_routing: dict[str, Any] = {}

    def route_turn(
        self,
        text: str,
        *,
        fast_match: dict[str, Any] | None = None,
        plan=None,
        has_tools: bool = False,
        active_science_context: bool = False,
    ) -> dict[str, Any]:
        # Si el motor realtime se marcó degradado/fallido, delegar limpiamente al núcleo científico (Prueba J)
        decision = classify_cognitive_layer(
            text,
            fast_match=fast_match,
            plan=plan,
            has_tools=has_tools,
            active_science_context=active_science_context,
        )
        if decision["layer"] == "REALTIME_CONVERSATION" and not self.governor.subsystem_health["realtime_engine"]["ok"]:
            decision = dict(decision, layer="SCIENTIFIC_COGNITION", reason="realtime_fault_isolated_fallback")
        self.active_layer = decision["layer"]
        self.last_routing = decision
        return decision

    def submit_background_scientific_task(
        self,
        *,
        title: str,
        kind: str,
        compute_fn: Callable[[], dict[str, Any]],
        on_complete: Callable[[BackgroundScienceTask], Awaitable[None]] | None = None,
        timeout_s: float = 45.0,
    ) -> BackgroundScienceTask:
        """Lanza un cálculo científico aislado en segundo plano sin bloquear el diálogo ni cambios de idioma."""
        task_id = f"sci-{uuid4().hex[:8]}"
        rec = BackgroundScienceTask(task_id=task_id, title=title, kind=kind, status="queued")
        self._bg_tasks[task_id] = rec

        async def _runner():
            async with self._sem:
                rec.status = "running"
                rec.started_at = time.time()
                t0 = time.perf_counter()
                try:
                    res = await asyncio.wait_for(asyncio.to_thread(compute_fn), timeout=timeout_s)
                    rec.duration_ms = round((time.perf_counter() - t0) * 1000.0, 2)
                    rec.finished_at = time.time()
                    rec.status = "completed"
                    rec.result = res
                    rec.summary = str(res.get("summary") or f"{title} completada.")
                    self.latest_scientific_results.append({
                        "task_id": task_id,
                        "kind": kind,
                        "title": res.get("title") or title,
                        "summary": rec.summary,
                        "metrics": res.get("metrics") or {},
                        "completed_at": rec.finished_at,
                    })
                    if len(self.latest_scientific_results) > 8:
                        self.latest_scientific_results = self.latest_scientific_results[-8:]
                except asyncio.CancelledError:
                    rec.status = "cancelled"
                    rec.finished_at = time.time()
                    raise
                except Exception as exc:
                    rec.duration_ms = round((time.perf_counter() - t0) * 1000.0, 2)
                    rec.finished_at = time.time()
                    rec.status = "failed"
                    rec.error = f"{type(exc).__name__}: {str(exc)[:180]}"
                if on_complete is not None:
                    try:
                        await on_complete(rec)
                    except Exception:
                        pass

        self._bg_handles[task_id] = asyncio.create_task(_runner())
        return rec

    def cancel_background_task(self, task_id: str) -> bool:
        handle = self._bg_handles.get(task_id)
        if handle and not handle.done():
            handle.cancel()
            return True
        return False

    def cancel_all_background_tasks(self) -> int:
        cancelled = 0
        for tid, handle in list(self._bg_handles.items()):
            if not handle.done():
                handle.cancel()
                cancelled += 1
        return cancelled

    def active_background_tasks(self) -> list[dict[str, Any]]:
        return [
            rec.to_public_dict()
            for rec in self._bg_tasks.values()
            if rec.status in {"queued", "running"}
        ]

    def build_shared_science_context(self) -> str:
        """Inyecta resultados científicos recientes y tareas activas en el contexto compartido de SERAPH."""
        parts: list[str] = []
        running = self.active_background_tasks()
        if running:
            r_list = ", ".join(f"{t['title']} ({t['status']})" for t in running)
            parts.append(f"[TAREAS CIENTÍFICAS EN EJECUCIÓN EN SEGUNDO PLANO: {r_list}]")
        if self.latest_scientific_results:
            last = self.latest_scientific_results[-1]
            parts.append(
                f"[ÚLTIMO RESULTADO CIENTÍFICO VERIFICADO EN ESTA SESIÓN ({last['kind']}): {last['summary']}]"
            )
        return "\n".join(parts)

    def architecture_snapshot(self) -> dict[str, Any]:
        return {
            "entity": "SERAPH (single unified identity across 3 cognitive layers)",
            "active_layer": self.active_layer,
            "last_routing": self.last_routing,
            "layers": {
                "A_reflex": {
                    "name": "SERAPH Reflex Engine",
                    "scope": "High Five 6-state FSM, palm stop, multilingual STOP/PAUSE/RESUME, Chronos, Math Studio fast DSL",
                    "target_latency_ms": "100-300",
                    "healthy": self.governor.subsystem_health["reflex_engine"]["ok"],
                },
                "B_realtime": {
                    "name": "SERAPH Realtime Conversation Engine",
                    "scope": "Low-latency natural conversation, greetings, jokes, 7+ languages, barge-in, auto-escalation",
                    "target_ttfa_s": "0.8-2.0",
                    "healthy": self.governor.subsystem_health["realtime_engine"]["ok"],
                    "gemini_live": gemini_live_adapter.status(),
                },
                "C_scientific": {
                    "name": "SERAPH Scientific Cognition Engine",
                    "scope": "SymPy CAS, RK4 3-body & physics simulations, Math Studio, Calculus Lab, Aladin Lite, Fluids, Code",
                    "healthy": self.governor.subsystem_health["scientific_engine"]["ok"],
                },
            },
            "turn_detection": smart_turn_endpointer.status(),
            "hardware": self.governor.hw,
            "subsystems": self.governor.subsystem_health,
            "background_tasks": [rec.to_public_dict() for rec in list(self._bg_tasks.values())[-6:]],
            "latest_scientific_results": self.latest_scientific_results[-4:],
        }
