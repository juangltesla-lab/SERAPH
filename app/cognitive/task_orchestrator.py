"""Orquestador de tareas compuestas con dependencias y estados explícitos (Fase 1).

Resuelve el fallo crítico de abandono prematuro en solicitudes multi-etapa:
- Descompone solicitudes científicas compuestas en un plan de subtareas con dependencias.
- Cada subtarea mantiene un estado explícito:
    PENDING | RUNNING | COMPLETED | FAILED | BLOCKED | CANCELLED
- Si una subtarea falla, las subtareas independientes continúan ejecutándose; solo las
  dependientes estrictas pasan a BLOCKED.
- Cada ejecución lleva un `execution_id` ligado al turno/generación para impedir que
  respuestas atrasadas contaminen una conversación posterior.
"""
from __future__ import annotations

import re
import time
import unicodedata
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Awaitable, Callable
from uuid import uuid4


class SubtaskStatus(str, Enum):
    PENDING = "PENDING"
    RUNNING = "RUNNING"
    COMPLETED = "COMPLETED"
    FAILED = "FAILED"
    BLOCKED = "BLOCKED"
    CANCELLED = "CANCELLED"


@dataclass
class Subtask:
    id: str
    title: str
    tool_name: str
    args: dict[str, Any] = field(default_factory=dict)
    depends_on: list[str] = field(default_factory=list)
    optional_deps: list[str] = field(default_factory=list)
    status: SubtaskStatus = SubtaskStatus.PENDING
    execution_id: str = ""
    result: dict[str, Any] = field(default_factory=dict)
    summary: str = ""
    error: str = ""
    duration_ms: float = 0.0

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "title": self.title,
            "tool": self.tool_name,
            "depends_on": list(self.depends_on),
            "status": self.status.value,
            "execution_id": self.execution_id,
            "summary": self.summary,
            "error": self.error,
            "duration_ms": round(self.duration_ms, 1),
        }


@dataclass
class TaskPlan:
    plan_id: str
    turn_id: str
    goal: str
    subtasks: list[Subtask] = field(default_factory=list)
    cancelled: bool = False
    created_at: float = field(default_factory=time.time)

    @property
    def is_finished(self) -> bool:
        return all(
            st.status in {
                SubtaskStatus.COMPLETED,
                SubtaskStatus.FAILED,
                SubtaskStatus.BLOCKED,
                SubtaskStatus.CANCELLED,
            }
            for st in self.subtasks
        )

    @property
    def overall_status(self) -> str:
        if self.cancelled:
            return SubtaskStatus.CANCELLED.value
        statuses = {st.status for st in self.subtasks}
        if SubtaskStatus.RUNNING in statuses:
            return SubtaskStatus.RUNNING.value
        if SubtaskStatus.PENDING in statuses:
            return SubtaskStatus.PENDING.value
        if SubtaskStatus.COMPLETED in statuses:
            return "PARTIAL_COMPLETED" if (SubtaskStatus.FAILED in statuses or SubtaskStatus.BLOCKED in statuses) else SubtaskStatus.COMPLETED.value
        return SubtaskStatus.FAILED.value

    def to_dict(self) -> dict[str, Any]:
        return {
            "plan_id": self.plan_id,
            "execution_id": self.plan_id,
            "turn_id": self.turn_id,
            "goal": self.goal,
            "status": self.overall_status,
            "completed": sum(1 for s in self.subtasks if s.status == SubtaskStatus.COMPLETED),
            "failed": sum(1 for s in self.subtasks if s.status == SubtaskStatus.FAILED),
            "total": len(self.subtasks),
            "subtasks": [s.to_dict() for s in self.subtasks],
        }

    @property
    def execution_id(self) -> str:
        return self.plan_id


def _norm(text: str) -> str:
    s = "".join(c for c in unicodedata.normalize("NFD", (text or "").lower()) if not unicodedata.combining(c))
    return re.sub(r"\s+", " ", s).strip()


def _extract_astro_target(text: str) -> str:
    q = _norm(text)
    # 1. Patrones astronómicos bien definidos (Messier, NGC, IC, HD, HIP, PSR, nebulosas/galaxias conocidas)
    patterns = (
        r"\b(pilares\s+de\s+la\s+creacion|acantilados\s+cosmicos|quinteto\s+de\s+stephan|smacs\s*0723)\b",
        r"\b(nebulosa\s+de(?:l|\s+la)?\s+[a-z0-9\s]{2,26}?)(?=\s*(?:,|y\s|en\s+aladin|muestra|mostra|analiza|dame|proporciona|con\s|$))",
        r"\b(galaxia\s+(?:de(?:l|\s+la)?\s+)?[a-z0-9\s]{2,26}?)(?=\s*(?:,|y\s|en\s+aladin|muestra|mostra|analiza|dame|proporciona|con\s|$))",
        r"\b(estrella\s+de\s+[a-z0-9\s]{2,22}?)(?=\s*(?:,|y\s|en\s+aladin|muestra|mostra|analiza|dame|$))",
        r"\b((?:ngc|ic|messier|hd|hip|psr|hcg|arp|wd|bd|hr)\s*[-+]?\d+[a-z0-9+-]*)\b",
        r"\b(m\s*\d{1,3})\b",
        r"\b(andromeda|orion|carina|helice|helix|cangrejo|crab|sombrero|remolino|whirlpool|triangulo|centauro\s*a|sgr\s*a\*?|cassiopeia\s*a|cas\s*a|nu\s+andromedae|vega|sirio|betelgeuse|proxima\s+centauri|trappist[-\s]?1)\b",
    )
    for pat in patterns:
        m = re.search(pat, q)
        if m:
            cand = m.group(1).strip(" ,.;:¿?¡!")
            if cand and len(cand) >= 2:
                return cand
    return ""


def plan_composite_task(text: str, *, turn_id: str = "", session: Any = None) -> TaskPlan | None:
    """Detecta solicitudes científicas compuestas (múltiples etapas/herramientas) y construye un DAG de subtareas."""
    q = _norm(text)
    if not q or len(q) < 12:
        return None

    # Evitar interferir con instrucciones de fluidos 1D/2D (tienen su propio enrutador dedicado)
    if re.search(r"\b(valvula|bomba|tuberia|npsh|bernoulli|poiseuille|navier|stokes|tapa\s+movil)\b", q):
        return None

    wants_locate = bool(re.search(r"\b(busca|localiza|encuentra|resuelve|ubica|navega|ve\s+a|centra|muestra|mostra|visualiza|abre|abri)\b", q))
    wants_spectrum = bool(re.search(r"\b(espectro\w*|espectroscop\w*|lineas\s+espectrales|sed)\b", q))
    wants_physical = bool(re.search(r"\b(informacion\s+fisica|propiedades\s+fisicas|analiza|analisis|caracteristicas|estudia|investiga|datos\s+cientificos)\b", q))
    wants_mast = bool(re.search(r"\b(james\s+webb|jwst|hubble|hst|mast|nircam|miri|nirspec)\b", q))
    wants_irsa = bool(re.search(r"\b(spherex|irsa|infrarrojo|detector\s+d[1-6])\b", q))
    wants_gaia = bool(re.search(r"\b(gaia|paralaje|movimiento\s+propio)\b", q))
    wants_sim_embed = bool(re.search(r"\b(similitud\s+coseno|pixeles?\s+.*similitud|estructuras?\s+semejantes|regiones?\s+.*similares|embedding|e1)\b", q))
    wants_auto_region = bool(re.search(r"\b(analiza\s+automaticamente\s+esta\s+region|analisis\s+automatico\s+de\s+esta\s+region)\b", q))

    target = _extract_astro_target(text)

    # Caso A: Análisis automático de la región actualmente visible en el observatorio
    if wants_auto_region:
        plan = TaskPlan(plan_id=uuid4().hex[:10], turn_id=turn_id or uuid4().hex[:10], goal=text.strip())
        plan.subtasks = [
            Subtask("s1", "Leer estado actual del observatorio", "astro.get_viewport_state", {}),
            Subtask("s2", "Identificar objetos en catálogos (SIMBAD/VizieR)", "astro.identify_at_position", {}, optional_deps=["s1"]),
            Subtask("s3", "Consultar fuentes Gaia DR3 en la región", "astro.query_gaia", {"radius_arcmin": 5.0}, optional_deps=["s1"]),
            Subtask("s4", "Consultar observaciones IRSA/SPHEREx", "astro.query_irsa", {"collection": "spherex_qr3"}, optional_deps=["s1"]),
        ]
        return plan

    # Caso B: Similitud coseno / embeddings desde lenguaje natural (Sección 15.6)
    if wants_sim_embed and not target:
        m_thr = re.search(r"(?:superior|mayor|umbral|por\s+encima)\s+(?:a|de)?\s*(0?[.,]\d+)", q)
        thr = float(m_thr.group(1).replace(",", ".")) if m_thr else 0.72
        plan = TaskPlan(plan_id=uuid4().hex[:10], turn_id=turn_id or uuid4().hex[:10], goal=text.strip())
        plan.subtasks = [
            Subtask("s1", "Abrir/verificar cubo SPHEREx Kronox activo", "astro.kronox_open", {}),
            Subtask("s2", f"Ejecutar similitud coseno E1 (umbral {thr:.2f})", "astro.kronox_e1", {"threshold": thr}, depends_on=["s1"]),
            Subtask("s3", "Extraer espectro del píxel/región semilla", "astro.extract_spectrum", {}, optional_deps=["s1"]),
        ]
        return plan

    # Caso C: Solicitud astronómica compuesta sobre un objeto concreto
    # (ej. "Busca la nebulosa de Orión, muéstramela en Aladin Lite y analiza su espectro / dame información física")
    wants_time = bool(re.search(r"\b(que\s+hora\s+es|dime\s+la\s+hora|hora\s+actual)\b", q))
    stage_count = sum([
        1 if wants_locate else 0,
        1 if wants_spectrum else 0,
        1 if wants_physical else 0,
        1 if wants_mast else 0,
        1 if wants_irsa else 0,
        1 if wants_gaia else 0,
        1 if wants_sim_embed else 0,
        1 if wants_time else 0,
    ])
    if target and stage_count >= 2 and (wants_spectrum or wants_physical or wants_gaia or wants_sim_embed or wants_time or (wants_mast and wants_irsa)):
        plan = TaskPlan(plan_id=uuid4().hex[:10], turn_id=turn_id or uuid4().hex[:10], goal=text.strip())
        subs: list[Subtask] = [
            Subtask(
                "s1",
                f"Resolver «{target}» en catálogos oficiales y centrar Aladin Lite",
                "astro.resolve_object",
                {"query": target, "open_aladin": True},
            ),
            Subtask(
                "s2",
                f"Consultar clasificación física y catálogos en las coordenadas de «{target}»",
                "astro.identify_at_position",
                {"check_pulsar": "pulsar" in q},
                depends_on=["s1"],
            ),
        ]
        if wants_sim_embed:
            m_thr = re.search(r"(?:superior|mayor|umbral|por\s+encima)\s+(?:a|de)?\s*(0?[.,]\d+)", q)
            thr = float(m_thr.group(1).replace(",", ".")) if m_thr else 0.72
            subs.append(
                Subtask(
                    "s_e1",
                    f"Ejecutar similitud coseno E1 (umbral {thr:.2f})",
                    "astro.kronox_e1",
                    {"threshold": thr, "allow_center_seed": True},
                )
            )
        if wants_time:
            subs.append(Subtask("s_time", "Consultar hora actual del sistema", "time.now", {}))
        if wants_mast or wants_spectrum:
            mission = "HST" if (re.search(r"\b(hubble|hst)\b", q) and not re.search(r"\b(webb|jwst)\b", q)) else "JWST"
            subs.append(
                Subtask(
                    "s3",
                    f"Buscar productos {'espectroscópicos ' if wants_spectrum else ''}en STScI MAST ({mission})",
                    "astro.query_mast",
                    {
                        "object_name": target,
                        "mission": mission,
                        "product_type": "spectrum" if wants_spectrum else "image",
                    },
                    optional_deps=["s1"],
                )
            )
        if wants_irsa or wants_spectrum:
            subs.append(
                Subtask(
                    "s4",
                    "Consultar archivo NASA/IPAC IRSA (SPHEREx) en la región",
                    "astro.query_irsa",
                    {"object_name": target, "collection": "spherex_qr3"},
                    optional_deps=["s1"],
                )
            )
        if wants_gaia:
            subs.append(
                Subtask(
                    "s5",
                    "Consultar astrometría y fotometría en ESA Gaia DR3",
                    "astro.query_gaia",
                    {"object_name": target, "radius_arcmin": 5.0},
                    optional_deps=["s1"],
                )
            )
        plan.subtasks = subs
        return plan

    return None


async def execute_task_plan(
    plan: TaskPlan,
    tool_registry: Any,
    ctx: dict[str, Any],
    *,
    is_cancelled: Callable[[], bool] | None = None,
    on_status: Callable[[dict[str, Any]], Awaitable[None]] | None = None,
    on_ui_events: Callable[[list[dict[str, Any]]], Awaitable[None]] | None = None,
) -> list[dict[str, Any]]:
    """Ejecuta todas las subtareas del plan respetando dependencias sin abandonar etapas pendientes."""
    results_by_id: dict[str, dict[str, Any]] = {}
    records: list[dict[str, Any]] = []
    shared_coords: dict[str, float] = {}

    if on_status:
        await on_status(plan.to_dict())

    for idx, st in enumerate(plan.subtasks, start=1):
        if plan.cancelled or (is_cancelled and is_cancelled()):
            plan.cancelled = True
            for rem in plan.subtasks[idx - 1:]:
                if rem.status == SubtaskStatus.PENDING:
                    rem.status = SubtaskStatus.CANCELLED
            if on_status:
                await on_status(plan.to_dict())
            break

        # Comprobar dependencias estrictas: si alguna falló, marcar BLOCKED pero NO abortar subtareas independientes
        failed_deps = [
            dep for dep in st.depends_on
            if dep in results_by_id and not results_by_id[dep].get("ok")
        ]
        if failed_deps:
            st.status = SubtaskStatus.BLOCKED
            st.error = f"Bloqueada porque falló la subtarea previa: {', '.join(failed_deps)}."
            if on_status:
                await on_status(plan.to_dict())
            continue

        # Inyectar coordenadas resueltas por subtareas anteriores cuando falten
        call_args = dict(st.args)
        if shared_coords:
            if st.tool_name in {"astro.identify_at_position", "astro.query_irsa", "astro.query_gaia", "astro.query_mast"}:
                call_args.setdefault("ra_deg", shared_coords["ra_deg"])
                call_args.setdefault("dec_deg", shared_coords["dec_deg"])

        st.status = SubtaskStatus.RUNNING
        st.execution_id = f"{plan.turn_id}-st-{idx}"
        if on_status:
            await on_status(plan.to_dict())

        t0 = time.perf_counter()
        try:
            res = await tool_registry.execute(
                st.tool_name,
                call_args,
                ctx,
                execution_id=st.execution_id,
            )
        except Exception as exc:
            res = {"ok": False, "tool": st.tool_name, "error": f"{type(exc).__name__}: {exc}", "summary": ""}
        st.duration_ms = (time.perf_counter() - t0) * 1000.0
        st.result = res
        results_by_id[st.id] = res

        if res.get("ok"):
            st.status = SubtaskStatus.COMPLETED
            st.summary = str(res.get("summary") or "")
            data = res.get("data") if isinstance(res.get("data"), dict) else {}
            if data.get("ra_deg") is not None and data.get("dec_deg") is not None:
                try:
                    shared_coords["ra_deg"] = float(data["ra_deg"])
                    shared_coords["dec_deg"] = float(data["dec_deg"])
                except (TypeError, ValueError):
                    pass
            elif isinstance(data.get("center"), dict) and data["center"].get("ra_deg") is not None:
                try:
                    shared_coords["ra_deg"] = float(data["center"]["ra_deg"])
                    shared_coords["dec_deg"] = float(data["center"]["dec_deg"])
                except (TypeError, ValueError):
                    pass
        else:
            st.status = SubtaskStatus.FAILED
            st.error = str(res.get("error") or res.get("summary") or "Error al ejecutar la herramienta.")
            st.summary = st.error

        records.append({
            "subtask_id": st.id,
            "title": st.title,
            "tool": st.tool_name,
            "execution_id": st.execution_id,
            "status": st.status.value,
            "ok": bool(res.get("ok")),
            "summary": st.summary,
            "error": st.error,
            "data": res.get("data", {}),
        })

        if res.get("ui_events") and on_ui_events and not (is_cancelled and is_cancelled()):
            await on_ui_events(res["ui_events"])
        if on_status:
            await on_status(plan.to_dict())

    return records
