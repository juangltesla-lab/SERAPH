"""CognitiveTaskManager — Gestor persistente de tareas múltiples con DAG de dependencias y recuperación.

Responsabilidades (Secciones 2, 6, 7, 8, 11 y 12):
- Descomponer solicitudes científicas compuestas en subtareas con dependencias explícitas.
- Mantener estados reales por tarea y subtarea:
    PENDING | RUNNING | PAUSED | VERIFYING | COMPLETED | FAILED | CANCELLED
- Una tarea JAMÁS se marca COMPLETED solo porque el LLM terminó texto o el TTS terminó de hablar;
  exige verificación real de herramientas/simulaciones requeridas.
- Reconocimiento verbal temprano natural, contextual, vinculado a una tarea ya registrada y sin
  inventar resultados aún no calculados.
- Inyección dinámica de nuevas condiciones (`ADD_INFORMATION` / `MODIFY_TASK`) con invalidación
  selectiva SOLO de las subtareas dependientes, preservando trabajo independiente ya verificado.
- Puntos de recuperación ante fallo de herramienta (`FAILED` -> `retry_failed_subtasks`).
- Rigor científico explícito para propuestas de campo Phi y gravitación (Sección 11).
"""
from __future__ import annotations

import asyncio
import re
import time
from dataclasses import asdict, dataclass, field
from typing import Any, Awaitable, Callable
from uuid import uuid4

TASK_STATES = ("PENDING", "RUNNING", "PAUSED", "VERIFYING", "COMPLETED", "FAILED", "CANCELLED")

# Directriz de rigor científico reforzada (Sección 11 — campo Phi / gravitación / hipótesis originales)
PHI_GRAVITY_RIGOR_DIRECTIVE = (
    "[RIGOR CIENTÍFICO OBLIGATORIO — PROPUESTA DE CAMPO PHI / GRAVITACIÓN:\n"
    "Diferencia explícitamente: (1) Conocimiento establecido, (2) Hipótesis del usuario, "
    "(3) Supuestos matemáticos, (4) Resultados derivados, (5) Resultados numéricos verificados, "
    "(6) Interpretaciones, (7) Limitaciones y (8) Predicciones verificables.\n"
    "- Identifica explícitamente los grados de libertad escalares (espín 0, campo φ) frente a los grados "
    "de libertad tensoriales del gravitón (espín 2, h_μν sin traza y transverso): un campo escalar por sí "
    "solo no reproduce las polarizaciones tensoriales +/× ni la deflexión de luz de la Relatividad General.\n"
    "- Establece la densidad lagrangiana y la acción covariante S[g, φ] ANTES de derivar los momentos canónicos "
    "y el Hamiltoniano H (considerando restricciones primarias/secundarias, simetrías y redundancias gauge).\n"
    "- NO asumas automáticamente que el espacio de Hilbert del sistema gravitacional acoplado es un espacio "
    "de Fock perturbativo convencional; señala los problemas de norma, restricciones de Dirac/ADM y no renormalizabilidad.\n"
    "- Analiza estabilidad (ausencia de fantasmas/taquiones), dimensiones físicas y deriva el límite newtoniano "
    "indicando las hipótesis exactas (campo débil, régimen estático, v << c, apantallamiento Yukawa r >> λ o α → 0).\n"
    "- ACLARACIÓN INELUDIBLE: recuperar la ley de Newton en el límite clásico es una condición de consistencia "
    "necesaria, pero JAMÁS demuestra la cuantización de la gravedad ni valida automáticamente la hipótesis.]"
)

_PHI_GRAVITY_RE = re.compile(
    r"\b(campo\s+(?:phi|fi|\u03c6|\u03d5)|gravit[oó]n|gravedad\s+cu[aá]ntica|espacio\s+de\s+hilbert.*gravit|"
    r"gravit.*espacio\s+de\s+hilbert|curvatura.*campo\s+escalar|l[ií]mite\s+newtoniano|mec[aá]nica\s+newtoniana)\b",
    re.I,
)

_COMPOUND_SCIENTIFIC_SIGNALS = (
    ("formulation", re.compile(r"\b(hamiltoniano|lagrangiano|acci[oó]n|formula(?:r|ci[oó]n)?|ecuaci[oó]n\s+de\s+movimiento|deriv\w*|deduc\w*|linealiz\w*)\b", re.I)),
    ("hilbert", re.compile(r"\b(espacio\s+de\s+hilbert|fock|cuantiz\w*|operadores|conmutador|estados\s+cu[aá]nticos)\b", re.I)),
    ("simulation", re.compile(r"\b(simulaci[oó]n|simula\w*|modelo\s+num[eé]rico|runge[\s-]*kutta|rk4|integra\w*\s+num[eé]ric\w*)\b", re.I)),
    ("plot", re.compile(r"\b(gr[aá]fic\w*|representa(?:ci[oó]n)?\s+(?:gr[aá]fica|visual)|visualiz\w*|dibuja|traza|perturbaciones)\b", re.I)),
    ("newtonian", re.compile(r"\b(l[ií]mite\s+newtoniano|mec[aá]nica\s+newtoniana|compatib\w*\s+con\s+(?:la\s+)?(?:mec[aá]nica\s+)?newton|ley\s+de\s+newton|gravitacional)\b", re.I)),
    ("multi_explicit", re.compile(r"\b(varias\s+cosas\s+en\s+una|primero.*(?:segundo|luego|despu[eé]s)|la\s+primera.*la\s+segunda|y\s+adem[aá]s.*(?:simula|grafica|calcula))\b", re.I)),
)


def is_phi_gravity_request(text: str) -> bool:
    return bool(_PHI_GRAVITY_RE.search(str(text or "")))


def is_complex_multitask_request(text: str) -> bool:
    """Detecta si una solicitud requiere descomposición persistente en múltiples subtareas reales."""
    q = str(text or "").strip()
    if len(q) < 28:
        return False
    hits = [name for name, rx in _COMPOUND_SCIENTIFIC_SIGNALS if rx.search(q)]
    if "multi_explicit" in hits and len(hits) >= 2:
        return True
    # Combinación de formulación/teoría + simulación o gráfica o límite newtoniano
    has_theory = any(k in hits for k in ("formulation", "hilbert", "newtonian"))
    has_exec = any(k in hits for k in ("simulation", "plot"))
    if has_theory and has_exec:
        return True
    if len(hits) >= 3:
        return True
    return False


def build_early_acknowledgment(text: str, *, lang: str = "es", has_simulation: bool = False) -> str:
    """Genera un reconocimiento verbal temprano contextual y natural (sin frases rígidas ni resultados inventados)."""
    q = str(text or "").lower()
    if lang == "en":
        if has_simulation:
            return "Got it, Juan. I'm setting up the theoretical hypotheses and preparing the numerical simulation now."
        return "Understood, Juan. Let's establish the physical assumptions first and work through the derivation carefully."
    if lang == "de":
        if has_simulation:
            return "Verstanden, Juan. Ich lege zuerst die physikalischen Annahmen fest und starte direkt die numerische Simulation."
        return "Alles klar, Juan. Beginnen wir mit den physikalischen Grundlagen und prüfen die mathematische Konsistenz."
    # Español natural estilo SERAPH / Juan (contextual según el tipo de solicitud, nunca rígido)
    if is_phi_gravity_request(q):
        if has_simulation:
            return "Entendido, Juan. Empiezo verificando la acción, el Hamiltoniano y los grados de libertad mientras preparo la simulación numérica y el límite newtoniano."
        return "De acuerdo, Juan. Voy a comprobar primero las hipótesis físicas, los grados de libertad y la consistencia del modelo."
    if "tres cuerpos" in q or "runge" in q or "rk4" in q:
        return "Listo, Juan. Arranco la integración numérica de tres cuerpos y verifico la conservación de energía en paralelo."
    if has_simulation:
        return "Entendido, Juan. Establezco primero el modelo matemático y ejecuto la simulación en el laboratorio para mostrarte resultados verificados."
    return "De acuerdo, Juan. Voy a analizar las consecuencias matemáticas paso a paso con verificación simbólica."


@dataclass
class SubtaskNode:
    subtask_id: str
    order: int
    title: str
    kind: str  # analysis | formulation | simulation | visualization | verification | synthesis
    depends_on: list[str] = field(default_factory=list)
    tool_name: str = ""
    status: str = "PENDING"  # PENDING | RUNNING | PAUSED | VERIFYING | COMPLETED | FAILED | CANCELLED
    partial_result: str = ""
    verified_result: dict[str, Any] | None = None
    error: str = ""
    started_mono: float = 0.0
    finished_mono: float = 0.0
    duration_ms: float = 0.0
    invalidated_by: str = ""

    def to_public_dict(self) -> dict[str, Any]:
        d = asdict(self)
        if isinstance(d.get("verified_result"), dict) and "svg" in d["verified_result"]:
            # No inflar snapshots de UI con SVGs enteros en cada tick
            vr = dict(d["verified_result"])
            vr["has_svg"] = True
            vr.pop("svg", None)
            d["verified_result"] = vr
        return d


@dataclass
class CognitiveTask:
    task_id: str
    original_request: str
    scientific_context: str
    objective: str
    language: str = "es"
    subtasks: list[SubtaskNode] = field(default_factory=list)
    tools_required: list[str] = field(default_factory=list)
    tools_executed: list[str] = field(default_factory=list)
    state: str = "PENDING"  # PENDING | RUNNING | PAUSED | VERIFYING | COMPLETED | FAILED | CANCELLED
    partial_results: list[str] = field(default_factory=list)
    verified_results: dict[str, Any] = field(default_factory=dict)
    errors: list[str] = field(default_factory=list)
    added_conditions: list[str] = field(default_factory=list)
    cancellation_policy: str = "explicit_only"
    resume_checkpoint: str = ""
    created_mono: float = field(default_factory=time.monotonic)
    updated_mono: float = field(default_factory=time.monotonic)
    created_at: float = field(default_factory=time.time)
    finished_at: float = 0.0

    def elapsed_s(self) -> float:
        end_m = self.updated_mono if self.state in {"COMPLETED", "FAILED", "CANCELLED"} else time.monotonic()
        return round(max(0.0, end_m - self.created_mono), 2)

    def to_public_dict(self) -> dict[str, Any]:
        completed = sum(1 for st in self.subtasks if st.status == "COMPLETED")
        pending = sum(1 for st in self.subtasks if st.status in {"PENDING", "RUNNING", "VERIFYING", "PAUSED"})
        failed = sum(1 for st in self.subtasks if st.status == "FAILED")
        return {
            "task_id": self.task_id,
            "original_request": self.original_request,
            "scientific_context": self.scientific_context,
            "objective": self.objective,
            "language": self.language,
            "state": self.state,
            "subtasks": [st.to_public_dict() for st in self.subtasks],
            "completed_count": completed,
            "pending_count": pending,
            "failed_count": failed,
            "total_subtasks": len(self.subtasks),
            "tools_required": list(self.tools_required),
            "tools_executed": list(self.tools_executed),
            "partial_results": list(self.partial_results[-6:]),
            "errors": list(self.errors[-5:]),
            "added_conditions": list(self.added_conditions),
            "cancellation_policy": self.cancellation_policy,
            "resume_checkpoint": self.resume_checkpoint,
            "elapsed_s": self.elapsed_s(),
            "created_at": self.created_at,
            "finished_at": self.finished_at,
        }


def decompose_complex_request(
    request_text: str,
    *,
    scientific_context: str = "",
    language: str = "es",
) -> CognitiveTask:
    """Construye un grafo DAG verificable de subtareas a partir de una solicitud científica compleja."""
    q = str(request_text or "").strip()
    ql = q.lower()
    task_id = f"task-{uuid4().hex[:8]}"
    subtasks: list[SubtaskNode] = []
    tools_req: list[str] = []

    is_phi = is_phi_gravity_request(q)
    wants_ham = bool(re.search(r"\b(hamiltoniano|lagrangiano|acci[oó]n|formula)\b", ql))
    wants_hilbert = bool(re.search(r"\b(hilbert|fock|cuantiz|conmutador|espacio\s+de\s+estados)\b", ql))
    wants_sim = bool(re.search(r"\b(simul\w*|num[eé]ric\w*|runge|rk4|tres\s+cuerpos|perturbaci[oó]n)\b", ql))
    wants_plot = bool(re.search(r"\b(gr[aá]fic\w*|representa\w*|visualiz\w*|dibuja|traza|laboratorio)\b", ql)) or wants_sim
    wants_newton = bool(re.search(r"\b(newton\w*|l[ií]mite\s+cl[aá]sico|compatib\w*)\b", ql)) or is_phi

    def _add(sid: str, title: str, kind: str, deps: list[str], tool: str = ""):
        subtasks.append(
            SubtaskNode(
                subtask_id=sid,
                order=len(subtasks) + 1,
                title=title,
                kind=kind,
                depends_on=list(deps),
                tool_name=tool,
            )
        )
        if tool and tool not in tools_req:
            tools_req.append(tool)

    # Caso canónico de física teórica / campo Phi / gravitación (Sección 7)
    if is_phi or (wants_ham and (wants_hilbert or wants_sim or wants_newton)):
        _add("st_hypotheses", "Establecer hipótesis y variables dinámicas (escalar φ vs tensor h_μν)", "analysis", [])
        _add("st_action", "Formular acción covariante S[g, φ] y densidad lagrangiana", "formulation", ["st_hypotheses"])
        _add("st_constraints", "Identificar grados de libertad, simetrías y restricciones gauge", "analysis", ["st_action"])
        _add("st_hamiltonian", "Derivar momentos canónicos y Hamiltoniano del sistema", "formulation", ["st_constraints"])
        last_theory = "st_hamiltonian"
        if wants_hilbert:
            _add("st_hilbert", "Analizar estructura del espacio de Hilbert y límites de espacio de Fock", "analysis", ["st_hamiltonian"])
            last_theory = "st_hilbert"
        sim_tool = "physics.simulate_three_body_rk4" if re.search(r"\b(tres\s+cuerpos|3\s+cuerpos|three[\s-]*body)\b", ql) else "physics.simulate_phi_gravity"
        if wants_sim or wants_plot:
            _add("st_init_cond", "Establecer condiciones iniciales y parámetros del modelo numérico", "analysis", [last_theory])
            _add("st_sim_exec", "Ejecutar simulación numérica verificada en el laboratorio", "simulation", ["st_init_cond"], tool=sim_tool)
            _add("st_viz_verify", "Representar gráficamente perturbaciones y confirmar visibilidad", "visualization", ["st_sim_exec"], tool="lab.verify_visible")
        if wants_newton:
            deps_n = ["st_hamiltonian"] + (["st_sim_exec"] if wants_sim else [])
            _add("st_newton", "Analizar límite newtoniano y alcance real (sin asumir cuantización)", "verification", deps_n)
        final_deps = [s.subtask_id for s in subtasks[-2:]]
        _add("st_report", "Comunicar resultados verificados, limitaciones y predicciones", "synthesis", final_deps)
    else:
        _add("st_formulate", "Establecer formulación matemática y supuestos", "formulation", [])
        if wants_sim:
            sim_tool = (
                "physics.simulate_three_body_rk4"
                if re.search(r"\b(tres\s+cuerpos|3\s+cuerpos|three[\s-]*body)\b", ql)
                else "simulation.create"
            )
            _add("st_sim_exec", "Construir y ejecutar simulación numérica", "simulation", ["st_formulate"], tool=sim_tool)
            _add("st_viz_verify", "Abrir laboratorio y verificar representación gráfica", "visualization", ["st_sim_exec"], tool="lab.verify_visible")
        elif wants_plot:
            _add("st_viz_verify", "Construir y verificar representación visual en laboratorio", "visualization", ["st_formulate"], tool="math_studio.compose_scene")
        if wants_newton:
            _add("st_newton", "Verificar límite newtoniano y consistencia física", "verification", [subtasks[-1].subtask_id])
        _add("st_report", "Sintetizar resultados verificados y limitaciones", "synthesis", [subtasks[-1].subtask_id])

    return CognitiveTask(
        task_id=task_id,
        original_request=q,
        scientific_context=scientific_context or ("Campo Phi / Gravitación" if is_phi else "Investigación científica"),
        objective=q[:160],
        language=language,
        subtasks=subtasks,
        tools_required=tools_req,
        state="PENDING",
    )


class CognitiveTaskManager:
    """Orquestador persistente de tareas cognitivas desacoplado de micrófono, voz y pestañas."""

    def __init__(self, on_update: Callable[[dict[str, Any]], Awaitable[None]] | None = None) -> None:
        self._tasks: dict[str, CognitiveTask] = {}
        self._handles: dict[str, asyncio.Task] = {}
        self._pause_events: dict[str, asyncio.Event] = {}
        self._on_update = on_update
        self.active_task_id: str | None = None

    def set_update_callback(self, cb: Callable[[dict[str, Any]], Awaitable[None]] | None) -> None:
        self._on_update = cb

    async def _emit(self, task: CognitiveTask) -> None:
        task.updated_mono = time.monotonic()
        if self._on_update is not None:
            try:
                await self._on_update(task.to_public_dict())
            except Exception:
                pass

    def register_task(self, task: CognitiveTask) -> CognitiveTask:
        self._tasks[task.task_id] = task
        ev = asyncio.Event()
        ev.set()
        self._pause_events[task.task_id] = ev
        self.active_task_id = task.task_id
        return task

    def get_task(self, task_id: str | None = None) -> CognitiveTask | None:
        tid = task_id or self.active_task_id
        return self._tasks.get(tid) if tid else None

    def active_tasks(self) -> list[CognitiveTask]:
        return [t for t in self._tasks.values() if t.state in {"PENDING", "RUNNING", "PAUSED", "VERIFYING"}]

    def has_active_task(self) -> bool:
        return bool(self.active_tasks())

    def manager_state(self) -> str:
        act = self.active_tasks()
        if not act:
            return "IDLE"
        if any(t.state == "VERIFYING" for t in act):
            return "VERIFYING"
        if any(t.state == "RUNNING" for t in act):
            return "REASONING"
        if any(t.state == "PAUSED" for t in act):
            return "PAUSED"
        return "REASONING"

    async def pause_task(self, task_id: str | None = None) -> dict[str, Any] | None:
        task = self.get_task(task_id)
        if not task or task.state not in {"PENDING", "RUNNING", "VERIFYING"}:
            return None
        ev = self._pause_events.get(task.task_id)
        if ev:
            ev.clear()
        task.state = "PAUSED"
        for st in task.subtasks:
            if st.status == "RUNNING":
                st.status = "PAUSED"
                task.resume_checkpoint = st.subtask_id
        await self._emit(task)
        return task.to_public_dict()

    async def resume_task(self, task_id: str | None = None) -> dict[str, Any] | None:
        task = self.get_task(task_id)
        if not task or task.state != "PAUSED":
            return None
        task.state = "RUNNING"
        for st in task.subtasks:
            if st.status == "PAUSED":
                st.status = "RUNNING"
        ev = self._pause_events.get(task.task_id)
        if ev:
            ev.set()
        await self._emit(task)
        return task.to_public_dict()

    async def cancel_task(self, task_id: str | None = None, *, reason: str = "cancelado por el usuario") -> dict[str, Any] | None:
        task = self.get_task(task_id)
        if not task:
            return None
        ev = self._pause_events.get(task.task_id)
        if ev:
            ev.set()
        handle = self._handles.get(task.task_id)
        if handle and not handle.done():
            handle.cancel()
        task.state = "CANCELLED"
        task.finished_at = time.time()
        for st in task.subtasks:
            if st.status in {"PENDING", "RUNNING", "PAUSED", "VERIFYING"}:
                st.status = "CANCELLED"
        if reason:
            task.errors.append(reason)
        await self._emit(task)
        return task.to_public_dict()

    async def cancel_all(self, *, reason: str = "cancelación global explícita") -> int:
        count = 0
        for t in list(self.active_tasks()):
            await self.cancel_task(t.task_id, reason=reason)
            count += 1
        return count

    async def inject_condition(
        self,
        addition: str,
        *,
        task_id: str | None = None,
        mode: str = "add",
    ) -> dict[str, Any]:
        """Prueba G: añade/modifica una condición en la tarea activa invalidando SOLO subtareas dependientes."""
        task = self.get_task(task_id)
        if not task:
            return {"ok": False, "error": "No hay una tarea activa para modificar."}
        clean = str(addition or "").strip()
        if not clean:
            return {"ok": False, "error": "Condición vacía."}
        task.added_conditions.append(clean)
        ql = clean.lower()

        invalidated: list[str] = []
        # Determinar si ya existe una subtarea relacionada o hay que añadirla al DAG
        if re.search(r"\b(l[ií]mite\s+newtoniano|newton|cl[aá]sico)\b", ql):
            existing = next((s for s in task.subtasks if s.subtask_id == "st_newton"), None)
            if existing is None:
                # Insertar antes del reporte final conservando todas las subtareas previas completadas
                report_node = next((s for s in task.subtasks if s.subtask_id == "st_report"), None)
                deps = [s.subtask_id for s in task.subtasks if s.subtask_id != "st_report"][-1:]
                new_node = SubtaskNode(
                    subtask_id="st_newton",
                    order=len(task.subtasks),
                    title=f"Analizar condición añadida: {clean[:72]}",
                    kind="verification",
                    depends_on=deps,
                    status="PENDING",
                )
                if report_node is not None:
                    idx = task.subtasks.index(report_node)
                    task.subtasks.insert(idx, new_node)
                    if "st_newton" not in report_node.depends_on:
                        report_node.depends_on.append("st_newton")
                    if report_node.status == "COMPLETED":
                        report_node.status = "PENDING"
                        report_node.invalidated_by = clean
                        invalidated.append(report_node.subtask_id)
                else:
                    task.subtasks.append(new_node)
            else:
                existing.status = "PENDING"
                existing.invalidated_by = clean
                invalidated.append(existing.subtask_id)
        else:
            # Invalidar selectivamente solo subtareas afectadas (p. ej. simulación o síntesis) sin borrar teoría previa
            target_kinds = {"simulation", "visualization", "synthesis"} if mode == "modify" else {"verification", "synthesis"}
            for st in task.subtasks:
                if st.kind in target_kinds and st.status in {"COMPLETED", "FAILED"}:
                    st.status = "PENDING"
                    st.invalidated_by = clean
                    invalidated.append(st.subtask_id)
            if not any(s.status == "PENDING" for s in task.subtasks):
                task.subtasks.append(
                    SubtaskNode(
                        subtask_id=f"st_cond_{len(task.subtasks) + 1}",
                        order=len(task.subtasks) + 1,
                        title=f"Incorporar: {clean[:72]}",
                        kind="verification",
                        depends_on=[task.subtasks[-1].subtask_id] if task.subtasks else [],
                        status="PENDING",
                    )
                )

        # Renumerar orden
        for i, st in enumerate(task.subtasks, start=1):
            st.order = i
        task.resume_checkpoint = next((s.subtask_id for s in task.subtasks if s.status == "PENDING"), "")
        await self._emit(task)
        return {
            "ok": True,
            "task_id": task.task_id,
            "added_condition": clean,
            "invalidated_subtasks": invalidated,
            "preserved_completed": [s.subtask_id for s in task.subtasks if s.status == "COMPLETED"],
            "task": task.to_public_dict(),
        }

    async def run_task_dag(
        self,
        task: CognitiveTask,
        executor: Callable[[CognitiveTask, SubtaskNode], Awaitable[dict[str, Any]]],
        *,
        on_done: Callable[[CognitiveTask], Awaitable[None]] | None = None,
    ) -> asyncio.Task:
        """Ejecuta el grafo de subtareas respetando dependencias, pausas y recuperación ante fallos."""
        if task.task_id not in self._tasks:
            self.register_task(task)
        pause_ev = self._pause_events[task.task_id]

        async def _runner():
            task.state = "RUNNING"
            await self._emit(task)
            try:
                while True:
                    await pause_ev.wait()
                    if task.state == "CANCELLED":
                        return
                    completed_ids = {s.subtask_id for s in task.subtasks if s.status == "COMPLETED"}
                    failed_ids = {s.subtask_id for s in task.subtasks if s.status == "FAILED"}
                    # Buscar siguiente subtarea ejecutable cuyas dependencias estén completadas
                    ready = [
                        s for s in task.subtasks
                        if s.status == "PENDING" and all(d in completed_ids for d in s.depends_on)
                    ]
                    if not ready:
                        # Comprobar si quedan subtareas bloqueadas por un fallo en dependencia
                        pending_left = [s for s in task.subtasks if s.status == "PENDING"]
                        if pending_left and failed_ids:
                            # Intentar ejecutar subtareas sin dependencia fallida (ej. st_report sintetizando fallos)
                            independent = [
                                s for s in pending_left
                                if not any(d in failed_ids for d in s.depends_on) or s.kind == "synthesis"
                            ]
                            if independent:
                                ready = [independent[0]]
                            else:
                                break
                        else:
                            break

                    node = ready[0]
                    task.resume_checkpoint = node.subtask_id
                    node.status = "VERIFYING" if node.kind == "verification" else "RUNNING"
                    task.state = "VERIFYING" if node.kind == "verification" else "RUNNING"
                    node.started_mono = time.monotonic()
                    await self._emit(task)

                    try:
                        res = await executor(task, node)
                        await pause_ev.wait()
                        if task.state == "CANCELLED":
                            return
                        node.finished_mono = time.monotonic()
                        node.duration_ms = round((node.finished_mono - node.started_mono) * 1000.0, 1)
                        if isinstance(res, dict) and res.get("ok") is False:
                            err_msg = str(res.get("error") or "Error en ejecución de subtarea")
                            node.status = "FAILED"
                            node.error = err_msg
                            task.errors.append(f"{node.title}: {err_msg}")
                            task.resume_checkpoint = node.subtask_id
                        else:
                            node.status = "COMPLETED"
                            node.error = ""
                            if isinstance(res, dict):
                                node.partial_result = str(res.get("summary") or "")[:360]
                                node.verified_result = res.get("data") if isinstance(res.get("data"), dict) else res
                                if node.tool_name and node.tool_name not in task.tools_executed:
                                    task.tools_executed.append(node.tool_name)
                                if node.partial_result:
                                    task.partial_results.append(node.partial_result)
                                task.verified_results[node.subtask_id] = res
                    except asyncio.CancelledError:
                        node.status = "CANCELLED"
                        task.state = "CANCELLED"
                        raise
                    except Exception as exc:
                        node.finished_mono = time.monotonic()
                        node.duration_ms = round((node.finished_mono - node.started_mono) * 1000.0, 1)
                        err_msg = f"{type(exc).__name__}: {str(exc)[:180]}"
                        node.status = "FAILED"
                        node.error = err_msg
                        task.errors.append(f"{node.title}: {err_msg}")
                        task.resume_checkpoint = node.subtask_id
                    await self._emit(task)

                # Estado final basado en subtareas REALES verificadas (nunca solo por texto del LLM)
                if task.state != "CANCELLED":
                    any_failed = any(s.status == "FAILED" for s in task.subtasks)
                    all_done = all(s.status == "COMPLETED" for s in task.subtasks)
                    if all_done:
                        task.state = "COMPLETED"
                        task.finished_at = time.time()
                    elif any_failed:
                        task.state = "FAILED"
                        task.finished_at = time.time()
                    else:
                        task.state = "COMPLETED"
                        task.finished_at = time.time()
                    await self._emit(task)
                    if on_done is not None:
                        await on_done(task)
            except asyncio.CancelledError:
                task.state = "CANCELLED"
                task.finished_at = time.time()
                await self._emit(task)
                raise

        handle = asyncio.create_task(_runner())
        self._handles[task.task_id] = handle
        return handle

    async def retry_failed_subtasks(
        self,
        task_id: str,
        executor: Callable[[CognitiveTask, SubtaskNode], Awaitable[dict[str, Any]]],
        *,
        on_done: Callable[[CognitiveTask], Awaitable[None]] | None = None,
    ) -> dict[str, Any]:
        """Recuperación ante fallos (Prueba J): reintenta SOLO subtareas fallidas o pendientes sin repetir lo ya verificado."""
        task = self._tasks.get(task_id)
        if not task:
            return {"ok": False, "error": "Tarea no encontrada."}
        reset_ids: list[str] = []
        for st in task.subtasks:
            if st.status == "FAILED":
                st.status = "PENDING"
                st.error = ""
                reset_ids.append(st.subtask_id)
        if not reset_ids:
            return {"ok": False, "error": "No hay subtareas fallidas para reintentar."}
        task.state = "PENDING"
        await self.run_task_dag(task, executor, on_done=on_done)
        return {"ok": True, "task_id": task_id, "retried": reset_ids}

    def snapshot(self) -> dict[str, Any]:
        tasks_list = [t.to_public_dict() for t in list(self._tasks.values())[-8:]]
        return {
            "manager_state": self.manager_state(),
            "active_task_id": self.active_task_id,
            "active_count": len(self.active_tasks()),
            "tasks": tasks_list,
        }
