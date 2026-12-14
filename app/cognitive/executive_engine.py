"""Motor Ejecutivo Central, Memoria Operativa, Ciclo Autónomo e Integridad Ejecutiva de SERAPH.

Consolida una única arquitectura ejecutiva compartida por voz, texto, Gemini Function Calling,
interfaz, Neural Archive, Obsidian y Windows (Secciones 2, 3, 4, 5, 8 y 9):

- Estado operativo compartido (`ExecutiveOperationalState`): poblado EXCLUSIVAMENTE con resultados
  verificados de herramientas reales (nunca a partir de suposiciones del LLM).
- Resolución semántica de referencias (`resolve_contextual_reference`): resuelve anáforas reales
  («ábrelo», «abrilo», «ábrelas», «cualquiera», «el segundo», «ese mismo», «no ese, el anterior»,
  «ahora en Obsidian», «enfócalo», «pero ábrelo de verdad», «ahora minimízalo», «vuelve a traerlo»,
  «ponlo al lado de Obsidian», «continúa»).
- Ciclo autónomo persistente (`ExecutiveCycleRunner`):
  INTERPRETAR → PLANIFICAR → EJECUTAR → OBSERVAR → VERIFICAR → CORREGIR → COMPLETAR
  con estados mínimos: PLANNED, EXECUTING, QUEUED, WAITING_CONFIRMATION, VERIFIED,
  PARTIALLY_COMPLETED, FAILED, INTERRUPTED, CANCELLED.
- Verificación estructural de afirmaciones ejecutivas (`verify_executive_claims`): impide afirmar
  aperturas, creaciones, búsquedas o manipulaciones sin evidencia correlacionada de la acción exacta.
"""
from __future__ import annotations

import asyncio
import re
import time
import unicodedata
from dataclasses import dataclass, field
from datetime import datetime, timezone
from enum import Enum
from typing import Any
from uuid import uuid4


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _fold(text: str) -> str:
    clean = "".join(
        c for c in unicodedata.normalize("NFD", str(text or "").strip())
        if not unicodedata.combining(c)
    )
    clean = re.sub(r"^[¿¡\s]+", "", clean)
    clean = re.sub(r"^(?:(?:hola|oye|okay|okey|ok|bueno|vale|ey|hey)\b\s*)*serap?h\b\s*[,.:;!¡¿?]*\s*", "", clean, flags=re.I)
    clean = re.sub(r"^(?:(?:okay|okey|ok|bueno|vale|dale|listo|oye|mira|a\s+ver)\b\s*[,.:;!]?\s*)+", "", clean, flags=re.I)
    return re.sub(r"[¿?¡!.,;]+$", "", clean).strip().lower()


# ---------------------------------------------------------------------------
# 1. Estados mínimos del ciclo autónomo y etapas verificables (Secciones 4 y 5)
# ---------------------------------------------------------------------------

class ExecutiveGoalState(str, Enum):
    PLANNED = "PLANNED"
    EXECUTING = "EXECUTING"
    QUEUED = "QUEUED"
    WAITING_CONFIRMATION = "WAITING_CONFIRMATION"
    VERIFIED = "VERIFIED"
    PARTIALLY_COMPLETED = "PARTIALLY_COMPLETED"
    FAILED = "FAILED"
    INTERRUPTED = "INTERRUPTED"
    CANCELLED = "CANCELLED"


class ActionStage(str, Enum):
    RECEIVED = "received"
    PLANNED = "planned"
    SENT = "sent"
    ACCEPTED = "accepted"
    EXECUTED = "executed"
    VERIFIED = "verified"
    VISIBLE = "visible"


@dataclass
class ActionEvidence:
    request_id: str
    action_id: str
    tool_name: str
    stage: ActionStage = ActionStage.RECEIVED
    ok: bool = False
    verified: bool = False
    visible: bool = False
    queued: bool = False
    entity_kind: str = ""  # note | file | window | app | node | view | simulation | other
    entity_id: str = ""
    title: str = ""
    rel_path: str = ""
    path: str = ""
    active_file: str = ""
    active_leaf: str = ""
    hwnd: int | None = None
    process: str = ""
    window_state: str = ""
    error: str = ""
    summary: str = ""
    data: dict[str, Any] = field(default_factory=dict)
    timestamp: str = field(default_factory=_utc_now)
    duration_ms: float = 0.0

    def to_dict(self) -> dict[str, Any]:
        return {
            "request_id": self.request_id,
            "action_id": self.action_id,
            "tool_name": self.tool_name,
            "stage": self.stage.value,
            "ok": self.ok,
            "verified": self.verified,
            "visible": self.visible,
            "queued": self.queued,
            "entity_kind": self.entity_kind,
            "entity_id": self.entity_id,
            "title": self.title,
            "rel_path": self.rel_path,
            "path": self.path,
            "active_file": self.active_file,
            "active_leaf": self.active_leaf,
            "hwnd": self.hwnd,
            "process": self.process,
            "window_state": self.window_state,
            "error": self.error,
            "summary": self.summary,
            "timestamp": self.timestamp,
            "duration_ms": round(self.duration_ms, 2),
        }


@dataclass
class ExecutiveAction:
    action_id: str
    title: str
    tool_name: str
    args: dict[str, Any] = field(default_factory=dict)
    depends_on: list[str] = field(default_factory=list)
    success_criteria: str = "tool_ok_and_verified"
    from_step: str = ""  # paso del cual heredar candidato real (ej. resultado de búsqueda)
    candidate_index: int = 0
    max_retries: int = 1
    timeout_s: float = 12.0
    status: ExecutiveGoalState = ExecutiveGoalState.PLANNED
    attempts: int = 0
    evidence: ActionEvidence | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "action_id": self.action_id,
            "title": self.title,
            "tool_name": self.tool_name,
            "args": dict(self.args),
            "depends_on": list(self.depends_on),
            "success_criteria": self.success_criteria,
            "status": self.status.value,
            "attempts": self.attempts,
            "evidence": self.evidence.to_dict() if self.evidence else None,
        }


@dataclass
class ExecutiveGoal:
    goal_id: str
    request_id: str
    original_request: str
    objective: str
    actions: list[ExecutiveAction] = field(default_factory=list)
    status: ExecutiveGoalState = ExecutiveGoalState.PLANNED
    created_at: str = field(default_factory=_utc_now)
    updated_at: str = field(default_factory=_utc_now)
    interruption_reason: str = ""
    cancellation_reason: str = ""

    def pending_actions(self) -> list[ExecutiveAction]:
        return [
            a for a in self.actions
            if a.status in {ExecutiveGoalState.PLANNED, ExecutiveGoalState.INTERRUPTED, ExecutiveGoalState.QUEUED}
        ]

    def recompute_status(self) -> ExecutiveGoalState:
        if self.status in {ExecutiveGoalState.CANCELLED, ExecutiveGoalState.INTERRUPTED}:
            return self.status
        if not self.actions:
            return self.status
        states = [a.status for a in self.actions]
        if any(s == ExecutiveGoalState.WAITING_CONFIRMATION for s in states):
            self.status = ExecutiveGoalState.WAITING_CONFIRMATION
        elif any(s == ExecutiveGoalState.EXECUTING for s in states):
            self.status = ExecutiveGoalState.EXECUTING
        elif all(s == ExecutiveGoalState.VERIFIED for s in states):
            self.status = ExecutiveGoalState.VERIFIED
        elif any(s == ExecutiveGoalState.QUEUED for s in states) and not any(s == ExecutiveGoalState.FAILED for s in states):
            self.status = ExecutiveGoalState.QUEUED if all(s in {ExecutiveGoalState.QUEUED, ExecutiveGoalState.VERIFIED} for s in states) else ExecutiveGoalState.PARTIALLY_COMPLETED
        elif any(s in {ExecutiveGoalState.VERIFIED, ExecutiveGoalState.QUEUED} for s in states):
            self.status = ExecutiveGoalState.PARTIALLY_COMPLETED
        elif all(s == ExecutiveGoalState.PLANNED for s in states):
            self.status = ExecutiveGoalState.PLANNED
        else:
            self.status = ExecutiveGoalState.FAILED
        self.updated_at = _utc_now()
        return self.status

    def to_dict(self) -> dict[str, Any]:
        return {
            "goal_id": self.goal_id,
            "request_id": self.request_id,
            "original_request": self.original_request,
            "objective": self.objective,
            "status": self.status.value,
            "actions": [a.to_dict() for a in self.actions],
            "created_at": self.created_at,
            "updated_at": self.updated_at,
            "interruption_reason": self.interruption_reason,
            "cancellation_reason": self.cancellation_reason,
        }


# ---------------------------------------------------------------------------
# 2. Memoria Operativa Compartida (Sección 3)
# ---------------------------------------------------------------------------

class ExecutiveOperationalState:
    """Estado operativo compartido poblado EXCLUSIVAMENTE por evidencias de herramientas reales."""

    def __init__(self) -> None:
        self.active_goal: ExecutiveGoal | None = None
        self.goal_history: list[ExecutiveGoal] = []
        self.last_entity: dict[str, Any] | None = None
        self.previous_entity: dict[str, Any] | None = None
        self.last_search_query: str = ""
        self.last_search_results: list[dict[str, Any]] = []
        self.verified_entities: dict[str, dict[str, Any]] = {}
        self.active_document: dict[str, Any] | None = None
        self.active_window: dict[str, Any] | None = None
        self.active_app: str | None = None
        self.ophanim_state: dict[str, Any] = {
            "mode": "ophanim",
            "selected_id": None,
            "selected_title": "",
            "visible": False,
            "connected": False,
        }
        self.active_simulation: dict[str, Any] | None = None
        self.pending_choice: dict[str, Any] | None = None
        self.last_failed_action: dict[str, Any] | None = None
        self.recent_evidences: list[ActionEvidence] = []
        self._recent_domain: str = ""  # "archive" | "windows" | "lab" | ""

    def _set_last_entity(self, ent: dict[str, Any]) -> None:
        if self.last_entity and self.last_entity.get("id") != ent.get("id"):
            self.previous_entity = dict(self.last_entity)
        self.last_entity = dict(ent)

    def register_verified_note(self, item: dict[str, Any]) -> dict[str, Any]:
        nid = str(item.get("note_id") or item.get("id") or "").strip()
        rel = str(item.get("rel_path") or "").strip()
        title = str(item.get("title") or "").strip()
        rec = {
            "kind": "note",
            "id": nid or rel,
            "note_id": nid,
            "rel_path": rel,
            "title": title,
            "domain": str(item.get("domain") or ""),
            "status": str(item.get("status") or ""),
            "verified_at": _utc_now(),
        }
        if nid:
            self.verified_entities[nid] = rec
        if rel:
            self.verified_entities[rel] = rec
        if title:
            self.verified_entities[_fold(title)] = rec
        return rec

    def register_verified_file(self, item: dict[str, Any]) -> dict[str, Any]:
        p = str(item.get("path") or "").strip()
        name = str(item.get("name") or "").strip()
        rec = {
            "kind": "file",
            "id": str(item.get("file_id") or p),
            "path": p,
            "title": name or p,
            "verified_at": _utc_now(),
        }
        if p:
            self.verified_entities[p] = rec
        if name:
            self.verified_entities[_fold(name)] = rec
        return rec

    def record_tool_outcome(
        self,
        tool_name: str,
        args: dict[str, Any],
        result: dict[str, Any],
        *,
        request_id: str = "",
        action_id: str = "",
        duration_ms: float = 0.0,
    ) -> ActionEvidence:
        """Actualiza la memoria operativa a partir de un resultado real de herramienta."""
        req_id = request_id or f"req-{uuid4().hex[:10]}"
        act_id = action_id or f"act-{uuid4().hex[:8]}"
        ok = bool(result.get("ok"))
        data = result.get("data") if isinstance(result.get("data"), dict) else (result.get("result") if isinstance(result.get("result"), dict) else {})
        summary = str(result.get("summary") or result.get("reply") or "")
        err = str(result.get("error") or data.get("error") or "")

        ev = ActionEvidence(
            request_id=str(data.get("request_id") or req_id),
            action_id=str(data.get("action_id") or act_id),
            tool_name=tool_name,
            ok=ok,
            error=err,
            summary=summary,
            data=data,
            duration_ms=duration_ms,
        )

        # --- ARCHIVE TOOLS ---
        if tool_name in {"archive.search", "archive.list_notes"}:
            self._recent_domain = "archive"
            raw_items = data.get("results") if isinstance(data.get("results"), list) else (data.get("notes") if isinstance(data.get("notes"), list) else [])
            verified_list = [self.register_verified_note(it) for it in raw_items if isinstance(it, dict) and (it.get("note_id") or it.get("rel_path"))]
            self.last_search_query = str(args.get("query") or data.get("query") or "")
            self.last_search_results = verified_list
            ev.entity_kind = "note"
            ev.verified = ok
            ev.stage = ActionStage.VERIFIED if ok else ActionStage.EXECUTED
            if verified_list:
                self._set_last_entity(verified_list[0])
                ev.entity_id = verified_list[0]["note_id"]
                ev.title = verified_list[0]["title"]
                ev.rel_path = verified_list[0]["rel_path"]
                if len(verified_list) > 1:
                    self.pending_choice = {
                        "kind": "note",
                        "action_hint": "archive.open_note",
                        "candidates": verified_list[:8],
                        "query": self.last_search_query,
                    }
                else:
                    self.pending_choice = None
            else:
                self.pending_choice = None

        elif tool_name == "archive.read_note":
            self._recent_domain = "archive"
            ev.entity_kind = "note"
            if ok and (data.get("note_id") or data.get("rel_path")):
                rec = self.register_verified_note(data)
                self._set_last_entity(rec)
                ev.entity_id = rec["note_id"]
                ev.title = rec["title"]
                ev.rel_path = rec["rel_path"]
                ev.verified = True
                ev.stage = ActionStage.VERIFIED
            else:
                ev.stage = ActionStage.EXECUTED

        elif tool_name == "archive.open_note":
            self._recent_domain = "archive"
            ev.entity_kind = "note"
            ev.entity_id = str(data.get("note_id") or "")
            ev.title = str(data.get("title") or "")
            ev.rel_path = str(data.get("rel_path") or "")
            ev.active_file = str(data.get("active_file") or "")
            ev.active_leaf = str(data.get("active_leaf") or "")
            confirmed = bool(data.get("confirmed"))
            visible = bool(data.get("visible"))
            queued = bool(data.get("queued_for_reconnect") or data.get("queued"))
            ev.verified = confirmed
            ev.visible = visible
            ev.queued = queued
            if confirmed and visible:
                ev.stage = ActionStage.VISIBLE
            elif confirmed:
                ev.stage = ActionStage.VERIFIED
            elif queued:
                ev.stage = ActionStage.SENT
            else:
                ev.stage = ActionStage.EXECUTED

            if ev.rel_path and data.get("exists", True) is not False and data.get("status") != "not_found":
                rec = self.register_verified_note(data)
                self._set_last_entity(rec)
            if confirmed:
                self.active_document = {
                    "note_id": ev.entity_id,
                    "rel_path": ev.rel_path,
                    "title": ev.title,
                    "active_file": ev.active_file or ev.rel_path,
                    "active_leaf": ev.active_leaf,
                    "visible": visible,
                    "verified_at": ev.timestamp,
                }
                self.pending_choice = None
                self.last_failed_action = None
            else:
                # Si devolvió alternativas reales (p. ej. documento no encontrado o ruta ambigua), guardarlas
                alts = data.get("related") or data.get("options") or []
                if isinstance(alts, list) and alts:
                    verified_alts = [self.register_verified_note(a) for a in alts if isinstance(a, dict) and (a.get("note_id") or a.get("rel_path"))]
                    if verified_alts:
                        self.last_search_results = verified_alts
                        self.pending_choice = {
                            "kind": "note",
                            "action_hint": "archive.open_note",
                            "candidates": verified_alts[:8],
                            "query": str(args.get("target") or args.get("rel_path") or ""),
                        }
                self.last_failed_action = {"tool_name": tool_name, "args": dict(args), "error": err or summary, "data": data}

        elif tool_name == "archive.get_active_note":
            self._recent_domain = "archive"
            ev.entity_kind = "note"
            ev.active_file = str(data.get("active_file") or data.get("rel_path") or "")
            ev.rel_path = ev.active_file
            ev.entity_id = str(data.get("note_id") or "")
            ev.title = str(data.get("title") or "")
            ev.verified = bool(ok)
            ev.visible = bool(data.get("visible"))
            ev.stage = ActionStage.VERIFIED if ok else ActionStage.EXECUTED
            if ok and ev.active_file:
                self.active_document = {
                    "note_id": ev.entity_id,
                    "rel_path": ev.active_file,
                    "title": ev.title,
                    "active_file": ev.active_file,
                    "active_leaf": str(data.get("active_leaf") or ""),
                    "visible": ev.visible,
                    "verified_at": ev.timestamp,
                }

        elif tool_name == "archive.focus_node":
            self._recent_domain = "archive"
            ev.entity_kind = "node"
            ev.entity_id = str(data.get("node_id") or data.get("domain") or "")
            ev.title = str(data.get("title") or "")
            ev.rel_path = str(data.get("rel_path") or "")
            confirmed = bool(data.get("confirmed"))
            selected = bool(data.get("selected"))
            queued = bool(data.get("queued_for_reconnect"))
            ev.verified = confirmed
            ev.visible = confirmed and data.get("scene", {}).get("visible", True) is not False
            ev.queued = queued
            if ev.visible:
                ev.stage = ActionStage.VISIBLE
            elif confirmed:
                ev.stage = ActionStage.VERIFIED
            elif selected:
                ev.stage = ActionStage.ACCEPTED
            elif queued:
                ev.stage = ActionStage.SENT
            else:
                ev.stage = ActionStage.EXECUTED
            if ev.entity_id:
                self.ophanim_state.update({
                    "selected_id": ev.entity_id,
                    "selected_title": ev.title,
                    "connected": bool(data.get("obsidian_connected", self.ophanim_state.get("connected"))),
                    "visible": ev.visible,
                })
                if data.get("node_id") and data.get("rel_path"):
                    rec = self.register_verified_note({"note_id": data["node_id"], "rel_path": data["rel_path"], "title": ev.title})
                    self._set_last_entity(rec)

        elif tool_name == "archive.open_view":
            self._recent_domain = "archive"
            ev.entity_kind = "view"
            ev.entity_id = str(data.get("view_id") or args.get("view_id") or "ophanim")
            confirmed = bool(data.get("confirmed"))
            queued = bool(data.get("queued_for_reconnect"))
            ev.verified = confirmed
            ev.visible = confirmed and data.get("scene", {}).get("visible", True) is not False
            ev.queued = queued
            ev.stage = ActionStage.VISIBLE if ev.visible else (ActionStage.VERIFIED if confirmed else (ActionStage.SENT if queued else ActionStage.EXECUTED))
            self.ophanim_state.update({
                "mode": ev.entity_id,
                "connected": bool(data.get("obsidian_connected", self.ophanim_state.get("connected"))),
                "visible": ev.visible,
            })

        elif tool_name == "archive.create_note":
            self._recent_domain = "archive"
            ev.entity_kind = "note"
            if ok and data.get("note_id"):
                rec = self.register_verified_note(data)
                self._set_last_entity(rec)
                ev.entity_id = rec["note_id"]
                ev.title = rec["title"]
                ev.rel_path = rec["rel_path"]
                ev.verified = True
                ev.stage = ActionStage.VERIFIED

        # --- WINDOWS OS SYSTEM AGENT TOOLS ---
        elif tool_name == "os.launch_app":
            self._recent_domain = "windows"
            ev.entity_kind = "app"
            ev.process = str(data.get("process") or data.get("app") or args.get("app_name") or "")
            ev.title = str(data.get("window_title") or data.get("app") or args.get("app_name") or "")
            ev.hwnd = int(data["hwnd"]) if data.get("hwnd") else None
            win_ver = bool(data.get("window_verified"))
            ev.verified = bool(ok and (win_ver or data.get("verified")))
            ev.visible = bool(data.get("visible", win_ver))
            ev.stage = ActionStage.VISIBLE if ev.visible else (ActionStage.VERIFIED if ev.verified else ActionStage.EXECUTED)
            if ok:
                self.active_app = str(data.get("app") or ev.process)
                win_rec = {
                    "kind": "window",
                    "id": str(ev.hwnd or self.active_app),
                    "hwnd": ev.hwnd,
                    "pid": data.get("pid"),
                    "process": ev.process,
                    "app": self.active_app,
                    "title": ev.title,
                    "bounds": data.get("bounds"),
                    "state": "normal",
                    "verified_at": ev.timestamp,
                }
                self.active_window = win_rec
                self._set_last_entity(win_rec)
                self.last_failed_action = None
            else:
                self.last_failed_action = {"tool_name": tool_name, "args": dict(args), "error": err or summary, "data": data}

        elif tool_name in {"os.control_window", "os.arrange_side_by_side", "os.get_active_window"}:
            self._recent_domain = "windows"
            ev.entity_kind = "window"
            ev.hwnd = int(data["hwnd"]) if data.get("hwnd") else None
            ev.process = str(data.get("process") or "")
            ev.title = str(data.get("title") or "")
            ev.window_state = str(data.get("window_state") or data.get("action") or "")
            ev.verified = bool(ok and data.get("verified", ok))
            ev.visible = bool(ev.verified and ev.window_state != "minimized")
            ev.stage = ActionStage.VISIBLE if ev.visible else (ActionStage.VERIFIED if ev.verified else ActionStage.EXECUTED)
            if ok and (ev.hwnd or ev.title):
                win_rec = {
                    "kind": "window",
                    "id": str(ev.hwnd or ev.title),
                    "hwnd": ev.hwnd,
                    "process": ev.process,
                    "app": ev.process.replace(".exe", "") if ev.process else (self.active_app or ""),
                    "title": ev.title,
                    "bounds": data.get("actual_bounds") or data.get("bounds"),
                    "state": ev.window_state or "normal",
                    "verified_at": ev.timestamp,
                }
                self.active_window = win_rec
                self._set_last_entity(win_rec)
                self.last_failed_action = None

        elif tool_name == "os.search_files":
            self._recent_domain = "windows"
            ev.entity_kind = "file"
            raw_files = data.get("files") if isinstance(data.get("files"), list) else []
            vfiles = [self.register_verified_file(f) for f in raw_files if isinstance(f, dict) and f.get("path")]
            ev.verified = ok
            ev.stage = ActionStage.VERIFIED if ok else ActionStage.EXECUTED
            if vfiles:
                self._set_last_entity(vfiles[0])
                if len(vfiles) > 1:
                    self.pending_choice = {"kind": "file", "action_hint": "os.open_document", "candidates": vfiles[:8]}

        elif tool_name == "os.open_document":
            self._recent_domain = "windows"
            ev.entity_kind = "file"
            ev.path = str(data.get("opened") or args.get("path") or "")
            ev.verified = bool(ok and data.get("verified", ok))
            ev.visible = bool(data.get("visible", ev.verified))
            ev.stage = ActionStage.VISIBLE if ev.visible else (ActionStage.VERIFIED if ev.verified else ActionStage.EXECUTED)
            if ok and ev.path:
                self.register_verified_file({"path": ev.path, "name": ev.path.replace("\\", "/").rsplit("/", 1)[-1]})

        else:
            ev.verified = ok
            ev.stage = ActionStage.VERIFIED if ok else ActionStage.EXECUTED

        self.recent_evidences.append(ev)
        if len(self.recent_evidences) > 40:
            self.recent_evidences = self.recent_evidences[-40:]
        return ev

    def sync_simulation(self, scene_id: str, revision: Any = None, title: str = "") -> None:
        self._recent_domain = "lab"
        self.active_simulation = {"scene_id": scene_id, "revision": revision, "title": title, "verified_at": _utc_now()}

    def mark_interrupted(self, reason: str = "voice_barge_in") -> None:
        """Detener audio no destruye el objetivo ni las candidatas ya obtenidas (Sección 9)."""
        if self.active_goal and self.active_goal.status in {ExecutiveGoalState.PLANNED, ExecutiveGoalState.EXECUTING, ExecutiveGoalState.QUEUED}:
            self.active_goal.status = ExecutiveGoalState.INTERRUPTED
            self.active_goal.interruption_reason = reason
            self.active_goal.updated_at = _utc_now()

    def cancel_active_goal(self, reason: str = "cancelacion_explicita") -> ExecutiveGoal | None:
        if self.active_goal is None:
            return None
        g = self.active_goal
        g.status = ExecutiveGoalState.CANCELLED
        g.cancellation_reason = reason
        for a in g.actions:
            if a.status in {ExecutiveGoalState.PLANNED, ExecutiveGoalState.EXECUTING, ExecutiveGoalState.QUEUED, ExecutiveGoalState.INTERRUPTED}:
                a.status = ExecutiveGoalState.CANCELLED
        g.updated_at = _utc_now()
        self.goal_history.append(g)
        self.active_goal = None
        return g

    def set_active_goal(self, goal: ExecutiveGoal) -> None:
        if self.active_goal and self.active_goal.goal_id != goal.goal_id:
            self.goal_history.append(self.active_goal)
            if len(self.goal_history) > 20:
                self.goal_history = self.goal_history[-20:]
        self.active_goal = goal

    def build_prompt_context(self) -> str:
        """Contexto compacto y verificado para inyectar al LLM (cero datos inventados)."""
        lines: list[str] = []
        if self.active_goal:
            lines.append(
                f"Objetivo operativo activo ({self.active_goal.status.value}): {self.active_goal.objective}"
            )
        if self.active_document:
            lines.append(
                f"Documento Markdown activo verificado en Obsidian: «{self.active_document.get('title') or self.active_document.get('rel_path')}» "
                f"(id={self.active_document.get('note_id')}, ruta={self.active_document.get('rel_path')}, visible={self.active_document.get('visible')})"
            )
        if self.last_search_results:
            sample = "; ".join(
                f"[{i+1}] «{n['title']}» (note_id={n['note_id']}, rel_path={n['rel_path']})"
                for i, n in enumerate(self.last_search_results[:5])
            )
            lines.append(f"Últimos resultados reales de búsqueda documental: {sample}")
        if self.active_window:
            lines.append(
                f"Ventana Windows activa controlada: «{self.active_window.get('title')}» "
                f"(proceso={self.active_window.get('process')}, estado={self.active_window.get('state')}, hwnd={self.active_window.get('hwnd')})"
            )
        if self.ophanim_state.get("selected_id"):
            lines.append(
                f"Ophanim 3D: modo={self.ophanim_state.get('mode')}, nodo={self.ophanim_state.get('selected_id')} "
                f"(«{self.ophanim_state.get('selected_title')}»), conectado={self.ophanim_state.get('connected')}"
            )
        if not lines:
            return ""
        return (
            "[Estado operativo verificado de SERAPH (usa SOLO estos IDs/rutas reales; JAMÁS inventes archivos ni afirmes acciones sin ejecutar herramienta)]:\n- "
            + "\n- ".join(lines)
        )

    def snapshot(self) -> dict[str, Any]:
        return {
            "active_goal": self.active_goal.to_dict() if self.active_goal else None,
            "last_entity": dict(self.last_entity) if self.last_entity else None,
            "last_search_query": self.last_search_query,
            "last_search_results_count": len(self.last_search_results),
            "active_document": dict(self.active_document) if self.active_document else None,
            "active_window": dict(self.active_window) if self.active_window else None,
            "active_app": self.active_app,
            "ophanim_state": dict(self.ophanim_state),
            "active_simulation": dict(self.active_simulation) if self.active_simulation else None,
            "pending_choice": dict(self.pending_choice) if self.pending_choice else None,
            "recent_domain": self._recent_domain,
            "recent_evidences_count": len(self.recent_evidences),
        }


# ---------------------------------------------------------------------------
# 3. Detección semántica de intención ejecutiva y resolución de referencias
# ---------------------------------------------------------------------------

_NOTE_QUERY_RE = re.compile(
    r"\b(?:que\s+(?:notas?|apuntes?|documentos?|archivos?)\s+(?:tengo|tenemos|hay|existen)|"
    r"cuales?\s+(?:notas?|apuntes?|documentos?)|"
    r"(?:busca|buscar|encuentra|lista|listar|consulta|revisa|muestra|muestrame)\s+(?:las?\s+|mis\s+|los\s+)?(?:notas?|apuntes?|documentos?|archivos?))\b",
    re.I,
)

_OPEN_NOTE_EXPLICIT_RE = re.compile(
    r"^(?:(?:por\s+favor|porfa|ahora|seraph)\s+)*"
    r"(?:abre|abrir|abreme|abrilo|abrelo|muestra|muestrame|carga)\s+"
    r"(?:(?:la|el|esta|esa|mi)\s+)?"
    r"(?:nota|documento|apunte|archivo)\s+(.+?)(?:\s+en\s+(?:obsidian|la\s+boveda|neural\s+archive))?$",
    re.I,
)

_OPEN_MD_FILE_RE = re.compile(
    r"^(?:(?:por\s+favor|porfa|ahora)\s+)*"
    r"(?:abre|abrir|abreme|muestra|muestrame|lee|leer)\s+"
    r"(?:(?:el\s+archivo|la\s+nota|el\s+documento)\s+)?"
    r"([A-Za-z0-9ÁÉÍÓÚáéíóúÑñ_./\- ]+\.md)(?:\s+en\s+(?:obsidian|la\s+boveda|neural\s+archive))?$",
    re.I,
)

_LAUNCH_APP_RE = re.compile(
    r"^(?:(?:por\s+favor|porfa|ahora|puedes|podrias)\s+)*"
    r"(?:abre|abrir|inicia|iniciar|lanza|lanzar|ejecuta|ejecutar)\s+"
    r"(?:el\s+|la\s+)?(bloc\s+de\s+notas|notepad|visual\s+studio\s+code|vs\s*code|vscode|matlab|arduino(?:\s+ide)?|explorador(?:\s+de\s+archivos)?|powershell|terminal)$",
    re.I,
)

_WINDOW_SIDE_BY_SIDE_RE = re.compile(
    r"\b(?:pon(?:lo|la)?|coloca(?:lo|la)?|ubica(?:lo|la)?|acomoda(?:lo|la)?|divide)\s+"
    r"(?:(.+?)\s+)?(?:al\s+lado\s+de|junto\s+a|a\s+la\s+par\s+de)\s+(.+)$",
    re.I,
)

_DEICTIC_OPEN_RE = re.compile(
    r"^(?:(?:pero|y|si|dale|por\s+favor|porfa|ahora|mejor|ya)\s+)*"
    r"(?:abre(?:me(?:los|las|lo|la)?|los|las|lo|la)?|abri(?:los|las|lo|la)|abrir(?:los|las|lo|la)?|"
    r"muestra(?:me)?(?:los|las|lo|la)|trae(?:los|las|lo|la)|hazlo(?:\s+ahora)?)"
    r"(?:\s+(?:de\s+verdad|por\s+favor|porfa|ahora|en\s+obsidian|ya|abrilo|abrelo|abrelas))*$",
    re.I,
)

_CHOICE_INDEX_RE = re.compile(
    r"^(?:(?:abre|abrir|abrilo|abrelo|muestra|muestrame|elige|escoge|pon)\s+)?(?:la\s+|el\s+)?"
    r"(cualquiera|primero|primera|uno|una|segundo|segunda|tercero|tercera|cuarto|cuarta|ultimo|ultima|ese\s+mismo|esa\s+misma|el\s+mismo|la\s+misma|anterior|el\s+anterior|la\s+anterior)"
    r"(?:\s+(?:por\s+favor|porfa|de\s+ellos|de\s+esas|en\s+obsidian))?$",
    re.I,
)

_NO_PREVIOUS_RE = re.compile(r"\bno\s+(?:ese|esa|eso)\s*,?\s*(?:el|la)\s+anterior\b", re.I)

_FOCUS_DEICTIC_RE = re.compile(
    r"^(?:(?:ahora|y|despues|luego|por\s+favor|porfa)\s+)*"
    r"(?:enfoca(?:lo|la)?|centra(?:lo|la)?)(?:\s+(?:su\s+nodo|el\s+nodo))?(?:\s+en\s+(?:ophanim|obsidian|el\s+grafo))?$",
    re.I,
)

_WINDOW_DEICTIC_MIN_RE = re.compile(
    r"^(?:(?:ahora|y|por\s+favor|porfa)\s+)*(?:minimiza(?:lo|la)?|oculta(?:lo|la)?)(?:\s+ahora)?$",
    re.I,
)
_WINDOW_DEICTIC_MAX_RE = re.compile(
    r"^(?:(?:ahora|y|por\s+favor|porfa)\s+)*(?:maximiza(?:lo|la)?|pon(?:lo|la)\s+en\s+pantalla\s+completa)$",
    re.I,
)
_WINDOW_DEICTIC_RESTORE_RE = re.compile(
    r"^(?:(?:ahora|y|por\s+favor|porfa)\s+)*"
    r"(?:vuelve\s+a\s+traer(?:lo|la)|trae(?:lo|la)\s+(?:de\s+vuelta|otra\s+vez|al\s+frente)|"
    r"restaura(?:lo|la)|recupera(?:lo|la)|muestra(?:lo|la)\s+de\s+nuevo|enfoca\s+la\s+ventana)$",
    re.I,
)
_CONTINUE_GOAL_RE = re.compile(
    r"^(?:(?:ok|okay|si|dale|bueno|por\s+favor|porfa)\s+)*(?:continua|sigue|prosigue|reanuda|termina(?:lo)?|hazlo\s+ahora)$",
    re.I,
)
_NOW_IN_OBSIDIAN_RE = re.compile(
    r"^(?:(?:y\s+)?ahora\s+)?en\s+obsidian(?:\s+por\s+favor|\s+porfa)?$",
    re.I,
)

_APP_NAME_CANONICAL: dict[str, str] = {
    "bloc de notas": "notepad",
    "notepad": "notepad",
    "visual studio code": "vscode",
    "vs code": "vscode",
    "vscode": "vscode",
    "matlab": "matlab",
    "arduino": "arduino_ide",
    "arduino ide": "arduino_ide",
    "explorador": "explorer",
    "explorador de archivos": "explorer",
    "powershell": "powershell",
    "terminal": "powershell",
}


def is_executive_or_contextual_request(text: str, state: ExecutiveOperationalState | None = None) -> bool:
    """Determina si el turno expresa una intención ejecutiva o referencia operativa (Secciones 2 y 8).

    Garantiza que consultas como «¿Qué notas tenemos en teoría de control?», «Okay, ábrelas porfa»,
    «Cualquiera», «Pero abrilo por favor abrilo» o «Abre el Bloc de notas» NUNCA sean degradadas
    a SHORT_ANSWER / REALTIME_CONVERSATION sin herramientas.
    """
    q = _fold(text)
    if not q:
        return False
    if _NOTE_QUERY_RE.search(q) or _OPEN_NOTE_EXPLICIT_RE.match(q) or _OPEN_MD_FILE_RE.match(q):
        return True
    if _LAUNCH_APP_RE.match(q) or _WINDOW_SIDE_BY_SIDE_RE.search(q):
        return True
    if re.search(r"\b(?:abre|abrir|inicia|lanza|minimiza|maximiza|restaura|cierra|enfoca|busca|encuentra|lee|crea|guarda|elimina|organiza|ejecuta)\b", q):
        if re.search(r"\b(?:nota|notas|apunte|apuntes|archivo|documento|boveda|obsidian|ophanim|ventana|bloc|notepad|vscode|matlab|carpeta|script|espacio\s+de\s+trabajo|\.md|\.py|\.pdf)\b", q):
            return True
    # Referencias anafóricas/deícticas cuando hay contexto operativo real activo
    has_ctx = state is not None and bool(
        state.last_search_results
        or state.active_document
        or state.active_window
        or state.last_entity
        or state.pending_choice
        or state.last_failed_action
        or (state.active_goal and state.active_goal.pending_actions())
    )
    if has_ctx:
        if (
            _DEICTIC_OPEN_RE.match(q)
            or _CHOICE_INDEX_RE.match(q)
            or _NO_PREVIOUS_RE.search(q)
            or _FOCUS_DEICTIC_RE.match(q)
            or _WINDOW_DEICTIC_MIN_RE.match(q)
            or _WINDOW_DEICTIC_MAX_RE.match(q)
            or _WINDOW_DEICTIC_RESTORE_RE.match(q)
            or _CONTINUE_GOAL_RE.match(q)
            or _NOW_IN_OBSIDIAN_RE.match(q)
        ):
            return True
    return False


def _extract_note_search_topic(q: str) -> str:
    patterns = (
        r"(?:que\s+(?:notas?|apuntes?|documentos?|archivos?)\s+(?:tengo|tenemos|hay|existen))\s*(?:en|sobre|de|acerca\s+de|relacionad[oa]s?\s+con)?\s*(.+)?$",
        r"(?:cuales?\s+(?:notas?|apuntes?|documentos?)\s+(?:tengo|tenemos|hay)?)\s*(?:en|sobre|de|acerca\s+de)?\s*(.+)?$",
        r"(?:busca|buscar|encuentra|consulta|revisa|lista|listar|muestra|muestrame)\s+(?:todas?\s+las?\s+|las?\s+|mis\s+|los\s+)?(?:notas?|apuntes?|documentos?)\s*(?:en|sobre|de|acerca\s+de|relacionad[oa]s?\s+con)?\s*(.+)?$",
    )
    for pat in patterns:
        m = re.search(pat, q, re.I)
        if m:
            topic = str(m.group(1) or "").strip()
            topic = re.sub(r"\b(?:en\s+(?:obsidian|la\s+boveda|neural\s+archive|ophanim))\b", "", topic, flags=re.I).strip()
            topic = re.sub(r"^(?:en|sobre|de|acerca\s+de)\s+", "", topic, flags=re.I).strip()
            return topic
    return ""


def _resolve_ordinal_index(token: str, total: int) -> int:
    t = _fold(token)
    if t in {"cualquiera", "primero", "primera", "uno", "una", "ese mismo", "esa misma", "el mismo", "la misma"}:
        return 0
    if t in {"segundo", "segunda"}:
        return 1 if total >= 2 else 0
    if t in {"tercero", "tercera"}:
        return 2 if total >= 3 else max(0, total - 1)
    if t in {"cuarto", "cuarta"}:
        return 3 if total >= 4 else max(0, total - 1)
    if t in {"ultimo", "ultima"}:
        return max(0, total - 1)
    return 0


def plan_executive_goal(
    text: str,
    state: ExecutiveOperationalState,
    *,
    request_id: str = "",
) -> ExecutiveGoal | None:
    """Interpreta y planifica un objetivo ejecutivo estructurado usando estado operativo real.

    Cubre:
    - Consultas documentales reales («¿Qué notas tenemos en teoría de control?»).
    - Apertura real de documentos Markdown («Abre la nota Teoría de control en Obsidian», «Abre Routh-Hurwitz_Estabilidad.md»).
    - Resolución de referencias reales («Ábrelas», «Cualquiera», «El segundo», «No ese, el anterior»,
      «Pero abrilo por favor abrilo», «Enfócalo», «Ahora en Obsidian», «Continúa»).
    - Acciones compuestas multi-paso con dependencias (Caso D: «Abre Obsidian, busca mis apuntes sobre teoría de control,
      abre uno y después enfoca su nodo en Ophanim»).
    - Control de aplicaciones y ventanas Windows (Caso E: «Abre el Bloc de notas», «Ahora minimízalo»,
      «Vuelve a traerlo», «Ponlo al lado de Obsidian»).
    """
    req_id = request_id or f"req-{uuid4().hex[:10]}"
    q = _fold(text)
    if not q:
        return None
    # Respetar negaciones explícitas («no abras...», «no minimices...»)
    if re.match(r"^(?:no|nunca|jamas)\s+(?:abras?|abrir|minimices?|cierres?|elimines?|borres?|crees?)\b", q):
        return None
    # Respetar preguntas sobre cómo hacer algo («¿cómo puedo abrir Obsidian?»)
    if re.match(r"^como\s+(?:puedo|se\s+puede|hago\s+para)\b", q):
        return None

    def _goal(objective: str, actions: list[ExecutiveAction]) -> ExecutiveGoal:
        return ExecutiveGoal(
            goal_id=f"goal-{uuid4().hex[:8]}",
            request_id=req_id,
            original_request=text.strip(),
            objective=objective,
            actions=actions,
            status=ExecutiveGoalState.PLANNED,
        )

    def _act(
        idx: int,
        title: str,
        tool_name: str,
        args: dict[str, Any],
        *,
        depends_on: list[str] | None = None,
        from_step: str = "",
        candidate_index: int = 0,
        criteria: str = "tool_ok_and_verified",
    ) -> ExecutiveAction:
        return ExecutiveAction(
            action_id=f"{req_id}-s{idx}",
            title=title,
            tool_name=tool_name,
            args=args,
            depends_on=list(depends_on or []),
            from_step=from_step,
            candidate_index=candidate_index,
            success_criteria=criteria,
        )

    # ------------------------------------------------------------------
    # A. Flujo compuesto multi-paso documental + Ophanim (Caso D)
    #    Ej: «Abre Obsidian, busca mis apuntes sobre teoría de control, abre uno y después enfoca su nodo en Ophanim»
    # ------------------------------------------------------------------
    has_obsidian_open = bool(re.search(r"\b(?:abre|abrir|inicia)\s+obsidian\b", q))
    has_search_clause = bool(re.search(r"\b(?:busca|buscar|encuentra|consulta)\s+(?:mis\s+|las?\s+)?(?:notas?|apuntes?|documentos?)\s+(?:sobre|de|en|acerca\s+de)\s+([^,.;]+)", q))
    has_open_one = bool(re.search(r"\b(?:abre|abrir)\s+(?:uno|una|alguno|alguna|el\s+primero|la\s+primera|ese|esa)\b", q))
    has_focus_ophanim = bool(re.search(r"\b(?:enfoca|centra)\s+(?:su\s+nodo|el\s+nodo|lo)?(?:\s+en\s+ophanim)?\b", q))

    if has_search_clause and (has_obsidian_open or has_open_one or has_focus_ophanim):
        m_s = re.search(r"\b(?:busca|buscar|encuentra|consulta)\s+(?:mis\s+|las?\s+)?(?:notas?|apuntes?|documentos?)\s+(?:sobre|de|en|acerca\s+de)\s+([^,.;]+?)(?=\s*(?:,|y\s+(?:abre|despues|luego|enfoca)|$))", q)
        topic = (m_s.group(1) if m_s else "").strip()
        topic = re.sub(r"\b(?:en\s+(?:obsidian|neural\s+archive|la\s+boveda))\b", "", topic).strip()
        actions: list[ExecutiveAction] = []
        step_n = 0
        open_step_id = ""
        if has_obsidian_open:
            step_n += 1
            a_open = _act(step_n, "Abrir Obsidian / vista Ophanim", "archive.open_view", {"view_id": "ophanim", "context": {}}, criteria="obsidian_connected_or_queued")
            actions.append(a_open)
            open_step_id = a_open.action_id
        step_n += 1
        a_search = _act(
            step_n,
            f"Buscar notas reales sobre «{topic}»",
            "archive.search",
            {"query": topic, "limit": 8},
            depends_on=[open_step_id] if open_step_id else [],
            criteria="search_results_non_empty",
        )
        actions.append(a_search)
        note_step_id = ""
        if has_open_one:
            step_n += 1
            a_note = _act(
                step_n,
                "Abrir documento Markdown verificado en Obsidian",
                "archive.open_note",
                {"preserve_ophanim": True},
                depends_on=[a_search.action_id],
                from_step=a_search.action_id,
                candidate_index=0,
                criteria="note_open_confirmed",
            )
            actions.append(a_note)
            note_step_id = a_note.action_id
        if has_focus_ophanim:
            step_n += 1
            src_step = note_step_id or a_search.action_id
            a_focus = _act(
                step_n,
                "Enfocar su nodo correspondiente en Ophanim 3D",
                "archive.focus_node",
                {"mode": "ophanim"},
                depends_on=[src_step],
                from_step=src_step,
                candidate_index=0,
                criteria="focus_confirmed",
            )
            actions.append(a_focus)
        return _goal(f"Flujo compuesto documental sobre «{topic}»", actions)

    # ------------------------------------------------------------------
    # B. Continuar objetivo interrumpido o pendiente (Sección 9 · Caso G)
    # ------------------------------------------------------------------
    if _CONTINUE_GOAL_RE.match(q) and state.active_goal is not None:
        pending = state.active_goal.pending_actions()
        if pending:
            rebuilt = [
                ExecutiveAction(
                    action_id=a.action_id,
                    title=a.title,
                    tool_name=a.tool_name,
                    args=dict(a.args),
                    depends_on=list(a.depends_on),
                    from_step=a.from_step,
                    candidate_index=a.candidate_index,
                    success_criteria=a.success_criteria,
                )
                for a in pending
            ]
            return _goal(f"Continuar: {state.active_goal.objective}", rebuilt)

    # ------------------------------------------------------------------
    # C. Consulta documental directa («¿Qué notas tenemos en teoría de control?»)
    # ------------------------------------------------------------------
    if _NOTE_QUERY_RE.search(q):
        topic = _extract_note_search_topic(q)
        if topic:
            return _goal(
                f"Buscar notas sobre «{topic}»",
                [_act(1, f"Buscar notas reales sobre «{topic}»", "archive.search", {"query": topic, "limit": 8})],
            )
        return _goal(
            "Listar notas registradas en Neural Archive",
            [_act(1, "Listar notas disponibles en la bóveda", "archive.list_notes", {"limit": 15})],
        )

    # ------------------------------------------------------------------
    # D. Apertura explícita de documento Markdown (Casos B y C)
    #    «Abre Routh-Hurwitz_Estabilidad.md» | «Abre la nota Teoría de control en Obsidian»
    # ------------------------------------------------------------------
    m_md = _OPEN_MD_FILE_RE.match(text.strip())
    if m_md:
        target = m_md.group(1).strip()
        return _goal(
            f"Abrir documento «{target}» en Obsidian",
            [_act(1, f"Abrir nota «{target}» en Obsidian", "archive.open_note", {"target": target, "preserve_ophanim": True}, criteria="note_open_confirmed")],
        )

    m_note = _OPEN_NOTE_EXPLICIT_RE.match(q)
    if m_note:
        raw_target = m_note.group(1).strip()
        # Conservar capitalización/acentos del original si es posible
        m_orig = re.search(r"(?:nota|documento|apunte|archivo)\s+(.+?)(?:\s+en\s+(?:obsidian|la\s+b[oó]veda|neural\s+archive))?[.?! ]*$", text.strip(), re.I)
        target = (m_orig.group(1).strip() if m_orig else raw_target).strip(" «»\"'")
        if target and not re.fullmatch(r"(?:anterior|siguiente|ultima|activa|actual|que\s+dije)", _fold(target)):
            return _goal(
                f"Abrir la nota «{target}» en Obsidian",
                [_act(1, f"Abrir nota «{target}» en Obsidian", "archive.open_note", {"target": target, "preserve_ophanim": True}, criteria="note_open_confirmed")],
            )

    # ------------------------------------------------------------------
    # E. Ventanas y aplicaciones Windows (Caso E)
    # ------------------------------------------------------------------
    m_app = _LAUNCH_APP_RE.match(q)
    if m_app:
        raw_app = re.sub(r"\s+", " ", m_app.group(1).strip().lower())
        canon = _APP_NAME_CANONICAL.get(raw_app, raw_app)
        return _goal(
            f"Abrir aplicación «{canon}» en Windows",
            [_act(1, f"Iniciar y verificar ventana de {canon}", "os.launch_app", {"app_name": canon}, criteria="window_verified")],
        )

    m_sbs = _WINDOW_SIDE_BY_SIDE_RE.search(q)
    if m_sbs:
        left_raw = (m_sbs.group(1) or "").strip()
        right_raw = (m_sbs.group(2) or "").strip()
        right_target = _APP_NAME_CANONICAL.get(right_raw, right_raw)
        if not left_raw or left_raw in {"eso", "esto", "la ventana"}:
            if state.active_window:
                left_target: Any = state.active_window.get("hwnd") or state.active_window.get("process") or state.active_window.get("title")
            elif state.active_app:
                left_target = state.active_app
            else:
                left_target = ""
        else:
            left_target = _APP_NAME_CANONICAL.get(left_raw, left_raw)
        if left_target and right_target:
            return _goal(
                f"Ubicar «{left_target}» al lado de «{right_target}»",
                [_act(1, f"Organizar ventanas lado a lado ({left_target} | {right_target})", "os.arrange_side_by_side", {"left_target": left_target, "right_target": right_target}, criteria="window_verified")],
            )

    if state.active_window or state.active_app:
        win_target: Any = (
            (state.active_window.get("hwnd") or state.active_window.get("process") or state.active_window.get("title"))
            if state.active_window
            else state.active_app
        )
        if _WINDOW_DEICTIC_MIN_RE.match(q):
            return _goal(
                f"Minimizar ventana «{win_target}»",
                [_act(1, f"Minimizar ventana activa ({win_target})", "os.control_window", {"target": win_target, "action": "minimize"}, criteria="window_verified")],
            )
        if _WINDOW_DEICTIC_MAX_RE.match(q):
            return _goal(
                f"Maximizar ventana «{win_target}»",
                [_act(1, f"Maximizar ventana activa ({win_target})", "os.control_window", {"target": win_target, "action": "maximize"}, criteria="window_verified")],
            )
        if _WINDOW_DEICTIC_RESTORE_RE.match(q):
            return _goal(
                f"Traer al frente ventana «{win_target}»",
                [_act(1, f"Restaurar y enfocar ventana ({win_target})", "os.control_window", {"target": win_target, "action": "focus"}, criteria="window_verified")],
            )

    # ------------------------------------------------------------------
    # F. Resolución semántica de referencias contextuales (Caso A y Sección 3)
    # ------------------------------------------------------------------
    # F1. «No ese, el anterior»
    if _NO_PREVIOUS_RE.search(q) and state.previous_entity:
        prev = state.previous_entity
        if prev.get("kind") == "note":
            return _goal(
                f"Abrir entidad anterior «{prev.get('title')}»",
                [_act(1, f"Abrir nota anterior «{prev.get('title')}»", "archive.open_note", {"note_id": prev.get("note_id"), "rel_path": prev.get("rel_path"), "preserve_ophanim": True}, criteria="note_open_confirmed")],
            )
        if prev.get("kind") == "window":
            return _goal(
                f"Enfocar ventana anterior «{prev.get('title')}»",
                [_act(1, f"Enfocar ventana anterior", "os.control_window", {"target": prev.get("hwnd") or prev.get("title"), "action": "focus"}, criteria="window_verified")],
            )

    # F2. «Enfócalo» / «Enfócalo en Ophanim»
    if _FOCUS_DEICTIC_RE.match(q):
        ent = state.active_document or state.last_entity or (state.last_search_results[0] if state.last_search_results else None)
        if ent and (ent.get("note_id") or ent.get("id") or ent.get("title")):
            tgt = ent.get("note_id") or ent.get("id") or ent.get("title")
            return _goal(
                f"Enfocar «{ent.get('title') or tgt}» en Ophanim",
                [_act(1, f"Enfocar nodo «{ent.get('title') or tgt}» en Ophanim", "archive.focus_node", {"target": tgt, "mode": "ophanim"}, criteria="focus_confirmed")],
            )

    # F3. «Ahora en Obsidian»
    if _NOW_IN_OBSIDIAN_RE.match(q):
        ent = state.active_document or state.last_entity or (state.last_search_results[0] if state.last_search_results else None)
        if ent and ent.get("kind", "note") == "note":
            return _goal(
                f"Abrir «{ent.get('title')}» en Obsidian",
                [_act(1, f"Abrir nota «{ent.get('title')}» en Obsidian", "archive.open_note", {"note_id": ent.get("note_id"), "rel_path": ent.get("rel_path"), "preserve_ophanim": True}, criteria="note_open_confirmed")],
            )

    # F4. Elección por ordinal o «cualquiera» («Cualquiera», «El segundo», «Ese mismo»)
    m_ch = _CHOICE_INDEX_RE.match(q)
    if m_ch:
        tok = m_ch.group(1)
        cands = (
            (state.pending_choice.get("candidates") if isinstance(state.pending_choice, dict) else None)
            or state.last_search_results
            or ([state.active_document] if state.active_document else [])
            or ([state.last_entity] if state.last_entity and state.last_entity.get("kind") == "note" else [])
        )
        if _fold(tok) in {"anterior", "el anterior", "la anterior"} and state.previous_entity:
            chosen = state.previous_entity
        elif cands:
            idx = _resolve_ordinal_index(tok, len(cands))
            chosen = cands[idx]
        else:
            chosen = None
        if chosen and chosen.get("kind", "note") == "note":
            return _goal(
                f"Abrir nota seleccionada «{chosen.get('title')}» en Obsidian",
                [_act(1, f"Abrir nota «{chosen.get('title')}»", "archive.open_note", {"note_id": chosen.get("note_id"), "rel_path": chosen.get("rel_path"), "preserve_ophanim": True}, criteria="note_open_confirmed")],
            )
        if chosen and chosen.get("kind") == "file":
            return _goal(
                f"Abrir archivo «{chosen.get('title')}»",
                [_act(1, f"Abrir archivo «{chosen.get('title')}»", "os.open_document", {"path": chosen.get("path")}, criteria="window_verified")],
            )

    # F5. Deíctico de apertura / insistencia («Ábrelas», «Ábrelo», «Abrilo», «Pero abrilo por favor abrilo»)
    if _DEICTIC_OPEN_RE.match(q):
        wants_plural = bool(re.search(r"\b(?:abrelas|abrilas|abrelos|abrilos|muestramelas|muestramelos)\b", q))
        # Si hay resultados reales recientes en el dominio documental
        if state._recent_domain == "archive" or state.last_search_results or state.active_document:
            cands = (
                (state.pending_choice.get("candidates") if isinstance(state.pending_choice, dict) and state.pending_choice.get("kind") == "note" else None)
                or state.last_search_results
            )
            if wants_plural and cands and len(cands) > 1:
                # Abrir hasta 3 candidatas reales (acotado para no inundar pestañas) o la selección razonable
                to_open = cands[:3]
                acts = [
                    _act(
                        i + 1,
                        f"Abrir nota «{c['title']}» en Obsidian",
                        "archive.open_note",
                        {"note_id": c["note_id"], "rel_path": c["rel_path"], "preserve_ophanim": True},
                        criteria="note_open_confirmed",
                    )
                    for i, c in enumerate(to_open)
                ]
                return _goal(f"Abrir {len(to_open)} notas reales encontradas en Obsidian", acts)
            target_note = None
            if state.last_failed_action and state.last_failed_action.get("tool_name") == "archive.open_note":
                prev_args = dict(state.last_failed_action.get("args") or {})
                if prev_args.get("note_id") or prev_args.get("rel_path") or prev_args.get("target"):
                    return _goal(
                        "Reintentar apertura real de la nota pendiente en Obsidian",
                        [_act(1, "Reintentar apertura de nota en Obsidian", "archive.open_note", {**prev_args, "preserve_ophanim": True}, criteria="note_open_confirmed")],
                    )
            if cands:
                target_note = cands[0]
            elif state.active_document:
                target_note = state.active_document
            elif state.last_entity and state.last_entity.get("kind") == "note":
                target_note = state.last_entity
            if target_note:
                return _goal(
                    f"Abrir y verificar «{target_note.get('title') or target_note.get('rel_path')}» en Obsidian",
                    [_act(1, f"Abrir nota «{target_note.get('title') or target_note.get('rel_path')}»", "archive.open_note", {"note_id": target_note.get("note_id"), "rel_path": target_note.get("rel_path"), "preserve_ophanim": True}, criteria="note_open_confirmed")],
                )
        # Si el dominio reciente es Windows (ventana/app o archivo local)
        if state._recent_domain == "windows":
            if state.last_entity and state.last_entity.get("kind") == "file" and state.last_entity.get("path"):
                return _goal(
                    f"Abrir archivo «{state.last_entity.get('title')}»",
                    [_act(1, f"Abrir archivo local", "os.open_document", {"path": state.last_entity["path"]}, criteria="window_verified")],
                )
            if state.active_window:
                wt = state.active_window.get("hwnd") or state.active_window.get("process") or state.active_window.get("title")
                return _goal(
                    f"Traer al frente ventana «{wt}»",
                    [_act(1, "Enfocar ventana activa", "os.control_window", {"target": wt, "action": "focus"}, criteria="window_verified")],
                )

    return None


# ---------------------------------------------------------------------------
# 4. Ejecutor del Ciclo Autónomo (Sección 4)
# ---------------------------------------------------------------------------

class ExecutiveCycleRunner:
    """Ejecuta un ExecutiveGoal: INTERPRETAR → PLANIFICAR → EJECUTAR → OBSERVAR → VERIFICAR → CORREGIR → COMPLETAR."""

    def __init__(self, registry: Any, state: ExecutiveOperationalState):
        self.registry = registry
        self.state = state

    def _hydrate_step_args(self, action: ExecutiveAction, step_outputs: dict[str, dict[str, Any]]) -> tuple[dict[str, Any], str]:
        args = dict(action.args)
        if not action.from_step:
            return args, ""
        src_res = step_outputs.get(action.from_step) or {}
        src_data = src_res.get("data") if isinstance(src_res.get("data"), dict) else {}

        # Herencia desde archive.search -> archive.open_note o archive.focus_node
        candidates = src_data.get("results") if isinstance(src_data.get("results"), list) else []
        if candidates:
            idx = min(action.candidate_index, len(candidates) - 1)
            chosen = candidates[idx]
            if action.tool_name == "archive.open_note":
                args.setdefault("note_id", chosen.get("note_id"))
                args.setdefault("rel_path", chosen.get("rel_path"))
                return args, ""
            if action.tool_name == "archive.focus_node":
                args.setdefault("target", chosen.get("note_id") or chosen.get("title"))
                return args, ""

        # Herencia desde archive.open_note -> archive.focus_node
        if src_data.get("note_id"):
            if action.tool_name == "archive.focus_node":
                args.setdefault("target", src_data["note_id"])
                return args, ""
            if action.tool_name == "archive.open_note":
                args.setdefault("note_id", src_data["note_id"])
                args.setdefault("rel_path", src_data.get("rel_path"))
                return args, ""

        # Reanudación tras interrupción (Sección 9 · Caso G): si el paso previo ya se completó antes de interrumpir,
        # hidratar desde las entidades verificadas conservadas en ExecutiveOperationalState.
        if action.from_step not in step_outputs:
            if action.tool_name == "archive.open_note" and self.state.last_search_results:
                idx = min(action.candidate_index, len(self.state.last_search_results) - 1)
                chosen = self.state.last_search_results[idx]
                args.setdefault("note_id", chosen.get("note_id"))
                args.setdefault("rel_path", chosen.get("rel_path"))
                return args, ""
            if action.tool_name == "archive.focus_node":
                ent = self.state.active_document or (self.state.last_search_results[0] if self.state.last_search_results else self.state.last_entity)
                if ent and (ent.get("note_id") or ent.get("id")):
                    args.setdefault("target", ent.get("note_id") or ent.get("id"))
                    return args, ""

        return args, f"El paso previo ({action.from_step}) no produjo una entidad real verificada para «{action.title}»."

    async def execute_goal(
        self,
        goal: ExecutiveGoal,
        ctx: dict[str, Any],
        *,
        is_cancelled: Any = None,
    ) -> dict[str, Any]:
        """Ejecuta el plan completo con observación, verificación, autocorrección acotada e idempotencia."""
        self.state.set_active_goal(goal)
        goal.status = ExecutiveGoalState.EXECUTING
        step_outputs: dict[str, dict[str, Any]] = {}
        evidences: list[ActionEvidence] = []
        replies: list[str] = []
        t_all0 = time.perf_counter()

        for action in goal.actions:
            if callable(is_cancelled) and is_cancelled():
                action.status = ExecutiveGoalState.INTERRUPTED
                goal.status = ExecutiveGoalState.INTERRUPTED
                goal.interruption_reason = "interrupted_during_cycle"
                break

            # Verificar dependencias estrictas
            unmet = [
                dep_id for dep_id in action.depends_on
                if dep_id in step_outputs and not step_outputs[dep_id].get("_step_usable", False)
            ]
            if unmet:
                action.status = ExecutiveGoalState.FAILED
                ev = ActionEvidence(
                    request_id=goal.request_id,
                    action_id=action.action_id,
                    tool_name=action.tool_name,
                    stage=ActionStage.PLANNED,
                    ok=False,
                    error=f"Dependencia no satisfecha: {', '.join(unmet)}",
                    summary=f"No ejecuté «{action.title}» porque no se completó el paso previo.",
                )
                action.evidence = ev
                evidences.append(ev)
                replies.append(ev.summary)
                step_outputs[action.action_id] = {"ok": False, "_step_usable": False, "data": {}}
                continue

            args, hydrate_err = self._hydrate_step_args(action, step_outputs)
            if hydrate_err:
                action.status = ExecutiveGoalState.FAILED
                ev = ActionEvidence(
                    request_id=goal.request_id,
                    action_id=action.action_id,
                    tool_name=action.tool_name,
                    stage=ActionStage.PLANNED,
                    ok=False,
                    error=hydrate_err,
                    summary=hydrate_err,
                )
                action.evidence = ev
                evidences.append(ev)
                replies.append(hydrate_err)
                step_outputs[action.action_id] = {"ok": False, "_step_usable": False, "data": {}}
                continue

            action.status = ExecutiveGoalState.EXECUTING
            final_res: dict[str, Any] = {}
            final_ev: ActionEvidence | None = None
            attempts_allowed = 1 + max(0, int(action.max_retries))

            for attempt in range(1, attempts_allowed + 1):
                action.attempts = attempt
                t0 = time.perf_counter()
                exec_id = f"{action.action_id}-a{attempt}"
                try:
                    res = await asyncio.wait_for(
                        self.registry.execute(action.tool_name, args, ctx, execution_id=exec_id),
                        timeout=action.timeout_s,
                    )
                except asyncio.TimeoutError:
                    res = {
                        "ok": False,
                        "state": "timeout",
                        "error": f"Tiempo de espera agotado ({action.timeout_s}s) en {action.tool_name}.",
                        "summary": f"Tiempo de espera agotado ejecutando {action.tool_name}.",
                        "data": {"timeout": True},
                    }
                dur_ms = (time.perf_counter() - t0) * 1000.0
                final_res = res
                final_ev = self.state.record_tool_outcome(
                    action.tool_name,
                    args,
                    res,
                    request_id=goal.request_id,
                    action_id=action.action_id,
                    duration_ms=dur_ms,
                )

                # OBSERVAR + VERIFICAR
                data = res.get("data") if isinstance(res.get("data"), dict) else {}
                if res.get("requires_confirmation") or res.get("state") == "awaiting_confirmation":
                    action.status = ExecutiveGoalState.WAITING_CONFIRMATION
                    break
                if final_ev.verified:
                    action.status = ExecutiveGoalState.VERIFIED
                    break
                if final_ev.queued:
                    action.status = ExecutiveGoalState.QUEUED
                    break

                # Errores deterministas que NO deben reintentarse en bucle
                err_code = str(data.get("status") or data.get("reason") or res.get("state") or "").lower()
                if err_code in {"not_found", "ambiguous", "permission_denied", "untrusted_origin", "read_only_mode", "emergency_stop", "path_not_authorized"}:
                    action.status = ExecutiveGoalState.FAILED
                    break

                # CORREGIR: si falló una acción transitoria de ventana o foco, pequeña pausa y reintento acotado
                if attempt < attempts_allowed:
                    await asyncio.sleep(0.25)

            assert final_ev is not None
            action.evidence = final_ev
            if action.status == ExecutiveGoalState.EXECUTING:
                action.status = ExecutiveGoalState.VERIFIED if final_ev.verified else (ExecutiveGoalState.QUEUED if final_ev.queued else ExecutiveGoalState.FAILED)

            evidences.append(final_ev)
            # Determinar si el paso provee datos utilizables al siguiente paso
            usable = action.status == ExecutiveGoalState.VERIFIED
            if action.tool_name == "archive.open_view" and action.status == ExecutiveGoalState.QUEUED:
                usable = True  # permitir continuar buscando en el índice local aunque Obsidian esté arrancando
            if action.tool_name == "archive.search":
                usable = bool(final_res.get("ok")) and bool((final_res.get("data") or {}).get("results"))
            step_outputs[action.action_id] = {**final_res, "_step_usable": usable}

            if final_ev.summary:
                replies.append(final_ev.summary)
            elif final_ev.error:
                replies.append(final_ev.error)

        goal.recompute_status()
        total_ms = (time.perf_counter() - t_all0) * 1000.0
        combined_reply = " ".join(dict.fromkeys(r.strip() for r in replies if r and r.strip())).strip()
        if not combined_reply:
            combined_reply = f"Objetivo «{goal.objective}» finalizado con estado {goal.status.value}."

        return {
            "ok": goal.status in {ExecutiveGoalState.VERIFIED, ExecutiveGoalState.QUEUED, ExecutiveGoalState.PARTIALLY_COMPLETED},
            "verified": goal.status == ExecutiveGoalState.VERIFIED,
            "status": goal.status.value,
            "goal": goal.to_dict(),
            "evidences": [e.to_dict() for e in evidences],
            "reply": combined_reply,
            "duration_ms": round(total_ms, 2),
        }


# ---------------------------------------------------------------------------
# 5. Verificación General de Integridad de Afirmaciones Ejecutivas (Sección 5)
# ---------------------------------------------------------------------------

_CLAIM_CATEGORIES: tuple[tuple[str, re.Pattern[str], set[str]], ...] = (
    (
        "open_note",
        re.compile(
            r"\b(?:he\s+abierto|abr[ií]|ya\s+(?:est[aá]\s+abiert[oa]|abr[ií])|qued[oó]\s+abiert[oa]|te\s+abr[ií])\s+"
            r"(?:la\s+nota|el\s+archivo|el\s+documento|los\s+archivos|las\s+notas|«[^»]+»|[A-Za-z0-9_\-]+\.md)\b",
            re.I,
        ),
        {"archive.open_note", "os.open_document"},
    ),
    (
        "open_app_or_window",
        re.compile(
            r"\b(?:he\s+(?:abierto|iniciado|lanzado|minimizado|maximizado|restaurado|cerrado|ubicado|movido)|"
            r"(?:abr[ií]|minimic[eé]|maximic[eé]|restaur[eé]|puse|coloqu[eé]))\s+"
            r"(?:el\s+bloc\s+de\s+notas|notepad|obsidian|vs\s*code|matlab|la\s+ventana|la\s+aplicaci[oó]n)\b",
            re.I,
        ),
        {"os.launch_app", "os.control_window", "os.arrange_side_by_side", "archive.open_view"},
    ),
    (
        "create_or_modify_file",
        re.compile(
            r"\b(?:he\s+(?:creado|guardado|modificado|actualizado|eliminado|borrado|archivado|restaurado)|"
            r"(?:cre[eé]|guard[eé]|modifiqu[eé]|elimin[eé]|borr[eé]))\s+"
            r"(?:la\s+nota|el\s+archivo|el\s+documento|la\s+rama|el\s+espacio\s+de\s+trabajo)\b",
            re.I,
        ),
        {
            "archive.create_note", "archive.update_note", "archive.delete_note",
            "archive.create_domain", "archive.expand_branch", "archive.archive_branch",
            "archive.restore_branch", "archive.delete_branch",
            "os.create_file", "os.save_workspace", "os.organize_folder",
        },
    ),
    (
        "search_or_consult_archive",
        re.compile(
            r"\b(?:he\s+(?:buscado|consultado|revisado|encontrado)|(?:busqu[eé]|consult[eé]|encontr[eé]))\s+"
            r"(?:en\s+(?:tu\s+|la\s+)?(?:b[oó]veda|obsidian|neural\s+archive)|(?:las?\s+)?(?:notas?|archivos?|documentos?)\s+(?:sobre|de|en))\b",
            re.I,
        ),
        {"archive.search", "archive.list_notes", "archive.read_note", "os.search_files", "os.read_file"},
    ),
    (
        "focus_ophanim",
        re.compile(
            r"\b(?:he\s+enfocado|enfoqu[eé]|ya\s+est[aá]\s+enfocado)\s+(?:el\s+nodo|en\s+ophanim)\b",
            re.I,
        ),
        {"archive.focus_node", "archive.open_view"},
    ),
)

_EXECUTIVE_PROMISE_RE = re.compile(
    r"\b(?:"
    r"voy\s+a\s+(?:abrir|buscar|consultar|revisar|crear|guardar|modificar|eliminar|minimizar|maximizar|restaurar|enfocar|mostrar|ejecutar|lanzar|iniciar)\b|"
    r"proceder[eé]\s+a\s+(?:abrir|buscar|consultar|crear|guardar|minimizar|enfocar|ejecutar|lanzar)\b|"
    r"te\s+(?:abro|abrir[eé]|busco|buscar[eé]|muestro|mostrar[eé])\s+(?:la\s+nota|el\s+archivo|el\s+documento|obsidian|el\s+bloc)\b|"
    r"en\s+un\s+momento\s+(?:te\s+)?(?:abro|abrimos|busco)\b|"
    r"perm[ií]t[ae]me\s+(?:abrir|buscar|consultar|verificar|revisar|ejecutar)\b"
    r")",
    re.I,
)

_MENTIONED_MD_FILE_RE = re.compile(r"\b([A-Za-z0-9ÁÉÍÓÚáéíóúÑñ_\-]{3,80}\.md)\b")


def verify_executive_claims(
    response_text: str,
    executed_tool_records: list[dict[str, Any]],
    state: ExecutiveOperationalState | None = None,
    *,
    user_text: str = "",
) -> dict[str, Any]:
    """Verifica estructuralmente que la respuesta no afirme acciones ni documentos sin evidencia real (Sección 5).

    Reglas:
    - El éxito de una herramienta diferente NO valida otra acción solicitada/afirmada.
    - Una acción `queued` o `sent` NO puede afirmarse como `abierta` / `visible` / `completada`.
    - Un archivo `.md` mencionado como existente/abierto que NO figura en entidades verificadas
      de la sesión ni en resultados del turno es marcado como posible alucinación documental.
    """
    txt = str(response_text or "").strip()
    violations: list[dict[str, Any]] = []
    records = list(executed_tool_records or [])

    # Construir mapa de herramientas realmente verificadas en este turno
    verified_tools: set[str] = set()
    queued_tools: set[str] = set()
    executed_any: set[str] = set()
    turn_verified_files: set[str] = set()

    for rec in records:
        tname = str(rec.get("tool") or rec.get("tool_name") or "")
        if not tname:
            continue
        executed_any.add(tname)
        data = rec.get("data") if isinstance(rec.get("data"), dict) else {}
        is_ok = bool(rec.get("ok"))
        is_queued = bool(data.get("queued_for_reconnect") or data.get("queued"))
        # Para acciones con confirmación visual/documental, exigir `confirmed` / `window_verified`
        if tname in {"archive.open_note", "archive.focus_node", "archive.open_view"}:
            is_ver = is_ok and bool(data.get("confirmed", False))
        elif tname in {"os.launch_app", "os.control_window", "os.arrange_side_by_side"}:
            is_ver = is_ok and bool(data.get("window_verified", data.get("verified", True)))
        else:
            is_ver = is_ok
        if is_ver:
            verified_tools.add(tname)
        elif is_queued:
            queued_tools.add(tname)

        for key in ("rel_path", "active_file", "path", "name"):
            v = str(data.get(key) or "").strip()
            if v:
                turn_verified_files.add(v.lower())
                turn_verified_files.add(v.replace("\\", "/").rsplit("/", 1)[-1].lower())
        for lst_key in ("results", "notes", "files", "related", "options"):
            lst = data.get(lst_key)
            if isinstance(lst, list):
                for item in lst:
                    if isinstance(item, dict):
                        for k in ("rel_path", "path", "name", "title"):
                            vv = str(item.get(k) or "").strip()
                            if vv:
                                turn_verified_files.add(vv.lower())
                                turn_verified_files.add(vv.replace("\\", "/").rsplit("/", 1)[-1].lower())

    # 1. Comprobar afirmaciones ejecutivas por categoría vs herramientas verificadas EXACTAS
    for cat, pat, allowed_tools in _CLAIM_CATEGORIES:
        if pat.search(txt):
            if not (verified_tools & allowed_tools):
                if queued_tools & allowed_tools:
                    violations.append({
                        "kind": "queued_claimed_as_completed",
                        "category": cat,
                        "detail": "La acción quedó en cola sin confirmación visible todavía.",
                    })
                else:
                    violations.append({
                        "kind": "unverified_executive_claim",
                        "category": cat,
                        "detail": f"Afirmación de '{cat}' sin evidencia verificada de herramientas compatibles ({sorted(allowed_tools)}).",
                    })

    # 2. Comprobar promesas vacías cuando no se ejecutó ninguna herramienta en el turno
    if not executed_any and len(txt) < 650 and _EXECUTIVE_PROMISE_RE.search(txt):
        violations.append({
            "kind": "empty_executive_promise",
            "category": "promise_only",
            "detail": "Respuesta limitada a prometer una acción sin ejecutar herramientas.",
        })

    # 3. Comprobar archivos .md mencionados como existentes/abiertos sin respaldo en índice/evidencias
    state_known_files: set[str] = set()
    if state is not None:
        for k, v in state.verified_entities.items():
            state_known_files.add(k.lower())
            if isinstance(v, dict):
                for fk in ("rel_path", "path", "title"):
                    fv = str(v.get(fk) or "").strip()
                    if fv:
                        state_known_files.add(fv.lower())
                        state_known_files.add(fv.replace("\\", "/").rsplit("/", 1)[-1].lower())
    user_mentioned_md = {m.group(1).lower() for m in _MENTIONED_MD_FILE_RE.finditer(user_text or "")}
    for m in _MENTIONED_MD_FILE_RE.finditer(txt):
        fname = m.group(1)
        fl = fname.lower()
        # Si el usuario no mencionó ese archivo y tampoco existe en evidencias ni estado verificado -> posible invención
        if fl not in turn_verified_files and fl not in state_known_files and fl not in user_mentioned_md:
            violations.append({
                "kind": "unverified_document_invention",
                "category": "document_integrity",
                "filename": fname,
                "detail": f"Se mencionó el archivo '{fname}' sin evidencia en la bóveda ni en herramientas ejecutadas.",
            })

    if not violations:
        return {"ok": True, "violations": [], "corrected_text": txt, "needs_recovery": False}

    # Construir texto honesto basado exclusivamente en las evidencias reales del turno
    real_summaries = [str(r.get("summary") or "").strip() for r in records if str(r.get("summary") or "").strip()]
    if real_summaries:
        corrected = " ".join(dict.fromkeys(real_summaries))
    elif any(v["kind"] == "unverified_document_invention" for v in violations):
        corrected = (
            "No puedo confirmar la existencia ni la apertura de ese documento porque no aparece verificado "
            "en Neural Archive ni se ejecutó una apertura confirmada en este turno. "
            "Si quieres, busco las notas reales disponibles en tu bóveda."
        )
    elif any(v["kind"] == "queued_claimed_as_completed" for v in violations):
        corrected = (
            "La solicitud fue enviada y quedó en cola, pero todavía no se recibió confirmación visible de ejecución."
        )
    else:
        corrected = (
            "No ejecuté todavía esa acción ni tengo confirmación verificada en este turno. "
            "Indícame el objetivo concreto o reinténtalo para ejecutarlo con verificación real."
        )

    return {
        "ok": False,
        "violations": violations,
        "corrected_text": corrected,
        "needs_recovery": not bool(executed_any),
    }
