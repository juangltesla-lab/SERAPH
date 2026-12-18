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
import json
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
    WAITING_FOR_EVIDENCE = "WAITING_FOR_EVIDENCE"
    QUEUED = "QUEUED"
    WAITING_CONFIRMATION = "WAITING_CONFIRMATION"
    VERIFIED = "VERIFIED"
    PARTIALLY_COMPLETED = "PARTIALLY_COMPLETED"
    NEEDS_REPLANNING = "NEEDS_REPLANNING"
    BLOCKED = "BLOCKED"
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


class EntityProvenance(str, Enum):
    MENTIONED = "mentioned"
    INFERRED = "inferred"
    RETRIEVED = "retrieved"
    CREATED = "created"
    MODIFIED = "modified"
    VERIFIED = "verified"


@dataclass
class ActionEvidence:
    request_id: str
    action_id: str
    tool_name: str
    goal_id: str = ""
    stage: ActionStage = ActionStage.RECEIVED
    ok: bool = False
    verified: bool = False
    visible: bool = False
    queued: bool = False
    entity_kind: str = ""  # note | project | file | window | app | node | view | timeline | simulation | astronomy | other
    entity_id: str = ""
    expected_result: str = ""
    observed_result: str = ""
    revision: Any = None
    verification_method: str = ""
    confidence: float = 0.0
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
            "goal_id": self.goal_id,
            "action_id": self.action_id,
            "tool_name": self.tool_name,
            "stage": self.stage.value,
            "ok": self.ok,
            "verified": self.verified,
            "visible": self.visible,
            "queued": self.queued,
            "entity_kind": self.entity_kind,
            "entity_id": self.entity_id,
            "expected_result": self.expected_result,
            "observed_result": self.observed_result,
            "revision": self.revision,
            "verification_method": self.verification_method,
            "confidence": round(float(self.confidence), 3),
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
            if a.status in {
                ExecutiveGoalState.PLANNED,
                ExecutiveGoalState.INTERRUPTED,
                ExecutiveGoalState.QUEUED,
                ExecutiveGoalState.WAITING_FOR_EVIDENCE,
                ExecutiveGoalState.NEEDS_REPLANNING,
            }
        ]

    def recompute_status(self) -> ExecutiveGoalState:
        if self.status in {ExecutiveGoalState.CANCELLED, ExecutiveGoalState.INTERRUPTED}:
            return self.status
        if not self.actions:
            return self.status
        states = [a.status for a in self.actions]
        if any(s == ExecutiveGoalState.WAITING_CONFIRMATION for s in states):
            self.status = ExecutiveGoalState.WAITING_CONFIRMATION
        elif any(s == ExecutiveGoalState.BLOCKED for s in states):
            self.status = ExecutiveGoalState.BLOCKED
        elif any(s == ExecutiveGoalState.EXECUTING for s in states):
            self.status = ExecutiveGoalState.EXECUTING
        elif any(s == ExecutiveGoalState.WAITING_FOR_EVIDENCE for s in states):
            self.status = ExecutiveGoalState.WAITING_FOR_EVIDENCE
        elif any(s == ExecutiveGoalState.NEEDS_REPLANNING for s in states):
            self.status = ExecutiveGoalState.NEEDS_REPLANNING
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
        self.active_project: dict[str, Any] | None = None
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
            "timeline_filter": None,
        }
        self.active_simulation: dict[str, Any] | None = None
        self.title_catalog: list[dict[str, Any]] = []
        self.canonical_lab_artifact: dict[str, Any] | None = None
        self.pending_simulation_spec: dict[str, Any] | None = None
        self.pending_research: dict[str, Any] | None = None
        self.last_scientific_data: dict[str, Any] | None = None
        self.artifacts: list[dict[str, Any]] = []
        self.decision_log: list[dict[str, Any]] = []
        self.interrupted_context: dict[str, Any] | None = None
        self.pending_choice: dict[str, Any] | None = None
        self.last_failed_action: dict[str, Any] | None = None
        self.recent_evidences: list[ActionEvidence] = []
        self._recent_domain: str = ""  # "archive" | "windows" | "lab" | "astronomy" | ""
        # Memoria operativa separada por dominio (V3 · Sección 9)
        self.domain_contexts: dict[str, dict[str, Any]] = {
            "archive": {},
            "lab": {},
            "astronomy": {},
            "windows": {},
        }
        self.last_planner_trace: dict[str, Any] | None = None

    def _touch_domain(self, domain: str, **fields: Any) -> None:
        if domain not in self.domain_contexts:
            self.domain_contexts[domain] = {}
        slot = self.domain_contexts[domain]
        for k, v in fields.items():
            if v is not None:
                slot[k] = v
        slot["updated_at"] = _utc_now()
        self._recent_domain = domain

    def resolve_domain_for_utterance(self, text: str) -> str:
        """Determina el dominio operativo pertinente sin contaminar contextos cruzados (V3 · Sección 9)."""
        q = _fold(text)
        if not q:
            return self._recent_domain

        # Resolve compound nouns before treating "notas" or "apuntes" as a vault.
        if re.search(r"\b(?:bloc de notas|notepad)\b", q) and "obsidian" not in q:
            return "windows"
        if self.pending_research and re.search(r"\b(?:abre[lao]*|abrir[lao]*|no l[oa] veo|muestra\w*|reintenta\w*)\b", q) and not re.search(r"\b(?:simulacion|particula|superficie|laboratorio|escena|grafica|ventana)\b", q):
            return "archive"
        # 1. Referencias explícitas al cerebro de SERAPH / Neural Archive / Ophanim tienen prioridad sobre modo docente
        if re.search(
            r"\b(?:tu\s+cerebro|mi\s+cerebro|desde\s+(?:el\s+|tu\s+|mi\s+)?cerebro|cerebro\s+enfocado|"
            r"ophanim|obsidian|neural\s+archive|boveda|linea\s+de\s+tiempo|cronologia|timeline|"
            r"investigacion|proyecto|nota|notas|apuntes|fotonica|metasuperficies|cristales\s+fotonicos)\b",
            q,
        ):
            # Si habla explícitamente de componentes espectrales/pulsos/modos con simulación activa, no mezclar
            if not re.search(r"\b(?:componentes?\s+espectrales?|modos?\s+de\s+fourier|ancho\s+del\s+primer\s+pulso|sigma\s*1|k_modes)\b", q):
                return "archive"

        # 2. Referencias científicas / parámetros sobre simulación activa -> dominio `lab` (jamás arrastrar metasuperficies)
        has_lab = bool(self.canonical_lab_artifact or self.active_simulation or self.pending_simulation_spec)
        if has_lab and re.search(
            r"\b(?:reduc\w*|disminu\w*|aument\w*|sub\w*|baj\w*|duplic\w*|triplic\w*|mitad|doble|"
            r"multiplica\w*|divid\w*|cambia\w*|ajust\w*|modific\w*|progresiv\w*|barrido|anim\w*|"
            r"component\w*|espectral\w*|modos?|armonic\w*|pulso\w*|ancho|sigma\d*|frecuenci\w*|"
            r"amplitud\w*|fase|espectro|reconstrucci\w*|error|simulaci\w*|laboratorio|grafic\w*|"
            r"superficie|curva|nudo|parametr\w*|c[oó]rrel\w*|ejec[uú]tal\w*)\b",
            q,
        ):
            return "lab"

        # 3. Referencias astronómicas
        if re.search(
            r"\b(?:nebulosa|galaxia|estrella|pulsar|observatorio|telescopio|aladin|spitzer|jwst|"
            r"simbad|gaia|mast|irsa|vizier|ic\s*\d+|ngc\s*\d+|\bm\d{1,3}\b|corazon|orion|andromeda)\b",
            q,
        ):
            return "astronomy"

        # 4. Referencias a ventanas / sistema operativo Windows
        if re.search(
            r"\b(?:bloc\s+de\s+notas|notepad|ventana|vscode|vs\s*code|matlab|minimiza|maximiza|"
            r"restaura|al\s+lado|junto\s+a|carpeta|ram|cpu|gpu|procesos)\b",
            q,
        ):
            return "windows"

        return self._recent_domain

    def record_planner_trace(self, trace: dict[str, Any]) -> None:
        """Guarda trazabilidad operativa estructurada del planificador (V3 · Sección 2, sin CoT privado)."""
        clean = {
            "planner_route": str(trace.get("planner_route") or ""),
            "local_confidence": round(float(trace.get("local_confidence") or 0.0), 3),
            "semantic_fallback_used": bool(trace.get("semantic_fallback_used", False)),
            "resolved_intent": str(trace.get("resolved_intent") or ""),
            "goal_id": str(trace.get("goal_id") or ""),
            "selected_tools": list(trace.get("selected_tools") or []),
            "expected_result": str(trace.get("expected_result") or "")[:240],
            "actual_result": str(trace.get("actual_result") or "")[:240],
            "verification_status": str(trace.get("verification_status") or ""),
            "replanning_reason": str(trace.get("replanning_reason") or "")[:200],
            "timestamp": _utc_now(),
        }
        self.last_planner_trace = clean
        self.record_decision(
            "planner_trace",
            f"route={clean['planner_route']} intent={clean['resolved_intent']} conf={clean['local_confidence']} ver={clean['verification_status']}",
            goal_id=clean["goal_id"],
            metadata=clean,
        )

    def record_decision(
        self,
        kind: str,
        detail: str,
        *,
        request_id: str = "",
        goal_id: str = "",
        metadata: dict[str, Any] | None = None,
    ) -> None:
        """Registro operativo resumido de decisiones (NUNCA expone razonamiento privado)."""
        self.decision_log.append({
            "kind": str(kind or "decision"),
            "detail": str(detail or "")[:300],
            "request_id": str(request_id or ""),
            "goal_id": str(goal_id or ""),
            "metadata": dict(metadata or {}),
            "timestamp": _utc_now(),
        })
        if len(self.decision_log) > 60:
            self.decision_log = self.decision_log[-60:]

    def _register_artifact(self, kind: str, entity_id: str, title: str = "", path: str = "", metadata: dict[str, Any] | None = None) -> None:
        self.artifacts.append({
            "kind": kind,
            "id": entity_id,
            "title": title,
            "path": path,
            "metadata": dict(metadata or {}),
            "timestamp": _utc_now(),
        })
        if len(self.artifacts) > 40:
            self.artifacts = self.artifacts[-40:]

    def _set_last_entity(self, ent: dict[str, Any]) -> None:
        if self.last_entity and self.last_entity.get("id") != ent.get("id"):
            self.previous_entity = dict(self.last_entity)
        self.last_entity = dict(ent)

    def register_verified_note(
        self,
        item: dict[str, Any],
        *,
        provenance: str = EntityProvenance.RETRIEVED.value,
    ) -> dict[str, Any]:
        nid = str(item.get("note_id") or item.get("project_id") or item.get("id") or "").strip()
        rel = str(item.get("rel_path") or item.get("overview_path") or "").strip()
        title = str(item.get("title") or "").strip()
        rec = {
            "kind": str(item.get("kind") or "note"),
            "id": nid or rel,
            "note_id": nid,
            "rel_path": rel,
            "title": title,
            "domain": str(item.get("domain") or ""),
            "secondary_domains": list(item.get("secondary_domains") or []),
            "project": str(item.get("project") or ""),
            "status": str(item.get("status") or ""),
            "provenance": provenance,
            "verified_at": _utc_now(),
        }
        if nid:
            self.verified_entities[nid] = rec
        if rel:
            self.verified_entities[rel] = rec
            base = rel.replace("\\", "/").rsplit("/", 1)[-1]
            if base:
                self.verified_entities[base.lower()] = rec
        if title:
            self.verified_entities[_fold(title)] = rec
        return rec

    def register_verified_file(
        self,
        item: dict[str, Any],
        *,
        provenance: str = EntityProvenance.RETRIEVED.value,
    ) -> dict[str, Any]:
        p = str(item.get("path") or "").strip()
        name = str(item.get("name") or "").strip()
        rec = {
            "kind": "file",
            "id": str(item.get("file_id") or p),
            "path": p,
            "title": name or p,
            "provenance": provenance,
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
        goal_id: str = "",
        expected_result: str = "",
        duration_ms: float = 0.0,
    ) -> ActionEvidence:
        """Actualiza la memoria operativa a partir de un resultado real de herramienta (Sección 4).

        Regla de oro V2: JAMÁS promover un simple `ok=True` a `verified=True` sin verificación
        específica del dominio de la herramienta.
        """
        req_id = request_id or f"req-{uuid4().hex[:10]}"
        act_id = action_id or f"act-{uuid4().hex[:8]}"
        g_id = goal_id or (self.active_goal.goal_id if self.active_goal else "")
        ok = bool(result.get("ok"))
        data = result.get("data") if isinstance(result.get("data"), dict) else (result.get("result") if isinstance(result.get("result"), dict) else {})
        summary = str(result.get("summary") or result.get("reply") or "")
        err = str(result.get("error") or data.get("error") or "")

        ev = ActionEvidence(
            request_id=str(data.get("request_id") or req_id),
            goal_id=str(data.get("goal_id") or g_id),
            action_id=str(data.get("action_id") or act_id),
            tool_name=tool_name,
            ok=ok,
            expected_result=expected_result or f"{tool_name}:verified",
            revision=data.get("revision") or data.get("revision_id"),
            error=err,
            summary=summary,
            data=data,
            duration_ms=duration_ms,
        )

        # Rechazo de pertinencia (P0.1): jamás marcar verificado ni contaminar entidades
        if result.get("state") == "rejected_impertinent":
            ev.ok = False
            ev.verified = False
            ev.stage = ActionStage.RECEIVED
            ev.verification_method = "tool_pertinence_guard"
            ev.observed_result = "rejected_impertinent"
            ev.confidence = 0.0
            self.record_decision("pertinence_reject", f"{tool_name}: {err or summary}", request_id=ev.request_id, goal_id=ev.goal_id)
            self.recent_evidences.append(ev)
            if len(self.recent_evidences) > 40:
                self.recent_evidences = self.recent_evidences[-40:]
            return ev

        # --- ARCHIVE TOOLS ---
        if tool_name in {"archive.search", "archive.list_notes"}:
            self._recent_domain = "archive"
            raw_items = data.get("results") if isinstance(data.get("results"), list) else (data.get("notes") if isinstance(data.get("notes"), list) else [])
            verified_list = [
                self.register_verified_note(it, provenance=EntityProvenance.RETRIEVED.value)
                for it in raw_items
                if isinstance(it, dict) and (it.get("note_id") or it.get("rel_path"))
            ]
            self.last_search_query = str(args.get("query") or data.get("query") or "")
            self.last_search_results = verified_list
            ev.entity_kind = "note"
            ev.verified = ok
            ev.stage = ActionStage.VERIFIED if ok else ActionStage.EXECUTED
            ev.verification_method = "archive_index_query"
            ev.observed_result = f"count={len(verified_list)}"
            ev.confidence = 1.0 if ok else 0.0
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
            ev.verification_method = "archive_disk_read"
            if ok and (data.get("note_id") or data.get("rel_path")):
                rec = self.register_verified_note(data, provenance=EntityProvenance.RETRIEVED.value)
                self._set_last_entity(rec)
                ev.entity_id = rec["note_id"]
                ev.title = rec["title"]
                ev.rel_path = rec["rel_path"]
                ev.verified = True
                ev.observed_result = "note_read"
                ev.confidence = 1.0
                ev.stage = ActionStage.VERIFIED
            else:
                ev.observed_result = err or "read_failed"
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
            ev.verified = confirmed and (visible or not args.get("require_visible"))
            ev.visible = visible
            ev.queued = queued
            ev.verification_method = "obsidian_ack" if confirmed else ("obsidian_queue" if queued else "obsidian_unconfirmed")
            ev.observed_result = "opened_visible" if (confirmed and visible) else ("opened_confirmed" if confirmed else ("queued" if queued else (err or "not_confirmed")))
            ev.confidence = 1.0 if (confirmed and visible) else (0.9 if confirmed else (0.4 if queued else 0.0))
            if confirmed and visible:
                ev.stage = ActionStage.VISIBLE
            elif confirmed:
                ev.stage = ActionStage.VERIFIED
            elif queued:
                ev.stage = ActionStage.SENT
            else:
                ev.stage = ActionStage.EXECUTED

            if ev.rel_path and data.get("exists", True) is not False and data.get("status") != "not_found":
                rec = self.register_verified_note(data, provenance=EntityProvenance.VERIFIED.value if confirmed else EntityProvenance.RETRIEVED.value)
                self._set_last_entity(rec)
            if confirmed:
                if ev.rel_path.startswith("05_Research/") and ev.rel_path.endswith("/Overview.md"):
                    self.active_project = dict(kind="project", note_id=ev.entity_id, rel_path=ev.rel_path, title=ev.title)
                self.active_document = {
                    "note_id": ev.entity_id,
                    "rel_path": ev.rel_path,
                    "title": ev.title,
                    "active_file": ev.active_file or ev.rel_path,
                    "active_leaf": ev.active_leaf,
                    "visible": visible,
                    "provenance": EntityProvenance.VERIFIED.value,
                    "verified_at": ev.timestamp,
                }
                self.pending_choice = None
                self.last_failed_action = None
            else:
                alts = data.get("related") or data.get("options") or []
                if isinstance(alts, list) and alts:
                    verified_alts = [
                        self.register_verified_note(a, provenance=EntityProvenance.RETRIEVED.value)
                        for a in alts
                        if isinstance(a, dict) and (a.get("note_id") or a.get("rel_path"))
                    ]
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
            ev.verification_method = "obsidian_workspace_state"
            ev.observed_result = ev.active_file or "no_active_note"
            ev.confidence = 1.0 if ok else 0.0
            ev.stage = ActionStage.VERIFIED if ok else ActionStage.EXECUTED
            if ok and ev.active_file:
                self.active_document = {
                    "note_id": ev.entity_id,
                    "rel_path": ev.active_file,
                    "title": ev.title,
                    "active_file": ev.active_file,
                    "active_leaf": str(data.get("active_leaf") or ""),
                    "visible": ev.visible,
                    "provenance": EntityProvenance.VERIFIED.value,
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
            ev.verification_method = "obsidian_ophanim_ack"
            ev.observed_result = "node_focused_visible" if ev.visible else ("node_focused" if confirmed else ("queued" if queued else "unconfirmed"))
            ev.confidence = 1.0 if ev.visible else (0.85 if confirmed else 0.3)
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
                    rec = self.register_verified_note(
                        {"note_id": data["node_id"], "rel_path": data["rel_path"], "title": ev.title},
                        provenance=EntityProvenance.VERIFIED.value if confirmed else EntityProvenance.RETRIEVED.value,
                    )
                    self._set_last_entity(rec)

        elif tool_name == "archive.open_view":
            self._recent_domain = "archive"
            ev.entity_kind = "view"
            ev.entity_id = str(data.get("view_id") or args.get("view_id") or "ophanim")
            confirmed = bool(data.get("confirmed"))
            queued = bool(data.get("queued_for_reconnect"))
            req_ctx = args.get("context") if isinstance(args.get("context"), dict) else {}
            req_filter = req_ctx.get("filter") if isinstance(req_ctx.get("filter"), dict) else (args.get("filter") if isinstance(args.get("filter"), dict) else None)
            applied_filter = data.get("filter") or (data.get("scene") or {}).get("timeline_filter") if isinstance(data.get("scene"), dict) else data.get("filter")
            filter_ok = True
            if req_filter and ev.entity_id == "timeline":
                filter_ok = bool(data.get("filter_applied") or (isinstance(applied_filter, dict) and any(applied_filter.get(k) for k in ("project_id", "note_id", "domain", "entity_type"))))
                ev.data["filter_verified"] = filter_ok
            ev.verified = bool(confirmed and filter_ok)
            ev.visible = bool(confirmed and data.get("scene", {}).get("visible", True) is not False)
            ev.queued = queued
            ev.verification_method = "obsidian_view_ack"
            ev.observed_result = (
                "global_timeline_unfiltered"
                if (confirmed and not filter_ok)
                else ("view_visible" if ev.visible else ("view_confirmed" if confirmed else ("queued" if queued else "unconfirmed")))
            )
            ev.confidence = 1.0 if (ev.verified and ev.visible) else (0.45 if (confirmed and not filter_ok) else 0.3)
            ev.stage = ActionStage.VISIBLE if (ev.verified and ev.visible) else (ActionStage.VERIFIED if ev.verified else (ActionStage.SENT if queued else ActionStage.EXECUTED))
            self.ophanim_state.update({
                "mode": ev.entity_id,
                "connected": bool(data.get("obsidian_connected", self.ophanim_state.get("connected"))),
                "visible": ev.visible,
                "timeline_filter": applied_filter if ev.entity_id == "timeline" else self.ophanim_state.get("timeline_filter"),
            })

        elif tool_name == "archive.get_timeline":
            self._recent_domain = "archive"
            ev.entity_kind = "timeline"
            req_filter = {k: args.get(k) for k in ("project_id", "note_id", "domain", "entity_type", "date_from", "date_to", "status") if args.get(k)}
            applied_filter = data.get("filter") if isinstance(data.get("filter"), dict) else {}
            filter_matched = all(str(applied_filter.get(k) or "") == str(v) for k, v in req_filter.items()) if req_filter else True
            events = data.get("events") if isinstance(data.get("events"), list) else []
            ev.entity_id = str(applied_filter.get("project_id") or applied_filter.get("domain") or "global")
            ev.verified = bool(ok and filter_matched)
            ev.verification_method = "archive_timeline_query"
            ev.observed_result = f"events={len(events)};filtered={bool(req_filter and filter_matched)}" if filter_matched else "unfiltered_timeline"
            ev.confidence = 1.0 if ev.verified else 0.3
            ev.stage = ActionStage.VERIFIED if ev.verified else ActionStage.EXECUTED
            ev.data["filter_verified"] = bool(req_filter and filter_matched)
            self.ophanim_state["timeline_filter"] = applied_filter or None

        elif tool_name == "archive.create_research_line":
            self._recent_domain = "archive"
            ev.entity_kind = "project"
            pid = str(data.get("project_id") or data.get("note_id") or "")
            rel = str(data.get("rel_path") or data.get("overview_path") or "")
            disk_ok = data.get("file_exists_on_disk", True) is not False
            idx_ok = data.get("indexed", True) is not False
            ev.entity_id = pid
            ev.title = str(data.get("title") or args.get("title") or "")
            ev.rel_path = rel
            ev.verified = bool(ok and (pid or rel) and disk_ok and idx_ok)
            ev.verification_method = "disk_and_index_check"
            ev.observed_result = "research_line_created" if ev.verified else (err or "creation_unverified")
            if ev.verified:
                self.pending_research = None
            elif args.get("draft_from_request") and data.get("draft_failed"):
                self.pending_research = {"request":args["draft_from_request"], "domain":args.get("domain","research"),
                                         "show":any(a.tool_name == "archive.open_note" for a in getattr(self.active_goal, "actions", []))}
            ev.confidence = 1.0 if ev.verified else 0.0
            ev.stage = ActionStage.VERIFIED if ev.verified else ActionStage.EXECUTED
            if ev.verified:
                rec = self.register_verified_note(
                    {
                        "kind": "project",
                        "note_id": pid,
                        "rel_path": rel,
                        "title": ev.title,
                        "domain": data.get("domain") or args.get("domain") or "",
                        "secondary_domains": data.get("secondary_domains") or [],
                        "status": "active",
                    },
                    provenance=EntityProvenance.CREATED.value,
                )
                self.active_project = dict(rec)
                self._set_last_entity(rec)
                self._register_artifact("project", pid or rel, ev.title, rel, {"domain": rec["domain"]})

        elif tool_name in {"archive.create_note", "archive.update_note"}:
            self._recent_domain = "archive"
            ev.entity_kind = "note"
            prov = EntityProvenance.CREATED.value if tool_name == "archive.create_note" else EntityProvenance.MODIFIED.value
            ev.verification_method = "disk_and_index_check"
            if ok and (data.get("note_id") or data.get("rel_path")):
                rec = self.register_verified_note(data, provenance=prov)
                self._set_last_entity(rec)
                ev.entity_id = rec["note_id"]
                ev.title = rec["title"]
                ev.rel_path = rec["rel_path"]
                ev.verified = bool(data.get("file_exists_on_disk", True) is not False)
                ev.observed_result = f"note_{prov}"
                ev.confidence = 1.0 if ev.verified else 0.5
                ev.stage = ActionStage.VERIFIED if ev.verified else ActionStage.EXECUTED
                self._register_artifact("note", rec["note_id"] or rec["rel_path"], rec["title"], rec["rel_path"], {"domain": rec["domain"]})
            else:
                ev.observed_result = err or "write_failed"
                ev.stage = ActionStage.EXECUTED

        # --- SCIENTIFIC / SIMULATION / 3D / CALCULUS TOOLS ---
        elif tool_name.startswith(("simulation.", "sci3d.", "scene.", "math_studio.", "calculus.", "cad.")) or tool_name == "runtime.execute_scientific_model":
            self._recent_domain = "lab"
            ev.entity_kind = "simulation"
            ev.entity_id = str(data.get("scene_id") or data.get("simulation_id") or data.get("id") or "")
            ev.title = str(data.get("title") or data.get("name") or args.get("prompt") or "")
            ev.revision = data.get("revision") or data.get("revision_id") or data.get("version")
            confs = result.get("frontend_confirmations") if isinstance(result.get("frontend_confirmations"), list) else []
            frontend_confirmed = bool(confs) and all(bool(c.get("ok")) for c in confs)
            rendered = frontend_confirmed if confs else bool(data.get("rendered") or data.get("confirmed") or data.get("visible"))
            pure_compute = tool_name in {
                "calculus.analyze_function", "calculus.compute_derivative", "calculus.evaluate",
                "calculus.integrate", "calculus.limits", "simulation.metrics",
            }
            if ok and rendered:
                ev.verified = True
                ev.visible = True
                ev.stage = ActionStage.VISIBLE
                ev.verification_method = "frontend_render_ack"
                ev.observed_result = "simulation_rendered"
                ev.confidence = 1.0
                # A render receipt carries the actual artifact. A summary alone
                # cannot supply its objects, control contract or renderer.
                rendered_event = next((e for e in result.get("ui_events", [])
                                       if e.get("action") in {"sci3d_load", "simulation_loaded"}), {})
                obj = rendered_event.get("scene") or rendered_event.get("simulation")
                if isinstance(obj, dict) and obj:
                    self.sync_canonical_lab_artifact(
                        obj, visibility=True, last_verified_revision=ev.revision,
                        renderer="webgl_3d" if rendered_event.get("action") == "sci3d_load" else "")
                self.sync_simulation(
                    ev.entity_id or tool_name,
                    revision=ev.revision,
                    title=ev.title,
                    params=data.get("parameters") if isinstance(data.get("parameters"), dict) else {
                        p["key"]: p.get("value") for p in data.get("parameters") or [] if isinstance(p, dict) and p.get("key")
                    },
                    rendered=True,
                    visible=True,
                    discipline=str(data.get("discipline") or ""),
                    spec=data.get("spec") if isinstance(data.get("spec"), dict) else None,
                    kind=str(data.get("kind") or data.get("scene_type") or data.get("representation_type") or ""),
                )
                self._register_artifact("simulation", ev.entity_id or tool_name, ev.title, "", {"revision": ev.revision, "visible": True})
            elif ok and pure_compute and (tool_name != "calculus.analyze_function" or
                                          data.get("derivative_check", {}).get("passed") or
                                          data.get("mode") != "single_variable_2d"):
                ev.verified = True
                ev.visible = False
                ev.stage = ActionStage.VERIFIED
                ev.verification_method = "symbolic_numeric_computation"
                ev.observed_result = "computed_numeric"
                ev.confidence = 0.95
                self.last_scientific_data = {"tool": tool_name, "title": ev.title, "data": data, "verified_at": ev.timestamp}
            elif ok:
                # Calculado en backend SIN confirmación visual todavía: NO marcar visible ni verificado visualmente
                ev.verified = False
                ev.visible = False
                ev.stage = ActionStage.EXECUTED
                ev.verification_method = "computed_without_render_ack"
                ev.observed_result = "computed_not_rendered"
                ev.confidence = 0.55
                self.sync_simulation(
                    ev.entity_id or tool_name,
                    revision=ev.revision,
                    title=ev.title,
                    params=data.get("parameters") if isinstance(data.get("parameters"), dict) else None,
                    rendered=False,
                    visible=False,
                    discipline=str(data.get("discipline") or ""),
                    spec=data.get("spec") if isinstance(data.get("spec"), dict) else None,
                    kind=str(data.get("kind") or data.get("scene_type") or ""),
                )
            else:
                ev.verified = False
                ev.visible = False
                ev.stage = ActionStage.EXECUTED
                ev.verification_method = "simulation_failed"
                ev.observed_result = err or "simulation_error"
                ev.confidence = 0.0
                self.last_failed_action = {"tool_name": tool_name, "args": dict(args), "error": err or summary, "data": data}

        # --- ASTRONOMY TOOLS (Sección 11) ---
        elif tool_name.startswith("astro."):
            self._recent_domain = "astronomy"
            ev.entity_kind = "astronomy"
            target = str(data.get("target") or data.get("resolved_name") or args.get("target") or args.get("object_name") or "")
            req_mission = str(args.get("mission") or args.get("collection") or data.get("requested_mission") or "").strip().lower()
            actual_mission = str(data.get("mission") or data.get("collection") or "").strip().lower()
            substituted = bool(data.get("substituted"))
            products = data.get("observations") if isinstance(data.get("observations"), list) else (data.get("products") if isinstance(data.get("products"), list) else [])
            mission_mismatch = bool(req_mission and actual_mission and req_mission not in actual_mission and actual_mission not in req_mission)
            ev.entity_id = target or tool_name
            ev.title = target
            ev.verification_method = "astronomy_catalog_query"
            if ok and not substituted and not mission_mismatch:
                ev.verified = True
                ev.stage = ActionStage.VERIFIED
                ev.observed_result = f"mission={actual_mission or 'any'};products={len(products)}"
                ev.confidence = 0.95
                self.last_scientific_data = {
                    "kind": "astronomy",
                    "tool": tool_name,
                    "target": target,
                    "mission": actual_mission,
                    "requested_mission": req_mission,
                    "products_count": len(products),
                    "substituted": False,
                    "verified_at": ev.timestamp,
                }
            else:
                ev.verified = False
                ev.stage = ActionStage.EXECUTED
                ev.observed_result = (
                    f"mission_mismatch:{req_mission}->{actual_mission}"
                    if (substituted or mission_mismatch)
                    else (err or "astro_query_failed")
                )
                ev.confidence = 0.2 if (substituted or mission_mismatch) else 0.0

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
            ev.verification_method = "win32_hwnd_verification"
            ev.observed_result = f"hwnd={ev.hwnd};visible={ev.visible}" if ev.verified else (err or "launch_unverified")
            ev.confidence = 1.0 if (ev.verified and ev.visible) else (0.85 if ev.verified else 0.0)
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
                    "provenance": EntityProvenance.VERIFIED.value if ev.verified else EntityProvenance.RETRIEVED.value,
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
            ev.verification_method = "win32_hwnd_bounds"
            ev.observed_result = f"state={ev.window_state or 'normal'};hwnd={ev.hwnd}" if ev.verified else (err or "window_unverified")
            ev.confidence = 1.0 if ev.verified else 0.0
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
                    "provenance": EntityProvenance.VERIFIED.value,
                    "verified_at": ev.timestamp,
                }
                self.active_window = win_rec
                self._set_last_entity(win_rec)
                self.last_failed_action = None

        elif tool_name == "os.search_files":
            self._recent_domain = "windows"
            ev.entity_kind = "file"
            raw_files = data.get("files") if isinstance(data.get("files"), list) else []
            vfiles = [
                self.register_verified_file(f, provenance=EntityProvenance.RETRIEVED.value)
                for f in raw_files
                if isinstance(f, dict) and f.get("path")
            ]
            ev.verified = ok
            ev.verification_method = "filesystem_search"
            ev.observed_result = f"files={len(vfiles)}"
            ev.confidence = 1.0 if ok else 0.0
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
            ev.verification_method = "win32_document_open"
            ev.observed_result = ev.path or (err or "open_failed")
            ev.confidence = 1.0 if ev.verified else 0.0
            ev.stage = ActionStage.VISIBLE if ev.visible else (ActionStage.VERIFIED if ev.verified else ActionStage.EXECUTED)
            if ok and ev.path:
                self.register_verified_file(
                    {"path": ev.path, "name": ev.path.replace("\\", "/").rsplit("/", 1)[-1]},
                    provenance=EntityProvenance.VERIFIED.value,
                )

        else:
            # SIN promoción ciega de ok=True a verified=True (Sección 1.5 y 4)
            explicit_ver = data.get("verified") if "verified" in data else result.get("verified")
            if ok and explicit_ver is True:
                ev.verified = True
                ev.stage = ActionStage.VERIFIED
                ev.verification_method = "tool_explicit_verified"
                ev.observed_result = "verified"
                ev.confidence = 0.9
            else:
                ev.verified = False
                ev.stage = ActionStage.EXECUTED if ok else ActionStage.RECEIVED
                ev.verification_method = "unverified_generic_ok" if ok else "tool_failed"
                ev.observed_result = "executed_unverified" if ok else (err or "failed")
                ev.confidence = 0.5 if ok else 0.0

        self.recent_evidences.append(ev)
        if len(self.recent_evidences) > 40:
            self.recent_evidences = self.recent_evidences[-40:]
        # Mantener memoria separada por dominio (V3 · Sección 9)
        if tool_name.startswith("archive."):
            self._touch_domain(
                "archive",
                active_project=dict(self.active_project) if self.active_project else None,
                active_document=dict(self.active_document) if self.active_document else None,
                ophanim_state=dict(self.ophanim_state),
                last_tool=tool_name,
            )
        elif tool_name.startswith(("simulation.", "sci3d.", "scene.", "math_studio.", "calculus.", "cad.", "fluid.", "runtime.")):
            self._touch_domain(
                "lab",
                active_simulation=dict(self.active_simulation) if self.active_simulation else None,
                canonical_lab_artifact=dict(self.canonical_lab_artifact) if self.canonical_lab_artifact else None,
                last_tool=tool_name,
            )
        elif tool_name.startswith("astro."):
            self._touch_domain(
                "astronomy",
                last_target=(self.last_scientific_data or {}).get("target") if isinstance(self.last_scientific_data, dict) else None,
                last_data=dict(self.last_scientific_data) if isinstance(self.last_scientific_data, dict) else None,
                last_tool=tool_name,
            )
        elif tool_name.startswith(("os.", "envmap.", "governor.", "permissions.")):
            self._touch_domain(
                "windows",
                active_app=self.active_app,
                active_window=dict(self.active_window) if self.active_window else None,
                last_tool=tool_name,
            )
        return ev

    def set_pending_simulation(self, spec: dict[str, Any]) -> None:
        """Guarda una especificación científica propuesta/pendiente para poder ejecutarla («córrelo, quiero verlo»)."""
        self._recent_domain = "lab"
        self.pending_simulation_spec = {**dict(spec), "recorded_at": _utc_now()}

    def sync_canonical_lab_artifact(
        self,
        raw_obj: dict[str, Any],
        *,
        renderer: str = "",
        selected_tab: str = "",
        visibility: bool | None = None,
        last_verified_revision: Any = None,
        original_request: str = "",
    ) -> dict[str, Any]:
        """Construye y sincroniza la representación canónica unificada del laboratorio (V3 · Sección 5).

        Incluye los 16 campos canónicos obligatorios y unifica semánticamente simulaciones numéricas,
        escenas 3D, Math Studio y lesson_motion sin perder controles ni métricas.
        """
        obj = dict(raw_obj or {})
        raw_params = obj.get("parameters")
        controls: list[dict[str, Any]] = []
        params_map: dict[str, Any] = {}
        units_map: dict[str, str] = dict(obj.get("units") or {}) if isinstance(obj.get("units"), dict) else {}

        if isinstance(raw_params, list):
            for p in raw_params:
                if isinstance(p, dict) and p.get("key"):
                    k = str(p["key"])
                    params_map[k] = p.get("value")
                    controls.append({
                        "key": k,
                        "label": str(p.get("label") or k),
                        "value": p.get("value"),
                        "min": p.get("min"),
                        "max": p.get("max"),
                        "step": p.get("step"),
                        "unit": str(p.get("unit") or p.get("units") or ""),
                    })
                    if p.get("unit") or p.get("units"):
                        units_map[k] = str(p.get("unit") or p.get("units"))
        elif isinstance(raw_params, dict):
            params_map = dict(raw_params)
            for c in (obj.get("controls") or []):
                if isinstance(c, dict) and c.get("key"):
                    controls.append(dict(c))

        previous = self.canonical_lab_artifact or {}
        # Un cambio de escena puede llegar con scene_id solamente (WebGL).
        # No heredar controles, identidad ni confirmaciones de otra simulación.
        aliases = ("artifact_id", "simulation_id", "scene_id", "id")
        incoming = {str(obj[k]) for k in aliases if obj.get(k)}
        known = {str(previous[k]) for k in aliases if previous.get(k)}
        prev = {} if incoming and incoming.isdisjoint(known) else previous
        sim_id = str(obj.get("simulation_id") or obj.get("id") or prev.get("simulation_id") or "")
        scene_id = str(obj.get("scene_id") or obj.get("id") or sim_id or prev.get("scene_id") or "")
        artifact_id = str(obj.get("artifact_id") or sim_id or scene_id or prev.get("artifact_id") or "")
        kind = str(obj.get("scientific_kind") or obj.get("kind") or obj.get("scene_type") or obj.get("representation_type") or obj.get("engine") or prev.get("scientific_kind") or "")
        rev = obj.get("revision") if obj.get("revision") is not None else obj.get("version")
        if rev is None:
            rev = prev.get("revision") or 1

        eff_renderer = renderer or str(obj.get("renderer") or "")
        if not eff_renderer:
            if kind == "fourier_generative":
                eff_renderer = "fourier_svg_frames"
            elif kind == "lesson_motion":
                eff_renderer = "lesson_motion"
            elif obj.get("scene_3d") or "3d" in kind.lower():
                eff_renderer = "webgl_3d"
            elif (obj.get("playback") or {}).get("kind") == "nbody_2d":
                eff_renderer = "nbody_2d"
            else:
                eff_renderer = "svg_2d"

        playback = obj.get("playback") if isinstance(obj.get("playback"), dict) else {}
        if playback.get("sweep_active"):
            anim_state = "sweeping"
        elif obj.get("running") is False:
            anim_state = "paused"
        elif playback or obj.get("frames"):
            anim_state = "playing"
        else:
            anim_state = str(obj.get("animation_state") or "idle")

        vis = bool(visibility) if visibility is not None else bool(obj.get("visible", obj.get("rendered", prev.get("visibility", False))))
        verified_rev = last_verified_revision if last_verified_revision is not None else (rev if vis else prev.get("last_verified_revision"))
        tab = selected_tab or str(obj.get("selected_tab") or ("fluids" if kind in {"fluid_circuit_1d", "fluid_navier_stokes_2d"} else "sim"))

        # Unificación semántica con lesson_motion cuando representan el mismo fenómeno
        linked_ids = list(prev.get("linked_artifact_ids") or [])
        if previous.get("artifact_id") and previous.get("artifact_id") != artifact_id:
            prev_kind = str(previous.get("scientific_kind") or "")
            if (prev_kind == "lesson_motion" or kind == "lesson_motion") and previous.get("artifact_id") not in linked_ids:
                linked_ids.append(str(previous["artifact_id"]))

        objects = (obj.get("spec") or {}).get("objects", []) if isinstance(obj.get("spec"), dict) else []
        canonical = {
            "objects": [{"id": o.get("id"), "type": o.get("type"), "parent_object_id": o.get("parent_object_id")}
                        for o in objects if isinstance(o, dict)] if objects else list(prev.get("objects") or []),
            "artifact_id": artifact_id,
            "scene_id": scene_id,
            "simulation_id": sim_id,
            "revision": rev,
            "renderer": eff_renderer,
            "scientific_kind": kind,
            "title": str(obj.get("title") or prev.get("title") or artifact_id),
            "discipline": str(obj.get("discipline") or prev.get("discipline") or ""),
            "original_request": str(original_request or obj.get("original_request") or prev.get("original_request") or ""),
            "governing_equations": list(obj.get("governing_equations") or prev.get("governing_equations") or []),
            "parameters": params_map,
            "controls": controls or list(prev.get("controls") or []),
            "units": units_map,
            "current_time": float(obj.get("current_time") or 0.0),
            "animation_state": anim_state,
            "selected_tab": tab,
            "visibility": vis,
            "computed_metrics": dict(obj.get("computed_metrics") or {}),
            "last_verified_revision": verified_rev,
            "linked_artifact_ids": linked_ids[-6:],
            "rendered": vis,
            "visible": vis,
            "updated_at": _utc_now(),
        }
        self.canonical_lab_artifact = canonical
        self.active_simulation = {
            "scene_id": scene_id,
            "artifact_id": artifact_id,
            "simulation_id": sim_id,
            "revision": rev,
            "title": canonical["title"],
            "parameters": params_map,
            "controls": canonical["controls"],
            "rendered": vis,
            "visible": vis,
            "discipline": canonical["discipline"],
            "kind": kind,
            "renderer": eff_renderer,
            "computed_metrics": canonical["computed_metrics"],
            "spec": {"controls": canonical["controls"], "governing_equations": canonical["governing_equations"]},
            "verified_at": canonical["updated_at"],
        }
        self._touch_domain(
            "lab",
            canonical_lab_artifact=dict(canonical),
            active_simulation=dict(self.active_simulation),
        )
        if vis:
            self.pending_simulation_spec = None
        return canonical

    def sync_simulation(
        self,
        scene_id: str,
        revision: Any = None,
        title: str = "",
        *,
        params: dict[str, Any] | None = None,
        rendered: bool = False,
        visible: bool | None = None,
        discipline: str = "",
        spec: dict[str, Any] | None = None,
        kind: str = "",
    ) -> None:
        self._recent_domain = "lab"
        vis = rendered if visible is None else bool(visible)
        current = self.canonical_lab_artifact or {}
        same = bool(scene_id and scene_id in (current.get("scene_id"), current.get("simulation_id"), current.get("artifact_id")))
        if current and not same and vis:
            self.canonical_lab_artifact = None
        self.active_simulation = {
            **((self.active_simulation or {}) if same else {}),
            "scene_id": scene_id,
            "revision": revision if revision is not None else (current.get("revision") if same else None),
            "title": title,
            "parameters": dict(params or {}),
            "rendered": bool(rendered),
            "visible": vis,
            "discipline": discipline,
            "kind": kind or (current.get("scientific_kind", "") if same else ""),
            "spec": dict(spec) if isinstance(spec, dict) else None,
            "verified_at": _utc_now(),
        }
        self._touch_domain("lab", active_simulation=dict(self.active_simulation))
        if rendered and vis:
            self.pending_simulation_spec = None
        elif spec:
            self.pending_simulation_spec = {**dict(spec), "scene_id": scene_id, "title": title}

    def mark_interrupted(self, reason: str = "voice_barge_in", *, topic: str = "") -> None:
        """Detener audio no destruye el objetivo ni el contexto científico/documental previo (Sección 9 y 13)."""
        self.interrupted_context = {
            "reason": reason,
            "topic": topic or (self.active_goal.objective if self.active_goal else ""),
            "active_project": dict(self.active_project) if self.active_project else None,
            "last_entity": dict(self.last_entity) if self.last_entity else None,
            "active_simulation": dict(self.active_simulation) if self.active_simulation else None,
            "pending_simulation_spec": dict(self.pending_simulation_spec) if self.pending_simulation_spec else None,
            "recent_domain": self._recent_domain,
            "timestamp": _utc_now(),
        }
        if self.active_goal and self.active_goal.status in {
            ExecutiveGoalState.PLANNED,
            ExecutiveGoalState.EXECUTING,
            ExecutiveGoalState.QUEUED,
            ExecutiveGoalState.WAITING_FOR_EVIDENCE,
        }:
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

    def build_prompt_context(self, *, target_domain: str = "") -> str:
        """Contexto compacto y verificado para inyectar al LLM, respetando aislamiento multidominio (V3 · Sec. 4 y 9)."""
        dom = str(target_domain or "").strip().lower()
        lines: list[str] = []
        if self.active_goal:
            lines.append(
                f"Objetivo operativo activo ({self.active_goal.status.value}): {self.active_goal.objective}"
            )

        # Bloque de laboratorio (siempre prioritario cuando hay simulación activa o dominio `lab`)
        sim_ref = self.canonical_lab_artifact or self.active_simulation
        if sim_ref:
            s_params = sim_ref.get("parameters") or {}
            p_desc_parts = []
            controls = sim_ref.get("controls") or (sim_ref.get("spec") or {}).get("controls") or []
            seen_p: set[str] = set()
            if isinstance(controls, list):
                for c in controls[:10]:
                    if not isinstance(c, dict):
                        continue
                    ck = str(c.get("key") or "").strip()
                    if not ck or ck in seen_p:
                        continue
                    seen_p.add(ck)
                    cv = s_params.get(ck, c.get("value"))
                    unit = f" {c.get('unit')}" if c.get("unit") else ""
                    rng = f" [{c.get('min')}..{c.get('max')}]" if c.get("min") is not None and c.get("max") is not None else ""
                    p_desc_parts.append(f"{ck}={cv}{unit}{rng} ({c.get('label', ck)})")
            if not p_desc_parts and isinstance(s_params, dict):
                for k, v in list(s_params.items())[:10]:
                    if not str(k).startswith("_") and isinstance(v, (int, float, str, bool)):
                        p_desc_parts.append(f"{k}={v}")
            param_str = f"; parámetros EXACTOS válidos: {', '.join(p_desc_parts)}" if p_desc_parts else ""
            lines.append(
                f"Simulación activa en Laboratorio: «{sim_ref.get('title') or sim_ref.get('scene_id')}» "
                f"(artifact_id={sim_ref.get('artifact_id') or sim_ref.get('scene_id')}, "
                f"scene_id={sim_ref.get('scene_id')}, rev={sim_ref.get('revision')}, "
                f"kind={sim_ref.get('scientific_kind') or sim_ref.get('kind')}, "
                f"renderizada={sim_ref.get('rendered', True)}, visible={sim_ref.get('visible', True)}{param_str})"
            )
        elif self.pending_simulation_spec:
            lines.append(
                f"Modelo científico preparado pendiente de ejecución/renderizado: «{self.pending_simulation_spec.get('title') or self.pending_simulation_spec.get('prompt', '')}»"
            )

        # Cuando la intención pertenece estrictamente a `lab`, NO inyectar proyectos documentales ajenos
        # (evita arrastrar metasuperficies u otros proyectos a ediciones de Fourier — V3 · Sección 9).
        include_archive_block = dom != "lab"
        if include_archive_block:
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
            if self.active_project:
                lines.append(
                    f"Investigación/proyecto activo ({self.active_project.get('provenance', 'verified')}): "
                    f"«{self.active_project.get('title')}» (id={self.active_project.get('note_id')}, "
                    f"dominio={self.active_project.get('domain')}, ruta={self.active_project.get('rel_path')})"
                )
            if self.ophanim_state.get("selected_id") or self.ophanim_state.get("timeline_filter"):
                lines.append(
                    f"Ophanim 3D: modo={self.ophanim_state.get('mode')}, nodo={self.ophanim_state.get('selected_id')} "
                    f"(«{self.ophanim_state.get('selected_title')}»), filtro_timeline={self.ophanim_state.get('timeline_filter')}, "
                    f"conectado={self.ophanim_state.get('connected')}"
                )
        if dom in {"", "windows"} and self.active_window:
            lines.append(
                f"Ventana Windows activa controlada: «{self.active_window.get('title')}» "
                f"(proceso={self.active_window.get('process')}, estado={self.active_window.get('state')}, hwnd={self.active_window.get('hwnd')})"
            )
        if dom in {"", "astronomy"} and self.last_scientific_data:
            lines.append(
                f"Últimos datos científicos verificados: {self.last_scientific_data.get('tool')} "
                f"(objetivo={self.last_scientific_data.get('target') or self.last_scientific_data.get('title')})"
            )
        if not lines:
            return ""
        return (
            "[Estado operativo verificado de SERAPH (usa SOLO estos IDs/rutas/parámetros reales; JAMÁS inventes archivos, claves de parámetros ni afirmes acciones sin ejecutar herramienta)]:\n- "
            + "\n- ".join(lines)
        )

    def snapshot(self) -> dict[str, Any]:
        return {
            "active_goal": self.active_goal.to_dict() if self.active_goal else None,
            "active_project": dict(self.active_project) if self.active_project else None,
            "last_entity": dict(self.last_entity) if self.last_entity else None,
            "last_search_query": self.last_search_query,
            "last_search_results_count": len(self.last_search_results),
            "active_document": dict(self.active_document) if self.active_document else None,
            "active_window": dict(self.active_window) if self.active_window else None,
            "active_app": self.active_app,
            "ophanim_state": dict(self.ophanim_state),
            "active_simulation": dict(self.active_simulation) if self.active_simulation else None,
            "pending_simulation_spec": dict(self.pending_simulation_spec) if self.pending_simulation_spec else None,
            "last_scientific_data": dict(self.last_scientific_data) if self.last_scientific_data else None,
            "artifacts_count": len(self.artifacts),
            "decision_log_count": len(self.decision_log),
            "interrupted_context": dict(self.interrupted_context) if self.interrupted_context else None,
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
    # Respetar negaciones explícitas y preguntas instructivas («¿cómo puedo abrir...», «no abras...»)
    if re.match(r"^(?:no|nunca|jamas)\s+(?:abras?|abrir|minimices?|cierres?|elimines?|borres?|crees?|ejecutes?)\b", q):
        return False
    if re.match(r"^como\s+(?:puedo|se\s+puede|hago\s+para)\b", q):
        return False
    if _NOTE_QUERY_RE.search(q) or _OPEN_NOTE_EXPLICIT_RE.match(q) or _OPEN_MD_FILE_RE.match(q):
        return True
    if _LAUNCH_APP_RE.match(q) or _WINDOW_SIDE_BY_SIDE_RE.search(q):
        return True
    if re.search(r"\b(?:abre|abrir|inicia|lanza|minimiza|maximiza|restaura|cierra|enfoca|busca|encuentra|lee|crea|guarda|elimina|organiza|ejecuta)\b", q):
        if re.search(r"\b(?:nota|notas|apunte|apuntes|archivo|documento|boveda|obsidian|ophanim|ventana|bloc|notepad|vscode|matlab|carpeta|script|espacio\s+de\s+trabajo|\.md|\.py|\.pdf)\b", q):
            return True
    # Referencias al cerebro / Ophanim (V3 · Sección 9: evaluar Neural Archive ANTES de modo docente)
    if re.search(r"\b(?:desde\s+(?:tu|mi|el)\s+cerebro|verlo\s+en\s+(?:tu|mi|el)\s+cerebro|muestra(?:me)?\s+(?:tu|mi|el)\s+cerebro|cerebro\s+enfocado)\b", q):
        return True
    # Modificaciones científicas sobre simulación activa (V3 · Secciones 2, 4 y 9)
    has_active_lab = state is not None and bool(state.canonical_lab_artifact or state.active_simulation or state.pending_simulation_spec)
    if has_active_lab and re.search(
        r"\b(?:reduc\w*|disminu\w*|aument\w*|sub\w*|baj\w*|duplic\w*|triplic\w*|doble|mitad|"
        r"multiplica\w*|divid\w*|cambia\w*|ajust\w*|modific\w*|progresiv\w*|barrido|anim\w*|"
        r"component\w*|espectral\w*|modos?|armonic\w*|pulso\w*|ancho|sigma\d*|frecuenci\w*|amplitud\w*|"
        r"restablec\w*|reinici\w*|compara\w*)\b",
        q,
    ):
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
    # Planificación semántica general (Sección 2): cubre formulaciones inéditas, corrupciones STT,
    # continuidad tras interrupción, quejas de visibilidad, cronología filtrada, T(p,q), Fourier y astronomía.
    try:
        from .semantic_planner import semantic_planner
        sem_plan = semantic_planner.plan_sync(text, state)
        if sem_plan is not None and sem_plan.resolved_intent != "conversation" and (sem_plan.actions or sem_plan.ambiguities):
            return True
    except Exception:
        pass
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
    local_plan: Any = None,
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

    from .semantic_planner import semantic_planner
    grounded = local_plan or semantic_planner.plan_sync(text, state)
    if grounded and grounded.planner_source == "grounded":
        return grounded.to_executive_goal(request_id=req_id)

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

    # ------------------------------------------------------------------
    # Planificador semántico general (Sección 2): cuando la vía determinista directa
    # no resolvió la intención completa, aplicar análisis de marcos semánticos.
    # ------------------------------------------------------------------
    try:
        from .semantic_planner import semantic_planner
        sem_plan = grounded
        if sem_plan is not None and sem_plan.resolved_intent != "conversation" and sem_plan.actions:
            sem_goal = sem_plan.to_executive_goal(request_id=req_id)
            if sem_goal is not None:
                return sem_goal
    except Exception:
        pass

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
        if action.tool_name == "archive.open_note":
            for key in ("target", "note_id", "rel_path"):
                args.pop(key, None)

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
        if src_data.get("note_id") or src_data.get("project_id"):
            if action.tool_name == "archive.focus_node":
                args.setdefault("target", src_data.get("note_id") or src_data["project_id"])
                return args, ""
            if action.tool_name == "archive.open_note":
                args.setdefault("note_id", src_data.get("note_id") or src_data["project_id"])
                args.setdefault("rel_path", src_data.get("rel_path"))
                return args, ""

        # Reanudación tras interrupción (Sección 9 · Caso G): si el paso previo ya se completó antes de interrumpir,
        # hidratar desde las entidades verificadas conservadas en ExecutiveOperationalState.
        if action.from_step not in step_outputs:
            if action.tool_name == "archive.open_note" and action.args.get("require_visible"):
                return args, "La referencia al documento ya no está disponible. No abrí otra nota."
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
        max_replans: int = 2,
    ) -> dict[str, Any]:
        """Ejecuta el plan completo: INTERPRETAR → PLANIFICAR → VALIDAR PERTINENCIA →
        EJECUTAR → OBSERVAR → VERIFICAR → CORREGIR/REPLANIFICAR → COMPLETAR (Sección 3)."""
        from .tool_pertinence import tool_pertinence_guard

        self.state.set_active_goal(goal)
        goal.status = ExecutiveGoalState.EXECUTING
        step_outputs: dict[str, dict[str, Any]] = {}
        evidences: list[ActionEvidence] = []
        replies: list[str] = []
        seen_signatures: set[str] = set()
        replans_used = 0
        t_all0 = time.perf_counter()
        session_obj = ctx.get("session") if isinstance(ctx, dict) else None
        exec_ctx = dict(ctx or {})
        exec_ctx["user_text"] = goal.original_request
        exec_ctx["active_goal"] = goal
        self.state.record_decision("cycle_start", goal.objective, request_id=goal.request_id, goal_id=goal.goal_id)

        idx_action = 0
        while idx_action < len(goal.actions):
            action = goal.actions[idx_action]
            idx_action += 1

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
                    goal_id=goal.goal_id,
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
                    goal_id=goal.goal_id,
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

            # Prevención de bucles (idempotencia por firma herramienta + args)
            sig = f"{action.tool_name}:{sorted((str(k), repr(v)) for k, v in args.items())}"
            if sig in seen_signatures:
                action.status = ExecutiveGoalState.BLOCKED
                ev = ActionEvidence(
                    request_id=goal.request_id,
                    goal_id=goal.goal_id,
                    action_id=action.action_id,
                    tool_name=action.tool_name,
                    stage=ActionStage.PLANNED,
                    ok=False,
                    observed_result="loop_prevented",
                    verification_method="loop_guard",
                    error="Se evitó repetir una operación idéntica en bucle.",
                    summary="Evité repetir la misma operación sin cambios.",
                )
                action.evidence = ev
                evidences.append(ev)
                step_outputs[action.action_id] = {"ok": False, "_step_usable": False, "data": {}}
                continue
            seen_signatures.add(sig)

            # Compuerta obligatoria de pertinencia ANTES de ejecutar (P0.1)
            pert = tool_pertinence_guard.evaluate(
                action.tool_name,
                args,
                user_text=str(exec_ctx.get("user_text") or goal.original_request),
                active_goal=goal,
                executive_state=self.state,
                source="executive_cycle",
            )
            if not pert.allowed:
                action.status = ExecutiveGoalState.BLOCKED
                ev = self.state.record_tool_outcome(
                    action.tool_name,
                    args,
                    {"ok": False, "state": "rejected_impertinent", "error": pert.reason, "summary": pert.reason, "data": {}},
                    request_id=goal.request_id,
                    goal_id=goal.goal_id,
                    action_id=action.action_id,
                )
                action.evidence = ev
                evidences.append(ev)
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
                        self.registry.execute(action.tool_name, args, exec_ctx, execution_id=exec_id),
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
                # Si la herramienta produjo ui_events y hay sesión real conectada, despachar y esperar ACK
                confs: list[dict[str, Any]] = []
                if session_obj is not None and isinstance(res.get("ui_events"), list) and res.get("ui_events") and hasattr(session_obj, "_dispatch_ui_events"):
                    try:
                        action.status = ExecutiveGoalState.WAITING_FOR_EVIDENCE
                        confs = await session_obj._dispatch_ui_events(res["ui_events"])
                    except Exception:
                        confs = []
                if not confs and any(e.get("require_ack") for e in res.get("ui_events") or []):
                    confs = [{"ok": False, "detail": "missing_ui_ack"}]
                dur_ms = (time.perf_counter() - t0) * 1000.0
                final_res = {**res, "frontend_confirmations": confs} if confs else res
                final_ev = self.state.record_tool_outcome(
                    action.tool_name,
                    args,
                    final_res,
                    request_id=goal.request_id,
                    goal_id=goal.goal_id,
                    action_id=action.action_id,
                    expected_result=action.success_criteria,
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
                if (data.get("draft_failed") or data.get("error") in ("unknown_parameters", "unknown_operation")
                        or res.get("error") in ("unknown_parameter", "unknown_parameters", "unknown_operation")
                        or err_code in {"not_found", "ambiguous", "permission_denied", "untrusted_origin", "read_only_mode", "emergency_stop", "path_not_authorized", "rejected_impertinent", "mission_unavailable"}):
                    action.status = ExecutiveGoalState.FAILED
                    break

                if attempt < attempts_allowed:
                    await asyncio.sleep(0.25)

            assert final_ev is not None
            action.evidence = final_ev
            if action.status in {ExecutiveGoalState.EXECUTING, ExecutiveGoalState.WAITING_FOR_EVIDENCE}:
                action.status = ExecutiveGoalState.VERIFIED if final_ev.verified else (ExecutiveGoalState.QUEUED if final_ev.queued else ExecutiveGoalState.FAILED)

            # REPLANIFICACIÓN ACOTADA (Sección 3): si la acción no cumplió criterio visual o filtro,
            # intentar recuperación operativa real (sin bucles) antes de abandonar.
            if replans_used < max_replans and action.status != ExecutiveGoalState.VERIFIED:
                if final_ev.observed_result == "global_timeline_unfiltered":
                    req_flt = (args.get("context") or {}).get("filter") if isinstance(args.get("context"), dict) else None
                    if isinstance(req_flt, dict) and any(req_flt.get(k) for k in ("project_id", "note_id", "domain")):
                        replans_used += 1
                        action.status = ExecutiveGoalState.NEEDS_REPLANNING
                        self.state.record_decision("replan", "timeline_unfiltered -> archive.get_timeline", request_id=goal.request_id, goal_id=goal.goal_id)
                        goal.actions.insert(
                            idx_action,
                            ExecutiveAction(
                                action_id=f"{goal.request_id}-replan-{replans_used}",
                                title="Recuperar eventos filtrados reales de la cronología",
                                tool_name="archive.get_timeline",
                                args={k: v for k, v in req_flt.items() if k in {"project_id", "note_id", "domain"}},
                                success_criteria="timeline_filter_verified",
                                max_retries=0,
                            ),
                        )

            evidences.append(final_ev)
            usable = action.status == ExecutiveGoalState.VERIFIED
            if action.tool_name == "archive.open_view" and action.status == ExecutiveGoalState.QUEUED:
                usable = True
            if action.tool_name == "archive.search":
                usable = bool(final_res.get("ok")) and bool((final_res.get("data") or {}).get("results"))
            if action.tool_name in {"archive.get_timeline", "astro.resolve_object"}:
                usable = bool(final_res.get("ok"))
            step_outputs[action.action_id] = {**final_res, "_step_usable": usable}

            if final_ev.observed_result == "computed_not_rendered":
                replies.append("Terminé el cálculo, pero la pantalla no confirmó la visualización.")
            elif final_ev.summary:
                replies.append(final_ev.summary)
            elif final_ev.error:
                replies.append(final_ev.error)

        goal.recompute_status()
        if goal.status == ExecutiveGoalState.VERIFIED and any(
            ev.data.get("missing_links") or ev.data.get("content_verified") is False
            for ev in evidences if ev.tool_name in {"archive.create_research_line", "archive.update_note"}
        ):
            goal.status = ExecutiveGoalState.PARTIALLY_COMPLETED
        self.state.record_decision(
            "cycle_end",
            f"status={goal.status.value} evidences={len(evidences)} replans={replans_used}",
            request_id=goal.request_id,
            goal_id=goal.goal_id,
        )
        total_ms = (time.perf_counter() - t_all0) * 1000.0
        combined_reply = " ".join(dict.fromkeys(r.strip() for r in replies if r and r.strip())).strip()
        if not combined_reply:
            combined_reply = f"Objetivo «{goal.objective}» finalizado con estado {goal.status.value}."

        return {
            "ok": goal.status in {ExecutiveGoalState.VERIFIED, ExecutiveGoalState.QUEUED, ExecutiveGoalState.PARTIALLY_COMPLETED},
            "derivative_check": next(((r.get("data") or {}).get("derivative_check") for r in step_outputs.values()
                                      if r.get("ok") and (r.get("data") or {}).get("derivative_check")), None),
            "verified": goal.status == ExecutiveGoalState.VERIFIED,
            "status": goal.status.value,
            "goal": goal.to_dict(),
            "evidences": [e.to_dict() for e in evidences],
            "reply": combined_reply,
            "spoken_reply": spoken_evidence(evidences, replies),
            "replans": replans_used,
            "duration_ms": round(total_ms, 2),
        }


# ---------------------------------------------------------------------------
# 5. Verificación General de Integridad de Afirmaciones Ejecutivas (Secciones 1.2, 1.5, 5 y 12)
# ---------------------------------------------------------------------------

def spoken_evidence(evidences, replies):
    lines = []
    for ev in evidences:
        if not ev.ok and ev.stage == ActionStage.PLANNED and lines:
            continue
        if not ev.ok and ev.tool_name == "simulation.update_parameters":
            lines.append("No pude aplicar ese cambio a la simulación visible. Conservé los valores anteriores.")
        elif not ev.ok and re.search(r"503|429|UNAVAILABLE|RESOURCE_EXHAUSTED|TimeoutError", str(ev.summary or ev.error)):
            lines.append("El servicio no respondió. La operación sigue sin confirmar.")
        elif ev.verified and ev.tool_name == "calculus.analyze_function":
            lines.append("Calculé las derivadas y los intervalos de crecimiento y decrecimiento.")
        elif ev.verified and ev.visible and ev.entity_kind == "simulation":
            if ev.tool_name == "simulation.update_parameters":
                lines.append("Actualicé la simulación en pantalla.")
            else:
                lines.append(f"En el laboratorio tienes {ev.title or 'la simulación'}.")
        elif ev.observed_result == "computed_not_rendered":
            lines.append("El cálculo terminó. No pude confirmar que se vea en pantalla.")
        elif ev.tool_name == "archive.search" and ev.verified and len(evidences) > 1:
            continue
        elif ev.tool_name == "archive.open_note" and ev.verified:
            lines.append(f"Obsidian abrió {ev.title}" + ("." if ev.visible else " en segundo plano."))
        elif ev.summary or ev.error:
            lines.append(ev.summary or ev.error)
    return " ".join(dict.fromkeys(lines or replies))


_CLAIM_CATEGORIES: tuple[tuple[str, re.Pattern[str], set[str]], ...] = (
    (
        "open_note",
        re.compile(
            r"\b(?:(?:he\s+abierto|abr[ií]|ya\s+(?:est[aá]\s+abiert[oa]|abr[ií])|qued[oó]\s+abiert[oa]|te\s+abr[ií]|abriendo)\s+"
            r"(?:la\s+nota|nota|el\s+archivo|el\s+documento|los\s+archivos|las\s+notas|«[^»]+»|[A-Za-z0-9ÁÉÍÓÚáéíóúÑñ_\-]+\.md)|"
            r"abriendo\s+(?:la\s+|esa\s+|tu\s+)?nota\s+en\s+obsidian)\b",
            re.I,
        ),
        {"archive.open_note", "os.open_document"},
    ),
    (
        "open_app_or_window",
        re.compile(
            r"\b(?:abro|abrir[eé]|he\s+(?:abierto|iniciado|lanzado|minimizado|maximizado|restaurado|cerrado|ubicado|movido)|"
            r"(?:abr[ií]|minimic[eé]|maximic[eé]|restaur[eé]|puse|coloqu[eé]))\s+"
            r"(?:el\s+bloc\s+de\s+notas|notepad|obsidian|vs\s*code|matlab|la\s+ventana|la\s+aplicaci[oó]n)\b",
            re.I,
        ),
        {"os.launch_app", "os.control_window", "os.arrange_side_by_side", "archive.open_view"},
    ),
    (
        "simulation_edit",
        re.compile(r"\b(?:operaci[oó]n\s+ejecutada\W{1,8}actualizaci[oó]n\s+de\s+par[aá]metros|"
                   r"(?:he\s+ajustado|ajust[eé]|actualic[eé]|modifiqu[eé])\s+(?:el\s+entorno|los\s+par[aá]metros|la\s+simulaci[oó]n))\b", re.I),
        {"simulation.update_parameters", "scene.update_scene", "sci3d.update_scene_parameter"},
    ),
    (
        "create_or_modify_file",
        re.compile(
            r"\b(?:he\s+(?:creado|guardado|registrado|modificado|actualizado|eliminado|borrado|archivado|restaurado|vinculado)|"
            r"(?:cre[eé]|guard[eé]|registr[eé]|qued[oó]\s+(?:cread[oa]|registrad[oa])|modifiqu[eé]|elimin[eé]|borr[eé]|vincul[eé]))\s+"
            r"(?:la\s+nota|el\s+archivo|el\s+documento|la\s+rama|la\s+investigaci[oó]n|la\s+l[ií]nea\s+de\s+investigaci[oó]n|el\s+proyecto|el\s+espacio\s+de\s+trabajo)\b",
            re.I,
        ),
        {
            "archive.create_note", "archive.create_research_line", "archive.update_note", "archive.delete_note",
            "archive.create_domain", "archive.expand_branch", "archive.archive_branch",
            "archive.restore_branch", "archive.delete_branch", "archive.add_relation",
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
        {"archive.search", "archive.list_notes", "archive.read_note", "archive.get_timeline", "os.search_files", "os.read_file"},
    ),
    (
        "focus_ophanim",
        re.compile(
            r"\b(?:he\s+enfocado|enfoqu[eé]|ya\s+est[aá]\s+enfocado)\s+(?:el\s+nodo|en\s+ophanim)\b",
            re.I,
        ),
        {"archive.focus_node", "archive.open_view"},
    ),
    (
        "filter_timeline",
        re.compile(
            r"\b(?:he\s+filtrado|filtr[eé]|ya\s+(?:est[aá]\s+)?filtrad[oa]|he\s+acotado|mostrando\s+(?:[uú]nicamente|exclusivamente|solo)\s+(?:la\s+evoluci[oó]n|la\s+l[ií]nea\s+de\s+tiempo))\s*"
            r"(?:la\s+l[ií]nea\s+de\s+tiempo|la\s+cronolog[ií]a|el\s+timeline|del\s+proyecto|sobre\s+el\s+proyecto)?\b",
            re.I,
        ),
        {"archive.get_timeline", "archive.open_view"},
    ),
    (
        "configure_or_render_simulation",
        re.compile(
            r"\b(?:he\s+(?:configurado|generado|renderizado|graficado|cargado|construido|trazado|lanzado|abierto)|"
            r"(?:configur[eé]|gener[eé]|renderic[eé]|grafiqu[eé]|cargu[eé]|constru[ií]|trac[eé])|"
            r"ya\s+(?:tienes|est[aá]\s+(?:cargad[oa]|renderizad[oa]|visible|abiert[oa])))\s+"
            r"(?:la\s+simulaci[oó]n|la\s+superficie(?:\s+param[eé]trica)?|el\s+modelo(?:\s+3d)?|la\s+curva|el\s+nudo|la\s+gr[aá]fica|la\s+visualizaci[oó]n|el\s+espectro|la\s+se[nñ]al|en\s+el\s+laboratorio)\b",
            re.I,
        ),
        {
            "simulation.create", "simulation.open", "simulation.update_parameters", "simulation.configure",
            "sci3d.build", "sci3d.generate_scientific_scene", "sci3d.generate_parametric_surface",
            "scene.build", "scene.create_scene", "scene.update_scene", "scene.add_particle",
            "runtime.execute_scientific_model", "math_studio.open", "math_studio.create",
            "calculus.create_function", "calculus.plot", "cad.create", "lesson.motion",
        },
    ),
    (
        "astronomy_query",
        re.compile(
            r"\b(?:he\s+(?:localizado|ubicado|consultado|recuperado|verificado|descargado|obtenido)|"
            r"(?:localic[eé]|consult[eé]|recuper[eé]|verifiqu[eé]|obtuve))\s+"
            r"(?:(?:a\s+|el\s+objeto\s+|la\s+galaxia\s+)?(?:M\d{1,3}|NGC\s*\d+|IC\s*\d+|Messier\s*\d+)|"
            r"(?:las?\s+)?(?:observaciones?|datos?|espectros?|im[aá]genes?|cat[aá]logos?)\s+(?:de|en|procedentes\s+de)\s+(?:spitzer|irsa|simbad|gaia|mast|vizier|jwst|hubble|spherex|2mass|allwise|aladin))\b",
            re.I,
        ),
        {
            "astro.resolve_target", "astro.resolve_object", "astro.discover_irsa", "astro.query_irsa",
            "astro.query_simbad", "astro.query_gaia", "astro.query_vizier", "astro.query_mast",
            "astro.identify_at_position", "astro.extract_region_spectrum", "astro.extract_spectrum",
            "astro.goto_target", "astro.goto_object", "astro.get_viewport_state",
        },
    ),
    (
        "execute_code_or_export",
        re.compile(
            r"\b(?:he\s+(?:ejecutado|corrido|exportado)|(?:ejecut[eé]|corr[ií]|export[eé]))\s+"
            r"(?:el\s+script|el\s+c[oó]digo|la\s+simulaci[oó]n\s+num[eé]rica|el\s+reporte|el\s+informe|el\s+csv|el\s+pdf)\b",
            re.I,
        ),
        {"runtime.execute_scientific_model", "simulation.create", "scene.build", "os.create_file", "archive.export_report"},
    ),
)

_EXECUTIVE_PROMISE_RE = re.compile(
    r"\b(?:"
    r"voy\s+a\s+(?:abrir|buscar|consultar|revisar|crear|guardar|modificar|eliminar|minimizar|maximizar|restaurar|enfocar|mostrar|ejecutar|lanzar|iniciar|generar|configurar|filtrar|localizar|renderizar|graficar|simular|trazar|construir|cargar|preparar|exportar|actualizar|conectar|vincular|organizar)\b|"
    r"proceder[eé]\s+a\s+(?:abrir|buscar|consultar|crear|guardar|minimizar|enfocar|ejecutar|lanzar|generar|configurar|filtrar|localizar|renderizar|simular)\b|"
    r"te\s+(?:abro|abrir[eé]|busco|buscar[eé]|muestro|mostrar[eé]|genero|generar[eé]|configuro|configurar[eé]|filtro|filtrar[eé]|cargo|cargar[eé]|preparo|preparar[eé])\s+"
    r"(?:la\s+nota|el\s+archivo|el\s+documento|obsidian|el\s+bloc|la\s+simulaci[oó]n|la\s+superficie|la\s+l[ií]nea\s+de\s+tiempo|el\s+laboratorio|el\s+modelo)\b|"
    r"en\s+un\s+momento\s+(?:te\s+)?(?:abro|abrimos|busco|genero|cargo|muestro|filtro)\b|"
    r"perm[ií]t[ae]me\s+(?:abrir|buscar|consultar|verificar|revisar|ejecutar|generar|filtrar|configurar)\b"
    r")",
    re.I,
)

# Extracción robusta de archivos .md con espacios, tildes, Unicode y rutas (Sección 1.2)
_MD_QUOTED_RE = re.compile(r"""(?:«([^»\n]{1,220}\.md)»|`([^`\n]{1,220}\.md)`|"([^"\n]{1,220}\.md)"|'([^'\n]{1,220}\.md)')""", re.I)
_MD_PATH_RE = re.compile(
    r"(?:^|[\s(\[:=])((?:[A-Za-z0-9ÁÉÍÓÚáéíóúÜüÑñ_\-]+[/\\])+[^<>:\"|?*\n.,;!?()\[\]]{1,180}\.md)(?=$|[\s)\],.;:!?])",
    re.I,
)
_MD_SIMPLE_RE = re.compile(r"(?<![A-Za-z0-9ÁÉÍÓÚáéíóúÜüÑñ_\-/\\])([A-Za-z0-9ÁÉÍÓÚáéíóúÜüÑñ_\-]{2,80}\.md)\b", re.I)
# Mantenido por compatibilidad con imports externos; usar _extract_mentioned_md_files en código nuevo.
_MENTIONED_MD_FILE_RE = _MD_SIMPLE_RE

_ASTRO_MISSION_CLAIM_RE = re.compile(
    r"\b(?:observaciones?|datos?|im[aá]genes?|espectros?|cat[aá]logos?)\s+(?:de|del|procedentes\s+de|tomad[oa]s\s+por)\s+"
    r"(spitzer|jwst|james\s+webb|hubble|spherex|2mass|allwise|chandra|herschel|gaia)\b",
    re.I,
)


def _norm_md_ref(raw: str) -> str:
    s = unicodedata.normalize("NFC", str(raw or "").strip().strip("«»`\"'"))
    s = s.replace("\\", "/")
    while s.startswith("./"):
        s = s[2:]
    return s.lower()


def _extract_mentioned_md_files(text: str) -> list[str]:
    """Extrae menciones de archivos `.md` respetando espacios, acentos, Unicode y rutas relativas."""
    src = str(text or "")
    if ".md" not in src.lower():
        return []
    found: list[str] = []
    covered_spans: list[tuple[int, int]] = []

    def _overlaps(start: int, end: int) -> bool:
        return any(s <= start and end <= e for s, e in covered_spans)

    for m in _MD_QUOTED_RE.finditer(src):
        val = next((g for g in m.groups() if g), "").strip()
        if val:
            found.append(val)
            covered_spans.append(m.span())

    for m in _MD_PATH_RE.finditer(src):
        if _overlaps(*m.span(1)):
            continue
        val = m.group(1).strip()
        if val:
            found.append(val)
            covered_spans.append(m.span(1))

    for m in _MD_SIMPLE_RE.finditer(src):
        if _overlaps(*m.span(1)):
            continue
        val = m.group(1).strip()
        if val:
            found.append(val)
            covered_spans.append(m.span(1))

    # Deduplicar preservando orden
    seen: set[str] = set()
    uniq: list[str] = []
    for item in found:
        k = _norm_md_ref(item)
        if k not in seen:
            seen.add(k)
            uniq.append(item)
    return uniq


_GENERIC_DOC_BASENAMES: frozenset[str] = frozenset({
    "overview.md",
    "index.md",
    "indice.md",
    "índice.md",
    "readme.md",
    "home.md",
    "inicio.md",
    "contenido.md",
    "summary.md",
    "resumen.md",
})

_TRANSCRIPT_ENTITY_TYPES: frozenset[str] = frozenset({
    "study-session",
    "session-summary",
    "transcript",
    "conversation-log",
})

_TRANSCRIPT_PATH_MARKERS: tuple[str, ...] = (
    "/session summaries/",
    "/study sessions/",
    "/transcripts/",
    "/transcripciones/",
    "09_memory/sessions/",
    "09_memory/session",
)


def _is_transcript_note(rec: Any) -> bool:
    """Identifica notas de transcripción automática para no confundirlas con proyectos científicos."""
    if isinstance(rec, dict):
        et = str(rec.get("entity_type") or rec.get("type") or "").strip().lower()
        rel = _norm_md_ref(rec.get("rel_path") or "")
        prov = str(rec.get("provenance") or "").strip().lower()
    else:
        et = str(getattr(rec, "entity_type", "") or getattr(rec, "type", "") or "").strip().lower()
        rel = _norm_md_ref(getattr(rec, "rel_path", "") or "")
        prov = str(getattr(rec, "provenance", "") or "").strip().lower()
    if et in _TRANSCRIPT_ENTITY_TYPES:
        return True
    if any(m in f"/{rel}" for m in _TRANSCRIPT_PATH_MARKERS):
        return True
    if "transcripci" in prov or "auto-transcript" in prov:
        return True
    return False


def _is_md_in_verified_set(candidate: str, verified_set: set[str]) -> bool:
    """Verifica existencia documental sin falsos positivos por basenames repetidos (V3 · Sección 7).

    Regla estricta:
    - Si `candidate` contiene una ruta relativa (`/`), SOLO se acepta coincidencia exacta de ruta
      normalizada (`v == norm`) o sufijo exacto de ruta completa (`v.endswith('/' + norm)`).
      Jamás se degrada una ruta completa inexistente a coincidencia por `Overview.md`.
    - Si `candidate` es solo nombre de archivo sin ruta, los nombres genéricos repetitivos
      (`Overview.md`, `index.md`, `Índice.md`, etc.) requieren ruta explícita o identidad canónica.
    """
    norm = _norm_md_ref(candidate)
    if not norm:
        return True
    has_slash = "/" in norm
    base = norm.rsplit("/", 1)[-1]

    if has_slash:
        if norm in verified_set:
            return True
        for v in verified_set:
            if not v.endswith(".md"):
                continue
            if v == norm or v.endswith("/" + norm):
                return True
        return False

    if base in _GENERIC_DOC_BASENAMES:
        return norm in verified_set

    if norm in verified_set:
        return True
    for v in verified_set:
        if not v.endswith(".md"):
            continue
        if v == norm:
            return True
        if v.endswith("/" + norm) or v.endswith(" " + norm) or v.endswith("_" + norm) or v.endswith("-" + norm):
            return True
    return False


def resolve_archive_document_identity(
    candidate: str,
    archive_engine: Any,
    *,
    allow_transcripts: bool = True,
    require_scientific_project: bool = False,
) -> dict[str, Any]:
    """Resuelve identidad documental exacta en Neural Archive con prioridad estricta (V3 · Sección 7):

    1. Identificador canónico (`note_id`).
    2. Ruta relativa completa normalizada (`rel_path == norm`).
    3. Identidad documental comprobada (sin degradar rutas completas a basename).
    4. Resolución de título o nombre de archivo inequívoco (excluyendo nombres genéricos repetidos).
    5. Presentación de alternativas cuando exista ambigüedad.
    """
    raw = str(candidate or "").strip()
    norm = _norm_md_ref(raw)
    if not norm or archive_engine is None:
        return {"status": "not_found", "match": None, "alternatives": [], "reason": "empty_or_no_engine"}
    try:
        idx = getattr(archive_engine, "indexer", None)
        if idx is None:
            return {"status": "not_found", "match": None, "alternatives": [], "reason": "no_indexer"}

        def _eligible(n: Any) -> bool:
            if not allow_transcripts and _is_transcript_note(n):
                return False
            if require_scientific_project:
                et = str(n.get("entity_type") if isinstance(n, dict) else getattr(n, "entity_type", "") or "").lower()
                if _is_transcript_note(n) or et not in {"research-project", "project", "hypothesis", "concept", "milestone"}:
                    return False
            return True

        def _pack(n: Any) -> dict[str, str]:
            if isinstance(n, dict):
                return {
                    "note_id": str(n.get("note_id") or ""),
                    "rel_path": str(n.get("rel_path") or ""),
                    "title": str(n.get("title") or ""),
                    "entity_type": str(n.get("entity_type") or ""),
                }
            return {
                "note_id": str(getattr(n, "note_id", "") or ""),
                "rel_path": str(getattr(n, "rel_path", "") or ""),
                "title": str(getattr(n, "title", "") or ""),
                "entity_type": str(getattr(n, "entity_type", "") or ""),
            }

        # Prioridad 1: identificador canónico exacto (`note_id`)
        if hasattr(idx, "get_note") and "/" not in raw and not norm.endswith(".md"):
            direct = idx.get_note(raw)
            if direct is not None and _eligible(direct):
                return {"status": "verified", "method": "canonical_id", "match": _pack(direct), "alternatives": []}

        # Recolectar índice completo sin sobrescribir ni filtrar rutas válidas
        all_notes: list[Any] = []
        notes_map = getattr(idx, "notes", None) or getattr(idx, "_notes", None)
        if isinstance(notes_map, dict) and notes_map:
            all_notes = list(notes_map.values())
        elif hasattr(idx, "list_notes"):
            all_notes = list(idx.list_notes(include_archived=True, include_templates=False, include_index_boiler=True, limit=2000))

        # Prioridad 2: ruta relativa completa normalizada (si el candidato incluye `/`, jamás degradar a basename)
        has_slash = "/" in norm
        exact_path_matches: list[dict[str, str]] = []
        suffix_path_matches: list[dict[str, str]] = []
        base_matches: list[dict[str, str]] = []
        title_matches: list[dict[str, str]] = []

        base = norm.rsplit("/", 1)[-1]
        norm_no_ext = norm[:-3] if norm.endswith(".md") else norm

        for n in all_notes:
            if not _eligible(n):
                continue
            packed = _pack(n)
            rel = _norm_md_ref(packed["rel_path"])
            title_norm = _norm_md_ref(packed["title"])
            if not rel:
                continue
            if rel == norm:
                exact_path_matches.append(packed)
                continue
            if has_slash:
                if rel.endswith("/" + norm):
                    suffix_path_matches.append(packed)
                continue
            # Candidato sin `/`
            rel_base = rel.rsplit("/", 1)[-1]
            if rel_base == base or (base not in _GENERIC_DOC_BASENAMES and (rel.endswith(" " + base) or rel.endswith("_" + base) or rel.endswith("-" + base))):
                base_matches.append(packed)
            elif title_norm and (title_norm == norm_no_ext):
                title_matches.append(packed)

        if exact_path_matches:
            return {"status": "verified", "method": "exact_rel_path", "match": exact_path_matches[0], "alternatives": []}

        if has_slash:
            if len(suffix_path_matches) == 1:
                return {"status": "verified", "method": "unique_path_suffix", "match": suffix_path_matches[0], "alternatives": []}
            if len(suffix_path_matches) > 1:
                return {"status": "ambiguous", "method": "path_suffix", "match": None, "alternatives": suffix_path_matches[:8]}
            return {"status": "not_found", "method": "exact_rel_path", "match": None, "alternatives": [], "reason": "full_path_not_in_index"}

        # Prioridad 4: basename o título inequívoco (rechazando basenames genéricos repetitivos)
        if base in _GENERIC_DOC_BASENAMES:
            if len(base_matches) == 1:
                return {"status": "verified", "method": "unique_basename", "match": base_matches[0], "alternatives": []}
            return {
                "status": "ambiguous" if len(base_matches) > 1 else "not_found",
                "method": "generic_basename_rejected",
                "match": None,
                "alternatives": base_matches[:8],
            }

        if len(base_matches) == 1:
            return {"status": "verified", "method": "unique_basename", "match": base_matches[0], "alternatives": []}
        if len(base_matches) > 1:
            return {"status": "ambiguous", "method": "basename", "match": None, "alternatives": base_matches[:8]}

        if len(title_matches) == 1:
            return {"status": "verified", "method": "unique_title", "match": title_matches[0], "alternatives": []}
        if len(title_matches) > 1:
            return {"status": "ambiguous", "method": "title", "match": None, "alternatives": title_matches[:8]}

        return {"status": "not_found", "method": "none", "match": None, "alternatives": []}
    except Exception:
        return {"status": "not_found", "method": "error", "match": None, "alternatives": []}


def _exists_in_archive_index(candidate: str, archive_engine: Any) -> bool:
    res = resolve_archive_document_identity(candidate, archive_engine, allow_transcripts=False)
    return res.get("status") == "verified"


def build_execution_evidence_brief(
    user_text: str,
    executed_tool_records: list[dict[str, Any]],
    state: ExecutiveOperationalState | None = None,
) -> dict[str, Any]:
    """Construye el resumen estructurado de evidencias previas a la respuesta (V3 · Sección 10).

    Garantiza que la generación de la respuesta esté condicionada a los 9 campos reales:
    requested, attempted, tool, sent_params, state_changed, state_unchanged,
    frontend_confirmed, pending, failed.
    """
    records = list(executed_tool_records or [])
    entries: list[dict[str, Any]] = []
    failed_entries: list[dict[str, Any]] = []
    succeeded_tools: set[str] = set()

    for rec in records:
        tname = str(rec.get("tool") or rec.get("tool_name") or "")
        ok = bool(rec.get("ok"))
        if ok and tname:
            succeeded_tools.add(tname)

    for idx, rec in enumerate(records, 1):
        tname = str(rec.get("tool") or rec.get("tool_name") or "")
        ok = bool(rec.get("ok"))
        data = rec.get("data") if isinstance(rec.get("data"), dict) else {}
        args = rec.get("args") if isinstance(rec.get("args"), dict) else {}
        confs = rec.get("frontend_confirmations") if isinstance(rec.get("frontend_confirmations"), list) else []
        sipe_brief = (rec.get("sipe") or {}).get("scientific_brief") if isinstance(rec.get("sipe"), dict) else ""
        summary = str(sipe_brief or rec.get("summary") or data.get("error") or "").strip()

        state_changed: list[str] = []
        state_unchanged: list[str] = []
        if data.get("changed_keys"):
            bv = data.get("before_values") or {}
            av = data.get("after_values") or {}
            for k in data["changed_keys"]:
                state_changed.append(f"{k}: {bv.get(k)} -> {av.get(k)}")
            for k in (av or {}):
                if k not in data["changed_keys"]:
                    state_unchanged.append(f"{k}={av.get(k)}")
        elif data.get("note_id") or data.get("rel_path"):
            if ok:
                state_changed.append(f"nota={data.get('rel_path') or data.get('note_id')} (id={data.get('note_id', '')})")
            else:
                state_unchanged.append("ningún documento modificado o abierto")
        elif data.get("aladin_centered") is True:
            state_changed.append(f"aladin centrado en {data.get('target') or data.get('canonical_name')} ({data.get('aladin_ack_detail')})")
        elif data.get("navigation_status") == "coordinates_resolved_only":
            state_unchanged.append("visor Aladin sin confirmación de centrado todavía")

        fe_status: list[str] = []
        for c in confs:
            fe_status.append(f"{c.get('action')}:{'OK' if c.get('ok') else 'FAIL'}({c.get('detail') or ''})")
        if not fe_status and data.get("confirmed") is True:
            fe_status.append(f"obsidian:OK({data.get('active_file') or data.get('rel_path') or ''})")
        elif not fe_status and data.get("aladin_centered") is True:
            fe_status.append(f"aladin:OK({data.get('aladin_ack_detail') or ''})")

        pending_items: list[str] = []
        if data.get("queued") or data.get("queued_for_reconnect"):
            pending_items.append("acción en cola pendiente de confirmación visible")
        if data.get("mast_status") == "loading_background":
            pending_items.append(f"consulta MAST ({data.get('mission', '')}) ejecutándose en segundo plano")

        failed_detail = ""
        recovery_schema: dict[str, Any] = {}
        if not ok:
            failed_detail = str(data.get("error") or rec.get("summary") or "error sin detalle")
            if data.get("valid_keys"):
                recovery_schema["valid_keys"] = data["valid_keys"]
                recovery_schema["allowed_ops"] = data.get("allowed_ops") or []
            if data.get("valid_enums"):
                recovery_schema["valid_enums"] = data["valid_enums"]

        entry = {
            "step": idx,
            "requested": str(user_text or "").strip()[:240],
            "attempted": f"{tname}({json.dumps(args, ensure_ascii=False)[:180]})" if args else tname,
            "tool": tname,
            "sent_params": args,
            "ok": ok,
            "state_changed": state_changed,
            "state_unchanged": state_unchanged,
            "frontend_confirmed": fe_status,
            "pending": pending_items,
            "failed": failed_detail,
            "recovery_schema": recovery_schema,
            "summary": summary,
        }
        entries.append(entry)
        if not ok and tname not in succeeded_tools:
            failed_entries.append(entry)

    # Construir bloque textual estructurado para condicionar directamente a Gemini
    lines = [
        "[REGISTRO ESTRUCTURADO DE EVIDENCIAS REALES DEL TURNO — BASE OBLIGATORIA DE RESPUESTA]:",
        f"- Solicitado: {str(user_text or '').strip()[:240]}",
    ]
    for e in entries:
        status_tag = "VERIFICADO/OK" if e["ok"] else "FALLÓ (ok=False)"
        line = f"  [{e['step']}] {e['tool']} -> {status_tag} | enviado={json.dumps(e['sent_params'], ensure_ascii=False)[:140]}"
        if e["state_changed"]:
            line += f" | cambió={'; '.join(e['state_changed'])}"
        if e["state_unchanged"]:
            line += f" | sin_cambio={'; '.join(e['state_unchanged'][:4])}"
        if e["frontend_confirmed"]:
            line += f" | frontend={'; '.join(e['frontend_confirmed'])}"
        if e["pending"]:
            line += f" | pendiente={'; '.join(e['pending'])}"
        if e["failed"]:
            line += f" | ERROR={e['failed']}"
        if e["recovery_schema"]:
            line += f" | esquema_válido_para_recuperar={json.dumps(e['recovery_schema'], ensure_ascii=False)[:260]}"
        if e["summary"]:
            line += f" | detalle={e['summary'][:220]}"
        lines.append(line)

    if state is not None and state.canonical_lab_artifact:
        ca = state.canonical_lab_artifact
        lines.append(
            f"- Estado actual verificado del Laboratorio: id={ca.get('artifact_id')} rev={ca.get('revision')} "
            f"visible={ca.get('visibility')} params={json.dumps(ca.get('parameters') or {}, ensure_ascii=False)[:220]}"
        )

    return {
        "requested": str(user_text or "").strip(),
        "entries": entries,
        "has_unrecovered_failure": bool(failed_entries),
        "failed_entries": failed_entries,
        "prompt_block": "\n".join(lines),
    }


def verify_executive_claims(
    response_text: str,
    executed_tool_records: list[dict[str, Any]],
    state: ExecutiveOperationalState | None = None,
    *,
    user_text: str = "",
    archive_engine: Any = None,
) -> dict[str, Any]:
    """Verifica estructuralmente que la respuesta no afirme acciones ni documentos sin evidencia real (Secciones 1.2, 1.5, 5 y 12).

    Reglas:
    - El éxito de una herramienta diferente NO valida otra acción solicitada/afirmada.
    - Un simple `ok=True` sin verificación específica NO valida visibilidad, filtrado ni correspondencia científica.
    - Una acción `queued` o `sent` NO puede afirmarse como `abierta` / `visible` / `completada`.
    - Una cronología global sin filtro NO valida haber filtrado la línea de tiempo por proyecto.
    - Una consulta astronómica sustituida (p. ej. SPHEREx en lugar de Spitzer) NO valida observaciones de Spitzer.
    - Una simulación calculada sin confirmación visual NO valida que ya esté visible en pantalla.
    - Archivos `.md` con espacios/Unicode se resuelven contra rutas canónicas, sufijos verificados y el índice de bóveda.
    """
    txt = str(response_text or "").strip()
    violations: list[dict[str, Any]] = []
    records = list(executed_tool_records or [])

    verified_tools: set[str] = set()
    queued_tools: set[str] = set()
    failed_tools: set[str] = set()
    failed_tool_reasons: dict[str, str] = {}
    executed_any: set[str] = set()
    turn_verified_files: set[str] = set()
    verified_filtered_timeline = False
    unfiltered_timeline_opened = False
    verified_sim_rendered = False
    computed_sim_only = False
    verified_astro_missions: set[str] = set()
    substituted_astro_missions: list[str] = []

    def _add_verified_path(raw_val: Any) -> None:
        v = str(raw_val or "").strip()
        if not v:
            return
        nv = _norm_md_ref(v)
        turn_verified_files.add(nv)
        if "/" in nv:
            b = nv.rsplit("/", 1)[-1]
            # Nunca registrar basenames genéricos repetitivos (`overview.md`, `index.md`) como comodines globales
            if b not in _GENERIC_DOC_BASENAMES:
                turn_verified_files.add(b)

    for rec in records:
        tname = str(rec.get("tool") or rec.get("tool_name") or "")
        if not tname:
            continue
        executed_any.add(tname)
        data = rec.get("data") if isinstance(rec.get("data"), dict) else {}
        is_ok = bool(rec.get("ok"))
        is_queued = bool(data.get("queued_for_reconnect") or data.get("queued"))
        confs = rec.get("frontend_confirmations") if isinstance(rec.get("frontend_confirmations"), list) else []
        fe_ok = bool(confs) and all(bool(c.get("ok")) for c in confs)

        if tname in {"archive.open_note", "archive.focus_node", "archive.open_view"}:
            is_ver = is_ok and bool(data.get("confirmed", False))
            if tname == "archive.open_view" and str(data.get("view_id") or "") == "timeline":
                flt = data.get("filter") or (data.get("scene") or {}).get("timeline_filter") if isinstance(data.get("scene"), dict) else data.get("filter")
                if is_ver and (data.get("filter_applied") or (isinstance(flt, dict) and any(flt.get(k) for k in ("project_id", "note_id", "domain", "entity_type")))):
                    verified_filtered_timeline = True
                elif is_ver:
                    unfiltered_timeline_opened = True
        elif tname == "archive.get_timeline":
            flt = data.get("filter") if isinstance(data.get("filter"), dict) else {}
            is_ver = is_ok
            if is_ok and any(flt.get(k) for k in ("project_id", "note_id", "domain", "entity_type")):
                verified_filtered_timeline = True
            elif is_ok:
                unfiltered_timeline_opened = True
        elif tname in {"archive.create_note", "archive.create_research_line", "archive.update_note"}:
            is_ver = is_ok and bool(data.get("note_id") or data.get("project_id") or data.get("rel_path") or data.get("overview_path"))
        elif tname in {"os.launch_app", "os.control_window", "os.arrange_side_by_side"}:
            is_ver = is_ok and bool(data.get("window_verified", data.get("verified", True)))
        elif tname.startswith(("simulation.", "sci3d.", "scene.", "math_studio.", "calculus.", "cad.")) or tname == "runtime.execute_scientific_model":
            rendered = fe_ok if rec.get("frontend_confirmations") else bool(data.get("rendered") or data.get("confirmed") or data.get("visible"))
            is_ver = is_ok and rendered
            if is_ver:
                verified_sim_rendered = True
            elif is_ok:
                computed_sim_only = True
        elif tname.startswith("astro."):
            substituted = bool(data.get("substituted"))
            mission = str(data.get("mission") or data.get("collection") or "").strip().lower()
            is_ver = is_ok and not substituted
            if is_ver and mission:
                verified_astro_missions.add(mission)
            if substituted:
                substituted_astro_missions.append(mission or "unknown")
        else:
            is_ver = is_ok and bool(data.get("verified", tname in {"archive.search", "archive.list_notes", "archive.read_note", "archive.get_active_note", "os.search_files", "os.open_document", "os.read_file", "os.create_file"}))

        if is_ver:
            verified_tools.add(tname)
            failed_tools.discard(tname)
        elif is_queued:
            queued_tools.add(tname)
        elif not is_ok:
            failed_tools.add(tname)
            err_txt = str(data.get("error") or rec.get("summary") or "error de ejecución").strip()
            failed_tool_reasons[tname] = err_txt

        if is_ok:
            for key in ("rel_path", "overview_path", "active_file", "path", "file_path", "note_path", "target_path", "name", "title"):
                _add_verified_path(data.get(key))
            for lst_key in ("results", "notes", "files", "related", "options", "created_files", "files_created", "artifacts"):
                lst = data.get(lst_key)
                if isinstance(lst, list):
                    for item in lst:
                        if isinstance(item, str):
                            _add_verified_path(item)
                        elif isinstance(item, dict):
                            for k in ("rel_path", "path", "name", "title"):
                                _add_verified_path(item.get(k))

    # 1. Comprobar afirmaciones ejecutivas por categoría vs herramientas verificadas EXACTAS
    for cat, pat, allowed_tools in _CLAIM_CATEGORIES:
        if not pat.search(txt):
            continue
        if cat == "filter_timeline":
            if not verified_filtered_timeline:
                if unfiltered_timeline_opened:
                    violations.append({
                        "kind": "unfiltered_claimed_as_filtered",
                        "category": cat,
                        "detail": "La línea de tiempo abierta es global y no está filtrada sobre el proyecto solicitado.",
                    })
                else:
                    violations.append({
                        "kind": "unverified_executive_claim",
                        "category": cat,
                        "detail": "Se afirmó haber filtrado la línea de tiempo sin evidencia verificada de filtro aplicado.",
                    })
            continue

        if cat == "configure_or_render_simulation":
            if not (verified_tools & allowed_tools) and not verified_sim_rendered:
                if computed_sim_only:
                    violations.append({
                        "kind": "computed_claimed_as_visible",
                        "category": cat,
                        "detail": "El cálculo existe pero no hubo confirmación visual/renderizado en el laboratorio.",
                    })
                else:
                    violations.append({
                        "kind": "unverified_executive_claim",
                        "category": cat,
                        "detail": f"Afirmación de '{cat}' sin ejecución ni confirmación real de simulación.",
                    })
            continue

        if cat == "astronomy_query":
            if not (verified_tools & allowed_tools):
                violations.append({
                    "kind": "unverified_executive_claim",
                    "category": cat,
                    "detail": "Afirmación de localización o consulta de observaciones astronómicas sin evidencia astro.* verificada.",
                })
                continue
            # Verificar correspondencia de misión/instrumento (p. ej. Spitzer vs SPHEREx)
            for mm in _ASTRO_MISSION_CLAIM_RE.finditer(txt):
                claimed_m = mm.group(1).strip().lower()
                if verified_astro_missions and not any(claimed_m in vm or vm in claimed_m for vm in verified_astro_missions):
                    violations.append({
                        "kind": "mission_substitution_violation",
                        "category": cat,
                        "detail": f"Se afirmaron datos de '{claimed_m}' pero las evidencias verificadas corresponden a {sorted(verified_astro_missions)}.",
                    })
            if substituted_astro_missions:
                violations.append({
                    "kind": "mission_substitution_violation",
                    "category": cat,
                    "detail": f"La consulta astronómica usó una sustitución no autorizada ({substituted_astro_missions}).",
                })
            continue

        if not (verified_tools & allowed_tools):
            failed_match = failed_tools & allowed_tools
            if failed_match:
                first_ft = sorted(failed_match)[0]
                violations.append({
                    "kind": "failed_tool_claimed_as_success",
                    "category": cat,
                    "tool": first_ft,
                    "detail": (
                        f"La herramienta '{first_ft}' falló ({failed_tool_reasons.get(first_ft, 'ok=False')}), "
                        f"pero la respuesta afirmó '{cat}' como ejecutado o en apertura."
                    ),
                })
            elif queued_tools & allowed_tools:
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
    if not executed_any and len(txt) < 700 and _EXECUTIVE_PROMISE_RE.search(txt):
        # No bloquear explicaciones largas con desarrollo matemático real si no hay promesa ejecutiva pura
        has_real_math_dev = bool(re.search(r"(?:\\frac|\\int|\\sum|=\s*[^=\n]{4,}\n)", txt))
        if not has_real_math_dev:
            violations.append({
                "kind": "empty_executive_promise",
                "category": "promise_only",
                "detail": "Respuesta limitada a prometer una acción sin ejecutar herramientas.",
            })

    # 3. Comprobar archivos .md mencionados (con soporte completo para espacios, acentos, Unicode y rutas — Sección 1.2)
    state_known_files: set[str] = set()
    if state is not None:
        for k, v in state.verified_entities.items():
            nk = _norm_md_ref(k)
            if nk and nk not in _GENERIC_DOC_BASENAMES:
                state_known_files.add(nk)
            if isinstance(v, dict):
                for fk in ("rel_path", "path", "title"):
                    fv = str(v.get(fk) or "").strip()
                    if fv:
                        nfv = _norm_md_ref(fv)
                        state_known_files.add(nfv)
                        if "/" in nfv:
                            b = nfv.rsplit("/", 1)[-1]
                            if b not in _GENERIC_DOC_BASENAMES:
                                state_known_files.add(b)
        for art in state.artifacts:
            ap = str(art.get("path") or "").strip()
            if ap:
                nap = _norm_md_ref(ap)
                state_known_files.add(nap)
                if "/" in nap:
                    b = nap.rsplit("/", 1)[-1]
                    if b not in _GENERIC_DOC_BASENAMES:
                        state_known_files.add(b)

    user_mentioned_md = {_norm_md_ref(x) for x in _extract_mentioned_md_files(user_text or "")}
    all_verified_md = turn_verified_files | state_known_files | user_mentioned_md

    for fname in _extract_mentioned_md_files(txt):
        if _is_md_in_verified_set(fname, all_verified_md):
            continue
        if _exists_in_archive_index(fname, archive_engine):
            continue
        violations.append({
            "kind": "unverified_document_invention",
            "category": "document_integrity",
            "filename": fname,
            "detail": f"Se mencionó el archivo '{fname}' sin evidencia en la bóveda ni en herramientas ejecutadas.",
        })

    if not violations:
        return {"ok": True, "violations": [], "corrected_text": txt, "needs_recovery": False, "recovery_hint": ""}

    # Determinar sugerencia de recuperación operativa antes de disculpa genérica
    v_kinds = {v["kind"] for v in violations}
    v_cats = {v["category"] for v in violations}
    recovery_hint = ""
    if "filter_timeline" in v_cats:
        recovery_hint = "execute_filtered_timeline"
    elif "configure_or_render_simulation" in v_cats:
        recovery_hint = "execute_and_render_simulation"
    elif "astronomy_query" in v_cats:
        recovery_hint = "execute_astronomy_query"
    elif "empty_executive_promise" in v_kinds:
        recovery_hint = "execute_promised_action"

    # Construir texto honesto basado exclusivamente en las evidencias reales del turno
    real_summaries = [str(r.get("summary") or "").strip() for r in records if str(r.get("summary") or "").strip()]
    if "failed_tool_claimed_as_success" in v_kinds:
        failed_descs = [
            f"{t}: {failed_tool_reasons.get(t, 'error sin detalle')}"
            for t in sorted(failed_tools)
        ]
        corrected = (
            "No pude completar esa operación porque la herramienta devolvió error "
            f"({'; '.join(failed_descs[:2])}). No se confirmó ningún cambio ni apertura."
        )
    elif "unfiltered_claimed_as_filtered" in v_kinds:
        corrected = (
            "La línea de tiempo abierta en Ophanim corresponde actualmente a toda la bóveda y todavía no tiene "
            "aplicado el filtro exclusivo sobre ese proyecto."
        )
    elif "computed_claimed_as_visible" in v_kinds:
        corrected = (
            "Calculé el modelo numérico, pero todavía no se confirmó su renderizado visible en el laboratorio. "
            "Puedo volver a cargarlo en pantalla o revisar el estado del visor."
        )
    elif "mission_substitution_violation" in v_kinds:
        corrected = (
            "No puedo confirmar observaciones directas de esa misión porque la consulta no devolvió productos "
            "verificados de ese instrumento; no sustituiré los resultados por otro catálogo sin tu autorización."
        )
    elif real_summaries:
        corrected = " ".join(dict.fromkeys(real_summaries))
    elif "unverified_document_invention" in v_kinds:
        corrected = (
            "No puedo confirmar la existencia ni la apertura de ese documento porque no aparece verificado "
            "en Neural Archive ni se ejecutó una apertura confirmada en este turno. "
            "Si quieres, busco las notas reales disponibles en tu bóveda."
        )
    elif "queued_claimed_as_completed" in v_kinds:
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
        "needs_recovery": not bool(executed_any) or bool(recovery_hint),
        "recovery_hint": recovery_hint,
    }
