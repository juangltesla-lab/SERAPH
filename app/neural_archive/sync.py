"""Sincronización bidireccional orientada a eventos, autenticación local y vigilancia incremental.

Implementa la arquitectura reactiva de la Sección 11:
- Eventos canónicos estructurados con `event_id`, `seq`, `type`, `entity_id`, `source`, `ts_utc`, `revision`, `correlation_id`.
- Deduplicación e idempotencia anti-bucle entre Obsidian, watcher de archivos y SERAPH Runtime.
- Buffer circular de reconciliación (`replay_since`) tras desconexiones temporales.
- Estado vivo de contexto del workspace (`workspace.context.changed`) compartido con SERAPH.
- Token local persistente en `state_dir/archive_token.key` (solo loopback).
"""
from __future__ import annotations

import asyncio
import os
import secrets
import threading
import time
import uuid
from collections import deque
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable

CANONICAL_EVENT_TYPES: frozenset[str] = frozenset(
    {
        "note.created",
        "note.updated",
        "note.deleted",
        "note.renamed",
        "note.moved",
        "entity.created",
        "entity.updated",
        "entity.linked",
        "entity.unlinked",
        "project.updated",
        "milestone.created",
        "milestone.updated",
        "milestone.validated",
        "milestone.reopened",
        "session.recorded",
        "contradiction.registered",
        "search.started",
        "search.completed",
        "index.updated",
        "graph.updated",
        "workspace.context.changed",
        "workspace.focus_requested",
        "seraph.connected",
        "seraph.disconnected",
        "operation.completed",
        "operation.failed",
        # Integración documental real con Obsidian y confirmaciones correlacionadas (Sección 6)
        "note.open_requested",
        "note.open_confirmed",
        "note.open_failed",
        "active_note.requested",
        "active_note.reported",
        # Compatibilidad con comandos de vista
        "open_view",
    }
)


class LocalArchiveAuth:
    """Autenticación local para la API y WebSocket de Neural Archive (solo loopback 127.0.0.1)."""

    def __init__(self, state_dir: Path):
        self.state_dir = Path(state_dir)
        self.state_dir.mkdir(parents=True, exist_ok=True)
        self.token_path = self.state_dir / "archive_token.key"
        self._token = self._load_or_create_token()

    def _load_or_create_token(self) -> str:
        env_tok = os.getenv("SERAPH_ARCHIVE_TOKEN", "").strip()
        if env_tok and len(env_tok) >= 16:
            return env_tok
        if self.token_path.is_file():
            existing = self.token_path.read_text(encoding="utf-8").strip()
            if len(existing) >= 16:
                return existing
        tok = secrets.token_urlsafe(32)
        self.token_path.write_text(tok + "\n", encoding="utf-8")
        try:
            os.chmod(self.token_path, 0o600)
        except OSError:
            pass
        return tok

    @property
    def token(self) -> str:
        return self._token

    def verify(self, candidate: str | None) -> bool:
        if not candidate:
            return False
        raw = str(candidate).strip()
        if raw.lower().startswith("bearer "):
            raw = raw[7:].strip()
        return secrets.compare_digest(raw, self._token)


class ArchiveEventBus:
    """Hub de eventos asíncronos con deduplicación anti-bucle, replay y contexto de workspace."""

    def __init__(self, *, history_size: int = 250, dedup_ttl_s: float = 2.5) -> None:
        self._lock = threading.RLock()
        self._subscribers: set[tuple[asyncio.AbstractEventLoop, asyncio.Queue[dict[str, Any]]]] = set()
        self._obsidian_clients: int = 0
        self._pending_commands: list[dict[str, Any]] = []
        self._event_seq: int = 0
        self._history: deque[dict[str, Any]] = deque(maxlen=max(50, int(history_size)))
        self._dedup_ttl_s = max(0.2, float(dedup_ttl_s))
        self._dedup_seen: dict[str, float] = {}
        self._last_sync_utc: str = datetime.now(timezone.utc).isoformat()
        self._workspace_context: dict[str, Any] = {
            "mode": "ophanim",
            "selected_id": None,
            "selected_title": "",
            "selected_rel_path": "",
            "domain_filter": "all",
            "project_id": "project-phi",
            "quality": "balanced",
            "updated_utc": "",
            "client": "none",
            "active_file": "",
            "active_leaf": "",
            "active_note_id": "",
            "active_file_visible": False,
            "active_file_updated_utc": "",
        }

    def subscribe(self, loop: asyncio.AbstractEventLoop, *, is_obsidian: bool = False) -> asyncio.Queue[dict[str, Any]]:
        q: asyncio.Queue[dict[str, Any]] = asyncio.Queue(maxsize=256)
        with self._lock:
            self._subscribers.add((loop, q))
            if is_obsidian:
                self._obsidian_clients += 1
        return q

    def unsubscribe(self, loop: asyncio.AbstractEventLoop, q: asyncio.Queue[dict[str, Any]], *, is_obsidian: bool = False) -> None:
        with self._lock:
            self._subscribers.discard((loop, q))
            if is_obsidian:
                self._obsidian_clients = max(0, self._obsidian_clients - 1)

    @property
    def obsidian_connected(self) -> bool:
        with self._lock:
            return self._obsidian_clients > 0

    @property
    def current_seq(self) -> int:
        with self._lock:
            return self._event_seq

    @property
    def last_sync_utc(self) -> str:
        with self._lock:
            return self._last_sync_utc

    def mark_synced(self) -> str:
        ts = datetime.now(timezone.utc).isoformat()
        with self._lock:
            self._last_sync_utc = ts
        return ts

    def _prune_dedup_locked(self, now: float) -> None:
        expired = [k for k, t in self._dedup_seen.items() if now - t > self._dedup_ttl_s]
        for k in expired:
            self._dedup_seen.pop(k, None)

    def publish(
        self,
        event_type: str,
        payload: dict[str, Any] | None = None,
        *,
        entity_id: str = "",
        source: str = "engine",
        revision: str = "",
        correlation_id: str = "",
        event_id: str = "",
        dedup_key: str = "",
        queue_if_offline: bool = False,
    ) -> dict[str, Any]:
        now = time.monotonic()
        now_wall = time.time()
        now_utc = datetime.now(timezone.utc).isoformat()
        pl = dict(payload or {})
        eid = str(entity_id or pl.get("note_id") or pl.get("milestone_id") or pl.get("project_id") or pl.get("session_id") or "")
        rev = str(revision or pl.get("revision") or "")
        ev_id = str(event_id or f"evt-{uuid.uuid4().hex[:12]}")

        with self._lock:
            self._prune_dedup_locked(now)
            dkey = dedup_key or (f"{event_type}:{eid}:{rev}" if (eid and rev) else "")
            if ev_id in self._dedup_seen or (dkey and dkey in self._dedup_seen):
                return {
                    "event_id": ev_id,
                    "seq": self._event_seq,
                    "type": event_type,
                    "entity_id": eid,
                    "source": source,
                    "ts": round(now_wall, 3),
                    "ts_utc": now_utc,
                    "revision": rev,
                    "correlation_id": correlation_id,
                    "payload": pl,
                    "deduplicated": True,
                }
            self._dedup_seen[ev_id] = now
            if dkey:
                self._dedup_seen[dkey] = now

            self._event_seq += 1
            msg: dict[str, Any] = {
                "event_id": ev_id,
                "seq": self._event_seq,
                "type": event_type,
                "entity_id": eid,
                "source": source,
                "ts": round(now_wall, 3),
                "ts_utc": now_utc,
                "revision": rev,
                "correlation_id": correlation_id,
                "payload": pl,
            }
            self._history.append(msg)
            if queue_if_offline and self._obsidian_clients == 0:
                self._pending_commands.append(msg)
                if len(self._pending_commands) > 48:
                    self._pending_commands = self._pending_commands[-48:]
            subs = list(self._subscribers)

        for loop, q in subs:
            try:
                if not loop.is_closed():
                    loop.call_soon_threadsafe(_put_nowait_drop_oldest, q, msg)
            except RuntimeError:
                pass
        return msg

    def replay_since(self, since_seq: int = 0, *, limit: int = 80) -> list[dict[str, Any]]:
        with self._lock:
            items = [e for e in self._history if int(e.get("seq") or 0) > int(since_seq)]
            return items[-max(1, min(200, int(limit))) :]

    def drain_pending_commands(self) -> list[dict[str, Any]]:
        with self._lock:
            out = list(self._pending_commands)
            self._pending_commands.clear()
            return out

    def get_workspace_context(self) -> dict[str, Any]:
        with self._lock:
            return dict(self._workspace_context)

    def update_workspace_context(self, patch: dict[str, Any], *, source: str = "obsidian", correlation_id: str = "") -> dict[str, Any]:
        with self._lock:
            for key in (
                "mode", "selected_id", "selected_title", "selected_rel_path",
                "domain_filter", "timeline_filter", "timeline_count", "project_id", "quality", "client",
                "active_file", "active_leaf", "active_note_id", "active_file_visible",
            ):
                if key in patch:
                    self._workspace_context[key] = patch[key]
            if "active_file" in patch:
                self._workspace_context["active_file_updated_utc"] = datetime.now(timezone.utc).isoformat()
            self._workspace_context["updated_utc"] = datetime.now(timezone.utc).isoformat()
            snap = dict(self._workspace_context)
            scene = patch.get("scene")
            if isinstance(scene, dict):
                snap["scene"] = {k: scene[k] for k in ("visible", "running", "context_lost", "frame_age_ms", "fps")
                                 if type(scene.get(k)) in (bool, int)}
            # Solo para este evento. Una selección posterior no debe confirmar una orden antigua.
            if isinstance(patch.get("focus_seq"), int):
                snap["focus_seq"] = patch["focus_seq"]
                if patch.get("focus_state") in ("selected", "rendered"):
                    snap["focus_state"] = patch["focus_state"]
            if isinstance(patch.get("view_seq"), int):
                snap["view_seq"] = patch["view_seq"]
        self.publish(
            "workspace.context.changed",
            snap,
            entity_id=str(snap.get("selected_id") or snap.get("project_id") or ""),
            source=source,
            correlation_id=correlation_id,
        )
        return snap

    def record_note_open_ack(self, ack: dict[str, Any], *, source: str = "obsidian") -> dict[str, Any]:
        """Registra una confirmación correlacionada de apertura de documento Markdown en Obsidian (Sección 6)."""
        ok = bool(ack.get("ok", not bool(ack.get("error"))))
        payload = {
            "request_id": str(ack.get("request_id") or ""),
            "action_id": str(ack.get("action_id") or ""),
            "vault_id": str(ack.get("vault_id") or ""),
            "note_id": str(ack.get("note_id") or ""),
            "rel_path": str(ack.get("rel_path") or "").replace("\\", "/"),
            "active_file": str(ack.get("active_file") or "").replace("\\", "/"),
            "active_leaf": str(ack.get("active_leaf") or ""),
            "visible": bool(ack.get("visible", False)),
            "timestamp": str(ack.get("timestamp") or datetime.now(timezone.utc).isoformat()),
            "error": str(ack.get("error") or ""),
            "ok": ok,
        }
        if ok and payload["active_file"]:
            with self._lock:
                self._workspace_context["active_file"] = payload["active_file"]
                self._workspace_context["active_leaf"] = payload["active_leaf"]
                self._workspace_context["active_note_id"] = payload["note_id"]
                self._workspace_context["active_file_visible"] = payload["visible"]
                self._workspace_context["active_file_updated_utc"] = payload["timestamp"]
        ev_type = "note.open_confirmed" if ok else "note.open_failed"
        return self.publish(
            ev_type,
            payload,
            entity_id=payload["note_id"] or payload["rel_path"],
            source=source,
            correlation_id=payload["request_id"],
        )

    def record_active_note_report(self, report: dict[str, Any], *, source: str = "obsidian") -> dict[str, Any]:
        """Registra el documento Markdown activo real reportado por la API de Obsidian."""
        payload = {
            "request_id": str(report.get("request_id") or ""),
            "vault_id": str(report.get("vault_id") or ""),
            "active_file": str(report.get("active_file") or "").replace("\\", "/"),
            "active_leaf": str(report.get("active_leaf") or ""),
            "note_id": str(report.get("note_id") or ""),
            "visible": bool(report.get("visible", False)),
            "timestamp": str(report.get("timestamp") or datetime.now(timezone.utc).isoformat()),
            "error": str(report.get("error") or ""),
        }
        with self._lock:
            self._workspace_context["active_file"] = payload["active_file"]
            self._workspace_context["active_leaf"] = payload["active_leaf"]
            if payload["note_id"]:
                self._workspace_context["active_note_id"] = payload["note_id"]
            self._workspace_context["active_file_visible"] = payload["visible"]
            self._workspace_context["active_file_updated_utc"] = payload["timestamp"]
        return self.publish(
            "active_note.reported",
            payload,
            entity_id=payload["note_id"] or payload["active_file"],
            source=source,
            correlation_id=payload["request_id"],
        )


def _put_nowait_drop_oldest(q: asyncio.Queue[dict[str, Any]], item: dict[str, Any]) -> None:
    if q.full():
        try:
            q.get_nowait()
        except asyncio.QueueEmpty:
            pass
    try:
        q.put_nowait(item)
    except asyncio.QueueFull:
        pass


class VaultPollingWatcher:
    """Vigilante incremental liviano de cambios manuales en la bóveda (sub-segundo, baja CPU)."""

    def __init__(
        self,
        sync_fn: Callable[[], dict[str, Any]],
        on_change: Callable[[dict[str, Any]], None],
        *,
        interval_s: float = 0.6,
    ):
        self._sync_fn = sync_fn
        self._on_change = on_change
        self.interval_s = max(0.3, float(interval_s))
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None

    @property
    def is_running(self) -> bool:
        return self._thread is not None and self._thread.is_alive()

    def start(self) -> None:
        if self._thread is not None and self._thread.is_alive():
            return
        self._stop.clear()
        self._thread = threading.Thread(target=self._run, name="seraph-archive-watcher", daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self._stop.set()
        if self._thread is not None and self._thread.is_alive():
            self._thread.join(timeout=3.0)

    def _run(self) -> None:
        delay = self.interval_s
        while not self._stop.is_set():
            try:
                res = self._sync_fn()
                if res.get("added") or res.get("updated") or res.get("deleted"):
                    delay = self.interval_s
                    self._on_change(res)
                else:
                    delay = min(max(self.interval_s, 2.5), delay * 1.5)
            except Exception:
                pass
            self._stop.wait(delay)
