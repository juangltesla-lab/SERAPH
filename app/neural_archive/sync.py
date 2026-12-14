"""Sincronización bidireccional local, autenticación por token y vigilancia incremental de la bóveda.

Características (Sección 12 y 15):
- Funciona en Windows, Linux y Raspberry Pi (cero dependencias obligatorias de sistema operativo).
- Token local persistente generado criptográficamente en `state_dir/archive_token.key` (nunca en Git ni en notas).
- Vigilante incremental liviano (detecta ediciones manuales en Obsidian con baja CPU) y difunde eventos
  por WebSocket local a todos los clientes conectados (plugin Obsidian Ophanim + frontend SERAPH).
- Si Obsidian está cerrado, SERAPH sigue operando sobre los archivos. Si SERAPH está apagado,
  Obsidian sigue funcionando de forma autónoma.
"""
from __future__ import annotations

import asyncio
import os
import secrets
import threading
import time
from pathlib import Path
from typing import Any, Callable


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
    """Hub de eventos asíncronos + cola de comandos pendientes hacia el plugin Obsidian Ophanim."""

    def __init__(self) -> None:
        self._lock = threading.RLock()
        self._subscribers: set[tuple[asyncio.AbstractEventLoop, asyncio.Queue[dict[str, Any]]]] = set()
        self._obsidian_clients: int = 0
        self._pending_commands: list[dict[str, Any]] = []
        self._event_seq: int = 0

    def subscribe(self, loop: asyncio.AbstractEventLoop, *, is_obsidian: bool = False) -> asyncio.Queue[dict[str, Any]]:
        q: asyncio.Queue[dict[str, Any]] = asyncio.Queue(maxsize=128)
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

    def publish(self, event_type: str, payload: dict[str, Any] | None = None, *, queue_if_offline: bool = False) -> dict[str, Any]:
        with self._lock:
            self._event_seq += 1
            msg = {
                "seq": self._event_seq,
                "type": event_type,
                "ts": round(time.time(), 3),
                "payload": dict(payload or {}),
            }
            if queue_if_offline and self._obsidian_clients == 0:
                self._pending_commands.append(msg)
                if len(self._pending_commands) > 32:
                    self._pending_commands = self._pending_commands[-32:]
            subs = list(self._subscribers)

        for loop, q in subs:
            try:
                if not loop.is_closed():
                    loop.call_soon_threadsafe(_put_nowait_drop_oldest, q, msg)
            except RuntimeError:
                pass
        return msg

    def drain_pending_commands(self) -> list[dict[str, Any]]:
        with self._lock:
            out = list(self._pending_commands)
            self._pending_commands.clear()
            return out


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
    """Vigilante incremental liviano de cambios manuales en la bóveda (sin bloquear el hilo principal)."""

    def __init__(
        self,
        sync_fn: Callable[[], dict[str, Any]],
        on_change: Callable[[dict[str, Any]], None],
        *,
        interval_s: float = 2.0,
    ):
        self._sync_fn = sync_fn
        self._on_change = on_change
        self.interval_s = max(0.5, float(interval_s))
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None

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
        while not self._stop.is_set():
            try:
                res = self._sync_fn()
                if res.get("added") or res.get("updated") or res.get("deleted"):
                    self._on_change(res)
            except Exception:
                pass
            self._stop.wait(self.interval_s)
