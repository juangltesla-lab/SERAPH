"""Motor de acontecimientos e iniciativa autónoma contextual (Secciones 6, 7 y 8).

- Funciona 100% localmente sin depender de Gemini ni de internet.
- Respeta prioridades, intervalos mínimos entre intervenciones proactivas, horarios de silencio
  y espera cuando el usuario está en medio de un turno activo para eventos no urgentes.
- Soporta orígenes: reloj, agenda, recordatorios, memoria, cámara, micrófono, gestos,
  simulaciones, diagnóstico técnico y estado energético.
"""
from __future__ import annotations

import asyncio
import time
from collections import deque
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any, Awaitable, Callable
from uuid import uuid4


@dataclass
class SeraphEvent:
    source: str       # clock | agenda | reminder | memory | camera | microphone | gesture | simulation | diagnostics | power
    kind: str         # timer_fired | reminder_due | agenda_due | gesture_detected | contextual_prompt | system_alert
    title: str
    message: str
    priority: str = "normal"  # low | normal | high | urgent
    speak: bool = True
    payload: dict[str, Any] = field(default_factory=dict)
    id: str = field(default_factory=lambda: uuid4().hex[:10])
    created_at: str = field(default_factory=lambda: datetime.now(timezone.utc).isoformat())

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "source": self.source,
            "kind": self.kind,
            "title": self.title,
            "message": self.message,
            "priority": self.priority,
            "speak": self.speak,
            "payload": self.payload,
            "created_at": self.created_at,
        }


class EventEngine:
    """Bus asíncrono ligero de bajo consumo (compatible con Raspberry Pi 5)."""

    def __init__(self, temporal_service, profile):
        self.temporal = temporal_service
        self.profile = profile
        self._sessions: set[Any] = set()
        self._pending_non_urgent: deque[SeraphEvent] = deque(maxlen=25)
        self._recent_events: deque[dict] = deque(maxlen=50)
        self._last_proactive_mono: float = 0.0
        self._task: asyncio.Task | None = None
        self._running: bool = False

    def register_session(self, session):
        self._sessions.add(session)

    def unregister_session(self, session):
        self._sessions.discard(session)

    def _is_quiet_hours(self, p_cfg: dict) -> bool:
        now_h = self.temporal.now_dt().hour
        start = int(p_cfg.get("quiet_hours_start", 23))
        end = int(p_cfg.get("quiet_hours_end", 7))
        if start == end:
            return False
        if start < end:
            return start <= now_h < end
        return now_h >= start or now_h < end

    def should_initiate(self, event: SeraphEvent, *, any_busy: bool = False) -> tuple[bool, str]:
        """Evalúa si un acontecimiento justifica iniciar una interacción ahora, diferirlo o descartarlo."""
        p_cfg = self.profile.read_personality_config()
        # Temporizadores, recordatorios vencidos y gestos de interrupción siempre tienen prioridad inmediata
        if event.priority in {"urgent", "high"} or event.kind in {"timer_fired", "reminder_due", "gesture_detected"}:
            return True, "immediate_priority"
        if float(p_cfg.get("initiative", 0.55)) < 0.1:
            return False, "initiative_disabled"
        if self._is_quiet_hours(p_cfg):
            return False, "quiet_hours"
        if any_busy:
            return False, "deferred_user_busy"
        min_interval = int(p_cfg.get("min_initiative_interval_s", 120))
        if self._last_proactive_mono and (time.monotonic() - self._last_proactive_mono) < min_interval:
            return False, "min_interval_cooldown"
        return True, "ok"

    async def emit(self, event: SeraphEvent) -> dict[str, Any]:
        """Despacha un acontecimiento hacia las sesiones activas o lo difiere si el usuario está ocupado."""
        any_busy = any(getattr(s, "job", None) is not None and not s.job.done() for s in list(self._sessions))
        allowed, reason = self.should_initiate(event, any_busy=any_busy)
        record_entry = {**event.to_dict(), "dispatched": allowed, "reason": reason}
        self._recent_events.append(record_entry)

        if not allowed:
            if reason == "deferred_user_busy":
                self._pending_non_urgent.append(event)
            return record_entry

        self._last_proactive_mono = time.monotonic()
        for session in list(self._sessions):
            try:
                await session.handle_proactive_event(event)
            except Exception:
                pass
        return record_entry

    async def flush_deferred_if_idle(self):
        if not self._pending_non_urgent or not self._sessions:
            return
        any_busy = any(getattr(s, "job", None) is not None and not s.job.done() for s in list(self._sessions))
        if any_busy:
            return
        ev = self._pending_non_urgent.popleft()
        await self.emit(ev)

    async def tick_once(self) -> list[dict[str, Any]]:
        """Una iteración del planificador local: detecta eventos vencidos en SQLite sin llamadas externas."""
        fired_records = []
        due = self.temporal.poll_due_events()
        for ev in due:
            p_cfg = self.profile.read_personality_config()
            addr = {"jefe": "Jefe", "senor_juan": "Señor Juan", "juan": "Juan", "parce": "Parce"}.get(
                str(p_cfg.get("address_style", "jefe")), "Jefe"
            )
            if ev["kind"] == "timer":
                msg = f"{addr}, se completó tu temporizador: {ev['description']}."
                kind = "timer_fired"
                prio = "high"
            elif ev["kind"] == "reminder":
                msg = f"{addr}, recordatorio programado: {ev['description']}."
                kind = "reminder_due"
                prio = "high"
            else:
                msg = f"{addr}, llegó la hora de tu actividad en agenda: {ev['description']}."
                kind = "agenda_due"
                prio = ev.get("priority", "normal")
            se = SeraphEvent(
                source="clock" if ev["kind"] == "timer" else ("reminder" if ev["kind"] == "reminder" else "agenda"),
                kind=kind,
                title=ev["description"],
                message=msg,
                priority=prio,
                speak=True,
                payload={
                    "scheduled_event": ev,
                    "scheduled_at": ev.get("scheduled_at"),
                    "fired_at": ev.get("fired_at"),
                    "delta_s": ev.get("delta_s"),
                },
            )
            fired_records.append(await self.emit(se))
        await self.flush_deferred_if_idle()
        return fired_records

    def build_contextual_suggestion(self) -> dict[str, Any] | None:
        """Propone una iniciativa contextual real basada únicamente en agenda o temas pendientes guardados."""
        pending = self.temporal.list_events(status="pending")
        if pending:
            nxt = pending[0]
            rem = self.temporal.until(nxt["scheduled_at"])
            return {
                "kind": "upcoming_agenda",
                "message": f"Tienes pendiente «{nxt['description']}» en {rem['human']}.",
                "event_id": nxt["id"],
            }
        learning = self.profile.read_learning()
        pend = (learning.get("pending") or "").strip()
        if pend:
            return {
                "kind": "pending_study",
                "message": f"Quedó pendiente repasar: {pend[:140]}. ¿Deseas retomarlo?",
            }
        return None

    async def _loop(self):
        while self._running:
            try:
                await self.tick_once()
            except Exception:
                pass
            await asyncio.sleep(1.0)

    def start(self):
        if not self._running:
            self._running = True
            self._task = asyncio.create_task(self._loop())

    async def stop(self):
        self._running = False
        if self._task:
            self._task.cancel()
            try:
                await self._task
            except asyncio.CancelledError:
                pass
            self._task = None

    def status(self) -> dict[str, Any]:
        return {
            "running": self._running,
            "connected_sessions": len(self._sessions),
            "deferred_queue": len(self._pending_non_urgent),
            "recent_events": list(self._recent_events)[-15:],
            "pending_scheduled": len(self.temporal.list_events(status="pending")),
        }
