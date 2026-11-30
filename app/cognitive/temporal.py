"""Servicio temporal real, reloj independiente (America/Bogota) y planificador persistente SQLite.

- Jamás depende de Gemini ni consume llamadas API para vigilar eventos.
- Reloj civil del SO (ZoneInfo America/Bogota por defecto) para fechas, recordatorios y agenda.
- Reloj monotónico (`time.monotonic()`) para duraciones de sesión y temporizadores.
- Garantiza recuperación tras reinicio y cero recordatorios duplicados.
"""
from __future__ import annotations

import json
import re
import sqlite3
import time
from contextlib import closing
from datetime import datetime, timedelta, timezone
from typing import Any
from uuid import uuid4
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

WEEKDAYS_ES = ("lunes", "martes", "miércoles", "jueves", "viernes", "sábado", "domingo")
MONTHS_ES = (
    "", "enero", "febrero", "marzo", "abril", "mayo", "junio",
    "julio", "agosto", "septiembre", "octubre", "noviembre", "diciembre",
)

SPANISH_NUMBERS = {
    "un": 1, "uno": 1, "una": 1, "dos": 2, "tres": 3, "cuatro": 4, "cinco": 5,
    "seis": 6, "siete": 7, "ocho": 8, "nueve": 9, "diez": 10, "once": 11, "doce": 12,
    "trece": 13, "catorce": 14, "quince": 15, "veinte": 20, "veinticinco": 25,
    "treinta": 30, "cuarenta": 40, "cuarenta y cinco": 45, "cincuenta": 50, "sesenta": 60,
}


def get_zone(tz_name: str):
    """Obtiene ZoneInfo válido o respaldo fijo UTC-5 para America/Bogota si el SO carece de tzdata."""
    name = (tz_name or "America/Bogota").strip()
    try:
        return ZoneInfo(name), name
    except ZoneInfoNotFoundError:
        if name.lower() in {"america/bogota", "cot", "colombia"}:
            return timezone(timedelta(hours=-5), name="America/Bogota"), "America/Bogota"
        if name.upper() == "UTC":
            return timezone.utc, "UTC"
        raise ValueError(f"Zona horaria no reconocida: '{name}'.")


def format_duration_es(seconds: float) -> str:
    secs = max(0, int(round(seconds)))
    if secs < 60:
        return f"{secs} segundo{'s' if secs != 1 else ''}"
    mins, rem_s = divmod(secs, 60)
    if mins < 60:
        return f"{mins} minuto{'s' if mins != 1 else ''}" + (f" y {rem_s} s" if rem_s else "")
    hrs, rem_m = divmod(mins, 60)
    if hrs < 24:
        return f"{hrs} hora{'s' if hrs != 1 else ''}" + (f" y {rem_m} minuto{'s' if rem_m != 1 else ''}" if rem_m else "")
    days, rem_h = divmod(hrs, 24)
    return f"{days} día{'s' if days != 1 else ''}" + (f" y {rem_h} hora{'s' if rem_h != 1 else ''}" if rem_h else "")


def _parse_es_number(tok: str) -> int | None:
    t = tok.strip().lower()
    if t.isdigit():
        return int(t)
    return SPANISH_NUMBERS.get(t)


class TemporalService:
    """Reloj centralizado y planificador persistente SQLite independiente del proveedor LLM."""

    def __init__(self, profile):
        self.profile = profile
        self.started_mono: float = time.monotonic()
        self._tz_name: str = profile.get_setting("timezone", "America/Bogota") or "America/Bogota"

    @property
    def timezone_name(self) -> str:
        return self._tz_name

    def tz(self):
        z, canonical = get_zone(self._tz_name)
        self._tz_name = canonical
        return z

    def now_dt(self) -> datetime:
        return datetime.now(self.tz())

    def now(self) -> dict[str, Any]:
        dt = self.now_dt()
        h12 = dt.hour % 12 or 12
        ampm = "a. m." if dt.hour < 12 else "p. m."
        return {
            "iso": dt.isoformat(),
            "date": dt.strftime("%Y-%m-%d"),
            "date_human": f"{WEEKDAYS_ES[dt.weekday()]} {dt.day} de {MONTHS_ES[dt.month]} de {dt.year}",
            "time_24h": dt.strftime("%H:%M:%S"),
            "time_12h": f"{h12}:{dt.minute:02d} {ampm}",
            "weekday": WEEKDAYS_ES[dt.weekday()],
            "timezone": self._tz_name,
            "unix_ts": round(dt.timestamp(), 3),
            "uptime_s": round(time.monotonic() - self.started_mono, 1),
        }

    def set_timezone(self, tz_name: str) -> dict[str, Any]:
        _, canonical = get_zone(tz_name)
        self._tz_name = canonical
        self.profile.set_setting("timezone", canonical)
        return self.now()

    def elapsed(self, *, since_mono: float | None = None, since_iso: str | None = None) -> dict[str, Any]:
        if since_mono is not None:
            secs = max(0.0, time.monotonic() - since_mono)
            source = "monotonic"
        elif since_iso:
            ref = datetime.fromisoformat(since_iso)
            if ref.tzinfo is None:
                ref = ref.replace(tzinfo=self.tz())
            secs = max(0.0, (self.now_dt() - ref.astimezone(self.tz())).total_seconds())
            source = "civil"
        else:
            secs = max(0.0, time.monotonic() - self.started_mono)
            source = "monotonic"
        return {
            "seconds": round(secs, 2),
            "human": format_duration_es(secs),
            "clock_source": source,
            "timezone": self._tz_name,
        }

    def until(self, target_iso: str) -> dict[str, Any]:
        target = datetime.fromisoformat(target_iso)
        if target.tzinfo is None:
            target = target.replace(tzinfo=self.tz())
        delta = (target.astimezone(self.tz()) - self.now_dt()).total_seconds()
        return {
            "target_iso": target.astimezone(self.tz()).isoformat(),
            "seconds_remaining": round(delta, 2),
            "overdue": delta < 0,
            "human": format_duration_es(abs(delta)),
        }

    def parse_natural_time(self, expr: str, *, base_dt: datetime | None = None) -> dict[str, Any]:
        """Interpreta expresiones temporales en español sin inventar fechas arbitrarias."""
        base = base_dt or self.now_dt()
        raw = (expr or "").strip()
        low = raw.lower()

        # 1. ISO explícito
        if re.match(r"^\d{4}-\d{2}-\d{2}[T ]\d{2}:\d{2}", raw):
            dt = datetime.fromisoformat(raw.replace(" ", "T"))
            if dt.tzinfo is None:
                dt = dt.replace(tzinfo=self.tz())
            return {"ok": True, "scheduled_at": dt.astimezone(self.tz()).isoformat(), "ambiguous": False}

        # 2. Relativo: "en/dentro de N segundos|minutos|horas" o "media hora"
        if re.search(r"\b(?:en|dentro\s+de)\s+media\s+hora\b", low):
            dt = base + timedelta(minutes=30)
            return {"ok": True, "scheduled_at": dt.isoformat(), "seconds": 1800.0, "ambiguous": False}
        m_rel = re.search(
            r"\b(?:en|dentro\s+de|despu[eé]s\s+de)\s+(\d+|un[oa]?|dos|tres|cuatro|cinco|seis|siete|ocho|nueve|diez|once|doce|quince|veinte|veinticinco|treinta|cuarenta(?:\s+y\s+cinco)?|cincuenta|sesenta)\s+"
            r"(segundos?|seg|minutos?|min|horas?|h)\b",
            low,
        )
        if m_rel:
            qty = _parse_es_number(m_rel.group(1))
            unit = m_rel.group(2)
            if qty is not None and qty > 0:
                if unit.startswith("seg"):
                    dt = base + timedelta(seconds=qty)
                elif unit.startswith("min"):
                    dt = base + timedelta(minutes=qty)
                else:
                    dt = base + timedelta(hours=qty)
                return {"ok": True, "scheduled_at": dt.isoformat(), "seconds": (dt - base).total_seconds(), "ambiguous": False}

        # 3. Hora específica: "a las 4", "a las 16:30", "mañana a las 8", "a las cuatro de la tarde"
        day_offset = 1 if "mañana" in low or "manana" in low else (2 if "pasado mañana" in low else 0)
        m_hm = re.search(
            r"\ba\s+las?\s+(\d{1,2}|una|dos|tres|cuatro|cinco|seis|siete|ocho|nueve|diez|once|doce)(?::(\d{2}))?(?:\s*(am|pm|a\.?\s*m\.?|p\.?\s*m\.?|de\s+la\s+(?:ma[ñn]ana|tarde|noche)))?",
            low,
        )
        if m_hm:
            h = _parse_es_number(m_hm.group(1))
            minute = int(m_hm.group(2)) if m_hm.group(2) else 0
            mer = (m_hm.group(3) or "").strip()
            if h is not None and 0 <= h <= 23 and 0 <= minute <= 59:
                if "p" in mer or "tarde" in mer or "noche" in mer:
                    if 1 <= h <= 11:
                        h += 12
                elif "a" in mer or "mañana" in mer or "manana" in mer:
                    if h == 12:
                        h = 0
                elif 1 <= h <= 11 and day_offset == 0:
                    # Inferir siguiente ocurrencia hoy (AM o PM) si es razonable
                    cand_am = base.replace(hour=h, minute=minute, second=0, microsecond=0)
                    cand_pm = base.replace(hour=h + 12, minute=minute, second=0, microsecond=0)
                    if cand_am > base:
                        dt = cand_am
                    elif cand_pm > base:
                        dt = cand_pm
                    else:
                        dt = cand_am + timedelta(days=1)
                    return {"ok": True, "scheduled_at": dt.isoformat(), "ambiguous": False}
                dt = (base + timedelta(days=day_offset)).replace(hour=h, minute=minute, second=0, microsecond=0)
                if day_offset == 0 and dt <= base:
                    dt = dt + timedelta(days=1)
                return {"ok": True, "scheduled_at": dt.isoformat(), "ambiguous": False}

        # 4. Solo "mañana" sin hora explícita -> 09:00 local marcando nota de hora por defecto
        if day_offset >= 1:
            dt = (base + timedelta(days=day_offset)).replace(hour=9, minute=0, second=0, microsecond=0)
            return {
                "ok": True,
                "scheduled_at": dt.isoformat(),
                "ambiguous": True,
                "note": "Se programó a las 9:00 a. m. por defecto; puedes cambiar la hora cuando quieras.",
            }

        return {"ok": False, "ambiguous": True, "detail": "No se especificó una hora o duración clara. Indica cuándo deseas que te avise."}

    # ---------- CRUD del Planificador Persistente (SQLite) ----------
    def create_event(
        self,
        *,
        kind: str,
        description: str,
        scheduled_at: str,
        priority: str = "normal",
        recurrence: str = "",
        missed_policy: str = "notify_on_resume",
    ) -> dict[str, Any]:
        ev_id = uuid4().hex[:12]
        now_iso = self.now_dt().isoformat()
        k = kind if kind in {"timer", "reminder", "event"} else "reminder"
        prio = priority if priority in {"low", "normal", "high", "urgent"} else "normal"
        with closing(sqlite3.connect(self.profile.path)) as db, db:
            db.execute(
                "INSERT INTO scheduled_events VALUES (?,?,?,?,?,?,?,?,?,?,?)",
                (ev_id, k, description.strip()[:300], now_iso, scheduled_at, self._tz_name, prio, recurrence[:40], "pending", "[]", missed_policy[:40]),
            )
        return self.get_event(ev_id)  # type: ignore[return-value]

    def get_event(self, event_id: str) -> dict[str, Any] | None:
        with closing(sqlite3.connect(self.profile.path)) as db:
            row = db.execute(
                "SELECT id, kind, description, created_at, scheduled_at, timezone, priority, recurrence, status, execution_history_json, missed_policy "
                "FROM scheduled_events WHERE id=?",
                (event_id,),
            ).fetchone()
        return self._row_to_dict(row) if row else None

    def _row_to_dict(self, r) -> dict[str, Any]:
        try:
            hist = json.loads(r[9]) if r[9] else []
        except Exception:
            hist = []
        return {
            "id": r[0], "kind": r[1], "description": r[2], "created_at": r[3],
            "scheduled_at": r[4], "timezone": r[5], "priority": r[6],
            "recurrence": r[7], "status": r[8], "execution_history": hist, "missed_policy": r[10],
        }

    def list_events(self, *, kind: str | None = None, status: str | None = None, today_only: bool = False) -> list[dict[str, Any]]:
        sql = (
            "SELECT id, kind, description, created_at, scheduled_at, timezone, priority, recurrence, status, execution_history_json, missed_policy "
            "FROM scheduled_events"
        )
        conds, params = [], []
        if kind:
            conds.append("kind=?")
            params.append(kind)
        if status:
            conds.append("status=?")
            params.append(status)
        if today_only:
            today_prefix = self.now_dt().strftime("%Y-%m-%d") + "%"
            conds.append("scheduled_at LIKE ?")
            params.append(today_prefix)
        if conds:
            sql += " WHERE " + " AND ".join(conds)
        sql += " ORDER BY scheduled_at ASC LIMIT 80"
        with closing(sqlite3.connect(self.profile.path)) as db:
            rows = db.execute(sql, params).fetchall()
        return [self._row_to_dict(r) for r in rows]

    def update_event(self, event_id: str, *, description: str | None = None, scheduled_at: str | None = None, priority: str | None = None, status: str | None = None) -> dict[str, Any] | None:
        cur = self.get_event(event_id)
        if not cur:
            return None
        new_desc = description.strip()[:300] if description else cur["description"]
        new_sched = scheduled_at if scheduled_at else cur["scheduled_at"]
        new_prio = priority if priority in {"low", "normal", "high", "urgent"} else cur["priority"]
        new_status = status if status in {"pending", "fired", "completed", "cancelled", "missed"} else cur["status"]
        with closing(sqlite3.connect(self.profile.path)) as db, db:
            db.execute(
                "UPDATE scheduled_events SET description=?, scheduled_at=?, priority=?, status=? WHERE id=?",
                (new_desc, new_sched, new_prio, new_status, event_id),
            )
        return self.get_event(event_id)

    def delete_event(self, event_id: str) -> bool:
        with closing(sqlite3.connect(self.profile.path)) as db, db:
            cur = db.execute("DELETE FROM scheduled_events WHERE id=?", (event_id,))
            return cur.rowcount == 1

    def cancel_event(self, event_id: str) -> dict[str, Any] | None:
        return self.update_event(event_id, status="cancelled")

    def complete_event(self, event_id: str) -> dict[str, Any] | None:
        return self.update_event(event_id, status="completed")

    def reschedule_event(self, event_id: str, new_scheduled_at: str) -> dict[str, Any] | None:
        return self.update_event(event_id, scheduled_at=new_scheduled_at, status="pending")

    def poll_due_events(self, *, now_dt: datetime | None = None) -> list[dict[str, Any]]:
        """Detecta y marca atómicamente eventos vencidos (cero duplicados, 100% local sin API)."""
        now = now_dt or self.now_dt()
        due: list[dict[str, Any]] = []
        with closing(sqlite3.connect(self.profile.path)) as db, db:
            rows = db.execute(
                "SELECT id, kind, description, created_at, scheduled_at, timezone, priority, recurrence, status, execution_history_json, missed_policy "
                "FROM scheduled_events WHERE status='pending' ORDER BY scheduled_at ASC"
            ).fetchall()
            for r in rows:
                ev = self._row_to_dict(r)
                try:
                    sched = datetime.fromisoformat(ev["scheduled_at"])
                    if sched.tzinfo is None:
                        sched = sched.replace(tzinfo=self.tz())
                except Exception:
                    continue
                if sched <= now:
                    delta_s = round((now - sched).total_seconds(), 3)
                    hist = list(ev["execution_history"])
                    hist.append({
                        "fired_at": now.isoformat(),
                        "scheduled_at": ev["scheduled_at"],
                        "delta_s": delta_s,
                    })
                    next_status = "fired"
                    next_sched = ev["scheduled_at"]
                    if ev["recurrence"] == "daily":
                        next_status = "pending"
                        next_sched = (sched + timedelta(days=1)).isoformat()
                    elif ev["recurrence"] == "weekly":
                        next_status = "pending"
                        next_sched = (sched + timedelta(days=7)).isoformat()
                    # Actualización condicional WHERE status='pending' garantiza cero disparos duplicados
                    cur = db.execute(
                        "UPDATE scheduled_events SET status=?, scheduled_at=?, execution_history_json=? WHERE id=? AND status='pending'",
                        (next_status, next_sched, json.dumps(hist[-20:], ensure_ascii=False), ev["id"]),
                    )
                    if cur.rowcount == 1:
                        ev["status"] = next_status
                        ev["execution_history"] = hist
                        ev["fired_at"] = now.isoformat()
                        ev["delta_s"] = delta_s
                        due.append(ev)
        return due

    def context_summary(self, *, session_started_mono: float | None = None) -> str:
        info = self.now()
        parts = [f"Fecha y hora local ({info['timezone']}): {info['date_human']}, {info['time_12h']} ({info['time_24h']})."]
        if session_started_mono is not None:
            el = self.elapsed(since_mono=session_started_mono)
            parts.append(f"Duración de la conversación actual: {el['human']}.")
        pending = self.list_events(status="pending")
        if pending:
            nxt = pending[0]
            rem = self.until(nxt["scheduled_at"])
            parts.append(f"Próxima actividad pendiente: «{nxt['description']}» (en {rem['human']}).")
        return " ".join(parts)
