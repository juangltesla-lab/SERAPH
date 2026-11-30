"""Almacenamiento persistente SQLite para SERAPH DROID.

Conserva compatibilidad total con las tablas existentes (`profile`, `learning`, `cards`)
y añade memoria estructurada editable del usuario (perfil de Juan), conversaciones múltiples,
simulaciones científicas, papelera recuperable, registro de acciones y control de consumo/costos.
"""
from __future__ import annotations

import json
import re
import sqlite3
from collections import OrderedDict
from contextlib import closing
from datetime import datetime, timezone
from pathlib import Path
from threading import Lock
from typing import Any
from uuid import uuid4

DEFAULT_STRUCTURED_PROFILE: dict[str, Any] = {
    "direct_info": {
        "name": "Juan",
        "language": "es-CO",
        "cultural_context": "Colombiano, antioqueño (Medellín)",
        "academic_background": [
            "Estudiante de Ingeniería Mecatrónica en el Instituto Tecnológico Metropolitano (ITM)",
            "Estudiante de Ingeniería Física en la Universidad Nacional de Colombia, sede Medellín",
        ],
        "notable_experience": [
            "Participación en proyectos NASA Space Apps (simulación astronómica, observación científica, SPHEREx y análisis de datos)",
        ],
    },
    "confirmed_preferences": {
        "interaction_style": "Colaborador científico, interlocutor crítico y tutor exigente; sin adulación ni servidumbre.",
        "learning_style": "Solicita el origen de las ecuaciones, definiciones, unidades, hipótesis, pasos algebraicos completos e interpretación física.",
        "addressing": "Puede llamarse Juan ocasionalmente con expresiones paisas moderadas (parce, vea, fíjate) sin repetirlas en exceso.",
        "privacy_send_profile_to_cloud": True,
    },
    "verified_progress": [],
    "pedagogical_inferences": {
        "note": "Inferencias editables — no son hechos confirmados ni etiquetas permanentes.",
        "priority_areas": [
            "Rigor en demostraciones matemáticas",
            "Álgebra lineal formal",
            "Cambios de coordenadas y de base",
            "Cálculo vectorial (gradiente, divergencia, rotacional)",
            "Cálculo tensorial",
            "Definiciones formales de límites",
            "Ecuaciones diferenciales",
            "Formulación lagrangiana y hamiltoniana",
            "Transición de intuición geométrica a abstracción matemática",
        ],
    },
    "long_term_goals": [
        "Desarrollar formación científica profunda en física teórica y matemáticas avanzadas",
        "Integrar física teórica con robótica inteligente y computación científica",
        "Participar en investigación y competencias científicas internacionales",
    ],
    "active_projects": [
        "SERAPH DROID: entidad científica interactiva integrada en robot físico con Raspberry Pi 5",
    ],
}


DEFAULT_PERSONALITY_CONFIG: dict[str, Any] = {
    "critical_thinking": 0.75,
    "formality": 0.35,
    "humor": 0.45,
    "spontaneity": 0.60,
    "initiative": 0.55,
    "regional_slang": 0.35,
    "pedagogical_depth": 0.75,
    "brevity": 0.55,
    "address_style": "jefe",  # jefe | senor_juan | juan | parce
    "quiet_hours_start": 23,
    "quiet_hours_end": 7,
    "min_initiative_interval_s": 120,
}

DEFAULT_APPEARANCE_CONFIG: dict[str, Any] = {
    "ring_count": 9,
    "ring_color": "default",
    "eye_color": "default",
    "background": "celestial",
    "rotation_speed": 1.0,
    "glow": 1.0,
    "quality": "auto",
    "scale": 1.0,
    "particle_density": 1.0,
    "expressive_intensity": 1.0,
    "blink_rate": 1.0,
    "dynamism": 1.0,
}

VALID_MEMORY_CATEGORIES = {"episodic", "semantic", "procedural", "user", "operational"}
VALID_EPISTEMIC_TYPES = {"confirmed_fact", "user_provided", "inference", "hypothesis", "preference"}


def _now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def _today_str() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%d")


def _month_prefix() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m")


class Profile:
    def __init__(self, path: Path):
        self.path = path
        self.recent: OrderedDict[str, dict] = OrderedDict()
        self.lock = Lock()
        path.parent.mkdir(parents=True, exist_ok=True)
        with closing(sqlite3.connect(path)) as db, db:
            db.execute("CREATE TABLE IF NOT EXISTS profile (id INTEGER PRIMARY KEY, note TEXT NOT NULL, revision INTEGER NOT NULL)")
            db.execute("INSERT OR IGNORE INTO profile VALUES (1, '', 0)")
            db.execute("CREATE TABLE IF NOT EXISTS learning (id INTEGER PRIMARY KEY, confirmed TEXT, difficulty TEXT, pending TEXT, revision INTEGER)")
            db.execute("INSERT OR IGNORE INTO learning VALUES (1,'','','',0)")
            db.execute("CREATE TABLE IF NOT EXISTS cards (id TEXT PRIMARY KEY, title TEXT NOT NULL, body TEXT NOT NULL)")
            # Nuevas tablas de autonomía, conversaciones, simulaciones, perfil estructurado, papelera, auditoría y costos
            db.execute(
                "CREATE TABLE IF NOT EXISTS user_profile_structured ("
                "id INTEGER PRIMARY KEY, payload TEXT NOT NULL, revision INTEGER NOT NULL, updated_at TEXT NOT NULL)"
            )
            db.execute(
                "INSERT OR IGNORE INTO user_profile_structured VALUES (1, ?, 0, ?)",
                (json.dumps(DEFAULT_STRUCTURED_PROFILE, ensure_ascii=False), _now_iso()),
            )
            db.execute(
                "CREATE TABLE IF NOT EXISTS conversations ("
                "id TEXT PRIMARY KEY, title TEXT NOT NULL, topic TEXT NOT NULL DEFAULT '', "
                "archived INTEGER NOT NULL DEFAULT 0, summary TEXT NOT NULL DEFAULT '', "
                "messages_json TEXT NOT NULL DEFAULT '[]', created_at TEXT NOT NULL, updated_at TEXT NOT NULL)"
            )
            db.execute(
                "CREATE TABLE IF NOT EXISTS simulations ("
                "id TEXT PRIMARY KEY, title TEXT NOT NULL, discipline TEXT NOT NULL, "
                "spec_json TEXT NOT NULL, created_at TEXT NOT NULL, updated_at TEXT NOT NULL)"
            )
            db.execute(
                "CREATE TABLE IF NOT EXISTS trash ("
                "id TEXT PRIMARY KEY, kind TEXT NOT NULL, original_id TEXT NOT NULL, "
                "title TEXT NOT NULL, payload_json TEXT NOT NULL, deleted_at TEXT NOT NULL)"
            )
            db.execute(
                "CREATE TABLE IF NOT EXISTS action_log ("
                "id TEXT PRIMARY KEY, execution_id TEXT NOT NULL, tool TEXT NOT NULL, "
                "permission TEXT NOT NULL, args_json TEXT NOT NULL, result_json TEXT NOT NULL, created_at TEXT NOT NULL)"
            )
            db.execute(
                "CREATE TABLE IF NOT EXISTS usage_ledger ("
                "id INTEGER PRIMARY KEY AUTOINCREMENT, day TEXT NOT NULL, provider TEXT NOT NULL, "
                "model TEXT NOT NULL, tokens_in INTEGER NOT NULL, tokens_out INTEGER NOT NULL, "
                "cost_usd REAL NOT NULL, created_at TEXT NOT NULL)"
            )
            # Personalidad configurable persistente (Sección 12)
            db.execute(
                "CREATE TABLE IF NOT EXISTS personality_config ("
                "id INTEGER PRIMARY KEY, payload TEXT NOT NULL, updated_at TEXT NOT NULL)"
            )
            db.execute(
                "INSERT OR IGNORE INTO personality_config VALUES (1, ?, ?)",
                (json.dumps(DEFAULT_PERSONALITY_CONFIG, ensure_ascii=False), _now_iso()),
            )
            # Memoria adaptativa organizada en 5 categorías (Secciones 13-16)
            db.execute(
                "CREATE TABLE IF NOT EXISTS structured_memories ("
                "id TEXT PRIMARY KEY, category TEXT NOT NULL, mem_key TEXT NOT NULL DEFAULT '', "
                "content TEXT NOT NULL, epistemic_type TEXT NOT NULL DEFAULT 'user_provided', "
                "source TEXT NOT NULL DEFAULT 'interaction', supersedes_id TEXT NOT NULL DEFAULT '', "
                "active INTEGER NOT NULL DEFAULT 1, reviewed INTEGER NOT NULL DEFAULT 0, "
                "created_at TEXT NOT NULL, updated_at TEXT NOT NULL)"
            )
            # Dato confirmado por el creador sobre la configuración actual del robot (sin inventar specs)
            has_act = db.execute("SELECT 1 FROM structured_memories WHERE mem_key='robot_actuators_count' AND active=1").fetchone()
            if not has_act:
                now_seed = _now_iso()
                db.execute(
                    "INSERT INTO structured_memories VALUES (?,?,?,?,?,?,?,?,?,?,?)",
                    (
                        "seed-robot-actuators",
                        "user",
                        "robot_actuators_count",
                        "La configuración actual del robot físico comprende seis actuadores (dato proporcionado por Juan; sin especificaciones eléctricas adicionales registradas).",
                        "user_provided",
                        "user_specification",
                        "",
                        1,
                        1,
                        now_seed,
                        now_seed,
                    ),
                )
            # Apariencia visual persistente y presets (Secciones 23-24)
            db.execute(
                "CREATE TABLE IF NOT EXISTS appearance_config ("
                "id INTEGER PRIMARY KEY, payload TEXT NOT NULL, updated_at TEXT NOT NULL)"
            )
            db.execute(
                "INSERT OR IGNORE INTO appearance_config VALUES (1, ?, ?)",
                (json.dumps(DEFAULT_APPEARANCE_CONFIG, ensure_ascii=False), _now_iso()),
            )
            db.execute(
                "CREATE TABLE IF NOT EXISTS appearance_presets ("
                "name TEXT PRIMARY KEY, payload TEXT NOT NULL, updated_at TEXT NOT NULL)"
            )
            # Planificador temporal persistente (Secciones 3-5)
            db.execute(
                "CREATE TABLE IF NOT EXISTS scheduled_events ("
                "id TEXT PRIMARY KEY, kind TEXT NOT NULL, description TEXT NOT NULL, "
                "created_at TEXT NOT NULL, scheduled_at TEXT NOT NULL, timezone TEXT NOT NULL, "
                "priority TEXT NOT NULL DEFAULT 'normal', recurrence TEXT NOT NULL DEFAULT '', "
                "status TEXT NOT NULL DEFAULT 'pending', execution_history_json TEXT NOT NULL DEFAULT '[]', "
                "missed_policy TEXT NOT NULL DEFAULT 'notify_on_resume')"
            )
            # Configuración temporal (zona horaria persistente)
            db.execute(
                "CREATE TABLE IF NOT EXISTS system_settings ("
                "key TEXT PRIMARY KEY, value TEXT NOT NULL, updated_at TEXT NOT NULL)"
            )
            db.execute(
                "INSERT OR IGNORE INTO system_settings VALUES ('timezone', 'America/Bogota', ?)",
                (_now_iso(),),
            )
            # Registro persistente de gestos (Secciones 20-22)
            db.execute(
                "CREATE TABLE IF NOT EXISTS gesture_registry ("
                "id TEXT PRIMARY KEY, payload TEXT NOT NULL, updated_at TEXT NOT NULL)"
            )

    # ---------- Perfil clásico (compatible) ----------
    def read(self) -> dict:
        with closing(sqlite3.connect(self.path)) as db:
            note, revision = db.execute("SELECT note, revision FROM profile WHERE id=1").fetchone()
        return {"note": note, "revision": revision}

    def save(self, note: str, revision: int) -> dict | None:
        with closing(sqlite3.connect(self.path)) as db, db:
            cursor = db.execute("UPDATE profile SET note=?, revision=revision+1 WHERE id=1 AND revision=?", (note.strip(), revision))
            if cursor.rowcount != 1:
                return None
            return {"note": note.strip(), "revision": revision + 1}

    # ---------- Perfil estructurado editable (Juan) ----------
    def read_structured_profile(self) -> dict:
        with closing(sqlite3.connect(self.path)) as db:
            payload, revision, updated_at = db.execute(
                "SELECT payload, revision, updated_at FROM user_profile_structured WHERE id=1"
            ).fetchone()
        return {"profile": json.loads(payload), "revision": revision, "updated_at": updated_at}

    def save_structured_profile(self, profile_data: dict, revision: int | None = None) -> dict | None:
        now = _now_iso()
        serialized = json.dumps(profile_data, ensure_ascii=False)
        with closing(sqlite3.connect(self.path)) as db, db:
            if revision is None:
                cur = db.execute(
                    "UPDATE user_profile_structured SET payload=?, revision=revision+1, updated_at=? WHERE id=1",
                    (serialized, now),
                )
                new_rev = db.execute("SELECT revision FROM user_profile_structured WHERE id=1").fetchone()[0]
            else:
                cur = db.execute(
                    "UPDATE user_profile_structured SET payload=?, revision=revision+1, updated_at=? WHERE id=1 AND revision=?",
                    (serialized, now, revision),
                )
                new_rev = revision + 1
            if cur.rowcount != 1:
                return None
        return {"profile": profile_data, "revision": new_rev, "updated_at": now}

    def update_structured_field(self, section: str, key: str, value: Any) -> dict:
        current = self.read_structured_profile()
        data = current["profile"]
        if section not in data:
            data[section] = {}
        if isinstance(data[section], dict):
            data[section][key] = value
        elif isinstance(data[section], list):
            if value not in data[section]:
                data[section].append(value)
        saved = self.save_structured_profile(data)
        return saved or current

    # ---------- Registro de aprendizaje ----------
    def read_learning(self):
        with closing(sqlite3.connect(self.path)) as db:
            db.row_factory = sqlite3.Row
            return dict(db.execute("SELECT confirmed,difficulty,pending,revision FROM learning WHERE id=1").fetchone())

    def save_learning(self, fields, revision):
        with closing(sqlite3.connect(self.path)) as db, db:
            changed = db.execute(
                "UPDATE learning SET confirmed=:confirmed,difficulty=:difficulty,pending=:pending,revision=revision+1 WHERE id=1 AND revision=:revision",
                dict(fields, revision=revision),
            )
            return dict(fields, revision=revision + 1) if changed.rowcount else None

    # ---------- Tarjetas científicas ----------
    def remember(self, card):
        with self.lock:
            self.recent[card["id"]] = card
            if len(self.recent) > 48:
                self.recent.popitem(last=False)

    def find_card(self, card_id):
        with closing(sqlite3.connect(self.path)) as db:
            row = db.execute("SELECT title, body FROM cards WHERE id=?", (card_id,)).fetchone()
        if row:
            return dict(json.loads(row[1]), title=row[0])
        with self.lock:
            return self.recent.get(card_id)

    def save_card(self, card_id, card_obj: dict | None = None):
        card = card_obj or self.find_card(card_id)
        if card is None:
            return False
        with closing(sqlite3.connect(self.path)) as db, db:
            db.execute(
                "INSERT OR REPLACE INTO cards VALUES(?,?,?)",
                (card_id, card.get("title", "Tarjeta científica")[:140], json.dumps(card, ensure_ascii=False)),
            )
        return True

    def rename_card(self, card_id, title):
        with closing(sqlite3.connect(self.path)) as db, db:
            return bool(db.execute("UPDATE cards SET title=? WHERE id=?", (title, card_id)).rowcount)

    def delete_card(self, card_id: str, *, to_trash: bool = True) -> bool:
        with self.lock:
            self.recent.pop(card_id, None)
        with closing(sqlite3.connect(self.path)) as db, db:
            row = db.execute("SELECT title, body FROM cards WHERE id=?", (card_id,)).fetchone()
            if not row:
                return False
            if to_trash:
                db.execute(
                    "INSERT INTO trash VALUES(?,?,?,?,?,?)",
                    (uuid4().hex[:12], "card", card_id, row[0], row[1], _now_iso()),
                )
            db.execute("DELETE FROM cards WHERE id=?", (card_id,))
            return True

    def list_cards(self):
        with closing(sqlite3.connect(self.path)) as db:
            return [{"id": key, "title": title} for key, title in db.execute("SELECT id,title FROM cards ORDER BY rowid DESC")]

    # ---------- Conversaciones persistentes ----------
    def create_conversation(self, title: str = "Nueva conversación", topic: str = "") -> dict:
        conv_id = uuid4().hex[:12]
        now = _now_iso()
        with closing(sqlite3.connect(self.path)) as db, db:
            db.execute(
                "INSERT INTO conversations VALUES(?,?,?,?,?,?,?,?)",
                (conv_id, title[:140], topic[:120], 0, "", "[]", now, now),
            )
        return {"id": conv_id, "title": title[:140], "topic": topic[:120], "archived": False, "messages": [], "created_at": now, "updated_at": now}

    def list_conversations(self, *, include_archived: bool = False) -> list[dict]:
        query = "SELECT id, title, topic, archived, summary, created_at, updated_at FROM conversations"
        if not include_archived:
            query += " WHERE archived=0"
        query += " ORDER BY updated_at DESC LIMIT 60"
        with closing(sqlite3.connect(self.path)) as db:
            rows = db.execute(query).fetchall()
        return [
            {"id": r[0], "title": r[1], "topic": r[2], "archived": bool(r[3]), "summary": r[4], "created_at": r[5], "updated_at": r[6]}
            for r in rows
        ]

    def get_conversation(self, conv_id: str) -> dict | None:
        with closing(sqlite3.connect(self.path)) as db:
            r = db.execute(
                "SELECT id, title, topic, archived, summary, messages_json, created_at, updated_at FROM conversations WHERE id=?",
                (conv_id,),
            ).fetchone()
        if not r:
            return None
        return {
            "id": r[0], "title": r[1], "topic": r[2], "archived": bool(r[3]),
            "summary": r[4], "messages": json.loads(r[5]), "created_at": r[6], "updated_at": r[7],
        }

    def append_conversation_turn(self, conv_id: str, user_text: str, assistant_text: str, *, topic: str = ""):
        conv = self.get_conversation(conv_id)
        now = _now_iso()
        if conv is None:
            title = user_text.strip()[:72] or "Conversación"
            with closing(sqlite3.connect(self.path)) as db, db:
                msgs = [{"role": "user", "content": user_text}, {"role": "assistant", "content": assistant_text}]
                db.execute(
                    "INSERT INTO conversations VALUES(?,?,?,?,?,?,?,?)",
                    (conv_id, title, topic[:120], 0, user_text[:180], json.dumps(msgs, ensure_ascii=False), now, now),
                )
            return
        msgs = conv["messages"][-40:] + [{"role": "user", "content": user_text}, {"role": "assistant", "content": assistant_text}]
        new_title = conv["title"]
        if new_title in ("Nueva conversación", "") and user_text.strip():
            new_title = user_text.strip()[:72]
        new_topic = conv["topic"] or topic[:120]
        with closing(sqlite3.connect(self.path)) as db, db:
            db.execute(
                "UPDATE conversations SET title=?, topic=?, summary=?, messages_json=?, updated_at=? WHERE id=?",
                (new_title, new_topic, user_text[:180], json.dumps(msgs, ensure_ascii=False), now, conv_id),
            )

    def rename_conversation(self, conv_id: str, title: str) -> bool:
        with closing(sqlite3.connect(self.path)) as db, db:
            return bool(db.execute("UPDATE conversations SET title=?, updated_at=? WHERE id=?", (title[:140], _now_iso(), conv_id)).rowcount)

    def archive_conversation(self, conv_id: str, archived: bool = True) -> bool:
        with closing(sqlite3.connect(self.path)) as db, db:
            return bool(db.execute("UPDATE conversations SET archived=?, updated_at=? WHERE id=?", (1 if archived else 0, _now_iso(), conv_id)).rowcount)

    def delete_conversation(self, conv_id: str, *, to_trash: bool = True) -> bool:
        conv = self.get_conversation(conv_id)
        if not conv:
            return False
        with closing(sqlite3.connect(self.path)) as db, db:
            if to_trash:
                db.execute(
                    "INSERT INTO trash VALUES(?,?,?,?,?,?)",
                    (uuid4().hex[:12], "conversation", conv_id, conv["title"], json.dumps(conv, ensure_ascii=False), _now_iso()),
                )
            db.execute("DELETE FROM conversations WHERE id=?", (conv_id,))
        return True

    def search_conversations(self, query: str) -> list[dict]:
        q = f"%{query.strip().lower()}%"
        with closing(sqlite3.connect(self.path)) as db:
            rows = db.execute(
                "SELECT id, title, topic, archived, summary, updated_at FROM conversations "
                "WHERE lower(title) LIKE ? OR lower(topic) LIKE ? OR lower(messages_json) LIKE ? "
                "ORDER BY updated_at DESC LIMIT 20",
                (q, q, q),
            ).fetchall()
        return [
            {"id": r[0], "title": r[1], "topic": r[2], "archived": bool(r[3]), "summary": r[4], "updated_at": r[5]}
            for r in rows
        ]

    # ---------- Simulaciones científicas persistentes ----------
    def save_simulation(self, sim_spec: dict) -> dict:
        sim_id = sim_spec.get("id") or uuid4().hex[:12]
        now = _now_iso()
        sim_spec = dict(sim_spec, id=sim_id, saved=True)
        with closing(sqlite3.connect(self.path)) as db, db:
            db.execute(
                "INSERT OR REPLACE INTO simulations VALUES(?,?,?,?,?,?)",
                (
                    sim_id,
                    sim_spec.get("title", sim_spec.get("phenomenon", "Simulación"))[:140],
                    sim_spec.get("discipline", "Física")[:80],
                    json.dumps(sim_spec, ensure_ascii=False),
                    sim_spec.get("created_at") or now,
                    now,
                ),
            )
        return sim_spec

    def list_simulations(self) -> list[dict]:
        with closing(sqlite3.connect(self.path)) as db:
            rows = db.execute("SELECT id, title, discipline, updated_at FROM simulations ORDER BY updated_at DESC LIMIT 40").fetchall()
        return [{"id": r[0], "title": r[1], "discipline": r[2], "updated_at": r[3]} for r in rows]

    def get_simulation(self, sim_id: str) -> dict | None:
        with closing(sqlite3.connect(self.path)) as db:
            row = db.execute("SELECT spec_json FROM simulations WHERE id=?", (sim_id,)).fetchone()
        return json.loads(row[0]) if row else None

    def delete_simulation(self, sim_id: str, *, to_trash: bool = True) -> bool:
        sim = self.get_simulation(sim_id)
        if not sim:
            return False
        with closing(sqlite3.connect(self.path)) as db, db:
            if to_trash:
                db.execute(
                    "INSERT INTO trash VALUES(?,?,?,?,?,?)",
                    (uuid4().hex[:12], "simulation", sim_id, sim.get("title", sim_id), json.dumps(sim, ensure_ascii=False), _now_iso()),
                )
            db.execute("DELETE FROM simulations WHERE id=?", (sim_id,))
        return True

    # ---------- Papelera recuperable ----------
    def list_trash(self) -> list[dict]:
        with closing(sqlite3.connect(self.path)) as db:
            rows = db.execute("SELECT id, kind, original_id, title, deleted_at FROM trash ORDER BY deleted_at DESC LIMIT 40").fetchall()
        return [{"id": r[0], "kind": r[1], "original_id": r[2], "title": r[3], "deleted_at": r[4]} for r in rows]

    def restore_trash(self, trash_id: str) -> dict | None:
        with closing(sqlite3.connect(self.path)) as db, db:
            row = db.execute("SELECT kind, original_id, title, payload_json FROM trash WHERE id=?", (trash_id,)).fetchone()
            if not row:
                return None
            kind, orig_id, title, payload_json = row
            if kind == "card":
                db.execute("INSERT OR REPLACE INTO cards VALUES(?,?,?)", (orig_id, title, payload_json))
            elif kind == "simulation":
                spec = json.loads(payload_json)
                now = _now_iso()
                db.execute("INSERT OR REPLACE INTO simulations VALUES(?,?,?,?,?,?)", (orig_id, title, spec.get("discipline", "Física"), payload_json, now, now))
            elif kind == "conversation":
                conv = json.loads(payload_json)
                now = _now_iso()
                db.execute(
                    "INSERT OR REPLACE INTO conversations VALUES(?,?,?,?,?,?,?,?)",
                    (orig_id, conv.get("title", title), conv.get("topic", ""), 0, conv.get("summary", ""), json.dumps(conv.get("messages", []), ensure_ascii=False), conv.get("created_at", now), now),
                )
            db.execute("DELETE FROM trash WHERE id=?", (trash_id,))
            return {"restored": True, "kind": kind, "original_id": orig_id, "title": title}

    def restore_from_trash(self, trash_id: str) -> dict | None:
        return self.restore_trash(trash_id)

    # ---------- Registro de acciones ejecutadas ----------
    def log_action(self, execution_id: str, tool: str, permission: str, args: dict, result: dict):
        compact_result = {
            "ok": bool(result.get("ok", True)),
            "summary": str(result.get("summary", ""))[:500],
            "error": str(result.get("error", ""))[:300],
            "requires_confirmation": bool(result.get("requires_confirmation", False)),
            "deduplicated": bool(result.get("deduplicated", False)),
        }
        with closing(sqlite3.connect(self.path)) as db, db:
            db.execute(
                "INSERT INTO action_log VALUES(?,?,?,?,?,?,?)",
                (
                    uuid4().hex[:12],
                    execution_id,
                    tool,
                    permission,
                    json.dumps(args, ensure_ascii=False)[:2000],
                    json.dumps(compact_result, ensure_ascii=False),
                    _now_iso(),
                ),
            )

    def recent_actions(self, limit: int = 25) -> list[dict]:
        with closing(sqlite3.connect(self.path)) as db:
            rows = db.execute(
                "SELECT execution_id, tool, permission, args_json, result_json, created_at FROM action_log ORDER BY created_at DESC LIMIT ?",
                (limit,),
            ).fetchall()
        out = []
        for r in rows:
            try:
                args_obj = json.loads(r[3])
            except Exception:
                args_obj = {"raw": str(r[3])[:200]}
            try:
                res_obj = json.loads(r[4])
            except Exception:
                res_obj = {"raw": str(r[4])[:200]}
            out.append({
                "execution_id": r[0], "tool": r[1], "permission": r[2],
                "args": args_obj, "result": res_obj, "created_at": r[5],
            })
        return out

    def list_action_log(self, limit: int = 25) -> list[dict]:
        return self.recent_actions(limit)

    # ---------- Registro de consumo y presupuesto (tokens y costo USD) ----------
    def record_usage(self, provider: str, model: str, tokens_in: int, tokens_out: int, cost_usd: float):
        with closing(sqlite3.connect(self.path)) as db, db:
            db.execute(
                "INSERT INTO usage_ledger(day, provider, model, tokens_in, tokens_out, cost_usd, created_at) VALUES(?,?,?,?,?,?,?)",
                (_today_str(), provider, model, int(tokens_in), int(tokens_out), float(cost_usd), _now_iso()),
            )

    def usage_summary(self) -> dict:
        today = _today_str()
        month = _month_prefix() + "%"
        with closing(sqlite3.connect(self.path)) as db:
            d_in, d_out, d_req, d_cost = db.execute(
                "SELECT COALESCE(SUM(tokens_in),0), COALESCE(SUM(tokens_out),0), COUNT(*), COALESCE(SUM(cost_usd),0) FROM usage_ledger WHERE day=?",
                (today,),
            ).fetchone()
            m_in, m_out, m_req, m_cost = db.execute(
                "SELECT COALESCE(SUM(tokens_in),0), COALESCE(SUM(tokens_out),0), COUNT(*), COALESCE(SUM(cost_usd),0) FROM usage_ledger WHERE day LIKE ?",
                (month,),
            ).fetchone()
        return {
            "today": {"tokens_in": d_in, "tokens_out": d_out, "tokens_total": d_in + d_out, "requests": d_req, "cost_usd": round(d_cost, 6)},
            "month": {"tokens_in": m_in, "tokens_out": m_out, "tokens_total": m_in + m_out, "requests": m_req, "cost_usd": round(m_cost, 6)},
        }

    # ---------- Recuperación selectiva de memoria (NO volcar toda la BD en cada turno) ----------
    def retrieve_relevant_context(self, query: str, *, include_personal_profile: bool = True) -> dict:
        tokens = [w for w in re.findall(r"[a-zA-Záéíóúüñ]{4,}", query.lower()) if w not in {"como", "para", "sobre", "cual", "porque", "quiero", "puedes", "explica", "demuestra"}]
        snippets: list[str] = []
        matched_cards: list[dict] = []
        matched_convs: list[dict] = []

        if include_personal_profile:
            sp = self.read_structured_profile()["profile"]
            direct = sp.get("direct_info", {})
            prefs = sp.get("confirmed_preferences", {})
            if direct.get("name"):
                snippets.append(f"Usuario: {direct['name']} ({direct.get('cultural_context', '')}).")
            if prefs.get("learning_style"):
                snippets.append(f"Preferencia pedagógica confirmada: {prefs['learning_style']}")
            legacy = self.read().get("note", "").strip()
            if legacy:
                snippets.append(f"Nota del usuario: {legacy[:320]}")

        learning = self.read_learning()
        for key, label in (("confirmed", "Confirmado"), ("difficulty", "Dificultades"), ("pending", "Pendientes")):
            val = (learning.get(key) or "").strip()
            if val and (not tokens or any(t in val.lower() for t in tokens)):
                snippets.append(f"{label}: {val[:240]}")

        if tokens:
            for tok in tokens[:3]:
                for c in self.search_conversations(tok)[:2]:
                    if c["id"] not in {m["id"] for m in matched_convs}:
                        matched_convs.append(c)
            for card_row in self.list_cards()[:20]:
                if any(t in card_row["title"].lower() for t in tokens):
                    matched_cards.append(card_row)
                    if len(matched_cards) >= 2:
                        break
            if matched_convs:
                snippets.append("Conversaciones previas relacionadas: " + "; ".join(f"{c['title']}" for c in matched_convs[:2]))
            if matched_cards:
                snippets.append("Tarjetas guardadas relacionadas: " + "; ".join(c["title"] for c in matched_cards[:2]))

        # Recuperar memorias estructuradas relevantes (5 categorías, con distinción epistémica)
        mems = self.query_memories(query=query if tokens else "", limit=6)
        if mems:
            mem_lines = [f"[{m['category']}/{m['epistemic_type']}] {m['content']}" for m in mems[:4]]
            snippets.append("Memoria estructurada relevante:\n- " + "\n- ".join(mem_lines))

        return {
            "context_text": "\n".join(snippets).strip(),
            "learning": learning,
            "matched_conversations": matched_convs,
            "matched_cards": matched_cards,
            "structured_memories": mems,
        }

    # ---------- Personalidad configurable persistente (Sección 12) ----------
    def read_personality_config(self) -> dict[str, Any]:
        with closing(sqlite3.connect(self.path)) as db:
            row = db.execute("SELECT payload FROM personality_config WHERE id=1").fetchone()
        data = dict(DEFAULT_PERSONALITY_CONFIG)
        if row:
            try:
                data.update(json.loads(row[0]))
            except Exception:
                pass
        return data

    def update_personality_config(self, patch: dict[str, Any]) -> dict[str, Any]:
        cur = self.read_personality_config()
        float_keys = {
            "critical_thinking", "formality", "humor", "spontaneity",
            "initiative", "regional_slang", "pedagogical_depth", "brevity",
        }
        for k, v in (patch or {}).items():
            if k in float_keys:
                cur[k] = round(max(0.0, min(1.0, float(v))), 2)
            elif k == "address_style":
                val = str(v).strip().lower()
                if val in {"jefe", "senor_juan", "juan", "parce"}:
                    cur[k] = val
            elif k in {"quiet_hours_start", "quiet_hours_end"}:
                cur[k] = max(0, min(23, int(v)))
            elif k == "min_initiative_interval_s":
                cur[k] = max(15, min(3600, int(v)))
        with closing(sqlite3.connect(self.path)) as db, db:
            db.execute(
                "UPDATE personality_config SET payload=?, updated_at=? WHERE id=1",
                (json.dumps(cur, ensure_ascii=False), _now_iso()),
            )
        return cur

    # ---------- Memoria adaptativa en 5 categorías (Secciones 13-16) ----------
    def record_memory(
        self,
        *,
        category: str,
        content: str,
        epistemic_type: str = "user_provided",
        mem_key: str = "",
        source: str = "interaction",
        supersedes_id: str = "",
        reviewed: bool = False,
    ) -> dict[str, Any]:
        cat = category if category in VALID_MEMORY_CATEGORIES else "semantic"
        ep = epistemic_type if epistemic_type in VALID_EPISTEMIC_TYPES else "user_provided"
        mid = uuid4().hex[:12]
        now = _now_iso()
        with closing(sqlite3.connect(self.path)) as db, db:
            if mem_key:
                # Mantener trazabilidad marcando el registro anterior con la misma clave como sustituido
                prev = db.execute(
                    "SELECT id FROM structured_memories WHERE mem_key=? AND active=1 ORDER BY updated_at DESC LIMIT 1",
                    (mem_key,),
                ).fetchone()
                if prev and not supersedes_id:
                    supersedes_id = prev[0]
                if prev:
                    db.execute("UPDATE structured_memories SET active=0, updated_at=? WHERE id=?", (now, prev[0]))
            elif supersedes_id:
                db.execute("UPDATE structured_memories SET active=0, updated_at=? WHERE id=?", (now, supersedes_id))
            db.execute(
                "INSERT INTO structured_memories VALUES (?,?,?,?,?,?,?,?,?,?,?)",
                (mid, cat, mem_key.strip()[:80], content.strip()[:1200], ep, source[:60], supersedes_id, 1, 1 if reviewed else 0, now, now),
            )
        return {
            "id": mid, "category": cat, "mem_key": mem_key, "content": content.strip()[:1200],
            "epistemic_type": ep, "source": source, "supersedes_id": supersedes_id,
            "active": True, "reviewed": bool(reviewed), "created_at": now, "updated_at": now,
        }

    def query_memories(
        self,
        *,
        query: str = "",
        category: str = "",
        include_inactive: bool = False,
        limit: int = 20,
    ) -> list[dict[str, Any]]:
        sql = "SELECT id, category, mem_key, content, epistemic_type, source, supersedes_id, active, reviewed, created_at, updated_at FROM structured_memories"
        conds = []
        params: list[Any] = []
        if not include_inactive:
            conds.append("active=1")
        if category and category in VALID_MEMORY_CATEGORIES:
            conds.append("category=?")
            params.append(category)
        if conds:
            sql += " WHERE " + " AND ".join(conds)
        sql += " ORDER BY updated_at DESC LIMIT 100"
        with closing(sqlite3.connect(self.path)) as db:
            rows = db.execute(sql, params).fetchall()
        items = [
            {
                "id": r[0], "category": r[1], "mem_key": r[2], "content": r[3],
                "epistemic_type": r[4], "source": r[5], "supersedes_id": r[6],
                "active": bool(r[7]), "reviewed": bool(r[8]), "created_at": r[9], "updated_at": r[10],
            }
            for r in rows
        ]
        q_tokens = [w for w in re.findall(r"[a-zA-Záéíóúüñ0-9]{3,}", (query or "").lower()) if w not in {"como", "para", "sobre", "cual", "que", "con", "los", "las"}]
        if q_tokens:
            scored = []
            for it in items:
                hay = (it["content"] + " " + it["mem_key"] + " " + it["category"]).lower()
                score = sum(1 for t in q_tokens if t in hay)
                if score > 0:
                    scored.append((score, it))
            scored.sort(key=lambda x: x[0], reverse=True)
            return [it for _, it in scored[:limit]]
        return items[:limit]

    def correct_memory(self, *, old_query_or_id: str, new_content: str, category: str = "", epistemic_type: str = "user_provided") -> dict[str, Any]:
        existing = None
        all_active = self.query_memories(limit=100)
        for it in all_active:
            if it["id"] == old_query_or_id or (old_query_or_id and old_query_or_id.lower() in (it["mem_key"] + " " + it["content"]).lower()):
                existing = it
                break
        return self.record_memory(
            category=category or (existing["category"] if existing else "user"),
            content=new_content,
            epistemic_type=epistemic_type,
            mem_key=(existing["mem_key"] if existing else ""),
            source="user_correction",
            supersedes_id=(existing["id"] if existing else ""),
            reviewed=True,
        )

    def delete_memory(self, memory_id: str) -> bool:
        with closing(sqlite3.connect(self.path)) as db, db:
            cur = db.execute("UPDATE structured_memories SET active=0, updated_at=? WHERE id=?", (_now_iso(), memory_id))
            return cur.rowcount == 1

    def export_reviewed_examples(self) -> list[dict[str, Any]]:
        """Prepara exportación limpia de ejemplos y memorias revisadas (sin reentrenamiento automático en RPi)."""
        mems = [m for m in self.query_memories(limit=200) if m["reviewed"]]
        return [{"category": m["category"], "epistemic_type": m["epistemic_type"], "content": m["content"], "updated_at": m["updated_at"]} for m in mems]

    # ---------- Configuración de apariencia visual persistente y presets (Secciones 23-24) ----------
    def read_appearance_config(self) -> dict[str, Any]:
        with closing(sqlite3.connect(self.path)) as db:
            row = db.execute("SELECT payload FROM appearance_config WHERE id=1").fetchone()
        data = dict(DEFAULT_APPEARANCE_CONFIG)
        if row:
            try:
                data.update(json.loads(row[0]))
            except Exception:
                pass
        return data

    def update_appearance_config(self, patch: dict[str, Any]) -> dict[str, Any]:
        cur = self.read_appearance_config()
        if "ring_count" in patch and patch["ring_count"] is not None:
            cur["ring_count"] = max(3, min(9, int(patch["ring_count"])))
        if "ring_color" in patch and patch["ring_color"] is not None:
            cur["ring_color"] = str(patch["ring_color"]).strip()[:40]
        if "eye_color" in patch and patch["eye_color"] is not None:
            cur["eye_color"] = str(patch["eye_color"]).strip()[:40]
        if "background" in patch and patch["background"] is not None:
            cur["background"] = str(patch["background"]).strip().lower()[:40]
        if "rotation_speed" in patch and patch["rotation_speed"] is not None:
            cur["rotation_speed"] = round(max(0.15, min(2.8, float(patch["rotation_speed"]))), 2)
        if "glow" in patch and patch["glow"] is not None:
            cur["glow"] = round(max(0.2, min(2.2, float(patch["glow"]))), 2)
        if "quality" in patch and patch["quality"] is not None:
            q = str(patch["quality"]).strip().lower()
            if q in {"auto", "embedded", "rpi5", "eco", "balanced", "desktop", "high"}:
                cur["quality"] = q
        if "scale" in patch and patch["scale"] is not None:
            cur["scale"] = round(max(0.65, min(1.35, float(patch["scale"]))), 2)
        if "particle_density" in patch and patch["particle_density"] is not None:
            cur["particle_density"] = round(max(0.0, min(1.5, float(patch["particle_density"]))), 2)
        if "expressive_intensity" in patch and patch["expressive_intensity"] is not None:
            cur["expressive_intensity"] = round(max(0.0, min(1.8, float(patch["expressive_intensity"]))), 2)
        if "blink_rate" in patch and patch["blink_rate"] is not None:
            cur["blink_rate"] = round(max(0.2, min(2.0, float(patch["blink_rate"]))), 2)
        if "dynamism" in patch and patch["dynamism"] is not None:
            cur["dynamism"] = round(max(0.2, min(2.0, float(patch["dynamism"]))), 2)
        with closing(sqlite3.connect(self.path)) as db, db:
            db.execute(
                "UPDATE appearance_config SET payload=?, updated_at=? WHERE id=1",
                (json.dumps(cur, ensure_ascii=False), _now_iso()),
            )
        return cur

    def reset_appearance_config(self) -> dict[str, Any]:
        return self.update_appearance_config(dict(DEFAULT_APPEARANCE_CONFIG))

    def save_appearance_preset(self, name: str, config_override: dict[str, Any] | None = None) -> dict[str, Any]:
        key = re.sub(r"\s+", "_", name.strip().lower())[:48] or "personalizado"
        cfg = config_override or self.read_appearance_config()
        with closing(sqlite3.connect(self.path)) as db, db:
            db.execute(
                "INSERT INTO appearance_presets(name, payload, updated_at) VALUES(?,?,?) "
                "ON CONFLICT(name) DO UPDATE SET payload=excluded.payload, updated_at=excluded.updated_at",
                (key, json.dumps(cfg, ensure_ascii=False), _now_iso()),
            )
        return {"name": key, "config": cfg}

    def load_appearance_preset(self, name: str) -> dict[str, Any] | None:
        key = re.sub(r"\s+", "_", name.strip().lower())[:48]
        with closing(sqlite3.connect(self.path)) as db:
            row = db.execute("SELECT payload FROM appearance_presets WHERE name=?", (key,)).fetchone()
        if not row:
            return None
        cfg = json.loads(row[0])
        return self.update_appearance_config(cfg)

    def list_appearance_presets(self) -> list[dict[str, Any]]:
        with closing(sqlite3.connect(self.path)) as db:
            rows = db.execute("SELECT name, payload, updated_at FROM appearance_presets ORDER BY updated_at DESC").fetchall()
        return [{"name": r[0], "config": json.loads(r[1]), "updated_at": r[2]} for r in rows]

    # ---------- Configuración general (zona horaria, etc.) ----------
    def get_setting(self, key: str, default: str = "") -> str:
        with closing(sqlite3.connect(self.path)) as db:
            row = db.execute("SELECT value FROM system_settings WHERE key=?", (key,)).fetchone()
        return row[0] if row else default

    def set_setting(self, key: str, value: str) -> str:
        with closing(sqlite3.connect(self.path)) as db, db:
            db.execute(
                "INSERT INTO system_settings(key, value, updated_at) VALUES(?,?,?) "
                "ON CONFLICT(key) DO UPDATE SET value=excluded.value, updated_at=excluded.updated_at",
                (key, str(value), _now_iso()),
            )
        return str(value)
