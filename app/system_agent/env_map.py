"""SERAPH Digital Environment Map (Sección 29).

Representación persistente y estructurada del entorno digital autorizado del usuario:
- Aplicaciones descubiertas, repositorios Git, carpetas autorizadas, scripts, simulaciones,
  documentos, sesiones de trabajo e investigaciones de Neural Archive.
- Vincula recursos con Neural Archive SIN duplicar archivos originales.
- Detecta traslados/renombrados mediante SHA-256 y registra incidencias honestas cuando un archivo desaparece.
"""
from __future__ import annotations

import contextlib
import hashlib
import json
import os
import sqlite3
import threading
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from app.neural_archive.engine import NeuralArchiveEngine
    from .apps import WindowsAppManager
    from .files import AuthorizedFileManager
    from .permissions import PermissionManager


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


class DigitalEnvironmentMap:
    """Mapa persistente del ecosistema digital local enlazado con Neural Archive."""

    def __init__(
        self,
        permissions: PermissionManager,
        files: AuthorizedFileManager,
        apps: WindowsAppManager,
        *,
        archive_engine: NeuralArchiveEngine | None = None,
        db_path: Path | None = None,
    ):
        self.permissions = permissions
        self.files = files
        self.apps = apps
        self.archive_engine = archive_engine
        self.db_path = Path(db_path or (permissions.state_dir / "digital_env_map.sqlite3"))
        self._lock = threading.RLock()
        self._init_db()

    @contextlib.contextmanager
    def _connect(self):
        conn = sqlite3.connect(str(self.db_path), timeout=15.0, check_same_thread=False)
        conn.row_factory = sqlite3.Row
        try:
            conn.execute("PRAGMA journal_mode=WAL")
            conn.execute("PRAGMA synchronous=NORMAL")
            yield conn
            conn.commit()
        except Exception:
            conn.rollback()
            raise
        finally:
            conn.close()

    def _init_db(self) -> None:
        with self._lock, self._connect() as conn:
            conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS env_resources (
                    resource_id TEXT PRIMARY KEY,
                    kind TEXT NOT NULL,
                    name TEXT NOT NULL,
                    path TEXT NOT NULL DEFAULT '',
                    sha256 TEXT NOT NULL DEFAULT '',
                    status TEXT NOT NULL DEFAULT 'available',
                    archive_project_id TEXT NOT NULL DEFAULT '',
                    meta_json TEXT NOT NULL DEFAULT '{}',
                    updated_utc TEXT NOT NULL
                );
                CREATE INDEX IF NOT EXISTS idx_env_kind ON env_resources(kind);
                CREATE INDEX IF NOT EXISTS idx_env_proj ON env_resources(archive_project_id);

                CREATE TABLE IF NOT EXISTS env_incidents (
                    incident_id TEXT PRIMARY KEY,
                    resource_id TEXT NOT NULL,
                    kind TEXT NOT NULL,
                    old_path TEXT NOT NULL,
                    new_path TEXT NOT NULL DEFAULT '',
                    detail TEXT NOT NULL,
                    ts_utc TEXT NOT NULL
                );
                """
            )

    def _stable_id(self, kind: str, key: str) -> str:
        return f"res-{kind[:4]}-{hashlib.sha1(key.lower().encode('utf-8')).hexdigest()[:10]}"

    def register_resource(
        self,
        *,
        kind: str,
        name: str,
        path: str = "",
        sha256: str = "",
        archive_project_id: str = "",
        meta: dict[str, Any] | None = None,
        resource_id: str | None = None,
    ) -> dict[str, Any]:
        rid = resource_id or self._stable_id(kind, path or name)
        now = _utc_now()
        with self._lock, self._connect() as conn:
            conn.execute(
                """
                INSERT OR REPLACE INTO env_resources
                (resource_id, kind, name, path, sha256, status, archive_project_id, meta_json, updated_utc)
                VALUES (?, ?, ?, ?, ?, 'available', ?, ?, ?)
                """,
                (rid, kind, name, path, sha256, archive_project_id, json.dumps(meta or {}, ensure_ascii=False), now),
            )
        return {"ok": True, "resource_id": rid, "kind": kind, "name": name, "path": path, "archive_project_id": archive_project_id}

    def reconcile_tracked_files(self) -> dict[str, Any]:
        """Verifica archivos rastreados: actualiza rutas si se movieron (por SHA-256) o registra incidencia si faltan."""
        repaired = 0
        missing = 0
        incidents: list[dict[str, Any]] = []
        now = _utc_now()

        with self._lock, self._connect() as conn:
            tracked = conn.execute(
                "SELECT resource_id, kind, name, path, sha256 FROM env_resources WHERE path != '' AND kind IN ('script', 'simulation', 'document', 'file')"
            ).fetchall()
            for r in tracked:
                p = Path(r["path"])
                if p.exists():
                    conn.execute("UPDATE env_resources SET status = 'available', updated_utc = ? WHERE resource_id = ?", (now, r["resource_id"]))
                    continue

                # Intentar localizar por SHA-256 en el índice autorizado
                relocated_path = ""
                if r["sha256"]:
                    with self.files._connect() as fconn:
                        hit = fconn.execute("SELECT path FROM indexed_files WHERE sha256 = ? LIMIT 1", (r["sha256"],)).fetchone()
                        if hit and Path(hit["path"]).exists():
                            relocated_path = hit["path"]

                inc_id = f"inc-{uuid.uuid4().hex[:10]}"
                if relocated_path:
                    conn.execute(
                        "UPDATE env_resources SET path = ?, status = 'relocated', updated_utc = ? WHERE resource_id = ?",
                        (relocated_path, now, r["resource_id"]),
                    )
                    detail = f"Archivo reubicado detectado por hash SHA-256: '{r['path']}' -> '{relocated_path}'."
                    conn.execute(
                        "INSERT INTO env_incidents (incident_id, resource_id, kind, old_path, new_path, detail, ts_utc) VALUES (?, ?, 'relocated', ?, ?, ?, ?)",
                        (inc_id, r["resource_id"], r["path"], relocated_path, detail, now),
                    )
                    repaired += 1
                    incidents.append({"incident_id": inc_id, "kind": "relocated", "old_path": r["path"], "new_path": relocated_path})
                else:
                    conn.execute("UPDATE env_resources SET status = 'missing', updated_utc = ? WHERE resource_id = ?", (now, r["resource_id"]))
                    detail = f"Recurso no localizado en disco: '{r['path']}' (no se inventa ubicación)."
                    conn.execute(
                        "INSERT INTO env_incidents (incident_id, resource_id, kind, old_path, new_path, detail, ts_utc) VALUES (?, ?, 'missing', ?, '', ?, ?)",
                        (inc_id, r["resource_id"], r["path"], detail, now),
                    )
                    missing += 1
                    incidents.append({"incident_id": inc_id, "kind": "missing", "old_path": r["path"]})
        return {"ok": True, "relocated": repaired, "missing": missing, "incidents": incidents}

    def refresh_map(self, *, reindex_files: bool = True) -> dict[str, Any]:
        """Actualiza el mapa completo con aplicaciones, repositorios Git, carpetas, scripts/simulaciones y Neural Archive."""
        t0 = time.perf_counter()
        if reindex_files:
            self.files.index_authorized_roots()

        pol = self.permissions.get_policy()
        roots = list(pol.get("authorized_roots") or [])
        counts = {"apps": 0, "folders": 0, "repos": 0, "scripts": 0, "simulations": 0, "documents": 0, "research": 0}

        # 1. Aplicaciones y herramientas científicas realmente descubiertas
        caps = self.apps.discover_capabilities()
        for app_key, info in (caps.get("tools") or {}).items():
            if info.get("available"):
                self.register_resource(kind="app", name=app_key, path=str(info.get("path") or ""), meta=info)
                counts["apps"] += 1

        # 2. Carpetas autorizadas y repositorios Git
        for r_str in roots:
            rp = Path(r_str)
            if not rp.is_dir():
                continue
            self.register_resource(kind="folder", name=rp.name, path=str(rp.resolve()))
            counts["folders"] += 1
            if (rp / ".git").exists():
                self.register_resource(kind="repo", name=rp.name, path=str(rp.resolve()), archive_project_id="project-seraph" if "seraph" in rp.name.lower() else "")
                counts["repos"] += 1

        # 3. Scripts, simulaciones y documentos científicos destacados del índice autorizado (sin duplicar archivos)
        with self.files._connect() as fconn:
            code_rows = fconn.execute(
                "SELECT file_id, path, name, ext, category, sha256, snippet, project_hint FROM indexed_files "
                "WHERE ext IN ('.py', '.m', '.ipynb', '.fits', '.pdf', '.txt', '.csv', '.json', '.docx', '.xlsx') LIMIT 600"
            ).fetchall()
        for row in code_rows:
            low_all = f"{row['name']} {row['snippet'][:800]}".lower()
            is_code = row["ext"] in {".py", ".m", ".ipynb", ".fits"}
            is_sim = is_code and any(k in low_all for k in ("runge", "rk4", "nbody", "orbit", "simulat", "higgs", "pendul", "schrodinger", "spherex", "kepler"))
            kind = "simulation" if is_sim else ("script" if is_code else "document")
            proj_id = ""
            if "spherex" in low_all or "kronox" in low_all or "ic 1805" in low_all:
                proj_id = "project-astral-sentinels-spherex"
            elif "phi" in low_all and "gravit" in low_all:
                proj_id = "project-phi"
            elif "orbit" in low_all or "nbody" in low_all or "asteroid" in low_all:
                proj_id = "project-nasa-2025"
            elif "seraph" in str(row["path"]).lower():
                proj_id = "project-seraph"
            self.register_resource(
                kind=kind,
                name=row["name"],
                path=row["path"],
                sha256=row["sha256"],
                archive_project_id=proj_id,
                meta={"category": row["category"], "project_hint": row["project_hint"]},
            )
            counts["simulations" if is_sim else ("scripts" if is_code else "documents")] += 1

        # 4. Proyectos e investigaciones de Neural Archive
        if self.archive_engine is not None:
            for proj in self.archive_engine.list_projects():
                self.register_resource(
                    kind="research" if proj["entity_type"] == "research-project" else "project",
                    name=proj["title"],
                    path=proj["rel_path"],
                    archive_project_id=proj["project_id"],
                    meta={"domain": proj["domain"], "status": proj.get("project_state") or proj["status"]},
                )
                counts["research"] += 1

        rec = self.reconcile_tracked_files()
        return {
            "ok": True,
            "counts": counts,
            "reconcile": rec,
            "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 2),
        }

    def get_map_snapshot(self, *, kind: str | None = None, project_id: str | None = None, limit: int = 200) -> dict[str, Any]:
        clauses = ["1=1"]
        params: list[Any] = []
        if kind:
            clauses.append("kind = ?")
            params.append(kind)
        if project_id:
            clauses.append("LOWER(archive_project_id) = LOWER(?)")
            params.append(project_id)
        params.append(max(1, min(1000, int(limit))))
        with self._lock, self._connect() as conn:
            resources = [
                {
                    "resource_id": r["resource_id"],
                    "kind": r["kind"],
                    "name": r["name"],
                    "path": r["path"],
                    "sha256": r["sha256"],
                    "status": r["status"],
                    "archive_project_id": r["archive_project_id"],
                    "meta": json.loads(r["meta_json"] or "{}"),
                    "updated_utc": r["updated_utc"],
                }
                for r in conn.execute(f"SELECT * FROM env_resources WHERE {' AND '.join(clauses)} ORDER BY kind, name LIMIT ?", params).fetchall()
            ]
            incidents = [
                dict(r)
                for r in conn.execute("SELECT * FROM env_incidents ORDER BY ts_utc DESC LIMIT 40").fetchall()
            ]
        return {"ok": True, "count": len(resources), "resources": resources, "incidents": incidents}

    def get_project_digital_context(self, project_id_or_query: str) -> dict[str, Any]:
        """Recupera el árbol completo de recursos locales + notas de Neural Archive de un proyecto."""
        q = str(project_id_or_query or "").strip()
        archive_notes: list[dict[str, Any]] = []
        resolved_pid = q
        if self.archive_engine is not None:
            hits = self.archive_engine.search(q, limit=8, emit_events=False).get("results") or []
            archive_notes = [{"note_id": h["note_id"], "title": h["title"], "rel_path": h["rel_path"], "domain": h["domain"]} for h in hits]
            for proj in self.archive_engine.list_projects():
                if q.lower() in proj["project_id"].lower() or q.lower() in proj["title"].lower():
                    resolved_pid = proj["project_id"]
                    break
        snap = self.get_map_snapshot(project_id=resolved_pid, limit=80)
        file_hits = self.files.search_files(q, limit=25).get("files") or []
        return {
            "ok": True,
            "query": q,
            "project_id": resolved_pid,
            "archive_notes": archive_notes,
            "mapped_resources": snap["resources"],
            "matching_files": file_hits,
            "incidents": snap["incidents"],
        }
