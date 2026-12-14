"""Administrador e indexador autorizado del sistema de archivos para SERAPH Desktop (Sección 28.3).

- Opera únicamente dentro de ubicaciones autorizadas explícitamente por el usuario (`authorized_roots`).
- Excluye estrictamente credenciales, claves privadas, archivos `.env`, directorios de sistema y cachés pesados.
- Soporta búsqueda por nombre y contenido (p. ej. simulaciones con Runge-Kutta), lectura segura, organización,
  detección de duplicados por SHA-256, renombrado/traslado reversible y papelera recuperable.
"""
from __future__ import annotations

import contextlib
import hashlib
import json
import os
import re
import shutil
import sqlite3
import threading
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from .permissions import AuthorityLevel, PermissionDeniedError, PermissionManager

_TEXT_EXTENSIONS = frozenset(
    {
        ".py", ".m", ".ipynb", ".md", ".txt", ".json", ".yaml", ".yml", ".toml",
        ".js", ".ts", ".jsx", ".tsx", ".html", ".css", ".c", ".cpp", ".h", ".hpp",
        ".v", ".sv", ".ino", ".csv", ".tsv", ".tex", ".bib", ".ps1", ".bat", ".sh",
    }
)

_CATEGORY_BY_EXT: dict[str, str] = {
    ".py": "script-python",
    ".m": "script-matlab",
    ".slx": "model-simulink",
    ".ipynb": "notebook-jupyter",
    ".md": "document-markdown",
    ".pdf": "document-pdf",
    ".tex": "document-latex",
    ".fits": "data-astronomy-fits",
    ".fit": "data-astronomy-fits",
    ".csv": "data-tabular",
    ".json": "data-json",
    ".step": "cad-model",
    ".stp": "cad-model",
    ".stl": "cad-model",
    ".glb": "model-3d",
    ".v": "hdl-verilog",
    ".ino": "embedded-arduino",
    ".cpp": "code-cpp",
    ".c": "code-c",
    ".ts": "code-typescript",
    ".js": "code-javascript",
}


def _sha256_file(path: Path, max_bytes: int = 8 * 1024 * 1024) -> str:
    h = hashlib.sha256()
    read_total = 0
    with path.open("rb") as fh:
        while read_total < max_bytes:
            chunk = fh.read(65536)
            if not chunk:
                break
            h.update(chunk)
            read_total += len(chunk)
    return h.hexdigest()


class AuthorizedFileManager:
    """Índice SQLite incremental y operaciones seguras sobre directorios autorizados del PC."""

    def __init__(self, permissions: PermissionManager, *, db_path: Path | None = None):
        self.permissions = permissions
        self.db_path = Path(db_path or (permissions.state_dir / "fs_index.sqlite3"))
        self.trash_dir = permissions.state_dir / "fs_trash"
        self.trash_dir.mkdir(parents=True, exist_ok=True)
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
                CREATE TABLE IF NOT EXISTS indexed_files (
                    file_id TEXT PRIMARY KEY,
                    path TEXT UNIQUE NOT NULL,
                    root TEXT NOT NULL,
                    name TEXT NOT NULL,
                    ext TEXT NOT NULL,
                    category TEXT NOT NULL,
                    size_bytes INTEGER NOT NULL,
                    mtime_ns INTEGER NOT NULL,
                    sha256 TEXT NOT NULL DEFAULT '',
                    snippet TEXT NOT NULL DEFAULT '',
                    project_hint TEXT NOT NULL DEFAULT '',
                    indexed_ts REAL NOT NULL
                );
                CREATE INDEX IF NOT EXISTS idx_fs_name ON indexed_files(name);
                CREATE INDEX IF NOT EXISTS idx_fs_sha ON indexed_files(sha256);
                CREATE INDEX IF NOT EXISTS idx_fs_ext ON indexed_files(ext);
                """
            )

    def _require_authorized_path(self, path: Path | str, *, action: str) -> Path:
        resolved = Path(path).resolve()
        if self.permissions.is_secret_or_excluded(resolved):
            raise PermissionDeniedError(
                f"Acceso bloqueado a archivo o ubicación sensible/excluida: '{resolved}'.",
                level=5,
                action=action,
                reason="secret_or_excluded_path",
            )
        if not self.permissions.is_path_authorized(resolved):
            raise PermissionDeniedError(
                f"La ruta '{resolved}' está fuera de las ubicaciones autorizadas por el usuario.",
                level=4,
                action=action,
                reason="path_not_authorized",
            )
        return resolved

    def index_authorized_roots(self, *, max_files_per_root: int = 4000, origin: str = "user") -> dict[str, Any]:
        """Indexa incrementalmente archivos autorizados excluyendo credenciales, secretos y directorios excluidos."""
        self.permissions.authorize("os.index_files", AuthorityLevel.L1_OBSERVE, origin=origin, mutating=False)
        t0 = time.perf_counter()
        pol = self.permissions.get_policy()
        roots = list(pol.get("authorized_roots") or [])
        excluded_dirs = {d.lower() for d in (pol.get("excluded_dirs") or [])}

        added = 0
        updated = 0
        removed = 0
        skipped_secrets = 0
        seen_paths: set[str] = set()

        with self._lock, self._connect() as conn:
            existing = {
                r["path"]: (int(r["mtime_ns"]), int(r["size_bytes"]))
                for r in conn.execute("SELECT path, mtime_ns, size_bytes FROM indexed_files").fetchall()
            }

            for root_str in roots:
                root_p = Path(root_str)
                if not root_p.is_dir():
                    continue
                count = 0
                for dirpath, dirnames, filenames in os.walk(root_p):
                    dirnames[:] = [d for d in dirnames if d.lower() not in excluded_dirs and not d.startswith(".git")]
                    for fname in filenames:
                        if count >= max_files_per_root:
                            break
                        full = Path(dirpath) / fname
                        if self.permissions.is_secret_or_excluded(full):
                            skipped_secrets += 1
                            continue
                        try:
                            st = full.stat()
                        except OSError:
                            continue
                        p_str = str(full.resolve())
                        seen_paths.add(p_str)
                        count += 1
                        prev = existing.get(p_str)
                        if prev is not None and prev[0] == st.st_mtime_ns and prev[1] == st.st_size:
                            continue

                        ext = full.suffix.lower()
                        cat = _CATEGORY_BY_EXT.get(ext, "file")
                        sha = ""
                        snippet = ""
                        try:
                            if st.st_size <= 8 * 1024 * 1024:
                                sha = _sha256_file(full)
                            if ext in _TEXT_EXTENSIONS and st.st_size <= 512 * 1024:
                                snippet = full.read_text(encoding="utf-8", errors="replace")[:4000]
                        except OSError:
                            pass

                        # Heurística simple de proyecto padre
                        try:
                            rel_parts = full.resolve().relative_to(root_p.resolve()).parts
                            proj_hint = rel_parts[0] if len(rel_parts) > 1 else root_p.name
                        except ValueError:
                            proj_hint = root_p.name

                        fid = "fs-" + hashlib.sha1(p_str.lower().encode("utf-8")).hexdigest()[:12]
                        conn.execute(
                            """
                            INSERT OR REPLACE INTO indexed_files
                            (file_id, path, root, name, ext, category, size_bytes, mtime_ns, sha256, snippet, project_hint, indexed_ts)
                            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                            """,
                            (fid, p_str, str(root_p.resolve()), fname, ext, cat, st.st_size, st.st_mtime_ns, sha, snippet, proj_hint, time.time()),
                        )
                        if prev is None:
                            added += 1
                        else:
                            updated += 1
                    if count >= max_files_per_root:
                        break

            for old_p in list(existing.keys()):
                if old_p not in seen_paths:
                    conn.execute("DELETE FROM indexed_files WHERE path = ?", (old_p,))
                    removed += 1

            total = int(conn.execute("SELECT COUNT(*) FROM indexed_files").fetchone()[0])

        return {
            "ok": True,
            "roots": roots,
            "added": added,
            "updated": updated,
            "removed": removed,
            "skipped_secrets": skipped_secrets,
            "total_indexed": total,
            "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 2),
        }

    def search_files(
        self,
        query: str = "",
        *,
        ext: str | None = None,
        content_pattern: str | None = None,
        root: str | None = None,
        limit: int = 40,
        auto_index_if_empty: bool = True,
        origin: str = "user",
    ) -> dict[str, Any]:
        """Busca archivos por nombre, ruta, extensión o patrón interno (p. ej. Runge-Kutta, SPHEREx, asteroides)."""
        self.permissions.authorize("os.search_files", AuthorityLevel.L1_OBSERVE, origin=origin, target=query, mutating=False)
        with self._lock, self._connect() as conn:
            cnt = int(conn.execute("SELECT COUNT(*) FROM indexed_files").fetchone()[0])
        if cnt == 0 and auto_index_if_empty:
            self.index_authorized_roots(origin=origin)

        clauses = ["1=1"]
        params: list[Any] = []
        if ext:
            e_clean = ext if ext.startswith(".") else "." + ext
            clauses.append("LOWER(ext) = LOWER(?)")
            params.append(e_clean)
        if root:
            root_norm = str(Path(root).resolve()) if Path(root).exists() else str(root)
            clauses.append("LOWER(root) LIKE LOWER(?)")
            params.append(f"%{root_norm}%")
        if query and query.strip():
            q_like = f"%{query.strip()}%"
            clauses.append("(LOWER(name) LIKE LOWER(?) OR LOWER(path) LIKE LOWER(?) OR LOWER(snippet) LIKE LOWER(?))")
            params.extend([q_like, q_like, q_like])
        if content_pattern and content_pattern.strip():
            clauses.append("LOWER(snippet) LIKE LOWER(?)")
            params.append(f"%{content_pattern.strip()}%")

        sql = f"SELECT file_id, path, root, name, ext, category, size_bytes, mtime_ns, sha256, project_hint FROM indexed_files WHERE {' AND '.join(clauses)} ORDER BY mtime_ns DESC LIMIT ?"
        params.append(max(1, min(200, int(limit))))
        with self._lock, self._connect() as conn:
            rows = [dict(r) for r in conn.execute(sql, params).fetchall()]
        return {"ok": True, "query": query, "count": len(rows), "files": rows}

    def read_authorized_file(self, path: Path | str, *, max_chars: int = 20000, origin: str = "user") -> dict[str, Any]:
        resolved = self._require_authorized_path(path, action="os.read_file")
        self.permissions.authorize("os.read_file", AuthorityLevel.L1_OBSERVE, origin=origin, target=str(resolved), mutating=False)
        if not resolved.is_file():
            raise FileNotFoundError(f"Archivo no encontrado: '{resolved}'.")
        text = resolved.read_text(encoding="utf-8", errors="replace")
        truncated = len(text) > max_chars
        return {
            "ok": True,
            "path": str(resolved),
            "name": resolved.name,
            "size_bytes": resolved.stat().st_size,
            "truncated": truncated,
            "content": text[:max_chars],
        }

    def create_file(self, path: Path | str, content: str, *, overwrite: bool = False, origin: str = "user") -> dict[str, Any]:
        resolved = self._require_authorized_path(path, action="os.create_file")
        self.permissions.authorize("os.create_file", AuthorityLevel.L2_DAILY_OP, origin=origin, target=str(resolved), mutating=True)
        if resolved.exists() and not overwrite:
            raise FileExistsError(f"El archivo ya existe: '{resolved}'.")
        resolved.parent.mkdir(parents=True, exist_ok=True)
        tmp = resolved.with_suffix(resolved.suffix + f".seraph_tmp_{uuid.uuid4().hex[:6]}")
        tmp.write_text(content, encoding="utf-8")
        os.replace(tmp, resolved)
        return {"ok": True, "path": str(resolved), "size_bytes": resolved.stat().st_size, "sha256": _sha256_file(resolved)}

    def move_or_rename(self, src: Path | str, dst: Path | str, *, origin: str = "user") -> dict[str, Any]:
        src_p = self._require_authorized_path(src, action="os.move_file")
        dst_p = self._require_authorized_path(dst, action="os.move_file")
        self.permissions.authorize("os.move_file", AuthorityLevel.L4_ADVANCED_AUTOMATION, origin=origin, target=f"{src_p} -> {dst_p}", mutating=True)
        if not src_p.exists():
            raise FileNotFoundError(f"Origen no encontrado: '{src_p}'.")
        dst_p.parent.mkdir(parents=True, exist_ok=True)
        shutil.move(str(src_p), str(dst_p))
        return {"ok": True, "old_path": str(src_p), "new_path": str(dst_p)}

    def find_duplicates(self, *, root: str | None = None, origin: str = "user") -> dict[str, Any]:
        self.permissions.authorize("os.find_duplicates", AuthorityLevel.L1_OBSERVE, origin=origin, mutating=False)
        clauses = ["sha256 != ''", "size_bytes > 0"]
        params: list[Any] = []
        if root:
            root_norm = str(Path(root).resolve()) if Path(root).exists() else str(root)
            clauses.append("LOWER(root) LIKE LOWER(?)")
            params.append(f"%{root_norm}%")
        with self._lock, self._connect() as conn:
            rows = conn.execute(
                f"SELECT sha256, COUNT(*) AS cnt, SUM(size_bytes) AS total_bytes FROM indexed_files WHERE {' AND '.join(clauses)} GROUP BY sha256 HAVING cnt > 1 ORDER BY total_bytes DESC LIMIT 50",
                params,
            ).fetchall()
            groups: list[dict[str, Any]] = []
            for r in rows:
                files = [
                    dict(fr)
                    for fr in conn.execute("SELECT path, size_bytes, mtime_ns FROM indexed_files WHERE sha256 = ?", (r["sha256"],)).fetchall()
                ]
                groups.append({"sha256": r["sha256"], "count": int(r["cnt"]), "files": files})
        return {"ok": True, "duplicate_groups_count": len(groups), "groups": groups}

    def organize_folder(self, folder: Path | str, *, dry_run: bool = True, origin: str = "user") -> dict[str, Any]:
        """Clasifica archivos sueltos de una carpeta autorizada en subcarpetas por categoría (soporta dry_run)."""
        target_dir = self._require_authorized_path(folder, action="os.organize_folder")
        if not target_dir.is_dir():
            raise FileNotFoundError(f"Carpeta no encontrada: '{target_dir}'.")
        lvl = AuthorityLevel.L1_OBSERVE if dry_run else AuthorityLevel.L4_ADVANCED_AUTOMATION
        self.permissions.authorize("os.organize_folder", lvl, origin=origin, target=str(target_dir), mutating=not dry_run)

        plan: list[dict[str, str]] = []
        for child in sorted(target_dir.iterdir()):
            if not child.is_file() or self.permissions.is_secret_or_excluded(child):
                continue
            cat = _CATEGORY_BY_EXT.get(child.suffix.lower(), "other")
            bucket = {
                "script-python": "Scripts",
                "script-matlab": "Scripts",
                "notebook-jupyter": "Notebooks",
                "document-markdown": "Documentos",
                "document-pdf": "Documentos",
                "document-latex": "Documentos",
                "data-astronomy-fits": "Datos",
                "data-tabular": "Datos",
                "data-json": "Datos",
                "cad-model": "Modelos_3D",
                "model-3d": "Modelos_3D",
            }.get(cat, "Otros")
            dst = target_dir / bucket / child.name
            plan.append({"from": str(child), "to": str(dst), "category": cat})
            if not dry_run:
                dst.parent.mkdir(parents=True, exist_ok=True)
                shutil.move(str(child), str(dst))
        return {"ok": True, "folder": str(target_dir), "dry_run": dry_run, "planned_moves": len(plan), "moves": plan}

    def delete_file_recoverable(
        self,
        path: Path | str,
        *,
        confirm_destructive: bool = False,
        origin: str = "user",
    ) -> dict[str, Any]:
        resolved = self._require_authorized_path(path, action="os.delete_file")
        self.permissions.authorize(
            "os.delete_file",
            AuthorityLevel.L5_SENSITIVE,
            origin=origin,
            target=str(resolved),
            mutating=True,
            destructive=True,
            explicit_approval=confirm_destructive,
        )
        if not resolved.is_file():
            raise FileNotFoundError(f"Archivo no encontrado: '{resolved}'.")
        tid = f"trash-{uuid.uuid4().hex[:10]}"
        dst = self.trash_dir / f"{tid}__{resolved.name}"
        shutil.move(str(resolved), str(dst))
        manifest = {"trash_id": tid, "original_path": str(resolved), "trash_path": str(dst), "ts_utc": datetime.now(timezone.utc).isoformat()}
        (self.trash_dir / f"{tid}.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
        return {"ok": True, **manifest, "restorable": True}
