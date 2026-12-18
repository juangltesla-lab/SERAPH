"""Indexador incremental SQLite + FTS5 y grafo de entidades/relaciones para SERAPH Neural Archive.

El índice es 100% derivado y reconstruible a partir de los archivos Markdown/YAML/Canvas
canónicos de la bóveda. Se almacena fuera de la bóveda en `state_dir`.
"""
from __future__ import annotations

import contextlib
import hashlib
import json
import re
import sqlite3
import threading
import time
from pathlib import Path
from typing import Any

from .schema import (
    DOMAIN_COLORS,
    MACRO_DOMAINS,
    extract_wikilinks,
    infer_domain_from_path,
    normalize_domain_list,
    normalize_entity_type,
    normalize_relation_entry,
    parse_markdown_note,
    resolve_macro_domain,
    slugify_id,
)
from .vault_io import SafeVaultIO, compute_content_revision

_HEADING_RE = re.compile(r"^(#{1,6})\s+(.+?)\s*$", re.MULTILINE)
_TASK_RE = re.compile(r"^\s*[-*]\s+\[([ xX])\]\s+(.+?)\s*$", re.MULTILINE)
_FTS_TOKEN_RE = re.compile(r"[0-9A-Za-zÁÉÍÓÚÜÑáéíóúüñΦφΩω]+")


def _chunk_markdown(note_id: str, title: str, body: str, *, max_chars: int = 700) -> list[dict[str, Any]]:
    """Segmenta un documento Markdown por encabezados y párrafos conservando contexto."""
    sections: list[tuple[str, str]] = []
    cur_heading = title or note_id
    buf: list[str] = []
    for line in (body or "").splitlines():
        m = _HEADING_RE.match(line)
        if m:
            if buf:
                sections.append((cur_heading, "\n".join(buf).strip()))
                buf = []
            cur_heading = m.group(2).strip()
        else:
            buf.append(line)
    if buf or not sections:
        sections.append((cur_heading, "\n".join(buf).strip()))

    chunks: list[dict[str, Any]] = []
    idx = 0
    for heading, sec_text in sections:
        text = sec_text.strip()
        if not text:
            if idx == 0:
                text = title or note_id
            else:
                continue
        # Subdividir secciones largas en bloques con ligero solapamiento
        pos = 0
        while pos < len(text):
            piece = text[pos : pos + max_chars].strip()
            if piece:
                full_piece = f"{title} · {heading}\n{piece}" if heading != title else f"{title}\n{piece}"
                chash = hashlib.sha256(full_piece.encode("utf-8")).hexdigest()[:16]
                chunks.append(
                    {
                        "chunk_id": f"{note_id}#c{idx}",
                        "note_id": note_id,
                        "chunk_index": idx,
                        "heading": heading,
                        "text": full_piece,
                        "content_hash": chash,
                    }
                )
                idx += 1
            if pos + max_chars >= len(text):
                break
            pos += max(200, max_chars - 100)
    return chunks


class ArchiveIndexer:
    """Índice SQLite + FTS5 incremental, tabla de relaciones semánticas y chunks persistentes."""

    def __init__(self, vault_io: SafeVaultIO, *, db_path: Path | None = None):
        self.vault_io = vault_io
        self.db_path = Path(db_path) if db_path else (vault_io.state_dir / "archive_index.sqlite3")
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.RLock()
        self._init_db()

    @contextlib.contextmanager
    def _connect(self):
        conn = sqlite3.connect(str(self.db_path), timeout=15.0, check_same_thread=False)
        conn.row_factory = sqlite3.Row
        try:
            conn.execute("PRAGMA journal_mode=WAL")
            conn.execute("PRAGMA synchronous=NORMAL")
            conn.execute("PRAGMA foreign_keys=ON")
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
                CREATE TABLE IF NOT EXISTS notes (
                    note_id TEXT PRIMARY KEY,
                    rel_path TEXT UNIQUE NOT NULL,
                    title TEXT NOT NULL,
                    entity_type TEXT NOT NULL,
                    domain TEXT NOT NULL,
                    macro_domain TEXT NOT NULL DEFAULT 'library-memory',
                    secondary_domains_json TEXT NOT NULL DEFAULT '[]',
                    subregion TEXT NOT NULL DEFAULT '',
                    status TEXT NOT NULL DEFAULT '',
                    learning_state TEXT NOT NULL DEFAULT '',
                    project_state TEXT NOT NULL DEFAULT '',
                    hypothesis_state TEXT NOT NULL DEFAULT '',
                    epistemic_status TEXT NOT NULL DEFAULT 'unclassified',
                    epistemic_outcome TEXT NOT NULL DEFAULT '',
                    archived INTEGER NOT NULL DEFAULT 0,
                    project TEXT NOT NULL DEFAULT '',
                    weight REAL,
                    validated INTEGER NOT NULL DEFAULT 0,
                    ai_generated INTEGER NOT NULL DEFAULT 0,
                    provenance TEXT NOT NULL DEFAULT '',
                    created_date TEXT NOT NULL DEFAULT '',
                    updated_date TEXT NOT NULL DEFAULT '',
                    revision TEXT NOT NULL,
                    mtime_ns INTEGER NOT NULL DEFAULT 0,
                    size_bytes INTEGER NOT NULL DEFAULT 0,
                    is_template INTEGER NOT NULL DEFAULT 0,
                    is_index_boiler INTEGER NOT NULL DEFAULT 0,
                    body_text TEXT NOT NULL DEFAULT '',
                    meta_json TEXT NOT NULL DEFAULT '{}'
                );

                CREATE VIRTUAL TABLE IF NOT EXISTS notes_fts USING fts5(
                    note_id UNINDEXED,
                    title,
                    body_text,
                    domain,
                    entity_type,
                    tags,
                    tokenize='unicode61 remove_diacritics 2'
                );

                CREATE TABLE IF NOT EXISTS relations (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    source_id TEXT NOT NULL,
                    target_raw TEXT NOT NULL,
                    target_id TEXT NOT NULL DEFAULT '',
                    relation_type TEXT NOT NULL,
                    justification TEXT NOT NULL DEFAULT '',
                    provenance TEXT NOT NULL DEFAULT '',
                    ai_proposed INTEGER NOT NULL DEFAULT 0,
                    verified INTEGER NOT NULL DEFAULT 1,
                    origin TEXT NOT NULL DEFAULT 'wikilink',
                    FOREIGN KEY(source_id) REFERENCES notes(note_id) ON DELETE CASCADE
                );
                CREATE INDEX IF NOT EXISTS idx_rel_source ON relations(source_id);
                CREATE INDEX IF NOT EXISTS idx_rel_target ON relations(target_id);
                CREATE INDEX IF NOT EXISTS idx_rel_type ON relations(relation_type);

                CREATE TABLE IF NOT EXISTS chunks (
                    chunk_id TEXT PRIMARY KEY,
                    note_id TEXT NOT NULL,
                    chunk_index INTEGER NOT NULL,
                    heading TEXT NOT NULL DEFAULT '',
                    text TEXT NOT NULL,
                    content_hash TEXT NOT NULL,
                    FOREIGN KEY(note_id) REFERENCES notes(note_id) ON DELETE CASCADE
                );
                CREATE INDEX IF NOT EXISTS idx_chunks_note ON chunks(note_id);

                CREATE TABLE IF NOT EXISTS note_vectors (
                    chunk_id TEXT NOT NULL,
                    note_id TEXT NOT NULL,
                    model_id TEXT NOT NULL,
                    content_hash TEXT NOT NULL,
                    dim INTEGER NOT NULL,
                    vector_blob BLOB NOT NULL,
                    PRIMARY KEY (chunk_id, model_id),
                    FOREIGN KEY(chunk_id) REFERENCES chunks(chunk_id) ON DELETE CASCADE
                );
                CREATE INDEX IF NOT EXISTS idx_vec_model ON note_vectors(model_id);

                CREATE TABLE IF NOT EXISTS tasks (
                    task_key TEXT PRIMARY KEY,
                    note_id TEXT NOT NULL,
                    rel_path TEXT NOT NULL,
                    project TEXT NOT NULL DEFAULT '',
                    domain TEXT NOT NULL DEFAULT '',
                    text TEXT NOT NULL,
                    completed INTEGER NOT NULL DEFAULT 0,
                    priority TEXT NOT NULL DEFAULT 'normal',
                    FOREIGN KEY(note_id) REFERENCES notes(note_id) ON DELETE CASCADE
                );

                CREATE TABLE IF NOT EXISTS meta_state (
                    k TEXT PRIMARY KEY,
                    v TEXT NOT NULL
                );
                """
            )
            # Migración segura de columnas nuevas en bases SQLite previas
            existing_cols = {
                str(r["name"])
                for r in conn.execute("PRAGMA table_info(notes)").fetchall()
            }
            migrations = (
                ("macro_domain", "TEXT NOT NULL DEFAULT 'library-memory'"),
                ("secondary_domains_json", "TEXT NOT NULL DEFAULT '[]'"),
                ("subregion", "TEXT NOT NULL DEFAULT ''"),
                ("learning_state", "TEXT NOT NULL DEFAULT ''"),
                ("project_state", "TEXT NOT NULL DEFAULT ''"),
                ("hypothesis_state", "TEXT NOT NULL DEFAULT ''"),
                ("epistemic_outcome", "TEXT NOT NULL DEFAULT ''"),
                ("archived", "INTEGER NOT NULL DEFAULT 0"),
            )
            migrated = False
            for col_name, col_def in migrations:
                if col_name not in existing_cols:
                    conn.execute(f"ALTER TABLE notes ADD COLUMN {col_name} {col_def}")
                    migrated = True
            if migrated:
                # Forzar reindexación limpia de metadatos en el próximo sync
                conn.execute("UPDATE notes SET mtime_ns = 0")

    def _derive_note_id(self, meta: dict[str, Any], rel_path: str) -> str:
        raw_id = str(meta.get("id") or "").strip()
        if raw_id and raw_id.lower() != "null":
            return raw_id
        # ID determinista estable basado en ruta relativa para notas heredadas sin `id:` en YAML
        stem = rel_path[:-3] if rel_path.lower().endswith(".md") else rel_path
        short_hash = hashlib.sha1(rel_path.lower().encode("utf-8")).hexdigest()[:6]
        return f"{slugify_id('doc', stem)}-{short_hash}"

    def _index_single_markdown(
        self,
        conn: sqlite3.Connection,
        rel_path: str,
        raw_bytes: bytes,
        mtime_ns: int,
        size_bytes: int,
    ) -> str:
        text = raw_bytes.decode("utf-8", errors="replace")
        revision = compute_content_revision(raw_bytes)
        meta, body = parse_markdown_note(text)

        note_id = self._derive_note_id(meta, rel_path)
        fallback_title = Path(rel_path).stem
        title = str(meta.get("title") or "").strip()
        if not title or "{{" in title:
            m_h1 = re.search(r"^#\s+(.+?)\s*$", body, re.MULTILINE)
            title = m_h1.group(1).strip() if m_h1 and "{{" not in m_h1.group(1) else fallback_title

        entity_type = normalize_entity_type(meta.get("type"), rel_path=rel_path)
        domain = str(meta.get("domain") or "").strip().lower() or infer_domain_from_path(rel_path)
        macro_domain = resolve_macro_domain(domain)
        sec_domains = normalize_domain_list(meta.get("secondary_domains"), primary=domain)
        subregion = str(meta.get("subregion") or meta.get("discipline") or "").strip()
        status = str(meta.get("status") or "").strip().lower()
        learning_state = str(meta.get("learning_state") or "").strip().lower()
        project_state = str(meta.get("project_state") or "").strip().lower()
        hypothesis_state = str(meta.get("hypothesis_state") or "").strip().lower()
        epistemic = str(meta.get("epistemic_status") or "unclassified").strip().lower()
        epistemic_outcome = str(meta.get("epistemic_outcome") or "").strip().lower()
        archived = 1 if (
            bool(meta.get("archived", False))
            or status == "archived"
            or project_state == "archived"
            or rel_path.startswith("13_System/Archived Branches/")
        ) else 0
        project = str(meta.get("project") or "").strip()
        weight_raw = meta.get("weight")
        weight: float | None = None
        if weight_raw is not None:
            try:
                weight = float(weight_raw)
            except (TypeError, ValueError):
                weight = None

        validated = 1 if bool(meta.get("validated", False)) else 0
        ai_gen = 1 if bool(meta.get("ai_generated", False)) else 0
        provenance = str(meta.get("provenance") or "").strip()
        created_d = str(meta.get("created") or "").strip()
        updated_d = str(meta.get("updated") or "").strip()
        is_template = 1 if rel_path.startswith("12_Templates/") else 0
        fname_low = Path(rel_path).name.lower()
        is_index_boiler = 1 if fname_low in {"índice.md", "indice.md", "contenido.base"} else 0

        tags_raw = meta.get("tags") or []
        tags_str = " ".join(str(t) for t in tags_raw) if isinstance(tags_raw, list) else str(tags_raw)
        if sec_domains or subregion:
            tags_str = " ".join(x for x in (tags_str, " ".join(sec_domains), subregion) if x).strip()

        # Eliminar registro previo por ruta o note_id para evitar duplicados al renombrar
        conn.execute("DELETE FROM notes WHERE rel_path = ? OR note_id = ?", (rel_path, note_id))
        conn.execute("DELETE FROM notes_fts WHERE note_id = ?", (note_id,))

        conn.execute(
            """
            INSERT INTO notes (
                note_id, rel_path, title, entity_type, domain, macro_domain, secondary_domains_json,
                subregion, status, learning_state, project_state, hypothesis_state, epistemic_status,
                epistemic_outcome, archived,
                project, weight, validated, ai_generated, provenance, created_date, updated_date,
                revision, mtime_ns, size_bytes, is_template, is_index_boiler, body_text, meta_json
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                note_id,
                rel_path,
                title,
                entity_type,
                domain,
                macro_domain,
                json.dumps(sec_domains, ensure_ascii=False),
                subregion,
                status,
                learning_state,
                project_state,
                hypothesis_state,
                epistemic,
                epistemic_outcome,
                archived,
                project,
                weight,
                validated,
                ai_gen,
                provenance,
                created_d,
                updated_d,
                revision,
                mtime_ns,
                size_bytes,
                is_template,
                is_index_boiler,
                body,
                json.dumps(meta, ensure_ascii=False, default=str),
            ),
        )
        conn.execute(
            "INSERT INTO notes_fts (note_id, title, body_text, domain, entity_type, tags) VALUES (?, ?, ?, ?, ?, ?)",
            (note_id, title, body, domain, entity_type, tags_str),
        )

        # 1) Relaciones semánticas explícitas en YAML `relations`
        raw_rels = meta.get("relations") or []
        if isinstance(raw_rels, list):
            for entry in raw_rels:
                norm_r = normalize_relation_entry(entry)
                if norm_r:
                    conn.execute(
                        """
                        INSERT INTO relations (source_id, target_raw, target_id, relation_type, justification, provenance, ai_proposed, verified, origin)
                        VALUES (?, ?, '', ?, ?, ?, ?, ?, 'explicit_yaml')
                        """,
                        (
                            note_id,
                            norm_r["target"],
                            norm_r["relation"],
                            norm_r["justification"],
                            norm_r["provenance"],
                            1 if norm_r["ai_proposed"] else 0,
                            1 if norm_r["verified"] else 0,
                        ),
                    )

        # 2) Dependencias y prerrequisitos declarativos (`dependencies`, `prerequisites`)
        for field_name, rel_kind in (("dependencies", "depends_on"), ("prerequisites", "requires")):
            deps = meta.get(field_name) or []
            if isinstance(deps, list):
                for dep in deps:
                    dep_s = str(dep or "").strip()
                    if dep_s:
                        conn.execute(
                            """
                            INSERT INTO relations (source_id, target_raw, target_id, relation_type, justification, provenance, ai_proposed, verified, origin)
                            VALUES (?, ?, '', ?, ?, ?, 0, 1, 'dependency')
                            """,
                            (note_id, dep_s, rel_kind, f"Declarado en {field_name}", provenance or "yaml"),
                        )

        # 3) Pertenece a proyecto (`project`)
        if project and project.lower() != "null" and project != note_id:
            conn.execute(
                """
                INSERT INTO relations (source_id, target_raw, target_id, relation_type, justification, provenance, ai_proposed, verified, origin)
                VALUES (?, ?, '', 'belongs_to', 'Miembro del proyecto', 'yaml', 0, 1, 'dependency')
                """,
                (note_id, project),
            )

        # 4) Wikilinks del cuerpo Markdown (`references` / `related_to`, excluyendo plantillas)
        if not is_template:
            for link in extract_wikilinks(body):
                conn.execute(
                    """
                    INSERT INTO relations (source_id, target_raw, target_id, relation_type, justification, provenance, ai_proposed, verified, origin)
                    VALUES (?, ?, '', 'references', 'Enlace interno Markdown', 'markdown', 0, 1, 'wikilink')
                    """,
                    (note_id, link),
                )

        # 5) Chunks incrementales (reutilizan vectores existentes si `content_hash` coincide)
        chunks = _chunk_markdown(note_id, title, body)
        for ch in chunks:
            conn.execute(
                "INSERT INTO chunks (chunk_id, note_id, chunk_index, heading, text, content_hash) VALUES (?, ?, ?, ?, ?, ?)",
                (ch["chunk_id"], ch["note_id"], ch["chunk_index"], ch["heading"], ch["text"], ch["content_hash"]),
            )

        # 6) Tareas reales desde checkboxes Markdown o notas `type: task`
        if not is_template:
            for t_idx, tm in enumerate(_TASK_RE.finditer(body)):
                done = 1 if tm.group(1).lower() == "x" else 0
                t_text = tm.group(2).strip()
                prio = "high" if re.search(r"(?i)\b(urgente|cr[ií]tic[oa]|alta|prioritari[oa]|!{2,})\b", t_text) else "normal"
                conn.execute(
                    """
                    INSERT OR REPLACE INTO tasks (task_key, note_id, rel_path, project, domain, text, completed, priority)
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (f"{note_id}#t{t_idx}", note_id, rel_path, project, domain, t_text, done, prio),
                )
            if entity_type == "task":
                done_t = 1 if status in {"validated", "closed", "discarded"} else 0
                prio_t = str(meta.get("priority") or "high" if status == "in-progress" else "normal")
                conn.execute(
                    """
                    INSERT OR REPLACE INTO tasks (task_key, note_id, rel_path, project, domain, text, completed, priority)
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (f"{note_id}#entity", note_id, rel_path, project, domain, title, done_t, prio_t),
                )

        return note_id

    def _resolve_relation_targets(self, conn: sqlite3.Connection) -> None:
        """Resuelve `target_raw` (ID, ruta sin .md, nombre de archivo o título) a `target_id` real."""
        rows = conn.execute("SELECT note_id, rel_path, title FROM notes").fetchall()
        by_id: dict[str, str] = {}
        by_path: dict[str, str] = {}
        by_stem: dict[str, str] = {}
        by_title: dict[str, str] = {}
        for r in rows:
            nid = r["note_id"]
            rp = r["rel_path"]
            rp_no_ext = rp[:-3] if rp.lower().endswith(".md") else rp
            stem = Path(rp).stem
            by_id[nid.lower()] = nid
            by_path[rp.lower()] = nid
            by_path[rp_no_ext.lower()] = nid
            by_stem.setdefault(stem.lower(), nid)
            by_title.setdefault(r["title"].strip().lower(), nid)

        rels = conn.execute("SELECT id, target_raw FROM relations").fetchall()
        updates: list[tuple[str, int]] = []
        for rel in rels:
            raw = str(rel["target_raw"] or "").strip()
            raw_clean = raw.replace("\\", "/")
            if raw_clean.lower().endswith(".md"):
                raw_no_ext = raw_clean[:-3]
            else:
                raw_no_ext = raw_clean
            k = raw_no_ext.lower()
            resolved = (
                by_id.get(k)
                or by_path.get(raw_clean.lower())
                or by_path.get(k)
                or by_stem.get(Path(raw_no_ext).name.lower())
                or by_title.get(k)
                or ""
            )
            updates.append((resolved, int(rel["id"])))
        conn.executemany("UPDATE relations SET target_id = ? WHERE id = ?", updates)

    def sync_incremental(self, *, force_full: bool = False) -> dict[str, Any]:
        """Sincroniza solo archivos nuevos, modificados o eliminados de la bóveda."""
        t0 = time.perf_counter()
        disk_files = self.vault_io.list_vault_files(extensions=(".md",))
        disk_map = {f["rel_path"]: f for f in disk_files}

        added = 0
        updated = 0
        deleted = 0
        changed_note_ids: list[str] = []

        with self._lock, self._connect() as conn:
            if force_full:
                conn.executescript("DELETE FROM notes; DELETE FROM notes_fts; DELETE FROM relations; DELETE FROM chunks; DELETE FROM tasks;")

            existing = {
                r["rel_path"]: (r["note_id"], int(r["mtime_ns"]), int(r["size_bytes"]))
                for r in conn.execute("SELECT rel_path, note_id, mtime_ns, size_bytes FROM notes").fetchall()
            }

            added_ids: list[str] = []
            updated_ids: list[str] = []
            deleted_ids: list[str] = []

            # Borrados
            for rel_path, (old_id, _m, _s) in existing.items():
                if rel_path not in disk_map:
                    conn.execute("DELETE FROM notes WHERE rel_path = ?", (rel_path,))
                    conn.execute("DELETE FROM notes_fts WHERE note_id = ?", (old_id,))
                    deleted += 1
                    deleted_ids.append(old_id)

            # Nuevos y modificados
            for rel_path, info in disk_map.items():
                prev = existing.get(rel_path)
                if prev is not None and not force_full and prev[1] == info["mtime_ns"] and prev[2] == info["size"]:
                    continue
                _, full = self.vault_io.resolve_safe_path(rel_path)
                try:
                    raw_bytes = full.read_bytes()
                except OSError:
                    continue
                nid = self._index_single_markdown(conn, rel_path, raw_bytes, info["mtime_ns"], info["size"])
                changed_note_ids.append(nid)
                if prev is None:
                    added += 1
                    added_ids.append(nid)
                else:
                    updated += 1
                    updated_ids.append(nid)

            if added or updated or deleted or force_full:
                self._resolve_relation_targets(conn)
                conn.execute(
                    "INSERT OR REPLACE INTO meta_state (k, v) VALUES ('last_sync_ts', ?)",
                    (str(round(time.time(), 3)),),
                )

            total_notes = int(conn.execute("SELECT COUNT(*) FROM notes").fetchone()[0])
            total_rels = int(conn.execute("SELECT COUNT(*) FROM relations").fetchone()[0])

        return {
            "ok": True,
            "mode": "full" if force_full else "incremental",
            "added": added,
            "updated": updated,
            "deleted": deleted,
            "added_ids": added_ids,
            "updated_ids": updated_ids,
            "deleted_ids": deleted_ids,
            "changed_note_ids": changed_note_ids,
            "total_notes": total_notes,
            "total_relations": total_rels,
            "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 2),
        }

    def rebuild_full(self) -> dict[str, Any]:
        return self.sync_incremental(force_full=True)

    def get_note(self, identifier: str) -> dict[str, Any] | None:
        key = str(identifier or "").strip()
        if not key:
            return None
        key_norm = key.replace("\\", "/")
        with self._lock, self._connect() as conn:
            row = conn.execute(
                "SELECT * FROM notes WHERE note_id = ? OR LOWER(note_id) = LOWER(?) OR rel_path = ? OR LOWER(rel_path) = LOWER(?)",
                (key, key, key_norm, key_norm),
            ).fetchone()
            if row is None and not key_norm.lower().endswith(".md"):
                row = conn.execute("SELECT * FROM notes WHERE LOWER(rel_path) = LOWER(?)", (key_norm + ".md",)).fetchone()
            if row is None:
                row = conn.execute("SELECT * FROM notes WHERE LOWER(title) = LOWER(?)", (key,)).fetchone()
            if row is None:
                return None
            return self._row_to_note_dict(conn, row)

    def _row_to_note_dict(self, conn: sqlite3.Connection, row: sqlite3.Row) -> dict[str, Any]:
        nid = row["note_id"]
        out_rels = [
            dict(r)
            for r in conn.execute(
                "SELECT target_raw, target_id, relation_type, justification, provenance, ai_proposed, verified, origin FROM relations WHERE source_id = ?",
                (nid,),
            ).fetchall()
        ]
        in_rels = [
            dict(r)
            for r in conn.execute(
                "SELECT source_id, relation_type, justification, provenance, ai_proposed, verified, origin FROM relations WHERE target_id = ?",
                (nid,),
            ).fetchall()
        ]
        try:
            meta = json.loads(row["meta_json"] or "{}")
        except json.JSONDecodeError:
            meta = {}
        try:
            sec_domains = json.loads(row["secondary_domains_json"] or "[]")
            if not isinstance(sec_domains, list):
                sec_domains = []
        except (json.JSONDecodeError, KeyError, IndexError):
            sec_domains = []
        macro_dom = row["macro_domain"] if "macro_domain" in row.keys() and row["macro_domain"] else resolve_macro_domain(row["domain"])
        sec_macros: list[str] = []
        for sd in sec_domains:
            md = resolve_macro_domain(str(sd))
            if md != macro_dom and md not in sec_macros:
                sec_macros.append(md)
        return {
            "note_id": nid,
            "rel_path": row["rel_path"],
            "title": row["title"],
            "entity_type": row["entity_type"],
            "domain": row["domain"],
            "macro_domain": macro_dom,
            "secondary_domains": sec_domains,
            "secondary_macro_domains": sec_macros,
            "subregion": row["subregion"] if "subregion" in row.keys() else "",
            "color": DOMAIN_COLORS.get(row["domain"], DOMAIN_COLORS.get(macro_dom, "#8B5CF6")),
            "status": row["status"],
            "learning_state": row["learning_state"] if "learning_state" in row.keys() else "",
            "project_state": row["project_state"] if "project_state" in row.keys() else "",
            "hypothesis_state": row["hypothesis_state"] if "hypothesis_state" in row.keys() else "",
            "epistemic_status": row["epistemic_status"],
            "epistemic_outcome": row["epistemic_outcome"] if "epistemic_outcome" in row.keys() else "",
            "archived": bool(row["archived"]) if "archived" in row.keys() else False,
            "project": row["project"],
            "weight": row["weight"],
            "validated": bool(row["validated"]),
            "ai_generated": bool(row["ai_generated"]),
            "provenance": row["provenance"],
            "created": row["created_date"],
            "updated": row["updated_date"],
            "revision": row["revision"],
            "is_template": bool(row["is_template"]),
            "is_index_boiler": bool(row["is_index_boiler"]),
            "body": row["body_text"],
            "metadata": meta,
            "outgoing_relations": out_rels,
            "incoming_relations": in_rels,
        }

    def title_catalog(self) -> list[dict[str, Any]]:
        """Only metadata needed for navigation, without loading all bodies and relations."""
        with self._lock, self._connect() as conn:
            return [dict(row) for row in conn.execute(
                "SELECT note_id, title, rel_path, domain, entity_type FROM notes "
                "WHERE archived=0 AND is_template=0 ORDER BY title"
            )]

    def list_notes(
        self,
        *,
        domain: str | None = None,
        entity_type: str | None = None,
        project: str | None = None,
        status: str | None = None,
        include_secondary_domains: bool = True,
        include_archived: bool = False,
        include_templates: bool = False,
        include_index_boiler: bool = True,
        limit: int = 500,
    ) -> list[dict[str, Any]]:
        clauses = ["1=1"]
        params: list[Any] = []
        if not include_templates:
            clauses.append("is_template = 0")
        if not include_index_boiler:
            clauses.append("is_index_boiler = 0")
        if not include_archived and str(status or "").strip().lower() != "archived":
            clauses.append("archived = 0")
        if domain:
            d_clean = domain.strip().lower()
            if include_secondary_domains:
                clauses.append(
                    "(LOWER(domain) = LOWER(?) OR LOWER(macro_domain) = LOWER(?) OR LOWER(secondary_domains_json) LIKE LOWER(?))"
                )
                params.extend([d_clean, d_clean, f'%"{d_clean}"%'])
            else:
                clauses.append("(LOWER(domain) = LOWER(?) OR LOWER(macro_domain) = LOWER(?))")
                params.extend([d_clean, d_clean])
        if entity_type:
            clauses.append("LOWER(entity_type) = LOWER(?)")
            params.append(entity_type)
        if project:
            clauses.append("LOWER(project) = LOWER(?)")
            params.append(project)
        if status:
            s_clean = status.strip().lower()
            clauses.append(
                "(LOWER(status) = LOWER(?) OR LOWER(learning_state) = LOWER(?) OR LOWER(project_state) = LOWER(?) OR LOWER(hypothesis_state) = LOWER(?))"
            )
            params.extend([s_clean, s_clean, s_clean, s_clean])
        sql = f"SELECT * FROM notes WHERE {' AND '.join(clauses)} ORDER BY updated_date DESC, title ASC LIMIT ?"
        params.append(max(1, min(2000, int(limit))))
        with self._lock, self._connect() as conn:
            rows = conn.execute(sql, params).fetchall()
            return [self._row_to_note_dict(conn, r) for r in rows]

    def search_fts(
        self,
        query: str,
        *,
        domain: str | None = None,
        entity_type: str | None = None,
        project: str | None = None,
        status: str | None = None,
        include_templates: bool = False,
        limit: int = 20,
    ) -> list[dict[str, Any]]:
        tokens = _FTS_TOKEN_RE.findall(query or "")
        if not tokens:
            return []
        fts_expr = " OR ".join(f'"{t}"*' for t in tokens[:10])
        clauses = ["notes_fts MATCH ?"]
        params: list[Any] = [fts_expr]
        if not include_templates:
            clauses.append("n.is_template = 0")
        if domain:
            d_clean = domain.strip().lower()
            clauses.append(
                "(LOWER(n.domain) = LOWER(?) OR LOWER(n.macro_domain) = LOWER(?) OR LOWER(n.secondary_domains_json) LIKE LOWER(?))"
            )
            params.extend([d_clean, d_clean, f'%"{d_clean}"%'])
        if entity_type:
            clauses.append("LOWER(n.entity_type) = LOWER(?)")
            params.append(entity_type)
        if project:
            clauses.append("LOWER(n.project) = LOWER(?)")
            params.append(project)
        if status:
            s_clean = status.strip().lower()
            clauses.append(
                "(LOWER(n.status) = LOWER(?) OR LOWER(n.learning_state) = LOWER(?) OR LOWER(n.project_state) = LOWER(?) OR LOWER(n.hypothesis_state) = LOWER(?))"
            )
            params.extend([s_clean, s_clean, s_clean, s_clean])
        sql = f"""
            SELECT n.note_id, n.rel_path, n.title, n.entity_type, n.domain, n.status,
                   n.epistemic_status, n.project, n.validated, n.provenance, n.updated_date,
                   n.revision, bm25(notes_fts, 4.0, 1.5, 1.0, 1.0, 1.2) AS bm25_rank,
                   snippet(notes_fts, 2, '[', ']', '…', 24) AS snippet
            FROM notes_fts
            JOIN notes n ON n.note_id = notes_fts.note_id
            WHERE {' AND '.join(clauses)}
            ORDER BY bm25_rank ASC
            LIMIT ?
        """
        params.append(max(1, min(100, int(limit))))
        with self._lock, self._connect() as conn:
            rows = conn.execute(sql, params).fetchall()
            out: list[dict[str, Any]] = []
            for r in rows:
                # BM25 en SQLite es más negativo cuando es mejor; normalizar a (0, 1]
                raw_rank = float(r["bm25_rank"])
                score = 1.0 / (1.0 + max(0.0, raw_rank + 12.0) * 0.15) if raw_rank < 0 else 1.0 / (1.0 + raw_rank + 1.0)
                out.append(
                    {
                        "note_id": r["note_id"],
                        "rel_path": r["rel_path"],
                        "title": r["title"],
                        "entity_type": r["entity_type"],
                        "domain": r["domain"],
                        "status": r["status"],
                        "epistemic_status": r["epistemic_status"],
                        "project": r["project"],
                        "validated": bool(r["validated"]),
                        "provenance": r["provenance"],
                        "updated": r["updated_date"],
                        "revision": r["revision"],
                        "fts_score": round(score, 5),
                        "snippet": r["snippet"] or "",
                    }
                )
            return out

    def get_graph_snapshot(
        self,
        *,
        include_templates: bool = False,
        include_index_boiler: bool = False,
        include_archived: bool = False,
        domain: str | None = None,
        max_nodes: int = 400,
    ) -> dict[str, Any]:
        """Construye snapshot estructurado del grafo de entidades y relaciones para Ophanim."""
        notes = self.list_notes(
            domain=domain,
            include_templates=include_templates,
            include_index_boiler=include_index_boiler,
            include_archived=include_archived,
            limit=max_nodes,
        )
        node_ids = {n["note_id"] for n in notes}
        nodes = [
            {
                "id": n["note_id"],
                "rel_path": n["rel_path"],
                "title": n["title"],
                "entity_type": n["entity_type"],
                "domain": n["domain"],
                "macro_domain": n["macro_domain"],
                "secondary_domains": n["secondary_domains"],
                "secondary_macro_domains": n["secondary_macro_domains"],
                "subregion": n["subregion"],
                "color": n["color"],
                "status": n["status"],
                "learning_state": n["learning_state"],
                "project_state": n["project_state"],
                "hypothesis_state": n["hypothesis_state"],
                "epistemic_status": n["epistemic_status"],
                "epistemic_outcome": n["epistemic_outcome"],
                "archived": n["archived"],
                "project": n["project"],
                "weight": n["weight"],
                "validated": n["validated"],
                "updated": n["updated"],
                "revision": n["revision"],
                "degree": len(n["outgoing_relations"]) + len(n["incoming_relations"]),
            }
            for n in notes
        ]
        # Conteo por macro-dominio (sin nodos ficticios; los vacíos se marcan explícitamente pending_development)
        macro_primary_counts: dict[str, int] = {md["id"]: 0 for md in MACRO_DOMAINS}
        macro_secondary_counts: dict[str, int] = {md["id"]: 0 for md in MACRO_DOMAINS}
        for n in notes:
            md = n["macro_domain"]
            if md in macro_primary_counts:
                macro_primary_counts[md] += 1
            for smd in n["secondary_macro_domains"]:
                if smd in macro_secondary_counts:
                    macro_secondary_counts[smd] += 1
        macro_summary = [
            {
                **md,
                "primary_count": macro_primary_counts[md["id"]],
                "secondary_links": macro_secondary_counts[md["id"]],
                "pending_development": macro_primary_counts[md["id"]] == 0,
            }
            for md in MACRO_DOMAINS
        ]
        edges: list[dict[str, Any]] = []
        seen_edge: set[tuple[str, str, str]] = set()
        with self._lock, self._connect() as conn:
            for r in conn.execute(
                "SELECT source_id, target_id, target_raw, relation_type, justification, provenance, ai_proposed, verified, origin FROM relations"
            ).fetchall():
                s_id = r["source_id"]
                t_id = r["target_id"]
                if not t_id or s_id not in node_ids or t_id not in node_ids or s_id == t_id:
                    continue
                sig = (s_id, t_id, r["relation_type"])
                if sig in seen_edge:
                    continue
                seen_edge.add(sig)
                edges.append(
                    {
                        "source": s_id,
                        "target": t_id,
                        "relation": r["relation_type"],
                        "justification": r["justification"],
                        "provenance": r["provenance"],
                        "ai_proposed": bool(r["ai_proposed"]),
                        "verified": bool(r["verified"]),
                        "origin": r["origin"],
                    }
                )
        return {
            "nodes": nodes,
            "edges": edges,
            "node_count": len(nodes),
            "edge_count": len(edges),
            "domain_colors": DOMAIN_COLORS,
            "macro_domains": macro_summary,
        }

    def list_tasks(self, *, only_pending: bool = True, project: str | None = None, limit: int = 100) -> list[dict[str, Any]]:
        clauses = ["1=1"]
        params: list[Any] = []
        if only_pending:
            clauses.append("completed = 0")
        if project:
            clauses.append("LOWER(project) = LOWER(?)")
            params.append(project)
        sql = f"SELECT * FROM tasks WHERE {' AND '.join(clauses)} ORDER BY CASE priority WHEN 'high' THEN 0 ELSE 1 END, rel_path ASC LIMIT ?"
        params.append(max(1, min(500, int(limit))))
        with self._lock, self._connect() as conn:
            return [
                {
                    "task_key": r["task_key"],
                    "note_id": r["note_id"],
                    "rel_path": r["rel_path"],
                    "project": r["project"],
                    "domain": r["domain"],
                    "text": r["text"],
                    "completed": bool(r["completed"]),
                    "priority": r["priority"],
                }
                for r in conn.execute(sql, params).fetchall()
            ]

    def find_broken_links(self) -> list[dict[str, Any]]:
        """Detecta referencias o dependencias que no resuelven a ninguna nota o archivo real de la bóveda."""
        all_files_lower = {
            f["rel_path"].lower()
            for f in self.vault_io.list_vault_files(extensions=(".md", ".canvas", ".base", ".pdf", ".png", ".jpg", ".svg"))
        }
        broken: list[dict[str, Any]] = []
        with self._lock, self._connect() as conn:
            rows = conn.execute(
                """
                SELECT r.source_id, n.rel_path AS source_path, r.target_raw, r.relation_type, r.origin
                FROM relations r
                JOIN notes n ON n.note_id = r.source_id
                WHERE r.target_id = '' AND n.is_template = 0
                """
            ).fetchall()
            for r in rows:
                raw = str(r["target_raw"] or "").strip().replace("\\", "/")
                if raw.lower() in all_files_lower or (raw.lower() + ".md") in all_files_lower:
                    continue
                broken.append(dict(r))
        return broken

    def get_all_chunks(self) -> list[dict[str, Any]]:
        with self._lock, self._connect() as conn:
            rows = conn.execute(
                """
                SELECT c.chunk_id, c.note_id, c.chunk_index, c.heading, c.text, c.content_hash,
                       n.rel_path, n.title, n.domain, n.entity_type, n.status, n.project, n.is_template
                FROM chunks c
                JOIN notes n ON n.note_id = c.note_id
                WHERE n.is_template = 0
                ORDER BY c.note_id, c.chunk_index
                """
            ).fetchall()
            return [dict(r) for r in rows]

    def get_neighbors(self, note_id: str, *, hops: int = 1) -> list[dict[str, Any]]:
        """Obtiene vecinos en el grafo semántico explícito hasta `hops` saltos (1 o 2)."""
        with self._lock, self._connect() as conn:
            visited: dict[str, dict[str, Any]] = {}
            frontier = {note_id}
            for hop in range(1, max(1, min(3, hops)) + 1):
                next_frontier: set[str] = set()
                for cur in frontier:
                    rows = conn.execute(
                        """
                        SELECT source_id, target_id, relation_type, justification, ai_proposed, verified, origin
                        FROM relations
                        WHERE (source_id = ? AND target_id != '') OR (target_id = ? AND source_id != '')
                        """,
                        (cur, cur),
                    ).fetchall()
                    for r in rows:
                        other = r["target_id"] if r["source_id"] == cur else r["source_id"]
                        direction = "outgoing" if r["source_id"] == cur else "incoming"
                        if other == note_id:
                            continue
                        if other not in visited:
                            n_row = conn.execute(
                                "SELECT note_id, rel_path, title, entity_type, domain, status FROM notes WHERE note_id = ?",
                                (other,),
                            ).fetchone()
                            if n_row:
                                visited[other] = {
                                    "note_id": n_row["note_id"],
                                    "rel_path": n_row["rel_path"],
                                    "title": n_row["title"],
                                    "entity_type": n_row["entity_type"],
                                    "domain": n_row["domain"],
                                    "status": n_row["status"],
                                    "hop": hop,
                                    "direction": direction,
                                    "relation": r["relation_type"],
                                    "justification": r["justification"],
                                    "ai_proposed": bool(r["ai_proposed"]),
                                    "verified": bool(r["verified"]),
                                    "origin": r["origin"],
                                }
                                next_frontier.add(other)
                frontier = next_frontier
            return list(visited.values())
