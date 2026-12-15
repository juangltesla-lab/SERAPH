"""Fachada principal de SERAPH Neural Archive Engine.

Coordina acceso atómico a la bóveda, indexación FTS5 incremental, embeddings locales
modulares, recuperación híbrida RAG, árboles de investigación, árboles de competencias,
memoria de sesiones y bus de sincronización bidireccional.
"""
from __future__ import annotations

import json
import os
import re
import threading
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any
from urllib.parse import quote

from .cognitive_authority import CognitiveAuthorityManager
from .competencies import CompetencyTreeManager
from .embeddings import EmbeddingManager
from .indexer import ArchiveIndexer
from .research import ResearchTreeManager
from .retriever import HybridArchiveRetriever
from .schema import (
    DOMAIN_TO_DEFAULT_FOLDER,
    LIFECYCLE_STATES,
    MACRO_DOMAINS,
    RELATION_TYPES,
    dump_markdown_note,
    generate_persistent_id,
    infer_domain_from_path,
    normalize_domain_list,
    normalize_entity_type,
    normalize_relation_entry,
    parse_markdown_note,
    resolve_macro_domain,
    slugify_id,
    today_iso,
    validate_note_metadata,
)
from .sessions_memory import SessionMemoryManager
from .sync import ArchiveEventBus, LocalArchiveAuth, VaultPollingWatcher
from .vault_io import SafeVaultIO


def _default_state_dir() -> Path:
    base = Path(os.getenv("SERAPH_HOME") or (Path(os.getenv("LOCALAPPDATA") or Path.home()) / "Seraph-PC"))
    return base / "neural_archive"


def discover_vault_root() -> Path:
    """Descubre la ruta raíz de la bóveda desde configuración por equipo u `obsidian.json`."""
    env_p = os.getenv("SERAPH_VAULT_PATH", "").strip()
    if env_p:
        p = Path(env_p)
        if p.is_dir():
            return p.resolve()

    cfg_file = _default_state_dir() / "config.json"
    if cfg_file.is_file():
        try:
            cfg = json.loads(cfg_file.read_text(encoding="utf-8"))
            vp = Path(str(cfg.get("vault_path") or ""))
            if vp.is_dir():
                return vp.resolve()
        except Exception:
            pass

    # Descubrimiento automático desde obsidian.json (Windows / Linux / macOS)
    candidates = [
        Path(os.getenv("APPDATA") or "") / "obsidian" / "obsidian.json",
        Path.home() / ".config" / "obsidian" / "obsidian.json",
        Path.home() / "Library" / "Application Support" / "obsidian" / "obsidian.json",
    ]
    for cj in candidates:
        if cj.is_file():
            try:
                data = json.loads(cj.read_text(encoding="utf-8"))
                vaults = data.get("vaults") or {}
                # Priorizar bóveda con "neural archive" en el nombre
                sorted_v = sorted(
                    vaults.values(),
                    key=lambda v: (
                        0 if "neural archive" in str(v.get("path", "")).lower() else 1,
                        -int(v.get("ts") or 0),
                    ),
                )
                for v in sorted_v:
                    vp = Path(str(v.get("path") or ""))
                    if vp.is_dir():
                        return vp.resolve()
            except Exception:
                continue

    fallback = Path(r"C:\SERAPH\SERAPH Neural Archive")
    if fallback.is_dir():
        return fallback.resolve()
    raise FileNotFoundError(
        "No se encontró la bóveda de Obsidian. Configura la variable de entorno `SERAPH_VAULT_PATH`."
    )


class NeuralArchiveEngine:
    """Motor unificado de SERAPH Neural Archive (independiente de que Obsidian esté abierto o cerrado)."""

    def __init__(
        self,
        vault_root: Path | str,
        *,
        state_dir: Path | str | None = None,
        backup_dir: Path | str | None = None,
        start_watcher: bool = False,
        watcher_interval_s: float = 0.6,
        allow_onnx_download: bool = False,
    ):
        self.vault_root = Path(vault_root).resolve()
        self.state_dir = Path(state_dir).resolve() if state_dir else _default_state_dir().resolve()
        self.state_dir.mkdir(parents=True, exist_ok=True)

        self.vault_io = SafeVaultIO(
            self.vault_root,
            state_dir=self.state_dir,
            backup_dir=Path(backup_dir).resolve() if backup_dir else (self.state_dir / "backups"),
        )
        self.auth = LocalArchiveAuth(self.state_dir)
        self.events = ArchiveEventBus()
        self.indexer = ArchiveIndexer(self.vault_io)
        self.embeddings = EmbeddingManager(self.indexer, allow_onnx_download=allow_onnx_download)
        self.retriever = HybridArchiveRetriever(self.indexer, self.embeddings)
        self.research = ResearchTreeManager(self.vault_io, self.indexer)
        self.competencies = CompetencyTreeManager(self.vault_io, self.indexer)
        self.sessions = SessionMemoryManager(self.vault_io, self.indexer)
        self.authority = CognitiveAuthorityManager(self)
        self._watcher = VaultPollingWatcher(
            self.sync_incremental,
            self._on_external_vault_change,
            interval_s=watcher_interval_s,
        )

        # Sincronización inicial del índice y vectores ligeros
        self.indexer.sync_incremental()
        if start_watcher:
            self._watcher.start()

    def start_watcher(self) -> None:
        self._watcher.start()

    def stop_watcher(self) -> None:
        self._watcher.stop()

    def _node_delta(self, note_id: str) -> dict[str, Any] | None:
        n = self.indexer.get_note(note_id)
        if not n:
            return None
        return {
            "id": n["note_id"],
            "rel_path": n["rel_path"],
            "title": n["title"],
            "entity_type": n["entity_type"],
            "domain": n["domain"],
            "macro_domain": n.get("macro_domain") or resolve_macro_domain(n["domain"]),
            "secondary_domains": list(n.get("secondary_domains") or []),
            "secondary_macro_domains": list(n.get("secondary_macro_domains") or []),
            "subregion": n.get("subregion") or "",
            "color": n["color"],
            "status": n["status"],
            "learning_state": n.get("learning_state") or "",
            "project_state": n.get("project_state") or "",
            "hypothesis_state": n.get("hypothesis_state") or "",
            "epistemic_status": n["epistemic_status"],
            "epistemic_outcome": n.get("epistemic_outcome") or "",
            "archived": bool(n.get("archived", False)),
            "project": n["project"],
            "weight": n["weight"],
            "validated": n["validated"],
            "ai_generated": n["ai_generated"],
            "provenance": n["provenance"],
            "created": n["created"],
            "updated": n["updated"],
            "revision": n["revision"],
        }

    def _on_external_vault_change(self, sync_res: dict[str, Any]) -> None:
        try:
            self.embeddings.sync_vectors_incremental()
        except Exception:
            pass
        self.events.mark_synced()
        added_ids = list(sync_res.get("added_ids") or [])
        updated_ids = list(sync_res.get("updated_ids") or [])
        removed_ids = list(sync_res.get("deleted_ids") or [])
        for nid in added_ids:
            nd = self._node_delta(nid)
            self.events.publish("note.created", {"note_id": nid, "node": nd}, entity_id=nid, source="watcher", revision=(nd or {}).get("revision", ""))
        for nid in updated_ids:
            nd = self._node_delta(nid)
            self.events.publish("note.updated", {"note_id": nid, "node": nd}, entity_id=nid, source="watcher", revision=(nd or {}).get("revision", ""))
        for nid in removed_ids:
            self.events.publish("note.deleted", {"note_id": nid}, entity_id=nid, source="watcher")
        self.events.publish("index.updated", {"sync": sync_res}, source="watcher")
        self.events.publish(
            "graph.updated",
            {
                "incremental": True,
                "added_nodes": [x for x in (self._node_delta(i) for i in added_ids) if x],
                "updated_nodes": [x for x in (self._node_delta(i) for i in updated_ids) if x],
                "removed_ids": removed_ids,
                "sync": sync_res,
            },
            source="watcher",
        )

    def sync_incremental(self, *, force_full: bool = False) -> dict[str, Any]:
        res = self.indexer.sync_incremental(force_full=force_full)
        self.events.mark_synced()
        if res.get("added") or res.get("updated") or res.get("deleted") or force_full:
            try:
                vec_res = self.embeddings.sync_vectors_incremental()
                res["vectors"] = vec_res
            except Exception as exc:
                res["vectors_error"] = str(exc)
            self.events.publish("index.updated", {"force_full": force_full, "sync": res}, source="engine")
        return res

    # ------------------------------------------------------------------
    # Operaciones documentales canónicas (Sección 11 y 15)
    # ------------------------------------------------------------------
    def search(self, query: str, filters: dict[str, Any] | None = None, *, limit: int = 12, emit_events: bool = True) -> dict[str, Any]:
        if emit_events and (query or "").strip():
            self.events.publish("search.started", {"query": query, "filters": filters or {}}, source="engine")
        res = self.retriever.search(query, filters=filters, limit=limit)
        if emit_events and (query or "").strip():
            self.events.publish(
                "search.completed",
                {
                    "query": query,
                    "count": res.get("count", 0),
                    "hit_ids": [r["note_id"] for r in res.get("results", [])[:8]],
                    "elapsed_ms": res.get("elapsed_ms", 0),
                    "model_id": res.get("model_id", ""),
                },
                source="engine",
            )
        return res

    def build_rag_context(
        self,
        query: str,
        filters: dict[str, Any] | None = None,
        *,
        max_passages: int = 4,
        max_chars_per_passage: int = 650,
        min_score: float = 0.0,
        exclude_private_domains: bool = False,
    ) -> dict[str, Any]:
        return self.retriever.build_rag_context(
            query,
            filters=filters,
            max_passages=max_passages,
            max_chars_per_passage=max_chars_per_passage,
            min_score=min_score,
            exclude_private_domains=exclude_private_domains,
        )

    def unload_neural_embeddings(self) -> dict[str, Any]:
        return self.embeddings.unload_neural()

    def enable_neural_embeddings(self, *, download: bool = False) -> dict[str, Any]:
        return self.embeddings.enable_neural(download=download)

    def maybe_capture_conversation_turn(
        self,
        user_text: str,
        assistant_text: str,
        *,
        conversation_id: str = "",
        topic: str = "",
        project: str = "",
        concepts: list[str] | None = None,
    ) -> dict[str, Any]:
        res = self.sessions.maybe_capture_turn(
            user_text,
            assistant_text,
            conversation_id=conversation_id,
            topic=topic,
            project=project,
            concepts=concepts,
        )
        if res.get("ok"):
            self.events.publish("session_recorded", {"session_id": res.get("session_id"), "rel_path": res.get("rel_path")})
        elif res.get("status") == "confirmation_required":
            self.events.publish("session_confirmation_requested", {"pending_id": res.get("pending_id")})
        return res

    def read_note(self, note_id: str) -> dict[str, Any]:
        note = self.indexer.get_note(note_id)
        if note is None:
            # Reintentar tras sincronizar por si se creó manualmente en Obsidian hace instantes
            self.indexer.sync_incremental()
            note = self.indexer.get_note(note_id)
        if note is None:
            raise FileNotFoundError(f"Nota no encontrada en Neural Archive: '{note_id}'.")
        return {"ok": True, "note": note}

    def create_note(
        self,
        data: dict[str, Any],
        *,
        actor: str = "seraph",
        idempotency_key: str | None = None,
    ) -> dict[str, Any]:
        title = str(data.get("title") or "").strip()
        if not title:
            raise ValueError("Toda nota nueva requiere un título (`title`).")

        entity_type = normalize_entity_type(data.get("type") or data.get("entity_type") or "concept")
        from .schema import normalize_domain_id
        domain = normalize_domain_id(data.get("domain") or "")
        rel_path = str(data.get("rel_path") or data.get("path") or "").strip().replace("\\", "/")

        if not rel_path:
            folder = str(data.get("folder") or "").strip().replace("\\", "/").strip("/")
            if not folder:
                folder = DOMAIN_TO_DEFAULT_FOLDER.get(domain, "01_Inbox")
            safe_name = re.sub(r'[<>:"/\\|?*]+', "-", title).strip(" .")[:90] or "nota"
            rel_path = f"{folder}/{safe_name}.md"
        elif not rel_path.lower().endswith(".md"):
            rel_path += ".md"

        if not domain:
            domain = infer_domain_from_path(rel_path)

        note_id = str(data.get("id") or generate_persistent_id(entity_type)).strip()
        now_d = today_iso()
        raw_rels = data.get("relations") or []
        norm_rels = [r for r in (normalize_relation_entry(x) for x in raw_rels) if r is not None]

        # Resolución canónica del campo `project`: evitar slugs inventados no indexados (Sección 6)
        raw_proj = str(data.get("project") or "").strip()
        resolved_project: str | None = raw_proj or None
        if raw_proj:
            direct_proj = self.indexer.get_note(raw_proj)
            if direct_proj is not None:
                resolved_project = direct_proj["note_id"]
            else:
                # Buscar coincidencia canónica entre los proyectos/investigaciones reales indexados (sin sensibilidad a tildes)
                import unicodedata as _ud
                def _fold_toks(s: str) -> str:
                    return "".join(c for c in _ud.normalize("NFD", str(s or "").lower()) if not _ud.combining(c))
                cand_tokens = {t for t in re.split(r"[^a-z0-9]+", _fold_toks(raw_proj)) if len(t) >= 3}
                best_pid = ""
                best_score = 0
                for pr in self.indexer.list_notes(include_archived=False, include_templates=False, include_index_boiler=False, limit=400):
                    if pr.get("entity_type") not in {"research-project", "project"}:
                        continue
                    hay = _fold_toks(f"{pr.get('note_id','')} {pr.get('title','')}")
                    score = sum(1 for tok in cand_tokens if tok in hay)
                    if score > best_score:
                        best_score = score
                        best_pid = pr["note_id"]
                if best_pid and best_score >= max(1, min(2, len(cand_tokens))):
                    resolved_project = best_pid
            # Garantizar relación explícita `belongs_to` hacia el proyecto canónico si existe en índice
            if resolved_project and self.indexer.get_note(resolved_project) is not None and resolved_project != note_id:
                already_linked = any(
                    r.get("target") == resolved_project and r.get("relation") == "belongs_to"
                    for r in norm_rels
                )
                if not already_linked:
                    norm_rels.append(
                        {
                            "target": resolved_project,
                            "relation": "belongs_to",
                            "justification": f"Vinculado canónicamente al proyecto {resolved_project}.",
                            "ai_proposed": False,
                            "verified": True,
                        }
                    )

        meta: dict[str, Any] = {
            "title": title,
            "id": note_id,
            "type": entity_type,
            "domain": domain,
            "project": resolved_project,
            "status": str(data.get("status") or "pending").strip().lower(),
            "epistemic_status": str(data.get("epistemic_status") or "unclassified").strip().lower(),
            "ai_generated": bool(data.get("ai_generated", actor == "seraph")),
            "validated": bool(data.get("validated", False)),
            "evidence": list(data.get("evidence") or []),
            "provenance": str(data.get("provenance") or f"Creado por {actor}"),
            "references": list(data.get("references") or []),
            "relations": norm_rels,
            "created": now_d,
            "updated": now_d,
        }
        for extra_k in (
            "weight", "dependencies", "prerequisites", "tags", "track", "learning_objectives",
            "stage", "stage_order", "secondary_domains", "subregion", "learning_state",
            "project_state", "hypothesis_state", "epistemic_outcome", "archived",
        ):
            if data.get(extra_k) is not None:
                if extra_k == "secondary_domains":
                    meta[extra_k] = normalize_domain_list(data[extra_k], primary=domain)
                else:
                    meta[extra_k] = data[extra_k]

        from .schema import normalize_and_coerce_note_metadata
        meta, enum_norms = normalize_and_coerce_note_metadata(meta)

        errs = validate_note_metadata(meta, rel_path=rel_path)
        if errs:
            raise ValueError("; ".join(errs))

        body = str(data.get("body") or data.get("content") or "").strip()
        if not body:
            desc = str(data.get("description") or "").strip()
            body = f"# {title}\n\n{desc}\n" if desc else f"# {title}\n"
        elif not body.lstrip().startswith("#"):
            body = f"# {title}\n\n{body}\n"

        res = self.vault_io.write_text_atomic(
            rel_path,
            dump_markdown_note(meta, body),
            must_not_exist=not bool(data.get("allow_overwrite", False)),
            idempotency_key=idempotency_key,
            actor=actor,
            provenance=meta["provenance"],
            note_id=note_id,
            operation="create_note",
        )
        self.sync_incremental()
        nd = self._node_delta(note_id)
        _, disk_path = self.vault_io.resolve_safe_path(res["rel_path"])
        indexed_rec = self.indexer.get_note(note_id)
        file_exists_on_disk = bool(disk_path.is_file())
        indexed_ok = indexed_rec is not None
        self.events.publish("note.created", {"note_id": note_id, "rel_path": res["rel_path"], "title": title, "node": nd}, entity_id=note_id, source=actor, revision=res["revision"])
        self.events.publish("entity.created", {"note_id": note_id, "entity_type": entity_type, "domain": domain, "node": nd}, entity_id=note_id, source=actor, revision=res["revision"])
        self.events.publish("graph.updated", {"incremental": True, "added_nodes": [nd] if nd else [], "updated_nodes": [], "removed_ids": []}, entity_id=note_id, source=actor, revision=res["revision"])
        return {
            **res,
            "note_id": note_id,
            "title": title,
            "domain": domain,
            "secondary_domains": meta.get("secondary_domains") or [],
            "project": resolved_project,
            "entity_type": entity_type,
            "file_exists_on_disk": file_exists_on_disk,
            "indexed": indexed_ok,
            "relations_indexed": len(norm_rels),
            "graph_updated": bool(nd is not None),
            "content_verified": bool(file_exists_on_disk and len(body.strip()) > 0),
            "enum_normalizations": enum_norms,
        }

    def update_note(
        self,
        note_id: str,
        changes: dict[str, Any],
        *,
        expected_revision: str | None = None,
        actor: str = "seraph",
        idempotency_key: str | None = None,
    ) -> dict[str, Any]:
        note = self.indexer.get_note(note_id)
        if note is None:
            raise FileNotFoundError(f"Nota no encontrada: '{note_id}'.")
        rel_path = note["rel_path"]
        _, raw_text, cur_rev = self.vault_io.read_text(rel_path)
        meta, body = parse_markdown_note(raw_text)

        # Aplicar cambios estructurados de metadatos sin borrar propiedades previas
        meta_patch = changes.get("metadata") if isinstance(changes.get("metadata"), dict) else {}
        for k in (
            "title", "status", "epistemic_status", "epistemic_outcome", "archived",
            "domain", "secondary_domains", "subregion",
            "learning_state", "project_state", "hypothesis_state", "project", "provenance",
            "weight", "validated", "evidence", "references", "dependencies", "prerequisites",
            "tags", "relations", "ai_generated", "stage", "stage_order",
        ):
            if k in changes and changes[k] is not None:
                if k == "secondary_domains":
                    meta[k] = normalize_domain_list(changes[k], primary=str(meta.get("domain") or note["domain"]))
                else:
                    meta[k] = changes[k]
        for k, v in meta_patch.items():
            meta[k] = v

        if not meta.get("id"):
            meta["id"] = note["note_id"]
        meta["updated"] = today_iso()

        if "body" in changes and changes["body"] is not None:
            body = str(changes["body"])
        elif "append" in changes and str(changes["append"]).strip():
            body = body.rstrip() + "\n\n" + str(changes["append"]).strip() + "\n"

        from .schema import normalize_and_coerce_note_metadata
        meta, enum_norms = normalize_and_coerce_note_metadata(meta)

        errs = validate_note_metadata(meta, rel_path=rel_path)
        if errs:
            raise ValueError("; ".join(errs))

        res = self.vault_io.write_text_atomic(
            rel_path,
            dump_markdown_note(meta, body),
            expected_revision=expected_revision if expected_revision is not None else cur_rev,
            idempotency_key=idempotency_key,
            actor=actor,
            provenance=str(changes.get("provenance") or f"update:{actor}"),
            note_id=note["note_id"],
            operation="update_note",
        )
        self.sync_incremental()
        nd = self._node_delta(note["note_id"])
        self.events.publish("note.updated", {"note_id": note["note_id"], "rel_path": rel_path, "revision": res["revision"], "node": nd}, entity_id=note["note_id"], source=actor, revision=res["revision"])
        self.events.publish("entity.updated", {"note_id": note["note_id"], "node": nd}, entity_id=note["note_id"], source=actor, revision=res["revision"])
        self.events.publish("graph.updated", {"incremental": True, "added_nodes": [], "updated_nodes": [nd] if nd else [], "removed_ids": []}, entity_id=note["note_id"], source=actor, revision=res["revision"])
        return {**res, "note_id": note["note_id"], "enum_normalizations": enum_norms}

    def link_entities(
        self,
        source_id: str,
        target_id: str,
        relation: str,
        *,
        justification: str = "",
        ai_proposed: bool = False,
        verified: bool | None = None,
        actor: str = "seraph",
    ) -> dict[str, Any]:
        """Crea una relación semántica explícita verificada o propuesta por IA entre dos entidades reales."""
        rel_clean = str(relation or "related_to").strip().lower().replace("-", "_").replace(" ", "_")
        if rel_clean not in RELATION_TYPES:
            raise ValueError(f"Relación semántica no válida: '{relation}'. Permitidas: {', '.join(RELATION_TYPES)}.")

        src = self.indexer.get_note(source_id)
        dst = self.indexer.get_note(target_id)
        if src is None:
            raise FileNotFoundError(f"Entidad origen no encontrada: '{source_id}'.")
        if dst is None:
            raise FileNotFoundError(f"Entidad destino no encontrada: '{target_id}'.")
        if src["note_id"] == dst["note_id"]:
            raise ValueError("No se permite crear una autorrelación sobre la misma entidad.")

        _, raw_text, cur_rev = self.vault_io.read_text(src["rel_path"])
        meta, body = parse_markdown_note(raw_text)
        rels = list(meta.get("relations") or [])
        is_verified = (not ai_proposed) if verified is None else bool(verified)

        new_entry = {
            "target": dst["note_id"],
            "relation": rel_clean,
            "justification": str(justification or "").strip(),
            "provenance": f"link:{actor}",
            "ai_proposed": bool(ai_proposed),
            "verified": is_verified,
            "created": today_iso(),
        }
        # Evitar duplicados exactos
        updated_existing = False
        for idx, existing in enumerate(rels):
            if isinstance(existing, dict) and str(existing.get("target")) == dst["note_id"] and str(existing.get("relation")) == rel_clean:
                rels[idx] = new_entry
                updated_existing = True
                break
        if not updated_existing:
            rels.append(new_entry)
        meta["relations"] = rels
        meta["updated"] = today_iso()

        res = self.vault_io.write_text_atomic(
            src["rel_path"],
            dump_markdown_note(meta, body),
            expected_revision=cur_rev,
            actor=actor,
            provenance=f"link:{actor}",
            note_id=src["note_id"],
            operation="link_entities",
        )
        self.sync_incremental()
        edge_payload = {
            "source": src["note_id"],
            "target": dst["note_id"],
            "relation": rel_clean,
            "justification": new_entry["justification"],
            "ai_proposed": bool(ai_proposed),
            "verified": is_verified,
        }
        self.events.publish("entity.linked", {"source_id": src["note_id"], "target_id": dst["note_id"], "relation": rel_clean, "edge": edge_payload}, entity_id=src["note_id"], source=actor, revision=res["revision"])
        self.events.publish("graph.updated", {"incremental": True, "added_edges": [edge_payload]}, entity_id=src["note_id"], source=actor, revision=res["revision"])
        return {
            **res,
            "source_id": src["note_id"],
            "target_id": dst["note_id"],
            "relation": rel_clean,
            "ai_proposed": bool(ai_proposed),
            "verified": is_verified,
        }

    # ------------------------------------------------------------------
    # Investigación, competencias, memoria y navegación
    # ------------------------------------------------------------------
    def list_projects(self) -> list[dict[str, Any]]:
        return self.research.list_projects()

    def get_project(self, project_id: str) -> dict[str, Any]:
        return self.research.get_project(project_id)

    def get_project_tree(self, project_id: str) -> dict[str, Any]:
        return self.research.get_project_tree(project_id)

    def create_milestone(self, project_id: str, data: dict[str, Any], *, actor: str = "seraph", idempotency_key: str | None = None) -> dict[str, Any]:
        out = self.research.create_milestone(project_id, data, actor=actor, idempotency_key=idempotency_key)
        nd = self._node_delta(out["milestone_id"])
        self.events.publish("milestone.created", {"project_id": out["project_id"], "milestone_id": out["milestone_id"], "node": nd}, entity_id=out["milestone_id"], source=actor, revision=out.get("revision", ""))
        self.events.publish("project.updated", {"project_id": out["project_id"], "milestone_id": out["milestone_id"], "action": "create_milestone"}, entity_id=out["project_id"], source=actor)
        self.events.publish("graph.updated", {"incremental": True, "added_nodes": [nd] if nd else []}, entity_id=out["milestone_id"], source=actor)
        return out

    def update_milestone(self, milestone_id: str, **kwargs: Any) -> dict[str, Any]:
        out = self.research.update_milestone(milestone_id, **kwargs)
        actor = str(kwargs.get("actor") or "seraph")
        nd = self._node_delta(out["milestone_id"])
        ev_type = "milestone.validated" if out.get("validated") else "milestone.updated"
        self.events.publish(ev_type, {"milestone_id": out["milestone_id"], "project_id": out.get("project_id", ""), "status": out["status"], "validated": out.get("validated", False), "node": nd}, entity_id=out["milestone_id"], source=actor, revision=out.get("revision", ""))
        self.events.publish("project.updated", {"project_id": out.get("project_id", ""), "milestone_id": out["milestone_id"], "status": out["status"], "action": "update_milestone"}, entity_id=out.get("project_id") or out["milestone_id"], source=actor)
        self.events.publish("graph.updated", {"incremental": True, "updated_nodes": [nd] if nd else []}, entity_id=out["milestone_id"], source=actor)
        return out

    def reopen_milestone(self, milestone_id: str, *, reason: str = "", target_status: str = "needs-reformulation", actor: str = "seraph") -> dict[str, Any]:
        out = self.research.reopen_milestone(milestone_id, reason=reason, target_status=target_status, actor=actor)
        nd = self._node_delta(out["milestone_id"])
        self.events.publish("milestone.reopened", {"milestone_id": out["milestone_id"], "project_id": out.get("project_id", ""), "status": out["status"], "reason": reason, "node": nd}, entity_id=out["milestone_id"], source=actor, revision=out.get("revision", ""))
        self.events.publish("project.updated", {"project_id": out.get("project_id", ""), "milestone_id": out["milestone_id"], "status": out["status"], "action": "reopen_milestone"}, entity_id=out.get("project_id") or out["milestone_id"], source=actor)
        self.events.publish("graph.updated", {"incremental": True, "updated_nodes": [nd] if nd else []}, entity_id=out["milestone_id"], source=actor)
        return out

    def get_progress(self, project_id: str) -> dict[str, Any]:
        proj = self.research.get_project(project_id)
        return {"ok": True, "project_id": proj["project_id"], "title": proj["title"], **proj["progress"]}

    def register_contradiction(self, project_id: str, data: dict[str, Any], *, actor: str = "seraph") -> dict[str, Any]:
        out = self.research.register_contradiction(project_id, data, actor=actor)
        nd = self._node_delta(out["contradiction_id"])
        self.events.publish("contradiction.registered", {"project_id": out["project_id"], "contradiction_id": out["contradiction_id"], "reopened_milestones": out.get("reopened_milestones", []), "node": nd}, entity_id=out["contradiction_id"], source=actor, revision=out.get("revision", ""))
        for rmid in out.get("reopened_milestones") or []:
            self.events.publish("milestone.reopened", {"project_id": out["project_id"], "milestone_id": rmid, "reason": f"Contradicción {out['contradiction_id']}"}, entity_id=rmid, source=actor)
        self.events.publish("project.updated", {"project_id": out["project_id"], "action": "register_contradiction"}, entity_id=out["project_id"], source=actor)
        self.events.publish("graph.updated", {"incremental": True, "added_nodes": [nd] if nd else []}, entity_id=out["contradiction_id"], source=actor)
        return out

    def record_session(self, session_data: dict[str, Any], *, actor: str = "seraph", confirmed: bool = False, idempotency_key: str | None = None) -> dict[str, Any]:
        out = self.sessions.record_session(session_data, actor=actor, confirmed=confirmed, idempotency_key=idempotency_key)
        if out.get("ok"):
            nd = self._node_delta(out["session_id"])
            self.events.publish("session.recorded", {"session_id": out["session_id"], "rel_path": out["rel_path"], "node": nd}, entity_id=out["session_id"], source=actor, revision=out.get("revision", ""))
            self.events.publish("graph.updated", {"incremental": True, "added_nodes": [nd] if nd else []}, entity_id=out["session_id"], source=actor)
        return out

    def get_competency_tree(self, *, domain: str | None = None) -> dict[str, Any]:
        return self.competencies.get_competency_tree(domain=domain)

    def get_learning_dependencies(self, concept_id: str, *, domain_filter: str | None = None) -> dict[str, Any]:
        return self.competencies.get_learning_dependencies(concept_id, domain_filter=domain_filter)

    def create_research_line(
        self,
        topic: str,
        *,
        domain: str = "research",
        secondary_domains: list[str] | None = None,
        status: str = "exploratory-interest",
        description: str = "",
        prerequisites: list[str] | None = None,
        actor: str = "seraph",
        idempotency_key: str | None = None,
    ) -> dict[str, Any]:
        """Abre dinámicamente una nueva línea de investigación científica sin inventar resultados (Sección 26 y V2 Sec. 6)."""
        from .schema import normalize_domain_id
        clean_topic = str(topic or "").strip()
        if not clean_topic:
            raise ValueError("Se requiere el nombre o tema de la línea de investigación (`topic`).")
        dom_clean = normalize_domain_id(domain or "research", default="research")
        sec_doms = normalize_domain_list(secondary_domains or [], primary=dom_clean)
        if dom_clean != "research" and "research" not in sec_doms:
            sec_doms.append("research")
        st_clean = str(status or "exploratory-interest").strip().lower()
        proj_st = "active-research" if st_clean == "active-research" else "pending" if st_clean == "pending" else "exploratory-interest"

        pid = slugify_id("research", clean_topic)
        existing = self.indexer.get_note(pid)
        if existing is not None:
            return {
                "ok": True,
                "already_exists": True,
                "project_id": existing["note_id"],
                "note_id": existing["note_id"],
                "title": existing["title"],
                "rel_path": existing["rel_path"],
                "status": existing["status"],
            }

        safe_folder = re.sub(r'[<>:"/\\|?*]+', "-", clean_topic).strip(" .")[:72] or pid
        rel_path = f"05_Research/{safe_folder}/Overview.md"
        prereq_ids: list[str] = []
        rels: list[dict[str, Any]] = []
        for p in (prerequisites or []):
            found = self.indexer.get_note(str(p))
            if found:
                prereq_ids.append(found["note_id"])
                rels.append(
                    {
                        "target": found["note_id"],
                        "relation": "requires",
                        "justification": f"Prerrequisito registrado al abrir línea de investigación sobre {clean_topic}.",
                        "ai_proposed": actor == "seraph",
                        "verified": actor != "seraph",
                    }
                )
        # Enlazar automáticamente si existe una competencia homónima en el árbol (p. ej. Gravedad cuántica)
        comp_match = self.competencies.get_learning_dependencies(clean_topic)
        if comp_match.get("ok") and comp_match.get("target"):
            cid = comp_match["target"]["id"]
            if cid not in prereq_ids:
                rels.append(
                    {
                        "target": cid,
                        "relation": "related_to",
                        "justification": "Vinculación automática con el árbol de competencias de la bóveda.",
                        "ai_proposed": False,
                        "verified": True,
                    }
                )

        desc_txt = (
            description.strip()
            if description and description.strip()
            else f"Línea de investigación abierta sobre **{clean_topic}**. Estado inicial honesto sin resultados ni hitos validados todavía."
        )
        body = (
            f"# Investigación: {clean_topic}\n\n"
            f"> [!info] Estado inicial verificado\n"
            f"> Línea creada dinámicamente (`{st_clean}`). Ningún hito, ecuación ni resultado ha sido validado aún.\n\n"
            f"## Planteamiento inicial\n\n{desc_txt}\n\n"
            f"## Preguntas y problemas abiertos\n\n"
            f"- [ ] Delimitar preguntas fundamentales y criterios de falsabilidad para {clean_topic}.\n"
            f"- [ ] Vincular prerrequisitos matemáticos y referencias bibliográficas verificadas.\n\n"
            f"## Evidencias y avances\n\nPendiente de registro.\n"
        )
        out = self.create_note(
            {
                "id": pid,
                "title": f"Investigación: {clean_topic}",
                "type": "research-project",
                "domain": dom_clean,
                "secondary_domains": sec_doms,
                "subregion": clean_topic,
                "rel_path": rel_path,
                "status": st_clean,
                "project_state": proj_st if proj_st in {"proposal", "pending", "in-progress", "in-application", "active-research", "blocked", "suspended", "completed", "discarded"} else "pending",
                "hypothesis_state": "exploratory",
                "epistemic_status": "hypothesis",
                "provenance": f"Línea de investigación creada por {actor}",
                "relations": rels,
                "body": body,
            },
            actor=actor,
            idempotency_key=idempotency_key,
        )
        self.events.publish(
            "project.updated",
            {"project_id": pid, "title": out["title"], "action": "create_research_line"},
            entity_id=pid,
            source=actor,
            revision=out.get("revision", ""),
        )
        return {
            **out,
            "project_id": pid,
            "overview_path": out.get("rel_path", rel_path),
            "already_exists": False,
            "status": st_clean,
        }

    def list_entities_by_state(
        self,
        state: str,
        *,
        entity_type: str | None = None,
        domain: str | None = None,
        limit: int = 80,
    ) -> dict[str, Any]:
        """Consulta entidades por cualquiera de los 10 estados independientes (Sección 25)."""
        st_raw = str(state or "").strip().lower().replace("_", "-").replace(" ", "-")
        alias = {
            "suspendido": "suspended",
            "suspendidas": "suspended",
            "suspendidos": "suspended",
            "pausado": "suspended",
            "pausadas": "suspended",
            "exploratorio": "exploratory-interest",
            "interes-exploratorio": "exploratory-interest",
            "en-formacion": "in-training",
            "formacion": "in-training",
            "en-aplicacion": "in-application",
            "investigacion-activa": "active-research",
            "activa": "active-research",
            "competencia-demostrada": "demonstrated-competency",
            "pendiente-de-estudio": "pending-study",
            "bloqueado": "blocked",
            "completado": "completed",
            "descartado": "discarded",
        }
        st = alias.get(st_raw, st_raw)
        notes = self.indexer.list_notes(
            status=st,
            entity_type=entity_type,
            domain=domain,
            include_templates=False,
            include_index_boiler=False,
            limit=limit,
        )
        items = [
            {
                "note_id": n["note_id"],
                "title": n["title"],
                "rel_path": n["rel_path"],
                "entity_type": n["entity_type"],
                "domain": n["domain"],
                "macro_domain": n["macro_domain"],
                "secondary_domains": n["secondary_domains"],
                "status": n["status"],
                "learning_state": n["learning_state"],
                "project_state": n["project_state"],
                "hypothesis_state": n["hypothesis_state"],
                "updated": n["updated"],
            }
            for n in notes
        ]
        return {"ok": True, "state": st, "count": len(items), "items": items}

    def get_domain_overview(
        self,
        *,
        notes_cache: list[dict[str, Any]] | None = None,
        comp_tree_cache: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Resumen diferenciado por los 12 macro-dominios cognitivos (Sección 24 y 25 — cero % global de dominio)."""
        notes = notes_cache if notes_cache is not None else self.indexer.list_notes(include_templates=False, include_index_boiler=False, limit=1500)
        comp_tree = comp_tree_cache if comp_tree_cache is not None else self.get_competency_tree()
        comps_by_macro: dict[str, list[dict[str, Any]]] = {m["id"]: [] for m in MACRO_DOMAINS}
        for c in comp_tree["nodes"]:
            md = resolve_macro_domain(c["domain"])
            comps_by_macro.setdefault(md, []).append(c)

        buckets: dict[str, dict[str, Any]] = {}
        for md in MACRO_DOMAINS:
            buckets[md["id"]] = {
                "id": md["id"],
                "label": md["label"],
                "color": md["color"],
                "ring_index": md["ring_index"],
                "primary_documents": 0,
                "interdisciplinary_links": 0,
                "active_research": 0,
                "tech_projects": 0,
                "experiments_recorded": 0,
                "open_problems": 0,
                "references_count": 0,
                "demonstrated_competencies": 0,
                "total_competencies": len(comps_by_macro.get(md["id"], [])),
                "by_state": {s: 0 for s in LIFECYCLE_STATES},
                "pending_development": True,
            }

        for n in notes:
            md = n["macro_domain"]
            if md not in buckets:
                continue
            b = buckets[md]
            b["primary_documents"] += 1
            b["pending_development"] = False
            et = n["entity_type"]
            if et == "research-project":
                b["active_research"] += 1
            elif et == "project":
                b["tech_projects"] += 1
            elif et == "experiment":
                b["experiments_recorded"] += 1
            elif et in {"contradiction", "open-question"}:
                b["open_problems"] += 1
            refs = (n.get("metadata") or {}).get("references") or []
            if isinstance(refs, list):
                b["references_count"] += len(refs)
            for st_val in {n["status"], n["learning_state"], n["project_state"]}:
                if st_val in b["by_state"]:
                    b["by_state"][st_val] += 1
            for smd in n.get("secondary_macro_domains") or []:
                if smd in buckets and smd != md:
                    buckets[smd]["interdisciplinary_links"] += 1

        for md_id, clist in comps_by_macro.items():
            if md_id in buckets:
                buckets[md_id]["demonstrated_competencies"] = sum(1 for c in clist if c["acquired"])

        library_papers = len(
            self.indexer.list_notes(domain="library", include_secondary_domains=False, include_templates=False, include_index_boiler=False)
        )
        return {
            "ok": True,
            "domains": list(buckets.values()),
            "library_documents_count": library_papers,
            "library_pending_development": library_papers == 0,
            "policy": (
                "Indicadores diferenciados por dominio y tipo de actividad. "
                "No se calcula ningún porcentaje global arbitrario de conocimiento del usuario."
            ),
        }

    def prioritize_focus(
        self,
        *,
        projects_cache: list[dict[str, Any]] | None = None,
        comp_tree_cache: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Guía anti-dispersión: prioriza áreas activas, detecta cuellos de botella y visibiliza líneas suspendidas (Sección 25)."""
        projects = projects_cache if projects_cache is not None else self.list_projects()
        active_res = [
            p for p in projects
            if p["entity_type"] == "research-project"
            and p.get("project_state") in {"active-research", "in-progress", "active", "in-application"}
        ]
        active_tech = [
            p for p in projects
            if p["entity_type"] == "project"
            and p.get("project_state") in {"in-progress", "in-application", "active"}
        ]
        suspended = self.list_entities_by_state("suspended")["items"]
        exploratory = self.list_entities_by_state("exploratory-interest")["items"]

        # Calcular competencias puente con mayor impacto aguas abajo (cuántas competencias dependen de ellas)
        comp_tree = comp_tree_cache if comp_tree_cache is not None else self.get_competency_tree()
        downstream: dict[str, int] = {n["id"]: 0 for n in comp_tree["nodes"]}
        for ed in comp_tree["edges"]:
            if ed["source"] in downstream:
                downstream[ed["source"]] += 1
        bottlenecks = [
            {
                "id": n["id"],
                "title": n["title"],
                "domain": n["domain"],
                "status": n["status"],
                "unlocks_count": downstream.get(n["id"], 0),
                "ready_to_study": n["ready_to_study"],
            }
            for n in comp_tree["nodes"]
            if not n["acquired"] and downstream.get(n["id"], 0) > 0
        ]
        bottlenecks.sort(key=lambda x: (-x["unlocks_count"], 0 if x["ready_to_study"] else 1, x["title"]))

        total_active_fronts = len(active_res) + len(active_tech)
        dispersion_warning = (
            f"Tienes {total_active_fronts} frentes activos simultáneos ({len(active_res)} investigaciones y {len(active_tech)} proyectos). "
            "Conviene concentrar esfuerzo en 1 investigación principal y 1–2 entregables técnicos antes de abrir frentes nuevos."
            if total_active_fronts > 3
            else "Carga de frentes activos controlada."
        )
        return {
            "ok": True,
            "active_research": [{"project_id": p["project_id"], "title": p["title"], "status": p["project_state"]} for p in active_res],
            "active_projects": [{"project_id": p["project_id"], "title": p["title"], "status": p["project_state"]} for p in active_tech],
            "suspended_items": suspended,
            "exploratory_count": len(exploratory),
            "high_leverage_prerequisites": bottlenecks[:6],
            "dispersion_risk": total_active_fronts > 3,
            "recommendation": dispersion_warning,
        }

    def find_related_concepts(self, concept_id: str, *, hops: int = 2) -> dict[str, Any]:
        note = self.indexer.get_note(concept_id)
        if note is None:
            hits = self.search(concept_id, limit=1)["results"]
            if not hits:
                return {"ok": False, "error": f"Concepto no encontrado: '{concept_id}'."}
            note = self.indexer.get_note(hits[0]["note_id"])
        assert note is not None
        neighbors = self.indexer.get_neighbors(note["note_id"], hops=hops)
        # Complementar con vecinos semánticos (marcados explícitamente como similitud, NO relación semántica)
        sem_related = [
            {
                "note_id": h["note_id"],
                "rel_path": h["rel_path"],
                "title": h["title"],
                "domain": h["domain"],
                "semantic_similarity": h["semantic_score"],
                "kind": "semantic_similarity_only",
            }
            for h in self.embeddings.semantic_search(note["title"] + " " + (note["body"] or "")[:240], top_k=6)
            if h["note_id"] != note["note_id"]
        ]
        return {
            "ok": True,
            "note": {"note_id": note["note_id"], "title": note["title"], "rel_path": note["rel_path"], "domain": note["domain"]},
            "explicit_relations": neighbors,
            "semantic_neighbors": sem_related,
        }

    def get_pending_tasks(self, *, project: str | None = None, limit: int = 60) -> dict[str, Any]:
        tasks = self.indexer.list_tasks(only_pending=True, project=project, limit=limit)
        return {"ok": True, "count": len(tasks), "tasks": tasks}

    def open_view(self, view_id: str, context: dict[str, Any] | None = None) -> dict[str, Any]:
        """Solicita al plugin Ophanim abrir una vista/modo o nota concreta en Obsidian."""
        ctx = dict(context or {})
        valid_views = {
            "ophanim",
            "neural-brain",
            "knowledge-universe",
            "graph",
            "research-tree",
            "competency-tree",
            "timeline",
            "note",
            "dashboard",
        }
        vid = str(view_id or "ophanim").strip().lower()
        if vid not in valid_views:
            vid = "ophanim"

        if vid == "note" and ctx.get("note_id") and not ctx.get("rel_path"):
            found = self.indexer.get_note(str(ctx["note_id"]))
            if found:
                ctx["rel_path"] = found["rel_path"]
                ctx["title"] = found["title"]

        ev = self.events.publish("open_view", {"view_id": vid, "context": ctx}, entity_id=str(ctx.get("note_id") or ctx.get("project_id") or vid), source="seraph", queue_if_offline=True)
        vault_name = self.vault_root.name
        obsidian_uri = (
            f"obsidian://open?vault={quote(vault_name)}&file={quote(str(ctx['rel_path']))}"
            if ctx.get("rel_path")
            else f"obsidian://open?vault={quote(vault_name)}"
        )
        return {
            "ok": True,
            "view_id": vid,
            "context": ctx,
            "obsidian_connected": self.events.obsidian_connected,
            "queued_for_reconnect": not self.events.obsidian_connected,
            "obsidian_uri": obsidian_uri,
            "event_seq": ev["seq"],
        }

    def resolve_note_for_open(
        self,
        *,
        target: str = "",
        note_id: str = "",
        rel_path: str = "",
    ) -> dict[str, Any]:
        """Resuelve una nota real en el índice y disco sin crear ni inventar archivos (Sección 6)."""
        import unicodedata

        def _nf(s: str) -> str:
            t = "".join(c for c in unicodedata.normalize("NFD", str(s or "").strip()) if not unicodedata.combining(c))
            return re.sub(r"\s+", " ", t).strip().lower()

        def _verify_on_disk(note: dict[str, Any]) -> dict[str, Any] | None:
            rp = str(note.get("rel_path") or "").replace("\\", "/")
            if not rp:
                return None
            try:
                norm_rel, full = self.vault_io.resolve_safe_path(rp)
            except Exception:
                return None
            if not full.is_file():
                return None
            return {
                "note_id": str(note.get("note_id") or ""),
                "rel_path": norm_rel,
                "title": str(note.get("title") or full.stem),
                "domain": str(note.get("domain") or ""),
                "status": str(note.get("status") or ""),
            }

        # 1. Resolución directa por note_id
        if note_id:
            found = self.indexer.get_note(str(note_id).strip())
            if found:
                ver = _verify_on_disk(found)
                if ver:
                    return {"ok": True, "status": "resolved", "note": ver}
                return {"ok": False, "status": "not_found", "exists": False, "error": f"El archivo '{found.get('rel_path')}' ya no existe en disco.", "related": []}

        # 2. Resolución directa por rel_path exacto (verificando pertenencia a la bóveda autorizada)
        cand_rel = str(rel_path or (target if target.lower().endswith(".md") else "")).replace("\\", "/").strip()
        if cand_rel:
            try:
                norm_rel, full = self.vault_io.resolve_safe_path(cand_rel)
                if full.is_file():
                    by_path = self.indexer.get_note(norm_rel)
                    if by_path:
                        return {"ok": True, "status": "resolved", "note": _verify_on_disk(by_path)}
                    return {
                        "ok": True,
                        "status": "resolved",
                        "note": {"note_id": "", "rel_path": norm_rel, "title": full.stem, "domain": "", "status": ""},
                    }
            except PathSecurityError as exc:
                return {"ok": False, "status": "path_not_authorized", "exists": False, "error": str(exc), "related": []}
            except Exception:
                pass

        # 3. Buscar en el índice por nombre de archivo, título o FTS
        q = str(target or rel_path or note_id).strip()
        q_clean = q[:-3] if q.lower().endswith(".md") else q
        qf = _nf(q_clean)
        all_notes = self.indexer.list_notes(include_archived=False, include_templates=False, include_index_boiler=False, limit=1500)

        # Coincidencias exactas por nombre de archivo o título
        exact_matches: list[dict[str, Any]] = []
        for n in all_notes:
            rp = str(n.get("rel_path") or "")
            fname = rp.rsplit("/", 1)[-1]
            stem = fname[:-3] if fname.lower().endswith(".md") else fname
            if q and (
                rp.lower() == q.lower()
                or fname.lower() == q.lower()
                or _nf(stem) == qf
                or _nf(n.get("title") or "") == qf
            ):
                ver = _verify_on_disk(n)
                if ver:
                    exact_matches.append(ver)

        if len(exact_matches) == 1:
            return {"ok": True, "status": "resolved", "note": exact_matches[0]}
        if len(exact_matches) > 1:
            return {
                "ok": False,
                "status": "ambiguous",
                "exists": True,
                "error": f"Existen {len(exact_matches)} notas con coincidencia exacta para «{q}».",
                "options": exact_matches[:8],
                "related": exact_matches[:8],
            }

        # Si el usuario pidió explícitamente un archivo .md concreto y no existe -> NO sustituir silenciosamente por otro archivo!
        if q.lower().endswith(".md"):
            tokens = [t for t in re.split(r"[\s_\-./]+", q_clean) if len(t) >= 3]
            related: list[dict[str, Any]] = []
            seen_rel: set[str] = set()
            for tok in tokens[:4]:
                for hit in self.indexer.search_fts(tok, limit=6):
                    ver = _verify_on_disk(hit)
                    if ver and ver["rel_path"] not in seen_rel:
                        seen_rel.add(ver["rel_path"])
                        related.append(ver)
            return {
                "ok": False,
                "status": "not_found",
                "exists": False,
                "error": f"El documento «{q}» no existe en Neural Archive ni en el índice de la bóveda.",
                "related": related[:5],
            }

        # Coincidencias por título parcial o FTS para consultas por nombre natural
        fts_hits = self.indexer.search_fts(q_clean, limit=12) if q_clean else []
        verified_hits: list[dict[str, Any]] = []
        seen_ids: set[str] = set()
        for h in fts_hits:
            ver = _verify_on_disk(h)
            if ver and ver["rel_path"] not in seen_ids:
                seen_ids.add(ver["rel_path"])
                verified_hits.append(ver)

        # Priorizar coincidencia única donde el título contiene la frase exacta
        title_contains = [v for v in verified_hits if qf and qf in _nf(v["title"])]
        if len(title_contains) == 1:
            return {"ok": True, "status": "resolved", "note": title_contains[0]}
        if len(verified_hits) == 1:
            return {"ok": True, "status": "resolved", "note": verified_hits[0]}
        if len(title_contains) > 1:
            return {
                "ok": False,
                "status": "ambiguous",
                "exists": True,
                "error": f"Hay {len(title_contains)} notas coincidentes con «{q}».",
                "options": title_contains[:8],
                "related": title_contains[:8],
            }
        if verified_hits:
            return {
                "ok": False,
                "status": "ambiguous",
                "exists": True,
                "error": f"No hubo coincidencia exacta para «{q}», pero encontré {len(verified_hits)} notas relacionadas.",
                "options": verified_hits[:8],
                "related": verified_hits[:8],
            }
        return {
            "ok": False,
            "status": "not_found",
            "exists": False,
            "error": f"No encontré ninguna nota real coincidente con «{q}» en Neural Archive.",
            "related": [],
        }

    def open_note(
        self,
        target: str = "",
        *,
        note_id: str = "",
        rel_path: str = "",
        request_id: str = "",
        action_id: str = "",
        preserve_ophanim: bool = True,
        wait_ack_s: float = 2.5,
        actor: str = "seraph",
    ) -> dict[str, Any]:
        """Abre un documento Markdown real en Obsidian con verificación correlacionada por request_id/action_id (Sección 6)."""
        import time as _time
        import uuid as _uuid

        req_id = str(request_id or f"req-{_uuid.uuid4().hex[:10]}")
        act_id = str(action_id or f"act-{_uuid.uuid4().hex[:8]}")
        vault_id = self.vault_root.name
        now_utc = datetime.now(timezone.utc).isoformat()

        # Pasos 1–3: Resolver existencia real en índice y bóveda autorizada
        resolved = self.resolve_note_for_open(target=target, note_id=note_id, rel_path=rel_path)
        if not resolved.get("ok"):
            return {
                "ok": False,
                "confirmed": False,
                "visible": False,
                "status": resolved.get("status") or "not_found",
                "exists": bool(resolved.get("exists", False)),
                "request_id": req_id,
                "action_id": act_id,
                "vault_id": vault_id,
                "note_id": str(note_id or ""),
                "rel_path": str(rel_path or ""),
                "active_file": "",
                "active_leaf": "",
                "timestamp": now_utc,
                "error": str(resolved.get("error") or "Nota no encontrada."),
                "options": resolved.get("options") or [],
                "related": resolved.get("related") or [],
                "obsidian_connected": self.events.obsidian_connected,
                "queued_for_reconnect": False,
            }

        note = resolved["note"]
        canon_id = note["note_id"]
        canon_rel = note["rel_path"]
        canon_title = note["title"]
        obsidian_uri = f"obsidian://open?vault={quote(vault_id)}&file={quote(canon_rel)}"

        payload = {
            "request_id": req_id,
            "action_id": act_id,
            "vault_id": vault_id,
            "note_id": canon_id,
            "rel_path": canon_rel,
            "title": canon_title,
            "preserve_ophanim": bool(preserve_ophanim),
        }
        ev = self.events.publish(
            "note.open_requested",
            payload,
            entity_id=canon_id or canon_rel,
            source=actor,
            correlation_id=req_id,
            queue_if_offline=True,
        )

        # Si el plugin no está conectado -> queda en cola (JAMÁS marcar como abierto/confirmado)
        if not self.events.obsidian_connected:
            return {
                "ok": False,
                "confirmed": False,
                "visible": False,
                "status": "QUEUED",
                "exists": True,
                "request_id": req_id,
                "action_id": act_id,
                "vault_id": vault_id,
                "note_id": canon_id,
                "rel_path": canon_rel,
                "title": canon_title,
                "active_file": "",
                "active_leaf": "",
                "timestamp": now_utc,
                "error": "El plugin de Obsidian no está conectado; la apertura quedó en cola sin confirmación visible.",
                "obsidian_connected": False,
                "queued_for_reconnect": True,
                "obsidian_uri": obsidian_uri,
                "event_seq": ev["seq"],
            }

        # Paso 7–8: Esperar confirmación correlacionada ESTRICTAMENTE por request_id + action_id + rel_path
        deadline = _time.monotonic() + max(0.05, float(wait_ack_s))
        while True:
            for item in self.events.replay_since(ev["seq"]):
                itype = item.get("type")
                if itype not in {"note.open_confirmed", "note.open_failed"}:
                    continue
                if item.get("source") != "obsidian":
                    continue
                pl = item.get("payload") or {}
                if pl.get("request_id") != req_id or pl.get("action_id") != act_id:
                    continue
                ack_rel = str(pl.get("rel_path") or "").replace("\\", "/")
                ack_active = str(pl.get("active_file") or "").replace("\\", "/")
                if itype == "note.open_failed" or pl.get("error"):
                    return {
                        "ok": False,
                        "confirmed": False,
                        "visible": False,
                        "status": "FAILED",
                        "exists": True,
                        "request_id": req_id,
                        "action_id": act_id,
                        "vault_id": str(pl.get("vault_id") or vault_id),
                        "note_id": canon_id,
                        "rel_path": canon_rel,
                        "title": canon_title,
                        "active_file": ack_active,
                        "active_leaf": str(pl.get("active_leaf") or ""),
                        "timestamp": str(pl.get("timestamp") or datetime.now(timezone.utc).isoformat()),
                        "error": str(pl.get("error") or "Obsidian reportó un error al abrir el documento."),
                        "obsidian_connected": self.events.obsidian_connected,
                        "queued_for_reconnect": False,
                        "obsidian_uri": obsidian_uri,
                        "event_seq": ev["seq"],
                    }
                # Verificar que el archivo activo reportado coincide realmente con la nota solicitada
                matches_requested = (ack_active.lower() == canon_rel.lower()) and (not ack_rel or ack_rel.lower() == canon_rel.lower())
                if matches_requested:
                    vis = bool(pl.get("visible", False))
                    return {
                        "ok": True,
                        "confirmed": True,
                        "visible": vis,
                        "status": "VERIFIED",
                        "exists": True,
                        "request_id": req_id,
                        "action_id": act_id,
                        "vault_id": str(pl.get("vault_id") or vault_id),
                        "note_id": canon_id,
                        "rel_path": canon_rel,
                        "title": canon_title,
                        "active_file": ack_active,
                        "active_leaf": str(pl.get("active_leaf") or ""),
                        "timestamp": str(pl.get("timestamp") or datetime.now(timezone.utc).isoformat()),
                        "error": "",
                        "obsidian_connected": self.events.obsidian_connected,
                        "queued_for_reconnect": False,
                        "obsidian_uri": obsidian_uri,
                        "event_seq": ev["seq"],
                    }
            if _time.monotonic() >= deadline:
                break
            _time.sleep(0.03)

        return {
            "ok": False,
            "confirmed": False,
            "visible": False,
            "status": "TIMEOUT",
            "exists": True,
            "request_id": req_id,
            "action_id": act_id,
            "vault_id": vault_id,
            "note_id": canon_id,
            "rel_path": canon_rel,
            "title": canon_title,
            "active_file": "",
            "active_leaf": "",
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "error": "Tiempo de espera agotado sin confirmación correlacionada de Obsidian.",
            "obsidian_connected": self.events.obsidian_connected,
            "queued_for_reconnect": False,
            "obsidian_uri": obsidian_uri,
            "event_seq": ev["seq"],
        }

    def get_active_note(self, *, refresh_timeout_s: float = 0.8) -> dict[str, Any]:
        """Consulta el documento Markdown activo real en Obsidian (Sección 6)."""
        import time as _time
        import uuid as _uuid

        req_id = f"actnote-{_uuid.uuid4().hex[:8]}"
        live_confirmed = False
        if self.events.obsidian_connected and refresh_timeout_s > 0:
            ev = self.events.publish("active_note.requested", {"request_id": req_id}, source="seraph", correlation_id=req_id)
            deadline = _time.monotonic() + float(refresh_timeout_s)
            while _time.monotonic() < deadline:
                for item in self.events.replay_since(ev["seq"]):
                    if item.get("type") == "active_note.reported" and item.get("source") == "obsidian":
                        pl = item.get("payload") or {}
                        if pl.get("request_id") == req_id:
                            live_confirmed = True
                            break
                if live_confirmed:
                    break
                _time.sleep(0.03)

        ctx = self.events.get_workspace_context()
        active_file = str(ctx.get("active_file") or "")
        note_meta = self.indexer.get_note(active_file) if active_file else None
        return {
            "ok": bool(active_file) or self.events.obsidian_connected,
            "obsidian_connected": self.events.obsidian_connected,
            "live_confirmed": live_confirmed,
            "vault_id": self.vault_root.name,
            "active_file": active_file,
            "active_leaf": str(ctx.get("active_leaf") or ""),
            "note_id": str((note_meta or {}).get("note_id") or ctx.get("active_note_id") or ""),
            "title": str((note_meta or {}).get("title") or (active_file.rsplit("/", 1)[-1][:-3] if active_file.endswith(".md") else active_file)),
            "visible": bool(ctx.get("active_file_visible", False)),
            "timestamp": str(ctx.get("active_file_updated_utc") or datetime.now(timezone.utc).isoformat()),
        }

    def focus_node(
        self,
        target: str,
        *,
        mode: str | None = None,
        domain: str | None = None,
        actor: str = "seraph",
    ) -> dict[str, Any]:
        """Enfoca un nodo, proyecto o cúmulo de dominio dentro de la escena 3D de Ophanim."""
        q = str(target or "").strip()
        domain_aliases = {
            "fisica": "physics", "física": "physics", "physics": "physics", "fisica fundamental": "physics",
            "matematicas": "mathematics", "matemáticas": "mathematics", "mathematics": "mathematics",
            "astronomia": "astronomy", "astronomía": "astronomy", "astrofisica": "astronomy", "astrofísica": "astronomy", "astronomy": "astronomy",
            "ingenieria": "engineering", "ingeniería": "engineering", "engineering": "engineering", "mecatronica": "engineering", "robotica": "engineering",
            "electronica": "electronics", "electrónica": "electronics", "embebidos": "electronics", "electronics": "electronics",
            "computacion": "computing", "computación": "computing", "software": "computing", "computing": "computing",
            "ia": "ai", "ai": "ai", "inteligencia artificial": "ai", "machine learning": "ai",
            "fotonica": "photonics", "fotónica": "photonics", "optica": "photonics", "óptica": "photonics", "photonics": "photonics", "laser": "photonics",
            "neurociencia": "emerging-tech", "emergentes": "emerging-tech", "materiales": "emerging-tech", "emerging-tech": "emerging-tech",
            "investigacion": "research-projects", "investigación": "research-projects", "research": "research-projects",
            "proyectos": "research-projects", "projects": "research-projects", "research-projects": "research-projects",
            "formacion": "academic", "formación": "academic", "academico": "academic", "academic": "academic",
            "biblioteca": "library-memory", "library": "library-memory", "memoria": "library-memory", "library-memory": "library-memory",
            "cognitive-memory": "library-memory", "seraph": "library-memory", "ojo": "library-memory",
        }
        resolved_domain = domain or domain_aliases.get(q.lower())
        resolved_note = self.indexer.get_note(q) if q else None
        if resolved_note is None and q and not resolved_domain:
            hits = self.search(q, limit=1, emit_events=False).get("results") or []
            if hits:
                resolved_note = self.indexer.get_note(hits[0]["note_id"])

        payload: dict[str, Any] = {
            "target": q,
            "node_id": resolved_note["note_id"] if resolved_note else None,
            "title": resolved_note["title"] if resolved_note else (resolved_domain or q),
            "rel_path": resolved_note["rel_path"] if resolved_note else "",
            "domain": resolved_domain or (resolved_note["domain"] if resolved_note else None),
            "mode": mode,
        }
        ev = self.events.publish(
            "workspace.focus_requested",
            payload,
            entity_id=str(payload["node_id"] or payload["domain"] or ""),
            source=actor,
            queue_if_offline=True,
        )
        return {
            "ok": bool(payload["node_id"] or payload["domain"]),
            **payload,
            "obsidian_connected": self.events.obsidian_connected,
            "event_seq": ev["seq"],
        }

    def get_workspace_context(self) -> dict[str, Any]:
        return {"ok": True, "obsidian_connected": self.events.obsidian_connected, **self.events.get_workspace_context()}

    def update_workspace_context(self, patch: dict[str, Any], *, source: str = "obsidian") -> dict[str, Any]:
        snap = self.events.update_workspace_context(patch, source=source)
        return {"ok": True, **snap}

    def get_recent_events(self, *, since_seq: int = 0, limit: int = 60) -> dict[str, Any]:
        events = self.events.replay_since(since_seq, limit=limit)
        return {"ok": True, "current_seq": self.events.current_seq, "count": len(events), "events": events}

    def notify_obsidian_vault_event(
        self,
        event_kind: str,
        rel_path: str,
        *,
        old_path: str = "",
        correlation_id: str = "",
    ) -> dict[str, Any]:
        ev_map = {
            "create": "note.created",
            "modify": "note.updated",
            "delete": "note.deleted",
            "rename": "note.renamed",
            "move": "note.moved",
        }
        canonical = ev_map.get(str(event_kind or "modify").lower(), "note.updated")
        sync_res = self.sync_incremental()
        note = self.indexer.get_note(rel_path) if rel_path else None
        nd = self._node_delta(note["note_id"]) if note else None
        nid = note["note_id"] if note else rel_path
        rev = note["revision"] if note else ""
        ev = self.events.publish(
            canonical,
            {"event": event_kind, "rel_path": rel_path, "old_path": old_path, "node": nd, "sync": sync_res},
            entity_id=nid,
            source="obsidian",
            revision=rev,
            correlation_id=correlation_id,
        )
        delta_payload: dict[str, Any] = {"incremental": True, "sync": sync_res}
        if canonical == "note.created" and nd:
            delta_payload["added_nodes"] = [nd]
        elif canonical in {"note.updated", "note.renamed", "note.moved"} and nd:
            delta_payload["updated_nodes"] = [nd]
        elif canonical == "note.deleted":
            delta_payload["removed_ids"] = [nid]
        self.events.publish("graph.updated", delta_payload, entity_id=nid, source="obsidian", revision=rev, correlation_id=correlation_id)
        return {"ok": True, "event": canonical, "rel_path": rel_path, "event_id": ev["event_id"], "seq": ev["seq"], "sync": sync_res}

    def get_diagnostics(self) -> dict[str, Any]:
        return {
            "ok": True,
            "vault_root": str(self.vault_root),
            "vault_exists": self.vault_root.is_dir(),
            "token_file": str(self.auth.token_path),
            "token_present": self.auth.token_path.is_file(),
            "watcher_running": self._watcher.is_running,
            "obsidian_connected": self.events.obsidian_connected,
            "current_seq": self.events.current_seq,
            "last_sync_utc": self.events.last_sync_utc,
            "workspace_context": self.events.get_workspace_context(),
            "embeddings": self.embeddings.status(),
        }

    # ------------------------------------------------------------------
    # Dashboard real, Timeline, Startup Brief y Benchmark
    # ------------------------------------------------------------------
    def get_dashboard_summary(self) -> dict[str, Any]:
        """Devuelve indicadores 100 % vinculados a documentos reales de la bóveda (cero cifras inventadas)."""
        projects = self.list_projects()
        inactive_states = {"completed", "suspended", "discarded", "closed"}
        research_active = [
            p for p in projects
            if p["entity_type"] == "research-project"
            and str(p.get("project_state") or p.get("status") or "").lower() not in inactive_states
        ]
        tech_projects = [
            p for p in projects
            if p["entity_type"] == "project"
            and str(p.get("project_state") or p.get("status") or "").lower() not in inactive_states
        ]
        historical_completed = [
            p for p in projects
            if str(p.get("project_state") or p.get("status") or "").lower() == "completed"
        ]
        suspended_projects = [
            p for p in projects
            if str(p.get("project_state") or p.get("status") or "").lower() == "suspended"
        ]
        pending_milestones = [
            {
                "note_id": m["note_id"],
                "title": m["title"],
                "rel_path": m["rel_path"],
                "project": m["project"],
                "status": m["status"] or "pending",
                "weight": m["weight"],
                "updated": m["updated"],
            }
            for m in self.indexer.list_notes(entity_type="milestone", include_templates=False)
            if not m["validated"] and (m["status"] or "pending") != "discarded"
        ]
        contradictions = [
            {
                "note_id": c["note_id"],
                "title": c["title"],
                "rel_path": c["rel_path"],
                "project": c["project"],
                "status": c["status"],
                "entity_type": c["entity_type"],
                "updated": c["updated"],
            }
            for c in (
                self.indexer.list_notes(entity_type="contradiction", include_templates=False)
                + self.indexer.list_notes(entity_type="open-question", include_templates=False)
            )
        ]
        recent_sessions = [
            {
                "note_id": s["note_id"],
                "title": s["title"],
                "rel_path": s["rel_path"],
                "project": s["project"],
                "updated": s["updated"],
            }
            for s in self.indexer.list_notes(entity_type="study-session", include_templates=False, limit=8)
        ]
        comp_tree = self.get_competency_tree()
        developing_comps = [n for n in comp_tree["nodes"] if not n["acquired"]][:12]
        recent_docs = [
            {
                "note_id": d["note_id"],
                "title": d["title"],
                "rel_path": d["rel_path"],
                "domain": d["domain"],
                "entity_type": d["entity_type"],
                "updated": d["updated"],
            }
            for d in self.indexer.list_notes(include_templates=False, include_index_boiler=False, limit=12)
        ]
        tasks = self.indexer.list_tasks(only_pending=True, limit=20)
        graph = self.indexer.get_graph_snapshot(include_templates=False, include_index_boiler=False)
        broken = self.indexer.find_broken_links()

        return {
            "ok": True,
            "vault_name": self.vault_root.name,
            "vault_root": str(self.vault_root),
            "seraph_connected": True,
            "obsidian_connected": self.events.obsidian_connected,
            "last_sync_utc": self.events.last_sync_utc,
            "event_seq": self.events.current_seq,
            "workspace_context": self.events.get_workspace_context(),
            "active_research": research_active,
            "active_projects": tech_projects,
            "historical_completed": historical_completed,
            "suspended_projects": suspended_projects,
            "priority_tasks": tasks,
            "pending_milestones": pending_milestones[:15],
            "contradictions": contradictions,
            "recent_sessions": recent_sessions,
            "developing_competencies": developing_comps,
            "recent_documents": recent_docs,
            "macro_domains": self.get_domain_overview(comp_tree_cache=comp_tree)["domains"],
            "focus_guidance": self.prioritize_focus(projects_cache=projects, comp_tree_cache=comp_tree),
            "graph_stats": {
                "substantive_nodes": graph["node_count"],
                "relations": graph["edge_count"],
                "broken_links": len(broken),
            },
            "embeddings": self.embeddings.status(),
            "session_policy": self.sessions.get_policy(),
        }

    def get_timeline(
        self,
        *,
        limit: int = 80,
        project_id: str | None = None,
        note_id: str | None = None,
        domain: str | None = None,
        entity_type: str | None = None,
        relation: str | None = None,
        date_from: str | None = None,
        date_to: str | None = None,
        status: str | None = None,
    ) -> dict[str, Any]:
        """Devuelve la línea de tiempo real de la bóveda con filtrado contextual verificable (Sección 7).

        JAMÁS inventa hitos ni fechas retrospectivas: si una investigación acaba de crearse,
        devuelve únicamente sus registros reales y marca `initial_state_only=True`.
        """
        from .schema import normalize_domain_id, resolve_macro_domain

        all_notes = self.indexer.list_notes(include_templates=False, include_index_boiler=False, limit=1500)
        total_unfiltered = len(all_notes)
        pid = str(project_id or "").strip()
        nid = str(note_id or "").strip()
        dom = normalize_domain_id(domain or "")
        etype = str(entity_type or "").strip().lower()
        rel_filter = str(relation or "").strip().lower()
        st_filter = str(status or "").strip().lower()
        d_from = str(date_from or "").strip()
        d_to = str(date_to or "").strip()

        applied_filter: dict[str, str] = {}
        if pid:
            applied_filter["project_id"] = pid
        if nid:
            applied_filter["note_id"] = nid
        if dom:
            applied_filter["domain"] = dom
        if etype:
            applied_filter["entity_type"] = etype
        if rel_filter:
            applied_filter["relation"] = rel_filter
        if st_filter:
            applied_filter["status"] = st_filter
        if d_from:
            applied_filter["date_from"] = d_from
        if d_to:
            applied_filter["date_to"] = d_to

        # Si hay filtro por proyecto o nota, calcular vecindad real en el grafo indexado
        allowed_ids: set[str] | None = None
        if pid or nid:
            anchor_id = pid or nid
            allowed_ids = {anchor_id}
            # Coincidencia por propiedad `project`
            for n in all_notes:
                if pid and str(n.get("project") or "").strip() == pid:
                    allowed_ids.add(n["note_id"])
            # Coincidencia por aristas reales del grafo (belongs_to, derives_from, supports, etc.)
            try:
                graph = self.indexer.get_graph_snapshot(include_templates=False, include_index_boiler=False, include_archived=True, max_nodes=1500)
                for edge in graph.get("edges") or []:
                    src = str(edge.get("source") or "")
                    dst = str(edge.get("target") or "")
                    erel = str(edge.get("relation") or "").lower()
                    if rel_filter and erel != rel_filter:
                        continue
                    if src == anchor_id and dst:
                        allowed_ids.add(dst)
                    elif dst == anchor_id and src:
                        allowed_ids.add(src)
            except Exception:
                pass

        items: list[dict[str, Any]] = []
        for n in all_notes:
            dt = str(n.get("updated") or n.get("created") or "").strip()
            if not dt:
                continue
            if allowed_ids is not None and n["note_id"] not in allowed_ids:
                continue
            if dom:
                ndom = normalize_domain_id(n.get("domain") or "")
                nmacro = resolve_macro_domain(ndom)
                nsec = [normalize_domain_id(x) for x in (n.get("secondary_domains") or [])]
                if dom not in {ndom, nmacro} and dom not in nsec:
                    continue
            if etype and str(n.get("entity_type") or "").lower() != etype:
                continue
            if st_filter and str(n.get("status") or "").lower() != st_filter:
                continue
            if d_from and dt < d_from:
                continue
            if d_to and dt > d_to:
                continue

            nt = str(n.get("entity_type") or "").lower()
            created_v = str(n.get("created") or "")
            updated_v = str(n.get("updated") or "")
            if nt == "research-project":
                ev_kind = "project-created"
            elif nt in {"study-session", "milestone", "evidence", "experiment", "contradiction"}:
                ev_kind = nt
            elif updated_v and created_v and updated_v != created_v:
                ev_kind = "updated"
            else:
                ev_kind = "created"

            items.append(
                {
                    "id": n["note_id"],
                    "title": n["title"],
                    "rel_path": n["rel_path"],
                    "domain": n["domain"],
                    "secondary_domains": list(n.get("secondary_domains") or []),
                    "color": n["color"],
                    "entity_type": n["entity_type"],
                    "event_kind": ev_kind,
                    "status": n["status"],
                    "project": n["project"],
                    "date": dt,
                    "created": created_v,
                    "updated": updated_v,
                }
            )

        items.sort(key=lambda x: (x["date"], x["title"]), reverse=True)
        sliced = items[: max(1, int(limit))]
        unique_dates = {it["date"] for it in sliced if it.get("date")}
        initial_state_only = bool(applied_filter and len(sliced) <= 2 and len(unique_dates) <= 1)
        return {
            "ok": True,
            "count": len(sliced),
            "total_matched": len(items),
            "total_unfiltered": total_unfiltered,
            "filter": applied_filter,
            "filter_applied": bool(applied_filter),
            "initial_state_only": initial_state_only,
            "events": sliced,
            "items": sliced,
        }

    def get_startup_brief(self) -> dict[str, Any]:
        """Resumen factual de inicio de jornada para SERAPH Desktop (Sección 18.3 / 18.5)."""
        dash = self.get_dashboard_summary()
        lines: list[str] = []
        if dash["active_research"]:
            p0 = dash["active_research"][0]
            pct = p0["progress"]["progress_pct"]
            pct_txt = f"{pct:.1f} %" if pct is not None else "sin peso"
            lines.append(
                f"Investigación activa: {p0['title']} ({p0['progress']['validated_milestones']}/{p0['progress']['total_milestones']} hitos validados, {pct_txt} de ruta)."
            )
        if dash["contradictions"]:
            lines.append(f"Cuestiones abiertas / contradicciones registradas: {len(dash['contradictions'])} (p. ej. {dash['contradictions'][0]['title']}).")
        if dash["priority_tasks"]:
            lines.append(f"Tareas pendientes documentadas: {len(dash['priority_tasks'])}.")
        if dash["recent_sessions"]:
            lines.append(f"Última sesión registrada: {dash['recent_sessions'][0]['title']} ({dash['recent_sessions'][0]['updated']}).")
        if not lines:
            lines.append("Neural Archive está sincronizado y listo sin tareas atrasadas.")
        return {
            "ok": True,
            "summary_text": " ".join(lines),
            "active_research": dash["active_research"],
            "contradictions_count": len(dash["contradictions"]),
            "pending_tasks_count": len(dash["priority_tasks"]),
            "last_session": dash["recent_sessions"][0] if dash["recent_sessions"] else None,
        }

    def benchmark_retrieval(self, queries: list[dict[str, Any]]) -> dict[str, Any]:
        """Evalúa latencia, uso de RAM y precisión Hit@3 del motor híbrido local."""
        rss_before_mb = 0.0
        try:
            import psutil

            rss_before_mb = psutil.Process(os.getpid()).memory_info().rss / (1024 * 1024)
        except Exception:
            pass

        vec_sync = self.embeddings.sync_vectors_incremental()
        latencies: list[float] = []
        hits_at_3 = 0
        details: list[dict[str, Any]] = []
        for q_item in queries:
            q_txt = str(q_item.get("query") or "")
            expected_id = str(q_item.get("expected_id") or "")
            t0 = time.perf_counter()
            res = self.search(q_txt, limit=5)
            dt_ms = round((time.perf_counter() - t0) * 1000.0, 2)
            latencies.append(dt_ms)
            top3 = [r["note_id"] for r in res["results"][:3]]
            matched = (expected_id in top3) if expected_id else (len(top3) > 0)
            if matched:
                hits_at_3 += 1
            details.append({"query": q_txt, "expected_id": expected_id, "top3": top3, "hit": matched, "latency_ms": dt_ms})

        rss_after_mb = rss_before_mb
        try:
            import psutil

            rss_after_mb = psutil.Process(os.getpid()).memory_info().rss / (1024 * 1024)
        except Exception:
            pass

        return {
            "ok": True,
            "model_id": vec_sync["model_id"],
            "queries_count": len(queries),
            "hit_at_3": round(hits_at_3 / max(1, len(queries)), 4),
            "avg_latency_ms": round(sum(latencies) / max(1, len(latencies)), 2),
            "max_latency_ms": round(max(latencies), 2) if latencies else 0.0,
            "rss_before_mb": round(rss_before_mb, 2),
            "rss_after_mb": round(rss_after_mb, 2),
            "rss_delta_mb": round(rss_after_mb - rss_before_mb, 2),
            "vector_sync": vec_sync,
            "details": details,
        }


_ENGINE_LOCK = threading.RLock()
_ENGINE_SINGLETON: NeuralArchiveEngine | None = None


def get_neural_archive_engine(*, start_watcher: bool = True) -> NeuralArchiveEngine:
    global _ENGINE_SINGLETON
    with _ENGINE_LOCK:
        if _ENGINE_SINGLETON is None:
            root = discover_vault_root()
            _ENGINE_SINGLETON = NeuralArchiveEngine(root, start_watcher=start_watcher)
        elif start_watcher:
            _ENGINE_SINGLETON.start_watcher()
        return _ENGINE_SINGLETON
