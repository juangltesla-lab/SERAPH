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
from pathlib import Path
from typing import Any
from urllib.parse import quote

from .competencies import CompetencyTreeManager
from .embeddings import EmbeddingManager
from .indexer import ArchiveIndexer
from .research import ResearchTreeManager
from .retriever import HybridArchiveRetriever
from .schema import (
    DOMAIN_TO_DEFAULT_FOLDER,
    RELATION_TYPES,
    dump_markdown_note,
    generate_persistent_id,
    infer_domain_from_path,
    normalize_entity_type,
    normalize_relation_entry,
    parse_markdown_note,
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
        watcher_interval_s: float = 2.0,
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

    def _on_external_vault_change(self, sync_res: dict[str, Any]) -> None:
        try:
            self.embeddings.sync_vectors_incremental()
        except Exception:
            pass
        self.events.publish("vault_changed", sync_res)

    def sync_incremental(self, *, force_full: bool = False) -> dict[str, Any]:
        res = self.indexer.sync_incremental(force_full=force_full)
        if res.get("added") or res.get("updated") or res.get("deleted") or force_full:
            try:
                vec_res = self.embeddings.sync_vectors_incremental()
                res["vectors"] = vec_res
            except Exception as exc:
                res["vectors_error"] = str(exc)
        return res

    # ------------------------------------------------------------------
    # Operaciones documentales canónicas (Sección 11 y 15)
    # ------------------------------------------------------------------
    def search(self, query: str, filters: dict[str, Any] | None = None, *, limit: int = 12) -> dict[str, Any]:
        return self.retriever.search(query, filters=filters, limit=limit)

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
        domain = str(data.get("domain") or "").strip().lower()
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

        meta: dict[str, Any] = {
            "title": title,
            "id": note_id,
            "type": entity_type,
            "domain": domain,
            "project": data.get("project") or None,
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
        for extra_k in ("weight", "dependencies", "prerequisites", "tags", "track", "learning_objectives", "stage", "stage_order"):
            if data.get(extra_k) is not None:
                meta[extra_k] = data[extra_k]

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
        self.events.publish("note_created", {"note_id": note_id, "rel_path": res["rel_path"], "title": title})
        return {**res, "note_id": note_id, "title": title, "domain": domain, "entity_type": entity_type}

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
            "title", "status", "epistemic_status", "domain", "project", "provenance",
            "weight", "validated", "evidence", "references", "dependencies", "prerequisites",
            "tags", "relations", "ai_generated", "stage", "stage_order",
        ):
            if k in changes and changes[k] is not None:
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
        self.events.publish("note_updated", {"note_id": note["note_id"], "rel_path": rel_path, "revision": res["revision"]})
        return {**res, "note_id": note["note_id"]}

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
        self.events.publish("relation_linked", {"source_id": src["note_id"], "target_id": dst["note_id"], "relation": rel_clean})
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
        self.events.publish("project_updated", {"project_id": out["project_id"], "milestone_id": out["milestone_id"], "action": "create_milestone"})
        return out

    def update_milestone(self, milestone_id: str, **kwargs: Any) -> dict[str, Any]:
        out = self.research.update_milestone(milestone_id, **kwargs)
        self.events.publish("project_updated", {"milestone_id": out["milestone_id"], "status": out["status"], "action": "update_milestone"})
        return out

    def get_progress(self, project_id: str) -> dict[str, Any]:
        proj = self.research.get_project(project_id)
        return {"ok": True, "project_id": proj["project_id"], "title": proj["title"], **proj["progress"]}

    def register_contradiction(self, project_id: str, data: dict[str, Any], *, actor: str = "seraph") -> dict[str, Any]:
        out = self.research.register_contradiction(project_id, data, actor=actor)
        self.events.publish("contradiction_registered", {"project_id": out["project_id"], "contradiction_id": out["contradiction_id"]})
        return out

    def record_session(self, session_data: dict[str, Any], *, actor: str = "seraph", confirmed: bool = False, idempotency_key: str | None = None) -> dict[str, Any]:
        out = self.sessions.record_session(session_data, actor=actor, confirmed=confirmed, idempotency_key=idempotency_key)
        if out.get("ok"):
            self.events.publish("session_recorded", {"session_id": out["session_id"], "rel_path": out["rel_path"]})
        return out

    def get_competency_tree(self, *, domain: str | None = None) -> dict[str, Any]:
        return self.competencies.get_competency_tree(domain=domain)

    def get_learning_dependencies(self, concept_id: str) -> dict[str, Any]:
        return self.competencies.get_learning_dependencies(concept_id)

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
        valid_views = {"ophanim", "graph", "research-tree", "competency-tree", "timeline", "note", "dashboard"}
        vid = str(view_id or "ophanim").strip().lower()
        if vid not in valid_views:
            vid = "ophanim"

        if vid == "note" and ctx.get("note_id") and not ctx.get("rel_path"):
            found = self.indexer.get_note(str(ctx["note_id"]))
            if found:
                ctx["rel_path"] = found["rel_path"]
                ctx["title"] = found["title"]

        ev = self.events.publish("open_view", {"view_id": vid, "context": ctx}, queue_if_offline=True)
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

    # ------------------------------------------------------------------
    # Dashboard real, Timeline, Startup Brief y Benchmark
    # ------------------------------------------------------------------
    def get_dashboard_summary(self) -> dict[str, Any]:
        """Devuelve indicadores 100 % vinculados a documentos reales de la bóveda (cero cifras inventadas)."""
        projects = self.list_projects()
        research_active = [p for p in projects if p["entity_type"] == "research-project"]
        tech_projects = [p for p in projects if p["entity_type"] == "project"]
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
            "active_research": research_active,
            "active_projects": tech_projects,
            "priority_tasks": tasks,
            "pending_milestones": pending_milestones[:15],
            "contradictions": contradictions,
            "recent_sessions": recent_sessions,
            "developing_competencies": developing_comps,
            "recent_documents": recent_docs,
            "graph_stats": {
                "substantive_nodes": graph["node_count"],
                "relations": graph["edge_count"],
                "broken_links": len(broken),
            },
            "embeddings": self.embeddings.status(),
            "session_policy": self.sessions.get_policy(),
        }

    def get_timeline(self, *, limit: int = 80) -> dict[str, Any]:
        notes = self.indexer.list_notes(include_templates=False, include_index_boiler=False, limit=limit)
        items = [
            {
                "id": n["note_id"],
                "title": n["title"],
                "rel_path": n["rel_path"],
                "domain": n["domain"],
                "color": n["color"],
                "entity_type": n["entity_type"],
                "status": n["status"],
                "project": n["project"],
                "date": n["updated"] or n["created"] or "",
                "created": n["created"],
                "updated": n["updated"],
            }
            for n in notes
            if n["updated"] or n["created"]
        ]
        items.sort(key=lambda x: (x["date"], x["title"]), reverse=True)
        return {"ok": True, "count": len(items), "items": items}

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
