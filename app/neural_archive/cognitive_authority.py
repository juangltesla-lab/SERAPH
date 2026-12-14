"""Motor de Autoridad Cognitiva Integral, Poda Cognitiva, Grafo Epistemológico y Transacciones Compensadas (Sección 27).

Garantías reales:
- Toda operación estructural modifica archivos canónicos Markdown/YAML de la bóveda, actualiza índices SQLite/FTS5/vectores
  y emite eventos reales hacia Ophanim 3D únicamente después de ejecutarse con éxito.
- Las transacciones multi-archivo utilizan pre-snapshots completos en `state_dir/transactions/` con compensación automática
  ante fallos y `rollback_transaction(tx_id)` explícito (nunca se afirma atomicidad OS inexistente entre múltiples archivos).
- La poda cognitiva preserva explícitamente fundamentos científicos generales establecidos (p. ej. gravitación newtoniana,
  principio de equivalencia, análisis dimensional) al archivar o retirar una hipótesis o formulación descartada.
- La invalidación de una afirmación/hipótesis dispara revisión de dependientes diferenciando resultados conservados por
  fundamentos independientes (`preserved-independent-basis`) de los pendientes de revisión o con justificación insuficiente.
"""
from __future__ import annotations

import hashlib
import json
import re
import shutil
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import TYPE_CHECKING, Any

from .schema import (
    DOMAIN_TO_DEFAULT_FOLDER,
    EPISTEMIC_OUTCOMES,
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
from .vault_io import DestructiveConfirmationRequired, StaleNoteRevisionError

if TYPE_CHECKING:
    from .engine import NeuralArchiveEngine

# Relaciones que propagan dependencia epistemológica hacia abajo
_EPISTEMIC_DEP_RELS = {"depends_on", "assumes", "derives_from", "requires"}
_INDEPENDENT_SUPPORT_RELS = {"independently_supported_by", "supports"}

# Palabras clave que identifican fundamentos científicos generales reutilizables dentro de un proyecto
_FOUNDATION_KEYWORDS_RE = re.compile(
    r"(?i)\b(gravitaci[oó]n\s+(?:cl[aá]sica|newtoniana)|principio\s+de\s+equivalencia|"
    r"universalidad\s+de\s+la\s+ca[ií]da\s+libre|an[aá]lisis\s+dimensional|"
    r"definici[oó]n\s+de\s+masa\s+inercial|masas?\s+gravitacionales?|leyes?\s+de\s+newton|"
    r"ecuaciones?\s+de\s+maxwell|transformadas?\s+de\s+(?:lorentz|laplace|fourier)|"
    r"formulaci[oó]n\s+(?:lagrangiana|hamiltoniana))\b"
)


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def _safe_name(text: str, max_len: int = 72) -> str:
    cleaned = re.sub(r'[<>:"/\\|?*]+', "-", str(text or "").strip()).strip(" .")
    return cleaned[:max_len] or f"rama-{uuid.uuid4().hex[:6]}"


class CognitiveAuthorityManager:
    """Administrador transaccional de ramas, poda cognitiva y coherencia epistemológica."""

    def __init__(self, engine: NeuralArchiveEngine):
        self.engine = engine
        self.vault_io = engine.vault_io
        self.indexer = engine.indexer
        self.tx_dir = engine.state_dir / "transactions"
        self.tx_dir.mkdir(parents=True, exist_ok=True)
        self.epistemic_log_path = engine.state_dir / "epistemic_history.jsonl"

    # ------------------------------------------------------------------
    # Utilidades internas de registro y resolución de ramas
    # ------------------------------------------------------------------
    def _record_epistemic_event(self, entry: dict[str, Any]) -> dict[str, Any]:
        rec = {
            "entry_id": f"epi-{uuid.uuid4().hex[:10]}",
            "ts_utc": _utc_now(),
            **entry,
        }
        with self.epistemic_log_path.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
        return rec

    def get_epistemic_history(self, *, entity_id: str | None = None, limit: int = 60) -> dict[str, Any]:
        items: list[dict[str, Any]] = []
        if self.epistemic_log_path.is_file():
            for line in self.epistemic_log_path.read_text(encoding="utf-8", errors="replace").splitlines():
                line = line.strip()
                if not line:
                    continue
                try:
                    obj = json.loads(line)
                except json.JSONDecodeError:
                    continue
                if entity_id:
                    eid = entity_id.strip().lower()
                    hay = json.dumps(obj, ensure_ascii=False).lower()
                    if eid not in hay:
                        continue
                items.append(obj)
        items.reverse()
        out = items[: max(1, min(300, int(limit)))]
        return {"ok": True, "count": len(out), "entries": out}

    def _resolve_note(self, identifier: str, *, include_archived: bool = True) -> dict[str, Any] | None:
        key = str(identifier or "").strip()
        if not key:
            return None
        note = self.indexer.get_note(key)
        if note is not None and (include_archived or not note.get("archived")):
            return note
        all_notes = self.indexer.list_notes(include_archived=include_archived, include_templates=False, limit=2000)
        kl = key.lower()
        for n in all_notes:
            if kl == n["note_id"].lower() or kl == n["title"].lower() or kl in n["title"].lower() or kl in n["note_id"].lower():
                return n
        return None

    def _collect_branch_notes(self, branch_id: str, *, include_archived: bool = False) -> tuple[dict[str, Any], list[dict[str, Any]]]:
        root = self._resolve_note(branch_id, include_archived=include_archived)
        if root is None:
            raise FileNotFoundError(f"Rama o entidad no encontrada: '{branch_id}'.")
        all_notes = self.indexer.list_notes(include_archived=include_archived, include_templates=False, include_index_boiler=False, limit=2000)
        root_id = root["note_id"]
        root_parent = str(Path(root["rel_path"]).parent.as_posix())
        # Si la nota raíz es Overview.md dentro de una subcarpeta propia, incluir toda su carpeta
        own_folder_prefix = ""
        if Path(root["rel_path"]).name.lower() == "overview.md" and "/" in root["rel_path"]:
            own_folder_prefix = root_parent + "/"

        members: list[dict[str, Any]] = []
        seen: set[str] = set()
        for n in all_notes:
            nid = n["note_id"]
            if nid in seen:
                continue
            is_member = (
                nid == root_id
                or str(n.get("project") or "").lower() == root_id.lower()
                or (own_folder_prefix and n["rel_path"].startswith(own_folder_prefix))
            )
            if is_member:
                seen.add(nid)
                members.append(n)
        if root_id not in seen:
            members.insert(0, root)
        return root, members

    def _is_established_foundation(self, note: dict[str, Any], *, branch_root_id: str) -> bool:
        """Diferencia fundamentos científicos generales reutilizables de hipótesis particulares de una rama."""
        if note["note_id"] == branch_root_id:
            return False
        if note["entity_type"] in {"knowledge-domain", "discipline", "competency"}:
            return True
        if str(note.get("epistemic_status") or "").lower() == "established":
            return True
        if str(note.get("project") or "").lower() != branch_root_id.lower():
            return True
        if _FOUNDATION_KEYWORDS_RE.search(note.get("title") or ""):
            return True
        return False

    # ------------------------------------------------------------------
    # 27.5 Transacciones cognitivas (planificación, preview, aplicación y rollback)
    # ------------------------------------------------------------------
    def _tx_meta_path(self, tx_id: str) -> Path:
        safe = re.sub(r"[^a-zA-Z0-9_-]+", "", tx_id)
        return self.tx_dir / f"{safe}.json"

    def preview_transaction(self, plan: dict[str, Any]) -> dict[str, Any]:
        """Simula un plan multi-archivo, verifica revisiones y calcula impacto real antes de ejecutar."""
        ops = list(plan.get("operations") or [])
        if not ops:
            raise ValueError("El plan transaccional debe contener al menos una operación.")
        tx_id = str(plan.get("tx_id") or f"tx-{uuid.uuid4().hex[:10]}")
        kind = str(plan.get("kind") or "structural_transaction")
        branch_id = str(plan.get("branch_id") or "")
        reason = str(plan.get("reason") or "").strip()

        affected_entities: list[dict[str, Any]] = []
        affected_relations: list[dict[str, Any]] = []
        dependent_research: set[str] = set()
        preserved_knowledge = list(plan.get("preserved_knowledge") or [])
        removed_or_archived: list[dict[str, Any]] = []
        revision_checks: dict[str, str] = {}
        validation_errors: list[str] = []
        has_destructive = False

        for idx, op in enumerate(ops):
            op_type = str(op.get("op") or "").strip()
            if op_type == "create_file":
                rel_p = str(op.get("rel_path") or "").replace("\\", "/")
                self.vault_io.resolve_safe_path(rel_p)
                errs = validate_note_metadata(op.get("meta") or {}, rel_path=rel_p)
                validation_errors.extend(f"op[{idx}]: {e}" for e in errs)
                affected_entities.append({"op": op_type, "note_id": op.get("note_id") or "", "rel_path": rel_p})
            elif op_type == "update_file":
                rel_p = str(op.get("rel_path") or "").replace("\\", "/")
                _, _, cur_rev = self.vault_io.read_text(rel_p)
                revision_checks[rel_p] = cur_rev
                errs = validate_note_metadata(op.get("meta") or {}, rel_path=rel_p)
                validation_errors.extend(f"op[{idx}]: {e}" for e in errs)
                affected_entities.append({"op": op_type, "note_id": op.get("note_id") or "", "rel_path": rel_p, "revision": cur_rev})
            elif op_type == "move_file":
                old_p = str(op.get("old_rel_path") or "").replace("\\", "/")
                new_p = str(op.get("new_rel_path") or "").replace("\\", "/")
                self.vault_io.resolve_safe_path(new_p)
                _, _, cur_rev = self.vault_io.read_text(old_p)
                revision_checks[old_p] = cur_rev
                if op.get("meta"):
                    errs = validate_note_metadata(op["meta"], rel_path=new_p)
                    validation_errors.extend(f"op[{idx}]: {e}" for e in errs)
                affected_entities.append({"op": op_type, "note_id": op.get("note_id") or "", "old_rel_path": old_p, "new_rel_path": new_p, "revision": cur_rev})
                if new_p.startswith("13_System/Archived Branches/"):
                    removed_or_archived.append({"note_id": op.get("note_id") or "", "from": old_p, "to": new_p, "mode": "archived"})
            elif op_type == "delete_file":
                rel_p = str(op.get("rel_path") or "").replace("\\", "/")
                _, _, cur_rev = self.vault_io.read_text(rel_p)
                revision_checks[rel_p] = cur_rev
                has_destructive = True
                affected_entities.append({"op": op_type, "note_id": op.get("note_id") or "", "rel_path": rel_p, "revision": cur_rev})
                removed_or_archived.append({"note_id": op.get("note_id") or "", "from": rel_p, "mode": "deleted_recoverable"})
            else:
                validation_errors.append(f"op[{idx}]: operación no soportada '{op_type}'")

            nid = str(op.get("note_id") or "")
            if nid:
                note = self.indexer.get_note(nid)
                if note:
                    for rel in note.get("incoming_relations") or []:
                        src_note = self.indexer.get_note(rel["source_id"])
                        if src_note and src_note.get("project") and src_note["project"] != branch_id:
                            dependent_research.add(src_note["project"])
                        affected_relations.append({"source": rel["source_id"], "target": nid, "relation": rel["relation_type"]})

        preview = {
            "ok": len(validation_errors) == 0,
            "tx_id": tx_id,
            "kind": kind,
            "branch_id": branch_id,
            "reason": reason,
            "state": "previewed",
            "atomicity_guarantee": "compensated-multi-file-snapshot-rollback",
            "affected_entities_count": len(affected_entities),
            "affected_entities": affected_entities,
            "affected_relations_count": len(affected_relations),
            "affected_relations": affected_relations[:40],
            "dependent_research": sorted(dependent_research),
            "preserved_knowledge": preserved_knowledge,
            "removed_or_archived": removed_or_archived,
            "destructive": has_destructive,
            "requires_explicit_confirmation": has_destructive,
            "restorable": True,
            "revision_checks": revision_checks,
            "validation_errors": validation_errors,
            "operations": ops,
            "created_utc": _utc_now(),
        }
        self._tx_meta_path(tx_id).write_text(json.dumps(preview, ensure_ascii=False, indent=2), encoding="utf-8")
        return preview

    def apply_transaction(
        self,
        tx_id_or_plan: str | dict[str, Any],
        *,
        confirm_destructive: bool = False,
        actor: str = "seraph",
    ) -> dict[str, Any]:
        """Ejecuta una transacción cognitiva verificando revisiones, capturando pre-snapshots y aplicando rollback si falla."""
        if isinstance(tx_id_or_plan, dict):
            preview = self.preview_transaction(tx_id_or_plan)
            tx_id = preview["tx_id"]
        else:
            tx_id = str(tx_id_or_plan).strip()
            p = self._tx_meta_path(tx_id)
            if not p.is_file():
                raise FileNotFoundError(f"Transacción no encontrada: '{tx_id}'.")
            preview = json.loads(p.read_text(encoding="utf-8"))

        if preview.get("state") == "applied":
            return {**preview, "idempotent_replay": True}
        if preview.get("validation_errors"):
            raise ValueError("; ".join(preview["validation_errors"]))
        if preview.get("destructive") and not confirm_destructive:
            raise DestructiveConfirmationRequired(
                f"La transacción '{tx_id}' contiene eliminaciones definitivas sobre {len(preview.get('removed_or_archived') or [])} "
                f"archivos. Se requiere confirmación explícita (`confirm_destructive=True`).",
                rel_path=str(preview.get("branch_id") or tx_id),
                action=str(preview.get("kind") or "delete_branch"),
            )

        # 1. Verificación previa de revisiones (evitar sobrescribir ediciones concurrentes)
        for rel_p, expected_rev in (preview.get("revision_checks") or {}).items():
            _, _, cur_rev = self.vault_io.read_text(rel_p)
            if cur_rev != expected_rev:
                raise StaleNoteRevisionError(
                    f"Revisión obsoleta detectada en '{rel_p}' al aplicar transacción '{tx_id}'.",
                    rel_path=rel_p,
                    expected_revision=str(expected_rev),
                    actual_revision=str(cur_rev),
                    note_id=str(preview.get("branch_id") or ""),
                )

        # 2. Captura de pre-snapshots completos de todos los archivos afectados
        snap_root = self.tx_dir / f"{tx_id}_snapshots"
        snap_root.mkdir(parents=True, exist_ok=True)
        pre_snapshots: dict[str, str] = {}
        created_paths: list[str] = []
        moved_pairs: list[tuple[str, str]] = []

        def _capture_snapshot(rel_p: str) -> None:
            if rel_p in pre_snapshots:
                return
            _, full = self.vault_io.resolve_safe_path(rel_p)
            if full.is_file():
                snap_name = hashlib.sha1(rel_p.encode("utf-8")).hexdigest()[:12] + "__" + full.name
                snap_file = snap_root / snap_name
                shutil.copy2(full, snap_file)
                pre_snapshots[rel_p] = str(snap_file)

        # 3. Aplicar operaciones con compensación automática en caso de error intermedio
        ops = list(preview.get("operations") or [])
        applied_count = 0
        try:
            for op in ops:
                op_type = op["op"]
                if op_type == "create_file":
                    rel_p = op["rel_path"].replace("\\", "/")
                    content = dump_markdown_note(op.get("meta") or {}, op.get("body") or "")
                    self.vault_io.write_text_atomic(
                        rel_p,
                        content,
                        must_not_exist=not bool(op.get("allow_overwrite", False)),
                        actor=actor,
                        provenance=f"tx:{tx_id}",
                        note_id=str(op.get("note_id") or ""),
                        operation=f"tx_create:{preview['kind']}",
                    )
                    created_paths.append(rel_p)
                elif op_type == "update_file":
                    rel_p = op["rel_path"].replace("\\", "/")
                    _capture_snapshot(rel_p)
                    content = dump_markdown_note(op.get("meta") or {}, op.get("body") or "")
                    self.vault_io.write_text_atomic(
                        rel_p,
                        content,
                        actor=actor,
                        provenance=f"tx:{tx_id}",
                        note_id=str(op.get("note_id") or ""),
                        operation=f"tx_update:{preview['kind']}",
                        backup_before_overwrite=False,
                    )
                elif op_type == "move_file":
                    old_p = op["old_rel_path"].replace("\\", "/")
                    new_p = op["new_rel_path"].replace("\\", "/")
                    _capture_snapshot(old_p)
                    _, old_full = self.vault_io.resolve_safe_path(old_p)
                    if op.get("meta") is not None or op.get("body") is not None:
                        content = dump_markdown_note(op.get("meta") or {}, op.get("body") or "")
                    else:
                        content = old_full.read_text(encoding="utf-8", errors="replace")
                    self.vault_io.write_text_atomic(
                        new_p,
                        content,
                        actor=actor,
                        provenance=f"tx:{tx_id}",
                        note_id=str(op.get("note_id") or ""),
                        operation=f"tx_move:{preview['kind']}",
                        backup_before_overwrite=False,
                    )
                    if old_p != new_p and old_full.is_file():
                        old_full.unlink()
                    moved_pairs.append((old_p, new_p))
                elif op_type == "delete_file":
                    rel_p = op["rel_path"].replace("\\", "/")
                    _capture_snapshot(rel_p)
                    _, full = self.vault_io.resolve_safe_path(rel_p)
                    if full.is_file():
                        full.unlink()
                applied_count += 1
        except Exception as exc:
            # Compensación automática: revertir todo lo aplicado antes del fallo
            self._restore_from_snapshots(pre_snapshots, created_paths, moved_pairs)
            preview["state"] = "rolled_back_on_error"
            preview["error"] = str(exc)
            preview["applied_before_failure"] = applied_count
            preview["updated_utc"] = _utc_now()
            self._tx_meta_path(tx_id).write_text(json.dumps(preview, ensure_ascii=False, indent=2), encoding="utf-8")
            self._record_epistemic_event(
                {
                    "action": f"{preview['kind']}:rolled_back_on_error",
                    "tx_id": tx_id,
                    "branch_id": preview.get("branch_id", ""),
                    "reason": str(exc),
                    "actor": actor,
                    "applied_before_failure": applied_count,
                }
            )
            self.engine.sync_incremental(force_full=True)
            raise

        # 4. Validación posterior, reindexación y publicación real de eventos
        sync_res = self.engine.sync_incremental(force_full=False)
        preview["state"] = "applied"
        preview["applied_utc"] = _utc_now()
        preview["actor"] = actor
        preview["pre_snapshots"] = pre_snapshots
        preview["created_paths"] = created_paths
        preview["moved_pairs"] = moved_pairs
        preview["sync"] = sync_res
        self._tx_meta_path(tx_id).write_text(json.dumps(preview, ensure_ascii=False, indent=2), encoding="utf-8")

        self._record_epistemic_event(
            {
                "action": preview["kind"],
                "tx_id": tx_id,
                "branch_id": preview.get("branch_id", ""),
                "reason": preview.get("reason", ""),
                "actor": actor,
                "affected_entities_count": preview["affected_entities_count"],
                "preserved_count": len(preview.get("preserved_knowledge") or []),
                "removed_or_archived_count": len(preview.get("removed_or_archived") or []),
            }
        )
        self.engine.events.publish(
            "transaction.applied",
            {
                "tx_id": tx_id,
                "kind": preview["kind"],
                "branch_id": preview.get("branch_id", ""),
                "affected_entities_count": preview["affected_entities_count"],
            },
            entity_id=preview.get("branch_id") or tx_id,
            source=actor,
        )
        self.engine.events.publish(
            "graph.updated",
            {"incremental": False, "tx_id": tx_id, "kind": preview["kind"], "sync": sync_res},
            entity_id=preview.get("branch_id") or tx_id,
            source=actor,
        )
        return preview

    def _restore_from_snapshots(
        self,
        pre_snapshots: dict[str, str],
        created_paths: list[str],
        moved_pairs: list[tuple[str, str]],
    ) -> list[str]:
        restored: list[str] = []
        # Eliminar archivos nuevos o destinos de movimientos
        for rel_p in list(created_paths) + [new_p for old_p, new_p in moved_pairs if old_p != new_p]:
            try:
                _, full = self.vault_io.resolve_safe_path(rel_p)
                if full.is_file():
                    full.unlink()
            except Exception:
                pass
        # Restaurar todos los pre-snapshots exactos
        for rel_p, snap_path in pre_snapshots.items():
            sp = Path(snap_path)
            if not sp.is_file():
                continue
            _, dst = self.vault_io.resolve_safe_path(rel_p)
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(sp, dst)
            restored.append(rel_p)
        return restored

    def rollback_transaction(self, tx_id: str, *, actor: str = "seraph") -> dict[str, Any]:
        """Revierte completamente una transacción aplicada restaurando los pre-snapshots exactos."""
        p = self._tx_meta_path(tx_id)
        if not p.is_file():
            raise FileNotFoundError(f"Transacción no encontrada para rollback: '{tx_id}'.")
        rec = json.loads(p.read_text(encoding="utf-8"))
        if rec.get("state") == "rolled_back":
            return {"ok": True, "tx_id": tx_id, "already_rolled_back": True}

        restored = self._restore_from_snapshots(
            rec.get("pre_snapshots") or {},
            rec.get("created_paths") or [],
            [tuple(x) for x in (rec.get("moved_pairs") or [])],
        )
        sync_res = self.engine.sync_incremental(force_full=True)
        rec["state"] = "rolled_back"
        rec["rolled_back_utc"] = _utc_now()
        rec["rolled_back_by"] = actor
        p.write_text(json.dumps(rec, ensure_ascii=False, indent=2), encoding="utf-8")

        self._record_epistemic_event(
            {"action": "rollback_transaction", "tx_id": tx_id, "actor": actor, "restored_files": restored}
        )
        self.engine.events.publish(
            "transaction.rolled_back",
            {"tx_id": tx_id, "restored_count": len(restored)},
            entity_id=rec.get("branch_id") or tx_id,
            source=actor,
        )
        self.engine.events.publish(
            "graph.updated",
            {"incremental": False, "tx_id": tx_id, "kind": "rollback", "sync": sync_res},
            entity_id=rec.get("branch_id") or tx_id,
            source=actor,
        )
        return {"ok": True, "tx_id": tx_id, "restored_files": restored, "sync": sync_res}

    # ------------------------------------------------------------------
    # 27.1 y 27.4 Operaciones estructurales y expansión de ramas
    # ------------------------------------------------------------------
    def create_domain(
        self,
        name: str,
        *,
        domain: str = "research",
        parent_domain: str | None = None,
        secondary_domains: list[str] | None = None,
        description: str = "",
        status: str = "pending-study",
        entity_type: str = "discipline",
        actor: str = "seraph",
    ) -> dict[str, Any]:
        clean = str(name or "").strip()
        if not clean:
            raise ValueError("Se requiere el nombre del dominio o disciplina (`name`).")
        dom_key = str(domain or "research").strip().lower()
        base_folder = DOMAIN_TO_DEFAULT_FOLDER.get(dom_key, "05_Research")
        sub_folder = _safe_name(clean)
        rel_path = f"{base_folder}/{sub_folder}/Overview.md"
        nid = slugify_id("branch", clean)
        existing = self.indexer.get_note(nid)
        if existing is not None:
            return {"ok": True, "already_exists": True, "note_id": existing["note_id"], "rel_path": existing["rel_path"], "title": existing["title"]}

        rels: list[dict[str, Any]] = []
        if parent_domain:
            parent_n = self._resolve_note(parent_domain)
            if parent_n:
                rels.append(
                    {
                        "target": parent_n["note_id"],
                        "relation": "belongs_to",
                        "justification": f"Subrama estructural de {parent_n['title']}.",
                        "provenance": f"create_domain:{actor}",
                        "ai_proposed": False,
                        "verified": True,
                        "created": today_iso(),
                    }
                )
        now_d = today_iso()
        meta = {
            "title": clean,
            "id": nid,
            "type": normalize_entity_type(entity_type),
            "domain": dom_key,
            "secondary_domains": normalize_domain_list(secondary_domains or [], primary=dom_key),
            "subregion": clean,
            "status": status,
            "learning_state": status if status in {"exploratory-interest", "pending-study", "in-training", "in-application", "suspended"} else "pending-study",
            "epistemic_status": "unclassified",
            "validated": False,
            "evidence": [],
            "provenance": f"Rama creada estructuralmente por {actor}",
            "references": [],
            "relations": rels,
            "created": now_d,
            "updated": now_d,
        }
        body = (
            f"# {clean}\n\n"
            f"{description.strip() or f'Rama estructural creada en `{dom_key}` sin resultados científicos fabricados.'}\n\n"
            f"## Alcance y dependencias\n\nPendiente de incorporar conceptos, demostraciones y referencias verificadas.\n"
        )
        tx = self.apply_transaction(
            {
                "kind": "create_domain",
                "branch_id": nid,
                "reason": f"Creación de rama/disciplina {clean}",
                "operations": [{"op": "create_file", "rel_path": rel_path, "note_id": nid, "meta": meta, "body": body}],
            },
            actor=actor,
        )
        self.engine.events.publish("branch.expanded", {"branch_id": nid, "title": clean, "created_count": 1, "tx_id": tx["tx_id"]}, entity_id=nid, source=actor)
        return {"ok": True, "already_exists": False, "note_id": nid, "rel_path": rel_path, "title": clean, "tx_id": tx["tx_id"]}

    def expand_branch(
        self,
        branch_id: str,
        *,
        items: list[dict[str, Any]],
        actor: str = "seraph",
    ) -> dict[str, Any]:
        """Expande una rama existente con conceptos, hipótesis, ecuaciones o competencias en una transacción reversible."""
        root = self._resolve_note(branch_id)
        if root is None:
            raise FileNotFoundError(f"Rama no encontrada para expansión: '{branch_id}'.")
        if not items:
            raise ValueError("Se requiere al menos una entidad en `items` para expandir la rama.")

        root_dir = str(Path(root["rel_path"]).parent.as_posix())
        ops: list[dict[str, Any]] = []
        created_ids: list[str] = []
        now_d = today_iso()

        for item in items:
            title = str(item.get("title") or "").strip()
            if not title:
                continue
            etype = normalize_entity_type(item.get("type") or item.get("entity_type") or "concept")
            nid = str(item.get("id") or slugify_id(etype[:3], f"{root['note_id']}-{title}")).strip()
            dom = str(item.get("domain") or root["domain"]).strip().lower()
            rel_p = str(item.get("rel_path") or f"{root_dir}/{_safe_name(title)}.md").replace("\\", "/")
            if not rel_p.lower().endswith(".md"):
                rel_p += ".md"
            raw_rels = list(item.get("relations") or [])
            rels = [r for r in (normalize_relation_entry(x) for x in raw_rels) if r is not None]
            if not any(r["target"] == root["note_id"] for r in rels):
                rels.append(
                    {
                        "target": root["note_id"],
                        "relation": "belongs_to",
                        "justification": f"Miembro estructural de {root['title']}",
                        "provenance": f"expand_branch:{actor}",
                        "ai_proposed": False,
                        "verified": True,
                        "created": now_d,
                    }
                )
            for dep in (item.get("depends_on") or item.get("dependencies") or []):
                rels.append(
                    {
                        "target": str(dep),
                        "relation": "depends_on",
                        "justification": "Dependencia declarada en expansión de rama",
                        "provenance": f"expand_branch:{actor}",
                        "ai_proposed": False,
                        "verified": True,
                        "created": now_d,
                    }
                )
            for sup in (item.get("independently_supported_by") or []):
                rels.append(
                    {
                        "target": str(sup),
                        "relation": "independently_supported_by",
                        "justification": "Soporte independiente declarado",
                        "provenance": f"expand_branch:{actor}",
                        "ai_proposed": False,
                        "verified": True,
                        "created": now_d,
                    }
                )
            st = str(item.get("status") or "pending-study").strip().lower()
            meta = {
                "title": title,
                "id": nid,
                "type": etype,
                "domain": dom,
                "secondary_domains": normalize_domain_list(item.get("secondary_domains") or [], primary=dom),
                "project": root["note_id"] if root["entity_type"] in {"research-project", "project"} else item.get("project"),
                "status": st,
                "epistemic_status": str(item.get("epistemic_status") or ("hypothesis" if etype == "hypothesis" else "deduction" if etype in {"proof", "equation"} else "unclassified")),
                "epistemic_outcome": str(item.get("epistemic_outcome") or "valid"),
                "validated": False,
                "evidence": list(item.get("evidence") or []),
                "dependencies": list(item.get("dependencies") or item.get("depends_on") or []),
                "prerequisites": list(item.get("prerequisites") or []),
                "provenance": str(item.get("provenance") or f"Expansión de rama por {actor}"),
                "references": list(item.get("references") or []),
                "relations": rels,
                "created": now_d,
                "updated": now_d,
            }
            if item.get("weight") is not None:
                meta["weight"] = float(item["weight"])
            body = str(item.get("body") or f"# {title}\n\n{item.get('description') or 'Entidad incorporada mediante expansión estructural.'}\n")
            ops.append({"op": "create_file", "rel_path": rel_p, "note_id": nid, "meta": meta, "body": body})
            created_ids.append(nid)

        tx = self.apply_transaction(
            {
                "kind": "expand_branch",
                "branch_id": root["note_id"],
                "reason": f"Expansión de '{root['title']}' con {len(ops)} entidades",
                "operations": ops,
            },
            actor=actor,
        )
        self.engine.events.publish(
            "branch.expanded",
            {"branch_id": root["note_id"], "created_ids": created_ids, "tx_id": tx["tx_id"]},
            entity_id=root["note_id"],
            source=actor,
        )
        return {"ok": True, "branch_id": root["note_id"], "created_ids": created_ids, "tx_id": tx["tx_id"]}

    def move_branch(
        self,
        branch_id: str,
        target_folder: str,
        *,
        target_domain: str | None = None,
        actor: str = "seraph",
    ) -> dict[str, Any]:
        """Mueve una rama completa (raíz y entidades hijas) preservando trazabilidad y rollback."""
        root, members = self._collect_branch_notes(branch_id, include_archived=False)
        dest_base = str(target_folder or "").replace("\\", "/").strip("/")
        if not dest_base:
            raise ValueError("Se requiere `target_folder` válido dentro de la bóveda.")
        self.vault_io.resolve_safe_path(dest_base + "/_probe.md")
        src_base = str(Path(root["rel_path"]).parent.as_posix())
        new_dom = str(target_domain or infer_domain_from_path(dest_base + "/Overview.md")).strip().lower()

        ops: list[dict[str, Any]] = []
        moved_map: list[dict[str, str]] = []
        for m in members:
            old_p = m["rel_path"]
            _, raw, _ = self.vault_io.read_text(old_p)
            meta, body = parse_markdown_note(raw)
            if old_p.startswith(src_base + "/"):
                rel_suffix = old_p[len(src_base) + 1 :]
            else:
                rel_suffix = Path(old_p).name
            new_p = f"{dest_base}/{rel_suffix}"
            meta["domain"] = new_dom
            meta["moved_from"] = old_p
            meta["updated"] = today_iso()
            ops.append({"op": "move_file", "old_rel_path": old_p, "new_rel_path": new_p, "note_id": m["note_id"], "meta": meta, "body": body})
            moved_map.append({"note_id": m["note_id"], "from": old_p, "to": new_p})

        tx = self.apply_transaction(
            {
                "kind": "move_branch",
                "branch_id": root["note_id"],
                "reason": f"Traslado de rama '{root['title']}' hacia '{dest_base}'",
                "operations": ops,
            },
            actor=actor,
        )
        return {"ok": True, "branch_id": root["note_id"], "target_folder": dest_base, "target_domain": new_dom, "moved": moved_map, "tx_id": tx["tx_id"]}

    def merge_branches(
        self,
        source_branch_id: str,
        target_branch_id: str,
        *,
        archive_source: bool = True,
        actor: str = "seraph",
    ) -> dict[str, Any]:
        """Fusiona dos ramas relacionadas reasignando entidades hijas al destino y archivando el origen con `supersedes`."""
        src_root, src_members = self._collect_branch_notes(source_branch_id, include_archived=False)
        dst_root = self._resolve_note(target_branch_id, include_archived=False)
        if dst_root is None:
            raise FileNotFoundError(f"Rama destino no encontrada: '{target_branch_id}'.")
        if src_root["note_id"] == dst_root["note_id"]:
            raise ValueError("No se puede fusionar una rama consigo misma.")

        ops: list[dict[str, Any]] = []
        now_d = today_iso()
        reassigned: list[str] = []

        # Actualizar destino añadiendo relación `supersedes` hacia el origen
        _, dst_raw, _ = self.vault_io.read_text(dst_root["rel_path"])
        dst_meta, dst_body = parse_markdown_note(dst_raw)
        dst_rels = list(dst_meta.get("relations") or [])
        dst_rels.append(
            {
                "target": src_root["note_id"],
                "relation": "supersedes",
                "justification": f"Fusión estructural de la rama '{src_root['title']}' en '{dst_root['title']}'.",
                "provenance": f"merge_branches:{actor}",
                "ai_proposed": False,
                "verified": True,
                "created": now_d,
            }
        )
        dst_meta["relations"] = dst_rels
        dst_meta["updated"] = now_d
        dst_body = dst_body.rstrip() + f"\n\n### Fusión registrada ({now_d})\n\nSe integró la rama `{src_root['note_id']}` ({src_root['title']}).\n"
        ops.append({"op": "update_file", "rel_path": dst_root["rel_path"], "note_id": dst_root["note_id"], "meta": dst_meta, "body": dst_body})

        for m in src_members:
            _, raw, _ = self.vault_io.read_text(m["rel_path"])
            meta, body = parse_markdown_note(raw)
            if m["note_id"] == src_root["note_id"]:
                if archive_source:
                    meta["status"] = "archived"
                    meta["project_state"] = "archived"
                    meta["archived"] = True
                    meta["archived_from"] = m["rel_path"]
                    meta["merged_into"] = dst_root["note_id"]
                    meta["updated"] = now_d
                    arch_path = f"13_System/Archived Branches/{src_root['note_id']}/{Path(m['rel_path']).name}"
                    ops.append({"op": "move_file", "old_rel_path": m["rel_path"], "new_rel_path": arch_path, "note_id": m["note_id"], "meta": meta, "body": body})
            else:
                meta["project"] = dst_root["note_id"]
                meta["updated"] = now_d
                ops.append({"op": "update_file", "rel_path": m["rel_path"], "note_id": m["note_id"], "meta": meta, "body": body})
                reassigned.append(m["note_id"])

        tx = self.apply_transaction(
            {
                "kind": "merge_branches",
                "branch_id": dst_root["note_id"],
                "reason": f"Fusión de '{src_root['title']}' en '{dst_root['title']}'",
                "operations": ops,
            },
            actor=actor,
        )
        return {"ok": True, "source_branch": src_root["note_id"], "target_branch": dst_root["note_id"], "reassigned_ids": reassigned, "tx_id": tx["tx_id"]}

    def split_branch(
        self,
        branch_id: str,
        formulations: list[dict[str, Any]],
        *,
        actor: str = "seraph",
    ) -> dict[str, Any]:
        """Divide una investigación en dos o más formulaciones independientes vinculadas por `derives_from`."""
        root = self._resolve_note(branch_id, include_archived=False)
        if root is None:
            raise FileNotFoundError(f"Rama no encontrada para dividir: '{branch_id}'.")
        if len(formulations) < 2:
            raise ValueError("Se requieren al menos dos formulaciones en `formulations` para dividir una investigación.")

        now_d = today_iso()
        ops: list[dict[str, Any]] = []
        created_branches: list[dict[str, Any]] = []

        for idx, form in enumerate(formulations, start=1):
            ftitle = str(form.get("title") or f"{root['title']} — Formulación {idx}").strip()
            fid = str(form.get("id") or slugify_id(f"{root['note_id']}-f{idx}", ftitle)).strip()
            rel_p = f"05_Research/{_safe_name(ftitle)}/Overview.md"
            meta = {
                "title": ftitle,
                "id": fid,
                "type": "research-project",
                "domain": str(form.get("domain") or root["domain"]),
                "secondary_domains": normalize_domain_list(form.get("secondary_domains") or root.get("secondary_domains") or [], primary=root["domain"]),
                "status": str(form.get("status") or "active-research"),
                "project_state": "active-research",
                "hypothesis_state": "formulated",
                "epistemic_status": "hypothesis",
                "epistemic_outcome": "reformulated",
                "validated": False,
                "evidence": [],
                "provenance": f"División estructural de '{root['note_id']}' por {actor}",
                "references": [],
                "relations": [
                    {
                        "target": root["note_id"],
                        "relation": "derives_from",
                        "justification": f"Formulación independiente derivada de {root['title']}.",
                        "provenance": f"split_branch:{actor}",
                        "ai_proposed": False,
                        "verified": True,
                        "created": now_d,
                    }
                ],
                "created": now_d,
                "updated": now_d,
            }
            desc = str(form.get("description") or f"Formulación independiente #{idx} derivada de **{root['title']}**.").strip()
            body = f"# {ftitle}\n\n{desc}\n\n## Origen estructural\n\nDerivada de [[{root['rel_path'][:-3]}|{root['title']}]].\n"
            ops.append({"op": "create_file", "rel_path": rel_p, "note_id": fid, "meta": meta, "body": body})
            created_branches.append({"project_id": fid, "title": ftitle, "rel_path": rel_p})

        tx = self.apply_transaction(
            {
                "kind": "split_branch",
                "branch_id": root["note_id"],
                "reason": f"División de '{root['title']}' en {len(formulations)} formulaciones independientes",
                "operations": ops,
            },
            actor=actor,
        )
        self.engine.events.publish(
            "branch.reformulated",
            {"branch_id": root["note_id"], "new_branches": created_branches, "tx_id": tx["tx_id"]},
            entity_id=root["note_id"],
            source=actor,
        )
        return {"ok": True, "parent_branch": root["note_id"], "created_branches": created_branches, "tx_id": tx["tx_id"]}

    # ------------------------------------------------------------------
    # 27.3 Grafo dirigido de dependencias epistemológicas y reformulación parcial
    # ------------------------------------------------------------------
    def _build_epistemic_adjacency(self, *, include_archived: bool = False) -> tuple[dict[str, dict[str, Any]], dict[str, list[dict[str, Any]]], dict[str, list[dict[str, Any]]]]:
        notes = self.indexer.list_notes(include_archived=include_archived, include_templates=False, include_index_boiler=False, limit=2000)
        by_id = {n["note_id"]: n for n in notes}
        # outgoing[u] = relaciones desde u; incoming[v] = relaciones apuntando a v
        outgoing: dict[str, list[dict[str, Any]]] = {nid: [] for nid in by_id}
        incoming: dict[str, list[dict[str, Any]]] = {nid: [] for nid in by_id}
        for n in notes:
            nid = n["note_id"]
            for rel in n.get("outgoing_relations") or []:
                tid = rel.get("target_id") or ""
                if tid and tid in by_id and tid != nid:
                    rec = {
                        "source": nid,
                        "target": tid,
                        "relation": rel["relation_type"],
                        "justification": rel.get("justification", ""),
                        "verified": bool(rel.get("verified", True)),
                    }
                    outgoing[nid].append(rec)
                    incoming[tid].append(rec)
        return by_id, outgoing, incoming

    def analyze_dependencies(self, entity_or_branch_id: str) -> dict[str, Any]:
        """Analiza el grafo epistemológico aguas arriba (fundamentos/supuestos) y aguas abajo (dependientes)."""
        target = self._resolve_note(entity_or_branch_id, include_archived=True)
        if target is None:
            raise FileNotFoundError(f"Entidad no encontrada: '{entity_or_branch_id}'.")
        by_id, outgoing, incoming = self._build_epistemic_adjacency(include_archived=True)
        tid = target["note_id"]

        # Aguas arriba: aquello de lo que `tid` depende (`depends_on`, `assumes`, `derives_from`, `requires`)
        upstream: list[dict[str, Any]] = []
        vis_up = {tid}
        q_up = [(tid, 0)]
        while q_up:
            cur, depth = q_up.pop(0)
            for ed in outgoing.get(cur, []):
                if ed["relation"] in _EPISTEMIC_DEP_RELS and ed["target"] not in vis_up:
                    vis_up.add(ed["target"])
                    nd = by_id[ed["target"]]
                    upstream.append(
                        {
                            "note_id": nd["note_id"],
                            "title": nd["title"],
                            "relation": ed["relation"],
                            "depth": depth + 1,
                            "epistemic_status": nd["epistemic_status"],
                            "epistemic_outcome": nd.get("epistemic_outcome") or "valid",
                            "is_established": nd["epistemic_status"] == "established",
                        }
                    )
                    q_up.append((nd["note_id"], depth + 1))

        # Aguas abajo: entidades que dependen de `tid`
        downstream: list[dict[str, Any]] = []
        vis_dn = {tid}
        q_dn = [(tid, 0)]
        while q_dn:
            cur, depth = q_dn.pop(0)
            for ed in incoming.get(cur, []):
                if ed["relation"] in _EPISTEMIC_DEP_RELS and ed["source"] not in vis_dn:
                    vis_dn.add(ed["source"])
                    nd = by_id[ed["source"]]
                    indep_bases = [
                        e["target"]
                        for e in outgoing.get(nd["note_id"], [])
                        if e["relation"] in _INDEPENDENT_SUPPORT_RELS and e["target"] not in vis_dn
                    ]
                    downstream.append(
                        {
                            "note_id": nd["note_id"],
                            "title": nd["title"],
                            "relation": ed["relation"],
                            "depth": depth + 1,
                            "epistemic_status": nd["epistemic_status"],
                            "epistemic_outcome": nd.get("epistemic_outcome") or "valid",
                            "independent_supports": indep_bases,
                        }
                    )
                    q_dn.append((nd["note_id"], depth + 1))

        contradictions = [
            {"source": e["source"], "title": by_id[e["source"]]["title"], "relation": e["relation"]}
            for e in incoming.get(tid, [])
            if e["relation"] in {"contradicts", "invalidated_by"}
        ]
        return {
            "ok": True,
            "entity_id": tid,
            "title": target["title"],
            "domain": target["domain"],
            "epistemic_status": target["epistemic_status"],
            "epistemic_outcome": target.get("epistemic_outcome") or "valid",
            "upstream_foundations": upstream,
            "downstream_dependents": downstream,
            "contradictions": contradictions,
        }

    def review_dependents(self, claim_id: str, *, apply_updates: bool = False, actor: str = "seraph") -> dict[str, Any]:
        """Evalúa cada dependiente tras invalidar una premisa: distingue conservación independiente de revisión pendiente."""
        root = self._resolve_note(claim_id, include_archived=True)
        if root is None:
            raise FileNotFoundError(f"Afirmación no encontrada: '{claim_id}'.")
        by_id, outgoing, incoming = self._build_epistemic_adjacency(include_archived=True)
        cid = root["note_id"]

        # Encontrar cono descendente de dependientes
        invalidated_cone = {cid}
        queue = [cid]
        order: list[str] = []
        while queue:
            cur = queue.pop(0)
            for ed in incoming.get(cur, []):
                if ed["relation"] in _EPISTEMIC_DEP_RELS and ed["source"] not in invalidated_cone:
                    invalidated_cone.add(ed["source"])
                    order.append(ed["source"])
                    queue.append(ed["source"])

        assessments: list[dict[str, Any]] = []
        ops: list[dict[str, Any]] = []
        now_d = today_iso()

        for nid in order:
            nd = by_id[nid]
            # Comprobar soportes independientes fuera del cono invalidado y no invalidados ellos mismos
            indep_sources = [
                e["target"]
                for e in outgoing.get(nid, [])
                if e["relation"] in _INDEPENDENT_SUPPORT_RELS
                and e["target"] not in invalidated_cone
                and by_id[e["target"]].get("epistemic_outcome") != "invalidated"
            ]
            # También revisar soportes entrantes `supports` desde fuentes fuera del cono
            indep_sources.extend(
                e["source"]
                for e in incoming.get(nid, [])
                if e["relation"] in _INDEPENDENT_SUPPORT_RELS
                and e["source"] not in invalidated_cone
                and by_id[e["source"]].get("epistemic_outcome") != "invalidated"
            )
            indep_unique = list(dict.fromkeys(indep_sources))

            # Comprobar otras premisas válidas fuera del cono
            other_valid_premises = [
                e["target"]
                for e in outgoing.get(nid, [])
                if e["relation"] in _EPISTEMIC_DEP_RELS
                and e["target"] not in invalidated_cone
                and by_id[e["target"]].get("epistemic_outcome") != "invalidated"
            ]

            if indep_unique:
                outcome = "preserved-independent-basis"
                rationale = f"Conserva validez mediante soporte independiente: {', '.join(indep_unique)}."
                next_status = nd["status"] or "in-review"
            elif other_valid_premises:
                outcome = "pending-review"
                rationale = f"Depende de '{cid}' (invalidado), pero posee otras premisas ({', '.join(other_valid_premises)}); requiere revisión formal."
                next_status = "in-review"
            else:
                outcome = "insufficient-justification"
                rationale = f"Perdió su única premisa registrada ('{cid}') y no dispone de demostración independiente."
                next_status = "needs-reformulation"

            assessments.append(
                {
                    "note_id": nid,
                    "title": nd["title"],
                    "rel_path": nd["rel_path"],
                    "outcome": outcome,
                    "independent_supports": indep_unique,
                    "other_valid_premises": other_valid_premises,
                    "rationale": rationale,
                }
            )
            if apply_updates and not nd.get("archived"):
                _, raw, _ = self.vault_io.read_text(nd["rel_path"])
                meta, body = parse_markdown_note(raw)
                meta["epistemic_outcome"] = outcome
                if outcome != "preserved-independent-basis":
                    meta["validated"] = False
                    meta["status"] = next_status
                meta["updated"] = now_d
                body = body.rstrip() + f"\n\n> [!note] Revisión epistemológica ({now_d})\n> Estado: `{outcome}`. {rationale}\n"
                ops.append({"op": "update_file", "rel_path": nd["rel_path"], "note_id": nid, "meta": meta, "body": body})

        tx_id = None
        if apply_updates and ops:
            tx = self.apply_transaction(
                {
                    "kind": "review_dependents",
                    "branch_id": cid,
                    "reason": f"Revisión epistemológica de {len(ops)} dependientes de '{cid}'",
                    "operations": ops,
                },
                actor=actor,
            )
            tx_id = tx["tx_id"]
            self.engine.events.publish(
                "epistemic.reviewed",
                {"claim_id": cid, "assessments": assessments, "tx_id": tx_id},
                entity_id=cid,
                source=actor,
            )

        summary = {o: sum(1 for a in assessments if a["outcome"] == o) for o in EPISTEMIC_OUTCOMES}
        return {
            "ok": True,
            "claim_id": cid,
            "dependents_count": len(assessments),
            "summary_by_outcome": summary,
            "assessments": assessments,
            "tx_id": tx_id,
        }

    def invalidate_claim(
        self,
        claim_id: str,
        *,
        reason: str,
        contradicted_by: str | None = None,
        actor: str = "seraph",
    ) -> dict[str, Any]:
        """Invalida una afirmación/hipótesis y dispara automáticamente la revisión diferenciada de sus dependientes."""
        claim = self._resolve_note(claim_id, include_archived=False)
        if claim is None:
            raise FileNotFoundError(f"Afirmación no encontrada: '{claim_id}'.")
        reason_clean = str(reason or "").strip() or "Inconsistencia detectada durante revisión científica."
        _, raw, _ = self.vault_io.read_text(claim["rel_path"])
        meta, body = parse_markdown_note(raw)
        now_d = today_iso()

        meta["epistemic_outcome"] = "invalidated"
        meta["status"] = "needs-reformulation"
        meta["hypothesis_state"] = "refuted"
        meta["validated"] = False
        meta["updated"] = now_d
        rels = list(meta.get("relations") or [])
        if contradicted_by:
            ref_n = self._resolve_note(contradicted_by, include_archived=True)
            rels.append(
                {
                    "target": ref_n["note_id"] if ref_n else contradicted_by,
                    "relation": "invalidated_by",
                    "justification": reason_clean,
                    "provenance": f"invalidate_claim:{actor}",
                    "ai_proposed": False,
                    "verified": True,
                    "created": now_d,
                }
            )
        meta["relations"] = rels
        body = body.rstrip() + f"\n\n> [!contradiction] Invalidación registrada ({now_d} · {actor})\n> {reason_clean}\n"

        tx = self.apply_transaction(
            {
                "kind": "invalidate_claim",
                "branch_id": claim["note_id"],
                "reason": reason_clean,
                "operations": [{"op": "update_file", "rel_path": claim["rel_path"], "note_id": claim["note_id"], "meta": meta, "body": body}],
            },
            actor=actor,
        )
        # Revisar automáticamente los dependientes sin declararlos ciegamente falsos
        dep_review = self.review_dependents(claim["note_id"], apply_updates=True, actor=actor)
        return {
            "ok": True,
            "claim_id": claim["note_id"],
            "epistemic_outcome": "invalidated",
            "reason": reason_clean,
            "tx_id": tx["tx_id"],
            "dependents_review": dep_review,
        }

    def find_consistent_frontier(self, project_or_branch_id: str) -> dict[str, Any]:
        """Localiza la última frontera de resultados/hitos consistentes dentro de una investigación."""
        root, members = self._collect_branch_notes(project_or_branch_id, include_archived=False)
        by_id = {m["note_id"]: m for m in members}
        _, outgoing, incoming = self._build_epistemic_adjacency(include_archived=False)

        inconsistent_ids: set[str] = set()
        for m in members:
            nid = m["note_id"]
            if nid == root["note_id"] or m["entity_type"] in {"contradiction", "open-question", "decision"}:
                continue
            bad_state = (
                m.get("epistemic_outcome") in {"invalidated", "insufficient-justification"}
                or m.get("status") in {"needs-reformulation", "blocked", "discarded"}
                or any(e["relation"] in {"contradicts", "invalidated_by"} for e in incoming.get(nid, []))
            )
            if bad_state:
                inconsistent_ids.add(nid)

        # Propagar inconsistencia a descendientes que NO tengan soporte independiente
        changed = True
        while changed:
            changed = False
            for m in members:
                nid = m["note_id"]
                if nid in inconsistent_ids or nid == root["note_id"] or m["entity_type"] in {"contradiction", "open-question", "decision"}:
                    continue
                if m.get("epistemic_outcome") == "preserved-independent-basis":
                    continue
                deps = [e["target"] for e in outgoing.get(nid, []) if e["relation"] in _EPISTEMIC_DEP_RELS and e["target"] in by_id]
                if any(d in inconsistent_ids for d in deps):
                    inconsistent_ids.add(nid)
                    changed = True

        consistent_nodes = [
            m for m in members
            if m["note_id"] != root["note_id"]
            and m["entity_type"] not in {"contradiction", "open-question", "decision"}
            and m["note_id"] not in inconsistent_ids
        ]
        consistent_ids = {m["note_id"] for m in consistent_nodes}

        # Frontera: nodos consistentes que no tienen hijos consistentes dentro de la misma rama (o justo antes de un nodo inconsistente)
        frontier: list[dict[str, Any]] = []
        for m in consistent_nodes:
            nid = m["note_id"]
            consistent_children = [
                e["source"]
                for e in incoming.get(nid, [])
                if e["relation"] in _EPISTEMIC_DEP_RELS and e["source"] in consistent_ids
            ]
            inconsistent_children = [
                e["source"]
                for e in incoming.get(nid, [])
                if e["relation"] in _EPISTEMIC_DEP_RELS and e["source"] in inconsistent_ids
            ]
            if not consistent_children or inconsistent_children:
                frontier.append(
                    {
                        "note_id": nid,
                        "title": m["title"],
                        "rel_path": m["rel_path"],
                        "status": m["status"],
                        "epistemic_outcome": m.get("epistemic_outcome") or "valid",
                        "blocks_inconsistent": inconsistent_children,
                    }
                )

        return {
            "ok": True,
            "branch_id": root["note_id"],
            "title": root["title"],
            "consistent_count": len(consistent_nodes),
            "inconsistent_count": len(inconsistent_ids),
            "consistent_ids": sorted(consistent_ids),
            "inconsistent_ids": sorted(inconsistent_ids),
            "frontier": frontier,
        }

    def reformulate_research(
        self,
        project_id: str,
        *,
        new_title: str = "",
        rationale: str = "",
        from_frontier_ids: list[str] | None = None,
        actor: str = "seraph",
    ) -> dict[str, Any]:
        """Reformula parcialmente una investigación a partir de su última frontera consistente."""
        fc = self.find_consistent_frontier(project_id)
        root = self._resolve_note(fc["branch_id"], include_archived=False)
        assert root is not None
        frontier_ids = list(from_frontier_ids) if from_frontier_ids else [f["note_id"] for f in fc["frontier"]]
        inconsistent_ids = list(fc["inconsistent_ids"])

        title_new = str(new_title or f"{root['title']} (Formulación Revisada)").strip()
        new_pid = slugify_id(f"{root['note_id']}-rev", title_new)
        rel_p = f"05_Research/{_safe_name(title_new)}/Overview.md"
        now_d = today_iso()
        rat = str(rationale or "Reformulación parcial desde la última frontera consistente preservando fundamentos válidos.").strip()

        rels: list[dict[str, Any]] = [
            {
                "target": fid,
                "relation": "derives_from",
                "justification": "Anclaje en la frontera consistente de la investigación previa.",
                "provenance": f"reformulate_research:{actor}",
                "ai_proposed": False,
                "verified": True,
                "created": now_d,
            }
            for fid in frontier_ids
        ] + [
            {
                "target": inc_id,
                "relation": "supersedes",
                "justification": "Sustituye elemento inconsistente tras reformulación parcial.",
                "provenance": f"reformulate_research:{actor}",
                "ai_proposed": False,
                "verified": True,
                "created": now_d,
            }
            for inc_id in inconsistent_ids
        ]

        new_meta = {
            "title": title_new,
            "id": new_pid,
            "type": "research-project",
            "domain": root["domain"],
            "secondary_domains": list(root.get("secondary_domains") or []),
            "status": "active-research",
            "project_state": "active-research",
            "hypothesis_state": "formulated",
            "epistemic_status": "hypothesis",
            "epistemic_outcome": "reformulated",
            "validated": False,
            "evidence": [],
            "provenance": f"Reformulación parcial de '{root['note_id']}' por {actor}",
            "references": [],
            "relations": rels,
            "created": now_d,
            "updated": now_d,
        }
        new_body = (
            f"# {title_new}\n\n"
            f"## Fundamento de la reformulación\n\n{rat}\n\n"
            f"## Frontera consistente conservada\n\n"
            + ("\n".join(f"- `{fid}`" for fid in frontier_ids) or "- Sin frontera previa registrada.")
            + "\n\n## Elementos sustituidos / en revisión\n\n"
            + ("\n".join(f"- `{iid}`" for iid in inconsistent_ids) or "- Ningún elemento inconsistente previo.")
            + "\n"
        )

        ops: list[dict[str, Any]] = [{"op": "create_file", "rel_path": rel_p, "note_id": new_pid, "meta": new_meta, "body": new_body}]
        for iid in inconsistent_ids:
            inc_n = self.indexer.get_note(iid)
            if inc_n and not inc_n.get("archived"):
                _, raw, _ = self.vault_io.read_text(inc_n["rel_path"])
                m, b = parse_markdown_note(raw)
                m["epistemic_outcome"] = "reformulated"
                m["status"] = "needs-reformulation"
                m["validated"] = False
                m["updated"] = now_d
                ops.append({"op": "update_file", "rel_path": inc_n["rel_path"], "note_id": iid, "meta": m, "body": b})

        tx = self.apply_transaction(
            {
                "kind": "reformulate_research",
                "branch_id": root["note_id"],
                "reason": rat,
                "preserved_knowledge": frontier_ids,
                "operations": ops,
            },
            actor=actor,
        )
        self.engine.events.publish(
            "branch.reformulated",
            {"original_branch": root["note_id"], "new_branch": new_pid, "frontier_ids": frontier_ids, "superseded_ids": inconsistent_ids, "tx_id": tx["tx_id"]},
            entity_id=new_pid,
            source=actor,
        )
        return {
            "ok": True,
            "original_project": root["note_id"],
            "new_project_id": new_pid,
            "rel_path": rel_p,
            "frontier_preserved": frontier_ids,
            "superseded_nodes": inconsistent_ids,
            "tx_id": tx["tx_id"],
        }

    # ------------------------------------------------------------------
    # 27.2 Cognitive Pruning Engine (poda, archivado, restauración y borrado seguro)
    # ------------------------------------------------------------------
    def propose_pruning(
        self,
        branch_id: str,
        *,
        reason: str = "",
        keep_established_foundations: bool = True,
    ) -> dict[str, Any]:
        """Ejecuta el análisis completo de 12 pasos de poda cognitiva diferenciando fundamentos generales de hipótesis propias."""
        root, members = self._collect_branch_notes(branch_id, include_archived=False)
        root_id = root["note_id"]

        preserved_foundations: list[dict[str, Any]] = []
        prune_candidates: list[dict[str, Any]] = []
        requires_review: list[dict[str, Any]] = []
        affected_relations: list[dict[str, Any]] = []
        dependent_research: set[str] = set()

        member_ids = {m["note_id"] for m in members}
        preserved_ids_seen: set[str] = set()
        for m in members:
            is_found = keep_established_foundations and self._is_established_foundation(m, branch_root_id=root_id)
            item = {
                "note_id": m["note_id"],
                "title": m["title"],
                "rel_path": m["rel_path"],
                "entity_type": m["entity_type"],
                "epistemic_status": m["epistemic_status"],
            }
            if is_found:
                preserved_foundations.append(item)
                preserved_ids_seen.add(m["note_id"])
            else:
                prune_candidates.append(item)

            for rel in m.get("incoming_relations") or []:
                src = self.indexer.get_note(rel["source_id"])
                if src and src["note_id"] not in member_ids:
                    affected_relations.append({"source": src["note_id"], "target": m["note_id"], "relation": rel["relation_type"]})
                    if src.get("project") and src["project"] != root_id:
                        dependent_research.add(src["project"])
                    if not is_found:
                        requires_review.append({"note_id": src["note_id"], "title": src["title"], "via": m["note_id"]})

            # Identificar también fundamentos científicos establecidos externos referenciados por la rama (reutilizables y conservados intactos)
            if keep_established_foundations:
                for rel in m.get("outgoing_relations") or []:
                    tgt = self.indexer.get_note(rel["target_id"])
                    if tgt and tgt["note_id"] not in member_ids and tgt["note_id"] not in preserved_ids_seen:
                        if self._is_established_foundation(tgt, branch_root_id=root_id):
                            preserved_ids_seen.add(tgt["note_id"])
                            preserved_foundations.append(
                                {
                                    "note_id": tgt["note_id"],
                                    "title": tgt["title"],
                                    "rel_path": tgt["rel_path"],
                                    "entity_type": tgt["entity_type"],
                                    "epistemic_status": tgt["epistemic_status"],
                                }
                            )

        # Construir plan transaccional de archivado reversible (sin ejecutarlo aún)
        ops: list[dict[str, Any]] = []
        now_d = today_iso()
        for pc in prune_candidates:
            old_p = pc["rel_path"]
            _, raw, _ = self.vault_io.read_text(old_p)
            meta, body = parse_markdown_note(raw)
            meta["previous_status"] = meta.get("status") or ""
            meta["status"] = "archived"
            meta["project_state"] = "archived"
            meta["archived"] = True
            meta["archived_from"] = old_p
            meta["archived_reason"] = reason.strip() or "Poda cognitiva autorizada"
            meta["updated"] = now_d
            rel_tail = old_p.replace("/", "__")
            arch_p = f"13_System/Archived Branches/{root_id}/{rel_tail}"
            ops.append({"op": "move_file", "old_rel_path": old_p, "new_rel_path": arch_p, "note_id": pc["note_id"], "meta": meta, "body": body})

        # Decisión formal documentada
        dec_id = generate_persistent_id("decision")
        dec_path = f"09_Cognitive Memory/Decisions/Poda cognitiva - {_safe_name(root['title'])} ({now_d}).md"
        dec_meta = {
            "title": f"Decisión de poda cognitiva: {root['title']}",
            "id": dec_id,
            "type": "decision",
            "domain": "cognitive-memory",
            "secondary_domains": [root["domain"]],
            "status": "completed",
            "epistemic_status": "established",
            "validated": False,
            "evidence": [],
            "provenance": "Cognitive Pruning Engine",
            "references": [],
            "relations": [],
            "created": now_d,
            "updated": now_d,
        }
        pres_md = "\n".join(f"- `{p['note_id']}` — {p['title']} (`{p['rel_path']}`)" for p in preserved_foundations) or "- Ningún fundamento separado dentro de la rama."
        prun_md = "\n".join(f"- `{p['note_id']}` — {p['title']} (`{p['rel_path']}`)" for p in prune_candidates)
        dec_body = (
            f"# Decisión de poda cognitiva: {root['title']}\n\n"
            f"**Motivo:** {reason.strip() or 'Retirada/reorganización solicitada por el usuario.'}\n\n"
            f"## Fundamentos científicos conservados activos\n\n{pres_md}\n\n"
            f"## Entidades retiradas al archivo histórico (restaurables)\n\n{prun_md}\n"
        )
        ops.append({"op": "create_file", "rel_path": dec_path, "note_id": dec_id, "meta": dec_meta, "body": dec_body, "allow_overwrite": True})

        preview = self.preview_transaction(
            {
                "kind": "cognitive_pruning_archive",
                "branch_id": root_id,
                "reason": reason.strip() or f"Poda cognitiva de {root['title']}",
                "preserved_knowledge": preserved_foundations,
                "operations": ops,
            }
        )
        return {
            "ok": True,
            "branch_id": root_id,
            "title": root["title"],
            "tx_id": preview["tx_id"],
            "keep_established_foundations": keep_established_foundations,
            "preserved_foundations": preserved_foundations,
            "prune_candidates": prune_candidates,
            "requires_review": requires_review,
            "affected_relations": affected_relations,
            "dependent_research": sorted(dependent_research),
            "restorable": True,
            "preview": preview,
        }

    def archive_branch(
        self,
        branch_id: str,
        *,
        reason: str = "",
        keep_established_foundations: bool = True,
        actor: str = "seraph",
    ) -> dict[str, Any]:
        """Archiva una rama mediante Cognitive Pruning Engine conservando fundamentos científicos generales."""
        proposal = self.propose_pruning(branch_id, reason=reason, keep_established_foundations=keep_established_foundations)
        applied = self.apply_transaction(proposal["tx_id"], actor=actor)
        self.engine.events.publish(
            "branch.archived",
            {
                "branch_id": proposal["branch_id"],
                "tx_id": applied["tx_id"],
                "archived_count": len(proposal["prune_candidates"]),
                "preserved_count": len(proposal["preserved_foundations"]),
            },
            entity_id=proposal["branch_id"],
            source=actor,
        )
        return {
            "ok": True,
            "branch_id": proposal["branch_id"],
            "tx_id": applied["tx_id"],
            "archived_entities": proposal["prune_candidates"],
            "preserved_foundations": proposal["preserved_foundations"],
            "requires_review": proposal["requires_review"],
            "restorable": True,
        }

    def restore_branch(self, branch_id_or_tx_id: str, *, actor: str = "seraph") -> dict[str, Any]:
        """Restaura una rama previamente archivada (por `tx_id` o buscando su última transacción de archivado / metadatos `archived_from`)."""
        key = str(branch_id_or_tx_id or "").strip()
        if key.startswith("tx-") and self._tx_meta_path(key).is_file():
            out = self.rollback_transaction(key, actor=actor)
            self.engine.events.publish("branch.restored", {"tx_id": key, "restored_count": len(out.get("restored_files") or [])}, entity_id=key, source=actor)
            return {**out, "restored_via": "transaction_rollback"}

        # Buscar la transacción de archivado más reciente de esa rama
        tx_files = sorted(self.tx_dir.glob("tx-*.json"), key=lambda p: p.stat().st_mtime, reverse=True)
        for tf in tx_files:
            try:
                rec = json.loads(tf.read_text(encoding="utf-8"))
            except Exception:
                continue
            if rec.get("state") == "applied" and rec.get("kind") in {"cognitive_pruning_archive", "delete_branch"}:
                if str(rec.get("branch_id") or "").lower() == key.lower():
                    out = self.rollback_transaction(rec["tx_id"], actor=actor)
                    self.engine.events.publish("branch.restored", {"branch_id": key, "tx_id": rec["tx_id"], "restored_count": len(out.get("restored_files") or [])}, entity_id=key, source=actor)
                    return {**out, "branch_id": key, "restored_via": "archive_transaction_rollback"}

        # Fallback por metadatos `archived_from` en archivos archivados
        archived_notes = self.indexer.list_notes(status="archived", include_archived=True, limit=1000)
        matching = [n for n in archived_notes if key.lower() in n["rel_path"].lower() or n["note_id"].lower() == key.lower() or str(n.get("project") or "").lower() == key.lower()]
        if not matching:
            raise FileNotFoundError(f"No se encontró ninguna rama archivada ni transacción restaurable para '{key}'.")
        ops: list[dict[str, Any]] = []
        for m in matching:
            _, raw, _ = self.vault_io.read_text(m["rel_path"])
            meta, body = parse_markdown_note(raw)
            orig = str(meta.get("archived_from") or m["rel_path"])
            meta["status"] = str(meta.get("previous_status") or "pending")
            meta["project_state"] = "in-progress"
            meta["archived"] = False
            meta.pop("archived_from", None)
            meta["updated"] = today_iso()
            ops.append({"op": "move_file", "old_rel_path": m["rel_path"], "new_rel_path": orig, "note_id": m["note_id"], "meta": meta, "body": body})
        tx = self.apply_transaction({"kind": "restore_branch", "branch_id": key, "reason": f"Restauración de rama '{key}'", "operations": ops}, actor=actor)
        self.engine.events.publish("branch.restored", {"branch_id": key, "tx_id": tx["tx_id"], "restored_count": len(ops)}, entity_id=key, source=actor)
        return {"ok": True, "branch_id": key, "tx_id": tx["tx_id"], "restored_files": [o["new_rel_path"] for o in ops], "restored_via": "archived_from_metadata"}

    def delete_branch(
        self,
        branch_id: str,
        *,
        reason: str = "",
        keep_established_foundations: bool = True,
        confirm_destructive: bool = False,
        actor: str = "seraph",
    ) -> dict[str, Any]:
        """Elimina una rama de la bóveda SOLO con autorización explícita, preservando fundamentos y respaldo restaurable."""
        root, members = self._collect_branch_notes(branch_id, include_archived=True)
        root_id = root["note_id"]
        preserved: list[dict[str, Any]] = []
        ops: list[dict[str, Any]] = []

        for m in members:
            if keep_established_foundations and self._is_established_foundation(m, branch_root_id=root_id):
                preserved.append({"note_id": m["note_id"], "title": m["title"], "rel_path": m["rel_path"]})
            else:
                ops.append({"op": "delete_file", "rel_path": m["rel_path"], "note_id": m["note_id"]})

        preview = self.preview_transaction(
            {
                "kind": "delete_branch",
                "branch_id": root_id,
                "reason": reason.strip() or f"Eliminación autorizada de '{root['title']}'",
                "preserved_knowledge": preserved,
                "operations": ops,
            }
        )
        if not confirm_destructive:
            return {
                "ok": False,
                "status": "confirmation_required",
                "tx_id": preview["tx_id"],
                "branch_id": root_id,
                "preserved_foundations": preserved,
                "preview": preview,
                "message": "Eliminación bloqueada hasta recibir confirmación explícita (`confirm_destructive=True`).",
            }
        applied = self.apply_transaction(preview["tx_id"], confirm_destructive=True, actor=actor)
        self.engine.events.publish(
            "branch.archived",
            {"branch_id": root_id, "tx_id": applied["tx_id"], "deleted": True, "restorable": True},
            entity_id=root_id,
            source=actor,
        )
        return {
            "ok": True,
            "branch_id": root_id,
            "tx_id": applied["tx_id"],
            "deleted_count": len(ops),
            "preserved_foundations": preserved,
            "restorable": True,
        }
