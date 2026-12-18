"""Motor genérico de árboles de investigación, hitos ponderados y registro de contradicciones.

Aplica a cualquier investigación científica o proyecto tecnológico dentro de la bóveda
(con `project-phi` como primer caso piloto real).

Fórmula canónica de cumplimiento de ruta (Sección 9):
    P = 100 * sum(w_i * v_i) / sum(w_i)
donde:
    - w_i > 0 es el peso previsto del hito i,
    - v_i = 1 únicamente cuando `validated == True`, `status == "validated"` y `len(evidence) > 0`;
      en caso contrario v_i = 0.
    - Si sum(w_i) == 0, el progreso es `None` (indefinido).
    - El porcentaje mide EXCLUSIVAMENTE cumplimiento de una ruta de trabajo definida,
      JAMÁS la veracidad científica de una hipótesis.
"""
from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

from .indexer import ArchiveIndexer
from .schema import (
    MILESTONE_STATUSES,
    detect_dependency_cycles,
    dump_markdown_note,
    generate_persistent_id,
    parse_markdown_note,
    today_iso,
    validate_note_metadata,
)
from .vault_io import SafeVaultIO

# Colores de estado (distintos de los colores de dominio científico · Secciones 9 y 25)
STATUS_VISUAL_META: dict[str, dict[str, str]] = {
    "pending": {"label": "Pendiente", "badge_color": "#94A3B8", "symbol": "○"},
    "in-progress": {"label": "En desarrollo", "badge_color": "#38BDF8", "symbol": "◐"},
    "in-review": {"label": "En revisión", "badge_color": "#F59E0B", "symbol": "◔"},
    "validated": {"label": "Validado", "badge_color": "#22C55E", "symbol": "●"},
    "blocked": {"label": "Bloqueado", "badge_color": "#EF4444", "symbol": "⊘"},
    "needs-reformulation": {"label": "Reformulación requerida", "badge_color": "#FB923C", "symbol": "↻"},
    "discarded": {"label": "Descartado", "badge_color": "#64748B", "symbol": "✕"},
    "exploratory-interest": {"label": "Interés exploratorio", "badge_color": "#C084FC", "symbol": "◇"},
    "pending-study": {"label": "Pendiente de estudio", "badge_color": "#94A3B8", "symbol": "○"},
    "in-training": {"label": "En formación", "badge_color": "#38BDF8", "symbol": "◔"},
    "in-application": {"label": "En aplicación", "badge_color": "#2DD4BF", "symbol": "◑"},
    "active-research": {"label": "Investigación activa", "badge_color": "#FBBF24", "symbol": "◈"},
    "demonstrated-competency": {"label": "Competencia demostrada", "badge_color": "#22C55E", "symbol": "●"},
    "suspended": {"label": "Suspendido", "badge_color": "#FB923C", "symbol": "⏸"},
    "completed": {"label": "Completado", "badge_color": "#10B981", "symbol": "✓"},
    "proposal": {"label": "Propuesta pendiente", "badge_color": "#94A3B8", "symbol": "◌"},
}


def compute_weighted_progress(milestones: list[dict[str, Any]]) -> dict[str, Any]:
    """Calcula P = 100 * sum(w_i * v_i) / sum(w_i) estrictamente desde hitos y evidencias reales."""
    total_weight = 0.0
    validated_weight = 0.0
    validated_count = 0
    eligible_count = 0
    by_status: dict[str, int] = {s: 0 for s in MILESTONE_STATUSES}

    for ms in milestones:
        st = str(ms.get("status") or "pending").lower()
        if st in by_status:
            by_status[st] += 1
        if st == "discarded":
            continue
        w_raw = ms.get("weight")
        try:
            w = float(w_raw) if w_raw is not None else 0.0
        except (TypeError, ValueError):
            w = 0.0
        if w <= 0:
            continue
        eligible_count += 1
        total_weight += w
        meta = ms.get("metadata") if isinstance(ms.get("metadata"), dict) else ms
        evidence = meta.get("evidence") or []
        if isinstance(evidence, str):
            evidence = [evidence] if evidence.strip() else []
        is_val = bool(ms.get("validated")) and st == "validated" and len(evidence) > 0
        if is_val:
            validated_weight += w
            validated_count += 1

    if total_weight <= 0.0:
        progress_pct: float | None = None
    else:
        progress_pct = round(100.0 * (validated_weight / total_weight), 2)

    return {
        "progress_pct": progress_pct,
        "validated_weight": round(validated_weight, 4),
        "total_weight": round(total_weight, 4),
        "validated_milestones": validated_count,
        "total_milestones": eligible_count,
        "by_status": by_status,
        "disclaimer": (
            "El porcentaje refleja únicamente el cumplimiento documentado de la ruta de trabajo "
            "definida (hitos con revisión y evidencia), no la veracidad científica de la hipótesis."
        ),
    }


class ResearchTreeManager:
    def __init__(self, vault_io: SafeVaultIO, indexer: ArchiveIndexer):
        self.vault_io = vault_io
        self.indexer = indexer

    def list_projects(self) -> list[dict[str, Any]]:
        """Enumera proyectos de investigación y tecnológicos reales en la bóveda."""
        res_notes = self.indexer.list_notes(entity_type="research-project", include_templates=False)
        prj_notes = self.indexer.list_notes(entity_type="project", include_templates=False)
        seen: set[str] = set()
        projects: list[dict[str, Any]] = []
        # Evitar tres consultas por proyecto. Mantener los límites de la consulta
        # individual y recurrir a ella si el lote puede estar incompleto.
        by_type = {}
        for kind in ("milestone", "contradiction", "open-question"):
            rows = self.indexer.list_notes(entity_type=kind, include_templates=False, limit=2000)
            if len(rows) < 2000:
                grouped = by_type[kind] = {}
                for row in rows:
                    grouped.setdefault(str(row.get("project") or "").lower(), []).append(row)

        def related(kind, pid):
            if kind in by_type:
                return by_type[kind].get(pid.lower(), [])[:500]
            return self.indexer.list_notes(entity_type=kind, project=pid, include_templates=False)

        for n in res_notes + prj_notes:
            pid = n["note_id"]
            if pid in seen:
                continue
            seen.add(pid)
            ms = related("milestone", pid)
            contras = related("contradiction", pid)
            oqs = related("open-question", pid)
            prog = compute_weighted_progress(ms)
            projects.append(
                {
                    "project_id": pid,
                    "title": n["title"],
                    "rel_path": n["rel_path"],
                    "entity_type": n["entity_type"],
                    "domain": n["domain"],
                    "macro_domain": n.get("macro_domain") or n["domain"],
                    "secondary_domains": list(n.get("secondary_domains") or []),
                    "status": n["status"] or "active",
                    "project_state": n.get("project_state") or n["status"] or "active",
                    "hypothesis_state": n.get("hypothesis_state") or "",
                    "updated": n["updated"],
                    "progress": prog,
                    "contradictions_count": len(contras),
                    "open_questions_count": len(oqs),
                }
            )
        return projects

    def get_project(self, project_id: str) -> dict[str, Any]:
        proj = self.indexer.get_note(project_id)
        if proj is None:
            # Buscar por coincidencia parcial (p. ej. "phi" -> "project-phi")
            for p in self.list_projects():
                if project_id.lower() in p["project_id"].lower() or project_id.lower() in p["title"].lower():
                    proj = self.indexer.get_note(p["project_id"])
                    break
        if proj is None:
            raise FileNotFoundError(f"Proyecto o investigación no encontrado: '{project_id}'.")

        pid = proj["note_id"]
        milestones = self.indexer.list_notes(entity_type="milestone", project=pid, include_templates=False)
        contradictions = self.indexer.list_notes(entity_type="contradiction", project=pid, include_templates=False)
        open_questions = self.indexer.list_notes(entity_type="open-question", project=pid, include_templates=False)
        hypotheses = self.indexer.list_notes(entity_type="hypothesis", project=pid, include_templates=False)
        evidences = self.indexer.list_notes(entity_type="evidence", project=pid, include_templates=False)
        tasks = self.indexer.list_tasks(only_pending=True, project=pid)
        progress = compute_weighted_progress(milestones)

        return {
            "ok": True,
            "project_id": pid,
            "title": proj["title"],
            "rel_path": proj["rel_path"],
            "domain": proj["domain"],
            "status": proj["status"],
            "updated": proj["updated"],
            "revision": proj["revision"],
            "overview_excerpt": (proj["body"] or "")[:600],
            "progress": progress,
            "counts": {
                "milestones": len(milestones),
                "contradictions": len(contradictions),
                "open_questions": len(open_questions),
                "hypotheses": len(hypotheses),
                "evidences": len(evidences),
                "pending_tasks": len(tasks),
            },
            "contradictions": [
                {"note_id": c["note_id"], "title": c["title"], "rel_path": c["rel_path"], "status": c["status"]}
                for c in contradictions
            ],
            "open_questions": [
                {"note_id": q["note_id"], "title": q["title"], "rel_path": q["rel_path"], "status": q["status"]}
                for q in open_questions
            ],
            "pending_tasks": tasks,
        }

    def get_project_tree(self, project_id: str) -> dict[str, Any]:
        """Construye el árbol dirigido jerárquico completo (etapas, hitos, dependencias, contradicciones y progreso)."""
        summary = self.get_project(project_id)
        pid = summary["project_id"]
        milestones = self.indexer.list_notes(entity_type="milestone", project=pid, include_templates=False)
        contradictions = self.indexer.list_notes(entity_type="contradiction", project=pid, include_templates=False)
        open_questions = self.indexer.list_notes(entity_type="open-question", project=pid, include_templates=False)

        # Ordenar hitos por `stage_order` si existe, luego por `note_id`
        def _sort_key(n: dict[str, Any]) -> tuple[int, str]:
            meta = n.get("metadata") or {}
            so = meta.get("stage_order")
            try:
                so_int = int(so) if so is not None else 999
            except (TypeError, ValueError):
                so_int = 999
            return (so_int, n["note_id"])

        milestones.sort(key=_sort_key)

        dep_graph: dict[str, list[str]] = {}
        nodes: list[dict[str, Any]] = []
        edges: list[dict[str, Any]] = []
        id_set = {m["note_id"] for m in milestones}

        for m in milestones:
            meta = m.get("metadata") or {}
            deps = [str(d).strip() for d in (meta.get("dependencies") or []) if str(d).strip()]
            dep_graph[m["note_id"]] = deps
            st = str(m.get("status") or "pending").lower()
            st_meta = STATUS_VISUAL_META.get(st, STATUS_VISUAL_META["pending"])
            ev_list = meta.get("evidence") or []
            if isinstance(ev_list, str):
                ev_list = [ev_list] if ev_list.strip() else []
            nodes.append(
                {
                    "id": m["note_id"],
                    "title": m["title"],
                    "rel_path": m["rel_path"],
                    "entity_type": "milestone",
                    "stage_order": meta.get("stage_order"),
                    "stage": str(meta.get("stage") or ""),
                    "status": st,
                    "status_label": st_meta["label"],
                    "status_color": st_meta["badge_color"],
                    "status_symbol": st_meta["symbol"],
                    "weight": m["weight"] or 0,
                    "validated": bool(m["validated"]) and st == "validated" and len(ev_list) > 0,
                    "evidence": ev_list,
                    "dependencies": deps,
                    "criteria": str(meta.get("criteria") or ""),
                    "updated": m["updated"],
                    "revision": m["revision"],
                }
            )
            for dep in deps:
                if dep in id_set:
                    edges.append({"source": dep, "target": m["note_id"], "relation": "depends_on"})

        # Calcular profundidad topológica (nivel jerárquico) para layout limpio del árbol
        depth: dict[str, int] = {}

        def _depth(nid: str, visiting: set[str]) -> int:
            if nid in depth:
                return depth[nid]
            if nid in visiting:
                return 0
            visiting.add(nid)
            parents = [d for d in dep_graph.get(nid, []) if d in id_set]
            d_val = 0 if not parents else 1 + max(_depth(p, visiting) for p in parents)
            visiting.discard(nid)
            depth[nid] = d_val
            return d_val

        for nd in nodes:
            nd["level"] = _depth(nd["id"], set())

        # Anexar contradicciones y cuestiones abiertas enlazadas al árbol
        extra_nodes: list[dict[str, Any]] = []
        for c in contradictions + open_questions:
            c_type = c["entity_type"]
            extra_nodes.append(
                {
                    "id": c["note_id"],
                    "title": c["title"],
                    "rel_path": c["rel_path"],
                    "entity_type": c_type,
                    "status": c["status"] or "pending",
                    "status_color": "#EF4444" if c_type == "contradiction" else "#F59E0B",
                    "updated": c["updated"],
                }
            )
            for rel in c.get("outgoing_relations") or []:
                tid = rel.get("target_id")
                if tid in id_set:
                    edges.append(
                        {
                            "source": c["note_id"],
                            "target": tid,
                            "relation": "contradicts" if c_type == "contradiction" else rel.get("relation_type", "related_to"),
                        }
                    )

        cycles = detect_dependency_cycles(dep_graph)
        return {
            "ok": True,
            "project_id": pid,
            "title": summary["title"],
            "rel_path": summary["rel_path"],
            "progress": summary["progress"],
            "nodes": nodes,
            "annotations": extra_nodes,
            "edges": edges,
            "has_cycles": len(cycles) > 0,
            "cycles": cycles,
            "status_legend": STATUS_VISUAL_META,
        }

    def _project_folder(self, project_id: str) -> str:
        proj = self.indexer.get_note(project_id)
        if proj is None:
            raise FileNotFoundError(f"Proyecto no encontrado: '{project_id}'.")
        return str(Path(proj["rel_path"]).parent.as_posix())

    def create_milestone(
        self,
        project_id: str,
        data: dict[str, Any],
        *,
        actor: str = "seraph",
        idempotency_key: str | None = None,
    ) -> dict[str, Any]:
        """Crea un nuevo hito en el árbol de investigación validando esquema y ausencia de ciclos."""
        proj = self.indexer.get_note(project_id)
        if proj is None:
            raise FileNotFoundError(f"Proyecto no encontrado: '{project_id}'.")
        pid = proj["note_id"]
        proj_dir = self._project_folder(pid)

        title = str(data.get("title") or "").strip()
        if not title:
            raise ValueError("El hito requiere un `title` legible.")
        ms_id = str(data.get("id") or "").strip()
        if not ms_id:
            existing_ms = self.indexer.list_notes(entity_type="milestone", project=pid, include_templates=False)
            nums = []
            for m in existing_ms:
                mm = re.search(r"(\d+)$", m["note_id"])
                if mm:
                    nums.append(int(mm.group(1)))
            nxt = max(nums, default=0) + 1
            prefix = "phi-m" if pid == "project-phi" else f"{pid}-m"
            ms_id = f"{prefix}{nxt:03d}"

        weight = float(data.get("weight", 10))
        if weight <= 0:
            raise ValueError("El peso del hito (`weight`) debe ser positivo.")
        status = str(data.get("status") or "pending").strip().lower()
        if status not in MILESTONE_STATUSES:
            raise ValueError(f"Estado de hito no válido: '{status}'.")
        deps = [str(d).strip() for d in (data.get("dependencies") or []) if str(d).strip()]
        evidence = list(data.get("evidence") or [])
        validated = bool(data.get("validated", False))

        # Verificar existencia de dependencias y ausencia de ciclos
        existing_ms = self.indexer.list_notes(entity_type="milestone", project=pid, include_templates=False)
        dep_graph = {m["note_id"]: list((m.get("metadata") or {}).get("dependencies") or []) for m in existing_ms}
        for dep in deps:
            if dep == ms_id:
                raise ValueError("Un hito no puede depender de sí mismo.")
            if dep not in dep_graph:
                raise ValueError(f"Dependencia inexistente en '{pid}': '{dep}'.")
        dep_graph[ms_id] = deps
        cycles = detect_dependency_cycles(dep_graph)
        if cycles:
            raise ValueError(f"La dependencia solicitada crearía un ciclo: {cycles[0]}.")

        now_d = today_iso()
        meta: dict[str, Any] = {
            "title": title,
            "id": ms_id,
            "type": "milestone",
            "domain": proj["domain"],
            "project": pid,
            "status": status,
            "weight": weight,
            "validated": validated,
            "evidence": evidence,
            "dependencies": deps,
            "stage": str(data.get("stage") or ""),
            "stage_order": data.get("stage_order"),
            "epistemic_status": str(data.get("epistemic_status") or "unclassified"),
            "ai_generated": bool(data.get("ai_generated", actor == "seraph")),
            "created": now_d,
            "updated": now_d,
            "provenance": str(data.get("provenance") or f"Creado por {actor}"),
            "references": list(data.get("references") or []),
            "relations": [],
        }
        errs = validate_note_metadata(meta, rel_path=f"{proj_dir}/Milestones/{ms_id}.md")
        if errs:
            raise ValueError("; ".join(errs))

        objective = str(data.get("objective") or "Definir y documentar el objetivo de este hito.").strip()
        criteria = str(data.get("criteria") or "Criterio verificable y evidencia enlazada pendiente de revisión humana.").strip()
        problems = str(data.get("open_problems") or "Pendiente de evaluación.").strip()
        prereq_links = " · ".join(f"[[{proj_dir}/Milestones/{d}|{d}]]" for d in deps) or "Sin prerrequisitos documentales."
        ev_lines = "\n".join(f"- {e}" for e in evidence) if evidence else "Pendiente de aportar y revisar."

        body = (
            f"# {title}\n\n"
            f"## Objetivo\n\n{objective}\n\n"
            f"## Prerrequisitos\n\n{prereq_links}\n\n"
            f"## Criterio de cumplimiento\n\n{criteria}\n\n"
            f"## Evidencias\n\n{ev_lines}\n\n"
            f"## Problemas pendientes\n\n{problems}\n\n"
            f"[[{proj['rel_path'][:-3]}|Volver al proyecto]]\n"
        )
        rel_path = f"{proj_dir}/Milestones/{ms_id}.md"
        res = self.vault_io.write_text_atomic(
            rel_path,
            dump_markdown_note(meta, body),
            must_not_exist=True,
            idempotency_key=idempotency_key,
            actor=actor,
            provenance=meta["provenance"],
            note_id=ms_id,
            operation="create_milestone",
        )
        self.indexer.sync_incremental()
        self._sync_project_canvas(pid)
        return {
            **res,
            "milestone_id": ms_id,
            "project_id": pid,
            "progress": self.get_project(pid)["progress"],
        }

    def update_milestone(
        self,
        milestone_id: str,
        *,
        status: str | None = None,
        evidence: list[str] | str | None = None,
        validated: bool | None = None,
        human_reviewed: bool = False,
        weight: float | None = None,
        note_append: str = "",
        expected_revision: str | None = None,
        actor: str = "seraph",
    ) -> dict[str, Any]:
        """Actualiza un hito verificando estrictamente evidencias y revisión humana antes de validar."""
        ms = self.indexer.get_note(milestone_id)
        if ms is None:
            raise FileNotFoundError(f"Hito no encontrado: '{milestone_id}'.")
        rel_path = ms["rel_path"]
        _, raw_text, cur_rev = self.vault_io.read_text(rel_path)
        meta, body = parse_markdown_note(raw_text)

        cur_ev = meta.get("evidence") or []
        if isinstance(cur_ev, str):
            cur_ev = [cur_ev] if cur_ev.strip() else []
        if evidence is not None:
            add_ev = [evidence] if isinstance(evidence, str) else list(evidence)
            for item in add_ev:
                s = str(item or "").strip()
                if s and s not in cur_ev:
                    cur_ev.append(s)
            meta["evidence"] = cur_ev

        if weight is not None:
            w_f = float(weight)
            if w_f <= 0:
                raise ValueError("El peso del hito debe ser estrictamente positivo.")
            meta["weight"] = w_f

        next_status = str(status or meta.get("status") or "pending").strip().lower()
        if next_status not in MILESTONE_STATUSES:
            raise ValueError(f"Estado de hito no válido: '{next_status}'.")

        wants_validate = bool(validated) or next_status == "validated"
        if wants_validate:
            if not cur_ev:
                raise ValueError(
                    f"No se puede validar el hito '{milestone_id}' sin evidencias documentales verificables."
                )
            if not human_reviewed and actor == "seraph":
                # Propuesta sujeta a revisión humana (Propiedades y validación)
                next_status = "in-review"
                meta["validated"] = False
            else:
                next_status = "validated"
                meta["validated"] = True
        elif validated is False or next_status != "validated":
            meta["validated"] = False

        meta["status"] = next_status
        meta["updated"] = today_iso()

        errs = validate_note_metadata(meta, rel_path=rel_path)
        if errs:
            raise ValueError("; ".join(errs))

        if note_append and note_append.strip():
            body = body.rstrip() + f"\n\n### Actualización ({today_iso()} · {actor})\n\n{note_append.strip()}\n"

        res = self.vault_io.write_text_atomic(
            rel_path,
            dump_markdown_note(meta, body),
            expected_revision=expected_revision or cur_rev,
            actor=actor,
            provenance=f"milestone-update:{actor}",
            note_id=ms["note_id"],
            operation="update_milestone",
        )
        self.indexer.sync_incremental()
        pid = str(meta.get("project") or "")
        if pid:
            self._sync_project_canvas(pid)
        return {
            **res,
            "milestone_id": ms["note_id"],
            "status": meta["status"],
            "validated": bool(meta["validated"]),
            "evidence": cur_ev,
            "project_id": pid,
            "progress": self.get_project(pid)["progress"] if pid else None,
        }

    def reopen_milestone(
        self,
        milestone_id: str,
        *,
        reason: str = "",
        target_status: str = "needs-reformulation",
        actor: str = "seraph",
    ) -> dict[str, Any]:
        """Reabre un hito previamente validado o en revisión, recalculando el progreso ponderado."""
        st = str(target_status or "needs-reformulation").strip().lower()
        if st not in {"pending", "in-progress", "needs-reformulation", "blocked"}:
            st = "needs-reformulation"
        note_append = f"Hito reabierto ({st}). Motivo: {reason.strip() or 'Revisión solicitada'}."
        out = self.update_milestone(
            milestone_id,
            status=st,
            validated=False,
            note_append=note_append,
            actor=actor,
        )
        return {**out, "reopened": True, "reason": reason.strip()}

    def register_contradiction(
        self,
        project_id: str,
        data: dict[str, Any],
        *,
        actor: str = "seraph",
    ) -> dict[str, Any]:
        """Registra una contradicción o restricción científica y reabre hitos afectados si estaban validados."""
        proj = self.indexer.get_note(project_id)
        if proj is None:
            raise FileNotFoundError(f"Proyecto no encontrado: '{project_id}'.")
        pid = proj["note_id"]
        proj_dir = self._project_folder(pid)

        title = str(data.get("title") or "").strip()
        if not title:
            raise ValueError("La contradicción requiere un título (`title`).")
        cid = str(data.get("id") or generate_persistent_id("contradiction")).strip()
        affected = [str(a).strip() for a in (data.get("affected_milestones") or []) if str(a).strip()]
        description = str(data.get("description") or "").strip()
        scope = str(data.get("scope") or "Dominio de validez pendiente de delimitar.").strip()
        sources = list(data.get("sources") or data.get("references") or [])
        reopen = bool(data.get("reopen_affected", True))

        rels = [
            {
                "target": mid,
                "relation": "contradicts",
                "justification": description[:180] or "Contradicción registrada",
                "provenance": f"contradiction:{actor}",
                "ai_proposed": actor == "seraph",
                "verified": actor != "seraph",
                "created": today_iso(),
            }
            for mid in affected
        ]
        now_d = today_iso()
        meta: dict[str, Any] = {
            "title": title,
            "id": cid,
            "type": "contradiction",
            "domain": proj["domain"],
            "project": pid,
            "status": "needs-reformulation",
            "epistemic_status": "hypothesis",
            "ai_generated": actor == "seraph",
            "validated": False,
            "evidence": list(data.get("evidence") or []),
            "affected_milestones": affected,
            "relations": rels,
            "references": sources,
            "provenance": str(data.get("provenance") or f"Registrado por {actor}"),
            "created": now_d,
            "updated": now_d,
        }

        safe_slug = re.sub(r'[<>:"/\\|?*]+', "-", title).strip(" .")[:80] or cid
        rel_path = f"{proj_dir}/Contradictions/{safe_slug}.md"
        aff_links = "\n".join(f"- [[{proj_dir}/Milestones/{m}|{m}]]" for m in affected) or "- Sin hitos enlazados aún."
        src_lines = "\n".join(f"- {s}" for s in sources) or "- Pendiente de adjuntar fuentes."
        body = (
            f"# {title}\n\n"
            f"> [!contradiction] Restricción / contradicción científica registrada\n"
            f"> {description or 'Dificultad detectada que requiere análisis formal y posible reformulación.'}\n\n"
            f"## Alcance y supuestos\n\n{scope}\n\n"
            f"## Hitos afectados\n\n{aff_links}\n\n"
            f"## Fuentes y referencias\n\n{src_lines}\n\n"
            f"[[{proj['rel_path'][:-3]}|Volver al proyecto]]\n"
        )
        res = self.vault_io.write_text_atomic(
            rel_path,
            dump_markdown_note(meta, body),
            actor=actor,
            provenance=meta["provenance"],
            note_id=cid,
            operation="register_contradiction",
        )
        self.indexer.sync_incremental()

        # Reabrir hitos validados que resulten contradichos (Sección 9)
        reopened: list[str] = []
        if reopen:
            for mid in affected:
                m_note = self.indexer.get_note(mid)
                if m_note and (m_note["validated"] or m_note["status"] == "validated"):
                    self.update_milestone(
                        mid,
                        status="needs-reformulation",
                        validated=False,
                        note_append=f"Reabierto automáticamente por contradicción registrada: [[{rel_path[:-3]}|{title}]].",
                        actor=actor,
                    )
                    reopened.append(mid)

        return {
            **res,
            "contradiction_id": cid,
            "project_id": pid,
            "reopened_milestones": reopened,
            "progress": self.get_project(pid)["progress"],
        }

    def _sync_project_canvas(self, project_id: str) -> None:
        """Sincroniza `Research Roadmap.canvas` del proyecto con sus hitos y dependencias reales."""
        try:
            tree = self.get_project_tree(project_id)
            proj_dir = self._project_folder(project_id)
        except Exception:
            return
        canvas_rel = f"{proj_dir}/Research Roadmap.canvas"
        color_by_status = {
            "pending": "3",
            "in-progress": "5",
            "in-review": "2",
            "validated": "4",
            "blocked": "1",
            "needs-reformulation": "1",
            "discarded": "6",
        }
        nodes_by_level: dict[int, list[dict[str, Any]]] = {}
        for nd in tree["nodes"]:
            nodes_by_level.setdefault(int(nd.get("level", 0)), []).append(nd)

        c_nodes: list[dict[str, Any]] = []
        id_to_cid: dict[str, str] = {}
        for lvl in sorted(nodes_by_level.keys()):
            col_nodes = nodes_by_level[lvl]
            for row_i, nd in enumerate(col_nodes):
                cid = f"na-{nd['id']}"
                id_to_cid[nd["id"]] = cid
                c_nodes.append(
                    {
                        "id": cid,
                        "type": "file",
                        "file": nd["rel_path"],
                        "x": lvl * 450,
                        "y": row_i * 290,
                        "width": 380,
                        "height": 230,
                        "color": color_by_status.get(nd["status"], "3"),
                    }
                )
        c_edges: list[dict[str, Any]] = []
        for idx_e, ed in enumerate(tree["edges"]):
            s_cid = id_to_cid.get(ed["source"])
            t_cid = id_to_cid.get(ed["target"])
            if s_cid and t_cid:
                c_edges.append(
                    {
                        "id": f"edge-{idx_e:04d}-{ed['source']}-{ed['target']}",
                        "fromNode": s_cid,
                        "fromSide": "right",
                        "toNode": t_cid,
                        "toSide": "left",
                        "toEnd": "arrow",
                    }
                )
        canvas_json = json.dumps({"nodes": c_nodes, "edges": c_edges}, ensure_ascii=False, indent=2)
        try:
            self.vault_io.write_text_atomic(
                canvas_rel,
                canvas_json,
                actor="seraph",
                provenance="canvas-sync",
                note_id=f"{project_id}-canvas",
                operation="sync_canvas",
                backup_before_overwrite=False,
            )
        except Exception:
            pass
