"""Árboles de competencias y rutas de aprendizaje basadas en prerrequisitos y evidencias reales.

Regla epistemológica obligatoria (Sección 10):
- Leer una nota o conversar con SERAPH NO acredita dominio de una competencia.
- El estado `validated` / `acquired` exige evidencias verificables (ejercicios, demostraciones,
  evaluaciones documentadas y revisión explícita).
"""
from __future__ import annotations

import unicodedata
from typing import Any

from .indexer import ArchiveIndexer
from .schema import (
    detect_dependency_cycles,
    dump_markdown_note,
    parse_markdown_note,
    today_iso,
    validate_note_metadata,
)
from .vault_io import SafeVaultIO


def _fold(s: str) -> str:
    return "".join(
        c for c in unicodedata.normalize("NFD", str(s or "").strip().lower()) if not unicodedata.combining(c)
    )


class CompetencyTreeManager:
    def __init__(self, vault_io: SafeVaultIO, indexer: ArchiveIndexer):
        self.vault_io = vault_io
        self.indexer = indexer

    def get_competency_tree(self, *, domain: str | None = None) -> dict[str, Any]:
        comps = self.indexer.list_notes(entity_type="competency", domain=domain, include_templates=False)
        by_id = {c["note_id"]: c for c in comps}
        dep_graph: dict[str, list[str]] = {}
        nodes: list[dict[str, Any]] = []
        edges: list[dict[str, Any]] = []

        for c in comps:
            meta = c.get("metadata") or {}
            prereqs = [str(p).strip() for p in (meta.get("prerequisites") or meta.get("dependencies") or []) if str(p).strip()]
            dep_graph[c["note_id"]] = prereqs
            ev = meta.get("evidence") or []
            if isinstance(ev, str):
                ev = [ev] if ev.strip() else []
            st = str(c.get("status") or "pending-study").lower()
            l_st = str(c.get("learning_state") or st).lower()
            acquired = bool(c["validated"]) and st in {"validated", "demonstrated-competency"} and len(ev) > 0
            unmet = [
                p for p in prereqs
                if p in by_id and not (
                    bool(by_id[p]["validated"])
                    and str(by_id[p].get("status") or "").lower() in {"validated", "demonstrated-competency"}
                    and len((by_id[p].get("metadata") or {}).get("evidence") or []) > 0
                )
            ]
            nodes.append(
                {
                    "id": c["note_id"],
                    "title": c["title"],
                    "rel_path": c["rel_path"],
                    "domain": c["domain"],
                    "macro_domain": c.get("macro_domain") or c["domain"],
                    "secondary_domains": list(c.get("secondary_domains") or []),
                    "track": str(meta.get("track") or ""),
                    "status": st,
                    "learning_state": l_st,
                    "acquired": acquired,
                    "ready_to_study": (not acquired) and len(unmet) == 0,
                    "prerequisites": prereqs,
                    "unmet_prerequisites": unmet,
                    "learning_objectives": list(meta.get("learning_objectives") or []),
                    "exercises": list(meta.get("exercises") or []),
                    "evidence": ev,
                    "recurring_errors": list(meta.get("recurring_errors") or []),
                    "evaluations": list(meta.get("evaluations") or []),
                    "review_date": str(meta.get("review_date") or ""),
                    "updated": c["updated"],
                }
            )
            for p in prereqs:
                if p in by_id:
                    edges.append({"source": p, "target": c["note_id"], "relation": "requires"})

        # Profundidad topológica para renderizado de árbol de competencias
        depth: dict[str, int] = {}

        def _lvl(nid: str, vis: set[str]) -> int:
            if nid in depth:
                return depth[nid]
            if nid in vis:
                return 0
            vis.add(nid)
            ps = [p for p in dep_graph.get(nid, []) if p in by_id]
            d = 0 if not ps else 1 + max(_lvl(p, vis) for p in ps)
            vis.discard(nid)
            depth[nid] = d
            return d

        for nd in nodes:
            nd["level"] = _lvl(nd["id"], set())

        nodes.sort(key=lambda x: (x["track"], x["level"], x["title"]))
        cycles = detect_dependency_cycles(dep_graph)
        acquired_n = sum(1 for n in nodes if n["acquired"])
        ready_next = [n for n in nodes if n["ready_to_study"]]
        tracks_map: dict[str, dict[str, Any]] = {}
        for n in nodes:
            tk = n["track"] or "Sin ruta asignada"
            entry = tracks_map.setdefault(tk, {"track": tk, "total": 0, "demonstrated": 0, "in_training": 0, "exploratory": 0})
            entry["total"] += 1
            if n["acquired"]:
                entry["demonstrated"] += 1
            elif n["learning_state"] in {"in-training", "in-application", "in-progress"}:
                entry["in_training"] += 1
            elif n["learning_state"] == "exploratory-interest":
                entry["exploratory"] += 1
        return {
            "ok": True,
            "domain": domain or "all",
            "total_competencies": len(nodes),
            "acquired_competencies": acquired_n,
            "tracks": list(tracks_map.values()),
            "nodes": nodes,
            "edges": edges,
            "recommended_next": [{"id": n["id"], "title": n["title"], "track": n["track"], "rel_path": n["rel_path"]} for n in ready_next[:6]],
            "has_cycles": len(cycles) > 0,
            "cycles": cycles,
            "evidence_policy": (
                "El dominio solo se acredita mediante evidencias verificables (ejercicios, demostraciones o evaluaciones revisadas). "
                "No existe un porcentaje global arbitrario de conocimiento."
            ),
        }

    def get_learning_dependencies(self, concept_or_id: str, *, domain_filter: str | None = None) -> dict[str, Any]:
        """Resuelve la cadena ordenada de prerrequisitos (orden topológico) para un concepto o competencia."""
        tree = self.get_competency_tree()
        nodes_by_id = {n["id"]: n for n in tree["nodes"]}

        target = nodes_by_id.get(concept_or_id)
        if target is None:
            q = _fold(concept_or_id)
            aliases = {
                "qft": "comp-qft",
                "teoria cuantica de campos": "comp-qft",
                "campos cuanticos": "comp-qft",
                "gravedad cuantica": "comp-quantum-gravity",
                "mecanica cuantica": "comp-quantum-mechanics",
                "relatividad general": "comp-general-relativity",
                "relatividad especial": "comp-special-relativity",
                "control": "comp-control-theory",
                "teoria de control": "comp-control-theory",
                "transformada de laplace": "comp-fourier-laplace",
                "laplace": "comp-fourier-laplace",
                "calculo tensorial": "comp-tensor-calculus",
            }
            if q in aliases and aliases[q] in nodes_by_id:
                target = nodes_by_id[aliases[q]]
        if target is None:
            q = _fold(concept_or_id)
            for n in tree["nodes"]:
                nt = _fold(n["title"])
                ni = _fold(n["id"])
                if q == nt or q in nt or nt in q or q in ni:
                    target = n
                    break
        if target is None:
            # Buscar en el resto de la bóveda si es un concepto con relaciones `requires` / `depends_on`
            note = self.indexer.get_note(concept_or_id)
            if note is None:
                return {
                    "ok": False,
                    "error": f"No se encontró competencia ni concepto registrado para '{concept_or_id}'.",
                    "available_competencies": [{"id": n["id"], "title": n["title"]} for n in tree["nodes"][:20]],
                }
            req_neighbors = [
                nb for nb in self.indexer.get_neighbors(note["note_id"], hops=2)
                if nb["relation"] in {"requires", "depends_on"} and nb["direction"] == "outgoing"
            ]
            return {
                "ok": True,
                "target": {"id": note["note_id"], "title": note["title"], "rel_path": note["rel_path"]},
                "ordered_route": req_neighbors,
                "missing_prerequisites": req_neighbors,
                "filtered_prerequisites": req_neighbors,
            }

        ordered: list[dict[str, Any]] = []
        visited: set[str] = set()

        def _visit(nid: str) -> None:
            if nid in visited:
                return
            visited.add(nid)
            node = nodes_by_id.get(nid)
            if not node:
                return
            for p in node["prerequisites"]:
                _visit(p)
            ordered.append(node)

        _visit(target["id"])
        prereqs_only = ordered[:-1]
        missing = [n for n in prereqs_only if not n["acquired"]]
        dom_f = str(domain_filter or "").strip().lower()
        filtered_prereqs = [
            n for n in prereqs_only
            if not dom_f or n["domain"] == dom_f or dom_f in (n.get("secondary_domains") or [])
        ]
        math_prereqs = [
            {"id": n["id"], "title": n["title"], "status": n["status"], "acquired": n["acquired"], "rel_path": n["rel_path"]}
            for n in prereqs_only
            if n["domain"] == "mathematics"
        ]
        return {
            "ok": True,
            "target": target,
            "domain_filter": dom_f or None,
            "ordered_route": [
                {
                    "id": n["id"],
                    "title": n["title"],
                    "domain": n["domain"],
                    "rel_path": n["rel_path"],
                    "status": n["status"],
                    "learning_state": n["learning_state"],
                    "acquired": n["acquired"],
                    "evidence_count": len(n["evidence"]),
                }
                for n in ordered
            ],
            "math_prerequisites": math_prereqs,
            "filtered_prerequisites": [
                {
                    "id": n["id"],
                    "title": n["title"],
                    "domain": n["domain"],
                    "status": n["status"],
                    "acquired": n["acquired"],
                    "rel_path": n["rel_path"],
                }
                for n in filtered_prereqs
            ],
            "missing_prerequisites": [
                {"id": n["id"], "title": n["title"], "domain": n["domain"], "status": n["status"], "rel_path": n["rel_path"]}
                for n in missing
            ],
            "ready_for_target": len(missing) == 0,
        }

    def record_competency_evidence(
        self,
        competency_id: str,
        *,
        evidence: str,
        evaluation: str = "",
        validate_if_reviewed: bool = False,
        actor: str = "user",
    ) -> dict[str, Any]:
        """Registra evidencia verificable de desempeño sobre una competencia."""
        note = self.indexer.get_note(competency_id)
        if note is None:
            raise FileNotFoundError(f"Competencia no encontrada: '{competency_id}'.")
        ev_clean = str(evidence or "").strip()
        if not ev_clean:
            raise ValueError("Se requiere una evidencia verificable concreta (ejercicio, demostración o evaluación).")
        _, raw, rev = self.vault_io.read_text(note["rel_path"])
        meta, body = parse_markdown_note(raw)
        ev_list = list(meta.get("evidence") or [])
        if ev_clean not in ev_list:
            ev_list.append(ev_clean)
        meta["evidence"] = ev_list
        if evaluation:
            evals = list(meta.get("evaluations") or [])
            evals.append(f"{today_iso()}: {evaluation.strip()}")
            meta["evaluations"] = evals
        meta["review_date"] = today_iso()
        meta["updated"] = today_iso()
        if validate_if_reviewed:
            meta["status"] = "validated"
            meta["validated"] = True
        elif str(meta.get("status") or "pending").lower() == "pending":
            meta["status"] = "in-progress"
        errs = validate_note_metadata(meta, rel_path=note["rel_path"])
        if errs:
            raise ValueError("; ".join(errs))
        body = body.rstrip() + f"\n\n- Evidencia ({today_iso()}): {ev_clean}\n"
        res = self.vault_io.write_text_atomic(
            note["rel_path"],
            dump_markdown_note(meta, body),
            expected_revision=rev,
            actor=actor,
            provenance=f"competency-evidence:{actor}",
            note_id=note["note_id"],
            operation="record_competency_evidence",
        )
        self.indexer.sync_incremental()
        return {**res, "competency_id": note["note_id"], "status": meta["status"], "validated": bool(meta.get("validated", False))}
