"""Registro estructurado de sesiones de trabajo y memoria automática controlada (Sección 13).

Distingue explícitamente tres procedencias de conocimiento:
1. `user_stated`: afirmaciones, hipótesis y decisiones expresadas por Juan.
2. `seraph_generated`: deducciones, resúmenes o propuestas generadas por SERAPH (marcadas para revisión).
3. `verified_source`: conocimiento respaldado por fuentes verificables (DOI, libros, derivaciones revisadas).

No almacena conversaciones triviales indiscriminadamente; respeta la política configurable
(`manual_confirm` | `auto_relevant` | `off`).
"""
from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

from .indexer import ArchiveIndexer
from .schema import dump_markdown_note, generate_persistent_id, today_iso
from .vault_io import SafeVaultIO


class SessionMemoryManager:
    VALID_POLICIES = ("manual_confirm", "auto_relevant", "off")

    def __init__(self, vault_io: SafeVaultIO, indexer: ArchiveIndexer):
        self.vault_io = vault_io
        self.indexer = indexer
        self.policy_path = vault_io.state_dir / "session_policy.json"

    def get_policy(self) -> dict[str, Any]:
        default = {
            "auto_record_mode": "auto_relevant",
            "require_confirmation_for_research_changes": True,
            "require_confirmation_for_competency_validation": True,
            "min_substantive_items": 1,
        }
        if not self.policy_path.is_file():
            return default
        try:
            loaded = json.loads(self.policy_path.read_text(encoding="utf-8"))
            if isinstance(loaded, dict):
                default.update(loaded)
        except Exception:
            pass
        return default

    def update_policy(self, patch: dict[str, Any]) -> dict[str, Any]:
        cur = self.get_policy()
        if "auto_record_mode" in patch:
            mode = str(patch["auto_record_mode"]).strip().lower()
            if mode not in self.VALID_POLICIES:
                raise ValueError(f"Modo no válido: '{mode}'. Usa: {', '.join(self.VALID_POLICIES)}.")
            cur["auto_record_mode"] = mode
        for bkey in ("require_confirmation_for_research_changes", "require_confirmation_for_competency_validation"):
            if bkey in patch:
                cur[bkey] = bool(patch[bkey])
        if "min_substantive_items" in patch:
            cur["min_substantive_items"] = max(1, min(10, int(patch["min_substantive_items"])))
        self.policy_path.write_text(json.dumps(cur, ensure_ascii=False, indent=2), encoding="utf-8")
        return cur

    def record_session(
        self,
        session_data: dict[str, Any],
        *,
        actor: str = "seraph",
        confirmed: bool = False,
        idempotency_key: str | None = None,
    ) -> dict[str, Any]:
        """Crea una nota estructurada de sesión en `09_Cognitive Memory/Study Sessions/`."""
        policy = self.get_policy()
        mode = policy["auto_record_mode"]
        if mode == "off" and not confirmed:
            return {"ok": False, "status": "skipped_policy_off", "message": "El registro automático de sesiones está desactivado."}

        topic = str(session_data.get("topic") or session_data.get("title") or "").strip()
        if not topic:
            raise ValueError("La sesión requiere un tema (`topic`).")

        summary = str(session_data.get("summary") or "").strip()
        concepts = list(session_data.get("concepts") or [])
        equations = list(session_data.get("equations") or [])
        deductions = list(session_data.get("deductions") or [])
        decisions = list(session_data.get("decisions") or [])
        hypotheses = list(session_data.get("hypotheses") or [])
        open_problems = list(session_data.get("open_problems") or [])
        evidence = list(session_data.get("evidence") or [])
        tasks = list(session_data.get("tasks") or [])
        related_projects = list(session_data.get("related_projects") or [])
        if session_data.get("project") and session_data["project"] not in related_projects:
            related_projects.insert(0, str(session_data["project"]))

        # Procedencia diferenciada (Sección 13)
        user_stated = list(session_data.get("user_stated") or [])
        seraph_generated = list(session_data.get("seraph_generated") or [])
        verified_sources = list(session_data.get("verified_sources") or session_data.get("references") or [])

        substantive_count = sum(
            1
            for bucket in (concepts, equations, deductions, decisions, hypotheses, open_problems, evidence, tasks)
            if len(bucket) > 0
        )
        if not confirmed and mode == "manual_confirm":
            return {
                "ok": False,
                "status": "confirmation_required",
                "message": f"Confirmación requerida para registrar la sesión «{topic}».",
                "preview": {"topic": topic, "substantive_categories": substantive_count},
            }
        if not confirmed and substantive_count < int(policy.get("min_substantive_items", 1)) and len(summary) < 40:
            return {
                "ok": False,
                "status": "skipped_trivial",
                "message": "Sesión omitida por no contener contenido científico, deducciones ni decisiones relevantes.",
            }

        sid = str(session_data.get("id") or generate_persistent_id("study-session")).strip()
        now_d = today_iso()
        domain = str(session_data.get("domain") or "cognitive-memory").strip().lower()
        proj_primary = str(related_projects[0]) if related_projects else ""

        rels = [
            {
                "target": rp,
                "relation": "related_to",
                "justification": "Investigación vinculada en sesión de estudio",
                "provenance": f"session:{actor}",
                "ai_proposed": actor == "seraph",
                "verified": confirmed or actor != "seraph",
                "created": now_d,
            }
            for rp in related_projects
        ]

        meta: dict[str, Any] = {
            "title": f"{now_d} — {topic}",
            "id": sid,
            "type": "study-session",
            "domain": domain,
            "project": proj_primary or None,
            "status": "in-review" if (actor == "seraph" and not confirmed) else "active",
            "epistemic_status": "deduction" if deductions else ("hypothesis" if hypotheses else "unclassified"),
            "ai_generated": actor == "seraph",
            "validated": False,
            "evidence": evidence,
            "references": verified_sources,
            "relations": rels,
            "provenance": str(session_data.get("provenance") or f"Sesión registrada por {actor}"),
            "created": now_d,
            "updated": now_d,
        }

        def _bullets(items: list[Any], empty_msg: str) -> str:
            if not items:
                return empty_msg
            return "\n".join(f"- {str(x).strip()}" for x in items if str(x).strip())

        task_lines = "\n".join(f"- [ ] {str(t).strip()}" for t in tasks if str(t).strip()) or "- Sin tareas pendientes registradas."
        eq_lines = "\n".join(f"$$\n{str(e).strip()}\n$$" for e in equations if str(e).strip()) or "Sin ecuaciones registradas en esta sesión."

        body = (
            f"# {topic}\n\n"
            f"## Resumen\n\n{summary or 'Sesión de trabajo científico registrada desde SERAPH.'}\n\n"
            f"## Conceptos abordados\n\n{_bullets(concepts, 'Sin conceptos listados.')}\n\n"
            f"## Ecuaciones\n\n{eq_lines}\n\n"
            f"## Deducciones\n\n{_bullets(deductions, 'Sin deducciones formales registradas.')}\n\n"
            f"## Decisiones e hipótesis\n\n"
            f"**Decisiones:**\n{_bullets(decisions, '- Ninguna.')}\n\n"
            f"**Hipótesis:**\n{_bullets(hypotheses, '- Ninguna.')}\n\n"
            f"## Problemas pendientes\n\n{_bullets(open_problems, '- Sin problemas abiertos registrados.')}\n\n"
            f"## Tareas generadas\n\n{task_lines}\n\n"
            f"## Procedencia y separación epistémica\n\n"
            f"### Expresado por el usuario\n{_bullets(user_stated, '- (Sin citas explícitas separadas)')}\n\n"
            f"### Generado por SERAPH (sujeto a revisión)\n{_bullets(seraph_generated, '- (Ninguna síntesis no revisada)')}\n\n"
            f"### Fuentes verificables\n{_bullets(verified_sources, '- Pendiente de añadir referencias externas o DOI.')}\n"
        )

        safe_topic = re.sub(r'[<>:"/\\|?*]+', "-", topic).strip(" .")[:64] or sid
        rel_path = f"09_Cognitive Memory/Study Sessions/{now_d} {safe_topic}.md"
        # Evitar colisión si se registran dos sesiones sobre el mismo tema el mismo día
        _, full = self.vault_io.resolve_safe_path(rel_path)
        if full.exists():
            rel_path = f"09_Cognitive Memory/Study Sessions/{now_d} {safe_topic} ({sid[-4:]}).md"

        res = self.vault_io.write_text_atomic(
            rel_path,
            dump_markdown_note(meta, body),
            idempotency_key=idempotency_key,
            actor=actor,
            provenance=meta["provenance"],
            note_id=sid,
            operation="record_session",
        )
        self.indexer.sync_incremental()
        return {
            **res,
            "session_id": sid,
            "title": meta["title"],
            "related_projects": related_projects,
        }
