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

    # ------------------------------------------------------------------
    # Captura automática controlada desde turnos conversacionales (Sección 13)
    # ------------------------------------------------------------------
    _TRIVIAL_RE = re.compile(
        r"^[\s¡¿]*(?:hola|buen[oa]s\s+(?:d[ií]as|tardes|noches)|ok(?:ey|ay)?|vale|listo|gracias|muchas\s+gracias|perfecto|entendido|claro|s[ií]|no|chao|hasta\s+luego|c[oó]mo\s+est[aá]s)[\s!?.]*$",
        re.I,
    )
    _SUBSTANTIVE_HINT_RE = re.compile(
        r"\b(campo\s*phi|campo\s*φ|hamiltonian[oa]|lagrangian[oa]|tensor|curvatura|ecuaci[oó]n|teorema|hip[oó]tesis|demostraci[oó]n|contradicci[oó]n|derivada|integral|diferencial|gravedad|relatividad|m[ée]trica|experimento|proyecto|investigaci[oó]n|competencia|simpy|sympy|numpy)\b|[=∇∂∫λΦφ]",
        re.I,
    )
    _EQ_EXTRACT_RE = re.compile(r"\$\$(.+?)\$\$|`([^`\n]{3,90}=[^`\n]{1,90})`", re.S)

    @property
    def pending_path(self) -> Path:
        return self.vault_io.state_dir / "pending_sessions.json"

    def is_trivial_turn(self, user_text: str, assistant_text: str = "", *, concepts: list[str] | None = None) -> bool:
        u = (user_text or "").strip()
        if not u:
            return True
        if self._TRIVIAL_RE.fullmatch(u):
            return True
        if concepts:
            return False
        combined = f"{u}\n{assistant_text or ''}"
        if self._SUBSTANTIVE_HINT_RE.search(combined):
            return len(u) < 12
        return len(u) < 60

    def list_pending_confirmations(self) -> list[dict[str, Any]]:
        if not self.pending_path.is_file():
            return []
        try:
            data = json.loads(self.pending_path.read_text(encoding="utf-8"))
            return list(data) if isinstance(data, list) else []
        except Exception:
            return []

    def confirm_pending_session(self, pending_id: str) -> dict[str, Any]:
        pending = self.list_pending_confirmations()
        target = next((p for p in pending if p.get("pending_id") == pending_id), None)
        if not target:
            raise KeyError(f"Propuesta de sesión no encontrada: '{pending_id}'.")
        res = self.record_session(target["session_data"], actor="seraph", confirmed=True)
        rest = [p for p in pending if p.get("pending_id") != pending_id]
        self.pending_path.write_text(json.dumps(rest, ensure_ascii=False, indent=2), encoding="utf-8")
        return res

    def maybe_capture_turn(
        self,
        user_text: str,
        assistant_text: str,
        *,
        conversation_id: str = "",
        topic: str = "",
        project: str = "",
        concepts: list[str] | None = None,
    ) -> dict[str, Any]:
        """Evalúa un turno de SERAPH y registra/encola sesión solo si es relevante y según política."""
        policy = self.get_policy()
        mode = policy["auto_record_mode"]
        if mode == "off":
            return {"ok": False, "status": "skipped_policy_off"}
        if self.is_trivial_turn(user_text, assistant_text, concepts=concepts):
            return {"ok": False, "status": "skipped_trivial"}

        now_d = today_iso()
        clean_concepts = [str(c).strip() for c in (concepts or []) if str(c).strip()][:8]
        eq_matches = []
        for m in self._EQ_EXTRACT_RE.finditer(assistant_text or ""):
            eq = (m.group(1) or m.group(2) or "").strip()
            if eq and eq not in eq_matches:
                eq_matches.append(eq)
            if len(eq_matches) >= 4:
                break

        inferred_project = project
        if not inferred_project and re.search(r"\b(campo\s*phi|campo\s*φ|project[-_\s]?phi)\b", f"{user_text}\n{assistant_text}", re.I):
            inferred_project = "project-phi"

        session_topic = (topic or "").strip() or (user_text.strip()[:56].rstrip(" .?!") or "Sesión científica")
        conv_tag = re.sub(r"[^a-z0-9]+", "", (conversation_id or "default").lower())[-6:] or "ses"
        stable_id = f"study-{now_d.replace('-', '')}-{conv_tag}"

        existing = self.indexer.get_note(stable_id)
        if existing and existing.get("rel_path"):
            norm_rel, prev_text, prev_rev = self.vault_io.read_text(existing["rel_path"])
            append_block = (
                f"\n\n### Actualización conversacional ({now_d})\n\n"
                f"**Expresado por el usuario (`user_stated`):**\n- {user_text.strip()[:600]}\n\n"
                f"**Síntesis generada por SERAPH (`seraph_generated`, sujeta a revisión):**\n- {(assistant_text or '').strip()[:700]}\n"
            )
            res = self.vault_io.write_text_atomic(
                norm_rel,
                prev_text.rstrip() + append_block + "\n",
                expected_revision=prev_rev,
                actor="seraph",
                provenance="session:auto_append",
                note_id=stable_id,
                operation="append_session",
            )
            self.indexer.sync_incremental()
            return {**res, "session_id": stable_id, "mode": mode, "appended": True}

        session_data: dict[str, Any] = {
            "id": stable_id,
            "topic": session_topic,
            "domain": "physics" if "phi" in inferred_project or re.search(r"f[ií]sica|gravedad|hamilton", f"{topic} {user_text}", re.I) else "cognitive-memory",
            "project": inferred_project,
            "summary": (assistant_text or "").strip()[:500],
            "concepts": clean_concepts,
            "equations": eq_matches,
            "user_stated": [user_text.strip()[:600]],
            "seraph_generated": [(assistant_text or "").strip()[:700]] if (assistant_text or "").strip() else [],
            "verified_sources": [],
            "provenance": "Captura automática controlada (sujeta a revisión del usuario)",
        }

        if mode == "manual_confirm":
            pending = self.list_pending_confirmations()
            pid = f"pend-{stable_id}"
            pending = [p for p in pending if p.get("pending_id") != pid]
            pending.append({"pending_id": pid, "created": now_d, "session_data": session_data})
            self.pending_path.write_text(json.dumps(pending[-20:], ensure_ascii=False, indent=2), encoding="utf-8")
            return {
                "ok": False,
                "status": "confirmation_required",
                "pending_id": pid,
                "message": f"Sesión «{session_topic}» pendiente de confirmación manual.",
            }

        return self.record_session(session_data, actor="seraph", confirmed=False, idempotency_key=f"auto-{stable_id}")
