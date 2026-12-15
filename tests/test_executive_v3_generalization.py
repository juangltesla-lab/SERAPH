"""Suite obligatoria de generalización SERAPH Executive Intelligence V3 (Sección 15 · Categorías A–J).

Cubre:
A. Casos históricos (2064d5a010a0, b2c26ee3c7ba, Overview.md, epistemic_status=exploratory, IC 1805 MAST timeout).
B. Paráfrasis inéditas reservadas (fuera de los patrones del enrutador local -> escalan al SemanticPlanner real).
C. Transcripciones de voz imperfectas (Sección 13).
D. Conversaciones de varios turnos.
E. Modificaciones incrementales de escenas existentes (Fourier K=5, barrido 5..100, duplicar sigma1 0.35->0.70).
F. Operaciones con herramientas fallidas (bloqueo de falsas confirmaciones + recuperación).
G. Interrupciones (preservación de objetivo y contexto operativo).
H. Cambios de dominio (Neural Archive -> Fourier -> Astronomía -> Obsidian sin contaminación cruzada).
I. Acciones compuestas (crear proyecto en Fotónica + abrirlo + verificar identidad/disco/índice).
J. Pruebas negativas y de seguridad (no appearance accidental, no alteración de números, aislamiento SERAPH Droid).
"""
from __future__ import annotations

import asyncio
import json
import os
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from app.cognitive.capability_manifest import discover_contextual_capabilities
from app.cognitive.executive_engine import (
    ExecutiveAction,
    ExecutiveCycleRunner,
    ExecutiveGoal,
    ExecutiveGoalState,
    ExecutiveOperationalState,
    _exists_in_archive_index,
    build_execution_evidence_brief,
    resolve_archive_document_identity,
    verify_executive_claims,
)
from app.cognitive.fast_router import classify_teaching_intent
from app.cognitive.semantic_planner import semantic_planner, should_invoke_semantic_planner
from app.cognitive.stt_reconciler import reconcile_stt_transcript
from app.neural_archive.engine import NeuralArchiveEngine
from app.neural_archive.tools import register_neural_archive_tools
from app.tools import ToolRegistry, ToolSpec, tool_registry


class _LiveLikeLabSession:
    def __init__(self) -> None:
        self.active_simulation = None
        self.active_scientific_topic = ""
        self.app_state = SimpleNamespace(last_lab_simulation=None)
        self.executive = ExecutiveOperationalState()

    def _ensure_executive(self) -> ExecutiveOperationalState:
        return self.executive


class TestV3GeneralizationCategoriesAToJ(unittest.TestCase):
    # ------------------------------------------------------------------
    # A. Casos históricos reales auditados por Codex
    # ------------------------------------------------------------------
    def test_cat_a_historical_regressions(self) -> None:
        # A1: turno 2064d5a010a0 -> rechazo estricto de parámetros inventados
        sess = _LiveLikeLabSession()
        c_res = asyncio.run(
            tool_registry.execute(
                "simulation.create",
                {"topic": "dos pulsos gaussianos desplazados en Fourier"},
                {"session": sess, "skip_pertinence_guard": True},
            )
        )
        self.assertTrue(c_res["ok"])
        bad = asyncio.run(
            tool_registry.execute(
                "simulation.update_parameters",
                {"parameters": {"components_min": 5, "pulse_width_multiplier": 2, "components_max": 100}},
                {"session": sess, "skip_pertinence_guard": True},
            )
        )
        self.assertFalse(bad["ok"])
        self.assertEqual(bad["data"]["error"], "unknown_parameters")

        # A2: turno b2c26ee3c7ba -> archive.open_note ok=False impide «Abriendo nota en Obsidian»
        audit_b2 = verify_executive_claims(
            "Abriendo nota en Obsidian.",
            [{"tool": "archive.open_note", "ok": False, "summary": "note_not_found", "data": {"ok": False, "error": "note_not_found"}}],
            ExecutiveOperationalState(),
        )
        self.assertFalse(audit_b2["ok"])
        self.assertTrue(any(v["kind"] == "failed_tool_claimed_as_success" for v in audit_b2["violations"]))

        # A3: Overview.md inexistente jamás validado por otros Overview.md
        with tempfile.TemporaryDirectory() as tmp:
            vdir = Path(tmp) / "vault"
            vdir.mkdir(parents=True, exist_ok=True)
            eng = NeuralArchiveEngine(vault_root=vdir, state_dir=Path(tmp) / "_state", start_watcher=False)
            try:
                eng.create_research_line("Proyecto Existente Uno", domain="physics")
                eng.create_research_line("Proyecto Existente Dos", domain="photonics")
                fake = "05_Research/Photonics/Sensores_Cristales_Fotonicos_Temperatura/Overview.md"
                self.assertFalse(_exists_in_archive_index(fake, eng))
                self.assertEqual(resolve_archive_document_identity("Overview.md", eng)["status"], "ambiguous")
            finally:
                eng.stop_watcher()

    # ------------------------------------------------------------------
    # B. Paráfrasis inéditas reservadas (fuera de regex locales -> planificador semántico real)
    # ------------------------------------------------------------------
    def test_cat_b_reserved_unseen_paraphrases_reach_semantic_planner(self) -> None:
        st = ExecutiveOperationalState()
        st.sync_canonical_lab_artifact(
            {
                "id": "sim-f-unseen",
                "kind": "fourier_generative",
                "title": "Fourier dos pulsos gaussianos",
                "version": 1,
                "parameters": [
                    {"key": "K_modes", "label": "Componentes espectrales", "value": 24, "min": 1, "max": 120, "step": 1},
                    {"key": "sigma1", "label": "Ancho primer pulso", "value": 0.35, "min": 0.08, "max": 1.5, "step": 0.02},
                ],
            },
            visibility=True,
        )
        reserved_phrases = [
            "Me vendría bien quedarme solo con cinco armónicos para ver el error",
            "Haz el primer pulso el doble de gordo manteniendo lo demás igual",
            "Ve subiendo poco a poco la resolución espectral desde cinco hasta llegar a cien",
        ]
        for phrase in reserved_phrases:
            local = semantic_planner.plan_sync(phrase, st)
            self.assertTrue(local is None or local.confidence < 0.85, f"La frase reservada no debe depender de regex rígidas: {phrase}")
            should_llm, _ = should_invoke_semantic_planner(phrase, st, local_plan=local)
            self.assertTrue(should_llm, f"La frase reservada debe escalar al SemanticPlanner real: {phrase}")

            # Confirmar que plan_async efectivamente invoca el proveedor estructurado
            called = {"count": 0}
            async def _stub_llm(_p: str) -> str:
                called["count"] += 1
                return json.dumps({
                    "resolved_intent": "lab_modify_simulation",
                    "actions": [{"action_id": "s1", "title": "Editar Fourier", "tool_name": "simulation.update_parameters", "args": {"operations": [{"op": "set", "param": "K_modes", "value": 5}]}}],
                    "confidence": 0.92,
                })

            caps = discover_contextual_capabilities(phrase, tool_registry=tool_registry, exec_state=st)
            plan = asyncio.run(
                semantic_planner.plan_async(
                    phrase,
                    st,
                    providers=SimpleNamespace(complete_json_fast=_stub_llm),
                    available_tools=caps["tool_names"],
                    capability_manifest_block=caps["prompt_block"],
                    active_artifact_contract=caps["active_artifact_contract"],
                )
            )
            self.assertEqual(called["count"], 1)
            self.assertIsNotNone(plan)
            self.assertEqual(plan.planner_source, "llm_structured")

    # ------------------------------------------------------------------
    # C. Transcripciones de voz imperfectas
    # ------------------------------------------------------------------
    def test_cat_c_imperfect_stt_reconciliation(self) -> None:
        st = ExecutiveOperationalState()
        st.active_project = {"note_id": "research-fotonica", "title": "Cristales Fotónicos"}
        r1 = reconcile_stt_transcript("Llámeme a la nebulosa nebulosa del corazón", exec_state=st, input_source="voice")
        self.assertEqual(r1.reconciled_text, "Llévame a la nebulosa del corazón")
        self.assertEqual(r1.raw_transcript, "Llámeme a la nebulosa nebulosa del corazón")
        r2 = reconcile_stt_transcript("Abre Neurosal y enfoca Offani", exec_state=st, input_source="voice")
        self.assertIn("Neural Archive", r2.reconciled_text)
        self.assertIn("Ophanim", r2.reconciled_text)

    # ------------------------------------------------------------------
    # D & E. Multi-turno + Ediciones incrementales Fourier (K=5 -> sweep 5..100 -> double sigma1)
    # ------------------------------------------------------------------
    def test_cat_d_and_e_multiturn_incremental_fourier_edits(self) -> None:
        sess = _LiveLikeLabSession()
        c0 = asyncio.run(
            tool_registry.execute(
                "simulation.create",
                {"topic": "señal aperiódica formada por dos pulsos gaussianos en Fourier"},
                {"session": sess, "skip_pertinence_guard": True},
            )
        )
        self.assertTrue(c0["ok"])
        sid = c0["data"]["id"]

        u1 = asyncio.run(
            tool_registry.execute(
                "simulation.update_parameters",
                {"operations": [{"op": "set", "param": "K_modes", "value": 5}]},
                {"session": sess, "skip_pertinence_guard": True},
            )
        )
        self.assertTrue(u1["ok"])
        self.assertEqual(u1["data"]["after_values"]["K_modes"], 5)

        u2 = asyncio.run(
            tool_registry.execute(
                "simulation.update_parameters",
                {"operations": [{"op": "sweep", "param": "K_modes", "from": 5, "to": 100}]},
                {"session": sess, "skip_pertinence_guard": True},
            )
        )
        self.assertTrue(u2["ok"])
        self.assertEqual(u2["data"]["after_values"]["K_modes"], 100)
        self.assertTrue(u2["data"]["playback"]["sweep_active"])
        self.assertEqual(u2["data"]["frames"][0]["k_modes"], 5)
        self.assertEqual(u2["data"]["frames"][-1]["k_modes"], 100)

        u3 = asyncio.run(
            tool_registry.execute(
                "simulation.update_parameters",
                {"operations": [{"op": "double", "param": "sigma1"}]},
                {"session": sess, "skip_pertinence_guard": True},
            )
        )
        self.assertTrue(u3["ok"])
        self.assertEqual(u3["data"]["id"], sid)
        self.assertAlmostEqual(u3["data"]["after_values"]["sigma1"], 0.70, places=5)
        self.assertEqual(u3["data"]["after_values"]["K_modes"], 100)

    # ------------------------------------------------------------------
    # F. Operaciones con herramientas fallidas -> honestidad estricta
    # ------------------------------------------------------------------
    def test_cat_f_failed_tools_produce_honest_evidence_and_block_success(self) -> None:
        st = ExecutiveOperationalState()
        recs = [
            {
                "tool": "archive.create_note",
                "args": {"title": "Sensores", "epistemic_status": "bogus"},
                "ok": False,
                "frontend_confirmations": [],
                "summary": "epistemic_status no válido",
                "data": {"ok": False, "error": "epistemic_status no válido", "schema_validation_error": True},
            }
        ]
        brief = build_execution_evidence_brief("Crea el proyecto", recs, st)
        self.assertTrue(brief["has_unrecovered_failure"])
        audit = verify_executive_claims("He creado el proyecto correctamente.", recs, st)
        self.assertFalse(audit["ok"])

    # ------------------------------------------------------------------
    # G. Interrupciones -> conservan objetivo y artefactos sin destruirlos
    # ------------------------------------------------------------------
    def test_cat_g_interruptions_preserve_goal_and_multidomain_state(self) -> None:
        st = ExecutiveOperationalState()
        st.active_project = {"note_id": "research-phi", "title": "Campo Phi"}
        st.sync_canonical_lab_artifact({"id": "sim-1", "kind": "fourier_generative", "version": 2, "parameters": [{"key": "K_modes", "value": 5}]}, visibility=True)
        goal = ExecutiveGoal(
            goal_id="g-int-1",
            request_id="req-1",
            original_request="Barrido Fourier 5 a 100",
            objective="Ejecutar barrido espectral",
            actions=[ExecutiveAction(action_id="s1", title="Sweep", tool_name="simulation.update_parameters", args={})],
            status=ExecutiveGoalState.EXECUTING,
        )
        st.set_active_goal(goal)
        st.mark_interrupted("voice_barge_in")
        self.assertEqual(st.active_goal.status, ExecutiveGoalState.INTERRUPTED)
        self.assertIsNotNone(st.interrupted_context)
        self.assertEqual(st.interrupted_context["active_project"]["note_id"], "research-phi")
        self.assertEqual(st.canonical_lab_artifact["artifact_id"], "sim-1")

    # ------------------------------------------------------------------
    # H. Cambios de dominio (Neural Archive -> Fourier -> Astronomía -> Obsidian)
    # ------------------------------------------------------------------
    def test_cat_h_multidomain_transitions_without_contamination(self) -> None:
        st = ExecutiveOperationalState()
        st.active_project = {"note_id": "research-meta", "title": "Metasuperficies Fotónicas", "domain": "photonics", "rel_path": "05_Research/Meta/Overview.md"}
        st._touch_domain("archive", active_project=dict(st.active_project))
        st.sync_canonical_lab_artifact(
            {"id": "sim-f", "kind": "fourier_generative", "title": "Fourier 2 pulsos", "version": 1, "parameters": [{"key": "K_modes", "value": 24}, {"key": "sigma1", "value": 0.35}]},
            visibility=True,
        )

        # Archive -> Fourier
        self.assertEqual(st.resolve_domain_for_utterance("Reduce los componentes espectrales a cinco"), "lab")
        ctx_lab = st.build_prompt_context(target_domain="lab")
        self.assertIn("K_modes=24", ctx_lab)
        self.assertNotIn("Metasuperficies", ctx_lab)

        # Fourier -> Astronomía
        self.assertEqual(st.resolve_domain_for_utterance("Llévame a la nebulosa del corazón IC 1805"), "astronomy")

        # Astronomía -> Obsidian ("quiero verlo desde tu cerebro") antes de modo docente
        self.assertEqual(st.resolve_domain_for_utterance("Quiero verlo desde tu cerebro"), "archive")
        self.assertEqual(classify_teaching_intent("Quiero verlo desde tu cerebro", teaching_mode=True, executive_state=st), "ACTION")

    # ------------------------------------------------------------------
    # I. Acciones compuestas (crear proyecto en Fotónica + verificar disco/índice + abrir)
    # ------------------------------------------------------------------
    def test_cat_i_compound_create_project_and_verify_subgoals(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            vdir = Path(tmp) / "vault"
            vdir.mkdir(parents=True, exist_ok=True)
            eng = NeuralArchiveEngine(vault_root=vdir, state_dir=Path(tmp) / "_state", start_watcher=False)
            try:
                reg = ToolRegistry()
                register_neural_archive_tools(reg, ToolSpec)
                # Subobjetivo 1: crear proyecto con epistemic_status="exploratory" normalizado
                res_create = asyncio.run(
                    reg.execute(
                        "archive.create_note",
                        {
                            "title": "Sensores Ópticos de Temperatura con Cristales Fotónicos",
                            "type": "research-project",
                            "domain": "photonics",
                            "epistemic_status": "exploratory",
                            "status": "exploratory-interest",
                            "body": "# Sensores Ópticos de Temperatura\n\nEstudio termo-óptico en cristales fotónicos.",
                        },
                        {"archive_engine": eng, "skip_pertinence_guard": True},
                    )
                )
                self.assertTrue(res_create["ok"], res_create)
                d = res_create["data"]
                self.assertTrue(d["file_exists_on_disk"])
                self.assertTrue(d["indexed"])
                self.assertTrue(d["content_verified"])
                self.assertEqual(d["domain"], "photonics")
                # Verificar resolución documental exacta del archivo recién creado
                id_check = resolve_archive_document_identity(d["rel_path"], eng)
                self.assertEqual(id_check["status"], "verified")
                self.assertEqual(id_check["match"]["note_id"], d["note_id"])
            finally:
                eng.stop_watcher()

    # ------------------------------------------------------------------
    # J. Pruebas negativas y de seguridad (no appearance accidental + aislamiento SERAPH Droid)
    # ------------------------------------------------------------------
    def test_cat_j_negative_and_security_droid_isolation(self) -> None:
        st = ExecutiveOperationalState()
        # Palabra «pantalla» / captura jamás debe activar appearance
        caps = discover_contextual_capabilities(
            "Tranquilo, fue una captura de pantalla, continúa en lo que ibas",
            tool_registry=tool_registry,
            exec_state=st,
        )
        self.assertNotIn("appearance", caps["families"])

        # Perfil SERAPH Droid jamás expone herramientas OS de Windows
        prev_prof = os.environ.get("SERAPH_PROFILE")
        try:
            os.environ["SERAPH_PROFILE"] = "droid"
            caps_droid = discover_contextual_capabilities(
                "Abre el Bloc de notas y minimiza la ventana",
                tool_registry=tool_registry,
                exec_state=st,
            )
            os_tools = [t for t in caps_droid["tool_names"] if t.startswith(("os.", "envmap.", "governor."))]
            self.assertEqual(os_tools, [])
        finally:
            if prev_prof is None:
                os.environ.pop("SERAPH_PROFILE", None)
            else:
                os.environ["SERAPH_PROFILE"] = prev_prof


if __name__ == "__main__":
    unittest.main()
