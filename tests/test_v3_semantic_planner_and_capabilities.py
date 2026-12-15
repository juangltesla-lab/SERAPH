"""Pruebas V3 Commit 2 (Secciones 2, 3 y 9):
- Conexión efectiva de SemanticPlanner.plan_async() en Session.respond().
- Manifiesto de capacidades y descubrimiento contextual sin palabras literales.
- Memoria operativa multidominio sin contaminación cruzada (Archive -> Lab -> Astro -> Obsidian).
- Trazabilidad estructurada de 10 campos (sin razonamiento privado).
"""
from __future__ import annotations

import asyncio
import json
import unittest
from types import SimpleNamespace
from unittest.mock import patch

from app.cognitive.capability_manifest import (
    discover_contextual_capabilities,
    extract_active_artifact_parameter_contract,
)
from app.cognitive.executive_engine import ExecutiveOperationalState
from app.cognitive.fast_router import classify_teaching_intent
from app.cognitive.semantic_planner import (
    SemanticExecutivePlan,
    semantic_planner,
    should_invoke_semantic_planner,
)
from app.tools import tool_registry


class TestV3CapabilityDiscoveryAndMultidomain(unittest.TestCase):
    def _make_state_with_fourier_and_metasurfaces(self) -> ExecutiveOperationalState:
        st = ExecutiveOperationalState()
        # 1) Dominio archive: proyecto de metasuperficies activo
        st.active_project = {
            "note_id": "research-metasuperficies-fotonicas",
            "title": "Investigación: Metasuperficies Fotónicas",
            "domain": "photonics",
            "rel_path": "05_Research/Metasuperficies/Overview.md",
            "provenance": "verified",
        }
        st._touch_domain("archive", active_project=dict(st.active_project))
        # 2) Dominio lab: simulación Fourier activa con controles reales
        st.sync_simulation(
            "sim-fourier-01",
            revision=1,
            title="Análisis de Fourier: Dos pulsos gaussianos",
            params={"K_modes": 24, "sigma1": 0.35, "sigma2": 0.45, "t1": -1.5, "t2": 1.5},
            rendered=True,
            visible=True,
            discipline="physics",
            kind="fourier_generative",
            spec={
                "controls": [
                    {"key": "K_modes", "label": "Componentes espectrales K", "value": 24, "min": 1, "max": 120, "step": 1, "unit": "modos"},
                    {"key": "sigma1", "label": "Ancho primer pulso σ₁", "value": 0.35, "min": 0.05, "max": 2.0, "step": 0.05, "unit": "s"},
                    {"key": "sigma2", "label": "Ancho segundo pulso σ₂", "value": 0.45, "min": 0.05, "max": 2.0, "step": 0.05, "unit": "s"},
                ]
            },
        )
        return st

    def test_capability_discovery_finds_simulation_without_literal_keywords_and_injects_contract(self) -> None:
        st = self._make_state_with_fourier_and_metasurfaces()
        # Solicitud SIN palabras «laboratorio», «simulación» ni «ejecutar»
        res = discover_contextual_capabilities(
            "Reduce el número de componentes espectrales a cinco",
            tool_registry=tool_registry,
            exec_state=st,
        )
        self.assertIn("simulation", res["families"])
        self.assertNotIn("appearance", res["families"])
        self.assertIn("simulation.update_parameters", res["tool_names"])

        contract = res["active_artifact_contract"]
        self.assertIsNotNone(contract)
        self.assertIn("K_modes", contract["valid_keys"])
        self.assertIn("sigma1", contract["valid_keys"])

        # Declaración de simulation__update_parameters debe incluir las claves reales del artefacto activo
        upd_decl = next(d for d in res["declarations"] if d["name"] == "simulation__update_parameters")
        self.assertIn("K_modes=24", upd_decl["description"])
        self.assertIn("sigma1=0.35", upd_decl["description"])
        self.assertIn("operations", upd_decl["parameters"]["properties"])

        # Nunca vuelca todo el catálogo (debe ser un subconjunto acotado)
        self.assertLess(len(res["declarations"]), len(tool_registry.gemini_declarations()))

    def test_multidomain_context_isolates_fourier_from_metasurfaces_and_prioritizes_brain_over_teaching(self) -> None:
        st = self._make_state_with_fourier_and_metasurfaces()

        # Fourier edit -> dominio `lab`, contexto SIN arrastrar metasuperficies
        dom_lab = st.resolve_domain_for_utterance("Duplica el ancho del primer pulso")
        self.assertEqual(dom_lab, "lab")
        ctx_lab = st.build_prompt_context(target_domain=dom_lab)
        self.assertIn("K_modes=24", ctx_lab)
        self.assertIn("sigma1=0.35", ctx_lab)
        self.assertNotIn("Metasuperficies", ctx_lab)

        # "quiero verlo desde tu cerebro" -> dominio `archive` y clasificación ACTION incluso en modo docente
        dom_arch = st.resolve_domain_for_utterance("Quiero verlo desde tu cerebro")
        self.assertEqual(dom_arch, "archive")
        intent_teach = classify_teaching_intent(
            "Quiero verlo desde tu cerebro",
            teaching_mode=True,
            executive_state=st,
        )
        self.assertEqual(intent_teach, "ACTION")

        # Cambio a astronomía -> dominio `astronomy`
        dom_astro = st.resolve_domain_for_utterance("Llévame a IC 1805 en el observatorio")
        self.assertEqual(dom_astro, "astronomy")

    def test_selective_semantic_planner_gating_avoids_calls_on_greetings_and_activates_on_unseen_edits(self) -> None:
        st = self._make_state_with_fourier_and_metasurfaces()

        inv_hi, reason_hi = should_invoke_semantic_planner("Hola SERAPH", st)
        self.assertFalse(inv_hi)
        self.assertEqual(reason_hi, "trivial_greeting_or_ack")

        inv_q, reason_q = should_invoke_semantic_planner("¿Qué es la curvatura de Ricci?", st)
        self.assertFalse(inv_q)
        self.assertEqual(reason_q, "pure_conceptual_question")

        # Paráfrasis inédita sobre simulación activa SÍ activa el planificador semántico
        inv_edit, _ = should_invoke_semantic_planner(
            "Me gustaría dejar apenas cinco armónicos visibles en la reconstrucción",
            st,
        )
        self.assertTrue(inv_edit)

    def test_plan_async_invokes_llm_planner_when_local_missing_and_validates_contract(self) -> None:
        st = self._make_state_with_fourier_and_metasurfaces()
        captured_prompts: list[str] = []

        async def _fake_complete_json(prompt: str) -> str:
            captured_prompts.append(prompt)
            return json.dumps({
                "resolved_intent": "lab_modify_simulation",
                "referenced_entities": [{"kind": "simulation", "id": "sim-fourier-01"}],
                "required_capabilities": ["simulation.update_parameters"],
                "constraints": ["preserve_other_params"],
                "expected_artifacts": ["sim-fourier-01"],
                "expected_visual_state": {"K_modes": 5},
                "actions": [
                    {
                        "action_id": "s1",
                        "title": "Reducir componentes espectrales a 5",
                        "tool_name": "simulation.update_parameters",
                        "args": {"operations": [{"op": "set", "param": "K_modes", "value": 5}]},
                        "depends_on": [],
                        "success_criteria": "confirmed_lab_revision",
                    }
                ],
                "dependencies": [],
                "success_criteria": ["K_modes == 5"],
                "confidence": 0.94,
                "ambiguities": [],
            })

        fake_providers = SimpleNamespace(complete_json_fast=_fake_complete_json)
        caps = discover_contextual_capabilities(
            "Me gustaría bajar la cantidad de armónicos a cinco",
            tool_registry=tool_registry,
            exec_state=st,
        )
        plan = asyncio.run(
            semantic_planner.plan_async(
                "Me gustaría bajar la cantidad de armónicos a cinco",
                st,
                providers=fake_providers,
                available_tools=caps["tool_names"],
                capability_manifest_block=caps["prompt_block"],
                active_artifact_contract=caps["active_artifact_contract"],
                target_domain="lab",
            )
        )
        self.assertIsNotNone(plan)
        self.assertEqual(plan.planner_source, "llm_structured")
        self.assertEqual(plan.resolved_intent, "lab_modify_simulation")
        self.assertEqual(len(plan.actions), 1)
        self.assertEqual(plan.actions[0]["tool_name"], "simulation.update_parameters")
        self.assertEqual(len(captured_prompts), 1)
        self.assertIn("K_modes", captured_prompts[0])
        self.assertNotIn("Metasuperficies", captured_prompts[0])

    def test_planner_trace_records_all_ten_required_fields_without_private_cot(self) -> None:
        st = self._make_state_with_fourier_and_metasurfaces()
        st.record_planner_trace({
            "planner_route": "semantic_llm_async",
            "local_confidence": 0.4,
            "semantic_fallback_used": True,
            "resolved_intent": "lab_modify_simulation",
            "goal_id": "goal-abc123",
            "selected_tools": ["simulation.update_parameters"],
            "expected_result": "K_modes=5 confirmed",
            "actual_result": "K_modes=5 rev=2",
            "verification_status": "verified",
            "replanning_reason": "",
        })
        tr = st.last_planner_trace
        self.assertIsNotNone(tr)
        for key in (
            "planner_route", "local_confidence", "semantic_fallback_used",
            "resolved_intent", "goal_id", "selected_tools",
            "expected_result", "actual_result", "verification_status", "replanning_reason",
        ):
            self.assertIn(key, tr)
        self.assertNotIn("thinking", tr)
        self.assertNotIn("chain_of_thought", tr)


if __name__ == "__main__":
    unittest.main()
