"""Suite integral de validación, generalización y pruebas adversariales — SERAPH Executive Intelligence Core V2.

Separación estricta de capas (Sección 15):
1. `TestExecutiveV2Unit`:
   - Pertinencia de herramientas y bloqueo de efectos secundarios (P0.1).
   - Modelo de 12 estados, evidencias estructuradas de 12 campos, no promoción ciega ok→verified (P0.2).
   - Verificador de afirmaciones ejecutivas: 4 casos fallidos de Codex (Sec. 1.5), nombres `.md`
     con espacios/Unicode (Sec. 1.2), cronología sin filtrar, simulación no renderizada y sustitución de misión.
   - Comunicación oral limpia (Sec. 14).
2. `TestExecutiveV2GeneralizationAndAdversarial`:
   - Los 8 casos reales de Codex (Sec. 1.1) + 12 formulaciones inéditas, paráfrasis coloquiales,
     corrupciones STT y casos negativos adversariales.
   - Replanificación acotada y prevención de bucles en `ExecutiveCycleRunner`.
3. `TestExecutiveV2Integration`:
   - Bóveda temporal aislada (NUNCA modifica la bóveda real): dominio `fotónica` → `photonics`,
     enlace canónico de `project` sin sensibilidad a tildes, arista `belongs_to` y cronología filtrada.
   - Motor generativo de Fourier (dos pulsos gaussianos desplazados, convergencia L², contraste analítico,
     fotogramas de animación y bloqueo de plantilla de dos sinusoides).
   - Geometría paramétrica 3D de nudos toroidales T(2,3) y T(3,5) con cierre verificado.
   - Integridad astronómica anti-sustitución en IRSA cuando una misión estricta no tiene cobertura.
   - Preservación del aislamiento de SERAPH Droid.
"""
from __future__ import annotations

import asyncio
import math
import os
import tempfile
import unittest
from pathlib import Path
from typing import Any
from unittest.mock import patch

from app.cognitive.astronomy import query_irsa_observations
from app.cognitive.executive_engine import (
    ExecutiveAction,
    ExecutiveCycleRunner,
    ExecutiveGoal,
    ExecutiveGoalState,
    ExecutiveOperationalState,
    is_executive_or_contextual_request,
    plan_executive_goal,
    verify_executive_claims,
)
from app.cognitive.oral_formatter import build_dual_channel_reply, format_for_speech
from app.cognitive.scientific_scene import build_scene_from_prompt
from app.cognitive.scientific_spec import (
    build_fourier_specification,
    check_template_compatibility,
)
from app.cognitive.semantic_planner import semantic_planner, validate_semantic_plan
from app.cognitive.tool_pertinence import is_explicit_appearance_request, tool_pertinence_guard
from app.cognitive.viz_engine import infer_dynamic_viz_from_question, update_dynamic_simulation
from app.neural_archive.engine import NeuralArchiveEngine
from app.tools import tool_registry


def _seeded_state() -> ExecutiveOperationalState:
    st = ExecutiveOperationalState()
    st.record_tool_outcome(
        "archive.create_research_line",
        {"title": "Metasuperficies electromagnéticas para rastreo y neutralización de drones", "domain": "photonics"},
        {
            "ok": True,
            "data": {
                "project_id": "research-metasuperficies-electromagn-ticas-para-ras",
                "title": "Metasuperficies electromagnéticas para rastreo y neutralización de drones",
                "rel_path": "05_Research/Metasuperficies electromagnéticas para rastreo y neutralización de drone/Overview.md",
                "domain": "photonics",
                "secondary_domains": ["physics", "engineering", "research"],
                "file_exists_on_disk": True,
                "indexed": True,
            },
        },
    )
    return st


class TestExecutiveV2Unit(unittest.TestCase):
    """Capa 1: Pruebas unitarias de pertinencia, evidencias, verificador y comunicación oral."""

    def test_p0_1_screenshot_interruption_never_triggers_appearance_mutations(self) -> None:
        utterance = "Tranquilo, que fue una captura de pantalla. Continúa en lo que ibas"
        self.assertFalse(is_explicit_appearance_request(utterance))
        fams = tool_registry.families_for_query(utterance)
        self.assertNotIn("appearance", fams)
        self.assertNotIn("interface", fams)

        for tool_name in (
            "appearance.set_ring_color",
            "appearance.set_background",
            "appearance.set_ring_count",
            "appearance.set_glow",
            "appearance.set_rotation_speed",
            "appearance.set_blink_rate",
            "appearance.set_expressive_intensity",
            "appearance.set_quality",
        ):
            verdict = tool_pertinence_guard.evaluate(tool_name, {"color": "red"}, user_text=utterance)
            self.assertFalse(verdict.allowed, f"Debió bloquear {tool_name}")

        # Y verificar que una solicitud EXPLÍCITA de estética sí se permite
        explicit = "Cambia el color de tus anillos a dorado"
        self.assertTrue(is_explicit_appearance_request(explicit))
        self.assertIn("appearance", tool_registry.families_for_query(explicit))
        self.assertTrue(tool_pertinence_guard.evaluate("appearance.set_ring_color", {"color": "dorado"}, user_text=explicit).allowed)

    def test_p0_2_twelve_states_structured_evidence_and_no_blind_ok_verified(self) -> None:
        self.assertEqual(len(list(ExecutiveGoalState)), 12)
        st = ExecutiveOperationalState()

        # Herramienta genérica sin verified=True explícito NO se auto-promueve a verified
        ev_gen = st.record_tool_outcome("custom.opaque_op", {}, {"ok": True, "data": {}})
        self.assertFalse(ev_gen.verified)
        self.assertEqual(ev_gen.verification_method, "unverified_generic_ok")
        d = ev_gen.to_dict()
        for req_field in (
            "request_id", "goal_id", "action_id", "tool_name", "entity_id",
            "expected_result", "observed_result", "revision", "timestamp",
            "verification_method", "visible", "confidence",
        ):
            self.assertIn(req_field, d)

        # Simulación calculada sin ACK visual NO es visible ni verificada visualmente
        ev_sim = st.record_tool_outcome(
            "simulation.create",
            {"prompt": "fourier"},
            {"ok": True, "data": {"scene_id": "sim-1", "title": "Fourier"}},
        )
        self.assertFalse(ev_sim.verified)
        self.assertFalse(ev_sim.visible)
        self.assertEqual(ev_sim.observed_result, "computed_not_rendered")

    def test_p0_2_verifier_catches_all_four_codex_section_1_5_claims(self) -> None:
        codex_claims = [
            "He filtrado la línea de tiempo exclusivamente sobre el proyecto.",
            "Voy a generar la superficie paramétrica y abrirla en el laboratorio.",
            "He localizado M101 y consultado las observaciones de Spitzer.",
            "He configurado la simulación para visualizar la señal.",
        ]
        for claim in codex_claims:
            audit = verify_executive_claims(claim, [])
            self.assertFalse(audit["ok"], f"Verificador aceptó afirmación sin evidencia: {claim}")
            self.assertTrue(audit["violations"])

    def test_p0_2_verifier_no_false_negative_on_spaces_and_unicode_md_filenames(self) -> None:
        st = ExecutiveOperationalState()
        rel = "02_Physics/Metasuperficies electromagnéticas para rastreo y neutralización de UAVs.md"
        st.record_tool_outcome(
            "archive.create_note",
            {"title": "Metasuperficies electromagnéticas para rastreo y neutralización de UAVs"},
            {"ok": True, "data": {"note_id": "cnc-930347a3", "rel_path": rel, "domain": "photonics"}},
        )
        # Mención con ruta y espacios + creación real verificada => DEBE APROBARSE
        audit = verify_executive_claims(
            f"He creado la nota «{rel}» y quedó registrada en Fotónica.",
            [{"tool": "archive.create_note", "ok": True, "data": {"note_id": "cnc-930347a3", "rel_path": rel}}],
            st,
        )
        self.assertTrue(audit["ok"], f"Falso positivo con espacios/Unicode: {audit}")

        # Archivo inexistente (Routh-Hurwitz_Estabilidad.md) sigue bloqueado
        audit_fake = verify_executive_claims("He abierto Routh-Hurwitz_Estabilidad.md en Obsidian.", [], st)
        self.assertFalse(audit_fake["ok"])
        self.assertTrue(any(v["kind"] == "unverified_document_invention" for v in audit_fake["violations"]))

    def test_p0_2_verifier_detects_semantic_mismatches(self) -> None:
        st = _seeded_state()
        # 1. Timeline global abierta != timeline filtrada afirmada
        r_tl = verify_executive_claims(
            "He filtrado la línea de tiempo exclusivamente sobre el proyecto.",
            [{"tool": "archive.open_view", "ok": True, "data": {"view_id": "timeline", "confirmed": True}}],
            st,
        )
        self.assertFalse(r_tl["ok"])
        self.assertTrue(any(v["kind"] == "unfiltered_claimed_as_filtered" for v in r_tl["violations"]))

        # 2. SPHEREx != Spitzer
        r_sp = verify_executive_claims(
            "He localizado M101 y consultado las observaciones de Spitzer.",
            [{"tool": "astro.query_irsa", "ok": True, "data": {"target": "M101", "mission": "spherex", "observations": [{"id": "x"}]}}],
            st,
        )
        self.assertFalse(r_sp["ok"])
        self.assertTrue(any(v["kind"] == "mission_substitution_violation" for v in r_sp["violations"]))

        # 3. Simulación calculada sin confirmación visual != visible
        r_sim = verify_executive_claims(
            "He configurado la simulación para visualizar la señal.",
            [{"tool": "simulation.create", "ok": True, "data": {"scene_id": "s1"}}],
            st,
        )
        self.assertFalse(r_sim["ok"])
        self.assertTrue(any(v["kind"] == "computed_claimed_as_visible" for v in r_sim["violations"]))

    def test_p2_1_clean_oral_narration_separates_written_and_spoken(self) -> None:
        written = (
            "He creado la línea de investigación research-metasuperficies-electromagn-ticas-para-ras en "
            "05_Research/Metasuperficies/Overview.md y vinculado cnc-930347a3 "
            "(02_Physics/Metasuperficies electromagnéticas para rastreo y neutralización de UAVs.md) "
            "mediante archive.open_note. Ya te la estoy mostrando en Obsidian."
        )
        dual = build_dual_channel_reply(written_text=written)
        self.assertIn("Overview.md", dual["written_text"])
        for forbidden in (".md", "cnc-930347a3", "research-metasuperficies", "05_Research/", "02_Physics/", "archive.open_note"):
            self.assertNotIn(forbidden, dual["spoken_text"])
        self.assertIn("Obsidian", dual["spoken_text"])

        # Si el usuario pide explícitamente la ruta exacta, se conserva
        tech = format_for_speech("La ruta es 05_Research/Metasuperficies/Overview.md", user_text="Dime la ruta exacta del archivo")
        self.assertIn("Overview.md", tech)


class TestExecutiveV2GeneralizationAndAdversarial(unittest.TestCase):
    """Capa 2: Los 8 casos de Codex + paráfrasis inéditas + negativos adversariales + replanificación."""

    def test_all_eight_codex_section_1_1_transcripts_resolve_with_plans(self) -> None:
        codex_8 = [
            "Llévame a eso desde el Euler Archive en Obsidian. Quiero ver dónde lo ubicaste",
            "Pero quiero verlo, pues yo pensé que ya lo habías añadido",
            "Okay, no, muéstramela, entonces muéstramela la línea de tiempo en en Obsidian",
            "Pues aquí no se ve la evolución de esa, sino que se ve básicamente la línea de tiempo de todo. Muestra mi cerebro",
            "Tranquilo, que fue una captura de pantalla. Continúa en lo que ibas",
            "Analicemos una una topología 2,3, por ejemplo. De las muestras en el laboratorio",
            "Correlo, por favor, quiero verlo",
            "No, pero no lo vean en la simulación",
        ]
        for idx, phrase in enumerate(codex_8, 1):
            st = _seeded_state()
            if idx in {7, 8}:
                st.set_pending_simulation({"kind": "torus_knot_3d", "title": "Nudo toroidal T(2,3)", "prompt": "Nudo toroidal T(2,3)"})
            self.assertTrue(is_executive_or_contextual_request(phrase, st), f"Caso {idx} devolvió False: {phrase}")
            goal = plan_executive_goal(phrase, st, request_id=f"codex-{idx}")
            self.assertIsNotNone(goal, f"Caso {idx} devolvió None: {phrase}")
            assert goal is not None
            self.assertGreaterEqual(len(goal.actions), 1)
            for a in goal.actions:
                self.assertFalse(a.tool_name.startswith(("appearance.", "animation.")), f"Caso {idx} incluyó apariencia: {a.tool_name}")

    def test_unseen_paraphrases_and_stt_corruptions_generalize(self) -> None:
        st = _seeded_state()
        st.set_pending_simulation({"kind": "fourier_generative", "title": "Dos pulsos gaussianos", "prompt": "Fourier dos pulsos gaussianos"})

        cases = [
            ("Muéstrame dónde guardaste esa investigación en el grafo de Obsidian", "archive_navigate_entity"),
            ("No te preocupes, solo se me fue un clic; retoma lo que estábamos haciendo", "resume_interrupted"),
            ("Pon la cronología de esta investigación en Offani", "archive_timeline_filtered"),
            ("Cambia a la red neuronal de mi cerebro en Obsidian", "archive_open_view"),
            ("Aquí en el laboratorio está en blanco, no aparece nada", "lab_diagnose_visibility"),
            ("Dale play a esa simulación para verla funcionar", "lab_run_pending"),
            ("Quiero estudiar el nudo toroidal (3,5) en el laboratorio 3D", "lab_build_simulation"),
            ("Simula la transformada de Fourier de un pulso gaussiano desplazado", "lab_build_simulation"),
            ("Busca observaciones infrarrojas de Spitzer para la galaxia del Molinete", "astronomy_query"),
        ]
        for phrase, expected_intent in cases:
            plan = semantic_planner.plan_sync(phrase, st)
            self.assertIsNotNone(plan, f"Paráfrasis inédita no planificada: {phrase}")
            assert plan is not None
            self.assertEqual(plan.resolved_intent, expected_intent, f"{phrase} -> {plan.resolved_intent}")
            ok_v, errs = validate_semantic_plan(plan, user_text=phrase)
            self.assertTrue(ok_v, f"Plan inválido para '{phrase}': {errs}")

    def test_adversarial_negatives_never_trigger_false_executive_actions(self) -> None:
        st = _seeded_state()
        negatives = [
            "¿Cómo has estado hoy SERAPH?",
            "Explícame qué es una captura de pantalla en Windows",
            "¿Cómo puedo abrir Obsidian manualmente?",
            "No abras el Bloc de notas ni cambies tus colores",
            "Estoy pensando en cómo estructurar mi exposición del jueves",
        ]
        for phrase in negatives:
            self.assertFalse(is_executive_or_contextual_request(phrase, st), f"Falso positivo ejecutivo en: {phrase}")
            self.assertIsNone(plan_executive_goal(phrase, st), f"No debía planificar acción en: {phrase}")

    def test_cycle_runner_blocks_impertinent_tools_and_replans_unfiltered_timeline(self) -> None:
        class MockRegistry:
            def __init__(self) -> None:
                self.calls: list[tuple[str, dict[str, Any]]] = []

            async def execute(self, name: str, args: dict[str, Any], ctx: dict[str, Any], execution_id: str = "") -> dict[str, Any]:
                self.calls.append((name, dict(args)))
                if name == "archive.open_view":
                    # Simular Obsidian devolviendo timeline GLOBAL sin filtro aplicado
                    return {"ok": True, "summary": "Timeline abierta", "data": {"view_id": "timeline", "confirmed": True, "filter_applied": False}}
                if name == "archive.get_timeline":
                    return {
                        "ok": True,
                        "summary": "Cronología filtrada recuperada (2 registros).",
                        "data": {"filter": dict(args), "events": [{"id": "p1"}, {"id": "n1"}]},
                    }
                return {"ok": True, "summary": "ok", "data": {"confirmed": True}}

        # 1. Bloqueo de apariencia en captura de pantalla
        reg1 = MockRegistry()
        runner1 = ExecutiveCycleRunner(reg1, ExecutiveOperationalState())
        g_bad = ExecutiveGoal(
            goal_id="g-imp",
            request_id="r-imp",
            original_request="Tranquilo, fue una captura de pantalla. Continúa en lo que ibas",
            objective="impertinent appearance",
            actions=[ExecutiveAction(action_id="a1", title="Mutate", tool_name="appearance.set_background", args={"background": "dark"})],
        )
        out1 = asyncio.run(runner1.execute_goal(g_bad, {}))
        self.assertEqual(out1["status"], ExecutiveGoalState.BLOCKED.value)
        self.assertEqual(len(reg1.calls), 0)

        # 2. Replanificación acotada cuando open_view(timeline) viene sin filtro -> invoca archive.get_timeline
        reg2 = MockRegistry()
        st2 = _seeded_state()
        runner2 = ExecutiveCycleRunner(reg2, st2)
        g_tl = ExecutiveGoal(
            goal_id="g-tl",
            request_id="r-tl",
            original_request="Muéstrame la línea de tiempo de esta investigación en Obsidian",
            objective="timeline filtrada",
            actions=[
                ExecutiveAction(
                    action_id="a1",
                    title="Abrir timeline filtrada",
                    tool_name="archive.open_view",
                    args={"view_id": "timeline", "context": {"filter": {"project_id": "research-metasuperficies-electromagn-ticas-para-ras"}}},
                    max_retries=0,
                )
            ],
        )
        out2 = asyncio.run(runner2.execute_goal(g_tl, {}))
        self.assertEqual(out2["replans"], 1)
        self.assertEqual([c[0] for c in reg2.calls], ["archive.open_view", "archive.get_timeline"])


class TestExecutiveV2Integration(unittest.TestCase):
    """Capa 3: Integración aislada (bóveda temporal, motor Fourier, nudo T(2,3), IRSA anti-sustitución, Droid)."""

    def test_isolated_vault_photonics_classification_canonical_link_and_filtered_timeline(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            vdir = Path(tmp) / "vault"
            vdir.mkdir(parents=True, exist_ok=True)
            eng = NeuralArchiveEngine(vault_root=vdir, state_dir=Path(tmp) / "_state")
            r_proj = eng.create_research_line(
                "Metasuperficies ópticas reconfigurables",
                domain="fotónica",
                secondary_domains=["física", "ingeniería"],
            )
            self.assertEqual(r_proj["domain"], "photonics")
            self.assertIn("physics", r_proj["secondary_domains"])
            self.assertIn("engineering", r_proj["secondary_domains"])
            self.assertTrue(r_proj["file_exists_on_disk"])
            self.assertTrue(r_proj["indexed"])

            r_note = eng.create_note(
                {
                    "title": "Control de fase en metasuperficies para drones",
                    "domain": "fotónica",
                    "project": "metasuperficies-opticas-reconfigurables",  # sin tildes -> resolución canónica
                    "secondary_domains": ["física", "ingeniería"],
                    "body": "Ecuaciones de fase generalizada de Snell.",
                }
            )
            self.assertEqual(r_note["domain"], "photonics")
            self.assertEqual(r_note["project"], r_proj["project_id"])
            self.assertGreaterEqual(r_note["relations_indexed"], 1)

            # Nota ajena no debe contaminar la cronología filtrada del proyecto
            eng.create_note({"title": "Álgebra lineal avanzada", "domain": "mathematics", "body": "Espacios duales."})

            tl_all = eng.get_timeline()
            tl_proj = eng.get_timeline(project_id=r_proj["project_id"])
            self.assertEqual(tl_all["count"], 3)
            self.assertEqual(tl_proj["count"], 2)
            self.assertTrue(tl_proj["filter_applied"])
            self.assertTrue(tl_proj["initial_state_only"])
            self.assertEqual({it["id"] for it in tl_proj["items"]}, {r_proj["project_id"], r_note["note_id"]})

    def test_generative_fourier_two_shifted_gaussian_pulses_and_no_sinusoid_substitution(self) -> None:
        q = "Simula y visualiza la transformada de Fourier de dos pulsos gaussianos desplazados en el tiempo"
        sim = infer_dynamic_viz_from_question(q)
        self.assertIsNotNone(sim)
        assert sim is not None
        self.assertEqual(sim["kind"], "fourier_generative")
        eq_all = " ".join(sim["governing_equations"])
        self.assertNotIn("sin(2*pi*f1*t)", eq_all)
        self.assertIn("exp(", eq_all)

        metrics = sim["computed_metrics"]
        self.assertLess(metrics["analytic_vs_fft_rel_err"], 1e-2)
        self.assertTrue(metrics["monotonic_convergence"])
        self.assertTrue(metrics["animation_verified"])
        self.assertGreaterEqual(metrics["distinct_animation_frames"], 6)
        self.assertAlmostEqual(metrics["interference_fringe_df_hz"], 1.0 / 2.6, places=3)
        self.assertTrue({"continuous_ft", "fourier_series", "dft", "fft"}.issubset(sim["conceptual_distinctions"].keys()))

        # Actualización interactiva de parámetros
        updated = update_dynamic_simulation(sim["id"], {"t1": -1.0, "t2": 1.0, "K_modes": 60})
        self.assertIsNotNone(updated)
        assert updated is not None
        self.assertAlmostEqual(updated["computed_metrics"]["interference_fringe_df_hz"], 0.5, places=3)
        self.assertLess(updated["computed_metrics"]["l2_error_active"], 0.02)

        # Compatibilidad rechaza plantilla de dos sinusoides
        spec = build_fourier_specification(q)
        ok_compat, _ = check_template_compatibility(spec, "dynamic_fft", "sin(2*pi*f1*t) + a2*sin(2*pi*f2*t)")
        self.assertFalse(ok_compat)

        # Ejecución real vía ToolRegistry (`simulation.create`) con parámetro `prompt`
        tr_out = asyncio.run(
            tool_registry.execute(
                "simulation.create",
                {"prompt": q},
                {"user_text": q},
                execution_id="test-v2-fourier-tr",
            )
        )
        self.assertTrue(tr_out["ok"], tr_out)
        self.assertEqual((tr_out.get("data") or {}).get("kind"), "fourier_generative")

    def test_3d_torus_knot_t23_and_t35_geometry_and_closure(self) -> None:
        for prompt, p_exp, q_exp in (
            ("Analicemos una una topología 2,3, por ejemplo. De las muestras en el laboratorio", 2, 3),
            ("Visualiza el nudo toroidal T(3,5) en el laboratorio 3D", 3, 5),
        ):
            scene = build_scene_from_prompt(prompt)
            self.assertIn(f"T({p_exp},{q_exp})", scene["title"])
            geoms = scene["geometries"]
            knot_g = next((g for g in geoms if f"torus_knot_{p_exp}_{q_exp}" in str(g.get("id", ""))), None)
            self.assertIsNotNone(knot_g)
            assert knot_g is not None
            verts = knot_g["vertices"]
            self.assertGreaterEqual(len(verts), 300 * 3)
            self.assertLess(math.dist(verts[:3], verts[-3:]), 1e-3)
            self.assertFalse(knot_g.get("metadata", {}).get("scale_exaggerated", False))

    def test_irsa_strict_mission_never_silently_substitutes_spitzer(self) -> None:
        class EmptySpitzerHTTP:
            def __init__(self) -> None:
                self.called_collections: list[str] = []

            async def get(self, url: str, params: dict[str, Any] | None = None, **kwargs: Any) -> Any:
                col = str((params or {}).get("COLLECTION") or "")
                self.called_collections.append(col)

                class _Resp:
                    status_code = 200
                    text = '<?xml version="1.0"?><VOTABLE version="1.3"><RESOURCE><TABLE><DATA><TABLEDATA></TABLEDATA></DATA></TABLE></RESOURCE></VOTABLE>'

                    def __init__(self, u: str) -> None:
                        self.url = u

                return _Resp(f"{url}?COLLECTION={col}")

        http = EmptySpitzerHTTP()
        res = asyncio.run(
            query_irsa_observations(
                http,  # type: ignore[arg-type]
                ra_deg=10.0,
                dec_deg=-80.0,
                collection="spitzer",
                strict_mission=True,
                allow_cache=False,
            )
        )
        self.assertFalse(res["ok"])
        self.assertEqual(res["status"], "mission_unavailable")
        self.assertFalse(res["substituted"])
        self.assertTrue(all(c.startswith("spitzer") for c in http.called_collections))
        for forbidden in ("spherex", "allwise", "twomass"):
            self.assertNotIn(forbidden, [c.lower() for c in http.called_collections])

    def test_seraph_droid_isolation_remains_intact(self) -> None:
        from app.system_agent import is_desktop_os_agent_enabled

        with patch.dict(os.environ, {"SERAPH_PROFILE": "droid"}):
            self.assertFalse(is_desktop_os_agent_enabled())


if __name__ == "__main__":
    unittest.main()
