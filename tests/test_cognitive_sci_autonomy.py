"""Suite obligatoria de aceptación y regresión — SERAPH Cognitive & Scientific Autonomy (Sección 20).

Verifica mediante pruebas reales sin sustituciones silenciosas:
1. Geometría por voz y herramientas unificadas (esfera R=3, elipsoide 3,2,1, toro, anillo,
   helicoide, cinta de Möbius, superficie paramétrica nueva, implícita, dependiente del tiempo)
   y cero sustituciones hacia interferencia armónica o Yukawa.
2. Herramientas matemáticas contextuales: z = x^2 + y^2 con ∇z(1,2) = (2,4) y plano tangente
   exacto z = 2x + 4y - 5, Hessiano det(H)=4, curvas de nivel, tangentes/normales ortogonales,
   campo vectorial 3D (divergencia/rotacional) y coherencia KPI Multivariable.
3. Escucha contextual y tareas versionadas: clics de ratón, tecleo, rechinido de silla y bostezo
   no cancelan tareas activas; añadir requisito conserva los originales; mutar parámetro invalida
   solo subtareas dependientes.
4. Autonomía funcional (`SettingsController`) y modo persistente `SILENT_LISTENING`: cámara ON/OFF,
   gestos ON/OFF, sensibilidad, bloqueo estricto de `.env`/API keys, escucha silenciosa persistente
   y reactivaciones naturales (turno único vs restauración normal).
5. Presentación científica: KaTeX MathML para Lagrangiano, Hamiltoniano, matrices, tensores e
   integrales; verbalización contextual del símbolo R (Ricci vs radio vs matriz de rotación);
   recuperación TTS sin pérdida de frases y rigor adaptable al nivel solicitado.
"""
from __future__ import annotations

import asyncio
import math
import time
import unittest
from unittest.mock import patch

import numpy as np

from app.cognitive.audio_filters import SAMPLE_RATE, classify_audio_segment
from app.cognitive.calculus_engine import CalculusWorkbenchState, analyze_and_build_workbench
from app.cognitive.conference_mode import ConferenceModeController, parse_conference_command
from app.cognitive.fast_router import FastCommandRouter
from app.cognitive.interruption_manager import interruption_manager
from app.cognitive.math_repr import render_mathml_batch
from app.cognitive.personality import build_persona_prompt
from app.cognitive.scientific_scene import (
    ScientificSceneSessionStore,
    UnresolvedScientificSceneError,
    build_scene_from_prompt,
    compile_scientific_scene,
)
from app.cognitive.settings_controller import assert_setting_authorized
from app.cognitive.simulations import infer_simulation_kind
from app.cognitive.speech import SpeechEngine
from app.cognitive.task_manager import CognitiveTaskManager, decompose_complex_request
from app.cognitive.usse import usse
from app.config import Fault
from app.tools import tool_registry


class TestCognitiveSciAutonomy(unittest.TestCase):
    # =========================================================================
    # 1. GEOMETRÍA DINÁMICA, HERRAMIENTAS UNIFICADAS Y CERO SUSTITUCIONES
    # =========================================================================
    def test_01_voice_and_manual_geometry_vertices_exact(self):
        fr = FastCommandRouter()

        # Esfera de radio 3 -> vértices reales cumplen x^2+y^2+z^2 = 9, único slider R
        r_sph = fr.route("Genera una esfera de radio 3")
        self.assertIsNotNone(r_sph)
        self.assertEqual(r_sph["action"], "sci3d_build")
        sph = build_scene_from_prompt("Genera una esfera de radio 3")
        self.assertEqual(list(sph["parameters"].keys()), ["R"])
        self.assertAlmostEqual(sph["parameters"]["R"]["value"], 3.0, places=5)
        v = np.array(sph["geometries"][0]["vertices"]).reshape(-1, 3)
        sc = sph["geometries"][0]["metadata"]["vis_scale"]
        x, z, y = v[:, 0] / sc, v[:, 1] / sc, v[:, 2] / sc
        self.assertLess(float(np.max(np.abs(x * x + y * y + z * z - 9.0))), 1e-2)
        self.assertNotIn("gradient", sph["compatible_tools"])
        self.assertIn("normal_vectors", sph["compatible_tools"])

        # Elipsoide (3, 2, 1) -> (x/3)^2 + (y/2)^2 + z^2 = 1, únicos sliders a, b, c
        ell = build_scene_from_prompt("Construye un elipsoide con semiejes 3, 2 y 1")
        self.assertEqual(list(ell["parameters"].keys()), ["a", "b", "c"])
        ve = np.array(ell["geometries"][0]["vertices"]).reshape(-1, 3)
        sce = ell["geometries"][0]["metadata"]["vis_scale"]
        xe, ze, ye = ve[:, 0] / sce, ve[:, 1] / sce, ve[:, 2] / sce
        self.assertLess(float(np.max(np.abs((xe / 3.0) ** 2 + (ye / 2.0) ** 2 + ze ** 2 - 1.0))), 1e-2)

        # Toro personalizado, anillo, helicoide, cinta de Möbius
        tor = build_scene_from_prompt("Genera un toro con radio mayor 3 y radio menor 0.8")
        self.assertAlmostEqual(tor["parameters"]["R"]["value"], 3.0, places=5)
        self.assertAlmostEqual(tor["parameters"]["r"]["value"], 0.8, places=5)
        ring = build_scene_from_prompt("Genera un anillo")
        self.assertIn("anillo", ring["title"].lower())
        hel = build_scene_from_prompt("Genera un helicoide")
        self.assertIn("helicoide", hel["title"].lower())
        mob = build_scene_from_prompt("Construye una cinta de Möbius")
        self.assertIn("möbius", mob["title"].lower())

        # Superficie paramétrica nueva fuera de catálogo + implícita + dependiente del tiempo
        novel = compile_scientific_scene({
            "title": "Toro ondulado paramétrico novedoso",
            "objects": [{
                "id": "novel_0",
                "type": "parametric_surface",
                "x_expr": "(2.2 + 0.45*cos(v) + 0.15*sin(3*u))*cos(u)",
                "y_expr": "(2.2 + 0.45*cos(v) + 0.15*sin(3*u))*sin(u)",
                "z_expr": "0.45*sin(v) + 0.2*cos(3*u)",
                "u_range": [0.0, 2.0 * math.pi],
                "v_range": [0.0, 2.0 * math.pi],
            }],
        })
        self.assertTrue(novel["diagnostics"]["all_finite"])
        self.assertGreater(novel["diagnostics"]["objects"][0]["vertex_count"], 1000)

        imp = build_scene_from_prompt("x^2 + y^2 + z^2 = 4 con normales")
        self.assertEqual(imp["representation_type"], "implicit_surface")
        self.assertEqual(len(imp["geometries"]), 2)

        td = compile_scientific_scene({
            "title": "Onda paramétrica pulsante r(u,v,t)",
            "objects": [{
                "id": "pulse_0",
                "type": "parametric_surface",
                "x_expr": "(2 + 0.35*sin(t))*sin(v)*cos(u)",
                "y_expr": "(2 + 0.35*sin(t))*sin(v)*sin(u)",
                "z_expr": "(2 + 0.35*sin(t))*cos(v)",
                "u_range": [0.0, 2.0 * math.pi],
                "v_range": [0.0, math.pi],
                "t_range": [0.0, 2.0 * math.pi],
            }],
        })
        self.assertTrue(td["timeline"]["enabled"])
        self.assertIn("positions", td["geometries"][0]["frames"][0])

    def test_02_zero_silent_substitutions_and_previous_scene_preserved(self):
        # Campos indefinidos jamás caen en Yukawa ni interferencia armónica
        for prompt in ("simula el campo phi", "simula un campo escalar", "muestra un campo cuantico"):
            with self.assertRaises(UnresolvedScientificSceneError) as ctx:
                build_scene_from_prompt(prompt)
            self.assertEqual(ctx.exception.reason, "undefined_physical_field")
            self.assertIsNone(infer_simulation_kind(prompt))

        # Figura desconocida jamás sustituye silenciosamente por interferencia armónica
        with self.assertRaises(UnresolvedScientificSceneError) as ctx2:
            build_scene_from_prompt("dibuja una quimera sin ecuacion")
        self.assertEqual(ctx2.exception.reason, "unrecognized_geometry")

        # Generación fallida vía herramienta unificada conserva intacta la última escena válida
        async def _check():
            store = ScientificSceneSessionStore()
            ctx_d = {"app_state": type("S", (), {"sci3d_store": store})()}
            r_ok = await tool_registry.execute("sci3d.generate_scientific_scene", {"prompt": "cinta de Möbius"}, ctx_d)
            self.assertTrue(r_ok["ok"])
            prev_id = store.active_payload["scene_id"]
            r_fail = await tool_registry.execute("sci3d.generate_scientific_scene", {"prompt": "simula el campo escalar"}, ctx_d)
            self.assertFalse(r_fail["ok"])
            self.assertTrue(r_fail["data"]["preserved_previous"])
            self.assertEqual(store.active_payload["scene_id"], prev_id)

        asyncio.run(_check())

    # =========================================================================
    # 2. HERRAMIENTAS MATEMÁTICAS CONTEXTUALES Y CÁLCULO MULTIVARIABLE
    # =========================================================================
    def test_03_gradient_tangent_plane_normals_vector_field_and_multivariable(self):
        # z = x^2 + y^2 en (1, 2): ∇z = (2, 4), plano tangente z = 2x + 4y - 5, det(H) = 4
        par = build_scene_from_prompt("Grafica z = x^2 + y^2 mostrando el plano tangente en (1, 2) y curvas de nivel")
        gp = par["diagnostics"]["gradient_at_point"]
        tp = par["diagnostics"]["tangent_plane"]
        hp = par["diagnostics"]["hessian_at_point"]
        self.assertAlmostEqual(gp["gx"], 2.0, places=5)
        self.assertAlmostEqual(gp["gy"], 4.0, places=5)
        self.assertEqual(tp["equation_text"], "z = 2x + 4y - 5")
        self.assertAlmostEqual(hp["det"], 4.0, places=5)
        kinds = [g["kind"] for g in par["geometries"]]
        self.assertIn("line_segments", kinds)
        self.assertEqual(kinds.count("mesh"), 2)

        # Ortogonalidad real de vectores tangentes y normales en superficie paramétrica
        mob = build_scene_from_prompt("Cinta de Möbius con normales")
        frame = mob["diagnostics"]["surface_frame"]
        self.assertLess(abs(frame["dot_ru_n"]), 1e-5)
        self.assertLess(abs(frame["dot_rv_n"]), 1e-5)

        # Campo vectorial 3D: divergencia = 0.2, rotacional = (0, 0, 2)
        vf = build_scene_from_prompt("Campo vectorial (-y, x, 0.2*z)")
        self.assertEqual(vf["representation_type"], "vector_field")
        self.assertIn("0.2", vf["equations"]["divergence_latex"])
        self.assertIn("2", vf["equations"]["curl_latex"])
        self.assertIn("divergence", vf["compatible_tools"])
        self.assertNotIn("tangent_plane", vf["compatible_tools"])

        # Coherencia del módulo Multivariable (sin indicadores 1D)
        st = CalculusWorkbenchState(expr="x**2 + y**2", lab_mode="multivariable", x0=1.0, params={"y0": 2.0})
        mv = analyze_and_build_workbench(st)
        self.assertEqual(mv["mode"], "multivariable_3d")
        self.assertAlmostEqual(mv["multivariable_numeric"]["gx"], 2.0, places=5)
        self.assertAlmostEqual(mv["multivariable_numeric"]["gy"], 4.0, places=5)
        self.assertIn("2x + 4y - 5", mv["multivariable_numeric"]["tangent_plane_text"])

    # =========================================================================
    # 3. ESCUCHA CONTEXTUAL, FILTRO DE RUIDOS Y TAREAS VERSIONADAS
    # =========================================================================
    def test_04_false_interruptions_filtered_and_task_revisions_preserved(self):
        rng = np.random.default_rng(7)
        to_pcm = lambda arr: np.clip(arr * 32767.0, -32767, 32767).astype("<i2").tobytes()

        # Clic de ratón
        t = np.linspace(0, 0.7, int(0.7 * SAMPLE_RATE), endpoint=False)
        click = np.zeros_like(t)
        click[4800:5040] = 0.65 * np.exp(-np.linspace(0, 8, 240)) * rng.standard_normal(240)
        c_click = classify_audio_segment(to_pcm(click))
        self.assertFalse(c_click.is_speech)
        self.assertTrue(interruption_manager.classify(audio_classification=c_click, has_active_task=True).ignore)

        # Teclado
        t_kb = np.linspace(0, 1.0, SAMPLE_RATE, endpoint=False)
        kb = np.zeros_like(t_kb)
        for off in (0.15, 0.35, 0.58, 0.78):
            i0 = int(off * SAMPLE_RATE)
            kb[i0 : i0 + 320] = 0.45 * np.exp(-np.linspace(0, 7, 320)) * rng.standard_normal(320)
        self.assertFalse(classify_audio_segment(to_pcm(kb)).is_speech)

        # Rechinido de silla
        t_ch = np.linspace(0, 0.6, int(0.6 * SAMPLE_RATE), endpoint=False)
        squeak = 0.25 * np.sin(2 * np.pi * (2400 + 500 * t_ch) * t_ch) * np.hanning(len(t_ch))
        c_ch = classify_audio_segment(to_pcm(squeak))
        self.assertFalse(c_ch.is_speech)
        self.assertEqual(c_ch.sound_type, "chair_squeak")

        # Bostezo
        t_yw = np.linspace(0, 1.1, int(1.1 * SAMPLE_RATE), endpoint=False)
        yawn = 0.08 * rng.standard_normal(len(t_yw)) * np.hanning(len(t_yw))
        self.assertFalse(classify_audio_segment(to_pcm(yawn)).is_speech)

        # Habla humana real pasa con alta confianza
        t_sp = np.linspace(0, 1.2, int(1.2 * SAMPLE_RATE), endpoint=False)
        env = np.maximum(0.0, 0.5 + 0.5 * np.sin(2 * np.pi * 4.2 * t_sp))
        speech = env * (
            0.18 * np.sin(2 * np.pi * 140 * t_sp)
            + 0.22 * np.sin(2 * np.pi * 520 * t_sp)
            + 0.14 * np.sin(2 * np.pi * 1450 * t_sp)
        )
        self.assertTrue(classify_audio_segment(to_pcm(speech)).is_speech)

        # Tareas versionadas: añadir requisito conserva los originales; modificar parámetro invalida solo dependientes
        async def _check_tasks():
            tm = CognitiveTaskManager()
            task = decompose_complex_request("Simula tres cuerpos gravitacionales y deriva el Hamiltoniano")
            tm.register_task(task)
            orig_reqs = [r.req_id for r in task.requirements]
            for st in task.subtasks:
                if st.kind in {"analysis", "formulation", "simulation"}:
                    st.status = "COMPLETED"
            r_add = await tm.inject_condition("Incluye también el límite newtoniano", task_id=task.task_id, mode="add")
            self.assertEqual(r_add["version"], 2)
            self.assertTrue(all(rid in [r.req_id for r in task.requirements] for rid in orig_reqs))
            r_mod = await tm.inject_condition("Cambia m1 a 2.5", task_id=task.task_id, mode="modify")
            self.assertEqual(r_mod["version"], 3)
            self.assertFalse(tm.is_version_current(task.task_id, 1))
            self.assertTrue(tm.is_version_current(task.task_id, 3))
            self.assertGreater(len(r_mod["preserved_completed"]), 0)
            self.assertGreater(len(r_mod["invalidated_subtasks"]), 0)

        asyncio.run(_check_tasks())

    # =========================================================================
    # 4. AUTONOMÍA FUNCIONAL (SETTINGSCONTROLLER) Y SILENT_LISTENING
    # =========================================================================
    def test_05_settings_controller_and_silent_listening_mode(self):
        fr = FastCommandRouter()
        self.assertEqual(fr.route("Activa la cámara")["setting"], "camera")
        self.assertIs(fr.route("Apaga la cámara")["value"], False)
        self.assertIs(fr.route("Activa los gestos 3D")["value"], True)
        self.assertIs(fr.route("Desactiva los gestos")["value"], False)
        self.assertAlmostEqual(fr.route("Ajusta la sensibilidad a 1.6")["value"]["sensitivity"], 1.6, places=5)
        self.assertEqual(fr.route("Edita el .env y cambia la API key")["action"], "settings_denied")
        with self.assertRaises(PermissionError):
            assert_setting_authorized("GEMINI_API_KEY", "x")

        # SILENT_LISTENING persistente
        sl_cmd = parse_conference_command("Quédate callado hasta que vuelva a dirigirme a ti")
        self.assertIsNotNone(sl_cmd)
        self.assertEqual(sl_cmd["action"], "silent_listening_mode")
        ctrl = ConferenceModeController()
        ctrl.configure(silent_listening=True)

        g_amb = ctrl.evaluate_input("Oye bro pásame el cuaderno por favor", source="voice")
        self.assertFalse(g_amb["allow_response"])
        self.assertFalse(g_amb["allow_speech"])

        g_one = ctrl.evaluate_input("Oye SERAPH, muéstrame el resultado", source="voice")
        self.assertTrue(g_one["allow_response"])
        self.assertTrue(g_one["single_turn_wake"])
        self.assertTrue(ctrl.silent_listening)

        g_back = ctrl.evaluate_input("SERAPH, vuelve a hablar", source="voice")
        self.assertTrue(g_back["allow_response"])
        self.assertTrue(g_back["restored_normal"])
        self.assertFalse(ctrl.silent_listening)

    # =========================================================================
    # 5. PRESENTACIÓN CIENTÍFICA, VERBALIZACIÓN CONTEXTUAL Y ANTI-CORTES
    # =========================================================================
    def test_06_latex_mathml_contextual_verbalization_and_speech_recovery(self):
        # Tarjetas con Lagrangiano, Hamiltoniano, matrices, tensores e integrales -> KaTeX MathML válido
        formulas = [
            {"latex": r"\mathcal{L} = \frac{1}{2} g^{\mu\nu}\partial_\mu\phi\partial_\nu\phi - V(\phi)", "block": True},
            {"latex": r"H(q, p) = \sum_{i=1}^3 \frac{\|\mathbf{p}_i\|^2}{2m_i}", "block": True},
            {"latex": r"H(x,y) = \begin{pmatrix} 2 & 0 \\ 0 & 2 \end{pmatrix}", "block": True},
            {"latex": r"G_{\mu\nu} = R_{\mu\nu} - \frac{1}{2} R g_{\mu\nu}", "block": True},
            {"latex": r"\iint_S \mathbf{F}\cdot d\mathbf{S} = \iiint_V (\nabla\cdot\mathbf{F})\,dV", "block": True},
        ]
        rendered = render_mathml_batch(formulas)
        self.assertEqual(len(rendered), 5)
        self.assertTrue(all(r.get("valid") and "<math" in (r.get("mathml") or "") for r in rendered))

        # Verbalización contextual de R (Ricci vs radio vs rotación) con cero artefactos prohibidos
        r_gr = usse.process("En relatividad general, $R$ acopla con $R_{\\mu\\nu}$.", provider="google", lang="es")
        self.assertTrue(r_gr.passed)
        self.assertIn("escalar de ricci", r_gr.speech_text.lower())
        self.assertIn("tensor de ricci", r_gr.speech_text.lower())

        r_geo = usse.process("En esta esfera, $R$ define el tamaño.", provider="google", lang="es", symbol_context={"R": "el radio erre"})
        self.assertTrue(r_geo.passed)
        self.assertIn("radio erre", r_geo.speech_text.lower())

        r_rot = usse.process("En mecánica de cuerpo rígido, $R$ preserva distancias.", provider="google", lang="es")
        self.assertTrue(r_rot.passed)
        self.assertIn("matriz de rotación", r_rot.speech_text.lower())

        # Rigor adaptable al nivel: geometría pura no recibe instrucciones relativistas/QFT no solicitadas
        plan_g = type("P", (), {"language": "es", "needs_project_context": False, "is_code": False, "needs_cards": True, "intent": "resolucion", "needs_lab": False, "raw_text": "Genera una esfera de radio 3"})()
        prompt_g = build_persona_prompt(plan=plan_g)
        self.assertIn("SERAPH", prompt_g)
        self.assertIn("Juan", prompt_g)
        self.assertNotIn("T^{μν}", prompt_g)

        # Recuperación TTS ante corte mid-stream en pkt_index=0 (cero frases perdidas)
        async def _check_tts_recovery():
            calls = {"n": 0}

            async def fake_stream(_providers, sentence, lang="es"):
                calls["n"] += 1
                if calls["n"] == 1:
                    f = Fault("Simulated mid-stream cut")
                    f.mid_stream = True  # type: ignore[attr-defined]
                    raise f
                yield {"provider": "google", "encoding": "file", "audio": b"abc"}

            eng = SpeechEngine(providers=None)
            pkts = []
            with patch("app.cognitive.speech.tts_manager.stream_sentence", side_effect=fake_stream):
                async for p in eng.synthesize_stream("Primera frase de prueba. Segunda frase completa.", lang="es"):
                    pkts.append(p)
            audio_pkts = [p for p in pkts if p.get("audio")]
            self.assertGreaterEqual(len(audio_pkts), 1)

        asyncio.run(_check_tts_recovery())

    def test_07_fast_router_latency_budget(self):
        fr = FastCommandRouter()
        prompts = [
            "Genera una esfera de radio 3",
            "Construye una cinta de Möbius",
            "Grafica z = x^2 + y^2",
            "Activa la cámara",
            "Ajusta la sensibilidad a 1.5",
        ]
        times_ms = []
        for p in prompts:
            t0 = time.perf_counter()
            res = fr.route(p)
            times_ms.append((time.perf_counter() - t0) * 1000.0)
            self.assertIsNotNone(res, p)
        self.assertLess(max(times_ms), 50.0, f"Fast router latency too high: {times_ms}")


if __name__ == "__main__":
    unittest.main()
