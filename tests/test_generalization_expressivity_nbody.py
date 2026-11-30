"""Pruebas de regresión permanentes para SERAPH DROID (Partes I–X, Secciones 32–36).

Verifica:
- Sección 32: Integridad léxica total en streaming y segmentación vocal (ES/EN/FR, tildes, palabras largas, cero cortes).
- Sección 33: Laboratorio reactivo, versionado, reset y cambios físicos reales en 8 disciplinas (incl. N-cuerpos).
- Sección 34: Renderizado matemático universal KaTeX MathML en laboratorio, catálogo y endpoint universal.
- Sección 36: Autoconfiguración expresiva por voz/texto, reloj real y memoria persistente.
"""
from __future__ import annotations

import asyncio
import tempfile
import unittest
from pathlib import Path

from fastapi.testclient import TestClient

from app.blocks import (
    extract_complete_vocal_prefix,
    parse_synced_speech_segments,
    split_vocal_units,
    verify_vocal_integrity,
)
from app.cognitive.simulations import create_simulation
from app.cognitive.verbal import has_forbidden_speech_artifacts, validate_speech_text
from app.cognitive.viz_engine import (
    compile_visualization_spec,
    infer_dynamic_viz_from_question,
    reset_dynamic_simulation,
    update_dynamic_simulation,
)
from app.main import app
from app.storage import Profile
from app.tools import tool_registry


class TestVocalIntegrityAndStreaming(unittest.TestCase):
    def test_streaming_prefix_never_splits_accented_or_paragraph_boundary_words(self):
        # Escenario exacto que antes rompía "dialéctico", "procesando" y "definí" en chunks SSE
        stream_chunks = [
            "Primero entendamos la intuición geométrica.\n\ndial",
            "éctico es el contraste entre simetría y cambio.\n\nproces",
            "ando los datos con cuidado, defin",
            "í una trayectoria completa sobre el espacio de fases. ",
            "En electromagnetismo y diferenciabilidad nunca debemos partir palabras largas.",
        ]
        buf = ""
        emitted: list[str] = []
        for ch in stream_chunks:
            buf += ch
            prefix, buf = extract_complete_vocal_prefix(buf, min_chars=80)
            if prefix:
                emitted.append(prefix)
        if buf.strip():
            emitted.append(buf.strip())

        full_original = "".join(stream_chunks)
        self.assertTrue(verify_vocal_integrity(full_original, emitted))
        joined_units = " | ".join(emitted)
        for word in ("dialéctico", "procesando", "definí", "electromagnetismo", "diferenciabilidad"):
            self.assertIn(word, joined_units)
            # Jamás aparecer truncada al final de un segmento
            for seg in emitted:
                self.assertFalse(seg.endswith("dial"))
                self.assertFalse(seg.endswith("proces"))
                self.assertFalse(seg.endswith("defin"))

    def test_multilingual_vocal_units_and_expression_cue_stripping(self):
        text_es = (
            "En física teórica estudiamos electromagnetismo, diferenciabilidad, "
            "transformación canónica, ecuación de Schrödinger y razonamiento dialéctico. "
            "Cuando definí el hamiltoniano procesando las ligaduras, todo encajó sin fracturas."
        )
        text_en = (
            "Symplectic integrators such as Velocity Verlet preserve Hamiltonian phase-space volume "
            "over long orbital integrations without artificial secular energy drift."
        )
        text_fr = (
            "La cohérence mathématique et l'équivalence énergétique restent préservées "
            "lorsque l'on discrétise les équations différentielles avec méthode."
        )
        for sample in (text_es, text_en, text_fr):
            units = split_vocal_units(sample, max_chars=95)
            self.assertGreaterEqual(len(units), 2)
            self.assertTrue(verify_vocal_integrity(sample, units))

        # Cues de expresividad [[EXPR:...]] jamás deben llegar al canal verbal
        raw_with_expr = "[[PASO:1]][[EXPR:curiosidad|0.8|equation]] Observa cómo se conserva la energía total."
        cleaned, remaining = validate_speech_text(raw_with_expr)
        self.assertEqual(remaining, [])
        self.assertNotIn("EXPR", cleaned)
        self.assertNotIn("PASO", cleaned)
        self.assertFalse(has_forbidden_speech_artifacts(cleaned))

        # parse_synced_speech_segments extrae expression_cue estructurado y mantiene el texto limpio
        steps = [{"id": "t1-1", "title": "Energía", "parts": [{"block": True, "eq_id": "t1-eq-1"}]}]
        segs = parse_synced_speech_segments(raw_with_expr, steps)
        self.assertEqual(len(segs), 1)
        self.assertEqual(segs[0]["expression_cue"]["intent"], "curiosidad")
        self.assertEqual(segs[0]["expression_cue"]["gaze_target"], "equation")
        self.assertNotIn("[[", segs[0]["spoken"])


class TestEightDisciplinesReactiveLabAndNBody(unittest.TestCase):
    def test_nbody_gravity_dynamic_n_integrators_and_invariants(self):
        # 1) N-cuerpos gravitacional (3 cuerpos figura-8 con Velocity Verlet simpléctico)
        sim3 = infer_dynamic_viz_from_question("Simula un sistema gravitacional de tres cuerpos")
        self.assertIsNotNone(sim3)
        self.assertEqual(sim3["engine"], "nbody_gravity")
        self.assertEqual(sim3["computed_metrics"]["n_bodies"], 3)
        self.assertEqual(sim3["computed_metrics"]["state_dim"], 12)
        self.assertLess(sim3["computed_metrics"]["rel_energy_drift"], 0.02)
        self.assertLess(sim3["computed_metrics"]["momentum_drift"], 1e-8)
        self.assertLess(sim3["computed_metrics"]["angular_momentum_drift"], 1e-4)
        self.assertTrue(sim3["validation_levels"]["invariants_verified"])

        # Cambiar N dinámicamente de 3 a 5 reconstruye el vector de estado (dimensión 20)
        sim5 = update_dynamic_simulation(sim3["id"], {"n_bodies": 5, "preset": "central_planetary", "integrator": "leapfrog"})
        self.assertIsNotNone(sim5)
        self.assertEqual(sim5["computed_metrics"]["n_bodies"], 5)
        self.assertEqual(sim5["computed_metrics"]["state_dim"], 20)
        self.assertEqual(sim5["computed_metrics"]["integrator"], "leapfrog")
        self.assertGreater(sim5["version"], sim3["version"])
        self.assertNotEqual(sim5["svg"], sim3["svg"])

        # Cambiar masas y velocidad inicial altera realmente las posiciones finales
        sim5_fast = update_dynamic_simulation(sim3["id"], {"n_bodies": 5, "preset": "central_planetary", "m1": 2.4, "v_scale": 1.35, "integrator": "rk4"})
        self.assertEqual(sim5_fast["computed_metrics"]["integrator"], "rk4")
        self.assertNotEqual(sim5_fast["computed_metrics"]["final_positions"], sim5["computed_metrics"]["final_positions"])

        # Reset devuelve exactamente al estado base (3 cuerpos, verlet)
        sim_reset = reset_dynamic_simulation(sim3["id"])
        self.assertEqual(sim_reset["computed_metrics"]["n_bodies"], 3)
        self.assertEqual(sim_reset["computed_metrics"]["integrator"], "verlet")

    def test_all_eight_disciplines_react_to_parameter_changes(self):
        # 1. N-cuerpos (2 cuerpos Kepler)
        s1a = infer_dynamic_viz_from_question("órbita de 2 cuerpos gravitacional")
        s1b = update_dynamic_simulation(s1a["id"], {"m1": 2.5, "v_scale": 1.25})
        self.assertNotEqual(s1a["computed_metrics"]["final_positions"], s1b["computed_metrics"]["final_positions"])

        # 2. Intersección 3D (esfera y plano)
        s2a = infer_dynamic_viz_from_question("intersección de esfera y plano")
        s2b = update_dynamic_simulation(s2a["id"], {"R": 4.2, "z0": -1.2})
        self.assertNotEqual(s2a["computed_metrics"]["curve_sample_0"], s2b["computed_metrics"]["curve_sample_0"])
        self.assertAlmostEqual(s2b["computed_metrics"]["plane_z"], -1.2, places=2)

        # 3. Sistema dinámico no lineal (Van der Pol) + cambio de método RK4 -> RK45 adaptativo
        s3a = infer_dynamic_viz_from_question("oscilador de Van der Pol")
        s3b = update_dynamic_simulation(s3a["id"], {"mu": 3.2, "method": "rk45"})
        self.assertEqual(s3b["computed_metrics"]["method"], "rk45")
        self.assertNotEqual(s3a["computed_metrics"]["final_state"], s3b["computed_metrics"]["final_state"])

        # 4. Circuito eléctrico RLC
        s4a = create_simulation("rlc_circuit", {"R": 10.0, "L": 0.2, "C_mF": 2.0})
        s4b = create_simulation("rlc_circuit", {"R": 45.0, "L": 0.8, "C_mF": 5.0})
        self.assertNotEqual(s4a["svg"], s4b["svg"])
        self.assertNotEqual(s4a["summary"], s4b["summary"])

        # 5. Procesamiento de señales FFT
        s5a = infer_dynamic_viz_from_question("análisis espectral FFT")
        s5b = update_dynamic_simulation(s5a["id"], {"f1": 14.0, "f2": 32.0, "a2": 1.8})
        self.assertNotEqual(s5a["computed_metrics"]["peak_freq_hz"], s5b["computed_metrics"]["peak_freq_hz"])

        # 6. Transferencia térmica 1D (EDP con estabilidad CFL)
        s6a = infer_dynamic_viz_from_question("transferencia térmica 1D ecuación del calor")
        s6b = update_dynamic_simulation(s6a["id"], {"alpha": 0.35, "t_end": 3.5})
        self.assertLessEqual(s6b["computed_metrics"]["cfl_r"], 0.5)
        self.assertNotEqual(s6a["computed_metrics"]["t_mid_center"], s6b["computed_metrics"]["t_mid_center"])

        # 7. Oscilador armónico cuántico
        s7a = create_simulation("quantum_harmonic_oscillator", {"n": 0, "omega": 1.0})
        s7b = create_simulation("quantum_harmonic_oscillator", {"n": 3, "omega": 2.2})
        self.assertNotEqual(s7a["svg"], s7b["svg"])
        self.assertNotEqual(s7a["summary"], s7b["summary"])

        # 8. Control / Diagrama de Bode y escalón
        s8a = create_simulation("control_bode_step", {"zeta": 0.2, "wn": 2.0})
        s8b = create_simulation("control_bode_step", {"zeta": 1.4, "wn": 5.0})
        self.assertNotEqual(s8a["svg"], s8b["svg"])
        self.assertNotEqual(s8a["summary"], s8b["summary"])


class TestUniversalKaTeXAndAutonomyAPI(unittest.TestCase):
    def test_universal_katex_in_lab_and_math_endpoint(self):
        # Todas las simulaciones (dinámicas y de catálogo) traen equation_cards con MathML real de KaTeX
        for sim in (
            infer_dynamic_viz_from_question("sistema gravitacional de 3 cuerpos"),
            infer_dynamic_viz_from_question("oscilador amortiguado"),
            create_simulation("quantum_harmonic_oscillator"),
            create_simulation("rlc_circuit"),
        ):
            self.assertTrue(sim.get("equation_cards"), f"Faltan equation_cards en {sim['kind']}")
            for card in sim["equation_cards"]:
                self.assertIn("<math", card.get("mathml", ""), f"Falta MathML KaTeX en {card}")

        with TestClient(app, base_url="http://127.0.0.1:8765") as client:
            # Endpoint universal /api/math/render (escalar, vector, matriz, diferencial, tensor, integral)
            formulas = [
                {"latex": r"E = mc^2", "block": True},
                {"latex": r"\nabla \times \mathbf{E} = -\frac{\partial \mathbf{B}}{\partial t}", "block": True},
                {"latex": r"\begin{pmatrix} 1 & 0 \\ 0 & -1 \end{pmatrix}", "block": True},
                {"latex": r"T^{\mu\nu} = (\rho + p) u^\mu u^\nu + p g^{\mu\nu}", "block": True},
                {"latex": r"\int_0^\infty e^{-x^2}\,dx = \frac{\sqrt{\pi}}{2}", "block": True},
            ]
            resp = client.post("/api/math/render", json={"formulas": formulas})
            self.assertEqual(resp.status_code, 200)
            results = resp.json()["results"]
            self.assertEqual(len(results), len(formulas))
            for item in results:
                self.assertTrue(item["valid"])
                self.assertIn("<math", item["mathml"])

            # API de laboratorio: crear N-cuerpos, actualizar parámetros (v1 -> v2) y reiniciar (v3)
            r_create = client.post("/api/simulations", json={"topic": "sistema gravitacional de 3 cuerpos"})
            self.assertEqual(r_create.status_code, 200)
            spec1 = r_create.json()
            self.assertEqual(spec1["engine"], "nbody_gravity")
            r_upd = client.post(
                f"/api/simulations/{spec1['id']}/parameters",
                json={"kind": spec1["kind"], "parameters": {"n_bodies": 4, "preset": "equal_n_ring", "integrator": "leapfrog"}},
            )
            self.assertEqual(r_upd.status_code, 200)
            spec2 = r_upd.json()
            self.assertEqual(spec2["computed_metrics"]["n_bodies"], 4)
            self.assertGreater(spec2["version"], spec1["version"])

            r_rst = client.post(f"/api/simulations/{spec1['id']}/reset", json={"kind": spec1["kind"]})
            self.assertEqual(r_rst.status_code, 200)
            spec3 = r_rst.json()
            self.assertEqual(spec3["computed_metrics"]["n_bodies"], 3)

    def test_expressive_self_config_tools_and_persistence(self):
        with tempfile.TemporaryDirectory() as td:
            prof = Profile(Path(td) / "test.sqlite3")
            ctx = {"profile": prof}
            plan1 = tool_registry.match_local_autonomous_plan("Sé más expresivo")
            self.assertIsNotNone(plan1)
            self.assertEqual(plan1[0][0], "appearance.set_expressive_intensity")
            asyncio.run(tool_registry.execute(plan1[0][0], plan1[0][1], ctx))

            plan2 = tool_registry.match_local_autonomous_plan("Parpadea menos")
            self.assertIsNotNone(plan2)
            asyncio.run(tool_registry.execute(plan2[0][0], plan2[0][1], ctx))

            cfg = prof.read_appearance_config()
            self.assertAlmostEqual(cfg["expressive_intensity"], 1.45, places=2)
            self.assertAlmostEqual(cfg["blink_rate"], 0.5, places=2)


if __name__ == "__main__":
    unittest.main()
