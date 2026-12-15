"""Pruebas V3 Commit 3 (Secciones 4, 5 y 6):
- Contratos dinámicos estrictos de parámetros (regresión turno 2064d5a010a0).
- Rechazo de claves desconocidas y de actualizaciones sin cambio efectivo.
- Estado canónico unificado del laboratorio (16 campos obligatorios).
- Secuencia incremental completa de Fourier: K=5 -> barrido progresivo K=5..100 -> duplicar sigma1 (0.35 -> 0.70).
"""
from __future__ import annotations

import asyncio
import unittest
from types import SimpleNamespace

from app.cognitive.executive_engine import ExecutiveOperationalState
from app.tools import tool_registry


class _MockLabSession:
    def __init__(self) -> None:
        self.active_simulation = None
        self.active_scientific_topic = ""
        self.app_state = SimpleNamespace(last_lab_simulation=None)
        self.executive = ExecutiveOperationalState()

    def _ensure_executive(self) -> ExecutiveOperationalState:
        return self.executive


class TestV3StrictParamContractsAndFourier(unittest.TestCase):
    def _create_fourier_session(self) -> tuple[_MockLabSession, dict]:
        sess = _MockLabSession()
        res = asyncio.run(
            tool_registry.execute(
                "simulation.create",
                {"topic": "señal aperiódica formada por dos pulsos gaussianos desplazados en Fourier"},
                {"session": sess, "skip_pertinence_guard": True},
            )
        )
        self.assertTrue(res["ok"], res)
        self.assertEqual(res["data"]["kind"], "fourier_generative")
        return sess, res["data"]

    def test_regression_2064d5a010a0_rejects_unknown_parameters_with_valid_schema(self) -> None:
        sess, sim0 = self._create_fourier_session()
        params_before = {p["key"]: p["value"] for p in sim0["parameters"]}
        self.assertEqual(params_before["K_modes"], 24.0)

        # Parámetros inventados exactamente como en el turno real 2064d5a010a0
        bad = asyncio.run(
            tool_registry.execute(
                "simulation.update_parameters",
                {
                    "parameters": {
                        "components_min": 5,
                        "pulse_width_multiplier": 2,
                        "components_max": 100,
                    }
                },
                {"session": sess, "skip_pertinence_guard": True},
            )
        )
        self.assertFalse(bad["ok"])
        self.assertEqual(bad["data"]["error"], "unknown_parameters")
        self.assertCountEqual(
            bad["data"]["unknown_keys"],
            ["components_min", "pulse_width_multiplier", "components_max"],
        )
        self.assertIn("K_modes", bad["data"]["valid_keys"])
        self.assertIn("sigma1", bad["data"]["valid_keys"])
        self.assertIn("sweep", bad["data"]["allowed_ops"])
        self.assertIn("double", bad["data"]["allowed_ops"])

        # El estado previo permanece intacto
        cur_after = {p["key"]: p["value"] for p in sess.active_simulation["parameters"]}
        self.assertEqual(cur_after["K_modes"], 24.0)

    def test_noop_parameter_update_cannot_return_ok(self) -> None:
        sess, _ = self._create_fourier_session()
        noop = asyncio.run(
            tool_registry.execute(
                "simulation.update_parameters",
                {"parameters": {"K_modes": 24}},
                {"session": sess, "skip_pertinence_guard": True},
            )
        )
        self.assertFalse(noop["ok"])
        self.assertEqual(noop["data"]["error"], "no_effective_parameter_change")

    def test_fourier_three_step_incremental_sequence_k5_sweep_5_to_100_and_double_sigma1(self) -> None:
        sess, sim0 = self._create_fourier_session()
        sim_id = sim0["id"]
        v0 = sim0["version"]
        l2_at_24 = sim0["computed_metrics"]["l2_error"]

        # Paso 1: «Reduce el número de componentes espectrales a cinco»
        r1 = asyncio.run(
            tool_registry.execute(
                "simulation.update_parameters",
                {"operations": [{"op": "set", "param": "K_modes", "value": 5}]},
                {"session": sess, "skip_pertinence_guard": True},
            )
        )
        self.assertTrue(r1["ok"], r1)
        d1 = r1["data"]
        self.assertEqual(d1["id"], sim_id)
        self.assertGreater(d1["version"], v0)
        self.assertEqual(d1["after_values"]["K_modes"], 5)
        self.assertAlmostEqual(d1["after_values"]["sigma1"], 0.35, places=5)
        self.assertAlmostEqual(d1["after_values"]["sigma2"], 0.45, places=5)
        l2_at_5 = d1["computed_metrics"]["l2_error"]
        self.assertGreater(l2_at_5, l2_at_24)
        self.assertTrue(r1["ui_events"][0].get("require_ack"))

        # Paso 2: «Ahora aumenta progresivamente hasta cien»
        r2 = asyncio.run(
            tool_registry.execute(
                "simulation.update_parameters",
                {"operations": [{"op": "sweep", "param": "K_modes", "from": 5, "to": 100}]},
                {"session": sess, "skip_pertinence_guard": True},
            )
        )
        self.assertTrue(r2["ok"], r2)
        d2 = r2["data"]
        self.assertEqual(d2["id"], sim_id)
        self.assertGreater(d2["version"], d1["version"])
        self.assertEqual(d2["after_values"]["K_modes"], 100)
        pb = d2["playback"]
        self.assertEqual(pb["kind"], "fourier_frames")
        self.assertTrue(pb["sweep_active"])
        self.assertEqual(pb["sweep_from"], 5)
        self.assertEqual(pb["sweep_to"], 100)
        self.assertEqual(pb["final_k"], 100)
        frames = d2["frames"]
        self.assertGreaterEqual(len(frames), 12)
        self.assertEqual(frames[0]["k_modes"], 5)
        self.assertEqual(frames[-1]["k_modes"], 100)
        # Cada fotograma trae geometría SVG real para consumo efectivo del frontend
        for fr in frames:
            self.assertTrue(fr.get("svg_recon_points"))
            self.assertIsNotNone(fr.get("svg_l2_cx"))
            self.assertIsNotNone(fr.get("svg_l2_cy"))
        # El error L2 evoluciona y desciende desde K=5 hasta K=100
        self.assertLess(frames[-1]["l2_error"], frames[0]["l2_error"])

        # Paso 3: «Duplica el ancho del primer pulso» (sigma1: 0.35 -> 0.70)
        r3 = asyncio.run(
            tool_registry.execute(
                "simulation.update_parameters",
                {"operations": [{"op": "double", "param": "sigma1"}]},
                {"session": sess, "skip_pertinence_guard": True},
            )
        )
        self.assertTrue(r3["ok"], r3)
        d3 = r3["data"]
        self.assertEqual(d3["id"], sim_id)
        self.assertGreater(d3["version"], d2["version"])
        self.assertAlmostEqual(d3["after_values"]["sigma1"], 0.70, places=5)
        # Los demás parámetros y la identidad se conservan intactos
        self.assertEqual(d3["after_values"]["K_modes"], 100)
        self.assertAlmostEqual(d3["after_values"]["sigma2"], 0.45, places=5)
        self.assertAlmostEqual(d3["after_values"]["A1"], 1.0, places=5)
        self.assertAlmostEqual(d3["after_values"]["A2"], 0.85, places=5)

    def test_canonical_lab_artifact_contains_all_sixteen_mandatory_fields(self) -> None:
        sess, sim0 = self._create_fourier_session()
        canon = sess.executive.canonical_lab_artifact
        self.assertIsNotNone(canon)
        required_16 = (
            "artifact_id", "scene_id", "simulation_id", "revision",
            "renderer", "scientific_kind", "original_request", "governing_equations",
            "parameters", "units", "current_time", "animation_state",
            "selected_tab", "visibility", "computed_metrics", "last_verified_revision",
        )
        for field_name in required_16:
            self.assertIn(field_name, canon, f"Falta campo canónico {field_name}")
        self.assertEqual(canon["artifact_id"], sim0["id"])
        self.assertEqual(canon["renderer"], "fourier_svg_frames")
        self.assertEqual(canon["scientific_kind"], "fourier_generative")
        self.assertEqual(canon["parameters"]["K_modes"], 24.0)


if __name__ == "__main__":
    unittest.main()
