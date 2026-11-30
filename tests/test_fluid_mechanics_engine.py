"""Pruebas de aceptación, convergencia y regresión del motor de mecánica de fluidos de SERAPH.

Verifica:
1. Venturi ideal horizontal (Bernoulli + continuidad, g = 9.81 m/s²).
2. Tubería circular laminar (Darcy–Weisbach ≡ Hagen–Poiseuille, Δp ≈ 40.7437 Pa).
3. Bomba didáctica H_b = 30 - 0.02 q² vs sistema H_s = 6 + 0.04 q² (Q = 20 L/s, H = 22 m, P_hid = 4.316 kW, P_eje = 5.755 kW).
4. NPSHa desde depósito abierto + concordancia con brida + efecto de +1 m de pérdida en aspiración.
5. Canal plano de Poiseuille 2D (u_centro = 0.0015 m/s, u_media = 0.0010 m/s, paredes = 0, convergencia monótona).
6. Cavidad cuadrada con tapa móvil a Re = 100 comparada con Ghia, Ghia & Shin (1982).
7. Regresiones: L/s ↔ m³/h, presión manométrica ↔ absoluta, falta de NPSHr, sin punto de operación,
   serie/paralelo, transición/flujo inverso, estrangulamiento aspiración vs descarga, cancelación 2D y flujo de herramientas.
"""
from __future__ import annotations

import asyncio
import math
import os
import time
import unittest

from app.cognitive.fluids_1d import (
    DEFAULT_DIDACTIC_PUMP,
    G_DEFAULT,
    compute_npsh_analysis,
    convert_flow,
    convert_pressure,
    darcy_friction_factor,
    evaluate_pump_station,
    pipe_segment_losses,
    solve_circuit_1d,
    solve_ideal_bernoulli,
    solve_pump_system_analytical,
)
from app.cognitive.fluids_2d import (
    fluid_2d_jobs,
    run_poiseuille_mesh_convergence,
    sample_probe_2d,
    solve_lid_driven_cavity_2d,
    solve_poiseuille_2d,
)
from app.tools import tool_registry


class FluidMechanicsAcceptanceTests(unittest.TestCase):
    # ------------------------------------------------------------------
    # Caso 1: Venturi ideal horizontal
    # ------------------------------------------------------------------
    def test_01_venturi_ideal_horizontal(self):
        res = solve_ideal_bernoulli(
            rho=1000.0,
            g=9.81,
            alpha1=1.0,
            alpha2=1.0,
            z1_m=0.0,
            z2_m=0.0,
            p1_pa=200000.0,
            v1_m_s=1.0,
            v2_m_s=2.0,
        )
        # Esperado independiente: Δp = 0.5 * ρ * (V1² - V2²) = 0.5 * 1000 * (1 - 4) = -1500 Pa
        self.assertAlmostEqual(res["delta_p_pa"], -1500.0, places=9)
        self.assertAlmostEqual(res["delta_total_head_m"], 0.0, places=12)

    # ------------------------------------------------------------------
    # Caso 2: Tubería circular laminar (Darcy–Weisbach ≡ Hagen–Poiseuille)
    # ------------------------------------------------------------------
    def test_02_laminar_pipe_hagen_poiseuille(self):
        L, D, mu, rho, Q = 10.0, 0.01, 0.001, 1000.0, 1e-6
        res = pipe_segment_losses(Q, length_m=L, diameter_m=D, roughness_m=0.0, k_minor=0.0, rho=rho, mu=mu, g=9.81)
        dp_hp_exact = 128.0 * mu * L * Q / (math.pi * (D ** 4))  # 40.74366543... Pa
        self.assertEqual(res["regime"], "laminar")
        self.assertAlmostEqual(res["darcy_f"], 64.0 / res["reynolds"], places=12)
        self.assertAlmostEqual(res["delta_p_pa"], dp_hp_exact, places=8)
        self.assertAlmostEqual(res["delta_p_pa"], 40.743665, places=5)

    # ------------------------------------------------------------------
    # Caso 3: Bomba didáctica y sistema analítico
    # ------------------------------------------------------------------
    def test_03_didactic_pump_and_system_operating_point(self):
        res = solve_pump_system_analytical(
            pump_poly_h_l_s=[30.0, 0.0, -0.02],
            system_poly_h_l_s=[6.0, 0.0, 0.04],
            rho=1000.0,
            g=9.81,
            eta=0.75,
        )
        self.assertTrue(res["ok"])
        self.assertAlmostEqual(res["q_op_l_s"], 20.0, places=5)
        self.assertAlmostEqual(res["h_op_m"], 22.0, places=5)
        self.assertAlmostEqual(res["hydraulic_power_kw"], 4.3164, places=4)
        self.assertAlmostEqual(res["shaft_power_kw"], 5.7552, places=4)

    # ------------------------------------------------------------------
    # Caso 4: NPSHa, NPSHr, margen, concordancia de rutas y +1 m de pérdida
    # ------------------------------------------------------------------
    def test_04_npsh_open_tank_and_flange_consistency(self):
        n1 = compute_npsh_analysis(
            p_surface_abs_pa=101325.0,
            p_vapor_pa=2340.0,
            rho=1000.0,
            g=9.81,
            z_surface_m=0.0,
            z_pump_ref_m=2.0,
            h_loss_suction_m=1.5,
            v_suction_m_s=1.4,
            npshr_m=4.0,
        )
        expected_npsha = (101325.0 - 2340.0) / (1000.0 * 9.81) - 2.0 - 1.5  # 6.590214...
        self.assertAlmostEqual(n1["npsha_m"], expected_npsha, places=6)
        self.assertAlmostEqual(n1["margin_m"], expected_npsha - 4.0, places=6)
        self.assertTrue(n1["routes_agree"])
        self.assertLess(n1["routes_agreement_diff_m"], 1e-10)

        # Añadir 1 m de pérdida en aspiración a caudal fijo: NPSHa y margen bajan exactamente 1 m; NPSHr no cambia
        n2 = compute_npsh_analysis(
            p_surface_abs_pa=101325.0,
            p_vapor_pa=2340.0,
            rho=1000.0,
            g=9.81,
            z_surface_m=0.0,
            z_pump_ref_m=2.0,
            h_loss_suction_m=2.5,
            v_suction_m_s=1.4,
            npshr_m=4.0,
        )
        self.assertAlmostEqual(n1["npsha_m"] - n2["npsha_m"], 1.0, places=9)
        self.assertAlmostEqual(n1["margin_m"] - n2["margin_m"], 1.0, places=9)
        self.assertEqual(n2["npshr_m"], 4.0)

    # ------------------------------------------------------------------
    # Caso 5: Canal plano de Poiseuille 2D + convergencia de malla
    # ------------------------------------------------------------------
    def test_05_poiseuille_2d_and_mesh_convergence(self):
        conv = run_poiseuille_mesh_convergence(height_m=0.01, mu=0.001, rho=1000.0, dp_dx_neg_pa_m=0.12, grids=(12, 24, 48))
        self.assertTrue(conv["ok"])
        self.assertTrue(conv["monotone_convergence"])
        finest = conv["rows"][-1]
        self.assertAlmostEqual(finest["u_center_m_s"], 0.0015, places=5)
        self.assertAlmostEqual(finest["u_mean_m_s"], 0.0010, places=5)
        self.assertLess(finest["rel_l2_pct"], 0.1)
        self.assertLess(finest["max_div"], 1e-12)

        # Verificar condición de paredes nulas y sonda
        r32 = solve_poiseuille_2d(height_m=0.01, mu=0.001, rho=1000.0, dp_dx_neg_pa_m=0.12, ny=32, nx=16)
        self.assertEqual(r32["verification"]["wall_velocity_bot_m_s"], 0.0)
        self.assertEqual(r32["verification"]["wall_velocity_top_m_s"], 0.0)
        pr = sample_probe_2d(r32, 0.5, 0.5)
        self.assertAlmostEqual(pr["u_m_s"], 0.0015, delta=3e-5)

    # ------------------------------------------------------------------
    # Caso 6: Cavidad con tapa móvil a Re = 100 vs Ghia, Ghia & Shin (1982)
    # ------------------------------------------------------------------
    def test_06_lid_driven_cavity_re100_ghia(self):
        res = solve_lid_driven_cavity_2d(reynolds=100.0, n=33, max_steps=2600)
        self.assertTrue(res["ok"])
        self.assertTrue(res["numerics"]["converged"])
        self.assertLess(res["numerics"]["max_divergence"], 1e-12)
        gh = res["ghia_comparison"]
        self.assertIsNotNone(gh)
        self.assertLess(gh["u_l2_error"], 0.01)
        self.assertLess(gh["v_l2_error"], 0.015)
        self.assertAlmostEqual(gh["vortex_center_xy"][0], 0.6172, delta=0.04)
        self.assertAlmostEqual(gh["vortex_center_xy"][1], 0.7344, delta=0.04)

    # ------------------------------------------------------------------
    # Regresiones: unidades, falta de NPSHr, sin intersección, serie/paralelo, cancelación y herramientas
    # ------------------------------------------------------------------
    def test_07_regressions_units_edges_and_pump_configs(self):
        # L/s <-> m³/h
        self.assertAlmostEqual(convert_flow(20.0, "L/s", "m3/h"), 72.0, places=9)
        self.assertAlmostEqual(convert_flow(72.0, "m3/h", "L/s"), 20.0, places=9)
        # Presión manométrica <-> absoluta
        self.assertAlmostEqual(convert_pressure(0.0, "kPa", "kPa", from_ref="gauge", to_ref="absolute"), 101.325, places=6)
        self.assertAlmostEqual(convert_pressure(2.0, "bar", "kPa", from_ref="gauge", to_ref="absolute"), 301.325, places=6)
        self.assertAlmostEqual(convert_pressure(101325.0, "Pa", "bar", from_ref="absolute", to_ref="gauge"), 0.0, places=9)

        # Falta de curva NPSHr
        no_npshr = compute_npsh_analysis(
            p_surface_abs_pa=101325.0, p_vapor_pa=2340.0, rho=1000.0, g=9.81,
            z_surface_m=0.0, z_pump_ref_m=2.0, h_loss_suction_m=1.5, npshr_m=None,
        )
        self.assertEqual(no_npshr["status"], "npshr_missing")
        self.assertIsNone(no_npshr["margin_m"])
        self.assertAlmostEqual(no_npshr["npsha_m"], 6.590214, places=4)

        # Ausencia de punto de operación (z2 = 50 m > H_shutoff = 34 m)
        no_op = solve_circuit_1d({"z2_m": 50.0})
        self.assertFalse(no_op["operating_point"]["ok"])
        self.assertEqual(no_op["operating_point"]["status"], "no_intersection_head_too_high")

        # Bombas en serie (suman carga al mismo Q) y en paralelo (suman caudal a misma H)
        q_test = 0.012
        single = evaluate_pump_station(DEFAULT_DIDACTIC_PUMP, q_test, config="single", n_pumps=1)
        series = evaluate_pump_station(DEFAULT_DIDACTIC_PUMP, q_test, config="series", n_pumps=2)
        parallel = evaluate_pump_station(DEFAULT_DIDACTIC_PUMP, q_test * 2.0, config="parallel", n_pumps=2)
        self.assertAlmostEqual(series["h_m"], 2.0 * single["h_m"], places=6)
        self.assertAlmostEqual(parallel["h_m"], single["h_m"], places=6)

        # Límite caudal cero, zona de transición e inversión de flujo
        f0 = darcy_friction_factor(0.0, 1e-4)
        self.assertEqual(f0["regime"], "reposo")
        self.assertEqual(f0["f"], 0.0)
        f_tr = darcy_friction_factor(3000.0, 1e-4)
        self.assertEqual(f_tr["regime"], "transición")
        self.assertTrue(f_tr["transition_warning"])
        rev = pipe_segment_losses(-0.005, length_m=10.0, diameter_m=0.1, rho=1000.0, mu=0.001)
        self.assertTrue(rev["flow_reversed"])
        self.assertLess(rev["h_total_m"], 0.0)

    def test_08_discharge_vs_suction_throttling_and_tool_workflow(self):
        # Prueba de uso completa del primer párrafo vía herramientas (mismo experimento abierto)
        class _DummySession:
            active_simulation = None
            fluid_state = None
            fluid_state_rev = 0
            fluid_current_1d = None
            fluid_previous_1d = None
            fluid_current_2d = None
            active_scientific_topic = ""
            app_state = None

        sess = _DummySession()
        ctx = {"session": sess, "profile": None, "providers": None}

        p1 = "SERAPH, simulá dos depósitos conectados por una tubería y una bomba. Mostrame dónde se pierde la carga."
        plan1 = tool_registry.match_local_autonomous_plan(p1)
        self.assertIsNotNone(plan1)
        self.assertEqual(plan1[0][0], "fluid.create_circuit")
        r1 = asyncio.run(tool_registry.execute(plan1[0][0], plan1[0][1], ctx))
        self.assertTrue(r1["ok"])
        sim_id_1 = r1["data"]["simulation"]["id"]
        q_before = r1["data"]["fluid_1d"]["operating_point"]["q_l_s"]
        h_before = r1["data"]["fluid_1d"]["operating_point"]["h_op_m"]
        m_before = r1["data"]["fluid_1d"]["npsh"]["margin_m"]

        p2 = "Ahora cerrá parcialmente la válvula de descarga y explicame cómo cambian el caudal, el punto de operación y el margen de NPSH"
        plan2 = tool_registry.match_local_autonomous_plan(p2)
        self.assertIsNotNone(plan2)
        self.assertEqual(plan2[0][0], "fluid.modify_circuit")
        r2 = asyncio.run(tool_registry.execute(plan2[0][0], plan2[0][1], ctx))
        self.assertTrue(r2["ok"])
        # Debe modificar el MISMO experimento abierto
        self.assertEqual(r2["data"]["simulation"]["id"], sim_id_1)
        f2 = r2["data"]["fluid_1d"]
        self.assertIn("discharge_valve", f2["highlighted_components"])
        self.assertIn("pump", f2["highlighted_components"])
        # Estrangular descarga: Q baja, H_op sube, margen de NPSH aumenta
        self.assertLess(f2["operating_point"]["q_l_s"], q_before)
        self.assertGreater(f2["operating_point"]["h_op_m"], h_before)
        self.assertGreater(f2["npsh"]["margin_m"], m_before)
        self.assertIsNotNone(f2["comparison"])

        # Comparar contra estrangulamiento de ASPIRACIÓN: reduce NPSHa respecto al caso base sin estrangular
        s_base = solve_circuit_1d({"suction_valve_opening_pct": 100.0, "discharge_valve_opening_pct": 100.0})
        s_suct = solve_circuit_1d({"suction_valve_opening_pct": 20.0, "discharge_valve_opening_pct": 100.0})
        self.assertLess(s_suct["npsh"]["npsha_m"], s_base["npsh"]["npsha_m"])

    def test_09_navier_stokes_2d_background_cancellation(self):
        st = fluid_2d_jobs.start_job("lid_driven_cavity", {"reynolds": 100.0, "n": 65, "max_steps": 4000}, session_key="test-cancel")
        jid = st["job_id"]
        time.sleep(0.05)
        c = fluid_2d_jobs.cancel(jid)
        self.assertTrue(c["cancelled"])
        time.sleep(0.15)
        st2 = fluid_2d_jobs.get_status(jid)
        self.assertEqual(st2["status"], "cancelled")


if __name__ == "__main__":
    unittest.main(verbosity=2)
