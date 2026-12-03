"""Acceptance tests for SERAPH Universal Speech Refinement & Differential Calculus Engine."""

from __future__ import annotations

import asyncio
import unittest

import sympy as sp
from fastapi.testclient import TestClient

from app.cognitive.calculus_engine import (
    CalculusWorkbenchState,
    analyze_and_build_workbench,
    compute_derivative_analysis,
    compute_limit_analysis,
    parse_safe_expression,
    sample_curve_discontinuity_safe,
    summarize_calculus_state_for_prompt,
)
from app.cognitive.channel_guard import MessageChannel
from app.cognitive.speech import split_speech_clauses
from app.cognitive.usse import NarrationMode, disambiguate_ambiguous_characters, usse
from app.main import app
from app.tools import ToolRegistry


class _DummySession:
    def __init__(self):
        self.calculus_state = None
        self.calculus_payload = None
        self.ui_commands = []

    def update_calculus_state(self, state_dict, payload=None):
        self.calculus_state = state_dict
        if payload is not None:
            self.calculus_payload = payload

    async def send_ui_command(self, **kwargs):
        self.ui_commands.append(kwargs)


class SpeechRefinementTests(unittest.TestCase):
    def test_disambiguate_hyphens_ranges_negatives_and_subtractions(self):
        comp = disambiguate_ambiguous_characters("En el espacio-tiempo y las ecuaciones de Euler-Lagrange.")
        self.assertNotIn("menos", comp.lower())
        self.assertIn("espacio", comp.lower())
        self.assertIn("tiempo", comp.lower())

        rng = disambiguate_ambiguous_characters("El intervalo es 2–5 metros.")
        self.assertIn("de 2 a 5", rng.lower())

        sub = disambiguate_ambiguous_characters("Evaluamos 4.41 - 4 = 0.41 y el punto -5.")
        self.assertIn("menos", sub.lower())
        self.assertIn("4.41", sub)
        self.assertIn("0.41", sub)

        em = disambiguate_ambiguous_characters("La derivada —pendiente instantánea— mide el cambio.")
        self.assertNotIn("—", em)
        self.assertNotIn("menos", em.lower())

    def test_disambiguate_primes_vs_arcminutes_and_unknown_unicode(self):
        deriv = disambiguate_ambiguous_characters("Si f'(x) = 3x² - 3 y f''(x) = 6x en x_0.")
        self.assertIn("prima", deriv.lower())
        self.assertTrue("segunda" in deriv.lower() or "doble prima" in deriv.lower())
        self.assertIn("sub 0", deriv.lower())

        astro = disambiguate_ambiguous_characters("Declinación −20° 50′ 13.7″.")
        self.assertNotIn("prima", astro.lower())
        astro_full = usse.process(
            "Declinación −20° 50′ 13.7″.",
            channel=MessageChannel.SPEECH_CONTENT,
            provider="fish",
            lang="es",
            mode=NarrationMode.NATURAL,
        )
        self.assertTrue(astro_full.passed)
        self.assertNotIn("prima", astro_full.speech_text.lower())
        self.assertIn("grados", astro_full.speech_text.lower())
        self.assertIn("minutos", astro_full.speech_text.lower())
        self.assertIn("segundos de arco", astro_full.speech_text.lower())

        weird = usse.process(
            "Consideremos el operador ⨂ sobre la variedad ∅ y ⊥.",
            channel=MessageChannel.SPEECH_CONTENT,
            provider="fish",
            lang="es",
            mode=NarrationMode.NATURAL,
        )
        self.assertTrue(weird.passed)
        self.assertNotIn("⨂", weird.speech_text)
        self.assertNotIn("∅", weird.speech_text)
        self.assertNotIn("⊥", weird.speech_text)

    def test_speech_clauses_single_pass_clean_calculus_spanish(self):
        raw = "Para $f(x) = x^3 - 3x$, la derivada $f'(x) = 3x^2 - 3$ se anula en $x = -1$ y $x = 1$. En el intervalo 2–5 es estrictamente creciente."
        res = usse.process(
            raw,
            channel=MessageChannel.SPEECH_CONTENT,
            provider="fish",
            lang="es",
            mode=NarrationMode.EXACT_MATH,
            detailed=True,
        )
        self.assertTrue(res.passed)
        clauses = split_speech_clauses(res.speech_text, limit=360)
        self.assertGreaterEqual(len(clauses), 1)
        joined = " ".join(clauses)
        for forbidden in ("$", "\\", "^", "–"):
            self.assertNotIn(forbidden, joined)
        self.assertIn("menos", joined.lower())
        self.assertIn("de 2 a 5", joined.lower())

    def test_exponents_and_no_spelled_word_mangling(self):
        cases = [
            "Derivamos $x^2$, $x^3$, $x^4$, $x^5$, $x^n$ y $x^{-2}$.",
            "La función es f(x) = x**3 - 3*x.",
            "La función es f(x) = x³ - 3x.",
            "El límite $\\lim_{x \\to 1} \\frac{x^3 - 1}{x - 1} = 3$.",
        ]
        for txt in cases:
            res = usse.process(txt, channel=MessageChannel.SPEECH_CONTENT, provider="fish", lang="es", mode=NarrationMode.NATURAL)
            self.assertTrue(res.passed)
            low = res.speech_text.lower()
            self.assertNotIn("anyx", low)
            self.assertNotIn("ele3", low)
            self.assertNotIn("elevado a 3", low)
            self.assertNotIn("límite límite", low)
            self.assertIn("equis al cubo", low)


class CalculusEngineTests(unittest.TestCase):
    def test_safe_parser_rejects_code_injection(self):
        for bad in (
            "__import__('os').system('echo hack')",
            "eval('2+2')",
            "exec('x=1')",
            "x.__class__.__mro__",
            "open('/etc/passwd')",
        ):
            with self.assertRaises(ValueError):
                parse_safe_expression(bad)

    def test_discontinuity_safe_sampling_avoids_false_vertical_bridge(self):
        expr, _ = parse_safe_expression("1/(x - 1)")
        x_sym = sp.Symbol("x", real=True)
        sampled = sample_curve_discontinuity_safe(expr, x_sym, -3.0, 5.0, n_points=320, singularities_x=[1.0])
        segs = sampled["segments"]
        self.assertGreaterEqual(len(segs), 2)
        for seg in segs:
            xs = [pt[0] for pt in seg]
            self.assertFalse(min(xs) < 0.95 and max(xs) > 1.05)

    def test_limits_removable_jump_asymptote_and_infinity(self):
        rem = compute_limit_analysis("(x**2 - 1)/(x - 1)", point="1", var="x")
        self.assertTrue(rem["ok"])
        self.assertTrue(rem["bilateral_exists"])
        self.assertAlmostEqual(rem["bilateral_numeric"], 2.0, places=4)
        self.assertEqual(rem["continuity"], "discontinuidad_evitable_hueco")

        jmp = compute_limit_analysis("Abs(x)/x", point="0", var="x")
        self.assertTrue(jmp["ok"])
        self.assertFalse(jmp["bilateral_exists"])
        self.assertAlmostEqual(jmp["left_numeric"], -1.0, places=4)
        self.assertAlmostEqual(jmp["right_numeric"], 1.0, places=4)
        self.assertEqual(jmp["continuity"], "discontinuidad_de_salto")

        va = compute_limit_analysis("1/(x - 1)", point="1", var="x")
        self.assertTrue(va["ok"])
        self.assertFalse(va["bilateral_exists"])
        self.assertEqual(va["continuity"], "discontinuidad_infinita_asintota_vertical")

        inf = compute_limit_analysis("(2*x**2 + 1)/(x**2 + 3)", point="+oo", var="x")
        self.assertTrue(inf["ok"])
        self.assertAlmostEqual(inf["limit_numeric"], 2.0, places=4)

    def test_derivatives_higher_order_implicit_and_multivariable(self):
        d1 = compute_derivative_analysis("x**3 - 3*x", var="x", order=1, point=1.0, include_definition_limit=True)
        self.assertTrue(d1["ok"])
        self.assertEqual(d1["derivative_str"], "3*x**2 - 3")
        self.assertTrue(bool(d1["definition_limit_latex"]))

        d2 = compute_derivative_analysis("x**3 - 3*x", var="x", order=2, point=1.0)
        self.assertTrue(d2["ok"])
        self.assertEqual(d2["derivative_str"], "6*x")
        self.assertAlmostEqual(d2["at_point"]["deriv_x0"], 6.0, places=4)

        imp = compute_derivative_analysis("", implicit_equation="x**2 + y**2 = 25")
        self.assertTrue(imp["ok"])
        self.assertEqual(imp["kind"], "implicit_derivative")
        self.assertIn("-x/y", imp["derivative_str"].replace(" ", ""))

        mv = compute_derivative_analysis("x**2 - y**2", var="x")
        self.assertTrue(mv["ok"])
        self.assertIsNotNone(mv["gradient"])
        self.assertIn("2 x", mv["gradient"]["df_dx_latex"])
        self.assertIn("- 2 y", mv["gradient"]["df_dy_latex"])

    def test_workbench_analysis_critical_inflection_secant_taylor_mvt_kinematics_3d(self):
        st = CalculusWorkbenchState(
            expr="x**3 - 3*x",
            x0=1.0,
            h=1.0,
            show_derivative=True,
            show_second_derivative=True,
            show_tangent=True,
            show_secant=True,
            show_critical=True,
            show_inflection=True,
            highlight_region="increasing",
        )
        wb1 = analyze_and_build_workbench(st)
        self.assertTrue(wb1["ok"])
        self.assertEqual(wb1["mode"], "single_variable_2d")
        crit_xs = sorted(cp["x"] for cp in wb1["numeric"]["critical_points"])
        self.assertEqual(len(crit_xs), 2)
        self.assertAlmostEqual(crit_xs[0], -1.0, places=3)
        self.assertAlmostEqual(crit_xs[1], 1.0, places=3)
        infl_xs = [ip["x"] for ip in wb1["numeric"]["inflection_points"]]
        self.assertEqual(len(infl_xs), 1)
        self.assertAlmostEqual(infl_xs[0], 0.0, places=3)
        self.assertGreaterEqual(len(wb1["plot_data"]["highlighted_intervals"]), 2)

        err_large = wb1["numeric"]["secant"]["slope_error"]
        wb_small = analyze_and_build_workbench(CalculusWorkbenchState(expr="x**3 - 3*x", x0=1.0, h=0.05, show_secant=True))
        err_small = wb_small["numeric"]["secant"]["slope_error"]
        self.assertLess(err_small, err_large)

        wb_param = analyze_and_build_workbench(CalculusWorkbenchState(expr="a*sin(w*x)", params={"a": 2.0, "w": 3.0}, x0=0.0))
        self.assertAlmostEqual(wb_param["numeric"]["f1_x0"], 6.0, places=2)

        wb_taylor = analyze_and_build_workbench(CalculusWorkbenchState(expr="sin(x)", x0=0.0, taylor_order=5))
        self.assertEqual(wb_taylor["numeric"]["taylor"]["order"], 5)
        self.assertIn("120", wb_taylor["numeric"]["taylor"]["latex"])

        wb_rolle = analyze_and_build_workbench(CalculusWorkbenchState(expr="x**2", mvt_interval=[-2.0, 2.0]))
        self.assertEqual(wb_rolle["numeric"]["mvt"]["theorem"], "Rolle")
        self.assertTrue(any(abs(cp["c"] - 0.0) < 1e-3 for cp in wb_rolle["numeric"]["mvt"]["c_points"]))

        wb_mvt = analyze_and_build_workbench(CalculusWorkbenchState(expr="x**2", mvt_interval=[0.0, 2.0]))
        self.assertIn("Valor Medio", wb_mvt["numeric"]["mvt"]["theorem"])
        self.assertTrue(any(abs(cp["c"] - 1.0) < 1e-3 for cp in wb_mvt["numeric"]["mvt"]["c_points"]))

        wb_kin = analyze_and_build_workbench(
            CalculusWorkbenchState(expr="4.9*t**2", var="t", x0=2.0, physical_context="kinematics")
        )
        self.assertIsNotNone(wb_kin["numeric"]["kinematics"])
        self.assertAlmostEqual(wb_kin["numeric"]["kinematics"]["at_x0"]["velocity_m_s"], 19.6, places=1)
        self.assertAlmostEqual(wb_kin["numeric"]["kinematics"]["at_x0"]["acceleration_m_s2"], 9.8, places=1)

        wb_3d = analyze_and_build_workbench(CalculusWorkbenchState(expr="x**2 - y**2"))
        self.assertEqual(wb_3d["mode"], "multivariable_3d")
        self.assertTrue(wb_3d["surface_3d"]["x"])
        self.assertTrue(wb_3d["surface_3d"]["z"])

    def test_transformations_lab_affine_degenerate_and_non_affine(self):
        # Affine g(x) = -2*f(2*(x - 1)) + 3 on x**2
        wb_aff = analyze_and_build_workbench(
            CalculusWorkbenchState(
                expr="x**2",
                lab_mode="transformations",
                transform_enabled=True,
                transform_kind="affine",
                transform_A=-2.0,
                transform_B=2.0,
                transform_H=1.0,
                transform_K=3.0,
            )
        )
        tr = wb_aff["transformation"]
        self.assertIsNotNone(tr)
        self.assertFalse(tr["degenerate"])
        self.assertTrue(tr["g_segments"])
        self.assertTrue(any("Reflexión" in n for n in tr["notes"]))

        # Degenerate A = 0
        wb_deg = analyze_and_build_workbench(
            CalculusWorkbenchState(expr="sin(x)", lab_mode="transformations", transform_A=0.0, transform_K=2.0)
        )
        self.assertTrue(wb_deg["transformation"]["degenerate"])

        # Non-affine: |f(x)|, f(|x|), compose, inverse, quotient
        for kind in ("abs_outer", "abs_inner", "compose", "inverse", "quotient"):
            wb_na = analyze_and_build_workbench(
                CalculusWorkbenchState(
                    expr="x**3 - x" if kind != "inverse" else "2*x + 1",
                    lab_mode="transformations",
                    transform_kind=kind,
                    transform_aux_expr="x**2 + 1",
                )
            )
            self.assertTrue(wb_na["transformation"]["g_segments"], f"Empty segments for transform {kind}")

    def test_limits_lab_piecewise_oscillatory_and_epsilon_delta(self):
        # Piecewise with jump discontinuity at x = 0
        wb_pw = analyze_and_build_workbench(
            CalculusWorkbenchState(
                expr="x < 0: x**2; x >= 0: x + 1",
                lab_mode="limits",
                limit_point="0",
                limit_delta_left=0.2,
                limit_delta_right=0.2,
            )
        )
        la = wb_pw["limits_lab"]["analysis"]
        self.assertFalse(la["bilateral_exists"])
        self.assertAlmostEqual(la["left_numeric"], 0.0, places=4)
        self.assertAlmostEqual(la["right_numeric"], 1.0, places=4)
        self.assertEqual(la["continuity"], "discontinuidad_de_salto")
        self.assertTrue(wb_pw["plot_data"]["open_circles"])
        self.assertTrue(wb_pw["plot_data"]["closed_circles"])

        # Oscillatory sin(1/x) at 0
        osc = compute_limit_analysis("sin(1/x)", point="0", var="x")
        self.assertTrue(osc["oscillatory"])
        self.assertFalse(osc["bilateral_exists"])
        self.assertEqual(osc["continuity"], "discontinuidad_esencial_oscilatoria")

        # Removable hole (x**2 - 1)/(x - 1) at 1 + epsilon-delta band
        wb_ed = analyze_and_build_workbench(
            CalculusWorkbenchState(
                expr="(x**2 - 1)/(x - 1)",
                lab_mode="limits",
                limit_point="1",
                epsilon_delta_enabled=True,
                epsilon=0.5,
                delta=0.2,
            )
        )
        self.assertEqual(wb_ed["limits_lab"]["analysis"]["indeterminate_form"], "0/0")
        ed = wb_ed["limits_lab"]["epsilon_delta"]
        self.assertIsNotNone(ed)
        self.assertTrue(ed["all_sampled_within_epsilon"])
        self.assertIn("no sustituye una demostración", ed["formal_disclaimer"].lower())

    def test_curvature_vs_second_derivative_and_x4_not_inflection(self):
        # x^4 has f''(0) = 0 WITHOUT sign change -> NOT an inflection point!
        wb_x4 = analyze_and_build_workbench(CalculusWorkbenchState(expr="x**4", x0=0.0))
        self.assertEqual(wb_x4["properties"]["parity"], "par")
        self.assertEqual(len(wb_x4["numeric"]["inflection_points"]), 0)
        self.assertTrue(any(abs(p["x"]) < 1e-4 for p in wb_x4["numeric"]["flat_second_deriv_points"]))

        # x^2 at x0 = 1: f''(1) = 2, curvature κ(1) = 2 / 5^(3/2) ≈ 0.178885 != 2
        wb_x2 = analyze_and_build_workbench(CalculusWorkbenchState(expr="x**2", x0=1.0))
        self.assertAlmostEqual(wb_x2["numeric"]["f2_x0"], 2.0, places=4)
        self.assertAlmostEqual(wb_x2["numeric"]["curvature_k"], 2.0 / (5.0 ** 1.5), places=4)
        self.assertNotAlmostEqual(wb_x2["numeric"]["f2_x0"], wb_x2["numeric"]["curvature_k"], places=2)

        # sin(x): odd parity + period 2*pi + multi-order Taylor comparison
        wb_sin = analyze_and_build_workbench(CalculusWorkbenchState(expr="sin(x)", lab_mode="approximations", x0=0.0))
        self.assertEqual(wb_sin["properties"]["parity"], "impar")
        self.assertIn("pi", wb_sin["properties"]["period_latex"])
        self.assertGreaterEqual(len(wb_sin["numeric"]["taylor_comparisons"]), 3)


class CalculusToolsAndApiTests(unittest.TestCase):
    def test_all_15_calculus_tools_and_session_sync(self):
        reg = ToolRegistry()
        expected_tools = [
            "calculus.create_function",
            "calculus.analyze_function",
            "calculus.compute_limit",
            "calculus.compute_derivative",
            "calculus.plot_expression",
            "calculus.modify_parameter",
            "calculus.set_viewport",
            "calculus.create_tangent",
            "calculus.create_secant",
            "calculus.highlight_region",
            "calculus.animate_parameter",
            "calculus.pause_simulation",
            "calculus.compare_expressions",
            "calculus.explain_current_state",
            "calculus.reset_visualization",
            "calculus.set_mode",
            "calculus.configure_transformation",
            "calculus.explore_limit",
            "calculus.set_epsilon_delta",
        ]
        for name in expected_tools:
            self.assertIn(name, reg._tools, f"Missing calculus tool: {name}")

        fams = reg.families_for_query("Grafica la función x^3 - 3x y calcula sus puntos críticos")
        self.assertIn("calculus", fams)

        sess = _DummySession()
        ctx = {"session": sess}

        async def _run_sequence():
            r1 = await reg.execute("calculus.create_function", {"expr": "a*x**3 - 3*x", "params": {"a": 1.0}, "x0": 1.0}, ctx)
            self.assertTrue(r1["ok"])
            r2 = await reg.execute("calculus.analyze_function", {"show_inflection": True}, ctx)
            self.assertTrue(r2["ok"])
            r3 = await reg.execute("calculus.compute_limit", {"expr": "(x**2 - 1)/(x - 1)", "point": "1"}, ctx)
            self.assertTrue(r3["ok"] and r3["data"]["limit"]["bilateral_numeric"] == 2.0)
            r4 = await reg.execute("calculus.compute_derivative", {"expr": "x**3 - 3*x", "order": 1, "point": 1.0}, ctx)
            self.assertTrue(r4["ok"])
            r5 = await reg.execute("calculus.plot_expression", {"expr": "a*x**3 - 3*x", "params": {"a": 1.0}}, ctx)
            self.assertTrue(r5["ok"])
            r6 = await reg.execute("calculus.modify_parameter", {"name": "a", "value": 2.0}, ctx)
            self.assertTrue(r6["ok"])
            self.assertAlmostEqual(sess.calculus_state.params["a"], 2.0, places=4)
            r7 = await reg.execute("calculus.set_viewport", {"xmin": -4.0, "xmax": 4.0}, ctx)
            self.assertTrue(r7["ok"] and sess.calculus_state.xmin == -4.0)
            r8 = await reg.execute("calculus.create_tangent", {"x0": 1.5}, ctx)
            self.assertTrue(r8["ok"] and sess.calculus_state.x0 == 1.5)
            r9 = await reg.execute("calculus.create_secant", {"x0": 1.0, "h": 0.4}, ctx)
            self.assertTrue(r9["ok"] and sess.calculus_state.show_secant is True)
            r10 = await reg.execute("calculus.highlight_region", {"region": "increasing"}, ctx)
            self.assertTrue(r10["ok"] and sess.calculus_state.highlight_region == "increasing")
            r11 = await reg.execute("calculus.animate_parameter", {"param": "h", "from_val": 2.0, "to_val": 0.02}, ctx)
            self.assertTrue(r11["ok"] and sess.calculus_state.animation["active"] is True)
            r12 = await reg.execute("calculus.pause_simulation", {}, ctx)
            self.assertTrue(r12["ok"] and sess.calculus_state.animation["active"] is False)
            r13 = await reg.execute("calculus.compare_expressions", {"exprs": ["x**2", "2*x"]}, ctx)
            self.assertTrue(r13["ok"])
            r14 = await reg.execute("calculus.explain_current_state", {}, ctx)
            self.assertTrue(r14["ok"] and "f(" in r14["summary"])
            r16 = await reg.execute("calculus.set_mode", {"mode": "transformations"}, ctx)
            self.assertTrue(r16["ok"] and sess.calculus_state.lab_mode == "transformations")
            r17 = await reg.execute("calculus.configure_transformation", {"delta_H": -2.0, "reflect_x": True}, ctx)
            self.assertTrue(r17["ok"] and sess.calculus_state.transform_H == -2.0 and sess.calculus_state.transform_A < 0)
            r18 = await reg.execute("calculus.explore_limit", {"expr": "(x**2 - 1)/(x - 1)", "point": "1", "delta_left": 0.1, "delta_right": 0.1}, ctx)
            self.assertTrue(r18["ok"] and sess.calculus_state.lab_mode == "limits")
            r19 = await reg.execute("calculus.set_epsilon_delta", {"enabled": True, "epsilon": 0.25, "delta": 0.1}, ctx)
            self.assertTrue(r19["ok"] and sess.calculus_state.epsilon_delta_enabled is True)
            r15 = await reg.execute("calculus.reset_visualization", {}, ctx)
            self.assertTrue(r15["ok"] and sess.calculus_state.expr == "x**2")
            # Confirm UI events are emitted by tools
            self.assertTrue(any(ev.get("action") == "calculus_update" for ev in r1["ui_events"]))

        asyncio.run(_run_sequence())

        summary = summarize_calculus_state_for_prompt(sess.calculus_payload)
        self.assertIn("x**2", summary)

    def test_http_calculus_endpoints(self):
        client = TestClient(app, base_url="http://127.0.0.1:8765")

        r1 = client.post("/api/calculus/analyze", json={"expr": "x**3 - 3*x", "x0": 1.0, "show_tangent": True, "show_secant": True, "h": 0.5})
        self.assertEqual(r1.status_code, 200)
        d1 = r1.json()
        self.assertTrue(d1["ok"])
        self.assertIn("3 x^{2} - 3", d1["symbolic"]["derivative_latex"])

        r2 = client.post("/api/calculus/limit", json={"expr": "sin(x)/x", "var": "x", "point": "0"})
        self.assertEqual(r2.status_code, 200)
        self.assertAlmostEqual(r2.json()["bilateral_numeric"], 1.0, places=4)

        r3 = client.post("/api/calculus/derivative", json={"expr": "", "var": "x", "implicit_equation": "x**2 + y**2 = 9"})
        self.assertEqual(r3.status_code, 200)
        self.assertIn("-x/y", r3.json()["derivative_str"].replace(" ", ""))


if __name__ == "__main__":
    unittest.main()
