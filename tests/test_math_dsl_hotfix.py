"""Pruebas unitarias e integración del Hotfix Crítico de Math Studio (MathSceneDSL, mutación incremental, narración y seguridad)."""
from __future__ import annotations

import asyncio
import unittest

from app.cognitive.fast_router import fast_command_router
from app.cognitive.math_scene_dsl import (
    compose_dsl_from_prompt,
    mutate_active_dsl_scene,
    validate_and_compile_dsl,
)
from app.tools import tool_registry


class TestMathDslHotfix(unittest.TestCase):
    def test_prueba_a_number_line_arbitrary_range_and_distance(self):
        prompt = (
            "Construye una recta numérica desde menos veinte hasta veinte, ubica menos ocho, "
            "desplázalo once unidades hacia la derecha y muestra su distancia al origen"
        )
        cmd = fast_command_router.route(prompt)
        self.assertIsNotNone(cmd)
        self.assertEqual(cmd["action"], "open_dsl_scene")
        scene = cmd["scene"]
        self.assertEqual(scene["engine"], "dsl_continuous")
        self.assertEqual(scene["parameters"]["domain"], [-20.0, 20.0])
        self.assertEqual(scene["verified_math"]["final_position"], "3")
        self.assertEqual(scene["verified_math"]["distance_to_origin"], "3")
        self.assertTrue(any(o["type"] == "distance_indicator" for o in scene["objects"]))
        self.assertNotIn("jefe", cmd["reply"].lower())

    def test_prueba_b_exact_fractions_number_line(self):
        # Debe crear nueva escena 3/4 - 5/2 = -7/4 INCLUSO cuando Prueba A está activa (no mutar Prueba A)
        sc_a = compose_dsl_from_prompt(
            "Construye una recta numérica desde menos veinte hasta veinte, ubica menos ocho, desplázalo once unidades hacia la derecha y muestra su distancia al origen"
        )
        cmd = fast_command_router.route("Ubica tres cuartos y réstale cinco medios", active_scene=sc_a)
        self.assertIsNotNone(cmd)
        self.assertEqual(cmd["action"], "open_dsl_scene")
        scene = cmd["scene"]
        self.assertEqual(scene["verified_math"]["start"], "3/4")
        self.assertEqual(scene["verified_math"]["final_position"], "-7/4")

    def test_prueba_c_consecutive_displacements(self):
        cmd = fast_command_router.route("Representa menos cuatro más siete menos seis utilizando desplazamientos consecutivos")
        self.assertIsNotNone(cmd)
        self.assertEqual(cmd["action"], "open_dsl_scene")
        scene = cmd["scene"]
        self.assertEqual(scene["verified_math"]["final_position"], "-3")
        self.assertEqual(len(scene["verified_math"]["displacements"]), 2)

    def test_prueba_d_and_e_binomial_square_and_incremental_morph(self):
        cmd_d = fast_command_router.route("Construye geométricamente el binomio al cuadrado con a igual a cuatro y b igual a tres")
        self.assertIsNotNone(cmd_d)
        self.assertEqual(cmd_d["action"], "open_dsl_scene")
        sc_d = cmd_d["scene"]
        self.assertEqual(sc_d["verified_math"]["areas"], [16.0, 12.0, 12.0, 9.0])
        self.assertEqual(sc_d["verified_math"]["total_area"], 49.0)

        cmd_e = fast_command_router.route("Ahora cambia a por cinco sin reiniciar toda la demostración", active_scene=sc_d)
        self.assertIsNotNone(cmd_e)
        self.assertEqual(cmd_e["action"], "mutate_dsl_scene")
        self.assertTrue(cmd_e["preserve_time"])
        self.assertTrue(cmd_e["morph"])
        sc_e = cmd_e["scene"]
        self.assertEqual(sc_e["verified_math"]["areas"], [25.0, 15.0, 15.0, 9.0])
        self.assertEqual(sc_e["verified_math"]["total_area"], 64.0)

    def test_prueba_f_parentheses_power_comparison(self):
        cmd = fast_command_router.route(
            "Representa la diferencia entre menos tres al cuadrado y el negativo de tres al cuadrado, aclarando el uso de paréntesis"
        )
        self.assertIsNotNone(cmd)
        self.assertEqual(cmd["action"], "open_dsl_scene")
        vm = cmd["scene"]["verified_math"]
        self.assertEqual(vm["with_parentheses"], 9.0)
        self.assertEqual(vm["without_parentheses"], -9.0)
        self.assertEqual(vm["difference"], 18.0)

    def test_prueba_g_narration_sync_and_silent_mode(self):
        sc = compose_dsl_from_prompt("Construye geométricamente el binomio al cuadrado con a igual a 4 y b igual a 3")
        self.assertIsNotNone(sc)
        self.assertGreaterEqual(len(sc.get("narration_segments", [])), 3)
        cmd_nar = fast_command_router.route("Explícalo", active_scene=sc)
        self.assertIsNotNone(cmd_nar)
        self.assertEqual(cmd_nar["action"], "narrate_active_scene")

        cmd_sil = fast_command_router.route("No expliques, solamente muéstralo: ubica -5 y súmale 9")
        self.assertIsNotNone(cmd_sil)
        self.assertTrue(cmd_sil.get("silent"))
        self.assertEqual(cmd_sil.get("reply"), "")

    def test_prueba_i_novel_scenes_and_dsl_security(self):
        # 1. Suma de vectores (no catalogada)
        cmd_vec = fast_command_router.route("Dibuja los vectores (3, 2) y (-1, 4) y su suma en el plano cartesiano")
        self.assertIsNotNone(cmd_vec)
        self.assertEqual(cmd_vec["action"], "open_dsl_scene")
        self.assertEqual(cmd_vec["scene"]["verified_math"]["result"], [2.0, 6.0])

        # 2. Circunferencia + hexágono inscrito (no catalogada)
        cmd_circ = fast_command_router.route("Construye una circunferencia de radio 4 con un hexágono inscrito")
        self.assertIsNotNone(cmd_circ)
        self.assertEqual(cmd_circ["action"], "open_dsl_scene")
        types = {o["type"] for o in cmd_circ["scene"]["objects"]}
        self.assertIn("circle", types)
        self.assertIn("polygon", types)

        # 3. Área bajo curva con integral exacta SymPy
        cmd_area = fast_command_router.route("Muestra el área bajo la curva x^2 desde 0 hasta 3")
        self.assertIsNotNone(cmd_area)
        self.assertEqual(cmd_area["scene"]["verified_math"]["area"], 9.0)

        # 4. Validación segura de DSL generado por LLM y rechazo de código/primitivas arbitrarias
        custom_ok = validate_and_compile_dsl(
            {
                "title": "Triángulo personalizado",
                "duration": 4.0,
                "objects": [
                    {"id": "ax", "type": "axes_2d", "x_range": [-5, 5], "y_range": [-5, 5]},
                    {"id": "tri", "type": "polygon", "points": [[0, 0], [4, 0], [0, 3]], "fill": "rgba(56,189,248,0.3)"},
                ],
                "timeline": [
                    {"target": "ax", "action": "create", "t_start": 0.0, "t_end": 0.8},
                    {"target": "tri", "action": "draw_path", "t_start": 0.8, "t_end": 2.4},
                ],
            }
        )
        self.assertTrue(custom_ok["ok"])
        self.assertEqual(custom_ok["engine"], "dsl_continuous")

        malicious = validate_and_compile_dsl(
            {
                "title": "Intento inválido",
                "objects": [{"id": "bad", "type": "eval_js", "code": "alert(1)"}],
                "timeline": [],
            }
        )
        self.assertFalse(malicious["ok"])

    def test_prueba_j_ten_consecutive_instructions_and_incremental_chain(self):
        prompts = [
            "Construye una recta numérica desde menos veinte hasta veinte, ubica menos ocho, desplázalo once unidades hacia la derecha y muestra su distancia al origen",
            "Ahora desplázalo cinco hacia la izquierda",
            "Invierte el sentido de la flecha",
            "Añade una cuadrícula",
            "Reduce la velocidad",
            "Ubica tres cuartos y réstale cinco medios",
            "Representa menos cuatro más siete menos seis utilizando desplazamientos consecutivos",
            "Construye geométricamente el binomio al cuadrado con a igual a cuatro y b igual a tres",
            "Ahora cambia a por cinco sin reiniciar toda la demostración",
            "Dibuja los vectores (3, 2) y (-1, 4) y su suma en el plano cartesiano",
        ]
        active_scene = None
        for idx, p in enumerate(prompts, 1):
            cmd = fast_command_router.route(p, active_scene=active_scene)
            self.assertIsNotNone(cmd, f"Falló el enrutamiento de la instrucción #{idx}: {p}")
            self.assertNotIn("voy a proceder", str(cmd.get("reply") or "").lower())
            self.assertNotIn("jefe", str(cmd.get("reply") or "").lower())
            if cmd["action"] in {"open_dsl_scene", "mutate_dsl_scene"}:
                active_scene = cmd["scene"]

    def test_math_studio_dsl_tools_registered_and_executable(self):
        names = {t["name"] for t in tool_registry.list_tools()}
        self.assertIn("math_studio.compose_scene", names)
        self.assertIn("math_studio.mutate_scene", names)
        self.assertIn("math_studio.control_timeline", names)

        class DummySession:
            math_studio_scene = None

        sess = DummySession()
        res_open = asyncio.run(
            tool_registry.execute(
                "math_studio.compose_scene",
                {"prompt": "Construye geométricamente el binomio al cuadrado con a igual a 4 y b igual a 3"},
                {"session": sess},
            )
        )
        self.assertTrue(res_open["ok"])
        self.assertIsNotNone(sess.math_studio_scene)

        res_mut = asyncio.run(
            tool_registry.execute(
                "math_studio.mutate_scene",
                {"instruction": "cambia a por 6 sin reiniciar"},
                {"session": sess},
            )
        )
        self.assertTrue(res_mut["ok"])
        self.assertEqual(sess.math_studio_scene["verified_math"]["total_area"], 81.0)


if __name__ == "__main__":
    unittest.main()
