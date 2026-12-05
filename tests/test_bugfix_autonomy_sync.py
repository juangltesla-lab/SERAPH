"""Pruebas de regresión y aceptación para las 8 correcciones críticas de SERAPH:
1. Sin SVG fantasma bajo escenas DSL (verificado en JS + API).
2. Recta numérica: 'origen' -> 0, desplazamientos secuenciales exactos (0 + 4 - 6 = -2 y 0 + 4 - 10 = -6) y correcciones.
3. Controles manuales directos (`apply_direct_dsl_parameters`) en Recta Numérica, Plano Cartesiano, Binomio y Pitágoras.
4. Teorema de Pitágoras 60 FPS estilo 3Blue1Brown (3 cuadrados sobre lados + cuadrícula unitaria + SymPy + narración).
5. Eliminación de alucinaciones STT fantasma ('derivada de x al cuadrado') con compuerta acústica + filtro SILENCIO.
6. Autonomía de herramientas (`math_studio.*` expuesto en `families_for_query` cuando Math Studio está activo).
7. Modo directo silencioso ('Muéstramelo y ya') vs demostración inmediata vs 'Explícamelo'.
8. Sincronización High Five + voz/despedida sin superposición de voces.
"""
from __future__ import annotations

import asyncio
import math
import struct
import time
import unittest
from fractions import Fraction
from unittest.mock import AsyncMock

from app.cognitive.fast_router import fast_command_router
from app.cognitive.math_scene_dsl import (
    apply_direct_dsl_parameters,
    build_dynamic_cartesian_scene,
    build_dynamic_pythagoras_scene,
    compose_dsl_from_prompt,
    is_silent_only_request,
    mutate_active_dsl_scene,
)
from app.providers import (
    _GEMINI_STT_SYSTEM_PROMPT,
    _WHISPER_PROMPT_ES,
    _pcm_has_clear_speech,
    sanitize_stt_transcript,
)
from app.session import Session
from app.tools import tool_registry


def _make_pcm_silence(seconds: float = 1.0, amplitude: int = 8) -> bytes:
    n = int(16000 * seconds)
    return struct.pack(f"<{n}h", *[amplitude if (i % 2 == 0) else -amplitude for i in range(n)])


def _make_pcm_speech_like(seconds: float = 0.8, amp: int = 4800) -> bytes:
    n = int(16000 * seconds)
    samples = []
    for i in range(n):
        t = i / 16000.0
        env = 0.7 + 0.3 * math.sin(2 * math.pi * 4.0 * t)
        val = int(amp * env * (0.6 * math.sin(2 * math.pi * 220.0 * t) + 0.4 * math.sin(2 * math.pi * 440.0 * t)))
        samples.append(max(-32767, min(32767, val)))
    return struct.pack(f"<{n}h", *samples)


class _DummySocket:
    def __init__(self):
        self.events: list[dict] = []

    async def send_json(self, payload: dict):
        self.events.append(payload)


class _DummyProviders:
    def __init__(self, transcript: str = ""):
        self._transcript = transcript

    async def transcribe(self, pcm: bytes, *, privacy_local_only: bool = False) -> str:
        if not _pcm_has_clear_speech(pcm):
            return ""
        return self._transcript


class _DummyProfile:
    def read(self):
        return {}

    def read_learning(self):
        return {"confirmed": "", "difficulty": "", "pending": "", "revision": 1}


class BugfixAutonomySyncTests(unittest.TestCase):
    def test_number_line_origen_sumar_4_restar_6(self):
        prompt = "Empezar en el origen, sumar 4 y luego restar 6"
        sc = compose_dsl_from_prompt(prompt)
        self.assertIsNotNone(sc)
        self.assertEqual(sc["scene_id"], "dynamic_number_line")
        vm = sc["verified_math"]
        self.assertEqual(vm["start"], "0")
        self.assertEqual(vm["displacements"], ["4", "-6"])
        self.assertEqual(vm["final_position"], "-2")
        self.assertEqual(vm["distance_to_origin"], "2")

    def test_number_line_corrective_follow_up_updates_scene_directly(self):
        first = compose_dsl_from_prompt("Empezar en el origen, sumar 4 y luego restar 6")
        self.assertIsNotNone(first)
        followup = "Vamos de nuevo. Centre el punto en el origen, suma cuatro unidades y luego le restas diez, ¿vale?"
        route = fast_command_router.route(followup, active_scene=first)
        self.assertIsNotNone(route, "La corrección hablada debe actualizar Math Studio directamente, sin caer en tarjeta pasiva.")
        self.assertEqual(route["action"], "open_dsl_scene")
        vm = route["scene"]["verified_math"]
        self.assertEqual(vm["start"], "0")
        self.assertEqual(vm["displacements"], ["4", "-10"])
        self.assertEqual(vm["final_position"], "-6")

    def test_pythagoras_3b1b_continuous_dsl_scene(self):
        prompt = "Hazme la demostración visual del teorema de Pitágoras con cuadrados geométricamente"
        route = fast_command_router.route(prompt)
        self.assertIsNotNone(route)
        self.assertEqual(route["action"], "open_dsl_scene")
        sc = route["scene"]
        self.assertEqual(sc["scene_id"], "dynamic_pythagoras")
        self.assertEqual(sc["engine"], "dsl_continuous")
        vm = sc["verified_math"]
        self.assertEqual(vm["a2"], 9.0)
        self.assertEqual(vm["b2"], 16.0)
        self.assertEqual(vm["c2"], 25.0)
        self.assertEqual(vm["c"], 5.0)
        # Deben existir los 3 cuadrados con cuadrícula unitaria (grid_n)
        sq_ids = {o["id"]: o for o in sc["objects"] if o["type"] == "polygon"}
        self.assertIn("sq_a", sq_ids)
        self.assertIn("sq_b", sq_ids)
        self.assertIn("sq_c", sq_ids)
        self.assertEqual(sq_ids["sq_a"].get("grid_n"), 3)
        self.assertEqual(sq_ids["sq_b"].get("grid_n"), 4)
        self.assertEqual(sq_ids["sq_c"].get("grid_n"), 5)
        self.assertGreaterEqual(len(sc.get("narration_segments") or []), 4)
        self.assertIn("Pitágoras", route["reply"])

    def test_pythagoras_live_mutation_and_manual_controls(self):
        sc = build_dynamic_pythagoras_scene(a=3, b=4)
        mut = mutate_active_dsl_scene(sc, "Cambia a a 5 y b a 12")
        self.assertIsNotNone(mut)
        vm = mut["scene"]["verified_math"]
        self.assertEqual(vm["a2"], 25.0)
        self.assertEqual(vm["b2"], 144.0)
        self.assertEqual(vm["c2"], 169.0)
        self.assertEqual(vm["c"], 13.0)

        manual = apply_direct_dsl_parameters(sc, {"a": 6, "b": 8})
        self.assertIsNotNone(manual)
        self.assertEqual(manual["scene"]["verified_math"]["c"], 10.0)

    def test_manual_controls_number_line_and_cartesian_plane(self):
        nl = compose_dsl_from_prompt("recta numérica del origen suma 2")
        updated_nl = apply_direct_dsl_parameters(
            nl,
            {"start": 2, "displacements": [5, -9], "min_x": -10, "max_x": 10, "show_abs": True},
        )
        self.assertIsNotNone(updated_nl)
        self.assertEqual(updated_nl["scene"]["verified_math"]["final_position"], "-2")
        self.assertEqual(updated_nl["scene"]["verified_math"]["distance_to_origin"], "2")

        cart = build_dynamic_cartesian_scene(kind="vectors_sum", params={"ux": 3, "uy": 1, "vx": 1, "vy": 3})
        updated_cart = apply_direct_dsl_parameters(
            cart,
            {"kind": "vectors_sum", "ux": 4, "uy": 2, "vx": -1, "vy": 3},
        )
        self.assertIsNotNone(updated_cart)
        self.assertEqual(updated_cart["scene"]["domain_kind"], "cartesian_2d")
        self.assertEqual(updated_cart["scene"]["verified_math"]["result"], [3.0, 5.0])

        updated_circle = apply_direct_dsl_parameters(
            cart,
            {"mode": "circle", "radius": 4, "polygon_sides": 6},
        )
        self.assertIsNotNone(updated_circle)
        self.assertEqual(updated_circle["scene"]["parameters"]["sides"], 6)

    def test_silent_direct_action_and_explain_followup(self):
        self.assertTrue(is_silent_only_request("Muéstramelo y ya: teorema de Pitágoras"))
        route_silent = fast_command_router.route("Muéstramelo y ya: teorema de Pitágoras")
        self.assertIsNotNone(route_silent)
        self.assertTrue(route_silent["silent"])
        self.assertEqual(route_silent["reply"], "")

        route_explain = fast_command_router.route("Explícamelo", active_scene=route_silent["scene"])
        self.assertIsNotNone(route_explain)
        self.assertEqual(route_explain["action"], "narrate_active_scene")

    def test_stt_prompts_free_of_phantom_derivative_leak_and_silence_gated(self):
        self.assertNotIn("derivada", _GEMINI_STT_SYSTEM_PROMPT.lower())
        self.assertNotIn("x al cuadrado", _GEMINI_STT_SYSTEM_PROMPT.lower())
        self.assertNotIn("derivada", _WHISPER_PROMPT_ES.lower())
        self.assertNotIn("x al cuadrado", _WHISPER_PROMPT_ES.lower())

        self.assertFalse(_pcm_has_clear_speech(_make_pcm_silence(1.0, amplitude=10)))
        self.assertFalse(_pcm_has_clear_speech(b"\x00" * 3200))
        self.assertTrue(_pcm_has_clear_speech(_make_pcm_speech_like(0.7, amp=4500)))

        self.assertEqual(sanitize_stt_transcript("SILENCIO"), "")
        self.assertEqual(sanitize_stt_transcript("Silencio."), "")
        self.assertEqual(sanitize_stt_transcript("No hay voz."), "")
        self.assertEqual(sanitize_stt_transcript("¿Cómo estás, SERAPH?"), "¿Cómo estás, SERAPH?")

    def test_tool_autonomy_exposes_calculus_when_math_studio_active(self):
        class _FakeSession:
            math_studio_scene = {"scene_id": "dynamic_number_line"}
            calculus_payload = None
            active_scientific_topic = ""
            astro_viewport_state = None
            active_astro_context = None
            fluid_state = None
            fluid_current_1d = None

        fams = tool_registry.families_for_query("Vamos de nuevo, corrígelo y suma cuatro", session=_FakeSession())
        self.assertIn("calculus", fams)
        # Asegurar que las consultas astronómicas siguen acotadas y sin contaminarse con calculus
        astro_fams = tool_registry.families_for_query("Navega a la nebulosa de Orión")
        self.assertNotIn("calculus", astro_fams)
        astro_decls = tool_registry.declarations_for_query("Navega a la nebulosa de Orión")
        self.assertIsNotNone(astro_decls)
        self.assertLess(len(astro_decls), 35)

    def test_session_ignores_silence_without_fault_and_unifies_high_five_farewell(self):
        async def _run():
            sock = _DummySocket()
            sess = Session(sock, _DummyProviders(), _DummyProfile())
            # 1) Silencio PCM -> NO lanza Fault ni envía 'error'
            await sess.respond(pcm=_make_pcm_silence(0.8), speak=False)
            self.assertFalse(any(e.get("type") == "error" for e in sock.events))
            self.assertTrue(any(e.get("type") == "done" for e in sock.events))

            # 2) High Five reciente por cámara + "Termina la sesión" (Chronos) -> UNA sola respuesta unificada
            sock.events.clear()
            sess.chronos.start(300.0, purpose="clase", activity_name="Álgebra")
            sess.recent_high_five_mono = time.monotonic()
            # Simular respuesta sin bloquear esperando ui_ack real
            sess.send_ui_with_ack = AsyncMock(return_value=(True, 5.0, "ok"))
            await sess.respond(text="Termina la sesión", speak=False)
            subs = [e.get("text", "") for e in sock.events if e.get("type") == "subtitle"]
            self.assertEqual(len(subs), 1, f"Debe emitir UNA sola respuesta unificada, no dos: {subs}")
            self.assertIn("terminada", subs[0].lower())
            # Debe incluir un toque paisa del High Five
            self.assertTrue(
                any(w in subs[0].lower() for w in ("socio", "parcero", "parce", "hermano", "chimba", "buena")),
                f"Respuesta unificada sin expresión paisa: {subs[0]}",
            )

        asyncio.run(_run())


if __name__ == "__main__":
    unittest.main(verbosity=2)
