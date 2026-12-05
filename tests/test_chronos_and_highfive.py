"""Pruebas unitarias e integración de SERAPH Chronos y optimización High Five Paisa."""
from __future__ import annotations

import asyncio
import time
import unittest

from app.cognitive.chronos import ChronosTimer, parse_chronos_command, parse_spanish_duration_seconds
from app.cognitive.fast_router import PAISA_HIGH_FIVE_PHRASES, fast_command_router
from app.tools import tool_registry


class TestChronosAndHighFive(unittest.TestCase):
    def test_spanish_duration_parsing(self):
        self.assertEqual(parse_spanish_duration_seconds("15 minutos")[0], 900.0)
        self.assertEqual(parse_spanish_duration_seconds("veinte minutos")[0], 1200.0)
        self.assertEqual(parse_spanish_duration_seconds("cinco minutos")[0], 300.0)
        self.assertEqual(parse_spanish_duration_seconds("una hora y media")[0], 5400.0)
        self.assertEqual(parse_spanish_duration_seconds("45 segundos")[0], 45.0)
        self.assertEqual(parse_spanish_duration_seconds("1 minuto 30 segundos")[0], 90.0)

    def test_all_prompt_chronos_commands_route_locally(self):
        # 1. Start with purpose A
        c1 = fast_command_router.route("Pon un contador de 15 minutos para la caracterización matemática")
        self.assertIsNotNone(c1)
        self.assertEqual(c1["action"], "chronos_start")
        self.assertEqual(c1["duration_s"], 900.0)
        self.assertEqual(c1["activity_name"], "Caracterización matemática")
        self.assertIn("caracterización matemática", c1["purpose"].lower())

        # 2. Start with purpose B
        c2 = fast_command_router.route("Dame 20 minutos para evaluar sus habilidades algebraicas")
        self.assertIsNotNone(c2)
        self.assertEqual(c2["action"], "chronos_start")
        self.assertEqual(c2["duration_s"], 1200.0)
        self.assertIn("habilidades algebraicas", c2["purpose"].lower())

        running_st = {"state": "running", "awaiting_decision": False}
        paused_st = {"state": "paused", "awaiting_decision": False}
        done_st = {"state": "completed", "awaiting_decision": True}

        # 3. Extend
        c3 = fast_command_router.route("Añade cinco minutos más", chronos_state=running_st)
        self.assertEqual(c3["action"], "chronos_extend")
        self.assertEqual(c3["duration_s"], 300.0)

        # 4. Pause
        c4 = fast_command_router.route("Pausa el contador", chronos_state=running_st)
        self.assertEqual(c4["action"], "chronos_pause")

        # 5. Resume ("Continúa" contextual cuando está pausado)
        c5 = fast_command_router.route("Continúa", chronos_state=paused_st)
        self.assertEqual(c5["action"], "chronos_resume")

        # 6. Query remaining
        c6 = fast_command_router.route("¿Cuánto tiempo nos queda?", chronos_state=running_st)
        self.assertEqual(c6["action"], "chronos_status")

        # 7. Minimize & Fullscreen
        c7 = fast_command_router.route("Minimiza el contador", chronos_state=running_st)
        self.assertEqual(c7["action"], "chronos_mode")
        self.assertEqual(c7["mode"], "minimized")

        c7b = fast_command_router.route("Pon el contador en pantalla completa", chronos_state=running_st)
        self.assertEqual(c7b["action"], "chronos_mode")
        self.assertEqual(c7b["mode"], "fullscreen")

        # 8. Stop
        c8 = fast_command_router.route("Termina la sesión", chronos_state=running_st)
        self.assertEqual(c8["action"], "chronos_stop")

        # 9. Post-completion voice replies
        self.assertEqual(fast_command_router.route("Cinco minutos más", chronos_state=done_st)["action"], "chronos_extend")
        self.assertEqual(fast_command_router.route("Extiéndelo diez minutos", chronos_state=done_st)["duration_s"], 600.0)
        self.assertEqual(fast_command_router.route("Terminamos", chronos_state=done_st)["action"], "chronos_stop")
        self.assertEqual(fast_command_router.route("Reinicia el contador", chronos_state=done_st)["action"], "chronos_restart")

    def test_monotonic_timer_precision_and_completion_prompt(self):
        ch = ChronosTimer()
        st0 = ch.start(2.0, purpose="la caracterización matemática", activity_name="Caracterización matemática")
        self.assertEqual(st0["state"], "running")
        time.sleep(0.25)
        st1 = ch.pause()
        self.assertEqual(st1["state"], "paused")
        rem_paused = st1["remaining_s"]
        self.assertLess(rem_paused, 1.9)
        time.sleep(0.2)
        # En pausa el tiempo restante no debe disminuir
        self.assertAlmostEqual(ch.status()["remaining_s"], rem_paused, places=2)

        ch.resume()
        st_done = ch.mark_completed()
        self.assertEqual(st_done["state"], "completed")
        self.assertTrue(st_done["awaiting_decision"])
        # No debe auto-reiniciarse solo
        self.assertEqual(ch.status()["state"], "completed")
        msg = ch.completion_prompt()
        self.assertIn("Jefe, hemos completado el tiempo de caracterización matemática", msg)
        self.assertIn("extender la sesión o darla por terminada", msg)

        # Extender tras completar reanuda limpiamente
        st_ext = ch.extend(300.0)
        self.assertEqual(st_ext["state"], "running")
        self.assertFalse(st_ext["awaiting_decision"])
        self.assertGreater(st_ext["remaining_s"], 298.0)

    def test_chronos_tools_registered_and_executable(self):
        names = {t["name"] for t in tool_registry.list_tools()}
        for expected in (
            "chronos.start_timer",
            "chronos.pause_timer",
            "chronos.resume_timer",
            "chronos.extend_timer",
            "chronos.get_timer_status",
            "chronos.minimize_timer",
            "chronos.stop_timer",
            "chronos.restart_timer",
        ):
            self.assertIn(expected, names)

        class DummySession:
            chronos = ChronosTimer()

        sess = DummySession()
        r1 = asyncio.run(
            tool_registry.execute(
                "chronos.start_timer",
                {"duration": "15 minutos", "purpose": "la caracterización matemática"},
                {"session": sess},
            )
        )
        self.assertTrue(r1["ok"])
        self.assertEqual(r1["data"]["chronos"]["total_duration_s"], 900.0)
        r2 = asyncio.run(tool_registry.execute("chronos.extend_timer", {"duration": "5 minutos"}, {"session": sess}))
        self.assertTrue(r2["ok"])
        self.assertEqual(r2["data"]["chronos"]["total_duration_s"], 1200.0)
        r3 = asyncio.run(tool_registry.execute("chronos.minimize_timer", {}, {"session": sess}))
        self.assertTrue(r3["ok"])
        self.assertEqual(r3["data"]["chronos"]["view_mode"], "minimized")
        r4 = asyncio.run(tool_registry.execute("chronos.stop_timer", {}, {"session": sess}))
        self.assertTrue(r4["ok"])
        self.assertEqual(r4["data"]["chronos"]["state"], "idle")

    def test_high_five_rotates_paisa_expressions(self):
        seen = set()
        for _ in range(4):
            c = fast_command_router.route("high five")
            self.assertIsNotNone(c)
            self.assertEqual(c["action"], "high_five")
            self.assertIn(c["reply"], PAISA_HIGH_FIVE_PHRASES)
            seen.add(c["reply"])
        self.assertGreaterEqual(len(seen), 3)


if __name__ == "__main__":
    unittest.main()
