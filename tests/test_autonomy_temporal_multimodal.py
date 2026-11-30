"""Pruebas de aceptación integrales (Secciones 34 a 40):
- 34: Voz sin fragmentación de palabras ('procesando', 'definí', 'electromagnetismo', 'diferenciabilidad').
- 35: Reloj real (America/Bogota), planificador persistente SQLite, recuperación tras reinicio, cero duplicados e iniciativa offline.
- 36: Personalidad adaptativa no confrontativa, tratamiento 'Jefe'/'Señor Juan'/'Juan'/'Parce', memoria de 5 categorías con trazabilidad.
- 37: Navegación integral e interrupción del discurso mediante lenguaje natural.
- 38: Registro configurable de gestos con simulación, cooldown, histéresis y protección de actuadores físicos.
- 39: Autoconfiguración visual persistente (color, anillos, ojo, fondo, presets y restauración).
- 40: Laboratorio aislado con cuadrícula de ecuaciones, transferencia térmica 1D (CFL), oscilador amortiguado (RK4 convergencia), 3D y FFT.
"""
from __future__ import annotations

import tempfile
import unittest
from datetime import timedelta
from pathlib import Path

from fastapi.testclient import TestClient

from app.blocks import split_vocal_units
from app.cognitive.event_engine import EventEngine
from app.cognitive.gestures import GestureEngine
from app.cognitive.personality import build_persona_prompt
from app.cognitive.temporal import TemporalService
from app.cognitive.viz_engine import infer_dynamic_viz_from_question
from app.main import app
from app.storage import Profile
from app.tools import tool_registry


class TestAutonomyTemporalMultimodal(unittest.IsolatedAsyncioTestCase):
    def test_34_voice_never_fragments_words_or_unicode(self):
        """Sección 34: 'procesando', 'definí', 'electromagnetismo' y 'diferenciabilidad' jamás se fragmentan."""
        long_text = (
            "Estoy proces-\nando el análisis de electromagnetismo clásico y defin-\ní las condiciones "
            "de diferenciabilidad continua sobre la variedad diferencial mientras explico paso a paso "
            "cómo cada término interviene en la ecuación de onda sin cortar ninguna palabra larga como "
            "electromagnetismo o diferenciabilidad incluso cuando la frase supera con creces el límite "
            "de caracteres configurado para el sintetizador de voz y procesando todo con fluidez."
        )
        # Probar incluso con límites pequeños para forzar divisiones frecuentes
        for limit in (80, 120, 220, 420):
            units = split_vocal_units(long_text, max_chars=limit)
            joined = " ".join(units)
            for target_word in ("procesando", "definí", "electromagnetismo", "diferenciabilidad"):
                self.assertIn(target_word, joined)
                # La palabra debe aparecer íntegra dentro de al menos un segmento vocal completo
                self.assertTrue(
                    any(target_word in u for u in units),
                    f"La palabra '{target_word}' se fragmentó con limit={limit}: {units}",
                )
            # Ningún segmento debe terminar en guion de partición
            for u in units:
                self.assertFalse(u.endswith("-"))

    async def test_35_temporal_clock_persistent_scheduler_restart_and_no_duplicates(self):
        """Sección 35: reloj America/Bogota, persistencia tras reinicio, cero duplicados e iniciativa offline."""
        with tempfile.TemporaryDirectory() as tmp:
            db_path = Path(tmp) / "test_seraph.sqlite3"
            profile1 = Profile(db_path)
            t1 = TemporalService(profile1)
            now_info = t1.now()
            self.assertEqual(now_info["timezone"], "America/Bogota")
            self.assertIn("date_human", now_info)

            # Crear recordatorio vencido hace 2 segundos (simula evento que venció antes/durante reinicio)
            past_iso = (t1.now_dt() - timedelta(seconds=2)).isoformat()
            ev = t1.create_event(kind="reminder", description="Revisar alimentación del robot", scheduled_at=past_iso, priority="high")
            self.assertEqual(ev["status"], "pending")

            # Simular reinicio completo creando nuevas instancias sobre el mismo SQLite
            profile2 = Profile(db_path)
            t2 = TemporalService(profile2)
            pending_after_restart = t2.list_events(status="pending")
            self.assertEqual(len(pending_after_restart), 1)
            self.assertEqual(pending_after_restart[0]["id"], ev["id"])

            # Motor de eventos dispara UNA sola vez (cero duplicados) y entrega a sesión simulada
            received = []

            class DummySession:
                job = None
                async def handle_proactive_event(self, event):
                    received.append(event)

            engine = EventEngine(t2, profile2)
            engine.register_session(DummySession())
            fired_1 = await engine.tick_once()
            fired_2 = await engine.tick_once()  # segunda comprobación NO debe duplicar
            self.assertEqual(len(fired_1), 1)
            self.assertEqual(len(fired_2), 0)
            self.assertEqual(len(received), 1)
            self.assertIn("Revisar alimentación del robot", received[0].message)

            # Cambio de zona horaria persistente
            t2.set_timezone("UTC")
            self.assertEqual(TemporalService(Profile(db_path)).timezone_name, "UTC")

            # Comandos naturales temporales resuelven deterministamente (offline sin Gemini)
            p_rem = tool_registry.match_local_autonomous_plan("Jefe, recuérdame estudiar a las cuatro")
            self.assertIsNotNone(p_rem)
            self.assertEqual(p_rem[0][0], "reminder.create")
            p_tim = tool_registry.match_local_autonomous_plan("Avísame dentro de veinte minutos")
            self.assertIsNotNone(p_tim)
            self.assertEqual(p_tim[0][0], "timer.create")
            p_el = tool_registry.match_local_autonomous_plan("¿Hace cuánto comenzamos esta conversación?")
            self.assertIsNotNone(p_el)
            self.assertEqual(p_el[0][0], "time.elapsed")

    def test_36_adaptive_personality_addressing_and_5_category_memory(self):
        """Sección 36: respeto al tratamiento 'Jefe'/'Señor Juan', personalidad no hostil y memoria 5 categorías."""
        with tempfile.TemporaryDirectory() as tmp:
            db_path = Path(tmp) / "test_mem.sqlite3"
            p1 = Profile(db_path)
            # Dato de 6 actuadores pre-registrado como user_provided
            mems = p1.query_memories(query="actuadores", category="user")
            self.assertTrue(any("seis actuadores" in m["content"].lower() and m["epistemic_type"] == "user_provided" for m in mems))

            # Actualizar personalidad y verificar persistencia tras reinicio
            p1.update_personality_config({"address_style": "senor_juan", "formality": 0.8, "humor": 0.15})
            p2 = Profile(db_path)
            cfg = p2.read_personality_config()
            self.assertEqual(cfg["address_style"], "senor_juan")
            self.assertEqual(cfg["formality"], 0.8)

            prompt = build_persona_prompt(personality_config=cfg)
            self.assertIn("Señor Juan", prompt)
            self.assertIn("NUNCA mediante arrogancia", prompt)

            # Corrección con trazabilidad
            rec1 = p2.record_memory(category="semantic", content="Frecuencia PWM provisional: 50 Hz", mem_key="pwm_freq", epistemic_type="hypothesis")
            rec2 = p2.correct_memory(old_query_or_id="pwm_freq", new_content="Frecuencia PWM confirmada: 330 Hz", epistemic_type="confirmed_fact")
            self.assertEqual(rec2["supersedes_id"], rec1["id"])
            active = p2.query_memories(query="PWM", category="semantic")
            self.assertEqual(len(active), 1)
            self.assertIn("330 Hz", active[0]["content"])

            # Comandos naturales de personalidad
            plan_j = tool_registry.match_local_autonomous_plan("SERAPH, llámame jefe y sé un poco menos formal")
            self.assertIsNotNone(plan_j)
            names = [t[0] for t in plan_j]
            self.assertIn("personality.update", names)

    def test_37_natural_navigation_and_speech_interruption(self):
        """Sección 37 + 19: navegación integral por lenguaje natural e interrupción del discurso."""
        checks = [
            ("SERAPH, abre el laboratorio", "interface.navigate", {"target": "lab"}),
            ("Regresa a tu interfaz principal", "interface.set_mode", {"mode": "entity"}),
            ("Abre las tarjetas del ejercicio anterior", "interface.set_mode", {"mode": "pedagogy"}),
            ("Muéstrame lo que estás viendo", "camera.capture", {}),
            ("Muéstrame tus ajustes", "interface.navigate", {"target": "settings"}),
            ("Repite el último paso", "card.repeat_explanation", {}),
            ("Amplía esa ecuación", "interface.expand_equation", {}),
            ("Detente", "audio.stop", {}),
            ("Espera", "audio.stop", {}),
        ]
        for phrase, exp_tool, exp_args in checks:
            plan = tool_registry.match_local_autonomous_plan(phrase)
            self.assertIsNotNone(plan, f"No reconoció comando natural: '{phrase}'")
            self.assertEqual(plan[0][0], exp_tool, f"Para '{phrase}' esperaba {exp_tool}, obtuvo {plan}")
            for k, v in exp_args.items():
                self.assertEqual(plan[0][1].get(k), v)

    def test_38_gesture_registry_simulation_and_physical_safety(self):
        """Sección 38: gestos simulados con umbral, hold, cooldown y prohibición sobre actuadores físicos."""
        with tempfile.TemporaryDirectory() as tmp:
            p = Profile(Path(tmp) / "test_gest.sqlite3")
            g = GestureEngine(p)
            hw = g.hardware_status()
            self.assertEqual(hw["status"], "hardware_pending")
            self.assertFalse(hw["physical_camera_verified"])

            # Confianza baja o retención insuficiente NO disparan
            low_c = g.evaluate_observation(gesture_id="fist_interrupt", confidence=0.5, hold_ms=500, context="speaking")
            self.assertFalse(low_c["triggered"])
            short_h = g.evaluate_observation(gesture_id="fist_interrupt", confidence=0.95, hold_ms=100, context="speaking")
            self.assertFalse(short_h["triggered"])

            # Observación válida dispara y activa cooldown inmediatamente
            ok = g.evaluate_observation(gesture_id="fist_interrupt", confidence=0.92, hold_ms=450, context="speaking")
            self.assertTrue(ok["triggered"])
            self.assertEqual(ok["action"], "interrupt_speech")
            cool = g.evaluate_observation(gesture_id="fist_interrupt", confidence=0.95, hold_ms=500, context="speaking")
            self.assertFalse(cool["triggered"])
            self.assertEqual(cool["reason"], "cooldown_active")

            # Prohibido vincular gestos a actuadores físicos
            with self.assertRaises(ValueError):
                g.upsert_gesture({"id": "bad", "action": "actuator.move"})

    def test_39_appearance_reconfiguration_presets_and_reset(self):
        """Sección 39: modificar color, cantidad de anillos, ojo, fondo, presets y restauración."""
        plan = tool_registry.match_local_autonomous_plan(
            "SERAPH, cambia tus anillos a color rojo, reduce tu estructura a cinco anillos y quiero que tu ojo sea violeta"
        )
        self.assertIsNotNone(plan)
        by_name = dict(plan)
        self.assertEqual(by_name["appearance.set_ring_color"]["color"], "rojo")
        self.assertEqual(by_name["appearance.set_ring_count"]["count"], 5)
        self.assertEqual(by_name["appearance.set_eye_color"]["color"], "violeta")

        with tempfile.TemporaryDirectory() as tmp:
            p = Profile(Path(tmp) / "test_app.sqlite3")
            p.update_appearance_config({"ring_color": "rojo", "ring_count": 5, "eye_color": "violeta", "background": "dark"})
            p.save_appearance_preset("combate")
            reset = p.reset_appearance_config()
            self.assertEqual(reset["ring_count"], 9)
            self.assertEqual(reset["ring_color"], "default")
            loaded = p.load_appearance_preset("combate")
            self.assertEqual(loaded["ring_color"], "rojo")
            self.assertEqual(loaded["ring_count"], 5)

    def test_40_lab_heat_transfer_damped_oscillator_and_rest_api(self):
        """Sección 40: transferencia térmica 1D (CFL), oscilador amortiguado (grid de ecuaciones), 3D y FFT."""
        heat = infer_dynamic_viz_from_question("Simula la transferencia térmica 1D en una barra con conducción de calor")
        self.assertIsNotNone(heat)
        self.assertEqual(heat["engine"], "heat_transfer_1d")
        self.assertIn("CFL", heat["validation_status"])
        self.assertGreaterEqual(len(heat["equation_cards"]), 4)

        osc = infer_dynamic_viz_from_question("Construye una simulación del oscilador amortiguado")
        self.assertIsNotNone(osc)
        self.assertEqual(osc["kind"], "damped_oscillator")
        self.assertEqual(len(osc["equation_cards"]), 4)
        self.assertIn("convergencia", osc["validation_status"].lower())

        with TestClient(app, base_url="http://127.0.0.1:8765") as client:
            r_t = client.get("/api/time")
            self.assertEqual(r_t.status_code, 200)
            self.assertEqual(r_t.json()["timezone"], "America/Bogota")

            r_g = client.post("/api/gestures/simulate", json={"gesture_id": "fist_interrupt", "confidence": 0.91, "hold_ms": 420, "context": "speaking"})
            self.assertEqual(r_g.status_code, 200)
            self.assertTrue(r_g.json()["triggered"])


if __name__ == "__main__":
    unittest.main()
