"""Pruebas locales de voz, órdenes compuestas y confirmación de la vista."""
import asyncio
import unittest
from types import SimpleNamespace
from unittest.mock import AsyncMock, patch

from app.cognitive.fast_router import fast_command_router, request_steps
from app.cognitive.usse import usse
from app.session import Session, cognitive_router


class PresentationFlow(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        self.session = Session(None, None, None)
        self.session.privacy_local_only = True
        self.session.send = AsyncMock()
        await self.session.reset()

    async def test_camera_then_wave_one_turn(self):
        s = self.session
        s.send_ui_with_ack = AsyncMock(side_effect=[(False, 4, "permission_denied"), (True, 5, "rendered")])
        await s.respond(text="Seraf, enciende la cámara y luego muéstrame una onda electromagnética en 3D", speak=False)
        actions = [call.args[0] for call in s.send_ui_with_ack.await_args_list]
        self.assertEqual([x["action"] for x in actions], ["settings_apply", "sci3d_load"])
        self.assertEqual(actions[0]["setting"], "camera")
        scene = actions[1]["scene"]
        self.assertEqual(scene["request_analysis"]["physical_system"], "plane_em_wave")
        self.assertEqual([o["id"] for o in scene["spec"]["objects"]], ["E", "cB", "S", "punta_S"])
        self.assertTrue(scene["diagnostics"]["all_finite"])
        events = s.send.await_args_list
        self.assertEqual(sum(c.args[0] == "done" for c in events), 1)
        reply = next(c.kwargs["text"] for c in events if c.args[0] == "subtitle")
        self.assertIn("No pude confirmar", reply)
        self.assertIn("Poynting", reply)

    async def test_edit_same_wave(self):
        s = self.session
        s.send_ui_with_ack = AsyncMock(return_value=(True, 4, "rendered"))
        await s.respond(text="Muéstrame una onda electromagnética en 3D y cambia la frecuencia a 2", speak=False)
        before, after = [call.args[0]["scene"] for call in s.send_ui_with_ack.await_args_list]
        self.assertEqual(before["scene_id"], after["scene_id"])
        self.assertGreater(after["revision"], before["revision"])
        self.assertEqual(after["parameters"]["freq"]["value"], 2)
        self.assertNotEqual(before["geometries"][0], after["geometries"][0])

    async def test_no_false_ack(self):
        s = self.session
        text = "Ilustra una taza topológica en el laboratorio"
        s.send_ui_with_ack = AsyncMock(return_value=(False, 10, "no_frame"))
        await s.respond(text=text, speak=False)
        reply = next(c.kwargs["text"] for c in s.send.await_args_list if c.args[0] == "subtitle")
        self.assertIn("No pude confirmar", reply)
        self.assertNotIn("tienes", reply)
        self.assertEqual(len(s.send_ui_with_ack.await_args.args[0]["scene"]["geometries"]), 6)

    def test_specific_vector_and_coordinates(self):
        cmd = fast_command_router.route("Muéstrame el vector de Poynting en el laboratorio")
        self.assertEqual(cmd["action"], "sci3d_build")
        text = "Suma los vectores (3,2) y (-1,3)"
        self.assertEqual(request_steps(text), [text])
        self.assertEqual(fast_command_router.route(text)["action"], "open_dsl_scene")
        self.assertEqual(len(request_steps("Seraf, muéstrame la simulación de una onda electromagnética")), 1)

    async def test_silence_then_restore_with_request(self):
        s = self.session
        s.send_ui_with_ack = AsyncMock(return_value=(True, 1, "ok"))
        s.conference.configure(enabled=True, ptt_active=True)
        s.transcript_buffer.start_utterance("quiet")
        s.transcript_buffer.append_segment("Seraf, quiero que te calles un momento", status="finalized")
        await s._queue_voice(b"")
        await s._voice_worker
        self.assertTrue(s.conference.silent_listening)
        self.assertEqual(s.evaluate_contextual_utterance("Carlos, quiero que hables")["action"], "ignore")
        self.assertFalse(fast_command_router.route("Seraf, quiero que hables")["enabled"])
        ctx = s.evaluate_contextual_utterance("Desilénciate y muéstrame la taza topológica")
        self.assertFalse(s.conference.silent_listening)
        self.assertTrue(ctx["allow_speech"])
        self.assertEqual(ctx["effective_text"], "muéstrame la taza topológica")

    async def test_second_piece_first_and_corrections(self):
        s = self.session
        s.providers = SimpleNamespace()
        async def recognize(pcm, **_):
            if pcm == b"first":
                await asyncio.sleep(0.03)
                return "Calcula la fuerza para 16000 kg"
            return "La masa es de 6000 kg"
        s.providers.transcribe = recognize
        s.respond = AsyncMock()
        async def classify(**_):
            yield SimpleNamespace(kind="token", text=label)
        with patch.object(cognitive_router, "stream_response", classify):
            label = "CORRIGE"
            for piece in [b"first", b"last"]:
                s.transcript_buffer.start_utterance(piece.decode())
                await s._queue_voice(piece)
            await s._voice_worker
            await s.job
            s.respond.assert_awaited_once()
            text = s.respond.await_args.kwargs["text"]
            self.assertLess(text.index("16000"), text.index("Corrección"))
            self.assertTrue(text.endswith("6000 kg"))
            label = "REEMPLAZA"
            self.assertEqual(await s._reconcile_voice(text, "Otro ejercicio"), "Otro ejercicio")
            label = "AMPLIA"
            self.assertEqual(await s._reconcile_voice("Inciso A", "Inciso B"), "Inciso A\nInciso B")

    def test_spoken_units(self):
        for value in (r"$8.93 \times 10^{-4} \text{m/s}^2$", "8,93 m/s²", r"9.81 \mathrm{m/s^2}"):
            spoken = usse.process(value).provider_text.lower()
            self.assertIn("metros por segundo al cuadrado", spoken)
            self.assertNotRegex(spoken, r"barra|dólares|cruz|punto 10")
