"""Regresiones de las sesiones de cálculo y de presentación."""
import asyncio
from types import SimpleNamespace
from unittest import IsolatedAsyncioTestCase
from unittest.mock import AsyncMock, patch

import numpy as np

from app.cognitive.fast_router import fast_command_router, request_steps
from app.cognitive.lesson_motion import lesson
from app.cognitive.scientific_scene import build_scene_from_prompt
from app.providers import coherent_dictation
from app.session import Session


class MotionAndVoice(IsolatedAsyncioTestCase):
    def setUp(self):
        self.s = Session(None, None, None)
        self.s.privacy_local_only = True
        self.s.send = AsyncMock()
        self.s.send_ui_with_ack = AsyncMock(return_value=(True,1,"ok"))

    def test_flow(self):
        cases = {
            "Necesito una animación en Manim de Fourier descomponiendo una señal no periódica":"fourier",
            "Muéstrame la ecuación del calor de Fourier":"heat",
            "Quiero la escena geométrica de la diferencia al cuadrado":"difference",
            "¿Me muestras la simulación determinista de un doble péndulo según el Lagrangiano?":"pendulum",
            "Necesito ver una proyección ortogonal":"projection",
        }
        for q, name in cases.items():
            self.assertEqual(fast_command_router.route(q)["model"],name)
        self.assertIsNone((fast_command_router.route("Muéstrame la proyección ortogonal de (4,2) en (1,3)") or {}).get("model"))
        self.assertEqual(fast_command_router.route("Mueve el slider al 50%")["t"],50)
        self.assertEqual(len(request_steps("Anima un helicoide con una partícula y luego mueve el slider al 50%")),2)

    def test_custom_motion(self):
        cmd=fast_command_router.route("Anima con Manim y(x,t) = sen(2*x-t)")
        self.assertEqual(cmd["model"],"evolution")
        frames=lesson(cmd["model"],cmd["expression"])["frames"]
        self.assertNotEqual(frames[0]["paths"][-1],frames[8]["paths"][-1])
        cmd=fast_command_router.route("Fourier de x(t) = exp(-t^2)*cos(3*t)")
        self.assertLess(lesson(cmd["model"],cmd["expression"])["frames"][-1]["rms"],.001)
        for expr in ["1/x", "3*x", "open(t)", "x**20+t"]:
            with self.assertRaises(ValueError):
                lesson("evolution",expr)
        self.assertEqual(fast_command_router.route("Ponme una animación de Fourier")["model"],"fourier")

    async def test_ordered(self):
        await self.s.respond(text="Anima un helicoide con una partícula y luego mueve el slider al 50%",speak=False)
        cmds=[c.args[0] for c in self.s.send_ui_with_ack.await_args_list]
        self.assertEqual([cmd["action"] for cmd in cmds],["sci3d_load","sci3d_set_time"])
        self.assertEqual(cmds[-1]["scene_id"],cmds[0]["scene_id"])
        self.assertTrue(cmds[-1]["relative"])

    def test_fourier(self):
        frames=lesson("fourier")["frames"]
        self.assertGreater(frames[0]["rms"],.1)
        self.assertLess(frames[-1]["rms"],.0001)
        self.assertGreater(len(frames[-1]["paths"]),6)

    def test_dynamics(self):
        E = [f["energy"] for f in lesson("pendulum")["frames"]]
        self.assertLess(np.ptp(E),1e-5)
        for kind in ("heat","projection","difference","sum"):
            frames=lesson(kind)["frames"]
            self.assertNotEqual(frames[0]["paths"],frames[-1]["paths"])

    def test_robot(self):
        arm=build_scene_from_prompt("Muéstrame un brazo robótico de tres grados de libertad")
        self.assertEqual(len(arm["geometries"]),4)
        for frame in arm["geometries"][-1]["frames"][::10]:
            length=np.linalg.norm(np.diff(frame["positions"],axis=0),axis=1)
            np.testing.assert_allclose(length,[1.2,1.5,1.15],atol=.00003)

    def test_vortex(self):
        field=build_scene_from_prompt("Quiero ver un rotacional, un vórtice")
        self.assertTrue(field["timeline"]["enabled"])
        self.assertEqual(field["geometries"][0]["kind"],"vectors")

    async def test_motion_time(self):
        s=self.s
        q="Quiero un helicoide y que hagas una partícula moviéndose por esa superficie helicoidal"
        self.assertEqual(fast_command_router.route(q)["action"],"sci3d_build")
        await s.respond(text=q,speak=False)
        scene=s.send_ui_with_ack.await_args.args[0]["scene"]
        self.assertTrue(scene["timeline"]["enabled"])
        self.assertIn("particles",[g["kind"] for g in scene["geometries"]])
        s.send_ui_with_ack.return_value=False,2,"no_frame"
        await s.respond(text="Mueve la partícula al instante 2.5",speak=False)
        cmd=s.send_ui_with_ack.await_args.args[0]
        self.assertEqual(cmd["scene_id"],scene["scene_id"])
        self.assertEqual(cmd["t"],2.5)
        self.assertFalse(cmd["playing"])
        self.assertIn("No pude confirmar",[c.kwargs["text"] for c in s.send.await_args_list if c.args[0]=="subtitle"][-1])

    async def test_video_ack(self):
        s=self.s
        with patch("app.cognitive.manim_runner.manim_runner.render_lesson",AsyncMock(return_value={"ok":True,"url":"/api/lessons/test.mp4"})):
            await s.respond(text="Muéstrame una animación con Manim de la transformada de Fourier",speak=False)
        calls = [c.args[0] for c in s.send_ui_with_ack.await_args_list]
        self.assertEqual([c["action"] for c in calls],["simulation_loaded","lesson_video"])
        self.assertEqual(calls[0]["simulation"]["id"],calls[1]["scene_id"])

    async def test_hands_and_noise(self):
        s=self.s
        s._client_speaking=True
        s.microphone=SimpleNamespace(feed=AsyncMock(side_effect=[("start",b""),("filtered_noise",b"")]),
                                    last_audio_classification={})
        s.job=asyncio.create_task(asyncio.sleep(3))
        try:
            await s.handle_proactive_event({"payload":{"gesture_action":"interrupt_speech"}})
            s.send.assert_not_awaited()
            await s.audio(bytes(1024))
            await s.audio(bytes(1024))
            self.assertEqual([c.kwargs["active"] for c in s.send.await_args_list if c.kwargs.get("action")=="speech_hold"],[True,False])
            self.assertFalse(s.job.done())
            self.assertTrue(s._client_speaking)
        finally:
            await s.cancel_job()

    async def test_no_words(self):
        s=self.s
        s.providers=SimpleNamespace(transcribe=AsyncMock(return_value=""))
        s._client_speaking=True
        await s._hold_for_input(True)
        s.transcript_buffer.start_utterance("sound")
        await s._queue_voice(b"empty")
        await s._voice_worker
        self.assertFalse(s._speech_held)
        self.assertIsNone(s.job)

    def test_coherence(self):
        self.assertEqual(coherent_dictation("la granja no tiene luz"),"la granja no tiene luz")
        self.assertEqual(coherent_dictation("el péndulo según la granja no"),"el péndulo según el lagrangiano")
        self.assertIn("Fourier",coherent_dictation("plataforma de Furia List para una señal"))
