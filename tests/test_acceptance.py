"""Pruebas de aceptación end-to-end para la reestructuración de SERAPH DROID."""
import asyncio
import json
import socket
import tempfile
import unittest
from contextlib import aclosing
from pathlib import Path
from unittest.mock import AsyncMock, patch

import httpx
import uvicorn
from websockets.asyncio.client import connect

from app import config
from app.cognitive import (
    CognitiveOrchestrator,
    audit_llm_response,
    check_dimensional_equation,
    has_forbidden_speech_artifacts,
    latex_to_natural_spanish,
    validate_speech_text,
)
from app.config import Endpoint
from app.fish import audio_stream
from app.main import app
from app.maths import present
from app.providers import Providers
from app.storage import Profile


class AcceptanceCognitiveAndScientific(unittest.IsolatedAsyncioTestCase):
    async def _run_direct(self, question: str):
        with tempfile.TemporaryDirectory() as temp:
            profile = Profile(Path(temp) / "perfil.db")
            async with httpx.AsyncClient() as http:
                orch = CognitiveOrchestrator(Providers(http), profile)
                return await orch.answer_direct(question)

    async def test_01_maxwell_speed_of_light_proof(self):
        resp = await self._run_direct(
            "Demuestra la velocidad de propagación de la luz a partir de las ecuaciones de Maxwell en el vacío"
        )
        data = resp.to_dict()
        for key in ("display_text", "speech_text", "equations", "definitions", "validation", "visual_state"):
            self.assertIn(key, data)
        self.assertEqual(resp.validation["status"], "verified")
        self.assertTrue(resp.validation["verified"])
        self.assertTrue(resp.validation["dimensional_check"]["valid"])
        self.assertTrue(resp.validation["algebraic_check"]["valid"])
        self.assertIn(r"\sqrt{\mu_0 \varepsilon_0}", resp.display_text)
        self.assertIn("2.99792458", resp.display_text)
        self.assertGreaterEqual(len(resp.definitions), 5)
        self.assertGreaterEqual(len(resp.equations), 4)
        self.assertTrue(resp.visuals and "<svg" in resp.visuals[0]["svg"])
        self.assertEqual(has_forbidden_speech_artifacts(resp.speech_text), [])
        self.assertNotIn("empezar fracción", resp.speech_text.lower())
        self.assertNotIn("línea base", resp.speech_text.lower())

    async def test_02_second_order_ode_solution_and_verification(self):
        resp = await self._run_direct("Resuelve la ecuación diferencial de segundo orden y'' - 3y' + 2y = 0")
        self.assertEqual(resp.validation["status"], "verified")
        self.assertTrue(resp.validation["algebraic_check"]["valid"])
        self.assertIn("C_{1}", resp.display_text)
        self.assertIn("C_{2}", resp.display_text)
        self.assertTrue(resp.visuals and "<svg" in resp.visuals[0]["svg"])
        self.assertEqual(has_forbidden_speech_artifacts(resp.speech_text), [])

    async def test_03_partial_derivative_for_beginner(self):
        resp = await self._run_direct("Explícame una derivada parcial como a un estudiante principiante")
        self.assertEqual(resp.validation["status"], "verified")
        self.assertEqual(resp.pedagogy["level"], "principiante")
        self.assertIn("2xy", resp.display_text)
        self.assertTrue(resp.visuals and "<svg" in resp.visuals[0]["svg"])
        self.assertEqual(has_forbidden_speech_artifacts(resp.speech_text), [])
        self.assertIn("?", resp.speech_text)  # Pregunta de comprensión

    async def test_04_cross_product_and_geometric_interpretation(self):
        resp = await self._run_direct("Desarrolla el producto vectorial de (1, 2, 3) y (4, 5, 6) y justifica su interpretación geométrica")
        self.assertEqual(resp.validation["status"], "verified")
        # (1,2,3) x (4,5,6) = (-3, 6, -3)
        self.assertIn("-3", resp.display_text)
        self.assertIn("6", resp.display_text)
        self.assertIn("paralelogramo", resp.display_text.lower())
        self.assertIn("ortogonal", resp.display_text.lower())
        self.assertTrue(resp.visuals and "<svg" in resp.visuals[0]["svg"])
        self.assertEqual(has_forbidden_speech_artifacts(resp.speech_text), [])

    async def test_05_detect_dimensionally_incorrect_equation(self):
        for bad_eq in ("F = m * v", "E = m * c", "v = a * t^2", "c = mu_0 * epsilon_0"):
            with self.subTest(eq=bad_eq):
                chk = check_dimensional_equation(bad_eq)
                self.assertTrue(chk["checked"])
                self.assertFalse(chk["valid"])

        resp = await self._run_direct("¿Es dimensionalmente correcta la ecuación F = m * v?")
        self.assertEqual(resp.validation["status"], "contradiction_detected")
        self.assertFalse(resp.validation["dimensional_check"]["valid"])
        self.assertTrue(resp.validation["contradictions"])
        self.assertEqual(has_forbidden_speech_artifacts(resp.speech_text), [])

        # Auditoría post-LLM también atrapa inconsistencias
        audit = audit_llm_response("comprueba", r"Entonces la fuerza es \(F = m v\) y la velocidad es el número de onda.")
        self.assertEqual(audit.status, "contradiction_detected")
        self.assertTrue(audit.contradictions)

    async def test_06_verbalize_all_math_categories_without_latex_or_mathspeak(self):
        expressions = [
            ("fraccion_simple", r"\frac{1}{\sqrt{\mu_0 \varepsilon_0}}"),
            ("fraccion_anidada", r"\frac{1}{2 + \frac{1}{3}}"),
            ("derivada_ordinaria", r"\frac{d^2 y}{dx^2} + 2\frac{dy}{dx} + y = 0"),
            ("derivada_parcial", r"\frac{\partial^2 \mathbf{E}}{\partial t^2} = c^2 \nabla^2 \mathbf{E}"),
            ("integral_definida", r"\int_0^\pi \sin(x)\,dx"),
            ("integral_contorno", r"\oint_C \mathbf{E} \cdot d\mathbf{l}"),
            ("integral_doble", r"\iint_S \mathbf{F} \cdot d\mathbf{S}"),
            ("operadores_vectoriales", r"\nabla \times \mathbf{B} = \mu_0 \varepsilon_0 \frac{\partial \mathbf{E}}{\partial t}"),
            ("limite_y_sumatoria", r"\lim_{x \to 0} \frac{\sin x}{x} = 1, \sum_{i=1}^{n} a_i"),
            ("producto_vectorial", r"\mathbf{a} \times \mathbf{b}"),
            ("tensor", r"T^{\mu\nu} = g_{\mu\nu} c^2"),
            ("matriz", r"\begin{pmatrix} 1 & 2 \\ 3 & 4 \end{pmatrix}"),
            ("dirac", r"\langle \phi | \hat{H} | \psi \rangle"),
            ("notacion_cientifica", r"c = 2.998 \times 10^{8}\ \mathrm{m/s}"),
        ]
        for label, tex in expressions:
            with self.subTest(category=label):
                spoken = latex_to_natural_spanish(tex)
                clean, remaining = validate_speech_text(spoken)
                self.assertTrue(clean, f"Habla vacía para {label}")
                self.assertEqual(remaining, [], f"Artefactos prohibidos en {label}: {remaining} -> {clean}")
                low = clean.lower()
                for banned in ("empezar fracción", "finalizar fracción", "diagonal inversa", "línea base", "guion bajo", "frac", "sqrt", "\\"):
                    self.assertNotIn(banned, low, f"Se coló '{banned}' en {label}: {clean}")
                # También a través de present() con KaTeX
                rendered = await present(r"\(" + tex + r"\)")
                self.assertEqual(rendered["warning"], "", f"KaTeX warning en {label}: {rendered['warning']}")
                self.assertEqual(has_forbidden_speech_artifacts(rendered["spoken"]), [])

    async def test_07_fish_audio_odd_chunk_framing_and_connectivity_fallback(self):
        # 1. Cortes impares de bytes PCM no deben romper el streaming
        class OddChunks(httpx.AsyncByteStream):
            async def __aiter__(self):
                yield b"\x01\x02\x03"
                yield b"\x04\x05\x06"

        target = Endpoint("fish", "https://api.fish.audio", "s2.1-pro-free", "unit-key")
        async with httpx.AsyncClient(transport=httpx.MockTransport(
            lambda _: httpx.Response(200, headers={"Content-Type": "audio/pcm"}, stream=OddChunks())
        )) as http:
            with patch.object(config, "TTS", target):
                packets = []
                async with aclosing(audio_stream(Providers(http), "prueba de audio")) as stream:
                    async for pkt in stream:
                        packets.append(pkt)
                self.assertTrue(packets)
                self.assertEqual(packets[0]["provider"], "fish")

        # 2. Fallo de conectividad con Fish Audio -> respaldo local automático
        def fail_network(_):
            raise httpx.ConnectError("Sin red")

        async with httpx.AsyncClient(transport=httpx.MockTransport(fail_network)) as http:
            providers = Providers(http)
            with (
                patch.object(config, "TTS", target),
                patch.object(config, "TTS_FALLBACK", True),
                patch.object(providers, "local_speech", new_callable=AsyncMock, return_value=b"RIFF....WAVE") as local_mock,
            ):
                pkt = await anext(audio_stream(providers, "hola desde respaldo"))
                self.assertEqual(pkt["provider"], "local_fallback")
                self.assertEqual(pkt["encoding"], "file")
                local_mock.assert_awaited_once()

    async def test_08_interrupt_resume_and_connectivity_error_on_ws(self):
        class FailingThenWorkingProvider:
            def __init__(self):
                self.fail_next = True
                self.http = httpx.AsyncClient()

            async def text_stream(self, question, profile, history, system_prompt=None):
                if self.fail_next:
                    self.fail_next = False
                    raise config.Fault("No se pudo conectar con el proveedor. Revisá el servidor y su URL.")
                yield "Respuesta recuperada correctamente tras la reconexión.\n"

            async def speech(self, text):
                return b"RIFF0000WAVE"

            async def local_speech(self, text):
                return b"RIFF0000WAVE"

        with tempfile.TemporaryDirectory() as temp, socket.socket() as port:
            port.bind(("127.0.0.1", 0))
            address = f"127.0.0.1:{port.getsockname()[1]}"
            with (
                patch.object(config, "DATA", Path(temp)),
                patch.dict("os.environ", {"SERAPH_ABRIR": "0"}),
                patch.object(config, "TTS", Endpoint("windows", "", "", "")),
                patch.object(config, "GEMINI_API_KEY", ""),
            ):
                server = uvicorn.Server(uvicorn.Config(app, access_log=False, log_level="error", timeout_graceful_shutdown=3))
                server_task = asyncio.create_task(server.serve(sockets=[port]))
                try:
                    async with asyncio.timeout(30):
                        while not server.started:
                            await asyncio.sleep(0.02)
                        prov = FailingThenWorkingProvider()
                        app.state.providers = prov
                        async with connect(f"ws://{address}/ws") as ws:
                            ready = json.loads(await ws.recv())
                            self.assertEqual(ready["type"], "ready")
                            # 1. Fallo de conectividad del proveedor -> error limpio
                            await ws.send(json.dumps({"type": "text", "seq": 1, "text": "Hola mundo sin red", "speak": False}))
                            got_error = False
                            while True:
                                ev = json.loads(await ws.recv())
                                if ev["type"] == "error":
                                    got_error = True
                                    self.assertIn("conectar", ev["message"].lower())
                                    break
                            self.assertTrue(got_error)
                            # 2. Recuperación y consulta científica verificada (Maxwell) + interrupción y reanudación
                            await ws.send(json.dumps({"type": "text", "seq": 2, "text": "Demuestra la velocidad de la luz con Maxwell en el vacío", "speak": True}))
                            saw_visual_state = False
                            saw_answer = False
                            while True:
                                ev = json.loads(await ws.recv())
                                if ev["type"] == "state" and "visual_state" in ev:
                                    saw_visual_state = True
                                if ev["type"] == "answer":
                                    saw_answer = True
                                    self.assertEqual(ev["validation"]["status"], "verified")
                                    self.assertEqual(has_forbidden_speech_artifacts(ev["speech_text"]), [])
                                if ev["type"] == "done":
                                    break
                            self.assertTrue(saw_visual_state)
                            self.assertTrue(saw_answer)
                            # 3. Interrumpir y reanudar otro turno inmediatamente
                            await ws.send(json.dumps({"type": "interrupt", "seq": 3}))
                            while True:
                                ev = json.loads(await ws.recv())
                                if ev["type"] == "state" and ev["value"] == "listo":
                                    break
                            await ws.send(json.dumps({"type": "text", "seq": 4, "text": "Hola de nuevo", "speak": False}))
                            while True:
                                ev = json.loads(await ws.recv())
                                if ev["type"] == "done":
                                    break
                        await prov.http.aclose()
                finally:
                    server.should_exit = True
                    await server_task


if __name__ == "__main__":
    unittest.main()
