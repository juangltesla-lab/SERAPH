"""Pruebas de TTS redundante (Fish -> Google Cloud -> Piper offline), comandos de voz e identidad embebida."""
import asyncio
import base64
import json
import os
import socket
import tempfile
import unittest
from contextlib import aclosing
from pathlib import Path
from unittest.mock import patch

import httpx
import uvicorn
from websockets.asyncio.client import connect

from app import config
from app.cognitive import parse_voice_command
from app.config import Endpoint
from app.main import app
from app.providers import Providers
from app.tts_manager import TTSManager, google_tts_status


class EmbeddedAndRedundantTTS(unittest.IsolatedAsyncioTestCase):
    def test_identity_has_no_observatorio_in_html(self):
        html = (config.ROOT / "app/static/index.html").read_text(encoding="utf-8")
        self.assertNotIn("Observatorio", html)
        self.assertIn("<title>SERAPH</title>", html)
        self.assertIn("SERAPH DROID — Scientific Intelligence System", html)

    def test_google_tts_never_assumes_gemini_key_works(self):
        with (
            patch.object(config, "GOOGLE_TTS_KEY", ""),
            patch.object(config, "GOOGLE_APP_CREDS", ""),
            patch.dict(os.environ, {"GEMINI_API_KEY": "fake-gemini-key"}),
        ):
            st = google_tts_status()
            self.assertFalse(st["configured"])
            self.assertIn("GEMINI_API_KEY", st["reason"])
            ids = {v["id"] for v in st["voices"]}
            self.assertEqual(
                ids,
                {
                    "es-US-Chirp3-HD-Charon",
                    "es-US-Chirp3-HD-Algenib",
                    "es-US-Chirp3-HD-Orus",
                    "es-US-Chirp3-HD-Fenrir",
                },
            )

    async def test_redundant_fallback_fish_to_google_and_to_piper_offline(self):
        mgr = TTSManager()
        target = Endpoint("fish", "https://api.fish.audio", "s2.1-pro-free", "key-test")

        # Caso 1: Fish falla por red -> Google Cloud TTS configurado responde LINEAR16
        def fish_down_google_ok(req: httpx.Request):
            if "fish.audio" in str(req.url):
                raise httpx.ConnectError("Sin red hacia Fish")
            if "texttospeech.googleapis.com" in str(req.url):
                self.assertEqual(req.headers["X-Goog-Api-Key"], "gtts-key")
                body = json.loads(req.content)
                self.assertEqual(body["voice"]["name"], "es-US-Chirp3-HD-Charon")
                return httpx.Response(200, json={"audioContent": base64.b64encode(b"RIFFGOOGLEWAVE").decode("ascii")})
            return httpx.Response(404)

        async with httpx.AsyncClient(transport=httpx.MockTransport(fish_down_google_ok)) as http:
            with (
                patch.object(config, "TTS", target),
                patch.object(config, "TTS_FALLBACK", True),
                patch.object(config, "TTS_MAX_RETRIES", 0),
                patch.object(config, "GOOGLE_TTS_KEY", "gtts-key"),
            ):
                async with aclosing(mgr.stream_sentence(Providers(http), "Prueba de redundancia.")) as st:
                    pkt = await anext(st)
                    self.assertEqual(pkt["provider"], "google")
                    self.assertEqual(pkt["voice"], "es-US-Chirp3-HD-Charon")
                    self.assertTrue(pkt.get("fallback_reason"))

        # Caso 2: Sin internet (Fish y Google caídos) -> Piper TTS offline masculino (es_MX-ald-medium) genera WAV real
        mgr.reset_circuit_breakers()
        def all_net_down(req: httpx.Request):
            raise httpx.ConnectError("Sin conexión a internet")

        async with httpx.AsyncClient(transport=httpx.MockTransport(all_net_down)) as http:
            with (
                patch.object(config, "TTS", target),
                patch.object(config, "TTS_FALLBACK", True),
                patch.object(config, "TTS_MAX_RETRIES", 0),
                patch.object(config, "GOOGLE_TTS_KEY", "gtts-key"),
            ):
                async with aclosing(mgr.stream_sentence(Providers(http), "Hola, soy SERAPH sin conexión.")) as st:
                    pkt = await anext(st)
                    self.assertEqual(pkt["provider"], "piper")
                    self.assertTrue(pkt["voice"].startswith("es_"), f"Voz Piper esperada en español, obtuvo {pkt['voice']!r}")
                    wav = base64.b64decode(pkt["data"])
                    self.assertEqual(wav[:4], b"RIFF")
                    self.assertGreater(len(wav), 4000)

    def test_all_voice_navigation_commands_parse(self):
        cases = [
            ("SERAPH, vuelve al inicio", "mode", {"mode": "entity"}),
            ("Muéstrame la demostración", "mode", {"mode": "pedagogy"}),
            ("Repite el segundo paso", "replay_step", {"step_number": 2}),
            ("Explícame esa ecuación", "explain_current_equation", {}),
            ("Amplía la gráfica", "mode", {"mode": "lab"}),
            ("Guarda esta tarjeta", "save_card", {}),
            ("Abre nuestra última conversación", "mode", {"mode": "memory", "open_latest": True}),
            ("Muéstrame lo que estás viendo", "open_camera", {}),
            ("Detén la explicación", "pause_explanation", {}),
            ("Continúa desde donde quedamos", "resume_explanation", {}),
        ]
        for phrase, action, extras in cases:
            with self.subTest(phrase=phrase):
                parsed = parse_voice_command(phrase)
                self.assertIsNotNone(parsed)
                self.assertEqual(parsed["action"], action)
                for k, v in extras.items():
                    self.assertEqual(parsed.get(k), v)

    async def test_ws_voice_commands_and_boot_and_diagnostics_endpoints(self):
        with tempfile.TemporaryDirectory() as temp, socket.socket() as port:
            port.bind(("127.0.0.1", 0))
            address = f"127.0.0.1:{port.getsockname()[1]}"
            with (
                patch.object(config, "DATA", Path(temp)),
                patch.dict(os.environ, {"SERAPH_ABRIR": "0"}),
                patch.object(config, "TTS", Endpoint("windows", "", "", "")),
            ):
                server = uvicorn.Server(uvicorn.Config(app, access_log=False, log_level="error", timeout_graceful_shutdown=3))
                server_task = asyncio.create_task(server.serve(sockets=[port]))
                try:
                    async with asyncio.timeout(30):
                        while not server.started:
                            await asyncio.sleep(0.02)
                        async with httpx.AsyncClient(base_url=f"http://{address}", trust_env=False) as http:
                            boot = (await http.get("/api/boot-status")).json()
                            self.assertTrue(boot["ready"])
                            self.assertGreaterEqual(len(boot["subsystems"]), 5)

                            diag = (await http.get("/api/tts/diagnostics?network=false")).json()
                            self.assertTrue(diag["providers"]["piper"]["available"])
                            self.assertFalse(diag["providers"]["google"]["configured"])

                            sample = (await http.post("/api/tts/sample", json={"provider": "piper", "text": "Hola SERAPH."})).json()
                            self.assertTrue(sample["ok"])
                            self.assertEqual(sample["provider"], "piper")
                            self.assertEqual(base64.b64decode(sample["data"])[:4], b"RIFF")

                            # WebSocket: generar demostración Maxwell y luego ejecutar comandos por voz
                            async with connect(f"ws://{address}/ws") as ws:
                                self.assertEqual(json.loads(await ws.recv())["type"], "ready")
                                await ws.send(json.dumps({
                                    "type": "text", "seq": 1,
                                    "text": "Demuestra la velocidad de la luz con Maxwell en el vacío",
                                    "speak": False,
                                }))
                                while json.loads(await ws.recv())["type"] != "done":
                                    pass

                                # Comando: Guarda esta tarjeta -> guarda realmente en SQLite
                                await ws.send(json.dumps({"type": "text", "seq": 2, "text": "Guarda esta tarjeta", "speak": False}))
                                saw_save = False
                                while True:
                                    ev = json.loads(await ws.recv())
                                    if ev["type"] == "ui_command" and ev["action"] == "save_card":
                                        saw_save = ev["saved"]
                                    if ev["type"] == "done":
                                        break
                                self.assertTrue(saw_save)
                                saved_cards = (await http.get("/api/cards")).json()
                                self.assertEqual(len(saved_cards), 1)

                                # Comando: Amplía la gráfica -> ui_command lab
                                await ws.send(json.dumps({"type": "text", "seq": 3, "text": "Amplía la gráfica", "speak": False}))
                                saw_lab = False
                                while True:
                                    ev = json.loads(await ws.recv())
                                    if ev["type"] == "ui_command" and ev["action"] == "mode" and ev["mode"] == "lab":
                                        saw_lab = True
                                    if ev["type"] == "done":
                                        break
                                self.assertTrue(saw_lab)

                                # Comando: SERAPH, vuelve al inicio -> ui_command entity
                                await ws.send(json.dumps({"type": "text", "seq": 4, "text": "SERAPH, vuelve al inicio", "speak": False}))
                                saw_entity = False
                                while True:
                                    ev = json.loads(await ws.recv())
                                    if ev["type"] == "ui_command" and ev["action"] == "mode" and ev["mode"] == "entity":
                                        saw_entity = True
                                    if ev["type"] == "done":
                                        break
                                self.assertTrue(saw_entity)
                finally:
                    server.should_exit = True
                    await server_task


if __name__ == "__main__":
    unittest.main()
