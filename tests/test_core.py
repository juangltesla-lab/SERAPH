import asyncio
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import httpx

from app import config
from app.config import Endpoint, Fault
from app.maths import present
from app.providers import Providers, jpeg_url
from app.session import Session
from app.storage import Profile


class Contracts(unittest.IsolatedAsyncioTestCase):
    async def test_math_preserves_source_and_reads_nested_formula(self):
        source = r"Resultado: \(\frac{1}{\sqrt{x^2+1}}\)."
        result = await present(source)
        self.assertEqual(result["source"], source)
        self.assertIn("<mfrac>", result["parts"][1]["mathml"])
        self.assertIn("raíz", result["spoken"])
        self.assertNotIn("\\", result["spoken"])

    async def test_unknown_math_keeps_source_and_blocks_misleading_audio(self):
        value = await present(r"\(\operaciondesconocida{3}\)")
        self.assertTrue(value["warning"])
        self.assertEqual(value["spoken"], "")

    async def test_code_is_literal(self):
        quote = chr(96)
        result = await present(quote + "$x$" + quote + r" y \[x^2\]")
        self.assertEqual(len([p for p in result["parts"] if "latex" in p]), 1)

    async def test_compatible_request_and_failure(self):
        requests = []
        def transport(request):
            requests.append(request)
            return httpx.Response(401)
        async with httpx.AsyncClient(transport=httpx.MockTransport(transport)) as client:
            service = Providers(client)
            config_ = Endpoint("compatible", "http://local.invalid/v1", "modelo-de-prueba", "clave-de-prueba")
            with patch.object(config, "VISION", config_), self.assertRaisesRegex(Fault, "401"):
                await service.answer("observá", "Ficha de prueba", [], "data:image/jpeg;base64,/9j/")
        request, = requests
        self.assertEqual(request.headers["Authorization"], "Bearer clave-de-prueba")
        body = json.loads(request.content)
        self.assertEqual(body["messages"][-1]["content"][1]["type"], "image_url")
        self.assertTrue(any("Ficha de prueba" in msg["content"] for msg in body["messages"] if isinstance(msg["content"], str)))

    async def test_compatible_audio_contracts(self):
        def transport(request):
            if request.url.path.endswith("/transcriptions"):
                self.assertIn(b"RIFF", request.content)
                return httpx.Response(200, json={"text": "frase de prueba"})
            self.assertEqual(json.loads(request.content)["input"], "dos al cuadrado")
            return httpx.Response(200, content=b"test-audio", headers={"content-type":"audio/mpeg"})
        target = Endpoint("compatible", "http://example.invalid", "modelo-prueba", "")
        async with httpx.AsyncClient(transport=httpx.MockTransport(transport)) as client:
            with patch.object(config, "STT", target), patch.object(config, "TTS", target):
                self.assertEqual(await Providers(client).transcribe(bytes(2048)), "frase de prueba")
                self.assertEqual(await Providers(client).speech("dos al cuadrado"), b"test-audio")

    async def test_interrupt_cancels_pending_synthesis(self):
        events, waiting = [], asyncio.Event()
        class Socket:
            async def send_json(self, event):
                events.append(event)
        class SlowService:
            async def text_stream(self, *args):
                yield "Contenido exclusivo del ensayo.\n"
            async def speech(self, text):
                waiting.set()
                await asyncio.Event().wait()
        with tempfile.TemporaryDirectory() as temp, patch.object(config,"TTS",Endpoint("windows","","","")):
            session = Session(Socket(), SlowService(), Profile(Path(temp) / "profile.db"))
            await session.control({"type":"text","seq":1,"text":"Prueba","speak":True})
            await asyncio.wait_for(waiting.wait(), 5)
            await session.control({"type":"interrupt","seq":2})
            self.assertFalse(any(e["type"] == "audio" for e in events))
            self.assertEqual(events[-1]["value"], "listo")
            await session.close()

    def test_profile_survives_reopen_and_rejects_stale_write(self):
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "perfil.db"
            saved = Profile(path).save("Física", 0)
            self.assertEqual(Profile(path).read(), saved)
            self.assertIsNone(Profile(path).save("Desactualizado", 0))
            self.assertEqual(Profile(path).save("", 1)["note"], "")

    def test_bad_image_is_rejected(self):
        with self.assertRaises(Fault):
            jpeg_url(b"not a jpeg")


if __name__ == "__main__":
    unittest.main()

