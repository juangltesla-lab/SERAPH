"""Contrato Fish con transporte aislado. La prueba autenticada se ejecuta con python -m app.fish."""
import asyncio
import base64
import json
import unittest
from contextlib import aclosing
from unittest.mock import AsyncMock, patch

import httpx

from app import config
from app.config import Endpoint, Fault
from app.fish import SAMPLE_RATE, audio_stream, voice_status
from app.providers import Providers


class GatedPCM(httpx.AsyncByteStream):
    def __init__(self):
        self.waiting = asyncio.Event()
        self.release = asyncio.Event()
        self.closed = False

    async def __aiter__(self):
        yield bytes(3)
        yield bytes(4797)
        self.waiting.set()
        await self.release.wait()
        yield bytes(24)

    async def aclose(self):
        self.closed = True


class FishContracts(unittest.IsolatedAsyncioTestCase):
    target = Endpoint("fish", "https://api.fish.audio", "s2.1-pro-free", "sentinel-unit-test")

    async def test_stream_delivers_before_completion_and_cancellation_closes_connection(self):
        wire = GatedPCM()
        def transport(req):
            self.assertEqual(str(req.url), "https://api.fish.audio/v1/tts")
            self.assertEqual(req.headers["Authorization"], "Bearer " + self.target.key)
            self.assertEqual(req.headers["model"], config.FISH_MODEL)
            payload = json.loads(req.content)
            self.assertEqual(payload["reference_id"], config.FISH_REFERENCE_ID)
            self.assertEqual(payload["sample_rate"], SAMPLE_RATE)
            self.assertEqual(payload["format"], "pcm")
            self.assertEqual(payload["text"], "dos equis")
            return httpx.Response(200, headers={"Content-Type":"audio/pcm"}, stream=wire)
        async with httpx.AsyncClient(transport=httpx.MockTransport(transport)) as http:
            with patch.object(config, "TTS", self.target):
                async with aclosing(audio_stream(Providers(http), "dos equis")) as stream:
                    first = await asyncio.wait_for(anext(stream), 2)
                    self.assertEqual(first["encoding"], "pcm16")
                    self.assertEqual(first["sample_rate"], 24000)
                    self.assertEqual(len(base64.b64decode(first["data"])), 4800)
                    next_chunk = asyncio.create_task(anext(stream))
                    await asyncio.wait_for(wire.waiting.wait(), 2)
                    next_chunk.cancel()
                    with self.assertRaises(asyncio.CancelledError):
                        await next_chunk
                    self.assertTrue(wire.closed)

    async def test_no_fallback_on_fish_failure(self):
        async with httpx.AsyncClient(transport=httpx.MockTransport(lambda _: httpx.Response(403))) as http:
            providers = Providers(http)
            with patch.object(config, "TTS", self.target), patch.object(providers, "speech", new_callable=AsyncMock) as local:
                with self.assertRaisesRegex(Fault, "403"):
                    await anext(audio_stream(providers, "hola"))
                local.assert_not_called()

    async def test_rejects_empty_truncated_or_non_audio_payloads(self):
        for mime, bad in (("audio/pcm", b""), ("audio/pcm", b"\x00"), ("application/json", b"{}")):
            with self.subTest(mime=mime, bad=bad), patch.object(config, "TTS", self.target):
                async with httpx.AsyncClient(transport=httpx.MockTransport(
                    lambda _: httpx.Response(200, content=bad, headers={"Content-Type":mime})
                )) as http:
                    with self.assertRaises(Fault):
                        await anext(audio_stream(Providers(http), "hola"))

    def test_no_key_selects_local_only_on_windows_with_visible_reason(self):
        env = {"SERAPH_TTS_PROVIDER":"fish", "FISH_API_KEY":""}
        with patch.dict("os.environ", env), patch.object(config.os,"name","nt"), patch.object(config,"TTS_REQUESTED","fish"):
            resolved = config.endpoint("TTS", "fish", "")
            with patch.object(config, "TTS", resolved):
                self.assertEqual(voice_status()["provider"], "windows")
                self.assertIn("Falta FISH_API_KEY", voice_status()["reason"])
        with patch.dict("os.environ", env), patch.object(config.os,"name","posix"):
            self.assertEqual(config.endpoint("TTS", "fish", "").kind, "fish")

    def test_voice_status_is_configuration_and_never_discloses_key(self):
        with patch.object(config, "TTS", self.target), patch.object(config, "TTS_REQUESTED", "fish"):
            status = voice_status()
            self.assertEqual(status["connectivity"], "internet")
            self.assertNotIn(self.target.key, json.dumps(status))
            self.assertNotIn(self.target.key, repr(self.target))

