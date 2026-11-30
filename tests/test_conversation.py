"""Regresión de transporte real por loopback; STT/TTS y modelo no se invocan en la red."""
import asyncio
import json
import os
import socket
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import httpx
import uvicorn
from websockets.asyncio.client import connect

from app import config
from app.config import Endpoint
from app.main import app


class ControlledProvider:
    """Entrega dos bloques controlables para observar límites y cancelación de trabajos."""
    def __init__(self):
        self.history_lengths = []
        self.generation_blocked = asyncio.Event()
        self.speech_blocked = asyncio.Event()
        self.generation_closed = asyncio.Event()
        self.speech_closed = asyncio.Event()
        self.hold_audio = False

    async def text_stream(self, question, profile, history):
        self.history_lengths.append(len(history))
        yield "### Paso 1: Planteamiento inicial\nDefinimos las variables principales del sistema y establecemos la relación diferencial básica para analizar su comportamiento físico.\n\n"
        if question == "mantener abierto":
            self.generation_blocked.set()
            try:
                await asyncio.Event().wait()
            finally:
                self.generation_closed.set()
        yield "### Paso 2: Resultado final\nAl integrar ambos lados obtenemos la expresión cerrada que permite evaluar el sistema en cualquier instante de tiempo.\n"

    async def speech(self, text):
        if self.hold_audio:
            self.speech_blocked.set()
            try:
                await asyncio.Event().wait()
            finally:
                self.speech_closed.set()
        return b"audio de prueba"


class ConversationRoute(unittest.IsolatedAsyncioTestCase):
    async def test_history_interrupt_disconnect_and_replay(self):
        with tempfile.TemporaryDirectory() as temp, socket.socket() as port:
            port.bind(("127.0.0.1", 0))
            address = f"127.0.0.1:{port.getsockname()[1]}"
            with patch.object(config, "DATA", Path(temp)), patch.dict(os.environ, {"SERAPH_ABRIR":"0"}), patch.object(
                config, "TTS", Endpoint("windows", "", "", "")
            ):
                server = uvicorn.Server(uvicorn.Config(app, access_log=False, log_level="error", timeout_graceful_shutdown=3))
                server_task = asyncio.create_task(server.serve(sockets=[port]))
                try:
                    async with asyncio.timeout(40):
                        while not server.started:
                            if server_task.done():
                                await server_task
                                self.fail("El servidor no inició")
                            await asyncio.sleep(0.02)
                        provider = ControlledProvider()
                        app.state.providers = provider
                        async with httpx.AsyncClient(base_url=f"http://{address}", trust_env=False) as http:
                            await self.exercise(address, http, provider)
                finally:
                    server.should_exit = True
                    await server_task

    async def events_to(self, ws, expected):
        events = []
        while True:
            event = json.loads(await ws.recv())
            self.assertNotIn(event["type"], {"error", "voice_error"}, event)
            events.append(event)
            if event["type"] == expected:
                return events

    async def exercise(self, address, http, provider):
        url = f"ws://{address}/ws"
        async with connect(url) as ws:
            await self.events_to(ws, "ready")
            for seq in range(1, 56):
                await ws.send(json.dumps({"type":"text","seq":seq,"text":f"demuestra el teorema de Stokes paso a paso {seq}","speak":False}))
                events = await self.events_to(ws, "done")
                if seq == 1:
                    card = next(e["card"] for e in events if e["type"] == "answer")
                    save = await http.post("/api/cards/" + card["id"])
                    self.assertEqual(save.status_code, 200)
                self.assertTrue(all(e["seq"] == seq for e in events))
                self.assertGreaterEqual(len([e for e in events if e["type"] == "block"]), 1)
                ans = next(e for e in events if e["type"] == "answer")
                self.assertEqual(len(ans["card"]["steps"]), 2)
            self.assertEqual(max(provider.history_lengths), 12)
            self.assertEqual(provider.history_lengths[-1], 12)

            provider.hold_audio = True
            await ws.send(json.dumps({"type":"text","seq":56,"text":"mantener abierto","speak":True}))
            await asyncio.gather(provider.generation_blocked.wait(), provider.speech_blocked.wait())
            await ws.send(json.dumps({"type":"interrupt","seq":57}))
            cut = []
            while True:
                ev = json.loads(await ws.recv())
                cut.append(ev)
                if ev.get("type") == "state" and ev.get("value") == "listo":
                    break
            self.assertEqual(cut[-1]["value"], "listo")
            self.assertTrue(provider.generation_closed.is_set())
            self.assertTrue(provider.speech_closed.is_set())
            self.assertFalse(any(e["type"] in {"answer","audio","done"} for e in cut))

            provider.speech_blocked.clear()
            provider.speech_closed.clear()
            await ws.send(json.dumps({"type":"replay","seq":58,"response_id":card["id"]}))
            await provider.speech_blocked.wait()
        # Cerrar la conexión en pleno replay cancela la síntesis previa.
        await provider.speech_closed.wait()
        provider.hold_audio = False
        first, second = [step["id"] for step in card["steps"]]
        async with connect(url) as next_ws:
            await self.events_to(next_ws, "ready")
            await next_ws.send(json.dumps({"type":"replay","seq":1,"response_id":card["id"],"step_id":second}))
            events = await self.events_to(next_ws, "done")
            audio = [e for e in events if e["type"] == "audio"]
            self.assertEqual([(a["response_id"],a["step_id"]) for a in audio], [(card["id"],second)])
            self.assertTrue(all(e["gen"] == 1 and e["seq"] == 1 for e in events))
            await next_ws.send(json.dumps({"type":"replay","seq":2,"response_id":card["id"]}))
            events = await self.events_to(next_ws, "done")
            self.assertEqual([e["step_id"] for e in events if e["type"] == "audio"], [first,second])

