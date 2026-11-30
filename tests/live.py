"""Cinco etapas con modelos reales y un servidor de prueba con memoria temporal."""
import asyncio
import base64
import io
import json
import socket
import tempfile
import wave
from pathlib import Path
from unittest.mock import patch

import httpx
import numpy as np
import uvicorn
from PIL import Image, ImageDraw
from websockets.asyncio.client import connect

from app import config
from app.maths import present
from app.providers import Providers


async def receive(ws, kind):
    async with asyncio.timeout(config.TIMEOUT + 15):
        while True:
            item = json.loads(await ws.recv())
            if item["type"] == "error":
                raise RuntimeError(item["message"])
            if item["type"] == kind:
                return item


def pcm16(wav):
    with wave.open(io.BytesIO(wav)) as sound:
        assert sound.getnchannels() == 1 and sound.getsampwidth() == 2
        samples = np.frombuffer(sound.readframes(sound.getnframes()), dtype="<i2")
        count = int(len(samples) * 16000 / sound.getframerate())
        mono = np.interp(np.arange(count) * sound.getframerate() / 16000, np.arange(len(samples)), samples)
    return bytes(8192) + mono.astype("<i2").tobytes() + bytes(32000)


async def run(base):
    wsurl = base.replace("http://", "ws://") + "/ws"
    async with httpx.AsyncClient(base_url=base, timeout=config.TIMEOUT, trust_env=False) as http:
        async with connect(wsurl, max_size=16_000_000) as ws:
            await receive(ws, "ready")
            await ws.send(json.dumps({"type":"text","seq":1,"text":"¿Cuánto es dos más dos? Respondé con el número."}))
            reply = await receive(ws, "answer")
            assert "4" in reply["source"] or "cuatro" in reply["source"].lower(), reply["source"]
            await receive(ws, "done")
            print("1. Texto / respuesta real:", reply["source"], flush=True)

            audio = pcm16(await Providers(http).speech("Cuánto es dos más dos"))
            await ws.send(json.dumps({"type":"mic_on","seq":2}))
            await receive(ws, "mic_ready")
            async def feed():
                for start in range(0, len(audio), 1024):
                    await ws.send(audio[start:start+1024].ljust(1024,b"\0"))
            await feed()
            transcribed = await receive(ws, "transcript")
            assert "dos" in transcribed["text"], transcribed
            playback = None
            answer_seen = False
            async with asyncio.timeout(config.TIMEOUT + 20):
                while True:
                    event = json.loads(await ws.recv())
                    if event["type"] in {"error","voice_error"}:
                        raise RuntimeError(event["message"])
                    if event["type"] == "answer":
                        answer_seen = True
                    if event["type"] == "audio":
                        playback = event
                    if event["type"] == "done":
                        break
            assert answer_seen and playback
            assert base64.b64decode(playback["data"])[:4] == b"RIFF"
            await feed()
            barge = await receive(ws, "reset")
            assert barge["gen"] > playback["gen"]
            await ws.send(json.dumps({"type":"mic_off","seq":3}))
            print("2. Voz / transcripción, audio WAV y nuevo turno:", transcribed["text"], flush=True)

            picture = Image.new("RGB",(256,256),"white")
            ImageDraw.Draw(picture).rectangle((32,32,224,224),fill=(220,15,20))
            jpeg = io.BytesIO(); picture.save(jpeg,"JPEG")
            response = await http.post("/api/vision", data={"question":"¿De qué color es el cuadrado central? Contestá en una palabra."},
                                       files={"image":("figura.jpg",jpeg.getvalue(),"image/jpeg")})
            response.raise_for_status()
            sight = response.json()["source"].lower()
            assert "roj" in sight, sight
            print("3. Cámara / JPEG generado y analizado por el modelo:", sight, flush=True)

            math = await present(r"La solución es \(\frac{1}{\sqrt{4}}\).")
            assert "<msqrt>" in math["parts"][1]["mathml"] and "raíz" in math["spoken"]
            assert (await Providers(http).speech(math["spoken"]))[:4] == b"RIFF"
            print("4. Matemáticas / lectura sintetizada:", math["spoken"], flush=True)

        saved = await http.put("/api/profile", json={"note":"Mi nombre es Jacinta.","revision":0})
        saved.raise_for_status()
        assert (await http.get("/api/profile")).json() == saved.json()
        async with connect(wsurl) as new:
            await receive(new,"ready")
            await new.send(json.dumps({"type":"text","seq":1,"text":"¿Cómo me llamo según mi ficha? Respondé con el nombre."}))
            remembered = await receive(new,"answer")
            assert "jacinta" in remembered["source"].lower(), remembered["source"]
        print("5. Memoria / ficha nueva utilizada en otra conexión:", remembered["source"], flush=True)


async def main():
    if (config.CHAT.kind,config.VISION.kind,config.STT.kind,config.TTS.kind) != ("local","local","vosk","windows"):
        raise SystemExit("Esta prueba requiere los cuatro proveedores locales predeterminados.")
    async with httpx.AsyncClient(trust_env=False) as http:
        try:
            (await http.get(f"http://127.0.0.1:{config.LOCAL_PORT}/health")).raise_for_status()
        except httpx.HTTPError:
            raise SystemExit("Abrí iniciar.cmd y esperá a que cargue el modelo antes de verificar.")
    with tempfile.TemporaryDirectory() as temp:
        with patch.object(config, "DATA", Path(temp)), socket.socket() as reserved:
            reserved.bind(("127.0.0.1", 0))
            port = reserved.getsockname()[1]
            server = uvicorn.Server(uvicorn.Config("app.main:app", access_log=False, log_level="warning"))
            running = asyncio.create_task(server.serve(sockets=[reserved]))
            try:
                async with asyncio.timeout(40):
                    while not server.started:
                        if running.done():
                            await running
                            raise RuntimeError("Falló el servidor de prueba")
                        await asyncio.sleep(0.05)
                await run(f"http://127.0.0.1:{port}")
            finally:
                server.should_exit = True
                await running


if __name__ == "__main__":
    asyncio.run(main())

