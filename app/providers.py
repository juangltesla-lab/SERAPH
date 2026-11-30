import asyncio
import base64
import io
import json
import subprocess
import threading
import wave

import httpx
from PIL import Image, UnidentifiedImageError

from . import config
from .config import Endpoint, Fault
from .identity import PERSONA

_model = None
_model_lock = threading.Lock()


def local_transcript(pcm: bytes) -> str:
    from vosk import KaldiRecognizer, Model, SetLogLevel
    global _model
    with _model_lock:
        if _model is None:
            if not (config.VOSK_PATH / "am/final.mdl").is_file():
                raise Fault("Falta el modelo español de Vosk. Iniciá SERAPH con iniciar.cmd.")
            SetLogLevel(-1)
            _model = Model(str(config.VOSK_PATH))
    recognizer = KaldiRecognizer(_model, 16000)
    phrases = []
    for start in range(0, len(pcm), 8000):
        if recognizer.AcceptWaveform(pcm[start:start+8000]):
            phrases.append(json.loads(recognizer.Result())["text"])
    phrases.append(json.loads(recognizer.FinalResult())["text"])
    return " ".join(x for x in phrases if x).strip()


def jpeg_url(data: bytes) -> str:
    try:
        with Image.open(io.BytesIO(data)) as photo:
            if photo.format != "JPEG" or max(photo.size) > 1920 or min(photo.size) < 1:
                raise Fault("Usá una captura JPEG de hasta 1920 píxeles por lado.")
            photo.load()
    except (OSError, ValueError, UnidentifiedImageError, Image.DecompressionBombError) as exc:
        raise Fault("El archivo recibido no es una captura JPEG válida.") from exc
    return "data:image/jpeg;base64," + base64.b64encode(data).decode("ascii")


class Providers:
    def __init__(self, http: httpx.AsyncClient):
        self.http = http

    async def post(self, service: Endpoint, path: str, **options) -> httpx.Response:
        if service.url == "https://api.openai.com/v1" and not service.key:
            raise Fault("Falta la clave del proveedor en el .env del servidor.")
        headers = {"Authorization": f"Bearer {service.key}"} if service.key else {}
        try:
            response = await self.http.post(service.url + path, headers=headers, **options)
        except httpx.TimeoutException as exc:
            raise Fault("El proveedor agotó el tiempo de espera. Revisá la carga y SERAPH_TIMEOUT.") from exc
        except httpx.RequestError as exc:
            raise Fault("No se pudo conectar con el proveedor. Revisá el servidor y su URL.") from exc
        if not response.is_success:
            fault = Fault(f"El proveedor devolvió HTTP {response.status_code}. Revisá modelo, credencial y registro del proveedor.")
            fault.provider_status = response.status_code
            raise fault
        return response

    def completion(
        self,
        question: str,
        profile: str,
        history: list[dict],
        image: str | None = None,
        system_prompt: str | None = None,
    ):
        service = config.VISION if image else config.CHAT
        messages = [{"role": "system", "content": system_prompt or PERSONA}]
        if profile:
            messages.append({"role": "user", "content": "Datos de mi ficha personal que elegí compartir: " + profile})
        messages.extend(history)
        content = ([{"type": "text", "text": question}, {"type": "image_url", "image_url": {"url": image}}]
                   if image else question)
        messages.append({"role": "user", "content": content})
        body = {"model": service.model, "messages": messages}
        if service.kind == "local":
            body.update(max_tokens=900, temperature=0.45)
        return service, body

    async def answer(
        self,
        question: str,
        profile: str,
        history: list[dict],
        image: str | None = None,
        system_prompt: str | None = None,
    ) -> str:
        service, body = self.completion(question, profile, history, image, system_prompt=system_prompt)
        response = await self.post(service, "/chat/completions", json=body)
        try:
            reply = response.json()["choices"][0]["message"]["content"]
            if not isinstance(reply, str) or not reply.strip() or len(reply) > 32000:
                raise ValueError
            return reply.strip()
        except (ValueError, KeyError, IndexError, TypeError) as exc:
            raise Fault("El proveedor no entregó una respuesta de texto utilizable.") from exc

    async def text_stream(self, question, profile, history, system_prompt: str | None = None):
        service, body = self.completion(question, profile, history, system_prompt=system_prompt)
        body["stream"] = True
        if service.url == "https://api.openai.com/v1" and not service.key:
            raise Fault("Falta la clave del proveedor de texto en el servidor.")
        headers = {"Authorization": f"Bearer {service.key}"} if service.key else {}
        count = 0
        ended = False
        try:
            async with self.http.stream("POST", service.url+"/chat/completions", json=body, headers=headers) as response:
                if not response.is_success:
                    raise Fault(f"El proveedor de texto devolvió HTTP {response.status_code}.")
                async for line in response.aiter_lines():
                    if not line.startswith("data:"):
                        continue
                    payload = line[5:].strip()
                    if payload == "[DONE]":
                        ended = True
                        break
                    packet = json.loads(payload)
                    if "error" in packet:
                        raise Fault("El proveedor interrumpió la generación.")
                    choices = packet.get("choices")
                    if not choices:
                        continue
                    choice = choices[0]
                    delta = choice.get("delta", {}).get("content")
                    if delta:
                        if not isinstance(delta, str):
                            raise Fault("Formato de texto incremental desconocido.")
                        count += len(delta)
                        if count > 32000:
                            raise Fault("La respuesta superó el tamaño admitido.")
                        yield delta
                    reason = choice.get("finish_reason")
                    if reason:
                        if reason != "stop":
                            raise Fault("El modelo terminó antes de completar la respuesta.")
                        ended = True
            if not ended or not count:
                raise Fault("El proveedor cerró la respuesta antes de completarla.")
        except (httpx.HTTPError, ValueError, KeyError, TypeError, AttributeError) as exc:
            raise Fault("No se pudo leer el flujo de texto del proveedor.") from exc

    async def transcribe(self, pcm: bytes) -> str:
        service = config.STT
        if service.kind == "vosk":
            return await asyncio.to_thread(local_transcript, pcm)
        file = io.BytesIO()
        with wave.open(file, "wb") as audio:
            audio.setparams((1, 2, 16000, 0, "NONE", ""))
            audio.writeframes(pcm)
        response = await self.post(service, "/audio/transcriptions", data={"model": service.model},
                                   files={"file": ("turno.wav", file.getvalue(), "audio/wav")})
        try:
            return response.json()["text"].strip()
        except (ValueError, KeyError, TypeError, AttributeError) as exc:
            raise Fault("El proveedor de transcripción devolvió un formato inesperado.") from exc

    async def local_speech(self, text: str) -> bytes:
        """Síntesis local de respaldo: SAPI en Windows o espeak-ng en Linux/Raspberry Pi 5."""
        import os
        import shutil
        if os.name == "nt":
            process = subprocess.Popen(
                ["powershell.exe", "-NoProfile", "-NonInteractive", "-ExecutionPolicy", "Bypass",
                 "-File", str(config.ROOT / "app/sapi.ps1")],
                stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
            )
            try:
                wav, _ = await asyncio.wait_for(asyncio.to_thread(process.communicate, text.encode("utf-8")), timeout=40)
            finally:
                if process.poll() is None:
                    process.kill()
                    await asyncio.to_thread(process.wait)
            if process.returncode or wav[:4] != b"RIFF":
                raise Fault("Windows no pudo sintetizar la respuesta. Revisá la voz de escritorio española instalada.")
            return wav
        espeak = shutil.which("espeak-ng") or shutil.which("espeak")
        if espeak:
            process = subprocess.Popen(
                [espeak, "-v", "es-419", "--stdout"],
                stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
            )
            try:
                wav, _ = await asyncio.wait_for(asyncio.to_thread(process.communicate, text.encode("utf-8")), timeout=40)
            finally:
                if process.poll() is None:
                    process.kill()
                    await asyncio.to_thread(process.wait)
            if process.returncode == 0 and wav[:4] == b"RIFF":
                return wav
        raise Fault("No hay un sintetizador local disponible en este sistema (instalá espeak-ng o revisá Windows SAPI).")

    async def speech(self, text: str) -> bytes:
        service = config.TTS
        if service.kind == "windows":
            return await self.local_speech(text)
        response = await self.post(service, "/audio/speech", json={
            "model": service.model, "voice": config.VOICE, "input": text, "response_format": "mp3"})
        if not response.content or not response.headers.get("content-type", "").startswith(("audio/", "application/octet-stream")):
            raise Fault("El sintetizador no entregó audio.")
        return response.content

