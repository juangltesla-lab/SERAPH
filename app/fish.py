"""Síntesis progresiva Fish Audio, diagnóstico de cuenta y respaldo local."""
from __future__ import annotations

import asyncio
import base64
import os
import struct
import time
from contextlib import aclosing
from typing import TYPE_CHECKING
from urllib.parse import urlsplit

import httpx

from . import config
from .config import Fault

if TYPE_CHECKING:
    from .providers import Providers

API = "https://api.fish.audio"
SAMPLE_RATE = 24000
FALLBACK_STATUS_CODES = {429, 500, 502, 503, 504}


def voice_status() -> dict:
    """Describe la configuración de voz activa sin exponer jamás la clave API."""
    service = config.TTS
    if config.TTS_REQUESTED == "fish" and service.kind == "windows":
        reason = "Falta FISH_API_KEY. Se usa la voz española de Windows en este PC."
    elif service.kind == "fish":
        reason = (
            f"Fish Audio configurado (modelo {service.model}, referencia {config.FISH_REFERENCE_ID[:8]}…)."
            + (" Respaldo local activo si falla la red." if config.TTS_FALLBACK else "")
            if service.key
            else "Falta FISH_API_KEY para sintetizar con Fish Audio."
        )
    elif service.kind == "windows":
        reason = "Voz española de Windows elegida en la configuración del servidor."
    else:
        reason = "Sintetizador compatible elegido en la configuración del servidor."
    if service.kind == "fish":
        connectivity = "internet"
    elif service.kind == "windows" or urlsplit(service.url).hostname in {"localhost", "127.0.0.1", "::1"}:
        connectivity = "local"
    else:
        connectivity = "red del proveedor"
    return {
        "requested": config.TTS_REQUESTED,
        "provider": service.kind,
        "model": service.model if service.kind == "fish" else service.kind,
        "reference_id": config.FISH_REFERENCE_ID if service.kind == "fish" else "",
        "fallback_enabled": config.TTS_FALLBACK,
        "reason": reason,
        "connectivity": connectivity,
    }


def fish_error(code: int) -> Fault:
    advice = {
        401: "Revisá FISH_API_KEY en el servidor.",
        402: "Revisá el modelo elegido y el crédito de la cuenta.",
        403: "La cuenta carece de acceso. Revisá sus permisos sobre la voz.",
        404: "Revisá FISH_REFERENCE_ID y su disponibilidad para esta cuenta.",
        422: "Revisá el identificador de voz y los parámetros de síntesis.",
        429: "Se alcanzó el límite de solicitudes de Fish Audio.",
    }.get(code, "Revisá la disponibilidad de Fish Audio.")
    fault = Fault(f"Fish Audio devolvió HTTP {code}. {advice}")
    fault.provider_status = code
    return fault


async def fish_pcm(
    http: httpx.AsyncClient,
    text: str,
    key: str,
    *,
    temperature: float | None = None,
    top_p: float | None = None,
    chunk_length: int = 160,
    normalize: bool = False,
):
    if not key:
        raise Fault("Configurá FISH_API_KEY en el servidor para usar Fish Audio.")
    eff_temp = (
        float(temperature)
        if temperature is not None
        else float(os.getenv("FISH_TEMPERATURE", "0.35"))
    )
    eff_top_p = (
        float(top_p)
        if top_p is not None
        else float(os.getenv("FISH_TOP_P", "0.75"))
    )
    headers = {"Authorization": f"Bearer {key}", "model": config.FISH_MODEL}
    payload = {
        "text": text,
        "reference_id": config.FISH_REFERENCE_ID,
        "format": "pcm",
        "sample_rate": SAMPLE_RATE,
        "latency": "balanced",
        "normalize": bool(normalize),
        "temperature": max(0.1, min(1.0, eff_temp)),
        "top_p": max(0.1, min(1.0, eff_top_p)),
        "chunk_length": max(100, min(300, int(chunk_length))),
    }
    try:
        async with http.stream(
            "POST",
            API + "/v1/tts",
            headers=headers,
            json=payload,
            follow_redirects=False,
        ) as response:
            if response.status_code != 200:
                raise fish_error(response.status_code)
            mime = response.headers.get("content-type", "").split(";")[0].strip().lower()
            if mime not in {"audio/pcm", "audio/x-pcm", "audio/raw", "application/octet-stream"}:
                raise Fault("Fish Audio no devolvió el audio PCM solicitado.")
            received = False
            carry = b""
            # Reagrupar cortes de red sin partir muestras de 16 bits. Primer bloque de ~100 ms.
            async for raw in response.aiter_bytes(chunk_size=SAMPLE_RATE * 2 // 10):
                if not raw:
                    continue
                data = carry + raw
                if len(data) % 2:
                    carry = data[-1:]
                    data = data[:-1]
                else:
                    carry = b""
                if data:
                    received = True
                    yield data
            if carry:
                raise Fault("Fish Audio interrumpió una muestra PCM.")
            if not received:
                raise Fault("Fish Audio terminó la síntesis sin entregar muestras.")
    except httpx.TimeoutException as exc:
        fault = Fault("Fish Audio agotó el tiempo de espera durante la síntesis.")
        fault.provider_status = 504
        raise fault from exc
    except httpx.RequestError as exc:
        fault = Fault("Se perdió la conexión con Fish Audio durante la síntesis.")
        fault.provider_status = 503
        raise fault from exc


def _is_transient_fish_fault(exc: Fault) -> bool:
    return getattr(exc, "provider_status", None) in FALLBACK_STATUS_CODES


async def audio_stream(providers: Providers, text: str):
    """Devuelve audio progresivo Fish o respaldo local cuando Fish no está disponible."""
    if config.TTS.kind == "fish":
        yielded_any = False
        try:
            async with aclosing(fish_pcm(providers.http, text, config.TTS.key)) as stream:
                async for block in stream:
                    yielded_any = True
                    yield {
                        "encoding": "pcm16",
                        "sample_rate": SAMPLE_RATE,
                        "provider": "fish",
                        "data": base64.b64encode(block).decode("ascii"),
                    }
            return
        except Fault as exc:
            if yielded_any or not config.TTS_FALLBACK or not _is_transient_fish_fault(exc):
                raise
            # Respaldo local automático ante indisponibilidad de red, timeout, 429 o 5xx
            try:
                audio = await providers.local_speech(text)
            except Fault:
                raise exc
            yield {
                "encoding": "file",
                "provider": "local_fallback",
                "fallback_reason": str(exc),
                "data": base64.b64encode(audio).decode("ascii"),
            }
            return
    audio = await providers.speech(text)
    yield {
        "encoding": "file",
        "provider": config.TTS.kind,
        "data": base64.b64encode(audio).decode("ascii"),
    }


async def probe_account(http: httpx.AsyncClient | None = None, *, synthesize: bool = False) -> dict:
    """Verifica acceso real a la referencia de voz Fish Audio y opcionalmente mide latencia de síntesis."""
    key = (os.getenv("FISH_API_KEY") or os.getenv("FISH_AUDIO_API_KEY") or "").strip()
    headers = {"Authorization": f"Bearer {key}"} if key else {}
    own_client = http is None
    client = http or httpx.AsyncClient(timeout=min(config.TIMEOUT, 30.0), trust_env=False)
    try:
        t0 = time.perf_counter()
        info = await client.get(f"{API}/model/{config.FISH_REFERENCE_ID}", headers=headers)
        catalog_ms = round((time.perf_counter() - t0) * 1000, 1)
        if info.status_code != 200:
            raise fish_error(info.status_code)
        voice = info.json()
        if voice.get("_id") != config.FISH_REFERENCE_ID or voice.get("type") != "tts":
            raise Fault("El catálogo no devolvió la referencia TTS solicitada.")
        result = {
            "ok": True,
            "reference_id": config.FISH_REFERENCE_ID,
            "voice_state": voice.get("state", "unknown"),
            "title": voice.get("title", ""),
            "model": config.FISH_MODEL,
            "key_configured": bool(key),
            "catalog_ms": catalog_ms,
        }
        if synthesize:
            if not key:
                raise Fault("Falta FISH_API_KEY. Quedan pendientes el acceso de la cuenta y la generación real.")
            t1 = time.perf_counter()
            ttfa_ms = None
            samples = 0
            peak = 0
            async for block in fish_pcm(client, "Hola, soy SERAPH.", key):
                if ttfa_ms is None:
                    ttfa_ms = round((time.perf_counter() - t1) * 1000, 1)
                samples += len(block) // 2
                peak = max(peak, max(abs(value) for (value,) in struct.iter_unpack("<h", block)))
            total_ms = round((time.perf_counter() - t1) * 1000, 1)
            if samples < SAMPLE_RATE // 10 or peak == 0:
                raise Fault("La prueba no produjo una señal de voz utilizable.")
            result.update({
                "synthesized": True,
                "duration_s": round(samples / SAMPLE_RATE, 2),
                "sample_rate": SAMPLE_RATE,
                "peak_pcm": peak,
                "ttfa_ms": ttfa_ms,
                "total_ms": total_ms,
            })
        return result
    finally:
        if own_client:
            await client.aclose()


async def probe() -> None:
    """Consulta el identificador y, con credencial, genera una frase de prueba."""
    res = await probe_account(synthesize=True)
    print("Referencia presente en el catálogo. Estado:", res["voice_state"], flush=True)
    print(
        f"Síntesis real recibida. {res['duration_s']:.2f} s de PCM a {res['sample_rate']} Hz "
        f"(TTFA {res['ttfa_ms']} ms, total {res['total_ms']} ms)."
    )


if __name__ == "__main__":
    try:
        asyncio.run(probe())
    except (Fault, httpx.RequestError, ValueError) as error:
        raise SystemExit(str(error) if isinstance(error, Fault) else "No se pudo consultar Fish Audio.")
