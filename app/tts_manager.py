"""Administrador centralizado y redundante de síntesis de voz (TTS) para SERAPH.

Orden de prioridad:
1. Fish Audio (voz de referencia 04d7593e072941f4bae365ab23eb911a, streaming PCM16).
2. Google Cloud Text-to-Speech (solo si hay internet y credencial Cloud TTS válida;
   evaluando voces masculinas Chirp3-HD: Charon, Algenib, Orus, Fenrir).
3. Piper TTS offline (voz masculina latinoamericana es_MX-ald-medium, compatible con RPi 5 y Windows)
   con respaldo OS (espeak-ng / Windows SAPI).

Nunca cambia de voz a mitad de una frase: la conmutación ocurre solo en fronteras de oración.
"""
from __future__ import annotations

import asyncio
import base64
import io
import os
import threading
import time
import wave
from contextlib import aclosing
from typing import TYPE_CHECKING, AsyncIterator

import httpx

from . import config
from .config import Fault
from .fish import SAMPLE_RATE, fish_pcm, probe_account

if TYPE_CHECKING:
    from .providers import Providers

GOOGLE_TTS_ENDPOINT = "https://texttospeech.googleapis.com/v1/text:synthesize"
GEMINI_TTS_BASE_URL = "https://generativelanguage.googleapis.com/v1beta/models"
TRANSIENT_HTTP_CODES = {408, 429, 500, 502, 503, 504}

_piper_lock = threading.Lock()
_piper_voice = None
_piper_loaded_path = ""


def _piper_available() -> tuple[bool, str]:
    try:
        import piper  # noqa: F401
    except ImportError:
        return False, "Paquete piper-tts no instalado."
    if not config.PIPER_VOICE_PATH.is_file():
        return False, f"Falta el modelo ONNX de Piper en {config.PIPER_VOICE_PATH.name}."
    cfg_path = config.PIPER_VOICE_PATH.with_suffix(".onnx.json")
    if not cfg_path.is_file():
        return False, f"Falta el archivo de configuración {cfg_path.name}."
    return True, f"Piper listo ({config.PIPER_VOICE_PATH.stem}, masculina es-MX, 100% offline)."


def _synthesize_piper_wav(text: str) -> bytes:
    global _piper_voice, _piper_loaded_path
    ok, reason = _piper_available()
    if not ok:
        raise Fault(reason)
    from piper import PiperVoice

    model_path = str(config.PIPER_VOICE_PATH)
    with _piper_lock:
        if _piper_voice is None or _piper_loaded_path != model_path:
            _piper_voice = PiperVoice.load(model_path)
            _piper_loaded_path = model_path
        voice = _piper_voice
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        voice.synthesize_wav(text, wf)
    wav_bytes = buf.getvalue()
    if len(wav_bytes) < 64 or wav_bytes[:4] != b"RIFF":
        raise Fault("Piper TTS no generó un archivo WAV válido.")
    return wav_bytes


def google_tts_status() -> dict:
    """Comprueba credenciales reales de Google Cloud TTS sin asumir que GEMINI_API_KEY sirva."""
    has_api_key = bool(config.GOOGLE_TTS_KEY)
    creds_file = bool(config.GOOGLE_APP_CREDS and os.path.isfile(config.GOOGLE_APP_CREDS))
    has_gemini_only = bool(os.getenv("GEMINI_API_KEY", "").strip()) and not (has_api_key or creds_file)
    configured = has_api_key
    if has_api_key:
        reason = f"Credencial GOOGLE_CLOUD_TTS_KEY configurada. Voz preferida: {config.GOOGLE_TTS_VOICE}."
    elif creds_file:
        reason = (
            "Se detectó GOOGLE_APPLICATION_CREDENTIALS, pero para uso ligero sin SDK pesado "
            "definí GOOGLE_CLOUD_TTS_KEY (API key de Cloud Text-to-Speech) en .env."
        )
    elif has_gemini_only:
        reason = (
            "Se detectó GEMINI_API_KEY, pero esa clave no habilita automáticamente Google Cloud Text-to-Speech. "
            "Falta GOOGLE_CLOUD_TTS_KEY con la API Cloud Text-to-Speech habilitada."
        )
    else:
        reason = "No configurado. Falta GOOGLE_CLOUD_TTS_KEY en .env (requiere API Cloud Text-to-Speech en GCP)."
    return {
        "configured": configured,
        "voice": config.GOOGLE_TTS_VOICE,
        "voices": list(config.GOOGLE_TTS_VOICES),
        "reason": reason,
    }


async def synthesize_google_tts(
    http: httpx.AsyncClient,
    text: str,
    voice_name: str | None = None,
    *,
    is_ssml: bool = False,
) -> bytes:
    """Sintetiza con Google Cloud Text-to-Speech (Chirp3-HD masculino, LINEAR16 WAV 24 kHz)."""
    key = config.GOOGLE_TTS_KEY
    if not key:
        raise Fault("Google Cloud TTS no tiene GOOGLE_CLOUD_TTS_KEY configurada en .env.")
    chosen_voice = voice_name or config.GOOGLE_TTS_VOICE
    lang_code = "-".join(chosen_voice.split("-")[:2]) if "-" in chosen_voice else "es-US"
    payload = {
        "input": {"ssml": text} if is_ssml else {"text": text},
        "voice": {"languageCode": lang_code, "name": chosen_voice},
        "audioConfig": {"audioEncoding": "LINEAR16", "sampleRateHertz": 24000},
    }
    try:
        response = await http.post(
            GOOGLE_TTS_ENDPOINT,
            headers={"X-Goog-Api-Key": key, "Content-Type": "application/json"},
            json=payload,
            timeout=config.TTS_TIMEOUT,
        )
    except httpx.TimeoutException as exc:
        fault = Fault("Google Cloud TTS agotó el tiempo de espera.")
        fault.provider_status = 504
        raise fault from exc
    except httpx.RequestError as exc:
        fault = Fault("Sin conectividad con Google Cloud TTS.")
        fault.provider_status = 503
        raise fault from exc

    if response.status_code != 200:
        advice = {
            400: "Parámetros o nombre de voz no válidos en Google Cloud TTS.",
            401: "Clave GOOGLE_CLOUD_TTS_KEY inválida.",
            403: "La clave no tiene habilitada la API Cloud Text-to-Speech o carece de permisos.",
            429: "Límite de cuota alcanzado en Google Cloud TTS.",
        }.get(response.status_code, "Error de servicio en Google Cloud TTS.")
        fault = Fault(f"Google Cloud TTS devolvió HTTP {response.status_code}. {advice}")
        fault.provider_status = response.status_code
        raise fault

    try:
        audio_b64 = response.json()["audioContent"]
        raw = base64.b64decode(audio_b64)
        if not raw:
            raise ValueError("audioContent vacío")
        return raw
    except (ValueError, KeyError, TypeError) as exc:
        raise Fault("Google Cloud TTS devolvió una respuesta sin audio utilizable.") from exc


def _edge_tts_available() -> tuple[bool, str]:
    try:
        import edge_tts  # noqa: F401
    except ImportError:
        return False, "Paquete edge-tts no instalado."
    return True, f"Voz neuronal nativa lista ({config.EDGE_TTS_VOICE}, masculina en español, sin costo ni cuota)."


_EDGE_TTS_MEM_CACHE: dict[str, bytes] = {}
_EDGE_TTS_CACHE_DIR = config.DATA / "tts_cache"
_EDGE_PREWARM_PHRASES = (
    "Listo.",
    "Pausado.",
    "Continuamos.",
    "Siguiente paso.",
    "Paso anterior.",
    "Reiniciado.",
    "¡Choca esos cinco!",
    "¡La buena mi socio, nos pillamos!",
    "¡Esa es, parcero! ¡Choca esos cinco, qué nota!",
    "¡Hágale pues mi hermano, la buena!",
    "¡Qué chimba, socio! ¡Todo bien, todo bonito!",
    "¡Con toda, parce! ¡Ahí estamos firmes!",
    "¡Epa, mi socio! ¡Así es que se trabaja, pues!",
    "Contador pausado.",
    "Contador reanudado.",
    "Contador minimizado.",
    "Contador reiniciado.",
    "Contador en el centro.",
    "Contador visible.",
    "Contador de 1 minuto iniciado.",
    "Contador de 2 minutos iniciado.",
    "Contador de 3 minutos iniciado.",
    "Contador de 5 minutos iniciado.",
    "Contador de 10 minutos iniciado.",
    "Contador de 15 minutos iniciado.",
    "Contador de 20 minutos iniciado.",
    "Sesión terminada.",
    "Demostración geométrica del binomio al cuadrado lista en el primer paso.",
    "Demostración visual de Pitágoras abierta en el paso inicial.",
    "Binomio al cubo cargado en su primera etapa.",
    "Diferencia de cuadrados abierta en el paso inicial.",
    "Recta numérica con enteros negativos lista.",
    "Escena de fracciones con denominador común lista.",
)


def _edge_cache_key(voice: str, rate: str, volume: str, text: str) -> str:
    import hashlib
    raw = f"{voice}|{rate}|{volume}|{text.strip()}".encode("utf-8")
    return hashlib.sha256(raw).hexdigest()[:24]


async def prewarm_fast_tts_cache() -> int:
    """Pre-genera en segundo plano las confirmaciones cortas de aula en la misma voz Edge Neural (es-CL-LorenzoNeural)."""
    ok, _ = _edge_tts_available()
    if not ok:
        return 0
    warmed = 0
    for phrase in _EDGE_PREWARM_PHRASES:
        try:
            await synthesize_edge_tts(phrase, lang="es")
            warmed += 1
        except Exception:
            break
    return warmed


async def synthesize_edge_tts(
    text: str,
    voice_name: str | None = None,
    *,
    lang: str = "es",
) -> bytes:
    """Sintetiza con voz neuronal nativa en español (Edge TTS: consonantes claras, volumen estable, sin alterar el tono).

    Usa caché instantánea (RAM + disco) para confirmaciones cortas (<= 180 caracteres) con la misma voz exacta.
    """
    try:
        import edge_tts
    except ImportError as exc:
        raise Fault("Paquete edge-tts no instalado en el entorno.") from exc

    from .cognitive.multilingual import edge_voice_for_language

    default_es = (voice_name or config.EDGE_TTS_VOICE or "es-CL-LorenzoNeural").strip()
    chosen = voice_name.strip() if (voice_name and lang == "es") else edge_voice_for_language(lang, default_es_voice=default_es)

    clean_txt = (text or "").strip()
    use_cache = 0 < len(clean_txt) <= 180
    cache_key = _edge_cache_key(chosen, config.EDGE_TTS_RATE, config.EDGE_TTS_VOLUME, clean_txt) if use_cache else ""
    if use_cache:
        mem_hit = _EDGE_TTS_MEM_CACHE.get(cache_key)
        if mem_hit:
            return mem_hit
        disk_path = _EDGE_TTS_CACHE_DIR / f"{cache_key}.mp3"
        if disk_path.is_file():
            try:
                raw_disk = disk_path.read_bytes()
                if len(raw_disk) >= 256:
                    if len(_EDGE_TTS_MEM_CACHE) > 160:
                        _EDGE_TTS_MEM_CACHE.clear()
                    _EDGE_TTS_MEM_CACHE[cache_key] = raw_disk
                    return raw_disk
            except Exception:
                pass

    try:
        comm = edge_tts.Communicate(
            clean_txt or text,
            voice=chosen,
            rate=config.EDGE_TTS_RATE,
            volume=config.EDGE_TTS_VOLUME,
            pitch="+0Hz",
        )
        chunks = bytearray()
        # Timeout acotado (6.5 s) en Edge TTS para evitar bloqueos largos y caer al instante a Piper si Edge se congestiona
        async with asyncio.timeout(min(max(config.TTS_TIMEOUT, 6.5), 10.0)):
            async for item in comm.stream():
                if item.get("type") == "audio" and item.get("data"):
                    chunks.extend(item["data"])
        if len(chunks) < 256:
            raise Fault("Edge Neural TTS devolvió un audio vacío.")
        audio_bytes = bytes(chunks)
        if use_cache:
            if len(_EDGE_TTS_MEM_CACHE) > 160:
                _EDGE_TTS_MEM_CACHE.clear()
            _EDGE_TTS_MEM_CACHE[cache_key] = audio_bytes
            try:
                _EDGE_TTS_CACHE_DIR.mkdir(parents=True, exist_ok=True)
                (_EDGE_TTS_CACHE_DIR / f"{cache_key}.mp3").write_bytes(audio_bytes)
            except Exception:
                pass
        return audio_bytes
    except TimeoutError as exc:
        fault = Fault("Edge Neural TTS agotó el tiempo de espera.")
        fault.provider_status = 504
        raise fault from exc
    except Fault:
        raise
    except Exception as exc:
        fault = Fault(f"Error en Edge Neural TTS ({type(exc).__name__}): {str(exc)[:140]}")
        fault.provider_status = 503
        raise fault from exc


def _resolve_gemini_voice_name(voice_name: str | None = None) -> str:
    raw = (voice_name or config.GEMINI_TTS_VOICE or "Charon").strip()
    if "-" in raw:
        candidate = raw.split("-")[-1].strip()
        if candidate in {"Charon", "Algenib", "Orus", "Fenrir", "Puck"}:
            return candidate
    return raw if raw in {"Charon", "Algenib", "Orus", "Fenrir", "Puck"} else "Charon"


async def synthesize_gemini_tts(
    http: httpx.AsyncClient,
    text: str,
    voice_name: str | None = None,
    *,
    lang: str = "es",
) -> bytes:
    """Sintetiza con Google Gemini Native TTS (voces masculinas Charon/Orus/Fenrir usando GEMINI_API_KEY)."""
    key = config.GEMINI_API_KEY
    if not key:
        raise Fault("Google Gemini TTS requiere GEMINI_API_KEY en .env.")
    chosen_voice = _resolve_gemini_voice_name(voice_name)
    style_hint = (
        "Lee con voz masculina natural, clara y ritmo ágil en español latinoamericano (sin añadir ni quitar palabras):"
        if lang == "es"
        else "Read clearly in a natural calm male voice without adding or omitting words:"
    )
    payload = {
        "contents": [{"parts": [{"text": f"{style_hint}\n{text}"}]}],
        "generationConfig": {
            "responseModalities": ["AUDIO"],
            "speechConfig": {
                "voiceConfig": {
                    "prebuiltVoiceConfig": {"voiceName": chosen_voice}
                }
            },
        },
    }
    url = f"{GEMINI_TTS_BASE_URL}/{config.GEMINI_TTS_MODEL}:generateContent"
    try:
        response = await http.post(
            url,
            headers={"x-goog-api-key": key, "Content-Type": "application/json"},
            json=payload,
            timeout=max(config.TTS_TIMEOUT, 25.0),
        )
    except httpx.TimeoutException as exc:
        fault = Fault("Google Gemini TTS agotó el tiempo de espera.")
        fault.provider_status = 504
        raise fault from exc
    except httpx.RequestError as exc:
        fault = Fault("Sin conectividad con Google Gemini TTS.")
        fault.provider_status = 503
        raise fault from exc

    if response.status_code != 200:
        fault = Fault(f"Google Gemini TTS devolvió HTTP {response.status_code}.")
        fault.provider_status = response.status_code
        raise fault

    try:
        data = response.json()
        part_data = None
        mime = ""
        for cand in data.get("candidates") or []:
            for part in (cand.get("content") or {}).get("parts") or []:
                inline = part.get("inlineData") or part.get("inline_data")
                if inline and inline.get("data"):
                    part_data = base64.b64decode(inline["data"])
                    mime = str(inline.get("mimeType") or inline.get("mime_type") or "")
                    break
            if part_data:
                break
        if not part_data:
            raise ValueError("Respuesta sin bloque de audio")
        if part_data[:4] == b"RIFF":
            return part_data
        sample_rate = 24000
        if "rate=" in mime:
            try:
                sample_rate = int(mime.split("rate=", 1)[1].split(";", 1)[0])
            except ValueError:
                sample_rate = 24000
        buf = io.BytesIO()
        with wave.open(buf, "wb") as wf:
            wf.setnchannels(1)
            wf.setsampwidth(2)
            wf.setframerate(sample_rate)
            wf.writeframes(part_data)
        return buf.getvalue()
    except (ValueError, KeyError, TypeError) as exc:
        raise Fault("Google Gemini TTS devolvió audio ilegible.") from exc


class TTSManager:
    """Orquestador redundante Fish -> Google Cloud TTS -> Piper offline -> OS local."""

    def __init__(self):
        self._degraded_until: dict[str, float] = {}
        self._last_errors: dict[str, str] = {}
        self._audio_cache: dict[tuple[str, str, str], dict] = {}
        self.preferred_edge_voice: str = config.EDGE_TTS_VOICE
        self.preferred_google_voice: str = config.GOOGLE_TTS_VOICE
        self.active_provider: str = config.TTS.kind
        self.manual_provider_override: str | None = None

    @property
    def manual_override(self) -> str | None:
        return self.manual_provider_override

    def set_provider_override(self, provider: str | None) -> str:
        allowed = {None, "auto", "edge", "fish", "openai", "google", "gemini", "piper", "local", "windows"}
        if provider not in allowed:
            raise Fault(f"Proveedor TTS no reconocido: {provider}")
        self.manual_provider_override = None if provider in (None, "auto") else provider
        self.reset_circuit_breakers()
        return self.manual_provider_override or "auto"

    def _is_degraded(self, provider: str) -> bool:
        until = self._degraded_until.get(provider, 0.0)
        if until and time.monotonic() < until:
            return True
        if until:
            self._degraded_until.pop(provider, None)
        return False

    def _mark_degraded(self, provider: str, reason: str):
        self._degraded_until[provider] = time.monotonic() + config.TTS_COOLDOWN_S
        self._last_errors[provider] = reason

    def _mark_healthy(self, provider: str):
        self._degraded_until.pop(provider, None)
        self._last_errors.pop(provider, None)

    def reset_circuit_breakers(self):
        self._degraded_until.clear()
        self._last_errors.clear()

    def provider_order(self) -> list[str]:
        if self.manual_provider_override:
            ov = self.manual_provider_override
            if ov == "edge":
                return ["edge", "gemini", "piper", "local_os"] if config.TTS_FALLBACK else ["edge"]
            if ov == "fish":
                return ["fish", "edge", "openai", "google", "gemini", "piper", "local_os"] if config.TTS_FALLBACK else ["fish"]
            if ov == "openai":
                return ["openai", "edge", "fish", "gemini", "piper", "local_os"] if config.TTS_FALLBACK else ["openai"]
            if ov == "google":
                return ["google", "edge", "gemini", "piper", "local_os"] if config.TTS_FALLBACK else ["google"]
            if ov == "gemini":
                return ["gemini", "edge", "piper", "local_os"] if config.TTS_FALLBACK else ["gemini"]
            if ov == "piper":
                return ["piper", "local_os"]
            if ov in ("local", "windows"):
                return ["piper", "local_os"]
        if config.TTS.kind == "edge":
            order = ["edge"]
            if config.TTS_FALLBACK:
                if config.GEMINI_API_KEY:
                    order.append("gemini")
                order.extend(["piper", "local_os"])
            return order
        if config.TTS.kind == "gemini":
            order = ["gemini"]
            if config.TTS_FALLBACK:
                if _edge_tts_available()[0]:
                    order.append("edge")
                order.extend(["piper", "local_os"])
            return order
        if config.TTS.kind == "google":
            return ["google", "edge", "gemini", "piper", "local_os"] if config.TTS_FALLBACK else ["google"]
        if config.TTS.kind == "piper":
            return ["piper", "local_os"]
        if config.TTS.kind == "windows":
            if os.getenv("SERAPH_TTS_PROVIDER", "").strip().lower() == "windows":
                return ["windows"]
            order: list[str] = []
            if _edge_tts_available()[0]:
                order.append("edge")
            if config.GOOGLE_TTS_KEY:
                order.append("google")
            if config.GEMINI_API_KEY:
                order.append("gemini")
            order.extend(["piper", "local_os"])
            return order
        if config.TTS.kind == "compatible":
            return ["compatible", "piper", "local_os"]
        # Orden Fish explícito: preserva compatibilidad con pruebas de redundancia Fish -> Google -> Piper
        order = ["fish"]
        if config.TTS_FALLBACK:
            if config.OPENAI_API_KEY:
                order.append("openai")
            if config.GOOGLE_TTS_KEY:
                order.append("google")
            if config.GEMINI_API_KEY:
                order.append("gemini")
            order.extend(["piper", "local_os"])
        return order

    async def _stream_fish_with_retry(self, providers: Providers, text: str) -> AsyncIterator[dict]:
        attempts = 1 + config.TTS_MAX_RETRIES
        streaming_enabled = os.getenv("SERAPH_TTS_STREAMING", "1").strip() not in {"0", "false", "no"}
        last_exc: Fault | None = None
        for attempt in range(attempts):
            yielded = False
            try:
                if not streaming_enabled:
                    # Modo diagnóstico sin streaming: acumula el PCM completo de la oración en un WAV único
                    pcm_all = bytearray()
                    async with aclosing(fish_pcm(providers.http, text, config.TTS.key)) as stream:
                        async for block in stream:
                            pcm_all.extend(block)
                    buf = io.BytesIO()
                    with wave.open(buf, "wb") as wf:
                        wf.setnchannels(1)
                        wf.setsampwidth(2)
                        wf.setframerate(SAMPLE_RATE)
                        wf.writeframes(bytes(pcm_all))
                    self._mark_healthy("fish")
                    yield {
                        "encoding": "file",
                        "sample_rate": SAMPLE_RATE,
                        "provider": "fish",
                        "voice": config.FISH_REFERENCE_ID,
                        "data": base64.b64encode(buf.getvalue()).decode("ascii"),
                    }
                    return
                async with aclosing(fish_pcm(providers.http, text, config.TTS.key)) as stream:
                    async for block in stream:
                        yielded = True
                        yield {
                            "encoding": "pcm16",
                            "sample_rate": SAMPLE_RATE,
                            "provider": "fish",
                            "voice": config.FISH_REFERENCE_ID,
                            "data": base64.b64encode(block).decode("ascii"),
                        }
                self._mark_healthy("fish")
                return
            except Fault as exc:
                last_exc = exc
                status = getattr(exc, "provider_status", None)
                # No reintentar si ya salió audio (no cortar frase) ni en errores de credenciales 401/403/404
                if yielded or status not in TRANSIENT_HTTP_CODES or attempt + 1 >= attempts:
                    raise
                await asyncio.sleep(0.35 * (attempt + 1))
        if last_exc:
            raise last_exc

    def google_voice_for_lang(self, lang: str = "es") -> str:
        if lang == "en":
            return "en-US-Chirp3-HD-Charon"
        if lang == "fr":
            return "fr-FR-Chirp3-HD-Charon"
        return self.preferred_google_voice

    async def stream_sentence(self, providers: Providers, text: str, *, lang: str = "es") -> AsyncIterator[dict]:
        """Sintetiza UNA oración/segmento completo con adaptación fonética por proveedor."""
        from .cognitive.phonetic_dict import apply_phonetic_adaptation

        plain_text, _ = apply_phonetic_adaptation(text, provider="fish", lang=lang)
        plain_text = plain_text or text

        if config.TTS.kind == "windows" and not self.manual_provider_override and os.getenv("SERAPH_TTS_PROVIDER", "").strip().lower() == "windows":
            audio = await providers.speech(plain_text)
            yield {"encoding": "file", "provider": "windows", "voice": "os-local", "language": lang, "data": base64.b64encode(audio).decode("ascii")}
            return

        if config.TTS.kind == "compatible":
            audio = await providers.speech(plain_text)
            yield {"encoding": "file", "provider": "compatible", "voice": config.VOICE, "language": lang, "data": base64.b64encode(audio).decode("ascii")}
            return

        errors: list[str] = []
        fallback_used = False
        first_provider_error = ""

        for idx, provider in enumerate(self.provider_order()):
            if idx == 0 and self._is_degraded(provider) and config.TTS_FALLBACK:
                first_provider_error = self._last_errors.get(provider, f"{provider} en pausa temporal tras fallo previo.")
                fallback_used = True
                continue

            if provider == "edge":
                edge_ok, _ = _edge_tts_available()
                if not edge_ok or self._is_degraded("edge"):
                    continue
                try:
                    e_voice = self.preferred_edge_voice
                    mp3 = await synthesize_edge_tts(plain_text, e_voice, lang=lang)
                    self._mark_healthy("edge")
                    self.active_provider = "edge"
                    pkt = {
                        "encoding": "file",
                        "provider": "edge",
                        "voice": e_voice if lang == "es" else ("en-US-AndrewNeural" if lang == "en" else "fr-FR-HenriNeural"),
                        "language": lang,
                        "data": base64.b64encode(mp3).decode("ascii"),
                    }
                    if fallback_used:
                        pkt["fallback_reason"] = first_provider_error
                    yield pkt
                    return
                except Fault as exc:
                    errors.append(str(exc))
                    self._mark_degraded("edge", str(exc))
                    fallback_used = True
                    first_provider_error = first_provider_error or str(exc)
                    continue

            if provider == "fish":
                fish_k = config.TTS.key if config.TTS.kind == "fish" else (os.getenv("FISH_API_KEY") or os.getenv("FISH_AUDIO_API_KEY") or "").strip()
                if not fish_k:
                    first_provider_error = "Falta FISH_API_KEY en .env."
                    fallback_used = True
                    continue
                yielded = False
                try:
                    async for pkt in self._stream_fish_with_retry(providers, plain_text):
                        yielded = True
                        pkt["language"] = lang
                        self.active_provider = "fish"
                        yield pkt
                    return
                except Fault as exc:
                    status = getattr(exc, "provider_status", None)
                    first_provider_error = str(exc)
                    errors.append(first_provider_error)
                    if yielded:
                        # Interrupción a mitad de segmento: degradar Fish para que el siguiente segmento recupere sin perder la respuesta
                        self._mark_degraded("fish", first_provider_error)
                        exc.mid_stream = True  # type: ignore[attr-defined]
                        raise
                    if not config.TTS_FALLBACK or status in {401, 403, 404, 422}:
                        raise
                    self._mark_degraded("fish", first_provider_error)
                    fallback_used = True
                    continue

            if provider == "openai":
                if not config.OPENAI_API_KEY or self._is_degraded("openai"):
                    continue
                try:
                    from .cognitive.providers_openai import synthesize_openai_tts
                    wav = await synthesize_openai_tts(providers.http, plain_text, lang=lang)
                    self._mark_healthy("openai")
                    self.active_provider = "openai"
                    pkt = {
                        "encoding": "file",
                        "provider": "openai",
                        "voice": config.OPENAI_TTS_VOICE,
                        "language": lang,
                        "data": base64.b64encode(wav).decode("ascii"),
                    }
                    if fallback_used:
                        pkt["fallback_reason"] = first_provider_error
                    yield pkt
                    return
                except Fault as exc:
                    errors.append(str(exc))
                    self._mark_degraded("openai", str(exc))
                    continue

            if provider == "google":
                if not config.GOOGLE_TTS_KEY or self._is_degraded("google"):
                    continue
                try:
                    g_voice = self.google_voice_for_lang(lang)
                    # Chirp3-HD acepta texto plano; para voces estándar/Wavenet/Neural2 puede usarse SSML IPA
                    use_ssml = ("Chirp3" not in g_voice) and (lang == "es")
                    g_text, _ = apply_phonetic_adaptation(
                        text, provider=("google_ssml" if use_ssml else "fish"), lang=lang
                    )
                    wav = await synthesize_google_tts(providers.http, g_text or plain_text, g_voice, is_ssml=use_ssml)
                    self._mark_healthy("google")
                    self.active_provider = "google"
                    pkt = {
                        "encoding": "file",
                        "provider": "google",
                        "voice": g_voice,
                        "language": lang,
                        "data": base64.b64encode(wav).decode("ascii"),
                    }
                    if fallback_used:
                        pkt["fallback_reason"] = first_provider_error
                    yield pkt
                    return
                except Fault as exc:
                    errors.append(str(exc))
                    self._mark_degraded("google", str(exc))
                    continue

            if provider == "gemini":
                if not config.GEMINI_API_KEY or self._is_degraded("gemini"):
                    continue
                try:
                    gem_voice = _resolve_gemini_voice_name(self.preferred_google_voice)
                    wav = await synthesize_gemini_tts(providers.http, plain_text, gem_voice, lang=lang)
                    self._mark_healthy("gemini")
                    self.active_provider = "gemini"
                    pkt = {
                        "encoding": "file",
                        "provider": "gemini",
                        "voice": gem_voice,
                        "language": lang,
                        "data": base64.b64encode(wav).decode("ascii"),
                    }
                    if fallback_used:
                        pkt["fallback_reason"] = first_provider_error
                    yield pkt
                    return
                except Fault as exc:
                    errors.append(str(exc))
                    self._mark_degraded("gemini", str(exc))
                    continue

            if provider == "piper":
                # No forzar el modelo Piper exclusivamente en español (es_MX) a pronunciar francés o inglés
                if lang != "es":
                    continue
                ok, _ = _piper_available()
                if not ok:
                    continue
                try:
                    wav = await asyncio.to_thread(_synthesize_piper_wav, plain_text)
                    self._mark_healthy("piper")
                    self.active_provider = "piper"
                    pkt = {
                        "encoding": "file",
                        "provider": "piper",
                        "voice": config.PIPER_VOICE_PATH.stem,
                        "language": lang,
                        "data": base64.b64encode(wav).decode("ascii"),
                    }
                    if fallback_used:
                        pkt["fallback_reason"] = first_provider_error
                    yield pkt
                    return
                except Fault as exc:
                    errors.append(str(exc))
                    continue

            if provider == "local_os":
                try:
                    wav = await providers.local_speech(plain_text)
                    self.active_provider = "local"
                    pkt = {
                        "encoding": "file",
                        "provider": "local_fallback",
                        "voice": "os-local",
                        "language": lang,
                        "data": base64.b64encode(wav).decode("ascii"),
                    }
                    if fallback_used:
                        pkt["fallback_reason"] = first_provider_error
                    yield pkt
                    return
                except Fault as exc:
                    errors.append(str(exc))
                    continue

        raise Fault("Ningún proveedor de voz pudo sintetizar la frase. " + " | ".join(errors[-2:]))

    async def synthesize_sample(
        self,
        providers: Providers,
        *,
        provider: str = "fish",
        voice: str = "",
        text: str = "Hola, soy SERAPH. Sistema de inteligencia científica listo para trabajar.",
    ) -> dict:
        """Genera una muestra de audio de diagnóstico para cualquier proveedor desde Ajustes."""
        t0 = time.perf_counter()
        if provider == "fish":
            chunks = bytearray()
            ttfa_ms = None
            async for block in fish_pcm(providers.http, text, config.TTS.key):
                if ttfa_ms is None:
                    ttfa_ms = round((time.perf_counter() - t0) * 1000, 1)
                chunks.extend(block)
            total_ms = round((time.perf_counter() - t0) * 1000, 1)
            self._mark_healthy("fish")
            return {
                "ok": True,
                "provider": "fish",
                "voice": config.FISH_REFERENCE_ID,
                "encoding": "pcm16",
                "sample_rate": SAMPLE_RATE,
                "ttfa_ms": ttfa_ms or total_ms,
                "total_ms": total_ms,
                "duration_s": round((len(chunks) / 2) / SAMPLE_RATE, 2),
                "data": base64.b64encode(bytes(chunks)).decode("ascii"),
            }

        if provider == "google":
            chosen = voice or self.preferred_google_voice
            wav = await synthesize_google_tts(providers.http, text, chosen)
            total_ms = round((time.perf_counter() - t0) * 1000, 1)
            return {
                "ok": True,
                "provider": "google",
                "voice": chosen,
                "encoding": "file",
                "ttfa_ms": total_ms,
                "total_ms": total_ms,
                "data": base64.b64encode(wav).decode("ascii"),
            }

        if provider == "edge":
            chosen = (voice or self.preferred_edge_voice or config.EDGE_TTS_VOICE).strip()
            mp3 = await synthesize_edge_tts(text, chosen, lang="es")
            total_ms = round((time.perf_counter() - t0) * 1000, 1)
            self._mark_healthy("edge")
            return {
                "ok": True,
                "provider": "edge",
                "voice": chosen,
                "encoding": "file",
                "ttfa_ms": total_ms,
                "total_ms": total_ms,
                "data": base64.b64encode(mp3).decode("ascii"),
            }

        if provider == "gemini":
            chosen = _resolve_gemini_voice_name(voice or self.preferred_google_voice)
            wav = await synthesize_gemini_tts(providers.http, text, chosen, lang="es")
            total_ms = round((time.perf_counter() - t0) * 1000, 1)
            self._mark_healthy("gemini")
            return {
                "ok": True,
                "provider": "gemini",
                "voice": chosen,
                "encoding": "file",
                "ttfa_ms": total_ms,
                "total_ms": total_ms,
                "data": base64.b64encode(wav).decode("ascii"),
            }

        if provider == "piper":
            wav = await asyncio.to_thread(_synthesize_piper_wav, text)
            total_ms = round((time.perf_counter() - t0) * 1000, 1)
            return {
                "ok": True,
                "provider": "piper",
                "voice": config.PIPER_VOICE_PATH.stem,
                "encoding": "file",
                "ttfa_ms": total_ms,
                "total_ms": total_ms,
                "data": base64.b64encode(wav).decode("ascii"),
            }

        if provider == "local":
            wav = await providers.local_speech(text)
            total_ms = round((time.perf_counter() - t0) * 1000, 1)
            return {
                "ok": True,
                "provider": "local",
                "voice": "os-local",
                "encoding": "file",
                "ttfa_ms": total_ms,
                "total_ms": total_ms,
                "data": base64.b64encode(wav).decode("ascii"),
            }

        raise Fault(f"Proveedor de muestra desconocido: {provider}")

    async def diagnose_all(self, http: httpx.AsyncClient, *, check_network: bool = True) -> dict:
        """Diagnóstico completo con contrato estricto y nulo-seguro para todos los proveedores TTS."""
        from datetime import datetime, timezone
        import shutil

        checked_at = datetime.now(timezone.utc).isoformat()
        env_path = config.ROOT / ".env"
        fish_key = config.TTS.key if config.TTS.kind == "fish" else (os.getenv("FISH_API_KEY") or os.getenv("FISH_AUDIO_API_KEY") or "").strip()
        fish_info = {
            "id": "fish",
            "provider": "fish",
            "priority": 1,
            "configured": bool(fish_key),
            "key_configured": bool(fish_key),
            "available": False,
            "voice": config.FISH_REFERENCE_ID,
            "reference_id": config.FISH_REFERENCE_ID,
            "model": config.FISH_MODEL,
            "latency_ms": None,
            "degraded": self._is_degraded("fish"),
            "last_error": self._last_errors.get("fish", ""),
            "can_play": False,
            "checked_at": checked_at,
            "status": "unknown",
            "detail": "",
        }
        if not fish_key:
            fish_info["status"] = "unconfigured"
            fish_info["detail"] = "Falta FISH_API_KEY en .env."
        elif check_network:
            try:
                probe = await probe_account(http, synthesize=False)
                lat = probe.get("catalog_ms", 0)
                fish_info.update({
                    "status": "ok",
                    "available": True,
                    "can_play": True,
                    "latency_ms": lat,
                    "voice_state": probe.get("voice_state", ""),
                    "catalog_ms": lat,
                    "last_error": "",
                    "detail": f"Referencia accesible ({probe.get('voice_state', 'ok')}) en {lat} ms.",
                })
                self._mark_healthy("fish")
            except Fault as exc:
                fish_info["status"] = "error"
                fish_info["available"] = False
                fish_info["http_status"] = getattr(exc, "provider_status", None)
                fish_info["last_error"] = str(exc)
                fish_info["detail"] = str(exc)
        else:
            fish_info["status"] = "configured"
            fish_info["available"] = not self._is_degraded("fish")
            fish_info["can_play"] = fish_info["available"]
            fish_info["detail"] = "Credencial cargada; diagnóstico de red omitido."

        google_raw = google_tts_status()
        google_info = {
            "id": "google",
            "provider": "google",
            "priority": 2,
            **google_raw,
            "available": bool(google_raw["configured"]) and not self._is_degraded("google"),
            "latency_ms": None,
            "degraded": self._is_degraded("google"),
            "last_error": self._last_errors.get("google", ""),
            "can_play": bool(google_raw["configured"]) and not self._is_degraded("google"),
            "checked_at": checked_at,
            "status": "configured" if google_raw["configured"] else "unconfigured",
            "detail": google_raw["reason"],
        }

        edge_ok, edge_reason = _edge_tts_available()
        edge_avail = edge_ok and not self._is_degraded("edge")
        edge_info = {
            "id": "edge",
            "provider": "edge",
            "priority": 1,
            "configured": edge_ok,
            "available": edge_avail,
            "voice": self.preferred_edge_voice,
            "voices": list(config.EDGE_TTS_VOICES),
            "gender": "masculina nativa (es)",
            "latency_ms": None,
            "degraded": self._is_degraded("edge"),
            "last_error": self._last_errors.get("edge", ""),
            "can_play": edge_avail,
            "checked_at": checked_at,
            "status": "ok" if edge_avail else ("degraded" if edge_ok else "unavailable"),
            "detail": (
                f"Voz neuronal nativa lista ({self.preferred_edge_voice}, consonantes claras, sin costo ni cuota)."
                if edge_avail
                else (self._last_errors.get("edge") or edge_reason)
            ),
        }

        gemini_tts_ok = bool(config.GEMINI_API_KEY) and not self._is_degraded("gemini")
        gemini_voice = _resolve_gemini_voice_name(self.preferred_google_voice)
        gemini_info = {
            "id": "gemini",
            "provider": "gemini",
            "priority": 2,
            "configured": bool(config.GEMINI_API_KEY),
            "available": gemini_tts_ok,
            "voice": gemini_voice,
            "model": config.GEMINI_TTS_MODEL,
            "gender": "masculina (Google Gemini)",
            "latency_ms": None,
            "degraded": self._is_degraded("gemini"),
            "last_error": self._last_errors.get("gemini", ""),
            "can_play": gemini_tts_ok,
            "checked_at": checked_at,
            "status": "ok" if gemini_tts_ok else "unconfigured",
            "detail": (
                f"Google Gemini Native TTS listo (voz masculina {gemini_voice}, gratis con GEMINI_API_KEY)."
                if gemini_tts_ok
                else "Requiere GEMINI_API_KEY en .env."
            ),
        }

        piper_ok, piper_reason = _piper_available()
        piper_info = {
            "id": "piper",
            "provider": "piper",
            "priority": 3,
            "configured": piper_ok,
            "available": piper_ok,
            "offline": True,
            "voice": config.PIPER_VOICE_PATH.stem if piper_ok else "",
            "gender": "masculina (es-MX)",
            "latency_ms": None,
            "last_error": "" if piper_ok else piper_reason,
            "can_play": piper_ok,
            "checked_at": checked_at,
            "status": "ok" if piper_ok else "missing_model",
            "detail": piper_reason,
        }

        os_local_ok = os.name == "nt" or bool(shutil.which("espeak-ng") or shutil.which("espeak"))
        local_info = {
            "id": "local",
            "provider": "local",
            "priority": 4,
            "configured": os_local_ok,
            "available": os_local_ok,
            "offline": True,
            "voice": "Windows SAPI" if os.name == "nt" else "espeak-ng",
            "latency_ms": None,
            "last_error": "" if os_local_ok else "No se encontró sintetizador del sistema.",
            "can_play": os_local_ok,
            "checked_at": checked_at,
            "status": "ok" if os_local_ok else "unavailable",
            "detail": "Sintetizador local del sistema operativo disponible." if os_local_ok else "Sin sintetizador OS instalado.",
        }

        active = (
            "edge" if (config.TTS.kind == "edge" and edge_info["available"])
            else "fish" if fish_info["available"]
            else "edge" if edge_info["available"]
            else "google" if google_info["available"]
            else "gemini" if gemini_info["available"]
            else "piper" if piper_info["available"]
            else "local" if local_info["available"]
            else "text_only"
        )
        self.active_provider = active

        return {
            "ok": True,
            "checked_at": checked_at,
            "env_file_exists": env_path.is_file(),
            "active_provider": active,
            "manual_override": self.manual_provider_override or "auto",
            "active_order": self.provider_order(),
            "timeout_s": config.TTS_TIMEOUT,
            "max_retries": config.TTS_MAX_RETRIES,
            "cooldown_s": config.TTS_COOLDOWN_S,
            "providers": {
                "edge": edge_info,
                "fish": fish_info,
                "google": google_info,
                "gemini": gemini_info,
                "piper": piper_info,
                "local": local_info,
            },
        }


tts_manager = TTSManager()
