import asyncio
import atexit
import base64
import io
import json
import os
import re
import socket
import subprocess
import threading
import time
import unicodedata
import urllib.error
import urllib.request
import uuid
import wave
from contextvars import ContextVar
from pathlib import Path

import httpx
from PIL import Image, UnidentifiedImageError

from . import config
from .config import Endpoint, Fault
from .identity import PERSONA
from .telemetry import record

stt_turn = ContextVar("stt_turn", default="audio")
stt_topic = ContextVar("stt_topic", default="")
stt_evidence = ContextVar("stt_evidence", default=None)

_model = None
_model_lock = threading.Lock()

_NON_SPEECH_RE = re.compile(
    r"[\[(]\s*(?:m[uú]sica(?:\s+suave)?|music|silencio|silence|ruido|noise|aplausos?|applause|risas?|laughter|inaudible|sonido\s+ambiente|suspiro|tos)\s*[\])]",
    re.I,
)
_WHISPER_HALLUCINATIONS = {
    "gracias por ver el video",
    "gracias por ver este video",
    "suscribete al canal",
    "subtitulos realizados por la comunidad de amara org",
    "thank you for watching",
    "please subscribe",
    "subtitulado por la comunidad de amara org",
    "silencio",
    "silence",
    "sin habla",
    "no hay voz",
    "no hay habla",
    "ninguna voz",
    "ruido ambiental",
    "sonido ambiente",
    "audio vacio",
    "vacio",
    "inaudible",
}
_WHISPER_FILLERS = {"ah", "eh", "em", "hm", "hmm", "mm", "mmm", "uh", "um"}

_WHISPER_PROMPT_ES = (
    "SERAPH. Bloc de notas, Obsidian, Fotónica, Mach-Zehnder, Enneper, Fourier, Poynting, Lagrangiano, concavidad, equis al cubo."
)

_GEMINI_STT_SYSTEM_PROMPT = (
    "Eres un transcriptor verbatim estricto multilingüe para el asistente científico SERAPH "
    "(español colombiano prioritario, inglés, francés, alemán, italiano, portugués, japonés y mezcla de idiomas). "
    "Devuelve ÚNICAMENTE las palabras humanas realmente pronunciadas en el audio en su idioma original, "
    "con ortografía y puntuación natural.\n"
    "REGLAS INQUEBRANTABLES:\n"
    "1) JAMÁS inventes, adivines, completes ni fabriques preguntas, saludos ni ejemplos matemáticos "
    "que no estén claramente pronunciados por una voz humana en el audio.\n"
    "2) Si el audio contiene únicamente silencio, ruido de fondo, ventilador, clics, golpes, "
    "respiración, tos o sonidos ininteligibles sin habla humana clara, responde EXACTAMENTE con una sola palabra: SILENCIO\n"
    "3) Si el hablante llama al asistente («Seraf», «Serap», «Seraph», «Cera», «Zera»), escribe «SERAPH». "
    "Conserva «será» normal en español cuando sea el verbo ser.\n"
    "4) Vocabulario científico frecuente (escríbelo correctamente solo si se pronuncia): "
    "vector de Poynting, onda electromagnética, irradiancia, vela solar, Serway, campo phi (φ), Hamiltoniano, Lagrangiano, espacio de Hilbert, Runge-Kutta, N cuerpos, límite newtoniano, Palmira, Aladin Lite, SymPy, Manim, transformada de Fourier, helicoide, doble péndulo, teorema de Stokes, centroide, irrotacional, rotacional, vector normal, nabla, rho, ley de Gauss, Poisson, momento de inercia, proyección ortogonal.\n"
    "5) Conserva las repeticiones naturales que realmente pronuncie el hablante; escribe expresiones matemáticas en lenguaje natural SIN delimitadores LaTeX `$`.\n"
    "6) Jamás respondas al usuario ni agregues explicaciones ni comillas."
)

_gemini_stt_client = None
_gemini_stt_cooldown_until: dict[str, float] = {}


def _get_gemini_stt_client():
    """Comparte un cliente persistente HTTP/2 (v1beta) con el router cognitivo para evitar handshakes TLS fríos."""
    global _gemini_stt_client
    if _gemini_stt_client is None:
        try:
            from .cognitive.llm_adapter import cognitive_router
            _gemini_stt_client = cognitive_router._get_gemini_client()
            return _gemini_stt_client
        except Exception:
            pass
        from google import genai
        from google.genai import types
        _gemini_stt_client = genai.Client(
            api_key=config.GEMINI_API_KEY,
            http_options=types.HttpOptions(api_version="v1beta"),
        )
    return _gemini_stt_client


def _pcm_has_clear_speech(pcm: bytes) -> bool:
    """Compuerta acústica compuesta previa al STT: descarta silencio, ruido estacionario (lavadora/ventilador),
    golpes, tos, respiración y bostezos localmente en < 5 ms."""
    from .cognitive.audio_filters import classify_audio_segment

    if not pcm or len(pcm) < int(16000 * 2 * 0.22):
        return False
    try:
        return classify_audio_segment(pcm).is_speech
    except Exception:
        return True


def _pcm16_to_compressed_audio(pcm: bytes) -> tuple[bytes, str]:
    """Comprime PCM16 mono 16 kHz a OGG Opus (~10x más liviano que WAV) con respaldo WAV."""
    try:
        import numpy as np
        import soundfile as sf

        arr = np.frombuffer(pcm, dtype="<i2").astype(np.float32) / 32768.0
        buf = io.BytesIO()
        sf.write(buf, arr, 16000, format="OGG", subtype="OPUS")
        data = buf.getvalue()
        if len(data) > 64:
            return data, "audio/ogg"
    except Exception:
        pass
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(16000)
        wf.writeframes(pcm)
    return buf.getvalue(), "audio/wav"


async def _transcribe_single_gemini_chunk(pcm_chunk: bytes) -> str:
    """Transcribe un fragmento acotado (<= 28 s) con Gemini Flash rápido (thinking_budget=0) y rotación inmediata ante 503."""
    from google.genai import types

    audio_bytes, mime = await asyncio.to_thread(_pcm16_to_compressed_audio, pcm_chunk)
    client = _get_gemini_stt_client()
    now = time.monotonic()
    ordered: list[str] = []
    for m in config.GEMINI_STT_FALLBACK_MODELS:
        if m and m not in ordered and _gemini_stt_cooldown_until.get(m, 0.0) <= now:
            ordered.append(m)
    if not ordered:
        raise Fault("Los modelos de transcripción están en espera temporal.")

    dur_s = len(pcm_chunk) / 32000.0
    deadline = time.monotonic() + min(10.0, 5.5 + dur_s * 0.25)
    last_err = ""
    for model_name in ordered:
        started = time.monotonic()
        remaining = deadline - started
        if remaining < 0.5:
            break
        try:
            cfg_kwargs: dict = {
                "system_instruction": _GEMINI_STT_SYSTEM_PROMPT + stt_topic.get(),
                "temperature": 0.0,
                "max_output_tokens": 1800,
            }
            if "2.5" in model_name:
                cfg_kwargs["thinking_config"] = types.ThinkingConfig(thinking_budget=0)
            resp = await asyncio.wait_for(
                client.aio.models.generate_content(
                    model=model_name,
                    contents=[
                        types.Part.from_bytes(data=audio_bytes, mime_type=mime),
                        "Transcribe verbatim TODAS las palabras humanas claras en su idioma original sin omitir ni resumir nada. Si solo hay silencio o ruido, responde exactamente SILENCIO.",
                    ],
                    config=types.GenerateContentConfig(**cfg_kwargs),
                ),
                timeout=remaining,
            )
            raw = str(getattr(resp, "text", "") or "").strip()
            record(stt_turn.get(), "stt_provider", (time.monotonic() - started) * 1000, "ok", model_name)
            return sanitize_stt_transcript(raw)
        except Exception as exc:
            record(stt_turn.get(), "stt_provider", (time.monotonic() - started) * 1000,
                   "error", f"{model_name}:{type(exc).__name__}:{getattr(exc, 'code', '')}")
            err_s = str(exc)
            last_err = err_s[:180]
            if "429" in err_s or "RESOURCE_EXHAUSTED" in err_s:
                _gemini_stt_cooldown_until[model_name] = time.monotonic() + 90.0
            elif isinstance(exc, asyncio.TimeoutError):
                _gemini_stt_cooldown_until[model_name] = time.monotonic() + 8.0
            elif "503" in err_s or "UNAVAILABLE" in err_s:
                _gemini_stt_cooldown_until[model_name] = time.monotonic() + 120.0
            elif "404" in err_s or "NOT_FOUND" in err_s:
                _gemini_stt_cooldown_until[model_name] = time.monotonic() + 3600.0
            continue
    raise Fault(f"Gemini Audio STT no disponible temporalmente: {last_err}")


async def transcribe_gemini_audio(pcm: bytes) -> str:
    """Transcripción nativa multimodal con segmentación automática para dictados largos (60–180 s) sin pérdida."""
    if not config.GEMINI_API_KEY:
        raise Fault("GEMINI_API_KEY no configurada para transcripción Gemini.")
    from .cognitive.audio_filters import (
        classify_audio_segment,
        merge_transcript_segments,
        reduce_stationary_noise,
        split_pcm_into_chunks,
    )

    # Reducción ligera de ruido estacionario si la SNR es moderada
    cls = await asyncio.to_thread(classify_audio_segment, pcm)
    clean_pcm = await asyncio.to_thread(reduce_stationary_noise, pcm, strength=0.55) if cls.snr_db < 14.0 else pcm

    chunks = await asyncio.to_thread(split_pcm_into_chunks, clean_pcm, chunk_secs=24.0, overlap_secs=0.9)
    if len(chunks) == 1:
        return await _transcribe_single_gemini_chunk(chunks[0]["pcm"])

    # Transcribir todos los fragmentos en paralelo acotado (máx 3) y reconstruir en orden exacto sin perder contenido
    sem = asyncio.Semaphore(3)

    async def _run_chunk(ch: dict) -> tuple[int, str]:
        async with sem:
            txt = await _transcribe_single_gemini_chunk(ch["pcm"])
            return ch["index"], txt

    results = await asyncio.gather(*[_run_chunk(c) for c in chunks], return_exceptions=True)
    ordered_texts: list[str] = []
    for idx, res in enumerate(results):
        if isinstance(res, Exception):
            # Nunca entregar silenciosamente una transcripción parcial como si estuviera completa.
            ordered_texts.append(await _local_stt(chunks[idx]["pcm"]))
        else:
            _, txt = res
            if txt:
                ordered_texts.append(txt)
    return merge_transcript_segments(ordered_texts)


def sanitize_stt_transcript(raw_text: str) -> str:
    """Limpia etiquetas no verbales, normaliza vocativos de SERAPH y filtra alucinaciones sin alterar palabras reales."""
    collapsed = re.sub(r"\s+", " ", str(raw_text or "")).strip()
    if not collapsed:
        return ""
    if len(collapsed) >= 2 and collapsed[0] in {'"', "'", "«"} and collapsed[-1] in {'"', "'", "»"}:
        collapsed = collapsed[1:-1].strip()
    cleaned = _NON_SPEECH_RE.sub(" ", collapsed)
    cleaned = re.sub(r"[♪♫♬]+", " ", cleaned)
    cleaned = re.sub(r"\$([^$\n]{1,40})\$", r"\1", cleaned)
    cleaned = re.sub(r"\s+", " ", cleaned).strip(" \t\r\n,.;:-")
    if not cleaned:
        return ""
    folded = "".join(c for c in unicodedata.normalize("NFD", cleaned.casefold()) if unicodedata.category(c) != "Mn")
    comp = re.sub(r"[^a-z0-9]+", " ", folded).strip()
    if not comp or comp in _WHISPER_FILLERS or comp in _WHISPER_HALLUCINATIONS:
        return ""
    tokens = comp.split()
    if len(tokens) >= 6:
        unique_ratio = len(set(tokens)) / len(tokens)
        dominant_ratio = max(tokens.count(t) for t in set(tokens)) / len(tokens)
        if unique_ratio <= 0.34 or dominant_ratio >= 0.58:
            return ""
    # Normaliza el nombre propio del asistente SERAPH cuando el STT local o nube lo escribe fonéticamente
    cleaned = re.sub(r"\b(?:seraf|serap|seraph|séraf|sérap)\b", "SERAPH", cleaned, flags=re.I)
    cleaned = re.sub(
        r"^((?:ok(?:ay)?|hola|oye|hey|bueno|mira|listo)[,\s]+)?(?:cera|zera|ser[aá])(?=\s*[,.:!?]|\s+(?:bro|amigo|mi\s+amigo|de\s+nuevo|mira|dime|puedes|por\s+favor|pon|abre|analiza|simula|busca|escucha|vamos)\b)",
        lambda m: f"{m.group(1) or ''}SERAPH",
        cleaned,
        flags=re.I,
    )
    # Corrige la fusión clítica común de Whisper en español ("Búscala nebulosa" -> "Busca la nebulosa")
    # solo cuando va seguida inmediatamente de un sustantivo femenino del dominio.
    cleaned = re.sub(
        r"\b([Bb])[uú]scala\s+(nebulosa|galaxia|estrella|constelaci[oó]n|c[aá]mara|imagen|ecuaci[oó]n|f[oó]rmula|informaci[oó]n|derivada|integral|temperatura|distancia|definici[oó]n)\b",
        lambda m: f"{'Busca' if m.group(1).isupper() else 'busca'} la {m.group(2)}",
        cleaned,
    )
    # Normaliza fusión fonética frecuente en español de «campo phi la contraste» -> «campo phi la contraste»
    cleaned = re.sub(
        r"\b(teor[ií]a|hip[oó]tesis|modelo|ecuaci[oó]n|simulaci[oó]n)\s+del\s+campo\s+fila\s+(contrast\w*|compar\w*|simul\w*|formul\w*)\b",
        r"\1 del campo phi la \2",
        cleaned,
        flags=re.I,
    )
    return cleaned


class _WhisperLocalBackend:
    """Servidor persistente whisper.cpp en loopback (modelo cargado una vez en RAM, 100% local y gratuito)."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._proc: subprocess.Popen | None = None
        self._host = "127.0.0.1"
        self._port = config.WHISPER_SERVER_PORT
        atexit.register(self.stop)

    def _find_assets(self) -> tuple[Path | None, Path | None]:
        wdir = config.WHISPER_DIR
        srv = wdir / ("whisper-server.exe" if os.name == "nt" else "whisper-server")
        model = wdir / "ggml-base.bin"
        if not model.is_file():
            for cand in ("ggml-small.bin", "ggml-base.bin", "ggml-medium.bin"):
                p = wdir / cand
                if p.is_file():
                    model = p
                    break
        return (srv if srv.is_file() else None), (model if model.is_file() else None)

    def available(self) -> bool:
        srv, model = self._find_assets()
        return bool(srv and model)

    def _is_listening(self) -> bool:
        try:
            with socket.create_connection((self._host, self._port), timeout=0.25):
                return True
        except OSError:
            return False

    def _ensure_server(self) -> bool:
        srv, model = self._find_assets()
        if not srv or not model:
            return False
        with self._lock:
            if self._is_listening():
                return True
            if self._proc and self._proc.poll() is None:
                pass
            else:
                threads = str(min(6, max(2, os.cpu_count() or 4)))
                cmd = [
                    str(srv),
                    "-m", str(model),
                    "-l", "es",
                    "--host", self._host,
                    "--port", str(self._port),
                    "-t", threads,
                    "-sns",
                    "-nth", "0.60",
                    "-nf",
                    "-mc", "128",
                    "--prompt", _WHISPER_PROMPT_ES,
                    "--inference-path", "/inference",
                ]
                self._proc = subprocess.Popen(
                    cmd,
                    cwd=str(srv.parent),
                    stdin=subprocess.DEVNULL,
                    stdout=subprocess.DEVNULL,
                    stderr=subprocess.DEVNULL,
                    creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
                )
            deadline = time.monotonic() + 20.0
            while time.monotonic() < deadline:
                if self._is_listening():
                    return True
                if self._proc and self._proc.poll() is not None:
                    return False
                time.sleep(0.1)
            return False

    def stop(self) -> None:
        with self._lock:
            proc = self._proc
            self._proc = None
            if proc is not None and proc.poll() is None:
                try:
                    proc.terminate()
                    proc.wait(timeout=3)
                except Exception:
                    try:
                        proc.kill()
                    except Exception:
                        pass

    def transcribe_pcm(self, pcm: bytes) -> str:
        if not self._ensure_server():
            raise Fault("El servidor local de Whisper no está disponible.")
        buf = io.BytesIO()
        with wave.open(buf, "wb") as wf:
            wf.setnchannels(1)
            wf.setsampwidth(2)
            wf.setframerate(16000)
            wf.writeframes(pcm)
        wav_bytes = buf.getvalue()
        boundary = f"----seraphstt{uuid.uuid4().hex}"
        body = b"".join([
            f"--{boundary}\r\nContent-Disposition: form-data; name=\"response_format\"\r\n\r\njson\r\n".encode(),
            f"--{boundary}\r\nContent-Disposition: form-data; name=\"temperature\"\r\n\r\n0.0\r\n".encode(),
            f"--{boundary}\r\nContent-Disposition: form-data; name=\"language\"\r\n\r\nes\r\n".encode(),
            f"--{boundary}\r\nContent-Disposition: form-data; name=\"file\"; filename=\"turno.wav\"\r\nContent-Type: audio/wav\r\n\r\n".encode(),
            wav_bytes,
            f"\r\n--{boundary}--\r\n".encode(),
        ])
        req = urllib.request.Request(
            f"http://{self._host}:{self._port}/inference",
            data=body,
            method="POST",
            headers={"Content-Type": f"multipart/form-data; boundary={boundary}"},
        )
        # Usar opener sin proxy para loopback 127.0.0.1
        opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
        try:
            with opener.open(req, timeout=min(18, 6 + len(pcm) / 32000)) as resp:
                payload = json.loads(resp.read().decode("utf-8", errors="replace"))
        except (OSError, urllib.error.URLError, json.JSONDecodeError) as exc:
            raise Fault(f"Whisper local no pudo transcribir el turno: {exc}") from exc
        raw = str(payload.get("text") or "").strip()
        if not raw and isinstance(payload.get("transcription"), list):
            raw = " ".join(str(seg.get("text") or "").strip() for seg in payload["transcription"] if isinstance(seg, dict)).strip()
        return sanitize_stt_transcript(raw)


_whisper_local = _WhisperLocalBackend()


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


async def _local_stt(pcm: bytes, *, allow_vosk: bool = True) -> str:
    backends = []
    if _whisper_local.available():
        backends.append(("whisper", _whisper_local.transcribe_pcm))
    if allow_vosk:
        backends.append(("vosk", local_transcript))
    for name, transcribe in backends:
        started = time.monotonic()
        try:
            text = await asyncio.to_thread(transcribe, pcm)
        except (Fault, OSError, RuntimeError) as exc:
            record(stt_turn.get(), "stt_provider", (time.monotonic() - started) * 1000, "error", name)
            continue
        record(stt_turn.get(), "stt_provider", (time.monotonic() - started) * 1000, "ok", name)
        return text
    raise Fault("No pude transcribir el audio con los motores disponibles.")


def jpeg_url(data: bytes) -> str:
    try:
        with Image.open(io.BytesIO(data)) as photo:
            if photo.format != "JPEG" or max(photo.size) > 1920 or min(photo.size) < 1:
                raise Fault("Usá una captura JPEG de hasta 1920 píxeles por lado.")
            photo.load()
    except (OSError, ValueError, UnidentifiedImageError, Image.DecompressionBombError) as exc:
        raise Fault("El archivo recibido no es una captura JPEG válida.") from exc
    return "data:image/jpeg;base64," + base64.b64encode(data).decode("ascii")


def _boost_quiet_speech(pcm: bytes) -> bytes:
    """Ganancia acotada después de la detección de voz. Conserva margen para los picos."""
    import numpy as np

    samples = np.frombuffer(pcm, dtype="<i2").astype(np.float32)
    peak = float(np.max(np.abs(samples), initial=0))
    if not 0 < peak < 16000:
        return pcm
    return (samples * min(8.0, 16000 / peak)).astype("<i2").tobytes()


def scientific_vocabulary(context: str) -> str:
    """Solo términos conocidos, sin transferir el enunciado anterior al siguiente audio."""
    groups = (
        (r"concav|derivada|tangente|inflexi[oó]n", "concavidad, puntos de inflexión, recta tangente"),
        (r"superficie|param[eé]tric|geometr[ií]a diferencial", "Enneper, helicoide, Möbius, trayectoria paramétrica"),
        (r"fot[oó]nica|interfer[oó]metro|difracci[oó]n", "Mach-Zehnder, Fraunhofer, rendija, coherencia óptica"),
        (r"divergencia|gauss|stokes|integral|superficie|campo|rotacional|densidad", "divergencia, irrotacional, flujo, nabla, Gauss, Stokes, dS, dV, rho, phi"),
        (r"centroide|inercia|octante|superficie", "centroide, momento de inercia, densidad, área, superficie, primer octante"),
        (r"p[eé]ndulo|lagrang|mec[aá]nica", "Lagrangiano, péndulo, ángulos, velocidades, Euler-Lagrange"),
        (r"se[nñ]al|frecuencia|fourier|espectro", "Fourier, aperiódica, senos, cosenos, integral inversa"),
    )
    terms = [v for pattern, v in groups if re.search(pattern, context, re.I)]
    return ("\nTema del dictado: " + ". ".join(terms) + ". Solo desambigua homófonos. No agregues palabras ni cambies signos o cifras.") if terms else ""


def coherent_dictation(text: str) -> str:
    """Corregir con indicios de la intervención, sin imponer un tema anterior."""
    from .cognitive.speech_hypotheses import restore_terms
    text = restore_terms(text)
    if re.search(r"\b(?:derivadas?|inflexi[oó]n|recta tangente|c[aá]lculo diferencial)\b", text, re.I):
        text = re.sub(r"\bcon\s+[ck]a?[bv]idad\b", "concavidad", text, flags=re.I)
    if re.search(r"\b(?:fot[oó]nica|interfer[oó]metros?|[oó]ptica|difracci[oó]n)\b", text, re.I):
        text = re.sub(r"\bmach[ -]zender\b", "Mach-Zehnder", text, flags=re.I)
        text = re.sub(r"\binterfer\s+encias?\b", lambda m: re.sub(r"\s+", "", m[0]), text, flags=re.I)
    text = re.sub(r"\b(superficie\s+(?:minimal\s+)?(?:de\s+)?)(?:n\s+per|en[eé]\s*per|en\s+per)\b", r"\1Enneper", text, flags=re.I)
    if re.search(r"\b(?:p[eé]ndulo|cin[eé]tica|hamiltoniano|euler|mec[aá]nica|acci[oó]n estacionaria)\b", text, re.I):
        text = re.sub(r"\b(?:el\s+)?la\s+granja\s+no\b(?!(?:\s+es|\s+tiene)\b)", "el lagrangiano", text, flags=re.I)
        text = re.sub(r"\b(?:la\s+granjiano|lagranjiano|lagranjano)\b", "lagrangiano", text, flags=re.I)
    if re.search(r"\b(?:se[nñ]al|senos|cosenos|frecuencias|arm[oó]nicos|espectro)\b", text,re.I):
        text = re.sub(r"\b(?:plataforma|transformada|trasformada) de (?:furia(?: list)?|furier|fourier)\b", "transformada de Fourier", text, flags=re.I)
    return text


async def _recognize_with_fallback(pcm: bytes) -> str:
    """Race candidates with a short grace period, then compare actual transcripts."""
    from .cognitive.speech_hypotheses import choose, evaluate, facts
    remote = asyncio.create_task(transcribe_gemini_audio(pcm))
    tasks = {remote}
    candidates = []
    seconds = len(pcm) / 32000
    has_local = _whisper_local.available()
    try:
        # Skip speculative CPU work for a quick, usable response. At most one
        # local decode per segment, even if the remote service times out.
        if has_local:
            early, _ = await asyncio.wait(tasks, timeout=0.35)
            if not early or remote.exception() or evaluate("gemini", remote.result(), seconds).uncertain:
                tasks.add(asyncio.create_task(_local_stt(pcm, allow_vosk=False)))
        while tasks:
            done, tasks = await asyncio.wait(tasks, return_when=asyncio.FIRST_COMPLETED)
            for task in done:
                if task.cancelled() or task.exception() is not None:
                    continue
                name = "gemini" if task is remote else "whisper"
                candidates.append(evaluate(name, task.result(), seconds, stt_topic.get()))
            if not candidates or not tasks:
                continue
            first = choose(candidates)
            if not first.text:
                continue
            # Reserve time to contrast an unusually short, broken or local
            # candidate. A clear cloud result needs no second full decode.
            grace = 1.25 if first.uncertain else (0.58 if first.provider == "whisper" else 0.07)
            if not (await asyncio.wait(tasks, timeout=grace))[0]:
                break
        if candidates:
            best = choose(candidates)
            record(stt_turn.get(), "stt_selected", 0, "ok", best.provider)
            stt_evidence.set({"original": best.text, "provider": best.provider,
                              "uncertain": best.uncertain, "candidates": [h.text for h in candidates],
                              "disagreement": len({facts(h.text) for h in candidates if h.text}) > 1})
            return best.text
        if (config.VOSK_PATH / "am/final.mdl").is_file():
            record(stt_turn.get(), "stt_selected", 0, "ok", "vosk")
            return await asyncio.to_thread(local_transcript, pcm)
        raise Fault("No pude completar la transcripción.")
    finally:
        for task in tasks:
            task.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)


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
        if service.kind == "local":
            from .cognitive.local_reasoning import local_endpoint
            # Desktop runs uvicorn directly. A cloud quota error must still
            # leave a working text model even when app.launch wasn't used.
            async with local_endpoint() as (url, headers):
                if headers:
                    # Budget prior context first. Never omit the end of a request,
                    # which can change the object, add a step or revoke an action.
                    room = max(0, 6500 - len(question))
                    recent = []
                    for message in reversed(body["messages"][1:-1]):
                        value = str(message["content"])
                        if len(value) > room:
                            break
                        recent.append({"role":message["role"], "content":value})
                        room -= len(value)
                    body["messages"] = [
                        {"role":"system", "content":str(body["messages"][0]["content"])[:1800]},
                        *reversed(recent), {"role":"user", "content":question}]
                    body["max_tokens"] = 580
                async for item in self._stream_completion(service, body, url, headers):
                    yield item
            return
        headers = {"Authorization": f"Bearer {service.key}"} if service.key else {}
        async for item in self._stream_completion(service, body, service.url, headers):
            yield item

    async def _stream_completion(self, service, body, url, headers):
        body["stream"] = True
        if service.url == "https://api.openai.com/v1" and not service.key:
            raise Fault("Falta la clave del proveedor de texto en el servidor.")
        count = 0
        ended = False
        try:
            async with self.http.stream("POST", url+"/chat/completions", json=body, headers=headers) as response:
                if not response.is_success:
                    if service.kind == "local" and response.status_code in (400, 413):
                        detail = (await response.aread()).lower()
                        if b"context" in detail or response.status_code == 413:
                            raise Fault("El dictado supera la capacidad del modelo local. Lo conservé completo en la transcripción.")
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

    async def transcribe_fast_local(self, pcm: bytes) -> str:
        """Transcripción local rápida (~180-350 ms vía whisper-server.exe) para confirmar comandos cortos sin esperar 4 s."""
        if not _pcm_has_clear_speech(pcm) or not _whisper_local.available():
            return ""
        try:
            text = await asyncio.wait_for(asyncio.to_thread(_whisper_local.transcribe_pcm, pcm), timeout=2.2)
            return sanitize_stt_transcript(text)
        except Exception:
            return ""

    async def transcribe(self, pcm: bytes, *, privacy_local_only: bool = False) -> str:
        stt_evidence.set(None)
        if not _pcm_has_clear_speech(pcm):
            return ""
        pcm = _boost_quiet_speech(pcm)
        service = config.STT
        # 1. Motor principal nivel LLM (Gemini Audio nativo): máxima fidelidad ortográfica, acento natural y vocabulario científico
        if (
            not privacy_local_only
            and service.kind in {"gemini", "auto"}
            and config.GEMINI_API_KEY
        ):
            return coherent_dictation(await _recognize_with_fallback(pcm))
        # 2. Respaldo local de alta precisión (whisper-server.exe + ggml-base.bin)
        if service.kind in {"gemini", "auto", "whisper"} or (
            service.kind == "vosk"
            and _whisper_local.available()
            and os.getenv("SERAPH_STT_PROVIDER", "").strip().lower() != "vosk"
        ):
            raw = await _local_stt(pcm, allow_vosk=service.kind != "whisper" or (config.VOSK_PATH / "am/final.mdl").is_file())
            from .cognitive.speech_hypotheses import evaluate
            hearing = evaluate("local", raw, len(pcm)/32000, stt_topic.get())
            stt_evidence.set({"original": raw, "provider": "local", "uncertain": hearing.uncertain,
                              "candidates": [raw], "disagreement": False})
            return coherent_dictation(raw)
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

