import os
import re
from dataclasses import dataclass, field
from pathlib import Path
from urllib.parse import urlsplit

from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parent.parent
load_dotenv(ROOT / ".env")
HOME = Path(os.getenv("SERAPH_HOME") or Path(os.getenv("LOCALAPPDATA") or Path.home()) / "Seraph-PC")
DATA = HOME / "data"
LOCAL_PORT = int(os.getenv("SERAPH_LOCAL_PORT", "8091"))
PORT = int(os.getenv("SERAPH_PORT", "8765"))
TIMEOUT = float(os.getenv("SERAPH_TIMEOUT", "180"))
VOSK_PATH = Path(os.getenv("SERAPH_VOSK_PATH") or HOME / "models" / "vosk-model-small-es-0.42")
VOICE = os.getenv("SERAPH_TTS_VOICE", "coral")


class Fault(Exception):
    """Error operativo con un mensaje apto para la interfaz."""

    provider_status: int | None = None


@dataclass(frozen=True)
class Endpoint:
    kind: str
    url: str
    model: str
    key: str = field(repr=False)


def endpoint(stage: str, default: str, model: str) -> Endpoint:
    prefix = "SERAPH_" + stage + "_"
    kind = os.getenv(prefix + "PROVIDER", default).strip().lower()
    allowed = {default, "compatible"}
    if stage == "TTS":
        allowed.update({"windows", "edge", "gemini", "google", "piper"})
    if stage == "STT":
        allowed.update({"gemini", "auto", "whisper", "vosk"})
    if kind not in allowed:
        raise ValueError(f"Proveedor desconocido en {prefix}PROVIDER")
    if stage == "TTS" and kind == "edge":
        return Endpoint("edge", "edge-tts", os.getenv("SERAPH_EDGE_TTS_VOICE", "es-CL-LorenzoNeural").strip() or "es-CL-LorenzoNeural", "")
    if stage == "TTS" and kind == "gemini":
        g_key = os.getenv("GEMINI_API_KEY", "").strip()
        return Endpoint("gemini", "https://generativelanguage.googleapis.com/v1beta", os.getenv("SERAPH_GEMINI_TTS_MODEL", "gemini-2.5-flash-preview-tts").strip() or "gemini-2.5-flash-preview-tts", g_key)
    if stage == "TTS" and kind in {"google", "piper"}:
        return Endpoint(kind, "", "", "")
    if stage == "STT" and kind in {"gemini", "auto", "whisper", "vosk"}:
        return Endpoint(kind, "", os.getenv("SERAPH_GEMINI_STT_MODEL", "gemini-2.5-flash").strip() if kind in {"gemini", "auto"} else model, os.getenv("GEMINI_API_KEY", "").strip() if kind in {"gemini", "auto"} else "")
    if stage == "TTS" and kind == "fish":
        key = (os.getenv("FISH_API_KEY") or os.getenv("FISH_AUDIO_API_KEY") or "").strip()
        if not key and os.name == "nt":
            return Endpoint("windows", "", "", "")
        return Endpoint("fish", "https://api.fish.audio", FISH_MODEL, key)
    if kind == "local":
        return Endpoint(kind, f"http://127.0.0.1:{LOCAL_PORT}/v1", "seraph-local", "")
    default_url = "" if stage == "TTS" else "https://api.openai.com/v1"
    url = os.getenv(prefix + "URL", default_url).strip().rstrip("/")
    key = os.getenv(prefix + "KEY", "").strip()
    if url == "https://api.openai.com/v1" and not key:
        key = os.getenv("OPENAI_API_KEY", "").strip()
    parsed = urlsplit(url)
    if kind == "compatible" and (parsed.scheme not in {"http", "https"} or not parsed.hostname or parsed.username or parsed.password or parsed.query or parsed.fragment):
        raise ValueError(f"URL no válida en {prefix}URL")
    chosen = os.getenv(prefix + "MODEL", model).strip()
    if kind == "compatible" and not chosen:
        raise ValueError(f"Indicá el modelo en {prefix}MODEL")
    return Endpoint(kind, url, chosen, key)


CHAT = endpoint("CHAT", "local", "gpt-4.1-mini")
VISION = endpoint("VISION", "local", "gpt-4.1-mini")
CAMERA_EDGE = int(os.getenv("SERAPH_CAMERA_EDGE") or (448 if VISION.kind == "local" else 960))
if not 224 <= CAMERA_EDGE <= 1920:
    raise ValueError("SERAPH_CAMERA_EDGE admite valores entre 224 y 1920.")
STT = endpoint("STT", "auto", "gemini-2.5-flash")
FISH_REFERENCE_ID = os.getenv("FISH_REFERENCE_ID", "04d7593e072941f4bae365ab23eb911a").strip()
FISH_MODEL = os.getenv("FISH_MODEL", "s2.1-pro-free").strip()
TTS_REQUESTED = os.getenv("SERAPH_TTS_PROVIDER", "fish").strip().lower()
if TTS_REQUESTED == "fish":
    if not re.fullmatch(r"[0-9a-fA-F]{32}", FISH_REFERENCE_ID):
        raise ValueError("FISH_REFERENCE_ID debe ser un identificador de voz de 32 dígitos hexadecimales.")
    # Fish sustituye modelos desconocidos por uno de pago. Detectar errores de escritura localmente.
    if FISH_MODEL not in {"s1", "s2-pro", "s2.1-pro", "s2.1-pro-free", "drama-3", "s3-pro"}:
        raise ValueError("El modelo FISH_MODEL no figura en el contrato actual de Fish Audio.")
TTS = endpoint("TTS", "fish", "")

# Opciones modulares y de optimización (Raspberry Pi 5 / escritorio)
def _env_bool(name: str, default: bool = True) -> bool:
    raw = os.getenv(name)
    if raw is None or not raw.strip():
        return default
    return raw.strip().lower() not in {"0", "false", "no", "off"}

TTS_FALLBACK = _env_bool("SERAPH_TTS_FALLBACK", True)
TTS_TIMEOUT = max(4.0, min(60.0, float(os.getenv("SERAPH_TTS_TIMEOUT", "22"))))
TTS_MAX_RETRIES = max(0, min(3, int(os.getenv("SERAPH_TTS_MAX_RETRIES", "1"))))
TTS_COOLDOWN_S = max(5.0, min(300.0, float(os.getenv("SERAPH_TTS_COOLDOWN_S", "45"))))

# Google Cloud Text-to-Speech (credencial explícita; NO se asume que GEMINI_API_KEY autorice Cloud TTS)
GOOGLE_TTS_VOICES = (
    {"id": "es-US-Chirp3-HD-Charon", "label": "Charon (es-US, masculina profunda)", "language": "es-US", "recommended": True},
    {"id": "es-US-Chirp3-HD-Algenib", "label": "Algenib (es-US, masculina cálida)", "language": "es-US", "recommended": False},
    {"id": "es-US-Chirp3-HD-Orus", "label": "Orus (es-US, masculina firme)", "language": "es-US", "recommended": False},
    {"id": "es-US-Chirp3-HD-Fenrir", "label": "Fenrir (es-US, masculina serena)", "language": "es-US", "recommended": False},
)
GOOGLE_TTS_KEY = (os.getenv("GOOGLE_CLOUD_TTS_KEY") or os.getenv("GOOGLE_TTS_API_KEY") or "").strip()
GOOGLE_APP_CREDS = os.getenv("GOOGLE_APPLICATION_CREDENTIALS", "").strip()
GOOGLE_TTS_VOICE = os.getenv("SERAPH_GOOGLE_TTS_VOICE", "es-US-Chirp3-HD-Charon").strip()
if GOOGLE_TTS_VOICE not in {v["id"] for v in GOOGLE_TTS_VOICES}:
    GOOGLE_TTS_VOICE = "es-US-Chirp3-HD-Charon"

# Voz neuronal nativa en español (Microsoft Edge Read Aloud: gratuita, sin cuota ni API key, consonantes claras)
EDGE_TTS_VOICES = (
    {"id": "es-CL-LorenzoNeural", "label": "Lorenzo (es-CL, masculina profunda, dicción nítida — recomendada)", "language": "es-CL", "recommended": True},
    {"id": "es-ES-AlvaroNeural", "label": "Álvaro (es-ES, masculina firme, consonantes muy claras)", "language": "es-ES", "recommended": False},
    {"id": "es-CO-GonzaloNeural", "label": "Gonzalo (es-CO, masculina colombiana)", "language": "es-CO", "recommended": False},
    {"id": "es-US-AlonsoNeural", "label": "Alonso (es-US, masculina neutra profunda)", "language": "es-US", "recommended": False},
    {"id": "es-AR-TomasNeural", "label": "Tomás (es-AR, masculina clara)", "language": "es-AR", "recommended": False},
)
EDGE_TTS_VOICE = os.getenv("SERAPH_EDGE_TTS_VOICE", "es-CL-LorenzoNeural").strip() or "es-CL-LorenzoNeural"
if EDGE_TTS_VOICE not in {v["id"] for v in EDGE_TTS_VOICES}:
    EDGE_TTS_VOICE = "es-CL-LorenzoNeural"
EDGE_TTS_RATE = os.getenv("SERAPH_EDGE_TTS_RATE", "+0%").strip() or "+0%"
EDGE_TTS_VOLUME = os.getenv("SERAPH_EDGE_TTS_VOLUME", "+20%").strip() or "+20%"

# Google Gemini Native TTS (voces masculinas gratuitas con tu misma GEMINI_API_KEY: Charon, Orus, Fenrir, Algenib)
GEMINI_TTS_MODEL = os.getenv("SERAPH_GEMINI_TTS_MODEL", "gemini-2.5-flash-preview-tts").strip() or "gemini-2.5-flash-preview-tts"
GEMINI_TTS_VOICE = os.getenv("SERAPH_GEMINI_TTS_VOICE", "Charon").strip() or "Charon"

# Piper TTS offline (prefiere es_ES-davefx-medium por dicción más limpia si está disponible, con respaldo es_MX-ald-medium)
_default_piper_davefx = HOME / "models" / "piper" / "es_ES-davefx-medium.onnx"
_default_piper_ald = HOME / "models" / "piper" / "es_MX-ald-medium.onnx"
PIPER_VOICE_PATH = Path(
    os.getenv("SERAPH_PIPER_VOICE")
    or (_default_piper_davefx if _default_piper_davefx.is_file() else _default_piper_ald)
)

# Whisper local (whisper-server.exe + ggml-base.bin) como respaldo offline cuando no hay red o en modo privado
WHISPER_DIR = Path(os.getenv("SERAPH_WHISPER_DIR") or HOME / "models" / "whisper")
WHISPER_SERVER_PORT = int(os.getenv("SERAPH_WHISPER_PORT", "8772"))
GEMINI_STT_MODEL = os.getenv("SERAPH_GEMINI_STT_MODEL", "gemini-2.5-flash").strip() or "gemini-2.5-flash"
# Modelos STT verificados empíricamente (gemini-2.5-flash-lite eliminado por 404 NOT_FOUND; 3.1-flash-lite-preview ~0.8-1.0 s)
GEMINI_STT_FALLBACK_MODELS = tuple(
    dict.fromkeys(
        (
            GEMINI_STT_MODEL,
            "gemini-2.5-flash",
            "gemini-3.1-flash-lite-preview",
            "gemini-3.1-flash-lite",
        )
    )
)

ENABLE_VISION = _env_bool("SERAPH_ENABLE_VISION", True)
ENABLE_VOICE_INPUT = _env_bool("SERAPH_ENABLE_VOICE_INPUT", True)
ENABLE_CAS = _env_bool("SERAPH_ENABLE_CAS", True)

GRAPHICS_PROFILE = os.getenv("SERAPH_GRAPHICS_PROFILE", "auto").strip().lower()
if GRAPHICS_PROFILE not in {"auto", "embedded", "rpi5", "eco", "balanced", "desktop", "high"}:
    GRAPHICS_PROFILE = "auto"

RINGS_COUNT = max(7, min(9, int(os.getenv("SERAPH_RINGS_COUNT", "9"))))

# Arquitectura cognitiva intercambiable (Gemini + OpenAI Responses API + núcleo local)
GEMINI_API_KEY = os.getenv("GEMINI_API_KEY", "").strip()
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY", "").strip()
OPENAI_MODEL_FAST = os.getenv("OPENAI_MODEL_FAST", "gpt-4.1-mini").strip() or "gpt-4.1-mini"
OPENAI_MODEL_ADVANCED = os.getenv("OPENAI_MODEL_ADVANCED", "gpt-4.1").strip() or "gpt-4.1"
OPENAI_TTS_MODEL = os.getenv("OPENAI_TTS_MODEL", "gpt-4o-mini-tts").strip() or "gpt-4o-mini-tts"
OPENAI_TTS_VOICE = os.getenv("OPENAI_TTS_VOICE", "onyx").strip() or "onyx"

_default_primary = "gemini" if GEMINI_API_KEY else ("openai" if OPENAI_API_KEY else "local")
AI_PRIMARY_PROVIDER = os.getenv("AI_PRIMARY_PROVIDER", _default_primary).strip().lower()
if AI_PRIMARY_PROVIDER not in {"gemini", "openai", "local", "compatible"}:
    AI_PRIMARY_PROVIDER = _default_primary
AI_FALLBACK_PROVIDER = os.getenv("AI_FALLBACK_PROVIDER", "local").strip().lower()
if AI_FALLBACK_PROVIDER not in {"local", "gemini", "openai", "none"}:
    AI_FALLBACK_PROVIDER = "local"
AI_AUTO_FALLBACK = _env_bool("AI_AUTO_FALLBACK", True)
AI_AUTO_RECOVERY = _env_bool("AI_AUTO_RECOVERY", True)
AI_RETRY_LIMIT = max(0, min(3, int(os.getenv("AI_RETRY_LIMIT", "1"))))
AI_ERROR_NOTIFICATIONS = os.getenv("AI_ERROR_NOTIFICATIONS", "visual").strip().lower()
AI_STREAMING_ENABLED = _env_bool("AI_STREAMING_ENABLED", True)

AI_MODE = os.getenv("AI_MODE", "auto" if AI_PRIMARY_PROVIDER in {"gemini", "openai"} else "local").strip().lower()
if AI_MODE not in {"auto", "local", "gemini", "openai", "advanced"}:
    AI_MODE = "auto"

# Priorizar gemini-2.5-flash (verificado ~1.03 s TTFT con thinking_budget=0 y sin 503 de preview)
GEMINI_MODEL_FAST = os.getenv("GEMINI_MODEL_FAST", os.getenv("GEMINI_MODEL", "gemini-2.5-flash")).strip() or "gemini-2.5-flash"
GEMINI_MODEL_ADVANCED = os.getenv("GEMINI_MODEL_ADVANCED", "gemini-2.5-flash").strip() or "gemini-2.5-flash"
AI_TIMEOUT_S = max(8.0, min(180.0, float(os.getenv("AI_TIMEOUT_S", "45"))))
AI_COOLDOWN_S = max(10.0, min(300.0, float(os.getenv("AI_COOLDOWN_S", "45"))))

# Presupuesto económico y computacional (tokens y costo estimado USD)
AI_DAILY_TOKEN_LIMIT = max(10_000, int(os.getenv("AI_DAILY_TOKEN_LIMIT", "300000")))
AI_MONTHLY_TOKEN_LIMIT = max(100_000, int(os.getenv("AI_MONTHLY_TOKEN_LIMIT", "4000000")))
AI_DAILY_COST_USD_LIMIT = max(0.05, float(os.getenv("AI_DAILY_COST_USD_LIMIT", "1.50")))
AI_MONTHLY_COST_USD_LIMIT = max(0.50, float(os.getenv("AI_MONTHLY_COST_USD_LIMIT", "15.0")))
AI_PRIVACY_SEND_PROFILE = _env_bool("AI_PRIVACY_SEND_PROFILE", True)




