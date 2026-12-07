"""Detector adaptativo de final de turno basado en Pipecat Smart Turn v3 (ONNX local CPU).

Objetivos (Sección 6 y Sección 11):
- Reemplazar el silencio rígido de 4 segundos en conversaciones ordinarias por detección
  inteligente prosódica/semántica local (~115–135 ms en CPU, multilingüe 20+ idiomas).
- Diferenciar perfiles: fast_chat, local_command, math_dictation, scientific,
  long_explanation / classroom_4s y auto.
- Conservar siempre la opción configurable de 4.0 s para aula o dictado con pausas largas.
- Carga perezosa + liberación limpia (`unload()`) para estabilidad en Raspberry Pi 5 (8 GB).
"""
from __future__ import annotations

import threading
import time
from dataclasses import asdict, dataclass
from typing import Any

import numpy as np


@dataclass(frozen=True)
class TurnProfileConfig:
    name: str
    first_check_s: float
    second_check_s: float
    prob_threshold: float
    fallback_silence_s: float
    use_smart_turn: bool = True


TURN_PROFILES: dict[str, TurnProfileConfig] = {
    "auto": TurnProfileConfig("auto", first_check_s=0.64, second_check_s=1.22, prob_threshold=0.58, fallback_silence_s=2.40, use_smart_turn=True),
    "fast_chat": TurnProfileConfig("fast_chat", first_check_s=0.54, second_check_s=1.05, prob_threshold=0.52, fallback_silence_s=1.75, use_smart_turn=True),
    "local_command": TurnProfileConfig("local_command", first_check_s=0.48, second_check_s=0.95, prob_threshold=0.50, fallback_silence_s=1.35, use_smart_turn=True),
    "math_dictation": TurnProfileConfig("math_dictation", first_check_s=1.35, second_check_s=2.10, prob_threshold=0.72, fallback_silence_s=3.40, use_smart_turn=True),
    "scientific": TurnProfileConfig("scientific", first_check_s=1.45, second_check_s=2.25, prob_threshold=0.74, fallback_silence_s=3.60, use_smart_turn=True),
    "long_explanation": TurnProfileConfig("long_explanation", first_check_s=2.40, second_check_s=3.20, prob_threshold=0.80, fallback_silence_s=4.00, use_smart_turn=False),
    "classroom_4s": TurnProfileConfig("classroom_4s", first_check_s=2.40, second_check_s=3.20, prob_threshold=0.82, fallback_silence_s=4.00, use_smart_turn=False),
}


class SmartTurnEndpointer:
    """Envoltorio thread-safe y perezoso de Pipecat `LocalSmartTurnAnalyzerV3` con respaldo seguro."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._analyzer: Any = None
        self._available: bool | None = None
        self._last_used_mono: float = 0.0
        self._load_ms: float = 0.0
        self._last_error: str = ""

    def resolve_profile(self, profile: str = "auto") -> dict[str, Any]:
        """Resuelve y normaliza un nombre de perfil de fin de turno a su configuración explícita."""
        key = str(profile or "auto").strip().lower()
        cfg = TURN_PROFILES.get(key, TURN_PROFILES["auto"])
        return asdict(cfg)

    def _ensure_loaded(self) -> Any:
        if self._available is False:
            return None
        with self._lock:
            if self._analyzer is not None:
                self._last_used_mono = time.monotonic()
                return self._analyzer
            t0 = time.perf_counter()
            try:
                from pipecat.audio.turn.smart_turn.local_smart_turn_v3 import LocalSmartTurnAnalyzerV3

                self._analyzer = LocalSmartTurnAnalyzerV3()
                self._available = True
                self._load_ms = (time.perf_counter() - t0) * 1000.0
                self._last_used_mono = time.monotonic()
                self._last_error = ""
                return self._analyzer
            except Exception as exc:
                self._available = False
                self._last_error = f"{type(exc).__name__}: {str(exc)[:140]}"
                return None

    def unload_if_idle(self, idle_secs: float = 600.0) -> bool:
        """Libera la sesión ONNX tras inactividad prolongada (optimización Raspberry Pi 5)."""
        with self._lock:
            if self._analyzer is None:
                return False
            if (time.monotonic() - self._last_used_mono) < idle_secs:
                return False
            self._analyzer = None
            return True

    def status(self) -> dict[str, Any]:
        return {
            "engine": "pipecat_local_smart_turn_v3",
            "loaded": self._analyzer is not None,
            "available": self._available if self._available is not None else True,
            "load_ms": round(self._load_ms, 1),
            "error": self._last_error,
            "profiles": list(TURN_PROFILES.keys()),
        }

    def predict_end_of_turn(
        self,
        pcm16_16k: bytes,
        *,
        profile: str = "auto",
        quiet_tail_s: float = 0.65,
    ) -> dict[str, Any]:
        """Evalúa si la locución PCM16 mono 16 kHz concluyó naturalmente su turno."""
        cfg = TURN_PROFILES.get(profile, TURN_PROFILES["auto"])
        t0 = time.perf_counter()
        if not pcm16_16k or len(pcm16_16k) < 16000 * 2 * 0.25:
            return {
                "complete": False,
                "probability": 0.0,
                "latency_ms": 0.0,
                "engine": "short_audio_guard",
                "profile": cfg.name,
            }

        if not cfg.use_smart_turn:
            done = quiet_tail_s >= cfg.fallback_silence_s
            return {
                "complete": done,
                "probability": 1.0 if done else 0.0,
                "latency_ms": round((time.perf_counter() - t0) * 1000.0, 2),
                "engine": "fixed_silence_profile",
                "profile": cfg.name,
            }

        analyzer = self._ensure_loaded()
        if analyzer is not None:
            try:
                # Smart Turn v3 toma hasta los últimos 8 segundos normalizados a float32 [-1, 1]
                max_bytes = 16000 * 2 * 8
                tail = pcm16_16k[-max_bytes:] if len(pcm16_16k) > max_bytes else pcm16_16k
                n = len(tail) // 2
                arr = np.frombuffer(tail[: n * 2], dtype="<i2").astype(np.float32) / 32768.0
                with self._lock:
                    res = analyzer._predict_endpoint(arr)
                    self._last_used_mono = time.monotonic()
                prob = float(res.get("probability", 0.0))
                pred = int(res.get("prediction", 0))
                complete = (pred == 1 and prob >= cfg.prob_threshold) or (quiet_tail_s >= cfg.fallback_silence_s)
                return {
                    "complete": bool(complete),
                    "probability": round(prob, 4),
                    "prediction": pred,
                    "latency_ms": round((time.perf_counter() - t0) * 1000.0, 2),
                    "engine": "pipecat_smart_turn_v3",
                    "profile": cfg.name,
                }
            except Exception as exc:
                self._last_error = f"{type(exc).__name__}: {str(exc)[:120]}"

        # Respaldo acústico determinista si ONNX no estuviera disponible
        done = quiet_tail_s >= cfg.fallback_silence_s
        return {
            "complete": done,
            "probability": 0.75 if done else 0.25,
            "latency_ms": round((time.perf_counter() - t0) * 1000.0, 2),
            "engine": "acoustic_fallback",
            "profile": cfg.name,
        }


smart_turn_endpointer = SmartTurnEndpointer()
