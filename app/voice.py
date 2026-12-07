import math
import os
import struct
import time
from collections import deque

from pipecat.audio.vad.silero import SileroVADAnalyzer
from pipecat.audio.vad.vad_analyzer import VADParams, VADState

_SILENCE_PAD_BYTES = b"\x00" * (16000 * 2 * 160 // 1000)  # 160 ms de silencio limpio a 16 kHz mono PCM16

DEFAULT_SILENCE_SECS = max(
    1.0,
    min(8.0, float(os.getenv("SERAPH_SILENCE_SECS", "4.0") or "4.0")),
)


def _pcm16_rms(packet: bytes) -> float:
    n = len(packet) // 2
    if n <= 0:
        return 0.0
    samples = struct.unpack(f"<{n}h", packet[: n * 2])
    acc = 0.0
    for s in samples:
        v = s / 32768.0
        acc += v * v
    return math.sqrt(acc / n)


class Microphone:
    """Turnos PCM mono a 16 kHz. Cada paquete contiene 32 ms (1024 bytes).

    Configuración docente de baja latencia + pausas de aula:
    - Silencio configurable para turnos ordinarios: 4.0 s por defecto (ajustable en 1.0–8.0 s).
    - Ruta rápida de interrupción (`fast_check`): si una locución breve (<= 1.45 s) tiene >= 0.51 s de silencio,
      emite un snapshot para detectar comandos de interrupción («detente», «para», «silencio», «pausa», «siguiente paso»)
      SIN esperar los 4.0 s ni interrumpir turnos ordinarios más largos.
    - `lead` conserva 26 tramas (~832 ms) de audio previo para jamás cortar la primera palabra.
    - Instrumenta marcas temporales reales (`speech_start_mono`, `speech_end_mono`, `silence_detected_mono`).
    """

    def __init__(self, stop_secs: float | None = None, *, turn_profile: str = "auto"):
        self.stop_secs = self._clamp_stop_secs(
            DEFAULT_SILENCE_SECS if stop_secs is None else stop_secs
        )
        self.turn_profile = turn_profile or "auto"
        self.vad = self._build_vad(self.stop_secs)
        self.lead: deque[tuple[bytes, float]] = deque(maxlen=26)  # ~832 ms de audio previo continuo
        self.segment: bytearray | None = None
        self.ignore_until_quiet = False
        self.elapsed_vad = 0.0
        self._voiced_frames = 0
        self._quiet_tail_frames = 0
        self._fast_checked_burst = False
        self._fast_checked_phrase = False
        self._smart_turn_checked = False
        self._early_checked = False
        # Marcas temporales de turno para telemetría de latencia
        self.speech_start_mono: float = 0.0
        self.speech_end_mono: float = 0.0
        self.silence_detected_mono: float = 0.0

    def set_turn_profile(self, profile: str) -> str:
        from .cognitive.turn_detector import TURN_PROFILES

        if profile in TURN_PROFILES:
            self.turn_profile = profile
        return self.turn_profile

    @staticmethod
    def _clamp_stop_secs(val: float) -> float:
        try:
            f = float(val)
        except Exception:
            f = DEFAULT_SILENCE_SECS
        return round(max(1.0, min(8.0, f)), 2)

    @staticmethod
    def _build_vad(stop_secs: float) -> SileroVADAnalyzer:
        vad = SileroVADAnalyzer(
            params=VADParams(
                confidence=0.58,
                start_secs=0.096,
                stop_secs=stop_secs,
                min_volume=0.22,
            )
        )
        vad.set_sample_rate(16000)
        return vad

    def set_silence_timeout(self, stop_secs: float) -> float:
        """Actualiza en caliente el umbral de silencio para turnos ordinarios (1.0–8.0 s)."""
        new_secs = self._clamp_stop_secs(stop_secs)
        if abs(new_secs - self.stop_secs) < 0.01:
            return self.stop_secs
        self.stop_secs = new_secs
        try:
            self.vad.set_params(
                VADParams(
                    confidence=0.58,
                    start_secs=0.096,
                    stop_secs=new_secs,
                    min_volume=0.22,
                )
            )
        except Exception:
            self.vad = self._build_vad(new_secs)
        self._reset_vad_state()
        return self.stop_secs

    def _reset_vad_state(self):
        try:
            self.vad._vad_state = VADState.QUIET
            self.vad._vad_starting_count = 0
            self.vad._vad_stopping_count = 0
            self.vad._vad_buffer = b""
        except Exception:
            pass

    def discard(self):
        if self.segment is not None:
            self.ignore_until_quiet = True
        self.segment = None
        self.lead.clear()
        self._voiced_frames = 0
        self._quiet_tail_frames = 0
        self._fast_checked_burst = False
        self._fast_checked_phrase = False
        self._smart_turn_checked = False
        self._early_checked = False

    def flush(self):
        """Limpia el buffer previo y reinicia el estado VAD tras terminar el altavoz o un stop rápido."""
        self.segment = None
        self.lead.clear()
        self.ignore_until_quiet = False
        self.elapsed_vad = 0.0
        self._voiced_frames = 0
        self._quiet_tail_frames = 0
        self._fast_checked_burst = False
        self._fast_checked_phrase = False
        self._smart_turn_checked = False
        self._early_checked = False
        self._reset_vad_state()

    def last_turn_marks(self) -> dict[str, float]:
        return {
            "speech_start_mono": self.speech_start_mono,
            "speech_end_mono": self.speech_end_mono,
            "silence_detected_mono": self.silence_detected_mono,
            "stop_secs": self.stop_secs,
        }

    async def feed(self, packet: bytes) -> tuple[str, bytes]:
        if len(packet) != 1024:
            raise ValueError("Paquete PCM incorrecto.")
        start = time.perf_counter()
        state = await self.vad.analyze_audio(packet)
        analysis_ms = (time.perf_counter() - start) * 1000
        now_m = time.perf_counter()

        if self.ignore_until_quiet:
            if state == VADState.QUIET:
                self.ignore_until_quiet = False
            return "", b""

        if self.segment is None:
            self.lead.append((packet, analysis_ms))
            if state == VADState.SPEAKING:
                self.segment = bytearray(b"".join(item[0] for item in self.lead))
                self.elapsed_vad = sum(item[1] for item in self.lead)
                self.lead.clear()
                self._voiced_frames = 3
                self._quiet_tail_frames = 0
                self._fast_checked_burst = False
                self._fast_checked_phrase = False
                self._smart_turn_checked = False
                self._early_checked = False
                self.speech_start_mono = now_m
                self.speech_end_mono = now_m
                self.silence_detected_mono = 0.0
                return "start", b""
        else:
            self.segment.extend(packet)
            self.elapsed_vad += analysis_ms
            rms = _pcm16_rms(packet)
            if state == VADState.SPEAKING and rms >= 0.014:
                self._voiced_frames += 1
                self._quiet_tail_frames = 0
                self._fast_checked_burst = False
                self._fast_checked_phrase = False
                self._smart_turn_checked = False
                self._early_checked = False
                self.speech_end_mono = now_m
            else:
                self._quiet_tail_frames += 1

            # Ruta rápida Nivel 1 (~0.51 s tras frase breve <= 1.65 s):
            # Interrupción, pasos y High Five SIN esperar 4.0 s (no destructivo si no coincide).
            if (
                not self._fast_checked_burst
                and 4 <= self._voiced_frames <= 52
                and self._quiet_tail_frames == 16
                and self.stop_secs >= 1.5
            ):
                self._fast_checked_burst = True
                snap = _SILENCE_PAD_BYTES + bytes(self.segment) + _SILENCE_PAD_BYTES
                return "fast_check", snap

            # Ruta adaptativa Smart Turn v3 (~0.64 s de silencio en conversación ordinaria):
            # Permite que Pipecat Smart Turn v3 decida prosódicamente si el turno terminó en < 0.8 s
            # sin afectar modo aula de 4 s ni dictado matemático largo.
            if (
                not self._smart_turn_checked
                and self.turn_profile not in {"classroom_4s", "long_explanation"}
                and 6 <= self._voiced_frames <= 115
                and self._quiet_tail_frames == 20
                and self.stop_secs >= 1.4
            ):
                self._smart_turn_checked = True
                snap = _SILENCE_PAD_BYTES + bytes(self.segment) + _SILENCE_PAD_BYTES
                return "smart_turn_check", snap

            # Ruta ágil Nivel 2 (~1.09 s silencio tras comando de 0.6–4.6 s):
            # Dispara escenas de Math Studio, gráficas y navegación Aladin sin esperar los 4.0 s;
            # si el usuario está en una explicación normal, Vosk no coincide y sigue esperando 4.0 s.
            if (
                not self._fast_checked_phrase
                and 18 <= self._voiced_frames <= 145
                and self._quiet_tail_frames == 34
                and self.stop_secs >= 1.8
            ):
                self._fast_checked_phrase = True
                snap = _SILENCE_PAD_BYTES + bytes(self.segment) + _SILENCE_PAD_BYTES
                return "fast_check_phrase", snap

            # Ruta inteligente Nivel 3 (~1.22 s de silencio): confirma comandos completos con Whisper local
            # sin esperar los 4.0 s; si la frase queda abierta, session.py sigue esperando.
            if (
                not self._early_checked
                and 10 <= self._voiced_frames <= 235
                and self._quiet_tail_frames == 38
                and self.stop_secs >= 2.0
            ):
                self._early_checked = True
                snap = _SILENCE_PAD_BYTES + bytes(self.segment) + _SILENCE_PAD_BYTES
                return "early_command_check", snap

            # Salvaguarda anti-atasco escalada al tiempo de silencio configurado (+1.4 s de holgura)
            quiet_limit_frames = max(70, int((self.stop_secs + 1.4) / 0.032))
            if self._quiet_tail_frames >= quiet_limit_frames and len(self.segment) > 16000 * 2 * 1:
                raw_pcm = bytes(self.segment)
                had_speech = self._voiced_frames >= 6
                self.silence_detected_mono = now_m
                self.segment = None
                self._voiced_frames = 0
                self._quiet_tail_frames = 0
                self._fast_checked_burst = False
                self._reset_vad_state()
                if had_speech:
                    return "end", _SILENCE_PAD_BYTES + raw_pcm + _SILENCE_PAD_BYTES
                return "", b""

            # Tope máximo de 45 s
            if len(self.segment) > 16000 * 2 * 45:
                raw_pcm = bytes(self.segment)
                had_speech = self._voiced_frames >= 12
                self.silence_detected_mono = now_m
                self.segment = None
                self.lead.clear()
                self._voiced_frames = 0
                self._quiet_tail_frames = 0
                self._fast_checked_burst = False
                self._reset_vad_state()
                if had_speech:
                    return "end", _SILENCE_PAD_BYTES + raw_pcm + _SILENCE_PAD_BYTES
                return "", b""

            if state == VADState.QUIET:
                raw_pcm = bytes(self.segment)
                self.silence_detected_mono = now_m
                self.segment = None
                self._voiced_frames = 0
                self._quiet_tail_frames = 0
                self._fast_checked_burst = False
                return "end", _SILENCE_PAD_BYTES + raw_pcm + _SILENCE_PAD_BYTES
        return "", b""
