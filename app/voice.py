import math
import struct
import time
from collections import deque

from pipecat.audio.vad.silero import SileroVADAnalyzer
from pipecat.audio.vad.vad_analyzer import VADParams, VADState

_SILENCE_PAD_BYTES = b"\x00" * (16000 * 2 * 160 // 1000)  # 160 ms de silencio limpio a 16 kHz mono PCM16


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

    Ajustes calibrados contra pérdida de inicio («¿Cómo estás?» -> «estás»), ruido ambiental y cortes en pausas:
    - `min_volume=0.22` y `confidence=0.58` captan inicios suaves sin quedar pegados en ruido de ventilador/ambiente.
    - `start_secs=0.096` (3 tramas) ignora clics aislados; `lead` conserva 26 tramas (~832 ms) de audio previo.
    - `stop_secs=1.35` (+ 400 ms de gracia en Session = ~1.75 s) tolera pausas naturales sin quedarse trabado 45 s.
    - Si se alcanza el tope de 45 s, cierra y envía el segmento si contiene habla real, o reinicia en silencio si era ruido.
    """

    def __init__(self):
        self.vad = SileroVADAnalyzer(
            params=VADParams(
                confidence=0.58,
                start_secs=0.096,
                stop_secs=1.35,
                min_volume=0.22,
            )
        )
        self.vad.set_sample_rate(16000)
        self.lead: deque[tuple[bytes, float]] = deque(maxlen=26)  # ~832 ms de audio previo continuo
        self.segment: bytearray | None = None
        self.ignore_until_quiet = False
        self.elapsed_vad = 0.0
        self._voiced_frames = 0
        self._quiet_tail_frames = 0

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

    def flush(self):
        """Limpia el buffer previo y reinicia el estado VAD tras terminar el altavoz de SERAPH."""
        self.segment = None
        self.lead.clear()
        self.ignore_until_quiet = False
        self.elapsed_vad = 0.0
        self._voiced_frames = 0
        self._quiet_tail_frames = 0
        self._reset_vad_state()

    async def feed(self, packet: bytes) -> tuple[str, bytes]:
        if len(packet) != 1024:
            raise ValueError("Paquete PCM incorrecto.")
        start = time.perf_counter()
        state = await self.vad.analyze_audio(packet)
        analysis_ms = (time.perf_counter() - start) * 1000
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
                return "start", b""
        else:
            self.segment.extend(packet)
            self.elapsed_vad += analysis_ms
            rms = _pcm16_rms(packet)
            if state == VADState.SPEAKING and rms >= 0.014:
                self._voiced_frames += 1
                self._quiet_tail_frames = 0
            else:
                self._quiet_tail_frames += 1
            # Salvaguarda anti-atasco: si pasan > 2.2 s con RMS prácticamente nulo (p. ej. ventilador que dispara un frame),
            # cerrar el turno automáticamente en vez de quedarse esperando 45 s.
            if self._quiet_tail_frames >= 70 and len(self.segment) > 16000 * 2 * 1:
                raw_pcm = bytes(self.segment)
                had_speech = self._voiced_frames >= 6
                self.segment = None
                self._voiced_frames = 0
                self._quiet_tail_frames = 0
                self._reset_vad_state()
                if had_speech:
                    return "end", _SILENCE_PAD_BYTES + raw_pcm + _SILENCE_PAD_BYTES
                return "", b""
            # Tope máximo de 45 s: si hubo voz real, cerrar y transcribir limpiamente en lugar de abortar con ERROR rojo;
            # si solo era ruido ambiental continuo, descartar en silencio sin interrumpir al usuario.
            if len(self.segment) > 16000 * 2 * 45:
                raw_pcm = bytes(self.segment)
                had_speech = self._voiced_frames >= 12
                self.segment = None
                self.lead.clear()
                self._voiced_frames = 0
                self._quiet_tail_frames = 0
                self._reset_vad_state()
                if had_speech:
                    return "end", _SILENCE_PAD_BYTES + raw_pcm + _SILENCE_PAD_BYTES
                return "", b""
            if state == VADState.QUIET:
                raw_pcm = bytes(self.segment)
                self.segment = None
                self._voiced_frames = 0
                self._quiet_tail_frames = 0
                return "end", _SILENCE_PAD_BYTES + raw_pcm + _SILENCE_PAD_BYTES
        return "", b""
