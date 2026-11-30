import time
from collections import deque

from pipecat.audio.vad.silero import SileroVADAnalyzer
from pipecat.audio.vad.vad_analyzer import VADParams, VADState


class Microphone:
    """Turnos PCM mono a 16 kHz. Cada paquete contiene 32 ms."""
    def __init__(self):
        self.vad = SileroVADAnalyzer(params=VADParams(start_secs=0.128, stop_secs=0.64))
        self.vad.set_sample_rate(16000)
        self.lead = deque(maxlen=12)
        self.segment: bytearray | None = None
        self.ignore_until_quiet = False
        self.elapsed_vad = 0.0

    def discard(self):
        if self.segment is not None:
            self.ignore_until_quiet = True
        self.segment = None
        self.lead.clear()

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
                return "start", b""
        else:
            self.segment.extend(packet)
            self.elapsed_vad += analysis_ms
            if len(self.segment) > 16000 * 2 * 45:
                self.discard()
                return "limit", b""
            if state == VADState.QUIET:
                pcm, self.segment = bytes(self.segment), None
                return "end", pcm
        return "", b""

