"""Reloj de la planta y protocolo SERAPH-HIL/1 sobre un único puerto elegido."""
import json
import math
import threading
import time
from collections import deque
from contextlib import ExitStack

from .controller import REST, ReferenceController
from .physics import JOINTS, LIMITS, Plant

VERSION = 1
SENSOR_PERIOD = .04
WATCHDOG = .25
MAX_CATCHUP_STEPS = 12
MEASUREMENTS = {"adc_v", "current_a", "distance_m", "digital_in", "gyro_z_rad_s", "mic_rms"}


def finite(value):
    return type(value) in (int, float) and math.isfinite(value)


def decode_command(msg):
    if not isinstance(msg, dict) or msg.get("type") != "cmd" or msg.get("v") != VERSION:
        raise ValueError("Trama de control desconocida")
    seq = msg.get("ack")
    a = msg.get("deg")
    if type(seq) is not int or not isinstance(a, list) or len(a) != len(JOINTS):
        raise ValueError("Se necesitan ack y nueve consignas")
    if not all(finite(v) and lo <= v <= hi for v, (lo, hi) in zip(a, LIMITS)):
        raise ValueError("Consigna fuera de rango")
    led, say, physical = msg.get("led", False), msg.get("say", ""), msg.get("measured", {})
    if type(led) is not bool or not isinstance(say, str) or len(say) > 120:
        raise ValueError("LED o frase inválidos")
    if not isinstance(physical, dict) or any(k not in MEASUREMENTS or not finite(v) for k, v in physical.items()):
        raise ValueError("Medición sin unidad o no finita")
    return seq, a, led, say, physical


class SerialLink:
    def __init__(self, port):
        self.port = port
        self.buf = bytearray()
        self.dropping = False
        self.hello = False
        self.invalid = 0
        self.sent = {}
        self.last_ack = -1
        self.rtt_ms = None

    def send(self, payload, now):
        if not self.hello:
            return
        seq = payload["seq"]
        self.sent = {k: t for k, t in self.sent.items() if now - t <= WATCHDOG}
        wire = (json.dumps(payload, ensure_ascii=True, separators=(",", ":"), allow_nan=False) + "\n").encode("ascii")
        if self.port.write(wire) != len(wire):
            raise OSError("Escritura serie incompleta")
        self.sent[seq] = now

    def poll(self, now):
        accepted = None
        for byte in self.port.read(min(self.port.in_waiting, 4096)):
            if byte != 10:
                if len(self.buf) >= 1024:
                    self.buf.clear()
                    self.dropping = True
                if not self.dropping:
                    self.buf.append(byte)
                continue
            try:
                if self.dropping:
                    raise ValueError("Trama excesiva")
                msg = json.loads(self.buf)
                if isinstance(msg, dict) and msg == {"type": "hello", "v": VERSION}:
                    self.hello = True
                    continue
                ack, a, led, say, measured = decode_command(msg)
                sent_time = self.sent.get(ack)
                if sent_time is None or ack <= self.last_ack or now - sent_time > WATCHDOG:
                    raise ValueError("Respuesta caducada")
                self.last_ack = ack
                self.rtt_ms = round((now - sent_time) * 1000, 1)
                accepted = (a, led, say, measured)
            except (ValueError, TypeError, OverflowError, RecursionError):
                self.invalid += 1
            finally:
                self.buf.clear()
                self.dropping = False
        return accepted


class Bench:
    def __init__(self, port_name=None):
        self.port_name = port_name
        self.stop = threading.Event()
        self.lock = threading.Lock()
        self.latest = None
        self.eye_sample = None
        self.failure = None
        self.thread = threading.Thread(target=self._worker, name="seraph-hil", daemon=True)

    def _worker(self):
        try:
            with ExitStack() as stack:
                plant = Plant()
                link = None
                if self.port_name:
                    import serial
                    from serial.tools.list_ports import comports
                    if self.port_name not in {p.device for p in comports()}:
                        raise ValueError("El puerto elegido ya no está disponible.")
                    port = stack.enter_context(serial.Serial(self.port_name, 115200, timeout=0, write_timeout=.03))
                    link = SerialLink(port)
                self._loop(plant, link)
        except Exception as exc:
            self.failure = f"{type(exc).__name__}: {exc}"

    def _loop(self, plant, link):
        dt = plant.model.opt.timestep
        begin = tick = next_sample = time.monotonic()
        last_cmd = -math.inf
        missed = seq = speech_id = 0
        last_say = ""
        last_spoken = -math.inf
        iteration_lag = deque(maxlen=200)
        local = ReferenceController() if link is None else None
        angles, led, physical = REST, False, {}
        while not self.stop.is_set():
            now = time.monotonic()
            if now < tick:
                self.stop.wait(tick - now)
                continue
            lag = now - tick
            iteration_lag.append(lag * 1000)
            # Conservar hasta 60 ms de integración pendientes si Windows retrasó el hilo.
            skipped = max(0, int(lag / dt) - (MAX_CATCHUP_STEPS - 1))
            if skipped:
                tick += skipped * dt
                missed += skipped
            tick += dt
            if link:
                command = link.poll(now)
                if command is not None:
                    angles, led, say, physical = command
                    last_cmd = now
                    if say and now - last_spoken > 1.5:
                        last_say, last_spoken = say, now
                        speech_id += 1
                if now - last_cmd > WATCHDOG:
                    angles, led, physical = REST, False, {}
            plant.command(angles)
            plant.step()
            if now < next_sample:
                continue
            next_sample += (1 + int((now - next_sample) / SENSOR_PERIOD)) * SENSOR_PERIOD
            seq += 1
            sensor = plant.sensors()
            if link is None:
                command = local.respond({"seq": seq, **sensor})
                angles, led = command["deg"], command["led"]
                if command["say"]:
                    speech_id += 1
                    last_say = command["say"]
                status = "Controlador por software"
            else:
                with self.lock:
                    eye = self.eye_sample
                payload = {"v": VERSION, "type": "sense", "seq": seq, **sensor}
                if eye is not None:
                    payload.update(eye_t_s=eye[0], eye_gray=eye[1])
                link.send(payload, now)
                if not link.hello:
                    status = "Esperando saludo de la placa"
                elif now - last_cmd > WATCHDOG:
                    status = "Sin comando vigente · postura de reposo"
                else:
                    status = "Controlador físico en bucle"
            snapshot = {
                **sensor, **plant.snapshot(), "seq": seq, "status": status,
                "command_deg": angles, "led": led, "speech_id": speech_id, "speech": last_say,
                "measured": physical, "port": self.port_name,
                "rtt_ms": link.rtt_ms if link and now - last_cmd <= WATCHDOG else None,
                "invalid_frames": link.invalid if link else 0,
                "skipped_ticks": missed, "lag_max_ms": round(max(iteration_lag), 2),
                "rtf": round(plant.data.time / max(dt, now - begin + dt), 3),
            }
            with self.lock:
                self.latest = (snapshot, plant.data.qpos.copy())

