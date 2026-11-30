"""Controlador de referencia portátil: en Raspberry Pi solo requiere pyserial."""
import argparse
import json
import math
import time

REST = [-25.0, 50.0] * 4 + [0.0]


def gait(t):
    angles = []
    for offset in (0.0, 0.5, 0.75, 0.25):
        phase = (1.25 * t + offset) % 1
        if phase < .72:
            x, depth = .034 * (1 - 2 * phase / .72), .185
        else:
            swing = (phase - .72) / .28
            x, depth = .034 * (2 * swing - 1), .185 - .038 * math.sin(math.pi * swing)
        knee = 2 * math.acos(math.hypot(x, depth) / .21)
        angles.extend((math.degrees(-math.atan2(x, depth) - knee / 2), math.degrees(knee)))
    return angles + [0.0]


class ReferenceController:
    def __init__(self):
        self.stopped = False

    def respond(self, sense):
        distance = sense["range_m"]
        blocked = distance is not None and distance <= (.45 if self.stopped else .35)
        angles = REST.copy() if blocked else gait(sense["t_s"])
        left, right = sense["mic_rel"]
        angles[-1] = max(-30, min(30, 240 * (left - right)))
        say = "Obstáculo delante. Detengo la marcha." if blocked and not self.stopped else ""
        self.stopped = blocked
        return {"v": 1, "type": "cmd", "ack": sense["seq"], "deg": angles, "led": blocked, "say": say}


def main():
    import serial
    parser = argparse.ArgumentParser(description="Controlador de la planta virtual SERAPH desde una Raspberry Pi.")
    parser.add_argument("--port", required=True, help="Extremo serie de la Pi conectado al PC")
    args = parser.parse_args()
    controller = ReferenceController()
    with serial.Serial(args.port, 115200, timeout=.5, write_timeout=.5) as device:
        last_traffic = 0.0
        while True:
            if time.monotonic() - last_traffic >= .5:
                device.write(b'{"v":1,"type":"hello"}\n')
                last_traffic = time.monotonic()
            line = device.read_until(b"\n", 1024)
            if not line.endswith(b"\n"):
                continue
            try:
                sense = json.loads(line)
                if not isinstance(sense, dict) or sense.get("v") != 1 or sense.get("type") != "sense":
                    continue
                packet = controller.respond(sense)
            except (TypeError, ValueError, KeyError):
                continue
            device.write((json.dumps(packet, separators=(",", ":")) + "\n").encode("ascii"))
            last_traffic = time.monotonic()


if __name__ == "__main__":
    main()
