import base64
import io
import json
import threading
import time
import unittest

from PIL import Image

from app.hil.bench import Bench, SerialLink, decode_command
from app.hil.controller import REST, ReferenceController
from app.hil.physics import CameraPair, Plant


class Wire:
    """Extremos del enlace en memoria, sin presentarse como un COM físico."""
    def __init__(self):
        self.rx = bytearray()
        self.last = None

    @property
    def in_waiting(self):
        return len(self.rx)

    def read(self, n):
        data = bytes(self.rx[:n])
        del self.rx[:n]
        return data

    def write(self, line):
        self.last = json.loads(line)
        return len(line)

    def feed(self, item):
        self.rx.extend(json.dumps(item).encode() + b"\n")


class HilTests(unittest.TestCase):
    def test_walk_senses_obstacle_and_stops(self):
        plant = Plant()
        controller = ReferenceController()
        spoken = []
        for i in range(3200):
            if i % 8 == 0:
                msg = controller.respond({"seq": i, **plant.sensors()})
                plant.command(decode_command(msg)[1])
                if msg["say"]:
                    spoken.append(msg["say"])
            plant.step()
        self.assertGreater(plant.snapshot()["position_m"][0], .45)
        self.assertGreater(plant.snapshot()["position_m"][2], .15)
        self.assertLess(plant.sensors()["range_m"], .45)
        self.assertTrue(controller.stopped)
        self.assertTrue(spoken)
        self.assertGreater(plant.work_j, 0)

    def test_camera_pair_is_rendered_and_sensor_thumbnail_decodes(self):
        plant, pair = Plant(), CameraPair()
        try:
            views, thumb = pair.render(plant.data.qpos, False)
            self.assertEqual(len(base64.b64decode(thumb)), 48)
            self.assertNotEqual(views["scene"], views["eye"])
            for jpeg in views.values():
                img = Image.open(io.BytesIO(base64.b64decode(jpeg)))
                self.assertEqual((img.format, img.size), ("JPEG", (320, 192)))
            plant.data.qpos[0] += .25
            moved, _ = pair.render(plant.data.qpos, True)
            self.assertNotEqual(views["eye"], moved["eye"])
        finally:
            pair.close()

    def test_handshake_bounds_and_expiry(self):
        port = Wire()
        link = SerialLink(port)
        link.send({"seq": 1}, 0)
        self.assertIsNone(port.last)
        port.feed({"v": 1, "type": "hello"})
        link.poll(0)
        link.send({"seq": 2}, .04)
        cmd = {"v": 1, "type": "cmd", "ack": 2, "deg": REST}
        port.rx.extend(b"x" * 1400 + b"\n")
        port.feed(dict(cmd, deg=[float("nan")] + REST[1:]))
        port.feed(cmd)
        self.assertEqual(link.poll(.05)[0], REST)
        self.assertEqual(link.invalid, 2)
        port.feed(cmd)
        self.assertIsNone(link.poll(.06))
        link.send({"seq": 3}, .08)
        port.feed(dict(cmd, ack=3))
        self.assertIsNone(link.poll(.5))

    def test_control_loss_returns_to_rest_and_stale_measurements_clear(self):
        bench, plant, port = Bench(), Plant(), Wire()
        link = SerialLink(port)
        port.feed({"type": "hello", "v": 1})
        runner = threading.Thread(target=bench._loop, args=(plant, link))
        runner.start()
        def wait_for(check):
            until = time.monotonic() + 4
            while time.monotonic() < until:
                if bench.latest and check(bench.latest[0]):
                    return
                time.sleep(.005)
            self.fail("No se observó la transición esperada")
        try:
            wait_for(lambda s: port.last is not None)
            neck = REST[:-1] + [30]
            port.feed({"type": "cmd", "v": 1, "ack": port.last["seq"], "deg": neck, "measured": {"adc_v": 1.4}})
            wait_for(lambda s: s["command_deg"][-1] == 30 and s["measured"] == {"adc_v": 1.4})
            wait_for(lambda s: s["command_deg"] == REST and not s["measured"])
        finally:
            bench.stop.set()
            runner.join()
