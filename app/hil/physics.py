"""Planta de banco con dinámica de contacto y sensores MuJoCo en unidades SI."""
import base64
import io
from pathlib import Path

import mujoco
import numpy as np
from PIL import Image
from .controller import REST


SCENE = Path(__file__).with_name("quadruped.xml")
LEGS = ("fl", "fr", "rl", "rr")
JOINTS = [f"{leg}_{part}" for leg in LEGS for part in ("hip", "knee")] + ["neck"]
LIMITS = [(-75, 55), (0, 120)] * 4 + [(-60, 60)]


class Plant:
    def __init__(self):
        self.model = mujoco.MjModel.from_xml_path(str(SCENE))
        self.data = mujoco.MjData(self.model)
        self.qpos_ids = [self.model.joint(j).qposadr[0] for j in JOINTS]
        self.dof_ids = [self.model.joint(j).dofadr[0] for j in JOINTS]
        self.data.qpos[self.qpos_ids] = np.deg2rad(REST)
        self.command(REST)
        mujoco.mj_forward(self.model, self.data)
        self.work_j = 0.0

    def command(self, degrees):
        self.data.ctrl[:] = np.deg2rad(degrees)

    def step(self):
        mujoco.mj_step(self.model, self.data)
        # Integral de potencia mecánica positiva por eje. No es consumo eléctrico.
        self.work_j += np.maximum(self.data.actuator_force * self.data.actuator_velocity, 0).sum() * self.model.opt.timestep

    def sensors(self):
        d = self.data
        distance = float(d.sensor("range").data[0])
        head = d.body("head")
        source = d.geom("beacon").xpos
        ear_offset = head.xmat.reshape(3, 3)[:, 1] * .05
        # Amplitudes relativas de una fuente puntual ideal en ambos oídos.
        levels = []
        for sign in (1, -1):
            displacement = source - (head.xpos + sign * ear_offset)
            distance_squared = float(displacement @ displacement)
            levels.append(round(1 / (1 + distance_squared), 4))
        return {
            "t_s": round(d.time, 4),
            "range_m": None if distance < 0 else round(distance, 4),
            "gyro_rad_s": d.sensor("gyro").data.round(4).tolist(),
            "accel_m_s2": d.sensor("accel").data.round(4).tolist(),
            "mic_rel": levels,
        }

    def snapshot(self):
        d = self.data
        return {
            "position_m": d.qpos[:3].round(4).tolist(),
            "angle_deg": np.rad2deg(d.qpos[self.qpos_ids]).round(2).tolist(),
            "speed_rad_s": d.qvel[self.dof_ids].round(3).tolist(),
            "accel_rad_s2": d.qacc[self.dof_ids].round(2).tolist(),
            "torque_nm": d.actuator_force.round(3).tolist(),
            "mechanical_work_j": round(self.work_j, 4),
            "contacts": d.ncon,
        }


class CameraPair:
    """Contexto GL exclusivamente del hilo de render, separado del reloj de física."""
    def __init__(self):
        self.model = mujoco.MjModel.from_xml_path(str(SCENE))
        self.data = mujoco.MjData(self.model)
        self.renderer = mujoco.Renderer(self.model, height=192, width=320)

    def render(self, qpos, led):
        self.data.qpos[:] = qpos
        self.model.geom("lamp").rgba[:] = (0.15, 1, .8, 1) if led else (.14, .25, .27, 1)
        mujoco.mj_forward(self.model, self.data)
        views = {}
        for name in ("scene", "eye"):
            self.renderer.update_scene(self.data, camera=name)
            img = Image.fromarray(self.renderer.render())
            if name == "eye":
                thumbnail = img.convert("L").resize((8, 6), Image.Resampling.BOX).tobytes()
            output = io.BytesIO()
            img.save(output, format="JPEG", quality=70)
            views[name] = base64.b64encode(output.getvalue()).decode("ascii")
        return views, base64.b64encode(thumbnail).decode("ascii")

    def close(self):
        self.renderer.close()
