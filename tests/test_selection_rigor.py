"""Regresión Commit 1 — Selección y rigor científico desde entrada real (texto/voz/REST/sandbox).

Verifica:
1. Clasificación previa obligatoria (sistema físico, observable, dimensiones, evolución).
2. Aceptación de plantilla SOLO cuando cubre el 100% de la solicitud (ej. esfera pura sí;
   esfera caliente con campo de temperatura NO).
3. Distinción estricta para «excitación del campo de Higgs»:
   - Gráfica estática del potencial V(φ₁, φ₂) (permitida si se pide explícitamente el potencial).
   - Excitación / evolución del campo sin ecuación/IC -> pregunta aclaratoria, jamás sustituye por sombrero mexicano estático.
   - Trayectoria de partícula/bolita en el potencial -> exige autorización explícita para analogía clásica;
     una vez autorizada, la construye marcando explícitamente `classification='pedagogical_analogy'`.
4. Recorrido end-to-end por la entrada real de voz/texto (`fast_command_router` + `Session._handle_fast_command`
   + REST `/api/sci3d/build`), además de ejecución real en sandbox aislado de la evolución 1+1D del campo de Higgs.
"""
from __future__ import annotations

import asyncio
import unittest
from types import SimpleNamespace
from unittest.mock import AsyncMock

from fastapi.testclient import TestClient

from app.cognitive.fast_router import fast_command_router
from app.cognitive.scientific_runtime import scientific_runtime
from app.cognitive.scientific_scene import (
    ScientificSceneSessionStore,
    UnresolvedScientificSceneError,
    build_scene_from_prompt,
    build_scene_from_prompt_async,
    classify_scientific_request,
)
from app.main import app


class _DummySession:
    """Ejecuta la lógica real de `Session._execute_fast_command` sin red/audio real."""

    def __init__(self) -> None:
        from app.session import Session

        self._impl = Session.__new__(Session)
        self._impl.privacy_local_only = True
        self._impl._sci3d_store = ScientificSceneSessionStore()
        self._impl.math_studio_scene = None
        self._impl.turn = "sel-rigor-1"
        self._impl.started = 0.0
        self._impl.sent_messages: list[tuple[str, dict]] = []
        self._impl.spoken_replies: list[str] = []

        async def fake_send(kind: str, **payload):
            self._impl.sent_messages.append((kind, payload))

        async def fake_send_ui_ack(payload: dict, *, timeout_s: float = 1.8):
            self._impl.sent_messages.append(("ui_command_ack", payload))
            return True, 5.0, "ok"

        async def fake_emit_reply(text: str, *, speak: bool = False, **_kw):
            self._impl.spoken_replies.append(text)

        self._impl.send = fake_send
        self._impl.send_ui_with_ack = fake_send_ui_ack
        self._impl.emit_system_notice = AsyncMock()
        self._impl.emit_state = AsyncMock()
        self._impl._wait_scene_visible = AsyncMock(return_value=(True, 4.0, {"stage": "SCENE_VISIBLE"}))
        self._impl._run_synced_narration = AsyncMock()
        self._impl._schedule_pending_chronos_announcement = lambda: None
        self._impl.profile = SimpleNamespace(recent_history=lambda *a, **k: [])
        self._impl.conference = SimpleNamespace(enabled=False, silent_work=False, silent_listening=False, snapshot=lambda: {})
        self._impl._audio_output_muted = False
        self._impl.active_simulation = None
        self._impl.active_scientific_topic = ""
        self._impl.socket = None
        self._impl.app_state = None
        self._impl.job = None
        self._impl._client_speaking = False
        self._impl._pending_chronos_announcement = None

    async def run_text(self, text: str) -> dict:
        self._impl.sent_messages.clear()
        cmd = fast_command_router.route(text)
        assert cmd is not None, f"FastCommandRouter no enrutó: {text!r}"
        ok = await self._impl.execute_fast_command(cmd, text, speak=False, marks={})
        subtitles = [p.get("text", "") for k, p in self._impl.sent_messages if k == "subtitle"]
        ui_loads = [p for k, p in self._impl.sent_messages if k == "ui_command_ack" and p.get("action") == "sci3d_load"]
        return {"ok": ok, "cmd": cmd, "subtitles": subtitles, "ui_loads": ui_loads, "active_scene": self._impl._sci3d_store.active_payload}


class TestSelectionRigor(unittest.TestCase):
    def test_01_template_only_accepted_when_covering_full_request(self) -> None:
        # Plantilla pura cubre 100% de "esfera de radio 3"
        a_sphere = classify_scientific_request("Genera una esfera de radio 3")
        self.assertEqual(a_sphere["physical_system"], "geometric_surface")
        self.assertEqual(a_sphere["observable"], "static_geometry")
        self.assertFalse(a_sphere["evolution_requested"])
        self.assertTrue(a_sphere["template_covers_full_request"])
        self.assertEqual(a_sphere["selected_route"], "template")
        scene_s = build_scene_from_prompt("Genera una esfera de radio 3")
        self.assertEqual(scene_s["geometries"][0]["id"], "sphere_0")

        # Esfera caliente con campo de temperatura -> NO debe aceptar plantilla de esfera simple
        a_temp = classify_scientific_request("Simula el campo de temperatura estacionario alrededor de una esfera caliente")
        self.assertEqual(a_temp["physical_system"], "thermal_field")
        self.assertEqual(a_temp["observable"], "temperature_field")
        self.assertFalse(a_temp["template_covers_full_request"])
        self.assertEqual(a_temp["selected_route"], "python_runtime")
        with self.assertRaises(UnresolvedScientificSceneError) as ctx:
            build_scene_from_prompt("Simula el campo de temperatura estacionario alrededor de una esfera caliente")
        self.assertEqual(ctx.exception.reason, "requires_python_runtime")

    def test_02_higgs_disambiguation_evolution_vs_potential_vs_particle_analogy(self) -> None:
        # 1) Excitación del campo de Higgs sin ecuación/IC -> pregunta aclaratoria (NUNCA sombrero mexicano silencioso)
        a_exc = classify_scientific_request("Simula una excitación del campo de Higgs")
        self.assertEqual(a_exc["physical_system"], "higgs_field")
        self.assertEqual(a_exc["observable"], "field_evolution")
        self.assertTrue(a_exc["evolution_requested"])
        self.assertEqual(a_exc["selected_route"], "clarify")
        with self.assertRaises(UnresolvedScientificSceneError) as ctx_exc:
            asyncio.run(build_scene_from_prompt_async("Simula una excitación del campo de Higgs", use_ai=False))
        self.assertEqual(ctx_exc.exception.reason, "needs_clarification")
        self.assertIn("Klein–Gordon", str(ctx_exc.exception))

        # 2) Gráfica explícita del potencial de Higgs -> permitida como gráfica en espacio de campos
        a_pot = classify_scientific_request("Muestra la gráfica del potencial de Higgs")
        self.assertEqual(a_pot["observable"], "potential_graph")
        self.assertEqual(a_pot["dimensions"], "field_space_2d")
        self.assertTrue(a_pot["template_covers_full_request"])
        scene_pot = build_scene_from_prompt("Muestra la gráfica del potencial de Higgs")
        self.assertIn("Potencial escalar de Higgs", scene_pot["title"])

        # 3) Trayectoria de partícula/bolita en el potencial de Higgs -> exige autorización explícita de analogía
        a_part = classify_scientific_request("Simula una partícula rodando en el potencial de Higgs")
        self.assertEqual(a_part["observable"], "particle_trajectory")
        self.assertEqual(a_part["selected_route"], "authorize_analogy")
        with self.assertRaises(UnresolvedScientificSceneError) as ctx_an:
            asyncio.run(build_scene_from_prompt_async("Simula una partícula rodando en el potencial de Higgs", use_ai=False))
        self.assertEqual(ctx_an.exception.reason, "analogy_authorization_required")
        self.assertIn("autorizo la analogía clásica", str(ctx_an.exception))

        # 4) Una vez autorizada la analogía -> se construye con etiqueta explícita `pedagogical_analogy`
        scene_auth = build_scene_from_prompt("Autorizo la analogía clásica: muestra la trayectoria de una partícula en el potencial de Higgs")
        self.assertEqual(scene_auth["classification"], "pedagogical_analogy")
        self.assertEqual(scene_auth["epistemic_status"], "provisional_model")
        self.assertTrue(any(g["kind"] == "particles" for g in scene_auth["geometries"]))

    def test_03_real_entry_points_fast_router_and_rest_api(self) -> None:
        # Recorrido real por FastCommandRouter + Session.execute_fast_command (entrada de voz/texto)
        sess = _DummySession()

        # 1) Primero cargamos una esfera válida para comprobar que no se sobrescribe si falta información
        r0 = asyncio.run(sess.run_text("Genera una esfera de radio 2"))
        self.assertEqual(len(r0["ui_loads"]), 1)
        prev_scene_id = r0["active_scene"]["scene_id"]

        # 2) Excitación del campo de Higgs -> pide aclaración y NO sobrescribe la escena previa
        r1 = asyncio.run(sess.run_text("Simula una excitación del campo de Higgs"))
        self.assertEqual(len(r1["ui_loads"]), 0)
        self.assertTrue(any("Klein–Gordon" in s for s in r1["subtitles"]), r1["subtitles"])
        self.assertEqual(r1["active_scene"]["scene_id"], prev_scene_id)

        # 3) Bolita/partícula rodando en sombrero mexicano -> exige autorización explícita y NO sobrescribe
        r2 = asyncio.run(sess.run_text("Muestra una bolita rodando en el sombrero mexicano"))
        self.assertEqual(len(r2["ui_loads"]), 0)
        self.assertTrue(any("autorizo la analogía clásica" in s for s in r2["subtitles"]), r2["subtitles"])
        self.assertEqual(r2["active_scene"]["scene_id"], prev_scene_id)

        # 4) Gráfica explícita del potencial de Higgs -> construye y despacha sci3d_load
        r3 = asyncio.run(sess.run_text("Muestra la gráfica del potencial de Higgs"))
        self.assertEqual(len(r3["ui_loads"]), 1)
        self.assertEqual(r3["active_scene"]["request_analysis"]["observable"], "potential_graph")

        # 5) Analogía clásica autorizada -> construye con classification='pedagogical_analogy'
        r4 = asyncio.run(sess.run_text("Autorizo la analogía clásica: simula una partícula rodando en el potencial de Higgs"))
        self.assertEqual(len(r4["ui_loads"]), 1)
        self.assertEqual(r4["active_scene"]["classification"], "pedagogical_analogy")

        # Recorrido real por el endpoint REST `/api/sci3d/build`
        with TestClient(app, base_url="http://127.0.0.1:8765") as client:
            r_exc = client.post("/api/sci3d/build", json={"prompt": "Simula una excitación del campo de Higgs"})
            self.assertEqual(r_exc.status_code, 422)
            self.assertIn("Klein–Gordon", r_exc.json()["detail"])

            r_an = client.post("/api/sci3d/build", json={"prompt": "Simula una partícula rodando en el potencial de Higgs"})
            self.assertEqual(r_an.status_code, 422)
            self.assertIn("autorizo la analogía clásica", r_an.json()["detail"])

            r_pot = client.post("/api/sci3d/build", json={"prompt": "Muestra la gráfica del potencial de Higgs"})
            self.assertEqual(r_pot.status_code, 200)
            self.assertEqual(r_pot.json()["scene"]["request_analysis"]["observable"], "potential_graph")

            r_auth = client.post(
                "/api/sci3d/build",
                json={"prompt": "Autorizo la analogía clásica para ver la trayectoria de una partícula sobre el potencial de Higgs"},
            )
            self.assertEqual(r_auth.status_code, 200)
            self.assertEqual(r_auth.json()["scene"]["classification"], "pedagogical_analogy")

    def test_04_sandbox_higgs_classical_field_evolution_1_plus_1d(self) -> None:
        """Evolución real en sandbox OS aislado de un campo escalar complejo 1+1D con potencial de Higgs."""
        higgs_pde_code = """
import numpy as np

mu = float(INPUTS.get("mu", 1.2))
lam = float(INPUTS.get("lam", 0.35))
amp = float(INPUTS.get("amp", 0.35))
v_vev = np.sqrt((mu * mu) / (2.0 * lam))

nx = 48
xs = np.linspace(-6.0, 6.0, nx)
dx = xs[1] - xs[0]
dt = 0.04
# Modo radial excitado sobre el vacío v_vev: φ(x,0) = v + amp * exp(-x^2)
phi = v_vev + amp * np.exp(-xs * xs)
pi_f = np.zeros_like(phi)

frames = []
for step in range(45):
    if step % 2 == 0:
        # Representación 3D: curva espacial (x, Re(φ)-v, t_vis=0)
        pts = np.stack([xs * 0.45, (phi - v_vev) * 2.4, np.zeros_like(xs)], axis=-1).reshape(-1)
        frames.append({"t": round(step * dt, 3), "positions": np.round(pts, 4).tolist()})
    # Leapfrog para Klein-Gordon no lineal: ∂²φ/∂t² = ∂²φ/∂x² + μ²φ - 2λφ³
    lap = (np.roll(phi, -1) - 2.0 * phi + np.roll(phi, 1)) / (dx * dx)
    lap[0] = lap[-1] = 0.0
    acc = lap + (mu * mu) * phi - 2.0 * lam * (phi ** 3)
    pi_f = pi_f + dt * acc
    phi = phi + dt * pi_f

verts0 = np.stack([xs * 0.45, (v_vev + amp * np.exp(-xs * xs) - v_vev) * 2.4, np.zeros_like(xs)], axis=-1).reshape(-1)
RESULT = {
    "title": "Evolución clásica 1+1D del modo radial del campo de Higgs (Klein–Gordon no lineal)",
    "representation_type": "scalar_field",
    "classification": "physical_simulation",
    "epistemic_status": "established_physics",
    "assumptions": ["Evolución clásica 1+1D de Klein–Gordon no lineal alrededor del vacío v = μ/√(2λ)."],
    "parameters": {"mu": {"value": mu, "min": 0.5, "max": 2.5, "step": 0.1, "label": "μ"}, "amp": {"value": amp, "min": 0.05, "max": 0.8, "step": 0.05, "label": "Amplitud"}},
    "geometries": [{"id": "higgs_radial_wave", "kind": "line", "name": "Modo radial h(x,t)", "vertices": np.round(verts0, 4).tolist(), "color": "#38bdf8", "frames": frames}],
    "diagnostics": {"v_vev": round(float(v_vev), 4), "frames": len(frames), "finite_ok": bool(np.all(np.isfinite(phi)))},
}
"""
        res = asyncio.run(
            scientific_runtime.execute_code_to_scene(
                higgs_pde_code,
                prompt="Evolución clásica 1+1D del campo de Higgs con ecuación de Klein-Gordon y perturbación inicial gaussiana",
            )
        )
        self.assertTrue(res["ok"], res)
        self.assertTrue(res["scene"]["diagnostics"]["finite_ok"])
        self.assertGreaterEqual(res["scene"]["diagnostics"]["frames"], 20)


if __name__ == "__main__":
    unittest.main()
