"""Regresión Commit 4 — Simulación canónica, instancia 3D compartida y layout responsive.

Verifica:
1. `Simulación` (`sim`) es el destino canónico para 2D, 3D, geometrías y sistemas dinámicos.
2. `Cálculo → Simulación 3D` y `Simulación` comparten la MISMA instancia 3D (`attachTo`/`detachFrom`,
   sin destruir ni duplicar contextos WebGL al cambiar de pestaña).
3. Reglas CSS responsive presentes para escritorio (1366×768: gráfico y controles en paralelo),
   tablet (768×768) y móvil (360×640: gráfico acotado, controles esenciales visibles y
   desplazamiento local en controles secundarios).
4. Validación sintáctica de todos los módulos JS modificados (`node --check`).
"""
from __future__ import annotations

import subprocess
import unittest
from pathlib import Path

from fastapi.testclient import TestClient

from app.main import app

ROOT = Path(__file__).resolve().parent.parent


class TestResponsiveSimulationCanonical(unittest.TestCase):
    def test_01_js_syntax_clean(self) -> None:
        for rel in ("app/static/app.js", "app/static/lab.js", "app/static/sim3d_stage.js", "app/static/calculus_ui.js"):
            p = ROOT / rel
            proc = subprocess.run(["node", "--check", str(p)], capture_output=True, text=True, timeout=15, check=False)
            self.assertEqual(proc.returncode, 0, f"Syntax error in {rel}:\n{proc.stderr}")

    def test_02_canonical_simulation_destination_and_shared_3d_instance(self) -> None:
        app_js = (ROOT / "app" / "static" / "app.js").read_text(encoding="utf-8")
        lab_js = (ROOT / "app" / "static" / "lab.js").read_text(encoding="utf-8")
        stage_js = (ROOT / "app" / "static" / "sim3d_stage.js").read_text(encoding="utf-8")
        calc_js = (ROOT / "app" / "static" / "calculus_ui.js").read_text(encoding="utf-8")

        # Destino canónico = Simulación (`sim`)
        self.assertIn('openUnified3D(targetView = "sim"', lab_js)
        self.assertIn('? "sim3d" : "sim"', app_js)

        # Instancia 3D única compartida vía getOrAttachSharedSim3D + attachTo/detachFrom
        self.assertIn("function getOrAttachSharedSim3D(", app_js)
        self.assertIn("sharedSim3DStageCtrl.attachTo(slot", app_js)
        self.assertIn("function attachTo(nextContainer", stage_js)
        self.assertIn("function detachFrom(ownerContainer)", stage_js)
        self.assertIn("getInstanceId: () => instanceId", stage_js)
        self.assertIn("root.dataset.instanceId = instanceId", stage_js)

        # Ni lab.js ni calculus_ui.js destruyen la instancia 3D compartida al cambiar de pestaña
        self.assertNotIn("unifiedSimStageCtrl.destroy()", lab_js)
        self.assertNotIn("sim3DCtrl?.destroy?.()", calc_js)
        self.assertIn("detachUnifiedSimStage()", lab_js)
        self.assertIn("sim3DCtrl?.detachFrom?.(sim3DSlot)", calc_js)

    def test_03_responsive_css_breakpoints_and_local_scroll(self) -> None:
        css = (ROOT / "app" / "static" / "style.css").read_text(encoding="utf-8")
        self.assertIn(".sim3d-essential-bar", css)
        self.assertIn(".sim3d-secondary-scroll", css)
        self.assertIn(".lab-sim-split", css)
        self.assertIn("@media (max-width: 900px)", css)
        self.assertIn("@media (max-width: 560px)", css)
        self.assertIn("overflow-y:auto", css)
        self.assertIn("clamp(165px, 31dvh, 205px)", css)
        self.assertIn(".sim3d-gen-row", css)

    def test_04_rest_api_serves_2d_3d_and_dynamical_systems(self) -> None:
        with TestClient(app, base_url="http://127.0.0.1:8765") as client:
            r3d = client.post("/api/sci3d/build", json={"prompt": "Simula tres cuerpos gravitacionales en 3D"})
            self.assertEqual(r3d.status_code, 200, r3d.text)
            self.assertTrue(r3d.json()["scene"]["timeline"]["enabled"])

            r2d = client.post("/api/simulations", json={"topic": "oscilador armonico amortiguado"})
            self.assertEqual(r2d.status_code, 200, r2d.text)
            self.assertTrue(bool(r2d.json().get("simulation") or r2d.json().get("id")))


if __name__ == "__main__":
    unittest.main()
