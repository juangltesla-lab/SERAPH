"""Regresión Commit 5 — Detección de dos manos en ambos detectores, zoom/paneo, pérdida/recuperación sin saltos y HUD.

Verifica por las entradas reales (`gesture_worker.js`, `gesture_controller.js`, `gesture_manager.js`, `sim3d_stage.js`):
1. `numHands: 2` configurado explícitamente en AMBOS detectores (Web Worker y respaldo en hilo principal).
2. Rotación 360° con 1 mano conservada sin degradación.
3. Zoom y paneo con 2 manos, transición 1→2 manos, pérdida de una mano (2→1), recuperación (1→2)
   y pérdida total (2→0→1) con CERO saltos (`dYaw=dPitch=dRoll=dZoom=panDx=panDy=0` en el frame de transición).
4. Indicador de gestos disponibles (`detectedHandsCount`, `availableGestures`, `availableGestureLabel`)
   actualizado dinámicamente según las manos efectivamente detectadas (0, 1 o 2).
"""
from __future__ import annotations

import json
import subprocess
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


class TestDualHandGestures(unittest.TestCase):
    def test_01_both_detectors_configure_numHands_2_and_valid_syntax(self) -> None:
        worker_src = (ROOT / "app" / "static" / "gesture_worker.js").read_text(encoding="utf-8")
        ctrl_src = (ROOT / "app" / "static" / "gesture_controller.js").read_text(encoding="utf-8")

        self.assertIn("numHands: 2", worker_src)
        self.assertNotIn("numHands: 1", worker_src)
        self.assertIn("numHands: 2", ctrl_src)
        self.assertNotIn("numHands: 1", ctrl_src)

        for rel in ("app/static/gesture_worker.js", "app/static/gesture_controller.js", "app/static/gesture_manager.js", "app/static/sim3d_stage.js"):
            proc = subprocess.run(["node", "--check", str(ROOT / rel)], capture_output=True, text=True, timeout=15, check=False)
            self.assertEqual(proc.returncode, 0, f"Syntax error in {rel}:\n{proc.stderr}")

    def test_02_one_hand_rotation_two_hand_zoom_pan_loss_recovery_zero_jump_and_hud_labels(self) -> None:
        js = r"""
globalThis.document = {
  createElement: () => ({ getContext: () => ({ drawImage(){} }), width: 0, height: 0 }),
  addEventListener(){}, removeEventListener(){}, hidden: false,
};
const { createGestureController } = await import('./app/static/gesture_controller.js');
const { createGestureInteractionManager, GESTURE_EVENTS } = await import('./app/static/gesture_manager.js');

function makeHand(cx, cy, pinchGap, scale = 0.22) {
  const lm = Array.from({ length: 21 }, () => ({ x: cx, y: cy + 0.05, z: 0 }));
  lm[0] = { x: cx, y: cy + scale, z: 0 };
  lm[9] = { x: cx, y: cy, z: 0 };
  lm[4] = { x: cx - pinchGap * 0.5, y: cy - 0.06, z: 0 };
  lm[8] = { x: cx + pinchGap * 0.5, y: cy - 0.06, z: 0 };
  lm[5] = { x: cx - 0.04, y: cy, z: 0 };
  lm[13] = { x: cx + 0.04, y: cy, z: 0 };
  lm[17] = { x: cx + 0.08, y: cy + 0.02, z: 0 };
  return lm;
}

let mgr = null;
const events = [];
const ctrl = createGestureController({
  cameraControl: { isActive: () => true },
  onRotate: (d) => mgr.handleDragDelta(d),
  onTwoHandZoom: (e) => mgr.handleTwoHandZoom(e),
  onTwoHandPan: (e) => mgr.handleTwoHandPan(e),
  onStateChange: (s) => mgr?.handleControllerState?.(s),
});
mgr = createGestureInteractionManager({ gestureController: ctrl });
mgr.registerAdapter('sim', {
  label: 'Simulación 3D',
  is3DEngine: true,
  primaryDrag: 'rotate',
  handleEvent(ev) { events.push(ev); return { handled: true }; },
});

await mgr.setUniversalEnabled(true, { openCameraIfNeeded: false });
mgr.setActiveTarget({ moduleId: 'sim' });
ctrl.configure({ manipulationEnabled: true });

let ts = 1000;

// 0 manos -> HUD indica 0 manos y sin gestos activos
ctrl.processLandmarks(null, ts += 66, null, 0, []);
const s0 = mgr.getStatus();
if (s0.detectedHandsCount !== 0 || s0.availableGestures.length !== 0 || !s0.availableGestureLabel.includes('0 manos')) {
  throw new Error('Bad 0-hand state: ' + JSON.stringify(s0));
}

// 1 mano -> HUD muestra rotación 360° disponible; pinza + arrastre rota sin salto inicial
const h1Grab = ctrl.processLandmarks(makeHand(0.5, 0.5, 0.025), ts += 66, 'Right', 0.95, [makeHand(0.5, 0.5, 0.025)]);
if (h1Grab.dYaw !== 0 || h1Grab.dPitch !== 0) throw new Error('Jump on 1-hand grab');
const s1 = mgr.getStatus();
if (s1.detectedHandsCount !== 1 || !s1.availableGestures.includes('rotate_360') || !s1.availableGestureLabel.includes('1 mano')) {
  throw new Error('Bad 1-hand HUD: ' + JSON.stringify(s1));
}
for (let i = 1; i <= 5; i++) {
  const h = makeHand(0.5 - i * 0.025, 0.5 - i * 0.01, 0.025);
  ctrl.processLandmarks(h, ts += 66, 'Right', 0.95, [h]);
}
const rotCount = events.filter((e) => e.type === GESTURE_EVENTS.ROTATE).length;
if (rotCount < 3) throw new Error('Expected 1-hand rotation events, got ' + rotCount);

// Transición 1→2 manos -> primer frame bimanual con CERO salto
const hL0 = makeHand(0.32, 0.50, 0.025);
const hR0 = makeHand(0.62, 0.50, 0.025);
const enter2 = ctrl.processLandmarks(hL0, ts += 66, 'Left', 0.95, [hL0, hR0]);
if (enter2.dZoom !== 0 || enter2.panDx !== 0 || enter2.panDy !== 0 || enter2.dYaw !== 0 || enter2.dPitch !== 0) {
  throw new Error('Jump on 1->2 transition: ' + JSON.stringify(enter2));
}
const s2 = mgr.getStatus();
if (s2.detectedHandsCount !== 2 || !s2.availableGestures.includes('zoom') || !s2.availableGestures.includes('pan') || !s2.availableGestureLabel.includes('2 manos')) {
  throw new Error('Bad 2-hand HUD: ' + JSON.stringify(s2));
}

// Zoom + Paneo bimanual sostenido
for (let i = 1; i <= 5; i++) {
  const spread = 0.30 + i * 0.04;
  const shiftX = i * 0.025;
  const shiftY = i * 0.015;
  const hL = makeHand(0.47 - spread * 0.5 + shiftX, 0.50 + shiftY, 0.025);
  const hR = makeHand(0.47 + spread * 0.5 + shiftX, 0.50 + shiftY, 0.025);
  ctrl.processLandmarks(hL, ts += 66, 'Left', 0.95, [hL, hR]);
}
const zoomCount1 = events.filter((e) => e.type === GESTURE_EVENTS.ZOOM).length;
const panCount1 = events.filter((e) => e.type === GESTURE_EVENTS.PAN).length;
if (zoomCount1 < 3 || panCount1 < 3) {
  throw new Error(`Expected zoom & pan events, got zoom=${zoomCount1} pan=${panCount1}`);
}

// PÉRDIDA DE UNA MANO en pleno zoom/paneo (2→1 manos con pinza aún cerrada en distinta posición) -> CERO salto
const hRemain = makeHand(0.75, 0.25, 0.025);
const dropTo1 = ctrl.processLandmarks(hRemain, ts += 66, 'Right', 0.94, [hRemain]);
if (
  dropTo1.dYaw !== 0 || dropTo1.dPitch !== 0 || dropTo1.dRoll !== 0 ||
  dropTo1.dZoom !== 0 || dropTo1.panDx !== 0 || dropTo1.panDy !== 0 ||
  !dropTo1.hadJumpGuard
) {
  throw new Error('Jump on 2->1 hand loss: ' + JSON.stringify(dropTo1));
}
const sBack1 = mgr.getStatus();
if (sBack1.detectedHandsCount !== 1 || !sBack1.availableGestureLabel.includes('1 mano')) {
  throw new Error('HUD did not revert cleanly to 1 hand: ' + JSON.stringify(sBack1));
}

// RECUPERACIÓN DE LA SEGUNDA MANO (1→2 manos en nuevas coordenadas) -> CERO salto en frame de re-adquisición y luego retoma zoom/paneo
const hLRec0 = makeHand(0.25, 0.45, 0.025);
const hRRec0 = makeHand(0.70, 0.45, 0.025);
const rec2 = ctrl.processLandmarks(hLRec0, ts += 66, 'Left', 0.95, [hLRec0, hRRec0]);
if (rec2.dZoom !== 0 || rec2.panDx !== 0 || rec2.panDy !== 0 || rec2.dYaw !== 0 || rec2.dPitch !== 0) {
  throw new Error('Jump on 1->2 hand recovery: ' + JSON.stringify(rec2));
}
for (let i = 1; i <= 3; i++) {
  const hL = makeHand(0.25 - i * 0.02, 0.45 - i * 0.015, 0.025);
  const hR = makeHand(0.70 + i * 0.02, 0.45 - i * 0.015, 0.025);
  ctrl.processLandmarks(hL, ts += 66, 'Left', 0.95, [hL, hR]);
}
const zoomCount2 = events.filter((e) => e.type === GESTURE_EVENTS.ZOOM).length;
if (zoomCount2 <= zoomCount1) throw new Error('Zoom did not resume cleanly after 2nd hand recovery');

// Pérdida total (2→0→1) -> CERO salto
ctrl.processLandmarks(null, ts += 66, null, 0, []);
const reacqAfterZero = ctrl.processLandmarks(makeHand(0.82, 0.20, 0.025), ts += 66, 'Right', 0.94, [makeHand(0.82, 0.20, 0.025)]);
if (reacqAfterZero.dYaw !== 0 || reacqAfterZero.dPitch !== 0 || reacqAfterZero.dZoom !== 0) {
  throw new Error('Jump after 2->0->1 recovery: ' + JSON.stringify(reacqAfterZero));
}

console.log(JSON.stringify({ ok: true, rotCount, zoomCount: zoomCount2, panCount: panCount1, s0: s0.availableGestureLabel, s1: s1.availableGestureLabel, s2: s2.availableGestureLabel }));
ctrl.destroy();
process.exit(0);
"""
        proc = subprocess.run(
            ["node", "--input-type=module", "-e", js],
            cwd=str(ROOT),
            capture_output=True,
            text=True,
            timeout=25,
            check=False,
        )
        self.assertEqual(proc.returncode, 0, f"STDOUT: {proc.stdout}\nSTDERR: {proc.stderr}")
        out = json.loads(proc.stdout.strip().splitlines()[-1])
        self.assertTrue(out["ok"])

    def test_03_hud_badge_wired_in_sim3d_stage(self) -> None:
        stage_src = (ROOT / "app" / "static" / "sim3d_stage.js").read_text(encoding="utf-8")
        self.assertIn('availGestureBadge.id = "sim3d-available-gestures"', stage_src)
        self.assertIn("snap.availableGestureLabel", stage_src)
        self.assertIn("getLastAllLandmarks", stage_src)


if __name__ == "__main__":
    unittest.main()
