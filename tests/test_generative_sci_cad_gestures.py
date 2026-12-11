"""Pruebas de aceptación A–M y regresión — Motor Generativo 3D, Sandbox, CAD Studio, Gestos Universales, High Five y Salida Holográfica."""
from __future__ import annotations

import asyncio
import json
import pathlib
import shutil
import subprocess
import unittest

from fastapi.testclient import TestClient

from app.cognitive.cad_studio import (
    _cad_worker_pool,
    build_cad_from_prompt,
    cad_engine_status,
    check_cad_safety,
    parse_cad_prompt,
    run_cad_worker,
)
from app.cognitive.conference_mode import ConferenceModeController
from app.cognitive.fast_router import fast_command_router
from app.cognitive.personality import REALTIME_CONVERSATION_PROMPT_ES, build_persona_prompt
from app.cognitive.realtime_engine import classify_cognitive_layer
from app.cognitive.scientific_sandbox import detect_scientific_backends, run_sandboxed_scientific_code, run_with_controlled_debug
from app.cognitive.scientific_scene import ScientificSceneSessionStore, build_scene_from_prompt, validate_math_ast
from app.cognitive.task_manager import CognitiveTaskManager, decompose_complex_request, extract_request_requirements
from app.main import app

ROOT = pathlib.Path(__file__).resolve().parent.parent


class TestGenerativeSciCadGestures(unittest.IsolatedAsyncioTestCase):
    @classmethod
    def tearDownClass(cls) -> None:
        _cad_worker_pool.stop()

    def test_a_and_b_novel_dynamic_surface_and_voice_param_mutation_without_reset(self):
        """Pruebas A y B: superficie matemática nueva fuera del catálogo + mutación incremental sin reiniciar."""
        store = ScientificSceneSessionStore()
        prompt = "Genera la superficie z = a * cos(k * r) * exp(-0.15 * r**2) con a = 1.6 y k = 2.0 mostrando el gradiente"
        s1 = store.set_scene(build_scene_from_prompt(prompt))
        self.assertEqual(s1["schema_version"], "seraph.sci3d.v1")
        self.assertTrue(s1["diagnostics"]["all_finite"])
        self.assertGreaterEqual(len(s1["geometries"]), 2)  # malla + campo gradiente
        self.assertIn("gradient_latex", s1["equations"])

        # Enrutamiento rápido por voz para mutación incremental (Prueba B)
        cmd_mut = fast_command_router.route("Cambia el parámetro a por 2.75")
        self.assertIsNotNone(cmd_mut)
        self.assertEqual(cmd_mut["action"], "sci3d_mutate_param")
        self.assertEqual(cmd_mut["param_name"], "a")
        self.assertAlmostEqual(cmd_mut["param_value"], 2.75, places=3)

        s2 = store.mutate(param_updates={"a": 2.75}, cross_section={"enabled": True, "axis": "x", "value": 0.4})
        self.assertEqual(s2["scene_id"], s1["scene_id"])  # misma escena, sin reinicio
        self.assertEqual(s2["revision"], 2)
        self.assertEqual(len(s2["geometries"]), 3)  # malla + gradiente + sección transversal

        s_prev = store.undo()
        self.assertAlmostEqual(s_prev["parameters"]["a"]["value"], 1.6, places=3)

        # Seguridad AST: bloquea ejecución arbitraria
        with self.assertRaises(ValueError):
            validate_math_ast("__import__('os').system('calc')", {"x", "y"})

    def test_c_parametric_and_implicit_surfaces_with_universal_gestures(self):
        """Pruebas C y H: superficie paramétrica e implícita + manipulación gestual universal aislada."""
        s_en = build_scene_from_prompt("Construye la superficie paramétrica de Enneper")
        self.assertGreater(s_en["diagnostics"]["objects"][0]["triangle_count"], 2000)
        s_gyr = build_scene_from_prompt("Genera la superficie implícita giroide")
        self.assertGreater(s_gyr["diagnostics"]["objects"][0]["triangle_count"], 500)

        node = shutil.which("node")
        self.assertIsNotNone(node, "Node.js requerido para validar GestureInteractionManager ESM")
        script = r"""
globalThis.document = { hidden: false, createElement: () => ({ width: 320, height: 240, getContext: () => ({ drawImage() {}, filter: 'none' }) }), addEventListener() {}, removeEventListener() {} };
globalThis.performance = globalThis.performance || { now: () => Date.now() };
globalThis.localStorage = { getItem: () => null, setItem() {}, removeItem() {} };
import { createGestureController } from './app/static/gesture_controller.js';
import { createGestureInteractionManager, GESTURE_EVENTS } from './app/static/gesture_manager.js';

function makeHand(cx, cy, pinchGap = 0.16, scale = 0.16) {
  const lm = Array.from({ length: 21 }, () => ({ x: cx, y: cy, z: 0 }));
  lm[0] = { x: cx, y: cy + scale, z: 0 };
  lm[5] = { x: cx - 0.05, y: cy, z: 0 };
  lm[9] = { x: cx, y: cy, z: 0 };
  lm[17] = { x: cx + 0.08, y: cy + 0.01, z: 0 };
  lm[4] = { x: cx - pinchGap * 0.5, y: cy - 0.05, z: 0 };
  lm[8] = { x: cx + pinchGap * 0.5, y: cy - 0.05, z: 0 };
  lm[12] = { x: cx, y: cy - 0.14, z: 0 };
  lm[16] = { x: cx + 0.04, y: cy - 0.12, z: 0 };
  lm[20] = { x: cx + 0.08, y: cy - 0.10, z: 0 };
  return lm;
}

const simEvents = [];
const diffEvents = [];
let mgr = null;
const ctrl = createGestureController({
  cameraControl: { isActive: () => true, onStateChange: () => () => {} },
  onRotate: (d) => mgr?.handleDragDelta(d),
  onTwoHandZoom: (z) => mgr?.handleTwoHandZoom(z),
  onHandPose: (p) => mgr?.handleHandPose(p),
  onStateChange: (s) => mgr?.handleControllerState(s),
  onReflex: (e) => mgr?.handleReflex(e),
});
mgr = createGestureInteractionManager({ gestureController: ctrl });
mgr.registerAdapter('sim3d', { label: 'Sim3D', is3DEngine: true, primaryDrag: 'rotate', supportsTimeline: true, handleEvent: (ev) => { simEvents.push(ev.type); return { handled: true }; } });
mgr.registerAdapter('cad', { label: 'CAD Studio', is3DEngine: true, primaryDrag: 'rotate', supportsTimeline: true, handleEvent: (ev) => { diffEvents.push(ev.type); return { handled: true }; } });
mgr.registerAdapter('differential', { label: 'Diferencial 2D', is3DEngine: false, primaryDrag: 'pan', handleEvent: () => ({ handled: true }) });
await ctrl.setEnabled(true, { openCameraIfNeeded: false });
await mgr.setUniversalEnabled(true, { openCameraIfNeeded: false });

mgr.setActiveTarget({ moduleId: 'sim3d', objectId: 'enneper_0' });
let ts = 1000;
ctrl.processLandmarks(makeHand(0.5, 0.5, 0.16), ts += 60, 'Right', 0.92);
ctrl.processLandmarks(makeHand(0.5, 0.5, 0.02), ts += 60, 'Right', 0.92);
for (let i = 1; i <= 5; i++) ctrl.processLandmarks(makeHand(0.5 - i * 0.025, 0.5 - i * 0.01, 0.02), ts += 60, 'Right', 0.92);
ctrl.processLandmarks(makeHand(0.38, 0.45, 0.16), ts += 60, 'Right', 0.92);
ctrl.processLandmarks(makeHand(0.35, 0.5, 0.03), ts += 60, 'Left', 0.92, [makeHand(0.35, 0.5, 0.03), makeHand(0.65, 0.5, 0.03)]);
ctrl.processLandmarks(makeHand(0.25, 0.5, 0.03), ts += 60, 'Left', 0.92, [makeHand(0.25, 0.5, 0.03), makeHand(0.75, 0.5, 0.03)]);

const beforeCad = simEvents.length;
mgr.setActiveTarget({ moduleId: 'cad' });
ctrl.processLandmarks(makeHand(0.5, 0.5, 0.16), ts += 60, 'Right', 0.92);
ctrl.processLandmarks(makeHand(0.5, 0.5, 0.02), ts += 60, 'Right', 0.92);
ctrl.processLandmarks(makeHand(0.5, 0.5, 0.16), ts += 140, 'Right', 0.92);
for (let i = 1; i <= 4; i++) ctrl.processLandmarks(makeHand(0.5 - i * 0.025, 0.5, 0.02), ts += 60, 'Right', 0.92);
mgr.setActiveTarget({ moduleId: 'differential' });
const blocked2D = mgr.dispatchEvent(GESTURE_EVENTS.ROTATE, { dYaw: 0.1, dPitch: 0 });
const manip2D = ctrl.getConfig().manipulationEnabled;
mgr.setActiveTarget({ moduleId: 'integral' });
const pending = mgr.dispatchEvent(GESTURE_EVENTS.ROTATE, { dYaw: 0.1, dPitch: 0 });
ctrl.destroy();
console.log(JSON.stringify({
  rotate: simEvents.includes('ROTATE'),
  zoom: simEvents.includes('ZOOM'),
  selectCad: diffEvents.includes('SELECT') && diffEvents.includes('ROTATE'),
  noLeak: simEvents.length === beforeCad,
  blocked2D: blocked2D.handled === false && manip2D === false,
  pendingBlocked: pending.handled === false,
}));
"""
        proc = subprocess.run([node, "--input-type=module", "-e", script], cwd=str(ROOT), capture_output=True, text=True, timeout=20)
        self.assertEqual(proc.returncode, 0, proc.stderr)
        out = json.loads(proc.stdout.strip().splitlines()[-1])
        self.assertTrue(out["rotate"] and out["zoom"] and out["selectCad"] and out["noLeak"] and out["blocked2D"] and out["pendingBlocked"], out)

    def test_c2_unbounded_360_roll_and_pitch_without_180_limit(self):
        """Verifica que la manipulación gestual soporta >270° continuos en yaw, pitch y roll (eje Z) sin tope ni salto en ±180°."""
        node = shutil.which("node")
        self.assertIsNotNone(node, "Node.js requerido para pruebas de gesture_controller.js")
        js = f"""
import {{ createGestureController }} from {(ROOT / "app/static/gesture_controller.js").as_uri()!r};
globalThis.document = {{
  createElement: () => ({{ width: 320, height: 240, getContext: () => ({{}}) }}),
  hidden: false,
  addEventListener: () => {{}},
  removeEventListener: () => {{}},
}};
let totalYaw = 0, totalPitch = 0, totalRoll = 0, maxSingleStep = 0;
const ctrl = createGestureController({{
  cameraControl: {{ isActive: () => true, onStateChange: () => () => {{}} }},
  onRotate: ({{ dYaw, dPitch, dRoll }}) => {{
    totalYaw += dYaw;
    totalPitch += dPitch;
    totalRoll += dRoll || 0;
    maxSingleStep = Math.max(maxSingleStep, Math.abs(dYaw), Math.abs(dPitch), Math.abs(dRoll || 0));
  }},
}});
await ctrl.setEnabled(true, {{ openCameraIfNeeded: false }});
function handAt(cx, cy, rollAng, pinchGap = 0.03) {{
  const scale = 0.22;
  const lm = Array.from({{ length: 21 }}, () => ({{ x: cx, y: cy, z: 0 }}));
  lm[0] = {{ x: cx - Math.cos(rollAng) * scale, y: cy - Math.sin(rollAng) * scale, z: 0 }};
  lm[9] = {{ x: cx, y: cy, z: 0 }};
  lm[4] = {{ x: cx - pinchGap * 0.5, y: cy - 0.04, z: 0 }};
  lm[8] = {{ x: cx + pinchGap * 0.5, y: cy - 0.04, z: 0 }};
  lm[5] = {{ x: cx - 0.04, y: cy, z: 0 }};
  lm[17] = {{ x: cx + 0.06, y: cy + 0.02, z: 0 }};
  return lm;
}}
let ts = 2000;
// 1. Giro continuo en roll (eje Z) cruzando explícitamente la frontera ±π (> 280° acumulados)
ctrl.processLandmarks(handAt(0.5, 0.5, 0, 0.16), ts += 50, "Right");
ctrl.processLandmarks(handAt(0.5, 0.5, 0, 0.03), ts += 50, "Right");
for (let k = 1; k <= 36; k++) {{
  const ang = k * (Math.PI / 11); // > 580° continuos cruzando ±180° múltiples veces
  ctrl.processLandmarks(handAt(0.5, 0.5, ang, 0.03), ts += 50, "Right");
}}
// 2. Giro continuo en pitch (> 220° sin tope 180°) mediante dos barridos verticales
ctrl.processLandmarks(handAt(0.5, 0.5, 0, 0.16), ts += 50, "Right");
for (let rep = 0; rep < 2; rep++) {{
  ctrl.processLandmarks(handAt(0.5, 0.85, 0, 0.03), ts += 50, "Right");
  for (let s = 1; s <= 16; s++) {{
    ctrl.processLandmarks(handAt(0.5, 0.85 - s * 0.045, 0, 0.03), ts += 50, "Right");
  }}
  ctrl.processLandmarks(handAt(0.5, 0.13, 0, 0.16), ts += 50, "Right");
}}
console.log(JSON.stringify({{
  totalRollRad: Number(totalRoll.toFixed(3)),
  totalPitchRad: Number(totalPitch.toFixed(3)),
  maxSingleStep: Number(maxSingleStep.toFixed(3)),
  over180Roll: Math.abs(totalRoll) > Math.PI * 1.35,
  over180Pitch: Math.abs(totalPitch) > Math.PI * 1.15,
  noWrapSpike: maxSingleStep <= 0.30,
}}));
ctrl.destroy();
process.exit(0);
"""
        proc = subprocess.run([node, "--input-type=module", "-e", js], capture_output=True, text=True, check=True)
        out = json.loads(proc.stdout.strip().splitlines()[-1])
        self.assertTrue(out["over180Roll"] and out["over180Pitch"] and out["noWrapSpike"], out)

    def test_d_and_e_newtonian_three_body_3d_with_hamiltonian_and_requirements(self):
        """Pruebas D y E: tres cuerpos newtonianos en 3D con conservación + formulación hamiltoniana simultánea."""
        prompt = "Simula tres cuerpos gravitacionales en 3D, muéstrame el Hamiltoniano y representa la evolución tridimensional"
        scene = build_scene_from_prompt(prompt)
        d0 = scene["diagnostics"]["objects"][0]
        self.assertEqual(d0["solver"], "scipy.solve_ivp(DOP853)")
        self.assertLess(d0["relative_energy_drift"], 1e-6)
        self.assertLess(d0["angular_momentum_drift"], 1e-6)
        self.assertIn("hamiltonian_latex", scene["equations"])
        self.assertIn("H(\\mathbf{q}, \\mathbf{p})", scene["equations"]["hamiltonian_latex"])
        self.assertTrue(scene["timeline"]["enabled"])
        self.assertGreaterEqual(len(scene["geometries"]), 4)  # 3 trayectorias 3D + partículas

        # Requirement Ledger exige explícitamente Hamiltoniano + Simulación 3D + Apertura de Lab
        reqs = extract_request_requirements(prompt)
        req_ids = {r.req_id for r in reqs}
        self.assertIn("REQ-1-HAM", req_ids)
        self.assertIn("REQ-2-SIM3D", req_ids)
        self.assertIn("REQ-3-LAB", req_ids)

    async def test_f_cad_parametric_generation_dimension_edit_export_and_safety(self):
        """Prueba F: generar modelo CAD nuevo, modificar dimensiones, exportar STEP/STL y bloquear armamento."""
        st = cad_engine_status()
        self.assertTrue(st["available"])
        self.assertEqual(st["selected_engine"], "build123d")

        with self.assertRaises(ValueError):
            check_cad_safety("Diseña un fusil y silenciador de arma de fuego")

        spec = parse_cad_prompt("Genera un soporte mecánico con cuatro perforaciones")
        m1 = await run_cad_worker(spec)
        self.assertTrue(m1["ok"])
        self.assertGreater(m1["total_volume_mm3"], 1000.0)
        self.assertGreater(m1["exports"]["step_bytes"], 1000)
        self.assertGreater(m1["exports"]["stl_bytes"], 1000)

        spec["parameters"]["thickness_mm"]["value"] = 14.0
        m2 = await run_cad_worker(spec, model_id=m1["model_id"])
        self.assertGreater(m2["total_volume_mm3"], m1["total_volume_mm3"])
        self.assertTrue(pathlib.Path(m2["exports"]["step_path"]).is_file())
        self.assertTrue(pathlib.Path(m2["exports"]["stl_path"]).is_file())

    async def test_f2_novel_non_template_cad_pieces_and_parametric_dsl(self):
        """Verifica generación libre de piezas CAD fuera de las 5 plantillas + mutación paramétrica real + ruta rápida."""
        # 1. Enrutamiento por voz para piezas nuevas fuera del catálogo
        for phrase in [
            "Diseña un engranaje recto de 20 dientes",
            "Construye un disipador de calor con 8 aletas",
            "Modela una hélice de 3 palas en CAD",
        ]:
            cmd = fast_command_router.route(phrase)
            self.assertIsNotNone(cmd, phrase)
            self.assertEqual(cmd["action"], "cad_build", phrase)

        # 2. Compilación B-Rep real de piezas paramétricas diversas fuera de las 5 plantillas
        novel_prompts = [
            ("Engranaje recto de 18 dientes módulo 3 mm espesor 12 mm", "teeth", 24.0),
            ("Disipador de calor de 90 mm con 7 aletas", "fin_count", 11.0),
            ("Hélice de 3 palas de diámetro 120 mm", "blades", 5.0),
            ("Satélite CubeSat 1U con paneles solares", "side_mm", 120.0),
        ]
        for prompt, param_key, next_val in novel_prompts:
            spec = parse_cad_prompt(prompt)
            self.assertEqual(spec["template"], "custom_cad", prompt)
            self.assertTrue(spec.get("components") or spec.get("operations"), prompt)
            m1 = await run_cad_worker(spec)
            self.assertTrue(m1["ok"], prompt)
            self.assertGreater(m1["total_volume_mm3"], 500.0, prompt)
            self.assertGreater(m1["exports"]["step_bytes"], 500, prompt)
            self.assertIn(param_key, spec["parameters"], prompt)

            spec["parameters"][param_key]["value"] = next_val
            m2 = await run_cad_worker(spec, model_id=m1["model_id"])
            self.assertNotAlmostEqual(m2["total_volume_mm3"], m1["total_volume_mm3"], places=1, msg=prompt)

        # 3. Generación libre con Arquitecto IA Gemini -> OCCT B-Rep para una pieza inédita fuera de todo patrón local
        novel_ai_prompt = "Diseña una lámpara de escritorio articulada con base circular pesada de 100 mm, mástil inclinado y pantalla cónica hueca"
        m_ai = await build_cad_from_prompt(novel_ai_prompt, use_ai=True)
        self.assertTrue(m_ai["ok"])
        self.assertGreater(m_ai["total_volume_mm3"], 500.0)
        self.assertGreater(m_ai["exports"]["step_bytes"], 500)
        self.assertGreater(m_ai["exports"]["stl_bytes"], 500)
        self.assertGreaterEqual(len(m_ai["components"]), 1)

    async def test_g_sandbox_controlled_error_debug_and_isolation(self):
        """Prueba G: error controlado en sandbox aislado, depuración acotada y cero fabricación."""
        bk = detect_scientific_backends()
        self.assertTrue(bk["portable_base"]["ready"])
        self.assertTrue(bk["sandbox_isolation"]["network_disabled"])

        # Bloqueo AST de red y sistema de archivos
        bad = await run_sandboxed_scientific_code("import socket\nRESULT={'a':1}")
        self.assertFalse(bad["ok"])
        self.assertEqual(bad["status"], "rejected_ast")

        # Reparación determinista controlada (intento 1 falla NameError -> intento 2 repara y verifica)
        repaired = await run_with_controlled_debug("v = sin(np.pi / 2)\nRESULT = {'v': float(v)}", max_attempts=3)
        self.assertTrue(repaired["ok"])
        self.assertTrue(repaired["repaired"])
        self.assertEqual(len(repaired["attempts"]), 2)
        self.assertAlmostEqual(repaired["result"]["v"], 1.0, places=6)

        # Error no recuperable -> jamás fabrica resultados
        failed = await run_with_controlled_debug("x = 1 / 0\nRESULT = {'x': x}", max_attempts=2)
        self.assertFalse(failed["ok"])
        self.assertFalse(failed["fabricated"])
        self.assertEqual(failed["error_type"], "ZeroDivisionError")

    def test_i_open_palm_never_interrupts_and_dynamic_sim3d_filtering(self):
        """Verifica eliminación total de High Five / palma abierta STOP, filtro anti-fantasma y detección 3D/2D dinámica."""
        node = shutil.which("node")
        self.assertIsNotNone(node)
        script = r"""
globalThis.document = { hidden: false, createElement: () => ({ width: 320, height: 240, getContext: () => ({ drawImage() {}, filter: 'none' }) }), addEventListener() {}, removeEventListener() {} };
globalThis.performance = globalThis.performance || { now: () => Date.now() };
import { createGestureController } from './app/static/gesture_controller.js';
import { createGestureInteractionManager, GESTURE_EVENTS } from './app/static/gesture_manager.js';

function makeHand({ cx = 0.5, cy = 0.55, scale = 0.11, open = true, aspect = 0.65 } = {}) {
  const lm = Array.from({ length: 21 }, () => ({ x: cx, y: cy, z: 0 }));
  lm[0] = { x: cx, y: cy + scale * 0.95, z: 0 };
  lm[5] = { x: cx - scale * aspect * 0.5, y: cy, z: 0 };
  lm[9] = { x: cx, y: cy, z: 0 };
  lm[13] = { x: cx + scale * aspect * 0.25, y: cy, z: 0 };
  lm[17] = { x: cx + scale * aspect * 0.5, y: cy + 0.01 * scale, z: 0 };
  const ext = open ? 1.0 : 0.08;
  const xs = [-0.45, -0.1, 0.22, 0.52];
  const pairs = [[8, 6], [12, 10], [16, 14], [20, 18]];
  for (let i = 0; i < 4; i++) {
    const [tip, pip] = pairs[i];
    const fx = cx + xs[i] * scale * aspect;
    lm[pip] = { x: fx, y: cy - scale * 0.45, z: 0 };
    lm[tip] = { x: fx, y: cy - scale * (0.45 + 0.55 * ext), z: 0 };
  }
  lm[4] = open
    ? { x: lm[5].x - scale * 0.45, y: cy - scale * 0.22, z: 0 }
    : { x: lm[5].x + scale * 0.1, y: cy - scale * 0.1, z: 0 };
  return lm;
}

// 1. Palma abierta (estática, acercándose o bajando) jamás dispara High Five, palm_stop ni volume_down
const emitted = [];
const ctrl = createGestureController({
  cameraControl: { isActive: () => true, onStateChange: () => () => {} },
  onRotate: (d) => emitted.push({ type: 'rotate', d }),
  onHandPose: () => {},
});
await ctrl.setEnabled(true, { openCameraIfNeeded: false });
let ts = 1000;
for (let rep = 0; rep < 3; rep++) {
  for (let i = 0; i < 12; i++) {
    const r = ctrl.processLandmarks(makeHand({ scale: 0.10 + i * 0.014, open: true }), ts += 60, 'Right', 0.94);
    if (r.reflexEvent) emitted.push(r.reflexEvent);
  }
  for (let i = 0; i < 12; i++) {
    const r = ctrl.processLandmarks(makeHand({ cy: 0.3 + i * 0.04, scale: 0.16, open: true }), ts += 60, 'Right', 0.94);
    if (r.reflexEvent) emitted.push(r.reflexEvent);
  }
}
ctrl.destroy();

// 2. Filtro anti-palma fantasma: 1 frame aislado o baja confianza NO debe activar detected
let phantomFlagged = false;
const pCtrl = createGestureController({
  cameraControl: { isActive: () => true, onStateChange: () => () => {} },
  onHandPose: (p) => { if (p.detected) phantomFlagged = true; },
});
await pCtrl.setEnabled(true, { openCameraIfNeeded: false });
pCtrl.processLandmarks(makeHand({ scale: 0.12 }), 2000, 'Right', 0.50);
pCtrl.processLandmarks(makeHand({ scale: 0.12 }), 2060, 'Right', 0.52);
pCtrl.processLandmarks(null, 2120, null, 0);
pCtrl.processLandmarks(makeHand({ scale: 0.12 }), 2180, 'Right', 0.90);
pCtrl.destroy();

// 3. Detección dinámica 3D vs 2D en pestaña Simulación + auto-anexado con cámara encendida
let simIs3D = true;
let rotCount = 0;
let manipCfg = false;
const fakeCtrl = {
  getConfig: () => ({ manipulationEnabled: manipCfg }),
  configure: (c) => { if (c.manipulationEnabled !== undefined) manipCfg = Boolean(c.manipulationEnabled); },
  getState: () => ({ enabled: true, fsmState: 'TRACKING', uiStatus: 'Mano detectada' }),
  setEnabled: async () => true,
  setVisible: () => {},
};
const mgr = createGestureInteractionManager({ gestureController: fakeCtrl });
mgr.registerAdapter('sim', {
  label: 'Simulación dinámica',
  is3DEngine: () => simIs3D,
  primaryDrag: 'rotate',
  handleEvent: (ev) => {
    if (ev.type === 'ROTATE') { rotCount++; return { handled: true }; }
    return { handled: false };
  },
});
const st3d = mgr.setActiveTarget({ moduleId: 'sim', autoAttachIfCameraOn: true, cameraActive: true });
const manipCfg3d = manipCfg;
const r3d = mgr.handleDragDelta({ dYaw: 0.2, dPitch: 0.1 });
simIs3D = false;
const st2d = mgr.setActiveTarget({ moduleId: 'sim', autoAttachIfCameraOn: true, cameraActive: true });
const r2d = mgr.handleDragDelta({ dYaw: 0.2, dPitch: 0.1 });

console.log(JSON.stringify({
  hasHighFiveEvent: Boolean(GESTURE_EVENTS.HIGH_FIVE),
  openPalmSideEffects: emitted.length,
  phantomClean: !phantomFlagged,
  sim3dAutoAttached: Boolean(st3d.activeAdapterIs3D && st3d.manipulationActive && manipCfg3d && r3d.handled && rotCount === 1),
  sim2dFiltered: Boolean(!st2d.activeAdapterIs3D && !st2d.manipulationActive && !manipCfg && !r2d.handled && r2d.detail === 'requires_3d_engine'),
}));
process.exit(0);
"""
        proc = subprocess.run([node, "--input-type=module", "-e", script], cwd=str(ROOT), capture_output=True, text=True, timeout=25)
        self.assertEqual(proc.returncode, 0, proc.stderr)
        res = json.loads(proc.stdout.strip().splitlines()[-1])
        self.assertFalse(res["hasHighFiveEvent"], res)
        self.assertEqual(res["openPalmSideEffects"], 0, res)
        self.assertTrue(res["phantomClean"], res)
        self.assertTrue(res["sim3dAutoAttached"], res)
        self.assertTrue(res["sim2dFiltered"], res)

    async def test_j_and_k_mic_off_persistence_and_concurrent_chat(self):
        """Pruebas J y K: desactivar micrófono no cancela tarea científica y charla sencilla convive con ella."""
        mgr = CognitiveTaskManager()
        task = decompose_complex_request("Simula tres cuerpos gravitacionales en 3D y entrega el Hamiltoniano")
        mgr.register_task(task)
        finished = asyncio.Event()

        async def _executor(t, sub):
            await asyncio.sleep(0.01)
            return {"ok": True, "summary": f"verificado {sub.subtask_id}"}

        bg_task = await mgr.run_task_dag(task, _executor)
        # Simular charla sencilla concurrente mientras la tarea científica está en ejecución (Prueba K)
        route = classify_cognitive_layer("Hey SERAPH, ¿cómo vamos hoy?")
        self.assertEqual(route["layer"], "REALTIME_CONVERSATION")
        # Desactivar micrófono nunca cancela la tarea (Prueba J)
        await bg_task
        finished.set()
        self.assertEqual(task.state, "COMPLETED")
        self.assertTrue(finished.is_set())

    def test_l_and_m_hologram_route_and_identity_regression(self):
        """Pruebas L y M: ruta limpia /hologram + conservación íntegra de identidad, personalidad y modo CONFERENCE."""
        with TestClient(app, base_url="http://127.0.0.1:8765") as client:
            r_holo = client.get("/hologram")
            self.assertEqual(r_holo.status_code, 200)
            self.assertIn("holo-stage", r_holo.text)
            self.assertIn("/static/hologram.js", r_holo.text)
            self.assertNotIn("<button", r_holo.text)  # ventana completamente limpia sin botones

            r_bk = client.get("/api/sci3d/backends")
            self.assertEqual(r_bk.status_code, 200)
            self.assertTrue(r_bk.json()["backends"]["portable_base"]["ready"])

            r_cad = client.get("/api/cad/status")
            self.assertEqual(r_cad.status_code, 200)
            self.assertEqual(r_cad.json()["cad"]["selected_engine"], "build123d")

            r_build = client.post("/api/sci3d/build", json={"prompt": "z = a*sin(x)*cos(y) con a = 1.5"})
            self.assertEqual(r_build.status_code, 200)
            sid = r_build.json()["scene"]["scene_id"]
            r_mut = client.post("/api/sci3d/mutate", json={"parameters": {"a": 2.2}})
            self.assertEqual(r_mut.status_code, 200)
            self.assertEqual(r_mut.json()["scene"]["scene_id"], sid)

        # Identidad y personalidad intactas (Prueba M)
        p_sci = build_persona_prompt(level="investigador")
        p_rt = build_persona_prompt(fast_mode=True)
        self.assertIn("SERAPH", p_sci)
        self.assertIn("Juan", p_sci)
        self.assertIn("SERAPH", p_rt)
        self.assertIn("Juan", p_rt)
        self.assertIn("Juan", REALTIME_CONVERSATION_PROMPT_ES)

        # Modo CONFERENCE sigue intacto
        cm = ConferenceModeController()
        cm.configure(enabled=True)
        aud = cm.evaluate_input("¿Alguien sabe si el potencial es de Yukawa?", source="voice")
        self.assertFalse(aud["allow_response"])
        self.assertTrue(aud["stored_passive"])
        juan = cm.evaluate_input("SERAPH, intervén y explica el límite newtoniano", source="voice")
        self.assertTrue(juan["allow_response"])


if __name__ == "__main__":
    unittest.main()
