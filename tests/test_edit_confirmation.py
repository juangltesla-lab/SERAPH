"""Regresión Commit 2 — Edición versionada, reconstrucción de buffers y confirmación post-frame.

Verifica a través de las entradas reales (`/api/sci3d/*`, `ScientificSceneSessionStore`,
`ScientificRuntime`, `sci3d_renderer.js` y protocolo de confirmación post-frame):
1. Envolvente unificada `request_id`, `scene_id`, `expected_revision` en crear, editar y recalcular.
2. Validación estricta de que todo parámetro exista y afecte realmente al modelo;
   distinción exacta entre `effective_change`, `no_op` y `stale_revision` (HTTP 409).
3. Diez (10) ediciones consecutivas conservando cámara, objetos ajenos y deshacer/rehacer íntegro.
4. Reconstrucción de buffers Three.js (`buildOrUpdateDynamicGroup`) al cambiar índices, número de
   puntos, materiales, partículas o conjunto de geometrías.
5. Confirmación `ui_ack` únicamente después del primer frame renderizado de la revisión aplicada.
"""
from __future__ import annotations

import asyncio
import json
import subprocess
import unittest
from pathlib import Path

from fastapi.testclient import TestClient

from app.cognitive.scientific_runtime import scientific_runtime
from app.cognitive.scientific_scene import (
    StaleSceneRevisionError,
    compute_scene_model_fingerprint,
)
from app.main import app

ROOT = Path(__file__).resolve().parent.parent


class TestEditConfirmation(unittest.TestCase):
    def test_01_versioned_envelope_effective_noop_stale_and_param_validation(self) -> None:
        with TestClient(app, base_url="http://127.0.0.1:8765") as client:
            # 1) Crear escena declarativa con parámetro útil (R) y uno sin efecto en expresiones (unused_k)
            spec = {
                "title": "Esfera parametrizada de prueba",
                "representation_type": "parametric_surface",
                "epistemic_status": "pure_math",
                "parameters": {
                    "R": {"value": 2.0, "min": 0.5, "max": 6.0, "step": 0.1, "label": "Radio R"},
                    "unused_k": {"value": 1.0, "min": 0.0, "max": 5.0, "step": 0.1, "label": "Sin efecto"},
                },
                "objects": [{
                    "id": "sphere_main",
                    "type": "parametric_surface",
                    "name": "Esfera R",
                    "x_expr": "R*sin(v)*cos(u)",
                    "y_expr": "R*sin(v)*sin(u)",
                    "z_expr": "R*cos(v)",
                    "u_range": [0.0, 6.283185307179586],
                    "v_range": [0.0, 3.141592653589793],
                }],
            }
            r0 = client.post("/api/sci3d/build", json={"spec": spec, "request_id": "req-build-1"})
            self.assertEqual(r0.status_code, 200, r0.text)
            d0 = r0.json()
            self.assertEqual(d0["status"], "effective_change")
            self.assertEqual(d0["request_id"], "req-build-1")
            sid = d0["scene_id"]
            self.assertEqual(d0["revision"], 1)
            fp1 = compute_scene_model_fingerprint(d0["scene"])

            # 2) Cambio efectivo con expected_revision=1
            r1 = client.post(
                "/api/sci3d/mutate",
                json={"request_id": "req-mut-2", "scene_id": sid, "expected_revision": 1, "parameters": {"R": 3.0}},
            )
            self.assertEqual(r1.status_code, 200, r1.text)
            d1 = r1.json()
            self.assertEqual(d1["status"], "effective_change")
            self.assertEqual(d1["request_id"], "req-mut-2")
            self.assertEqual(d1["revision"], 2)
            self.assertNotEqual(compute_scene_model_fingerprint(d1["scene"]), fp1)

            # 3) Operación sin efecto (mismo valor R=3.0) -> status=no_op, NO incrementa revisión
            r_noop = client.post(
                "/api/sci3d/mutate",
                json={"request_id": "req-noop-3", "scene_id": sid, "expected_revision": 2, "parameters": {"R": 3.0}},
            )
            self.assertEqual(r_noop.status_code, 200, r_noop.text)
            d_noop = r_noop.json()
            self.assertEqual(d_noop["status"], "no_op")
            self.assertEqual(d_noop["revision"], 2)
            self.assertEqual(d_noop["request_id"], "req-noop-3")

            # 4) Parámetro inexistente -> HTTP 422
            r_bad = client.post(
                "/api/sci3d/mutate",
                json={"request_id": "req-bad-4", "scene_id": sid, "expected_revision": 2, "parameters": {"no_existe": 9.0}},
            )
            self.assertEqual(r_bad.status_code, 422)
            self.assertIn("no existe", r_bad.json()["detail"].lower())

            # 5) Parámetro declarado en metadatos que NO afecta al modelo -> HTTP 422
            r_unused = client.post(
                "/api/sci3d/mutate",
                json={"request_id": "req-unused-5", "scene_id": sid, "expected_revision": 2, "parameters": {"unused_k": 4.2}},
            )
            self.assertEqual(r_unused.status_code, 422)
            self.assertIn("no afecta", r_unused.json()["detail"].lower())

            # 6) Revisión obsoleta (expected_revision=1 cuando activa=2) -> HTTP 409 stale_revision
            r_stale = client.post(
                "/api/sci3d/mutate",
                json={"request_id": "req-stale-6", "scene_id": sid, "expected_revision": 1, "parameters": {"R": 1.5}},
            )
            self.assertEqual(r_stale.status_code, 409)
            self.assertEqual(r_stale.json()["status"], "stale_revision")
            self.assertEqual(r_stale.json()["current_revision"], 2)

            # 7) scene_id obsoleto -> HTTP 409 stale_revision
            r_wrong_sid = client.post(
                "/api/sci3d/mutate",
                json={"request_id": "req-stale-7", "scene_id": "otra-escena", "expected_revision": 2, "parameters": {"R": 1.5}},
            )
            self.assertEqual(r_wrong_sid.status_code, 409)
            self.assertEqual(r_wrong_sid.json()["status"], "stale_revision")

        # 8) Recálculo en ScientificRuntime: valida existencia, no_op, stale_revision y parámetro sin efecto
        rt_code = """
import numpy as np
r = float(INPUTS.get("r", 1.5))
t = np.linspace(0, 2*np.pi, 40)
pts = np.stack([r*np.cos(t), r*np.sin(t), 0.2*np.sin(2*t)], axis=-1).reshape(-1)
RESULT = {
    "title": "Anillo runtime",
    "representation_type": "parametric_curve",
    "classification": "mathematical_evaluation",
    "epistemic_status": "pure_math",
    "parameters": {
        "r": {"value": r, "min": 0.5, "max": 5.0, "step": 0.1},
        "dummy": {"value": 1.0, "min": 0.0, "max": 5.0, "step": 0.1},
    },
    "geometries": [{"id": "ring_0", "kind": "line", "vertices": np.round(pts, 4).tolist(), "color": "#38bdf8"}],
}
"""
        rt0 = asyncio.run(scientific_runtime.execute_code_to_scene(rt_code, prompt="Anillo runtime"))
        self.assertTrue(rt0["ok"])
        sc0 = rt0["scene"]

        # Mismo valor -> no_op sin subir revisión
        sc_noop = asyncio.run(
            scientific_runtime.recompute_scene_with_params(
                sc0, {"r": 1.5}, request_id="rt-noop", scene_id=sc0["scene_id"], expected_revision=sc0["revision"]
            )
        )
        self.assertEqual(sc_noop["edit_outcome"], "no_op")
        self.assertEqual(sc_noop["revision"], sc0["revision"])

        # Parámetro inexistente -> ValueError
        with self.assertRaises(ValueError):
            asyncio.run(scientific_runtime.recompute_scene_with_params(sc0, {"fantasma": 2.0}))

        # Parámetro declarado pero sin efecto en el código -> ValueError
        with self.assertRaises(ValueError):
            asyncio.run(scientific_runtime.recompute_scene_with_params(sc0, {"dummy": 3.5}))

        # Revisión obsoleta -> StaleSceneRevisionError
        with self.assertRaises(StaleSceneRevisionError):
            asyncio.run(scientific_runtime.recompute_scene_with_params(sc0, {"r": 2.4}, expected_revision=99))

        # Cambio real -> effective_change + rev+1
        sc_eff = asyncio.run(
            scientific_runtime.recompute_scene_with_params(
                sc0, {"r": 2.4}, request_id="rt-eff", scene_id=sc0["scene_id"], expected_revision=sc0["revision"]
            )
        )
        self.assertEqual(sc_eff["edit_outcome"], "effective_change")
        self.assertEqual(sc_eff["revision"], sc0["revision"] + 1)

    def test_02_ten_consecutive_edits_preserving_camera_unrelated_objects_and_undo_redo(self) -> None:
        with TestClient(app, base_url="http://127.0.0.1:8765") as client:
            r0 = client.post("/api/sci3d/edit", json={"op": "create_scene", "request_id": "e0", "args": {"prompt": "Genera una cinta de Möbius"}})
            self.assertEqual(r0.status_code, 200, r0.text)
            sid = r0.json()["scene_id"]
            rev = r0.json()["revision"]
            base_obj_id = r0.json()["scene"]["spec"]["objects"][0]["id"]

            # Fijar cámara personalizada
            cam = {"position": [6.25, 3.75, -4.5], "target": [0.2, -0.1, 0.3], "quaternion": [0.0, 0.38268, 0.0, 0.92388]}
            rcam = client.post("/api/sci3d/edit", json={"op": "set_camera", "request_id": "ecam", "args": {"camera": cam}})
            self.assertEqual(rcam.status_code, 200)

            # Añadir objeto ajeno de referencia que debe sobrevivir a todas las ediciones
            r_ref = client.post(
                "/api/sci3d/edit",
                json={
                    "op": "add_object",
                    "request_id": "eref",
                    "scene_id": sid,
                    "expected_revision": rev,
                    "args": {
                        "object": {
                            "id": "ref_halo",
                            "type": "parametric_curve",
                            "name": "Aro de referencia",
                            "x_expr": "3.2*cos(t)",
                            "y_expr": "3.2*sin(t)",
                            "z_expr": "0.0*t",
                            "t_range": [0.0, 6.283185307179586],
                            "color": "#a855f7",
                        }
                    },
                },
            )
            self.assertEqual(r_ref.status_code, 200, r_ref.text)
            rev = r_ref.json()["revision"]

            # 10 ediciones consecutivas versionadas
            edits = [
                ("add_particle", {"motion_regime": "surface_constrained", "v_offset": 0.0, "speed": 1.0}),
                ("update_parameter", {"parameters": {"w": 1.8}}),
                ("update_parameter", {"parameters": {"R": 2.6}}),
                ("update_parameter", {"parameters": {"particle_speed": 1.8}}),
                ("change_representation", {"mode": "wireframe"}),
                ("modify_object", {"object_id": "ref_halo", "patch": {"color": "#22c55e"}}),
                ("change_representation", {"mode": "transparent"}),
                ("update_parameter", {"parameters": {"w": 2.2}}),
                ("add_trajectory", {"id": "traj_extra", "x_expr": "2.8*cos(t)", "y_expr": "2.8*sin(t)", "z_expr": "0.4*sin(2*t)", "t_range": [0.0, 6.2831853], "color": "#f97316"}),
                ("change_representation", {"mode": "solid"}),
            ]
            revs_seen = [rev]
            for idx, (op, args) in enumerate(edits, start=1):
                resp = client.post(
                    "/api/sci3d/edit",
                    json={
                        "op": op,
                        "request_id": f"seq-edit-{idx}",
                        "scene_id": sid,
                        "expected_revision": rev,
                        "args": args,
                    },
                )
                self.assertEqual(resp.status_code, 200, f"Edit #{idx} ({op}) failed: {resp.text}")
                body = resp.json()
                self.assertEqual(body["status"], "effective_change", f"Edit #{idx} expected effective_change: {body}")
                self.assertEqual(body["request_id"], f"seq-edit-{idx}")
                self.assertEqual(body["scene_id"], sid)
                self.assertEqual(body["revision"], rev + 1)
                rev = body["revision"]
                revs_seen.append(rev)
                # Conservar cámara y objetos ajenos en cada paso
                self.assertEqual(body["scene"]["camera_state"], cam)
                obj_ids = {o["id"] for o in body["scene"]["spec"]["objects"]}
                self.assertIn(base_obj_id, obj_ids)
                self.assertIn("ref_halo", obj_ids)

            self.assertEqual(len(revs_seen), 11)

            # Deshacer 4 veces y rehacer 2 veces comprobando revisiones, cámara y objetos ajenos
            for step_u in range(4):
                ru = client.post("/api/sci3d/undo", json={"request_id": f"undo-{step_u}", "scene_id": sid, "expected_revision": rev})
                self.assertEqual(ru.status_code, 200, ru.text)
                du = ru.json()
                self.assertEqual(du["status"], "effective_change")
                self.assertEqual(du["revision"], rev - 1)
                self.assertEqual(du["scene"]["camera_state"], cam)
                obj_ids = {o["id"] for o in du["scene"]["spec"]["objects"]}
                self.assertIn("ref_halo", obj_ids)
                rev = du["revision"]

            for step_r in range(2):
                rr = client.post("/api/sci3d/redo", json={"request_id": f"redo-{step_r}", "scene_id": sid, "expected_revision": rev})
                self.assertEqual(rr.status_code, 200, rr.text)
                dr = rr.json()
                self.assertEqual(dr["status"], "effective_change")
                self.assertEqual(dr["revision"], rev + 1)
                self.assertEqual(dr["scene"]["camera_state"], cam)
                obj_ids = {o["id"] for o in dr["scene"]["spec"]["objects"]}
                self.assertIn("ref_halo", obj_ids)
                rev = dr["revision"]

    def test_03_threejs_buffer_rebuild_on_indices_points_materials_and_geometries(self) -> None:
        js = r"""
import { buildOrUpdateDynamicGroup } from './app/static/sci3d_renderer.js';

function makeMesh(verts, indices, mat = {}) {
  return {
    id: 'm0',
    kind: 'mesh',
    name: 'Mesh',
    vertices: verts,
    indices,
    material: { color: '#38bdf8', opacity: 1.0, roughness: 0.35, metalness: 0.2, ...mat },
  };
}
const baseVerts = [0,0,0, 1,0,0, 1,1,0, 0,1,0];
const baseIdx = [0,1,2, 0,2,3];

const p1 = { scene_id: 's1', revision: 1, schema_version: 'seraph.sci3d.v1', geometries: [makeMesh(baseVerts, baseIdx)] };
const r1 = buildOrUpdateDynamicGroup(null, p1);
if (r1.updatedInPlace) throw new Error('Initial build cannot be in-place');

// 1) Misma topología, solo cambian vértices -> in-place
const p2 = { scene_id: 's1', revision: 2, schema_version: 'seraph.sci3d.v1', geometries: [makeMesh([0,0,1, 1,0,1, 1,1,1, 0,1,1], baseIdx)] };
const r2 = buildOrUpdateDynamicGroup(r1.group, p2);
if (!r2.updatedInPlace) throw new Error('Expected in-place update when only vertices change');

// 2) Mismos vértices y misma longitud de índices, pero CAMBIA el contenido de indices -> debe reconstruir
const altIdx = [0,1,3, 1,2,3];
const p3 = { scene_id: 's1', revision: 3, schema_version: 'seraph.sci3d.v1', geometries: [makeMesh(baseVerts, altIdx)] };
const r3 = buildOrUpdateDynamicGroup(r2.group, p3);
if (r3.updatedInPlace || r3.rebuiltReason !== 'indices_changed') {
  throw new Error('Expected rebuild on indices change, got: ' + JSON.stringify({ updatedInPlace: r3.updatedInPlace, reason: r3.rebuiltReason }));
}
const solid3 = r3.group.children[0].children[0];
if (solid3.geometry.index.array[2] !== 3) throw new Error('New index buffer not applied');

// 3) Cambia material (opacity/color) -> debe reconstruir
const p4 = { scene_id: 's1', revision: 4, schema_version: 'seraph.sci3d.v1', geometries: [makeMesh(baseVerts, altIdx, { opacity: 0.4, color: '#f43f5e' })] };
const r4 = buildOrUpdateDynamicGroup(r3.group, p4);
if (r4.updatedInPlace || r4.rebuiltReason !== 'material_changed') {
  throw new Error('Expected rebuild on material change, got: ' + r4.rebuiltReason);
}
const mat4 = r4.group.children[0].children[0].material;
if (Math.abs(mat4.opacity - 0.4) > 1e-4 || !mat4.transparent) throw new Error('Updated material opacity not applied');

// 4) Añadir geometría line y luego cambiar número de puntos de line -> debe reconstruir
const p5 = {
  scene_id: 's1', revision: 5, schema_version: 'seraph.sci3d.v1',
  geometries: [makeMesh(baseVerts, altIdx), { id: 'l0', kind: 'line', vertices: [0,0,0, 1,1,1], color: '#fbbf24' }],
};
const r5 = buildOrUpdateDynamicGroup(r4.group, p5);
if (r5.updatedInPlace || r5.rebuiltReason !== 'geometry_set_changed') {
  throw new Error('Expected rebuild on geometry set change, got: ' + r5.rebuiltReason);
}

const p6 = {
  scene_id: 's1', revision: 6, schema_version: 'seraph.sci3d.v1',
  geometries: [makeMesh(baseVerts, altIdx), { id: 'l0', kind: 'line', vertices: [0,0,0, 0.5,0.5,0.5, 1,1,1, 2,2,2], color: '#fbbf24' }],
};
const r6 = buildOrUpdateDynamicGroup(r5.group, p6);
if (r6.updatedInPlace || r6.rebuiltReason !== 'vertex_count_changed') {
  throw new Error('Expected rebuild on line vertex count change, got: ' + r6.rebuiltReason);
}
if (r6.group.children[1].geometry.getAttribute('position').count !== 4) {
  throw new Error('Line vertex buffer count mismatch');
}

// 5) Partículas con cambio de cuerpos -> debe reconstruir
const p7 = {
  scene_id: 's1', revision: 7, schema_version: 'seraph.sci3d.v1',
  geometries: [{ id: 'pt0', kind: 'particles', bodies: [{ name: 'A', color: '#fbbf24', radius: 0.14 }], frames: [{ t: 0, positions: [[0,0,0]] }] }],
};
const r7 = buildOrUpdateDynamicGroup(r6.group, p7);
const p8 = {
  scene_id: 's1', revision: 8, schema_version: 'seraph.sci3d.v1',
  geometries: [{ id: 'pt0', kind: 'particles', bodies: [{ name: 'A', color: '#fbbf24', radius: 0.14 }, { name: 'B', color: '#22c55e', radius: 0.2 }], frames: [{ t: 0, positions: [[0,0,0], [1,0,0]] }] }],
};
const r8 = buildOrUpdateDynamicGroup(r7.group, p8);
if (r8.updatedInPlace || r8.rebuiltReason !== 'particles_changed') {
  throw new Error('Expected rebuild on particles bodies change, got: ' + r8.rebuiltReason);
}

console.log(JSON.stringify({ ok: true, checks: 5 }));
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
        parsed = json.loads(proc.stdout.strip().splitlines()[-1])
        self.assertTrue(parsed["ok"])

    def test_04_post_frame_ack_wiring_in_stage_and_app(self) -> None:
        stage_src = (ROOT / "app" / "static" / "sim3d_stage.js").read_text(encoding="utf-8")
        app_src = (ROOT / "app" / "static" / "app.js").read_text(encoding="utf-8")
        # Confirmar que waitNextRenderedFrame existe y se resuelve después de renderer.render(scene, camera)
        self.assertIn("function waitNextRenderedFrame(", stage_src)
        self.assertIn("flushRenderedFrameWaiters();", stage_src)
        render_pos = stage_src.index("renderer.render(scene, camera);")
        flush_pos = stage_src.index("flushRenderedFrameWaiters();", render_pos)
        self.assertGreater(flush_pos, render_pos)
        # Confirmar que app.js espera el primer frame renderizado antes de confirmar sci3d_load y distingue los 3 estados
        self.assertIn("await simCtrl.waitNextRenderedFrame(incomingId, incomingRev", app_src)
        self.assertIn("stale_revision:", app_src)
        self.assertIn("effective_change", app_src)
        self.assertIn("no_op", stage_src)


if __name__ == "__main__":
    unittest.main()
