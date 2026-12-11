"""Regresión Commit 6 — Fidelidad visual, coordenadas físicas, discontinuidades, encuadre y opacidades.

Verifica a través de las entradas reales (`/api/sci3d/build`, `compile_scientific_scene`,
`sci3d_renderer.js`, `sim3d_stage.js`, `hologram.js`):
1. Esfera (R = 6.5 y R = 0.25): conserva coordenadas físicas 1:1:1 y unidades sin reescalar silenciosamente;
   cualquier exageración de escala explícita se declara en `coordinate_metadata` y `assumptions`.
2. Singularidades (`1/(x^2+y^2-1)`, `1/(x-0.5)`, `sqrt(1-x^2-y^2)`, curva `1/(t-1.5)`):
   se representan como huecos reales (cero paredes artificiales cruzando el polo) con muestreo adaptativo.
3. Trayectoria extensa (Lorenz sin comprimir + espiral R = 65):
   conserva escala física real, adapta encuadre y planos de recorte (`near`/`far`/`minDistance`/`maxDistance`)
   a los límites de la escena, y respeta opacidades por objeto en todos los modos de representación.
"""
from __future__ import annotations

import json
import math
import subprocess
import unittest
from pathlib import Path

from fastapi.testclient import TestClient

from app.cognitive.scientific_scene import compile_scientific_scene
from app.main import app

ROOT = Path(__file__).resolve().parent.parent


def _run_node(script: str) -> str:
    proc = subprocess.run(
        ["node", "--input-type=module"],
        input=script,
        cwd=str(ROOT),
        capture_output=True,
        text=True,
        encoding="utf-8",
        timeout=30,
        check=False,
    )
    if proc.returncode != 0:
        raise AssertionError(f"Node script failed ({proc.returncode}):\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}")
    return proc.stdout.strip()


class TestVisualFidelity(unittest.TestCase):
    def test_01_sphere_preserves_physical_radius_units_and_declared_exaggeration(self) -> None:
        with TestClient(app, base_url="http://127.0.0.1:8765") as client:
            # 1) Esfera grande (R = 6.5): antes se encogía silenciosamente a ~3.2
            r_big = client.post(
                "/api/sci3d/build",
                json={"prompt": "Genera una esfera de radio 6.5", "resolution": "standard", "request_id": "vf-sph-big"},
            )
            self.assertEqual(r_big.status_code, 200, r_big.text)
            sc = r_big.json()["scene"]
            cm = sc["coordinate_metadata"]
            self.assertTrue(cm["preserves_physical_coordinates"])
            self.assertFalse(cm["scale_exaggerated"])
            self.assertEqual(cm["scale_factors"], [1.0, 1.0, 1.0])
            self.assertTrue(cm["units"].get("length"))

            mesh = sc["geometries"][0]
            verts = mesh["vertices"]
            radii = [
                math.sqrt(verts[i] ** 2 + verts[i + 1] ** 2 + verts[i + 2] ** 2)
                for i in range(0, len(verts), 3)
            ]
            self.assertAlmostEqual(min(radii), 6.5, delta=0.05)
            self.assertAlmostEqual(max(radii), 6.5, delta=0.05)
            max_x = max(abs(verts[i]) for i in range(0, len(verts), 3))
            max_y = max(abs(verts[i + 1]) for i in range(0, len(verts), 3))
            max_z = max(abs(verts[i + 2]) for i in range(0, len(verts), 3))
            self.assertAlmostEqual(max_x, 6.5, delta=0.15)
            self.assertAlmostEqual(max_y, 6.5, delta=0.05)
            self.assertAlmostEqual(max_z, 6.5, delta=0.15)

            # 2) Esfera pequeña (R = 0.25): antes se inflaba silenciosamente a 2.4
            r_small = client.post(
                "/api/sci3d/build",
                json={"prompt": "Genera una esfera de radio 0.25", "resolution": "standard", "request_id": "vf-sph-small"},
            )
            self.assertEqual(r_small.status_code, 200, r_small.text)
            sc_s = r_small.json()["scene"]
            vs = sc_s["geometries"][0]["vertices"]
            r_s = [math.sqrt(vs[i] ** 2 + vs[i + 1] ** 2 + vs[i + 2] ** 2) for i in range(0, len(vs), 3)]
            self.assertAlmostEqual(max(r_s), 0.25, delta=0.02)
            self.assertFalse(sc_s["coordinate_metadata"]["scale_exaggerated"])

        # 3) Exageración explícita en Z -> DEBE declararse en coordinate_metadata y assumptions
        sc_ex = compile_scientific_scene(
            {
                "title": "Relieve con exageración vertical declarada",
                "representation_type": "explicit_surface",
                "units": {"length": "m", "time": "s"},
                "objects": [
                    {
                        "id": "relief_0",
                        "type": "explicit_surface",
                        "expr": "0.4*cos(x)*cos(y)",
                        "domain_x": [-3.0, 3.0],
                        "domain_y": [-3.0, 3.0],
                        "z_exaggeration": 2.5,
                    }
                ],
            }
        )
        cm_ex = sc_ex["coordinate_metadata"]
        self.assertTrue(cm_ex["scale_exaggerated"])
        self.assertFalse(cm_ex["preserves_physical_coordinates"])
        self.assertEqual(cm_ex["scale_factors"], [1.0, 1.0, 2.5])
        self.assertEqual(cm_ex["units"]["length"], "m")
        self.assertIn("2.5", cm_ex["exaggeration_note"])
        self.assertTrue(any("Exageración de escala" in a for a in sc_ex["assumptions"]))
        # Altura máxima física 0.4 * 2.5 = 1.0 en eje Y de Three.js
        vy_ex = sc_ex["geometries"][0]["vertices"][1::3]
        self.assertAlmostEqual(max(vy_ex), 1.0, delta=0.05)

    def test_02_singularity_rendered_as_real_gaps_and_adaptive_sampling(self) -> None:
        with TestClient(app, base_url="http://127.0.0.1:8765") as client:
            # 1) Singularidad anular z = 1 / (x^2 + y^2 - 1)
            r_ring = client.post(
                "/api/sci3d/build",
                json={"prompt": "z = 1 / (x^2 + y^2 - 1)", "resolution": "standard", "request_id": "vf-sing-ring"},
            )
            self.assertEqual(r_ring.status_code, 200, r_ring.text)
            sc_ring = r_ring.json()["scene"]
            self.assertTrue(sc_ring["diagnostics"]["all_finite"])
            cm_ring = sc_ring["coordinate_metadata"]
            self.assertGreater(cm_ring["masked_triangles"], 0)
            self.assertGreater(cm_ring["discontinuities_detected"], 0)
            self.assertTrue(cm_ring["adaptive_sampling"]["refined"])
            self.assertEqual(cm_ring["adaptive_sampling"]["reason"], "discontinuity_refinement")
            self.assertGreaterEqual(cm_ring["adaptive_sampling"]["grid"][0], 72)

            mesh_ring = sc_ring["geometries"][0]
            verts = mesh_ring["vertices"]
            self.assertTrue(all(math.isfinite(v) for v in verts))
            idx = mesh_ring["indices"]
            self.assertGreater(len(idx), 0)
            # Verificar que NINGÚN triángulo cruce la singularidad como una pared de salto de signo
            for t in range(0, len(idx), 3):
                ya = verts[idx[t] * 3 + 1]
                yb = verts[idx[t + 1] * 3 + 1]
                yc = verts[idx[t + 2] * 3 + 1]
                for u, v in ((ya, yb), (yb, yc), (yc, ya)):
                    if u * v < 0:
                        self.assertLess(abs(u - v), 6.0, f"Triángulo puentea singularidad: {u} -> {v}")

            # 2) Polo lineal z = 1 / (x - 0.5)
            r_pole = client.post(
                "/api/sci3d/build",
                json={"prompt": "z = 1 / (x - 0.5)", "resolution": "standard", "request_id": "vf-sing-pole"},
            )
            self.assertEqual(r_pole.status_code, 200, r_pole.text)
            sc_pole = r_pole.json()["scene"]
            self.assertGreater(sc_pole["coordinate_metadata"]["masked_triangles"], 0)
            v_p = sc_pole["geometries"][0]["vertices"]
            i_p = sc_pole["geometries"][0]["indices"]
            for t in range(0, len(i_p), 3):
                xs = [v_p[i_p[t + k] * 3] for k in range(3)]
                ys = [v_p[i_p[t + k] * 3 + 1] for k in range(3)]
                # Ningún triángulo debe cruzar x = 0.5 uniendo ramas positiva y negativa
                if min(xs) < 0.5 < max(xs):
                    self.fail(f"Triángulo cruza la asíntota x=0.5: xs={xs}, ys={ys}")

            # 3) Frontera de dominio real z = sqrt(1 - x^2 - y^2): sin falda falsa fuera de r=1
            r_dom = client.post(
                "/api/sci3d/build",
                json={"prompt": "z = sqrt(1 - x^2 - y^2)", "resolution": "standard", "request_id": "vf-dom-hemi"},
            )
            self.assertEqual(r_dom.status_code, 200, r_dom.text)
            sc_dom = r_dom.json()["scene"]
            self.assertGreater(sc_dom["coordinate_metadata"]["masked_triangles"], 0)
            v_d = sc_dom["geometries"][0]["vertices"]
            i_d = sc_dom["geometries"][0]["indices"]
            self.assertGreater(len(i_d), 0)
            for vi in set(i_d):
                r2 = v_d[vi * 3] ** 2 + v_d[vi * 3 + 2] ** 2
                self.assertLessEqual(r2, 1.02, f"Vértice triangulado fuera del dominio real r<=1: r²={r2}")

            # 4) Alta frecuencia suave -> muestreo adaptativo por curvatura sin huecos falsos
            r_hf = client.post(
                "/api/sci3d/build",
                json={"prompt": "z = sin(6*x)*cos(6*y)", "resolution": "standard", "request_id": "vf-hf"},
            )
            self.assertEqual(r_hf.status_code, 200, r_hf.text)
            sc_hf = r_hf.json()["scene"]
            self.assertEqual(sc_hf["coordinate_metadata"]["masked_triangles"], 0)
            self.assertTrue(sc_hf["coordinate_metadata"]["adaptive_sampling"]["refined"])
            self.assertEqual(sc_hf["coordinate_metadata"]["adaptive_sampling"]["reason"], "curvature_refinement")

            # 5) Curva 3D con polo -> line_segments con hueco real en t = 1.5
            r_cd = client.post(
                "/api/sci3d/build",
                json={"prompt": "r(t) = (t, 1/(t - 1.5), 0) t en [0, 3]", "resolution": "standard", "request_id": "vf-cdisc"},
            )
            self.assertEqual(r_cd.status_code, 200, r_cd.text)
            sc_cd = r_cd.json()["scene"]
            g_cd = sc_cd["geometries"][0]
            self.assertEqual(g_cd["kind"], "line_segments")
            self.assertGreater(sc_cd["coordinate_metadata"]["discontinuities_detected"], 0)
            vc = g_cd["vertices"]
            for s in range(0, len(vc), 6):
                x0, x1 = vc[s], vc[s + 3]
                if (x0 - 1.5) * (x1 - 1.5) < 0:
                    self.fail(f"Segmento de curva cruza la singularidad t=1.5: {x0} -> {x1}")

    def test_03_extensive_trajectory_clipping_and_material_opacities(self) -> None:
        with TestClient(app, base_url="http://127.0.0.1:8765") as client:
            # 1) Atractor de Lorenz conserva coordenadas físicas reales (z ~ [0, 48], sin comprimir a 2.7)
            r_lor = client.post(
                "/api/sci3d/build",
                json={"prompt": "Atractor de Lorenz", "resolution": "standard", "request_id": "vf-lorenz"},
            )
            self.assertEqual(r_lor.status_code, 200, r_lor.text)
            sc_lor = r_lor.json()["scene"]
            self.assertFalse(sc_lor["coordinate_metadata"]["scale_exaggerated"])
            vy_lor = sc_lor["geometries"][0]["vertices"][1::3]
            self.assertGreater(max(vy_lor), 35.0)
            self.assertGreater(sc_lor["coordinate_metadata"]["physical_bounds"]["radius"], 20.0)

            # 2) Trayectoria extensa r(t) = (65*cos(t), 65*sin(t), 2.5*t) t en [0, 31.4159]
            r_ext = client.post(
                "/api/sci3d/build",
                json={
                    "prompt": "r(t) = (65*cos(t), 65*sin(t), 2.5*t) t en [0, 31.4159]",
                    "resolution": "standard",
                    "request_id": "vf-ext-traj",
                },
            )
            self.assertEqual(r_ext.status_code, 200, r_ext.text)
            sc_ext = r_ext.json()["scene"]
            self.assertFalse(sc_ext["coordinate_metadata"]["scale_exaggerated"])
            v_ext = sc_ext["geometries"][0]["vertices"]
            self.assertGreater(max(abs(c) for c in v_ext), 64.0)
            self.assertGreater(sc_ext["coordinate_metadata"]["physical_bounds"]["radius"], 65.0)
            self.assertTrue(sc_ext["coordinate_metadata"]["adaptive_sampling"]["refined"])

        # 3) Verificar sintaxis JS en módulos 3D modificados
        for rel in ("app/static/sci3d_renderer.js", "app/static/sim3d_stage.js", "app/static/hologram.js"):
            chk = subprocess.run(["node", "--check", rel], cwd=str(ROOT), capture_output=True, text=True, check=False)
            self.assertEqual(chk.returncode, 0, f"node --check failed for {rel}: {chk.stderr}")

        # 4) Verificar en Node ESM: encuadre + planos de recorte (esfera chica, grande y trayectoria extensa) + opacidades
        sc_shells = compile_scientific_scene(
            {
                "title": "Cáscara translúcida sobre núcleo opaco",
                "representation_type": "parametric_surface",
                "objects": [
                    {
                        "id": "inner_core",
                        "type": "parametric_surface",
                        "x_expr": "2.0*sin(v)*cos(u)",
                        "y_expr": "2.0*sin(v)*sin(u)",
                        "z_expr": "2.0*cos(v)",
                        "u_range": [0.0, 2.0 * math.pi],
                        "v_range": [0.0, math.pi],
                        "opacity": 1.0,
                        "nu": 20,
                        "nv": 16,
                    },
                    {
                        "id": "outer_shell",
                        "type": "parametric_surface",
                        "x_expr": "6.5*sin(v)*cos(u)",
                        "y_expr": "6.5*sin(v)*sin(u)",
                        "z_expr": "6.5*cos(v)",
                        "u_range": [0.0, 2.0 * math.pi],
                        "v_range": [0.0, math.pi],
                        "opacity": 0.25,
                        "nu": 20,
                        "nv": 16,
                    },
                ],
            }
        )

        payload_json = json.dumps({"shells": sc_shells, "ext": sc_ext})
        js = f"""
import {{ buildOrUpdateDynamicGroup, applyRepresentationMode, computeCameraFraming }} from './app/static/sci3d_renderer.js';

const data = {payload_json};

// A) Opacidades por objeto + modos de representación
const built = buildOrUpdateDynamicGroup(null, data.shells);
const innerMesh = built.group.children[0].children.find((c) => c.name.endsWith('__solid'));
const outerMesh = built.group.children[1].children.find((c) => c.name.endsWith('__solid'));

if (Math.abs(innerMesh.material.opacity - 1.0) > 1e-4 || innerMesh.material.transparent !== false || innerMesh.material.depthWrite !== true) {{
  throw new Error('Inner opaque mesh properties wrong: ' + JSON.stringify({{ op: innerMesh.material.opacity, tr: innerMesh.material.transparent, dw: innerMesh.material.depthWrite }}));
}}
if (Math.abs(outerMesh.material.opacity - 0.25) > 1e-4 || outerMesh.material.transparent !== true || outerMesh.material.depthWrite !== false || outerMesh.renderOrder !== 2) {{
  throw new Error('Outer translucent mesh properties wrong: ' + JSON.stringify({{ op: outerMesh.material.opacity, tr: outerMesh.material.transparent, dw: outerMesh.material.depthWrite, ro: outerMesh.renderOrder }}));
}}

// Cambiar a modo transparente: NO debe hacer la cáscara 0.25 más opaca (debe quedar <= 0.25)
applyRepresentationMode(built.group, 'transparent');
if (Math.abs(outerMesh.material.opacity - 0.25) > 1e-4 || Math.abs(innerMesh.material.opacity - 0.34) > 1e-4) {{
  throw new Error('Transparent mode did not respect lower per-object opacity: ' + JSON.stringify({{ outer: outerMesh.material.opacity, inner: innerMesh.material.opacity }}));
}}
// Regresar a sólido: restaura exactitud de opacidad y depthWrite
applyRepresentationMode(built.group, 'solid');
if (Math.abs(outerMesh.material.opacity - 0.25) > 1e-4 || outerMesh.material.depthWrite !== false || Math.abs(innerMesh.material.opacity - 1.0) > 1e-4 || innerMesh.material.depthWrite !== true) {{
  throw new Error('Solid mode failed to restore original opacities');
}}

// B) Encuadre y planos de recorte para esfera R=6.5, esfera pequeña R=0.25 y trayectoria extensa R>65
const frShell = computeCameraFraming(built.group, {{ fovDeg: 44, aspect: 1.6 }});
if (frShell.radius < 6.4 || frShell.far <= frShell.distance + frShell.radius * 2 || frShell.far / frShell.near > 5e5 + 1) {{
  throw new Error('Shell framing invalid: ' + JSON.stringify(frShell));
}}

const frSmall = computeCameraFraming({{ min: [-0.25, -0.25, -0.25], max: [0.25, 0.25, 0.25] }}, {{ fovDeg: 44, aspect: 1.6 }});
if (frSmall.near > 0.02 || frSmall.minDistance > 0.35 || frSmall.distance < 0.6) {{
  throw new Error('Small sphere framing invalid: ' + JSON.stringify(frSmall));
}}

const builtExt = buildOrUpdateDynamicGroup(null, data.ext);
const frExt = computeCameraFraming(builtExt.group, {{ fovDeg: 44, aspect: 1.6 }});
if (frExt.radius < 65 || frExt.far < 1500 || frExt.maxDistance < 300 || frExt.distance <= frExt.radius || frExt.far / frExt.near > 5e5 + 1) {{
  throw new Error('Extensive trajectory framing invalid: ' + JSON.stringify(frExt));
}}
console.log('VISUAL_FIDELITY_JS_OK', JSON.stringify({{ shellR: frShell.radius, shellFar: frShell.far, extR: frExt.radius, extFar: frExt.far, extNear: frExt.near }}));
"""
        out = _run_node(js)
        self.assertIn("VISUAL_FIDELITY_JS_OK", out)


if __name__ == "__main__":
    unittest.main()
