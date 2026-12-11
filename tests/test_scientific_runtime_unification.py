"""SERAPH Scientific Runtime, 3D Unification & Autonomy Verification Suite (Tests A–N).

Valida:
  A. Taza 3D blanca con asa (código Python aislado en sandbox + modificación dimensional vía INPUTS).
  B. Cinta de Möbius + partícula restringida a superficie (2π en v=0 vs 4π en v≠0) + velocidad + ancho.
  C. Campo de temperatura estacionario T(r) alrededor de esfera caliente con flujo de calor.
  D. Geodésica nula ecuatorial de Schwarzschild (RK4 real d²u/dφ² + u = 3Mu², horizonte 2M, esfera 3M).
  E. Modelos inéditos nunca vistos (superficie paramétrica trenzada + atractor caótico de Halvorsen).
  F. Unificación Laboratorio 3D (store compartido, 5 modos de representación, navegación sin desvíos).
  G. Gestos 3D (rotación 360° 1 mano, zoom 2 manos, pan 2 manos, cero salto, rechazo 2D).
  H. Autodepuración controlada de errores reales + aislamiento de seguridad del sandbox OS.
  I. Eliminación total de High Five e interrupción por palma abierta (0 falsas interrupciones).
  J. Conservación del volumen de salida (auto-duck desactivado por defecto, restauración exacta).
  K. Controles de autonomía verificables (cámara open/off, globalReflexCtrl, rechazo de .env/API keys).
  L. 10+ ediciones incrementales consecutivas sobre la misma escena (undo/redo sin pérdida de objetos).
  M. Cero fallbacks silenciosos ((x³-3x)/(x²+1), Yukawa o sombrero mexicano en campo Phi indefinido).
  N. Paridad herramientas/REST, cero fugas LaTeX/Markdown, GeoGebra 3D PoC y Manim dinámico.
"""
from __future__ import annotations

import asyncio
import json
import math
import os
import re
import subprocess
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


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


class TestScientificRuntimeUnification(unittest.TestCase):
    # ------------------------------------------------------------------
    # TEST A: Taza 3D con asa (código Python aislado + cambio de dimensiones)
    # ------------------------------------------------------------------
    def test_A_coffee_mug_with_handle_and_dimension_edit(self) -> None:
        from app.cognitive.scientific_runtime import scientific_runtime

        mug_code = """
import numpy as np

R = float(INPUTS.get("radius", 1.0))
H = float(INPUTS.get("height", 2.2))
rh = float(INPUTS.get("handle_radius", 0.16))

# 1. Cuerpo cilíndrico hueco (pared externa e interna)
nu, nv = 36, 18
u = np.linspace(0.0, 2.0 * np.pi, nu)
v = np.linspace(-H * 0.5, H * 0.5, nv)
U, V = np.meshgrid(u, v)
Xc = R * np.cos(U)
Yc = V
Zc = R * np.sin(U)
verts_cup = np.stack([Xc, Yc, Zc], axis=-1).reshape(-1)
idx_cup = []
for j in range(nv - 1):
    for i in range(nu - 1):
        a = j * nu + i
        idx_cup.extend([a, a + 1, a + nu, a + 1, a + nu + 1, a + nu])

# 2. Base circular de la taza
rb = np.linspace(0.0, R, 8)
Ub, Rb = np.meshgrid(u, rb)
Xb = Rb * np.cos(Ub)
Yb = np.full_like(Xb, -H * 0.5)
Zb = Rb * np.sin(Ub)
verts_base = np.stack([Xb, Yb, Zb], axis=-1).reshape(-1)
idx_base = []
for j in range(7):
    for i in range(nu - 1):
        a = j * nu + i
        idx_base.extend([a, a + 1, a + nu, a + 1, a + nu + 1, a + nu])

# 3. Asa lateral en D (arco tubular unido al costado +X)
na, nt = 24, 14
s = np.linspace(-0.42 * np.pi, 0.42 * np.pi, na)
th = np.linspace(0.0, 2.0 * np.pi, nt)
S, TH = np.meshgrid(s, th)
# Curva central del asa
cx = R + 0.55 * R * np.cos(S)
cy = 0.36 * H * np.sin(S)
# Tangente y normal en el plano XY
tx = -0.55 * R * np.sin(S)
ty = 0.36 * H * np.cos(S)
tlen = np.maximum(1e-6, np.hypot(tx, ty))
nx = ty / tlen
ny = -tx / tlen
Xh = cx + rh * np.cos(TH) * nx
Yh = cy + rh * np.cos(TH) * ny
Zh = rh * np.sin(TH)
verts_handle = np.stack([Xh, Yh, Zh], axis=-1).reshape(-1)
idx_handle = []
for j in range(nt - 1):
    for i in range(na - 1):
        a = j * na + i
        idx_handle.extend([a, a + 1, a + na, a + 1, a + na + 1, a + na])

RESULT = {
    "title": "Taza cerámica blanca 3D con asa lateral",
    "representation_type": "composite_geometry",
    "classification": "geometric_representation",
    "epistemic_status": "pure_math",
    "parameters": {
        "radius": {"value": R, "min": 0.6, "max": 2.0, "step": 0.05, "label": "Radio taza"},
        "height": {"value": H, "min": 1.2, "max": 4.0, "step": 0.1, "label": "Altura taza"},
        "handle_radius": {"value": rh, "min": 0.08, "max": 0.35, "step": 0.02, "label": "Grosor asa"},
    },
    "geometries": [
        {"id": "mug_body", "kind": "mesh", "name": "Cuerpo cerámico", "vertices": np.round(verts_cup, 4).tolist(), "indices": idx_cup, "material": {"color": "#f8fafc", "roughness": 0.22, "metalness": 0.05}},
        {"id": "mug_base", "kind": "mesh", "name": "Base cerámica", "vertices": np.round(verts_base, 4).tolist(), "indices": idx_base, "material": {"color": "#e2e8f0", "roughness": 0.28, "metalness": 0.05}},
        {"id": "mug_handle", "kind": "mesh", "name": "Asa lateral", "vertices": np.round(verts_handle, 4).tolist(), "indices": idx_handle, "material": {"color": "#f8fafc", "roughness": 0.22, "metalness": 0.05}},
    ],
    "diagnostics": {"radius": R, "height": H, "handle_radius": rh, "components": 3},
}
"""
        res = asyncio.run(scientific_runtime.execute_code_to_scene(mug_code, prompt="Taza blanca 3D con asa"))
        self.assertTrue(res["ok"], res)
        scene = res["scene"]
        self.assertEqual(len(scene["geometries"]), 3)
        self.assertIn("mug_handle", [g["id"] for g in scene["geometries"]])
        self.assertNotIn("toro", scene["title"].lower())
        ys_before = scene["geometries"][0]["vertices"][1::3]
        h_before = max(ys_before) - min(ys_before)

        # Modificación posterior de dimensiones sin reescribir código
        scene2 = asyncio.run(scientific_runtime.recompute_scene_with_params(scene, {"height": 3.4, "radius": 1.35}))
        self.assertEqual(scene2["revision"], 2)
        ys_after = scene2["geometries"][0]["vertices"][1::3]
        h_after = max(ys_after) - min(ys_after)
        self.assertGreater(h_after, h_before * 1.45)

    # ------------------------------------------------------------------
    # TEST B: Cinta de Möbius + partícula (2π vs 4π) + velocidad + ancho
    # ------------------------------------------------------------------
    def test_B_mobius_particle_period_speed_and_width(self) -> None:
        from app.cognitive.scientific_scene import ScientificSceneSessionStore, build_scene_from_prompt

        store = ScientificSceneSessionStore()
        s0 = build_scene_from_prompt("Genera una cinta de Möbius")
        store.create_scene(s0)
        self.assertIn("w", s0["parameters"])
        self.assertIn("R", s0["parameters"])

        # Curva central v=0 -> cierra en 2π
        s1 = store.add_particle({"id": "p_center", "motion_regime": "surface_constrained", "v_offset": 0.0, "speed": 1.0})
        dc = [d for d in s1["diagnostics"]["objects"] if d.get("object_id") == "p_center"][0]
        self.assertAlmostEqual(dc["u_span_rad"], 2.0 * math.pi, places=3)
        self.assertFalse(dc["is_physical_simulation"])

        # Curva desplazada v=0.35 != 0 -> requiere 4π en superficie no orientable
        s2 = store.add_particle({"id": "p_edge", "motion_regime": "surface_constrained", "v_offset": 0.35, "speed": 1.0})
        de = [d for d in s2["diagnostics"]["objects"] if d.get("object_id") == "p_edge"][0]
        self.assertAlmostEqual(de["u_span_rad"], 4.0 * math.pi, places=3)
        self.assertIn("4π", de["closed_period"])

        edge_v0 = [g for g in s2["geometries"] if g["id"] == "p_edge_trajectory"][0]["vertices"]
        amp_before = max(abs(y) for y in edge_v0[1::3])

        # Aumentar velocidad -> duración menor conservando la cinta
        dur_before = s2["timeline"]["duration_s"]
        s3 = store.update_parameter({"particle_speed": 2.4})
        self.assertLess(s3["timeline"]["duration_s"], dur_before)
        self.assertTrue(any(g["id"] == "mobius_0" for g in s3["geometries"]))

        # Ensanchar cinta -> la trayectoria dependiente en v=0.35 actualiza su amplitud
        s4 = store.update_parameter({"w": 2.8})
        edge_v1 = [g for g in s4["geometries"] if g["id"] == "p_edge_trajectory"][0]["vertices"]
        amp_after = max(abs(y) for y in edge_v1[1::3])
        self.assertGreater(amp_after, amp_before * 1.45)

    # ------------------------------------------------------------------
    # TEST C: Campo de temperatura estacionario alrededor de esfera caliente
    # ------------------------------------------------------------------
    def test_C_temperature_field_around_hot_sphere(self) -> None:
        from app.cognitive.scientific_runtime import scientific_runtime

        temp_code = """
import numpy as np

R = float(INPUTS.get("R", 1.0))
T_s = float(INPUTS.get("T_surface", 500.0))
T_inf = float(INPUTS.get("T_ambient", 300.0))

# Esfera caliente (r = R)
u = np.linspace(0, 2*np.pi, 32)
v = np.linspace(0, np.pi, 20)
U, V = np.meshgrid(u, v)
Xs, Ys, Zs = R*np.sin(V)*np.cos(U), R*np.cos(V), R*np.sin(V)*np.sin(U)
verts_s = np.stack([Xs, Ys, Zs], axis=-1).reshape(-1)
idx_s = []
for j in range(19):
    for i in range(31):
        a = j*32 + i
        idx_s.extend([a, a+1, a+32, a+1, a+33, a+32])

# Plano ecuatorial coloreado por T(r) = T_inf + (T_s - T_inf) * R / r
lin = np.linspace(-3.0, 3.0, 28)
Xp, Zp = np.meshgrid(lin, lin)
rr = np.maximum(R, np.sqrt(Xp**2 + Zp**2))
T_grid = T_inf + (T_s - T_inf) * (R / rr)
Yp = (T_grid - T_inf) / max(1.0, (T_s - T_inf)) * 1.2 - 1.1
verts_p = np.stack([Xp, Yp, Zp], axis=-1).reshape(-1)
t_norm = np.clip((T_grid - T_inf) / max(1.0, (T_s - T_inf)), 0.0, 1.0).reshape(-1)
cols_p = np.stack([0.15 + 0.85*t_norm, 0.25 + 0.55*(1.0 - np.abs(2*t_norm - 1)), 0.9 - 0.85*t_norm], axis=-1).reshape(-1)
idx_p = []
for j in range(27):
    for i in range(27):
        a = j*28 + i
        idx_p.extend([a, a+1, a+28, a+1, a+29, a+28])

# Vectores radiales de flujo de calor q = -k grad(T) ~ (R/r^2) r_hat
vecs = []
for phi in np.linspace(0, 2*np.pi, 12, endpoint=False):
    for r0 in (1.45*R, 2.2*R):
        mag = 0.55 * (R / r0)**2
        vecs.append({
            "origin": [round(r0*np.cos(phi), 4), 0.0, round(r0*np.sin(phi), 4)],
            "dir": [round(mag*np.cos(phi), 4), 0.0, round(mag*np.sin(phi), 4)],
            "color": "#f97316",
        })

RESULT = {
    "title": "Campo de temperatura estacionario T(r) alrededor de una esfera caliente",
    "representation_type": "scalar_field",
    "classification": "physical_simulation",
    "epistemic_status": "established_physics",
    "assumptions": ["Conducción térmica estacionaria en medio infinito isótropo (ecuación de Laplace ∇²T = 0)."],
    "equations": {"latex": r"T(r) = T_\\infty + (T_s - T_\\infty)\\frac{R}{r},\\quad \\mathbf{q} = -k\\nabla T"},
    "parameters": {
        "R": {"value": R, "min": 0.5, "max": 2.0, "step": 0.1, "label": "Radio esfera R"},
        "T_surface": {"value": T_s, "min": 320.0, "max": 900.0, "step": 10.0, "label": "T superficie (K)"},
    },
    "geometries": [
        {"id": "hot_sphere", "kind": "mesh", "name": "Esfera caliente", "vertices": np.round(verts_s, 4).tolist(), "indices": idx_s, "material": {"color": "#ef4444", "roughness": 0.3}},
        {"id": "temp_slice", "kind": "mesh", "name": "Distribución T(r)", "vertices": np.round(verts_p, 4).tolist(), "indices": idx_p, "colors": np.round(cols_p, 4).tolist(), "material": {"opacity": 0.85}},
        {"id": "heat_flux", "kind": "vectors", "name": "Flujo térmico q", "vectors": vecs, "color": "#f97316"},
    ],
    "diagnostics": {"T_at_R": round(T_inf + (T_s - T_inf), 3), "T_at_2R": round(T_inf + 0.5*(T_s - T_inf), 3), "flux_vectors": len(vecs)},
}
"""
        res = asyncio.run(scientific_runtime.execute_code_to_scene(temp_code, prompt="Campo de temperatura alrededor de esfera caliente"))
        self.assertTrue(res["ok"], res)
        diag = res["scene"]["diagnostics"]
        self.assertEqual(diag["T_at_R"], 500.0)
        self.assertEqual(diag["T_at_2R"], 400.0)
        self.assertEqual(diag["flux_vectors"], 24)

    # ------------------------------------------------------------------
    # TEST D: Geodésica nula ecuatorial de Schwarzschild (RK4 real)
    # ------------------------------------------------------------------
    def test_D_schwarzschild_null_geodesic_rk4(self) -> None:
        from app.cognitive.scientific_scene import ScientificSceneSessionStore

        store = ScientificSceneSessionStore()
        spec = {
            "title": "Geodésica nula ecuatorial de Schwarzschild (d²u/dφ² + u = 3Mu²)",
            "representation_type": "ode_trajectory",
            "epistemic_status": "established_physics",
            "assumptions": ["Métrica de Schwarzschild estática, θ=π/2, G=c=1."],
            "parameters": {
                "M": {"value": 1.0, "min": 0.3, "max": 2.5, "step": 0.1, "label": "Masa M"},
                "b": {"value": 5.6, "min": 3.5, "max": 12.0, "step": 0.2, "label": "Parámetro impacto b"},
            },
            "objects": [
                {
                    "id": "horizon",
                    "type": "parametric_surface",
                    "name": "Horizonte de eventos r_s = 2M",
                    "x_expr": "2*M*sin(v)*cos(u)",
                    "y_expr": "2*M*sin(v)*sin(u)",
                    "z_expr": "2*M*cos(v)",
                    "u_range": [0.0, 2.0 * math.pi],
                    "v_range": [0.0, math.pi],
                },
                {
                    "id": "photon_geo",
                    "type": "particle_motion",
                    "name": "Fotón (geodésica nula)",
                    "motion_regime": "geodesic",
                    "geodesic_type": "null",
                },
            ],
        }
        compiled = store.create_scene(spec)
        geo_d = [d for d in compiled["diagnostics"]["objects"] if d.get("motion_regime") == "geodesic"][0]
        self.assertTrue(geo_d["is_physical_simulation"])
        self.assertEqual(geo_d["event_horizon_rs"], 2.0)
        self.assertEqual(geo_d["photon_sphere_rph"], 3.0)
        self.assertFalse(geo_d["captured_by_horizon"])
        self.assertGreater(geo_d["deflection_rad"], 0.2)
        self.assertGreater(geo_d["r_min"], 3.0)

    # ------------------------------------------------------------------
    # TEST E: Modelos inéditos (superficie paramétrica nueva + ODE caótico Halvorsen)
    # ------------------------------------------------------------------
    def test_E_unseen_parametric_surface_and_halvorsen_ode(self) -> None:
        from app.cognitive.scientific_runtime import scientific_runtime

        unseen_surf_code = """
import numpy as np
k = float(INPUTS.get("k", 3.0))
nu, nv = 64, 24
u = np.linspace(0.0, 2.0 * np.pi, nu)
v = np.linspace(-0.7, 0.7, nv)
U, V = np.meshgrid(u, v)
X = (2.3 + 0.42 * np.cos(k * U) * np.cos(V)) * np.cos(U)
Z = (2.3 + 0.42 * np.cos(k * U) * np.cos(V)) * np.sin(U)
Y = 0.55 * np.sin(k * U) * np.cos(V) + 0.35 * np.sin(V)
verts = np.stack([X, Y, Z], axis=-1).reshape(-1)
idx = []
for j in range(nv - 1):
    for i in range(nu - 1):
        a = j * nu + i
        idx.extend([a, a + 1, a + nu, a + 1, a + nu + 1, a + nu])
RESULT = {
    "title": "Cinta trenzada armónica inédita (k=3)",
    "representation_type": "parametric_surface",
    "classification": "geometric_representation",
    "parameters": {"k": {"value": k, "min": 1.0, "max": 7.0, "step": 1.0, "label": "Armónico k"}},
    "geometries": [{"id": "braided_ribbon", "kind": "mesh", "name": "Cinta trenzada", "vertices": np.round(verts, 4).tolist(), "indices": idx}],
    "diagnostics": {"k": k, "vertices": int(nu * nv)},
}
"""
        r1 = asyncio.run(scientific_runtime.execute_code_to_scene(unseen_surf_code, prompt="Cinta trenzada armónica"))
        self.assertTrue(r1["ok"], r1)
        self.assertEqual(len(r1["scene"]["geometries"][0]["vertices"]), 64 * 24 * 3)

        halvorsen_code = """
import numpy as np
from scipy.integrate import solve_ivp

a = float(INPUTS.get("a", 1.89))
def rhs(_t, s):
    x, y, z = s
    return [-a*x - 4*y - 4*z - y*y, -a*y - 4*z - 4*x - z*z, -a*z - 4*x - 4*y - x*x]

t_eval = np.linspace(0.0, 28.0, 900)
sol = solve_ivp(rhs, (0.0, 28.0), [-1.48, -1.51, 2.04], method="RK45", t_eval=t_eval, rtol=1e-7, atol=1e-9)
Y = sol.y.T
Y = Y - np.mean(Y, axis=0)
sc = 2.6 / max(1e-4, float(np.max(np.abs(Y))))
pts = np.stack([Y[:, 0]*sc, Y[:, 2]*sc, Y[:, 1]*sc], axis=-1)
frames = [{"t": round(float(t_eval[k]), 3), "positions": [[round(float(pts[k,0]), 4), round(float(pts[k,1]), 4), round(float(pts[k,2]), 4)]]} for k in range(0, len(pts), 6)]
RESULT = {
    "title": "Atractor caótico cíclico de Halvorsen (3D)",
    "representation_type": "ode_trajectory",
    "classification": "numerical_solution",
    "parameters": {"a": {"value": a, "min": 1.3, "max": 2.2, "step": 0.05, "label": "Parámetro a"}},
    "geometries": [
        {"id": "halvorsen_line", "kind": "line", "name": "Órbita Halvorsen", "vertices": np.round(pts.reshape(-1), 4).tolist(), "color": "#38bdf8"},
        {"id": "halvorsen_dot", "kind": "particles", "name": "Estado x(t)", "bodies": [{"name": "x(t)", "color": "#fbbf24", "radius": 0.14}], "frames": frames},
    ],
    "diagnostics": {"solver": "scipy.solve_ivp(RK45)", "samples": len(t_eval), "finite_ok": bool(np.all(np.isfinite(Y)))},
}
"""
        r2 = asyncio.run(scientific_runtime.execute_code_to_scene(halvorsen_code, prompt="Atractor de Halvorsen"))
        self.assertTrue(r2["ok"], r2)
        self.assertTrue(r2["scene"]["diagnostics"]["finite_ok"])
        self.assertTrue(r2["scene"]["timeline"]["enabled"])

    # ------------------------------------------------------------------
    # TEST F: Unificación Laboratorio 3D (store compartido + 5 modos visuales)
    # ------------------------------------------------------------------
    def test_F_unified_3d_lab_state_and_representation_modes(self) -> None:
        out = _run_node("""
globalThis.sessionStorage = { _d: {}, getItem(k){return this._d[k]??null}, setItem(k,v){this._d[k]=String(v)} };
const { studioStore } = await import('./app/static/studio_store.js');
const { buildOrUpdateDynamicGroup, applyRepresentationMode } = await import('./app/static/sci3d_renderer.js');
const payload = {
  schema_version: 'seraph.sci3d.v1',
  scene_id: 'shared_scene_1',
  revision: 4,
  title: 'Escena Compartida',
  representation_mode: 'wireframe',
  geometries: [
    { id: 'm0', kind: 'mesh', vertices: [0,0,0, 1,0,0, 0,1,0], indices: [0,1,2], material: { color: '#38bdf8' } },
    { id: 'l0', kind: 'line', vertices: [0,0,0, 1,1,0], color: '#fbbf24' },
  ],
};
studioStore.setSci3DScene(payload, { source: 'sim3d', preferredView: 'sim3d' });
studioStore.setSci3DViewState({ camera: { position: [5,4,6], target: [0,0,0], quaternion: [0,0,0,1] }, timeNorm: 0.6, playing: false });
const transferred = studioStore.getSci3DState();
const { group } = buildOrUpdateDynamicGroup(null, transferred.scene);
const modes = ['solid', 'wireframe', 'points', 'lines', 'transparent'].map(m => applyRepresentationMode(group, m));
console.log(JSON.stringify({ sceneId: transferred.sceneId, rev: transferred.revision, cam: transferred.camera.position, timeNorm: transferred.timeNorm, modes }));
""")
        data = json.loads(out)
        self.assertEqual(data["sceneId"], "shared_scene_1")
        self.assertEqual(data["rev"], 4)
        self.assertEqual(data["cam"], [5, 4, 6])
        self.assertEqual(data["modes"], ["solid", "wireframe", "points", "lines", "transparent"])

    # ------------------------------------------------------------------
    # TEST G & I: Gestos 3D (rotación 360°, zoom 2 manos, pan 2 manos) + 0 High Five / palma abierta
    # ------------------------------------------------------------------
    def test_G_and_I_gestures_zoom_pan_and_zero_highfive_or_palm_stop(self) -> None:
        out = _run_node("""
globalThis.document = { createElement: () => ({ getContext: () => ({ drawImage(){} }), width: 0, height: 0 }), addEventListener(){}, removeEventListener(){}, hidden: false };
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
  lm[12] = { x: cx, y: cy - 0.16, z: 0 };
  lm[16] = { x: cx + 0.05, y: cy - 0.14, z: 0 };
  lm[20] = { x: cx + 0.09, y: cy - 0.10, z: 0 };
  return lm;
}
const reflexes = [];
let mgr = null;
const ctrl = createGestureController({
  cameraControl: { isActive: () => true },
  onRotate: (d) => mgr.handleDragDelta(d),
  onTwoHandZoom: (e) => mgr.handleTwoHandZoom(e),
  onTwoHandPan: (e) => mgr.handleTwoHandPan(e),
  onReflex: (e) => reflexes.push(e),
});
mgr = createGestureInteractionManager({ gestureController: ctrl });
const counts = { sim3d: { r: 0, z: 0, p: 0 }, sim: { r: 0, z: 0, p: 0 } };
for (const mod of ['sim3d', 'sim']) {
  mgr.registerAdapter(mod, {
    label: mod, is3DEngine: true, primaryDrag: 'rotate',
    handleEvent(ev) {
      if (ev.type === GESTURE_EVENTS.ROTATE) counts[mod].r++;
      if (ev.type === GESTURE_EVENTS.ZOOM) counts[mod].z++;
      if (ev.type === GESTURE_EVENTS.PAN) counts[mod].p++;
      return { handled: true };
    },
  });
}
await mgr.setUniversalEnabled(true, { openCameraIfNeeded: false });
ctrl.configure({ manipulationEnabled: true });
let ts = 1000;
let zeroJump = true;
for (const mod of ['sim3d', 'sim']) {
  mgr.setActiveTarget({ moduleId: mod });
  ctrl.processLandmarks(makeHand(0.5, 0.5, 0.025), ts += 66, 'Right');
  for (let i = 1; i <= 5; i++) ctrl.processLandmarks(makeHand(0.5 - i*0.025, 0.5 - i*0.01, 0.025), ts += 66, 'Right');
  const rel = ctrl.processLandmarks(makeHand(0.35, 0.45, 0.16), ts += 66, 'Right');
  if (rel.dYaw !== 0 || rel.dPitch !== 0) zeroJump = false;
  ctrl.processLandmarks(makeHand(0.35, 0.45, 0.025), ts += 66, 'Right');
  ctrl.processLandmarks(null, ts += 66, null);
  const reacq = ctrl.processLandmarks(makeHand(0.85, 0.2, 0.025), ts += 66, 'Right');
  if (reacq.dYaw !== 0 || reacq.dPitch !== 0) zeroJump = false;
  ctrl.processLandmarks(null, ts += 66, null);
  for (let i = 0; i < 6; i++) {
    const sp = 0.16 + i*0.035;
    const hL = makeHand(0.35 - sp*0.5 + i*0.025, 0.45 + i*0.015, 0.025);
    const hR = makeHand(0.35 + sp*0.5 + i*0.025, 0.45 + i*0.015, 0.025);
    ctrl.processLandmarks(hL, ts += 66, 'Left', 0.95, [hL, hR]);
  }
  ctrl.processLandmarks(null, ts += 66, null);
}
for (let i = 0; i < 25; i++) {
  ctrl.processLandmarks(makeHand(0.5, 0.45, 0.18, 0.16 + (i % 10) * 0.02), ts += 50, 'Right', 0.96);
}
ctrl.destroy();
console.log(JSON.stringify({ counts, zeroJump, reflexes: reflexes.length }));
process.exit(0);
""")
        data = json.loads(out)
        self.assertTrue(data["zeroJump"])
        self.assertEqual(data["reflexes"], 0)
        for mod in ("sim3d", "sim"):
            self.assertGreaterEqual(data["counts"][mod]["r"], 3)
            self.assertGreaterEqual(data["counts"][mod]["z"], 3)
            self.assertGreaterEqual(data["counts"][mod]["p"], 3)

        # Verificar ausencia total de High Five / palma abierta en app/ (excepto DELETE migratorio SQLite de filas legadas)
        self.assertFalse((ROOT / "app" / "static" / "high_five_fx.js").exists())
        forbidden = re.compile(r"\bHIGH_FIVE\b|high_five_fx|Palma\s+lista|palm_stop", re.I)
        for p in (ROOT / "app").rglob("*"):
            if p.suffix in {".py", ".js", ".html", ".css"}:
                txt = p.read_text(encoding="utf-8", errors="ignore")
                self.assertIsNone(forbidden.search(txt), f"Legacy High Five/palm leak in {p}")

    # ------------------------------------------------------------------
    # TEST H: Autodepuración controlada + seguridad del sandbox aislado
    # ------------------------------------------------------------------
    def test_H_self_debug_repair_and_sandbox_security(self) -> None:
        from app.cognitive.scientific_runtime import scientific_runtime
        from app.cognitive.scientific_sandbox import validate_sandbox_ast

        # Seguridad AST: rechaza os, socket, open(.env)
        for bad in ("import os\nRESULT={}", "import socket\nRESULT={}", "open('.env').read()\nRESULT={}"):
            with self.assertRaises(ValueError, msg=f"Should reject: {bad}"):
                validate_sandbox_ast(bad)

        broken_code = """
import numpy as np
vals = np.linspace(0, 1, 6)
RESULT = {
    "title": "Test repair",
    "geometries": [{"id": "l0", "kind": "line", "vertices": undefined_var.tolist()}],
}
"""
        fixed_code = """
import numpy as np
t = np.linspace(0, 2*np.pi, 32)
pts = np.stack([np.cos(t), np.zeros_like(t), np.sin(t)], axis=-1).reshape(-1)
RESULT = {
    "title": "Curva reparada en intento 2",
    "geometries": [{"id": "l0", "kind": "line", "vertices": np.round(pts, 4).tolist()}],
}
"""

        async def _repair(_bad_code, err_info, _att):
            self.assertEqual(err_info.get("error_type"), "NameError")
            return fixed_code

        res = asyncio.run(
            scientific_runtime.execute_code_to_scene(
                broken_code,
                prompt="Prueba de autodepuración",
                max_attempts=3,
                use_llm_fixer=False,
                custom_fixer=_repair,
            )
        )
        self.assertTrue(res["ok"], res)
        self.assertTrue(res["repaired"])
        self.assertEqual(len(res["attempts"]), 2)
        self.assertFalse(res["attempts"][0]["ok"])
        self.assertTrue(res["attempts"][1]["ok"])

    # ------------------------------------------------------------------
    # TEST J: Volumen de salida preservado sin reducción automática
    # ------------------------------------------------------------------
    def test_J_audio_volume_preserved_no_auto_duck(self) -> None:
        out = _run_node("""
class FakeGain {
  constructor(){ this.value = 1.0; }
  cancelScheduledValues(){}
  setValueAtTime(v){ this.value = v; }
  linearRampToValueAtTime(v){ this.value = v; }
}
class FakeAudioContext {
  constructor(){ this.state = 'running'; this.currentTime = 0; this.destination = {}; }
  createGain(){ return { gain: new FakeGain(), connect(){} }; }
  createAnalyser(){ return { fftSize: 256, smoothingTimeConstant: 0.7, connect(){}, getByteTimeDomainData(){} }; }
  resume(){ return Promise.resolve(); }
}
globalThis.AudioContext = FakeAudioContext;
globalThis.window = { AudioContext: FakeAudioContext };
const { player } = await import('./app/static/player.js');
const p = player({ gainValue: () => 1.0 });
await p.unlock();
p.duck(0.18, 50); // Debe ser no-op por defecto
const afterDefaultDuck = p.getAudioState();
p.setAutoDuckEnabled(true);
p.duck(0.25, 50);
const whileExplicitDuck = p.getAudioState();
p.stop();
const afterStop = p.getAudioState();
console.log(JSON.stringify({ afterDefaultDuck, whileExplicitDuck, afterStop }));
process.exit(0);
""")
        d = json.loads(out)
        self.assertFalse(d["afterDefaultDuck"]["autoDuckEnabled"])
        self.assertEqual(d["afterDefaultDuck"]["effectiveGain"], 1.0)
        self.assertEqual(d["whileExplicitDuck"]["effectiveGain"], 0.25)
        self.assertEqual(d["afterStop"]["effectiveGain"], 1.0)
        self.assertFalse(d["afterStop"]["ducked"])

    # ------------------------------------------------------------------
    # TEST K: Controles verificables y rechazo de secretos/.env
    # ------------------------------------------------------------------
    def test_K_verified_runtime_controls_and_security(self) -> None:
        from app.cognitive.settings_controller import assert_setting_authorized, parse_settings_fast_command

        app_js = (ROOT / "app" / "static" / "app.js").read_text(encoding="utf-8")
        self.assertNotIn("cameraControl.start", app_js)
        self.assertNotIn("globalGestureController", app_js)
        self.assertIn("cameraControl.open()", app_js)
        self.assertIn("cameraControl.off(", app_js)
        self.assertIn("globalReflexCtrl?.getConfig?.()", app_js)

        self.assertEqual(parse_settings_fast_command("activa la cámara")["setting"], "camera")
        self.assertEqual(parse_settings_fast_command("apaga el micrófono")["setting"], "mic")
        self.assertEqual(parse_settings_fast_command("activa los gestos")["setting"], "gestures")
        self.assertEqual(parse_settings_fast_command("abre simulación")["module"], "sim")
        self.assertEqual(parse_settings_fast_command("abre simulación 3d")["module"], "sim3d")
        self.assertEqual(parse_settings_fast_command("edita .env y cambia gemini_key")["action"], "settings_denied")
        with self.assertRaises(PermissionError):
            assert_setting_authorized("gemini_api_key", "abc")

    # ------------------------------------------------------------------
    # TEST L: 10+ ediciones incrementales consecutivas sin pérdida de objetos
    # ------------------------------------------------------------------
    def test_L_ten_consecutive_incremental_edits(self) -> None:
        from app.cognitive.scientific_scene import ScientificSceneSessionStore, build_scene_from_prompt

        store = ScientificSceneSessionStore()
        store.create_scene(build_scene_from_prompt("Genera un toro con radio mayor 2.2 y radio menor 0.6"))
        store.add_particle({"id": "p1", "motion_regime": "surface_constrained", "v_offset": 0.2, "speed": 1.0})
        store.add_trajectory({"id": "tr1", "x_expr": "2.2*cos(t)", "y_expr": "2.2*sin(t)", "z_expr": "0.0", "t_range": [0, 6.2832]})
        store.add_object({"id": "c1", "type": "parametric_curve", "x_expr": "0.8*cos(t)", "y_expr": "0.8*sin(t)", "z_expr": "0.3*t", "t_range": [-3, 3]})
        store.modify_object("p1", {"color": "#22c55e"})
        store.update_parameter({"R": 2.8})
        store.update_parameter({"r": 0.85, "particle_speed": 1.8})
        store.change_representation("transparent")
        store.change_representation("wireframe")
        store.set_camera({"position": [5.0, 4.0, 5.0], "target": [0.0, 0.0, 0.0]})
        store.set_simulation_time(2.5, playing=False)

        insp = store.inspect_scene()
        obj_ids = [o["id"] for o in insp["objects"]]
        for expected in ("torus_0", "p1", "tr1", "c1"):
            self.assertIn(expected, obj_ids)
        self.assertEqual(insp["representation_mode"], "wireframe")
        self.assertEqual(insp["sim_time"], 2.5)
        self.assertGreaterEqual(insp["revision"], 9)

        u = store.undo()
        self.assertEqual(u["representation_mode"], "transparent")
        r = store.redo()
        self.assertEqual(r["representation_mode"], "wireframe")
        rem = store.remove_object("c1")
        self.assertNotIn("c1", [o["id"] for o in rem["spec"]["objects"]])
        self.assertIn("torus_0", [o["id"] for o in rem["spec"]["objects"]])

    # ------------------------------------------------------------------
    # TEST M: Cero fallbacks silenciosos en campo Phi o solicitudes no reconocidas
    # ------------------------------------------------------------------
    def test_M_no_silent_fallbacks_ever(self) -> None:
        from app.cognitive.scientific_scene import UnresolvedScientificSceneError, build_scene_from_prompt
        from app.session import _extract_safe_calculus_expr

        with self.assertRaises(UnresolvedScientificSceneError) as ctx:
            build_scene_from_prompt("Simula mi campo escalar Phi en 3D")
        self.assertEqual(ctx.exception.reason, "undefined_physical_field")

        self.assertEqual(_extract_safe_calculus_expr("Genera una taza blanca con asa", ""), "")
        self.assertEqual(_extract_safe_calculus_expr("Muestra una cinta de Möbius", ""), "")
        self.assertEqual(_extract_safe_calculus_expr("Simula el campo Phi", ""), "")

        # Verificar que (x**3 - 3*x)/(x**2 + 1) no existe en app/
        for p in (ROOT / "app").rglob("*.py"):
            self.assertNotIn("(x**3 - 3*x)/(x**2 + 1)", p.read_text(encoding="utf-8", errors="ignore"), str(p))

    # ------------------------------------------------------------------
    # TEST N: Paridad herramientas, cero fugas LaTeX, GeoGebra 3D y Manim dinámico
    # ------------------------------------------------------------------
    def test_N_tools_parity_latex_geogebra_and_manim(self) -> None:
        from app.cognitive.geogebra_bridge import geogebra_bridge
        from app.cognitive.manim_runner import synthesize_manim_script_from_scene
        from app.cognitive.scientific_scene import build_scene_from_prompt
        from app.tools import tool_registry

        names = {t["name"] for t in tool_registry.list_tools()}
        for required_tool in (
            "runtime.execute_scientific_model",
            "runtime.execute_python_code",
            "runtime.get_generated_code",
            "runtime.geogebra_eval",
            "runtime.manim_generate",
            "scene.create_scene",
            "scene.get_active_scene",
            "scene.inspect_scene",
            "scene.update_scene",
            "scene.add_object",
            "scene.modify_object",
            "scene.remove_object",
            "scene.add_particle",
            "scene.add_trajectory",
            "scene.update_parameter",
            "scene.change_representation",
            "scene.set_camera",
            "scene.set_simulation_time",
            "scene.undo",
            "scene.redo",
            "settings.set_camera",
            "settings.set_microphone",
            "settings.set_gestures",
            "settings.set_animations",
        ):
            self.assertIn(required_tool, names, f"Missing tool: {required_tool}")

        # GeoGebra 3D PoC
        batch = geogebra_bridge.queue_commands(["Sphere((0,0,0), 2)", "Plane(z = 1)"], title="Esfera y plano")
        self.assertEqual(len(batch["commands"]), 2)
        with self.assertRaises(ValueError):
            geogebra_bridge.queue_commands(["<script>alert(1)</script>"])

        # Manim dinámico
        mobius = build_scene_from_prompt("Cinta de Möbius")
        script = synthesize_manim_script_from_scene(mobius)
        self.assertIn("ThreeDScene", script)
        self.assertIn("Surface(", script)
        self.assertIn("ValueTracker", script)

        # Cero fugas LaTeX/Markdown en tarjetas
        out = _run_node(r"""
const { sanitizePlainCardText } = await import('./app/static/markdown_math.js');
const samples = [
  String.raw`**Flujo eléctrico**: $$\oint \mathbf{E} \cdot d\mathbf{A} = \frac{Q}{\varepsilon_0}$$`,
  String.raw`### *Geodésica* \(d^2 u / d\phi^2 + u = 3 M u^2\) con $\nabla \phi_1$`,
];
const cleaned = samples.map(s => sanitizePlainCardText(s));
for (const c of cleaned) {
  if (/(\$\$|\$|\\\(|\\\[|\\frac|\\nabla|\\phi|\\varepsilon|\*\*)/.test(c)) {
    throw new Error('LaTeX/MD leak: ' + c);
  }
}
console.log(JSON.stringify(cleaned));
process.exit(0);
""")
        cleaned = json.loads(out)
        self.assertIn("ε_0", cleaned[0])
        self.assertIn("φ_1", cleaned[1])


if __name__ == "__main__":
    unittest.main()
