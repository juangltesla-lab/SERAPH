"""SERAPH Scientific Runtime — Entorno programable de generación, ejecución y depuración científica.

Implementa el ciclo completo (Sección 5):
  1. Interpretar la solicitud científica completa (sin depender de catálogos cerrados).
  2. Formular el problema matemático / físico con rigor epistémico.
  3. Seleccionar el motor apropiado (expresión AST segura, código Python en sandbox aislado,
     CAD B-Rep build123d, GeoGebra 3D o Manim).
  4. Generar expresiones o código científico Python (NumPy / SciPy / SymPy) parametrizado vía `INPUTS`.
  5. Validar estáticamente (AST + lista blanca estricta) y ejecutar en subproceso OS aislado
     (entorno limpio sin credenciales/.env, red bloqueada, directorio temporal efímero, límites CPU/RAM/tiempo).
  6. Capturar errores reales (sintaxis, ejecución, valores no finitos, mallas vacías o índices fuera de rango).
  7. Depurar automáticamente en un máximo acotado de intentos (máx. 3) con el LLM o reparación determinista.
  8. Verificar geometría, finitud, diagnósticos físicos y contrato `seraph.sci3d.v1`.
  9. Registrar código generado, parámetros, revisiones, errores y resultados para inspección técnica opcional.
 10. Permitir re-ejecutar el código generado al ajustar parámetros/dimensiones sin nuevas llamadas al LLM.
"""
from __future__ import annotations

import asyncio
import copy
import json
import math
import re
import time
import uuid
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any

import numpy as np

from .scientific_sandbox import (
    detect_scientific_backends,
    run_with_controlled_debug,
    validate_sandbox_ast,
)
from .scientific_scene import (
    SCHEMA_VERSION,
    StaleSceneRevisionError,
    UnresolvedScientificSceneError,
    _is_undefined_physical_field_request,
    classify_scientific_request,
    compute_scene_model_fingerprint,
)


_VALID_CLASSIFICATIONS = {
    "geometric_representation",
    "mathematical_evaluation",
    "numerical_solution",
    "physical_simulation",
    "provisional_model",
    "pedagogical_analogy",
}

_VALID_EPISTEMIC = {"established_physics", "provisional_model", "pure_math"}

_CODEGEN_SYSTEM_PROMPT = """Eres el núcleo generativo de SERAPH Scientific Runtime.
Tu tarea es escribir código Python científico limpio, autocontenido y ejecutable que modele EXACTAMENTE lo que solicita el usuario y produzca una escena 3D verificable en el contrato `seraph.sci3d.v1`.

ENTORNO DISPONIBLE (ya importado y en sandbox aislado sin red ni archivos externos):
- `np` (NumPy), `math`, `scipy` (con `scipy.integrate.solve_ivp`, `scipy.optimize`, `scipy.linalg`, `scipy.special`, `scipy.interpolate`), `sp` (SymPy si lo necesitas), `INPUTS` (dict de parámetros modificables).
- NO importes `os`, `sys`, `subprocess`, `socket`, `pathlib`, `urllib`, `requests`, `matplotlib`, `plotly`, `trimesh`, `open3d` ni módulos fuera de `math, cmath, statistics, json, numpy, scipy, sympy`.
- NO uses `open()`, `eval()`, `exec()`, `getattr()`, ni atributos con doble guion bajo (`__...__`).
- NO imprimas basura innecesaria; asigna el resultado final a la variable global `RESULT` (dict).

FORMATO OBLIGATORIO DE `RESULT`:
```python
RESULT = {
    "title": "Título claro en español del modelo generado",
    "description": "Breve descripción técnica y supuestos.",
    "representation_type": "parametric_surface" | "explicit_surface" | "implicit_surface" | "composite_mesh" | "scalar_field" | "vector_field" | "ode_trajectory" | "particle_motion" | "geodesic",
    "classification": "geometric_representation" | "mathematical_evaluation" | "numerical_solution" | "physical_simulation" | "provisional_model",
    "epistemic_status": "pure_math" | "established_physics" | "provisional_model",
    "assumptions": ["Lista explícita de supuestos y dominio."],
    "units": {"length": "u", "time": "s"},
    "equations": {"latex": r"..."},
    "parameters": {
        "nombre_param": {"value": 1.0, "min": 0.2, "max": 5.0, "step": 0.1, "unit": "", "label": "Etiqueta"}
    },
    "geometries": [
        # Cada geometría puede ser:
        # 1) Malla triangulada ("kind": "mesh"):
        #    {"id": "body", "kind": "mesh", "name": "...", "vertices": [x0,y0,z0,...], "indices": [i0,i1,i2,...],
        #     "colors": [r0,g0,b0,...] (opcional, floats en [0,1]),
        #     "material": {"color": "#f8fafc", "opacity": 1.0, "roughness": 0.3, "metalness": 0.1, "double_sided": True}}
        # 2) Curva continua ("kind": "line"):
        #    {"id": "curve_0", "kind": "line", "name": "...", "vertices": [x0,y0,z0,...], "color": "#38bdf8", "line_width": 2.4}
        # 3) Segmentos sueltos ("kind": "line_segments"):
        #    {"id": "segs_0", "kind": "line_segments", "name": "...", "vertices": [...], "color": "#fbbf24"}
        # 4) Puntos destacados ("kind": "points"):
        #    {"id": "pts_0", "kind": "points", "name": "...", "points": [{"pos": [x,y,z], "color": "#fbbf24", "radius": 0.12}]}
        # 5) Campo de vectores ("kind": "vectors"):
        #    {"id": "vec_0", "kind": "vectors", "name": "...", "vectors": [{"origin": [x,y,z], "dir": [dx,dy,dz], "color": "#38bdf8"}]}
        # 6) Partículas animadas ("kind": "particles"):
        #    {"id": "part_0", "kind": "particles", "name": "...",
        #     "bodies": [{"name": "Partícula 1", "color": "#fbbf24", "radius": 0.14}],
        #     "frames": [{"t": 0.0, "positions": [[x,y,z]]}, ...]}
    ],
    "diagnostics": {"finite_ok": True, ...}
}
```

CONVENCIÓN DE EJES EN THREE.JS Y FIDELIDAD DE COORDENADAS:
- El eje vertical hacia arriba es Y en pantalla: si construyes una superficie/objeto con Z vertical matemática `(x, y, z)`, mapea `(x, z, y)` para que quede erguido en Three.js.
- CONSERVA las coordenadas y unidades físicas reales en escala 1:1:1 (NO comprimas ni recentres silenciosamente a [2, 6]; el visor ajusta automáticamente cámara y planos de recorte). Si aplicas cualquier exageración de escala vertical o radial por legibilidad, declárala explícitamente en `assumptions` y en `coordinate_metadata: {"scale_exaggerated": True, "scale_factors": [sx, sy, sz], "exaggeration_note": "..."}`.
- Representa discontinuidades o singularidades omitiendo triángulos o usando `line_segments` (huecos reales, nunca paredes ni puentes artificiales).
- Lee TODOS los parámetros clave desde `INPUTS` con valores por defecto razonables (ej. `R = float(INPUTS.get("R", 1.2))`), de modo que ajustar parámetros en `INPUTS` recompute la geometría sin cambiar el código.

REGLAS CIENTÍFICAS ESTRICTAS (OBLIGATORIAS):
1. JAMÁS sustituyas la figura u objeto pedido por una plantilla distinta (por ejemplo, si piden una taza 3D blanca con asa, construye el cuerpo cilíndrico/ahuecado de la taza + base + asa curva toroidal/tubular blanca, NO un toro ni una función cúbica).
2. Si piden deformar un toro en una esfera: aclara explícitamente en `description` y `assumptions` que no existe homeomorfismo (género g=1 ≠ g=0) y que cualquier transformación continua requiere colapso singular del agujero/asa.
3. Si piden geodésica nula cerca de un agujero negro de Schwarzschild: integra numéricamente la ecuación real de geodésica nula ecuatorial `d²u/dφ² + u = 3*M*u²` (con `u = 1/r`, `G=c=1`, horizonte `r_s = 2M`, esfera de fotones `r_ph = 3M`) con RK4 o `scipy.integrate.solve_ivp`, declara los supuestos y grafica el horizonte, la esfera de fotones y la trayectoria desviada real (más partícula fotón animada).
4. Si piden campo de temperatura alrededor de una esfera caliente: usa la solución estacionaria de Laplace en simetría esférica `T(r) = T_inf + (T_s - T_inf) * R / r` para `r >= R`, genera la esfera caliente + corte plano/cáscaras isotermas coloreadas por temperatura + vectores de flujo térmico `q = -k ∇T` con diagnósticos `T_at_surface == T_s` y `T_far`.
5. Si piden un sistema dinámico ODE 3D nuevo: integra con RK4 o `scipy.integrate.solve_ivp`, verifica finitud y devuelve trayectoria 3D + partícula animada + diagnósticos numéricos.
6. Si el usuario pide simular un campo físico abierto sin ecuación matemática definida (ej. «simula mi campo Phi» sin fórmula): asigna `RESULT = {"unresolved": True, "reason": "undefined_physical_field", "message": "Falta definir la ecuación matemática o potencial del campo solicitado."}` y NUNCA inventes un potencial de Yukawa.
7. Limita mallas a <= 6000 vértices por malla y <= 140 frames para respuesta rápida (< 2 s).
8. Devuelve ÚNICAMENTE el bloque de código Python (sin explicaciones largas fuera del código).
"""


def _strip_code_fences(raw: str) -> str:
    txt = str(raw or "").strip()
    m = re.search(r"```(?:python|py)?\s*\n(.*?)```", txt, re.S | re.I)
    if m:
        return m.group(1).strip()
    return txt


def _compute_mesh_normals(verts: np.ndarray, indices: np.ndarray) -> np.ndarray:
    """Calcula normales suaves por vértice cuando el código científico omitió `normals`."""
    n_verts = len(verts) // 3
    pts = verts.reshape((n_verts, 3))
    normals = np.zeros_like(pts, dtype=np.float64)
    tris = indices.reshape((-1, 3))
    v0 = pts[tris[:, 0]]
    v1 = pts[tris[:, 1]]
    v2 = pts[tris[:, 2]]
    face_n = np.cross(v1 - v0, v2 - v0)
    np.add.at(normals, tris[:, 0], face_n)
    np.add.at(normals, tris[:, 1], face_n)
    np.add.at(normals, tris[:, 2], face_n)
    norms = np.linalg.norm(normals, axis=1, keepdims=True)
    norms = np.where(norms < 1e-12, 1.0, norms)
    normals = normals / norms
    return np.round(normals.reshape(-1), 4)


def validate_and_normalize_runtime_result(
    raw_result: dict[str, Any],
    *,
    scene_id: str | None = None,
    revision: int = 1,
    code: str = "",
    prompt: str = "",
    engine: str = "python_sandbox",
    attempts: list[dict[str, Any]] | None = None,
    stdout: str = "",
    elapsed_ms: float = 0.0,
    peak_rss_mb: float = 0.0,
) -> dict[str, Any]:
    """Valida estrictamente el contrato `seraph.sci3d.v1` devuelto por el sandbox aislado."""
    if not isinstance(raw_result, dict):
        raise ValueError("El resultado del runtime científico debe ser un diccionario.")

    if raw_result.get("unresolved") is True:
        raise UnresolvedScientificSceneError(
            str(raw_result.get("message") or "La solicitud científica no cuenta con ecuaciones suficientes."),
            reason=str(raw_result.get("reason") or "undefined_physical_field"),
        )

    raw_geoms = raw_result.get("geometries")
    if not isinstance(raw_geoms, list) or not raw_geoms:
        raise ValueError("El código científico ejecutado no produjo ninguna geometría en `RESULT['geometries']`.")

    geometries: list[dict[str, Any]] = []
    max_frames = 0
    t_min, t_max = 0.0, 0.0
    total_vertices = 0
    total_triangles = 0

    for idx, g in enumerate(raw_geoms):
        if not isinstance(g, dict):
            raise ValueError(f"Geometría #{idx} inválida: debe ser un diccionario.")
        kind = str(g.get("kind") or g.get("type") or "").strip().lower()
        if kind not in {"mesh", "line", "line_segments", "points", "vectors", "particles"}:
            raise ValueError(f"Geometría #{idx} tiene `kind` no soportado: '{kind}'.")
        gid = str(g.get("id") or f"{kind}_{idx}")
        gname = str(g.get("name") or gid)

        if kind == "mesh":
            verts_arr = np.asarray(g.get("vertices") or [], dtype=np.float64).reshape(-1)
            if verts_arr.size < 9 or verts_arr.size % 3 != 0:
                raise ValueError(f"Malla '{gid}' tiene vértices vacíos o no múltiplos de 3 ({verts_arr.size}).")
            if not np.all(np.isfinite(verts_arr)):
                raise ValueError(f"Malla '{gid}' contiene coordenadas no finitas (NaN/Inf).")
            n_verts = verts_arr.size // 3
            idx_arr = np.asarray(g.get("indices") or [], dtype=np.int64).reshape(-1)
            if idx_arr.size < 3 or idx_arr.size % 3 != 0:
                raise ValueError(f"Malla '{gid}' requiere índices triangulares múltiplos de 3.")
            if int(np.min(idx_arr)) < 0 or int(np.max(idx_arr)) >= n_verts:
                raise ValueError(f"Malla '{gid}' tiene índices fuera de rango [0, {n_verts - 1}].")

            normals_raw = g.get("normals")
            if isinstance(normals_raw, list) and len(normals_raw) == verts_arr.size:
                nrm_arr = np.asarray(normals_raw, dtype=np.float64).reshape(-1)
                if not np.all(np.isfinite(nrm_arr)):
                    nrm_arr = _compute_mesh_normals(verts_arr, idx_arr)
            else:
                nrm_arr = _compute_mesh_normals(verts_arr, idx_arr)

            clean_g: dict[str, Any] = {
                "id": gid,
                "kind": "mesh",
                "name": gname,
                "vertices": np.round(verts_arr, 4).tolist(),
                "indices": idx_arr.tolist(),
                "normals": np.round(nrm_arr, 4).tolist(),
                "color": str(g.get("color") or (g.get("material") or {}).get("color") or "#38bdf8"),
                "material": dict(g.get("material") or {"color": str(g.get("color") or "#38bdf8"), "roughness": 0.35, "metalness": 0.15, "double_sided": True}),
                "frames": list(g.get("frames") or []),
                "metadata": dict(g.get("metadata") or {}),
            }
            cols_raw = g.get("colors")
            if isinstance(cols_raw, list) and len(cols_raw) == verts_arr.size:
                col_arr = np.clip(np.asarray(cols_raw, dtype=np.float64).reshape(-1), 0.0, 1.0)
                if np.all(np.isfinite(col_arr)):
                    clean_g["colors"] = np.round(col_arr, 4).tolist()
            total_vertices += n_verts
            total_triangles += idx_arr.size // 3

        elif kind in {"line", "line_segments"}:
            verts_arr = np.asarray(g.get("vertices") or [], dtype=np.float64).reshape(-1)
            if verts_arr.size < 6 or verts_arr.size % 3 != 0 or not np.all(np.isfinite(verts_arr)):
                raise ValueError(f"Curva/segmento '{gid}' inválido o con coordenadas no finitas.")
            clean_g = {
                "id": gid,
                "kind": kind,
                "name": gname,
                "vertices": np.round(verts_arr, 4).tolist(),
                "color": str(g.get("color") or "#38bdf8"),
                "line_width": float(g.get("line_width") or 2.2),
                "metadata": dict(g.get("metadata") or {}),
            }
            total_vertices += verts_arr.size // 3

        elif kind == "points":
            pts_list = g.get("points") or []
            if not isinstance(pts_list, list) or not pts_list:
                raise ValueError(f"Objeto de puntos '{gid}' vacío.")
            clean_pts = []
            for p in pts_list:
                pos = p.get("pos") if isinstance(p, dict) else p
                if not isinstance(pos, (list, tuple)) or len(pos) < 3 or not all(math.isfinite(float(c)) for c in pos[:3]):
                    raise ValueError(f"Punto inválido en '{gid}'.")
                clean_pts.append({
                    "pos": [round(float(pos[0]), 4), round(float(pos[1]), 4), round(float(pos[2]), 4)],
                    "color": str(p.get("color") or g.get("color") or "#fbbf24") if isinstance(p, dict) else str(g.get("color") or "#fbbf24"),
                    "radius": float(p.get("radius") or 0.1) if isinstance(p, dict) else 0.1,
                })
            clean_g = {"id": gid, "kind": "points", "name": gname, "points": clean_pts, "color": str(g.get("color") or "#fbbf24"), "metadata": dict(g.get("metadata") or {})}

        elif kind == "vectors":
            vecs_list = g.get("vectors") or []
            if not isinstance(vecs_list, list) or not vecs_list:
                raise ValueError(f"Campo de vectores '{gid}' vacío.")
            clean_vecs = []
            for v in vecs_list[:900]:
                if not isinstance(v, dict):
                    continue
                org = v.get("origin")
                dr = v.get("dir")
                if not (isinstance(org, (list, tuple)) and isinstance(dr, (list, tuple)) and len(org) >= 3 and len(dr) >= 3):
                    continue
                if not all(math.isfinite(float(c)) for c in (*org[:3], *dr[:3])):
                    continue
                clean_vecs.append({
                    "origin": [round(float(org[0]), 4), round(float(org[1]), 4), round(float(org[2]), 4)],
                    "dir": [round(float(dr[0]), 4), round(float(dr[1]), 4), round(float(dr[2]), 4)],
                    "color": str(v.get("color") or g.get("color") or "#38bdf8"),
                })
            if not clean_vecs:
                raise ValueError(f"Campo de vectores '{gid}' no produjo vectores finitos.")
            clean_g = {"id": gid, "kind": "vectors", "name": gname, "vectors": clean_vecs, "color": str(g.get("color") or "#38bdf8"), "metadata": dict(g.get("metadata") or {})}

        else:  # particles
            bodies = g.get("bodies") or []
            frames = g.get("frames") or []
            if not isinstance(bodies, list) or not bodies or not isinstance(frames, list) or not frames:
                raise ValueError(f"Sistema de partículas '{gid}' requiere `bodies` y `frames` no vacíos.")
            clean_g = {
                "id": gid,
                "kind": "particles",
                "name": gname,
                "bodies": [
                    {
                        "name": str(b.get("name") or f"Partícula {bi + 1}"),
                        "color": str(b.get("color") or "#fbbf24"),
                        "radius": float(b.get("radius") or 0.12),
                        "mass": float(b.get("mass") or 1.0),
                    }
                    for bi, b in enumerate(bodies)
                ],
                "frames": frames,
                "metadata": dict(g.get("metadata") or {}),
            }

        frames_list = clean_g.get("frames")
        if isinstance(frames_list, list) and len(frames_list) > max_frames:
            max_frames = len(frames_list)
            t_min = float(frames_list[0].get("t", 0.0)) if isinstance(frames_list[0], dict) else 0.0
            t_max = float(frames_list[-1].get("t", 1.0)) if isinstance(frames_list[-1], dict) else 1.0
        geometries.append(clean_g)

    # Normalizar parámetros dinámicos
    raw_params = raw_result.get("parameters") or {}
    param_specs: dict[str, dict[str, Any]] = {}
    if isinstance(raw_params, dict):
        for pk, pv in raw_params.items():
            if isinstance(pv, dict) and "value" in pv:
                val = float(pv["value"])
                pmin = float(pv.get("min", round(val - max(1.0, abs(val) * 1.5), 3)))
                pmax = float(pv.get("max", round(val + max(1.0, abs(val) * 1.5), 3)))
                if pmax <= pmin:
                    pmax = pmin + 1.0
                param_specs[str(pk)] = {
                    "value": val,
                    "min": pmin,
                    "max": pmax,
                    "step": float(pv.get("step", max(0.01, (pmax - pmin) / 100.0))),
                    "unit": str(pv.get("unit") or ""),
                    "label": str(pv.get("label") or pk),
                }
            elif isinstance(pv, (int, float)):
                val = float(pv)
                param_specs[str(pk)] = {
                    "value": val,
                    "min": round(val - max(1.0, abs(val) * 1.5), 3),
                    "max": round(val + max(1.0, abs(val) * 1.5), 3),
                    "step": 0.05,
                    "unit": "",
                    "label": str(pk),
                }

    sid = scene_id or f"runtime-{uuid.uuid4().hex[:8]}"
    rep_type = str(raw_result.get("representation_type") or "composite_mesh")
    classification = str(raw_result.get("classification") or "numerical_solution")
    if classification not in _VALID_CLASSIFICATIONS:
        classification = "numerical_solution"
    epistemic = str(raw_result.get("epistemic_status") or "pure_math")
    if epistemic not in _VALID_EPISTEMIC:
        epistemic = "provisional_model"

    compatible_tools = list(raw_result.get("compatible_tools") or ["cross_section"])
    if max_frames > 1 and "timeline" not in compatible_tools:
        compatible_tools.append("timeline")

    diag = dict(raw_result.get("diagnostics") or {})
    diag.update({
        "compute_ms": round(float(elapsed_ms), 2),
        "peak_rss_mb": round(float(peak_rss_mb), 1),
        "all_finite": True,
        "geometry_count": len(geometries),
        "vertex_count": total_vertices,
        "triangle_count": total_triangles,
        "runtime_engine": engine,
        "sandbox_isolated": True,
        "attempts_count": len(attempts or []),
    })

    # Almacenar especificación ejecutable (incluye `runtime_code`) para permitir mutaciones de parámetros e inspección
    spec_out: dict[str, Any] = {
        "scene_id": sid,
        "revision": int(revision),
        "title": str(raw_result.get("title") or "Modelo científico generado"),
        "description": str(raw_result.get("description") or ""),
        "representation_type": rep_type,
        "classification": classification,
        "epistemic_status": epistemic,
        "assumptions": list(raw_result.get("assumptions") or []),
        "units": dict(raw_result.get("units") or {"length": "u", "time": "s"}),
        "equations": dict(raw_result.get("equations") or {}),
        "parameters": copy.deepcopy(param_specs),
        "runtime_engine": engine,
        "runtime_code": code,
        "runtime_prompt": prompt,
        "objects": copy.deepcopy(geometries),
    }

    # Calcular límites físicos reales y metadatos de coordenadas/escala para escenas del sandbox
    bmin = np.array([float("inf"), float("inf"), float("inf")], dtype=np.float64)
    bmax = np.array([float("-inf"), float("-inf"), float("-inf")], dtype=np.float64)
    for g in geometries:
        pts_flat: list[float] = []
        if g.get("vertices"):
            pts_flat.extend(g["vertices"])
        if g.get("points"):
            pts_flat.extend(c for p in g["points"] if isinstance(p, dict) and isinstance(p.get("pos"), list) for c in p["pos"][:3])
        if g.get("vectors"):
            for v in g["vectors"]:
                if isinstance(v, dict) and isinstance(v.get("origin"), list) and len(v["origin"]) >= 3:
                    pts_flat.extend(v["origin"][:3])
        if len(pts_flat) >= 3:
            a = np.asarray(pts_flat[: (len(pts_flat) // 3) * 3], dtype=np.float64).reshape(-1, 3)
            ok = np.all(np.isfinite(a), axis=1)
            if np.any(ok):
                bmin = np.minimum(bmin, np.min(a[ok], axis=0))
                bmax = np.maximum(bmax, np.max(a[ok], axis=0))
    if not bool(np.all(np.isfinite(bmin)) and np.all(np.isfinite(bmax))):
        bmin = np.array([-1.0, -1.0, -1.0], dtype=np.float64)
        bmax = np.array([1.0, 1.0, 1.0], dtype=np.float64)
    bcenter = 0.5 * (bmin + bmax)
    bspan = np.maximum(0.0, bmax - bmin)
    bradius = max(0.1, 0.5 * float(np.linalg.norm(bspan)))

    raw_cm = raw_result.get("coordinate_metadata") if isinstance(raw_result.get("coordinate_metadata"), dict) else {}
    scale_exag = bool(raw_cm.get("scale_exaggerated", False))
    scale_factors = list(raw_cm.get("scale_factors") or [1.0, 1.0, 1.0])[:3]
    exag_note = str(raw_cm.get("exaggeration_note") or "")
    if scale_exag and not exag_note:
        exag_note = f"Exageración de escala declarada explícitamente: factores {scale_factors}."
    assumptions_list = list(spec_out["assumptions"])
    if exag_note and exag_note not in assumptions_list:
        assumptions_list.append(exag_note)
        spec_out["assumptions"] = assumptions_list

    coord_meta = {
        "preserves_physical_coordinates": not scale_exag,
        "units": spec_out["units"],
        "scale_factors": scale_factors,
        "scale_exaggerated": scale_exag,
        "exaggeration_note": exag_note,
        "physical_bounds": {
            "min": [round(float(bmin[0]), 4), round(float(bmin[1]), 4), round(float(bmin[2]), 4)],
            "max": [round(float(bmax[0]), 4), round(float(bmax[1]), 4), round(float(bmax[2]), 4)],
            "center": [round(float(bcenter[0]), 4), round(float(bcenter[1]), 4), round(float(bcenter[2]), 4)],
            "span": [round(float(bspan[0]), 4), round(float(bspan[1]), 4), round(float(bspan[2]), 4)],
            "radius": round(bradius, 4),
        },
        "discontinuities_detected": int(raw_cm.get("discontinuities_detected", 0)),
        "masked_triangles": int(raw_cm.get("masked_triangles", 0)),
        "adaptive_sampling": raw_cm.get("adaptive_sampling") or {"refined": False, "reason": "sandbox"},
    }

    return {
        "schema_version": SCHEMA_VERSION,
        "scene_id": sid,
        "revision": int(revision),
        "title": spec_out["title"],
        "description": spec_out["description"],
        "representation_type": rep_type,
        "classification": classification,
        "epistemic_status": epistemic,
        "compatible_tools": compatible_tools,
        "symbol_registry": dict(raw_result.get("symbol_registry") or {}),
        "assumptions": assumptions_list,
        "units": spec_out["units"],
        "coordinate_metadata": coord_meta,
        "equations": spec_out["equations"],
        "parameters": param_specs,
        "representation_mode": str(raw_result.get("representation_mode") or "solid"),
        "show_gradient": False,
        "show_tangent_plane": False,
        "show_normals": False,
        "show_level_curves": False,
        "show_field_lines": True,
        "cross_section": {"enabled": False, "axis": "y", "value": 0.0},
        "resolution": "standard",
        "geometries": geometries,
        "timeline": {
            "enabled": max_frames > 1,
            "t_min": round(t_min, 4),
            "t_max": round(t_max, 4),
            "frame_count": max_frames,
            "duration_s": round(max(4.0, min(14.0, max_frames / 25.0 * 1.5)), 2) if max_frames > 1 else 0.0,
        },
        "diagnostics": diag,
        "runtime_meta": {
            "engine": engine,
            "code": code,
            "prompt": prompt,
            "stdout": stdout,
            "attempts": list(attempts or []),
            "repaired": bool(attempts and len(attempts) > 1),
            "generated_at": datetime.now(timezone.utc).isoformat(),
        },
        "spec": spec_out,
    }


async def generate_scientific_code_with_llm(
    prompt: str,
    *,
    existing_code: str = "",
    existing_scene_summary: str = "",
    timeout_s: float = 24.0,
) -> str:
    """Solicita al núcleo cognitivo (Gemini) código Python científico ejecutable en sandbox aislado."""
    from .. import config as _cfg
    if not getattr(_cfg, "GEMINI_API_KEY", ""):
        raise RuntimeError("GEMINI_API_KEY no configurada para síntesis autónoma de código científico.")
    from google.genai import types
    from .llm_adapter import cognitive_router

    client = cognitive_router._get_gemini_client()
    model_name = cognitive_router.fast_model or _cfg.GEMINI_MODEL_FAST or "gemini-2.5-flash"

    user_parts = [f"Solicitud científica del usuario:\n{prompt.strip()}"]
    if existing_code:
        user_parts.append(
            "Código científico actual de la escena activa (MODIFICA o EXTIENDE este código conservando los objetos previos salvo que el usuario pida reemplazarlos):\n"
            f"```python\n{existing_code[:6000]}\n```"
        )
    elif existing_scene_summary:
        user_parts.append(f"Contexto de la escena 3D activa:\n{existing_scene_summary}")
    user_prompt = "\n\n".join(user_parts)

    cfg_kwargs: dict[str, Any] = {
        "system_instruction": _CODEGEN_SYSTEM_PROMPT,
        "temperature": 0.15,
        "max_output_tokens": 4096,
    }
    if "2.5" in model_name:
        cfg_kwargs["thinking_config"] = types.ThinkingConfig(thinking_budget=0)
    gen_cfg = types.GenerateContentConfig(**cfg_kwargs)

    def _call() -> str:
        resp = client.models.generate_content(
            model=model_name,
            contents=user_prompt,
            config=gen_cfg,
        )
        return str(getattr(resp, "text", "") or "")

    raw = await asyncio.wait_for(asyncio.to_thread(_call), timeout=timeout_s)
    code = _strip_code_fences(raw)
    if not code or "RESULT" not in code:
        raise ValueError("El sintetizador no devolvió código Python válido con diccionario `RESULT`.")
    return code


async def repair_scientific_code_with_llm(
    broken_code: str,
    error_info: dict[str, Any],
    *,
    prompt: str = "",
    attempt: int = 1,
    timeout_s: float = 20.0,
) -> str | None:
    """Corrige errores reales de ejecución/validación del código científico mediante Gemini (intentos acotados)."""
    try:
        from .. import config as _cfg
        if not getattr(_cfg, "GEMINI_API_KEY", ""):
            return None
        from google.genai import types
        from .llm_adapter import cognitive_router

        client = cognitive_router._get_gemini_client()
        model_name = cognitive_router.fast_model or _cfg.GEMINI_MODEL_FAST or "gemini-2.5-flash"
        err_msg = str(error_info.get("error") or "")
        err_type = str(error_info.get("error_type") or "Error")
        tb = str(error_info.get("traceback") or "")[-800:]

        fix_prompt = (
            f"El siguiente código científico falló en el intento {attempt} dentro del sandbox aislado de SERAPH.\n"
            f"Solicitud original: {prompt}\n"
            f"Error real ({err_type}): {err_msg}\n"
            f"Traceback:\n{tb}\n\n"
            f"Código fallido:\n```python\n{broken_code}\n```\n\n"
            "Devuelve ÚNICAMENTE el código Python completo corregido que resuelva la causa real del error "
            "(sin inventar resultados falsos, sin imports no autorizados, asignando `RESULT` con geometrías finitas válidas)."
        )
        cfg_kwargs: dict[str, Any] = {
            "system_instruction": _CODEGEN_SYSTEM_PROMPT,
            "temperature": 0.1,
            "max_output_tokens": 4096,
        }
        if "2.5" in model_name:
            cfg_kwargs["thinking_config"] = types.ThinkingConfig(thinking_budget=0)
        gen_cfg = types.GenerateContentConfig(**cfg_kwargs)

        def _call() -> str:
            resp = client.models.generate_content(
                model=model_name,
                contents=fix_prompt,
                config=gen_cfg,
            )
            return str(getattr(resp, "text", "") or "")

        raw = await asyncio.wait_for(asyncio.to_thread(_call), timeout=timeout_s)
        patched = _strip_code_fences(raw)
        if patched and "RESULT" in patched and patched.strip() != broken_code.strip():
            return patched
        return None
    except Exception:
        return None


@dataclass
class RuntimeExecutionRecord:
    run_id: str
    scene_id: str
    revision: int
    prompt: str
    engine: str
    code: str
    parameters: dict[str, Any]
    ok: bool
    repaired: bool
    attempts: list[dict[str, Any]]
    stdout: str
    error: str
    elapsed_ms: float
    peak_rss_mb: float
    created_at: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "run_id": self.run_id,
            "scene_id": self.scene_id,
            "revision": self.revision,
            "prompt": self.prompt,
            "engine": self.engine,
            "code": self.code,
            "parameters": self.parameters,
            "ok": self.ok,
            "repaired": self.repaired,
            "attempts": self.attempts,
            "stdout": self.stdout,
            "error": self.error,
            "elapsed_ms": self.elapsed_ms,
            "peak_rss_mb": self.peak_rss_mb,
            "created_at": self.created_at,
        }


class ScientificRuntime:
    """Orquestador de ejecución científica programable, depuración controlada y registro de código."""

    def __init__(self) -> None:
        self._records: list[RuntimeExecutionRecord] = []
        self._by_scene: dict[str, RuntimeExecutionRecord] = {}

    def record_run(self, rec: RuntimeExecutionRecord) -> None:
        self._records.append(rec)
        if len(self._records) > 40:
            self._records.pop(0)
        if rec.scene_id:
            self._by_scene[rec.scene_id] = rec

    def get_latest_record(self, scene_id: str | None = None) -> dict[str, Any] | None:
        if scene_id and scene_id in self._by_scene:
            return self._by_scene[scene_id].to_dict()
        if self._records:
            return self._records[-1].to_dict()
        return None

    def list_records(self, limit: int = 12) -> list[dict[str, Any]]:
        return [r.to_dict() for r in self._records[-max(1, limit):]][::-1]

    def select_engine(self, prompt: str) -> str:
        low = str(prompt or "").lower()
        if re.search(r"\bgeogebra\b", low):
            return "geogebra_3d"
        if re.search(r"\bmanim\b", low):
            return "manim"
        if re.search(r"\b(cad\s+studio|en\s+cad|paso\s+step|exporta\w*\s+step|stl\b|b[\-\s]?rep)\b", low):
            return "cad_worker"
        return "python_sandbox"

    async def execute_code_to_scene(
        self,
        code: str,
        *,
        inputs: dict[str, Any] | None = None,
        prompt: str = "",
        scene_id: str | None = None,
        revision: int = 1,
        max_attempts: int = 3,
        timeout_s: float = 12.0,
        use_llm_fixer: bool = True,
        custom_fixer: Any = None,
    ) -> dict[str, Any]:
        """Ejecuta código Python científico en el sandbox aislado, valida geometría 3D y repara fallos reales."""
        t0 = time.perf_counter()
        run_id = f"run-{uuid.uuid4().hex[:8]}"
        attempts_log: list[dict[str, Any]] = []
        current_code = _strip_code_fences(code)
        limit = max(1, min(3, int(max_attempts)))

        async def _run_fixer(bad_code: str, err_info: dict[str, Any], att: int) -> str | None:
            if custom_fixer is not None:
                res = custom_fixer(bad_code, err_info, att)
                return await res if asyncio.iscoroutine(res) else res
            if use_llm_fixer:
                return await repair_scientific_code_with_llm(bad_code, err_info, prompt=prompt, attempt=att)
            return None

        last_err = "Error desconocido en runtime científico."
        last_err_type = "ExecutionError"
        last_stdout = ""
        peak_rss = 0.0

        for attempt in range(1, limit + 1):
            sandbox_res = await run_with_controlled_debug(
                current_code,
                inputs=inputs or {},
                max_attempts=1,
                timeout_s=timeout_s,
            )
            peak_rss = max(peak_rss, float(sandbox_res.get("peak_rss_mb") or 0.0))
            last_stdout = str(sandbox_res.get("stdout") or "")

            if not sandbox_res.get("ok"):
                last_err = str(sandbox_res.get("error") or "Error en subproceso aislado.")
                last_err_type = str(sandbox_res.get("error_type") or "ExecutionError")
                attempts_log.append({
                    "attempt": attempt,
                    "phase": "sandbox_execution",
                    "ok": False,
                    "error_type": last_err_type,
                    "error": last_err,
                    "elapsed_ms": sandbox_res.get("elapsed_ms", 0.0),
                })
                if sandbox_res.get("status") == "rejected_ast":
                    # No intentar saltar reglas de seguridad, salvo que sea error de sintaxis puro
                    if "sintaxis" not in last_err.lower():
                        break
                if attempt < limit:
                    patched = await _run_fixer(current_code, sandbox_res, attempt)
                    if patched and patched.strip() != current_code.strip():
                        current_code = patched
                        continue
                break

            # Sandbox OK -> validar contrato geométrico y científico estricto
            try:
                scene_payload = validate_and_normalize_runtime_result(
                    sandbox_res["result"],
                    scene_id=scene_id,
                    revision=revision,
                    code=current_code,
                    prompt=prompt,
                    engine="python_sandbox",
                    attempts=[
                        *attempts_log,
                        {
                            "attempt": attempt,
                            "phase": "verified",
                            "ok": True,
                            "elapsed_ms": sandbox_res.get("elapsed_ms", 0.0),
                        },
                    ],
                    stdout=last_stdout,
                    elapsed_ms=(time.perf_counter() - t0) * 1000.0,
                    peak_rss_mb=peak_rss,
                )
                attempts_log.append({
                    "attempt": attempt,
                    "phase": "verified",
                    "ok": True,
                    "elapsed_ms": sandbox_res.get("elapsed_ms", 0.0),
                })
                rec = RuntimeExecutionRecord(
                    run_id=run_id,
                    scene_id=scene_payload["scene_id"],
                    revision=scene_payload["revision"],
                    prompt=prompt,
                    engine="python_sandbox",
                    code=current_code,
                    parameters={k: v.get("value") for k, v in (scene_payload.get("parameters") or {}).items()},
                    ok=True,
                    repaired=attempt > 1,
                    attempts=attempts_log,
                    stdout=last_stdout,
                    error="",
                    elapsed_ms=round((time.perf_counter() - t0) * 1000.0, 2),
                    peak_rss_mb=round(peak_rss, 1),
                    created_at=datetime.now(timezone.utc).isoformat(),
                )
                self.record_run(rec)
                return {
                    "ok": True,
                    "run_id": run_id,
                    "repaired": attempt > 1,
                    "attempts": attempts_log,
                    "code": current_code,
                    "stdout": last_stdout,
                    "scene": scene_payload,
                    "record": rec.to_dict(),
                }
            except UnresolvedScientificSceneError:
                raise
            except Exception as val_exc:
                last_err = str(val_exc)
                last_err_type = type(val_exc).__name__
                err_info = {"error_type": last_err_type, "error": last_err, "traceback": ""}
                attempts_log.append({
                    "attempt": attempt,
                    "phase": "contract_validation",
                    "ok": False,
                    "error_type": last_err_type,
                    "error": last_err,
                    "elapsed_ms": sandbox_res.get("elapsed_ms", 0.0),
                })
                if attempt < limit:
                    patched = await _run_fixer(current_code, err_info, attempt)
                    if patched and patched.strip() != current_code.strip():
                        current_code = patched
                        continue
                break

        elapsed_total = round((time.perf_counter() - t0) * 1000.0, 2)
        rec_fail = RuntimeExecutionRecord(
            run_id=run_id,
            scene_id=scene_id or "",
            revision=revision,
            prompt=prompt,
            engine="python_sandbox",
            code=current_code,
            parameters=dict(inputs or {}),
            ok=False,
            repaired=False,
            attempts=attempts_log,
            stdout=last_stdout,
            error=f"{last_err_type}: {last_err}",
            elapsed_ms=elapsed_total,
            peak_rss_mb=round(peak_rss, 1),
            created_at=datetime.now(timezone.utc).isoformat(),
        )
        self.record_run(rec_fail)
        return {
            "ok": False,
            "run_id": run_id,
            "error_type": last_err_type,
            "error": last_err,
            "attempts": attempts_log,
            "code": current_code,
            "stdout": last_stdout,
            "fabricated": False,
            "record": rec_fail.to_dict(),
        }

    async def synthesize_and_execute(
        self,
        prompt: str,
        *,
        existing_scene: dict[str, Any] | None = None,
        inputs: dict[str, Any] | None = None,
        max_attempts: int = 3,
        timeout_s: float = 12.0,
        allow_analogy: bool = False,
    ) -> dict[str, Any]:
        """Flujo autónomo completo: Clasificación física -> Código Python científico -> Sandbox aislado -> Depuración -> Escena 3D."""
        raw = str(prompt or "").strip()
        if not raw:
            raise ValueError("Se requiere una descripción científica o matemática para generar el modelo.")
        low = raw.lower()
        analysis = classify_scientific_request(raw, allow_analogy=allow_analogy)
        if analysis["selected_route"] == "authorize_analogy":
            raise UnresolvedScientificSceneError(
                analysis["clarification_question"],
                reason="analogy_authorization_required",
                missing_info="autorización explícita para analogía clásica",
                analysis=analysis,
            )
        if analysis["selected_route"] == "clarify":
            reason = "undefined_physical_field" if analysis["physical_system"] == "undefined_physical_field" else "needs_clarification"
            raise UnresolvedScientificSceneError(
                analysis["clarification_question"],
                reason=reason,
                missing_info="; ".join(analysis.get("missing_requirements") or []),
                analysis=analysis,
            )

        existing_code = ""
        existing_summary = ""
        scene_id = None
        next_rev = 1
        if isinstance(existing_scene, dict):
            existing_code = str(
                (existing_scene.get("runtime_meta") or {}).get("code")
                or (existing_scene.get("spec") or {}).get("runtime_code")
                or ""
            )
            existing_summary = f"Escena actual: {existing_scene.get('title', '')} ({existing_scene.get('representation_type', '')}); parámetros={list((existing_scene.get('parameters') or {}).keys())}"
            if re.search(r"\b(modifica|cambia|ajusta|hazl[ao]|anade|agrega|aumenta|reduce|mas\s+alt|mas\s+anch|color|particula|trayectoria)\b", low):
                scene_id = str(existing_scene.get("scene_id") or "") or None
                next_rev = int(existing_scene.get("revision") or 1) + 1

        analysis_note = (
            f"Clasificación física previa: sistema={analysis['physical_system']}, "
            f"observable={analysis['observable']}, dimensiones={analysis['dimensions']}, "
            f"evolución={analysis['evolution_requested']}, analogía_autorizada={analysis['analogy_authorized']}."
        )
        code = await generate_scientific_code_with_llm(
            raw,
            existing_code=existing_code if scene_id else "",
            existing_scene_summary=f"{existing_summary}\n{analysis_note}".strip(),
        )
        res = await self.execute_code_to_scene(
            code,
            inputs=inputs,
            prompt=raw,
            scene_id=scene_id,
            revision=next_rev,
            max_attempts=max_attempts,
            timeout_s=timeout_s,
            use_llm_fixer=True,
        )
        if res.get("ok") and isinstance(res.get("scene"), dict):
            res["scene"]["request_analysis"] = analysis
        return res

    async def recompute_scene_with_params(
        self,
        active_scene: dict[str, Any],
        param_updates: dict[str, float],
        *,
        request_id: str | None = None,
        scene_id: str | None = None,
        expected_revision: int | None = None,
    ) -> dict[str, Any]:
        """Re-ejecuta el código científico guardado con validación estricta de revisión, existencia y efecto real."""
        req_id = str(request_id or f"sci3d-{uuid.uuid4().hex[:10]}")
        cur_sid = str(active_scene.get("scene_id") or "")
        cur_rev = int(active_scene.get("revision") or 1)
        if scene_id is not None and str(scene_id).strip() and str(scene_id).strip() != cur_sid:
            raise StaleSceneRevisionError(
                f"Identificador de escena obsoleto: se esperaba '{scene_id}', activa '{cur_sid}' (rev.{cur_rev}).",
                scene_id=str(scene_id),
                expected_revision=int(expected_revision) if expected_revision is not None else None,
                current_revision=cur_rev,
                request_id=req_id,
            )
        if expected_revision is not None and int(expected_revision) != cur_rev:
            raise StaleSceneRevisionError(
                f"Revisión obsoleta para '{cur_sid}': esperada rev.{int(expected_revision)}, activa rev.{cur_rev}.",
                scene_id=cur_sid,
                expected_revision=int(expected_revision),
                current_revision=cur_rev,
                request_id=req_id,
            )

        code = str(
            (active_scene.get("runtime_meta") or {}).get("code")
            or (active_scene.get("spec") or {}).get("runtime_code")
            or ""
        )
        if not code:
            raise ValueError("La escena activa no proviene de código ejecutable del Scientific Runtime.")

        existing_params = dict(active_scene.get("parameters") or {})
        merged_inputs: dict[str, Any] = {}
        for k, v in existing_params.items():
            merged_inputs[k] = float(v["value"]) if isinstance(v, dict) and "value" in v else float(v)

        any_changed = False
        changed_keys: list[str] = []
        for raw_k, v in (param_updates or {}).items():
            k = str(raw_k).strip()
            if k not in merged_inputs:
                avail = ", ".join(merged_inputs.keys()) if merged_inputs else "(ninguno)"
                raise ValueError(
                    f"El parámetro '{k}' no existe en el modelo runtime «{active_scene.get('title', '')}». "
                    f"Disponibles: {avail}."
                )
            fval = float(v)
            if not math.isfinite(fval):
                raise ValueError(f"Valor no finito para el parámetro '{k}': {v}.")
            if abs(fval - float(merged_inputs[k])) > 1e-12:
                any_changed = True
                changed_keys.append(k)
            merged_inputs[k] = fval

        if not any_changed:
            noop_scene = dict(active_scene)
            noop_scene["request_id"] = req_id
            noop_scene["edit_outcome"] = "no_op"
            noop_scene["no_op_reason"] = "unchanged_parameter_value"
            return noop_scene

        prev_fp = compute_scene_model_fingerprint(active_scene)
        res = await self.execute_code_to_scene(
            code,
            inputs=merged_inputs,
            prompt=str((active_scene.get("runtime_meta") or {}).get("prompt") or active_scene.get("title") or ""),
            scene_id=cur_sid,
            revision=cur_rev + 1,
            max_attempts=1,
            timeout_s=10.0,
            use_llm_fixer=False,
        )
        if not res.get("ok"):
            raise ValueError(f"Error al recomputar el modelo con los nuevos parámetros: {res.get('error')}")
        new_scene = dict(res["scene"])
        if compute_scene_model_fingerprint(new_scene) == prev_fp:
            raise ValueError(
                f"El parámetro {', '.join(changed_keys)} fue evaluado pero no produjo ningún cambio en la geometría ni en los diagnósticos del modelo."
            )
        new_scene["request_id"] = req_id
        new_scene["edit_outcome"] = "effective_change"
        return new_scene

    def status(self) -> dict[str, Any]:
        backends = detect_scientific_backends()
        return {
            "ready": True,
            "isolation": backends["sandbox_isolation"],
            "portable_base": backends["portable_base"],
            "optional_backends": backends["optional_backends"],
            "recorded_runs": len(self._records),
            "latest_run_id": self._records[-1].run_id if self._records else None,
        }


scientific_runtime = ScientificRuntime()
