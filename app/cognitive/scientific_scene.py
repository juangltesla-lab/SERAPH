"""SERAPH Generative Scientific Engine — Esquema declarativo extensible y compilador 3D.

Implementa (Fases 3 y 4 · Secciones 3, 5 y 9):
- Esquema declarativo `ScientificSceneSpec` sin dependencia de enumeraciones cerradas:
  superficies explícitas, paramétricas, implícitas (marching tetrahedra), curvas 3D,
  sistemas ODE / N-cuerpos 3D con SciPy (`solve_ivp`), campos vectoriales/gradientes
  y animaciones dependientes del tiempo.
- Compilador seguro de expresiones matemáticas mediante AST + SymPy + NumPy (cero `eval`
  arbitrario) con derivación simbólica del gradiente y verificación numérica estricta.
- Formato intermedio común `seraph.sci3d.v1` (vértices, índices, normales, colores
  asociados a magnitudes físicas, trayectorias, estados temporales, unidades y metadatos)
  para transferencia directa al renderizador Three.js dinámico y a la salida holográfica.
- Mutación incremental de parámetros + pila de historial («vuelve al estado anterior»)
  sin reiniciar la escena.
- Rigor epistémico explícito: diferencia física establecida, matemática pura y modelos
  provisionales con supuestos declarados.
"""
from __future__ import annotations

import ast
import copy
import math
import re
import time
import unicodedata
import uuid
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import sympy as sp

try:
    from scipy.integrate import solve_ivp
    from scipy import special as sp_special
    SCIPY_AVAILABLE = True
except Exception:
    solve_ivp = None
    sp_special = None
    SCIPY_AVAILABLE = False


SCHEMA_VERSION = "seraph.sci3d.v1"

# Funciones matemáticas autorizadas (vectorizadas en NumPy/SciPy; jamás ejecución arbitraria)
_SAFE_NP_FUNCS: dict[str, Any] = {
    "sin": np.sin,
    "sen": np.sin,
    "cos": np.cos,
    "tan": np.tan,
    "asin": np.arcsin,
    "acos": np.arccos,
    "atan": np.arctan,
    "atan2": np.arctan2,
    "sinh": np.sinh,
    "cosh": np.cosh,
    "tanh": np.tanh,
    "exp": np.exp,
    "log": lambda x: np.log(np.maximum(1e-9, np.abs(x))),
    "ln": lambda x: np.log(np.maximum(1e-9, np.abs(x))),
    "log10": lambda x: np.log10(np.maximum(1e-9, np.abs(x))),
    "sqrt": lambda x: np.sqrt(np.maximum(0.0, x)),
    "abs": np.abs,
    "hypot": np.hypot,
    "sign": np.sign,
    "floor": np.floor,
    "ceil": np.ceil,
    "clip": np.clip,
    "min": np.minimum,
    "max": np.maximum,
    "sinc": np.sinc,
    "heaviside": lambda x: np.where(np.asarray(x) >= 0, 1.0, 0.0),
    "j0": (sp_special.j0 if sp_special is not None else (lambda x: np.sinc(np.asarray(x) / np.pi))),
}

_SAFE_SP_FUNCS: dict[str, Any] = {
    "sin": sp.sin,
    "sen": sp.sin,
    "cos": sp.cos,
    "tan": sp.tan,
    "asin": sp.asin,
    "acos": sp.acos,
    "atan": sp.atan,
    "sinh": sp.sinh,
    "cosh": sp.cosh,
    "tanh": sp.tanh,
    "exp": sp.exp,
    "log": sp.log,
    "ln": sp.log,
    "sqrt": sp.sqrt,
    "abs": sp.Abs,
    "pi": sp.pi,
    "e": sp.E,
}

_SAFE_CONSTS: dict[str, float] = {
    "pi": math.pi,
    "e": math.e,
    "tau": math.tau,
}


def _fold(text: str) -> str:
    return "".join(
        c for c in unicodedata.normalize("NFD", str(text or "").strip())
        if not unicodedata.combining(c)
    ).lower()


def normalize_math_expr(expr: str) -> str:
    """Normaliza notación matemática habitual a sintaxis Python segura."""
    s = str(expr or "").strip()
    s = s.replace("−", "-").replace("×", "*").replace("·", "*").replace("÷", "/")
    s = s.replace("²", "**2").replace("³", "**3").replace("^", "**")
    s = s.replace("π", "pi").replace("√", "sqrt")
    s = re.sub(r"\\(?:left|right)", "", s)
    s = re.sub(r"\\(?:sin|cos|tan|exp|log|ln|sqrt|sinh|cosh|tanh|pi)", lambda m: m.group(0)[1:], s)
    s = re.sub(r"\\frac\s*\{([^{}]+)\}\s*\{([^{}]+)\}", r"((\1)/(\2))", s)
    s = s.replace("{", "(").replace("}", ")")
    # Multiplicación implícita segura: 2x -> 2*x, 2(x+1) -> 2*(x+1), )( -> )*(
    s = re.sub(r"(?<=\d)(?=[a-zA-Z(])", "*", s)
    s = re.sub(r"(?<=\))(?=[a-zA-Z0-9(])", "*", s)
    return s.strip()


def validate_math_ast(expr: str, allowed_vars: set[str]) -> ast.Expression:
    """Valida estrictamente el AST de una expresión matemática (cero código arbitrario)."""
    clean = normalize_math_expr(expr)
    if not clean or len(clean) > 360:
        raise ValueError("Expresión matemática vacía o demasiado larga (máx. 360 caracteres).")
    try:
        tree = ast.parse(clean, mode="eval")
    except SyntaxError as exc:
        raise ValueError(f"Sintaxis matemática inválida en '{expr}': {exc.msg}") from exc

    allowed_nodes = (
        ast.Expression, ast.BinOp, ast.UnaryOp, ast.Call, ast.Name, ast.Constant, ast.Load,
        ast.Add, ast.Sub, ast.Mult, ast.Div, ast.Pow, ast.Mod, ast.UAdd, ast.USub,
    )
    nodes = list(ast.walk(tree))
    if len(nodes) > 160:
        raise ValueError("La expresión excede el límite de complejidad permitido (160 nodos AST).")

    for node in nodes:
        if not isinstance(node, allowed_nodes):
            raise ValueError(f"Operación no autorizada en expresión matemática: {type(node).__name__}")
        if isinstance(node, ast.Constant) and not isinstance(node.value, (int, float)):
            raise ValueError("Solo se permiten constantes numéricas reales en la expresión.")
        if isinstance(node, ast.Call):
            if not isinstance(node.func, ast.Name) or node.func.id not in _SAFE_NP_FUNCS or node.keywords:
                fname = getattr(node.func, "id", type(node.func).__name__)
                raise ValueError(f"Función no autorizada en expresión matemática: '{fname}'")
        if isinstance(node, ast.Name):
            if node.id not in allowed_vars and node.id not in _SAFE_CONSTS and node.id not in _SAFE_NP_FUNCS:
                raise ValueError(f"Símbolo desconocido o no autorizado: '{node.id}'")
    return tree


def _eval_ast_numpy(node: ast.AST, env: dict[str, Any]) -> Any:
    if isinstance(node, ast.Expression):
        return _eval_ast_numpy(node.body, env)
    if isinstance(node, ast.Constant):
        return float(node.value)
    if isinstance(node, ast.Name):
        if node.id in env:
            return env[node.id]
        if node.id in _SAFE_CONSTS:
            return _SAFE_CONSTS[node.id]
        raise ValueError(f"Variable no definida: {node.id}")
    if isinstance(node, ast.UnaryOp):
        v = _eval_ast_numpy(node.operand, env)
        return -v if isinstance(node.op, ast.USub) else +v
    if isinstance(node, ast.BinOp):
        l = _eval_ast_numpy(node.left, env)
        r = _eval_ast_numpy(node.right, env)
        if isinstance(node.op, ast.Add):
            return l + r
        if isinstance(node.op, ast.Sub):
            return l - r
        if isinstance(node.op, ast.Mult):
            return l * r
        if isinstance(node.op, ast.Div):
            r_arr = np.asarray(r, dtype=np.float64)
            safe_r = np.where(np.abs(r_arr) < 1e-9, np.where(r_arr >= 0, 1e-9, -1e-9), r_arr)
            return np.asarray(l, dtype=np.float64) / safe_r
        if isinstance(node.op, ast.Pow):
            # Proteger potencias extremas y raíces negativas
            l_arr = np.asarray(l, dtype=np.float64)
            r_arr = np.asarray(r, dtype=np.float64)
            if np.all(np.equal(np.mod(r_arr, 1), 0)):
                return np.power(l_arr, np.clip(r_arr, -12, 12))
            return np.power(np.maximum(0.0, l_arr), np.clip(r_arr, -12, 12))
        if isinstance(node.op, ast.Mod):
            return np.mod(l, r)
    if isinstance(node, ast.Call):
        fn = _SAFE_NP_FUNCS[node.func.id]
        args = [_eval_ast_numpy(a, env) for a in node.args]
        return fn(*args)
    raise ValueError(f"Nodo AST no soportado: {type(node).__name__}")


def compile_safe_numpy_expr(expr: str, allowed_vars: set[str]):
    """Compila una expresión validada por AST en evaluador NumPy puro."""
    tree = validate_math_ast(expr, allowed_vars)

    def evaluator(**kwargs: Any) -> np.ndarray:
        env = dict(_SAFE_CONSTS)
        env.update(kwargs)
        with np.errstate(all="ignore"):
            out = _eval_ast_numpy(tree, env)
        arr = np.asarray(out, dtype=np.float64)
        return np.nan_to_num(arr, nan=0.0, posinf=0.0, neginf=0.0)

    return evaluator


def sympy_metadata_for_explicit(expr: str, param_names: list[str]) -> dict[str, str]:
    """Deriva LaTeX exacto y gradiente simbólico (∂f/∂x, ∂f/∂y) vía SymPy."""
    clean = normalize_math_expr(expr)
    try:
        local_syms = {v: sp.Symbol(v, real=True) for v in (["x", "y", "t", "r"] + list(param_names))}
        local_dict = {**_SAFE_SP_FUNCS, **local_syms}
        parsed = sp.sympify(clean.replace("hypot(x, y)", "sqrt(x**2 + y**2)").replace("hypot(x,y)", "sqrt(x**2 + y**2)"), locals=local_dict)
        if "r" in [str(s) for s in parsed.free_symbols]:
            parsed = parsed.subs(local_syms["r"], sp.sqrt(local_syms["x"] ** 2 + local_syms["y"] ** 2))
        dfx = sp.diff(parsed, local_syms["x"])
        dfy = sp.diff(parsed, local_syms["y"])
        return {
            "latex": f"z(x,y) = {sp.latex(parsed)}",
            "grad_x_expr": str(dfx),
            "grad_y_expr": str(dfy),
            "gradient_latex": rf"\nabla z = \left({sp.latex(dfx)},\; {sp.latex(dfy)}\right)",
        }
    except Exception:
        return {
            "latex": f"z(x,y) = {clean}",
            "grad_x_expr": "",
            "grad_y_expr": "",
            "gradient_latex": "",
        }


def _colormap_scientific(vals: np.ndarray, palette: str = "seraph_cyan_gold") -> list[float]:
    """Asocia magnitudes físicas normalizadas a colores RGB en espacio lineal [0, 1]."""
    arr = np.asarray(vals, dtype=np.float64).ravel()
    vmin = float(np.nanmin(arr)) if arr.size else 0.0
    vmax = float(np.nanmax(arr)) if arr.size else 1.0
    span = max(1e-9, vmax - vmin)
    t = np.clip((arr - vmin) / span, 0.0, 1.0)

    if palette == "thermal":
        c0 = np.array([0.08, 0.14, 0.36])
        c1 = np.array([0.85, 0.28, 0.20])
        c2 = np.array([0.99, 0.88, 0.32])
    elif palette == "viridis_like":
        c0 = np.array([0.16, 0.08, 0.32])
        c1 = np.array([0.13, 0.56, 0.55])
        c2 = np.array([0.95, 0.88, 0.22])
    else:
        # Identidad científica SERAPH: azul profundo -> cian luminoso -> dorado cálido
        c0 = np.array([0.086, 0.306, 0.388])
        c1 = np.array([0.220, 0.741, 0.973])
        c2 = np.array([0.984, 0.749, 0.141])

    rgb = np.empty((t.size, 3), dtype=np.float64)
    low = t < 0.55
    w_low = np.where(low, t / 0.55, 0.0)[:, None]
    w_hi = np.where(~low, (t - 0.55) / 0.45, 0.0)[:, None]
    rgb[low] = c0 * (1.0 - w_low[low]) + c1 * w_low[low]
    rgb[~low] = c1 * (1.0 - w_hi[~low]) + c2 * w_hi[~low]
    return np.round(rgb.ravel(), 4).tolist()


def _compute_grid_normals(X: np.ndarray, Y: np.ndarray, Z: np.ndarray) -> np.ndarray:
    """Calcula normales suaves por vértice sobre una malla paramétrica/explícita (ny, nx, 3)."""
    pts = np.stack([X, Y, Z], axis=-1)
    du = np.gradient(pts, axis=1)
    dv = np.gradient(pts, axis=0)
    n = np.cross(dv, du)
    norm = np.linalg.norm(n, axis=-1, keepdims=True)
    n = np.where(norm > 1e-9, n / np.maximum(norm, 1e-9), np.array([0.0, 1.0, 0.0]))
    return n


def _grid_triangle_indices(ny: int, nx: int) -> list[int]:
    idx: list[int] = []
    for j in range(ny - 1):
        row = j * nx
        nxt = (j + 1) * nx
        for i in range(nx - 1):
            a = row + i
            b = row + i + 1
            c = nxt + i
            d = nxt + i + 1
            idx.extend([a, c, b, b, c, d])
    return idx


def _build_explicit_surface_geom(obj: dict[str, Any], params: dict[str, float], resolution: str = "standard") -> tuple[list[dict[str, Any]], dict[str, Any]]:
    expr = str(obj.get("expr") or "sin(sqrt(x**2 + y**2))")
    dom_x = obj.get("domain_x") or [-3.2, 3.2]
    dom_y = obj.get("domain_y") or [-3.2, 3.2]
    xmin, xmax = float(dom_x[0]), float(dom_x[1])
    ymin, ymax = float(dom_y[0]), float(dom_y[1])
    default_n = 30 if resolution == "preview" else (72 if resolution == "high" else 52)
    nx = max(12, min(96, int(obj.get("nx") or default_n)))
    ny = max(12, min(96, int(obj.get("ny") or default_n)))

    param_names = list(params.keys())
    allowed = {"x", "y", "r", "t", *param_names}
    fn = compile_safe_numpy_expr(expr, allowed)

    xs = np.linspace(xmin, xmax, nx)
    ys = np.linspace(ymin, ymax, ny)
    X, Y = np.meshgrid(xs, ys)
    R = np.hypot(X, Y)

    t_range = obj.get("t_range")
    has_t = bool(re.search(r"\bt\b", normalize_math_expr(expr))) or bool(t_range)
    t0 = float(t_range[0]) if isinstance(t_range, (list, tuple)) and len(t_range) >= 2 else 0.0
    t1 = float(t_range[1]) if isinstance(t_range, (list, tuple)) and len(t_range) >= 2 else (6.2832 if has_t else 0.0)

    def eval_at(t_val: float) -> np.ndarray:
        Z = fn(x=X, y=Y, r=R, t=t_val, **params)
        if Z.shape != X.shape:
            Z = np.broadcast_to(Z, X.shape).copy()
        return np.clip(Z, -25.0, 25.0)

    Z0 = eval_at(t0)
    # En Three.js el eje vertical es Y: mapeamos matemático (x, y, z) -> Three.js (x, z, y)
    # Normalizamos suavemente la escala visual preservando unidades reales en metadatos
    span_xy = max(abs(xmax - xmin), abs(ymax - ymin), 1e-4)
    vis_scale = 6.2 / span_xy
    cx = 0.5 * (xmin + xmax)
    cy = 0.5 * (ymin + ymax)

    vx = (X - cx) * vis_scale
    vz = (Y - cy) * vis_scale
    vy = Z0 * min(vis_scale, 1.35)

    normals = _compute_grid_normals(vx, vy, vz)
    verts = np.stack([vx, vy, vz], axis=-1).reshape(-1)
    indices = _grid_triangle_indices(ny, nx)
    colors = _colormap_scientific(Z0, obj.get("palette", "seraph_cyan_gold"))

    # Frames temporales opcionales para animación continua interpolada en Three.js (sin re-invocar Python cada frame)
    frames: list[dict[str, Any]] = []
    if has_t and t1 > t0:
        n_frames = 14 if resolution == "preview" else 24
        for fi in range(n_frames):
            tf = t0 + (t1 - t0) * (fi / max(1, n_frames - 1))
            Zf = eval_at(tf)
            vy_f = Zf * min(vis_scale, 1.35)
            frames.append({
                "t": round(tf, 4),
                "y": np.round(vy_f.ravel(), 4).tolist(),
                "colors": _colormap_scientific(Zf, obj.get("palette", "seraph_cyan_gold")),
            })

    geoms: list[dict[str, Any]] = [
        {
            "id": str(obj.get("id") or "surface_0"),
            "kind": "mesh",
            "name": str(obj.get("name") or f"Superficie z = {expr}"),
            "vertices": np.round(verts, 4).tolist(),
            "indices": indices,
            "normals": np.round(normals.reshape(-1), 4).tolist(),
            "colors": colors,
            "scalar_range": [round(float(np.min(Z0)), 4), round(float(np.max(Z0)), 4)],
            "scalar_label": str(obj.get("scalar_label") or "z"),
            "scalar_unit": str(obj.get("scalar_unit") or "u"),
            "material": {
                "roughness": 0.36,
                "metalness": 0.18,
                "wireframe_overlay": True,
                "double_sided": True,
            },
            "frames": frames,
            "grid_shape": [ny, nx],
            "metadata": {
                "math_expr": expr,
                "domain_x": [xmin, xmax],
                "domain_y": [ymin, ymax],
                "vis_scale": round(vis_scale, 4),
                "has_time": has_t,
            },
        }
    ]

    # Campo gradiente vectorial opcional (∂z/∂x, ∂z/∂y) sobre la superficie
    if obj.get("show_gradient"):
        dz_dy, dz_dx = np.gradient(Z0, ys, xs)
        step = max(3, nx // 10)
        arrows: list[dict[str, Any]] = []
        for j in range(2, ny - 2, step):
            for i in range(2, nx - 2, step):
                gx = float(dz_dx[j, i])
                gy = float(dz_dy[j, i])
                mag = math.hypot(gx, gy)
                if mag < 1e-4:
                    continue
                scale_v = min(0.65, 0.22 + 0.12 * math.log1p(mag)) / mag
                arrows.append({
                    "origin": [round(float(vx[j, i]), 4), round(float(vy[j, i]) + 0.04, 4), round(float(vz[j, i]), 4)],
                    "dir": [round(gx * scale_v, 4), round(min(0.45, mag * 0.08), 4), round(gy * scale_v, 4)],
                    "mag": round(mag, 4),
                })
        geoms.append({
            "id": f"{obj.get('id') or 'surface_0'}_gradient",
            "kind": "vectors",
            "name": "Campo gradiente ∇z(x, y)",
            "vectors": arrows,
            "color": "#38bdf8",
            "metadata": {"type": "gradient_field", "count": len(arrows)},
        })

    # Curva de sección transversal opcional (x = c o y = c)
    cs = obj.get("cross_section")
    if isinstance(cs, dict) and cs.get("enabled"):
        axis = str(cs.get("axis") or "y").lower()
        val = float(cs.get("value") or 0.0)
        pts_line: list[float] = []
        if axis == "x":
            val_c = max(xmin, min(xmax, val))
            ys_s = np.linspace(ymin, ymax, 96)
            xs_s = np.full_like(ys_s, val_c)
            zs_s = np.clip(fn(x=xs_s, y=ys_s, r=np.hypot(xs_s, ys_s), t=t0, **params), -25.0, 25.0)
            for xi, yi, zi in zip(xs_s, ys_s, zs_s):
                pts_line.extend([round(float((xi - cx) * vis_scale), 4), round(float(zi * min(vis_scale, 1.35)) + 0.03, 4), round(float((yi - cy) * vis_scale), 4)])
        else:
            val_c = max(ymin, min(ymax, val))
            xs_s = np.linspace(xmin, xmax, 96)
            ys_s = np.full_like(xs_s, val_c)
            zs_s = np.clip(fn(x=xs_s, y=ys_s, r=np.hypot(xs_s, ys_s), t=t0, **params), -25.0, 25.0)
            for xi, yi, zi in zip(xs_s, ys_s, zs_s):
                pts_line.extend([round(float((xi - cx) * vis_scale), 4), round(float(zi * min(vis_scale, 1.35)) + 0.03, 4), round(float((yi - cy) * vis_scale), 4)])
        geoms.append({
            "id": f"{obj.get('id') or 'surface_0'}_section",
            "kind": "line",
            "name": f"Sección transversal ({axis} = {val:.2f})",
            "vertices": pts_line,
            "color": "#fbbf24",
            "line_width": 3,
            "metadata": {"axis": axis, "value": val},
        })

    sym = sympy_metadata_for_explicit(expr, param_names)
    diag = {
        "kind": "explicit_surface",
        "z_min": round(float(np.min(Z0)), 5),
        "z_max": round(float(np.max(Z0)), 5),
        "z_mean": round(float(np.mean(Z0)), 5),
        "vertex_count": int(nx * ny),
        "triangle_count": int(2 * (nx - 1) * (ny - 1)),
        "finite_ok": bool(np.all(np.isfinite(Z0))),
        "has_time_animation": has_t,
        "sympy_latex": sym["latex"],
        "gradient_latex": sym["gradient_latex"],
    }
    return geoms, diag


def _build_parametric_surface_geom(obj: dict[str, Any], params: dict[str, float], resolution: str = "standard") -> tuple[list[dict[str, Any]], dict[str, Any]]:
    x_expr = str(obj.get("x_expr") or "(2 + 0.7*cos(v))*cos(u)")
    y_expr = str(obj.get("y_expr") or "(2 + 0.7*cos(v))*sin(u)")
    z_expr = str(obj.get("z_expr") or "0.7*sin(v)")
    u_dom = obj.get("u_range") or [0.0, 2.0 * math.pi]
    v_dom = obj.get("v_range") or [0.0, 2.0 * math.pi]
    default_n = 28 if resolution == "preview" else (64 if resolution == "high" else 48)
    nu = max(12, min(96, int(obj.get("nu") or default_n)))
    nv = max(12, min(96, int(obj.get("nv") or default_n)))

    allowed = {"u", "v", "t", *params.keys()}
    fx = compile_safe_numpy_expr(x_expr, allowed)
    fy = compile_safe_numpy_expr(y_expr, allowed)
    fz = compile_safe_numpy_expr(z_expr, allowed)

    us = np.linspace(float(u_dom[0]), float(u_dom[1]), nu)
    vs = np.linspace(float(v_dom[0]), float(v_dom[1]), nv)
    U, V = np.meshgrid(us, vs)

    X = np.broadcast_to(fx(u=U, v=V, t=0.0, **params), U.shape).astype(np.float64)
    Y = np.broadcast_to(fy(u=U, v=V, t=0.0, **params), U.shape).astype(np.float64)
    Z = np.broadcast_to(fz(u=U, v=V, t=0.0, **params), U.shape).astype(np.float64)

    # Normalizar tamaño visual a radio ~2.6 preservando relaciones de aspecto exactas
    max_abs = float(max(np.max(np.abs(X)), np.max(np.abs(Y)), np.max(np.abs(Z)), 1e-4))
    vis_scale = min(1.0, 2.8 / max_abs) if max_abs > 3.4 else (2.4 / max_abs if max_abs < 0.8 else 1.0)
    vx, vy, vz = X * vis_scale, Z * vis_scale, Y * vis_scale

    normals = _compute_grid_normals(vx, vy, vz)
    verts = np.stack([vx, vy, vz], axis=-1).reshape(-1)
    indices = _grid_triangle_indices(nv, nu)
    mag = np.sqrt(X * X + Y * Y + Z * Z)
    colors = _colormap_scientific(Z if float(np.ptp(Z)) > 1e-5 else mag, obj.get("palette", "seraph_cyan_gold"))

    geom = {
        "id": str(obj.get("id") or "parametric_surface_0"),
        "kind": "mesh",
        "name": str(obj.get("name") or "Superficie paramétrica"),
        "vertices": np.round(verts, 4).tolist(),
        "indices": indices,
        "normals": np.round(normals.reshape(-1), 4).tolist(),
        "colors": colors,
        "scalar_range": [round(float(np.min(Z)), 4), round(float(np.max(Z)), 4)],
        "scalar_label": "z(u, v)",
        "scalar_unit": str(obj.get("scalar_unit") or "u"),
        "material": {"roughness": 0.34, "metalness": 0.24, "wireframe_overlay": True, "double_sided": True},
        "frames": [],
        "metadata": {
            "x_expr": x_expr,
            "y_expr": y_expr,
            "z_expr": z_expr,
            "u_range": [round(float(u_dom[0]), 4), round(float(u_dom[1]), 4)],
            "v_range": [round(float(v_dom[0]), 4), round(float(v_dom[1]), 4)],
            "vis_scale": round(vis_scale, 4),
        },
    }
    diag = {
        "kind": "parametric_surface",
        "bbox_min": [round(float(np.min(X)), 4), round(float(np.min(Y)), 4), round(float(np.min(Z)), 4)],
        "bbox_max": [round(float(np.max(X)), 4), round(float(np.max(Y)), 4), round(float(np.max(Z)), 4)],
        "vertex_count": int(nu * nv),
        "triangle_count": int(2 * (nu - 1) * (nv - 1)),
        "finite_ok": bool(np.all(np.isfinite(X)) and np.all(np.isfinite(Y)) and np.all(np.isfinite(Z))),
    }
    return [geom], diag


def _build_implicit_surface_geom(obj: dict[str, Any], params: dict[str, float], resolution: str = "standard") -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Extrae una isosuperficie implícita F(x, y, z) = 0 mediante Marching Tetrahedra puro en NumPy."""
    expr = str(obj.get("expr") or "x**2 + y**2 + z**2 - 2.25")
    dom = obj.get("domain") or [-2.6, 2.6]
    lo, hi = float(dom[0]), float(dom[1])
    n = 14 if resolution == "preview" else (24 if resolution == "high" else 18)
    n = max(10, min(28, int(obj.get("n") or n)))
    iso = float(obj.get("isovalue") or 0.0)

    fn = compile_safe_numpy_expr(expr, {"x", "y", "z", "r", *params.keys()})
    lin = np.linspace(lo, hi, n)
    X, Y, Z = np.meshgrid(lin, lin, lin, indexing="ij")
    R = np.sqrt(X * X + Y * Y + Z * Z)
    F = np.broadcast_to(fn(x=X, y=Y, z=Z, r=R, **params), X.shape).astype(np.float64) - iso

    # 6 tetraedros por cubo (descomposición Kuhn)
    cube_offsets = np.array([
        [0, 0, 0], [1, 0, 0], [1, 1, 0], [0, 1, 0],
        [0, 0, 1], [1, 0, 1], [1, 1, 1], [0, 1, 1],
    ], dtype=np.int32)
    tets = [
        (0, 5, 1, 6), (0, 1, 2, 6), (0, 2, 3, 6),
        (0, 3, 7, 6), (0, 7, 4, 6), (0, 4, 5, 6),
    ]
    step = (hi - lo) / max(1, n - 1)
    vis_scale = 5.2 / max(1e-4, hi - lo)
    mid = 0.5 * (lo + hi)

    verts: list[float] = []
    normals: list[float] = []
    scalars: list[float] = []
    indices: list[int] = []

    def interp(p0, p1, v0, v1):
        denom = (v1 - v0)
        t = 0.5 if abs(denom) < 1e-12 else max(0.0, min(1.0, -v0 / denom))
        return p0 + t * (p1 - p0)

    def add_tri(a, b, c):
        # Mapeo matemático (x, y, z) -> Three.js (x, z, y)
        pA = np.array([(a[0] - mid) * vis_scale, (a[2] - mid) * vis_scale, (a[1] - mid) * vis_scale])
        pB = np.array([(b[0] - mid) * vis_scale, (b[2] - mid) * vis_scale, (b[1] - mid) * vis_scale])
        pC = np.array([(c[0] - mid) * vis_scale, (c[2] - mid) * vis_scale, (c[1] - mid) * vis_scale])
        nrm = np.cross(pB - pA, pC - pA)
        ln = float(np.linalg.norm(nrm))
        if ln < 1e-9:
            return
        nrm = nrm / ln
        base = len(verts) // 3
        for p in (pA, pB, pC):
            verts.extend([round(float(p[0]), 4), round(float(p[1]), 4), round(float(p[2]), 4)])
            normals.extend([round(float(nrm[0]), 4), round(float(nrm[1]), 4), round(float(nrm[2]), 4)])
            scalars.append(float(p[1]))
        indices.extend([base, base + 1, base + 2])

    for i in range(n - 1):
        for j in range(n - 1):
            for k in range(n - 1):
                cvals = [float(F[i + ox, j + oy, k + oz]) for ox, oy, oz in cube_offsets]
                if all(v > 0 for v in cvals) or all(v < 0 for v in cvals):
                    continue
                cpts = [np.array([lo + (i + ox) * step, lo + (j + oy) * step, lo + (k + oz) * step]) for ox, oy, oz in cube_offsets]
                for tet in tets:
                    pos_i = [idx for idx in tet if cvals[idx] >= 0.0]
                    neg_i = [idx for idx in tet if cvals[idx] < 0.0]
                    if len(pos_i) == 0 or len(neg_i) == 0:
                        continue
                    if len(pos_i) == 1:
                        a = pos_i[0]
                        b, c, d = neg_i
                        add_tri(interp(cpts[a], cpts[b], cvals[a], cvals[b]),
                                interp(cpts[a], cpts[c], cvals[a], cvals[c]),
                                interp(cpts[a], cpts[d], cvals[a], cvals[d]))
                    elif len(neg_i) == 1:
                        a = neg_i[0]
                        b, c, d = pos_i
                        add_tri(interp(cpts[a], cpts[b], cvals[a], cvals[b]),
                                interp(cpts[a], cpts[d], cvals[a], cvals[d]),
                                interp(cpts[a], cpts[c], cvals[a], cvals[c]))
                    else:
                        a0, a1 = pos_i
                        b0, b1 = neg_i
                        p00 = interp(cpts[a0], cpts[b0], cvals[a0], cvals[b0])
                        p01 = interp(cpts[a0], cpts[b1], cvals[a0], cvals[b1])
                        p10 = interp(cpts[a1], cpts[b0], cvals[a1], cvals[b0])
                        p11 = interp(cpts[a1], cpts[b1], cvals[a1], cvals[b1])
                        add_tri(p00, p01, p11)
                        add_tri(p00, p11, p10)

    if not verts:
        raise ValueError(f"La superficie implícita F(x,y,z) = {expr} no cruza el nivel {iso} en [{lo}, {hi}]³.")

    colors = _colormap_scientific(np.array(scalars), obj.get("palette", "seraph_cyan_gold"))
    geom = {
        "id": str(obj.get("id") or "implicit_surface_0"),
        "kind": "mesh",
        "name": str(obj.get("name") or f"Superficie implícita {expr} = {iso}"),
        "vertices": verts,
        "indices": indices,
        "normals": normals,
        "colors": colors,
        "scalar_range": [round(min(scalars), 4), round(max(scalars), 4)],
        "scalar_label": "y",
        "scalar_unit": "u",
        "material": {"roughness": 0.32, "metalness": 0.22, "wireframe_overlay": False, "double_sided": True},
        "frames": [],
        "metadata": {"expr": expr, "isovalue": iso, "grid_n": n},
    }
    return [geom], {
        "kind": "implicit_surface",
        "vertex_count": len(verts) // 3,
        "triangle_count": len(indices) // 3,
        "finite_ok": True,
    }


def _build_parametric_curve_geom(obj: dict[str, Any], params: dict[str, float]) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    x_expr = str(obj.get("x_expr") or "cos(t)")
    y_expr = str(obj.get("y_expr") or "sin(t)")
    z_expr = str(obj.get("z_expr") or "0.2*t")
    t_dom = obj.get("t_range") or [0.0, 6.0 * math.pi]
    n = max(40, min(1200, int(obj.get("samples") or 360)))
    allowed = {"t", *params.keys()}
    fx = compile_safe_numpy_expr(x_expr, allowed)
    fy = compile_safe_numpy_expr(y_expr, allowed)
    fz = compile_safe_numpy_expr(z_expr, allowed)
    ts = np.linspace(float(t_dom[0]), float(t_dom[1]), n)
    X = np.broadcast_to(fx(t=ts, **params), ts.shape).astype(np.float64)
    Y = np.broadcast_to(fy(t=ts, **params), ts.shape).astype(np.float64)
    Z = np.broadcast_to(fz(t=ts, **params), ts.shape).astype(np.float64)
    max_abs = float(max(np.max(np.abs(X)), np.max(np.abs(Y)), np.max(np.abs(Z)), 1e-4))
    vis_scale = 2.6 / max_abs if max_abs > 3.4 else 1.0
    pts = np.stack([X * vis_scale, Z * vis_scale, Y * vis_scale], axis=-1).reshape(-1)
    geom = {
        "id": str(obj.get("id") or "curve_0"),
        "kind": "line",
        "name": str(obj.get("name") or "Curva paramétrica 3D"),
        "vertices": np.round(pts, 4).tolist(),
        "color": str(obj.get("color") or "#38bdf8"),
        "line_width": 2.5,
        "metadata": {"x_expr": x_expr, "y_expr": y_expr, "z_expr": z_expr, "samples": n},
    }
    return [geom], {"kind": "parametric_curve", "samples": n, "finite_ok": True}


def _build_nbody_3d_geom(obj: dict[str, Any], params: dict[str, float], resolution: str = "standard") -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Simulación gravitacional newtoniana de N cuerpos en 3D con SciPy `solve_ivp` (DOP853/RK45).

    Conserva masas, unidades y condiciones iniciales; verifica deriva relativa de energía
    y momento angular total en 3D.
    """
    G = float(params.get("G", obj.get("G", 1.0)))
    softening = float(params.get("softening", obj.get("softening", 0.02)))
    t_end = float(params.get("t_end", obj.get("t_end", 6.3259)))
    alpha_yukawa = float(params.get("alpha_yukawa", obj.get("alpha_yukawa", 0.0)))
    m_phi = float(params.get("m_phi", obj.get("m_phi", 0.5)))

    # Condiciones iniciales en 3D (por defecto: coreografía estable de 3 cuerpos con componente Z no nula o configurable)
    default_bodies = [
        {"name": "Cuerpo 1", "mass": float(params.get("m1", 1.0)), "pos": [-0.97000436, 0.24308753, 0.18], "vel": [0.466203685, 0.43236573, -0.09], "color": "#38bdf8"},
        {"name": "Cuerpo 2", "mass": float(params.get("m2", 1.0)), "pos": [0.97000436, -0.24308753, -0.18], "vel": [0.466203685, 0.43236573, 0.09], "color": "#fbbf24"},
        {"name": "Cuerpo 3", "mass": float(params.get("m3", 1.0)), "pos": [0.0, 0.0, 0.0], "vel": [-0.93240737, -0.86473146, 0.0], "color": "#a78bfa"},
    ]
    bodies = obj.get("bodies") or default_bodies
    n_bodies = len(bodies)
    masses = np.array([float(b.get("mass", 1.0)) for b in bodies], dtype=np.float64)
    y0_pos = np.array([b["pos"] for b in bodies], dtype=np.float64)
    y0_vel = np.array([b["vel"] for b in bodies], dtype=np.float64)
    y0 = np.concatenate([y0_pos.ravel(), y0_vel.ravel()])

    def rhs(_t: float, y: np.ndarray) -> np.ndarray:
        pos = y[: 3 * n_bodies].reshape(n_bodies, 3)
        vel = y[3 * n_bodies :].reshape(n_bodies, 3)
        acc = np.zeros_like(pos)
        for i in range(n_bodies):
            diff = pos - pos[i]
            r2 = np.sum(diff * diff, axis=1) + softening * softening
            r = np.sqrt(r2)
            mask = np.arange(n_bodies) != i
            inv_r3 = np.zeros(n_bodies)
            inv_r3[mask] = 1.0 / (r2[mask] * r[mask])
            if abs(alpha_yukawa) > 1e-12:
                yuk = 1.0 + alpha_yukawa * (1.0 + m_phi * r) * np.exp(-m_phi * r)
                inv_r3 *= yuk
            acc[i] = G * np.sum((masses * inv_r3)[:, None] * diff, axis=0)
        return np.concatenate([vel.ravel(), acc.ravel()])

    def total_energy_and_L(y: np.ndarray) -> tuple[float, np.ndarray]:
        pos = y[: 3 * n_bodies].reshape(n_bodies, 3)
        vel = y[3 * n_bodies :].reshape(n_bodies, 3)
        ke = 0.5 * float(np.sum(masses * np.sum(vel * vel, axis=1)))
        pe = 0.0
        for i in range(n_bodies):
            for j in range(i + 1, n_bodies):
                r = float(np.sqrt(np.sum((pos[j] - pos[i]) ** 2) + softening * softening))
                factor = 1.0 + (alpha_yukawa * math.exp(-m_phi * r) if abs(alpha_yukawa) > 1e-12 else 0.0)
                pe -= G * masses[i] * masses[j] * factor / r
        L = np.sum(masses[:, None] * np.cross(pos, vel), axis=0)
        return ke + pe, L

    n_eval = 180 if resolution == "preview" else (480 if resolution == "high" else 320)
    t_eval = np.linspace(0.0, max(0.5, t_end), n_eval)
    solver_used = "scipy.solve_ivp(DOP853)"
    if solve_ivp is not None:
        sol = solve_ivp(rhs, (0.0, float(t_eval[-1])), y0, method="DOP853", t_eval=t_eval, rtol=1e-9, atol=1e-11)
        Y = sol.y.T  # (n_eval, 6*N)
    else:
        solver_used = "numpy_rk4_fallback"
        Y = np.zeros((n_eval, y0.size), dtype=np.float64)
        Y[0] = y0
        for k in range(n_eval - 1):
            dt = t_eval[k + 1] - t_eval[k]
            yk = Y[k]
            k1 = rhs(t_eval[k], yk)
            k2 = rhs(t_eval[k] + 0.5 * dt, yk + 0.5 * dt * k1)
            k3 = rhs(t_eval[k] + 0.5 * dt, yk + 0.5 * dt * k2)
            k4 = rhs(t_eval[k] + dt, yk + dt * k3)
            Y[k + 1] = yk + (dt / 6.0) * (k1 + 2 * k2 + 2 * k3 + k4)

    E0, L0 = total_energy_and_L(Y[0])
    energies = [total_energy_and_L(Y[k])[0] for k in range(0, len(Y), max(1, len(Y) // 40))]
    L_end = total_energy_and_L(Y[-1])[1]
    rel_dE = max(abs(e - E0) for e in energies) / max(1e-12, abs(E0))
    dL_norm = float(np.linalg.norm(L_end - L0))

    # Escala visual para encuadre cómodo en Three.js (x, z, y)
    all_pos = Y[:, : 3 * n_bodies].reshape(len(Y), n_bodies, 3)
    max_coord = float(max(np.max(np.abs(all_pos)), 1e-4))
    vis_scale = 2.6 / max_coord if max_coord > 0 else 1.0

    geoms: list[dict[str, Any]] = []
    body_frames: list[dict[str, Any]] = []
    for fi in range(len(Y)):
        frame_pts = []
        for bi in range(n_bodies):
            px, py, pz = all_pos[fi, bi]
            frame_pts.append([round(float(px * vis_scale), 4), round(float(pz * vis_scale), 4), round(float(py * vis_scale), 4)])
        body_frames.append({"t": round(float(t_eval[fi]), 4), "positions": frame_pts})

    for bi, b in enumerate(bodies):
        traj = all_pos[:, bi, :] * vis_scale
        # Mapear (x, y, z) -> Three.js (x, z, y)
        pts3 = np.stack([traj[:, 0], traj[:, 2], traj[:, 1]], axis=-1).reshape(-1)
        geoms.append({
            "id": f"nbody_traj_{bi}",
            "kind": "line",
            "name": f"Trayectoria 3D · {b.get('name', f'Cuerpo {bi+1}')}",
            "vertices": np.round(pts3, 4).tolist(),
            "color": str(b.get("color") or "#38bdf8"),
            "line_width": 2.4,
            "metadata": {"mass": float(b.get("mass", 1.0)), "body_index": bi},
        })

    geoms.append({
        "id": "nbody_particles",
        "kind": "particles",
        "name": "Cuerpos gravitacionales 3D",
        "bodies": [
            {
                "name": b.get("name", f"Cuerpo {i+1}"),
                "mass": float(b.get("mass", 1.0)),
                "color": str(b.get("color") or "#38bdf8"),
                "radius": round(0.11 + 0.05 * math.cbrt(max(0.1, float(b.get("mass", 1.0)))), 3),
            }
            for i, b in enumerate(bodies)
        ],
        "frames": body_frames,
        "metadata": {"solver": solver_used, "vis_scale": round(vis_scale, 4)},
    })

    diag = {
        "kind": "nbody_3d",
        "solver": solver_used,
        "steps": int(len(Y)),
        "t_end": round(float(t_eval[-1]), 4),
        "energy_initial": round(E0, 6),
        "relative_energy_drift": float(f"{rel_dE:.3e}"),
        "angular_momentum_initial": [round(float(x), 6) for x in L0],
        "angular_momentum_drift": float(f"{dL_norm:.3e}"),
        "units": obj.get("units") or {"G": "adimensional (G=1)", "length": "u", "time": "u", "mass": "u"},
        "finite_ok": bool(np.all(np.isfinite(Y))),
    }
    return geoms, diag


def _build_lorenz_3d_geom(obj: dict[str, Any], params: dict[str, float]) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    sigma = float(params.get("sigma", 10.0))
    rho = float(params.get("rho", 28.0))
    beta = float(params.get("beta", 8.0 / 3.0))
    t_end = float(params.get("t_end", 30.0))
    y0 = np.array(obj.get("initial_state") or [1.0, 1.0, 1.0], dtype=np.float64)
    t_eval = np.linspace(0.0, t_end, 1200)

    def rhs(_t, s):
        return [sigma * (s[1] - s[0]), s[0] * (rho - s[2]) - s[1], s[0] * s[1] - beta * s[2]]

    if solve_ivp is not None:
        sol = solve_ivp(rhs, (0.0, t_end), y0, method="RK45", t_eval=t_eval, rtol=1e-7, atol=1e-9)
        Y = sol.y.T
    else:
        Y = np.zeros((len(t_eval), 3))
        Y[0] = y0
        for i in range(len(t_eval) - 1):
            dt = t_eval[i + 1] - t_eval[i]
            k1 = np.array(rhs(0, Y[i]))
            k2 = np.array(rhs(0, Y[i] + 0.5 * dt * k1))
            k3 = np.array(rhs(0, Y[i] + 0.5 * dt * k2))
            k4 = np.array(rhs(0, Y[i] + dt * k3))
            Y[i + 1] = Y[i] + (dt / 6.0) * (k1 + 2 * k2 + 2 * k3 + k4)

    center = np.mean(Y, axis=0)
    centered = Y - center
    vis_scale = 2.7 / max(1e-4, float(np.max(np.abs(centered))))
    pts = np.stack([centered[:, 0] * vis_scale, centered[:, 2] * vis_scale, centered[:, 1] * vis_scale], axis=-1).reshape(-1)
    geom = {
        "id": "lorenz_attractor",
        "kind": "line",
        "name": f"Atractor de Lorenz (σ={sigma}, ρ={rho}, β={beta:.2f})",
        "vertices": np.round(pts, 4).tolist(),
        "color": "#38bdf8",
        "line_width": 2.0,
        "metadata": {"sigma": sigma, "rho": rho, "beta": round(beta, 4)},
    }
    return [geom], {"kind": "ode_trajectory", "samples": len(t_eval), "finite_ok": bool(np.all(np.isfinite(Y)))}


def compile_scientific_scene(spec: dict[str, Any], *, resolution: str = "standard") -> dict[str, Any]:
    """Valida, ejecuta numéricamente y compila un `ScientificSceneSpec` al formato `seraph.sci3d.v1`."""
    t_start = time.perf_counter()
    if not isinstance(spec, dict):
        raise ValueError("La especificación científica debe ser un diccionario válido.")

    scene_id = str(spec.get("scene_id") or f"sci3d-{uuid.uuid4().hex[:8]}")
    revision = int(spec.get("revision") or 1)
    title = str(spec.get("title") or "Escena científica generativa 3D")
    epistemic_status = str(spec.get("epistemic_status") or "pure_math")
    if epistemic_status not in {"established_physics", "provisional_model", "pure_math"}:
        epistemic_status = "provisional_model"

    raw_params = spec.get("parameters") or {}
    param_specs: dict[str, dict[str, Any]] = {}
    param_vals: dict[str, float] = {}
    for k, v in raw_params.items():
        if isinstance(v, dict):
            val = float(v.get("value", 1.0))
            pmin = float(v.get("min", val - max(1.0, abs(val) * 2.0)))
            pmax = float(v.get("max", val + max(1.0, abs(val) * 2.0)))
            step = float(v.get("step", max(0.01, (pmax - pmin) / 100.0)))
            param_specs[k] = {
                "value": val,
                "min": pmin,
                "max": pmax,
                "step": step,
                "unit": str(v.get("unit") or ""),
                "label": str(v.get("label") or k),
            }
            param_vals[k] = val
        elif isinstance(v, (int, float)):
            val = float(v)
            param_specs[k] = {
                "value": val,
                "min": round(val - max(2.0, abs(val) * 2.0), 3),
                "max": round(val + max(2.0, abs(val) * 2.0), 3),
                "step": 0.05,
                "unit": "",
                "label": k,
            }
            param_vals[k] = val

    objects = spec.get("objects") or []
    if not objects:
        raise ValueError("La escena científica requiere al menos un objeto en `objects`.")

    geometries: list[dict[str, Any]] = []
    diagnostics_list: list[dict[str, Any]] = []
    max_frames = 0
    t_min, t_max = 0.0, 0.0

    for idx, obj in enumerate(objects):
        otype = str(obj.get("type") or obj.get("kind") or "explicit_surface").lower()
        obj_copy = dict(obj)
        if spec.get("show_gradient") is not None and "show_gradient" not in obj_copy:
            obj_copy["show_gradient"] = bool(spec["show_gradient"])
        if spec.get("cross_section") and "cross_section" not in obj_copy:
            obj_copy["cross_section"] = spec["cross_section"]

        if otype == "explicit_surface":
            gs, d = _build_explicit_surface_geom(obj_copy, param_vals, resolution=resolution)
        elif otype == "parametric_surface":
            gs, d = _build_parametric_surface_geom(obj_copy, param_vals, resolution=resolution)
        elif otype == "implicit_surface":
            gs, d = _build_implicit_surface_geom(obj_copy, param_vals, resolution=resolution)
        elif otype == "parametric_curve":
            gs, d = _build_parametric_curve_geom(obj_copy, param_vals)
        elif otype in {"nbody_3d", "three_body_3d"}:
            gs, d = _build_nbody_3d_geom(obj_copy, param_vals, resolution=resolution)
        elif otype == "lorenz_3d":
            gs, d = _build_lorenz_3d_geom(obj_copy, param_vals)
        elif otype in {"mesh", "line", "points", "vectors"}:
            # Geometría ya evaluada (p. ej. desde sandbox Python aislado o CAD worker)
            gs = [obj_copy]
            d = {"kind": otype, "finite_ok": True, "vertex_count": len(obj_copy.get("vertices") or []) // 3}
        else:
            raise ValueError(f"Tipo de primitiva científica no soportado: '{otype}'")

        for g in gs:
            if isinstance(g.get("frames"), list) and len(g["frames"]) > max_frames:
                max_frames = len(g["frames"])
                t_min = float(g["frames"][0].get("t", 0.0))
                t_max = float(g["frames"][-1].get("t", 1.0))
        geometries.extend(gs)
        diagnostics_list.append(d)

    elapsed_ms = round((time.perf_counter() - t_start) * 1000.0, 2)
    equations = dict(spec.get("equations") or {})
    if diagnostics_list and diagnostics_list[0].get("sympy_latex") and not equations.get("latex"):
        equations["latex"] = diagnostics_list[0]["sympy_latex"]
    if diagnostics_list and diagnostics_list[0].get("gradient_latex") and not equations.get("gradient_latex"):
        equations["gradient_latex"] = diagnostics_list[0]["gradient_latex"]

    return {
        "schema_version": SCHEMA_VERSION,
        "scene_id": scene_id,
        "revision": revision,
        "title": title,
        "description": str(spec.get("description") or ""),
        "epistemic_status": epistemic_status,
        "assumptions": list(spec.get("assumptions") or []),
        "units": dict(spec.get("units") or {"length": "u", "time": "s"}),
        "equations": equations,
        "parameters": param_specs,
        "show_gradient": bool(spec.get("show_gradient", False)),
        "cross_section": dict(spec.get("cross_section") or {"enabled": False, "axis": "y", "value": 0.0}),
        "resolution": resolution,
        "geometries": geometries,
        "timeline": {
            "enabled": max_frames > 1,
            "t_min": round(t_min, 4),
            "t_max": round(t_max, 4),
            "frame_count": max_frames,
            "duration_s": round(max(4.0, min(14.0, max_frames / 30.0 * 1.5)), 2) if max_frames > 1 else 0.0,
        },
        "diagnostics": {
            "compute_ms": elapsed_ms,
            "scipy_available": SCIPY_AVAILABLE,
            "objects": diagnostics_list,
            "all_finite": all(bool(d.get("finite_ok", True)) for d in diagnostics_list),
        },
        "spec": copy.deepcopy(spec),
    }


def build_scene_from_prompt(prompt: str) -> dict[str, Any]:
    """Construye una especificación científica declarativa nueva a partir de lenguaje natural."""
    raw = str(prompt or "").strip()
    low = _fold(raw)

    # 1. Simulación gravitacional de tres cuerpos en 3D (con Hamiltoniano formal completo)
    if re.search(r"\b(tres\s+cuerpos|3\s+cuerpos|three[\s\-]*body|n[\s\-]*cuerpos)\b", low):
        is_phi = bool(re.search(r"\b(campo\s+phi|campo\s+fi|campo\s+fila|yukawa)\b", low))
        params: dict[str, Any] = {
            "G": {"value": 1.0, "min": 0.2, "max": 3.0, "step": 0.05, "unit": "u³/(u·u²)", "label": "G"},
            "m1": {"value": 1.0, "min": 0.2, "max": 3.0, "step": 0.1, "unit": "M", "label": "Masa m₁"},
            "m2": {"value": 1.0, "min": 0.2, "max": 3.0, "step": 0.1, "unit": "M", "label": "Masa m₂"},
            "m3": {"value": 1.0, "min": 0.2, "max": 3.0, "step": 0.1, "unit": "M", "label": "Masa m₃"},
            "t_end": {"value": 6.3259, "min": 2.0, "max": 18.0, "step": 0.2, "unit": "T", "label": "Horizonte t"},
        }
        if is_phi:
            params["alpha_yukawa"] = {"value": 0.08, "min": -0.5, "max": 0.8, "step": 0.02, "unit": "", "label": "Acoplamiento α (Yukawa)"}
            params["m_phi"] = {"value": 0.6, "min": 0.05, "max": 3.0, "step": 0.05, "unit": "1/L", "label": "Masa m_φ"}
        spec = {
            "title": "Simulación gravitacional 3D de tres cuerpos (SciPy DOP853)" + (" + perturbación Yukawa φ" if is_phi else ""),
            "description": "Integración numérica en 3D con conservación verificada de energía total H y momento angular L.",
            "epistemic_status": "provisional_model" if is_phi else "established_physics",
            "assumptions": [
                "Cuerpos puntuales en 3D con suavizado gravitacional ε = 0.02 para evitar singularidades numéricas.",
                "Integración adaptativa Runge-Kutta de orden 8 (DOP853, rtol=1e-9, atol=1e-11).",
                *(["Término Yukawa escalar α·exp(-m_φ·r) tratado explícitamente como hipótesis provisional efectiva, no como gravedad cuántica demostrada."] if is_phi else ["Unidades normalizadas G=1, m_i=1 (escalables a SI)."]),
            ],
            "units": {"length": "u (escalable a UA)", "time": "u", "mass": "M", "energy": "M·u²/T²"},
            "equations": {
                "hamiltonian_latex": (
                    r"H(\mathbf{q}, \mathbf{p}) = \sum_{i=1}^{3} \frac{\|\mathbf{p}_i\|^2}{2 m_i} - \sum_{1\le i < j \le 3} \frac{G m_i m_j}{\|\mathbf{q}_i - \mathbf{q}_j\|}"
                    + (r"\left(1 + \alpha e^{-m_\phi \|\mathbf{q}_i - \mathbf{q}_j\|}\right)" if is_phi else "")
                ),
                "latex": r"\dot{\mathbf{q}}_i = \frac{\partial H}{\partial \mathbf{p}_i}, \quad \dot{\mathbf{p}}_i = -\frac{\partial H}{\partial \mathbf{q}_i}",
            },
            "parameters": params,
            "objects": [{"id": "nbody_3d_main", "type": "nbody_3d"}],
        }
        return compile_scientific_scene(spec)

    # 2. Atractor de Lorenz 3D
    if "lorenz" in low:
        spec = {
            "title": "Atractor caótico de Lorenz en 3D",
            "epistemic_status": "established_physics",
            "assumptions": ["Sistema dinámico determinista no lineal de convección atmosférica (Lorenz, 1963)."],
            "equations": {"latex": r"\dot{x}=\sigma(y-x),\; \dot{y}=x(\rho-z)-y,\; \dot{z}=xy-\beta z"},
            "parameters": {
                "sigma": {"value": 10.0, "min": 2.0, "max": 25.0, "step": 0.5, "label": "σ"},
                "rho": {"value": 28.0, "min": 5.0, "max": 50.0, "step": 0.5, "label": "ρ"},
                "beta": {"value": 2.6667, "min": 0.5, "max": 6.0, "step": 0.1, "label": "β"},
            },
            "objects": [{"id": "lorenz_0", "type": "lorenz_3d"}],
        }
        return compile_scientific_scene(spec)

    # 3. Superficie explícita arbitraria z = f(x, y) o f(x, y) = ...
    m_z = re.search(r"(?:z\s*(?:\(\s*x\s*,\s*y(?:\s*,\s*t)?\s*\))?|f\s*\(\s*x\s*,\s*y(?:\s*,\s*t)?\s*\))\s*=\s*([^\n;]+)", raw, re.I)
    if m_z:
        expr_raw = re.split(r"\b(?:con|para|donde|sobre|en\s+el\s+dominio|mostrando)\b", m_z.group(1), maxsplit=1, flags=re.I)[0].strip(" .,;?")
        expr_clean = normalize_math_expr(expr_raw)
        # Detectar parámetros libres a, b, c, k, w, omega
        sym_candidates = [name for name in sorted(set(re.findall(r"\b[a-zA-Z]\w*\b", expr_clean)))
                          if name not in {"x", "y", "r", "t", *_SAFE_CONSTS, *_SAFE_NP_FUNCS}]
        params = {}
        for p in sym_candidates[:6]:
            m_val = re.search(rf"\b{re.escape(p)}\s*(?:=|igual\s+a)\s*([+-]?\d+(?:\.\d+)?)", raw, re.I)
            val = float(m_val.group(1)) if m_val else 1.0
            params[p] = {"value": val, "min": round(val - 3.0, 2), "max": round(val + 3.0, 2), "step": 0.05, "label": f"Parámetro {p}"}
        spec = {
            "title": f"Superficie dinámica z(x, y) = {expr_raw}",
            "epistemic_status": "pure_math",
            "assumptions": ["Evaluación numérica validada por AST/NumPy + derivación simbólica del gradiente en SymPy."],
            "parameters": params,
            "show_gradient": bool(re.search(r"\bgradiente\b", low)),
            "cross_section": {"enabled": bool(re.search(r"\bsecci[oó]n\s+transversal\b", low)), "axis": "y", "value": 0.0},
            "objects": [{"id": "explicit_main", "type": "explicit_surface", "expr": expr_clean, "domain_x": [-3.2, 3.2], "domain_y": [-3.2, 3.2]}],
        }
        return compile_scientific_scene(spec)

    # 3.5 Superficie implícita F(x,y,z) = 0 (p. ej. giroide, hiperboloide, x^2+y^2-z^2=1)
    if re.search(r"\b(giroide|gyroid|superficie\s+implicita|hiperboloide)\b", low):
        if "giroide" in low or "gyroid" in low:
            expr_imp = "sin(k*x)*cos(k*y) + sin(k*y)*cos(k*z) + sin(k*z)*cos(k*x)"
            spec = {
                "title": "Superficie implícita mínima Giroide",
                "epistemic_status": "pure_math",
                "equations": {"latex": r"\sin(kx)\cos(ky) + \sin(ky)\cos(kz) + \sin(kz)\cos(kx) = 0"},
                "parameters": {"k": {"value": 1.4, "min": 0.6, "max": 2.6, "step": 0.1, "label": "Frecuencia k"}},
                "objects": [{"id": "gyroid_0", "type": "implicit_surface", "expr": expr_imp, "domain": [-2.4, 2.4]}],
            }
            return compile_scientific_scene(spec)
        spec = {
            "title": "Hiperboloide implícito de una hoja",
            "epistemic_status": "pure_math",
            "equations": {"latex": r"\frac{x^2}{a^2} + \frac{y^2}{a^2} - \frac{z^2}{c^2} = 1"},
            "parameters": {
                "a": {"value": 1.1, "min": 0.4, "max": 2.2, "step": 0.05, "label": "Semieje a"},
                "c": {"value": 1.4, "min": 0.4, "max": 2.5, "step": 0.05, "label": "Semieje c"},
            },
            "objects": [{"id": "hyperboloid_0", "type": "implicit_surface", "expr": "(x**2)/(a**2) + (y**2)/(a**2) - (z**2)/(c**2) - 1", "domain": [-2.6, 2.6]}],
        }
        return compile_scientific_scene(spec)

    # 4. Superficies paramétricas conocidas o nuevas (toro, Möbius, helicoide, Klein, Enneper)
    if re.search(r"\b(mobius|moebius)\b", low):
        spec = {
            "title": "Cinta de Möbius (superficie paramétrica no orientable)",
            "epistemic_status": "pure_math",
            "equations": {"latex": r"\mathbf{r}(u,v)=\left((R + v\cos\frac{u}{2})\cos u,\;(R + v\cos\frac{u}{2})\sin u,\;v\sin\frac{u}{2}\right)"},
            "parameters": {"R": {"value": 2.0, "min": 1.0, "max": 4.0, "step": 0.1, "label": "Radio R"}},
            "objects": [{
                "id": "mobius_0", "type": "parametric_surface",
                "x_expr": "(R + v*cos(u/2))*cos(u)", "y_expr": "(R + v*cos(u/2))*sin(u)", "z_expr": "v*sin(u/2)",
                "u_range": [0.0, 2.0 * math.pi], "v_range": [-0.7, 0.7],
            }],
        }
        return compile_scientific_scene(spec)

    if re.search(r"\b(helicoide|helicoid)\b", low):
        spec = {
            "title": "Helicoide minimal paramétrico",
            "epistemic_status": "pure_math",
            "equations": {"latex": r"\mathbf{r}(u,v)=(u\cos(k v),\;u\sin(k v),\;a v)"},
            "parameters": {
                "a": {"value": 0.65, "min": 0.15, "max": 2.0, "step": 0.05, "label": "Paso axial a"},
                "k": {"value": 1.0, "min": 0.5, "max": 3.0, "step": 0.1, "label": "Frecuencia k"},
            },
            "objects": [{
                "id": "helicoid_0", "type": "parametric_surface",
                "x_expr": "u*cos(k*v)", "y_expr": "u*sin(k*v)", "z_expr": "a*v",
                "u_range": [-2.2, 2.2], "v_range": [-math.pi, math.pi],
            }],
        }
        return compile_scientific_scene(spec)

    if re.search(r"\b(enneper|klein|toro|torus|superficie\s+parametrica)\b", low):
        if "enneper" in low:
            spec = {
                "title": "Superficie minimal de Enneper",
                "epistemic_status": "pure_math",
                "equations": {"latex": r"\mathbf{r}(u,v)=\left(u-\frac{u^3}{3}+uv^2,\;v-\frac{v^3}{3}+vu^2,\;u^2-v^2\right)"},
                "parameters": {"s": {"value": 1.0, "min": 0.4, "max": 1.6, "step": 0.05, "label": "Escala s"}},
                "objects": [{
                    "id": "enneper_0", "type": "parametric_surface",
                    "x_expr": "s*(u - (u**3)/3 + u*(v**2))", "y_expr": "s*(v - (v**3)/3 + v*(u**2))", "z_expr": "s*(u**2 - v**2)",
                    "u_range": [-1.45, 1.45], "v_range": [-1.45, 1.45],
                }],
            }
            return compile_scientific_scene(spec)
        spec = {
            "title": "Toro paramétrico 3D",
            "epistemic_status": "pure_math",
            "equations": {"latex": r"\mathbf{r}(u,v)=((R+r\cos v)\cos u,\;(R+r\cos v)\sin u,\;r\sin v)"},
            "parameters": {
                "R": {"value": 2.0, "min": 1.0, "max": 3.5, "step": 0.1, "label": "Radio mayor R"},
                "r": {"value": 0.75, "min": 0.2, "max": 1.4, "step": 0.05, "label": "Radio menor r"},
            },
            "objects": [{
                "id": "torus_0", "type": "parametric_surface",
                "x_expr": "(R + r*cos(v))*cos(u)", "y_expr": "(R + r*cos(v))*sin(u)", "z_expr": "r*sin(v)",
                "u_range": [0.0, 2.0 * math.pi], "v_range": [0.0, 2.0 * math.pi],
            }],
        }
        return compile_scientific_scene(spec)

    if re.search(r"\b(sombrero\s+mexicano|potencial\s+higgs|higgs|doble\s+pozo)\b", low):
        spec = {
            "title": "Potencial escalar «Sombrero Mexicano» (ruptura espontánea de simetría)",
            "epistemic_status": "established_physics",
            "equations": {"latex": r"V(\phi_1, \phi_2) = -\mu^2(\phi_1^2+\phi_2^2) + \lambda(\phi_1^2+\phi_2^2)^2"},
            "parameters": {
                "mu": {"value": 1.35, "min": 0.3, "max": 2.5, "step": 0.05, "label": "μ"},
                "lam": {"value": 0.28, "min": 0.05, "max": 1.0, "step": 0.02, "label": "λ"},
            },
            "objects": [{
                "id": "mexican_hat_0", "type": "explicit_surface",
                "expr": "-(mu**2)*(x**2 + y**2) + lam*((x**2 + y**2)**2)",
                "domain_x": [-2.6, 2.6], "domain_y": [-2.6, 2.6],
            }],
        }
        return compile_scientific_scene(spec)

    explicit_wave = _build_explicit_wave_only_if_requested(low)
    if explicit_wave is not None:
        return explicit_wave

    # 5. PROHIBIDO sustituir silenciosamente una solicitud no reconocida por otra figura o Yukawa
    _reject_unresolved_scene(raw, low)
    raise UnresolvedScientificSceneError("Escena no resuelta.")


class UnresolvedScientificSceneError(ValueError):
    """Error explícito cuando una solicitud no puede resolverse sin sustituirla silenciosamente."""

    def __init__(self, message: str, *, reason: str = "unrecognized_geometry", missing_info: str = ""):
        super().__init__(message)
        self.reason = reason
        self.missing_info = missing_info


def _is_undefined_physical_field_request(low: str) -> bool:
    """Detecta solicitudes de campos físicos sin ecuación matemática ni modelo establecido explícito."""
    has_field_word = bool(
        re.search(r"\b(campo\s+escalar|campo\s+phi|campo\s+fi|campo\s+cuantico|campo\s+de\s+gauge|campo\s+fisico)\b", low)
    )
    if not has_field_word:
        return False
    has_explicit_math = bool(re.search(r"[=]|x\^|x\*\*|y\^|y\*\*|sin\(|cos\(|exp\(|sqrt\(|yukawa|higgs|sombrero\s+mexicano|coulomb|newton", low))
    return not has_explicit_math


async def _synthesize_spec_with_ai(prompt: str, *, timeout_s: float = 12.0) -> dict[str, Any] | None:
    """Sintetiza una especificación declarativa ScientificSceneSpec vía Gemini JSON (sin código arbitrario)."""
    try:
        import asyncio as _asyncio
        import json as _json
        from .. import config as _cfg
        if not getattr(_cfg, "GEMINI_API_KEY", ""):
            return None
        from google.genai import types
        from .llm_adapter import cognitive_router

        client = cognitive_router._get_gemini_client()
        model_name = cognitive_router.fast_model or _cfg.GEMINI_MODEL_FAST or "gemini-2.5-flash"
        sys_prompt = (
            "Eres el compilador declarativo ScientificSceneSpec de SERAPH. "
            "Convierte la solicitud geométrica/matemática del usuario en UN único objeto JSON válido "
            "(sin Markdown ni texto extra) usando SOLO estas primitivas seguras:\n"
            "1) explicit_surface: {\"type\":\"explicit_surface\",\"expr\":\"...\",\"domain_x\":[-3,3],\"domain_y\":[-3,3]}\n"
            "2) parametric_surface: {\"type\":\"parametric_surface\",\"x_expr\":\"...\",\"y_expr\":\"...\",\"z_expr\":\"...\",\"u_range\":[0,6.283185],\"v_range\":[0,3.141593]}\n"
            "3) implicit_surface: {\"type\":\"implicit_surface\",\"expr\":\"F(x,y,z)\",\"domain\":[-2.6,2.6]}\n"
            "4) parametric_curve: {\"type\":\"parametric_curve\",\"x_expr\":\"...\",\"y_expr\":\"...\",\"z_expr\":\"...\",\"t_range\":[0,6.283185]}\n"
            "Formato exacto:\n"
            "{\"ok\":true,\"title\":\"...\",\"epistemic_status\":\"pure_math\",\"equations\":{\"latex\":\"...\"},"
            "\"parameters\":{\"R\":{\"value\":1.0,\"min\":0.2,\"max\":5.0,\"step\":0.1,\"label\":\"Radio R\"}},"
            "\"objects\":[...]}\n"
            "REGLAS ESTRICTAS:\n"
            "- Si el usuario pide un campo físico o hipótesis sin definir su ecuación matemática (ej. 'simula el campo phi' sin fórmula), "
            "responde {\"ok\":false,\"reason\":\"undefined_physical_field\",\"message\":\"Falta definir la ecuación matemática del campo.\"}.\n"
            "- JAMÁS sustituyas la figura solicitada por otra distinta ni uses Yukawa o interferencia armónica si no se pidió.\n"
            "- Usa sintaxis Python matemática segura (`**`, `sin`, `cos`, `sqrt`, `exp`, `pi`)."
        )
        cfg_kwargs: dict[str, Any] = {
            "system_instruction": sys_prompt,
            "temperature": 0.15,
            "max_output_tokens": 1024,
            "response_mime_type": "application/json",
        }
        if "2.5" in model_name:
            cfg_kwargs["thinking_config"] = types.ThinkingConfig(thinking_budget=0)
        gen_cfg = types.GenerateContentConfig(**cfg_kwargs)

        def _call_sync() -> str:
            resp = client.models.generate_content(
                model=model_name,
                contents=prompt.strip(),
                config=gen_cfg,
            )
            return str(getattr(resp, "text", "") or "")

        raw = await _asyncio.wait_for(_asyncio.to_thread(_call_sync), timeout=timeout_s)
        if not raw:
            return None
        m = re.search(r"\{.*\}", raw, re.S)
        if not m:
            return None
        parsed = _json.loads(m.group(0))
        if not isinstance(parsed, dict):
            return None
        if parsed.get("ok") is False:
            raise UnresolvedScientificSceneError(
                str(parsed.get("message") or "La ecuación o geometría solicitada no está definida."),
                reason=str(parsed.get("reason") or "undefined_physical_field"),
            )
        if not isinstance(parsed.get("objects"), list) or not parsed["objects"]:
            return None
        return parsed
    except UnresolvedScientificSceneError:
        raise
    except Exception:
        return None


async def build_scene_from_prompt_async(prompt: str, *, resolution: str = "standard", use_ai: bool = True) -> dict[str, Any]:
    """Construye una escena científica 3D sin sustituciones silenciosas; usa síntesis declarativa IA solo si es una geometría novedosa."""
    try:
        payload = build_scene_from_prompt(prompt)
        if resolution != "standard":
            payload = compile_scientific_scene(payload["spec"], resolution=resolution)
        return payload
    except UnresolvedScientificSceneError as exc:
        if exc.reason == "undefined_physical_field" or not use_ai:
            raise
        ai_spec = await _synthesize_spec_with_ai(prompt)
        if ai_spec is not None:
            return compile_scientific_scene(ai_spec, resolution=resolution)
        raise


def _build_explicit_wave_only_if_requested(low: str) -> dict[str, Any] | None:
    """Solo construye la onda de interferencia armónica cuando se solicita explícitamente."""
    if not re.search(r"\b(interferencia\s+armonica|onda\s+armonica|onda\s+amortiguada|onda\s+radial|patron\s+de\s+interferencia)\b", low):
        return None
    spec = {
        "title": "Superficie de interferencia armónica amortiguada",
        "epistemic_status": "pure_math",
        "parameters": {
            "A": {"value": 1.25, "min": 0.2, "max": 3.0, "step": 0.05, "label": "Amplitud A"},
            "k": {"value": 1.5, "min": 0.4, "max": 4.0, "step": 0.1, "label": "Número de onda k"},
            "d": {"value": 0.18, "min": 0.0, "max": 0.8, "step": 0.02, "label": "Amortiguamiento d"},
        },
        "objects": [{
            "id": "wave_interference_0", "type": "explicit_surface",
            "expr": "A * cos(k * x - t) * cos(k * y) * exp(-d * (x**2 + y**2))",
            "domain_x": [-3.2, 3.2], "domain_y": [-3.2, 3.2], "t_range": [0.0, 6.2832],
        }],
    }
    return compile_scientific_scene(spec)


# (Mantenemos este bloque al final de build_scene_from_prompt: CERO sustituciones silenciosas)
def _reject_unresolved_scene(raw: str, low: str) -> None:
    if _is_undefined_physical_field_request(low):
        raise UnresolvedScientificSceneError(
            f"No se generó una simulación sustituta para «{raw}»: el campo físico solicitado todavía no tiene una ecuación matemática explícita definida. "
            "Indica la expresión del campo (por ejemplo z = f(x,y), F(x,y,z) = 0 o el potencial específico que deseas modelar).",
            reason="undefined_physical_field",
            missing_info="ecuación matemática del campo o ley física explícita",
        )
    raise UnresolvedScientificSceneError(
        f"No pude resolver «{raw}» de forma exacta sin sustituirla por una figura distinta. "
        "Puedes especificar la expresión explícita z = f(x,y), paramétrica r(u,v) o implícita F(x,y,z) = 0.",
        reason="unrecognized_geometry",
        missing_info="ecuación explícita, paramétrica o implícita",
    )


def _legacy_fallback_removed_marker():
    return None



@dataclass
class ScientificSceneSessionStore:
    """Mantiene la escena 3D dinámica activa con pila de historial para mutaciones incrementales."""

    active_payload: dict[str, Any] | None = None
    history: list[dict[str, Any]] = field(default_factory=list)

    def set_scene(self, payload: dict[str, Any]) -> dict[str, Any]:
        if self.active_payload is not None:
            self.history.append(copy.deepcopy(self.active_payload["spec"]))
            if len(self.history) > 15:
                self.history.pop(0)
        self.active_payload = payload
        return payload

    def mutate(
        self,
        *,
        param_updates: dict[str, float] | None = None,
        show_gradient: bool | None = None,
        cross_section: dict[str, Any] | None = None,
        resolution: str = "standard",
    ) -> dict[str, Any]:
        if not self.active_payload or not isinstance(self.active_payload.get("spec"), dict):
            raise ValueError("No hay una escena científica dinámica activa para modificar.")
        prev_spec = copy.deepcopy(self.active_payload["spec"])
        self.history.append(prev_spec)
        if len(self.history) > 15:
            self.history.pop(0)

        next_spec = copy.deepcopy(prev_spec)
        next_spec["scene_id"] = self.active_payload["scene_id"]
        next_spec["revision"] = int(self.active_payload.get("revision") or 1) + 1
        params = dict(next_spec.get("parameters") or {})
        if param_updates:
            for k, val in param_updates.items():
                if k in params and isinstance(params[k], dict):
                    params[k] = {**params[k], "value": float(val)}
                else:
                    params[k] = {"value": float(val), "min": float(val) - 3.0, "max": float(val) + 3.0, "step": 0.05, "label": k}
            next_spec["parameters"] = params
        if show_gradient is not None:
            next_spec["show_gradient"] = bool(show_gradient)
        if cross_section is not None:
            next_spec["cross_section"] = {
                "enabled": bool(cross_section.get("enabled", True)),
                "axis": str(cross_section.get("axis") or "y"),
                "value": float(cross_section.get("value") or 0.0),
            }
        compiled = compile_scientific_scene(next_spec, resolution=resolution)
        self.active_payload = compiled
        return compiled

    def undo(self) -> dict[str, Any]:
        if not self.history:
            raise ValueError("No hay un estado previo registrado para restaurar.")
        prev_spec = self.history.pop()
        compiled = compile_scientific_scene(prev_spec, resolution="standard")
        self.active_payload = compiled
        return compiled
