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
import hashlib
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


def _fmt_num_clean(v: float) -> str:
    if abs(v) < 1e-9:
        return "0"
    if abs(v - round(v)) < 1e-6:
        return str(int(round(v)))
    return f"{v:.4g}"


def _format_tangent_plane_eq(fx0: float, fy0: float, c0: float) -> tuple[str, str]:
    """Formatea exactamente la ecuación z = fx0*x + fy0*y + c0 en texto y LaTeX."""
    terms_txt: list[str] = []
    terms_tex: list[str] = []

    def _add_var(coef: float, var: str) -> None:
        if abs(coef) < 1e-9:
            return
        sign = "-" if coef < 0 else "+"
        mag = abs(coef)
        mag_s = "" if abs(mag - 1.0) < 1e-6 else _fmt_num_clean(mag)
        if not terms_txt:
            prefix = "-" if coef < 0 else ""
            terms_txt.append(f"{prefix}{mag_s}{var}")
            terms_tex.append(f"{prefix}{mag_s}{var}")
        else:
            terms_txt.append(f" {sign} {mag_s}{var}")
            terms_tex.append(f" {sign} {mag_s}{var}")

    _add_var(fx0, "x")
    _add_var(fy0, "y")
    if abs(c0) >= 1e-9 or not terms_txt:
        c_s = _fmt_num_clean(abs(c0))
        if not terms_txt:
            prefix = "-" if c0 < 0 else ""
            terms_txt.append(f"{prefix}{c_s}")
            terms_tex.append(f"{prefix}{c_s}")
        else:
            sign = "-" if c0 < 0 else "+"
            terms_txt.append(f" {sign} {c_s}")
            terms_tex.append(f" {sign} {c_s}")
    rhs_txt = "".join(terms_txt)
    rhs_tex = "".join(terms_tex)
    return f"z = {rhs_txt}", f"z = {rhs_tex}"


def sympy_metadata_for_explicit(expr: str, param_names: list[str]) -> dict[str, Any]:
    """Deriva LaTeX exacto, derivadas parciales, gradiente y matriz Hessiana vía SymPy."""
    clean = normalize_math_expr(expr)
    try:
        local_syms = {v: sp.Symbol(v, real=True) for v in (["x", "y", "t", "r"] + list(param_names))}
        local_dict = {**_SAFE_SP_FUNCS, **local_syms}
        parsed = sp.sympify(
            clean.replace("hypot(x, y)", "sqrt(x**2 + y**2)").replace("hypot(x,y)", "sqrt(x**2 + y**2)"),
            locals=local_dict,
        )
        if "r" in [str(s) for s in parsed.free_symbols]:
            parsed = parsed.subs(local_syms["r"], sp.sqrt(local_syms["x"] ** 2 + local_syms["y"] ** 2))
        sx, sy = local_syms["x"], local_syms["y"]
        dfx = sp.diff(parsed, sx)
        dfy = sp.diff(parsed, sy)
        fxx = sp.diff(dfx, sx)
        fxy = sp.diff(dfx, sy)
        fyy = sp.diff(dfy, sy)
        # Evitar sp.simplify() costoso sobre derivadas con sqrt/exp/cos anidadas; solo simplificar expresiones cortas
        if len(clean) <= 40 and not re.search(r"\b(cos|sin|exp|sqrt|hypot)\b", clean):
            dfx = sp.simplify(dfx)
            dfy = sp.simplify(dfy)
            fxx = sp.simplify(fxx)
            fxy = sp.simplify(fxy)
            fyy = sp.simplify(fyy)
            det_h = sp.simplify(fxx * fyy - fxy ** 2)
        else:
            det_h = fxx * fyy - fxy ** 2
        hess_mat = sp.Matrix([[fxx, fxy], [fxy, fyy]])
        return {
            "latex": f"z(x,y) = {sp.latex(parsed)}",
            "grad_x_expr": str(dfx),
            "grad_y_expr": str(dfy),
            "partial_x_latex": rf"\frac{{\partial z}}{{\partial x}} = {sp.latex(dfx)}",
            "partial_y_latex": rf"\frac{{\partial z}}{{\partial y}} = {sp.latex(dfy)}",
            "gradient_latex": rf"\nabla z = \left({sp.latex(dfx)},\; {sp.latex(dfy)}\right)",
            "hessian_latex": rf"H(x,y) = {sp.latex(hess_mat)}",
            "det_hessian_latex": rf"\det H = {sp.latex(det_h)}",
            "parsed_expr": parsed,
            "dfx_expr": dfx,
            "dfy_expr": dfy,
            "fxx_expr": fxx,
            "fxy_expr": fxy,
            "fyy_expr": fyy,
            "symbols": local_syms,
        }
    except Exception:
        return {
            "latex": f"z(x,y) = {clean}",
            "grad_x_expr": "",
            "grad_y_expr": "",
            "partial_x_latex": "",
            "partial_y_latex": "",
            "gradient_latex": "",
            "hessian_latex": "",
            "det_hessian_latex": "",
        }


def _extract_level_curves_2d(
    xs: np.ndarray,
    ys: np.ndarray,
    Z: np.ndarray,
    *,
    cx: float,
    cy: float,
    vis_scale: float,
    z_scale: float,
    n_levels: int = 7,
    project_y: float | None = None,
) -> list[float]:
    """Extrae segmentos de curvas de nivel z = c con Marching Squares en 2D."""
    zmin = float(np.nanmin(Z))
    zmax = float(np.nanmax(Z))
    if not math.isfinite(zmin) or not math.isfinite(zmax) or (zmax - zmin) < 1e-6:
        return []
    levels = np.linspace(zmin + 0.1 * (zmax - zmin), zmax - 0.1 * (zmax - zmin), n_levels)
    ny, nx = Z.shape
    segs: list[float] = []
    for c in levels:
        for j in range(ny - 1):
            y0, y1 = float(ys[j]), float(ys[j + 1])
            for i in range(nx - 1):
                v00 = float(Z[j, i] - c)
                v10 = float(Z[j, i + 1] - c)
                v11 = float(Z[j + 1, i + 1] - c)
                v01 = float(Z[j + 1, i] - c)
                if (v00 > 0 and v10 > 0 and v11 > 0 and v01 > 0) or (v00 < 0 and v10 < 0 and v11 < 0 and v01 < 0):
                    continue
                x0, x1 = float(xs[i]), float(xs[i + 1])
                pts: list[tuple[float, float]] = []
                edges = [
                    ((x0, y0, v00), (x1, y0, v10)),
                    ((x1, y0, v10), (x1, y1, v11)),
                    ((x1, y1, v11), (x0, y1, v01)),
                    ((x0, y1, v01), (x0, y0, v00)),
                ]
                for (ax, ay, va), (bx, by, vb) in edges:
                    if (va >= 0 and vb < 0) or (va < 0 and vb >= 0):
                        denom = vb - va
                        t = 0.5 if abs(denom) < 1e-12 else max(0.0, min(1.0, -va / denom))
                        pts.append((ax + t * (bx - ax), ay + t * (by - ay)))
                if len(pts) >= 2:
                    py_val = float(c * z_scale + 0.03) if project_y is None else float(project_y)
                    for k in range(0, len(pts) - 1, 2):
                        pA, pB = pts[k], pts[k + 1]
                        segs.extend([
                            round((pA[0] - cx) * vis_scale, 4), round(py_val, 4), round((pA[1] - cy) * vis_scale, 4),
                            round((pB[0] - cx) * vis_scale, 4), round(py_val, 4), round((pB[1] - cy) * vis_scale, 4),
                        ])
    return segs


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
    z_scale = min(vis_scale, 1.35)

    def _eval_point_calculus(px: float, py: float) -> dict[str, Any]:
        """Evalúa exactamente f, ∇f y Hessiano en (px, py) vía SymPy con respaldo numérico."""
        subs_map = {}
        syms = sym.get("symbols") or {}
        if syms:
            subs_map[syms["x"]] = float(px)
            subs_map[syms["y"]] = float(py)
            if "t" in syms:
                subs_map[syms["t"]] = float(t0)
            for pname, pval in params.items():
                if pname in syms:
                    subs_map[syms[pname]] = float(pval)
        try:
            if sym.get("parsed_expr") is not None:
                z0_val = float(sym["parsed_expr"].evalf(subs=subs_map))
                gx_val = float(sym["dfx_expr"].evalf(subs=subs_map))
                gy_val = float(sym["dfy_expr"].evalf(subs=subs_map))
                fxx_val = float(sym["fxx_expr"].evalf(subs=subs_map))
                fxy_val = float(sym["fxy_expr"].evalf(subs=subs_map))
                fyy_val = float(sym["fyy_expr"].evalf(subs=subs_map))
            else:
                raise ValueError("no_sympy")
        except Exception:
            eps = 1e-4
            z0_val = float(fn(x=px, y=py, r=math.hypot(px, py), t=t0, **params))
            zp_x = float(fn(x=px + eps, y=py, r=math.hypot(px + eps, py), t=t0, **params))
            zm_x = float(fn(x=px - eps, y=py, r=math.hypot(px - eps, py), t=t0, **params))
            zp_y = float(fn(x=px, y=py + eps, r=math.hypot(px, py + eps), t=t0, **params))
            zm_y = float(fn(x=px, y=py - eps, r=math.hypot(px, py - eps), t=t0, **params))
            gx_val = (zp_x - zm_x) / (2 * eps)
            gy_val = (zp_y - zm_y) / (2 * eps)
            fxx_val = (zp_x - 2 * z0_val + zm_x) / (eps * eps)
            fyy_val = (zp_y - 2 * z0_val + zm_y) / (eps * eps)
            zpp = float(fn(x=px + eps, y=py + eps, r=math.hypot(px + eps, py + eps), t=t0, **params))
            zpm = float(fn(x=px + eps, y=py - eps, r=math.hypot(px + eps, py - eps), t=t0, **params))
            zmp = float(fn(x=px - eps, y=py + eps, r=math.hypot(px - eps, py + eps), t=t0, **params))
            zmm = float(fn(x=px - eps, y=py - eps, r=math.hypot(px - eps, py - eps), t=t0, **params))
            fxy_val = (zpp - zpm - zmp + zmm) / (4 * eps * eps)
        det_val = fxx_val * fyy_val - fxy_val * fxy_val
        grad_norm = math.hypot(gx_val, gy_val)
        if grad_norm < 1e-4:
            if det_val > 1e-6 and fxx_val > 0:
                crit_cls = "mínimo local"
            elif det_val > 1e-6 and fxx_val < 0:
                crit_cls = "máximo local"
            elif det_val < -1e-6:
                crit_cls = "punto silla"
            else:
                crit_cls = "crítico degenerado"
        else:
            crit_cls = "punto regular (∇f ≠ 0)"
        return {
            "x0": round(float(px), 6),
            "y0": round(float(py), 6),
            "z0": round(float(z0_val), 6),
            "gx": round(float(gx_val), 6),
            "gy": round(float(gy_val), 6),
            "norm": round(float(grad_norm), 6),
            "hessian": [[round(float(fxx_val), 6), round(float(fxy_val), 6)], [round(float(fxy_val), 6), round(float(fyy_val), 6)]],
            "det_hessian": round(float(det_val), 6),
            "classification": crit_cls,
        }

    # Evaluación puntual del gradiente y/o plano tangente en (x0, y0)
    grad_point_diag = None
    tangent_plane_diag = None
    hessian_point_diag = None
    pt_raw = obj.get("tangent_point") or obj.get("gradient_point")
    want_tangent = bool(obj.get("show_tangent_plane") or obj.get("tangent_point") is not None)
    if pt_raw is not None and isinstance(pt_raw, (list, tuple)) and len(pt_raw) >= 2:
        px, py = float(pt_raw[0]), float(pt_raw[1])
        pt_calc = _eval_point_calculus(px, py)
        grad_point_diag = {
            "x0": pt_calc["x0"], "y0": pt_calc["y0"], "z0": pt_calc["z0"],
            "gx": pt_calc["gx"], "gy": pt_calc["gy"], "norm": pt_calc["norm"],
        }
        hessian_point_diag = {
            "x0": pt_calc["x0"], "y0": pt_calc["y0"],
            "matrix": pt_calc["hessian"],
            "det": pt_calc["det_hessian"],
            "classification": pt_calc["classification"],
        }
        # Vector gradiente destacado en (x0, y0, z0)
        if obj.get("show_gradient") or want_tangent:
            gmag = max(1e-6, pt_calc["norm"])
            g_scale = min(1.3, 0.45 + 0.18 * math.log1p(gmag)) / gmag
            p_vis = [
                round((px - cx) * vis_scale, 4),
                round(pt_calc["z0"] * z_scale + 0.05, 4),
                round((py - cy) * vis_scale, 4),
            ]
            geoms.append({
                "id": f"{obj.get('id') or 'surface_0'}_grad_point",
                "kind": "vectors",
                "name": f"∇z({px:g}, {py:g}) = ({pt_calc['gx']:g}, {pt_calc['gy']:g})",
                "vectors": [{
                    "origin": p_vis,
                    "dir": [round(pt_calc["gx"] * g_scale, 4), round(min(0.6, gmag * 0.12), 4), round(pt_calc["gy"] * g_scale, 4)],
                    "mag": pt_calc["norm"],
                    "color": "#fbbf24",
                }],
                "color": "#fbbf24",
                "metadata": {"type": "gradient_at_point", **grad_point_diag},
            })
            geoms.append({
                "id": f"{obj.get('id') or 'surface_0'}_anchor_point",
                "kind": "points",
                "name": f"Punto ({px:g}, {py:g}, {pt_calc['z0']:g})",
                "points": [{"pos": p_vis, "color": "#fbbf24", "radius": 0.11}],
            })

        if want_tangent:
            fx0, fy0, z0_v = pt_calc["gx"], pt_calc["gy"], pt_calc["z0"]
            c0 = z0_v - fx0 * px - fy0 * py
            eq_txt, eq_tex = _format_tangent_plane_eq(fx0, fy0, c0)
            tangent_plane_diag = {
                "x0": pt_calc["x0"], "y0": pt_calc["y0"], "z0": pt_calc["z0"],
                "fx": fx0, "fy": fy0, "c0": round(float(c0), 6),
                "equation_text": eq_txt,
                "equation_latex": eq_tex,
            }
            half = max(0.7, min(1.8, span_xy * 0.22))
            tx_grid = np.linspace(px - half, px + half, 12)
            ty_grid = np.linspace(py - half, py + half, 12)
            TX, TY = np.meshgrid(tx_grid, ty_grid)
            TZ = np.clip(z0_v + fx0 * (TX - px) + fy0 * (TY - py), -25.0, 25.0)
            tvx = (TX - cx) * vis_scale
            tvz = (TY - cy) * vis_scale
            tvy = TZ * z_scale + 0.02
            tnrm = _compute_grid_normals(tvx, tvy, tvz)
            geoms.append({
                "id": f"{obj.get('id') or 'surface_0'}_tangent_plane",
                "kind": "mesh",
                "name": f"Plano tangente: {eq_txt}",
                "vertices": np.round(np.stack([tvx, tvy, tvz], axis=-1).reshape(-1), 4).tolist(),
                "indices": _grid_triangle_indices(12, 12),
                "normals": np.round(tnrm.reshape(-1), 4).tolist(),
                "color": "#fbbf24",
                "material": {
                    "color": "#fbbf24",
                    "opacity": 0.42,
                    "roughness": 0.25,
                    "metalness": 0.1,
                    "wireframe_overlay": True,
                    "double_sided": True,
                },
                "frames": [],
                "metadata": {"type": "tangent_plane", **tangent_plane_diag},
            })

    # Curvas de nivel opcionales (z = c)
    if obj.get("show_level_curves"):
        lv_surface = _extract_level_curves_2d(xs, ys, Z0, cx=cx, cy=cy, vis_scale=vis_scale, z_scale=z_scale, n_levels=7)
        if lv_surface:
            geoms.append({
                "id": f"{obj.get('id') or 'surface_0'}_level_curves",
                "kind": "line_segments",
                "name": "Curvas de nivel z = c",
                "vertices": lv_surface,
                "color": "#fbbf24",
                "metadata": {"type": "level_curves", "levels": 7},
            })

    # Sección transversal horizontal z = c adicional
    if isinstance(cs, dict) and cs.get("enabled") and str(cs.get("axis") or "").lower() == "z":
        z_cut = float(cs.get("value") or 0.0)
        segs_z = _extract_level_curves_2d(xs, ys, Z0, cx=cx, cy=cy, vis_scale=vis_scale, z_scale=z_scale, n_levels=1)
        # Re-extraer específicamente al nivel z_cut
        segs_exact: list[float] = []
        for j in range(ny - 1):
            for i in range(nx - 1):
                vals = [float(Z0[j, i] - z_cut), float(Z0[j, i + 1] - z_cut), float(Z0[j + 1, i + 1] - z_cut), float(Z0[j + 1, i] - z_cut)]
                if all(v > 0 for v in vals) or all(v < 0 for v in vals):
                    continue
                x0c, x1c, y0c, y1c = float(xs[i]), float(xs[i + 1]), float(ys[j]), float(ys[j + 1])
                pts_c = []
                for (ax, ay, va), (bx, by, vb) in [
                    ((x0c, y0c, vals[0]), (x1c, y0c, vals[1])),
                    ((x1c, y0c, vals[1]), (x1c, y1c, vals[2])),
                    ((x1c, y1c, vals[2]), (x0c, y1c, vals[3])),
                    ((x0c, y1c, vals[3]), (x0c, y0c, vals[0])),
                ]:
                    if (va >= 0 and vb < 0) or (va < 0 and vb >= 0):
                        denom = vb - va
                        t_i = 0.5 if abs(denom) < 1e-12 else max(0.0, min(1.0, -va / denom))
                        pts_c.append((ax + t_i * (bx - ax), ay + t_i * (by - ay)))
                if len(pts_c) >= 2:
                    py_c = round(z_cut * z_scale + 0.04, 4)
                    segs_exact.extend([
                        round((pts_c[0][0] - cx) * vis_scale, 4), py_c, round((pts_c[0][1] - cy) * vis_scale, 4),
                        round((pts_c[1][0] - cx) * vis_scale, 4), py_c, round((pts_c[1][1] - cy) * vis_scale, 4),
                    ])
        if segs_exact or segs_z:
            geoms.append({
                "id": f"{obj.get('id') or 'surface_0'}_section_z",
                "kind": "line_segments",
                "name": f"Sección horizontal (z = {z_cut:.2f})",
                "vertices": segs_exact or segs_z,
                "color": "#fbbf24",
                "metadata": {"axis": "z", "value": z_cut},
            })

    diag = {
        "kind": "explicit_surface",
        "z_min": round(float(np.min(Z0)), 5),
        "z_max": round(float(np.max(Z0)), 5),
        "z_mean": round(float(np.mean(Z0)), 5),
        "vis_scale": round(vis_scale, 6),
        "z_scale": round(z_scale, 6),
        "cx": round(cx, 6),
        "cy": round(cy, 6),
        "vertex_count": int(nx * ny),
        "triangle_count": int(2 * (nx - 1) * (ny - 1)),
        "finite_ok": bool(np.all(np.isfinite(Z0))),
        "has_time_animation": has_t,
        "sympy_latex": sym["latex"],
        "partial_x_latex": sym.get("partial_x_latex", ""),
        "partial_y_latex": sym.get("partial_y_latex", ""),
        "gradient_latex": sym["gradient_latex"],
        "hessian_latex": sym.get("hessian_latex", ""),
        "det_hessian_latex": sym.get("det_hessian_latex", ""),
    }
    if grad_point_diag:
        diag["gradient_at_point"] = grad_point_diag
    if tangent_plane_diag:
        diag["tangent_plane"] = tangent_plane_diag
    if hessian_point_diag:
        diag["hessian_at_point"] = hessian_point_diag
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

    t_range = obj.get("t_range")
    has_t = bool(
        re.search(r"\bt\b", normalize_math_expr(x_expr))
        or re.search(r"\bt\b", normalize_math_expr(y_expr))
        or re.search(r"\bt\b", normalize_math_expr(z_expr))
        or t_range
    )
    t0 = float(t_range[0]) if isinstance(t_range, (list, tuple)) and len(t_range) >= 2 else 0.0
    t1 = float(t_range[1]) if isinstance(t_range, (list, tuple)) and len(t_range) >= 2 else (6.2832 if has_t else 0.0)

    def eval_param_t(tv: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        Xe = np.broadcast_to(fx(u=U, v=V, t=tv, **params), U.shape).astype(np.float64)
        Ye = np.broadcast_to(fy(u=U, v=V, t=tv, **params), U.shape).astype(np.float64)
        Ze = np.broadcast_to(fz(u=U, v=V, t=tv, **params), U.shape).astype(np.float64)
        return Xe, Ye, Ze

    X, Y, Z = eval_param_t(t0)

    # Preservar escala unitaria exacta hasta radio 3.6 para inspección geométrica directa
    max_abs = float(max(np.max(np.abs(X)), np.max(np.abs(Y)), np.max(np.abs(Z)), 1e-4))
    vis_scale = min(1.0, 3.2 / max_abs) if max_abs > 3.6 else (2.4 / max_abs if max_abs < 0.7 else 1.0)
    vx, vy, vz = X * vis_scale, Z * vis_scale, Y * vis_scale

    # Geometría diferencial real: vectores tangentes r_u, r_v, normales N, área y curvaturas (H, K)
    du_step = (float(u_dom[1]) - float(u_dom[0])) / max(1, nu - 1)
    dv_step = (float(v_dom[1]) - float(v_dom[0])) / max(1, nv - 1)
    pts_math = np.stack([X, Y, Z], axis=-1)
    r_v_grid, r_u_grid = np.gradient(pts_math, dv_step, du_step, axis=(0, 1))
    cross_uv = np.cross(r_u_grid, r_v_grid)
    dA = np.linalg.norm(cross_uv, axis=-1)
    surface_area = float(np.sum(dA) * du_step * dv_step)
    N_math = np.where(dA[..., None] > 1e-9, cross_uv / np.maximum(dA[..., None], 1e-9), np.array([0.0, 0.0, 1.0]))

    # Primera y segunda formas fundamentales para curvatura media y gaussiana en zona interior regular
    E = np.sum(r_u_grid * r_u_grid, axis=-1)
    F_ff = np.sum(r_u_grid * r_v_grid, axis=-1)
    G_ff = np.sum(r_v_grid * r_v_grid, axis=-1)
    _, r_uu = np.gradient(r_u_grid, dv_step, du_step, axis=(0, 1))
    r_vv, r_uv = np.gradient(r_v_grid, dv_step, du_step, axis=(0, 1))
    L_ff = np.sum(r_uu * N_math, axis=-1)
    M_ff = np.sum(r_uv * N_math, axis=-1)
    N_ff = np.sum(r_vv * N_math, axis=-1)
    denom_ff = np.maximum(1e-8, E * G_ff - F_ff * F_ff)
    interior = (slice(2, max(3, nv - 2)), slice(2, max(3, nu - 2)))
    K_gauss = (L_ff[interior] * N_ff[interior] - M_ff[interior] ** 2) / denom_ff[interior]
    H_mean = (E[interior] * N_ff[interior] - 2.0 * F_ff[interior] * M_ff[interior] + G_ff[interior] * L_ff[interior]) / (2.0 * denom_ff[interior])
    k_median = float(np.nanmedian(np.clip(K_gauss, -1e3, 1e3))) if K_gauss.size else 0.0
    h_median = float(np.nanmedian(np.clip(H_mean, -1e3, 1e3))) if H_mean.size else 0.0

    # Muestra verificada de marco tangente/normal en el punto regular central (o indicado)
    cj, ci = nv // 2, nu // 2
    if dA[cj, ci] < 1e-6:
        cj, ci = max(1, nv // 3), max(1, nu // 3)
    ru_s = r_u_grid[cj, ci]
    rv_s = r_v_grid[cj, ci]
    nm_s = N_math[cj, ci]
    surface_frame = {
        "u0": round(float(us[ci]), 5),
        "v0": round(float(vs[cj]), 5),
        "point": [round(float(X[cj, ci]), 5), round(float(Y[cj, ci]), 5), round(float(Z[cj, ci]), 5)],
        "r_u": [round(float(c), 5) for c in ru_s],
        "r_v": [round(float(c), 5) for c in rv_s],
        "normal": [round(float(c), 5) for c in nm_s],
        "dot_ru_n": round(float(np.dot(ru_s, nm_s)), 8),
        "dot_rv_n": round(float(np.dot(rv_s, nm_s)), 8),
    }

    normals = _compute_grid_normals(vx, vy, vz)
    verts = np.stack([vx, vy, vz], axis=-1).reshape(-1)
    indices = _grid_triangle_indices(nv, nu)
    mag = np.sqrt(X * X + Y * Y + Z * Z)
    colors = _colormap_scientific(Z if float(np.ptp(Z)) > 1e-5 else mag, obj.get("palette", "seraph_cyan_gold"))

    frames: list[dict[str, Any]] = []
    if has_t and t1 > t0:
        n_frames = 14 if resolution == "preview" else 22
        for fi in range(n_frames):
            tf = t0 + (t1 - t0) * (fi / max(1, n_frames - 1))
            Xf, Yf, Zf = eval_param_t(tf)
            vxf, vyf, vzf = Xf * vis_scale, Zf * vis_scale, Yf * vis_scale
            pts_f = np.stack([vxf, vyf, vzf], axis=-1).reshape(-1)
            frames.append({
                "t": round(tf, 4),
                "positions": np.round(pts_f, 4).tolist(),
                "colors": _colormap_scientific(Zf if float(np.ptp(Zf)) > 1e-5 else np.sqrt(Xf * Xf + Yf * Yf + Zf * Zf), obj.get("palette", "seraph_cyan_gold")),
            })

    geoms: list[dict[str, Any]] = [{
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
        "frames": frames,
        "metadata": {
            "x_expr": x_expr,
            "y_expr": y_expr,
            "z_expr": z_expr,
            "u_range": [round(float(u_dom[0]), 4), round(float(u_dom[1]), 4)],
            "v_range": [round(float(v_dom[0]), 4), round(float(v_dom[1]), 4)],
            "vis_scale": round(vis_scale, 4),
            "has_time": has_t,
        },
    }]

    # Vectores tangentes y normales locales reales si se solicitan
    if obj.get("show_normals"):
        step_u = max(4, nu // 7)
        step_v = max(4, nv // 7)
        vec_list: list[dict[str, Any]] = []
        for j in range(2, nv - 2, step_v):
            for i in range(2, nu - 2, step_u):
                if dA[j, i] < 1e-6:
                    continue
                orig = [round(float(vx[j, i]), 4), round(float(vy[j, i]), 4), round(float(vz[j, i]), 4)]
                n_m = N_math[j, i]
                # Mapear vector matemático (nx, ny, nz) -> Three.js (nx, nz, ny)
                vec_list.append({
                    "origin": orig,
                    "dir": [round(float(n_m[0] * 0.48), 4), round(float(n_m[2] * 0.48), 4), round(float(n_m[1] * 0.48), 4)],
                    "color": "#fbbf24",
                })
                ru_n = r_u_grid[j, i] / max(1e-6, float(np.linalg.norm(r_u_grid[j, i])))
                rv_n = r_v_grid[j, i] / max(1e-6, float(np.linalg.norm(r_v_grid[j, i])))
                vec_list.append({
                    "origin": orig,
                    "dir": [round(float(ru_n[0] * 0.36), 4), round(float(ru_n[2] * 0.36), 4), round(float(ru_n[1] * 0.36), 4)],
                    "color": "#38bdf8",
                })
                vec_list.append({
                    "origin": orig,
                    "dir": [round(float(rv_n[0] * 0.36), 4), round(float(rv_n[2] * 0.36), 4), round(float(rv_n[1] * 0.36), 4)],
                    "color": "#34d399",
                })
        geoms.append({
            "id": f"{obj.get('id') or 'parametric_surface_0'}_normals",
            "kind": "vectors",
            "name": "Normales N (oro) y tangentes r_u, r_v (cian/verde)",
            "vectors": vec_list,
            "color": "#fbbf24",
            "metadata": {"type": "parametric_frame", "count": len(vec_list)},
        })

    # Sección transversal sobre curva isoparamétrica u o v
    cs = obj.get("cross_section")
    if isinstance(cs, dict) and cs.get("enabled"):
        axis = str(cs.get("axis") or "y").lower()
        slice_idx = (nu // 2) if axis == "x" else (nv // 2)
        pts_s = (
            np.stack([vx[:, slice_idx], vy[:, slice_idx], vz[:, slice_idx]], axis=-1).reshape(-1)
            if axis == "x"
            else np.stack([vx[slice_idx, :], vy[slice_idx, :], vz[slice_idx, :]], axis=-1).reshape(-1)
        )
        geoms.append({
            "id": f"{obj.get('id') or 'parametric_surface_0'}_section",
            "kind": "line",
            "name": f"Curva sección ({'u = const' if axis == 'x' else 'v = const'})",
            "vertices": np.round(pts_s, 4).tolist(),
            "color": "#fbbf24",
            "line_width": 3,
        })

    diag = {
        "kind": "parametric_surface",
        "bbox_min": [round(float(np.min(X)), 4), round(float(np.min(Y)), 4), round(float(np.min(Z)), 4)],
        "bbox_max": [round(float(np.max(X)), 4), round(float(np.max(Y)), 4), round(float(np.max(Z)), 4)],
        "vertex_count": int(nu * nv),
        "triangle_count": int(2 * (nu - 1) * (nv - 1)),
        "surface_area": round(surface_area, 4),
        "gaussian_curvature_median": round(k_median, 5),
        "mean_curvature_median": round(h_median, 5),
        "surface_frame": surface_frame,
        "has_time_animation": has_t,
        "vis_scale": round(vis_scale, 6),
        "finite_ok": bool(np.all(np.isfinite(X)) and np.all(np.isfinite(Y)) and np.all(np.isfinite(Z))),
    }
    return geoms, diag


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
    geoms: list[dict[str, Any]] = [geom]

    # Gradiente simbólico de F(x,y,z) y normales reales en puntos regulares si se solicitan
    grad_imp_latex = ""
    try:
        sx, sy, sz = sp.Symbol("x", real=True), sp.Symbol("y", real=True), sp.Symbol("z", real=True)
        loc_imp = {**_SAFE_SP_FUNCS, "x": sx, "y": sy, "z": sz, **{k: sp.Symbol(k, real=True) for k in params}}
        clean_imp = normalize_math_expr(expr)
        parsed_imp = sp.sympify(clean_imp, locals=loc_imp)
        gx_s = sp.simplify(sp.diff(parsed_imp, sx))
        gy_s = sp.simplify(sp.diff(parsed_imp, sy))
        gz_s = sp.simplify(sp.diff(parsed_imp, sz))
        grad_imp_latex = rf"\nabla F = \left({sp.latex(gx_s)},\; {sp.latex(gy_s)},\; {sp.latex(gz_s)}\right)"
    except Exception:
        grad_imp_latex = ""

    if obj.get("show_normals") or obj.get("show_gradient"):
        n_pts_all = len(verts) // 3
        stride = max(3, n_pts_all // 60)
        arrows_imp: list[dict[str, Any]] = []
        for idx_v in range(0, n_pts_all, stride):
            px_v, py_v, pz_v = verts[idx_v * 3], verts[idx_v * 3 + 1], verts[idx_v * 3 + 2]
            nx_v, ny_v, nz_v = normals[idx_v * 3], normals[idx_v * 3 + 1], normals[idx_v * 3 + 2]
            ln_n = math.sqrt(nx_v * nx_v + ny_v * ny_v + nz_v * nz_v)
            if ln_n < 1e-4:
                continue
            arrows_imp.append({
                "origin": [round(px_v, 4), round(py_v, 4), round(pz_v, 4)],
                "dir": [round(nx_v / ln_n * 0.42, 4), round(ny_v / ln_n * 0.42, 4), round(nz_v / ln_n * 0.42, 4)],
                "color": "#fbbf24",
            })
        geoms.append({
            "id": f"{obj.get('id') or 'implicit_surface_0'}_normals",
            "kind": "vectors",
            "name": "Normales ∇F en puntos regulares",
            "vectors": arrows_imp,
            "color": "#fbbf24",
        })

    return geoms, {
        "kind": "implicit_surface",
        "vertex_count": len(verts) // 3,
        "triangle_count": len(indices) // 3,
        "gradient_latex": grad_imp_latex,
        "finite_ok": True,
    }


def _build_vector_field_geom(obj: dict[str, Any], params: dict[str, float], resolution: str = "standard") -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Construye un campo vectorial 3D F(x,y,z) = (fx, fy, fz) con divergencia, rotacional y líneas de campo RK4."""
    fx_expr = str(obj.get("fx") or "-y")
    fy_expr = str(obj.get("fy") or "x")
    fz_expr = str(obj.get("fz") or "0.2*z")
    dom = obj.get("domain") or [-2.4, 2.4]
    lo, hi = float(dom[0]), float(dom[1])
    n = 4 if resolution == "preview" else (6 if resolution == "high" else 5)
    allowed = {"x", "y", "z", "r", "t", *params.keys()}
    ffx = compile_safe_numpy_expr(fx_expr, allowed)
    ffy = compile_safe_numpy_expr(fy_expr, allowed)
    ffz = compile_safe_numpy_expr(fz_expr, allowed)

    lin = np.linspace(lo, hi, n)
    vis_scale = 5.0 / max(1e-4, hi - lo)
    mid = 0.5 * (lo + hi)
    arrows: list[dict[str, Any]] = []
    mags: list[float] = []
    for xi in lin:
        for yi in lin:
            for zi in lin:
                ri = math.sqrt(xi * xi + yi * yi + zi * zi)
                vx_m = float(ffx(x=xi, y=yi, z=zi, r=ri, t=0.0, **params))
                vy_m = float(ffy(x=xi, y=yi, z=zi, r=ri, t=0.0, **params))
                vz_m = float(ffz(x=xi, y=yi, z=zi, r=ri, t=0.0, **params))
                mag = math.sqrt(vx_m * vx_m + vy_m * vy_m + vz_m * vz_m)
                if not math.isfinite(mag) or mag < 1e-6:
                    continue
                mags.append(mag)
                scale_a = min(0.72, 0.25 + 0.16 * math.log1p(mag)) / mag
                arrows.append({
                    "origin": [round((xi - mid) * vis_scale, 4), round((zi - mid) * vis_scale, 4), round((yi - mid) * vis_scale, 4)],
                    "dir": [round(vx_m * scale_a, 4), round(vz_m * scale_a, 4), round(vy_m * scale_a, 4)],
                    "mag": round(mag, 4),
                    "color": "#fbbf24" if mag > 2.2 else "#38bdf8",
                })

    geoms: list[dict[str, Any]] = [{
        "id": str(obj.get("id") or "vector_field_0"),
        "kind": "vectors",
        "name": str(obj.get("name") or f"Campo vectorial F = ({fx_expr}, {fy_expr}, {fz_expr})"),
        "vectors": arrows,
        "color": "#38bdf8",
        "metadata": {"fx": fx_expr, "fy": fy_expr, "fz": fz_expr, "count": len(arrows)},
    }]

    # Líneas de campo (streamlines RK4) cuando están habilitadas
    if obj.get("show_field_lines", True):
        seeds = [
            (lo * 0.55, 0.0, 0.0), (hi * 0.55, 0.0, 0.0),
            (0.0, lo * 0.55, 0.0), (0.0, hi * 0.55, 0.0),
            (lo * 0.45, lo * 0.45, lo * 0.35), (hi * 0.45, hi * 0.45, hi * 0.35),
        ]
        dt = 0.06
        for si, s0 in enumerate(seeds):
            p = np.array(s0, dtype=np.float64)
            pts_s: list[float] = []
            for _ in range(70):
                if np.any(np.abs(p) > hi * 1.35):
                    break
                pts_s.extend([round(float((p[0] - mid) * vis_scale), 4), round(float((p[2] - mid) * vis_scale), 4), round(float((p[1] - mid) * vis_scale), 4)])
                def _eval_v(pt_v):
                    rv = float(np.linalg.norm(pt_v))
                    vv = np.array([
                        float(ffx(x=pt_v[0], y=pt_v[1], z=pt_v[2], r=rv, t=0.0, **params)),
                        float(ffy(x=pt_v[0], y=pt_v[1], z=pt_v[2], r=rv, t=0.0, **params)),
                        float(ffz(x=pt_v[0], y=pt_v[1], z=pt_v[2], r=rv, t=0.0, **params)),
                    ], dtype=np.float64)
                    nv_l = float(np.linalg.norm(vv))
                    return vv / max(nv_l, 1e-6) if nv_l > 1e-6 else np.zeros(3)
                k1 = _eval_v(p)
                k2 = _eval_v(p + 0.5 * dt * k1)
                k3 = _eval_v(p + 0.5 * dt * k2)
                k4 = _eval_v(p + dt * k3)
                step_v = (dt / 6.0) * (k1 + 2 * k2 + 2 * k3 + k4)
                if float(np.linalg.norm(step_v)) < 1e-5:
                    break
                p = p + step_v
            if len(pts_s) >= 6:
                geoms.append({
                    "id": f"streamline_{si}",
                    "kind": "line",
                    "name": f"Línea de campo {si + 1}",
                    "vertices": pts_s,
                    "color": "#fbbf24" if si % 2 == 0 else "#34d399",
                    "line_width": 2.0,
                })

    # Divergencia y rotacional simbólicos vía SymPy
    div_latex = ""
    curl_latex = ""
    try:
        sx, sy, sz = sp.Symbol("x", real=True), sp.Symbol("y", real=True), sp.Symbol("z", real=True)
        loc_v = {**_SAFE_SP_FUNCS, "x": sx, "y": sy, "z": sz, **{k: sp.Symbol(k, real=True) for k in params}}
        px_s = sp.sympify(normalize_math_expr(fx_expr), locals=loc_v)
        py_s = sp.sympify(normalize_math_expr(fy_expr), locals=loc_v)
        pz_s = sp.sympify(normalize_math_expr(fz_expr), locals=loc_v)
        div_s = sp.simplify(sp.diff(px_s, sx) + sp.diff(py_s, sy) + sp.diff(pz_s, sz))
        curl_s = (
            sp.simplify(sp.diff(pz_s, sy) - sp.diff(py_s, sz)),
            sp.simplify(sp.diff(px_s, sz) - sp.diff(pz_s, sx)),
            sp.simplify(sp.diff(py_s, sx) - sp.diff(px_s, sy)),
        )
        div_latex = rf"\nabla \cdot \mathbf{{F}} = {sp.latex(div_s)}"
        curl_latex = rf"\nabla \times \mathbf{{F}} = \left({sp.latex(curl_s[0])},\; {sp.latex(curl_s[1])},\; {sp.latex(curl_s[2])}\right)"
    except Exception:
        pass

    return geoms, {
        "kind": "vector_field",
        "vector_count": len(arrows),
        "max_magnitude": round(max(mags), 4) if mags else 0.0,
        "divergence_latex": div_latex,
        "curl_latex": curl_latex,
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


VALID_MOTION_REGIMES = {
    "prescribed_parametric",
    "surface_constrained",
    "ode_integration",
    "force_field",
    "geodesic",
}

VALID_REPRESENTATION_MODES = {"solid", "wireframe", "points", "lines", "transparent"}


def _build_particle_motion_geom(
    obj: dict[str, Any],
    params: dict[str, float],
    *,
    parent_meta: dict[str, dict[str, Any]],
    resolution: str = "standard",
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Construye una partícula + trayectoria 3D diferenciando estrictamente 5 regímenes físicos/cinemáticos:

    1. `prescribed_parametric`: curva paramétrica prescrita r(t) (NO simulación física).
    2. `surface_constrained`: movimiento restringido a una superficie padre (recalculado automáticamente
       cuando cambian los parámetros de la superficie, p.ej. ancho `w` o radio `R` de una cinta de Möbius;
       respeta cierre en 2π para v=0 vs 4π para v≠0 en superficies no orientables).
    3. `ode_integration`: integración numérica RK45/RK4 de un sistema EDO 3D dr/dt = f(r, t).
    4. `force_field`: integración dinámica m·d²r/dt² = F(r, v, t) con masa, velocidad inicial y energía.
    5. `geodesic`: integración real RK45/RK4 de geodésica ecuatorial de Schwarzschild
       (nula d²u/dφ² + u = 3Mu² o temporal d²u/dφ² + u = M/L² + 3Mu²) con hipótesis explícitas.
    """
    oid = str(obj.get("id") or "particle_0")
    name = str(obj.get("name") or "Partícula 3D")
    regime = str(obj.get("motion_regime") or "prescribed_parametric").lower().strip()
    if regime not in VALID_MOTION_REGIMES:
        regime = "prescribed_parametric"
    color = str(obj.get("color") or "#fbbf24")
    traj_color = str(obj.get("trajectory_color") or "#38bdf8")
    radius = max(0.06, min(0.38, float(obj.get("radius") or 0.14)))
    mass = max(1e-4, float(params.get(str(obj.get("mass_param") or "mass"), obj.get("mass", 1.0))))
    speed_param = str(obj.get("speed_param") or "particle_speed")
    speed = max(0.05, float(params.get(speed_param, params.get("speed", obj.get("speed", 1.0)))))
    samples = max(48, min(600, int(obj.get("samples") or (140 if resolution == "preview" else 220))))
    emit_particle = bool(obj.get("emit_particle", True))

    pts_math: np.ndarray  # shape (N, 3) in mathematical (x, y, z)
    ts: np.ndarray        # shape (N,)
    vis_scale = 1.0
    offset_xy = (0.0, 0.0)
    z_scale_override: float | None = None
    extra_diag: dict[str, Any] = {
        "kind": "particle_motion",
        "object_id": oid,
        "motion_regime": regime,
        "speed": round(speed, 4),
    }

    if regime == "surface_constrained":
        parent_id = str(obj.get("parent_object_id") or "")
        pinfo = parent_meta.get(parent_id)
        if pinfo is None and parent_meta:
            parent_id, pinfo = next(iter(parent_meta.items()))
        if pinfo is None:
            raise ValueError("El movimiento restringido a superficie requiere una superficie padre activa en la escena.")
        pobj = pinfo["obj"]
        ptype = str(pobj.get("type") or pobj.get("kind") or "")
        vis_scale = float(pinfo.get("vis_scale", 1.0))

        if ptype == "parametric_surface":
            px_e = str(pobj.get("x_expr") or "cos(u)")
            py_e = str(pobj.get("y_expr") or "sin(u)")
            pz_e = str(pobj.get("z_expr") or "0")
            u_dom = pobj.get("u_range") or [0.0, 2.0 * math.pi]
            v_dom = pobj.get("v_range") or [-0.5, 0.5]
            v_offset = float(params.get(str(obj.get("v_param") or "particle_v"), obj.get("v_offset", 0.0)))
            v_offset = max(float(v_dom[0]), min(float(v_dom[1]), v_offset))
            is_mobius_like = bool(re.search(r"\bu\s*/\s*2\b|\b0\.5\s*\*\s*u\b", f"{px_e} {py_e} {pz_e}"))
            u0 = float(obj.get("u_start", u_dom[0]))
            if obj.get("u_span") is not None:
                u_span = float(obj["u_span"])
                closed_note = f"recorrido paramétrico Δu = {u_span:.3f}"
            elif is_mobius_like:
                if abs(v_offset) < 1e-6:
                    u_span = 2.0 * math.pi
                    closed_note = "2π (curva central v = 0 en banda de Möbius; cierra en una vuelta)"
                else:
                    u_span = 4.0 * math.pi
                    closed_note = "4π (trayectoria con v ≠ 0 en superficie no orientable de Möbius; requiere dos vueltas para cerrar)"
            else:
                u_span = float(u_dom[1]) - float(u_dom[0])
                closed_note = f"dominio paramétrico Δu = {u_span:.3f}"

            us = np.linspace(u0, u0 + u_span, samples)
            vs = np.full_like(us, v_offset)
            ts = np.linspace(0.0, abs(u_span) / max(0.05, speed), samples)
            allowed = {"u", "v", "t", *params.keys()}
            fx = compile_safe_numpy_expr(px_e, allowed)
            fy = compile_safe_numpy_expr(py_e, allowed)
            fz = compile_safe_numpy_expr(pz_e, allowed)
            X = np.broadcast_to(fx(u=us, v=vs, t=0.0, **params), us.shape).astype(np.float64)
            Y = np.broadcast_to(fy(u=us, v=vs, t=0.0, **params), us.shape).astype(np.float64)
            Z = np.broadcast_to(fz(u=us, v=vs, t=0.0, **params), us.shape).astype(np.float64)
            pts_math = np.stack([X, Y, Z], axis=-1)
            extra_diag.update({
                "parent_object_id": parent_id,
                "v_offset": round(v_offset, 5),
                "u_span_rad": round(u_span, 5),
                "closed_period": closed_note,
                "is_physical_simulation": False,
                "epistemic_note": "Movimiento cinemático restringido geométricamente a la superficie padre (no deriva de fuerzas físicas).",
            })
        elif ptype == "explicit_surface":
            z_e = str(pobj.get("expr") or "0")
            dom_x = pobj.get("domain_x") or [-3.0, 3.0]
            dom_y = pobj.get("domain_y") or [-3.0, 3.0]
            r_path = float(obj.get("path_radius") or min(abs(dom_x[1] - dom_x[0]), abs(dom_y[1] - dom_y[0])) * 0.28)
            cx = float(pinfo.get("cx", 0.5 * (dom_x[0] + dom_x[1])))
            cy = float(pinfo.get("cy", 0.5 * (dom_y[0] + dom_y[1])))
            offset_xy = (cx, cy)
            z_scale_override = float(pinfo.get("z_scale", vis_scale))
            ang = np.linspace(0.0, 2.0 * math.pi, samples)
            ts = np.linspace(0.0, 2.0 * math.pi / max(0.05, speed), samples)
            X = cx + r_path * np.cos(ang)
            Y = cy + r_path * np.sin(ang)
            R = np.sqrt(X * X + Y * Y)
            fz = compile_safe_numpy_expr(z_e, {"x", "y", "r", "t", *params.keys()})
            Z = np.broadcast_to(fz(x=X, y=Y, r=R, t=0.0, **params), X.shape).astype(np.float64)
            pts_math = np.stack([X, Y, Z], axis=-1)
            extra_diag.update({
                "parent_object_id": parent_id,
                "path_radius": round(r_path, 4),
                "is_physical_simulation": False,
                "epistemic_note": "Trayectoria cinemática restringida sobre la superficie z = f(x, y).",
            })
        else:
            raise ValueError(f"La superficie padre '{parent_id}' de tipo '{ptype}' no soporta restricción paramétrica directa.")

    elif regime == "force_field":
        force_expr = obj.get("force_expr") or ["-x", "-y", "-z"]
        if not isinstance(force_expr, (list, tuple)) or len(force_expr) < 3:
            raise ValueError("`force_field` requiere `force_expr = [Fx, Fy, Fz]`.")
        pos0 = [float(c) for c in (obj.get("initial_position") or [2.0, 0.0, 0.4])[:3]]
        vel0 = [float(c) for c in (obj.get("initial_velocity") or [0.0, 1.1, 0.2])[:3]]
        t_end = max(0.2, float(params.get("t_end", obj.get("t_end", 10.0))))
        allowed = {"x", "y", "z", "vx", "vy", "vz", "r", "t", "m", *params.keys()}
        fFx = compile_safe_numpy_expr(str(force_expr[0]), allowed)
        fFy = compile_safe_numpy_expr(str(force_expr[1]), allowed)
        fFz = compile_safe_numpy_expr(str(force_expr[2]), allowed)
        pot_fn = None
        if obj.get("potential_expr"):
            pot_fn = compile_safe_numpy_expr(str(obj["potential_expr"]), {"x", "y", "z", "r", *params.keys()})

        y0 = np.array(pos0 + vel0, dtype=np.float64)
        ts = np.linspace(0.0, t_end, samples)

        def rhs_force(tv: float, s: np.ndarray) -> np.ndarray:
            x, y, z, vx, vy, vz = s
            rv = math.sqrt(x * x + y * y + z * z)
            kw = {"x": x, "y": y, "z": z, "vx": vx, "vy": vy, "vz": vz, "r": rv, "t": tv, "m": mass, **params}
            ax = float(fFx(**kw)) / mass
            ay = float(fFy(**kw)) / mass
            az = float(fFz(**kw)) / mass
            return np.array([vx, vy, vz, ax, ay, az], dtype=np.float64)

        if solve_ivp is not None:
            sol = solve_ivp(rhs_force, (0.0, t_end), y0, method="DOP853", t_eval=ts, rtol=1e-8, atol=1e-10)
            Y = sol.y.T
            solver_name = "scipy.solve_ivp(DOP853)"
        else:
            solver_name = "numpy_rk4"
            Y = np.zeros((samples, 6), dtype=np.float64)
            Y[0] = y0
            for i in range(samples - 1):
                dt = ts[i + 1] - ts[i]
                k1 = rhs_force(ts[i], Y[i])
                k2 = rhs_force(ts[i] + 0.5 * dt, Y[i] + 0.5 * dt * k1)
                k3 = rhs_force(ts[i] + 0.5 * dt, Y[i] + 0.5 * dt * k2)
                k4 = rhs_force(ts[i] + dt, Y[i] + dt * k3)
                Y[i + 1] = Y[i] + (dt / 6.0) * (k1 + 2 * k2 + 2 * k3 + k4)

        pts_math = Y[:, :3]
        vels = Y[:, 3:6]
        speeds = np.linalg.norm(vels, axis=1)
        ke = 0.5 * mass * (speeds ** 2)
        extra_diag.update({
            "is_physical_simulation": True,
            "solver": solver_name,
            "mass": round(mass, 4),
            "initial_position": pos0,
            "initial_velocity": vel0,
            "kinetic_energy_initial": round(float(ke[0]), 6),
            "kinetic_energy_final": round(float(ke[-1]), 6),
            "max_speed": round(float(np.max(speeds)), 5),
            "mean_speed": round(float(np.mean(speeds)), 5),
        })
        if pot_fn is not None:
            r_arr = np.linalg.norm(pts_math, axis=1)
            V_arr = np.broadcast_to(
                pot_fn(x=pts_math[:, 0], y=pts_math[:, 1], z=pts_math[:, 2], r=r_arr, **params),
                r_arr.shape,
            ).astype(np.float64)
            E_arr = ke + V_arr
            e0 = float(E_arr[0])
            extra_diag["total_energy_initial"] = round(e0, 6)
            extra_diag["relative_energy_drift"] = float(f"{np.max(np.abs(E_arr - e0)) / max(1e-12, abs(e0)):.3e}")
        max_abs = float(max(np.max(np.abs(pts_math)), 1e-4))
        vis_scale = min(1.0, 2.8 / max_abs) if max_abs > 3.4 else 1.0

    elif regime == "ode_integration":
        ode_expr = obj.get("ode_expr") or ["-y", "x", "-0.1*z"]
        if not isinstance(ode_expr, (list, tuple)) or len(ode_expr) < 3:
            raise ValueError("`ode_integration` requiere `ode_expr = [dx_dt, dy_dt, dz_dt]`.")
        pos0 = [float(c) for c in (obj.get("initial_position") or [1.5, 0.2, 0.8])[:3]]
        t_end = max(0.2, float(params.get("t_end", obj.get("t_end", 12.0))))
        allowed = {"x", "y", "z", "r", "t", *params.keys()}
        fdx = compile_safe_numpy_expr(str(ode_expr[0]), allowed)
        fdy = compile_safe_numpy_expr(str(ode_expr[1]), allowed)
        fdz = compile_safe_numpy_expr(str(ode_expr[2]), allowed)
        ts = np.linspace(0.0, t_end, samples)
        y0 = np.array(pos0, dtype=np.float64)

        def rhs_ode(tv: float, s: np.ndarray) -> np.ndarray:
            x, y, z = s
            rv = math.sqrt(x * x + y * y + z * z)
            kw = {"x": x, "y": y, "z": z, "r": rv, "t": tv, **params}
            return np.array([float(fdx(**kw)), float(fdy(**kw)), float(fdz(**kw))], dtype=np.float64)

        if solve_ivp is not None:
            sol = solve_ivp(rhs_ode, (0.0, t_end), y0, method="RK45", t_eval=ts, rtol=1e-7, atol=1e-9)
            pts_math = sol.y.T
            solver_name = "scipy.solve_ivp(RK45)"
        else:
            solver_name = "numpy_rk4"
            pts_math = np.zeros((samples, 3), dtype=np.float64)
            pts_math[0] = y0
            for i in range(samples - 1):
                dt = ts[i + 1] - ts[i]
                k1 = rhs_ode(ts[i], pts_math[i])
                k2 = rhs_ode(ts[i] + 0.5 * dt, pts_math[i] + 0.5 * dt * k1)
                k3 = rhs_ode(ts[i] + 0.5 * dt, pts_math[i] + 0.5 * dt * k2)
                k4 = rhs_ode(ts[i] + dt, pts_math[i] + dt * k3)
                pts_math[i + 1] = pts_math[i] + (dt / 6.0) * (k1 + 2 * k2 + 2 * k3 + k4)

        max_abs = float(max(np.max(np.abs(pts_math)), 1e-4))
        vis_scale = min(1.0, 2.8 / max_abs) if max_abs > 3.4 else 1.0
        extra_diag.update({
            "is_physical_simulation": True,
            "solver": solver_name,
            "initial_position": pos0,
        })

    elif regime == "geodesic":
        # Integración real RK4 de la geodésica ecuatorial de Schwarzschild (G = c = 1):
        #   nula (fotón):   d²u/dφ² + u = 3 M u²
        #   temporal (masa): d²u/dφ² + u = M / L² + 3 M u²
        M = max(0.05, float(params.get("M", obj.get("M", 1.0))))
        b = max(0.5, float(params.get("b", obj.get("b", 5.6 * M))))
        geo_type = str(obj.get("geodesic_type") or "null").lower()
        r_start = max(4.0 * M, float(obj.get("r_start", 16.0 * M)))
        L_ang = max(0.5, float(params.get("L", obj.get("L", 4.2 * M))))
        u0 = 1.0 / r_start
        du_sq = max(1e-9, 1.0 / (b * b) - u0 * u0 * (1.0 - 2.0 * M * u0))
        du0 = math.sqrt(du_sq)
        dphi = 0.015
        phi = 0.0
        u_cur, du_cur = u0, du0
        xs_g, ys_g, zs_g, phis_g = [], [], [], []
        captured = False
        r_min = r_start

        def _acc_u(uv: float) -> float:
            return (3.0 * M * uv * uv - uv) + (M / (L_ang * L_ang) if geo_type == "timelike" else 0.0)

        for _ in range(1800):
            if u_cur <= 1e-5 or phi > 4.0 * math.pi:
                break
            r_cur = 1.0 / u_cur
            if r_cur < r_min:
                r_min = r_cur
            if r_cur <= 2.02 * M:
                captured = True
                break
            if r_cur > r_start * 1.15 and len(xs_g) > 25:
                break
            xs_g.append(r_cur * math.cos(phi))
            ys_g.append(r_cur * math.sin(phi))
            zs_g.append(0.0)
            phis_g.append(phi)
            k1_u, k1_du = du_cur, _acc_u(u_cur)
            k2_u, k2_du = du_cur + 0.5 * dphi * k1_du, _acc_u(u_cur + 0.5 * dphi * k1_u)
            k3_u, k3_du = du_cur + 0.5 * dphi * k2_du, _acc_u(u_cur + 0.5 * dphi * k2_u)
            k4_u, k4_du = du_cur + dphi * k3_du, _acc_u(u_cur + dphi * k3_u)
            u_cur += (dphi / 6.0) * (k1_u + 2 * k2_u + 2 * k3_u + k4_u)
            du_cur += (dphi / 6.0) * (k1_du + 2 * k2_du + 2 * k3_du + k4_du)
            phi += dphi

        if len(xs_g) < 4:
            raise ValueError("La integración de la geodésica de Schwarzschild no produjo suficientes puntos válidos.")
        pts_math = np.stack([np.array(xs_g), np.array(ys_g), np.array(zs_g)], axis=-1)
        ts = np.linspace(0.0, float(phis_g[-1]) / max(0.05, speed), len(xs_g))
        max_abs = float(max(np.max(np.abs(pts_math)), 1e-4))
        vis_scale = min(1.0, 3.0 / max_abs) if max_abs > 3.2 else 1.0
        extra_diag.update({
            "is_physical_simulation": True,
            "solver": "rk4_schwarzschild_geodesic",
            "geodesic_type": geo_type,
            "M": round(M, 4),
            "b": round(b, 4),
            "event_horizon_rs": round(2.0 * M, 4),
            "photon_sphere_rph": round(3.0 * M, 4),
            "r_min": round(r_min, 5),
            "captured_by_horizon": captured,
            "deflection_rad": round(max(0.0, float(phis_g[-1]) - math.pi), 5) if not captured else None,
            "assumptions": "Métrica de Schwarzschild estática y esféricamente simétrica en plano ecuatorial θ = π/2 (G = c = 1).",
        })

    else:
        # prescribed_parametric
        x_e = str(obj.get("x_expr") or "2.0*cos(t)")
        y_e = str(obj.get("y_expr") or "2.0*sin(t)")
        z_e = str(obj.get("z_expr") or "0.4*sin(2*t)")
        t_dom = obj.get("t_range") or [0.0, 2.0 * math.pi]
        ts_raw = np.linspace(float(t_dom[0]), float(t_dom[1]), samples)
        ts = ts_raw / max(0.05, speed)
        allowed = {"t", *params.keys()}
        fx = compile_safe_numpy_expr(x_e, allowed)
        fy = compile_safe_numpy_expr(y_e, allowed)
        fz = compile_safe_numpy_expr(z_e, allowed)
        X = np.broadcast_to(fx(t=ts_raw, **params), ts_raw.shape).astype(np.float64)
        Y = np.broadcast_to(fy(t=ts_raw, **params), ts_raw.shape).astype(np.float64)
        Z = np.broadcast_to(fz(t=ts_raw, **params), ts_raw.shape).astype(np.float64)
        pts_math = np.stack([X, Y, Z], axis=-1)
        if parent_meta:
            vis_scale = float(next(iter(parent_meta.values())).get("vis_scale", 1.0))
        else:
            max_abs = float(max(np.max(np.abs(pts_math)), 1e-4))
            vis_scale = min(1.0, 2.8 / max_abs) if max_abs > 3.4 else 1.0
        extra_diag.update({
            "is_physical_simulation": False,
            "epistemic_note": "Movimiento paramétrico prescrito r(t) (cinemática programada; no es integración dinámica de fuerzas).",
        })

    if not bool(np.all(np.isfinite(pts_math))):
        raise ValueError(f"La trayectoria de '{oid}' produjo valores no finitos (NaN/Inf).")

    # Velocidad instantánea y energía cinética numérica si no fue calculada por force_field
    if "max_speed" not in extra_diag and len(pts_math) >= 2:
        dt_arr = np.maximum(1e-6, np.diff(ts))
        dr = np.linalg.norm(np.diff(pts_math, axis=0), axis=1)
        sp_arr = dr / dt_arr
        extra_diag["max_speed"] = round(float(np.max(sp_arr)), 5)
        extra_diag["mean_speed"] = round(float(np.mean(sp_arr)), 5)
        extra_diag["kinetic_energy_mean"] = round(float(0.5 * mass * np.mean(sp_arr ** 2)), 5)
    extra_diag["samples"] = int(len(pts_math))
    extra_diag["finite_ok"] = True

    # Mapear coordenadas matemáticas (x, y, z) -> Three.js (x, z, y) respetando escala de superficie padre
    cx_off, cy_off = offset_xy
    zs = z_scale_override if z_scale_override is not None else vis_scale
    tx = (pts_math[:, 0] - cx_off) * vis_scale
    ty = pts_math[:, 2] * zs
    tz = (pts_math[:, 1] - cy_off) * vis_scale
    verts = np.stack([tx, ty, tz], axis=-1).reshape(-1)

    geoms: list[dict[str, Any]] = [{
        "id": f"{oid}_trajectory",
        "kind": "line",
        "name": f"Trayectoria · {name}",
        "vertices": np.round(verts, 4).tolist(),
        "color": traj_color,
        "line_width": 2.6,
        "metadata": {"motion_regime": regime, "parent_object_id": extra_diag.get("parent_object_id"), "samples": len(pts_math)},
    }]

    if emit_particle:
        n_frames = min(len(pts_math), 180)
        f_idx = np.linspace(0, len(pts_math) - 1, n_frames).astype(int)
        frames = [
            {
                "t": round(float(ts[k]), 4),
                "positions": [[round(float(tx[k]), 4), round(float(ty[k]), 4), round(float(tz[k]), 4)]],
            }
            for k in f_idx
        ]
        geoms.append({
            "id": f"{oid}_particle",
            "kind": "particles",
            "name": name,
            "bodies": [{
                "name": name,
                "mass": round(mass, 4),
                "color": color,
                "radius": round(radius, 3),
                "motion_regime": regime,
            }],
            "frames": frames,
            "metadata": {"motion_regime": regime, "speed": round(speed, 4), "parent_object_id": extra_diag.get("parent_object_id")},
        })

    return geoms, extra_diag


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
    parent_meta: dict[str, dict[str, Any]] = {}
    deferred_particles: list[tuple[int, dict[str, Any]]] = []
    max_frames = 0
    t_min, t_max = 0.0, 0.0

    for idx, obj in enumerate(objects):
        otype = str(obj.get("type") or obj.get("kind") or "explicit_surface").lower()
        obj_copy = dict(obj)
        if not obj_copy.get("id"):
            obj_copy["id"] = f"{otype}_{idx}"
        for passthrough in (
            "show_gradient", "gradient_point", "show_tangent_plane", "tangent_point",
            "show_normals", "normal_point", "show_level_curves", "show_field_lines", "cross_section",
        ):
            if spec.get(passthrough) is not None and passthrough not in obj_copy:
                obj_copy[passthrough] = spec[passthrough]

        if otype in {"particle_motion", "particle", "trajectory"}:
            if otype == "trajectory" and "emit_particle" not in obj_copy:
                obj_copy["emit_particle"] = False
            deferred_particles.append((idx, obj_copy))
            continue

        if otype == "explicit_surface":
            gs, d = _build_explicit_surface_geom(obj_copy, param_vals, resolution=resolution)
        elif otype == "parametric_surface":
            gs, d = _build_parametric_surface_geom(obj_copy, param_vals, resolution=resolution)
        elif otype == "implicit_surface":
            gs, d = _build_implicit_surface_geom(obj_copy, param_vals, resolution=resolution)
        elif otype == "vector_field":
            gs, d = _build_vector_field_geom(obj_copy, param_vals, resolution=resolution)
        elif otype == "parametric_curve":
            gs, d = _build_parametric_curve_geom(obj_copy, param_vals)
        elif otype in {"nbody_3d", "three_body_3d"}:
            gs, d = _build_nbody_3d_geom(obj_copy, param_vals, resolution=resolution)
        elif otype == "lorenz_3d":
            gs, d = _build_lorenz_3d_geom(obj_copy, param_vals)
        elif otype in {"mesh", "line", "line_segments", "points", "vectors", "particles"}:
            # Geometría ya evaluada (p. ej. desde sandbox Python aislado o CAD worker)
            gs = [obj_copy]
            d = {"kind": otype, "finite_ok": True, "vertex_count": len(obj_copy.get("vertices") or []) // 3}
        else:
            raise ValueError(f"Tipo de primitiva científica no soportado: '{otype}'")

        parent_meta[str(obj_copy["id"])] = {
            "obj": obj_copy,
            "vis_scale": float(d.get("vis_scale", 1.0)),
            "z_scale": float(d.get("z_scale", d.get("vis_scale", 1.0))),
            "cx": float(d.get("cx", 0.0)),
            "cy": float(d.get("cy", 0.0)),
        }

        for g in gs:
            if isinstance(g.get("frames"), list) and len(g["frames"]) > max_frames:
                max_frames = len(g["frames"])
                t_min = float(g["frames"][0].get("t", 0.0))
                t_max = float(g["frames"][-1].get("t", 1.0))
        geometries.extend(gs)
        diagnostics_list.append(d)

    # Compilar partículas y trayectorias dependientes DESPUÉS de las superficies padre
    # para que hereden la escala exacta y se recalculen automáticamente al modificar parámetros de geometría.
    for _idx, pobj in deferred_particles:
        gs, d = _build_particle_motion_geom(pobj, param_vals, parent_meta=parent_meta, resolution=resolution)
        for g in gs:
            if isinstance(g.get("frames"), list) and len(g["frames"]) > max_frames:
                max_frames = len(g["frames"])
                t_min = float(g["frames"][0].get("t", 0.0))
                t_max = float(g["frames"][-1].get("t", 1.0))
        geometries.extend(gs)
        diagnostics_list.append(d)

    elapsed_ms = round((time.perf_counter() - t_start) * 1000.0, 2)
    equations = dict(spec.get("equations") or {})
    d0 = diagnostics_list[0] if diagnostics_list else {}
    primary_type = str(spec.get("representation_type") or d0.get("kind") or "explicit_surface")
    if d0.get("sympy_latex") and not equations.get("latex"):
        equations["latex"] = d0["sympy_latex"]
    for eq_k in ("partial_x_latex", "partial_y_latex", "gradient_latex", "hessian_latex", "det_hessian_latex", "divergence_latex", "curl_latex"):
        if d0.get(eq_k) and not equations.get(eq_k):
            equations[eq_k] = d0[eq_k]
    if d0.get("tangent_plane") and d0["tangent_plane"].get("equation_latex"):
        equations["tangent_plane_latex"] = d0["tangent_plane"]["equation_latex"]

    # Herramientas contextuales estrictamente compatibles con el tipo de modelo activo (Sección 8)
    tools_by_type = {
        "explicit_surface": ["gradient", "partial_derivatives", "level_curves", "tangent_plane", "hessian", "cross_section"],
        "scalar_field": ["gradient", "partial_derivatives", "level_curves", "tangent_plane", "hessian", "cross_section"],
        "parametric_surface": ["tangent_vectors", "normal_vectors", "curvature", "surface_area", "cross_section"],
        "implicit_surface": ["implicit_gradient", "normal_vectors", "cross_section"],
        "vector_field": ["field_lines", "divergence", "curl"],
        "nbody_3d": ["trajectories", "state_variables", "energy", "timeline"],
        "ode_trajectory": ["trajectories", "state_variables", "timeline"],
        "parametric_curve": ["trajectories", "cross_section"],
    }
    compatible_tools = list(spec.get("compatible_tools") or tools_by_type.get(primary_type, ["cross_section"]))
    if max_frames > 1 and "timeline" not in compatible_tools:
        compatible_tools.append("timeline")

    # Clasificación epistemológica y metodológica explícita (Sección 7)
    if primary_type in {"nbody_3d", "ode_trajectory"}:
        classification = "provisional_model" if epistemic_status == "provisional_model" else "physical_simulation"
    elif primary_type in {"parametric_surface", "implicit_surface", "parametric_curve"}:
        classification = "geometric_representation"
    else:
        classification = "provisional_model" if epistemic_status == "provisional_model" else "mathematical_evaluation"

    # Registro contextual de símbolos para verbalización fiel (Fase 7)
    sym_reg = dict(spec.get("symbol_registry") or {})
    for pk, pspec in param_specs.items():
        if pk not in sym_reg and pspec.get("label"):
            sym_reg[pk] = str(pspec["label"])

    top_diag: dict[str, Any] = {
        "compute_ms": elapsed_ms,
        "scipy_available": SCIPY_AVAILABLE,
        "objects": diagnostics_list,
        "all_finite": all(bool(d.get("finite_ok", True)) for d in diagnostics_list),
    }
    for promo in ("gradient_at_point", "tangent_plane", "hessian_at_point", "surface_frame", "surface_area", "gaussian_curvature_median", "mean_curvature_median"):
        if promo in d0:
            top_diag[promo] = d0[promo]

    rep_mode = str(spec.get("representation_mode") or "solid").lower().strip()
    if rep_mode not in VALID_REPRESENTATION_MODES:
        rep_mode = "solid"
    p_speed = max(0.15, float(param_vals.get("particle_speed", param_vals.get("speed", 1.0))))
    base_dur = max(4.0, min(14.0, max_frames / 30.0 * 1.5)) if max_frames > 1 else 0.0
    eff_dur = round(max(1.2, min(20.0, base_dur / p_speed)), 2) if base_dur > 0 else 0.0

    return {
        "schema_version": SCHEMA_VERSION,
        "scene_id": scene_id,
        "revision": revision,
        "title": title,
        "description": str(spec.get("description") or ""),
        "representation_type": primary_type,
        "representation_mode": rep_mode,
        "camera_state": copy.deepcopy(spec.get("camera_state")) if isinstance(spec.get("camera_state"), dict) else None,
        "classification": str(spec.get("classification") or classification),
        "epistemic_status": epistemic_status,
        "compatible_tools": compatible_tools,
        "symbol_registry": sym_reg,
        "assumptions": list(spec.get("assumptions") or []),
        "units": dict(spec.get("units") or {"length": "u", "time": "s"}),
        "equations": equations,
        "parameters": param_specs,
        "show_gradient": bool(spec.get("show_gradient", False)),
        "show_tangent_plane": bool(spec.get("show_tangent_plane", False) or spec.get("tangent_point") is not None),
        "tangent_point": list(spec["tangent_point"]) if isinstance(spec.get("tangent_point"), (list, tuple)) else None,
        "gradient_point": list(spec["gradient_point"]) if isinstance(spec.get("gradient_point"), (list, tuple)) else None,
        "show_normals": bool(spec.get("show_normals", False)),
        "show_level_curves": bool(spec.get("show_level_curves", False)),
        "show_field_lines": bool(spec.get("show_field_lines", True)),
        "cross_section": dict(spec.get("cross_section") or {"enabled": False, "axis": "y", "value": 0.0}),
        "resolution": resolution,
        "geometries": geometries,
        "timeline": {
            "enabled": max_frames > 1,
            "t_min": round(t_min, 4),
            "t_max": round(t_max, 4),
            "frame_count": max_frames,
            "duration_s": eff_dur,
        },
        "diagnostics": top_diag,
        "spec": copy.deepcopy(spec),
    }


class UnresolvedScientificSceneError(ValueError):
    """Error explícito cuando una solicitud requiere aclaración, autorización de analogía o no puede resolverse sin sustitución."""

    def __init__(
        self,
        message: str,
        *,
        reason: str = "unrecognized_geometry",
        missing_info: str = "",
        analysis: dict[str, Any] | None = None,
    ):
        super().__init__(message)
        self.reason = reason
        self.missing_info = missing_info
        self.analysis = dict(analysis or {})


class StaleSceneRevisionError(ValueError):
    """Error explícito cuando una edición/recomputo llega con `scene_id` o `expected_revision` obsoletos."""

    def __init__(
        self,
        message: str,
        *,
        scene_id: str = "",
        expected_revision: int | None = None,
        current_revision: int | None = None,
        request_id: str = "",
    ):
        super().__init__(message)
        self.status = "stale_revision"
        self.scene_id = str(scene_id or "")
        self.expected_revision = expected_revision
        self.current_revision = current_revision
        self.request_id = str(request_id or "")

    def to_dict(self) -> dict[str, Any]:
        return {
            "ok": False,
            "status": "stale_revision",
            "error": str(self),
            "scene_id": self.scene_id,
            "expected_revision": self.expected_revision,
            "current_revision": self.current_revision,
            "request_id": self.request_id,
        }


def compute_scene_model_fingerprint(payload: dict[str, Any] | None) -> str:
    """Huella determinista de la geometría, materiales, overlays y línea temporal de una escena 3D.

    Permite verificar de forma rigurosa si una edición produjo un cambio real en el modelo
    (`effective_change`) o si el resultado físico/visual permaneció inalterado (`no_op`).
    """
    if not isinstance(payload, dict):
        return ""
    h = hashlib.sha256()

    def _upd(obj: Any) -> None:
        h.update(repr(obj).encode("utf-8", errors="ignore"))
        h.update(b"\x1f")

    _upd(payload.get("title") or "")
    _upd(payload.get("description") or "")
    _upd(payload.get("representation_mode") or "solid")
    _upd(bool(payload.get("show_gradient", False)))
    _upd(bool(payload.get("show_tangent_plane", False)))
    _upd(payload.get("tangent_point"))
    _upd(payload.get("gradient_point"))
    _upd(bool(payload.get("show_normals", False)))
    _upd(bool(payload.get("show_level_curves", False)))
    _upd(bool(payload.get("show_field_lines", True)))
    _upd(payload.get("cross_section"))
    _upd(payload.get("timeline"))
    _upd(payload.get("equations"))

    for g in payload.get("geometries") or []:
        if not isinstance(g, dict):
            continue
        _upd((g.get("id"), g.get("kind"), g.get("name"), g.get("color"), g.get("material")))
        verts = g.get("vertices") or []
        if verts:
            arr = np.asarray(verts, dtype=np.float64)
            step = max(1, len(arr) // 96)
            sample = np.round(arr[::step], 5).tolist()
            _upd((len(arr), round(float(np.sum(arr)), 5), round(float(np.sum(arr * arr)), 5), sample))
        idx = g.get("indices") or []
        if idx:
            iarr = np.asarray(idx, dtype=np.int64)
            step_i = max(1, len(iarr) // 64)
            _upd((len(iarr), int(np.sum(iarr)), iarr[::step_i].tolist()))
        cols = g.get("colors") or []
        if cols:
            carr = np.asarray(cols, dtype=np.float64)
            _upd((len(carr), round(float(np.sum(carr)), 4)))
        pts = g.get("points") or []
        if pts:
            _upd(pts[:32])
        vecs = g.get("vectors") or []
        if vecs:
            _upd((len(vecs), vecs[:16]))
        bodies = g.get("bodies") or []
        if bodies:
            _upd(bodies)
        frames = g.get("frames") or []
        if frames:
            _upd((len(frames), frames[0], frames[len(frames) // 2], frames[-1]))
    return h.hexdigest()


_ANALOGY_AUTH_RE = re.compile(
    r"\b(autoriz\w*\s+(?:la\s+)?analog[ií]a|usa(?:r)?\s+(?:la\s+|una\s+)?analog[ií]a|"
    r"como\s+analog[ií]a(?:\s+cl[aá]sica|\s+pedag[oó]gica)?|acepto\s+(?:la\s+)?analog[ií]a|"
    r"con\s+analog[ií]a\s+autorizada|si,?\s*analog[ií]a)\b",
    re.I,
)


def classify_scientific_request(prompt: str, *, allow_analogy: bool = False) -> dict[str, Any]:
    """Analiza una solicitud científica ANTES de elegir plantilla, especificación o Python generado.

    Identifica:
      - `physical_system`: sistema físico o matemático solicitado.
      - `observable`: observable principal (`field_evolution`, `potential_graph`, `particle_trajectory`,
        `temperature_field`, `vector_field`, `static_geometry`, `implicit_isosurface`, `dynamical_evolution`, `unspecified`).
      - `dimensions`: dimensión espacial/espaciotemporal (`1D`, `2D`, `3D`, `1+1D`, `2+1D`, `3+1D`, `field_space_2d`).
      - `evolution_requested`: si pide evolución temporal, dinámica, ondas o trayectorias.
      - `template_covers_full_request`: True SOLO si una plantilla existente cubre el 100% de la solicitud sin omitir física ni observables.
      - `selected_route`: `template` | `declarative_spec` | `python_runtime` | `clarify` | `authorize_analogy`.
    """
    raw = str(prompt or "").strip()
    low = _fold(raw)
    analogy_authorized = bool(allow_analogy or _ANALOGY_AUTH_RE.search(low))

    # Detección de dimensiones declaradas
    if re.search(r"\b3\s*\+\s*1\s*d\b", low):
        dims = "3+1D"
    elif re.search(r"\b2\s*\+\s*1\s*d\b", low):
        dims = "2+1D"
    elif re.search(r"\b1\s*\+\s*1\s*d\b", low):
        dims = "1+1D"
    elif re.search(r"\b1\s*d\b|unidimensional", low):
        dims = "1D"
    elif re.search(r"\b2\s*d\b|bidimensional|plano\b", low) and not re.search(r"\b3\s*d\b|esfera|toro|cilindro|cono|superficie", low):
        dims = "2D"
    else:
        dims = "3D"

    evolution_requested = bool(
        re.search(
            r"\b(evolucion\w*|dinamic\w*|excitacion\w*|fluctuacion\w*|propag\w*|onda\w*|transitori\w*|"
            r"temporal\w*|en\s+el\s+tiempo|dependiente\s+del\s+tiempo|trayectori\w*|particul\w*|"
            r"orbit\w*|geodesic\w*|difusion|ecuacion\s+de\s+calor|klein[\s\-]*gordon|schrodinger|"
            r"tres\s+cuerpos|3\s+cuerpos|n[\s\-]*cuerpos|lorenz|halvorsen|rossler|pendulo|rodando|oscil\w*)\b",
            low,
        )
        or re.search(r"\(\s*x\s*,\s*y\s*,\s*t\s*\)|\bt\s*∈|\bt\s*=", low)
    )

    # ---- Caso especial obligatorio: CAMPO / POTENCIAL DE HIGGS ----
    is_higgs = bool(re.search(r"\b(higgs|sombrero\s+mexicano|doble\s+pozo)\b", low))
    if is_higgs:
        wants_field_excitation = bool(
            re.search(
                r"\b(excitacion\w*|fluctuacion\w*|evolucion\w*|propag\w*|dinamica\s+del\s+campo|"
                r"onda\s+del\s+campo|modo\s+de\s+higgs|modo\s+(?:radial|de\s+goldstone)|klein[\s\-]*gordon|"
                r"campo\s+cuantico)\b",
                low,
            )
        )
        wants_particle = bool(
            re.search(r"\b(particul\w*|bolita|esfera\s+rodando|rodando|trayectori\w*|moviendose\s+sobre)\b", low)
        )
        wants_potential_only = bool(
            re.search(r"\b(potencial|sombrero\s+mexicano|grafica\s+del\s+potencial|superficie\s+del\s+potencial|v\s*\(\s*phi)\b", low)
        ) and not wants_field_excitation and not wants_particle
        has_explicit_pde_or_ic = bool(
            re.search(r"\b(klein[\s\-]*gordon|d2\s*phi|box\s*phi|laplacian\w*|ecuacion\s+de\s+onda)\b", low)
            and re.search(r"\b(condicion\w*\s+inicial\w*|perturbacion\s+inicial|gaussiana|1\s*\+\s*1\s*d|2\s*\+\s*1\s*d|dominio)\b", low)
        )

        # 1) Trayectoria de partícula / bolita en el potencial de Higgs -> exige autorización explícita de analogía clásica
        if wants_particle:
            if not analogy_authorized:
                q = (
                    "Una excitación del campo de Higgs es una perturbación cuántica del campo, no una partícula clásica "
                    "rodando sobre la gráfica del potencial V(φ₁, φ₂). Si deseas visualizar una trayectoria clásica sobre "
                    "el potencial únicamente como analogía pedagógica (no literal), dime «autorizo la analogía clásica»; "
                    "o indícame si prefieres la evolución del campo φ(x, t) o la gráfica estática del potencial V(φ₁, φ₂)."
                )
                return {
                    "physical_system": "higgs_field",
                    "observable": "particle_trajectory",
                    "dimensions": "field_space_2d",
                    "evolution_requested": True,
                    "uncovered_requirements": ["analogy_authorization"],
                    "template_covers_full_request": False,
                    "analogy_authorized": False,
                    "requires_clarification": False,
                    "requires_analogy_authorization": True,
                    "missing_requirements": ["autorización explícita de analogía clásica"],
                    "clarification_question": q,
                    "selected_route": "authorize_analogy",
                }
            return {
                "physical_system": "higgs_field",
                "observable": "particle_trajectory",
                "dimensions": "field_space_2d",
                "evolution_requested": True,
                "uncovered_requirements": ["pedagogical_analogy_particle"],
                "template_covers_full_request": False,
                "analogy_authorized": True,
                "requires_clarification": False,
                "requires_analogy_authorization": False,
                "missing_requirements": [],
                "clarification_question": "",
                "selected_route": "declarative_spec",
            }

        # 2) Excitación / evolución del campo de Higgs -> nunca reducir silenciosamente al potencial estático
        if wants_field_excitation:
            if has_explicit_pde_or_ic:
                return {
                    "physical_system": "higgs_field",
                    "observable": "field_evolution",
                    "dimensions": "2+1D" if "2+1" in dims or "3D" == dims else dims,
                    "evolution_requested": True,
                    "uncovered_requirements": ["nonlinear_field_pde_evolution"],
                    "template_covers_full_request": False,
                    "analogy_authorized": analogy_authorized,
                    "requires_clarification": False,
                    "requires_analogy_authorization": False,
                    "missing_requirements": [],
                    "clarification_question": "",
                    "selected_route": "python_runtime",
                }
            q = (
                "Para representar una excitación del campo de Higgs sin confundir niveles físicos, aclárame qué deseas ver:\n"
                "1) Evolución clásica del campo φ(x, t) (ecuación de Klein–Gordon no lineal con modo radial de Higgs y modo de Goldstone; indica dimensión 1+1D o 2+1D y perturbación inicial).\n"
                "2) Gráfica estática del potencial V(φ₁, φ₂) = −μ²|φ|² + λ|φ|⁴ en espacio interno de campos.\n"
                "3) Trayectoria efectiva de un punto sobre V(φ₁, φ₂) únicamente como analogía clásica pedagógica (requiere tu autorización explícita: «autorizo la analogía clásica»)."
            )
            return {
                "physical_system": "higgs_field",
                "observable": "field_evolution",
                "dimensions": "2+1D",
                "evolution_requested": True,
                "uncovered_requirements": ["field_evolution_equation_and_ic"],
                "template_covers_full_request": False,
                "analogy_authorized": analogy_authorized,
                "requires_clarification": True,
                "requires_analogy_authorization": False,
                "missing_requirements": [
                    "distinción entre evolución del campo φ(x,t), gráfica del potencial V(φ₁,φ₂) o analogía autorizada",
                    "dimensión (1+1D o 2+1D) y perturbación/condición inicial si se elige evolución del campo",
                ],
                "clarification_question": q,
                "selected_route": "clarify",
            }

        # 3) Gráfica explícita del potencial V(φ₁, φ₂) / Sombrero Mexicano
        if wants_potential_only:
            return {
                "physical_system": "higgs_potential",
                "observable": "potential_graph",
                "dimensions": "field_space_2d",
                "evolution_requested": False,
                "uncovered_requirements": [],
                "template_covers_full_request": True,
                "analogy_authorized": analogy_authorized,
                "requires_clarification": False,
                "requires_analogy_authorization": False,
                "missing_requirements": [],
                "clarification_question": "",
                "selected_route": "template",
            }

        # 4) Petición ambigua ("simula el campo de Higgs" sin decir potencial ni evolución)
        q = (
            "¿Qué representación exacta del campo de Higgs quieres construir?\n"
            "1) La gráfica estática del potencial V(φ₁, φ₂) (sombrero mexicano en espacio interno de campos).\n"
            "2) La evolución dinámica del campo φ(x, t) (indica dimensión 1+1D o 2+1D y condición inicial).\n"
            "3) Una trayectoria ilustrativa sobre el potencial como analogía clásica (requiere «autorizo la analogía clásica»)."
        )
        return {
            "physical_system": "higgs_field",
            "observable": "unspecified",
            "dimensions": dims,
            "evolution_requested": evolution_requested,
            "uncovered_requirements": ["observable_selection"],
            "template_covers_full_request": False,
            "analogy_authorized": analogy_authorized,
            "requires_clarification": True,
            "requires_analogy_authorization": False,
            "missing_requirements": ["observable (potencial estático vs evolución del campo vs analogía autorizada)"],
            "clarification_question": q,
            "selected_route": "clarify",
        }

    # ---- Campo físico sin ecuación definida (p. ej. "simula mi campo Phi") ----
    if _is_undefined_physical_field_request(low):
        q = (
            f"No voy a sustituir «{raw}» por un modelo preestablecido (como Yukawa). "
            "Para simular este campo físico necesito su ecuación explícita (por ejemplo z = f(x,y), F(x,y,z) = 0, "
            "potencial V(φ) o EDP de evolución) junto con las condiciones iniciales o de frontera y el dominio."
        )
        return {
            "physical_system": "undefined_physical_field",
            "observable": "field_evolution" if evolution_requested else "unspecified",
            "dimensions": dims,
            "evolution_requested": evolution_requested,
            "uncovered_requirements": ["governing_equation", "boundary_or_initial_conditions"],
            "template_covers_full_request": False,
            "analogy_authorized": analogy_authorized,
            "requires_clarification": True,
            "requires_analogy_authorization": False,
            "missing_requirements": ["ecuación gobernante del campo", "condiciones iniciales/frontera o dominio"],
            "clarification_question": q,
            "selected_route": "clarify",
        }

    # ---- Detectar modificadores físicos/compuestos que INVALIDAN una plantilla geométrica simple ----
    uncovered: list[str] = []
    if re.search(r"\b(temperatura|calor|termic\w*|flujo\s+de\s+calor|isoterm\w*|laplace|difusion)\b", low):
        uncovered.append("temperature_field")
    if re.search(r"\b(geodesic\w*|schwarzschild|agujero\s+negro|horizonte\s+de\s+eventos|foton|curvatura\s+espacio)\b", low):
        uncovered.append("relativistic_geodesic")
    if re.search(r"\b(taza|asa|jarra|vaso|botella\s+de\s+agua|carcasa|engranaje|soporte|brazo\s+robotic\w*|modelo\s+compuesto)\b", low):
        uncovered.append("composite_object")
    if re.search(r"\b(particul\w*|trayectori\w*|orbit\w*|bolita)\b", low) and not re.search(r"\b(tres\s+cuerpos|3\s+cuerpos|n[\s\-]*cuerpos)\b", low):
        uncovered.append("particle_motion")
    if re.search(r"\b(campo\s+electrico|campo\s+magnetico|maxwell|dipolo|carga\s+puntual|fluido|navier|vorticidad|ecuacion\s+de\s+onda|ecuacion\s+de\s+calor|schrodinger|halvorsen|rossler)\b", low):
        uncovered.append("custom_physics_solver")
    if re.search(r"\b(gravedad|gravitacional|campo\s+de\s+fuerzas?|fuerza\s+central)\b", low) and not re.search(r"\b(tres\s+cuerpos|3\s+cuerpos|n[\s\-]*cuerpos)\b", low):
        uncovered.append("force_field_dynamics")

    # Ecuaciones matemáticas explícitas (z=f(x,y), F=(fx,fy,fz), F(x,y,z)=c) -> especificación declarativa
    has_explicit_z = bool(re.search(r"(?:z\s*(?:\(\s*x\s*,\s*y(?:\s*,\s*t)?\s*\))?|f\s*\(\s*x\s*,\s*y(?:\s*,\s*t)?\s*\))\s*=", raw, re.I))
    has_explicit_vf = bool(re.search(r"(?:campo\s+vectorial(?:\s+3d)?|F\s*(?:\(\s*x\s*,\s*y(?:\s*,\s*z)?\s*\))?\s*=)\s*\(", raw, re.I))
    has_explicit_imp = bool(
        re.search(r"([xyz0-9\s\+\-\*\/\^\(\)\._]+)\s*=\s*([+-]?\d+(?:\.\d+)?)\b", raw, re.I)
        and all(v in raw.lower() for v in ("x", "y", "z"))
    )

    if uncovered:
        phys_sys = (
            "thermal_field" if "temperature_field" in uncovered else
            "schwarzschild_spacetime" if "relativistic_geodesic" in uncovered else
            "composite_object" if "composite_object" in uncovered else
            "custom_physical_system"
        )
        obs = (
            "temperature_field" if "temperature_field" in uncovered else
            "particle_trajectory" if ("relativistic_geodesic" in uncovered or "particle_motion" in uncovered) else
            "field_evolution" if evolution_requested else
            "static_geometry"
        )
        return {
            "physical_system": phys_sys,
            "observable": obs,
            "dimensions": dims,
            "evolution_requested": evolution_requested,
            "uncovered_requirements": uncovered,
            "template_covers_full_request": False,
            "analogy_authorized": analogy_authorized,
            "requires_clarification": False,
            "requires_analogy_authorization": False,
            "missing_requirements": [],
            "clarification_question": "",
            "selected_route": "python_runtime",
        }

    if has_explicit_z or has_explicit_vf or has_explicit_imp:
        return {
            "physical_system": "mathematical_expression",
            "observable": "vector_field" if has_explicit_vf else ("implicit_isosurface" if has_explicit_imp else "scalar_field"),
            "dimensions": dims,
            "evolution_requested": evolution_requested,
            "uncovered_requirements": [],
            "template_covers_full_request": True,
            "analogy_authorized": analogy_authorized,
            "requires_clarification": False,
            "requires_analogy_authorization": False,
            "missing_requirements": [],
            "clarification_question": "",
            "selected_route": "declarative_spec",
        }

    # Plantillas puras solo si NO se pidió evolución temporal no soportada por la plantilla geométrica
    is_dynamic_template = bool(
        re.search(r"\b(tres\s+cuerpos|3\s+cuerpos|three[\s\-]*body|n[\s\-]*cuerpos|lorenz|interferencia\s+armonica|onda\s+armonica|onda\s+amortiguada|onda\s+radial)\b", low)
    )
    is_static_geom_template = bool(
        re.search(r"\b(esfera|elipsoide|cilindro|cono|paraboloide|silla\s+de\s+montar|giroide|gyroid|hiperboloide|mobius|moebius|helicoide|helicoid|enneper|klein|toro|torus|toroide|anillo)\b", low)
    )

    if is_dynamic_template:
        return {
            "physical_system": "gravitational_nbody" if re.search(r"cuerpo|body", low) else ("lorenz_system" if "lorenz" in low else "harmonic_wave"),
            "observable": "dynamical_evolution",
            "dimensions": dims,
            "evolution_requested": True,
            "uncovered_requirements": [],
            "template_covers_full_request": True,
            "analogy_authorized": analogy_authorized,
            "requires_clarification": False,
            "requires_analogy_authorization": False,
            "missing_requirements": [],
            "clarification_question": "",
            "selected_route": "template",
        }

    if is_static_geom_template and not evolution_requested:
        return {
            "physical_system": "geometric_surface",
            "observable": "static_geometry",
            "dimensions": dims,
            "evolution_requested": False,
            "uncovered_requirements": [],
            "template_covers_full_request": True,
            "analogy_authorized": analogy_authorized,
            "requires_clarification": False,
            "requires_analogy_authorization": False,
            "missing_requirements": [],
            "clarification_question": "",
            "selected_route": "template",
        }

    return {
        "physical_system": "custom_scientific_model",
        "observable": "field_evolution" if evolution_requested else "static_geometry",
        "dimensions": dims,
        "evolution_requested": evolution_requested,
        "uncovered_requirements": ["evolution_or_custom_model"] if evolution_requested else ["custom_geometry"],
        "template_covers_full_request": False,
        "analogy_authorized": analogy_authorized,
        "requires_clarification": False,
        "requires_analogy_authorization": False,
        "missing_requirements": [],
        "clarification_question": "",
        "selected_route": "python_runtime",
    }


def _build_authorized_higgs_analogy_scene() -> dict[str, Any]:
    """Construye la analogía clásica pedagógica autorizada: potencial V(φ₁, φ₂) + trayectoria efectiva."""
    spec = {
        "title": "Analogía clásica autorizada sobre el potencial de Higgs V(φ₁, φ₂)",
        "description": (
            "Analogía pedagógica clásica (autorizada explícitamente por el usuario): trayectoria efectiva "
            "en el espacio interno de campos (φ₁, φ₂) sobre el potencial sombrero mexicano. "
            "No representa una partícula clásica real moviéndose en el espacio-tiempo."
        ),
        "representation_type": "explicit_surface",
        "classification": "pedagogical_analogy",
        "epistemic_status": "provisional_model",
        "assumptions": [
            "ANALOGÍA CLÁSICA AUTORIZADA: las excitaciones reales del campo de Higgs son modos cuánticos del campo, no una bolita rodando en el espacio físico.",
            "Los ejes horizontales representan componentes internas del campo (φ₁, φ₂), no coordenadas espaciales (x, y).",
            "Trayectoria integrada por fuerza efectiva −∇V(φ₁, φ₂) con amortiguamiento suave en espacio de campos.",
        ],
        "equations": {
            "latex": r"V(\phi_1, \phi_2) = -\mu^2(\phi_1^2+\phi_2^2) + \lambda(\phi_1^2+\phi_2^2)^2"
        },
        "parameters": {
            "mu": {"value": 1.35, "min": 0.3, "max": 2.5, "step": 0.05, "label": "μ"},
            "lam": {"value": 0.28, "min": 0.05, "max": 1.0, "step": 0.02, "label": "λ"},
            "particle_speed": {"value": 1.0, "min": 0.2, "max": 3.0, "step": 0.1, "label": "Velocidad analogía"},
        },
        "objects": [
            {
                "id": "mexican_hat_0",
                "type": "explicit_surface",
                "name": "Potencial V(φ₁, φ₂)",
                "expr": "-(mu**2)*(x**2 + y**2) + lam*((x**2 + y**2)**2)",
                "domain_x": [-2.6, 2.6],
                "domain_y": [-2.6, 2.6],
            },
            {
                "id": "higgs_analogy_point",
                "type": "particle_motion",
                "name": "Punto representativo en espacio de campos (analogía clásica)",
                "motion_regime": "surface_constrained",
                "parent_object_id": "mexican_hat_0",
                "path_radius": 1.55,
                "speed": 1.0,
                "color": "#fbbf24",
            },
        ],
    }
    return compile_scientific_scene(spec)


def build_scene_from_prompt(prompt: str, *, allow_analogy: bool = False) -> dict[str, Any]:
    """Construye una especificación científica declarativa verificando primero cobertura completa y rigor físico."""
    raw = str(prompt or "").strip()
    low = _fold(raw)
    analysis = classify_scientific_request(raw, allow_analogy=allow_analogy)

    if analysis["selected_route"] == "authorize_analogy":
        raise UnresolvedScientificSceneError(
            analysis["clarification_question"],
            reason="analogy_authorization_required",
            missing_info="autorización explícita para usar una analogía clásica",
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
    if analysis["physical_system"] == "higgs_field" and analysis["observable"] == "particle_trajectory" and analysis["analogy_authorized"]:
        out = _build_authorized_higgs_analogy_scene()
        out["request_analysis"] = analysis
        return out

    # Si una plantilla NO cubre la solicitud completa (p. ej. esfera + campo de temperatura,
    # excitación del campo de Higgs 2+1D, taza con asa, geodésica relativista), NO entrar a plantillas estáticas.
    if not analysis["template_covers_full_request"]:
        raise UnresolvedScientificSceneError(
            f"La solicitud «{raw}» requiere generación científica programable (no está cubierta por una plantilla fija: {', '.join(analysis.get('uncovered_requirements') or [])}).",
            reason="requires_python_runtime",
            missing_info=", ".join(analysis.get("uncovered_requirements") or []),
            analysis=analysis,
        )

    # 1. Simulación gravitacional de tres cuerpos en 3D (con Hamiltoniano formal completo)
    # Solo añadir perturbación Yukawa cuando se solicite explícitamente (jamás asumir que campo Phi == Yukawa)
    if re.search(r"\b(tres\s+cuerpos|3\s+cuerpos|three[\s\-]*body|n[\s\-]*cuerpos)\b", low):
        is_phi = bool(re.search(r"\b(yukawa|brans[\s\-]*dicke|apantallamiento\s+exponencial)\b", low))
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

    # 3. Superficie explícita arbitraria z = f(x, y) o f(x, y) = ... (incluyendo punto para plano tangente / gradiente)
    m_z = re.search(r"(?:z\s*(?:\(\s*x\s*,\s*y(?:\s*,\s*t)?\s*\))?|f\s*\(\s*x\s*,\s*y(?:\s*,\s*t)?\s*\))\s*=\s*([^\n;]+)", raw, re.I)
    if m_z:
        expr_raw = re.split(
            r"\b(?:con|para|donde|sobre|en\s+el\s+dominio|mostrando|y\s+muestra|y\s+calcula|evalua(?:do)?|plano\s+tangente|gradiente)\b",
            m_z.group(1),
            maxsplit=1,
            flags=re.I,
        )[0].strip(" .,;?")
        expr_clean = normalize_math_expr(expr_raw)
        sym_candidates = [name for name in sorted(set(re.findall(r"\b[a-zA-Z]\w*\b", expr_clean)))
                          if name not in {"x", "y", "r", "t", *_SAFE_CONSTS, *_SAFE_NP_FUNCS}]
        params = {}
        for p in sym_candidates[:6]:
            m_val = re.search(rf"\b{re.escape(p)}\s*(?:=|igual\s+a)\s*([+-]?\d+(?:\.\d+)?)", raw, re.I)
            val = float(m_val.group(1)) if m_val else 1.0
            params[p] = {"value": val, "min": round(val - 3.0, 2), "max": round(val + 3.0, 2), "step": 0.05, "label": f"Parámetro {p}"}
        m_pt = re.search(r"(?:en(?:\s+el\s+punto)?\s*)\(?\s*([+-]?\d+(?:[.,]\d+)?)\s*[,;]\s*([+-]?\d+(?:[.,]\d+)?)\s*\)?", low)
        pt = [float(m_pt.group(1).replace(",", ".")), float(m_pt.group(2).replace(",", "."))] if m_pt else None
        want_tp = bool(re.search(r"\bplano\s+tangente\b", low))
        want_grad = bool(re.search(r"\bgradiente\b", low)) or want_tp
        want_lv = bool(re.search(r"\bcurvas?\s+de\s+nivel\b", low))
        spec = {
            "title": f"Superficie z(x, y) = {expr_raw}",
            "representation_type": "explicit_surface",
            "epistemic_status": "pure_math",
            "assumptions": ["Evaluación numérica validada por AST/NumPy + derivación simbólica en SymPy."],
            "parameters": params,
            "show_gradient": want_grad,
            "show_tangent_plane": want_tp,
            "tangent_point": pt if want_tp else None,
            "gradient_point": pt if (want_grad and pt) else None,
            "show_level_curves": want_lv,
            "cross_section": {"enabled": bool(re.search(r"\bsecci[oó]n\s+transversal\b", low)), "axis": "y", "value": 0.0},
            "objects": [{"id": "explicit_main", "type": "explicit_surface", "expr": expr_clean, "domain_x": [-3.2, 3.2], "domain_y": [-3.2, 3.2]}],
        }
        return compile_scientific_scene(spec)

    # 3.2 Campo vectorial 3D explícito F = (fx, fy, fz)
    m_vf = re.search(
        r"(?:campo\s+vectorial(?:\s+3d)?|F\s*(?:\(\s*x\s*,\s*y(?:\s*,\s*z)?\s*\))?\s*=)\s*\(\s*([^,()]+)\s*,\s*([^,()]+)(?:\s*,\s*([^,()]+))?\s*\)",
        raw,
        re.I,
    )
    if m_vf:
        fx_e = normalize_math_expr(m_vf.group(1))
        fy_e = normalize_math_expr(m_vf.group(2))
        fz_e = normalize_math_expr(m_vf.group(3) or "0")
        spec = {
            "title": f"Campo vectorial 3D F = ({fx_e}, {fy_e}, {fz_e})",
            "representation_type": "vector_field",
            "epistemic_status": "pure_math",
            "equations": {"latex": rf"\mathbf{{F}}(x,y,z) = \left({fx_e},\; {fy_e},\; {fz_e}\right)"},
            "parameters": {},
            "show_field_lines": True,
            "objects": [{"id": "vector_field_0", "type": "vector_field", "fx": fx_e, "fy": fy_e, "fz": fz_e, "domain": [-2.4, 2.4]}],
        }
        return compile_scientific_scene(spec)

    # 3.4 Ecuación implícita explícita F(x, y, z) = c (ej. x^2 + y^2 + z^2 = 9, x^2 + y^2 - z^2 = 1)
    m_imp = re.search(r"([xyz0-9\s\+\-\*\/\^\(\)\._]+)\s*=\s*([+-]?\d+(?:\.\d+)?)\b", raw, re.I)
    if m_imp and all(v in m_imp.group(1).lower() for v in ("x", "y", "z")):
        lhs_clean = normalize_math_expr(m_imp.group(1))
        rhs_val = float(m_imp.group(2))
        imp_expr = f"({lhs_clean}) - ({rhs_val})" if abs(rhs_val) > 1e-12 else lhs_clean
        dom_lim = max(2.8, min(6.0, math.sqrt(abs(rhs_val)) * 1.45 if rhs_val > 0 else 3.2))
        spec = {
            "title": f"Superficie implícita {m_imp.group(1).strip()} = {rhs_val:g}",
            "representation_type": "implicit_surface",
            "epistemic_status": "pure_math",
            "equations": {"latex": f"{m_imp.group(1).strip()} = {rhs_val:g}"},
            "parameters": {},
            "show_normals": bool(re.search(r"\bnormal(?:es)?\b", low)),
            "objects": [{"id": "implicit_custom_0", "type": "implicit_surface", "expr": imp_expr, "domain": [-dom_lim, dom_lim]}],
        }
        return compile_scientific_scene(spec)

    # 3.5 Superficies geométricas parametrizadas exactas: esfera, elipsoide, cilindro, cono, paraboloide, toro/anillo
    if re.search(r"\besfera\b", low):
        m_r = re.search(r"(?:radio(?:\s+igual\s+a)?|r\s*=|de\s+radio)\s*([+-]?\d+(?:[.,]\d+)?)", low)
        r_val = max(0.2, min(10.0, float(m_r.group(1).replace(",", ".")) if m_r else 2.0))
        spec = {
            "title": f"Esfera 3D de radio R = {r_val:g}",
            "representation_type": "parametric_surface",
            "epistemic_status": "pure_math",
            "symbol_registry": {"R": "el radio R"},
            "equations": {"latex": r"\mathbf{r}(u,v)=\left(R\sin v\cos u,\; R\sin v\sin u,\; R\cos v\right),\quad x^2+y^2+z^2=R^2"},
            "parameters": {"R": {"value": r_val, "min": 0.2, "max": max(6.0, round(r_val * 2.0, 1)), "step": 0.1, "label": "Radio R"}},
            "show_normals": bool(re.search(r"\bnormal(?:es)?|tangent(?:es)?\b", low)),
            "objects": [{
                "id": "sphere_0", "type": "parametric_surface",
                "x_expr": "R*sin(v)*cos(u)", "y_expr": "R*sin(v)*sin(u)", "z_expr": "R*cos(v)",
                "u_range": [0.0, 2.0 * math.pi], "v_range": [0.0, math.pi],
            }],
        }
        return compile_scientific_scene(spec)

    if re.search(r"\belipsoide\b", low):
        nums_abc: list[float] = []
        ma = re.search(r"\ba\s*(?:=|igual\s+a)\s*(\d+(?:[.,]\d+)?)", low)
        mb = re.search(r"\bb\s*(?:=|igual\s+a)\s*(\d+(?:[.,]\d+)?)", low)
        mc = re.search(r"\bc\s*(?:=|igual\s+a)\s*(\d+(?:[.,]\d+)?)", low)
        if ma and mb and mc:
            nums_abc = [float(ma.group(1).replace(",", ".")), float(mb.group(1).replace(",", ".")), float(mc.group(1).replace(",", "."))]
        else:
            m_semi = re.search(r"semiejes?\s*(?:de\s*)?(\d+(?:[.,]\d+)?)\s*(?:,|y|\s)\s*(\d+(?:[.,]\d+)?)\s*(?:,|y|\s)+\s*(\d+(?:[.,]\d+)?)", low)
            if m_semi:
                nums_abc = [float(m_semi.group(1).replace(",", ".")), float(m_semi.group(2).replace(",", ".")), float(m_semi.group(3).replace(",", "."))]
        a_v, b_v, c_v = (nums_abc if len(nums_abc) == 3 else [2.6, 1.8, 1.2])
        spec = {
            "title": f"Elipsoide de semiejes ({a_v:g}, {b_v:g}, {c_v:g})",
            "representation_type": "parametric_surface",
            "epistemic_status": "pure_math",
            "symbol_registry": {"a": "el semieje a", "b": "el semieje b", "c": "el semieje c"},
            "equations": {"latex": r"\frac{x^2}{a^2} + \frac{y^2}{b^2} + \frac{z^2}{c^2} = 1"},
            "parameters": {
                "a": {"value": a_v, "min": 0.2, "max": max(6.0, round(a_v * 2.0, 1)), "step": 0.1, "label": "Semieje a"},
                "b": {"value": b_v, "min": 0.2, "max": max(6.0, round(b_v * 2.0, 1)), "step": 0.1, "label": "Semieje b"},
                "c": {"value": c_v, "min": 0.2, "max": max(6.0, round(c_v * 2.0, 1)), "step": 0.1, "label": "Semieje c"},
            },
            "show_normals": bool(re.search(r"\bnormal(?:es)?|tangent(?:es)?\b", low)),
            "objects": [{
                "id": "ellipsoid_0", "type": "parametric_surface",
                "x_expr": "a*sin(v)*cos(u)", "y_expr": "b*sin(v)*sin(u)", "z_expr": "c*cos(v)",
                "u_range": [0.0, 2.0 * math.pi], "v_range": [0.0, math.pi],
            }],
        }
        return compile_scientific_scene(spec)

    if re.search(r"\bcilindro\b", low):
        m_r = re.search(r"(?:radio|r\s*=)\s*(\d+(?:[.,]\d+)?)", low)
        m_h = re.search(r"(?:altura|h\s*=)\s*(\d+(?:[.,]\d+)?)", low)
        r_v = float(m_r.group(1).replace(",", ".")) if m_r else 1.6
        h_v = float(m_h.group(1).replace(",", ".")) if m_h else 3.2
        spec = {
            "title": f"Cilindro circular (R = {r_v:g}, H = {h_v:g})",
            "representation_type": "parametric_surface",
            "epistemic_status": "pure_math",
            "symbol_registry": {"R": "el radio R", "H": "la altura H"},
            "equations": {"latex": r"\mathbf{r}(u,v)=\left(R\cos u,\; R\sin u,\; H v\right)"},
            "parameters": {
                "R": {"value": r_v, "min": 0.2, "max": max(5.0, r_v * 2.0), "step": 0.1, "label": "Radio R"},
                "H": {"value": h_v, "min": 0.5, "max": max(6.0, h_v * 2.0), "step": 0.1, "label": "Altura H"},
            },
            "show_normals": bool(re.search(r"\bnormal(?:es)?|tangent(?:es)?\b", low)),
            "objects": [{
                "id": "cylinder_0", "type": "parametric_surface",
                "x_expr": "R*cos(u)", "y_expr": "R*sin(u)", "z_expr": "H*v",
                "u_range": [0.0, 2.0 * math.pi], "v_range": [-0.5, 0.5],
            }],
        }
        return compile_scientific_scene(spec)

    if re.search(r"\bcono\b", low):
        m_r = re.search(r"(?:radio|r\s*=)\s*(\d+(?:[.,]\d+)?)", low)
        m_h = re.search(r"(?:altura|h\s*=)\s*(\d+(?:[.,]\d+)?)", low)
        r_v = float(m_r.group(1).replace(",", ".")) if m_r else 1.8
        h_v = float(m_h.group(1).replace(",", ".")) if m_h else 3.0
        spec = {
            "title": f"Cono circular (R = {r_v:g}, H = {h_v:g})",
            "representation_type": "parametric_surface",
            "epistemic_status": "pure_math",
            "equations": {"latex": r"\mathbf{r}(u,v)=\left(R(1-v)\cos u,\; R(1-v)\sin u,\; H(v - \tfrac{1}{2})\right)"},
            "parameters": {
                "R": {"value": r_v, "min": 0.2, "max": max(5.0, r_v * 2.0), "step": 0.1, "label": "Radio base R"},
                "H": {"value": h_v, "min": 0.5, "max": max(6.0, h_v * 2.0), "step": 0.1, "label": "Altura H"},
            },
            "objects": [{
                "id": "cone_0", "type": "parametric_surface",
                "x_expr": "R*(1 - v)*cos(u)", "y_expr": "R*(1 - v)*sin(u)", "z_expr": "H*(v - 0.5)",
                "u_range": [0.0, 2.0 * math.pi], "v_range": [0.0, 1.0],
            }],
        }
        return compile_scientific_scene(spec)

    if re.search(r"\b(paraboloide|silla\s+de\s+montar)\b", low):
        is_hyp = bool(re.search(r"\b(hiperbolico|silla\s+de\s+montar)\b", low))
        expr_p = "a*(x**2 - y**2)" if is_hyp else "a*(x**2 + y**2)"
        spec = {
            "title": "Paraboloide hiperbólico (silla de montar)" if is_hyp else "Paraboloide elíptico z = a(x² + y²)",
            "representation_type": "explicit_surface",
            "epistemic_status": "pure_math",
            "parameters": {"a": {"value": 0.25, "min": 0.05, "max": 2.0, "step": 0.05, "label": "Curvatura a"}},
            "show_gradient": bool(re.search(r"\bgradiente\b", low)),
            "objects": [{"id": "paraboloid_0", "type": "explicit_surface", "expr": expr_p, "domain_x": [-3.0, 3.0], "domain_y": [-3.0, 3.0]}],
        }
        return compile_scientific_scene(spec)

    # 3.6 Superficie implícita F(x,y,z) = 0 (p. ej. giroide, hiperboloide)
    if re.search(r"\b(giroide|gyroid|hiperboloide)\b", low):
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
            "representation_type": "parametric_surface",
            "epistemic_status": "pure_math",
            "symbol_registry": {"R": "el radio R", "w": "el ancho w"},
            "equations": {"latex": r"\mathbf{r}(u,v)=\left((R + w v\cos\frac{u}{2})\cos u,\;(R + w v\cos\frac{u}{2})\sin u,\;w v\sin\frac{u}{2}\right)"},
            "parameters": {
                "R": {"value": 2.0, "min": 1.0, "max": 4.0, "step": 0.1, "label": "Radio R"},
                "w": {"value": 1.4, "min": 0.3, "max": 4.0, "step": 0.1, "label": "Ancho w"},
            },
            "objects": [{
                "id": "mobius_0", "type": "parametric_surface",
                "x_expr": "(R + w*v*cos(u/2))*cos(u)", "y_expr": "(R + w*v*cos(u/2))*sin(u)", "z_expr": "w*v*sin(u/2)",
                "u_range": [0.0, 2.0 * math.pi], "v_range": [-0.5, 0.5],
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

    if re.search(r"\b(enneper|klein|toro|torus|toroide|anillo)\b", low):
        if "enneper" in low:
            spec = {
                "title": "Superficie minimal de Enneper",
                "representation_type": "parametric_surface",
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
        if "klein" in low:
            spec = {
                "title": "Botella de Klein (inmersión figura-8 en R³)",
                "representation_type": "parametric_surface",
                "epistemic_status": "pure_math",
                "equations": {"latex": r"\mathbf{r}(u,v)=\left((R+\cos\tfrac{u}{2}\sin v-\sin\tfrac{u}{2}\sin 2v)\cos u,\;(R+\cos\tfrac{u}{2}\sin v-\sin\tfrac{u}{2}\sin 2v)\sin u,\;\sin\tfrac{u}{2}\sin v+\cos\tfrac{u}{2}\sin 2v\right)"},
                "parameters": {"R": {"value": 2.2, "min": 1.4, "max": 3.8, "step": 0.1, "label": "Radio R"}},
                "objects": [{
                    "id": "klein_0", "type": "parametric_surface",
                    "x_expr": "(R + cos(u/2)*sin(v) - sin(u/2)*sin(2*v))*cos(u)",
                    "y_expr": "(R + cos(u/2)*sin(v) - sin(u/2)*sin(2*v))*sin(u)",
                    "z_expr": "sin(u/2)*sin(v) + cos(u/2)*sin(2*v)",
                    "u_range": [0.0, 2.0 * math.pi], "v_range": [0.0, 2.0 * math.pi],
                }],
            }
            return compile_scientific_scene(spec)
        m_R = re.search(r"(?:radio\s+mayor(?:\s+de)?|R\s*=)\s*(\d+(?:[.,]\d+)?)", raw, re.I)
        m_r = re.search(r"(?:radio\s+menor(?:\s+de)?|grosor(?:\s+de)?|r\s*=)\s*(\d+(?:[.,]\d+)?)", raw)
        is_ring = "anillo" in low and "toro" not in low
        R_val = float(m_R.group(1).replace(",", ".")) if m_R else 2.2
        r_val = float(m_r.group(1).replace(",", ".")) if m_r else (0.32 if is_ring else 0.75)
        spec = {
            "title": f"{'Anillo toroidal 3D' if is_ring else 'Toro paramétrico 3D'} (R = {R_val:g}, r = {r_val:g})",
            "representation_type": "parametric_surface",
            "epistemic_status": "pure_math",
            "symbol_registry": {"R": "el radio mayor R", "r": "el radio menor r"},
            "equations": {"latex": r"\mathbf{r}(u,v)=((R+r\cos v)\cos u,\;(R+r\cos v)\sin u,\;r\sin v)"},
            "parameters": {
                "R": {"value": R_val, "min": 0.8, "max": max(5.0, round(R_val * 2.0, 1)), "step": 0.1, "label": "Radio mayor R"},
                "r": {"value": r_val, "min": 0.1, "max": max(1.8, round(r_val * 2.5, 1)), "step": 0.05, "label": "Radio menor r"},
            },
            "show_normals": bool(re.search(r"\bnormal(?:es)?|tangent(?:es)?\b", low)),
            "objects": [{
                "id": "torus_0", "type": "parametric_surface",
                "x_expr": "(R + r*cos(v))*cos(u)", "y_expr": "(R + r*cos(v))*sin(u)", "z_expr": "r*sin(v)",
                "u_range": [0.0, 2.0 * math.pi], "v_range": [0.0, 2.0 * math.pi],
            }],
        }
        return compile_scientific_scene(spec)

    if re.search(r"\b(sombrero\s+mexicano|potencial\s+(?:de\s+)?higgs|doble\s+pozo)\b", low):
        spec = {
            "title": "Potencial escalar de Higgs «Sombrero Mexicano» V(φ₁, φ₂)",
            "description": "Gráfica estática del potencial en el espacio interno de campos (φ₁, φ₂), no en espacio-tiempo físico.",
            "epistemic_status": "established_physics",
            "assumptions": [
                "Los ejes horizontales corresponden a las componentes internas del campo (φ₁, φ₂), no a coordenadas espaciales.",
                "Gráfica estática del potencial de ruptura espontánea de simetría; no es una evolución dinámica del campo.",
            ],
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
        out = compile_scientific_scene(spec)
        out["request_analysis"] = analysis
        return out

    explicit_wave = _build_explicit_wave_only_if_requested(low)
    if explicit_wave is not None:
        explicit_wave["request_analysis"] = analysis
        return explicit_wave

    # 5. PROHIBIDO sustituir silenciosamente una solicitud no reconocida por otra figura o Yukawa
    _reject_unresolved_scene(raw, low)
    raise UnresolvedScientificSceneError("Escena no resuelta.", analysis=analysis)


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


async def build_scene_from_prompt_async(
    prompt: str,
    *,
    resolution: str = "standard",
    use_ai: bool = True,
    existing_scene: dict[str, Any] | None = None,
    allow_analogy: bool = False,
) -> dict[str, Any]:
    """Construye una escena científica 3D aplicando primero clasificación física y cobertura de plantillas.

    Jerarquía de ejecución:
    1. `classify_scientific_request`: identifica sistema físico, observable, dimensiones y evolución.
       - Si faltan ecuaciones/condiciones o se requiere autorización explícita para analogía -> `UnresolvedScientificSceneError` sin sustituir.
    2. Plantilla / especificación declarativa SOLO cuando cubre el 100% de la solicitud.
    3. `SERAPH Scientific Runtime` (Python en sandbox OS aislado + depuración controlada) para modelos inéditos/compuestos/EDP/EDO.
    """
    analysis = classify_scientific_request(prompt, allow_analogy=allow_analogy)
    try:
        payload = build_scene_from_prompt(prompt, allow_analogy=allow_analogy)
        if resolution != "standard":
            payload = compile_scientific_scene(payload["spec"], resolution=resolution)
        payload["request_analysis"] = analysis
        return payload
    except UnresolvedScientificSceneError as exc:
        if exc.reason in {"undefined_physical_field", "needs_clarification", "analogy_authorization_required"} or not use_ai:
            raise
        # Intentar primero el Scientific Runtime programable (código Python aislado + autodepuración)
        try:
            from .scientific_runtime import scientific_runtime

            rt_res = await scientific_runtime.synthesize_and_execute(
                prompt,
                existing_scene=existing_scene,
                max_attempts=3,
                timeout_s=12.0,
                allow_analogy=allow_analogy,
            )
            if rt_res.get("ok") and isinstance(rt_res.get("scene"), dict):
                rt_res["scene"]["request_analysis"] = analysis
                return rt_res["scene"]
        except UnresolvedScientificSceneError:
            raise
        except Exception:
            pass
        ai_spec = await _synthesize_spec_with_ai(prompt)
        if ai_spec is not None:
            comp = compile_scientific_scene(ai_spec, resolution=resolution)
            comp["request_analysis"] = analysis
            return comp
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
    """Almacén unificado y versionado para edición incremental de escenas científicas 3D (Secciones 7, 8 y 9).

    Soporta las 15 operaciones obligatorias:
      create_scene, get_active_scene, inspect_scene, update_scene, add_object, modify_object,
      remove_object, add_particle, add_trajectory, update_parameter, change_representation,
      set_camera, set_simulation_time, undo y redo.
    """

    active_payload: dict[str, Any] | None = None
    history: list[dict[str, Any]] = field(default_factory=list)
    redo_stack: list[dict[str, Any]] = field(default_factory=list)
    camera_state: dict[str, Any] | None = None
    sim_time: float = 0.0
    sim_playing: bool = True
    last_request_id: str = ""

    def _validate_version_guard(
        self,
        *,
        scene_id: str | None = None,
        expected_revision: int | None = None,
        request_id: str | None = None,
    ) -> None:
        req = str(request_id or "")
        if self.active_payload is None:
            if expected_revision is not None and int(expected_revision) > 0:
                raise StaleSceneRevisionError(
                    f"Revisión esperada ({expected_revision}) no coincide porque no hay una escena activa.",
                    scene_id=str(scene_id or ""),
                    expected_revision=int(expected_revision),
                    current_revision=0,
                    request_id=req,
                )
            return
        cur_sid = str(self.active_payload.get("scene_id") or "")
        cur_rev = int(self.active_payload.get("revision") or 1)
        if scene_id is not None and str(scene_id).strip() and str(scene_id).strip() != cur_sid:
            raise StaleSceneRevisionError(
                f"Identificador de escena obsoleto: se esperaba '{scene_id}', pero la escena activa es '{cur_sid}' (rev.{cur_rev}).",
                scene_id=str(scene_id),
                expected_revision=int(expected_revision) if expected_revision is not None else None,
                current_revision=cur_rev,
                request_id=req,
            )
        if expected_revision is not None and int(expected_revision) != cur_rev:
            raise StaleSceneRevisionError(
                f"Revisión obsoleta para '{cur_sid}': se esperaba rev.{int(expected_revision)}, pero la revisión activa es rev.{cur_rev}.",
                scene_id=cur_sid,
                expected_revision=int(expected_revision),
                current_revision=cur_rev,
                request_id=req,
            )

    def _stamp_payload(
        self,
        payload: dict[str, Any],
        *,
        request_id: str | None = None,
        edit_outcome: str = "effective_change",
        no_op_reason: str = "",
    ) -> dict[str, Any]:
        req = str(request_id or payload.get("request_id") or f"sci3d-{uuid.uuid4().hex[:10]}")
        out = dict(payload)
        out["request_id"] = req
        out["edit_outcome"] = edit_outcome
        if no_op_reason:
            out["no_op_reason"] = no_op_reason
        else:
            out.pop("no_op_reason", None)
        out["model_fingerprint"] = compute_scene_model_fingerprint(out)
        if self.camera_state:
            out["camera_state"] = copy.deepcopy(self.camera_state)
        self.last_request_id = req
        return out

    def _push_history(self) -> None:
        if self.active_payload is not None:
            self.history.append(copy.deepcopy(self.active_payload))
            if len(self.history) > 25:
                self.history.pop(0)
        self.redo_stack.clear()

    def _next_spec_base(self) -> dict[str, Any]:
        if not self.active_payload or not isinstance(self.active_payload.get("spec"), dict):
            raise ValueError("No hay una escena científica dinámica activa para modificar.")
        next_spec = copy.deepcopy(self.active_payload["spec"])
        next_spec["scene_id"] = self.active_payload["scene_id"]
        next_spec["revision"] = int(self.active_payload.get("revision") or 1) + 1
        if self.active_payload.get("representation_mode"):
            next_spec["representation_mode"] = self.active_payload["representation_mode"]
        if self.camera_state:
            next_spec["camera_state"] = copy.deepcopy(self.camera_state)
        return next_spec

    def _compile_or_preserve_runtime(self, next_spec: dict[str, Any], *, resolution: str = "standard") -> dict[str, Any]:
        """Compila `next_spec` o preserva geometrías precomputadas si provienen de runtime Python."""
        objs = next_spec.get("objects") or []
        if objs:
            compiled = compile_scientific_scene(next_spec, resolution=resolution)
            if self.active_payload and isinstance(self.active_payload.get("runtime_meta"), dict):
                compiled["runtime_meta"] = copy.deepcopy(self.active_payload["runtime_meta"])
            return compiled
        # Escena puramente de runtime sin `spec.objects`: actualizar metadatos conservando geometrías
        updated = copy.deepcopy(self.active_payload)
        updated["revision"] = int(next_spec.get("revision") or (int(updated.get("revision") or 1) + 1))
        if next_spec.get("title"):
            updated["title"] = str(next_spec["title"])
        if next_spec.get("representation_mode"):
            updated["representation_mode"] = str(next_spec["representation_mode"])
        if next_spec.get("camera_state"):
            updated["camera_state"] = copy.deepcopy(next_spec["camera_state"])
        updated["spec"] = next_spec
        return updated

    def set_scene(
        self,
        payload: dict[str, Any],
        *,
        request_id: str | None = None,
        edit_outcome: str = "effective_change",
        push_history: bool = True,
    ) -> dict[str, Any]:
        if push_history:
            self._push_history()
        stamped = self._stamp_payload(payload, request_id=request_id, edit_outcome=edit_outcome)
        self.active_payload = stamped
        return stamped

    # --- 1. create_scene ---
    def create_scene(
        self,
        spec_or_payload: dict[str, Any],
        *,
        resolution: str = "standard",
        request_id: str | None = None,
    ) -> dict[str, Any]:
        if isinstance(spec_or_payload, dict) and spec_or_payload.get("schema_version") == SCHEMA_VERSION and spec_or_payload.get("geometries"):
            return self.set_scene(spec_or_payload, request_id=request_id, edit_outcome="effective_change")
        compiled = compile_scientific_scene(spec_or_payload, resolution=resolution)
        return self.set_scene(compiled, request_id=request_id, edit_outcome="effective_change")

    # --- 2. get_active_scene ---
    def get_active_scene(self) -> dict[str, Any] | None:
        return self.active_payload

    # --- 3. inspect_scene ---
    def inspect_scene(self) -> dict[str, Any]:
        if self.active_payload is None:
            return {
                "active": False,
                "scene_id": None,
                "revision": 0,
                "history_depth": len(self.history),
                "redo_depth": len(self.redo_stack),
            }
        p = self.active_payload
        spec = p.get("spec") or {}
        spec_objs = spec.get("objects") or []
        geom_summary = [
            {
                "id": g.get("id"),
                "kind": g.get("kind"),
                "name": g.get("name"),
                "vertex_count": len(g.get("vertices") or []) // 3,
                "frame_count": len(g.get("frames") or []),
                "metadata": g.get("metadata") or {},
            }
            for g in (p.get("geometries") or [])
        ]
        return {
            "active": True,
            "scene_id": p.get("scene_id"),
            "revision": int(p.get("revision") or 1),
            "title": p.get("title"),
            "description": p.get("description") or "",
            "representation_type": p.get("representation_type"),
            "representation_mode": p.get("representation_mode") or "solid",
            "classification": p.get("classification"),
            "epistemic_status": p.get("epistemic_status"),
            "parameters": p.get("parameters") or {},
            "objects": [
                {
                    "id": o.get("id"),
                    "type": o.get("type") or o.get("kind"),
                    "name": o.get("name"),
                    "motion_regime": o.get("motion_regime"),
                    "parent_object_id": o.get("parent_object_id"),
                }
                for o in spec_objs
            ],
            "geometries": geom_summary,
            "equations": p.get("equations") or {},
            "diagnostics": p.get("diagnostics") or {},
            "compatible_tools": p.get("compatible_tools") or [],
            "timeline": p.get("timeline") or {},
            "camera_state": self.camera_state or p.get("camera_state"),
            "sim_time": self.sim_time,
            "sim_playing": self.sim_playing,
            "has_runtime_code": bool((p.get("runtime_meta") or {}).get("code") or spec.get("runtime_code")),
            "history_depth": len(self.history),
            "redo_depth": len(self.redo_stack),
        }

    # --- 4. update_scene ---
    def update_scene(
        self,
        patch: dict[str, Any],
        *,
        resolution: str = "standard",
        request_id: str | None = None,
        scene_id: str | None = None,
        expected_revision: int | None = None,
    ) -> dict[str, Any]:
        if not isinstance(patch, dict):
            raise ValueError("`patch` debe ser un diccionario.")
        return self.mutate(
            param_updates=patch.get("parameters") or patch.get("param_updates"),
            show_gradient=patch.get("show_gradient"),
            gradient_point=patch.get("gradient_point"),
            show_tangent_plane=patch.get("show_tangent_plane"),
            tangent_point=patch.get("tangent_point"),
            show_normals=patch.get("show_normals"),
            show_level_curves=patch.get("show_level_curves"),
            show_field_lines=patch.get("show_field_lines"),
            cross_section=patch.get("cross_section"),
            representation_mode=patch.get("representation_mode"),
            title=patch.get("title"),
            description=patch.get("description"),
            resolution=resolution,
            request_id=request_id,
            scene_id=scene_id,
            expected_revision=expected_revision,
        )

    # --- 5. add_object ---
    def add_object(
        self,
        obj_spec: dict[str, Any],
        *,
        extra_params: dict[str, Any] | None = None,
        resolution: str = "standard",
        request_id: str | None = None,
        scene_id: str | None = None,
        expected_revision: int | None = None,
    ) -> dict[str, Any]:
        if not isinstance(obj_spec, dict) or not (obj_spec.get("type") or obj_spec.get("kind")):
            raise ValueError("Se requiere un objeto con `type` o `kind` válido.")
        self._validate_version_guard(scene_id=scene_id, expected_revision=expected_revision, request_id=request_id)
        new_obj = copy.deepcopy(obj_spec)
        if self.active_payload is None:
            if not new_obj.get("id"):
                new_obj["id"] = f"{new_obj.get('type') or new_obj.get('kind')}_0"
            spec = {
                "title": str(new_obj.get("name") or "Escena científica 3D"),
                "epistemic_status": "pure_math",
                "parameters": copy.deepcopy(extra_params or {}),
                "objects": [new_obj],
            }
            return self.create_scene(spec, resolution=resolution, request_id=request_id)

        next_spec = self._next_spec_base()
        objs = list(next_spec.get("objects") or [])
        # Si la escena activa provenía de código runtime sin `spec.objects`, conservar sus geometrías existentes como objetos
        if not objs and self.active_payload.get("geometries"):
            for gi, g in enumerate(self.active_payload["geometries"]):
                gcopy = copy.deepcopy(g)
                gcopy["type"] = gcopy.get("kind") or "mesh"
                if not gcopy.get("id"):
                    gcopy["id"] = f"runtime_geom_{gi}"
                objs.append(gcopy)
        existing_ids = {str(o.get("id") or "") for o in objs}
        if not new_obj.get("id") or str(new_obj["id"]) in existing_ids:
            base = str(new_obj.get("id") or new_obj.get("type") or "obj")
            k = len(objs)
            while f"{base}_{k}" in existing_ids:
                k += 1
            new_obj["id"] = f"{base}_{k}"
        objs.append(new_obj)
        next_spec["objects"] = objs
        if isinstance(extra_params, dict):
            params = dict(next_spec.get("parameters") or {})
            for pk, pv in extra_params.items():
                if pk not in params:
                    params[pk] = pv
            next_spec["parameters"] = params
        compiled = self._compile_or_preserve_runtime(next_spec, resolution=resolution)
        return self.set_scene(compiled, request_id=request_id, edit_outcome="effective_change")

    # --- 6. modify_object ---
    def modify_object(
        self,
        object_id: str,
        patch: dict[str, Any],
        *,
        resolution: str = "standard",
        request_id: str | None = None,
        scene_id: str | None = None,
        expected_revision: int | None = None,
    ) -> dict[str, Any]:
        oid = str(object_id or "").strip()
        if not oid or not isinstance(patch, dict):
            raise ValueError("Se requiere `object_id` y `patch` válido para modificar un objeto.")
        self._validate_version_guard(scene_id=scene_id, expected_revision=expected_revision, request_id=request_id)
        prev_fp = compute_scene_model_fingerprint(self.active_payload)
        next_spec = self._next_spec_base()
        objs = list(next_spec.get("objects") or [])
        found = False
        for i, o in enumerate(objs):
            if str(o.get("id") or "") == oid:
                merged = dict(o)
                for k, v in patch.items():
                    if k != "id":
                        merged[k] = copy.deepcopy(v)
                objs[i] = merged
                found = True
                break
        if not found:
            raise ValueError(f"No se encontró el objeto '{oid}' en la escena activa.")
        next_spec["objects"] = objs
        compiled = self._compile_or_preserve_runtime(next_spec, resolution=resolution)
        if compute_scene_model_fingerprint(compiled) == prev_fp:
            return self._stamp_payload(
                self.active_payload,
                request_id=request_id,
                edit_outcome="no_op",
                no_op_reason="object_unchanged",
            )
        return self.set_scene(compiled, request_id=request_id, edit_outcome="effective_change")

    # --- 7. remove_object ---
    def remove_object(
        self,
        object_id: str,
        *,
        remove_dependents: bool = True,
        resolution: str = "standard",
        request_id: str | None = None,
        scene_id: str | None = None,
        expected_revision: int | None = None,
    ) -> dict[str, Any]:
        oid = str(object_id or "").strip()
        self._validate_version_guard(scene_id=scene_id, expected_revision=expected_revision, request_id=request_id)
        next_spec = self._next_spec_base()
        orig_objs = list(next_spec.get("objects") or [])
        kept = [
            o for o in orig_objs
            if str(o.get("id") or "") != oid
            and not (remove_dependents and str(o.get("parent_object_id") or "") == oid)
        ]
        if len(kept) == len(orig_objs):
            raise ValueError(f"No se encontró el objeto '{oid}' en la escena activa.")
        if not kept:
            raise ValueError("No se puede dejar la escena vacía sin al menos un objeto.")
        next_spec["objects"] = kept
        compiled = self._compile_or_preserve_runtime(next_spec, resolution=resolution)
        return self.set_scene(compiled, request_id=request_id, edit_outcome="effective_change")

    # --- 8. add_particle ---
    def add_particle(
        self,
        particle_spec: dict[str, Any],
        *,
        resolution: str = "standard",
        request_id: str | None = None,
        scene_id: str | None = None,
        expected_revision: int | None = None,
    ) -> dict[str, Any]:
        self._validate_version_guard(scene_id=scene_id, expected_revision=expected_revision, request_id=request_id)
        ps = copy.deepcopy(particle_spec or {})
        ps["type"] = "particle_motion"
        ps["emit_particle"] = True
        regime = str(ps.get("motion_regime") or "").lower().strip()
        if not regime:
            if ps.get("force_expr"):
                regime = "force_field"
            elif ps.get("ode_expr"):
                regime = "ode_integration"
            elif ps.get("geodesic_type") or ps.get("b") is not None:
                regime = "geodesic"
            elif self.active_payload and any(
                (o.get("type") in {"parametric_surface", "explicit_surface"})
                for o in ((self.active_payload.get("spec") or {}).get("objects") or [])
            ) and not ps.get("x_expr"):
                regime = "surface_constrained"
            else:
                regime = "prescribed_parametric"
        ps["motion_regime"] = regime
        if regime == "surface_constrained" and not ps.get("parent_object_id") and self.active_payload:
            for o in (self.active_payload.get("spec") or {}).get("objects") or []:
                if o.get("type") in {"parametric_surface", "explicit_surface"}:
                    ps["parent_object_id"] = o.get("id")
                    break
        speed_val = float(ps.get("speed", 1.0))
        extra_params = {
            "particle_speed": {
                "value": speed_val,
                "min": 0.15,
                "max": max(5.0, round(speed_val * 3.0, 2)),
                "step": 0.1,
                "label": "Velocidad partícula",
            }
        }
        return self.add_object(
            ps,
            extra_params=extra_params,
            resolution=resolution,
            request_id=request_id,
            scene_id=scene_id,
            expected_revision=expected_revision,
        )

    # --- 9. add_trajectory ---
    def add_trajectory(
        self,
        trajectory_spec: dict[str, Any],
        *,
        resolution: str = "standard",
        request_id: str | None = None,
        scene_id: str | None = None,
        expected_revision: int | None = None,
    ) -> dict[str, Any]:
        self._validate_version_guard(scene_id=scene_id, expected_revision=expected_revision, request_id=request_id)
        ts = copy.deepcopy(trajectory_spec or {})
        if ts.get("motion_regime") or ts.get("parent_object_id") or ts.get("force_expr") or ts.get("ode_expr") or ts.get("geodesic_type"):
            ts["type"] = "particle_motion"
            ts.setdefault("emit_particle", bool(ts.get("with_particle", False)))
        else:
            ts.setdefault("type", "parametric_curve")
        return self.add_object(
            ts,
            resolution=resolution,
            request_id=request_id,
            scene_id=scene_id,
            expected_revision=expected_revision,
        )

    # --- 10. update_parameter ---
    def update_parameter(
        self,
        param_updates: dict[str, float],
        *,
        resolution: str = "standard",
        request_id: str | None = None,
        scene_id: str | None = None,
        expected_revision: int | None = None,
    ) -> dict[str, Any]:
        return self.mutate(
            param_updates=param_updates,
            resolution=resolution,
            request_id=request_id,
            scene_id=scene_id,
            expected_revision=expected_revision,
        )

    # --- 11. change_representation ---
    def change_representation(
        self,
        mode: str,
        *,
        request_id: str | None = None,
        scene_id: str | None = None,
        expected_revision: int | None = None,
    ) -> dict[str, Any]:
        m = str(mode or "solid").lower().strip()
        aliases = {"solido": "solid", "sólido": "solid", "malla": "wireframe", "alambre": "wireframe", "puntos": "points", "lineas": "lines", "líneas": "lines", "transparente": "transparent", "cristal": "transparent"}
        m = aliases.get(m, m)
        if m not in VALID_REPRESENTATION_MODES:
            raise ValueError(f"Modo de representación no válido: '{mode}'. Usa solid, wireframe, points, lines o transparent.")
        if self.active_payload is None:
            raise ValueError("No hay una escena 3D activa.")
        self._validate_version_guard(scene_id=scene_id, expected_revision=expected_revision, request_id=request_id)
        cur_m = str(self.active_payload.get("representation_mode") or "solid").lower().strip()
        if m == cur_m:
            return self._stamp_payload(
                self.active_payload,
                request_id=request_id,
                edit_outcome="no_op",
                no_op_reason="representation_unchanged",
            )
        self._push_history()
        updated = copy.deepcopy(self.active_payload)
        updated["representation_mode"] = m
        updated["revision"] = int(updated.get("revision") or 1) + 1
        if isinstance(updated.get("spec"), dict):
            updated["spec"]["representation_mode"] = m
            updated["spec"]["revision"] = updated["revision"]
        stamped = self._stamp_payload(updated, request_id=request_id, edit_outcome="effective_change")
        self.active_payload = stamped
        return stamped

    # --- 12. set_camera ---
    def set_camera(self, camera_state: dict[str, Any]) -> dict[str, Any]:
        if not isinstance(camera_state, dict):
            raise ValueError("`camera_state` debe ser un diccionario.")
        merged = dict(self.camera_state or {})
        for k in ("position", "target", "quaternion"):
            if isinstance(camera_state.get(k), (list, tuple)):
                merged[k] = [float(v) for v in camera_state[k]]
        self.camera_state = merged
        if self.active_payload is not None:
            self.active_payload["camera_state"] = copy.deepcopy(merged)
            if isinstance(self.active_payload.get("spec"), dict):
                self.active_payload["spec"]["camera_state"] = copy.deepcopy(merged)
        return copy.deepcopy(merged)

    # --- 13. set_simulation_time ---
    def set_simulation_time(self, t: float, *, playing: bool | None = None) -> dict[str, Any]:
        self.sim_time = float(t)
        if playing is not None:
            self.sim_playing = bool(playing)
        return {"t": self.sim_time, "playing": self.sim_playing, "scene_id": (self.active_payload or {}).get("scene_id")}

    def mutate(
        self,
        *,
        param_updates: dict[str, float] | None = None,
        show_gradient: bool | None = None,
        gradient_point: list[float] | None = None,
        show_tangent_plane: bool | None = None,
        tangent_point: list[float] | None = None,
        show_normals: bool | None = None,
        show_level_curves: bool | None = None,
        show_field_lines: bool | None = None,
        cross_section: dict[str, Any] | None = None,
        representation_mode: str | None = None,
        title: str | None = None,
        description: str | None = None,
        resolution: str = "standard",
        request_id: str | None = None,
        scene_id: str | None = None,
        expected_revision: int | None = None,
    ) -> dict[str, Any]:
        if not self.active_payload or not isinstance(self.active_payload.get("spec"), dict):
            raise ValueError("No hay una escena científica dinámica activa para modificar.")
        self._validate_version_guard(scene_id=scene_id, expected_revision=expected_revision, request_id=request_id)
        prev_fp = compute_scene_model_fingerprint(self.active_payload)
        next_spec = self._next_spec_base()
        params = dict(next_spec.get("parameters") or {})
        any_param_changed = False
        changed_param_keys: list[str] = []

        if param_updates:
            available_keys = list(params.keys())
            for raw_k, val in param_updates.items():
                k = str(raw_k).strip()
                if k not in params:
                    avail = ", ".join(available_keys) if available_keys else "(ninguno)"
                    raise ValueError(
                        f"El parámetro '{k}' no existe en el modelo activo «{self.active_payload.get('title', '')}». "
                        f"Parámetros disponibles: {avail}."
                    )
                fval = float(val)
                if not math.isfinite(fval):
                    raise ValueError(f"Valor no finito para el parámetro '{k}': {val}.")
                old_entry = params[k]
                old_val = float(old_entry.get("value")) if isinstance(old_entry, dict) and "value" in old_entry else float(old_entry)
                if abs(fval - old_val) > 1e-12:
                    any_param_changed = True
                    changed_param_keys.append(k)
                if isinstance(old_entry, dict):
                    pmin = min(float(old_entry.get("min", fval - 2.0)), fval)
                    pmax = max(float(old_entry.get("max", fval + 2.0)), fval)
                    params[k] = {**old_entry, "value": fval, "min": pmin, "max": pmax}
                else:
                    params[k] = {"value": fval, "min": round(fval - max(2.0, abs(fval)), 2), "max": round(fval + max(2.0, abs(fval)), 2), "step": 0.05, "label": k}
            next_spec["parameters"] = params

        non_param_requested = any(
            v is not None
            for v in (
                show_gradient, gradient_point, show_tangent_plane, tangent_point,
                show_normals, show_level_curves, show_field_lines, cross_section,
                representation_mode, title, description,
            )
        )
        if param_updates and not any_param_changed and not non_param_requested:
            return self._stamp_payload(
                self.active_payload,
                request_id=request_id,
                edit_outcome="no_op",
                no_op_reason="unchanged_parameter_value",
            )

        if show_gradient is not None:
            next_spec["show_gradient"] = bool(show_gradient)
        if gradient_point is not None:
            next_spec["gradient_point"] = [float(gradient_point[0]), float(gradient_point[1])]
        if show_tangent_plane is not None:
            next_spec["show_tangent_plane"] = bool(show_tangent_plane)
            if not show_tangent_plane:
                next_spec.pop("tangent_point", None)
        if tangent_point is not None:
            next_spec["tangent_point"] = [float(tangent_point[0]), float(tangent_point[1])]
            next_spec["show_tangent_plane"] = True
        if show_normals is not None:
            next_spec["show_normals"] = bool(show_normals)
        if show_level_curves is not None:
            next_spec["show_level_curves"] = bool(show_level_curves)
        if show_field_lines is not None:
            next_spec["show_field_lines"] = bool(show_field_lines)
        if cross_section is not None:
            next_spec["cross_section"] = {
                "enabled": bool(cross_section.get("enabled", True)),
                "axis": str(cross_section.get("axis") or "y"),
                "value": float(cross_section.get("value") or 0.0),
            }
        if representation_mode is not None:
            m = str(representation_mode).lower().strip()
            if m not in VALID_REPRESENTATION_MODES:
                raise ValueError(f"Modo de representación no válido: '{representation_mode}'.")
            next_spec["representation_mode"] = m
        if title is not None:
            next_spec["title"] = str(title)
        if description is not None:
            next_spec["description"] = str(description)

        compiled = self._compile_or_preserve_runtime(next_spec, resolution=resolution)
        new_fp = compute_scene_model_fingerprint(compiled)
        if new_fp == prev_fp:
            if any_param_changed and not non_param_requested:
                raise ValueError(
                    f"El parámetro {', '.join(changed_param_keys)} existe en los metadatos pero no afecta a la geometría ni a los diagnósticos del modelo activo."
                )
            return self._stamp_payload(
                self.active_payload,
                request_id=request_id,
                edit_outcome="no_op",
                no_op_reason="state_unchanged",
            )
        return self.set_scene(compiled, request_id=request_id, edit_outcome="effective_change")

    # --- 14. undo ---
    def undo(
        self,
        *,
        request_id: str | None = None,
        scene_id: str | None = None,
        expected_revision: int | None = None,
    ) -> dict[str, Any]:
        if not self.history:
            raise ValueError("No hay un estado previo registrado para restaurar.")
        self._validate_version_guard(scene_id=scene_id, expected_revision=expected_revision, request_id=request_id)
        if self.active_payload is not None:
            self.redo_stack.append(copy.deepcopy(self.active_payload))
            if len(self.redo_stack) > 25:
                self.redo_stack.pop(0)
        prev = self.history.pop()
        if isinstance(prev, dict) and prev.get("schema_version") == SCHEMA_VERSION and prev.get("geometries"):
            restored = prev
        else:
            restored = compile_scientific_scene(prev, resolution="standard")
        stamped = self._stamp_payload(restored, request_id=request_id, edit_outcome="effective_change")
        self.active_payload = stamped
        return stamped

    # --- 15. redo ---
    def redo(
        self,
        *,
        request_id: str | None = None,
        scene_id: str | None = None,
        expected_revision: int | None = None,
    ) -> dict[str, Any]:
        if not self.redo_stack:
            raise ValueError("No hay un estado posterior registrado para rehacer.")
        self._validate_version_guard(scene_id=scene_id, expected_revision=expected_revision, request_id=request_id)
        if self.active_payload is not None:
            self.history.append(copy.deepcopy(self.active_payload))
            if len(self.history) > 25:
                self.history.pop(0)
        nxt = self.redo_stack.pop()
        if isinstance(nxt, dict) and nxt.get("schema_version") == SCHEMA_VERSION and nxt.get("geometries"):
            restored = nxt
        else:
            restored = compile_scientific_scene(nxt, resolution="standard")
        stamped = self._stamp_payload(restored, request_id=request_id, edit_outcome="effective_change")
        self.active_payload = stamped
        return stamped

    def apply_operation(
        self,
        op: str,
        args: dict[str, Any] | None = None,
        *,
        request_id: str | None = None,
        scene_id: str | None = None,
        expected_revision: int | None = None,
        resolution: str = "standard",
    ) -> dict[str, Any]:
        """Despachador unificado de crear/editar/deshacer/rehacer con `request_id`, `scene_id` y `expected_revision`."""
        a = dict(args or {})
        req_id = str(request_id or a.get("request_id") or f"sci3d-{uuid.uuid4().hex[:10]}")
        sid = scene_id if scene_id is not None else a.get("scene_id")
        exp_rev = expected_revision if expected_revision is not None else a.get("expected_revision")
        if exp_rev is not None:
            exp_rev = int(exp_rev)
        action = str(op or "").strip().lower()

        if action == "create_scene":
            spec = a.get("specification") or a.get("spec")
            if not isinstance(spec, dict):
                raise ValueError("`create_scene` requiere `specification` o `spec`.")
            scene = self.create_scene(spec, resolution=resolution, request_id=req_id)
        elif action == "update_scene":
            patch = a.get("patch") if isinstance(a.get("patch"), dict) else a
            scene = self.update_scene(patch, resolution=resolution, request_id=req_id, scene_id=sid, expected_revision=exp_rev)
        elif action == "mutate":
            scene = self.mutate(
                param_updates=a.get("parameters") or a.get("param_updates"),
                show_gradient=a.get("show_gradient"),
                gradient_point=a.get("gradient_point"),
                show_tangent_plane=a.get("show_tangent_plane"),
                tangent_point=a.get("tangent_point"),
                show_normals=a.get("show_normals"),
                show_level_curves=a.get("show_level_curves"),
                show_field_lines=a.get("show_field_lines"),
                cross_section=a.get("cross_section"),
                representation_mode=a.get("representation_mode"),
                title=a.get("title"),
                description=a.get("description"),
                resolution=resolution,
                request_id=req_id,
                scene_id=sid,
                expected_revision=exp_rev,
            )
        elif action == "add_object":
            obj = a.get("specification") or a.get("object") or a
            scene = self.add_object(obj, resolution=resolution, request_id=req_id, scene_id=sid, expected_revision=exp_rev)
        elif action == "modify_object":
            scene = self.modify_object(
                str(a.get("object_id") or ""),
                a.get("patch") or {},
                resolution=resolution,
                request_id=req_id,
                scene_id=sid,
                expected_revision=exp_rev,
            )
        elif action == "remove_object":
            scene = self.remove_object(
                str(a.get("object_id") or ""),
                resolution=resolution,
                request_id=req_id,
                scene_id=sid,
                expected_revision=exp_rev,
            )
        elif action == "add_particle":
            scene = self.add_particle(a.get("particle") or a, resolution=resolution, request_id=req_id, scene_id=sid, expected_revision=exp_rev)
        elif action == "add_trajectory":
            scene = self.add_trajectory(a.get("trajectory") or a, resolution=resolution, request_id=req_id, scene_id=sid, expected_revision=exp_rev)
        elif action == "update_parameter":
            updates = a.get("parameters") if isinstance(a.get("parameters"), dict) else {str(a.get("name")): float(a.get("value"))}
            scene = self.update_parameter(updates, resolution=resolution, request_id=req_id, scene_id=sid, expected_revision=exp_rev)
        elif action == "change_representation":
            scene = self.change_representation(str(a.get("mode") or "solid"), request_id=req_id, scene_id=sid, expected_revision=exp_rev)
        elif action == "undo":
            scene = self.undo(request_id=req_id, scene_id=sid, expected_revision=exp_rev)
        elif action == "redo":
            scene = self.redo(request_id=req_id, scene_id=sid, expected_revision=exp_rev)
        else:
            raise ValueError(f"Operación incremental desconocida: '{action}'")

        outcome = str(scene.get("edit_outcome") or "effective_change")
        return {
            "ok": True,
            "status": outcome,
            "request_id": str(scene.get("request_id") or req_id),
            "scene_id": str(scene.get("scene_id") or ""),
            "revision": int(scene.get("revision") or 1),
            "expected_revision": exp_rev,
            "no_op_reason": str(scene.get("no_op_reason") or ""),
            "scene": scene,
        }
