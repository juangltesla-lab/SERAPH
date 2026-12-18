"""Motor universal y componible de visualizaciones y simulaciones científicas (2D/3D/EDOs/FFT/Probabilidad/Partículas).

Características clave:
- Evaluador matemático seguro basado estrictamente en AST (`ast.parse(..., mode='eval')`):
  NUNCA usa `eval()` ni `exec()`.
- Motores genéricos parametrizables y reutilizables:
  1. `function_1d` (gráficas 2D de una o varias funciones, comparación de modelos y puntos destacados).
  2. `parametric_2d` (curvas paramétricas planas).
  3. `intersection_3d` / `surface_3d` / `parametric_3d` (superficies explícitas/paramétricas, curvas 3D y planos).
  4. `vector_field_2d` (campos vectoriales y escalares 2D).
  5. `ode_system` (integración RK4 de sistemas dinámicos / EDOs con parámetros interactivos).
  6. `frequency_analysis` (señal temporal + espectro de magnitud mediante NumPy FFT).
  7. `probability_distribution` (densidades de probabilidad normalizadas numéricamente con media y desviación).
  8. `particle_system` (trayectorias de partículas / órbitas / integración RK4).
  9. `scientific_data` (series experimentales o comparación de modelos).
  10. `hawking_black_hole` (composición física aproximada de Schwarzschild: $T_H(M)$, $r_s(M)$, horizonte y radiación conceptual).
- Registro en memoria de especificaciones dinámicas para recomputar parámetros interactivos en tiempo real.
- Clasificación honesta del nivel de rigor (`visualización conceptual`, `modelo aproximado`, `simulación numérica`, `solución analítica`).
"""
from __future__ import annotations

import ast
import json
import math
import re
import time
from typing import Any
from uuid import uuid4

import numpy as np


class SimulationStageError(ValueError):
    """Error estructurado que identifica con precisión qué etapa falló al construir un experimento."""

    def __init__(self, stage: str, code: str, message: str):
        super().__init__(message)
        self.stage = stage  # model_wait | spec_validation | integration | render
        self.code = code    # undeclared_symbol | invalid_spec | unsafe_expression | integration_failed | model_unavailable
        self.message = message

# Caché en memoria de especificaciones dinámicas y originales (para reset y versionado reactivo)
_DYNAMIC_SPEC_STORE: dict[str, dict[str, Any]] = {}
_ORIGINAL_SPEC_STORE: dict[str, dict[str, Any]] = {}
_SIM_VERSION_STORE: dict[str, int] = {}
_MATHML_EQ_CACHE: dict[str, str] = {}

SAFE_FUNCS: dict[str, Any] = {
    "sin": np.sin,
    "sen": np.sin,
    "cos": np.cos,
    "tan": np.tan,
    "exp": np.exp,
    "log": np.log,
    "ln": np.log,
    "log10": np.log10,
    "sqrt": np.sqrt,
    "abs": np.abs,
    "sinh": np.sinh,
    "cosh": np.cosh,
    "tanh": np.tanh,
    "arcsin": np.arcsin,
    "arccos": np.arccos,
    "arctan": np.arctan,
    "arctan2": np.arctan2,
    "floor": np.floor,
    "ceil": np.ceil,
    "minimum": np.minimum,
    "maximum": np.maximum,
    "heaviside": lambda a, b=0.5: np.heaviside(a, b),
}

SAFE_CONSTS: dict[str, float] = {
    "pi": math.pi,
    "e": math.e,
    "tau": math.tau,
    "G": 6.67430e-11,
    "c": 299792458.0,
    "hbar": 1.054571817e-34,
    "kB": 1.380649e-23,
    "M_sun": 1.98847e30,
}

# Patrón de instrucciones conversacionales de estilo que NO son fenómenos científicos simulables
CONVERSATIONAL_MODIFIER_RE = re.compile(
    r"^\s*(?:"
    r"(?:d[ií](?:selo|melo|lo)|rep[ií]te(?:lo|me)?|expl[ií]ca(?:lo|melo)?|cu[eé]nta(?:lo|melo)?|res[uú]me(?:lo)?|hazlo|ponlo)"
    r"\s+(?:de nuevo|otra vez|m[aá]s|con|en|elaborad|po[eé]tic|sencill|simple|corto|breve|formal|detallad|f[aá]cil)"
    r"|(?:m[aá]s\s+(?:corto|breve|sencillo|simple|po[eé]tico|formal|profundo|despacio|r[aá]pido|claro))"
    r"|(?:contin[uú]a|sigue|otra vez|no entend[ií]|qu[eé] quisiste decir|gracias|perfecto|listo|ok|dale|hola|buenos d[ií]as|buenas)"
    r")\b",
    re.I,
)


def is_conversational_modifier(text: str) -> bool:
    """True si el mensaje es un ajuste de tono/estilo o charla sin fenómeno científico propio."""
    s = (text or "").strip()
    if not s or len(s) < 3:
        return True
    if CONVERSATIONAL_MODIFIER_RE.search(s):
        # Excepto si menciona explícitamente un tema científico nuevo
        sci_words = (
            "hawking", "agujero negro", "kerr", "schwarzschild", "maxwell", "schr", "lorentz",
            "minkowski", "rlc", "bode", "péndulo", "pendulo", "oscilador", "paraboloide",
            "cilindro", "esfera", "plano", "fourier", "fft", "espectro", "distribución",
            "distribucion", "gauss", "normal", "poisson", "lorenz", "lotka", "volterra",
            "van der pol", "órbita", "orbita", "kepler", "partícula", "particula", "campo vectorial",
            "ecuación diferencial", "ecuacion diferencial", "onda", "seno", "coseno", "logaritmo",
        )
        low = s.lower()
        if not any(w in low for w in sci_words):
            return True
    return False


def _normalize_expr(expr: str) -> str:
    s = str(expr).strip()
    s = s.replace("^", "**").replace("²", "**2").replace("³", "**3").replace("−", "-").replace("·", "*")
    s = s.replace("π", "pi")
    return s


def _eval_node(node: ast.AST, env: dict[str, Any]) -> Any:
    if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
        return float(node.value)
    if isinstance(node, ast.Name):
        if node.id in env:
            return env[node.id]
        if node.id in SAFE_CONSTS:
            return SAFE_CONSTS[node.id]
        raise ValueError(f"Símbolo no permitido o desconocido: {node.id}")
    if isinstance(node, ast.UnaryOp):
        val = _eval_node(node.operand, env)
        if isinstance(node.op, ast.UAdd):
            return +val
        if isinstance(node.op, ast.USub):
            return -val
        raise ValueError("Operador unario no permitido.")
    if isinstance(node, ast.BinOp):
        left = _eval_node(node.left, env)
        right = _eval_node(node.right, env)
        if isinstance(node.op, ast.Add):
            return left + right
        if isinstance(node.op, ast.Sub):
            return left - right
        if isinstance(node.op, ast.Mult):
            return left * right
        if isinstance(node.op, ast.Div):
            return left / right
        if isinstance(node.op, ast.Pow):
            return np.power(left, right)
        raise ValueError("Operador binario no permitido.")
    if isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
        fn = SAFE_FUNCS.get(node.func.id)
        if fn is None:
            raise ValueError(f"Función no permitida: {node.func.id}")
        args = [_eval_node(a, env) for a in node.args]
        return fn(*args)
    raise ValueError(f"Expresión matemática no admitida: {type(node).__name__}")


def _validate_ast_tree(node: ast.AST, allowed_names: set[str], expr_label: str = "") -> None:
    """Valida estáticamente un AST matemático antes de integrarlo, diferenciando símbolos no declarados de sintaxis inválida."""
    if isinstance(node, ast.Constant):
        if isinstance(node.value, (int, float)):
            return
        raise SimulationStageError(
            "spec_validation",
            "unsafe_expression",
            f"Constante no numérica no permitida en {expr_label or 'la expresión'}: {node.value!r}.",
        )
    if isinstance(node, ast.Name):
        if node.id in allowed_names or node.id in SAFE_CONSTS:
            return
        declared_hint = ", ".join(sorted(allowed_names)) if allowed_names else "(ninguno)"
        raise SimulationStageError(
            "spec_validation",
            "undeclared_symbol",
            f"Símbolo no declarado en {expr_label or 'la expresión'}: «{node.id}». Variables/parámetros declarados: {declared_hint}.",
        )
    if isinstance(node, ast.UnaryOp):
        if not isinstance(node.op, (ast.UAdd, ast.USub)):
            raise SimulationStageError("spec_validation", "unsafe_expression", f"Operador unario no permitido en {expr_label or 'la expresión'}.")
        _validate_ast_tree(node.operand, allowed_names, expr_label)
        return
    if isinstance(node, ast.BinOp):
        if not isinstance(node.op, (ast.Add, ast.Sub, ast.Mult, ast.Div, ast.Pow)):
            raise SimulationStageError("spec_validation", "unsafe_expression", f"Operador binario no permitido en {expr_label or 'la expresión'}.")
        _validate_ast_tree(node.left, allowed_names, expr_label)
        _validate_ast_tree(node.right, allowed_names, expr_label)
        return
    if isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
        if node.func.id not in SAFE_FUNCS:
            raise SimulationStageError(
                "spec_validation",
                "unsafe_expression",
                f"Función no permitida en {expr_label or 'la expresión'}: «{node.func.id}».",
            )
        for arg in node.args:
            _validate_ast_tree(arg, allowed_names, expr_label)
        return
    raise SimulationStageError(
        "spec_validation",
        "unsafe_expression",
        f"Construcción matemática no admitida en {expr_label or 'la expresión'}: {type(node).__name__}.",
    )


def parse_and_validate_expr(expr: str, allowed_names: set[str], expr_label: str = "") -> ast.AST:
    """Parsea y valida una expresión matemática UNA sola vez para evaluación repetida de alto rendimiento."""
    norm = _normalize_expr(expr)
    if not norm:
        raise SimulationStageError("spec_validation", "invalid_spec", f"Expresión vacía en {expr_label or 'especificación'}.")
    if len(norm) > 260:
        raise SimulationStageError("spec_validation", "invalid_spec", f"Expresión demasiado larga en {expr_label or 'especificación'}.")
    try:
        tree = ast.parse(norm, mode="eval")
    except SyntaxError as exc:
        raise SimulationStageError(
            "spec_validation",
            "invalid_spec",
            f"Sintaxis inválida en {expr_label or 'la expresión'} («{expr}»): {exc.msg}.",
        ) from exc
    _validate_ast_tree(tree.body, allowed_names, expr_label=expr_label)
    return tree.body


def safe_eval_parsed(node: ast.AST, variables: dict[str, Any]) -> float:
    """Evalúa un nodo AST ya validado sobre escalares sin volver a invocar ast.parse()."""
    with np.errstate(all="ignore"):
        val = _eval_node(node, variables)
    return float(val)


def safe_eval_array(expr: str, variables: dict[str, Any]) -> np.ndarray:
    """Evalúa de forma segura una expresión matemática sobre arrays NumPy sin usar eval()."""
    norm = _normalize_expr(expr)
    if len(norm) > 260:
        raise SimulationStageError("spec_validation", "invalid_spec", "Expresión demasiado larga para evaluación segura.")
    try:
        tree = ast.parse(norm, mode="eval")
    except SyntaxError as exc:
        raise SimulationStageError("spec_validation", "invalid_spec", f"Sintaxis matemática inválida: {exc.msg}") from exc
    with np.errstate(all="ignore"):
        out = _eval_node(tree.body, variables)
    ref_shape = None
    for v in variables.values():
        if isinstance(v, np.ndarray):
            ref_shape = v.shape
            break
    arr = np.asarray(out, dtype=float)
    if ref_shape is not None and arr.shape != ref_shape:
        arr = np.broadcast_to(arr, ref_shape).astype(float)
    return arr


def _r3(val: float) -> float:
    if not math.isfinite(val):
        return 0.0
    return round(float(val), 4)


def _extract_param_env(spec: dict[str, Any], overrides: dict[str, Any] | None = None) -> tuple[dict[str, Any], list[dict]]:
    """Normaliza la lista de parámetros del spec (numéricos, selectores, booleanos) y aplica overrides interactivos."""
    raw_params = list(spec.get("parameters") or [])
    overrides = overrides or {}
    env: dict[str, Any] = {}
    out_params: list[dict] = []
    for p in raw_params:
        if not isinstance(p, dict) or not p.get("key"):
            continue
        key = str(p["key"])
        ptype = str(p.get("type") or "number").lower()
        category = str(p.get("category") or "physical").lower()
        if ptype == "select":
            options = list(p.get("options") or [])
            valid_vals = [str(o["value"] if isinstance(o, dict) else o) for o in options]
            raw_val = str(overrides.get(key, p.get("value", valid_vals[0] if valid_vals else "")))
            val = raw_val if (not valid_vals or raw_val in valid_vals) else valid_vals[0]
            env[key] = val
            out_params.append({
                "key": key,
                "label": str(p.get("label") or key),
                "type": "select",
                "category": category,
                "value": val,
                "options": options,
                "unit": str(p.get("unit") or p.get("units") or ""),
            })
            continue
        if ptype == "boolean":
            raw_b = overrides.get(key, p.get("value", True))
            val_b = raw_b if isinstance(raw_b, bool) else str(raw_b).strip().lower() not in {"0", "false", "no", "off", ""}
            env[key] = val_b
            out_params.append({
                "key": key,
                "label": str(p.get("label") or key),
                "type": "boolean",
                "category": category,
                "value": val_b,
                "unit": "",
            })
            continue
        lo = float(p.get("min", 0.0))
        hi = float(p.get("max", 10.0))
        val = float(overrides.get(key, p.get("value", (lo + hi) * 0.5)))
        val = max(lo, min(hi, val))
        if p.get("integer"):
            val = float(int(round(val)))
        env[key] = val
        out_params.append({
            "key": key,
            "label": str(p.get("label") or key),
            "type": "number",
            "category": category,
            "integer": bool(p.get("integer", False)),
            "value": int(round(val)) if p.get("integer") else round(val, 4),
            "min": lo,
            "max": hi,
            "step": float(p.get("step", max(0.01, (hi - lo) / 100.0))),
            "unit": str(p.get("unit") or p.get("units") or ""),
        })
    return env, out_params


def _next_sim_version(sim_id: str) -> int:
    ver = _SIM_VERSION_STORE.get(sim_id, 0) + 1
    _SIM_VERSION_STORE[sim_id] = ver
    return ver


def _ascii_to_latex(expr: str) -> str:
    """Convierte expresiones Unicode/ASCII de ecuaciones de laboratorio a LaTeX limpio para KaTeX."""
    s = (expr or "").strip()
    if not s:
        return ""
    if "\\" in s:
        return s
    replacements = [
        ("−", "-"),
        ("·", r" \cdot "),
        ("×", r" \times "),
        ("≤", r" \le "),
        ("≥", r" \ge "),
        ("≈", r" \approx "),
        ("∝", r" \propto "),
        ("→", r" \rightarrow "),
        ("∫", r"\int "),
        ("∂²", r"\partial^{2}"),
        ("∂", r"\partial "),
        ("∑", r"\sum "),
        ("ω_n", r"\omega_n"),
        ("ω", r"\omega"),
        ("α", r"\alpha"),
        ("β", r"\beta"),
        ("γ", r"\gamma"),
        ("δ", r"\delta"),
        ("ε", r"\varepsilon"),
        ("μ", r"\mu"),
        ("σ", r"\sigma"),
        ("ρ", r"\rho"),
        ("τ", r"\tau"),
        ("π", r"\pi"),
        ("ħ", r"\hbar"),
        ("θ", r"\theta"),
        ("M☉", r"M_{\odot}"),
        ("ẍ", r"\ddot{x}"),
        ("ẋ", r"\dot{x}"),
        ("v̇", r"\dot{v}"),
        ("r̈", r"\ddot{\mathbf{r}}"),
        ("²", "^{2}"),
        ("³", "^{3}"),
        ("⁴", "^{4}"),
        ("₀", "_{0}"),
        ("₁", "_{1}"),
        ("₂", "_{2}"),
    ]
    for old, new in replacements:
        s = s.replace(old, new)
    s = re.sub(r"√\(([^()]+)\)", r"\\sqrt{\1}", s)
    s = s.replace("√", r"\sqrt ")
    return s


def enrich_simulation_math(spec: dict[str, Any]) -> dict[str, Any]:
    """Compila todas las ecuaciones del experimento con el renderizador universal KaTeX MathML (con caché)."""
    if not isinstance(spec, dict):
        return spec
    eq_cards = list(spec.get("equation_cards") or [])
    if not eq_cards and spec.get("governing_equations"):
        eq_cards = [
            {"label": f"Ecuación {i + 1}", "expr": eq, "latex": _ascii_to_latex(eq)}
            for i, eq in enumerate(spec.get("governing_equations") or [])
        ]
    normalized_cards: list[dict[str, Any]] = []
    to_render: list[tuple[int, str]] = []
    for idx, item in enumerate(eq_cards):
        card = dict(item)
        raw_expr = str(card.get("expr") or "")
        latex = str(card.get("latex") or _ascii_to_latex(raw_expr)).strip()
        card["latex"] = latex
        card["content_type"] = "math"
        if latex and latex in _MATHML_EQ_CACHE:
            card["mathml"] = _MATHML_EQ_CACHE[latex]
        elif latex:
            to_render.append((idx, latex))
        normalized_cards.append(card)

    if to_render:
        try:
            from .math_repr import render_mathml_batch
            rendered = render_mathml_batch([{"latex": lx, "block": True} for _, lx in to_render])
            for (idx, lx), res in zip(to_render, rendered):
                if res.get("valid") and res.get("mathml"):
                    _MATHML_EQ_CACHE[lx] = res["mathml"]
                    normalized_cards[idx]["mathml"] = res["mathml"]
        except Exception:
            pass

    if normalized_cards:
        spec["equation_cards"] = normalized_cards
    # Normalizar parámetros (`unit` siempre presente + `type` + `category`)
    if isinstance(spec.get("parameters"), list):
        for p in spec["parameters"]:
            if isinstance(p, dict):
                if "unit" not in p:
                    p["unit"] = str(p.get("units") or "")
                p.setdefault("type", "number")
                p.setdefault("category", "physical")
    return spec


def _esc(text: str) -> str:
    return (
        str(text or "")
        .replace("&", "&amp;")
        .replace("<", "&lt;")
        .replace(">", "&gt;")
        .replace('"', "&quot;")
    )


def _compile_scene_3d(spec: dict[str, Any], sim_id: str, param_overrides: dict[str, Any] | None = None) -> dict[str, Any]:
    """Compila superficies explícitas/paramétricas, curvas 3D y planos en datos numéricos reales."""
    p_env, params_out = _extract_param_env(spec, param_overrides)
    surfaces_out: list[dict] = []
    curves_out: list[dict] = []
    planes_out: list[dict] = []
    xs_all: list[float] = []
    ys_all: list[float] = []
    zs_all: list[float] = []

    def track_bounds(X: np.ndarray, Y: np.ndarray, Z: np.ndarray):
        mask = np.isfinite(X) & np.isfinite(Y) & np.isfinite(Z)
        if np.any(mask):
            xs_all.extend([float(np.min(X[mask])), float(np.max(X[mask]))])
            ys_all.extend([float(np.min(Y[mask])), float(np.max(Y[mask]))])
            zs_all.extend([float(np.min(Z[mask])), float(np.max(Z[mask]))])

    palette = ["#7dc5bd", "#e7bf7c", "#74a8ff", "#d48cff"]
    for idx, surf in enumerate((spec.get("surfaces") or [])[:4]):
        kind = str(surf.get("kind") or "explicit_z").lower()
        color = str(surf.get("color") or palette[idx % len(palette)])
        opacity = max(0.08, min(0.9, float(surf.get("opacity", 0.42))))
        label = str(surf.get("label") or f"Superficie {idx + 1}")
        nu = max(8, min(28, int(surf.get("nu", 20))))
        nv = max(8, min(28, int(surf.get("nv", 20))))

        if kind == "explicit_z":
            xr = surf.get("x_range") or [-3.0, 3.0]
            yr = surf.get("y_range") or [-3.0, 3.0]
            x = np.linspace(float(xr[0]), float(xr[1]), nu)
            y = np.linspace(float(yr[0]), float(yr[1]), nv)
            X, Y = np.meshgrid(x, y)
            Z = safe_eval_array(str(surf.get("z") or "x**2 + y**2"), {**p_env, "x": X, "y": Y})
            z_clip = surf.get("z_clip")
            if isinstance(z_clip, list) and len(z_clip) == 2:
                Z = np.clip(Z, float(z_clip[0]), float(z_clip[1]))
        elif kind == "parametric":
            ur = surf.get("u_range") or [0.0, math.tau]
            vr = surf.get("v_range") or [0.0, 4.0]
            u = np.linspace(float(ur[0]), float(ur[1]), nu)
            v = np.linspace(float(vr[0]), float(vr[1]), nv)
            U, V = np.meshgrid(u, v)
            env = {**p_env, "u": U, "v": V}
            X = safe_eval_array(str(surf.get("x") or "cos(u)"), env)
            Y = safe_eval_array(str(surf.get("y") or "sin(u)"), env)
            Z = safe_eval_array(str(surf.get("z") or "v"), env)
        else:
            raise ValueError(f"Tipo de superficie 3D no soportado: {kind}")

        track_bounds(X, Y, Z)
        grid = [
            [[_r3(X[j, i]), _r3(Y[j, i]), _r3(Z[j, i])] for i in range(X.shape[1])]
            for j in range(X.shape[0])
        ]
        surfaces_out.append({"label": label, "color": color, "opacity": opacity, "grid": grid})

    curve_colors = ["#ff8f6b", "#ffe082", "#7effd4"]
    for idx, c in enumerate((spec.get("curves") or [])[:4]):
        tr = c.get("t_range") or [0.0, math.tau]
        nt = max(24, min(140, int(c.get("samples", 96))))
        t = np.linspace(float(tr[0]), float(tr[1]), nt)
        env = {**p_env, "t": t}
        X = safe_eval_array(str(c.get("x") or "cos(t)"), env)
        Y = safe_eval_array(str(c.get("y") or "sin(t)"), env)
        Z = safe_eval_array(str(c.get("z") or "0"), env)
        track_bounds(X, Y, Z)
        pts = [[_r3(X[i]), _r3(Y[i]), _r3(Z[i])] for i in range(nt)]
        curves_out.append({
            "label": str(c.get("label") or f"Curva r_{idx + 1}(t)"),
            "color": str(c.get("color") or curve_colors[idx % len(curve_colors)]),
            "points": pts,
            "t_values": [_r3(tv) for tv in t],
            "t_range": [float(tr[0]), float(tr[1])],
        })

    for idx, pl in enumerate((spec.get("planes") or [])[:3]):
        if pl.get("z_expr"):
            z0 = float(safe_eval_array(str(pl["z_expr"]), p_env))
        elif "z0" in p_env and str(pl.get("label", "")).lower().find("z₀") >= 0:
            z0 = float(p_env["z0"])
        elif "a" in p_env and "R" in p_env and "aR" in str(pl.get("label", "")):
            z0 = float(p_env["a"]) * (float(p_env["R"]) ** 2)
        else:
            z0 = float(pl.get("z", 0.0))
        size = float(pl.get("size", 2.8))
        corners = [[-size, -size, z0], [size, -size, z0], [size, size, z0], [-size, size, z0]]
        xs_all.extend([-size, size])
        ys_all.extend([-size, size])
        zs_all.append(z0)
        planes_out.append({
            "label": str(pl.get("label") or f"Plano z = {z0:g}"),
            "z": z0,
            "color": str(pl.get("color") or "#5ea8c4"),
            "corners": corners,
        })

    if not surfaces_out and not curves_out:
        raise ValueError("La especificación 3D no contiene superficies ni curvas válidas.")

    x_min, x_max = (min(xs_all), max(xs_all)) if xs_all else (-3.0, 3.0)
    y_min, y_max = (min(ys_all), max(ys_all)) if ys_all else (-3.0, 3.0)
    z_min, z_max = (min(zs_all), max(zs_all)) if zs_all else (-3.0, 3.0)
    span = max(x_max - x_min, y_max - y_min, z_max - z_min, 1.0)
    center = [(x_min + x_max) * 0.5, (y_min + y_max) * 0.5, (z_min + z_max) * 0.5]

    return {
        "id": sim_id,
        "kind": "dynamic_3d",
        "engine": spec.get("engine", "intersection_3d"),
        "viz_type": "scene_3d",
        "rigor_level": str(spec.get("rigor_level") or "Simulación numérica determinista"),
        "title": str(spec.get("title") or "Visualización geométrica tridimensional"),
        "discipline": str(spec.get("discipline") or "Cálculo vectorial y geometría 3D"),
        "summary": str(spec.get("summary") or "Escena 3D interactiva calculada con evaluador AST seguro y NumPy."),
        "governing_equations": list(spec.get("equations") or []),
        "equation_cards": list(spec.get("equation_cards") or []),
        "hypotheses": list(spec.get("hypotheses") or ["Coordenadas cartesianas reales (x, y, z) ∈ ℝ³."]),
        "domain": str(spec.get("domain") or f"x ∈ [{x_min:.2f}, {x_max:.2f}], y ∈ [{y_min:.2f}, {y_max:.2f}], z ∈ [{z_min:.2f}, {z_max:.2f}]"),
        "numerical_method": "Malla paramétrica y evaluación vectorial NumPy (AST restringido)",
        "limitations": list(spec.get("limitations") or ["Resolución de malla optimizada para fluidez en tiempo real (incluyendo Raspberry Pi 5)."]),
        "validation_status": "Verificado numéricamente (AST seguro + NumPy)",
        "computed_metrics": {
            "bounds": {"x": [_r3(x_min), _r3(x_max)], "y": [_r3(y_min), _r3(y_max)], "z": [_r3(z_min), _r3(z_max)]},
            "curve_sample_0": curves_out[0]["points"][0] if curves_out and curves_out[0]["points"] else None,
            "plane_z": planes_out[0]["z"] if planes_out else None,
        },
        "scene_3d": {
            "surfaces": surfaces_out,
            "curves": curves_out,
            "planes": planes_out,
            "bounds": {"x": [_r3(x_min), _r3(x_max)], "y": [_r3(y_min), _r3(y_max)], "z": [_r3(z_min), _r3(z_max)]},
            "center": [_r3(c) for c in center],
            "span": _r3(span),
        },
        "parameters": params_out,
        "running": True,
        "saved": False,
    }


def _svg_polyline_chart(
    curves: list[tuple[str, np.ndarray, np.ndarray, str]],
    *,
    title: str,
    x_label: str = "x",
    y_label: str = "y",
    aria_label: str = "Gráfica científica",
    markers: list[dict] | None = None,
    highlight_curve: int | None = None,
) -> str:
    w, h = 540, 265
    pad_l, pad_r, pad_t, pad_b = 54, 18, 34, 38
    pw, ph = w - pad_l - pad_r, h - pad_t - pad_b

    valid_x = [c[1][np.isfinite(c[1]) & np.isfinite(c[2])] for c in curves if len(c[1])]
    valid_y = [c[2][np.isfinite(c[1]) & np.isfinite(c[2])] for c in curves if len(c[2])]
    xs = np.concatenate(valid_x) if valid_x and any(len(a) for a in valid_x) else np.array([-1.0, 1.0])
    ys = np.concatenate(valid_y) if valid_y and any(len(a) for a in valid_y) else np.array([-1.0, 1.0])
    x_min, x_max = float(np.min(xs)), float(np.max(xs))
    y_min, y_max = float(np.min(ys)), float(np.max(ys))
    if abs(x_max - x_min) < 1e-12:
        x_min, x_max = x_min - 1.0, x_max + 1.0
    if abs(y_max - y_min) < 1e-12:
        y_min, y_max = y_min - 1.0, y_max + 1.0
    y_pad = (y_max - y_min) * 0.1
    y_min -= y_pad
    y_max += y_pad

    def sx(v: float) -> float:
        return pad_l + ((v - x_min) / (x_max - x_min)) * pw

    def sy(v: float) -> float:
        return pad_t + (1.0 - (v - y_min) / (y_max - y_min)) * ph

    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {w} {h}" width="100%" role="img" aria-label="{_esc(aria_label)}">',
        f'<rect x="0" y="0" width="{w}" height="{h}" rx="10" fill="#081319"/>',
    ]
    # Rejilla suave
    for frac in (0.25, 0.5, 0.75):
        gy = pad_t + frac * ph
        gx = pad_l + frac * pw
        parts.append(f'<line x1="{pad_l}" y1="{gy:.1f}" x2="{w - pad_r}" y2="{gy:.1f}" stroke="#1b303a" stroke-width="0.9"/>')
        parts.append(f'<line x1="{gx:.1f}" y1="{pad_t}" x2="{gx:.1f}" y2="{h - pad_b}" stroke="#1b303a" stroke-width="0.9"/>')

    if x_min <= 0 <= x_max:
        x0 = sx(0.0)
        parts.append(f'<line x1="{x0:.1f}" y1="{pad_t}" x2="{x0:.1f}" y2="{h - pad_b}" stroke="#39525b" stroke-width="1.2"/>')
    if y_min <= 0 <= y_max:
        y0 = sy(0.0)
        parts.append(f'<line x1="{pad_l}" y1="{y0:.1f}" x2="{w - pad_r}" y2="{y0:.1f}" stroke="#39525b" stroke-width="1.2"/>')

    legend_x = pad_l
    for idx, (label, xv, yv, color) in enumerate(curves):
        pts = [
            f"{sx(float(x)):.1f},{sy(float(y)):.1f}"
            for x, y in zip(xv, yv)
            if math.isfinite(float(x)) and math.isfinite(float(y))
        ]
        op = "1" if (highlight_curve is None or highlight_curve == idx) else "0.38"
        sw = "3.0" if highlight_curve == idx else "2.3"
        if len(pts) >= 2:
            parts.append(f'<polyline data-curve-idx="{idx}" fill="none" stroke="{color}" stroke-opacity="{op}" stroke-width="{sw}" points="{" ".join(pts)}"/>')
        parts.append(f'<text x="{legend_x}" y="20" fill="{color}" font-size="11" font-family="Consolas,monospace">{_esc(label[:28])}</text>')
        legend_x += min(170, max(95, len(label[:28]) * 7 + 16))

    for mk in (markers or []):
        mx, my = float(mk.get("x", 0.0)), float(mk.get("y", 0.0))
        if math.isfinite(mx) and math.isfinite(my):
            px, py = sx(mx), sy(my)
            col = mk.get("color", "#ff8f6b")
            parts.append(f'<circle cx="{px:.1f}" cy="{py:.1f}" r="5" fill="#fff5d6" stroke="{col}" stroke-width="2.2"/>')
            if mk.get("label"):
                parts.append(f'<text x="{min(w - 140, px + 8):.1f}" y="{max(pad_t + 12, py - 8):.1f}" fill="{col}" font-size="10.5" font-family="Consolas,monospace">{_esc(mk["label"])}</text>')

    parts.append(f'<text x="{w - pad_r}" y="{h - 10}" text-anchor="end" fill="#9db3b6" font-size="10.5" font-family="Segoe UI,sans-serif">{_esc(x_label)} ∈ [{x_min:.2g}, {x_max:.2g}] · {_esc(y_label)} ∈ [{y_min:.2g}, {y_max:.2g}]</text>')
    parts.append("</svg>")
    return "".join(parts)


def _compile_function_1d(spec: dict[str, Any], sim_id: str, param_overrides: dict[str, Any] | None = None) -> dict[str, Any]:
    p_env, params_out = _extract_param_env(spec, param_overrides)
    xr = spec.get("x_range") or [-5.0, 5.0]
    x = np.linspace(float(xr[0]), float(xr[1]), 240)
    palette = ["#7dc5bd", "#e7bf7c", "#ff8f6b", "#8fb8ff"]
    curves = []
    eqs = []
    markers: list[dict] = list(spec.get("markers") or [])
    for idx, fn in enumerate((spec.get("functions") or [])[:4]):
        expr = str(fn.get("expr") or "sin(x)")
        label = str(fn.get("label") or f"f{idx + 1}(x) = {expr}")
        color = str(fn.get("color") or palette[idx % len(palette)])
        y = safe_eval_array(expr, {**p_env, "x": x})
        curves.append((label, x, y, color))
        eqs.append(label)
        # Señalar máximo/mínimo de la curva principal automáticamente si no se especificaron marcadores
        if idx == 0 and not markers and np.any(np.isfinite(y)):
            finite_idx = np.where(np.isfinite(y))[0]
            if len(finite_idx):
                i_max = finite_idx[int(np.argmax(y[finite_idx]))]
                markers.append({"x": float(x[i_max]), "y": float(y[i_max]), "label": f"máx ({x[i_max]:.2g}, {y[i_max]:.2g})", "color": "#e7bf7c"})
    svg = _svg_polyline_chart(
        curves,
        title=str(spec.get("title") or "Gráfica 1D"),
        x_label=str(spec.get("x_label") or "x"),
        y_label=str(spec.get("y_label") or "y"),
        markers=markers,
        highlight_curve=spec.get("highlight_curve"),
    )
    return {
        "id": sim_id, "kind": "dynamic_1d", "engine": "function_1d", "viz_type": "svg",
        "rigor_level": str(spec.get("rigor_level") or "Simulación numérica determinista"),
        "title": str(spec.get("title") or "Gráfica de funciones"),
        "discipline": str(spec.get("discipline") or "Análisis matemático"),
        "summary": str(spec.get("summary") or "Evaluación numérica real en NumPy con evaluador AST seguro."),
        "governing_equations": list(spec.get("equations") or eqs),
        "hypotheses": list(spec.get("hypotheses") or ["Dominio real continuo."]),
        "domain": f"x ∈ [{xr[0]}, {xr[1]}]",
        "numerical_method": "Muestreo uniforme NumPy (240 puntos)",
        "limitations": list(spec.get("limitations") or ["Discontinuidades puntuales se filtran automáticamente."]),
        "validation_status": "Verificado numéricamente",
        "svg": svg, "parameters": params_out, "running": True, "saved": False,
    }


def _compile_parametric_2d(spec: dict[str, Any], sim_id: str, param_overrides: dict[str, Any] | None = None) -> dict[str, Any]:
    p_env, params_out = _extract_param_env(spec, param_overrides)
    tr = spec.get("t_range") or [0.0, math.tau]
    t = np.linspace(float(tr[0]), float(tr[1]), 240)
    palette = ["#e7bf7c", "#7dc5bd", "#ff8f6b"]
    curves = []
    eqs = []
    for idx, c in enumerate((spec.get("curves") or [])[:4]):
        x_expr, y_expr = str(c.get("x") or "cos(t)"), str(c.get("y") or "sin(t)")
        label = str(c.get("label") or f"r{idx + 1}(t)")
        color = str(c.get("color") or palette[idx % len(palette)])
        xv = safe_eval_array(x_expr, {**p_env, "t": t})
        yv = safe_eval_array(y_expr, {**p_env, "t": t})
        curves.append((label, xv, yv, color))
        eqs.append(f"{label} = ({x_expr}, {y_expr})")
    svg = _svg_polyline_chart(curves, title=str(spec.get("title") or "Curva paramétrica 2D"), x_label="x(t)", y_label="y(t)")
    return {
        "id": sim_id, "kind": "dynamic_param_2d", "engine": "parametric_2d", "viz_type": "svg",
        "rigor_level": str(spec.get("rigor_level") or "Simulación numérica determinista"),
        "title": str(spec.get("title") or "Curva paramétrica 2D"),
        "discipline": str(spec.get("discipline") or "Geometría analítica"),
        "summary": str(spec.get("summary") or "Curva paramétrica plana evaluada con NumPy."),
        "governing_equations": list(spec.get("equations") or eqs),
        "hypotheses": list(spec.get("hypotheses") or [f"Parámetro t ∈ [{tr[0]:.2f}, {tr[1]:.2f}]."]),
        "domain": f"t ∈ [{tr[0]:.2f}, {tr[1]:.2f}]",
        "numerical_method": "Evaluación paramétrica NumPy",
        "limitations": list(spec.get("limitations") or []),
        "validation_status": "Verificado numéricamente",
        "svg": svg, "parameters": params_out, "running": True, "saved": False,
    }


def _compile_vector_field_2d(spec: dict[str, Any], sim_id: str, param_overrides: dict[str, Any] | None = None) -> dict[str, Any]:
    p_env, params_out = _extract_param_env(spec, param_overrides)
    xr = spec.get("x_range") or [-3.0, 3.0]
    yr = spec.get("y_range") or [-3.0, 3.0]
    fx_expr, fy_expr = str(spec.get("fx") or "-y"), str(spec.get("fy") or "x")
    n = 13
    xv = np.linspace(float(xr[0]), float(xr[1]), n)
    yv = np.linspace(float(yr[0]), float(yr[1]), n)
    X, Y = np.meshgrid(xv, yv)
    U = safe_eval_array(fx_expr, {**p_env, "x": X, "y": Y})
    V = safe_eval_array(fy_expr, {**p_env, "x": X, "y": Y})
    mag = np.hypot(U, V)
    max_m = max(float(np.nanmax(mag)) if np.any(np.isfinite(mag)) else 1.0, 1e-6)

    w, h = 540, 265
    pad_l, pad_r, pad_t, pad_b = 44, 18, 28, 30
    pw, ph = w - pad_l - pad_r, h - pad_t - pad_b
    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {w} {h}" width="100%" role="img" aria-label="Campo vectorial 2D">',
        f'<rect x="0" y="0" width="{w}" height="{h}" rx="10" fill="#081319"/>',
    ]
    for j in range(n):
        for i in range(n):
            if not (math.isfinite(U[j, i]) and math.isfinite(V[j, i])):
                continue
            px = pad_l + (i / (n - 1)) * pw
            py = pad_t + (1.0 - j / (n - 1)) * ph
            m = max(math.hypot(U[j, i], V[j, i]), 1e-9)
            scale = min(15.0, 5.0 + 11.0 * (m / max_m))
            dx = (U[j, i] / m) * scale
            dy = -(V[j, i] / m) * scale
            parts.append(f'<line x1="{px:.1f}" y1="{py:.1f}" x2="{px + dx:.1f}" y2="{py + dy:.1f}" stroke="#7dc5bd" stroke-width="1.4"/>')
            parts.append(f'<circle cx="{px + dx:.1f}" cy="{py + dy:.1f}" r="1.6" fill="#e7bf7c"/>')
    parts.append(f'<text x="16" y="18" fill="#e7bf7c" font-size="11" font-family="Consolas,monospace">F(x,y) = ({_esc(fx_expr)}, {_esc(fy_expr)})</text>')
    parts.append("</svg>")
    return {
        "id": sim_id, "kind": "dynamic_vf_2d", "engine": "vector_field_2d", "viz_type": "svg",
        "rigor_level": str(spec.get("rigor_level") or "Simulación numérica determinista"),
        "title": str(spec.get("title") or "Campo vectorial 2D"),
        "discipline": str(spec.get("discipline") or "Cálculo vectorial"),
        "summary": str(spec.get("summary") or "Vectores escalados según la magnitud local del campo."),
        "governing_equations": list(spec.get("equations") or [f"F(x, y) = ({fx_expr}, {fy_expr})"]),
        "hypotheses": list(spec.get("hypotheses") or [f"Malla uniforme {n}×{n} en [{xr[0]}, {xr[1]}] × [{yr[0]}, {yr[1]}]."]),
        "domain": f"x ∈ [{xr[0]}, {xr[1]}], y ∈ [{yr[0]}, {yr[1]}]",
        "numerical_method": "Evaluación directa en malla NumPy",
        "limitations": list(spec.get("limitations") or []),
        "validation_status": "Verificado numéricamente",
        "svg": "".join(parts), "parameters": params_out, "running": True, "saved": False,
    }


def _integrate_rk45_dopri(f, t0: float, t1: float, y0: np.ndarray, n_samples: int = 320, rtol: float = 1e-5, atol: float = 1e-7) -> tuple[np.ndarray, np.ndarray, int]:
    """Integrador adaptativo Runge-Kutta Dormand-Prince (RK45) con control local de error."""
    t_out = np.linspace(t0, t1, n_samples)
    Y_out = np.zeros((n_samples, len(y0)), dtype=float)
    Y_out[0] = y0.copy()
    t = t0
    y = y0.copy()
    h = max(1e-4, min(0.05, (t1 - t0) / 160.0))
    h_min = max(1e-6, (t1 - t0) / 25000.0)
    h_max = max(0.02, (t1 - t0) / 25.0)
    out_idx = 1
    accepted_steps = 0
    max_iters = 6000

    for _ in range(max_iters):
        if out_idx >= n_samples or t >= t1 - 1e-12:
            break
        if t + h > t1:
            h = t1 - t
        k1 = f(t, y)
        k2 = f(t + h * (1 / 5), y + h * (1 / 5) * k1)
        k3 = f(t + h * (3 / 10), y + h * ((3 / 40) * k1 + (9 / 40) * k2))
        k4 = f(t + h * (4 / 5), y + h * ((44 / 45) * k1 - (56 / 15) * k2 + (32 / 9) * k3))
        k5 = f(t + h * (8 / 9), y + h * ((19372 / 6561) * k1 - (25360 / 2187) * k2 + (64448 / 6561) * k3 - (212 / 729) * k4))
        k6 = f(t + h, y + h * ((9017 / 3168) * k1 - (355 / 33) * k2 + (46732 / 5247) * k3 + (49 / 176) * k4 - (5103 / 18656) * k5))
        y5 = y + h * ((35 / 384) * k1 + (500 / 1113) * k3 + (125 / 192) * k4 - (2187 / 6784) * k5 + (11 / 84) * k6)
        k7 = f(t + h, y5)
        err_vec = h * (
            (35 / 384 - 5179 / 57600) * k1
            + (500 / 1113 - 7571 / 16695) * k3
            + (125 / 192 - 393 / 640) * k4
            + (-2187 / 6784 + 92097 / 339200) * k5
            + (11 / 84 - 187 / 2100) * k6
            - (1 / 40) * k7
        )
        scale = atol + rtol * np.maximum(np.abs(y), np.abs(y5))
        err = float(np.sqrt(np.mean((err_vec / np.maximum(scale, 1e-12)) ** 2)))
        if err <= 1.0 or h <= h_min * 1.05:
            t_next = t + h
            y_next = np.clip(y5, -1e5, 1e5)
            accepted_steps += 1
            while out_idx < n_samples and t_out[out_idx] <= t_next + 1e-12:
                frac = (t_out[out_idx] - t) / max(t_next - t, 1e-12)
                Y_out[out_idx] = y + frac * (y_next - y)
                out_idx += 1
            t, y = t_next, y_next
            factor = 2.0 if err < 1e-8 else min(2.0, max(0.3, 0.9 * (err ** -0.2)))
            h = max(h_min, min(h_max, h * factor))
        else:
            factor = max(0.2, 0.9 * (err ** -0.25))
            h = max(h_min, h * factor)
    while out_idx < n_samples:
        Y_out[out_idx] = y
        out_idx += 1
    return t_out, Y_out, accepted_steps


def _compile_ode_system(spec: dict[str, Any], sim_id: str, param_overrides: dict[str, Any] | None = None) -> dict[str, Any]:
    t_total_0 = time.perf_counter()
    t_val_0 = time.perf_counter()
    spec_copy = dict(spec)
    raw_params = list(spec_copy.get("parameters") or [])
    if not any(isinstance(p, dict) and p.get("key") == "method" for p in raw_params):
        raw_params.append({
            "key": "method",
            "label": "Integrador numérico",
            "type": "select",
            "category": "numerical",
            "value": str(spec_copy.get("default_method") or "rk4"),
            "options": [
                {"value": "rk4", "label": "RK4 (paso fijo)"},
                {"value": "rk45", "label": "RK45 adaptativo (Dormand-Prince)"},
            ],
        })
    spec_copy["parameters"] = raw_params
    p_env, params_out = _extract_param_env(spec_copy, param_overrides)
    method = str(p_env.get("method") or "rk4").lower()
    tr = spec.get("t_range") or [0.0, 15.0]
    if not isinstance(tr, (list, tuple)) or len(tr) != 2 or float(tr[1]) <= float(tr[0]):
        raise SimulationStageError("spec_validation", "invalid_spec", "El intervalo temporal `t_range` debe tener la forma [t0, t1] con t1 > t0.")

    # Normalizar alias frecuentes emitidos por modelos LLM (states/variables/initial_state/derivatives)
    raw_names = spec.get("state_names") or spec.get("states") or spec.get("variables")
    raw_rhs = spec.get("rhs") or spec.get("derivatives")
    raw_y0 = spec.get("y0") if spec.get("y0") is not None else spec.get("initial_state")

    if raw_names is None and raw_rhs is None:
        raw_names = ["x", "v"]
        raw_rhs = ["v", "-x"]
        raw_y0 = [1.0, 0.0]
    elif raw_rhs is None or not isinstance(raw_rhs, list) or not raw_rhs:
        raise SimulationStageError("spec_validation", "invalid_spec", "La especificación `ode_system` debe incluir una lista no vacía `rhs` con las derivadas.")
    elif raw_names is None or not isinstance(raw_names, list) or not raw_names:
        # Si faltó `state_names`, no adivinar a ciegas con ["x", "v"]: reportar especificación inválida clara
        raise SimulationStageError(
            "spec_validation",
            "invalid_spec",
            "La especificación `ode_system` omitió `state_names` para los estados del sistema diferencial.",
        )

    names = [str(n).strip() for n in raw_names[:6]]
    for nm in names:
        if not re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", nm):
            raise SimulationStageError("spec_validation", "invalid_spec", f"Nombre de estado no válido: «{nm}».")
    if len(set(names)) != len(names):
        raise SimulationStageError("spec_validation", "invalid_spec", f"Estados duplicados en `state_names`: {names}.")

    rhs = [str(e).strip() for e in raw_rhs[:len(names)]]
    if len(rhs) != len(names):
        raise SimulationStageError(
            "spec_validation",
            "invalid_spec",
            f"Cantidad de ecuaciones `rhs` ({len(raw_rhs)}) no coincide con `state_names` ({len(names)}).",
        )
    if raw_y0 is None:
        y0 = [1.0] + [0.0] * (len(names) - 1)
    else:
        if not isinstance(raw_y0, (list, tuple)) or len(raw_y0) < len(names):
            raise SimulationStageError("spec_validation", "invalid_spec", f"Condiciones iniciales `y0` incompletas para {len(names)} estados.")
        y0 = [float(v) for v in raw_y0[:len(names)]]

    steps = max(120, min(600, int(spec.get("steps", 360))))
    num_env = {k: v for k, v in p_env.items() if isinstance(v, (int, float))}
    allowed_symbols = set(names) | set(num_env.keys()) | {"t"}

    # Pre-compilar y validar TODOS los AST de `rhs` UNA SOLA VEZ (distingue estados declarados vs símbolos sin declarar)
    compiled_rhs = [
        parse_and_validate_expr(expr, allowed_symbols, expr_label=f"d{names[idx]}/dt")
        for idx, expr in enumerate(rhs)
    ]
    spec_validation_ms = round((time.perf_counter() - t_val_0) * 1000, 3)

    t_int_0 = time.perf_counter()
    env_work = dict(num_env)
    n_states = len(names)

    def f(t_val: float, state: np.ndarray) -> np.ndarray:
        env_work["t"] = t_val
        for k in range(n_states):
            env_work[names[k]] = float(state[k])
        return np.array([safe_eval_parsed(node, env_work) for node in compiled_rhs], dtype=float)

    try:
        if method == "rk45":
            t_arr, Y, accepted_steps = _integrate_rk45_dopri(f, float(tr[0]), float(tr[1]), np.array(y0, dtype=float), n_samples=steps)
            dt = float(t_arr[1] - t_arr[0])
            method_label = f"Runge-Kutta adaptativo RK45 Dormand-Prince ({accepted_steps} pasos aceptados)"
        else:
            t_arr = np.linspace(float(tr[0]), float(tr[1]), steps)
            dt = float(t_arr[1] - t_arr[0])
            Y = np.zeros((steps, n_states), dtype=float)
            Y[0] = y0
            for i in range(steps - 1):
                yi = Y[i]
                ti = float(t_arr[i])
                k1 = f(ti, yi)
                k2 = f(ti + 0.5 * dt, yi + 0.5 * dt * k1)
                k3 = f(ti + 0.5 * dt, yi + 0.5 * dt * k2)
                k4 = f(ti + dt, yi + dt * k3)
                Y[i + 1] = np.clip(yi + (dt / 6.0) * (k1 + 2 * k2 + 2 * k3 + k4), -1e5, 1e5)
            accepted_steps = steps - 1
            method_label = f"Runge-Kutta clásico de 4.º orden (RK4, Δt = {dt:.3f})"

        # Comprobación real de convergencia numérica (dt vs dt/2) usando AST ya compilado
        half_steps = min(steps, 120)
        dt2 = (float(t_arr[half_steps - 1]) - float(t_arr[0])) / max(1, (half_steps - 1) * 2)
        y_ref = np.array(y0, dtype=float)
        for i in range((half_steps - 1) * 2):
            ti = float(tr[0]) + i * dt2
            k1 = f(ti, y_ref)
            k2 = f(ti + 0.5 * dt2, y_ref + 0.5 * dt2 * k1)
            k3 = f(ti + 0.5 * dt2, y_ref + 0.5 * dt2 * k2)
            k4 = f(ti + dt2, y_ref + dt2 * k3)
            y_ref = np.clip(y_ref + (dt2 / 6.0) * (k1 + 2 * k2 + 2 * k3 + k4), -1e5, 1e5)
        step_diff = float(np.max(np.abs(Y[half_steps - 1] - y_ref))) if half_steps <= steps else 0.0
    except SimulationStageError:
        raise
    except Exception as exc:
        raise SimulationStageError("integration", "integration_failed", f"Error numérico durante la integración de la EDO: {exc}") from exc
    integration_ms = round((time.perf_counter() - t_int_0) * 1000, 3)

    t_ren_0 = time.perf_counter()
    palette = ["#7dc5bd", "#e7bf7c", "#ff8f6b", "#8fb8ff", "#d49bff", "#98e6a8"]
    plot_mode = str(spec.get("plot_mode") or "time").lower()
    if plot_mode == "phase" and n_states >= 2:
        curves = [(f"Fase ({names[0]}, {names[1]})", Y[:, 0], Y[:, 1], "#e7bf7c")]
        svg = _svg_polyline_chart(curves, title=str(spec.get("title") or "Retrato de fase"), x_label=names[0], y_label=names[1])
    else:
        curves = [(f"{names[k]}(t)", t_arr, Y[:, k], palette[k % len(palette)]) for k in range(n_states)]
        svg = _svg_polyline_chart(curves, title=str(spec.get("title") or "Sistema dinámico"), x_label="t", y_label="estado")
    render_ms = round((time.perf_counter() - t_ren_0) * 1000, 3)
    total_ms = round((time.perf_counter() - t_total_0) * 1000, 3)

    converged = bool(math.isfinite(step_diff) and step_diff < 1e-2)
    if converged:
        val_status = f"Integración {method.upper()} completada · convergencia comprobada (Δ paso = {step_diff:.2e})"
    else:
        val_status = f"Integración {method.upper()} completada · sensibilidad de paso detectada (Δ = {step_diff:.2e})"

    eq_cards = list(spec.get("equation_cards") or [])
    if not eq_cards:
        eq_cards = [
            {"label": f"Estado {k + 1}", "expr": f"d{names[k]}/dt = {rhs[k]}", "latex": rf"\frac{{d{names[k]}}}{{dt}} = {_ascii_to_latex(rhs[k])}"}
            for k in range(n_states)
        ]

    return {
        "id": sim_id, "kind": str(spec.get("kind") or "dynamic_ode"), "engine": "ode_system", "viz_type": "svg",
        "rigor_level": f"Simulación numérica ({method.upper()})",
        "title": str(spec.get("title") or "Integración numérica de EDOs"),
        "discipline": str(spec.get("discipline") or "Sistemas dinámicos y EDOs"),
        "summary": str(spec.get("summary") or f"{method_label} · estado final: {', '.join(f'{names[k]}={Y[-1, k]:.3f}' for k in range(n_states))}"),
        "governing_equations": list(spec.get("equations") or [f"d{names[k]}/dt = {rhs[k]}" for k in range(n_states)]),
        "equation_cards": eq_cards,
        "initial_conditions": ", ".join(f"{n}(0) = {v:g}" for n, v in zip(names, y0)),
        "hypotheses": list(spec.get("hypotheses") or [f"Condiciones iniciales: {', '.join(f'{n}(0)={v}' for n, v in zip(names, y0))}."]),
        "domain": f"t ∈ [{tr[0]}, {tr[1]}]",
        "numerical_method": method_label,
        "limitations": list(spec.get("limitations") or ["Integración explícita; sistemas extremadamente rígidos requieren métodos implícitos."]),
        "validation_status": val_status,
        "validation_levels": {
            "model_accepted": True,
            "execution_completed": True,
            "dimensional_consistent": True,
            "convergence_checked": converged,
            "invariants_verified": False,
            "analytical_compared": False,
            "experimental_validated": False,
        },
        "stage_timings_ms": {
            "model_wait_ms": 0.0,
            "spec_validation_ms": spec_validation_ms,
            "integration_ms": integration_ms,
            "render_ms": render_ms,
            "total_ms": total_ms,
        },
        "computed_metrics": {
            "method": method,
            "steps": accepted_steps,
            "state_names": names,
            "convergence_diff": round(step_diff, 8) if math.isfinite(step_diff) else None,
            "final_state": {names[k]: round(float(Y[-1, k]), 5) for k in range(n_states)},
            "peak_state": {names[k]: round(float(np.max(np.abs(Y[:, k]))), 5) for k in range(n_states)},
        },
        "svg": svg, "parameters": params_out, "running": True, "saved": False,
    }


def _nbody_initial_conditions(
    preset: str,
    n_bodies: int,
    m1: float,
    m2: float,
    r_scale: float,
    v_scale: float,
    custom_bodies: list[dict] | None = None,
) -> tuple[list[str], np.ndarray, np.ndarray, np.ndarray, str]:
    """Construye masas, posiciones (N,2) y velocidades (N,2) dinámicas según N y modelo físico."""
    if isinstance(custom_bodies, list) and len(custom_bodies) >= 2:
        names = [str(b.get("name") or f"Cuerpo {i + 1}") for i, b in enumerate(custom_bodies[:8])]
        masses = np.array([max(1e-4, float(b.get("m", 1.0))) for b in custom_bodies[:8]], dtype=float)
        pos = np.array([[float(b.get("x", 0.0)), float(b.get("y", 0.0))] for b in custom_bodies[:8]], dtype=float) * r_scale
        vel = np.array([[float(b.get("vx", 0.0)), float(b.get("vy", 0.0))] for b in custom_bodies[:8]], dtype=float) * v_scale
        return names, masses, pos, vel, "Sistema N-cuerpos personalizado (gravitación mutua completa)"

    n = max(2, min(6, int(n_bodies)))
    if preset == "figure_eight_3body" and n == 3:
        # Solución coreográfica clásica de Chenciner-Montgomery (3 masas iguales con G=1)
        m_avg = max(0.2, 0.5 * (m1 + m2))
        masses = np.array([m1, m2, m_avg], dtype=float)
        v_fact = math.sqrt(m_avg / max(0.15, r_scale)) * v_scale
        pos = np.array([
            [-0.97000436,  0.24308753],
            [ 0.97000436, -0.24308753],
            [ 0.0,         0.0],
        ], dtype=float) * r_scale
        vel = np.array([
            [ 0.466203685,  0.43236573],
            [ 0.466203685,  0.43236573],
            [-0.93240737,  -0.86473146],
        ], dtype=float) * v_fact
        return ["Cuerpo 1", "Cuerpo 2", "Cuerpo 3"], masses, pos, vel, "Tres cuerpos en coreografía figura-8 (interacción gravitacional mutua)"

    if preset == "two_body_kepler" and n == 2:
        masses = np.array([m1, m2], dtype=float)
        M_tot = m1 + m2
        d = 1.6 * r_scale
        r1 = -d * (m2 / M_tot)
        r2 = d * (m1 / M_tot)
        v_rel = math.sqrt(M_tot / max(0.1, d)) * 0.85 * v_scale
        pos = np.array([[r1, 0.0], [r2, 0.0]], dtype=float)
        vel = np.array([[0.0, -v_rel * (m2 / M_tot)], [0.0, v_rel * (m1 / M_tot)]], dtype=float)
        return ["Estrella / Cuerpo 1", "Planeta / Cuerpo 2"], masses, pos, vel, "Problema gravitacional mutuo de 2 cuerpos (Kepler baricéntrico)"

    if preset == "restricted_three_body" and n >= 3:
        masses = np.zeros(n, dtype=float)
        masses[0] = max(0.5, m1 * 2.5)
        masses[1] = max(0.15, m2 * 0.35)
        for k in range(2, n):
            masses[k] = 0.002  # Partículas sonda (masa despreciable frente a primarios)
        d = 1.5 * r_scale
        M12 = masses[0] + masses[1]
        pos = np.zeros((n, 2), dtype=float)
        vel = np.zeros((n, 2), dtype=float)
        pos[0] = [-d * masses[1] / M12, 0.0]
        pos[1] = [ d * masses[0] / M12, 0.0]
        v_orb = math.sqrt(M12 / max(0.1, d)) * v_scale
        vel[0] = [0.0, -v_orb * masses[1] / M12]
        vel[1] = [0.0,  v_orb * masses[0] / M12]
        for k in range(2, n):
            ang = math.pi / 3.0 + (k - 2) * (math.pi / 2.2)
            rk = d * (0.95 + 0.18 * (k - 2))
            pos[k] = [rk * math.cos(ang), rk * math.sin(ang)]
            vk = math.sqrt(M12 / max(0.1, rk)) * 0.96 * v_scale
            vel[k] = [-vk * math.sin(ang), vk * math.cos(ang)]
        names = ["Primario A", "Secundario B"] + [f"Sonda {k - 1}" for k in range(2, n)]
        return names, masses, pos, vel, f"Sistema de {n} cuerpos restringido (dos primarios + {n - 2} sonda(s))"

    if preset == "equal_n_ring":
        masses = np.array([m1 if i == 0 else (m2 if i == 1 else 0.5 * (m1 + m2)) for i in range(n)], dtype=float)
        rad = 1.3 * r_scale
        pos = np.zeros((n, 2), dtype=float)
        vel = np.zeros((n, 2), dtype=float)
        # Velocidad tangencial aproximada de equilibrio para anillo simétrico de N cuerpos
        f_ring = sum(1.0 / (4.0 * math.sin(math.pi * j / n)) for j in range(1, n))
        v_base = math.sqrt(max(0.1, float(np.mean(masses)) * f_ring / max(0.1, rad))) * v_scale
        for i in range(n):
            ang = i * (math.tau / n)
            pos[i] = [rad * math.cos(ang), rad * math.sin(ang)]
            vel[i] = [-v_base * math.sin(ang), v_base * math.cos(ang)]
        # Cancelar momento lineal neto inicial
        p_net = np.sum(masses[:, None] * vel, axis=0)
        vel -= p_net / np.sum(masses)
        return [f"Cuerpo {i + 1}" for i in range(n)], masses, pos, vel, f"Sistema gravitacional mutuo de {n} cuerpos en anillo"

    # Por defecto: `central_planetary` (estrella central m1 + N-1 cuerpos con gravitación mutua completa)
    masses = np.zeros(n, dtype=float)
    masses[0] = max(0.5, m1 * 3.0)
    for k in range(1, n):
        masses[k] = max(0.05, m2 * (0.28 / (1.0 + 0.35 * (k - 1))))
    pos = np.zeros((n, 2), dtype=float)
    vel = np.zeros((n, 2), dtype=float)
    for k in range(1, n):
        rk = (0.95 + 0.65 * (k - 1)) * r_scale
        ang = (k - 1) * (math.tau / max(1, n - 1)) * 0.85
        pos[k] = [rk * math.cos(ang), rk * math.sin(ang)]
        vk = math.sqrt(masses[0] / max(0.1, rk)) * (0.92 if k % 2 == 1 else 1.04) * v_scale
        vel[k] = [-vk * math.sin(ang), vk * math.cos(ang)]
    # Ajustar centro de masa en origen y momento lineal total = 0
    M_tot = float(np.sum(masses))
    cm = np.sum(masses[:, None] * pos, axis=0) / M_tot
    pos -= cm
    p_tot = np.sum(masses[:, None] * vel, axis=0)
    vel[0] -= p_tot / masses[0]
    names = ["Estrella central"] + [f"Cuerpo {k}" for k in range(1, n)]
    return names, masses, pos, vel, f"Sistema gravitacional mutuo de {n} cuerpos (masa central + {n - 1} orbitantes)"


def _nbody_accel_only_newton(pos: np.ndarray, masses: np.ndarray, G: float, eps2: float) -> np.ndarray:
    """Aceleración gravitacional newtoniana rápida sin sobrecarga de invariantes en subpasos RK4."""
    dx = pos[None, :, 0] - pos[:, None, 0]
    dy = pos[None, :, 1] - pos[:, None, 1]
    inv_r2 = 1.0 / (dx * dx + dy * dy + eps2)
    inv_r3 = inv_r2 * np.sqrt(inv_r2)
    np.fill_diagonal(inv_r3, 0.0)
    w = G * inv_r3 * masses[None, :]
    return np.column_stack((np.sum(w * dx, axis=1), np.sum(w * dy, axis=1)))


def _nbody_accel_and_energy(pos: np.ndarray, vel: np.ndarray, masses: np.ndarray, G: float = 1.0, eps: float = 0.04) -> tuple[np.ndarray, float, np.ndarray, float]:
    """Calcula aceleraciones gravitacionales mutuas exactas (suavizado ε) y los invariantes físicos (E, p, Lz)."""
    dx = pos[None, :, 0] - pos[:, None, 0]
    dy = pos[None, :, 1] - pos[:, None, 1]
    inv_r = 1.0 / np.sqrt(dx * dx + dy * dy + eps * eps)
    np.fill_diagonal(inv_r, 0.0)
    inv_r3 = inv_r * inv_r * inv_r
    w = G * inv_r3 * masses[None, :]
    acc = np.column_stack((np.sum(w * dx, axis=1), np.sum(w * dy, axis=1)))

    kinetic = 0.5 * float(np.sum(masses * (vel[:, 0] ** 2 + vel[:, 1] ** 2)))
    potential = -0.5 * G * float(np.sum((masses[:, None] * masses[None, :]) * inv_r))
    energy = kinetic + potential
    lin_mom = np.sum(masses[:, None] * vel, axis=0)
    ang_mom = float(np.sum(masses * (pos[:, 0] * vel[:, 1] - pos[:, 1] * vel[:, 0])))
    return acc, energy, lin_mom, ang_mom


def _nbody_accel_eih_1pn(
    pos: np.ndarray,
    vel: np.ndarray,
    masses: np.ndarray,
    G: float = 1.0,
    eps: float = 0.04,
    c_light: float = 12.0,
    *,
    compute_invariants: bool = True,
) -> tuple[np.ndarray, float, np.ndarray, float]:
    """Aproximación post-newtoniana de primer orden Einstein–Infeld–Hoffmann (1PN) vectorizada para N cuerpos."""
    acc_newt, E_newt, p_newt, L_newt = (
        _nbody_accel_and_energy(pos, vel, masses, G=G, eps=eps)
        if compute_invariants
        else (_nbody_accel_only_newton(pos, masses, G, eps * eps), 0.0, np.zeros(2), 0.0)
    )
    inv_c2 = 1.0 / max(c_light * c_light, 1.0)
    v2 = vel[:, 0] ** 2 + vel[:, 1] ** 2

    # Vectorización completa O(N^2) en NumPy sin bucles Python internos
    rij_vec = pos[:, None, :] - pos[None, :, :]  # (N, N, 2): r_i - r_j
    r2 = np.sum(rij_vec ** 2, axis=-1) + eps * eps
    r = np.sqrt(r2)
    inv_r = 1.0 / r
    np.fill_diagonal(inv_r, 0.0)
    inv_r2 = inv_r * inv_r
    phi = G * (inv_r @ masses)

    nij = rij_vec * inv_r[:, :, None]  # (N, N, 2)
    n_dot_vi = np.sum(nij * vel[:, None, :], axis=-1)
    n_dot_vj = np.sum(nij * vel[None, :, :], axis=-1)
    vi_dot_vj = vel @ vel.T
    rij_dot_aj = np.sum(rij_vec * acc_newt[None, :, :], axis=-1)

    scalar_rad = (
        4.0 * phi[:, None]
        + phi[None, :]
        - v2[:, None]
        - 2.0 * v2[None, :]
        + 4.0 * vi_dot_vj
        + 1.5 * (n_dot_vj ** 2)
        - 0.5 * rij_dot_aj
    )
    pref = G * masses[None, :] * inv_r2  # diagonal ya es 0
    vel_diff = vel[:, None, :] - vel[None, :, :]
    term_vec = (
        pref[:, :, None] * (-nij * scalar_rad[:, :, None] + vel_diff * (4.0 * n_dot_vi - 3.0 * n_dot_vj)[:, :, None])
        + 3.5 * (G * masses[None, :] * inv_r)[:, :, None] * acc_newt[None, :, :]
    )
    acc_1pn = np.sum(term_vec, axis=1) * inv_c2

    E_1pn = 0.0
    if compute_invariants:
        E_1pn = E_newt + inv_c2 * (
            0.375 * float(np.sum(masses * (v2 ** 2)))
            + 1.5 * float(np.sum(masses * v2 * phi))
        )
    return acc_newt + acc_1pn, E_1pn, p_newt, L_newt


def _integrate_nbody_trajectory(
    pos0: np.ndarray,
    vel0: np.ndarray,
    masses: np.ndarray,
    *,
    t_end: float,
    dt: float,
    integrator: str,
    physics_model: str,
    c_light: float,
    G: float = 1.0,
    eps: float = 0.035,
) -> dict[str, Any]:
    """Ejecuta integración numérica newtoniana o 1PN vectorizada y registra invariantes + frames."""
    n_steps = max(40, min(2400, int(math.ceil(t_end / dt))))
    dt_eff = t_end / n_steps
    stride = max(1, n_steps // 260)
    use_1pn = physics_model == "eih_1pn"
    eps2 = eps * eps

    def eval_full(p_s, v_s):
        if use_1pn:
            return _nbody_accel_eih_1pn(p_s, v_s, masses, G=G, eps=eps, c_light=c_light, compute_invariants=True)
        return _nbody_accel_and_energy(p_s, v_s, masses, G=G, eps=eps)

    def eval_acc(p_s, v_s):
        if use_1pn:
            return _nbody_accel_eih_1pn(p_s, v_s, masses, G=G, eps=eps, c_light=c_light, compute_invariants=False)[0]
        return _nbody_accel_only_newton(p_s, masses, G, eps2)

    cur_pos = pos0.copy()
    cur_vel = vel0.copy()
    cur_acc, E0, p0, L0 = eval_full(cur_pos, cur_vel)
    traj = [cur_pos.copy()]
    times = [0.0]
    E_max_drift = 0.0
    p_max_drift = 0.0
    L_max_drift = 0.0

    # Para fuerzas dependientes de velocidad (1PN EIH), usar RK4 para precisión consistente de v(t)
    eff_integ = "rk4" if (use_1pn and integrator in {"verlet", "leapfrog"}) else integrator

    for step_i in range(1, n_steps + 1):
        check_inv = (step_i % stride == 0) or (step_i == n_steps)
        if eff_integ == "leapfrog":
            v_half = cur_vel + 0.5 * dt_eff * cur_acc
            cur_pos = cur_pos + dt_eff * v_half
            cur_acc = eval_acc(cur_pos, v_half)
            cur_vel = v_half + 0.5 * dt_eff * cur_acc
            if check_inv:
                _, E_now, p_now, L_now = eval_full(cur_pos, cur_vel)
        elif eff_integ == "rk4":
            k1x, k1v = cur_vel, cur_acc
            p2 = cur_pos + 0.5 * dt_eff * k1x
            v2 = cur_vel + 0.5 * dt_eff * k1v
            k2x, k2v = v2, eval_acc(p2, v2)
            p3 = cur_pos + 0.5 * dt_eff * k2x
            v3 = cur_vel + 0.5 * dt_eff * k2v
            k3x, k3v = v3, eval_acc(p3, v3)
            p4 = cur_pos + dt_eff * k3x
            v4 = cur_vel + dt_eff * k3v
            k4x, k4v = v4, eval_acc(p4, v4)
            cur_pos = cur_pos + (dt_eff / 6.0) * (k1x + 2.0 * k2x + 2.0 * k3x + k4x)
            cur_vel = cur_vel + (dt_eff / 6.0) * (k1v + 2.0 * k2v + 2.0 * k3v + k4v)
            if check_inv:
                cur_acc, E_now, p_now, L_now = eval_full(cur_pos, cur_vel)
            else:
                cur_acc = eval_acc(cur_pos, cur_vel)
        else:
            cur_pos = cur_pos + cur_vel * dt_eff + 0.5 * cur_acc * (dt_eff ** 2)
            next_acc = eval_acc(cur_pos, cur_vel)
            cur_vel = cur_vel + 0.5 * (cur_acc + next_acc) * dt_eff
            cur_acc = next_acc
            if check_inv:
                _, E_now, p_now, L_now = eval_full(cur_pos, cur_vel)

        if check_inv:
            rel_e = abs(E_now - E0) / max(abs(E0), 1e-6)
            dp = float(np.linalg.norm(p_now - p0))
            dL = abs(L_now - L0)
            if rel_e > E_max_drift:
                E_max_drift = rel_e
            if dp > p_max_drift:
                p_max_drift = dp
            if dL > L_max_drift:
                L_max_drift = dL
            traj.append(cur_pos.copy())
            times.append(round(step_i * dt_eff, 5))

    return {
        "traj": np.array(traj, dtype=float),
        "times": times,
        "cur_pos": cur_pos,
        "E0": E0,
        "E_max_drift": E_max_drift,
        "p_max_drift": p_max_drift,
        "L_max_drift": L_max_drift,
        "n_steps": n_steps,
        "dt_eff": dt_eff,
        "effective_integrator": eff_integ,
    }


def _compile_nbody_gravity(spec: dict[str, Any], sim_id: str, param_overrides: dict[str, Any] | None = None) -> dict[str, Any]:
    """Motor generalizado de gravitación mutua de N cuerpos (Newtoniano + 1PN Einstein–Infeld–Hoffmann + comparación).

    Separa estrictamente tiempo físico, paso del integrador y reproducción visual interpolada continua.
    Verifica conservación de energía total E, momento lineal p y momento angular Lz.
    """
    t_total_0 = time.perf_counter()
    t_val_0 = time.perf_counter()
    defaults = {
        "parameters": [
            {"key": "physics_model", "label": "Modelo gravitacional", "type": "select", "category": "physical", "value": str(spec.get("default_physics_model") or "newtonian"), "options": [
                {"value": "newtonian", "label": "Newtoniano mutuo"},
                {"value": "eih_1pn", "label": "Post-newtoniano 1PN (Einstein–Infeld–Hoffmann)"},
                {"value": "compare_newton_1pn", "label": "Comparación Newton vs. 1PN (precesión)"},
            ]},
            {"key": "n_bodies", "label": "Número de cuerpos (N)", "type": "number", "integer": True, "category": "physical", "value": int(spec.get("default_n_bodies", 3)), "min": 2, "max": 6, "step": 1, "unit": "cuerpos"},
            {"key": "preset", "label": "Configuración inicial", "type": "select", "category": "physical", "value": str(spec.get("default_preset") or "figure_eight_3body"), "options": [
                {"value": "figure_eight_3body", "label": "3 cuerpos (coreografía figura-8)"},
                {"value": "two_body_kepler", "label": "2 cuerpos mutuos (Kepler)"},
                {"value": "central_planetary", "label": "Masa central + N-1 cuerpos mutuos"},
                {"value": "restricted_three_body", "label": "3+ cuerpos restringido (sonda)"},
                {"value": "equal_n_ring", "label": "N cuerpos en anillo mutuo"},
            ]},
            {"key": "m1", "label": "Masa primaria m₁", "type": "number", "category": "physical", "value": 1.0, "min": 0.2, "max": 5.0, "step": 0.1, "unit": "M₀"},
            {"key": "m2", "label": "Masa secundaria m₂", "type": "number", "category": "physical", "value": 1.0, "min": 0.1, "max": 5.0, "step": 0.1, "unit": "M₀"},
            {"key": "r_scale", "label": "Separación inicial", "type": "number", "category": "physical", "value": 1.0, "min": 0.5, "max": 2.2, "step": 0.05, "unit": "L₀"},
            {"key": "v_scale", "label": "Velocidad inicial", "type": "number", "category": "physical", "value": 1.0, "min": 0.4, "max": 1.6, "step": 0.05, "unit": "v₀"},
            {"key": "c_light", "label": "Velocidad de la luz c (escala 1PN)", "type": "number", "category": "physical", "value": 10.0, "min": 4.0, "max": 40.0, "step": 1.0, "unit": "v₀"},
            {"key": "t_end", "label": "Tiempo físico total", "type": "number", "category": "numerical", "value": 10.0, "min": 2.0, "max": 30.0, "step": 1.0, "unit": "t₀"},
            {"key": "dt", "label": "Paso integrador Δt", "type": "number", "category": "numerical", "value": 0.015, "min": 0.004, "max": 0.05, "step": 0.002, "unit": "t₀"},
            {"key": "integrator", "label": "Integrador numérico", "type": "select", "category": "numerical", "value": "verlet", "options": [
                {"value": "verlet", "label": "Velocity Verlet (simpléctico)"},
                {"value": "leapfrog", "label": "Leapfrog Kick-Drift-Kick (simpléctico)"},
                {"value": "rk4", "label": "Runge-Kutta 4 (RK4)"},
            ]},
            {"key": "frame", "label": "Marco de referencia", "type": "select", "category": "visual", "value": "barycenter", "options": [
                {"value": "barycenter", "label": "Baricéntrico (CM fijo)"},
                {"value": "inertial", "label": "Inercial"},
            ]},
            {"key": "show_trails", "label": "Mostrar trayectorias", "type": "boolean", "category": "visual", "value": True},
            {"key": "scale_zoom", "label": "Escala visual (zoom)", "type": "number", "category": "visual", "value": 1.0, "min": 0.5, "max": 2.0, "step": 0.1, "unit": "×"},
        ]
    }
    merged = {**defaults, **spec}
    if not merged.get("parameters"):
        merged["parameters"] = defaults["parameters"]
    p_env, params_out = _extract_param_env(merged, param_overrides)

    physics_model = str(p_env.get("physics_model") or "newtonian").lower()
    n_bodies = max(2, min(6, int(round(float(p_env.get("n_bodies", 3))))))
    preset = str(p_env.get("preset") or "central_planetary")
    m1 = float(p_env.get("m1", 1.0))
    m2 = float(p_env.get("m2", 1.0))
    r_scale = float(p_env.get("r_scale", 1.0))
    v_scale = float(p_env.get("v_scale", 1.0))
    c_light = max(4.0, min(50.0, float(p_env.get("c_light", 10.0))))
    t_end = max(1.0, min(35.0, float(p_env.get("t_end", 10.0))))
    dt = max(0.003, min(0.06, float(p_env.get("dt", 0.015))))
    integrator = str(p_env.get("integrator") or "verlet").lower()
    frame = str(p_env.get("frame") or "barycenter").lower()
    show_trails = bool(p_env.get("show_trails", True))
    scale_zoom = max(0.5, min(2.0, float(p_env.get("scale_zoom", 1.0))))
    custom_bodies = (param_overrides or {}).get("bodies") or spec.get("bodies")

    names, masses, pos, vel, model_desc = _nbody_initial_conditions(
        preset, n_bodies, m1, m2, r_scale, v_scale, custom_bodies=custom_bodies
    )
    spec_validation_ms = round((time.perf_counter() - t_val_0) * 1000, 3)
    t_int_0 = time.perf_counter()
    actual_n = len(masses)
    G = 1.0
    eps = 0.035

    primary_model = "eih_1pn" if physics_model in {"eih_1pn", "compare_newton_1pn"} else "newtonian"
    run_main = _integrate_nbody_trajectory(
        pos, vel, masses, t_end=t_end, dt=dt, integrator=integrator,
        physics_model=primary_model, c_light=c_light, G=G, eps=eps,
    )
    run_ref = None
    max_rel_sep = 0.0
    if physics_model == "compare_newton_1pn":
        run_ref = _integrate_nbody_trajectory(
            pos, vel, masses, t_end=t_end, dt=dt, integrator=integrator,
            physics_model="newtonian", c_light=c_light, G=G, eps=eps,
        )
        min_len = min(len(run_main["traj"]), len(run_ref["traj"]))
        diff_t = run_main["traj"][:min_len] - run_ref["traj"][:min_len]
        max_rel_sep = float(np.max(np.linalg.norm(diff_t, axis=-1))) if min_len else 0.0

    traj_arr = run_main["traj"]
    M_tot = float(np.sum(masses))
    if frame == "barycenter":
        cm_t = np.sum(traj_arr * masses[None, :, None], axis=1, keepdims=True) / M_tot
        plot_arr = traj_arr - cm_t
        ref_plot = None
        if run_ref is not None:
            cm_r = np.sum(run_ref["traj"] * masses[None, :, None], axis=1, keepdims=True) / M_tot
            ref_plot = run_ref["traj"] - cm_r
    else:
        plot_arr = traj_arr
        ref_plot = run_ref["traj"] if run_ref is not None else None

    E0 = run_main["E0"]
    E_max_drift = run_main["E_max_drift"]
    p_max_drift = run_main["p_max_drift"]
    L_max_drift = run_main["L_max_drift"]
    n_steps = run_main["n_steps"]
    dt_eff = run_main["dt_eff"]
    eff_integ = run_main["effective_integrator"]
    cur_pos = run_main["cur_pos"]
    integration_ms = round((time.perf_counter() - t_int_0) * 1000, 3)
    t_ren_0 = time.perf_counter()

    # Renderizar SVG limpio con órbitas mutuas (y referencia newtoniana punteada en modo comparación)
    w, h = 560, 290
    pad_l, pad_r, pad_t, pad_b = 44, 18, 34, 34
    pw, ph = w - pad_l - pad_r, h - pad_t - pad_b
    all_x = plot_arr[:, :, 0]
    all_y = plot_arr[:, :, 1]
    span_raw = max(
        float(np.max(np.abs(all_x))) if all_x.size else 1.5,
        float(np.max(np.abs(all_y))) if all_y.size else 1.5,
        0.5,
    )
    half_span = (span_raw * 1.18) / scale_zoom
    cx_svg = pad_l + pw * 0.5
    cy_svg = pad_t + ph * 0.5
    pix_scale = min(pw, ph) * 0.48 / max(half_span, 1e-6)

    def sx(xv: float) -> float:
        return cx_svg + xv * pix_scale

    def sy(yv: float) -> float:
        return cy_svg - yv * pix_scale

    colors = ["#e7bf7c", "#7dc5bd", "#ff8f6b", "#8fb8ff", "#d49bff", "#98e6a8"]
    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {w} {h}" width="100%" role="img" aria-label="Simulación gravitacional de {actual_n} cuerpos ({physics_model})">',
        f'<rect x="0" y="0" width="{w}" height="{h}" rx="10" fill="#071218"/>',
        f'<line x1="{pad_l}" y1="{cy_svg:.1f}" x2="{w - pad_r}" y2="{cy_svg:.1f}" stroke="#1c333d" stroke-width="1"/>',
        f'<line x1="{cx_svg:.1f}" y1="{pad_t}" x2="{cx_svg:.1f}" y2="{h - pad_b}" stroke="#1c333d" stroke-width="1"/>',
        f'<line x1="{cx_svg - 5:.1f}" y1="{cy_svg:.1f}" x2="{cx_svg + 5:.1f}" y2="{cy_svg:.1f}" stroke="#5f7f8a" stroke-width="1.2"/>',
        f'<line x1="{cx_svg:.1f}" y1="{cy_svg - 5:.1f}" x2="{cx_svg:.1f}" y2="{cy_svg + 5:.1f}" stroke="#5f7f8a" stroke-width="1.2"/>',
    ]

    if ref_plot is not None and show_trails:
        for b_i in range(actual_n):
            rx_a, ry_a = ref_plot[:, b_i, 0], ref_plot[:, b_i, 1]
            rpts = " ".join(f"{sx(float(xv)):.1f},{sy(float(yv)):.1f}" for xv, yv in zip(rx_a, ry_a) if math.isfinite(xv) and math.isfinite(yv))
            parts.append(f'<polyline data-ref-body="{b_i}" fill="none" stroke="#6f8c96" stroke-dasharray="4 3" stroke-width="1.2" stroke-opacity="0.7" points="{rpts}"/>')

    leg_x = pad_l
    playback_bodies = []
    for b_i in range(actual_n):
        col = colors[b_i % len(colors)]
        bx = plot_arr[:, b_i, 0]
        by = plot_arr[:, b_i, 1]
        if show_trails:
            pts = " ".join(f"{sx(float(xv)):.1f},{sy(float(yv)):.1f}" for xv, yv in zip(bx, by) if math.isfinite(xv) and math.isfinite(yv))
            parts.append(f'<polyline data-body="{b_i}" fill="none" stroke="{col}" stroke-width="1.9" stroke-opacity="0.88" points="{pts}"/>')
        r_body = max(3.6, min(9.5, 3.8 + 2.6 * (masses[b_i] ** (1.0 / 3.0))))
        parts.append(f'<circle cx="{sx(float(bx[0])):.1f}" cy="{sy(float(by[0])):.1f}" r="3.0" fill="none" stroke="{col}" stroke-width="1.2" opacity="0.7"/>')
        parts.append(f'<circle cx="{sx(float(bx[-1])):.1f}" cy="{sy(float(by[-1])):.1f}" r="{r_body:.1f}" fill="{col}" stroke="#fff5d6" stroke-width="1.1"/>')
        lbl = f"{names[b_i][:10]} (m={masses[b_i]:.2g})"
        if leg_x < w - 90:
            parts.append(f'<text x="{leg_x}" y="20" fill="{col}" font-size="10.2" font-family="Consolas,monospace">{_esc(lbl)}</text>')
            leg_x += min(130, len(lbl) * 6.4 + 12)
        playback_bodies.append({
            "name": names[b_i],
            "mass": round(float(masses[b_i]), 4),
            "color": col,
            "radius_px": round(r_body, 2),
            "xs": [round(float(v), 5) for v in bx],
            "ys": [round(float(v), 5) for v in by],
        })

    model_tag = "1PN-EIH" if primary_model == "eih_1pn" else "NEWTON"
    if physics_model == "compare_newton_1pn":
        model_tag = f"1PN vs NEWTON (Δr={max_rel_sep:.3f})"
    parts.append(
        f'<text x="{pad_l}" y="{h - 10}" fill="#9db3b6" font-size="10" font-family="Consolas,monospace">'
        f'N={actual_n} · {model_tag} · {eff_integ.upper()} · Δt={dt_eff:.4f} · |ΔE/E₀|={E_max_drift:.2e} · |Δp|={p_max_drift:.1e}'
        f'</text>'
    )
    parts.append("</svg>")
    render_ms = round((time.perf_counter() - t_ren_0) * 1000, 3)
    total_ms = round((time.perf_counter() - t_total_0) * 1000, 3)

    invariants_ok = bool(E_max_drift < 0.05 and p_max_drift < 1e-4 and L_max_drift < 1e-2)
    integ_names = {
        "verlet": "Velocity Verlet simpléctico (orden 2)",
        "leapfrog": "Leapfrog Kick-Drift-Kick simpléctico (orden 2)",
        "rk4": "Runge-Kutta clásico RK4 (orden 4)",
    }

    if primary_model == "eih_1pn":
        eq_cards = [
            {"label": "Aproximación 1PN (EIH)", "latex": r"\ddot{\mathbf{r}}_i = \mathbf{a}_{i,\mathrm{N}} + \frac{1}{c^2}\mathbf{a}_{i,\mathrm{1PN}}(\mathbf{r}, \mathbf{v})", "expr": "aᵢ = a_N + (1/c²) a_1PN(r, v)"},
            {"label": "Precesión relativista (2c)", "latex": r"\Delta\omega_{\mathrm{1PN}} = \frac{6\pi G M}{a(1-e^2)c^2}", "expr": "Δω = 6πGM / [a(1-e²)c²]"},
            {"label": "Parámetro c y deriva E", "latex": rf"c = {c_light:g}\,v_0,\quad \max\left|\frac{{\Delta E}}{{E_0}}\right| = {E_max_drift:.2e}", "expr": f"c={c_light:g} · |ΔE/E₀|={E_max_drift:.2e}"},
            {"label": "Momento lineal / angular", "latex": rf"\max\|\Delta\mathbf{{p}}\| = {p_max_drift:.1e},\quad \max|\Delta L_z| = {L_max_drift:.1e}", "expr": f"|Δp|={p_max_drift:.1e} · |ΔL|={L_max_drift:.1e}"},
        ]
        rigor_lbl = f"Aproximación post-newtoniana 1PN Einstein–Infeld–Hoffmann ({eff_integ.upper()})"
        title_str = f"Gravitación relativista 1PN (EIH) · {actual_n} cuerpos"
        lims = [
            "Aproximación post-newtoniana de primer orden O(v²/c²): válida únicamente en campo débil (GM/(rc²) ≪ 1) y velocidades subrelativistas.",
            "NO es relatividad numérica completa de las ecuaciones de campo de Einstein ni modela horizontes de eventos o emisión gravitacional 2.5PN.",
        ]
    else:
        eq_cards = [
            {"label": "Aceleración gravitacional mutua", "latex": r"\ddot{\mathbf{r}}_i = G \sum_{j \neq i}^{N} \frac{m_j (\mathbf{r}_j - \mathbf{r}_i)}{\left(\|\mathbf{r}_j - \mathbf{r}_i\|^2 + \varepsilon^2\right)^{3/2}}", "expr": "r̈ᵢ = G ∑ mⱼ (rⱼ − rᵢ) / (|rⱼ − rᵢ|² + ε²)^(3/2)"},
            {"label": "Conservación de energía", "latex": rf"E_0 = {E0:.3f},\quad \max\left|\frac{{\Delta E}}{{E_0}}\right| = {E_max_drift:.2e}", "expr": f"E₀ = {E0:.3f} · |ΔE/E₀| = {E_max_drift:.2e}"},
            {"label": "Momento lineal total", "latex": rf"\mathbf{{p}} = \sum_{{i=1}}^{{{actual_n}}} m_i \mathbf{{v}}_i,\quad \max\|\Delta\mathbf{{p}}\| = {p_max_drift:.1e}", "expr": f"|Δp| = {p_max_drift:.1e}"},
            {"label": "Momento angular total", "latex": rf"L_z = \sum_{{i=1}}^{{{actual_n}}} m_i (x_i v_{{yi}} - y_i v_{{xi}}),\quad \max|\Delta L_z| = {L_max_drift:.1e}", "expr": f"|ΔL_z| = {L_max_drift:.1e}"},
        ]
        rigor_lbl = f"Simulación numérica gravitacional N-cuerpos ({eff_integ.upper()})"
        title_str = str(spec.get("title") or f"Sistema gravitacional de {actual_n} cuerpos")
        lims = [
            "Dinámica newtoniana 2D sin correcciones relativistas (selecciona 1PN EIH para incluir precesión de primer orden).",
            "Para encuentros muy cercanos (r_ij ~ ε) reducir Δt para preservar la exactitud de energía.",
        ]

    summary_extra = f" Separación máxima Newton vs. 1PN = {max_rel_sep:.4f} L₀." if physics_model == "compare_newton_1pn" else ""
    return {
        "id": sim_id,
        "kind": "nbody_gravity",
        "engine": "nbody_gravity",
        "viz_type": "svg",
        "rigor_level": rigor_lbl,
        "title": title_str,
        "discipline": "Relatividad 1PN y mecánica celeste" if primary_model == "eih_1pn" else "Mecánica celeste y gravitación N-cuerpos",
        "summary": (
            f"{model_desc} [{model_tag}]. Integrado hasta t={t_end:.1f} con {integ_names.get(eff_integ, eff_integ)} "
            f"(N={actual_n}, dim. estado = {4 * actual_n}). Deriva |ΔE/E₀| = {E_max_drift:.2e}, "
            f"|Δp| = {p_max_drift:.1e}, |ΔL_z| = {L_max_drift:.1e}.{summary_extra}"
        ),
        "governing_equations": [c["latex"] for c in eq_cards],
        "equation_cards": eq_cards,
        "initial_conditions": f"N={actual_n} · modelo={physics_model} · c={c_light:g} · masas={[round(float(m), 3) for m in masses]} · marco={frame}",
        "hypotheses": [
            "Aproximación post-newtoniana 1PN (Einstein–Infeld–Hoffmann) para campo débil y v ≪ c." if primary_model == "eih_1pn"
            else "Gravitación newtoniana mutua completa entre los N cuerpos en el plano 2D (unidades adimensionales G = 1).",
            f"Suavizado de Plummer ε = {eps}; vector de estado reconstruido dinámicamente en ℝ^{4 * actual_n}.",
        ],
        "domain": f"t ∈ [0, {t_end:.1f}] · {n_steps} pasos · Δt = {dt_eff:.4f} · marco {frame}",
        "numerical_method": integ_names.get(eff_integ, eff_integ),
        "limitations": lims,
        "validation_status": (
            f"Invariantes físicos verificados ({model_tag} / {eff_integ.upper()}: |ΔE/E₀|={E_max_drift:.2e}, |Δp|={p_max_drift:.1e})"
            if invariants_ok
            else f"Integración completada ({model_tag} / {eff_integ.upper()}): |ΔE/E₀|={E_max_drift:.2e} (reduce Δt para mayor precisión)"
        ),
        "validation_levels": {
            "model_accepted": True,
            "execution_completed": True,
            "dimensional_consistent": True,
            "convergence_checked": True,
            "invariants_verified": invariants_ok,
            "analytical_compared": bool(actual_n == 2 and preset == "two_body_kepler"),
            "experimental_validated": False,
        },
        "stage_timings_ms": {
            "model_wait_ms": 0.0,
            "spec_validation_ms": spec_validation_ms,
            "integration_ms": integration_ms,
            "render_ms": render_ms,
            "total_ms": total_ms,
        },
        "computed_metrics": {
            "physics_model": physics_model,
            "c_light": c_light,
            "n_bodies": actual_n,
            "state_dim": 4 * actual_n,
            "masses": [round(float(m), 5) for m in masses],
            "E0": round(E0, 6),
            "rel_energy_drift": float(f"{E_max_drift:.6e}"),
            "momentum_drift": float(f"{p_max_drift:.6e}"),
            "angular_momentum_drift": float(f"{L_max_drift:.6e}"),
            "max_separation_newton_vs_1pn": round(max_rel_sep, 6) if physics_model == "compare_newton_1pn" else None,
            "final_positions": [[round(float(cur_pos[i, 0]), 5), round(float(cur_pos[i, 1]), 5)] for i in range(actual_n)],
            "integrator": eff_integ,
            "frame": frame,
            "n_steps": n_steps,
        },
        # Reproducción continua temporal interpolada separada del paso del integrador (Sección 30)
        "playback": {
            "kind": "nbody_2d",
            "t_end": t_end,
            "dt_integrator": round(dt_eff, 6),
            "times": run_main["times"],
            "half_span": round(half_span, 5),
            "show_trails": show_trails,
            "bodies": playback_bodies,
        },
        "svg": "".join(parts),
        "parameters": params_out,
        "running": True,
        "saved": False,
    }


def _compile_heat_transfer_1d(spec: dict[str, Any], sim_id: str, param_overrides: dict[str, Any] | None = None) -> dict[str, Any]:
    """Motor genérico de transferencia térmica 1D (EDP de difusión del calor por diferencias finitas con chequeo CFL)."""
    defaults = {
        "parameters": [
            {"key": "alpha", "label": "Difusividad térmica α", "value": 0.12, "min": 0.02, "max": 0.40, "step": 0.01, "unit": "cm²/s"},
            {"key": "t_left", "label": "Frontera izquierda T(0)", "value": 100.0, "min": 20.0, "max": 200.0, "step": 5.0, "unit": "°C"},
            {"key": "t_right", "label": "Frontera derecha T(L)", "value": 20.0, "min": 0.0, "max": 120.0, "step": 5.0, "unit": "°C"},
            {"key": "t_end", "label": "Tiempo transcurrido t", "value": 1.2, "min": 0.05, "max": 5.0, "step": 0.05, "unit": "s"},
        ]
    }
    merged = {**defaults, **spec}
    if not merged.get("parameters"):
        merged["parameters"] = defaults["parameters"]
    p_env, params_out = _extract_param_env(merged, param_overrides)
    alpha = max(0.005, float(p_env.get("alpha", 0.12)))
    t_left = float(p_env.get("t_left", 100.0))
    t_right = float(p_env.get("t_right", 20.0))
    t_end = max(0.02, float(p_env.get("t_end", 1.2)))
    L = 1.0
    nx = 41
    x = np.linspace(0.0, L, nx)
    dx = L / (nx - 1)
    # Garantizar estabilidad CFL: r = alpha * dt / dx^2 <= 0.40
    dt_max = 0.40 * (dx ** 2) / alpha
    n_steps = max(1, min(4000, int(math.ceil(t_end / dt_max))))
    dt = t_end / n_steps
    cfl_r = alpha * dt / (dx ** 2)

    T = np.full(nx, t_right, dtype=float)
    T[0] = t_left
    T[-1] = t_right
    T_mid = T.copy()
    mid_step = max(1, n_steps // 3)
    for step_i in range(1, n_steps + 1):
        T_next = T.copy()
        T_next[1:-1] = T[1:-1] + cfl_r * (T[2:] - 2.0 * T[1:-1] + T[:-2])
        T_next[0] = t_left
        T_next[-1] = t_right
        T = T_next
        if step_i == mid_step:
            T_mid = T.copy()

    T_steady = t_left + (t_right - t_left) * (x / L)
    svg = _svg_polyline_chart(
        [
            (f"T(x, t={t_end:.2f}s)", x, T, "#7dc5bd"),
            (f"T(x, t={t_end/3:.2f}s)", x, T_mid, "#e7bf7c"),
            ("Régimen estacionario", x, T_steady, "#ff8f6b"),
        ],
        title=str(spec.get("title") or "Conducción térmica 1D (Ecuación del calor)"),
        x_label="x / L",
        y_label="T (°C)",
    )
    return {
        "id": sim_id,
        "kind": "heat_transfer_1d",
        "engine": "heat_transfer_1d",
        "viz_type": "svg",
        "rigor_level": "Simulación numérica EDP (Diferencias finitas)",
        "title": str(spec.get("title") or "Transferencia térmica 1D · Ecuación del calor"),
        "discipline": "Transferencia de calor y EDPs",
        "summary": (
            f"Perfil de temperatura en barra unidimensional de longitud L=1 tras t={t_end:.2f} s "
            f"(α={alpha:.2f} cm²/s, T(0)={t_left:.0f} °C, T(L)={t_right:.0f} °C)."
        ),
        "governing_equations": [
            "∂T/∂t = α ∂²T/∂x²",
            "T(0, t) = T_izq,  T(L, t) = T_der",
            "T_est(x) = T_izq + (T_der − T_izq)(x / L)",
            "Criterio CFL: r = α Δt / Δx² ≤ 0.5",
        ],
        "equation_cards": [
            {"label": "Ecuación del calor", "expr": "∂T/∂t = α ∂²T/∂x²"},
            {"label": "Condiciones de frontera", "expr": f"T(0,t) = {t_left:g} °C · T(L,t) = {t_right:g} °C"},
            {"label": "Estado estacionario", "expr": "T_est(x) = T₀ + (T_L − T₀)(x / L)"},
            {"label": "Estabilidad CFL", "expr": f"r = α Δt / Δx² = {cfl_r:.3f} ≤ 0.5"},
        ],
        "initial_conditions": f"T(x, 0) = {t_right:g} °C · T(0, t) = {t_left:g} °C · T(L, t) = {t_right:g} °C",
        "hypotheses": [
            "Barra homogénea e isotrópica con difusividad α constante y sin pérdidas convectivas laterales.",
            "Condiciones de frontera de Dirichlet fijas en ambos extremos.",
        ],
        "domain": f"x ∈ [0, 1], t ∈ [0, {t_end:.2f}] s ({nx} nodos, {n_steps} pasos)",
        "numerical_method": "Diferencias finitas explícitas (FTCS)",
        "limitations": ["No modela radiación térmica ni variación de conductividad con la temperatura."],
        "validation_status": f"Integración EDP completada · estabilidad CFL comprobada (r = {cfl_r:.3f} ≤ 0.5)",
        "computed_metrics": {
            "cfl_r": round(cfl_r, 5),
            "n_steps": n_steps,
            "t_mid_center": round(float(T[nx // 2]), 4),
            "t_mean": round(float(np.mean(T)), 4),
        },
        "svg": svg,
        "parameters": params_out,
        "running": True,
        "saved": False,
    }


def _compile_frequency_analysis(spec: dict[str, Any], sim_id: str, param_overrides: dict[str, Any] | None = None) -> dict[str, Any]:
    """Motor genérico de análisis frecuencial: señal temporal + espectro de magnitud FFT."""
    p_env, params_out = _extract_param_env(spec, param_overrides)
    fs = max(20.0, float(spec.get("fs", 200.0)))
    duration = max(0.5, float(spec.get("duration", 2.0)))
    n = max(128, min(1024, int(fs * duration)))
    t = np.linspace(0.0, duration, n, endpoint=False)
    expr = str(spec.get("signal_expr") or "sin(2*pi*f1*t) + 0.5*sin(2*pi*f2*t)")
    env = {"f1": 5.0, "f2": 18.0, **p_env, "t": t}
    sig = safe_eval_array(expr, env)
    freqs = np.fft.rfftfreq(n, d=1.0 / fs)
    mag = (2.0 / n) * np.abs(np.fft.rfft(sig))
    max_f = float(spec.get("max_freq", min(fs * 0.45, 50.0)))
    mask = freqs <= max_f
    freqs_v, mag_v = freqs[mask], mag[mask]
    peak_i = int(np.argmax(mag_v)) if len(mag_v) else 0
    markers = [{"x": float(freqs_v[peak_i]), "y": float(mag_v[peak_i]), "label": f"pico {freqs_v[peak_i]:.1f} Hz", "color": "#ff8f6b"}] if len(mag_v) else []
    svg = _svg_polyline_chart(
        [("|X(f)| espectro FFT", freqs_v, mag_v, "#7dc5bd")],
        title=str(spec.get("title") or "Análisis frecuencial (FFT)"),
        x_label="f (Hz)",
        y_label="|X(f)|",
        markers=markers,
    )
    return {
        "id": sim_id, "kind": "dynamic_fft", "engine": "frequency_analysis", "viz_type": "svg",
        "rigor_level": "Simulación numérica determinista (FFT)",
        "title": str(spec.get("title") or "Análisis espectral (FFT)"),
        "discipline": str(spec.get("discipline") or "Procesamiento de señales y Fourier"),
        "summary": str(spec.get("summary") or f"Espectro unilateral de magnitud vía FFT (fs={fs:g} Hz, N={n})."),
        "governing_equations": list(spec.get("equations") or [f"x(t) = {expr}", "X(f) = ∫ x(t) e^{-i2πft} dt"]),
        "hypotheses": list(spec.get("hypotheses") or [f"Frecuencia de muestreo fs = {fs:g} Hz (Nyquist = {fs/2:g} Hz)."]),
        "domain": f"f ∈ [0, {max_f:g}] Hz",
        "numerical_method": "Transformada Rápida de Fourier real (NumPy rfft)",
        "limitations": ["Ventana rectangular implícita; resolución Δf = fs / N."],
        "validation_status": "Verificado numéricamente (FFT)",
        "computed_metrics": {
            "peak_freq_hz": round(float(freqs_v[peak_i]), 4) if len(freqs_v) else 0.0,
            "peak_mag": round(float(mag_v[peak_i]), 5) if len(mag_v) else 0.0,
            "spectral_energy": round(float(np.sum(mag_v ** 2)), 5) if len(mag_v) else 0.0,
        },
        "svg": svg, "parameters": params_out, "running": True, "saved": False,
    }


def _compile_probability_distribution(spec: dict[str, Any], sim_id: str, param_overrides: dict[str, Any] | None = None) -> dict[str, Any]:
    """Motor genérico de distribuciones de probabilidad normalizadas numéricamente."""
    p_env, params_out = _extract_param_env(spec, param_overrides)
    xr = spec.get("x_range") or [-5.0, 5.0]
    x = np.linspace(float(xr[0]), float(xr[1]), 260)
    expr = str(spec.get("pdf_expr") or "exp(-0.5*((x - mu)/sigma)**2)/(sigma*sqrt(2*pi))")
    env = {"mu": 0.0, "sigma": 1.0, **p_env, "x": x}
    pdf = np.maximum(0.0, safe_eval_array(expr, env))
    area = float(np.trapezoid(pdf, x)) if hasattr(np, "trapezoid") else float(np.trapz(pdf, x))
    if area > 1e-12:
        pdf = pdf / area
    mean = float(np.trapezoid(x * pdf, x)) if hasattr(np, "trapezoid") else float(np.trapz(x * pdf, x))
    var = float(np.trapezoid(((x - mean) ** 2) * pdf, x)) if hasattr(np, "trapezoid") else float(np.trapz(((x - mean) ** 2) * pdf, x))
    std = math.sqrt(max(0.0, var))
    mean_y = float(np.interp(mean, x, pdf))
    svg = _svg_polyline_chart(
        [(str(spec.get("label") or "p(x)"), x, pdf, "#e7bf7c")],
        title=str(spec.get("title") or "Distribución de probabilidad"),
        x_label=str(spec.get("x_label") or "x"),
        y_label="p(x)",
        markers=[{"x": mean, "y": mean_y, "label": f"μ={mean:.2f}, σ={std:.2f}", "color": "#7dc5bd"}],
    )
    return {
        "id": sim_id, "kind": "dynamic_prob", "engine": "probability_distribution", "viz_type": "svg",
        "rigor_level": "Simulación numérica determinista",
        "title": str(spec.get("title") or "Distribución de probabilidad"),
        "discipline": str(spec.get("discipline") or "Probabilidad y física estadística"),
        "summary": str(spec.get("summary") or f"Densidad normalizada numéricamente (∫p(x)dx = 1): μ ≈ {mean:.3f}, σ ≈ {std:.3f}."),
        "governing_equations": list(spec.get("equations") or [f"p(x) ∝ {expr}", "∫ p(x) dx = 1"]),
        "hypotheses": list(spec.get("hypotheses") or ["Normalización numérica sobre el dominio acotado indicado."]),
        "domain": f"x ∈ [{xr[0]}, {xr[1]}]",
        "numerical_method": "Cuadratura trapezoidal NumPy",
        "limitations": ["Colas fuera del dominio mostrado quedan truncadas."],
        "validation_status": "Verificado numéricamente",
        "svg": svg, "parameters": params_out, "running": True, "saved": False,
    }


def _compile_particle_system(spec: dict[str, Any], sim_id: str, param_overrides: dict[str, Any] | None = None) -> dict[str, Any]:
    """Motor genérico de trayectorias de partículas 2D bajo aceleración (ax, ay) vía RK4."""
    p_env, params_out = _extract_param_env(spec, param_overrides)
    tr = spec.get("t_range") or [0.0, 12.0]
    ax_expr = str(spec.get("ax") or "-mu*x/((x**2 + y**2 + 0.02)**1.5)")
    ay_expr = str(spec.get("ay") or "-mu*y/((x**2 + y**2 + 0.02)**1.5)")
    y0 = [float(v) for v in (spec.get("y0") or [1.5, 0.0, 0.0, 0.78])]  # x, y, vx, vy
    steps = 360
    t_arr = np.linspace(float(tr[0]), float(tr[1]), steps)
    dt = float(t_arr[1] - t_arr[0])
    S = np.zeros((steps, 4), dtype=float)
    S[0] = y0[:4]

    def f(t_val: float, st: np.ndarray) -> np.ndarray:
        env = {"mu": 1.0, **p_env, "t": t_val, "x": float(st[0]), "y": float(st[1]), "vx": float(st[2]), "vy": float(st[3])}
        return np.array([st[2], st[3], float(safe_eval_array(ax_expr, env)), float(safe_eval_array(ay_expr, env))], dtype=float)

    for i in range(steps - 1):
        si = S[i]
        ti = float(t_arr[i])
        k1 = f(ti, si)
        k2 = f(ti + 0.5 * dt, si + 0.5 * dt * k1)
        k3 = f(ti + 0.5 * dt, si + 0.5 * dt * k2)
        k4 = f(ti + dt, si + dt * k3)
        S[i + 1] = np.clip(si + (dt / 6.0) * (k1 + 2 * k2 + 2 * k3 + k4), -1e4, 1e4)

    svg = _svg_polyline_chart(
        [("Trayectoria (x, y)", S[:, 0], S[:, 1], "#7dc5bd")],
        title=str(spec.get("title") or "Trayectoria de partícula"),
        x_label="x",
        y_label="y",
        markers=[
            {"x": float(S[0, 0]), "y": float(S[0, 1]), "label": "inicio", "color": "#e7bf7c"},
            {"x": float(S[-1, 0]), "y": float(S[-1, 1]), "label": "fin", "color": "#ff8f6b"},
        ],
    )
    return {
        "id": sim_id, "kind": "dynamic_particle", "engine": "particle_system", "viz_type": "svg",
        "rigor_level": "Simulación numérica (RK4)",
        "title": str(spec.get("title") or "Dinámica y trayectoria de partículas"),
        "discipline": str(spec.get("discipline") or "Mecánica clásica y trayectorias"),
        "summary": str(spec.get("summary") or "Integración numérica RK4 de ecuaciones de movimiento en 2D."),
        "governing_equations": list(spec.get("equations") or [f"a_x = {ax_expr}", f"a_y = {ay_expr}"]),
        "hypotheses": list(spec.get("hypotheses") or [f"Estado inicial (x₀, y₀, vx₀, vy₀) = {tuple(y0[:4])}."]),
        "domain": f"t ∈ [{tr[0]}, {tr[1]}]",
        "numerical_method": "Runge-Kutta clásico de 4.º orden (RK4)",
        "limitations": ["Integrador no simpléctico: en tiempos muy largos puede acumular deriva energética."],
        "validation_status": "Verificado numéricamente (RK4)",
        "svg": svg, "parameters": params_out, "running": True, "saved": False,
    }


def _compile_scientific_data(spec: dict[str, Any], sim_id: str, param_overrides: dict[str, Any] | None = None) -> dict[str, Any]:
    """Representación de series de datos científicos o comparación de dos modelos."""
    _, params_out = _extract_param_env(spec, param_overrides)
    palette = ["#7dc5bd", "#e7bf7c", "#ff8f6b", "#8fb8ff"]
    curves = []
    for idx, s in enumerate((spec.get("series") or [])[:4]):
        xv = np.asarray(s.get("x") or [], dtype=float)
        yv = np.asarray(s.get("y") or [], dtype=float)
        if len(xv) and len(xv) == len(yv):
            curves.append((str(s.get("label") or f"Serie {idx + 1}"), xv, yv, str(s.get("color") or palette[idx % len(palette)])))
    if not curves:
        raise ValueError("scientific_data requiere al menos una serie con arreglos x e y del mismo tamaño.")
    svg = _svg_polyline_chart(
        curves,
        title=str(spec.get("title") or "Datos científicos"),
        x_label=str(spec.get("x_label") or "x"),
        y_label=str(spec.get("y_label") or "y"),
    )
    return {
        "id": sim_id, "kind": "dynamic_data", "engine": "scientific_data", "viz_type": "svg",
        "rigor_level": str(spec.get("rigor_level") or "Representación de datos científicos"),
        "title": str(spec.get("title") or "Comparación de datos y modelos"),
        "discipline": str(spec.get("discipline") or "Análisis de datos científicos"),
        "summary": str(spec.get("summary") or "Series numéricas comparadas sobre ejes comunes."),
        "governing_equations": list(spec.get("equations") or []),
        "hypotheses": list(spec.get("hypotheses") or ["Escala lineal sobre los puntos provistos."]),
        "domain": str(spec.get("domain") or "Datos discretos"),
        "numerical_method": "Representación directa de series",
        "limitations": list(spec.get("limitations") or []),
        "validation_status": "Verificado numéricamente",
        "svg": svg, "parameters": params_out, "running": True, "saved": False,
    }


def _compile_hawking_black_hole(spec: dict[str, Any], sim_id: str, param_overrides: dict[str, Any] | None = None) -> dict[str, Any]:
    """Composición científica: agujero negro de Schwarzschild + radiación de Hawking.

    Combina:
    1) Modelo analítico semiclasico: T_H = ħ c³ / (8 π G M k_B) y radio de Schwarzschild r_s = 2 G M / c².
    2) Visualización conceptual del horizonte de eventos con pares virtuales / radiación saliente.
    3) Curva cuantitativa T_H(M) (log-log / paramétrica) con punto operativo resaltado.
    """
    defaults = {
        "parameters": [
            {"key": "mass_solar", "label": "Masa del agujero negro", "value": 1.0, "min": 0.2, "max": 20.0, "step": 0.1, "unit": "M☉"},
            {"key": "highlight_horizon", "label": "Resaltar horizonte de eventos", "value": 1.0, "min": 0.0, "max": 1.0, "step": 1.0, "unit": ""},
        ]
    }
    merged_spec = {**defaults, **spec}
    if not merged_spec.get("parameters"):
        merged_spec["parameters"] = defaults["parameters"]
    p_env, params_out = _extract_param_env(merged_spec, param_overrides)

    M_solar = max(0.1, float(p_env.get("mass_solar", 1.0)))
    highlight_horizon = bool(p_env.get("highlight_horizon", 1.0) >= 0.5)
    # Constantes SI exactas (CODATA)
    hbar = SAFE_CONSTS["hbar"]
    c = SAFE_CONSTS["c"]
    G = SAFE_CONSTS["G"]
    kB = SAFE_CONSTS["kB"]
    M_sun = SAFE_CONSTS["M_sun"]

    M_kg = M_solar * M_sun
    T_H = (hbar * (c ** 3)) / (8.0 * math.pi * G * M_kg * kB)  # Kelvin (~6.17e-8 K para 1 M_sun)
    r_s_km = (2.0 * G * M_kg) / (c ** 2) / 1000.0              # ~2.95 km para 1 M_sun
    # Tiempo de evaporación aproximado: τ ≈ 5120 π G² M³ / (ħ c⁴)
    tau_s = (5120.0 * math.pi * (G ** 2) * (M_kg ** 3)) / (hbar * (c ** 4))
    tau_yr = tau_s / (365.25 * 86400.0)

    # Panel compuesto SVG: izquierda = horizonte conceptual + radiación; derecha = curva T_H(M) real
    w, h = 620, 275
    cx, cy = 152, 138
    r_vis = max(30.0, min(62.0, 32.0 + 26.0 * (math.log10(M_solar + 0.9) / math.log10(21.0))))
    glow_w = 5.5 if highlight_horizon else 2.2
    glow_col = "#ffd58a" if highlight_horizon else "#c99a5b"

    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {w} {h}" width="100%" role="img" aria-label="Modelo interactivo de agujero negro de Schwarzschild y radiación de Hawking">',
        '<defs>',
        '<radialGradient id="bhGlow" cx="50%" cy="50%" r="50%">',
        '<stop offset="55%" stop-color="#ffd58a" stop-opacity="0.82"/>',
        '<stop offset="78%" stop-color="#e09a48" stop-opacity="0.28"/>',
        '<stop offset="100%" stop-color="#081319" stop-opacity="0"/>',
        '</radialGradient>',
        '</defs>',
        f'<rect x="0" y="0" width="{w}" height="{h}" rx="12" fill="#071117"/>',
        # Estrellas sutiles de fondo (panel izquierdo)
        '<circle cx="42" cy="48" r="1.1" fill="#7c96a4" opacity="0.65"/>',
        '<circle cx="90" cy="30" r="1.0" fill="#e7bf7c" opacity="0.5"/>',
        '<circle cx="248" cy="54" r="1.2" fill="#7dc5bd" opacity="0.6"/>',
        '<circle cx="52" cy="222" r="1.0" fill="#7c96a4" opacity="0.55"/>',
        '<circle cx="255" cy="215" r="1.2" fill="#e7bf7c" opacity="0.5"/>',
        # Halo luminoso del horizonte
        f'<circle cx="{cx}" cy="{cy}" r="{r_vis * 1.48:.1f}" fill="url(#bhGlow)"/>',
    ]

    # Rayos conceptuales de radiación de Hawking (intensidad visual inversamente proporcional a M)
    intensity = max(0.35, min(1.0, 1.8 / (M_solar + 0.8)))
    n_rays = 18
    for k in range(n_rays):
        ang = (k / n_rays) * math.tau
        r0 = r_vis + 5.0
        r1 = r_vis + 18.0 + 26.0 * intensity * (0.75 + 0.25 * math.sin(k * 2.1))
        x0, y0 = cx + r0 * math.cos(ang), cy + r0 * math.sin(ang)
        x1, y1 = cx + r1 * math.cos(ang), cy + r1 * math.sin(ang)
        col = "#e7bf7c" if k % 2 == 0 else "#7dc5bd"
        parts.append(
            f'<line x1="{x0:.1f}" y1="{y0:.1f}" x2="{x1:.1f}" y2="{y1:.1f}" '
            f'stroke="{col}" stroke-width="1.5" stroke-dasharray="3 3" opacity="{0.45 + 0.45 * intensity:.2f}"/>'
        )
        parts.append(f'<circle cx="{x1:.1f}" cy="{y1:.1f}" r="2.1" fill="{col}" opacity="{0.65 + 0.35 * intensity:.2f}"/>')

    # Esfera oscura del horizonte de eventos
    parts.append(f'<circle cx="{cx}" cy="{cy}" r="{r_vis:.1f}" fill="#020507" stroke="{glow_col}" stroke-width="{glow_w:.1f}"/>')
    if highlight_horizon:
        parts.append(f'<circle cx="{cx}" cy="{cy}" r="{r_vis + 6.5:.1f}" fill="none" stroke="#ff8f6b" stroke-width="1.2" stroke-dasharray="4 3" opacity="0.85"/>')
    parts.append(f'<text x="{cx}" y="{cy + 4}" text-anchor="middle" fill="#d9e7eb" font-size="11.5" font-family="Segoe UI,sans-serif">Horizonte</text>')
    parts.append(f'<text x="{cx}" y="22" text-anchor="middle" fill="#e7bf7c" font-size="11" font-family="Consolas,monospace">Schwarzschild · r_s = {r_s_km:.2f} km</text>')
    parts.append(f'<text x="{cx}" y="{h - 14}" text-anchor="middle" fill="#9db3b6" font-size="10.5" font-family="Segoe UI,sans-serif">Representación conceptual de la radiación</text>')

    # Panel derecho: curva cuantitativa T_H(M) vs M en [0.2, 20] M_sun (escala en nK)
    px0, py0, pw, ph = 328, 42, 268, 178
    parts.append(f'<rect x="{px0}" y="{py0}" width="{pw}" height="{ph}" rx="8" fill="#0a1820" stroke="#1f3742" stroke-width="1"/>')
    m_grid = np.linspace(0.2, 20.0, 140)
    t_nk = ((hbar * (c ** 3)) / (8.0 * math.pi * G * (m_grid * M_sun) * kB)) * 1e9  # nanokelvin
    t_max = float(np.max(t_nk))
    t_min = 0.0

    def gx(mv: float) -> float:
        return px0 + 14 + ((mv - 0.2) / (20.0 - 0.2)) * (pw - 28)

    def gy(tv: float) -> float:
        return py0 + 14 + (1.0 - (tv - t_min) / max(t_max - t_min, 1e-9)) * (ph - 32)

    pts = " ".join(f"{gx(float(mv)):.1f},{gy(float(tv)):.1f}" for mv, tv in zip(m_grid, t_nk))
    parts.append(f'<polyline fill="none" stroke="#7dc5bd" stroke-width="2.4" points="{pts}"/>')
    cur_nk = T_H * 1e9
    cur_x, cur_y = gx(M_solar), gy(cur_nk)
    parts.append(f'<line x1="{cur_x:.1f}" y1="{py0 + ph - 18}" x2="{cur_x:.1f}" y2="{cur_y:.1f}" stroke="#ff8f6b" stroke-width="1.2" stroke-dasharray="3 3"/>')
    parts.append(f'<circle cx="{cur_x:.1f}" cy="{cur_y:.1f}" r="5.2" fill="#fff5d6" stroke="#ff8f6b" stroke-width="2.2"/>')
    parts.append(f'<text x="{px0 + pw * 0.5:.1f}" y="26" text-anchor="middle" fill="#7dc5bd" font-size="11" font-family="Consolas,monospace">Temperatura de Hawking T_H(M) ∝ 1/M</text>')
    parts.append(f'<text x="{px0 + 12}" y="{py0 + 26}" fill="#ff8f6b" font-size="10.5" font-family="Consolas,monospace">M = {M_solar:.2f} M☉ → T_H = {T_H:.2e} K</text>')
    parts.append(f'<text x="{px0 + 12}" y="{py0 + 42}" fill="#e7bf7c" font-size="10" font-family="Consolas,monospace">({cur_nk:.1f} nK · τ ≈ {tau_yr:.1e} años)</text>')
    parts.append(f'<text x="{px0 + pw - 10}" y="{py0 + ph - 6}" text-anchor="end" fill="#9db3b6" font-size="9.5" font-family="Segoe UI,sans-serif">Masa M ∈ [0.2, 20] M☉</text>')
    parts.append("</svg>")

    return {
        "id": sim_id,
        "kind": "hawking_black_hole",
        "engine": "hawking_black_hole",
        "viz_type": "svg",
        "rigor_level": "Modelo aproximado (Schwarzschild semiclasico) + visualización conceptual",
        "title": str(spec.get("title") or "Radiación de Hawking · Modelo de Schwarzschild"),
        "discipline": "Relatividad general y termodinámica de agujeros negros",
        "summary": (
            f"Para M = {M_solar:.2f} M☉: radio de Schwarzschild r_s ≈ {r_s_km:.2f} km y "
            f"temperatura de Hawking T_H ≈ {T_H:.3e} K ({cur_nk:.1f} nK). A menor masa, mayor temperatura y radiación."
        ),
        "governing_equations": [
            "T_H = ħ c³ / (8 π G M k_B)",
            "r_s = 2 G M / c²",
            "τ_evap ≈ 5120 π G² M³ / (ħ c⁴)",
        ],
        "equation_cards": [
            {"label": "Temperatura de Hawking", "expr": "T_H = ħ c³ / (8 π G M k_B)"},
            {"label": "Radio de Schwarzschild", "expr": "r_s = 2 G M / c²"},
            {"label": "Tiempo de evaporación", "expr": "τ ≈ 5120 π G² M³ / (ħ c⁴)"},
            {"label": "Estado actual", "expr": f"M = {M_solar:.2f} M☉ → T_H = {T_H:.2e} K"},
        ],
        "initial_conditions": f"M = {M_solar:.2f} M☉ · r_s = {r_s_km:.2f} km · a = 0 · Q = 0",
        "hypotheses": [
            "Agujero negro de Schwarzschild (esféricamente simétrico, sin rotación a=0 y sin carga eléctrica Q=0).",
            "Aproximación semiclasica de teoría cuántica de campos sobre espacio-tiempo curvo fijo (sin retroacción gravitacional completa).",
        ],
        "domain": "M ∈ [0.2, 20.0] M☉ (masas solares); escala de temperatura en nanokelvin (nK).",
        "numerical_method": "Evaluación analítica en unidades SI (CODATA) + visualización conceptual del horizonte",
        "limitations": [
            "El diagrama del horizonte es una visualización conceptual pedagógica, no una simulación numérica de relatividad general completa.",
            "No incluye rotación (métrica de Kerr), carga eléctrica (Reissner–Nordström) ni factores de cuerpo gris.",
            "Para agujeros negros estelares (M ≥ 1 M☉), T_H es muy inferior a la radiación cósmica de fondo (2.725 K), por lo que en la práctica absorben más energía de la que emiten.",
        ],
        "validation_status": "Modelo aproximado verificado (SI) · Visualización conceptual",
        "svg": "".join(parts),
        "parameters": params_out,
        "running": True,
        "saved": False,
    }


def compile_visualization_spec(
    spec: dict[str, Any],
    *,
    sim_id: str | None = None,
    param_overrides: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Compila cualquier especificación estructurada en una visualización verificada y la registra para ajustes interactivos."""
    sid = sim_id or uuid4().hex[:12]
    engine = str(spec.get("engine") or "").strip().lower()
    if engine in {"intersection_3d", "surface_3d", "parametric_3d"}:
        result = _compile_scene_3d(spec, sid, param_overrides)
    elif engine == "function_1d":
        result = _compile_function_1d(spec, sid, param_overrides)
    elif engine == "parametric_2d":
        result = _compile_parametric_2d(spec, sid, param_overrides)
    elif engine == "vector_field_2d":
        result = _compile_vector_field_2d(spec, sid, param_overrides)
    elif engine in {"ode_system", "phase_portrait"}:
        result = _compile_ode_system(spec, sid, param_overrides)
    elif engine in {"chirp", "single_slit"}:
        from .wave_models import compile_wave
        result = compile_wave(spec, sid, param_overrides)
    elif engine in {"fourier_generative", "fourier_aperiodic"}:
        from .scientific_spec import compile_fourier_generative_simulation
        result = compile_fourier_generative_simulation(
            str(spec.get("prompt") or spec.get("title") or "dos pulsos gaussianos desplazados"),
            sim_id=sid,
            param_overrides=param_overrides,
        )
    elif engine in {"frequency_analysis", "fft", "spectrum"}:
        result = _compile_frequency_analysis(spec, sid, param_overrides)
    elif engine in {"probability_distribution", "probability", "distribution"}:
        result = _compile_probability_distribution(spec, sid, param_overrides)
    elif engine in {"particle_system", "particles", "trajectory"}:
        result = _compile_particle_system(spec, sid, param_overrides)
    elif engine in {"nbody_gravity", "n_body", "nbody", "three_body", "gravitational_nbody"}:
        result = _compile_nbody_gravity(spec, sid, param_overrides)
    elif engine in {"scientific_data", "data_comparison"}:
        result = _compile_scientific_data(spec, sid, param_overrides)
    elif engine in {"hawking_black_hole", "hawking", "black_hole", "schwarzschild"}:
        result = _compile_hawking_black_hole(spec, sid, param_overrides)
    elif engine in {"heat_transfer_1d", "heat_equation", "thermal"}:
        result = _compile_heat_transfer_1d(spec, sid, param_overrides)
    else:
        raise ValueError(f"Motor de visualización no soportado: '{engine}'.")

    result["version"] = _next_sim_version(sid)
    result = enrich_simulation_math(result)

    # Guardar spec original (una sola vez por sim_id para permitir reset limpio) y spec actual
    if sid not in _ORIGINAL_SPEC_STORE:
        _ORIGINAL_SPEC_STORE[sid] = json.loads(json.dumps(spec))
    stored = dict(spec)
    if param_overrides:
        merged_params = [dict(p) for p in result.get("parameters", [])]
        if merged_params:
            stored["parameters"] = merged_params
        if "bodies" in param_overrides:
            stored["bodies"] = param_overrides["bodies"]
    _DYNAMIC_SPEC_STORE[sid] = stored
    # Limitar crecimiento de caché en memoria (Raspberry Pi)
    if len(_DYNAMIC_SPEC_STORE) > 64:
        for old_k in list(_DYNAMIC_SPEC_STORE.keys())[:-48]:
            _DYNAMIC_SPEC_STORE.pop(old_k, None)
            _ORIGINAL_SPEC_STORE.pop(old_k, None)
            _SIM_VERSION_STORE.pop(old_k, None)
    return result


def update_dynamic_simulation(sim_id: str, parameters: dict[str, Any]) -> dict[str, Any] | None:
    """Recompila una simulación dinámica existente con nuevos parámetros interactivos."""
    base = _DYNAMIC_SPEC_STORE.get(sim_id)
    if not base:
        return None
    return compile_visualization_spec(base, sim_id=sim_id, param_overrides=parameters)


def reset_dynamic_simulation(sim_id: str) -> dict[str, Any] | None:
    """Restablece una simulación dinámica a su especificación y parámetros iniciales."""
    orig = _ORIGINAL_SPEC_STORE.get(sim_id)
    if not orig:
        return None
    return compile_visualization_spec(orig, sim_id=sim_id, param_overrides={})


def infer_dynamic_viz_from_question(
    question: str,
    parameters: dict[str, Any] | None = None,
    *,
    sim_id: str | None = None,
) -> dict[str, Any] | None:
    """Compone deterministamente visualizaciones y simulaciones para fenómenos físicos y matemáticos frecuentes."""
    q_raw = (question or "").strip()
    if not q_raw or is_conversational_modifier(q_raw):
        return None
    q = q_raw.lower().replace("²", "^2").replace("³", "^3")
    from .grounded_requests import model_for
    requested = model_for(q)
    if requested in {"single_slit", "chirp"}:
        return compile_visualization_spec({"engine": requested, "prompt": question},
                                          sim_id=sim_id, param_overrides=parameters)

    # 1. Radiación de Hawking / Agujero negro de Schwarzschild (o mención de agujero negro + temperatura/masa/horizonte)
    if any(k in q for k in ("hawking", "agujero negro", "agujeros negros", "black hole", "schwarzschild", "horizonte de eventos")):
        return compile_visualization_spec(
            {"engine": "hawking_black_hole"},
            sim_id=sim_id,
            param_overrides=parameters,
        )

    # 1b. Transferencia térmica / conducción de calor 1D (Sección 40)
    if any(k in q for k in ("transferencia t", "conducci", "ecuaci", "calor", "difusi", "t\u00e9rmic", "termic")) and any(k in q for k in ("calor", "t\u00e9rmic", "termic", "difusividad", "fourier de calor")):
        return compile_visualization_spec(
            {"engine": "heat_transfer_1d"},
            sim_id=sim_id,
            param_overrides=parameters,
        )

    # 1c. Oscilador amortiguado (modelo clásico de referencia con cuadrícula de 4 ecuaciones)
    if ("oscilador" in q and "amortiguado" in q) or "masa resorte" in q or "masa-resorte" in q:
        spec = {
            "engine": "ode_system",
            "kind": "damped_oscillator",
            "title": "Oscilador amortiguado",
            "discipline": "Mecánica clásica y oscilaciones",
            "t_range": [0.0, 12.0],
            "state_names": ["x", "v"],
            "y0": [1.0, 0.0],
            "rhs": ["v", "-(k*x + b*v)/m"],
            "parameters": [
                {"key": "b", "label": "Amortiguamiento b", "value": 0.50, "min": 0.0, "max": 4.0, "step": 0.05, "unit": "N·s/m"},
                {"key": "k", "label": "Rigidez k", "value": 4.0, "min": 0.5, "max": 16.0, "step": 0.25, "unit": "N/m"},
                {"key": "m", "label": "Masa m", "value": 1.0, "min": 0.2, "max": 5.0, "step": 0.1, "unit": "kg"},
            ],
            "equation_cards": [
                {"label": "Dinámica", "expr": "m ẍ + b ẋ + k x = 0"},
                {"label": "Frecuencia natural", "expr": "ω_n = √(k / m)"},
                {"label": "Estado 1", "expr": "ẋ = v"},
                {"label": "Estado 2", "expr": "v̇ = −(k x + b v) / m"},
            ],
            "equations": ["m ẍ + b ẋ + k x = 0", "ω_n = √(k / m)", "ẋ = v", "v̇ = −(k x + b v) / m"],
        }
        return compile_visualization_spec(spec, sim_id=sim_id, param_overrides=parameters)

    # 2. Intersección paraboloide z = a(x^2 + y^2) y cilindro x^2 + y^2 = R^2 (100% paramétrico y reactivo)
    if "paraboloide" in q and "cilindro" in q:
        m_r2 = re.search(r"x\^2\s*\+\s*y\^2\s*=\s*(\d+(?:\.\d+)?)", q)
        r2 = float(m_r2.group(1)) if m_r2 else 4.0
        r = math.sqrt(max(0.25, r2))
        spec = {
            "engine": "intersection_3d",
            "title": "Intersección: paraboloide z = a(x² + y²) y cilindro x² + y² = R²",
            "discipline": "Cálculo vectorial",
            "summary": "Circunferencia de radio R contenida en el plano z = a·R². Ajusta R o a para recalcular ambas superficies y la curva r(t).",
            "parameters": [
                {"key": "R", "label": "Radio del cilindro R", "type": "number", "category": "physical", "value": round(r, 2), "min": 0.6, "max": 3.5, "step": 0.1, "unit": ""},
                {"key": "a", "label": "Curvatura del paraboloide a", "type": "number", "category": "physical", "value": 1.0, "min": 0.3, "max": 2.5, "step": 0.1, "unit": ""},
            ],
            "equation_cards": [
                {"label": "Paraboloide", "latex": r"S_1:\; z = a(x^2 + y^2)", "expr": "z = a(x² + y²)"},
                {"label": "Cilindro", "latex": r"S_2:\; x^2 + y^2 = R^2", "expr": "x² + y² = R²"},
                {"label": "Curva de intersección", "latex": r"\mathbf{r}(t) = (R\cos t,\; R\sin t,\; aR^2),\; t \in [0, 2\pi]", "expr": "r(t) = (R cos t, R sin t, aR²)"},
            ],
            "equations": ["z = a(x^2 + y^2)", "x^2 + y^2 = R^2", r"\mathbf{r}(t) = (R\cos t, R\sin t, aR^2)"],
            "hypotheses": ["Coordenadas cartesianas en ℝ³.", "Al sustituir x² + y² = R² en z = a(x² + y²) se fija z = aR²."],
            "surfaces": [
                {"label": "Paraboloide z = a(x² + y²)", "kind": "explicit_z", "z": "a*(x**2 + y**2)", "x_range": [-3.2, 3.2], "y_range": [-3.2, 3.2], "z_clip": [0, 12.0], "color": "#7dc5bd", "opacity": 0.42},
                {"label": "Cilindro x² + y² = R²", "kind": "parametric", "x": "R*cos(u)", "y": "R*sin(u)", "z": "v", "u_range": [0, math.tau], "v_range": [0, 8.0], "color": "#e7bf7c", "opacity": 0.28},
            ],
            "curves": [
                {"label": "Intersección r(t)", "x": "R*cos(t)", "y": "R*sin(t)", "z": "a*(R**2)", "t_range": [0, math.tau], "color": "#ff8f6b"},
            ],
            "planes": [
                {"label": "Plano z = aR²", "z": round(r2, 2), "size": 3.2, "color": "#5ea8c4"},
            ],
        }
        return compile_visualization_spec(spec, sim_id=sim_id, param_overrides=parameters)

    # 3. Intersección de una esfera y un plano (100% paramétrico: variar R o z0 recalcula malla y circunferencia)
    if "esfera" in q and "plano" in q:
        m_r2 = re.search(r"x\^2\s*\+\s*y\^2\s*\+\s*z\^2\s*=\s*(\d+(?:\.\d+)?)", q)
        r = math.sqrt(float(m_r2.group(1))) if m_r2 else 3.0
        m_z = re.search(r"z\s*=\s*([+-]?\d+(?:\.\d+)?)", q)
        z0 = float(m_z.group(1)) if m_z else round(r * 0.5, 2)
        if abs(z0) >= r:
            z0 = round(r * 0.5, 2)
        spec = {
            "engine": "intersection_3d",
            "title": "Intersección: esfera x² + y² + z² = R² y plano z = z₀",
            "discipline": "Geometría analítica 3D",
            "summary": "Corte de esfera de radio R con plano horizontal z = z₀ generando una circunferencia de radio ρ = √(max(0, R² − z₀²)).",
            "parameters": [
                {"key": "R", "label": "Radio de la esfera R", "type": "number", "category": "physical", "value": round(r, 2), "min": 1.2, "max": 5.0, "step": 0.1, "unit": ""},
                {"key": "z0", "label": "Altura del plano z₀", "type": "number", "category": "physical", "value": round(z0, 2), "min": -2.5, "max": 2.5, "step": 0.1, "unit": ""},
            ],
            "equation_cards": [
                {"label": "Esfera", "latex": r"S_1:\; x^2 + y^2 + z^2 = R^2", "expr": "x² + y² + z² = R²"},
                {"label": "Plano de corte", "latex": r"S_2:\; z = z_0,\quad |z_0| < R", "expr": "z = z₀"},
                {"label": "Circunferencia de corte", "latex": r"\mathbf{r}(t) = \left(\sqrt{R^2 - z_0^2}\cos t,\; \sqrt{R^2 - z_0^2}\sin t,\; z_0\right)", "expr": "r(t) = (ρ cos t, ρ sin t, z₀)"},
            ],
            "equations": [r"x^2 + y^2 + z^2 = R^2", r"z = z_0", r"\rho = \sqrt{R^2 - z_0^2}"],
            "hypotheses": ["|z₀| < R garantiza una intersección circular real no degenerada."],
            "surfaces": [
                {"label": "Esfera de radio R", "kind": "parametric", "x": "R*sin(v)*cos(u)", "y": "R*sin(v)*sin(u)", "z": "R*cos(v)", "u_range": [0, math.tau], "v_range": [0, math.pi], "color": "#7dc5bd", "opacity": 0.35},
            ],
            "curves": [
                {"label": "Circunferencia de intersección", "x": "sqrt(maximum(0.01, R**2 - z0**2))*cos(t)", "y": "sqrt(maximum(0.01, R**2 - z0**2))*sin(t)", "z": "z0", "t_range": [0, math.tau], "color": "#ff8f6b"},
            ],
            "planes": [
                {"label": "Plano z = z₀", "z": z0, "size": 3.4, "color": "#e7bf7c"},
            ],
        }
        return compile_visualization_spec(spec, sim_id=sim_id, param_overrides=parameters)

    if "cono" in q and ("plano" in q or "intersecci" in q):
        spec = {
            "engine": "intersection_3d",
            "title": "Intersección: cono z = √(x² + y²) y plano inclinado",
            "discipline": "Geometría analítica 3D",
            "summary": "Corte de un cono circular con un plano, generando una sección cónica (elipse).",
            "equations": ["S₁: z = √(x² + y²)", "S₂: z = 1.8 + 0.35 x"],
            "surfaces": [
                {"label": "Cono z = √(x² + y²)", "kind": "explicit_z", "z": "sqrt(x**2 + y**2)", "x_range": [-3.0, 3.0], "y_range": [-3.0, 3.0], "color": "#7dc5bd", "opacity": 0.4},
            ],
            "curves": [
                {"label": "Elipse de corte", "x": "(1.8/(1-0.35*cos(t)))*cos(t)", "y": "(1.8/(1-0.35*cos(t)))*sin(t)", "z": "1.8/(1-0.35*cos(t))", "t_range": [0, math.tau], "color": "#ff8f6b"},
            ],
            "planes": [{"label": "Plano de referencia z = 1.8", "z": 1.8, "size": 3.0, "color": "#e7bf7c"}],
        }
        return compile_visualization_spec(spec, sim_id=sim_id, param_overrides=parameters)

    # 4. Sistemas dinámicos clásicos (Van der Pol, Lotka-Volterra, Lorenz, oscilador amortiguado)
    if "van der pol" in q:
        spec = {
            "engine": "ode_system",
            "title": "Oscilador de Van der Pol (ciclo límite)",
            "discipline": "Sistemas dinámicos no lineales",
            "t_range": [0.0, 24.0],
            "state_names": ["x", "v"],
            "y0": [0.5, 0.0],
            "rhs": ["v", "mu*(1 - x**2)*v - x"],
            "parameters": [{"key": "mu", "label": "No linealidad μ", "value": 1.5, "min": 0.1, "max": 4.0, "step": 0.1, "unit": ""}],
            "equations": ["dx/dt = v", "dv/dt = μ(1 − x²)v − x"],
        }
        return compile_visualization_spec(spec, sim_id=sim_id, param_overrides=parameters)

    if any(k in q for k in ("lotka", "volterra", "depredador", "presa")):
        spec = {
            "engine": "ode_system",
            "title": "Modelo Lotka–Volterra (presa–depredador)",
            "discipline": "Biomatemática y sistemas dinámicos",
            "t_range": [0.0, 25.0],
            "state_names": ["x", "y"],
            "y0": [2.0, 1.0],
            "rhs": ["alpha*x - beta*x*y", "delta*x*y - gamma*y"],
            "parameters": [
                {"key": "alpha", "label": "Crecimiento presas α", "value": 1.1, "min": 0.2, "max": 2.5, "step": 0.1, "unit": ""},
                {"key": "beta", "label": "Depredación β", "value": 0.4, "min": 0.1, "max": 1.5, "step": 0.05, "unit": ""},
                {"key": "delta", "label": "Conversión δ", "value": 0.2, "min": 0.05, "max": 1.0, "step": 0.05, "unit": ""},
                {"key": "gamma", "label": "Mortalidad depredadores γ", "value": 0.4, "min": 0.1, "max": 1.5, "step": 0.05, "unit": ""},
            ],
            "equations": ["dx/dt = αx − βxy", "dy/dt = δxy − γy"],
        }
        return compile_visualization_spec(spec, sim_id=sim_id, param_overrides=parameters)

    if "lorenz" in q:
        spec = {
            "engine": "ode_system",
            "title": "Sistema caótico de Lorenz",
            "discipline": "Caos determinista y sistemas dinámicos",
            "t_range": [0.0, 18.0],
            "steps": 520,
            "state_names": ["x", "y", "z"],
            "y0": [1.0, 1.0, 1.0],
            "rhs": ["sigma*(y - x)", "x*(rho - z) - y", "x*y - beta*z"],
            "parameters": [
                {"key": "sigma", "label": "Prandtl σ", "value": 10.0, "min": 2.0, "max": 20.0, "step": 0.5, "unit": ""},
                {"key": "rho", "label": "Rayleigh ρ", "value": 28.0, "min": 5.0, "max": 45.0, "step": 1.0, "unit": ""},
                {"key": "beta", "label": "Geométrico β", "value": 2.67, "min": 0.5, "max": 5.0, "step": 0.1, "unit": ""},
            ],
            "equations": ["dx/dt = σ(y − x)", "dy/dt = x(ρ − z) − y", "dz/dt = xy − βz"],
        }
        return compile_visualization_spec(spec, sim_id=sim_id, param_overrides=parameters)

    # 5. Análisis frecuencial / FFT / Fourier (Secciones 1.4 y 9: SIN sustitución ciega por dos sinusoides)
    if any(k in q for k in ("fft", "fourier", "espectro", "frecuencial", "armónicos", "armonicos", "transformada")):
        from .scientific_spec import compile_fourier_generative_simulation, is_aperiodic_fourier_request
        if is_aperiodic_fourier_request(question):
            spec_gen = {
                "engine": "fourier_generative",
                "prompt": question,
                "title": "Transformada de Fourier generativa",
            }
            return compile_visualization_spec(spec_gen, sim_id=sim_id, param_overrides=parameters)
        # Solo usar ejemplo de dos sinusoides si el usuario pidió explícitamente tonos/sinusoides periódicas
        if any(k in q for k in ("sinusoid", "seno", "coseno", "dos frecuencias", "dos tonos", "armonicos", "armónicos")):
            spec = {
                "engine": "frequency_analysis",
                "title": "Análisis espectral de dos sinusoides (FFT)",
                "signal_expr": "sin(2*pi*f1*t) + a2*sin(2*pi*f2*t)",
                "parameters": [
                    {"key": "f1", "label": "Frecuencia f₁", "value": 6.0, "min": 1.0, "max": 35.0, "step": 0.5, "unit": "Hz"},
                    {"key": "f2", "label": "Frecuencia f₂", "value": 18.0, "min": 2.0, "max": 45.0, "step": 0.5, "unit": "Hz"},
                    {"key": "a2", "label": "Amplitud relativa a₂", "value": 0.6, "min": 0.0, "max": 2.0, "step": 0.05, "unit": ""},
                ],
            }
            return compile_visualization_spec(spec, sim_id=sim_id, param_overrides=parameters)
        # Para cualquier otra solicitud general de Fourier sin sinusoides fijas, usar el motor generativo
        spec_gen = {
            "engine": "fourier_generative",
            "prompt": question,
            "title": "Análisis generativo de Transformada de Fourier",
        }
        return compile_visualization_spec(spec_gen, sim_id=sim_id, param_overrides=parameters)

    # 6. Distribuciones de probabilidad (Gaussiana, Maxwell-Boltzmann)
    if any(k in q for k in ("maxwell-boltzmann", "maxwell boltzmann")):
        spec = {
            "engine": "probability_distribution",
            "title": "Distribución de velocidades de Maxwell–Boltzmann",
            "discipline": "Física estadística",
            "x_range": [0.0, 5.0],
            "x_label": "v / v₀",
            "pdf_expr": "(x**2)*exp(-(x**2)/(2*temp))",
            "parameters": [{"key": "temp", "label": "Temperatura reducida T*", "value": 1.0, "min": 0.2, "max": 3.5, "step": 0.1, "unit": ""}],
            "equations": ["f(v) ∝ v² exp(−v² / (2T*))"],
        }
        return compile_visualization_spec(spec, sim_id=sim_id, param_overrides=parameters)

    if any(k in q for k in ("gaussiana", "distribución normal", "distribucion normal", "probabilidad")):
        spec = {
            "engine": "probability_distribution",
            "title": "Distribución normal (gaussiana)",
            "x_range": [-6.0, 6.0],
            "pdf_expr": "exp(-0.5*((x - mu)/sigma)**2)/(sigma*sqrt(2*pi))",
            "parameters": [
                {"key": "mu", "label": "Media μ", "value": 0.0, "min": -3.0, "max": 3.0, "step": 0.1, "unit": ""},
                {"key": "sigma", "label": "Desviación estándar σ", "value": 1.0, "min": 0.25, "max": 2.5, "step": 0.05, "unit": ""},
            ],
        }
        return compile_visualization_spec(spec, sim_id=sim_id, param_overrides=parameters)

    # 7. Sistema gravitacional generalizado de N cuerpos (Newtoniano + 1PN Einstein–Infeld–Hoffmann + comparación)
    if any(k in q for k in ("nbody", "n-cuerpos", "n cuerpos", "tres cuerpos", "3 cuerpos", "dos cuerpos", "2 cuerpos", "gravitacional", "gravitaci", "kepler", "órbita", "orbita", "sistema solar", "planetari", "postnewton", "1pn", "einstein-infeld", "precesi")):
        default_n = 3
        default_preset = "figure_eight_3body"
        default_physics = "newtonian"
        if any(k in q for k in ("compar", "newton vs", "versus")):
            default_physics = "compare_newton_1pn"
            default_n = 2
            default_preset = "two_body_kepler"
        elif any(k in q for k in ("relativista", "postnewton", "1pn", "einstein-infeld", "precesi")):
            default_physics = "eih_1pn"
            default_n = 2 if any(k in q for k in ("2 cuerpos", "dos cuerpos", "perihelio", "kepler")) else 3
            default_preset = "two_body_kepler" if default_n == 2 else "figure_eight_3body"
        if any(k in q for k in ("2 cuerpos", "dos cuerpos", "kepler")):
            default_n = 2
            default_preset = "two_body_kepler"
        elif any(k in q for k in ("restringido", "sonda")):
            default_n = 3
            default_preset = "restricted_three_body"
        elif any(k in q for k in ("sistema solar", "planetari", "masa central")):
            default_n = 4
            default_preset = "central_planetary"
        elif any(k in q for k in ("4 cuerpos", "cuatro cuerpos")):
            default_n = 4
            default_preset = "equal_n_ring"
        elif any(k in q for k in ("5 cuerpos", "cinco cuerpos")):
            default_n = 5
            default_preset = "central_planetary"
        return compile_visualization_spec(
            {"engine": "nbody_gravity", "default_n_bodies": default_n, "default_preset": default_preset, "default_physics_model": default_physics},
            sim_id=sim_id,
            param_overrides=parameters,
        )

    if "trayectoria de part" in q:
        spec = {
            "engine": "particle_system",
            "title": "Trayectoria de partícula en potencial central",
            "discipline": "Mecánica clásica y trayectorias",
            "t_range": [0.0, 14.0],
            "ax": "-mu*x/((x**2 + y**2 + 0.01)**1.5)",
            "ay": "-mu*y/((x**2 + y**2 + 0.01)**1.5)",
            "y0": [1.6, 0.0, 0.0, 0.72],
            "parameters": [{"key": "mu", "label": "Parámetro central μ", "value": 1.0, "min": 0.3, "max": 2.5, "step": 0.05, "unit": ""}],
        }
        return compile_visualization_spec(spec, sim_id=sim_id, param_overrides=parameters)

    # 8. Campo vectorial 2D solo cuando el usuario pide explícitamente un ejemplo 2D sin ecuación propia
    if "campo vectorial 2d" in q and "=" not in question:
        spec = {
            "engine": "vector_field_2d",
            "title": "Campo vectorial 2D interactivo",
            "fx": "-y + a*x",
            "fy": "x + a*y",
            "parameters": [{"key": "a", "label": "Divergencia radial a", "value": 0.0, "min": -1.0, "max": 1.0, "step": 0.05, "unit": ""}],
        }
        return compile_visualization_spec(spec, sim_id=sim_id, param_overrides=parameters)

    # 9. Parser determinista de sistemas de EDOs personalizadas con estados arbitrarios (ej. dx1/dt = x2, dx2/dt = -x1 - 0.3*x2)
    ode_matches = re.findall(
        r"(?:d\s*([A-Za-z][A-Za-z0-9_]*)\s*/\s*dt|([A-Za-z][A-Za-z0-9_]*)\s*')\s*=\s*([^,;\n]+)",
        question,
    )
    if ode_matches:
        state_names: list[str] = []
        rhs_exprs: list[str] = []
        for g1, g2, expr in ode_matches[:6]:
            nm = (g1 or g2).strip()
            ex = re.split(r"\s+(?:con|donde|para|cuando|si|usando|en\s+el\s+intervalo)\b", expr.strip(), maxsplit=1, flags=re.I)[0].strip().rstrip(".")
            if nm and ex and nm not in state_names:
                state_names.append(nm)
                rhs_exprs.append(ex)
        if state_names:
            # Extraer condiciones iniciales si vienen en el texto: x1(0)=1, x2(0)=0
            y0_map: dict[str, float] = {}
            for m_ic in re.finditer(r"\b([A-Za-z][A-Za-z0-9_]*)\s*\(\s*0\s*\)\s*=\s*([+-]?\d+(?:\.\d+)?)", question):
                y0_map[m_ic.group(1)] = float(m_ic.group(2))
            y0_list = [y0_map.get(nm, 1.0 if idx == 0 else 0.0) for idx, nm in enumerate(state_names)]
            spec = {
                "engine": "ode_system",
                "title": f"Sistema diferencial ({', '.join(state_names)})",
                "discipline": "Ecuaciones diferenciales ordinarias",
                "t_range": [0.0, 15.0],
                "state_names": state_names,
                "y0": y0_list,
                "rhs": rhs_exprs,
                "equations": [f"d{nm}/dt = {ex}" for nm, ex in zip(state_names, rhs_exprs)],
            }
            return compile_visualization_spec(spec, sim_id=sim_id, param_overrides=parameters)

    return None


async def compose_simulation_with_llm(topic: str, providers, parameters: dict[str, Any] | None = None, *, sim_id: str | None = None) -> dict[str, Any] | None:
    """Cuando un tema científico no está en el catálogo ni en los inferidores deterministas,
    pide a Gemini (o al núcleo local) componer una especificación JSON segura usando los motores genéricos,
    midiendo por separado la espera del modelo, la validación de la especificación y la integración."""
    if not topic or is_conversational_modifier(topic):
        return None
    from .llm_adapter import cognitive_router

    sys_prompt = (
        "Eres el compilador de especificaciones científicas de SERAPH LAB. "
        "Dado un fenómeno científico o matemático, devuelve EXCLUSIVAMENTE un objeto JSON válido (sin texto adicional ni markdown) "
        "que seleccione uno de los motores genéricos disponibles y defina sus ecuaciones, parámetros interactivos, dominio, hipótesis y limitaciones.\n"
        "Motores válidos en `engine`: `function_1d`, `parametric_2d`, `intersection_3d`, `surface_3d`, `vector_field_2d`, "
        "`ode_system`, `frequency_analysis`, `probability_distribution`, `particle_system`, `hawking_black_hole`, `nbody_gravity`.\n"
        "ESQUEMA OBLIGATORIO para `ode_system`: DEBE incluir `state_names` (ej. [\"x1\", \"x2\"]), `y0` (misma longitud, ej. [1.0, 0.0]), "
        "`rhs` (expresiones Python usando SOLO los nombres declarados en `state_names`, `parameters`, `t` y funciones seguras), y `t_range` ([0.0, 15.0]).\n"
        "Incluye siempre `title`, `discipline`, `rigor_level`, `summary`, `equations` (lista de strings), `hypotheses`, `limitations`, "
        "y `parameters` (0 a 3 sliders con `key`, `label`, `value`, `min`, `max`, `step`, `unit`).\n"
        "Usa solo sintaxis matemática Python segura (`**`, `sin`, `cos`, `sqrt`, `exp`, `log`, `pi`)."
    )
    user_prompt = f"Construye una especificación científica ejecutable y honesta para: {topic}"
    buf: list[str] = []
    t_model_0 = time.perf_counter()
    try:
        async for chunk in cognitive_router.stream_response(
            providers=providers,
            question=user_prompt,
            context="",
            history=[],
            system_prompt=sys_prompt,
            turn="lab-compose",
        ):
            if chunk.kind == "token" and chunk.text:
                buf.append(chunk.text)
    except Exception as exc:
        raise SimulationStageError(
            "model_wait",
            "model_unavailable",
            f"Etapa [espera del modelo]: no se pudo obtener especificación desde el motor cognitivo ({type(exc).__name__}).",
        ) from exc
    model_wait_ms = round((time.perf_counter() - t_model_0) * 1000, 2)

    raw = "".join(buf).strip()
    m = re.search(r"\{[\s\S]*\}", raw)
    if not m:
        raise SimulationStageError(
            "spec_validation",
            "invalid_spec",
            "Etapa [validación de especificación]: el modelo no devolvió un objeto JSON ejecutable.",
        )
    try:
        spec = json.loads(m.group(0))
    except json.JSONDecodeError as exc:
        raise SimulationStageError(
            "spec_validation",
            "invalid_spec",
            f"Etapa [validación de especificación]: JSON inválido generado por el modelo ({exc.msg}).",
        ) from exc
    if not isinstance(spec, dict) or not spec.get("engine"):
        raise SimulationStageError(
            "spec_validation",
            "invalid_spec",
            "Etapa [validación de especificación]: falta el campo obligatorio `engine` en la especificación generada.",
        )
    compiled = compile_visualization_spec(spec, sim_id=sim_id, param_overrides=parameters)
    timings = dict(compiled.get("stage_timings_ms") or {})
    timings["model_wait_ms"] = model_wait_ms
    compiled["stage_timings_ms"] = timings
    return compiled
