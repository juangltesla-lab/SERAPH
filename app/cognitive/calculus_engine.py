"""SERAPH Differential Calculus Engine — Motor simbólico y numérico universal (FASE 3 · Sec. 5 y 9).

Construido sobre SymPy (exacto simbólico) y NumPy (muestreo numérico seguro ante discontinuidades):
- Admite funciones arbitrarias f(x), parametrizadas f(x; a, b, w, ...), implícitas F(x, y) = 0
  y multivariables f(x, y) (derivadas parciales, gradiente y superficie 3D).
- Distingue siempre resultados simbólicos exactos de aproximaciones numéricas.
- Respeta dominios, singularidades y discontinuidades: JAMÁS conecta gráficamente puntos
  separados por una asíntota vertical o discontinuidad de salto.
- Valida estrictamente todas las expresiones (lista blanca SymPy; cero `eval()` arbitrario).
"""
from __future__ import annotations

import math
import re
import time
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import sympy as sp
from sympy.calculus.util import continuous_domain
from sympy.parsing.sympy_parser import (
    convert_xor,
    implicit_multiplication_application,
    parse_expr,
    standard_transformations,
)

_TRANSFORMS = standard_transformations + (implicit_multiplication_application, convert_xor)

_FORBIDDEN_EXPR_RE = re.compile(
    r"(__|\b(?:import|exec|eval|open|os|sys|subprocess|lambda|getattr|setattr|delattr|globals|locals|compile|class|def|return|while|for)\b|\[|\]|;)",
    re.I,
)

# Lista blanca estricta de símbolos y funciones matemáticas permitidas
_ALLOWED_FUNCS: dict[str, Any] = {
    "sin": sp.sin,
    "sen": sp.sin,
    "cos": sp.cos,
    "tan": sp.tan,
    "sec": sp.sec,
    "csc": sp.csc,
    "cot": sp.cot,
    "asin": sp.asin,
    "arcsin": sp.asin,
    "acos": sp.acos,
    "arccos": sp.acos,
    "atan": sp.atan,
    "arctan": sp.atan,
    "sinh": sp.sinh,
    "cosh": sp.cosh,
    "tanh": sp.tanh,
    "exp": sp.exp,
    "log": sp.log,
    "ln": sp.log,
    "sqrt": sp.sqrt,
    "Abs": sp.Abs,
    "abs": sp.Abs,
    "sign": sp.sign,
    "floor": sp.floor,
    "ceiling": sp.ceiling,
    "pi": sp.pi,
    "E": sp.E,
    "e": sp.E,
    "oo": sp.oo,
    "inf": sp.oo,
}

_PRIMARY_VARS = ("x", "y", "z", "t", "u", "v")
_PARAM_NAMES = ("a", "b", "c", "d", "k", "m", "n", "p", "q", "r", "w", "A", "B", "C", "omega", "alpha", "beta", "gamma", "g")


def _clean_expr_string(raw: str) -> str:
    s = (raw or "").strip()
    if not s:
        raise ValueError("La expresión matemática está vacía.")
    if len(s) > 260:
        raise ValueError("La expresión excede el límite seguro de 260 caracteres.")
    if _FORBIDDEN_EXPR_RE.search(s):
        raise ValueError("La expresión contiene tokens no permitidos por seguridad.")
    # Normalizar unicode común a sintaxis SymPy
    s = (
        s.replace("−", "-")
        .replace("–", "-")
        .replace("×", "*")
        .replace("·", "*")
        .replace("÷", "/")
        .replace("π", "pi")
        .replace("ω", "omega")
        .replace("α", "alpha")
        .replace("β", "beta")
        .replace("²", "**2")
        .replace("³", "**3")
        .replace("⁴", "**4")
    )
    # Quitar prefijo tipo "f(x) =" o "y =" si el usuario escribió una asignación explícita
    s = re.sub(r"^\s*(?:[fghsyFGH]\s*\([a-zA-Z,\s]+\)|y)\s*=\s*", "", s)
    return s.strip()


def parse_safe_expression(raw: str, *, var: str = "x") -> tuple[sp.Expr, list[str]]:
    """Parsea y valida una expresión matemática arbitraria sin `eval()` inseguro.

    Retorna `(sympy_expr, lista_de_parametros_libres_detectados)`.
    """
    cleaned = _clean_expr_string(raw)
    local_dict: dict[str, Any] = dict(_ALLOWED_FUNCS)
    for name in (*_PRIMARY_VARS, *_PARAM_NAMES):
        local_dict[name] = sp.Symbol(name, real=True)
    try:
        expr = parse_expr(cleaned, local_dict=local_dict, transformations=_TRANSFORMS, evaluate=True)
    except Exception as exc:
        raise ValueError(f"No se pudo interpretar la expresión «{raw}»: {exc}") from exc
    if not isinstance(expr, sp.Basic):
        raise ValueError("La entrada no produjo una expresión matemática válida.")
    expr = sp.sympify(expr)
    free_names = sorted(str(sym) for sym in expr.free_symbols)
    params = [n for n in free_names if n not in {var, "x", "y", "z", "t"}]
    return expr, params


def _safe_float(val: Any) -> float | None:
    try:
        if val is None:
            return None
        if isinstance(val, sp.Basic):
            if val.has(sp.I, sp.zoo, sp.nan, sp.oo, -sp.oo):
                return None
            f = float(val.evalf())
        else:
            f = float(val)
        if not math.isfinite(f):
            return None
        return f
    except Exception:
        return None


def _round_opt(val: float | None, ndigits: int = 5) -> float | None:
    if val is None or not math.isfinite(val):
        return None
    return round(val, ndigits)


def _substitute_params(expr: sp.Expr, params: dict[str, float]) -> sp.Expr:
    if not params:
        return expr
    subs = {}
    for sym in expr.free_symbols:
        if sym.name in params:
            subs[sym] = sp.Float(float(params[sym.name]))
    return expr.subs(subs) if subs else expr


def _find_real_roots_in_interval(expr: sp.Expr, x_sym: sp.Symbol, xmin: float, xmax: float) -> list[dict[str, Any]]:
    """Combina búsqueda simbólica exacta (SymPy solveset) con refinamiento numérico (NumPy + bisección)."""
    roots: list[dict[str, Any]] = []
    seen_vals: list[float] = []

    def _add_root(val_f: float, exact_latex: str = "", method: str = "symbolic") -> None:
        if not (xmin <= val_f <= xmax):
            return
        if any(abs(val_f - sv) < 1e-3 for sv in seen_vals):
            return
        seen_vals.append(val_f)
        roots.append({
            "x": round(val_f, 5),
            "exact_latex": exact_latex,
            "method": method,
        })

    # 1. Intento simbólico exacto
    try:
        sol = sp.solveset(expr, x_sym, domain=sp.Interval(xmin, xmax))
        if isinstance(sol, sp.FiniteSet):
            for r in sol:
                rf = _safe_float(r)
                if rf is not None:
                    _add_root(rf, sp.latex(sp.simplify(r)), "symbolic")
    except Exception:
        pass

    # 2. Barrido numérico + bisección para raíces trascendentes (e.g. cos(x) = x, exp(-x) - x = 0)
    try:
        fn = sp.lambdify(x_sym, expr, modules=["numpy"])
        xs = np.linspace(xmin, xmax, 700)
        with np.errstate(all="ignore"):
            ys = np.asarray(fn(xs), dtype=np.complex128)
        real_mask = np.isfinite(ys.real) & (np.abs(ys.imag) < 1e-7)
        yr = np.where(real_mask, ys.real, np.nan)
        for i in range(len(xs) - 1):
            y1, y2 = yr[i], yr[i + 1]
            if not (math.isfinite(y1) and math.isfinite(y2)):
                continue
            if abs(y1) < 1e-6:
                _add_root(float(xs[i]), "", "numeric")
            elif y1 * y2 < 0 and abs(y2 - y1) < 50.0:
                a, b = float(xs[i]), float(xs[i + 1])
                fa = y1
                for _ in range(28):
                    mid = 0.5 * (a + b)
                    try:
                        fm = complex(fn(mid))
                        if not math.isfinite(fm.real) or abs(fm.imag) > 1e-6:
                            break
                        if fa * fm.real <= 0:
                            b = mid
                        else:
                            a, fa = mid, fm.real
                    except Exception:
                        break
                mid_x = 0.5 * (a + b)
                try:
                    check = complex(fn(mid_x))
                    if math.isfinite(check.real) and abs(check.real) < 1e-2:
                        _add_root(mid_x, "", "numeric")
                except Exception:
                    pass
    except Exception:
        pass

    roots.sort(key=lambda r: r["x"])
    return roots[:16]


def sample_curve_discontinuity_safe(
    expr: sp.Expr,
    x_sym: sp.Symbol,
    xmin: float,
    xmax: float,
    *,
    ymin_clip: float = -40.0,
    ymax_clip: float = 40.0,
    n_points: int = 420,
    singularities_x: list[float] | None = None,
) -> dict[str, Any]:
    """Muestrea f(x) dividiendo la curva en segmentos contiguos separados ante discontinuidades/asíntotas."""
    fn = sp.lambdify(x_sym, expr, modules=["numpy"])
    xs = np.linspace(float(xmin), float(xmax), int(n_points))
    with np.errstate(all="ignore"):
        raw = fn(xs)
        if np.isscalar(raw):
            arr = np.full_like(xs, complex(raw), dtype=np.complex128)
        else:
            arr = np.asarray(raw, dtype=np.complex128)

    valid = np.isfinite(arr.real) & (np.abs(arr.imag) < 1e-6)
    ys = np.where(valid, arr.real, np.nan)

    # Estimar escala vertical robusta para detectar saltos discontinuos/asíntotas
    finite_y = ys[np.isfinite(ys)]
    if finite_y.size > 0:
        p5, p95 = float(np.percentile(finite_y, 5)), float(np.percentile(finite_y, 95))
        y_span = max(4.0, p95 - p5)
    else:
        p5, p95, y_span = -5.0, 5.0, 10.0
    jump_limit = max(8.0, y_span * 1.35)
    sing_list = list(singularities_x or [])

    segments: list[list[list[float]]] = []
    cur: list[list[float]] = []

    for i in range(len(xs)):
        xv = float(xs[i])
        yv = float(ys[i])
        in_bounds = math.isfinite(yv) and (ymin_clip <= yv <= ymax_clip)
        if not in_bounds:
            if len(cur) >= 2:
                segments.append(cur)
            cur = []
            continue
        if cur:
            prev_x, prev_y = cur[-1]
            crossed_sing = any(prev_x < sx < xv for sx in sing_list)
            huge_jump = abs(yv - prev_y) > jump_limit
            if crossed_sing or huge_jump:
                if len(cur) >= 2:
                    segments.append(cur)
                cur = [[round(xv, 5), round(yv, 5)]]
                continue
        cur.append([round(xv, 5), round(yv, 5)])

    if len(cur) >= 2:
        segments.append(cur)

    # Sugerir ventana vertical limpia basada en percentiles (jamás distorsionada por polos 1/(x-a))
    if finite_y.size > 0:
        clipped_finite = finite_y[(finite_y >= ymin_clip) & (finite_y <= ymax_clip)]
        if clipped_finite.size > 0:
            q2, q98 = float(np.percentile(clipped_finite, 2)), float(np.percentile(clipped_finite, 98))
            pad = max(1.0, (q98 - q2) * 0.18)
            auto_ymin = round(max(ymin_clip, q2 - pad), 3)
            auto_ymax = round(min(ymax_clip, q98 + pad), 3)
        else:
            auto_ymin, auto_ymax = -6.0, 6.0
    else:
        auto_ymin, auto_ymax = -6.0, 6.0

    return {
        "segments": segments,
        "auto_ymin": auto_ymin,
        "auto_ymax": auto_ymax,
        "point_count": sum(len(s) for s in segments),
        "segment_count": len(segments),
    }


def compute_limit_analysis(
    expr_str: str,
    *,
    point: str | float = 0.0,
    direction: str = "+-",
    var: str = "x",
    params: dict[str, float] | None = None,
) -> dict[str, Any]:
    """Calcula límites laterales, bilaterales y al infinito con clasificación de discontinuidad."""
    t0 = time.perf_counter()
    expr, _ = parse_safe_expression(expr_str, var=var)
    expr_eval = _substitute_params(expr, params or {})
    x_sym = sp.Symbol(var, real=True)

    pt_str = str(point).strip().lower()
    if pt_str in {"oo", "+oo", "inf", "+inf", "infinito"}:
        pt_sym = sp.oo
        is_inf = True
    elif pt_str in {"-oo", "-inf", "-infinito"}:
        pt_sym = -sp.oo
        is_inf = True
    else:
        pt_sym, _ = parse_safe_expression(str(point), var=var)
        is_inf = False

    if is_inf:
        lim_val = sp.limit(expr_eval, x_sym, pt_sym)
        return {
            "ok": True,
            "kind": "limit_at_infinity",
            "expr": expr_str,
            "expr_latex": sp.latex(expr),
            "point": str(point),
            "point_latex": r"\infty" if pt_sym == sp.oo else r"-\infty",
            "limit_latex": sp.latex(lim_val),
            "limit_numeric": _round_opt(_safe_float(lim_val)),
            "exists": not lim_val.has(sp.AccumBounds, sp.nan),
            "horizontal_asymptote": _round_opt(_safe_float(lim_val)),
            "verification_method": "SymPy symbolic limit",
            "compute_ms": round((time.perf_counter() - t0) * 1000, 2),
        }

    lim_left = sp.limit(expr_eval, x_sym, pt_sym, dir="-")
    lim_right = sp.limit(expr_eval, x_sym, pt_sym, dir="+")
    same_sides = bool(sp.simplify(lim_left - lim_right) == 0) if (not lim_left.has(sp.oo, -sp.oo, sp.zoo, sp.AccumBounds) and not lim_right.has(sp.oo, -sp.oo, sp.zoo, sp.AccumBounds)) else (lim_left == lim_right)
    bilateral = lim_right if same_sides else None

    try:
        direct_val = expr_eval.subs(x_sym, pt_sym)
        direct_num = _safe_float(direct_val)
    except Exception:
        direct_val = sp.nan
        direct_num = None

    # Clasificación de continuidad en x0
    if lim_left in (sp.oo, -sp.oo, sp.zoo) or lim_right in (sp.oo, -sp.oo, sp.zoo):
        continuity = "discontinuidad_infinita_asintota_vertical"
    elif not same_sides:
        continuity = "discontinuidad_de_salto"
    elif direct_num is None or (bilateral is not None and _safe_float(bilateral) is not None and abs(direct_num - _safe_float(bilateral)) > 1e-6):
        continuity = "discontinuidad_evitable_hueco"
    else:
        continuity = "continua"

    return {
        "ok": True,
        "kind": "limit",
        "expr": expr_str,
        "expr_latex": sp.latex(expr),
        "point": _round_opt(_safe_float(pt_sym)) if _safe_float(pt_sym) is not None else str(point),
        "point_latex": sp.latex(pt_sym),
        "direction": direction,
        "left_latex": sp.latex(lim_left),
        "left_numeric": _round_opt(_safe_float(lim_left)),
        "right_latex": sp.latex(lim_right),
        "right_numeric": _round_opt(_safe_float(lim_right)),
        "bilateral_exists": same_sides and not lim_right.has(sp.AccumBounds, sp.nan),
        "bilateral_latex": sp.latex(bilateral) if bilateral is not None else r"\text{No existe}",
        "bilateral_numeric": _round_opt(_safe_float(bilateral)) if bilateral is not None else None,
        "f_at_point": _round_opt(direct_num),
        "continuity": continuity,
        "verification_method": "SymPy symbolic lateral & bilateral limits",
        "compute_ms": round((time.perf_counter() - t0) * 1000, 2),
    }


def compute_derivative_analysis(
    expr_str: str,
    *,
    var: str = "x",
    order: int = 1,
    point: float | None = None,
    params: dict[str, float] | None = None,
    implicit_equation: str = "",
    include_definition_limit: bool = True,
) -> dict[str, Any]:
    """Calcula derivadas simbólicas (orden n, implícita, inversa, parciales y definición formal)."""
    t0 = time.perf_counter()
    order = max(1, min(6, int(order)))
    x_sym = sp.Symbol(var, real=True)

    # Caso derivación implícita F(x, y) = 0
    if implicit_equation.strip():
        raw_imp = implicit_equation.strip()
        if "=" in raw_imp:
            lhs_s, rhs_s = raw_imp.split("=", 1)
            lhs, _ = parse_safe_expression(lhs_s, var="x")
            rhs, _ = parse_safe_expression(rhs_s, var="x")
            F = sp.simplify(lhs - rhs)
        else:
            F, _ = parse_safe_expression(raw_imp, var="x")
        x_s, y_s = sp.Symbol("x", real=True), sp.Symbol("y", real=True)
        Fx = sp.diff(F, x_s)
        Fy = sp.diff(F, y_s)
        dy_dx = sp.simplify(-Fx / Fy) if Fy != 0 else sp.zoo
        return {
            "ok": True,
            "kind": "implicit_derivative",
            "equation_latex": f"{sp.latex(F)} = 0",
            "Fx_latex": sp.latex(Fx),
            "Fy_latex": sp.latex(Fy),
            "derivative_latex": sp.latex(dy_dx),
            "derivative_str": str(dy_dx),
            "formula_latex": r"\frac{dy}{dx} = -\frac{\partial F/\partial x}{\partial F/\partial y} = " + sp.latex(dy_dx),
            "verification_method": "SymPy implicit differentiation",
            "compute_ms": round((time.perf_counter() - t0) * 1000, 2),
        }

    expr, detected_params = parse_safe_expression(expr_str, var=var)
    expr_sub = _substitute_params(expr, params or {})
    deriv = sp.simplify(sp.diff(expr, x_sym, order))
    deriv_sub = sp.simplify(sp.diff(expr_sub, x_sym, order))

    # Reglas aplicadas inferidas estructuralmente del árbol SymPy
    rules: list[str] = []
    if isinstance(expr, sp.Add):
        rules.append("linealidad (regla de la suma)")
    if isinstance(expr, sp.Mul):
        if any(a.has(x_sym) for a in expr.args) and sum(1 for a in expr.args if a.has(x_sym)) >= 2:
            if any(isinstance(a, sp.Pow) and _safe_float(a.exp) is not None and _safe_float(a.exp) < 0 for a in expr.args):
                rules.append("regla del cociente")
            else:
                rules.append("regla del producto")
    if expr.has(sp.Pow):
        rules.append("regla de la potencia")
    if any(expr.has(fn) for fn in (sp.sin, sp.cos, sp.tan, sp.exp, sp.log, sp.sqrt)):
        rules.append("regla de la cadena y derivadas elementales")
    if not rules:
        rules.append("derivación directa")

    # Definición formal como límite del cociente incremental (solo orden 1)
    def_limit_latex = ""
    if include_definition_limit and order == 1:
        try:
            h_sym = sp.Symbol("h", real=True)
            quot = sp.simplify((expr.subs(x_sym, x_sym + h_sym) - expr) / h_sym)
            lim_res = sp.simplify(sp.limit(quot, h_sym, 0))
            def_limit_latex = (
                rf"\lim_{{h \to 0}} \frac{{f({var}+h)-f({var})}}{{h}} = \lim_{{h \to 0}} \left({sp.latex(quot)}\right) = {sp.latex(lim_res)}"
            )
        except Exception:
            def_limit_latex = ""

    at_point = None
    if point is not None:
        at_point = {
            "x0": round(float(point), 5),
            "f_x0": _round_opt(_safe_float(expr_sub.subs(x_sym, float(point)))),
            "deriv_x0": _round_opt(_safe_float(deriv_sub.subs(x_sym, float(point)))),
        }

    # Derivadas parciales y gradiente si la función tiene x e y
    grad_info = None
    if {sp.Symbol("x", real=True), sp.Symbol("y", real=True)}.issubset(expr.free_symbols):
        xs, ys = sp.Symbol("x", real=True), sp.Symbol("y", real=True)
        dfx = sp.simplify(sp.diff(expr, xs))
        dfy = sp.simplify(sp.diff(expr, ys))
        grad_info = {
            "df_dx_latex": sp.latex(dfx),
            "df_dy_latex": sp.latex(dfy),
            "gradient_latex": rf"\nabla f(x,y) = \left({sp.latex(dfx)},\; {sp.latex(dfy)}\right)",
        }

    return {
        "ok": True,
        "kind": "derivative",
        "expr": expr_str,
        "expr_latex": sp.latex(expr),
        "order": order,
        "var": var,
        "derivative_str": str(deriv),
        "derivative_latex": sp.latex(deriv),
        "rules_detected": rules,
        "definition_limit_latex": def_limit_latex,
        "at_point": at_point,
        "gradient": grad_info,
        "params_detected": detected_params,
        "verification_method": "SymPy exact symbolic differentiation",
        "compute_ms": round((time.perf_counter() - t0) * 1000, 2),
    }


@dataclass
class CalculusWorkbenchState:
    expr: str = "x**2"
    var: str = "x"
    params: dict[str, float] = field(default_factory=dict)
    x0: float = 1.0
    h: float = 1.0
    xmin: float = -5.0
    xmax: float = 5.0
    ymin: float | None = None
    ymax: float | None = None
    show_derivative: bool = True
    show_second_derivative: bool = False
    show_tangent: bool = True
    show_secant: bool = False
    show_critical: bool = True
    show_inflection: bool = False
    show_asymptotes: bool = True
    taylor_order: int = 0
    compare_exprs: list[str] = field(default_factory=list)
    highlight_region: str = "none"  # none | increasing | decreasing | concave_up | concave_down | interval:a,b
    mvt_interval: list[float] | None = None
    animation: dict[str, Any] = field(default_factory=lambda: {"active": False, "param": "h", "from": 2.0, "to": 0.02, "speed": 1.0})
    active_step_index: int = 0
    physical_context: str = ""  # ej. "kinematics" (posición/velocidad/aceleración)
    rev: int = 0

    def to_dict(self) -> dict[str, Any]:
        return {
            "expr": self.expr,
            "var": self.var,
            "params": dict(self.params),
            "x0": self.x0,
            "h": self.h,
            "xmin": self.xmin,
            "xmax": self.xmax,
            "ymin": self.ymin,
            "ymax": self.ymax,
            "show_derivative": self.show_derivative,
            "show_second_derivative": self.show_second_derivative,
            "show_tangent": self.show_tangent,
            "show_secant": self.show_secant,
            "show_critical": self.show_critical,
            "show_inflection": self.show_inflection,
            "show_asymptotes": self.show_asymptotes,
            "taylor_order": self.taylor_order,
            "compare_exprs": list(self.compare_exprs),
            "highlight_region": self.highlight_region,
            "mvt_interval": list(self.mvt_interval) if self.mvt_interval else None,
            "animation": dict(self.animation),
            "active_step_index": self.active_step_index,
            "physical_context": self.physical_context,
            "rev": self.rev,
        }


def analyze_and_build_workbench(state: CalculusWorkbenchState) -> dict[str, Any]:
    """Ejecuta el análisis simbólico + numérico completo de `state` y genera todo el payload visual y pedagógico."""
    t0 = time.perf_counter()
    expr_raw, detected_params = parse_safe_expression(state.expr, var=state.var)
    # Inicializar parámetros nuevos en 1.0 si no existían
    for p in detected_params:
        if p not in state.params:
            state.params[p] = 1.0

    # Comprobar si es función multivariable f(x, y) -> modo superficie 3D + derivadas parciales + gradiente
    x_s, y_s = sp.Symbol("x", real=True), sp.Symbol("y", real=True)
    is_multivar = x_s in expr_raw.free_symbols and y_s in expr_raw.free_symbols and state.var == "x"
    expr_sub = _substitute_params(expr_raw, state.params)

    if is_multivar:
        dfx = sp.simplify(sp.diff(expr_sub, x_s))
        dfy = sp.simplify(sp.diff(expr_sub, y_s))
        fn = sp.lambdify((x_s, y_s), expr_sub, modules=["numpy"])
        gx = np.linspace(state.xmin, state.xmax, 26)
        gy = np.linspace(state.xmin, state.xmax, 26)
        X, Y = np.meshgrid(gx, gy)
        with np.errstate(all="ignore"):
            Z = np.asarray(fn(X, Y), dtype=np.complex128)
        Zr = np.where(np.isfinite(Z.real) & (np.abs(Z.imag) < 1e-6), np.clip(Z.real, -30, 30), np.nan)
        grid_z = [[_round_opt(float(v), 4) if math.isfinite(v) else None for v in row] for row in Zr]
        return {
            "ok": True,
            "mode": "multivariable_3d",
            "state": state.to_dict(),
            "symbolic": {
                "expr_latex": sp.latex(expr_raw),
                "df_dx_latex": sp.latex(dfx),
                "df_dy_latex": sp.latex(dfy),
                "gradient_latex": rf"\nabla f(x,y) = \left({sp.latex(dfx)},\; {sp.latex(dfy)}\right)",
            },
            "surface_3d": {
                "x": [round(float(v), 4) for v in gx],
                "y": [round(float(v), 4) for v in gy],
                "z": grid_z,
            },
            "steps": [
                {"title": "Superficie multivariable", "latex": rf"f(x,y) = {sp.latex(expr_raw)}", "explanation": "Superficie tridimensional z = f(x, y) evaluada sobre el dominio seleccionado."},
                {"title": "Derivadas parciales y gradiente", "latex": rf"\nabla f(x,y) = \left({sp.latex(dfx)},\; {sp.latex(dfy)}\right)", "explanation": "El vector gradiente apunta en la dirección de máximo crecimiento de la superficie."},
            ],
            "verification_method": "SymPy symbolic partial derivatives + NumPy 3D grid",
            "compute_ms": round((time.perf_counter() - t0) * 1000, 2),
        }

    x_sym = sp.Symbol(state.var, real=True)
    f1_raw = sp.simplify(sp.diff(expr_raw, x_sym))
    f2_raw = sp.simplify(sp.diff(f1_raw, x_sym))
    f1 = sp.simplify(sp.diff(expr_sub, x_sym))
    f2 = sp.simplify(sp.diff(f1, x_sym))

    # 1. Dominio y singularidades simbólicas (asíntotas verticales / polos)
    domain_latex = r"\mathbb{R}"
    singularities_x: list[float] = []
    vertical_asymptotes: list[dict[str, Any]] = []
    try:
        dom = continuous_domain(expr_sub, x_sym, sp.S.Reals)
        domain_latex = sp.latex(dom)
    except Exception:
        pass
    try:
        # Buscar ceros del denominador para detectar asíntotas/huecos con precisión
        _, denom = sp.fraction(sp.together(expr_sub))
        if denom != 1:
            den_roots = _find_real_roots_in_interval(denom, x_sym, state.xmin, state.xmax)
            for dr in den_roots:
                sx = dr["x"]
                singularities_x.append(sx)
                lim_info = compute_limit_analysis(str(expr_sub), point=sx, var=state.var)
                vertical_asymptotes.append({
                    "x": sx,
                    "kind": lim_info["continuity"],
                    "left_latex": lim_info["left_latex"],
                    "right_latex": lim_info["right_latex"],
                })
    except Exception:
        pass

    # Asíntotas horizontales (±oo)
    horizontal_asymptotes: list[dict[str, Any]] = []
    for side_label, inf_pt in (("+oo", sp.oo), ("-oo", -sp.oo)):
        try:
            lv = sp.limit(expr_sub, x_sym, inf_pt)
            lf = _safe_float(lv)
            if lf is not None:
                if not any(abs(ha["y"] - lf) < 1e-4 for ha in horizontal_asymptotes):
                    horizontal_asymptotes.append({"y": round(lf, 5), "side": side_label, "exact_latex": sp.latex(lv)})
        except Exception:
            pass

    # 2. Muestreo seguro ante discontinuidades para f(x), f'(x), f''(x)
    f_plot = sample_curve_discontinuity_safe(expr_sub, x_sym, state.xmin, state.xmax, singularities_x=singularities_x)
    f1_plot = (
        sample_curve_discontinuity_safe(f1, x_sym, state.xmin, state.xmax, singularities_x=singularities_x)
        if state.show_derivative
        else None
    )
    f2_plot = (
        sample_curve_discontinuity_safe(f2, x_sym, state.xmin, state.xmax, singularities_x=singularities_x)
        if state.show_second_derivative
        else None
    )

    ymin = state.ymin if state.ymin is not None else f_plot["auto_ymin"]
    ymax = state.ymax if state.ymax is not None else f_plot["auto_ymax"]
    if ymax <= ymin + 0.2:
        ymin, ymax = ymin - 2.0, ymax + 2.0

    # 3. Puntos críticos, extremos locales, monotonía, concavidad e inflexión
    crit_raw = _find_real_roots_in_interval(f1, x_sym, state.xmin, state.xmax)
    critical_points: list[dict[str, Any]] = []
    for cp in crit_raw:
        cx = cp["x"]
        cy = _safe_float(expr_sub.subs(x_sym, cx))
        if cy is None:
            continue
        c2 = _safe_float(f2.subs(x_sym, cx))
        if c2 is not None and c2 > 1e-5:
            ctype = "minimo_local"
        elif c2 is not None and c2 < -1e-5:
            ctype = "maximo_local"
        else:
            # Prueba de cambio de signo de f'
            eps = max(1e-3, (state.xmax - state.xmin) * 1e-3)
            fl = _safe_float(f1.subs(x_sym, cx - eps))
            fr = _safe_float(f1.subs(x_sym, cx + eps))
            if fl is not None and fr is not None and fl < 0 < fr:
                ctype = "minimo_local"
            elif fl is not None and fr is not None and fl > 0 > fr:
                ctype = "maximo_local"
            else:
                ctype = "punto_estacionario"
        critical_points.append({
            "x": cx,
            "y": round(cy, 5),
            "type": ctype,
            "exact_latex": cp["exact_latex"],
            "method": cp["method"],
        })

    infl_raw = _find_real_roots_in_interval(f2, x_sym, state.xmin, state.xmax)
    inflection_points: list[dict[str, Any]] = []
    for ip in infl_raw:
        ix = ip["x"]
        iy = _safe_float(expr_sub.subs(x_sym, ix))
        if iy is None:
            continue
        eps = max(1e-3, (state.xmax - state.xmin) * 1e-3)
        c_l = _safe_float(f2.subs(x_sym, ix - eps))
        c_r = _safe_float(f2.subs(x_sym, ix + eps))
        if c_l is not None and c_r is not None and c_l * c_r < 0:
            inflection_points.append({
                "x": ix,
                "y": round(iy, 5),
                "exact_latex": ip["exact_latex"],
                "method": ip["method"],
            })

    # Intervalos de crecimiento / decrecimiento y concavidad dentro del viewport
    def _sign_intervals(deriv_expr: sp.Expr, split_pts: list[float]) -> tuple[list[list[float]], list[list[float]]]:
        cuts = sorted({state.xmin, state.xmax, *[p for p in split_pts if state.xmin < p < state.xmax]})
        pos_ints: list[list[float]] = []
        neg_ints: list[list[float]] = []
        for a, b in zip(cuts[:-1], cuts[1:]):
            if b - a < 1e-4:
                continue
            mid = 0.5 * (a + b)
            val = _safe_float(deriv_expr.subs(x_sym, mid))
            if val is None:
                continue
            if val > 1e-6:
                pos_ints.append([round(a, 4), round(b, 4)])
            elif val < -1e-6:
                neg_ints.append([round(a, 4), round(b, 4)])
        return pos_ints, neg_ints

    inc_intervals, dec_intervals = _sign_intervals(f1, [c["x"] for c in critical_points] + singularities_x)
    cup_intervals, cdown_intervals = _sign_intervals(f2, [p["x"] for p in inflection_points] + singularities_x)

    # 4. Recta tangente (aproximación lineal) y recta secante en x0 con incremento h
    x0 = float(state.x0)
    h = float(state.h) if abs(float(state.h)) > 1e-7 else 0.01
    y0 = _safe_float(expr_sub.subs(x_sym, x0))
    slope_tan = _safe_float(f1.subs(x_sym, x0))
    tangent_data = None
    if y0 is not None and slope_tan is not None:
        span_t = max(1.2, (state.xmax - state.xmin) * 0.42)
        xa, xb = max(state.xmin, x0 - span_t), min(state.xmax, x0 + span_t)
        ya = y0 + slope_tan * (xa - x0)
        yb = y0 + slope_tan * (xb - x0)
        lin_expr = sp.simplify(sp.Float(y0) + sp.Float(slope_tan) * (x_sym - sp.Float(x0)))
        tangent_data = {
            "x0": round(x0, 5),
            "y0": round(y0, 5),
            "slope": round(slope_tan, 5),
            "line": [[round(xa, 5), round(ya, 5)], [round(xb, 5), round(yb, 5)]],
            "equation_latex": rf"L(x) = {round(y0, 3)} + ({round(slope_tan, 3)})(x - ({round(x0, 3)}))",
            "linear_approx_str": str(lin_expr),
        }

    secant_data = None
    x1 = x0 + h
    y1 = _safe_float(expr_sub.subs(x_sym, x1))
    if y0 is not None and y1 is not None:
        slope_sec = (y1 - y0) / h
        span_s = max(abs(h) * 1.4, (state.xmax - state.xmin) * 0.35)
        xa, xb = max(state.xmin, min(x0, x1) - span_s * 0.4), min(state.xmax, max(x0, x1) + span_s * 0.4)
        ya = y0 + slope_sec * (xa - x0)
        yb = y0 + slope_sec * (xb - x0)
        secant_data = {
            "x0": round(x0, 5),
            "y0": round(y0, 5),
            "x1": round(x1, 5),
            "y1": round(y1, 5),
            "h": round(h, 6),
            "slope": round(slope_sec, 6),
            "tangent_slope": round(slope_tan, 6) if slope_tan is not None else None,
            "slope_error": round(abs(slope_sec - slope_tan), 6) if slope_tan is not None else None,
            "line": [[round(xa, 5), round(ya, 5)], [round(xb, 5), round(yb, 5)]],
        }

    # 5. Polinomio de Taylor de orden n centrado en x0 (si taylor_order > 0)
    taylor_data = None
    if state.taylor_order and state.taylor_order > 0:
        n_ord = max(1, min(9, int(state.taylor_order)))
        try:
            t_poly = sp.series(expr_sub, x_sym, x0, n_ord + 1).removeO()
            t_plot = sample_curve_discontinuity_safe(t_poly, x_sym, state.xmin, state.xmax)
            taylor_data = {
                "order": n_ord,
                "x0": round(x0, 5),
                "latex": sp.latex(t_poly),
                "segments": t_plot["segments"],
            }
        except Exception:
            taylor_data = None

    # 6. Teorema de Rolle y Teorema del Valor Medio (TVM) sobre [a, b]
    mvt_data = None
    if state.mvt_interval and len(state.mvt_interval) == 2:
        a_m, b_m = sorted([float(state.mvt_interval[0]), float(state.mvt_interval[1])])
        if b_m > a_m + 1e-5:
            has_sing_inside = any(a_m <= sx <= b_m for sx in singularities_x)
            fa = _safe_float(expr_sub.subs(x_sym, a_m))
            fb = _safe_float(expr_sub.subs(x_sym, b_m))
            if not has_sing_inside and fa is not None and fb is not None:
                avg_slope = (fb - fa) / (b_m - a_m)
                c_roots = _find_real_roots_in_interval(f1 - avg_slope, x_sym, a_m + 1e-4, b_m - 1e-4)
                is_rolle = abs(fa - fb) < 1e-4
                mvt_data = {
                    "theorem": "Rolle" if is_rolle else "Valor Medio (Lagrange)",
                    "a": round(a_m, 4),
                    "b": round(b_m, 4),
                    "fa": round(fa, 5),
                    "fb": round(fb, 5),
                    "average_slope": round(avg_slope, 5),
                    "c_points": [
                        {"c": cr["x"], "fc": _round_opt(_safe_float(expr_sub.subs(x_sym, cr["x"])))}
                        for cr in c_roots[:4]
                    ],
                    "hypotheses_met": True,
                }
            else:
                mvt_data = {
                    "theorem": "Valor Medio",
                    "a": round(a_m, 4),
                    "b": round(b_m, 4),
                    "hypotheses_met": False,
                    "reason": "Existe una discontinuidad o singularidad dentro del intervalo cerrado.",
                }

    # 7. Curvas adicionales de comparación
    comparisons: list[dict[str, Any]] = []
    for c_expr_str in state.compare_exprs[:3]:
        try:
            ce, _ = parse_safe_expression(c_expr_str, var=state.var)
            ce_sub = _substitute_params(ce, state.params)
            cp = sample_curve_discontinuity_safe(ce_sub, x_sym, state.xmin, state.xmax)
            comparisons.append({
                "expr": c_expr_str,
                "latex": sp.latex(ce),
                "segments": cp["segments"],
            })
        except Exception:
            continue

    # 8. Regiones resaltadas solicitadas
    highlighted_intervals: list[list[float]] = []
    if state.highlight_region == "increasing":
        highlighted_intervals = inc_intervals
    elif state.highlight_region == "decreasing":
        highlighted_intervals = dec_intervals
    elif state.highlight_region == "concave_up":
        highlighted_intervals = cup_intervals
    elif state.highlight_region == "concave_down":
        highlighted_intervals = cdown_intervals
    elif state.highlight_region.startswith("interval:"):
        try:
            ab = [float(p) for p in state.highlight_region.split(":", 1)[1].split(",")]
            if len(ab) == 2:
                highlighted_intervals = [[min(ab), max(ab)]]
        except Exception:
            pass

    # 9. Interpretación física opcional (cinemática / tasa de cambio dimensional)
    kinematics = None
    if state.physical_context == "kinematics" or state.var == "t":
        kinematics = {
            "position_label": f"s({state.var}) [m]",
            "velocity_label": f"v({state.var}) = s'({state.var}) [m/s]",
            "acceleration_label": f"a({state.var}) = s''({state.var}) [m/s²]",
            "at_x0": {
                "t": round(x0, 4),
                "position_m": _round_opt(y0),
                "velocity_m_s": _round_opt(slope_tan),
                "acceleration_m_s2": _round_opt(_safe_float(f2.subs(x_sym, x0))),
            },
        }

    # 10. Desarrollo matemático progresivo sincronizable por pasos
    steps = [
        {
            "id": "calc-step-1",
            "title": "Función y dominio",
            "latex": rf"f({state.var}) = {sp.latex(expr_raw)}, \quad \operatorname{{Dom}}(f) = {domain_latex}",
            "explanation": f"Función activa evaluada en [{state.xmin}, {state.xmax}] con {len(vertical_asymptotes)} singularidades detectadas en ventana.",
        },
        {
            "id": "calc-step-2",
            "title": "Primera derivada (tasa de cambio y pendiente)",
            "latex": rf"f'({state.var}) = {sp.latex(f1_raw)}",
            "explanation": (
                f"En {state.var} = {round(x0, 3)}, la función vale {round(y0, 4)} y su pendiente instantánea es f'({round(x0, 3)}) = {round(slope_tan, 4)}."
                if (y0 is not None and slope_tan is not None)
                else "Primera derivada simbólica exacta."
            ),
        },
        {
            "id": "calc-step-3",
            "title": "Segunda derivada y curvatura",
            "latex": rf"f''({state.var}) = {sp.latex(f2_raw)}",
            "explanation": f"Se detectaron {len(critical_points)} puntos críticos y {len(inflection_points)} puntos de inflexión dentro de la ventana actual.",
        },
    ]
    if tangent_data:
        steps.append({
            "id": "calc-step-4",
            "title": "Recta tangente y aproximación lineal",
            "latex": tangent_data["equation_latex"],
            "explanation": f"Recta tangente en ({tangent_data['x0']}, {tangent_data['y0']}) con pendiente {tangent_data['slope']}.",
        })

    return {
        "ok": True,
        "mode": "single_variable_2d",
        "state": state.to_dict(),
        "symbolic": {
            "expr_latex": sp.latex(expr_raw),
            "derivative_latex": sp.latex(f1_raw),
            "second_derivative_latex": sp.latex(f2_raw),
            "domain_latex": domain_latex,
            "params_detected": detected_params,
        },
        "numeric": {
            "x0": round(x0, 5),
            "f_x0": _round_opt(y0),
            "f1_x0": _round_opt(slope_tan),
            "f2_x0": _round_opt(_safe_float(f2.subs(x_sym, x0))),
            "critical_points": critical_points,
            "inflection_points": inflection_points,
            "increasing_intervals": inc_intervals,
            "decreasing_intervals": dec_intervals,
            "concave_up_intervals": cup_intervals,
            "concave_down_intervals": cdown_intervals,
            "vertical_asymptotes": vertical_asymptotes,
            "horizontal_asymptotes": horizontal_asymptotes,
            "tangent": tangent_data,
            "secant": secant_data,
            "taylor": taylor_data,
            "mvt": mvt_data,
            "kinematics": kinematics,
        },
        "plot_data": {
            "xmin": float(state.xmin),
            "xmax": float(state.xmax),
            "ymin": float(ymin),
            "ymax": float(ymax),
            "f_segments": f_plot["segments"],
            "f1_segments": f1_plot["segments"] if f1_plot else [],
            "f2_segments": f2_plot["segments"] if f2_plot else [],
            "comparisons": comparisons,
            "highlighted_intervals": highlighted_intervals,
            "highlight_kind": state.highlight_region,
        },
        "steps": steps,
        "verification_method": "SymPy exact symbolic + NumPy discontinuity-safe sampling",
        "compute_ms": round((time.perf_counter() - t0) * 1000, 2),
    }


def summarize_calculus_state_for_prompt(payload: dict[str, Any] | None) -> str:
    """Resume el estado vivo del motor de cálculo diferencial para sincronización voz ↔ pizarra (Sec. 8)."""
    if not isinstance(payload, dict) or not payload.get("ok"):
        return ""
    st = payload.get("state") or {}
    sym = payload.get("symbolic") or {}
    num = payload.get("numeric") or {}
    parts = [
        f"[Estado REAL del Motor de Cálculo Diferencial en ESTA sesión (rev={st.get('rev', 0)}, modo={payload.get('mode', '2d')}):",
        f"Función activa: f({st.get('var', 'x')}) = {st.get('expr')} (LaTeX: {sym.get('expr_latex', '')}). Parámetros: {st.get('params', {})}.",
        f"Ventana: x en [{st.get('xmin')}, {st.get('xmax')}]. Punto seleccionado: x0 = {st.get('x0')}, f(x0) = {num.get('f_x0')}, f'(x0) = {num.get('f1_x0')}, f''(x0) = {num.get('f2_x0')}.",
    ]
    if sym.get("derivative_latex"):
        parts.append(f"Derivadas exactas: f' = {sym.get('derivative_latex')}; f'' = {sym.get('second_derivative_latex')}.")
    if num.get("secant") and st.get("show_secant"):
        sc = num["secant"]
        parts.append(f"Secante activa: h = {sc['h']}, pendiente secante = {sc['slope']} (pendiente tangente = {sc['tangent_slope']}).")
    if num.get("critical_points"):
        cps = ", ".join(f"({p['x']}, {p['y']}, {p['type']})" for p in num["critical_points"][:5])
        parts.append(f"Puntos críticos en ventana: {cps}.")
    if num.get("increasing_intervals"):
        parts.append(f"Intervalos crecientes: {num['increasing_intervals']}; decrecientes: {num.get('decreasing_intervals', [])}.")
    if st.get("highlight_region") and st.get("highlight_region") != "none":
        parts.append(f"Región resaltada actualmente: {st['highlight_region']}.")
    if st.get("animation", {}).get("active"):
        parts.append(f"Animación ACTIVA sobre parámetro {st['animation'].get('param')}.")
    parts.append("Regla: refiere explícitamente estos valores reales y usa las herramientas `calculus.*` para modificar la gráfica/parámetros; nunca anuncies un cambio sin invocar la herramienta.]")
    return "\n".join(parts)
