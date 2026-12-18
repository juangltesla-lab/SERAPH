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
from sympy.calculus.util import continuous_domain, function_range
from sympy.core.relational import Relational
from sympy.parsing.sympy_parser import (
    convert_xor,
    implicit_multiplication_application,
    parse_expr,
    standard_transformations,
)

_TRANSFORMS = standard_transformations + (implicit_multiplication_application, convert_xor)

_FORBIDDEN_EXPR_RE = re.compile(
    r"(__|\b(?:import|exec|eval|open|os|sys|subprocess|lambda|getattr|setattr|delattr|globals|locals|compile|class|def|return|while|for)\b|\[|\])",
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
    "Piecewise": sp.Piecewise,
    "Eq": sp.Eq,
    "Ne": sp.Ne,
    "Lt": sp.Lt,
    "Le": sp.Le,
    "Gt": sp.Gt,
    "Ge": sp.Ge,
    "And": sp.And,
    "Or": sp.Or,
    "pi": sp.pi,
    "E": sp.E,
    "e": sp.E,
    "oo": sp.oo,
    "inf": sp.oo,
    "True": sp.S.true,
    "False": sp.S.false,
}

_PRIMARY_VARS = ("x", "y", "z", "t", "u", "v")
_PARAM_NAMES = ("a", "b", "c", "d", "k", "m", "n", "p", "q", "r", "w", "A", "B", "C", "H", "K", "omega", "alpha", "beta", "gamma", "g")


def _clean_expr_string(raw: str, *, allow_piecewise_sep: bool = False) -> str:
    s = (raw or "").strip()
    if not s:
        raise ValueError("La expresión matemática está vacía.")
    if len(s) > 360:
        raise ValueError("La expresión excede el límite seguro de 360 caracteres.")
    if _FORBIDDEN_EXPR_RE.search(s):
        raise ValueError("La expresión contiene tokens no permitidos por seguridad.")
    if not allow_piecewise_sep and ";" in s:
        raise ValueError("La expresión contiene ';' fuera de una función definida por partes.")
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
        .replace("≤", "<=")
        .replace("≥", ">=")
    )
    # Quitar prefijo tipo "f(x) =" o "y =" si el usuario escribió una asignación explícita (no "x == 0")
    s = re.sub(r"^\s*(?:[fghsyFGH]\s*\([a-zA-Z,\s]+\)|y)\s*=(?!=)\s*", "", s)
    return s.strip()


def _parse_piecewise_condition(cond_str: str, x_sym: sp.Symbol, local_dict: dict[str, Any]) -> tuple[Any, list[float]]:
    c = cond_str.strip()
    if c.lower() in {"else", "otherwise", "si no", "en otro caso", "true", "resto"}:
        return sp.S.true, []
    breakpoints: list[float] = []
    # Doble desigualdad tipo "0 <= x < 2"
    m_double = re.match(r"^\s*([^<>!=]+?)\s*(<=|<)\s*([a-zA-Z])\s*(<=|<)\s*([^<>!=]+?)\s*$", c)
    if m_double:
        a_e = parse_expr(m_double.group(1).strip(), local_dict=local_dict, transformations=_TRANSFORMS)
        b_e = parse_expr(m_double.group(5).strip(), local_dict=local_dict, transformations=_TRANSFORMS)
        v_s = sp.Symbol(m_double.group(3), real=True)
        op1 = sp.Le if m_double.group(2) == "<=" else sp.Lt
        op2 = sp.Le if m_double.group(4) == "<=" else sp.Lt
        for bp in (a_e, b_e):
            bf = _safe_float(bp)
            if bf is not None:
                breakpoints.append(bf)
        return sp.And(op1(a_e, v_s), op2(v_s, b_e)), breakpoints

    m_rel = re.match(r"^\s*([^<>!=]+?)\s*(<=|>=|==|!=|<|>)\s*([^<>!=]+?)\s*$", c)
    if not m_rel:
        raise ValueError(f"Condición por partes no válida: «{cond_str}».")
    lhs = parse_expr(m_rel.group(1).strip(), local_dict=local_dict, transformations=_TRANSFORMS)
    rhs = parse_expr(m_rel.group(3).strip(), local_dict=local_dict, transformations=_TRANSFORMS)
    op = m_rel.group(2)
    rel_map = {"<": sp.Lt, "<=": sp.Le, ">": sp.Gt, ">=": sp.Ge, "==": sp.Eq, "!=": sp.Ne}
    for side in (lhs, rhs):
        sf = _safe_float(side)
        if sf is not None:
            breakpoints.append(sf)
    return rel_map[op](lhs, rhs), breakpoints


def parse_safe_expression(raw: str, *, var: str = "x") -> tuple[sp.Expr, list[str]]:
    """Parsea y valida una expresión matemática arbitraria (incluyendo funciones por partes) sin `eval()` inseguro.

    Sintaxis por partes admitida:
    - `x < 0: x**2; x >= 0: x + 1`
    - `Piecewise((x**2, x < 0), (x + 1, True))`
    Retorna `(sympy_expr, lista_de_parametros_libres_detectados)`.
    """
    is_pw_human = (":" in (raw or "")) and (";" in (raw or ""))
    cleaned = _clean_expr_string(raw, allow_piecewise_sep=is_pw_human)
    local_dict: dict[str, Any] = dict(_ALLOWED_FUNCS)
    for name in (*_PRIMARY_VARS, *_PARAM_NAMES):
        local_dict[name] = sp.Symbol(name, real=True)
    x_sym = sp.Symbol(var, real=True)

    if is_pw_human:
        clauses = [seg.strip() for seg in cleaned.split(";") if seg.strip()]
        if len(clauses) > 8:
            raise ValueError("Máximo 8 ramas permitidas en una función por partes.")
        pw_pairs: list[tuple[sp.Expr, Any]] = []
        for cl in clauses:
            if ":" not in cl:
                raise ValueError(f"Rama por partes sin ':': «{cl}». Usa formato 'condición: expresión'.")
            cond_s, expr_s = cl.split(":", 1)
            cond_sym, _ = _parse_piecewise_condition(cond_s, x_sym, local_dict)
            val_sym = parse_expr(expr_s.strip(), local_dict=local_dict, transformations=_TRANSFORMS, evaluate=True)
            pw_pairs.append((sp.sympify(val_sym), cond_sym))
        expr = sp.Piecewise(*pw_pairs)
    else:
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


def extract_piecewise_breakpoints(expr: sp.Expr, x_sym: sp.Symbol) -> list[float]:
    """Extrae puntos de quiebre reales de una expresión `Piecewise` para cortar la curva y dibujar círculos abiertos/cerrados."""
    pts: list[float] = []
    if not expr.has(sp.Piecewise):
        return pts
    for pw in expr.atoms(sp.Piecewise):
        for _, cond in pw.args:
            for rel in cond.atoms(Relational):
                for side in (rel.lhs, rel.rhs):
                    if not side.has(x_sym):
                        v = _safe_float(side)
                        if v is not None and not any(abs(v - p) < 1e-6 for p in pts):
                            pts.append(round(v, 5))
    pts.sort()
    return pts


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
        is_osc = bool(lim_val.has(sp.AccumBounds))
        # Tabla numérica hacia ±infinito
        inf_sign = 1.0 if pt_sym == sp.oo else -1.0
        approach_rows = []
        for mag in (10.0, 100.0, 1000.0, 10000.0, 100000.0):
            xv = inf_sign * mag
            yv = _round_opt(_safe_float(expr_eval.subs(x_sym, xv)), 6)
            approach_rows.append({"x": xv, "fx": yv})
        return {
            "ok": True,
            "kind": "limit_at_infinity",
            "expr": expr_str,
            "expr_latex": sp.latex(expr),
            "point": str(point),
            "point_latex": r"\infty" if pt_sym == sp.oo else r"-\infty",
            "limit_latex": r"\text{Oscila sin límite}" if is_osc else sp.latex(lim_val),
            "limit_numeric": _round_opt(_safe_float(lim_val)),
            "exists": not lim_val.has(sp.AccumBounds, sp.nan),
            "oscillatory": is_osc,
            "horizontal_asymptote": _round_opt(_safe_float(lim_val)),
            "approach_table": approach_rows,
            "verification_method": "SymPy symbolic limit at infinity",
            "compute_ms": round((time.perf_counter() - t0) * 1000, 2),
        }

    # Detectar forma indeterminada antes de simplificar (0/0, oo/oo, etc.)
    indeterminate_form = ""
    try:
        num_e, den_e = sp.fraction(expr_eval)
        if den_e != 1:
            n_at = num_e.subs(x_sym, pt_sym)
            d_at = den_e.subs(x_sym, pt_sym)
            if n_at == 0 and d_at == 0:
                indeterminate_form = "0/0"
            elif n_at in (sp.oo, -sp.oo, sp.zoo) and d_at in (sp.oo, -sp.oo, sp.zoo):
                indeterminate_form = "∞/∞"
    except Exception:
        pass

    def _lateral_limit(expr_e: sp.Expr, side: str) -> sp.Expr:
        if expr_e.has(sp.Piecewise):
            pt_f = _safe_float(pt_sym)
            if pt_f is not None:
                probe = pt_f - 1e-6 if side == "-" else pt_f + 1e-6
                for pw in expr_e.atoms(sp.Piecewise):
                    chosen = None
                    for b_expr, b_cond in pw.args:
                        try:
                            if bool(b_cond.subs(x_sym, probe)):
                                chosen = b_expr
                                break
                        except Exception:
                            continue
                    if chosen is not None:
                        expr_e = expr_e.subs(pw, chosen)
        return sp.limit(expr_e, x_sym, pt_sym, dir=side)

    lim_left = _lateral_limit(expr_eval, "-")
    lim_right = _lateral_limit(expr_eval, "+")
    is_osc = bool(lim_left.has(sp.AccumBounds) or lim_right.has(sp.AccumBounds))
    same_sides = (
        False
        if is_osc
        else (
            bool(sp.simplify(lim_left - lim_right) == 0)
            if (not lim_left.has(sp.oo, -sp.oo, sp.zoo, sp.AccumBounds) and not lim_right.has(sp.oo, -sp.oo, sp.zoo, sp.AccumBounds))
            else (lim_left == lim_right)
        )
    )
    bilateral = lim_right if same_sides else None

    try:
        direct_val = expr_eval.subs(x_sym, pt_sym)
        direct_num = _safe_float(direct_val)
    except Exception:
        direct_val = sp.nan
        direct_num = None

    # Clasificación rigurosa de continuidad en x0 (jamás confundir existencia de límite con continuidad)
    if is_osc:
        continuity = "discontinuidad_esencial_oscilatoria"
    elif lim_left in (sp.oo, -sp.oo, sp.zoo) or lim_right in (sp.oo, -sp.oo, sp.zoo):
        continuity = "discontinuidad_infinita_asintota_vertical"
    elif not same_sides:
        continuity = "discontinuidad_de_salto"
    elif direct_num is None or (bilateral is not None and _safe_float(bilateral) is not None and abs(direct_num - _safe_float(bilateral)) > 1e-6):
        continuity = "discontinuidad_evitable_hueco"
    else:
        continuity = "continua"

    pt_num = _safe_float(pt_sym)
    approach_table: list[dict[str, Any]] = []
    if pt_num is not None:
        for delta_step in (0.5, 0.1, 0.01, 0.001, 0.0001):
            xl = pt_num - delta_step
            xr = pt_num + delta_step
            fl = _round_opt(_safe_float(expr_eval.subs(x_sym, xl)), 6)
            fr = _round_opt(_safe_float(expr_eval.subs(x_sym, xr)), 6)
            approach_table.append({
                "delta": delta_step,
                "x_left": round(xl, 6),
                "f_left": fl,
                "x_right": round(xr, 6),
                "f_right": fr,
            })

    bilateral_finite = same_sides and not is_osc and (bilateral is not None) and (_safe_float(bilateral) is not None)
    return {
        "ok": True,
        "kind": "limit",
        "expr": expr_str,
        "expr_latex": sp.latex(expr),
        "point": _round_opt(pt_num) if pt_num is not None else str(point),
        "point_latex": sp.latex(pt_sym),
        "direction": direction,
        "indeterminate_form": indeterminate_form,
        "oscillatory": is_osc,
        "left_latex": r"\text{Oscila}" if lim_left.has(sp.AccumBounds) else sp.latex(lim_left),
        "left_numeric": _round_opt(_safe_float(lim_left)),
        "right_latex": r"\text{Oscila}" if lim_right.has(sp.AccumBounds) else sp.latex(lim_right),
        "right_numeric": _round_opt(_safe_float(lim_right)),
        "bilateral_exists": same_sides and not is_osc and not lim_right.has(sp.AccumBounds, sp.nan),
        "bilateral_finite": bilateral_finite,
        "bilateral_latex": sp.latex(bilateral) if (bilateral is not None and not is_osc) else r"\text{No existe}",
        "bilateral_numeric": _round_opt(_safe_float(bilateral)) if (bilateral is not None and not is_osc) else None,
        "f_at_point": _round_opt(direct_num),
        "is_continuous": continuity == "continua",
        "continuity": continuity,
        "approach_table": approach_table,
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


VALID_LAB_MODES = (
    "explore",
    "transformations",
    "limits",
    "derivatives",
    "optimization",
    "approximations",
    "simulation",
    "multivariable",
)

VALID_TRANSFORM_KINDS = (
    "affine",         # g(x) = A * f(B*(x - H)) + K
    "abs_outer",      # g(x) = |f(x)|
    "abs_inner",      # g(x) = f(|x|)
    "compose",        # g(x) = f(u(x))
    "compose_outer",  # g(x) = u(f(x))
    "inverse",        # g(x) = f^{-1}(x) cuando exista / curva reflejada (y, x)
    "sum",            # g(x) = f(x) + q(x)
    "product",        # g(x) = f(x) * q(x)
    "quotient",       # g(x) = f(x) / q(x)
    "nonlinear_arg",  # g(x) = f(u(x)) con argumento no lineal
)


@dataclass
class CalculusWorkbenchState:
    expr: str = "x**2"
    var: str = "x"
    lab_mode: str = "explore"  # explore | transformations | limits | derivatives | optimization | approximations | simulation | multivariable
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
    taylor_orders: list[int] = field(default_factory=list)
    compare_exprs: list[str] = field(default_factory=list)
    highlight_region: str = "none"  # none | increasing | decreasing | concave_up | concave_down | interval:a,b
    mvt_interval: list[float] | None = None
    opt_interval: list[float] | None = None
    # Laboratorio Universal de Transformaciones
    transform_enabled: bool = False
    transform_kind: str = "affine"
    transform_A: float = 1.0
    transform_B: float = 1.0
    transform_H: float = 0.0
    transform_K: float = 0.0
    transform_aux_expr: str = "x**2"
    # Laboratorio Universal de Límites + Épsilon-Delta
    limit_point: str = "0"
    limit_delta_left: float = 0.5
    limit_delta_right: float = 0.5
    epsilon_delta_enabled: bool = False
    epsilon: float = 0.5
    delta: float = 0.25
    animation: dict[str, Any] = field(
        default_factory=lambda: {"active": False, "param": "h", "from": 2.0, "to": 0.02, "speed": 1.0, "direction": "forward"}
    )
    active_step_index: int = 0
    physical_context: str = ""  # ej. "kinematics" (posición/velocidad/aceleración)
    rev: int = 0

    def to_dict(self) -> dict[str, Any]:
        return {
            "expr": self.expr,
            "var": self.var,
            "lab_mode": self.lab_mode if self.lab_mode in VALID_LAB_MODES else "explore",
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
            "taylor_orders": list(self.taylor_orders),
            "compare_exprs": list(self.compare_exprs),
            "highlight_region": self.highlight_region,
            "mvt_interval": list(self.mvt_interval) if self.mvt_interval else None,
            "opt_interval": list(self.opt_interval) if self.opt_interval else None,
            "transform_enabled": bool(self.transform_enabled or self.lab_mode == "transformations"),
            "transform_kind": self.transform_kind if self.transform_kind in VALID_TRANSFORM_KINDS else "affine",
            "transform_A": float(self.transform_A),
            "transform_B": float(self.transform_B),
            "transform_H": float(self.transform_H),
            "transform_K": float(self.transform_K),
            "transform_aux_expr": self.transform_aux_expr,
            "limit_point": str(self.limit_point),
            "limit_delta_left": float(self.limit_delta_left),
            "limit_delta_right": float(self.limit_delta_right),
            "epsilon_delta_enabled": bool(self.epsilon_delta_enabled),
            "epsilon": float(self.epsilon),
            "delta": float(self.delta),
            "animation": dict(self.animation),
            "active_step_index": self.active_step_index,
            "physical_context": self.physical_context,
            "rev": self.rev,
        }


def _build_transformation_lab(
    expr_sub: sp.Expr,
    x_sym: sp.Symbol,
    state: CalculusWorkbenchState,
) -> dict[str, Any]:
    """Laboratorio Universal de Transformaciones: g(x) = A f(B(x - H)) + K y transformaciones no afines."""
    kind = state.transform_kind if state.transform_kind in VALID_TRANSFORM_KINDS else "affine"
    A = float(state.transform_A)
    B = float(state.transform_B)
    H = float(state.transform_H)
    K = float(state.transform_K)
    notes: list[str] = []
    degenerate = False
    g_expr: sp.Expr | None = None
    formula_symbolic_latex = ""
    inverse_curve_segments: list[list[list[float]]] = []

    if kind == "affine":
        if abs(A) < 1e-9:
            degenerate = True
            notes.append(f"Caso degenerado: A = 0 colapsa la función a la constante g({state.var}) = {round(K, 4)}.")
        if abs(B) < 1e-9:
            degenerate = True
            notes.append(f"Caso degenerado: B = 0 fija el argumento en 0, produciendo la constante g({state.var}) = A·f(0) + K.")
        if A < 0:
            notes.append("Reflexión respecto al eje horizontal (A < 0).")
        if B < 0:
            notes.append("Reflexión respecto al eje vertical (B < 0).")
        if abs(H) > 1e-6:
            notes.append(f"Traslación horizontal {'derecha' if H > 0 else 'izquierda'} de |H| = {round(abs(H), 3)}.")
        if abs(K) > 1e-6:
            notes.append(f"Traslación vertical hacia {'arriba' if K > 0 else 'abajo'} de |K| = {round(abs(K), 3)}.")
        if abs(abs(A) - 1.0) > 1e-6 and abs(A) >= 1e-9:
            notes.append(f"{'Dilatación' if abs(A) > 1 else 'Compresión'} vertical / cambio de amplitud por |A| = {round(abs(A), 3)}.")
        if abs(abs(B) - 1.0) > 1e-6 and abs(B) >= 1e-9:
            notes.append(f"{'Compresión' if abs(B) > 1 else 'Dilatación'} horizontal / cambio de frecuencia por |B| = {round(abs(B), 3)}.")
        inner = sp.Float(B) * (x_sym - sp.Float(H))
        g_expr = sp.Float(A) * expr_sub.subs(x_sym, inner) + sp.Float(K)
        formula_symbolic_latex = (
            rf"g({state.var}) = {round(A, 3)}\,f\!\left({round(B, 3)}({state.var} - ({round(H, 3)}))\right) + ({round(K, 3)})"
        )
    elif kind == "abs_outer":
        g_expr = sp.Abs(expr_sub)
        formula_symbolic_latex = rf"g({state.var}) = \left|f({state.var})\right|"
        notes.append("Refleja hacia arriba toda porción donde f(x) < 0; puede introducir esquinas no derivables en las raíces de f.")
    elif kind == "abs_inner":
        g_expr = expr_sub.subs(x_sym, sp.Abs(x_sym))
        formula_symbolic_latex = rf"g({state.var}) = f\!\left(|{state.var}|\right)"
        notes.append("Simetriza la gráfica respecto al eje vertical (función par construida desde la rama x ≥ 0).")
    elif kind in {"compose", "compose_outer", "sum", "product", "quotient", "nonlinear_arg"}:
        aux_raw = (state.transform_aux_expr or "x**2").strip()
        try:
            q_expr, _ = parse_safe_expression(aux_raw, var=state.var)
            q_sub = _substitute_params(q_expr, state.params)
        except Exception:
            q_sub = x_sym**2
        if kind in {"compose", "nonlinear_arg"}:
            g_expr = expr_sub.subs(x_sym, q_sub)
            formula_symbolic_latex = rf"g({state.var}) = f\!\left({sp.latex(q_sub)}\right)"
            notes.append("Composición / transformación no lineal del argumento; el dominio requiere que u(x) pertenezca al dominio de f.")
        elif kind == "compose_outer":
            g_expr = q_sub.subs(x_sym, expr_sub)
            formula_symbolic_latex = rf"g({state.var}) = u\!\left(f({state.var})\right), \quad u({state.var}) = {sp.latex(q_sub)}"
        elif kind == "sum":
            g_expr = expr_sub + q_sub
            formula_symbolic_latex = rf"g({state.var}) = f({state.var}) + \left({sp.latex(q_sub)}\right)"
        elif kind == "product":
            g_expr = expr_sub * q_sub
            formula_symbolic_latex = rf"g({state.var}) = f({state.var}) \cdot \left({sp.latex(q_sub)}\right)"
        else:
            g_expr = expr_sub / q_sub
            formula_symbolic_latex = rf"g({state.var}) = \frac{{f({state.var})}}{{{sp.latex(q_sub)}}}"
            notes.append("Cociente de funciones: se excluyen del dominio los ceros del denominador q(x) = 0.")
    elif kind == "inverse":
        y_tmp = sp.Symbol("_y_inv", real=True)
        formula_symbolic_latex = rf"g({state.var}) = f^{{-1}}({state.var})"
        # Reflejar geométricamente la curva f(x) sobre y = x para visualizar siempre la relación inversa
        orig_pts = sample_curve_discontinuity_safe(expr_sub, x_sym, state.xmin, state.xmax)
        for seg in orig_pts["segments"]:
            reflected = [[pt[1], pt[0]] for pt in seg if state.xmin - 10 <= pt[1] <= state.xmax + 10]
            if len(reflected) >= 2:
                inverse_curve_segments.append(reflected)
        try:
            sols = sp.solve(sp.Eq(expr_sub, y_tmp), x_sym)
            real_branch = None
            for cand in sols:
                if not cand.has(sp.I):
                    real_branch = cand.subs(y_tmp, x_sym)
                    break
            if real_branch is not None:
                g_expr = sp.simplify(real_branch)
                if len(sols) > 1:
                    notes.append("f no es globalmente inyectiva en ℝ: se muestra la rama principal real y la reflexión completa respecto a y = x.")
                else:
                    notes.append("Función inversa exacta obtenida por reflexión simétrica respecto a la diagonal y = x.")
            else:
                notes.append("Inversa simbólica cerrada no disponible; se muestra la reflexión geométrica exacta (y, x) respecto a y = x.")
        except Exception:
            notes.append("Inversa simbólica cerrada no disponible; se muestra la reflexión geométrica exacta (y, x) respecto a y = x.")

    g_domain_latex = r"\mathbb{R}"
    g_range_latex = ""
    g_deriv_latex = ""
    g_expr_latex = ""
    g_segments: list[list[list[float]]] = list(inverse_curve_segments)
    g_crit: list[dict[str, Any]] = []
    g_roots: list[float] = []
    g_y_int: float | None = None
    g_asymptotes_v: list[float] = []

    if g_expr is not None:
        try:
            g_simp = sp.simplify(g_expr)
        except Exception:
            g_simp = g_expr
        g_expr_latex = sp.latex(g_simp)
        try:
            g_domain_latex = sp.latex(continuous_domain(g_simp, x_sym, sp.S.Reals))
        except Exception:
            pass
        try:
            rng = function_range(g_simp, x_sym, sp.S.Reals)
            g_range_latex = sp.latex(rng)
        except Exception:
            g_range_latex = ""
        try:
            g1 = sp.simplify(sp.diff(g_simp, x_sym))
            g_deriv_latex = sp.latex(g1)
        except Exception:
            g1 = None
        try:
            _, g_den = sp.fraction(sp.together(g_simp))
            if g_den != 1:
                g_asymptotes_v = [r["x"] for r in _find_real_roots_in_interval(g_den, x_sym, state.xmin, state.xmax)]
        except Exception:
            pass
        if not g_segments:
            g_plot = sample_curve_discontinuity_safe(g_simp, x_sym, state.xmin, state.xmax, singularities_x=g_asymptotes_v)
            g_segments = g_plot["segments"]
        g_roots = [r["x"] for r in _find_real_roots_in_interval(g_simp, x_sym, state.xmin, state.xmax)][:8]
        g_y_int = _round_opt(_safe_float(g_simp.subs(x_sym, 0.0)))
        if g1 is not None and not degenerate:
            for r in _find_real_roots_in_interval(g1, x_sym, state.xmin, state.xmax)[:6]:
                gy = _round_opt(_safe_float(g_simp.subs(x_sym, r["x"])))
                if gy is not None:
                    g_crit.append({"x": r["x"], "y": gy})

    return {
        "enabled": True,
        "kind": kind,
        "A": A,
        "B": B,
        "H": H,
        "K": K,
        "aux_expr": state.transform_aux_expr,
        "degenerate": degenerate,
        "notes": notes,
        "formula_symbolic_latex": formula_symbolic_latex,
        "g_expr_latex": g_expr_latex or formula_symbolic_latex,
        "g_deriv_latex": g_deriv_latex,
        "g_domain_latex": g_domain_latex,
        "g_range_latex": g_range_latex,
        "g_roots": g_roots,
        "g_y_intercept": g_y_int,
        "g_critical_points": g_crit,
        "g_vertical_asymptotes": g_asymptotes_v,
        "g_segments": g_segments,
    }


def _build_limits_lab(
    expr_sub: sp.Expr,
    x_sym: sp.Symbol,
    state: CalculusWorkbenchState,
) -> dict[str, Any]:
    """Laboratorio Universal de Límites + exploración interactiva épsilon-delta."""
    lim_res = compute_limit_analysis(state.expr, point=state.limit_point, var=state.var, params=state.params)
    dl = max(1e-6, min(4.0, abs(float(state.limit_delta_left or 0.5))))
    dr = max(1e-6, min(4.0, abs(float(state.limit_delta_right or 0.5))))
    pt_num = _safe_float(lim_res.get("point")) if lim_res.get("kind") == "limit" else None

    live_left = None
    live_right = None
    open_circles: list[dict[str, float]] = []
    closed_circles: list[dict[str, float]] = []

    if pt_num is not None:
        xl = pt_num - dl
        xr = pt_num + dr
        fl = _round_opt(_safe_float(expr_sub.subs(x_sym, xl)), 6)
        fr = _round_opt(_safe_float(expr_sub.subs(x_sym, xr)), 6)
        live_left = {"x": round(xl, 6), "y": fl, "delta": round(dl, 6)}
        live_right = {"x": round(xr, 6), "y": fr, "delta": round(dr, 6)}

        f_at = lim_res.get("f_at_point")
        l_num = lim_res.get("left_numeric")
        r_num = lim_res.get("right_numeric")
        if f_at is not None:
            closed_circles.append({"x": pt_num, "y": f_at})
        if lim_res.get("continuity") == "discontinuidad_evitable_hueco" and lim_res.get("bilateral_numeric") is not None:
            open_circles.append({"x": pt_num, "y": lim_res["bilateral_numeric"]})
        elif lim_res.get("continuity") == "discontinuidad_de_salto":
            if l_num is not None and (f_at is None or abs(l_num - f_at) > 1e-5):
                open_circles.append({"x": pt_num, "y": l_num})
            if r_num is not None and (f_at is None or abs(r_num - f_at) > 1e-5):
                open_circles.append({"x": pt_num, "y": r_num})

    # Modo avanzado épsilon-delta (exploración visual y numérica, nunca presentada como demostración formal universal)
    eps_delta_info = None
    if state.epsilon_delta_enabled and pt_num is not None and lim_res.get("bilateral_numeric") is not None:
        L = float(lim_res["bilateral_numeric"])
        eps = max(1e-4, float(state.epsilon or 0.5))
        dlt = max(1e-5, float(state.delta or 0.25))
        xs_test = np.concatenate([
            np.linspace(pt_num - dlt, pt_num - max(1e-6, dlt * 1e-3), 60),
            np.linspace(pt_num + max(1e-6, dlt * 1e-3), pt_num + dlt, 60),
        ])
        fn = sp.lambdify(x_sym, expr_sub, modules=["numpy"])
        with np.errstate(all="ignore"):
            raw_v = np.asarray(fn(xs_test), dtype=np.complex128)
        valid = np.isfinite(raw_v.real) & (np.abs(raw_v.imag) < 1e-6)
        errs = np.abs(raw_v.real[valid] - L) if np.any(valid) else np.array([])
        max_err = round(float(np.max(errs)), 6) if errs.size > 0 else None
        within = bool(max_err is not None and max_err < eps)
        eps_delta_info = {
            "enabled": True,
            "x0": pt_num,
            "L": L,
            "epsilon": round(eps, 5),
            "delta": round(dlt, 5),
            "sampled_points": int(errs.size),
            "max_observed_error": max_err,
            "all_sampled_within_epsilon": within,
            "formal_disclaimer": (
                "Exploración visual y numérica sobre muestras en (x₀ − δ, x₀ + δ) \\ {x₀}: "
                "sirve para construir intuición y detectar fallos, pero no sustituye una demostración analítica formal universal."
            ),
        }

    return {
        "analysis": lim_res,
        "live_left": live_left,
        "live_right": live_right,
        "open_circles": open_circles,
        "closed_circles": closed_circles,
        "epsilon_delta": eps_delta_info,
    }


def _check_derivatives(expr, d1, d2, symbol, lo, hi):
    """Cross-check the CAS curves independently at interior samples, not the prose."""
    try:
        x = np.linspace(float(lo), float(hi), 19)[1:-1]
        h = 1e-4 * np.maximum(1., np.abs(x))
        fn = sp.lambdify(symbol, expr, modules=["numpy"])
        with np.errstate(all="ignore"):
            low, mid, high = fn(x-h), fn(x), fn(x+h)
            ref1 = (high-low)/(2*h)
            ref2 = (high-2*mid+low)/(h*h)
            a, b = sp.lambdify(symbol, (d1, d2), modules=["numpy"])(x)
            valid = np.isfinite(a) & np.isfinite(b) & np.isfinite(ref1) & np.isfinite(ref2)
            agree = np.isclose(ref1, a, rtol=2e-4, atol=1e-6) & np.isclose(ref2, b, rtol=2e-3, atol=1e-5)
        count = int(np.count_nonzero(valid))
        return {"samples": count, "passed": bool(count >= 5 and np.all(agree[valid]))}
    except (ValueError, TypeError, ArithmeticError, NameError, NotImplementedError):
        return {"samples": 0, "passed": False}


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
        fxx = sp.simplify(sp.diff(dfx, x_s))
        fxy = sp.simplify(sp.diff(dfx, y_s))
        fyy = sp.simplify(sp.diff(dfy, y_s))
        det_h_sym = sp.simplify(fxx * fyy - fxy ** 2)
        hess_mat = sp.Matrix([[fxx, fxy], [fxy, fyy]])

        x0_m = float(state.x0)
        y0_m = float(state.params.get("y0", 0.0))
        subs_mv = {x_s: x0_m, y_s: y0_m}
        try:
            z0_m = float(expr_sub.evalf(subs=subs_mv))
            gx_m = float(dfx.evalf(subs=subs_mv))
            gy_m = float(dfy.evalf(subs=subs_mv))
            fxx_m = float(fxx.evalf(subs=subs_mv))
            fxy_m = float(fxy.evalf(subs=subs_mv))
            fyy_m = float(fyy.evalf(subs=subs_mv))
            det_m = fxx_m * fyy_m - fxy_m * fxy_m
        except Exception:
            z0_m = gx_m = gy_m = fxx_m = fxy_m = fyy_m = det_m = 0.0
        grad_norm_m = math.hypot(gx_m, gy_m)
        if grad_norm_m < 1e-4:
            if det_m > 1e-6 and fxx_m > 0:
                mv_cls = "Mínimo local"
            elif det_m > 1e-6 and fxx_m < 0:
                mv_cls = "Máximo local"
            elif det_m < -1e-6:
                mv_cls = "Punto silla"
            else:
                mv_cls = "Crítico degenerado"
        else:
            mv_cls = "Punto regular"
        c0_m = z0_m - gx_m * x0_m - gy_m * y0_m
        tp_txt = f"z = {gx_m:.3g}x + {gy_m:.3g}y + {c0_m:.3g}".replace("+ -", "- ")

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
                "hessian_latex": rf"H(x,y) = {sp.latex(hess_mat)}",
                "det_hessian_latex": rf"\det H = {sp.latex(det_h_sym)}",
            },
            "multivariable_numeric": {
                "x0": round(x0_m, 4),
                "y0": round(y0_m, 4),
                "z0": round(z0_m, 4),
                "gx": round(gx_m, 4),
                "gy": round(gy_m, 4),
                "grad_norm": round(grad_norm_m, 4),
                "det_hessian": round(det_m, 4),
                "classification": mv_cls,
                "tangent_plane_text": tp_txt,
            },
            "surface_3d": {
                "x": [round(float(v), 4) for v in gx],
                "y": [round(float(v), 4) for v in gy],
                "z": grid_z,
            },
            "steps": [
                {"title": "Superficie multivariable", "latex": rf"f(x,y) = {sp.latex(expr_raw)}", "explanation": "Superficie tridimensional z = f(x, y) evaluada sobre el dominio seleccionado."},
                {"title": "Derivadas parciales y gradiente", "latex": rf"\nabla f(x,y) = \left({sp.latex(dfx)},\; {sp.latex(dfy)}\right)", "explanation": f"En ({x0_m:g}, {y0_m:g}): ∇f = ({gx_m:.3g}, {gy_m:.3g})."},
                {"title": "Plano tangente y Hessiano", "latex": rf"H(x,y) = {sp.latex(hess_mat)},\quad \det H = {sp.latex(det_h_sym)}", "explanation": f"Plano tangente: {tp_txt}. Clasificación: {mv_cls}."},
            ],
            "verification_method": "SymPy symbolic partials + Hessian + tangent plane + NumPy 3D grid",
            "compute_ms": round((time.perf_counter() - t0) * 1000, 2),
        }

    x_sym = sp.Symbol(state.var, real=True)
    f1_raw = sp.simplify(sp.diff(expr_raw, x_sym))
    f2_raw = sp.simplify(sp.diff(f1_raw, x_sym))
    f1 = sp.simplify(sp.diff(expr_sub, x_sym))
    f2 = sp.simplify(sp.diff(f1, x_sym))

    # 1. Dominio, rango, singularidades y puntos de quiebre por partes
    domain_latex = r"\mathbb{R}"
    range_latex = ""
    singularities_x: list[float] = list(extract_piecewise_breakpoints(expr_sub, x_sym))
    vertical_asymptotes: list[dict[str, Any]] = []
    open_circles: list[dict[str, float]] = []
    closed_circles: list[dict[str, float]] = []
    try:
        dom = continuous_domain(expr_sub, x_sym, sp.S.Reals)
        domain_latex = sp.latex(dom)
    except Exception:
        pass
    try:
        if not expr_sub.has(sp.Piecewise):
            rng = function_range(expr_sub, x_sym, sp.S.Reals)
            range_latex = sp.latex(rng)
    except Exception:
        range_latex = ""
    try:
        # Buscar ceros del denominador para detectar asíntotas/huecos con precisión
        _, denom = sp.fraction(sp.together(expr_sub))
        if denom != 1:
            den_roots = _find_real_roots_in_interval(denom, x_sym, state.xmin, state.xmax)
            for dr in den_roots:
                sx = dr["x"]
                if not any(abs(sx - existing) < 1e-4 for existing in singularities_x):
                    singularities_x.append(sx)
                lim_info = compute_limit_analysis(str(expr_sub), point=sx, var=state.var)
                vertical_asymptotes.append({
                    "x": sx,
                    "kind": lim_info["continuity"],
                    "left_latex": lim_info["left_latex"],
                    "right_latex": lim_info["right_latex"],
                })
                if lim_info["continuity"] == "discontinuidad_evitable_hueco" and lim_info.get("bilateral_numeric") is not None:
                    open_circles.append({"x": sx, "y": lim_info["bilateral_numeric"]})
    except Exception:
        pass
    # Puntos abiertos/cerrados en quiebres de funciones por partes
    if expr_sub.has(sp.Piecewise):
        for bp in extract_piecewise_breakpoints(expr_sub, x_sym):
            if not (state.xmin <= bp <= state.xmax):
                continue
            lim_bp = compute_limit_analysis(state.expr, point=bp, var=state.var, params=state.params)
            f_bp = lim_bp.get("f_at_point")
            if f_bp is not None:
                closed_circles.append({"x": bp, "y": f_bp})
            for side_v in (lim_bp.get("left_numeric"), lim_bp.get("right_numeric")):
                if side_v is not None and (f_bp is None or abs(side_v - f_bp) > 1e-4):
                    if not any(abs(oc["x"] - bp) < 1e-4 and abs(oc["y"] - side_v) < 1e-4 for oc in open_circles):
                        open_circles.append({"x": bp, "y": side_v})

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
    flat_second_deriv_points: list[dict[str, Any]] = []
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
        else:
            # Rigor matemático: f''(c) = 0 SIN cambio de signo de concavidad NO es punto de inflexión (ej. x^4 en 0)
            flat_second_deriv_points.append({
                "x": ix,
                "y": round(iy, 5),
                "note": "f''(x) = 0 sin cambio de signo de concavidad: NO es punto de inflexión.",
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

    # 9b. Propiedades globales (raíces, intersección Y, paridad, periodicidad, extremos absolutos y curvatura geométrica)
    roots_in_window = _find_real_roots_in_interval(expr_sub, x_sym, state.xmin, state.xmax)[:10]
    y_intercept = _round_opt(_safe_float(expr_sub.subs(x_sym, 0.0)))
    parity = "ni par ni impar"
    try:
        if not expr_sub.has(sp.Piecewise):
            f_neg = expr_sub.subs(x_sym, -x_sym)
            if sp.simplify(f_neg - expr_sub) == 0:
                parity = "par"
            elif sp.simplify(f_neg + expr_sub) == 0:
                parity = "impar"
    except Exception:
        pass
    period_str = ""
    try:
        if not expr_sub.has(sp.Piecewise):
            per = sp.periodicity(expr_sub, x_sym)
            if per is not None and per != 0:
                period_str = sp.latex(per)
    except Exception:
        period_str = ""

    # Curvatura geométrica κ(x0) = |f''(x0)| / (1 + f'(x0)^2)^(3/2) — estrictamente diferenciada de f''(x0)
    f2_x0_val = _safe_float(f2.subs(x_sym, x0))
    curvature_k = None
    curvature_radius = None
    if slope_tan is not None and f2_x0_val is not None:
        denom_k = (1.0 + slope_tan * slope_tan) ** 1.5
        if denom_k > 1e-12:
            curvature_k = round(abs(f2_x0_val) / denom_k, 6)
            curvature_radius = round(1.0 / curvature_k, 5) if curvature_k > 1e-6 else None

    # Extremos absolutos en intervalo cerrado [a, b] (modo Optimización o ventana actual)
    opt_ab = state.opt_interval if (state.opt_interval and len(state.opt_interval) == 2) else [state.xmin, state.xmax]
    oa, ob = sorted([float(opt_ab[0]), float(opt_ab[1])])
    abs_candidates: list[dict[str, Any]] = []
    for cand_x, src in [(oa, "extremo_izquierdo"), (ob, "extremo_derecho")] + [(cp["x"], cp["type"]) for cp in critical_points if oa <= cp["x"] <= ob]:
        cy = _safe_float(expr_sub.subs(x_sym, cand_x))
        if cy is not None:
            abs_candidates.append({"x": round(cand_x, 5), "y": round(cy, 5), "source": src})
    abs_min = min(abs_candidates, key=lambda c: c["y"]) if abs_candidates else None
    abs_max = max(abs_candidates, key=lambda c: c["y"]) if abs_candidates else None

    # Comparación multi-orden de polinomios de Taylor (modo Aproximaciones)
    taylor_comparisons: list[dict[str, Any]] = []
    orders_req = [int(o) for o in (state.taylor_orders or []) if 1 <= int(o) <= 9]
    if state.lab_mode == "approximations" and not orders_req:
        orders_req = [1, 3, 5]
    for n_ord in orders_req[:4]:
        try:
            tp = sp.series(expr_sub, x_sym, x0, n_ord + 1).removeO()
            tp_plot = sample_curve_discontinuity_safe(tp, x_sym, state.xmin, state.xmax)
            test_x = x0 + 0.5
            f_test = _safe_float(expr_sub.subs(x_sym, test_x))
            t_test = _safe_float(tp.subs(x_sym, test_x))
            err_half = round(abs(f_test - t_test), 6) if (f_test is not None and t_test is not None) else None
            taylor_comparisons.append({
                "order": n_ord,
                "latex": sp.latex(tp),
                "segments": tp_plot["segments"],
                "error_at_x0_plus_0_5": err_half,
            })
        except Exception:
            continue

    # 9c. Laboratorio Universal de Transformaciones (cuando está activo)
    transformation_data = None
    if state.transform_enabled or state.lab_mode == "transformations":
        transformation_data = _build_transformation_lab(expr_sub, x_sym, state)

    # 9d. Laboratorio Universal de Límites + épsilon-delta (cuando está activo)
    limits_lab_data = None
    if state.lab_mode == "limits" or state.epsilon_delta_enabled:
        limits_lab_data = _build_limits_lab(expr_sub, x_sym, state)
        for oc in limits_lab_data.get("open_circles") or []:
            if not any(abs(c["x"] - oc["x"]) < 1e-4 and abs(c["y"] - oc["y"]) < 1e-4 for c in open_circles):
                open_circles.append(oc)
        for cc in limits_lab_data.get("closed_circles") or []:
            if not any(abs(c["x"] - cc["x"]) < 1e-4 and abs(c["y"] - cc["y"]) < 1e-4 for c in closed_circles):
                closed_circles.append(cc)

    # 10. Desarrollo matemático progresivo contextualizado al modo activo
    steps = [
        {
            "id": "calc-step-1",
            "title": "Función, dominio y propiedades",
            "latex": (
                rf"f({state.var}) = {sp.latex(expr_raw)}, \quad \operatorname{{Dom}}(f) = {domain_latex}"
                + (rf", \quad \operatorname{{Ran}}(f) = {range_latex}" if range_latex else "")
            ),
            "explanation": (
                f"Paridad: {parity}. "
                + (f"Período: {period_str}. " if period_str else "")
                + f"Intersección eje Y: {y_intercept if y_intercept is not None else 'no definida'}. "
                + f"Raíces en ventana: {[r['x'] for r in roots_in_window[:6]]}."
            ),
        },
        {
            "id": "calc-step-2",
            "title": "Primera derivada (tasa de cambio y pendiente)",
            "latex": rf"f'({state.var}) = {sp.latex(f1_raw)}",
            "explanation": (
                f"En {state.var} = {round(x0, 3)}, f({round(x0, 3)}) = {round(y0, 4)} y f'({round(x0, 3)}) = {round(slope_tan, 4)}."
                if (y0 is not None and slope_tan is not None)
                else "Primera derivada simbólica exacta."
            ),
        },
        {
            "id": "calc-step-3",
            "title": "Segunda derivada vs. curvatura geométrica",
            "latex": (
                rf"f''({state.var}) = {sp.latex(f2_raw)}"
                + (rf", \quad \kappa({round(x0, 2)}) = \frac{{|f''|}}{{(1+(f')^2)^{{3/2}}}} \approx {curvature_k}" if curvature_k is not None else "")
            ),
            "explanation": (
                f"Puntos críticos: {len(critical_points)} · Inflexión verdaderos (con cambio de concavidad): {len(inflection_points)}"
                + (f" · f''=0 sin cambio de signo: {[p['x'] for p in flat_second_deriv_points]}" if flat_second_deriv_points else "")
                + (f" · Radio de curvatura R ≈ {curvature_radius}." if curvature_radius is not None else ".")
            ),
        },
    ]
    if tangent_data and state.show_tangent:
        steps.append({
            "id": "calc-step-4",
            "title": "Recta tangente y aproximación lineal",
            "latex": tangent_data["equation_latex"],
            "explanation": f"Recta tangente en ({tangent_data['x0']}, {tangent_data['y0']}) con pendiente {tangent_data['slope']}.",
        })
    if transformation_data:
        steps.insert(1, {
            "id": "calc-step-transform",
            "title": f"Transformación ({transformation_data['kind']})",
            "latex": rf"{transformation_data['formula_symbolic_latex']} = {transformation_data['g_expr_latex']}",
            "explanation": " ".join(transformation_data.get("notes") or ["Comparación simultánea de f(x) y g(x)."]),
        })
    if limits_lab_data:
        la = limits_lab_data["analysis"]
        if la.get("kind") == "limit_at_infinity":
            lim_lat = rf"\lim_{{{state.var} \to {la['point_latex']}}} f({state.var}) = {la['limit_latex']}"
            lim_exp = f"Comportamiento asintótico hacia {la['point']} (asíntota horizontal: {la.get('horizontal_asymptote')})."
        else:
            lim_lat = (
                rf"\lim_{{{state.var} \to {la['point_latex']}^-}} f = {la['left_latex']}, \quad "
                rf"\lim_{{{state.var} \to {la['point_latex']}^+}} f = {la['right_latex']}, \quad "
                rf"\lim_{{{state.var} \to {la['point_latex']}}} f = {la['bilateral_latex']}"
            )
            lim_exp = (
                f"f({la['point']}) = {la['f_at_point'] if la['f_at_point'] is not None else 'no definida'} · "
                f"Clasificación: {la['continuity'].replace('_', ' ')}."
                + (f" Forma indeterminada detectada: {la['indeterminate_form']}." if la.get("indeterminate_form") else "")
            )
        steps.insert(1, {
            "id": "calc-step-limit",
            "title": "Laboratorio de límites y continuidad",
            "latex": lim_lat,
            "explanation": lim_exp,
        })

    return {
        "ok": True,
        "mode": "single_variable_2d",
        "derivative_check": _check_derivatives(expr_sub, f1, f2, x_sym, state.xmin, state.xmax),
        "lab_mode": state.lab_mode if state.lab_mode in VALID_LAB_MODES else "explore",
        "state": state.to_dict(),
        "symbolic": {
            "expr_latex": sp.latex(expr_raw),
            "derivative_latex": sp.latex(f1_raw),
            "second_derivative_latex": sp.latex(f2_raw),
            "domain_latex": domain_latex,
            "range_latex": range_latex,
            "params_detected": detected_params,
        },
        "properties": {
            "domain_latex": domain_latex,
            "range_latex": range_latex,
            "roots": roots_in_window,
            "y_intercept": y_intercept,
            "parity": parity,
            "period_latex": period_str,
            "absolute_extrema": {"interval": [oa, ob], "min": abs_min, "max": abs_max},
        },
        "numeric": {
            "x0": round(x0, 5),
            "f_x0": _round_opt(y0),
            "f1_x0": _round_opt(slope_tan),
            "f2_x0": _round_opt(f2_x0_val),
            "curvature_k": curvature_k,
            "curvature_radius": curvature_radius,
            "critical_points": critical_points,
            "inflection_points": inflection_points,
            "flat_second_deriv_points": flat_second_deriv_points,
            "increasing_intervals": inc_intervals,
            "decreasing_intervals": dec_intervals,
            "concave_up_intervals": cup_intervals,
            "concave_down_intervals": cdown_intervals,
            "vertical_asymptotes": vertical_asymptotes,
            "horizontal_asymptotes": horizontal_asymptotes,
            "tangent": tangent_data,
            "secant": secant_data,
            "taylor": taylor_data,
            "taylor_comparisons": taylor_comparisons,
            "mvt": mvt_data,
            "kinematics": kinematics,
        },
        "transformation": transformation_data,
        "limits_lab": limits_lab_data,
        "plot_data": {
            "xmin": float(state.xmin),
            "xmax": float(state.xmax),
            "ymin": float(ymin),
            "ymax": float(ymax),
            "f_segments": f_plot["segments"],
            "f1_segments": f1_plot["segments"] if f1_plot else [],
            "f2_segments": f2_plot["segments"] if f2_plot else [],
            "g_segments": transformation_data["g_segments"] if transformation_data else [],
            "open_circles": open_circles,
            "closed_circles": closed_circles,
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
    props = payload.get("properties") or {}
    parts = [
        f"[Estado REAL del Motor de Cálculo Diferencial en ESTA sesión (rev={st.get('rev', 0)}, modo_lab={st.get('lab_mode', 'explore')}, vista={payload.get('mode', '2d')}):",
        f"Función activa: f({st.get('var', 'x')}) = {st.get('expr')} (LaTeX: {sym.get('expr_latex', '')}). Parámetros: {st.get('params', {})}.",
        f"Ventana: x en [{st.get('xmin')}, {st.get('xmax')}]. Punto seleccionado: x0 = {st.get('x0')}, f(x0) = {num.get('f_x0')}, f'(x0) = {num.get('f1_x0')}, f''(x0) = {num.get('f2_x0')}, curvatura κ(x0) = {num.get('curvature_k')}.",
    ]
    if props:
        parts.append(f"Propiedades: paridad={props.get('parity')}, intersección Y={props.get('y_intercept')}, raíces={[r['x'] for r in (props.get('roots') or [])[:6]]}.")
    if sym.get("derivative_latex"):
        parts.append(f"Derivadas exactas: f' = {sym.get('derivative_latex')}; f'' = {sym.get('second_derivative_latex')}.")
    if payload.get("transformation"):
        tr = payload["transformation"]
        parts.append(
            f"Transformación ACTIVA ({tr.get('kind')}): A={tr.get('A')}, B={tr.get('B')}, H={tr.get('H')}, K={tr.get('K')}, "
            f"g = {tr.get('g_expr_latex')}. Notas: {' '.join(tr.get('notes') or [])}"
        )
    if payload.get("limits_lab"):
        la = payload["limits_lab"].get("analysis") or {}
        ll = payload["limits_lab"].get("live_left")
        lr = payload["limits_lab"].get("live_right")
        ed = payload["limits_lab"].get("epsilon_delta")
        parts.append(
            f"Laboratorio de Límites en punto {la.get('point')}: izq={la.get('left_latex')}, der={la.get('right_latex')}, "
            f"bilateral={la.get('bilateral_latex')}, f(punto)={la.get('f_at_point')}, continuidad={la.get('continuity')}."
        )
        if ll and lr:
            parts.append(f"Puntos en aproximación: izq x={ll['x']} (f={ll['y']}), der x={lr['x']} (f={lr['y']}).")
        if ed:
            parts.append(f"Épsilon-Delta activo: ε={ed['epsilon']}, δ={ed['delta']}, error máx observado={ed['max_observed_error']}, dentro_de_banda={ed['all_sampled_within_epsilon']}.")
    if num.get("secant") and st.get("show_secant"):
        sc = num["secant"]
        parts.append(f"Secante activa: h = {sc['h']}, pendiente secante = {sc['slope']} (pendiente tangente = {sc['tangent_slope']}).")
    if num.get("critical_points"):
        cps = ", ".join(f"({p['x']}, {p['y']}, {p['type']})" for p in num["critical_points"][:5])
        parts.append(f"Puntos críticos en ventana: {cps}.")
    if num.get("flat_second_deriv_points"):
        parts.append(f"Puntos con f''=0 sin cambio de concavidad (NO inflexión): {[p['x'] for p in num['flat_second_deriv_points']]}.")
    if st.get("animation", {}).get("active"):
        parts.append(f"Animación ACTIVA sobre parámetro {st['animation'].get('param')} (velocidad {st['animation'].get('speed', 1.0)}x).")
    parts.append("Regla: explica el significado geométrico/conceptual de estos valores reales (no leas fórmulas mecánicamente) y usa las herramientas `calculus.*` para modificar la pizarra.]")
    return "\n".join(parts)
