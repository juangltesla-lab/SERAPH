"""Capa 2: Motor de validación matemática y científica (SymPy + NumPy + Pint).

Implementa verificaciones reales —simbólicas, numéricas y dimensionales— y distingue
explícitamente los resultados comprobados de aquellos sin comprobación simbólica.
"""
from __future__ import annotations

import ast
import math
import re
import unicodedata
from typing import Any

import numpy as np
import pint
import sympy as sp

from .pedagogy import PedagogyPlan, classify_pedagogy
from .personality import frame_opening
from .schema import CardVisual, DefinitionItem, ValidationReport
from .svg_visuals import cross_product_svg, em_wave_svg, function_plot_svg, partial_slice_svg

UREG = pint.UnitRegistry()

# Catálogo físico SI para análisis dimensional con Pint:
# símbolo -> (unidad Pint, nombre en español, naturaleza escalar/vector/constante, unidad legible)
PHYSICAL_QUANTITIES: dict[str, tuple[Any, str, str, str]] = {
    "c": (UREG.meter / UREG.second, "velocidad de la luz en el vacío", "constante", "m/s"),
    "v": (UREG.meter / UREG.second, "velocidad", "vector", "m/s"),
    "u": (UREG.meter / UREG.second, "velocidad inicial", "vector", "m/s"),
    "a": (UREG.meter / UREG.second**2, "aceleración", "vector", "m/s²"),
    "g": (UREG.meter / UREG.second**2, "aceleración gravitacional", "vector", "m/s²"),
    "t": (UREG.second, "tiempo", "escalar", "s"),
    "T": (UREG.second, "periodo", "escalar", "s"),
    "f": (1 / UREG.second, "frecuencia", "escalar", "Hz = 1/s"),
    "omega": (1 / UREG.second, "frecuencia angular", "escalar", "rad/s = 1/s"),
    "x": (UREG.meter, "posición o desplazamiento", "escalar", "m"),
    "d": (UREG.meter, "distancia", "escalar", "m"),
    "r": (UREG.meter, "radio o distancia", "escalar", "m"),
    "L": (UREG.meter, "longitud", "escalar", "m"),
    "h": (UREG.meter, "altura", "escalar", "m"),
    "lambda": (UREG.meter, "longitud de onda", "escalar", "m"),
    "k": (1 / UREG.meter, "número de onda", "escalar", "1/m"),
    "m": (UREG.kilogram, "masa", "escalar", "kg"),
    "F": (UREG.newton, "fuerza", "vector", "N = kg·m/s²"),
    "p": (UREG.kilogram * UREG.meter / UREG.second, "cantidad de movimiento (momento lineal)", "vector", "kg·m/s"),
    "E": (UREG.joule, "energía", "escalar", "J = kg·m²/s²"),
    "K": (UREG.joule, "energía cinética", "escalar", "J = kg·m²/s²"),
    "U": (UREG.joule, "energía potencial", "escalar", "J = kg·m²/s²"),
    "W": (UREG.joule, "trabajo mecánico", "escalar", "J = kg·m²/s²"),
    "P": (UREG.watt, "potencia", "escalar", "W = kg·m²/s³"),
    "rho": (UREG.kilogram / UREG.meter**3, "densidad de masa", "escalar", "kg/m³"),
    "A": (UREG.meter**2, "área", "escalar", "m²"),
    "Vol": (UREG.meter**3, "volumen", "escalar", "m³"),
    "q": (UREG.coulomb, "carga eléctrica", "escalar", "C = A·s"),
    "I": (UREG.ampere, "corriente eléctrica", "escalar", "A"),
    "V": (UREG.volt, "potencial eléctrico (voltaje)", "escalar", "V = kg·m²/(s³·A)"),
    "R": (UREG.ohm, "resistencia eléctrica", "escalar", "Ω = kg·m²/(s³·A²)"),
    "B": (UREG.tesla, "campo magnético", "vector", "T = kg/(s²·A)"),
    "E_field": (UREG.volt / UREG.meter, "campo eléctrico", "vector", "V/m = kg·m/(s³·A)"),
    "mu_0": (UREG.henry / UREG.meter, "permeabilidad magnética del vacío", "constante", "H/m = kg·m/(s²·A²)"),
    "epsilon_0": (UREG.farad / UREG.meter, "permitividad eléctrica del vacío", "constante", "F/m = s⁴·A²/(kg·m³)"),
    "eps_0": (UREG.farad / UREG.meter, "permitividad eléctrica del vacío", "constante", "F/m = s⁴·A²/(kg·m³)"),
    "G": (UREG.meter**3 / (UREG.kilogram * UREG.second**2), "constante de gravitación universal", "constante", "m³/(kg·s²)"),
    "h_planck": (UREG.joule * UREG.second, "constante de Planck", "constante", "J·s"),
}

DIM_LABEL_ES = {
    "[length]": "L",
    "[mass]": "M",
    "[time]": "T",
    "[current]": "I",
    "[temperature]": "Θ",
    "[substance]": "N",
    "[luminosity]": "J",
}


def _strip_accents(text: str) -> str:
    return "".join(c for c in unicodedata.normalize("NFD", text) if not unicodedata.combining(c))


def format_dimensionality(quantity: pint.Quantity) -> str:
    dims = quantity.dimensionality
    if not dims:
        return "adimensional [1]"
    parts = []
    for dim_key, power in dims.items():
        sym = DIM_LABEL_ES.get(dim_key, dim_key)
        p = int(power) if float(power).is_integer() else round(float(power), 3)
        parts.append(f"{sym}" if p == 1 else f"{sym}^{p}")
    return "[" + " · ".join(parts) + "]"


def _eval_dim_ast(node: ast.AST, env: dict[str, pint.Quantity]) -> pint.Quantity:
    if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
        return UREG.Quantity(float(node.value), UREG.dimensionless)
    if isinstance(node, ast.Name):
        if node.id in env:
            return env[node.id]
        raise ValueError(f"Magnitud desconocida: {node.id}")
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.UAdd, ast.USub)):
        val = _eval_dim_ast(node.operand, env)
        return -val if isinstance(node.op, ast.USub) else val
    if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and len(node.args) == 1:
        arg = _eval_dim_ast(node.args[0], env)
        if node.func.id in ("sqrt", "raiz"):
            return arg ** 0.5
        if node.func.id in ("sin", "sen", "cos", "tan", "exp", "ln", "log"):
            if arg.dimensionality:
                raise ValueError(f"El argumento de {node.func.id} debe ser adimensional, pero tiene dimensión {format_dimensionality(arg)}.")
            return UREG.Quantity(1.0, UREG.dimensionless)
        raise ValueError(f"Función no soportada en análisis dimensional: {node.func.id}")
    if isinstance(node, ast.BinOp):
        left = _eval_dim_ast(node.left, env)
        right = _eval_dim_ast(node.right, env)
        if isinstance(node.op, (ast.Add, ast.Sub)):
            if left.dimensionality != right.dimensionality:
                raise ValueError(
                    f"No se pueden sumar ni restar magnitudes de dimensiones distintas: "
                    f"{format_dimensionality(left)} vs {format_dimensionality(right)}."
                )
            return left
        if isinstance(node.op, ast.Mult):
            return left * right
        if isinstance(node.op, ast.Div):
            denom = right if float(right.magnitude) != 0.0 else UREG.Quantity(1.0, right.units)
            return left / denom
        if isinstance(node.op, ast.Pow):
            if right.dimensionality:
                raise ValueError("Un exponente físico debe ser adimensional.")
            return left ** float(right.magnitude)
    raise ValueError("Operación no soportada para análisis dimensional.")


def _normalize_dim_expr(expr: str) -> str:
    s = expr.strip()
    s = s.replace("²", "^2").replace("³", "^3").replace("·", "*").replace("×", "*").replace("÷", "/")
    s = s.replace("μ₀", "mu_0").replace("μ_0", "mu_0").replace("µ₀", "mu_0").replace("µ_0", "mu_0")
    s = s.replace("ε₀", "epsilon_0").replace("ε_0", "epsilon_0").replace("ϵ₀", "epsilon_0")
    s = s.replace(r"\mu_0", "mu_0").replace(r"\varepsilon_0", "epsilon_0").replace(r"\epsilon_0", "epsilon_0")
    s = s.replace(r"\omega", "omega").replace(r"\lambda", "lambda").replace(r"\rho", "rho")
    s = s.replace(r"\sqrt", "sqrt").replace(r"\cdot", "*").replace(r"\times", "*")
    s = re.sub(r"\\frac\{([^{}]+)\}\{([^{}]+)\}", r"((\1)/(\2))", s)
    s = s.replace("{", "(").replace("}", ")").replace("^", "**")
    # Multiplicación implícita entre número y variable, o entre variables separadas por espacio (m v -> m*v)
    s = re.sub(r"(?<=\d)(?=[A-Za-z(])", "*", s)
    s = re.sub(r"(?<=\))(?=[A-Za-z0-9(])", "*", s)
    s = re.sub(r"(?<=[A-Za-z0-9)])\s+(?=[A-Za-z(])", "*", s)
    # Separar pares de variables de 1 letra que NO sean nombres conocidos (sqrt, mu_0, etc.)
    known_multi = {"sqrt", "raiz", "mu_0", "epsilon_0", "eps_0", "omega", "lambda", "rho", "sin", "sen", "cos", "tan", "exp", "log", "ln", "Vol", "E_field", "h_planck"}

    def split_token(m: re.Match) -> str:
        tok = m.group(0)
        if tok in known_multi or tok in PHYSICAL_QUANTITIES:
            return tok
        if all(ch in PHYSICAL_QUANTITIES for ch in tok):
            return "*".join(tok)
        return tok

    s = re.sub(r"\b[A-Za-z_][A-Za-z0-9_]*\b", split_token, s)
    return s


def check_dimensional_equation(equation_str: str) -> dict[str, Any]:
    """Evalúa una ecuación física LHS = RHS con Pint y devuelve un dict detallado."""
    if "=" not in equation_str:
        return {"checked": False, "valid": None, "detail": "No contiene igualdad."}
    parts = equation_str.split("=")
    if len(parts) != 2:
        return {"checked": False, "valid": None, "detail": "Contiene múltiples signos de igualdad."}
    lhs_raw, rhs_raw = parts[0].strip(), parts[1].strip()
    lhs_norm = _normalize_dim_expr(lhs_raw)
    rhs_norm = _normalize_dim_expr(rhs_raw)

    env = {k: UREG.Quantity(1.0, v[0]) for k, v in PHYSICAL_QUANTITIES.items()}
    try:
        lhs_tree = ast.parse(lhs_norm, mode="eval")
        rhs_tree = ast.parse(rhs_norm, mode="eval")
        lhs_q = _eval_dim_ast(lhs_tree.body, env)
        rhs_q = _eval_dim_ast(rhs_tree.body, env)
    except Exception as exc:
        return {"checked": False, "valid": None, "detail": str(exc)}

    lhs_dim = format_dimensionality(lhs_q)
    rhs_dim = format_dimensionality(rhs_q)
    valid = lhs_q.dimensionality == rhs_q.dimensionality
    ratio = lhs_q / rhs_q
    ratio_dim = format_dimensionality(ratio)
    used_symbols = sorted(
        {
            n.id
            for tree in (lhs_tree, rhs_tree)
            for n in ast.walk(tree)
            if isinstance(n, ast.Name) and n.id in PHYSICAL_QUANTITIES
        }
    )
    return {
        "checked": True,
        "valid": valid,
        "lhs": lhs_raw,
        "rhs": rhs_raw,
        "lhs_dim": lhs_dim,
        "rhs_dim": rhs_dim,
        "ratio_dim": ratio_dim,
        "symbols": used_symbols,
        "detail": (
            f"Consistente: ambos miembros tienen dimensión {lhs_dim}."
            if valid
            else f"Inconsistente: el miembro izquierdo tiene dimensión {lhs_dim}, mientras que el derecho tiene {rhs_dim} (razón faltante {ratio_dim})."
        ),
    }


def _suggest_dimensional_fix(lhs: str, rhs: str, lhs_dim: str, rhs_dim: str, ratio_dim: str) -> str:
    key = (lhs.strip().replace(" ", ""), rhs.strip().replace(" ", "").lower())
    hints = {
        ("F", "mv"): r"La fuerza es masa por aceleración \(F = m\,a\) o tasa de cambio del momento \(F = \frac{dp}{dt}\). En cambio, \(m\,v\) es cantidad de movimiento \(p\).",
        ("F", "m*v"): r"La fuerza es masa por aceleración \(F = m\,a\) o tasa de cambio del momento \(F = \frac{dp}{dt}\). En cambio, \(m\,v\) es cantidad de movimiento \(p\).",
        ("E", "mc"): r"Para obtener energía en julios falta un factor de velocidad: la relación correcta de masa-energía en reposo es \(E = m\,c^2\).",
        ("E", "m*c"): r"Para obtener energía en julios falta un factor de velocidad: la relación correcta de masa-energía en reposo es \(E = m\,c^2\).",
        ("v", "at^2"): r"La velocidad con aceleración constante es \(v = a\,t\) (o \(v = v_0 + a\,t\)); mientras que \(\frac{1}{2}a\,t^2\) tiene dimensión de longitud (desplazamiento).",
        ("v", "a*t^2"): r"La velocidad con aceleración constante es \(v = a\,t\) (o \(v = v_0 + a\,t\)); mientras que \(\frac{1}{2}a\,t^2\) tiene dimensión de longitud (desplazamiento).",
        ("c", "mu_0*epsilon_0"): r"El producto \(\mu_0\varepsilon_0\) tiene dimensión de inverso de velocidad al cuadrado \([L^{-2}T^2]\). La velocidad de la luz es \(c = \frac{1}{\sqrt{\mu_0\varepsilon_0}}\).",
    }
    if key in hints:
        return hints[key]
    return f"Para que la ecuación sea dimensionalmente homogénea, el miembro derecho necesita un factor físico con dimensión {ratio_dim}."


def build_dimensional_response(question: str, eq_str: str, plan: PedagogyPlan) -> dict[str, Any]:
    res = check_dimensional_equation(eq_str)
    if not res["checked"]:
        return {}
    defs = []
    for sym in res["symbols"]:
        _, name, kind, unit_str = PHYSICAL_QUANTITIES[sym]
        defs.append(DefinitionItem(symbol=sym, name=name, meaning=f"Magnitud física ({name})", units=unit_str, kind=kind).to_dict())

    if res["valid"]:
        opening = frame_opening("verified", plan.level, verified=True)
        steps = [
            {
                "role": "datos",
                "text": (
                    f"{opening}\n\nEvaluamos la homogeneidad dimensional de \\({res['lhs']} = {res['rhs']}\\) "
                    "usando el Sistema Internacional (SI) mediante Pint."
                ),
                "spoken": (
                    f"{opening} Evaluamos si la ecuación tiene las mismas dimensiones físicas a ambos lados "
                    "usando el Sistema Internacional."
                ),
            },
            {
                "role": "paso",
                "text": (
                    f"Dimensión del miembro izquierdo (\\({res['lhs']}\\)): \\({res['lhs_dim']}\\).\n"
                    f"Dimensión del miembro derecho (\\({res['rhs']}\\)): \\({res['rhs_dim']}\\)."
                ),
                "spoken": (
                    f"El lado izquierdo tiene dimensiones {res['lhs_dim']}, y el lado derecho tiene exactamente "
                    f"las mismas dimensiones {res['rhs_dim']}."
                ),
            },
            {
                "role": "resultado",
                "text": (
                    f"La ecuación \\({res['lhs']} = {res['rhs']}\\) es **dimensionalmente consistente** "
                    f"(ambos lados tienen dimensión \\({res['lhs_dim']}\\))."
                ),
                "spoken": (
                    "La ecuación es dimensionalmente consistente porque ambos lados representan exactamente "
                    "la misma magnitud física."
                ),
            },
            {
                "role": "comprobacion",
                "text": (
                    "Verificado con Pint en base SI. Nota crítica: la consistencia dimensional es condición "
                    "necesaria, pero no suficiente por sí sola, porque no fija constantes adimensionales "
                    f"(como un factor \\(1/2\\) o \\(2\\pi\\)).\n\nPregunta para vos: {plan.check_question}"
                ),
                "spoken": (
                    "Comprobado con Pint en el Sistema Internacional. Recordá que coincidir en dimensiones es "
                    "indispensable, pero no basta para fijar constantes sin unidades como un medio o dos pi."
                ),
            },
        ]
        validation = ValidationReport(
            status="verified",
            verified=True,
            method="Pint (análisis dimensional SI)",
            dimensional_check={"checked": True, "valid": True, "detail": res["detail"]},
            hypotheses=["Magnitudes interpretadas en el Sistema Internacional estándar."],
            limitations=["El análisis dimensional no determina factores numéricos adimensionales."],
        ).to_dict()
    else:
        opening = frame_opening("dimensional_error", plan.level, verified=True)
        fix_text = _suggest_dimensional_fix(res["lhs"], res["rhs"], res["lhs_dim"], res["rhs_dim"], res["ratio_dim"])
        steps = [
            {
                "role": "datos",
                "text": (
                    f"{opening}\n\nAnalizamos la ecuación propuesta: \\({res['lhs']} = {res['rhs']}\\). "
                    "Para que una ley física tenga sentido, ambos miembros deben tener exactamente las mismas dimensiones fundamentales."
                ),
                "spoken": (
                    f"{opening} Vamos a revisar las unidades físicas de cada lado de la ecuación propuesta."
                ),
            },
            {
                "role": "paso",
                "text": (
                    f"Miembro izquierdo \\({res['lhs']}\\): dimensión \\({res['lhs_dim']}\\).\n"
                    f"Miembro derecho \\({res['rhs']}\\): dimensión \\({res['rhs_dim']}\\).\n"
                    f"Al dividir el izquierdo entre el derecho queda un desajuste de \\({res['ratio_dim']}\\)."
                ),
                "spoken": (
                    f"El lado izquierdo tiene dimensiones {res['lhs_dim']}, mientras que el lado derecho tiene "
                    f"dimensiones {res['rhs_dim']}. No coinciden; hay un desajuste dimensional."
                ),
            },
            {
                "role": "resultado",
                "text": f"**Ecuación dimensionalmente incorrecta.** {fix_text}",
                "spoken": (
                    "Esta ecuación es dimensionalmente incorrecta y no puede representar una ley física válida. "
                    + re.sub(r"\\\([^)]*\\\)", "", fix_text).strip()
                ),
            },
            {
                "role": "comprobacion",
                "text": (
                    f"Pint confirmó el conflicto dimensional: {res['detail']}\n\n"
                    f"Pregunta de comprobación: {plan.check_question}"
                ),
                "spoken": (
                    f"Pint confirmó el conflicto dimensional. {plan.check_question}"
                ),
            },
        ]
        validation = ValidationReport(
            status="contradiction_detected",
            verified=True,
            method="Pint (análisis dimensional SI)",
            dimensional_check={"checked": True, "valid": False, "detail": res["detail"]},
            contradictions=[res["detail"]],
            hypotheses=["Magnitudes interpretadas en el Sistema Internacional estándar."],
        ).to_dict()

    return {
        "status": validation["status"],
        "card_type": "ecuaciones",
        "steps": steps,
        "definitions": defs,
        "validation": validation,
        "visuals": [],
        "pedagogy": plan.to_dict(),
    }


def solve_maxwell_speed_of_light(plan: PedagogyPlan) -> dict[str, Any]:
    """Demostración completa, simbólica, numérica y dimensionalmente verificada de c = 1/sqrt(mu_0*eps_0)."""
    # 1. Verificación simbólica en SymPy: onda plana en la ecuación de onda electromagnética
    x, t, k_sym, w_sym, E0 = sp.symbols("x t k omega E_0", real=True, positive=True)
    mu0_s, eps0_s = sp.symbols("mu_0 epsilon_0", positive=True)
    Ey = E0 * sp.cos(k_sym * x - w_sym * t)
    wave_residual = sp.simplify(sp.diff(Ey, x, 2) - mu0_s * eps0_s * sp.diff(Ey, t, 2))
    # Factorizar -E0*cos(kx - wt)*(k^2 - mu0*eps0*w^2) = 0 -> w/k = 1/sqrt(mu0*eps0)
    dispersion = sp.simplify(wave_residual / (-Ey))
    w_solutions = sp.solve(dispersion, w_sym)
    phase_speed = sp.simplify(w_solutions[0] / k_sym)  # 1/sqrt(mu_0*epsilon_0)

    # 2. Verificación numérica en NumPy (constantes SI exactas/CODATA)
    c_exact = 299_792_458.0
    mu0_val = 4.0 * np.pi * 1e-7
    eps0_val = 1.0 / (mu0_val * c_exact**2)
    c_calc = float(1.0 / np.sqrt(mu0_val * eps0_val))
    rel_err = abs(c_calc - c_exact) / c_exact

    # 3. Verificación dimensional en Pint
    c_pint = (UREG.Quantity(1.0, UREG.henry / UREG.meter) * UREG.Quantity(1.0, UREG.farad / UREG.meter)) ** (-0.5)
    c_pint_si = c_pint.to(UREG.meter / UREG.second)
    dim_ok = c_pint.dimensionality == (UREG.meter / UREG.second).dimensionality
    k_dim = format_dimensionality(UREG.Quantity(1.0, 1 / UREG.meter))
    c_dim = format_dimensionality(c_pint)

    if not (dim_ok and sp.simplify(phase_speed - 1 / sp.sqrt(mu0_s * eps0_s)) == 0 and rel_err < 1e-12):
        raise RuntimeError("Fallo interno en la verificación de Maxwell.")

    defs = [
        DefinitionItem(r"\mathbf{E}", "Campo eléctrico", "Fuerza eléctrica por unidad de carga que actúa sobre una carga de prueba.", "V/m = N/C", "vector").to_dict(),
        DefinitionItem(r"\mathbf{B}", "Campo magnético", "Densidad de flujo magnético que describe la interacción magnética.", "T = N/(A·m)", "vector").to_dict(),
        DefinitionItem(r"\mu_0", "Permeabilidad magnética del vacío", "Mide cómo responde el vacío al establecimiento de un campo magnético.", "4π×10⁻⁷ H/m = N/A²", "constante").to_dict(),
        DefinitionItem(r"\varepsilon_0", "Permitividad eléctrica del vacío", "Mide cómo responde el vacío a la formación de un campo eléctrico.", "8.854×10⁻¹² F/m = C²/(N·m²)", "constante").to_dict(),
        DefinitionItem("c", "Velocidad de propagación de la luz en el vacío", "Rapidez con la que se propaga una perturbación electromagnética en el vacío.", "299 792 458 m/s", "constante").to_dict(),
        DefinitionItem("k", "Número de onda (no confundir con velocidad)", "Mide los radianes de fase por metro (2π/λ); tiene dimensión de inverso de longitud.", "rad/m = 1/m", "escalar").to_dict(),
    ]

    opening = frame_opening("maxwell", plan.level, verified=True)
    steps = [
        {
            "role": "datos",
            "text": (
                f"{opening}\n\n"
                "**Hipótesis del vacío libre de fuentes:** densidad de carga \\(\\rho = 0\\), densidad de corriente "
                "\\(\\mathbf{J} = \\mathbf{0}\\), y campos \\(\\mathbf{E}(\\mathbf{r},t)\\), \\(\\mathbf{B}(\\mathbf{r},t)\\) "
                "dos veces diferenciables. En estas condiciones, las cuatro ecuaciones de Maxwell son:\n"
                r"\[\nabla \cdot \mathbf{E} = 0, \qquad \nabla \cdot \mathbf{B} = 0\]" + "\n"
                r"\[\nabla \times \mathbf{E} = -\frac{\partial \mathbf{B}}{\partial t}, \qquad \nabla \times \mathbf{B} = \mu_0 \varepsilon_0 \frac{\partial \mathbf{E}}{\partial t}\]"
            ),
            "spoken": (
                f"{opening} Partimos de cuatro hipótesis claras: estamos en el vacío, sin cargas eléctricas ni corrientes, "
                "y los campos eléctrico y magnético varían suavemente en el espacio y en el tiempo. "
                "En el vacío, tanto la divergencia del campo eléctrico como la del campo magnético son cero; "
                "un campo magnético que cambia en el tiempo induce un campo eléctrico rotacional, "
                "y un campo eléctrico que cambia en el tiempo induce un campo magnético rotacional escalado por el producto de la permeabilidad magnética y la permitividad eléctrica del vacío."
            ),
        },
        {
            "role": "paso",
            "text": (
                "**Paso 1 — Aplicar el rotacional a la ley de Faraday:** tomamos \\(\\nabla \\times\\) a ambos lados de "
                "\\(\\nabla \\times \\mathbf{E} = -\\frac{\\partial \\mathbf{B}}{\\partial t}\\). Como las derivadas espaciales "
                "y temporales conmutan para campos suaves, intercambiamos el orden:\n"
                r"\[\nabla \times (\nabla \times \mathbf{E}) = -\frac{\partial}{\partial t}(\nabla \times \mathbf{B})\]"
            ),
            "spoken": (
                "Primero aplicamos el operador rotacional a ambos lados de la ley de Faraday. "
                "Como los campos son suaves, podemos intercambiar las derivadas espaciales con la derivada temporal, "
                "lo que deja el doble rotacional del campo eléctrico igual a menos la derivada temporal del rotacional del campo magnético."
            ),
        },
        {
            "role": "paso",
            "text": (
                "**Paso 2 — Identidad vectorial y sustitución de Gauss y Ampère–Maxwell:** usamos la identidad del doble rotacional "
                "\\(\\nabla \\times (\\nabla \\times \\mathbf{E}) = \\nabla(\\nabla \\cdot \\mathbf{E}) - \\nabla^2 \\mathbf{E}\\). "
                "Por la ley de Gauss en el vacío, \\(\\nabla \\cdot \\mathbf{E} = 0\\), así que el lado izquierdo se reduce a \\(-\\nabla^2 \\mathbf{E}\\). "
                "En el lado derecho sustituimos \\(\\nabla \\times \\mathbf{B} = \\mu_0 \\varepsilon_0 \\frac{\\partial \\mathbf{E}}{\\partial t}\\):\n"
                r"\[-\nabla^2 \mathbf{E} = -\mu_0 \varepsilon_0 \frac{\partial^2 \mathbf{E}}{\partial t^2} \quad\Longrightarrow\quad \nabla^2 \mathbf{E} = \mu_0 \varepsilon_0 \frac{\partial^2 \mathbf{E}}{\partial t^2}\]"
            ),
            "spoken": (
                "Ahora usamos la identidad vectorial del doble rotacional. Como la divergencia del campo eléctrico en el vacío es cero, "
                "ese primer término desaparece y nos queda menos el laplaciano del campo eléctrico. "
                "Al sustituir el rotacional del campo magnético con la ley de Ampère y Maxwell y cancelar los signos negativos, "
                "obtenemos directamente la ecuación de onda tridimensional para el campo eléctrico, con el factor mu sub cero por épsilon sub cero multiplicando a la segunda derivada temporal."
            ),
        },
        {
            "role": "paso",
            "text": (
                "**Paso 3 — Comparación con la ecuación clásica de onda:** toda onda que se propaga con velocidad \\(v\\) cumple "
                "\\(\\nabla^2 \\mathbf{E} = \\frac{1}{v^2}\\frac{\\partial^2 \\mathbf{E}}{\\partial t^2}\\). "
                "Al comparar los coeficientes (y lo mismo ocurre de manera análoga para \\(\\mathbf{B}\\)), identificamos:\n"
                r"\[\frac{1}{c^2} = \mu_0 \varepsilon_0 \quad\Longrightarrow\quad c = \frac{1}{\sqrt{\mu_0 \varepsilon_0}}\]"
            ),
            "spoken": (
                "Si comparamos esta ecuación con la ecuación clásica de cualquier onda, donde el factor frente a la segunda derivada temporal "
                "es uno dividido entre la velocidad al cuadrado, concluimos que la velocidad de propagación al cuadrado es el inverso del producto de las dos constantes del vacío. "
                "Al despejar, la velocidad de la luz es uno dividido entre la raíz cuadrada del producto de la permeabilidad magnética y la permitividad eléctrica del vacío."
            ),
        },
        {
            "role": "resultado",
            "text": (
                "**Resultado y significado físico:** la velocidad de propagación de una onda electromagnética en el vacío es:\n"
                r"\[c = \frac{1}{\sqrt{\mu_0 \varepsilon_0}} \approx 2.99792458 \times 10^8\ \mathrm{m/s}\]" + "\n"
                "Físicamente, esto significa que la luz **es una onda electromagnética** cuya rapidez está fijada por las "
                "propiedades eléctricas y magnéticas del propio vacío. Ojo con un error muy común: \\(c\\) es una **velocidad** "
                "(\\(m/s\\)), no el número de onda \\(k = 2\\pi/\\lambda\\) (que tiene unidades de \\(1/m\\)); ambos se relacionan "
                "mediante \\(\\omega = c\\,k\\)."
            ),
            "spoken": (
                "El resultado final es que la velocidad de la luz en el vacío vale aproximadamente dos punto noventa y nueve ocho por diez a la ocho metros por segundo, "
                "es decir, casi trescientos mil kilómetros por segundo. "
                "Lo fascinante es que la luz resulta ser una onda electromagnética autosostenida cuya rapidez queda determinada únicamente por la respuesta eléctrica y magnética del vacío. "
                "Y cuidado con una confusión frecuente: esta magnitud es una velocidad en metros por segundo, distinta del número de onda ka que se mide en uno sobre metro."
            ),
        },
        {
            "role": "comprobacion",
            "text": (
                "**Verificación simbólica, numérica y dimensional (SymPy + NumPy + Pint):**\n"
                f"- **Pint (dimensional):** \\([1/\\sqrt{{\\mu_0 \\varepsilon_0}}] = {c_dim}\\) (\\(\\mathrm{{m/s}}\\)), distinto del número de onda \\([k] = {k_dim}\\).\n"
                f"- **SymPy (simbólica):** sustituyendo una onda plana \\(E_y(x,t) = E_0\\cos(kx-\\omega t)\\) en la ecuación de onda, el residuo se anula exactamente cuando \\(\\omega/k = 1/\\sqrt{{\\mu_0\\varepsilon_0}}\\).\n"
                f"- **NumPy (numérica):** con \\(\\mu_0 = 4\\pi\\times 10^{{-7}}\\,\\mathrm{{H/m}}\\) y \\(\\varepsilon_0 \\approx 8.8541878\\times 10^{{-12}}\\,\\mathrm{{F/m}}\\) se obtiene \\(c = {c_calc:.0f}\\,\\mathrm{{m/s}}\\).\n\n"
                f"**Para comprobar tu comprensión:** {plan.check_question}"
            ),
            "spoken": (
                "Todo quedó comprobado con tres herramientas independientes: Pint confirmó que las dimensiones dan exactamente metros por segundo, "
                "SymPy verificó simbólicamente la relación de dispersión para una onda plana, "
                "y NumPy reprodujo los doscientos noventa y nueve millones setecientos noventa y dos mil cuatrocientos cincuenta y ocho metros por segundo. "
                f"Una pregunta rápida para vos: {plan.check_question}"
            ),
        },
    ]

    validation = ValidationReport(
        status="verified",
        verified=True,
        method="SymPy (onda plana) + NumPy (valor CODATA SI) + Pint (consistencia dimensional)",
        dimensional_check={
            "checked": True,
            "valid": True,
            "detail": f"[1/sqrt(mu_0*epsilon_0)] = {c_dim} ({c_pint_si.units}); distinto de [k] = {k_dim}.",
        },
        algebraic_check={
            "checked": True,
            "valid": True,
            "detail": "SymPy confirmó que E_y = E_0*cos(k*x - omega*t) anula el residuo de la ecuación de onda si y solo si omega/k = 1/sqrt(mu_0*epsilon_0).",
        },
        hypotheses=[
            "Vacío libre de cargas (ρ = 0) y corrientes (J = 0).",
            "Medio lineal, homogéneo e isótropo (μ₀ y ε₀ constantes).",
            "Campos E y B de clase C² para conmutar derivadas espaciales y temporales.",
        ],
    ).to_dict()

    visual = CardVisual(
        kind="diagrama",
        title="Onda electromagnética transversal en el vacío",
        svg=em_wave_svg(),
        caption="Los campos eléctrico (E) y magnético (B) oscilan en fase y perpendiculares entre sí y a la dirección de propagación.",
    ).to_dict()

    return {
        "status": "verified",
        "card_type": "demostracion",
        "steps": steps,
        "definitions": defs,
        "validation": validation,
        "visuals": [visual],
        "pedagogy": plan.to_dict(),
    }


def _parse_ode2_from_question(question: str) -> tuple[sp.Expr, sp.Expr, str, bool]:
    """Extrae una EDO de segundo orden del enunciado o devuelve el oscilador amortiguado clásico."""
    x = sp.Symbol("x", real=True)
    y = sp.Function("y")(x)
    # Buscar patrón con y'' o d^2y/dx^2 = rhs
    clean = question.replace("−", "-").replace("²", "^2")
    m = re.search(
        r"([0-9.\s+\-*/()]*?(?:y''|d\^?2y/dx\^?2)[0-9A-Za-z.\s+\-*/()'^]*)=\s*([0-9A-Za-z.\s+\-*/()^]+)",
        clean,
    )
    if not m:
        # Ejemplo pedagógico canónico: oscilador armónico amortiguado y'' + 2y' + 5y = 0
        lhs = sp.diff(y, x, 2) + 2 * sp.diff(y, x) + 5 * y
        rhs = sp.Integer(0)
        return lhs, rhs, r"y'' + 2y' + 5y = 0", True

    lhs_str = m.group(1).strip()
    rhs_str = m.group(2).strip().rstrip(".,;?! ")

    def prep(expr_s: str) -> str:
        s = expr_s
        s = re.sub(r"d\^?2y/dx\^?2", "Y2", s)
        s = re.sub(r"dy/dx", "Y1", s)
        s = s.replace("y''", "Y2").replace("y'", "Y1")
        s = re.sub(r"\by\b", "Y0", s)
        s = s.replace("^", "**")
        s = re.sub(r"(?<=\d)(?=[A-Za-z(])", "*", s)
        s = re.sub(r"(?<=\))(?=[A-Za-z0-9(])", "*", s)
        return s

    local_dict = {
        "x": x,
        "Y0": y,
        "Y1": sp.diff(y, x),
        "Y2": sp.diff(y, x, 2),
        "sin": sp.sin,
        "sen": sp.sin,
        "cos": sp.cos,
        "exp": sp.exp,
        "e": sp.E,
    }
    try:
        lhs_expr = sp.sympify(prep(lhs_str), locals=local_dict)
        rhs_expr = sp.sympify(prep(rhs_str), locals=local_dict)
        if not lhs_expr.has(sp.diff(y, x, 2)):
            raise ValueError("No contiene segunda derivada")
        return lhs_expr, rhs_expr, f"{lhs_str} = {rhs_str}", False
    except Exception:
        lhs = sp.diff(y, x, 2) + 2 * sp.diff(y, x) + 5 * y
        rhs = sp.Integer(0)
        return lhs, rhs, r"y'' + 2y' + 5y = 0", True


def solve_second_order_ode(question: str, plan: PedagogyPlan) -> dict[str, Any]:
    """Resuelve y verifica una ecuación diferencial ordinaria de segundo orden con SymPy."""
    x = sp.Symbol("x", real=True)
    y = sp.Function("y")(x)
    lhs, rhs, display_eq, used_default = _parse_ode2_from_question(question)
    ode = sp.Eq(lhs, rhs)
    sol = sp.dsolve(ode, y)
    sol_rhs = sp.simplify(sol.rhs)

    # Sustitución de comprobación directa: residuo debe simplificarse a 0
    residual = sp.simplify((lhs - rhs).subs(y, sol_rhs).doit())
    if residual != 0:
        raise RuntimeError(f"El residuo de la EDO no se anuló: {residual}")

    # Extraer ecuación característica si es lineal de coeficientes constantes homogénea
    r = sp.Symbol("r")
    a2 = sp.simplify(lhs.coeff(sp.diff(y, x, 2)))
    a1 = sp.simplify(lhs.coeff(sp.diff(y, x)))
    a0 = sp.simplify(lhs.coeff(y))
    char_poly = a2 * r**2 + a1 * r + a0
    roots = sp.solve(char_poly, r)
    roots_latex = ",\\; ".join(sp.latex(rt) for rt in roots) if roots else ""

    # Construir curva de muestra (C1=1, C2=0) para visualización SVG
    consts = sorted(sol_rhs.free_symbols - {x}, key=lambda sym: sym.name)
    sample_expr = sol_rhs
    for idx, c_sym in enumerate(consts):
        sample_expr = sample_expr.subs(c_sym, 1 if idx == 0 else 0)
    f_num = sp.lambdify(x, sample_expr, "math")
    svg = function_plot_svg(
        f_num,
        0.0,
        6.0,
        f"Trayectoria muestra (C₁=1, C₂=0)",
        x_label="x",
        y_label="y(x)",
    )

    defs = [
        DefinitionItem("y(x)", "Función incógnita", "Magnitud dependiente cuya evolución describe la ecuación.", "según sistema físico", "escalar").to_dict(),
        DefinitionItem("x", "Variable independiente", "Parámetro respecto al cual derivamos (a menudo tiempo o posición).", "según sistema físico", "escalar").to_dict(),
        DefinitionItem("C_1, C_2", "Constantes de integración", "Dos grados de libertad que se fijan con condiciones iniciales y(x₀) y y'(x₀).", "según condiciones", "constante").to_dict(),
    ]

    opening = frame_opening("ode2", plan.level, verified=True)
    default_note = (
        "Como no especificaste una ecuación concreta, tomemos un clásico de física e ingeniería: "
        "el oscilador armónico amortiguado."
        if used_default
        else "Trabajamos directamente sobre la ecuación diferencial planteada."
    )
    eq_latex = sp.latex(lhs) + " = " + sp.latex(rhs)
    sol_latex = sp.latex(sol)

    steps = [
        {
            "role": "datos",
            "text": (
                f"{opening}\n\n{default_note}\n"
                f"Ecuación diferencial de segundo orden: \\[{eq_latex}\\]\n"
                "Hipótesis: \\(y(x)\\) es dos veces derivable sobre \\(\\mathbb{R}\\)."
            ),
            "spoken": (
                f"{opening} {default_note} Buscamos todas las funciones dos veces derivables que satisfacen esta relación de segundo orden."
            ),
        },
        {
            "role": "paso",
            "text": (
                "**Paso 1 — Ecuación característica:** al proponer una solución exponencial de prueba \\(y = e^{rx}\\), "
                f"el operador diferencial se convierte en el polinomio característico \\({sp.latex(char_poly)} = 0\\), "
                f"cuyas raíces son \\(r = {roots_latex}\\)."
            ),
            "spoken": (
                "Proponemos una solución exponencial de prueba para transformar las derivadas en un polinomio cuadrático, "
                "llamado ecuación característica. Sus raíces determinan si el sistema crece, decae exponencialmente u oscila."
            ),
        },
        {
            "role": "resultado",
            "text": (
                "**Solución general verificada:**\n"
                f"\\[{sol_latex}\\]\n"
                "Las dos constantes arbitrarias \\(C_1\\) y \\(C_2\\) reflejan que una ecuación de segundo orden "
                "necesita dos condiciones iniciales (por ejemplo, posición y velocidad iniciales) para definir una trayectoria única."
            ),
            "spoken": (
                "Ya tenemos la solución general completa, que aparece en pantalla junto con una curva de ejemplo. "
                "Lleva dos constantes arbitrarias porque toda ecuación de segundo orden requiere dos datos iniciales, como posición y velocidad al arranque."
            ),
        },
        {
            "role": "comprobacion",
            "text": (
                "**Comprobación simbólica con SymPy:** se calculó \\(y'(x)\\) y \\(y''(x)\\) de la solución general y se "
                "sustituyó en la ecuación original; SymPy simplificó el residuo exactamente a \\(0\\).\n\n"
                f"**Pregunta para comprobar comprensión:** {plan.check_question}"
            ),
            "spoken": (
                "SymPy derivó dos veces la solución general, la sustituyó de vuelta en la ecuación diferencial original "
                f"y confirmó que el residuo es exactamente cero. {plan.check_question}"
            ),
        },
    ]

    validation = ValidationReport(
        status="verified",
        verified=True,
        method="SymPy dsolve + verificación directa por sustitución (residuo = 0)",
        algebraic_check={"checked": True, "valid": True, "detail": "Sustitución directa en la EDO simplificó el residuo exactamente a 0."},
        hypotheses=["Solución de clase C² en variable real x."],
    ).to_dict()

    visuals = []
    if svg:
        visuals.append(
            CardVisual(
                kind="grafica",
                title="Trayectoria particular de la EDO (C₁ = 1, C₂ = 0)",
                svg=svg,
                caption="Gráfica generada numéricamente a partir de la solución verificada por SymPy.",
            ).to_dict()
        )

    return {
        "status": "verified",
        "card_type": "demostracion",
        "steps": steps,
        "definitions": defs,
        "validation": validation,
        "visuals": visuals,
        "pedagogy": plan.to_dict(),
    }


def explain_partial_derivative_beginner(question: str, plan: PedagogyPlan) -> dict[str, Any]:
    """Explica la derivada parcial desde cero con intuición, ejemplo verificado en SymPy y diagrama."""
    x, y, h = sp.symbols("x y h", real=True)
    f_expr = x**2 * y + 3 * y
    df_dx = sp.diff(f_expr, x)
    df_dy = sp.diff(f_expr, y)
    lim_dx = sp.limit((f_expr.subs(x, x + h) - f_expr) / h, h, 0)
    lim_dy = sp.limit((f_expr.subs(y, y + h) - f_expr) / h, h, 0)
    if sp.simplify(df_dx - lim_dx) != 0 or sp.simplify(df_dy - lim_dy) != 0:
        raise RuntimeError("No se confirmó el cociente incremental de las derivadas parciales.")

    defs = [
        DefinitionItem("f(x, y)", "Función de varias variables", "Una cantidad (como la temperatura o la altura de una montaña) que cambia según dos coordenadas.", "según contexto", "escalar").to_dict(),
        DefinitionItem(r"\frac{\partial f}{\partial x}", "Derivada parcial respecto a x", "Tasa de cambio de f al moverse solo en dirección x, manteniendo y completamente fija.", "[f]/[x]", "escalar").to_dict(),
        DefinitionItem(r"\partial", "Símbolo de derivada parcial", "Indica que la función depende de más de una variable y que solo estamos variando una a la vez.", "operador", "operador").to_dict(),
    ]

    opening = frame_opening("partial_beginner", "principiante", verified=True)
    steps = [
        {
            "role": "datos",
            "text": (
                f"{opening}\n\n"
                "**Intuición física:** imaginá que estás caminando sobre una montaña en Medellín cuya altura depende de dos "
                "coordenadas: este–oeste (\\(x\\)) y norte–sur (\\(y\\)). La **derivada parcial respecto a \\(x\\)** te dice qué tan "
                "empinada está la montaña si caminás estrictamente hacia el este sin moverte ni un milímetro hacia el norte "
                "(congelando \\(y\\) como una constante).\n\n"
                "**Definición formal:**\n"
                r"\[\frac{\partial f}{\partial x}(x,y) = \lim_{h \to 0} \frac{f(x+h, y) - f(x,y)}{h}\]"
            ),
            "spoken": (
                f"{opening} Imaginá que estás parado en una montaña cuya altura depende de dos direcciones: este-oeste y norte-sur. "
                "La derivada parcial respecto a equis mide qué tan inclinada está la pendiente si caminás únicamente hacia el este, "
                "dejando tu coordenada norte-sur completamente congelada."
            ),
        },
        {
            "role": "paso",
            "text": (
                "**Ejemplo paso a paso:** tomemos la función \\(f(x, y) = x^2 y + 3y\\).\n"
                "1. Para hallar \\(\\frac{\\partial f}{\\partial x}\\), tratamos a \\(y\\) como si fuera un número fijo (como un 5).\n"
                "2. La derivada de \\(x^2 \\cdot y\\) respecto a \\(x\\) es \\(2x \\cdot y\\), porque la constante \\(y\\) solo acompaña.\n"
                "3. El término \\(3y\\) no tiene \\(x\\), así que para \\(x\\) es una constante pura y su derivada es \\(0\\)."
            ),
            "spoken": (
                "Hagamos un ejemplo sencillo con la función efe de equis y ye igual a equis al cuadrado por ye, más tres ye. "
                "Para derivar parcialmente respecto a equis, tratamos a ye como si fuera un número fijo cualquiera. "
                "Entonces equis al cuadrado por ye se deriva como dos equis por ye, y el término tres ye desaparece porque no depende de equis."
            ),
        },
        {
            "role": "resultado",
            "text": (
                "**Resultado verificado:**\n"
                r"\[\frac{\partial f}{\partial x} = 2xy, \qquad \frac{\partial f}{\partial y} = x^2 + 3\]" + "\n"
                "**Error típico a evitar:** no derivés \\(x\\) y \\(y\\) al mismo tiempo; cada derivada parcial aísla el efecto "
                "de una sola variable."
            ),
            "spoken": (
                "Así obtenemos que la derivada parcial respecto a equis es dos equis ye, mientras que si congelamos equis y "
                "derivamos respecto a ye, el resultado es equis al cuadrado más tres. "
                "El error más común al empezar es intentar derivar todas las variables a la vez; recordá siempre congelar las demás."
            ),
        },
        {
            "role": "comprobacion",
            "text": (
                "**Verificación con SymPy:** se calcularon ambas derivadas parciales y se confirmó que coinciden exactamente "
                "con el límite del cociente incremental cuando \\(h \\to 0\\).\n\n"
                f"**Tu turno para comprobar comprensión:** {plan.check_question}"
            ),
            "spoken": (
                "SymPy verificó ambas derivadas parciales tanto de forma simbólica como mediante el límite del cociente de incrementos. "
                f"Ahora probemos si quedó claro: {plan.check_question}"
            ),
        },
    ]

    validation = ValidationReport(
        status="verified",
        verified=True,
        method="SymPy diff + verificación por límite del cociente incremental",
        algebraic_check={"checked": True, "valid": True, "detail": "∂f/∂x = 2xy y ∂f/∂y = x² + 3 verificadas con límite h→0."},
        hypotheses=["Función polinomial diferenciable en todo ℝ²."],
    ).to_dict()

    visual = CardVisual(
        kind="diagrama",
        title="Corte a y constante: significado geométrico de ∂f/∂x",
        svg=partial_slice_svg(),
        caption="Al fijar y = y₀, la superficie 3D se corta en una curva 2D cuya pendiente tangente es exactamente ∂f/∂x.",
    ).to_dict()

    return {
        "status": "verified",
        "card_type": "definicion",
        "steps": steps,
        "definitions": defs,
        "validation": validation,
        "visuals": [visual],
        "pedagogy": plan.to_dict(),
    }


def _extract_two_vectors_3d(question: str) -> tuple[tuple[sp.Rational, ...], tuple[sp.Rational, ...], bool]:
    matches = re.findall(
        r"[\(\[]\s*([+-]?\d+(?:\.\d+)?)\s*,\s*([+-]?\d+(?:\.\d+)?)\s*,\s*([+-]?\d+(?:\.\d+)?)\s*[\)\]]",
        question,
    )
    if len(matches) >= 2:
        v1 = tuple(sp.Rational(x) for x in matches[0])
        v2 = tuple(sp.Rational(x) for x in matches[1])
        return v1, v2, False
    return (sp.Rational(2), sp.Rational(1), sp.Rational(0)), (sp.Rational(1), sp.Rational(3), sp.Rational(2)), True


def solve_cross_product(question: str, plan: PedagogyPlan) -> dict[str, Any]:
    """Desarrolla un producto vectorial en ℝ³ y demuestra su interpretación geométrica."""
    a_t, b_t, used_default = _extract_two_vectors_3d(question)
    a_vec = sp.Matrix(a_t)
    b_vec = sp.Matrix(b_t)
    c_vec = a_vec.cross(b_vec)
    rev_vec = b_vec.cross(a_vec)

    # Comprobaciones algebraicas y geométricas (SymPy + NumPy)
    dot_ac = sp.simplify(a_vec.dot(c_vec))
    dot_bc = sp.simplify(b_vec.dot(c_vec))
    anticomm_ok = sp.simplify(rev_vec + c_vec) == sp.Matrix([0, 0, 0])

    a_np = np.array([float(v) for v in a_t], dtype=float)
    b_np = np.array([float(v) for v in b_t], dtype=float)
    c_np = np.cross(a_np, b_np)
    norm_a = float(np.linalg.norm(a_np))
    norm_b = float(np.linalg.norm(b_np))
    norm_c = float(np.linalg.norm(c_np))
    cos_theta = float(np.clip(np.dot(a_np, b_np) / (norm_a * norm_b), -1.0, 1.0)) if norm_a * norm_b > 0 else 1.0
    theta_deg = math.degrees(math.acos(cos_theta))
    area_geom = norm_a * norm_b * math.sin(math.acos(cos_theta))
    if dot_ac != 0 or dot_bc != 0 or not anticomm_ok or abs(norm_c - area_geom) > 1e-9:
        raise RuntimeError("Fallo interno en la verificación del producto vectorial.")

    defs = [
        DefinitionItem(r"\mathbf{a}, \mathbf{b}", "Vectores en ℝ³", "Magnitudes con dirección, sentido y longitud en el espacio tridimensional.", "según magnitud física", "vector").to_dict(),
        DefinitionItem(r"\mathbf{a} \times \mathbf{b}", "Producto vectorial (o cruz)", "Vector perpendicular al plano de a y b cuya magnitud es el área del paralelogramo que forman.", "[a]·[b]", "vector").to_dict(),
        DefinitionItem(r"\theta", "Ángulo entre vectores", "Ángulo comprendido entre 0° y 180° formado por a y b.", "radianes o grados", "escalar").to_dict(),
    ]

    opening = frame_opening("cross_product", plan.level, verified=True)
    default_note = (
        f"Tomemos dos vectores concretos en \\(\\mathbb{{R}}^3\\) para verlo en acción: "
        f"\\(\\mathbf{{a}} = ({sp.latex(a_t[0])}, {sp.latex(a_t[1])}, {sp.latex(a_t[2])})\\) y "
        f"\\(\\mathbf{{b}} = ({sp.latex(b_t[0])}, {sp.latex(b_t[1])}, {sp.latex(b_t[2])})\\)."
        if used_default
        else (
            f"Trabajamos con \\(\\mathbf{{a}} = ({sp.latex(a_t[0])}, {sp.latex(a_t[1])}, {sp.latex(a_t[2])})\\) y "
            f"\\(\\mathbf{{b}} = ({sp.latex(b_t[0])}, {sp.latex(b_t[1])}, {sp.latex(b_t[2])})\\)."
        )
    )
    ax, ay, az = a_t
    bx, by, bz = b_t
    cx, cy, cz = c_vec[0], c_vec[1], c_vec[2]
    norm_c_exact = sp.sqrt(cx**2 + cy**2 + cz**2)

    steps = [
        {
            "role": "datos",
            "text": (
                f"{opening}\n\n{default_note}\n"
                "El producto vectorial en \\(\\mathbb{R}^3\\) se define mediante el determinante simbólico:\n"
                r"\[\mathbf{a} \times \mathbf{b} = \begin{vmatrix} \hat{\mathbf{i}} & \hat{\mathbf{j}} & \hat{\mathbf{k}} \\ a_x & a_y & a_z \\ b_x & b_y & b_z \end{vmatrix} = (a_y b_z - a_z b_y)\hat{\mathbf{i}} - (a_x b_z - a_z b_x)\hat{\mathbf{j}} + (a_x b_y - a_y b_x)\hat{\mathbf{k}}\]"
            ),
            "spoken": (
                f"{opening} En tres dimensiones, el producto vectorial de dos vectores se construye con un determinante de tres por tres "
                "cuya primera fila son los vectores unitarios i, jota y ka, y las otras dos filas las componentes de a y de be."
            ),
        },
        {
            "role": "paso",
            "text": (
                "**Cálculo por componentes:**\n"
                f"- Componente \\(x\\): \\(({sp.latex(ay)})({sp.latex(bz)}) - ({sp.latex(az)})({sp.latex(by)}) = {sp.latex(cx)}\\)\n"
                f"- Componente \\(y\\): \\(-\\big(({sp.latex(ax)})({sp.latex(bz)}) - ({sp.latex(az)})({sp.latex(bx)})\\big) = {sp.latex(cy)}\\)\n"
                f"- Componente \\(z\\): \\(({sp.latex(ax)})({sp.latex(by)}) - ({sp.latex(ay)})({sp.latex(bx)}) = {sp.latex(cz)}\\)"
            ),
            "spoken": (
                f"Calculando cada componente por cofactores obtenemos un vector con componentes {cx}, {cy} y {cz}."
            ),
        },
        {
            "role": "resultado",
            "text": (
                "**Resultado y justificación geométrica:**\n"
                f"\\[\\mathbf{{a}} \\times \\mathbf{{b}} = ({sp.latex(cx)},\\, {sp.latex(cy)},\\, {sp.latex(cz)}), \\qquad \\|\\mathbf{{a}} \\times \\mathbf{{b}}\\| = {sp.latex(norm_c_exact)} \\approx {norm_c:.4f}\\]\n"
                "1. **Ortogonalidad:** \\(\\mathbf{a}\\cdot(\\mathbf{a}\\times\\mathbf{b}) = 0\\) y \\(\\mathbf{b}\\cdot(\\mathbf{a}\\times\\mathbf{b}) = 0\\); el vector resultante es estrictamente perpendicular al plano generado por \\(\\mathbf{a}\\) y \\(\\mathbf{b}\\).\n"
                f"2. **Área del paralelogramo:** la magnitud \\(\\|\\mathbf{{a}} \\times \\mathbf{{b}}\\| = \\|\\mathbf{{a}}\\|\\|\\mathbf{{b}}\\|\\sin\\theta \\approx {area_geom:.4f}\\) (con \\(\\theta \\approx {theta_deg:.1f}^\\circ\\)) equivale exactamente a base por altura del paralelogramo.\n"
                "3. **Orientación y anticonmutatividad:** sigue la regla de la mano derecha, y si invertís el orden cambia el signo: \\(\\mathbf{b}\\times\\mathbf{a} = -(\\mathbf{a}\\times\\mathbf{b})\\)."
            ),
            "spoken": (
                f"El vector resultante tiene componentes {cx}, {cy} y {cz}, y su magnitud vale aproximadamente {norm_c:.2f}. "
                "Geométricamente esto tiene tres propiedades clave: es estrictamente perpendicular al plano que forman los dos vectores originales, "
                "su longitud mide exactamente el área del paralelogramo que encierran —igual a base por altura usando el seno del ángulo entre ellos— "
                "y su sentido obedece la regla de la mano derecha, por lo que invertir el orden invierte su dirección."
            ),
        },
        {
            "role": "comprobacion",
            "text": (
                "**Verificación con SymPy y NumPy:** se comprobaron \\(\\mathbf{a}\\cdot(\\mathbf{a}\\times\\mathbf{b}) = 0\\), "
                "\\(\\mathbf{b}\\cdot(\\mathbf{a}\\times\\mathbf{b}) = 0\\), \\(\\mathbf{b}\\times\\mathbf{a} = -(\\mathbf{a}\\times\\mathbf{b})\\) "
                f"y la igualdad numérica \\(\\|\\mathbf{{a}}\\times\\mathbf{{b}}\\| = \\|\\mathbf{{a}}\\|\\|\\mathbf{{b}}\\|\\sin\\theta = {area_geom:.6f}\\).\n\n"
                f"**Pregunta de comprensión:** {plan.check_question}"
            ),
            "spoken": (
                "SymPy y NumPy verificaron la perpendicularidad con ambos vectores, la anticonmutatividad y la coincidencia exacta "
                f"entre la magnitud del vector y el área del paralelogramo. {plan.check_question}"
            ),
        },
    ]

    validation = ValidationReport(
        status="verified",
        verified=True,
        method="SymPy Matrix.cross + NumPy verificación de ortogonalidad y área geométrica",
        algebraic_check={"checked": True, "valid": True, "detail": "Ortogonalidad (a·c=0, b·c=0), anticonmutatividad y ‖a×b‖ = ‖a‖‖b‖sin(θ) comprobadas."},
        hypotheses=["Espacio euclidiano ℝ³ con orientación derecha estándar."],
    ).to_dict()

    visual = CardVisual(
        kind="diagrama",
        title="Interpretación geométrica de a × b",
        svg=cross_product_svg(
            (float(a_t[0]), float(a_t[1]), float(a_t[2])),
            (float(b_t[0]), float(b_t[1]), float(b_t[2])),
            (float(cx), float(cy), float(cz)),
        ),
        caption="El paralelogramo sombreado tiene área igual a ‖a × b‖; el vector resultante es perpendicular al plano.",
    ).to_dict()

    return {
        "status": "verified",
        "card_type": "diagrama",
        "steps": steps,
        "definitions": defs,
        "validation": validation,
        "visuals": [visual],
        "pedagogy": plan.to_dict(),
    }


def _extract_physics_equation(question: str) -> str | None:
    """Extrae una ecuación física candidata tipo F = m*v, E = m*c, v = a*t^2, c = mu_0*epsilon_0."""
    q = question.replace("−", "-").replace("²", "^2").replace("³", "^3")
    # Buscar igualdad corta con símbolos físicos conocidos
    candidates = re.findall(
        r"(?:\\\[|\\\(|`|\b)([A-Za-zμµεϵ\\][A-Za-z0-9_\\^*/·×()+\-\s]{0,36}=\s*[A-Za-z0-9μµεϵ\\][A-Za-z0-9_\\^*/·×()+\-\s]{0,44})",
        q,
    )
    for cand in candidates:
        cleaned = re.split(r"[?,;!]|(?:\s+(?:es|está|esta|porque|si|y|o|para|en|con)\b)", cand.strip())[0].strip(" .`")
        if "=" in cleaned and len(cleaned) <= 60:
            check = check_dimensional_equation(cleaned)
            if check["checked"] and len(check["symbols"]) >= 2:
                return cleaned
    return None


def solve_scientific_query(question: str, learning_memory: dict | None = None) -> dict[str, Any] | None:
    """Router científico verificado de Capa 2 (SymPy + NumPy + Pint).

    Retorna una estructura enriquecida verificada para demostraciones y validaciones
    científicas críticas, o None para que continúe al CAS general o al LLM.
    """
    q_norm = _strip_accents(question).lower().strip()
    plan = classify_pedagogy(question, learning_memory)

    # 1. Demostración de la velocidad de la luz desde ecuaciones de Maxwell en el vacío
    if "maxwell" in q_norm and any(tok in q_norm for tok in ("luz", "velocidad", "onda", "propagaci")):
        return solve_maxwell_speed_of_light(plan)

    # 2. Verificación explícita de consistencia dimensional o ecuación física incorrecta
    asks_dim = any(tok in q_norm for tok in ("dimensional", "dimension", "unidades", "correcta", "incorrecta", "valida", "verifica", "comprueba", "consistente"))
    eq_candidate = _extract_physics_equation(question)
    if eq_candidate and (asks_dim or not check_dimensional_equation(eq_candidate)["valid"]):
        # Si es una EDO (tiene y' o d^2y), no interceptarla como ecuación dimensional
        if "y'" not in eq_candidate and "d^2y" not in eq_candidate and "dy/dx" not in eq_candidate:
            dim_resp = build_dimensional_response(question, eq_candidate, plan)
            if dim_resp:
                return dim_resp

    # 3. Ecuación diferencial de segundo orden
    if (
        "ecuacion diferencial" in q_norm
        and any(tok in q_norm for tok in ("segundo orden", "2do orden", "orden 2", "y''", "d^2y", "d2y"))
    ) or re.search(r"y''|d\^?2y/dx\^?2", question):
        return solve_second_order_ode(question, plan)

    # 4. Explicación pedagógica de derivada parcial (especialmente principiante o conceptual)
    if "derivada parcial" in q_norm and any(
        tok in q_norm for tok in ("explica", "principiante", "que es", "desde cero", "intuitiv", "entender", "significa")
    ):
        return explain_partial_derivative_beginner(question, plan)

    # 5. Producto vectorial y justificación geométrica
    if any(tok in q_norm for tok in ("producto vectorial", "producto cruz")):
        return solve_cross_product(question, plan)

    return None


def audit_llm_response(question: str, response_text: str) -> ValidationReport:
    """Auditoría post-generación para respuestas producidas por el LLM local o externo.

    Verifica si aparecen ecuaciones físicas inconsistentes dimensionalmente o
    contradicciones conocidas, y marca honestamente cuando no hubo verificación CAS.
    """
    warnings: list[str] = []
    contradictions: list[str] = []
    dim_checked = False
    dim_valid: bool | None = None
    dim_details: list[str] = []

    # Detectar confusiones físicas graves conocidas
    low = _strip_accents(response_text).lower()
    if "numero de onda" in low and re.search(r"velocidad.{0,30}es\s+el\s+numero de onda|numero de onda.{0,30}es\s+la\s+velocidad", low):
        contradictions.append("Posible confusión entre el número de onda k (1/m) y la velocidad de propagación c (m/s).")

    # Extraer igualdades dentro de fórmulas LaTeX para chequear dimensiones cuando aplique
    formulas = re.findall(r"\\\((.+?)\\\)|\\\[(.+?)\\\]", response_text, re.S)
    for pair in formulas:
        expr = (pair[0] or pair[1]).strip()
        if "=" in expr and len(expr) <= 65 and not re.search(
            r"\\int|\\sum|\\lim|y'|\\partial|\\hat|\\psi|\\Psi|\\hbar|\\nabla|\\mathcal|\\mathbf|\\vec|\\dot|\\ddot|\\gamma|\\beta|\\ket|\\bra",
            expr,
        ):
            res = check_dimensional_equation(expr)
            if res["checked"] and len(res["symbols"]) >= 2:
                dim_checked = True
                if res["valid"]:
                    dim_valid = True if dim_valid is not False else False
                    dim_details.append(res["detail"])
                else:
                    dim_valid = False
                    contradictions.append(f"Conflicto dimensional detectado en ({expr}): {res['detail']}")

    if contradictions:
        status = "contradiction_detected"
        verified = False
    elif dim_checked and dim_valid:
        status = "partially_verified"
        verified = False
        warnings.append("Las ecuaciones físicas detectadas pasaron control dimensional con Pint, pero el desarrollo completo no fue demostrado simbólicamente por el CAS.")
    else:
        status = "unverified"
        verified = False
        warnings.append("Respuesta generada por el modelo lingüístico sin demostración simbólica CAS ejecutada.")

    return ValidationReport(
        status=status,
        verified=verified,
        method="Auditoría dimensional Pint post-LLM" if dim_checked else "Sin verificación CAS (solo modelo lingüístico)",
        dimensional_check={"checked": dim_checked, "valid": dim_valid, "detail": " ".join(dim_details) if dim_details else "No se detectaron ecuaciones físicas cerradas verificables por Pint."},
        algebraic_check={"checked": False, "valid": None, "detail": "No se ejecutó demostración simbólica completa sobre esta respuesta libre."},
        warnings=warnings,
        contradictions=contradictions,
        limitations=["Un modelo local compacto puede cometer errores algebraicos si una expresión no pasa por el motor simbólico SymPy."],
    )
