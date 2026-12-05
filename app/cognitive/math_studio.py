"""SERAPH Math Studio — MathSceneRegistry y catálogo completo de 11 niveles (Secciones 5 y 6).

Arquitectura híbrida y verificada con SymPy:
- Registra el catálogo completo de los 11 niveles solicitados declarando con total honestidad
  qué escenas están implementadas (`implemented: True`) y cuáles permanecen pendientes (`implemented: False`).
- Implementa plantillas reutilizables e interactivas con parámetros en vivo y pasos progresivos para los
  niveles críticos 1 a 4, además de Pitágoras y balanza virtual (Nivel 5) y enlace al motor de Cálculo (Nivel 7).
- Jamás muestra como disponible una escena no implementada y jamás omite restricciones de dominio
  (p. ej. x ≠ 3 en (x² - 9)/(x - 3) o a ≠ 0 en leyes de exponentes).
"""
from __future__ import annotations

import math
from typing import Any

import sympy as sp

LEVEL_TITLES: dict[int, str] = {
    1: "Nivel 1 · Aritmética fundamental",
    2: "Nivel 2 · Jerarquía de operaciones",
    3: "Nivel 3 · Potencias y radicales",
    4: "Nivel 4 · Álgebra elemental",
    5: "Nivel 5 · Ecuaciones y geometría",
    6: "Nivel 6 · Trigonometría y funciones",
    7: "Nivel 7 · Cálculo diferencial",
    8: "Nivel 8 · Cálculo integral",
    9: "Nivel 9 · Álgebra lineal y cálculo multivariable",
    10: "Nivel 10 · Cálculo vectorial y tensorial",
    11: "Nivel 11 · Matemáticas aplicadas",
}


# ---------------------------------------------------------------------------
# Plantillas interactivas verificadas con SymPy (Niveles 1–4 + Pitágoras + Balanza + Cálculo)
# ---------------------------------------------------------------------------

def _build_number_line_integers(params: dict[str, Any]) -> dict[str, Any]:
    a = int(max(-12, min(12, round(float(params.get("a", -3))))))
    b = int(max(-12, min(12, round(float(params.get("b", -5))))))
    op = str(params.get("op", "add")).lower()
    if op not in {"add", "sub", "abs"}:
        op = "add"

    if op == "sub":
        res = int(sp.Integer(a) - sp.Integer(b))
        eff_delta = -b
        expr_plain = f"({a}) - ({b}) = {res}"
        expr_tex = f"({a}) - ({b}) = ({a}) + ({eff_delta}) = {res}"
        step3_desc = f"Restar {b} equivale a desplazarse {eff_delta:+d} unidades desde {a}."
    elif op == "abs":
        res = int(abs(sp.Integer(a)))
        eff_delta = 0
        expr_plain = f"|{a}| = {res}"
        expr_tex = f"|{a}| = {res}"
        step3_desc = f"El valor absoluto mide la distancia no negativa entre 0 y {a}: {res} unidades."
    else:
        res = int(sp.Integer(a) + sp.Integer(b))
        eff_delta = b
        expr_plain = f"({a}) + ({b}) = {res}"
        expr_tex = f"({a}) + ({b}) = {res}"
        step3_desc = f"Desde {a}, desplazarse {b:+d} unidades ({'a la izquierda' if b < 0 else 'a la derecha'})."

    span = max(10, abs(a) + 3, abs(res) + 3)
    steps = [
        {
            "id": "origin",
            "title": "Ubicar el origen y los signos",
            "highlight_ids": ["origin"],
            "equation_latex": f"0 \\in \\mathbb{{Z}},\\quad a = {a}",
            "equation_plain": f"Origen en 0, punto inicial a = {a}",
            "brief": "El origen 0 separa los enteros negativos (izquierda) de los positivos (derecha).",
            "visual_state": {"stage": 0},
        },
        {
            "id": "first_jump",
            "title": f"Desplazamiento inicial hasta {a}",
            "highlight_ids": ["vec_a", "pt_a"],
            "equation_latex": f"0 \\xrightarrow{{{a:+d}}} {a}",
            "equation_plain": f"0 -> {a}",
            "brief": f"Partimos de 0 y avanzamos {a:+d} unidades hasta ubicar {a}.",
            "visual_state": {"stage": 1},
        },
        {
            "id": "second_jump",
            "title": "Segundo desplazamiento" if op != "abs" else "Medir distancia al origen",
            "highlight_ids": ["vec_b", "pt_res"],
            "equation_latex": expr_tex,
            "equation_plain": expr_plain,
            "brief": step3_desc,
            "visual_state": {"stage": 2},
        },
        {
            "id": "result_summary",
            "title": "Resultado verificado y orden",
            "highlight_ids": ["pt_res", "abs_dist"],
            "equation_latex": f"{expr_tex},\\quad |{res}| = {abs(res)}",
            "equation_plain": f"{expr_plain} (distancia al origen: {abs(res)})",
            "brief": f"Posición final: {res}. Distancia al origen: |{res}| = {abs(res)}.",
            "visual_state": {"stage": 3},
        },
    ]
    return {
        "parameters": {"a": a, "b": b, "op": op},
        "verified_expressions": [
            {"label": "Operación", "latex": expr_tex, "plain": expr_plain},
            {"label": "Valor absoluto", "latex": f"|{a}| = {abs(a)},\\; |{res}| = {abs(res)}", "plain": f"|{a}| = {abs(a)}, |{res}| = {abs(res)}"},
        ],
        "domain_restrictions": ["Conjunto de trabajo: enteros Z (válido para toda recta real R)."],
        "steps": steps,
        "visual_spec": {
            "renderer": "number_line",
            "min": -span,
            "max": span,
            "a": a,
            "b": b,
            "eff_delta": eff_delta,
            "result": res,
            "op": op,
        },
    }


def _build_fractions_visual(params: dict[str, Any]) -> dict[str, Any]:
    n1 = int(max(1, min(12, round(float(params.get("n1", 1))))))
    d1 = int(max(1, min(12, round(float(params.get("d1", 2))))))
    n2 = int(max(1, min(12, round(float(params.get("n2", 1))))))
    d2 = int(max(1, min(12, round(float(params.get("d2", 3))))))
    op = str(params.get("op", "add")).lower()
    if op not in {"add", "sub", "mul", "div"}:
        op = "add"

    f1 = sp.Rational(n1, d1)
    f2 = sp.Rational(n2, d2)
    lcm_d = int(sp.lcm(d1, d2))
    eq1 = n1 * (lcm_d // d1)
    eq2 = n2 * (lcm_d // d2)

    if op == "sub":
        res = f1 - f2
        raw_num = eq1 - eq2
        op_sym = "-"
    elif op == "mul":
        res = f1 * f2
        raw_num = n1 * n2
        op_sym = "\\cdot"
    elif op == "div":
        res = f1 / f2
        raw_num = n1 * d2
        op_sym = "\\div"
    else:
        res = f1 + f2
        raw_num = eq1 + eq2
        op_sym = "+"

    res_num, res_den = int(res.p), int(res.q)
    dec_val = round(float(res), 4)
    pct_val = round(float(res) * 100.0, 2)

    if op in {"add", "sub"}:
        steps = [
            {
                "id": "original_bars",
                "title": "Representar cada fracción en barras",
                "highlight_ids": ["bar_1", "bar_2"],
                "equation_latex": f"\\frac{{{n1}}}{{{d1}}} {op_sym} \\frac{{{n2}}}{{{d2}}}",
                "equation_plain": f"{n1}/{d1} {'+' if op == 'add' else '-'} {n2}/{d2}",
                "brief": f"Las particiones iniciales ({d1} y {d2}) tienen tamaños distintos y no pueden sumarse directamente.",
                "visual_state": {"stage": 0},
            },
            {
                "id": "common_denom",
                "title": f"Buscar denominador común: mcm({d1}, {d2}) = {lcm_d}",
                "highlight_ids": ["grid_common"],
                "equation_latex": f"\\operatorname{{mcm}}({d1}, {d2}) = {lcm_d}",
                "equation_plain": f"mcm({d1}, {d2}) = {lcm_d}",
                "brief": f"Subdividimos ambas unidades en {lcm_d} partes iguales para trabajar con la misma unidad.",
                "visual_state": {"stage": 1},
            },
            {
                "id": "equivalent_fractions",
                "title": "Fracciones equivalentes",
                "highlight_ids": ["bar_1_eq", "bar_2_eq"],
                "equation_latex": f"\\frac{{{n1}}}{{{d1}}} = \\frac{{{eq1}}}{{{lcm_d}}},\\quad \\frac{{{n2}}}{{{d2}}} = \\frac{{{eq2}}}{{{lcm_d}}}",
                "equation_plain": f"{n1}/{d1} = {eq1}/{lcm_d} y {n2}/{d2} = {eq2}/{lcm_d}",
                "brief": f"Multiplicamos numerador y denominador por el mismo factor: la región sombreada no cambia de tamaño.",
                "visual_state": {"stage": 2},
            },
            {
                "id": "combine_simplify",
                "title": "Combinar y simplificar",
                "highlight_ids": ["bar_result"],
                "equation_latex": f"\\frac{{{eq1}}}{{{lcm_d}}} {op_sym} \\frac{{{eq2}}}{{{lcm_d}}} = \\frac{{{raw_num}}}{{{lcm_d}}} = {sp.latex(res)} \\approx {dec_val}",
                "equation_plain": f"{eq1}/{lcm_d} {'+' if op == 'add' else '-'} {eq2}/{lcm_d} = {raw_num}/{lcm_d} = {res_num}/{res_den} (~{dec_val})",
                "brief": f"Sumando/restando numeradores obtenemos {raw_num}/{lcm_d}, simplificado a {res_num}/{res_den} ({pct_val}%).",
                "visual_state": {"stage": 3},
            },
        ]
    else:
        steps = [
            {
                "id": "original_bars",
                "title": "Fracciones de partida",
                "highlight_ids": ["bar_1", "bar_2"],
                "equation_latex": f"\\frac{{{n1}}}{{{d1}}} {op_sym} \\frac{{{n2}}}{{{d2}}}",
                "equation_plain": f"{n1}/{d1} {'*' if op == 'mul' else '/'} {n2}/{d2}",
                "brief": "Interpretamos la operación como fracción de una fracción o recíproco.",
                "visual_state": {"stage": 0},
            },
            {
                "id": "combine_simplify",
                "title": "Resultado exacto y decimal",
                "highlight_ids": ["bar_result"],
                "equation_latex": f"\\frac{{{n1}}}{{{d1}}} {op_sym} \\frac{{{n2}}}{{{d2}}} = {sp.latex(res)} \\approx {dec_val}",
                "equation_plain": f"= {res_num}/{res_den} (~{dec_val})",
                "brief": f"Resultado irreducible verificado con SymPy: {res_num}/{res_den} ({dec_val}).",
                "visual_state": {"stage": 3},
            },
        ]

    return {
        "parameters": {"n1": n1, "d1": d1, "n2": n2, "d2": d2, "op": op},
        "verified_expressions": [
            {"label": "Equivalentes", "latex": f"\\frac{{{eq1}}}{{{lcm_d}}},\\; \\frac{{{eq2}}}{{{lcm_d}}}", "plain": f"{eq1}/{lcm_d}, {eq2}/{lcm_d}"},
            {"label": "Resultado irreducible", "latex": f"{sp.latex(res)} \\approx {dec_val} \\; ({pct_val}\\%)", "plain": f"{res_num}/{res_den} ({dec_val}, {pct_val}%)"},
        ],
        "domain_restrictions": ["Denominadores estrictamente distintos de cero (d₁ ≠ 0, d₂ ≠ 0)."],
        "steps": steps,
        "visual_spec": {
            "renderer": "fractions",
            "n1": n1, "d1": d1,
            "n2": n2, "d2": d2,
            "lcm": lcm_d,
            "eq1": eq1, "eq2": eq2,
            "raw_num": raw_num,
            "res_num": res_num, "res_den": res_den,
            "op": op,
            "decimal": dec_val,
        },
    }


def _build_primes_gcd_lcm(params: dict[str, Any]) -> dict[str, Any]:
    a = int(max(2, min(360, round(float(params.get("a", 24))))))
    b = int(max(2, min(360, round(float(params.get("b", 36))))))
    fa = sp.factorint(a)
    fb = sp.factorint(b)
    g = int(sp.gcd(a, b))
    l = int(sp.lcm(a, b))

    def fmt_fac(f: dict[int, int]) -> str:
        return " \\cdot ".join(f"{p}^{{{e}}}" if e > 1 else str(p) for p, e in sorted(f.items()))

    def fmt_plain(f: dict[int, int]) -> str:
        return " × ".join(f"{p}^{e}" if e > 1 else str(p) for p, e in sorted(f.items()))

    steps = [
        {
            "id": "factor_a",
            "title": f"Factorización prima de {a}",
            "highlight_ids": ["tree_a"],
            "equation_latex": f"{a} = {fmt_fac(fa)}",
            "equation_plain": f"{a} = {fmt_plain(fa)}",
            "brief": f"Descomponemos {a} en factores primos únicos.",
            "visual_state": {"stage": 0},
        },
        {
            "id": "factor_b",
            "title": f"Factorización prima de {b}",
            "highlight_ids": ["tree_b"],
            "equation_latex": f"{b} = {fmt_fac(fb)}",
            "equation_plain": f"{b} = {fmt_plain(fb)}",
            "brief": f"Descomponemos {b} para comparar los exponentes de cada primo.",
            "visual_state": {"stage": 1},
        },
        {
            "id": "gcd_step",
            "title": "Máximo común divisor (intersección)",
            "highlight_ids": ["venn_inter"],
            "equation_latex": f"\\operatorname{{MCD}}({a}, {b}) = {g}",
            "equation_plain": f"MCD({a}, {b}) = {g}",
            "brief": "Tomamos los primos comunes con el menor exponente.",
            "visual_state": {"stage": 2},
        },
        {
            "id": "lcm_step",
            "title": "Mínimo común múltiplo (unión)",
            "highlight_ids": ["venn_union"],
            "equation_latex": f"\\operatorname{{MCM}}({a}, {b}) = {l},\\quad \\operatorname{{MCD}}\\cdot\\operatorname{{MCM}} = {g * l} = {a}\\cdot{b}",
            "equation_plain": f"MCM({a}, {b}) = {l} (MCD × MCM = {a} × {b} = {a * b})",
            "brief": "Tomamos todos los primos con el mayor exponente y verificamos MCD·MCM = a·b.",
            "visual_state": {"stage": 3},
        },
    ]
    return {
        "parameters": {"a": a, "b": b},
        "verified_expressions": [
            {"label": "Factores primos", "latex": f"{a} = {fmt_fac(fa)},\\quad {b} = {fmt_fac(fb)}", "plain": f"{a} = {fmt_plain(fa)}; {b} = {fmt_plain(fb)}"},
            {"label": "MCD y MCM", "latex": f"\\operatorname{{MCD}} = {g},\\quad \\operatorname{{MCM}} = {l}", "plain": f"MCD = {g}, MCM = {l}"},
        ],
        "domain_restrictions": ["Teorema fundamental de la aritmética: enteros positivos n ≥ 2."],
        "steps": steps,
        "visual_spec": {
            "renderer": "primes_venn",
            "a": a, "b": b,
            "factors_a": {str(k): int(v) for k, v in fa.items()},
            "factors_b": {str(k): int(v) for k, v in fb.items()},
            "gcd": g, "lcm": l,
        },
    }


def _build_mult_div_area(params: dict[str, Any]) -> dict[str, Any]:
    a = int(max(1, min(12, round(float(params.get("a", 4))))))
    b = int(max(1, min(12, round(float(params.get("b", 6))))))
    divisor = int(max(1, min(12, round(float(params.get("divisor", 5))))))
    prod = a * b
    q, rem = divmod(prod, divisor)
    steps = [
        {
            "id": "grid_build",
            "title": f"Agrupación rectangular {a} × {b}",
            "highlight_ids": ["area_grid"],
            "equation_latex": f"{a} \\times {b} = {prod}",
            "equation_plain": f"{a} × {b} = {prod}",
            "brief": f"{a} filas de {b} unidades forman un rectángulo de área {prod}.",
            "visual_state": {"stage": 0},
        },
        {
            "id": "commutativity",
            "title": "Conmutatividad del producto",
            "highlight_ids": ["area_grid"],
            "equation_latex": f"{a} \\times {b} = {b} \\times {a} = {prod}",
            "equation_plain": f"{a} × {b} = {b} × {a} = {prod}",
            "brief": "Rotar el rectángulo conserva exactamente la misma cantidad de celdas.",
            "visual_state": {"stage": 1},
        },
        {
            "id": "division_groups",
            "title": f"División entera entre {divisor}",
            "highlight_ids": ["div_groups"],
            "equation_latex": f"{prod} = {divisor} \\cdot {q} + {rem}",
            "equation_plain": f"{prod} ÷ {divisor} = {q} con residuo {rem}",
            "brief": f"Al agrupar {prod} unidades de {divisor} en {divisor} salen {q} grupos completos y sobran {rem}.",
            "visual_state": {"stage": 2},
        },
    ]
    return {
        "parameters": {"a": a, "b": b, "divisor": divisor},
        "verified_expressions": [
            {"label": "Producto (área)", "latex": f"{a} \\times {b} = {prod}", "plain": f"{a} × {b} = {prod}"},
            {"label": "Algoritmo de división", "latex": f"{prod} = {divisor}\\cdot{q} + {rem}", "plain": f"{prod} = {divisor}×{q} + {rem}"},
        ],
        "domain_restrictions": ["Divisor estrictamente distinto de cero (divisor > 0)."],
        "steps": steps,
        "visual_spec": {"renderer": "mult_div_grid", "a": a, "b": b, "prod": prod, "divisor": divisor, "quotient": q, "remainder": rem},
    }


def _build_order_of_operations(params: dict[str, Any]) -> dict[str, Any]:
    preset = str(params.get("preset", "nested_neg"))
    if preset == "neg_power_contrast":
        steps = [
            {
                "id": "compare_setup",
                "title": "Comparar (−2)² frente a −2²",
                "highlight_ids": ["left_expr", "right_expr"],
                "equation_latex": "(-2)^2 \\quad \\text{vs.} \\quad -2^2",
                "equation_plain": "(-2)^2 vs. -2^2",
                "brief": "El paréntesis cambia radicalmente la base de la potencia.",
                "visual_state": {"stage": 0, "active_token": "both"},
            },
            {
                "id": "eval_paren",
                "title": "Con paréntesis: la base es −2",
                "highlight_ids": ["left_expr"],
                "equation_latex": "(-2)^2 = (-2) \\cdot (-2) = +4",
                "equation_plain": "(-2)^2 = (-2) * (-2) = 4",
                "brief": "El signo negativo está incluido dentro de la base elevada al cuadrado.",
                "visual_state": {"stage": 1, "active_token": "left"},
            },
            {
                "id": "eval_no_paren",
                "title": "Sin paréntesis: la potencia tiene mayor prioridad que el signo",
                "highlight_ids": ["right_expr"],
                "equation_latex": "-2^2 = -(2^2) = -(4) = -4",
                "equation_plain": "-2^2 = -(2^2) = -4",
                "brief": "Primero se evalúa 2² = 4 y después se aplica el signo negativo.",
                "visual_state": {"stage": 2, "active_token": "right"},
            },
            {
                "id": "conclusion",
                "title": "Diferencia verificada",
                "highlight_ids": ["left_expr", "right_expr"],
                "equation_latex": "(-2)^2 = 4 \\neq -4 = -2^2",
                "equation_plain": "(-2)^2 = 4 ≠ -4 = -2^2",
                "brief": "Los paréntesis no son decoración: fijan la estructura del árbol de evaluación.",
                "visual_state": {"stage": 3, "active_token": "done"},
            },
        ]
        expr_nodes = [
            {"step": 0, "expr": "(-2)^2   vs   -2^2", "focus": "Estructura y prioridad"},
            {"step": 1, "expr": "(-2) × (-2) = 4", "focus": "Paréntesis incluye el signo"},
            {"step": 2, "expr": "-(2 × 2) = -4", "focus": "Potencia antes que signo unario"},
            {"step": 3, "expr": "4 ≠ -4", "focus": "Resultado final"},
        ]
    else:
        # Expresión con paréntesis anidados, potencias, división/multiplicación izquierda->derecha y contraste (-2)^2 vs -2^2
        # 3 + 12 / 3 * (2 + (-2)^2) - 2^2 = 3 + 4 * 6 - 4 = 23
        val_check = int(sp.sympify("3 + (12/3)*(2 + (-2)**2) - 2**2"))
        steps = [
            {
                "id": "full_expr",
                "title": "Expresión completa y árbol de prioridades",
                "highlight_ids": ["node_all"],
                "equation_latex": "3 + 12 \\div 3 \\cdot (2 + (-2)^2) - 2^2",
                "equation_plain": "3 + 12 ÷ 3 × (2 + (-2)^2) - 2^2",
                "brief": "Orden: 1) Paréntesis más internos, 2) Potencias, 3) × y ÷ de izquierda a derecha, 4) + y − de izquierda a derecha.",
                "visual_state": {"stage": 0},
            },
            {
                "id": "inner_power",
                "title": "Paso 1: Potencia dentro del paréntesis (−2)²",
                "highlight_ids": ["node_p1"],
                "equation_latex": "3 + 12 \\div 3 \\cdot (2 + \\mathbf{4}) - 2^2",
                "equation_plain": "(-2)^2 = 4  =>  3 + 12 ÷ 3 × (2 + 4) - 2^2",
                "brief": "Dentro del paréntesis, (−2)² = (−2)(−2) = +4.",
                "visual_state": {"stage": 1},
            },
            {
                "id": "close_paren",
                "title": "Paso 2: Resolver el paréntesis (2 + 4)",
                "highlight_ids": ["node_p2"],
                "equation_latex": "3 + 12 \\div 3 \\cdot \\mathbf{6} - 2^2",
                "equation_plain": "(2 + 4) = 6  =>  3 + 12 ÷ 3 × 6 - 2^2",
                "brief": "Reducimos completamente el paréntesis: 2 + 4 = 6.",
                "visual_state": {"stage": 2},
            },
            {
                "id": "outer_power",
                "title": "Paso 3: Potencia externa −2² = −4",
                "highlight_ids": ["node_p3"],
                "equation_latex": "3 + 12 \\div 3 \\cdot 6 - \\mathbf{4}",
                "equation_plain": "2^2 = 4 (con signo fuera) => 3 + 12 ÷ 3 × 6 - 4",
                "brief": "Aquí no hay paréntesis en −2²: se calcula 2² = 4 y se mantiene el menos.",
                "visual_state": {"stage": 3},
            },
            {
                "id": "mul_div_lr",
                "title": "Paso 4: División y multiplicación de izquierda a derecha",
                "highlight_ids": ["node_md"],
                "equation_latex": "3 + (12 \\div 3) \\cdot 6 - 4 = 3 + 4 \\cdot 6 - 4 = 3 + \\mathbf{24} - 4",
                "equation_plain": "12 ÷ 3 = 4, luego 4 × 6 = 24  =>  3 + 24 - 4",
                "brief": "División y multiplicación tienen igual jerarquía: siempre se resuelven de izquierda a derecha.",
                "visual_state": {"stage": 4},
            },
            {
                "id": "add_sub_lr",
                "title": "Paso 5: Suma y resta de izquierda a derecha",
                "highlight_ids": ["node_as"],
                "equation_latex": "3 + 24 - 4 = 27 - 4 = \\mathbf{" + str(val_check) + "}",
                "equation_plain": f"3 + 24 - 4 = {val_check}",
                "brief": f"Resultado final exacto verificado: {val_check}.",
                "visual_state": {"stage": 5},
            },
        ]
        expr_nodes = [
            {"step": 0, "expr": "3 + 12 ÷ 3 × (2 + (-2)²) - 2²", "focus": "Identificar paréntesis internos"},
            {"step": 1, "expr": "3 + 12 ÷ 3 × (2 + [4]) - 2²", "focus": "(-2)² = +4"},
            {"step": 2, "expr": "3 + 12 ÷ 3 × [6] - 2²", "focus": "2 + 4 = 6"},
            {"step": 3, "expr": "3 + 12 ÷ 3 × 6 - [4]", "focus": "-2² = -(2²) = -4"},
            {"step": 4, "expr": "3 + [24] - 4", "focus": "(12 ÷ 3) × 6 = 4 × 6 = 24"},
            {"step": 5, "expr": f"= {val_check}", "focus": "3 + 24 - 4 = 23"},
        ]

    return {
        "parameters": {"preset": preset},
        "verified_expressions": [
            {"label": "Regla clave de signo", "latex": "(-2)^2 = 4 \\neq -4 = -2^2", "plain": "(-2)^2 = 4 ≠ -4 = -2^2"},
            {"label": "Evaluación paso a paso", "latex": steps[-1]["equation_latex"], "plain": steps[-1]["equation_plain"]},
        ],
        "domain_restrictions": ["La multiplicación y división tienen la misma jerarquía (izquierda → derecha), igual que suma y resta."],
        "steps": steps,
        "visual_spec": {
            "renderer": "expr_steps",
            "preset": preset,
            "rows": expr_nodes,
        },
    }


def _build_exponent_laws(params: dict[str, Any]) -> dict[str, Any]:
    base = int(max(-5, min(6, round(float(params.get("base", 2))))))
    if base == 0:
        base = 2
    m = int(max(1, min(5, round(float(params.get("m", 3))))))
    n = int(max(1, min(5, round(float(params.get("n", 2))))))
    law = str(params.get("law", "product")).lower()
    if law not in {"product", "quotient", "power", "zero_neg"}:
        law = "product"

    b_sp = sp.Integer(base)
    if law == "quotient":
        exp_res = m - n
        val = sp.Rational(b_sp ** m, b_sp ** n)
        rule_tex = "a^m \\div a^n = a^{m-n} \\quad (a \\neq 0)"
        cond = ["Restricción obligatoria: a ≠ 0 (división por cero indefinida)."]
        steps = [
            {
                "id": "expand",
                "title": "Expandir numerador y denominador como factores",
                "highlight_ids": ["factors_top", "factors_bot"],
                "equation_latex": f"\\frac{{{base}^{{{m}}}}}{{{base}^{{{n}}}}} = \\frac{{{' \\cdot '.join([str(base)]*m)}}}{{{' \\cdot '.join([str(base)]*n)}}}",
                "equation_plain": f"{base}^{m} / {base}^{n}",
                "brief": f"Cada potencia natural representa multiplicación repetida de la base {base}.",
                "visual_state": {"stage": 0},
            },
            {
                "id": "cancel",
                "title": f"Cancelar {min(m, n)} factores comunes (válido pues {base} ≠ 0)",
                "highlight_ids": ["cancel_pairs"],
                "equation_latex": f"\\frac{{{base}^{{{m}}}}}{{{base}^{{{n}}}}} = {base}^{{{m}-{n}}} = {base}^{{{exp_res}}}",
                "equation_plain": f"{base}^({m}-{n}) = {base}^{exp_res}",
                "brief": f"Al cancelar pares iguales {base}/{base} = 1 (solo porque {base} ≠ 0), se restan los exponentes.",
                "visual_state": {"stage": 1},
            },
            {
                "id": "result",
                "title": "Resultado exacto y dominio",
                "highlight_ids": ["final_val"],
                "equation_latex": f"{base}^{{{exp_res}}} = {sp.latex(val)}",
                "equation_plain": f"{base}^{exp_res} = {val}",
                "brief": f"Valor exacto verificado: {val}. Nota: si m < n aparece un exponente negativo = recíproco.",
                "visual_state": {"stage": 2},
            },
        ]
    elif law == "power":
        exp_res = m * n
        val = b_sp ** exp_res
        rule_tex = "(a^m)^n = a^{m \\cdot n}"
        cond = ["Válido para m, n ∈ Z (con a ≠ 0 si m o n < 0); para exponentes racionales con denominador par requiere a ≥ 0."]
        steps = [
            {
                "id": "outer",
                "title": f"Repetir el bloque {base}^{m} exactamente {n} veces",
                "highlight_ids": ["blocks"],
                "equation_latex": f"({base}^{{{m}}})^{{{n}}} = {' \\cdot '.join([f'{base}^{{{m}}}']*n)}",
                "equation_plain": f"({base}^{m})^{n}",
                "brief": f"Tenemos {n} grupos idénticos, cada uno con {m} factores de {base}.",
                "visual_state": {"stage": 0},
            },
            {
                "id": "count",
                "title": "Contar total de factores",
                "highlight_ids": ["total_factors"],
                "equation_latex": f"({base}^{{{m}}})^{{{n}}} = {base}^{{{m}\\cdot{n}}} = {base}^{{{exp_res}}} = {int(val)}",
                "equation_plain": f"{base}^({m}*{n}) = {base}^{exp_res} = {int(val)}",
                "brief": f"En total hay {m} × {n} = {exp_res} factores, cuyo valor exacto es {int(val)}.",
                "visual_state": {"stage": 2},
            },
        ]
    elif law == "zero_neg":
        val_neg = sp.Rational(1, b_sp ** n)
        rule_tex = "a^0 = 1,\\quad a^{-n} = \\frac{1}{a^n} \\quad (a \\neq 0)"
        cond = ["Restricción obligatoria: a ≠ 0. La expresión 0⁰ es indeterminada en análisis y 0⁻ⁿ implica división por cero."]
        steps = [
            {
                "id": "pattern",
                "title": f"Patrón al dividir repetidamente entre {base}",
                "highlight_ids": ["ladder"],
                "equation_latex": f"{base}^3 \\xrightarrow{{\\div {base}}} {base}^2 \\xrightarrow{{\\div {base}}} {base}^1 \\xrightarrow{{\\div {base}}} {base}^0 = 1",
                "equation_plain": f"Dividir sucesivamente entre {base} lleva a {base}^0 = 1 (para {base} ≠ 0).",
                "brief": f"Cada vez que el exponente baja en 1, dividimos el resultado entre {base}.",
                "visual_state": {"stage": 0},
            },
            {
                "id": "negative",
                "title": f"Continuar a exponentes negativos: {base}^(-{n})",
                "highlight_ids": ["neg_box"],
                "equation_latex": f"{base}^{{-{n}}} = \\frac{{1}}{{{base}^{{{n}}}}} = {sp.latex(val_neg)}",
                "equation_plain": f"{base}^(-{n}) = 1/{base}^{n} = {val_neg}",
                "brief": f"Un exponente negativo NO cambia el signo de la base: indica recíproco (1/{base}^{n}).",
                "visual_state": {"stage": 2},
            },
        ]
    else:
        exp_res = m + n
        val = b_sp ** exp_res
        rule_tex = "a^m \\cdot a^n = a^{m+n}"
        cond = ["Válido para m, n ∈ N y todo a ∈ R; para m o n ≤ 0 requiere a ≠ 0."]
        steps = [
            {
                "id": "expand_m_n",
                "title": "Expandir ambas potencias como multiplicación repetida",
                "highlight_ids": ["group_m", "group_n"],
                "equation_latex": f"{base}^{{{m}}} \\cdot {base}^{{{n}}} = (\\underbrace{{{' \\cdot '.join([str(base)]*m)}}}_{{{m}}}) \\cdot (\\underbrace{{{' \\cdot '.join([str(base)]*n)}}}_{{{n}}})",
                "equation_plain": f"{base}^{m} × {base}^{n}",
                "brief": f"Tenemos {m} factores de {base} multiplicados por otros {n} factores de {base}.",
                "visual_state": {"stage": 0},
            },
            {
                "id": "regroup",
                "title": "Asociatividad: agrupar todos los factores",
                "highlight_ids": ["group_all"],
                "equation_latex": f"{base}^{{{m}}} \\cdot {base}^{{{n}}} = {base}^{{{m}+{n}}} = {base}^{{{exp_res}}}",
                "equation_plain": f"{base}^({m}+{n}) = {base}^{exp_res}",
                "brief": f"Al unir ambos grupos contamos exactamente {m} + {n} = {exp_res} factores.",
                "visual_state": {"stage": 1},
            },
            {
                "id": "evaluate",
                "title": "Evaluación exacta verificada",
                "highlight_ids": ["final_val"],
                "equation_latex": f"{int(b_sp**m)} \\cdot {int(b_sp**n)} = {int(val)} = {base}^{{{exp_res}}}",
                "equation_plain": f"{int(b_sp**m)} × {int(b_sp**n)} = {int(val)} = {base}^{exp_res}",
                "brief": f"Comprobación numérica: {int(b_sp**m)} × {int(b_sp**n)} = {int(val)}.",
                "visual_state": {"stage": 2},
            },
        ]

    return {
        "parameters": {"base": base, "m": m, "n": n, "law": law},
        "verified_expressions": [
            {"label": "Ley de exponentes", "latex": rule_tex, "plain": rule_tex.replace("\\", "")},
            {"label": "Instancia verificada", "latex": steps[-1]["equation_latex"], "plain": steps[-1]["equation_plain"]},
        ],
        "domain_restrictions": cond,
        "steps": steps,
        "visual_spec": {"renderer": "exponent_blocks", "base": base, "m": m, "n": n, "law": law},
    }


def _build_radical_simplification(params: dict[str, Any]) -> dict[str, Any]:
    rad = int(max(2, min(1000, round(float(params.get("radicand", 72))))))
    idx = int(params.get("index", 2))
    if idx not in {2, 3}:
        idx = 2

    factors = sp.factorint(rad)
    outside = 1
    inside = 1
    for p, e in sorted(factors.items()):
        outside *= p ** (e // idx)
        inside *= p ** (e % idx)

    sym_exact = sp.simplify(sp.root(rad, idx))
    fac_tex = " \\cdot ".join(f"{p}^{{{e}}}" if e > 1 else str(p) for p, e in sorted(factors.items()))
    root_sym = "\\sqrt" if idx == 2 else "\\sqrt[3]"
    perfect_part = outside ** idx
    if inside == 1:
        final_tex = f"{root_sym}{{{rad}}} = {outside}"
        final_plain = f"sqrt({rad}) = {outside}" if idx == 2 else f"cbrt({rad}) = {outside}"
    elif outside == 1:
        final_tex = f"{root_sym}{{{rad}}} \\; (\\text{{ya irreducible}})"
        final_plain = f"sqrt({rad}) (irreducible)"
    else:
        final_tex = f"{root_sym}{{{rad}}} = {outside}{root_sym}{{{inside}}}"
        final_plain = f"sqrt({rad}) = {outside}sqrt({inside})" if idx == 2 else f"cbrt({rad}) = {outside}*cbrt({inside})"

    steps = [
        {
            "id": "prime_factor",
            "title": f"Descomponer {rad} en factores primos",
            "highlight_ids": ["primes"],
            "equation_latex": f"{rad} = {fac_tex}",
            "equation_plain": f"{rad} = " + " × ".join(f"{p}^{e}" if e > 1 else str(p) for p, e in sorted(factors.items())),
            "brief": f"Buscamos potencias exactas de orden {idx} ocultas dentro de {rad}.",
            "visual_state": {"stage": 0},
        },
        {
            "id": "split_perfect",
            "title": "Separar el mayor factor perfecto",
            "highlight_ids": ["split_box"],
            "equation_latex": f"{root_sym}{{{rad}}} = {root_sym}{{{perfect_part} \\cdot {inside}}} = {root_sym}{{{outside}^{{{idx}}} \\cdot {inside}}}",
            "equation_plain": f"{rad} = {perfect_part} × {inside} = {outside}^{idx} × {inside}",
            "brief": f"Agrupamos el mayor {'cuadrado' if idx == 2 else 'cubo'} perfecto: {perfect_part} = {outside}^{idx}.",
            "visual_state": {"stage": 1},
        },
        {
            "id": "extract_factor",
            "title": "Extraer la raíz del factor perfecto",
            "highlight_ids": ["extract_box"],
            "equation_latex": f"{root_sym}{{{outside}^{{{idx}}}}} \\cdot {root_sym}{{{inside}}} = {final_tex}",
            "equation_plain": final_plain,
            "brief": f"Propiedad multiplicativa (válida para radicandos no negativos): sale {outside} fuera del radical.",
            "visual_state": {"stage": 2},
        },
        {
            "id": "sympy_verify",
            "title": "Verificación simbólica y numérica",
            "highlight_ids": ["final_box"],
            "equation_latex": f"{final_tex} \\approx {float(sym_exact):.5f}",
            "equation_plain": f"{final_plain} ≈ {float(sym_exact):.5f} (SymPy: {sym_exact})",
            "brief": f"Verificado exactamente con SymPy: {sym_exact} ≈ {float(sym_exact):.5f}.",
            "visual_state": {"stage": 3},
        },
    ]
    return {
        "parameters": {"radicand": rad, "index": idx},
        "verified_expressions": [
            {"label": "Simplificación exacta", "latex": final_tex, "plain": final_plain},
            {"label": "SymPy", "latex": sp.latex(sym_exact), "plain": str(sym_exact)},
        ],
        "domain_restrictions": [
            "Para raíces de índice par (√x) en los reales: radicando x ≥ 0; √(a·b) = √a·√b exige a ≥ 0 y b ≥ 0."
            if idx == 2 else
            "Las raíces cúbicas están definidas en todo R."
        ],
        "steps": steps,
        "visual_spec": {
            "renderer": "radical_extract",
            "radicand": rad,
            "index": idx,
            "factors": {str(k): int(v) for k, v in factors.items()},
            "outside": outside,
            "perfect_part": perfect_part,
            "inside": inside,
            "approx": round(float(sym_exact), 5),
        },
    }


def _build_binomial_square(params: dict[str, Any]) -> dict[str, Any]:
    a = round(max(1.0, min(8.0, float(params.get("a", 3.0)))), 2)
    b = round(max(0.5, min(6.0, float(params.get("b", 2.0)))), 2)
    a2 = round(a * a, 3)
    ab = round(a * b, 3)
    b2 = round(b * b, 3)
    tot = round((a + b) ** 2, 3)

    steps = [
        {
            "id": "square_a",
            "title": "Región 1: Cuadrado de lado a (área a²)",
            "highlight_ids": ["square_a"],
            "equation_latex": f"\\text{{Área}}_1 = a^2 = ({a})^2 = {a2}",
            "equation_plain": f"a^2 = {a2}",
            "brief": f"Construimos primero el cuadrado principal de lado a = {a}, con área a² = {a2}.",
            "visual_state": {"stage": 0, "show": ["square_a"]},
        },
        {
            "id": "rectangle_ab_1",
            "title": "Región 2: Primer rectángulo a × b (área ab)",
            "highlight_ids": ["rectangle_ab_1"],
            "equation_latex": f"\\text{{Área}}_2 = a \\cdot b = {a} \\cdot {b} = {ab}",
            "equation_plain": f"a*b = {ab}",
            "brief": f"Añadimos un rectángulo lateral de ancho b = {b} y altura a = {a}.",
            "visual_state": {"stage": 1, "show": ["square_a", "rectangle_ab_1"]},
        },
        {
            "id": "rectangle_ab_2",
            "title": "Región 3: Segundo rectángulo b × a (área ab)",
            "highlight_ids": ["rectangle_ab_2"],
            "equation_latex": f"\\text{{Área}}_2 + \\text{{Área}}_3 = 2ab = 2({ab}) = {round(2*ab, 3)}",
            "equation_plain": f"2ab = {round(2*ab, 3)}",
            "brief": "Por simetría aparece un segundo rectángulo de área ab: de ahí surge el término cruzado 2ab.",
            "visual_state": {"stage": 2, "show": ["square_a", "rectangle_ab_1", "rectangle_ab_2"]},
        },
        {
            "id": "square_b",
            "title": "Región 4: Cuadrado de esquina de lado b (área b²)",
            "highlight_ids": ["square_b"],
            "equation_latex": f"\\text{{Área}}_4 = b^2 = ({b})^2 = {b2}",
            "equation_plain": f"b^2 = {b2}",
            "brief": f"Completamos la esquina faltante con un cuadrado b × b de área {b2}.",
            "visual_state": {"stage": 3, "show": ["square_a", "rectangle_ab_1", "rectangle_ab_2", "square_b"]},
        },
        {
            "id": "identity",
            "title": "Identidad completa (a + b)² = a² + 2ab + b²",
            "highlight_ids": ["square_a", "rectangle_ab_1", "rectangle_ab_2", "square_b"],
            "equation_latex": f"(a + b)^2 = a^2 + 2ab + b^2 \\implies ({round(a+b,2)})^2 = {a2} + {round(2*ab,3)} + {b2} = {tot}",
            "equation_plain": f"({a}+{b})^2 = {a2} + 2({ab}) + {b2} = {tot}",
            "brief": f"El área total ({round(a+b,2)})² = {tot} coincide exactamente con la suma de las 4 regiones.",
            "visual_state": {"stage": 4, "show": ["square_a", "rectangle_ab_1", "rectangle_ab_2", "square_b"]},
        },
    ]
    return {
        "parameters": {"a": a, "b": b},
        "verified_expressions": [
            {"label": "Identidad simbólica", "latex": "(a + b)^2 = a^2 + 2ab + b^2", "plain": "(a + b)^2 = a^2 + 2ab + b^2"},
            {"label": "Evaluación actual", "latex": f"({a} + {b})^2 = {a2} + {round(2*ab,3)} + {b2} = {tot}", "plain": f"({a} + {b})^2 = {tot}"},
        ],
        "domain_restrictions": ["La interpretación geométrica de áreas usa a > 0, b > 0; la identidad algebraica vale para todo a, b ∈ R (y C)."],
        "steps": steps,
        "visual_spec": {
            "renderer": "binomial_square",
            "a": a, "b": b,
            "a2": a2, "ab": ab, "b2": b2, "total": tot,
        },
    }


def _build_binomial_cube(params: dict[str, Any]) -> dict[str, Any]:
    a = round(max(1.0, min(5.0, float(params.get("a", 2.5)))), 2)
    b = round(max(0.5, min(3.5, float(params.get("b", 1.2)))), 2)
    a3 = round(a ** 3, 3)
    a2b = round(a * a * b, 3)
    ab2 = round(a * b * b, 3)
    b3 = round(b ** 3, 3)
    tot = round((a + b) ** 3, 3)
    steps = [
        {"id": "cube_a", "title": "1 bloque cúbico a³", "highlight_ids": ["a3"], "equation_latex": f"a^3 = {a3}", "equation_plain": f"a^3 = {a3}", "brief": "Núcleo cúbico de arista a.", "visual_state": {"stage": 0}},
        {"id": "slabs_a2b", "title": "3 prismas de volumen a²b", "highlight_ids": ["a2b"], "equation_latex": f"3a^2b = 3({a2b}) = {round(3*a2b, 3)}", "equation_plain": f"3a^2b = {round(3*a2b, 3)}", "brief": "Tres placas apoyadas sobre las caras de a³.", "visual_state": {"stage": 1}},
        {"id": "bars_ab2", "title": "3 barras de volumen ab²", "highlight_ids": ["ab2"], "equation_latex": f"3ab^2 = 3({ab2}) = {round(3*ab2, 3)}", "equation_plain": f"3ab^2 = {round(3*ab2, 3)}", "brief": "Tres columnas que unen las placas.", "visual_state": {"stage": 2}},
        {"id": "cube_b", "title": "1 cubo esquina b³ e identidad total", "highlight_ids": ["b3"], "equation_latex": f"(a+b)^3 = a^3 + 3a^2b + 3ab^2 + b^3 = {tot}", "equation_plain": f"(a+b)^3 = {a3} + {round(3*a2b,3)} + {round(3*ab2,3)} + {b3} = {tot}", "brief": f"8 sub-bloques completan el cubo total de volumen {tot}.", "visual_state": {"stage": 3}},
    ]
    return {
        "parameters": {"a": a, "b": b},
        "verified_expressions": [
            {"label": "Identidad", "latex": "(a+b)^3 = a^3 + 3a^2b + 3ab^2 + b^3", "plain": "(a+b)^3 = a^3 + 3a^2b + 3ab^2 + b^3"},
            {"label": "Volumen total", "latex": f"({round(a+b,2)})^3 = {tot}", "plain": f"= {tot}"},
        ],
        "domain_restrictions": ["Volúmenes geométricos con a > 0, b > 0; identidad algebraica válida en todo R."],
        "steps": steps,
        "visual_spec": {"renderer": "binomial_cube", "a": a, "b": b, "a3": a3, "a2b": a2b, "ab2": ab2, "b3": b3, "total": tot},
    }


def _build_difference_of_squares(params: dict[str, Any]) -> dict[str, Any]:
    a = round(max(2.0, min(9.0, float(params.get("a", 5.0)))), 2)
    b = round(max(0.5, min(a - 0.5, float(params.get("b", 2.0)))), 2)
    diff = round(a * a - b * b, 3)
    steps = [
        {"id": "start_a2", "title": "Cuadrado inicial de área a²", "highlight_ids": ["sq_a"], "equation_latex": f"a^2 = {round(a*a,3)}", "equation_plain": f"a^2 = {round(a*a,3)}", "brief": f"Partimos de un cuadrado de lado a = {a}.", "visual_state": {"stage": 0}},
        {"id": "cut_b2", "title": "Recortar el cuadrado b²", "highlight_ids": ["cut_b"], "equation_latex": f"a^2 - b^2 = {round(a*a,3)} - {round(b*b,3)} = {diff}", "equation_plain": f"a^2 - b^2 = {diff}", "brief": f"Retiramos una esquina cuadrada de lado b = {b}, dejando una región en L.", "visual_state": {"stage": 1}},
        {"id": "rearrange", "title": "Reordenar en un rectángulo (a + b)(a − b)", "highlight_ids": ["rect_final"], "equation_latex": f"a^2 - b^2 = (a - b)(a + b) = ({round(a-b,2)})({round(a+b,2)}) = {diff}", "equation_plain": f"({a}-{b})({a}+{b}) = {diff}", "brief": "Trasladando la franja inferior al costado formamos un rectángulo exacto de lados (a + b) y (a − b).", "visual_state": {"stage": 2}},
    ]
    return {
        "parameters": {"a": a, "b": b},
        "verified_expressions": [
            {"label": "Identidad", "latex": "a^2 - b^2 = (a - b)(a + b)", "plain": "a^2 - b^2 = (a - b)(a + b)"},
            {"label": "Evaluación", "latex": f"{a}^2 - {b}^2 = ({round(a-b,2)})({round(a+b,2)}) = {diff}", "plain": f"= {diff}"},
        ],
        "domain_restrictions": ["Construcción geométrica con a > b > 0; identidad algebraica válida para todo a, b ∈ R."],
        "steps": steps,
        "visual_spec": {"renderer": "diff_squares", "a": a, "b": b, "diff": diff},
    }


def _build_rational_simplification(params: dict[str, Any]) -> dict[str, Any]:
    a = int(max(1, min(8, round(float(params.get("a", 3))))))
    x = sp.Symbol("x")
    num_raw = x**2 - a**2
    den_raw = x - a
    num_fac = sp.factor(num_raw)
    simplified = sp.simplify(num_raw / den_raw)
    hole_y = int(simplified.subs(x, a))

    steps = [
        {
            "id": "domain_first",
            "title": f"Paso 1 (obligatorio): Determinar el dominio antes de simplificar",
            "highlight_ids": ["domain_badge"],
            "equation_latex": f"f(x) = \\frac{{x^2 - {a**2}}}{{x - {a}}},\\quad x - {a} \\neq 0 \\implies \\mathbf{{x \\neq {a}}}",
            "equation_plain": f"f(x) = (x^2 - {a**2})/(x - {a}), dominio: x ≠ {a}",
            "brief": f"El dominio se fija en la expresión ORIGINAL: en x = {a} el denominador vale 0 (indeterminación 0/0).",
            "visual_state": {"stage": 0},
        },
        {
            "id": "factor_num",
            "title": "Paso 2: Factorizar el numerador (nunca cancelar sumandos)",
            "highlight_ids": ["factor_box"],
            "equation_latex": f"\\frac{{x^2 - {a**2}}}{{x - {a}}} = \\frac{{(x - {a})(x + {a})}}{{x - {a}}}",
            "equation_plain": f"(x - {a})(x + {a}) / (x - {a})",
            "brief": f"Solo se pueden cancelar FACTORES comunes del numerador y denominador, jamás términos sumados o restados.",
            "visual_state": {"stage": 1},
        },
        {
            "id": "cancel_keep_domain",
            "title": f"Paso 3: Simplificar conservando x ≠ {a}",
            "highlight_ids": ["hole_point"],
            "equation_latex": f"f(x) = x + {a},\\quad \\mathbf{{x \\neq {a}}} \\quad (\\text{{hueco en }} ({a}, {hole_y}))",
            "equation_plain": f"f(x) = x + {a} con x ≠ {a} (hueco removible en ({a}, {hole_y}))",
            "brief": f"La gráfica coincide con la recta y = x + {a}, EXCEPTO por el hueco abierto en ({a}, {hole_y}).",
            "visual_state": {"stage": 2},
        },
    ]
    return {
        "parameters": {"a": a},
        "verified_expressions": [
            {"label": "Original", "latex": f"\\frac{{x^2 - {a**2}}}{{x - {a}}}", "plain": f"(x^2 - {a**2})/(x - {a})"},
            {"label": "Factorizada", "latex": f"\\frac{{{sp.latex(num_fac)}}}{{x - {a}}}", "plain": f"{num_fac} / (x - {a})"},
            {"label": "Simplificada con dominio", "latex": f"{sp.latex(simplified)},\\; x \\neq {a}", "plain": f"{simplified}, x ≠ {a}"},
        ],
        "domain_restrictions": [f"Restricción preservada: x ≠ {a}. En x = {a} existe discontinuidad evitable (hueco en ({a}, {hole_y}))."],
        "steps": steps,
        "visual_spec": {
            "renderer": "rational_hole",
            "a": a,
            "hole_x": a,
            "hole_y": hole_y,
        },
    }


def _build_polynomial_distributive(params: dict[str, Any]) -> dict[str, Any]:
    a = int(max(1, min(6, round(float(params.get("a", 2))))))
    p = int(max(-5, min(6, round(float(params.get("p", 3))))))
    q = int(max(-5, min(6, round(float(params.get("q", 2))))))
    x = sp.Symbol("x")
    expanded = sp.expand((x + p) * (x + q))
    b_coef = p + q
    c_coef = p * q
    steps = [
        {"id": "dist_1", "title": "Aplicar propiedad distributiva", "highlight_ids": ["r1", "r2"], "equation_latex": f"(x + {p})(x + {q}) = x(x + {q}) + {p}(x + {q})", "equation_plain": f"(x + {p})(x + {q}) = x(x+{q}) + {p}(x+{q})", "brief": "Cada término del primer binomio multiplica a todo el segundo.", "visual_state": {"stage": 0}},
        {"id": "dist_2", "title": "Cuatro productos parciales", "highlight_ids": ["r1", "r2", "r3", "r4"], "equation_latex": f"= x^2 + ({q})x + ({p})x + ({c_coef})", "equation_plain": f"= x^2 + {q}x + {p}x + {c_coef}", "brief": "Obtenemos dos términos semejantes en x.", "visual_state": {"stage": 1}},
        {"id": "combine", "title": "Reducir términos semejantes", "highlight_ids": ["r_all"], "equation_latex": f"= {sp.latex(expanded)}", "equation_plain": f"= {expanded}", "brief": f"Agrupando términos semejantes: ({p} + {q})x = {b_coef}x.", "visual_state": {"stage": 2}},
    ]
    return {
        "parameters": {"a": a, "p": p, "q": q},
        "verified_expressions": [
            {"label": "Producto", "latex": f"(x + {p})(x + {q}) = {sp.latex(expanded)}", "plain": f"(x+{p})(x+{q}) = {expanded}"},
        ],
        "domain_restrictions": ["Polinomios definidos para todo x ∈ R."],
        "steps": steps,
        "visual_spec": {"renderer": "poly_box", "p": p, "q": q, "b_coef": b_coef, "c_coef": c_coef},
    }


def _build_pythagorean_rearrangement(params: dict[str, Any]) -> dict[str, Any]:
    a = round(max(1.5, min(7.0, float(params.get("a", 3.0)))), 2)
    b = round(max(1.5, min(7.0, float(params.get("b", 4.0)))), 2)
    c = round(math.hypot(a, b), 4)
    a2 = round(a * a, 3)
    b2 = round(b * b, 3)
    c2 = round(a * a + b * b, 3)

    steps = [
        {
            "id": "right_triangle",
            "title": "Triángulo rectángulo de catetos a, b e hipotenusa c",
            "highlight_ids": ["tri_0"],
            "equation_latex": f"a = {a},\\; b = {b},\\; c = \\sqrt{{{a}^2 + {b}^2}} \\approx {c}",
            "equation_plain": f"a = {a}, b = {b}, c ≈ {c}",
            "brief": "Partimos de un triángulo rectángulo cualquiera de catetos a y b.",
            "visual_state": {"stage": 0},
        },
        {
            "id": "frame_c2",
            "title": "Cuatro copias en el cuadrado (a + b)²: hueco central c²",
            "highlight_ids": ["c_square", "tris"],
            "equation_latex": f"(a+b)^2 = c^2 + 4\\left(\\frac{{ab}}{{2}}\\right) = c^2 + 2ab",
            "equation_plain": f"Área libre central = c^2 = {c2}",
            "brief": "Al colocar 4 triángulos congruentes en las esquinas, el hueco interior es exactamente un cuadrado de área c².",
            "visual_state": {"stage": 1},
        },
        {
            "id": "slide_triangles",
            "title": "Deslizar y emparejar los 4 triángulos en dos rectángulos ab",
            "highlight_ids": ["tris"],
            "equation_latex": "\\text{Área de los 4 triángulos} = 2ab \\; (\\text{invariante})",
            "equation_plain": "Los mismos 4 triángulos forman 2 rectángulos de lados a × b.",
            "brief": "Reordenamos los triángulos sin solaparlos ni salir del cuadrado (a + b)²: el área libre total NO cambia.",
            "visual_state": {"stage": 2},
        },
        {
            "id": "reveal_a2_b2",
            "title": "Aparecen exactamente dos cuadrados: a² y b²",
            "highlight_ids": ["a_square", "b_square"],
            "equation_latex": f"a^2 + b^2 = {a2} + {b2} = {c2} = c^2",
            "equation_plain": f"a^2 + b^2 = {a2} + {b2} = {c2} = c^2",
            "brief": f"El área libre antes era c² = {c2} y ahora es a² + b² = {a2} + {b2} = {c2}. Queda demostrado: a² + b² = c².",
            "visual_state": {"stage": 3},
        },
    ]
    return {
        "parameters": {"a": a, "b": b},
        "verified_expressions": [
            {"label": "Teorema de Pitágoras", "latex": "a^2 + b^2 = c^2", "plain": "a^2 + b^2 = c^2"},
            {"label": "Comprobación actual", "latex": f"{a}^2 + {b}^2 = {a2} + {b2} = {c2} = ({c})^2", "plain": f"{a2} + {b2} = {c2}"},
        ],
        "domain_restrictions": ["Válido para todo triángulo rectángulo euclidiano (a > 0, b > 0, ángulo recto = 90°)."],
        "steps": steps,
        "visual_spec": {"renderer": "pythagoras", "a": a, "b": b, "c": c, "a2": a2, "b2": b2, "c2": c2},
    }


def _build_balance_equation(params: dict[str, Any]) -> dict[str, Any]:
    a = int(max(1, min(6, round(float(params.get("a", 2))))))
    b = int(max(1, min(10, round(float(params.get("b", 3))))))
    c = int(max(b + a, min(30, round(float(params.get("c", 11))))))
    x_sol = sp.Rational(c - b, a)
    steps = [
        {"id": "init_bal", "title": "Ecuación en equilibrio", "highlight_ids": ["left_pan", "right_pan"], "equation_latex": f"{a}x + {b} = {c}", "equation_plain": f"{a}x + {b} = {c}", "brief": "Ambos platillos pesan lo mismo: cualquier operación debe hacerse en ambos lados.", "visual_state": {"stage": 0}},
        {"id": "sub_b", "title": f"Restar {b} en ambos platillos", "highlight_ids": ["sub_weights"], "equation_latex": f"{a}x + {b} - {b} = {c} - {b} \\implies {a}x = {c - b}", "equation_plain": f"{a}x = {c - b}", "brief": f"Retiramos {b} unidades de cada platillo manteniendo la balanza nivelada.", "visual_state": {"stage": 1}},
        {"id": "div_a", "title": f"Dividir ambos platillos entre {a}", "highlight_ids": ["sol_pan"], "equation_latex": f"x = \\frac{{{c - b}}}{{{a}}} = {sp.latex(x_sol)}", "equation_plain": f"x = {x_sol}", "brief": f"Repartimos en {a} partes iguales: cada incógnita x pesa exactamente {x_sol}.", "visual_state": {"stage": 2}},
    ]
    return {
        "parameters": {"a": a, "b": b, "c": c},
        "verified_expressions": [
            {"label": "Ecuación", "latex": f"{a}x + {b} = {c}", "plain": f"{a}x + {b} = {c}"},
            {"label": "Solución exacta", "latex": f"x = {sp.latex(x_sol)}", "plain": f"x = {x_sol}"},
        ],
        "domain_restrictions": ["Coeficiente principal a ≠ 0 para despejar x."],
        "steps": steps,
        "visual_spec": {"renderer": "balance", "a": a, "b": b, "c": c, "rhs_after_sub": c - b, "x_sol": str(x_sol), "x_float": round(float(x_sol), 3)},
    }


def _build_proportions_percent(params: dict[str, Any]) -> dict[str, Any]:
    part = round(max(1.0, min(100.0, float(params.get("part", 35.0)))), 1)
    whole = round(max(part, min(200.0, float(params.get("whole", 100.0)))), 1)
    ratio = sp.Rational(int(round(part * 10)), int(round(whole * 10)))
    pct = round((part / whole) * 100.0, 2)
    dec = round(part / whole, 4)
    steps = [
        {"id": "ratio", "title": "Razón parte / total", "highlight_ids": ["grid100"], "equation_latex": f"\\frac{{{part}}}{{{whole}}} = {sp.latex(ratio)}", "equation_plain": f"{part}/{whole} = {ratio}", "brief": f"Relacionamos {part} respecto a un total de {whole}.", "visual_state": {"stage": 0}},
        {"id": "decimal_pct", "title": "Conversión a decimal y porcentaje", "highlight_ids": ["grid100"], "equation_latex": f"{sp.latex(ratio)} = {dec} = {pct}\\%", "equation_plain": f"= {dec} = {pct}%", "brief": f"Multiplicar la razón por 100 equivale a sombrear {pct} de 100 cuadros.", "visual_state": {"stage": 1}},
    ]
    return {
        "parameters": {"part": part, "whole": whole},
        "verified_expressions": [
            {"label": "Equivalencia", "latex": f"\\frac{{{part}}}{{{whole}}} = {sp.latex(ratio)} = {dec} = {pct}\\%", "plain": f"{part}/{whole} = {dec} = {pct}%"},
        ],
        "domain_restrictions": ["El total de referencia debe ser estrictamente positivo (total > 0)."],
        "steps": steps,
        "visual_spec": {"renderer": "percent_grid", "part": part, "whole": whole, "pct": pct, "decimal": dec},
    }


# ---------------------------------------------------------------------------
# Catálogo completo de 11 Niveles (Sección 6)
# ---------------------------------------------------------------------------

def _pending(scene_id: str, name: str, level: int, category: str, edu_level: str, prereqs: list[str]) -> dict[str, Any]:
    return {
        "scene_id": scene_id,
        "name": name,
        "level": level,
        "level_title": LEVEL_TITLES[level],
        "category": category,
        "educational_level": edu_level,
        "prerequisites": prereqs,
        "implemented": False,
        "parameters_schema": [],
        "controls": [],
        "brief_explanation": "Escena registrada en el catálogo de SERAPH Math Studio; pendiente de implementación interactiva.",
    }


IMPLEMENTED_SPECS: list[dict[str, Any]] = [
    # Nivel 1 — Aritmética fundamental
    {
        "scene_id": "number_line_integers",
        "name": "Recta numérica, enteros negativos y valor absoluto",
        "level": 1,
        "category": "Aritmética · Enteros",
        "educational_level": "Básica / Secundaria",
        "prerequisites": ["Orden en los números naturales"],
        "implemented": True,
        "builder": _build_number_line_integers,
        "parameters_schema": [
            {"name": "a", "label": "Entero inicial a", "type": "range", "min": -10, "max": 10, "step": 1, "default": -3},
            {"name": "b", "label": "Desplazamiento b", "type": "range", "min": -10, "max": 10, "step": 1, "default": -5},
            {"name": "op", "label": "Operación", "type": "select", "options": [["add", "Suma (a + b)"], ["sub", "Resta (a − b)"], ["abs", "Valor absoluto |a|"]], "default": "add"},
        ],
        "controls": ["previous", "next", "play", "pause", "restart", "fullscreen", "update_parameters"],
        "brief_explanation": "Visualiza suma, resta con negativos y distancia al origen |a| mediante vectores en la recta numérica.",
    },
    {
        "scene_id": "fractions_visual",
        "name": "Fracciones: barras, equivalentes y denominador común",
        "level": 1,
        "category": "Aritmética · Fracciones",
        "educational_level": "Básica / Secundaria",
        "prerequisites": ["Múltiplos y mínimo común múltiplo"],
        "implemented": True,
        "builder": _build_fractions_visual,
        "parameters_schema": [
            {"name": "n1", "label": "Numerador 1", "type": "range", "min": 1, "max": 9, "step": 1, "default": 1},
            {"name": "d1", "label": "Denominador 1", "type": "range", "min": 1, "max": 10, "step": 1, "default": 2},
            {"name": "n2", "label": "Numerador 2", "type": "range", "min": 1, "max": 9, "step": 1, "default": 1},
            {"name": "d2", "label": "Denominador 2", "type": "range", "min": 1, "max": 10, "step": 1, "default": 3},
            {"name": "op", "label": "Operación", "type": "select", "options": [["add", "Suma (+)"], ["sub", "Resta (−)"], ["mul", "Multiplicación (×)"], ["div", "División (÷)"]], "default": "add"},
        ],
        "controls": ["previous", "next", "play", "pause", "restart", "fullscreen", "update_parameters"],
        "brief_explanation": "Subdivide barras fraccionarias en el mcm para construir equivalentes y operar con rigor.",
    },
    {
        "scene_id": "primes_gcd_lcm",
        "name": "Factores primos, MCD y MCM",
        "level": 1,
        "category": "Aritmética · Divisibilidad",
        "educational_level": "Secundaria",
        "prerequisites": ["Multiplicación y división entera"],
        "implemented": True,
        "builder": _build_primes_gcd_lcm,
        "parameters_schema": [
            {"name": "a", "label": "Número a", "type": "range", "min": 4, "max": 120, "step": 1, "default": 24},
            {"name": "b", "label": "Número b", "type": "range", "min": 4, "max": 120, "step": 1, "default": 36},
        ],
        "controls": ["previous", "next", "play", "pause", "restart", "fullscreen", "update_parameters"],
        "brief_explanation": "Descompone dos enteros en primos y muestra su MCD (intersección) y MCM (unión).",
    },
    {
        "scene_id": "mult_div_area",
        "name": "Multiplicación por áreas y división por repartición",
        "level": 1,
        "category": "Aritmética · Operaciones",
        "educational_level": "Básica",
        "prerequisites": ["Suma repetida"],
        "implemented": True,
        "builder": _build_mult_div_area,
        "parameters_schema": [
            {"name": "a", "label": "Filas a", "type": "range", "min": 1, "max": 10, "step": 1, "default": 4},
            {"name": "b", "label": "Columnas b", "type": "range", "min": 1, "max": 10, "step": 1, "default": 6},
            {"name": "divisor", "label": "Divisor", "type": "range", "min": 1, "max": 10, "step": 1, "default": 5},
        ],
        "controls": ["previous", "next", "play", "pause", "restart", "fullscreen", "update_parameters"],
        "brief_explanation": "Conecta el producto con el área rectangular y la división entera con cociente y residuo.",
    },
    {
        "scene_id": "proportions_percent",
        "name": "Proporciones, decimales y porcentajes",
        "level": 1,
        "category": "Aritmética · Proporcionalidad",
        "educational_level": "Básica / Secundaria",
        "prerequisites": ["Fracciones y decimales"],
        "implemented": True,
        "builder": _build_proportions_percent,
        "parameters_schema": [
            {"name": "part", "label": "Parte", "type": "range", "min": 1, "max": 100, "step": 1, "default": 35},
            {"name": "whole", "label": "Total", "type": "range", "min": 10, "max": 200, "step": 5, "default": 100},
        ],
        "controls": ["previous", "next", "play", "pause", "restart", "fullscreen", "update_parameters"],
        "brief_explanation": "Visualiza simultáneamente razón, fracción irreducible, decimal y cuadrícula de porcentaje.",
    },
    # Nivel 2 — Jerarquía de operaciones
    {
        "scene_id": "order_of_operations",
        "name": "Jerarquía de operaciones, paréntesis y (−2)² vs −2²",
        "level": 2,
        "category": "Jerarquía · Prioridad",
        "educational_level": "Secundaria",
        "prerequisites": ["Operaciones con enteros", "Potencias básicas"],
        "implemented": True,
        "builder": _build_order_of_operations,
        "parameters_schema": [
            {"name": "preset", "label": "Ejemplo", "type": "select", "options": [["nested_neg", "Paréntesis anidados y signos"], ["neg_power_contrast", "Contraste (−2)² frente a −2²"]], "default": "nested_neg"},
        ],
        "controls": ["previous", "next", "play", "pause", "restart", "fullscreen", "update_parameters"],
        "brief_explanation": "Resalta la operación activa en cada etapa respetando paréntesis, potencias y orden izquierda→derecha.",
    },
    # Nivel 3 — Potencias y radicales
    {
        "scene_id": "exponent_laws",
        "name": "Leyes de exponentes y restricciones de dominio",
        "level": 3,
        "category": "Potencias · Leyes",
        "educational_level": "Secundaria / Pre-cálculo",
        "prerequisites": ["Multiplicación repetida", "Fracciones"],
        "implemented": True,
        "builder": _build_exponent_laws,
        "parameters_schema": [
            {"name": "base", "label": "Base a", "type": "range", "min": -4, "max": 5, "step": 1, "default": 2},
            {"name": "m", "label": "Exponente m", "type": "range", "min": 1, "max": 5, "step": 1, "default": 3},
            {"name": "n", "label": "Exponente n", "type": "range", "min": 1, "max": 5, "step": 1, "default": 2},
            {"name": "law", "label": "Ley", "type": "select", "options": [["product", "Producto a^m · a^n"], ["quotient", "Cociente a^m / a^n (a≠0)"], ["power", "Potencia (a^m)^n"], ["zero_neg", "Exponente 0 y negativo (a≠0)"]], "default": "product"},
        ],
        "controls": ["previous", "next", "play", "pause", "restart", "fullscreen", "update_parameters"],
        "brief_explanation": "Demuestra por expansión las leyes de potencias señalando explícitamente cuándo se requiere a ≠ 0.",
    },
    {
        "scene_id": "radical_simplification",
        "name": "Simplificación de radicales y extracción de factores",
        "level": 3,
        "category": "Radicales · Factorización",
        "educational_level": "Secundaria / Pre-cálculo",
        "prerequisites": ["Factores primos", "Potencias"],
        "implemented": True,
        "builder": _build_radical_simplification,
        "parameters_schema": [
            {"name": "radicand", "label": "Radicando", "type": "range", "min": 4, "max": 200, "step": 1, "default": 72},
            {"name": "index", "label": "Índice", "type": "select", "options": [["2", "Raíz cuadrada (√)"], ["3", "Raíz cúbica (∛)"]], "default": "2"},
        ],
        "controls": ["previous", "next", "play", "pause", "restart", "fullscreen", "update_parameters"],
        "brief_explanation": "Factoriza el radicando (ej. √72 = 6√2) y extrae potencias perfectas con verificación SymPy.",
    },
    # Nivel 4 — Álgebra elemental
    {
        "scene_id": "binomial_square",
        "name": "Binomio al cuadrado (a + b)² mediante 4 áreas",
        "level": 4,
        "category": "Álgebra · Productos notables",
        "educational_level": "Secundaria / Pre-cálculo",
        "prerequisites": ["Área del rectángulo", "Propiedad distributiva"],
        "implemented": True,
        "builder": _build_binomial_square,
        "parameters_schema": [
            {"name": "a", "label": "Lado a", "type": "range", "min": 1, "max": 7, "step": 0.5, "default": 3},
            {"name": "b", "label": "Lado b", "type": "range", "min": 0.5, "max": 5, "step": 0.5, "default": 2},
        ],
        "controls": ["previous", "next", "play", "pause", "restart", "fullscreen", "update_parameters"],
        "brief_explanation": "Descompone (a + b)² en las cuatro regiones geométricas a², ab, ab y b² con sliders en tiempo real.",
    },
    {
        "scene_id": "binomial_cube",
        "name": "Binomio al cubo (a + b)³ mediante volúmenes",
        "level": 4,
        "category": "Álgebra · Productos notables",
        "educational_level": "Secundaria / Pre-cálculo",
        "prerequisites": ["Binomio al cuadrado", "Volumen de prismas"],
        "implemented": True,
        "builder": _build_binomial_cube,
        "parameters_schema": [
            {"name": "a", "label": "Arista a", "type": "range", "min": 1, "max": 5, "step": 0.5, "default": 2.5},
            {"name": "b", "label": "Arista b", "type": "range", "min": 0.5, "max": 3, "step": 0.5, "default": 1.2},
        ],
        "controls": ["previous", "next", "play", "pause", "restart", "fullscreen", "update_parameters"],
        "brief_explanation": "Muestra los 8 sub-bloques (a³, 3a²b, 3ab², b³) que forman el volumen (a + b)³.",
    },
    {
        "scene_id": "difference_of_squares",
        "name": "Diferencia de cuadrados a² − b² = (a − b)(a + b)",
        "level": 4,
        "category": "Álgebra · Factorización",
        "educational_level": "Secundaria",
        "prerequisites": ["Área del cuadrado y rectángulo"],
        "implemented": True,
        "builder": _build_difference_of_squares,
        "parameters_schema": [
            {"name": "a", "label": "Lado mayor a", "type": "range", "min": 3, "max": 9, "step": 0.5, "default": 5},
            {"name": "b", "label": "Lado menor b", "type": "range", "min": 0.5, "max": 4, "step": 0.5, "default": 2},
        ],
        "controls": ["previous", "next", "play", "pause", "restart", "fullscreen", "update_parameters"],
        "brief_explanation": "Recorta b² de a² y reordena la región en L en un rectángulo de lados (a − b) y (a + b).",
    },
    {
        "scene_id": "rational_simplification",
        "name": "Fracciones algebraicas y preservación del dominio",
        "level": 4,
        "category": "Álgebra · Expresiones racionales",
        "educational_level": "Secundaria / Universitario",
        "prerequisites": ["Diferencia de cuadrados", "Dominio de funciones"],
        "implemented": True,
        "builder": _build_rational_simplification,
        "parameters_schema": [
            {"name": "a", "label": "Raíz removible a (ej. 3 en x²−9)", "type": "range", "min": 1, "max": 7, "step": 1, "default": 3},
        ],
        "controls": ["previous", "next", "play", "pause", "restart", "fullscreen", "update_parameters"],
        "brief_explanation": "Factoriza (x² − a²)/(x − a) = x + a conservando x ≠ a y mostrando el hueco removible.",
    },
    {
        "scene_id": "polynomial_distributive",
        "name": "Propiedad distributiva y multiplicación de binomios",
        "level": 4,
        "category": "Álgebra · Polinomios",
        "educational_level": "Secundaria",
        "prerequisites": ["Términos semejantes"],
        "implemented": True,
        "builder": _build_polynomial_distributive,
        "parameters_schema": [
            {"name": "p", "label": "Término p", "type": "range", "min": -5, "max": 6, "step": 1, "default": 3},
            {"name": "q", "label": "Término q", "type": "range", "min": -5, "max": 6, "step": 1, "default": 2},
        ],
        "controls": ["previous", "next", "play", "pause", "restart", "fullscreen", "update_parameters"],
        "brief_explanation": "Tabla de áreas para (x + p)(x + q) destacando agrupación de términos semejantes.",
    },
    # Nivel 5 — Geometría y ecuaciones (escenas clave de aceptación)
    {
        "scene_id": "pythagorean_rearrangement",
        "name": "Teorema de Pitágoras por reordenamiento de áreas",
        "level": 5,
        "category": "Geometría · Pitágoras",
        "educational_level": "Secundaria / Pre-cálculo",
        "prerequisites": ["Área del triángulo", "Binomio al cuadrado"],
        "implemented": True,
        "builder": _build_pythagorean_rearrangement,
        "parameters_schema": [
            {"name": "a", "label": "Cateto a", "type": "range", "min": 1.5, "max": 6.5, "step": 0.5, "default": 3.0},
            {"name": "b", "label": "Cateto b", "type": "range", "min": 1.5, "max": 6.5, "step": 0.5, "default": 4.0},
        ],
        "controls": ["previous", "next", "play", "pause", "restart", "fullscreen", "update_parameters"],
        "brief_explanation": "Reordena 4 triángulos rectángulos dentro de (a + b)² demostrando visualmente a² + b² = c².",
    },
    {
        "scene_id": "balance_equation",
        "name": "Ecuaciones lineales mediante balanza virtual",
        "level": 5,
        "category": "Ecuaciones · Despeje",
        "educational_level": "Básica / Secundaria",
        "prerequisites": ["Operaciones inversas"],
        "implemented": True,
        "builder": _build_balance_equation,
        "parameters_schema": [
            {"name": "a", "label": "Coeficiente a", "type": "range", "min": 1, "max": 5, "step": 1, "default": 2},
            {"name": "b", "label": "Constante b", "type": "range", "min": 1, "max": 9, "step": 1, "default": 3},
            {"name": "c", "label": "Platillo derecho c", "type": "range", "min": 5, "max": 25, "step": 1, "default": 11},
        ],
        "controls": ["previous", "next", "play", "pause", "restart", "fullscreen", "update_parameters"],
        "brief_explanation": "Equilibra ax + b = c aplicando operaciones idénticas en ambos platillos.",
    },
    # Nivel 7 — Cálculo diferencial (vinculado al motor interactivo existente)
    {
        "scene_id": "differential_tangent",
        "name": "Derivada, recta secante y tangente interactiva",
        "level": 7,
        "category": "Cálculo diferencial",
        "educational_level": "Universitario",
        "prerequisites": ["Funciones", "Límites"],
        "implemented": True,
        "bridge_domain": "differential",
        "parameters_schema": [],
        "controls": ["zoom", "pan", "reset_view", "update_parameters"],
        "brief_explanation": "Abre la pizarra 60 FPS de Cálculo Diferencial con SymPy exacto, derivada, tangente y secante.",
    },
]

# Escenas registradas del catálogo completo (honestamente marcadas como Pendiente)
PENDING_CATALOG: list[dict[str, Any]] = [
    # Nivel 1 restantes
    _pending("improper_mixed_fractions", "Fracciones impropias y números mixtos", 1, "Aritmética", "Básica", ["fractions_visual"]),
    _pending("fraction_comparison", "Comparación visual de fracciones", 1, "Aritmética", "Básica", ["fractions_visual"]),
    # Nivel 3 restantes
    _pending("rational_exponents", "Exponentes racionales y crecimiento exponencial", 3, "Potencias", "Secundaria", ["exponent_laws"]),
    _pending("radical_rationalization", "Operaciones con radicales y racionalización", 3, "Radicales", "Secundaria", ["radical_simplification"]),
    # Nivel 4 restantes
    _pending("factor_common_grouping", "Factor común, agrupación y trinomios", 4, "Álgebra", "Secundaria", ["polynomial_distributive"]),
    _pending("sum_diff_cubes", "Suma y diferencia de cubos", 4, "Álgebra", "Secundaria", ["difference_of_squares"]),
    # Nivel 5 restantes
    _pending("quadratic_completing_square", "Ecuaciones cuadráticas y completar cuadrados", 5, "Ecuaciones", "Secundaria", ["binomial_square"]),
    _pending("linear_systems_2x2", "Sistemas de ecuaciones 2×2 e inecuaciones", 5, "Ecuaciones", "Secundaria", ["balance_equation"]),
    _pending("analytic_lines_circles", "Distancia entre puntos, rectas y circunferencias", 5, "Geometría analítica", "Secundaria", ["pythagorean_rearrangement"]),
    _pending("thales_similarity", "Semejanza de triángulos y teorema de Tales", 5, "Geometría", "Secundaria", ["proportions_percent"]),
    # Nivel 6 — Trigonometría y funciones
    _pending("unit_circle_trig", "Círculo unitario, radianes, seno, coseno y tangente", 6, "Trigonometría", "Pre-cálculo", ["pythagorean_rearrangement"]),
    _pending("wave_parameters", "Ondas: amplitud, frecuencia, período y fase", 6, "Trigonometría", "Pre-cálculo", ["unit_circle_trig"]),
    _pending("function_families", "Familias de funciones, dominio, rango, composición e inversa", 6, "Funciones", "Pre-cálculo", ["polynomial_distributive"]),
    # Nivel 7 adicionales
    _pending("limits_epsilon_delta", "Límites laterales, continuidad y definición ε–δ", 7, "Cálculo diferencial", "Universitario", ["differential_tangent"]),
    _pending("taylor_approximation", "Aproximación lineal y series de Taylor", 7, "Cálculo diferencial", "Universitario", ["differential_tangent"]),
    # Nivel 8 — Cálculo integral
    _pending("riemann_sums", "Sumas de Riemann, particiones e integral definida", 8, "Cálculo integral", "Universitario", ["differential_tangent"]),
    _pending("ftc_visual", "Teorema fundamental del cálculo y área con signo", 8, "Cálculo integral", "Universitario", ["riemann_sums"]),
    _pending("revolution_volumes", "Volúmenes de revolución (discos, arandelas y capas)", 8, "Cálculo integral", "Universitario", ["riemann_sums"]),
    # Nivel 9 — Álgebra lineal y multivariable
    _pending("vectors_2d_3d", "Vectores 2D/3D, producto punto, cruz y proyecciones", 9, "Álgebra lineal", "Universitario", ["pythagorean_rearrangement"]),
    _pending("matrix_transforms", "Matrices como transformaciones, determinante y valores propios", 9, "Álgebra lineal", "Universitario", ["vectors_2d_3d"]),
    _pending("gradient_tangent_plane", "Curvas de nivel, gradiente, planos tangentes y Hessiana", 9, "Multivariable", "Universitario", ["differential_tangent"]),
    _pending("lagrange_multipliers", "Multiplicadores de Lagrange e integrales múltiples", 9, "Multivariable", "Universitario", ["gradient_tangent_plane"]),
    # Nivel 10 — Cálculo vectorial y tensorial
    _pending("vector_fields_div_curl", "Campos vectoriales, líneas de campo, flujo, divergencia y rotacional", 10, "Cálculo vectorial", "Universitario", ["gradient_tangent_plane"]),
    _pending("green_stokes_gauss", "Teoremas de Green, Stokes y la divergencia", 10, "Cálculo vectorial", "Universitario", ["vector_fields_div_curl"]),
    _pending("metric_tensor_indices", "Cambio de base, tensor métrico, índices y derivada covariante", 10, "Cálculo tensorial", "Avanzado", ["matrix_transforms"]),
    # Nivel 11 — Matemáticas aplicadas
    _pending("ode_phase_portraits", "EDO, campos de pendientes, retratos de fase y RK4", 11, "Ecuaciones diferenciales", "Universitario", ["differential_tangent"]),
    _pending("fourier_laplace", "Series y transformadas de Fourier y Laplace", 11, "Análisis aplicado", "Universitario", ["ode_phase_portraits"]),
    _pending("pid_control_stability", "Funciones de transferencia, respuesta al escalón y control PID", 11, "Control", "Universitario", ["fourier_laplace"]),
    _pending("probability_regression", "Probabilidad, distribuciones, estadística descriptiva y regresión", 11, "Estadística", "Universitario", ["proportions_percent"]),
]


class MathSceneRegistry:
    """Registro centralizado de escenas matemáticas de SERAPH Math Studio."""

    def __init__(self):
        self._specs: dict[str, dict[str, Any]] = {}
        for item in IMPLEMENTED_SPECS:
            rec = dict(item)
            rec["level_title"] = LEVEL_TITLES[rec["level"]]
            self._specs[rec["scene_id"]] = rec
        for item in PENDING_CATALOG:
            self._specs[item["scene_id"]] = dict(item)

    def list_catalog(self, *, only_implemented: bool = False) -> dict[str, Any]:
        items = []
        for s in self._specs.values():
            if only_implemented and not s["implemented"]:
                continue
            items.append({
                "scene_id": s["scene_id"],
                "name": s["name"],
                "level": s["level"],
                "level_title": s["level_title"],
                "category": s["category"],
                "educational_level": s["educational_level"],
                "prerequisites": s["prerequisites"],
                "implemented": s["implemented"],
                "bridge_domain": s.get("bridge_domain", ""),
                "parameters_schema": s.get("parameters_schema", []),
                "controls": s.get("controls", []),
                "brief_explanation": s.get("brief_explanation", ""),
            })
        items.sort(key=lambda x: (x["level"], not x["implemented"], x["name"]))
        implemented_count = sum(1 for s in self._specs.values() if s["implemented"])
        return {
            "total": len(self._specs),
            "implemented_count": implemented_count,
            "pending_count": len(self._specs) - implemented_count,
            "levels": LEVEL_TITLES,
            "scenes": items,
        }

    def get_spec(self, scene_id: str) -> dict[str, Any] | None:
        return self._specs.get(str(scene_id or "").strip())

    def build_scene(self, scene_id: str, parameters: dict[str, Any] | None = None, *, step: int = 0) -> dict[str, Any]:
        spec = self.get_spec(scene_id)
        if not spec:
            return {"ok": False, "error": f"Escena '{scene_id}' no encontrada en MathSceneRegistry."}
        if not spec["implemented"]:
            return {
                "ok": False,
                "pending": True,
                "scene_id": spec["scene_id"],
                "name": spec["name"],
                "level": spec["level"],
                "error": f"La escena «{spec['name']}» ({spec['level_title']}) está registrada en el catálogo pero todavía está pendiente de implementación.",
            }
        if spec.get("bridge_domain"):
            return {
                "ok": True,
                "scene_id": spec["scene_id"],
                "name": spec["name"],
                "level": spec["level"],
                "level_title": spec["level_title"],
                "category": spec["category"],
                "bridge_domain": spec["bridge_domain"],
                "brief_explanation": spec["brief_explanation"],
                "steps": [],
                "current_step": 0,
            }

        merged_params: dict[str, Any] = {}
        for p in spec.get("parameters_schema", []):
            merged_params[p["name"]] = p["default"]
        if isinstance(parameters, dict):
            merged_params.update(parameters)

        built = spec["builder"](merged_params)
        steps = built.get("steps", [])
        clamped_step = max(0, min(len(steps) - 1, int(step))) if steps else 0
        return {
            "ok": True,
            "scene_id": spec["scene_id"],
            "name": spec["name"],
            "level": spec["level"],
            "level_title": spec["level_title"],
            "category": spec["category"],
            "educational_level": spec["educational_level"],
            "prerequisites": spec["prerequisites"],
            "implemented": True,
            "parameters_schema": spec.get("parameters_schema", []),
            "controls": spec.get("controls", []),
            "brief_explanation": spec.get("brief_explanation", ""),
            "parameters": built["parameters"],
            "verified_expressions": built["verified_expressions"],
            "domain_restrictions": built["domain_restrictions"],
            "steps": steps,
            "current_step": clamped_step,
            "visual_spec": built["visual_spec"],
        }


math_scene_registry = MathSceneRegistry()
