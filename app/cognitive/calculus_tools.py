"""SERAPH Differential Calculus Engine — 15 herramientas parametrizables para control por lenguaje natural (FASE 5 · Sec. 7).

Todas las herramientas actúan sobre el estado compartido de la sesión (`session.calculus_state`),
ejecutan cálculos simbólicos/numéricos reales (SymPy + NumPy), emiten eventos UI `calculus_update`
hacia la Pizarra de Cálculo y devuelven confirmación verificada al motor cognitivo.
"""
from __future__ import annotations

import asyncio
from typing import Any

from .calculus_engine import (
    CalculusWorkbenchState,
    analyze_and_build_workbench,
    compute_derivative_analysis,
    compute_limit_analysis,
    summarize_calculus_state_for_prompt,
)


def _get_state(ctx: dict[str, Any]) -> CalculusWorkbenchState:
    session = ctx.get("session")
    if session is not None:
        st = getattr(session, "calculus_state", None)
        if isinstance(st, CalculusWorkbenchState):
            return st
        st = CalculusWorkbenchState()
        session.calculus_state = st
        return st
    return CalculusWorkbenchState()


def _commit_state(ctx: dict[str, Any], st: CalculusWorkbenchState, payload: dict[str, Any]) -> None:
    st.rev += 1
    payload["state"]["rev"] = st.rev
    session = ctx.get("session")
    if session is not None:
        session.calculus_state = st
        session.calculus_payload = payload


def _ui_event(payload: dict[str, Any], *, open_lab: bool = True) -> list[dict[str, Any]]:
    return [{"action": "calculus_update", "payload": payload, "open_lab": open_lab}]


def register_calculus_tools(registry: Any, ToolSpec: Any) -> None:
    """Registra las 15 herramientas universales de cálculo diferencial en el ToolRegistry."""

    async def h_create_function(args: dict[str, Any], ctx: dict[str, Any]) -> dict[str, Any]:
        st = _get_state(ctx)
        st.expr = str(args.get("expr") or st.expr).strip()
        if args.get("var"):
            st.var = str(args["var"]).strip()[:4] or "x"
        if isinstance(args.get("params"), dict):
            st.params = {str(k): float(v) for k, v in args["params"].items()}
        else:
            st.params = {}
        if args.get("physical_context") is not None:
            st.physical_context = str(args["physical_context"])
        st.ymin = None
        st.ymax = None
        payload = await asyncio.to_thread(analyze_and_build_workbench, st)
        _commit_state(ctx, st, payload)
        sym = payload.get("symbolic", {})
        return {
            "ok": True,
            "summary": f"Función creada y graficada: f({st.var}) = {st.expr}. Primera derivada simbólica: f'({st.var}) = {sym.get('derivative_latex', '')}.",
            "data": payload,
            "ui_events": _ui_event(payload, open_lab=True),
        }

    async def h_analyze_function(args: dict[str, Any], ctx: dict[str, Any]) -> dict[str, Any]:
        st = _get_state(ctx)
        if args.get("expr"):
            st.expr = str(args["expr"]).strip()
            st.ymin = None
            st.ymax = None
        if args.get("xmin") is not None:
            st.xmin = float(args["xmin"])
        if args.get("xmax") is not None:
            st.xmax = float(args["xmax"])
        st.show_derivative = True
        st.show_critical = True
        st.show_inflection = True
        st.show_asymptotes = True
        payload = await asyncio.to_thread(analyze_and_build_workbench, st)
        _commit_state(ctx, st, payload)
        num = payload.get("numeric", {})
        cps = num.get("critical_points", [])
        infs = num.get("inflection_points", [])
        vas = num.get("vertical_asymptotes", [])
        return {
            "ok": True,
            "summary": (
                f"Análisis completo de f({st.var}) = {st.expr} en [{st.xmin}, {st.xmax}]: "
                f"{len(cps)} puntos críticos ({[(c['x'], c['type']) for c in cps[:4]]}), "
                f"{len(infs)} puntos de inflexión, {len(vas)} singularidades/asíntotas verticales, "
                f"creciente en {num.get('increasing_intervals', [])} y decreciente en {num.get('decreasing_intervals', [])}."
            ),
            "data": payload,
            "ui_events": _ui_event(payload, open_lab=True),
        }

    async def h_compute_limit(args: dict[str, Any], ctx: dict[str, Any]) -> dict[str, Any]:
        st = _get_state(ctx)
        expr = str(args.get("expr") or st.expr).strip()
        point = args.get("point", st.x0)
        direction = str(args.get("direction") or "+-")
        var = str(args.get("var") or st.var)
        res = await asyncio.to_thread(compute_limit_analysis, expr, point=point, direction=direction, var=var, params=st.params)
        if expr != st.expr:
            st.expr = expr
            st.ymin = None
            st.ymax = None
        try:
            pt_f = float(point)
            st.x0 = pt_f
        except Exception:
            pass
        payload = await asyncio.to_thread(analyze_and_build_workbench, st)
        _commit_state(ctx, st, payload)
        if res.get("kind") == "limit_at_infinity":
            summ = f"Límite de {expr} cuando {var} tiende a {point}: {res.get('limit_latex')} (asíntota horizontal: {res.get('horizontal_asymptote')})."
        else:
            summ = (
                f"Límite de {expr} en {var} = {point}: izquierda = {res.get('left_latex')}, derecha = {res.get('right_latex')}, "
                f"bilateral = {res.get('bilateral_latex')}, clasificación: {res.get('continuity')}."
            )
        return {
            "ok": True,
            "summary": summ,
            "data": {"limit": res, "workbench": payload},
            "ui_events": _ui_event(payload, open_lab=True),
        }

    async def h_compute_derivative(args: dict[str, Any], ctx: dict[str, Any]) -> dict[str, Any]:
        st = _get_state(ctx)
        expr = str(args.get("expr") or st.expr).strip()
        order = int(args.get("order") or 1)
        var = str(args.get("var") or st.var)
        implicit_eq = str(args.get("implicit_equation") or "")
        point = float(args["point"]) if args.get("point") is not None else st.x0
        res = await asyncio.to_thread(
            compute_derivative_analysis,
            expr,
            var=var,
            order=order,
            point=point,
            params=st.params,
            implicit_equation=implicit_eq,
        )
        ui_ev: list[dict[str, Any]] = []
        if not implicit_eq:
            st.expr = expr
            st.var = var
            st.x0 = point
            st.show_derivative = True
            if order >= 2:
                st.show_second_derivative = True
            payload = await asyncio.to_thread(analyze_and_build_workbench, st)
            _commit_state(ctx, st, payload)
            ui_ev = _ui_event(payload, open_lab=True)
            at_p = res.get("at_point") or {}
            summ = (
                f"Derivada de orden {order} de {expr}: {res.get('derivative_str')} "
                f"(reglas: {', '.join(res.get('rules_detected', []))}). "
                f"En {var}={point}: valor={at_p.get('deriv_x0')}."
            )
        else:
            summ = f"Derivación implícita de {implicit_eq}: dy/dx = {res.get('derivative_str')}."
        return {"ok": True, "summary": summ, "data": res, "ui_events": ui_ev}

    async def h_plot_expression(args: dict[str, Any], ctx: dict[str, Any]) -> dict[str, Any]:
        st = _get_state(ctx)
        if args.get("expr"):
            st.expr = str(args["expr"]).strip()
            st.ymin = None
            st.ymax = None
        if args.get("xmin") is not None:
            st.xmin = float(args["xmin"])
        if args.get("xmax") is not None:
            st.xmax = float(args["xmax"])
        if args.get("show_derivative") is not None:
            st.show_derivative = bool(args["show_derivative"])
        if args.get("show_second_derivative") is not None:
            st.show_second_derivative = bool(args["show_second_derivative"])
        payload = await asyncio.to_thread(analyze_and_build_workbench, st)
        _commit_state(ctx, st, payload)
        return {
            "ok": True,
            "summary": f"Gráfica actualizada para f({st.var}) = {st.expr} en [{st.xmin}, {st.xmax}] (derivada visible: {st.show_derivative}).",
            "data": payload,
            "ui_events": _ui_event(payload, open_lab=True),
        }

    async def h_modify_parameter(args: dict[str, Any], ctx: dict[str, Any]) -> dict[str, Any]:
        st = _get_state(ctx)
        pname = str(args.get("param") or args.get("name") or "x0").strip()
        val = args.get("value")
        delta = args.get("delta")
        if pname in {"x0", "point", "punto"}:
            st.x0 = float(val) if val is not None else (st.x0 + float(delta or 0.5))
        elif pname in {"h", "incremento", "dx"}:
            st.h = max(0.005, float(val) if val is not None else (st.h + float(delta or -0.3)))
            st.show_secant = True
        else:
            cur = float(st.params.get(pname, 1.0))
            st.params[pname] = float(val) if val is not None else (cur + float(delta or 0.5))
        payload = await asyncio.to_thread(analyze_and_build_workbench, st)
        _commit_state(ctx, st, payload)
        num = payload.get("numeric", {})
        return {
            "ok": True,
            "summary": (
                f"Parámetro {pname} actualizado (x0={st.x0}, h={st.h}, params={st.params}). "
                f"Nuevo estado: f({st.x0})={num.get('f_x0')}, f'({st.x0})={num.get('f1_x0')}."
            ),
            "data": payload,
            "ui_events": _ui_event(payload, open_lab=True),
        }

    async def h_set_viewport(args: dict[str, Any], ctx: dict[str, Any]) -> dict[str, Any]:
        st = _get_state(ctx)
        if args.get("xmin") is not None:
            st.xmin = float(args["xmin"])
        if args.get("xmax") is not None:
            st.xmax = float(args["xmax"])
        if args.get("ymin") is not None:
            st.ymin = float(args["ymin"])
        if args.get("ymax") is not None:
            st.ymax = float(args["ymax"])
        payload = await asyncio.to_thread(analyze_and_build_workbench, st)
        _commit_state(ctx, st, payload)
        return {
            "ok": True,
            "summary": f"Ventana de visualización ajustada a x en [{st.xmin}, {st.xmax}].",
            "data": payload,
            "ui_events": _ui_event(payload, open_lab=True),
        }

    async def h_create_tangent(args: dict[str, Any], ctx: dict[str, Any]) -> dict[str, Any]:
        st = _get_state(ctx)
        if args.get("x0") is not None:
            st.x0 = float(args["x0"])
        elif args.get("delta_x") is not None:
            st.x0 = round(st.x0 + float(args["delta_x"]), 4)
        st.show_tangent = bool(args.get("show", True))
        payload = await asyncio.to_thread(analyze_and_build_workbench, st)
        _commit_state(ctx, st, payload)
        tan = (payload.get("numeric") or {}).get("tangent") or {}
        return {
            "ok": True,
            "summary": f"Recta tangente en x0={st.x0}: punto ({tan.get('x0')}, {tan.get('y0')}), pendiente f'(x0)={tan.get('slope')}.",
            "data": payload,
            "ui_events": _ui_event(payload, open_lab=True),
        }

    async def h_create_secant(args: dict[str, Any], ctx: dict[str, Any]) -> dict[str, Any]:
        st = _get_state(ctx)
        if args.get("x0") is not None:
            st.x0 = float(args["x0"])
        if args.get("h") is not None:
            st.h = float(args["h"])
        st.show_secant = bool(args.get("show", True))
        payload = await asyncio.to_thread(analyze_and_build_workbench, st)
        _commit_state(ctx, st, payload)
        sc = (payload.get("numeric") or {}).get("secant") or {}
        return {
            "ok": True,
            "summary": f"Recta secante entre x0={sc.get('x0')} y x0+h={sc.get('x1')} (h={sc.get('h')}): pendiente secante={sc.get('slope')} frente a pendiente tangente={sc.get('tangent_slope')}.",
            "data": payload,
            "ui_events": _ui_event(payload, open_lab=True),
        }

    async def h_highlight_region(args: dict[str, Any], ctx: dict[str, Any]) -> dict[str, Any]:
        st = _get_state(ctx)
        if args.get("region") is not None:
            st.highlight_region = str(args["region"]).strip()
        if args.get("show_critical") is not None:
            st.show_critical = bool(args["show_critical"])
        if args.get("show_inflection") is not None:
            st.show_inflection = bool(args["show_inflection"])
        payload = await asyncio.to_thread(analyze_and_build_workbench, st)
        _commit_state(ctx, st, payload)
        hl = (payload.get("plot_data") or {}).get("highlighted_intervals", [])
        return {
            "ok": True,
            "summary": f"Región resaltada ({st.highlight_region}): intervalos {hl}.",
            "data": payload,
            "ui_events": _ui_event(payload, open_lab=True),
        }

    async def h_animate_parameter(args: dict[str, Any], ctx: dict[str, Any]) -> dict[str, Any]:
        st = _get_state(ctx)
        param = str(args.get("param") or "h")
        st.show_secant = True
        st.show_tangent = True
        if args.get("from_val") is not None and param == "h":
            st.h = float(args["from_val"])
        st.animation = {
            "active": True,
            "param": param,
            "from": float(args.get("from_val", 2.0)),
            "to": float(args.get("to_val", 0.015)),
            "speed": float(args.get("speed", 1.0)),
        }
        payload = await asyncio.to_thread(analyze_and_build_workbench, st)
        _commit_state(ctx, st, payload)
        return {
            "ok": True,
            "summary": f"Animación iniciada: acercando {param} desde {st.animation['from']} hacia {st.animation['to']} para mostrar cómo la secante converge a la tangente.",
            "data": payload,
            "ui_events": _ui_event(payload, open_lab=True),
        }

    async def h_pause_simulation(args: dict[str, Any], ctx: dict[str, Any]) -> dict[str, Any]:
        st = _get_state(ctx)
        st.animation["active"] = False
        payload = await asyncio.to_thread(analyze_and_build_workbench, st)
        _commit_state(ctx, st, payload)
        return {
            "ok": True,
            "summary": "Animación pausada. " + summarize_calculus_state_for_prompt(payload),
            "data": payload,
            "ui_events": _ui_event(payload, open_lab=True),
        }

    async def h_compare_expressions(args: dict[str, Any], ctx: dict[str, Any]) -> dict[str, Any]:
        st = _get_state(ctx)
        if isinstance(args.get("expressions"), list):
            st.compare_exprs = [str(e).strip() for e in args["expressions"] if str(e).strip()][:3]
        if args.get("show_derivative") is not None:
            st.show_derivative = bool(args["show_derivative"])
        if args.get("taylor_order") is not None:
            st.taylor_order = max(0, min(9, int(args["taylor_order"])))
        if isinstance(args.get("mvt_interval"), list) and len(args["mvt_interval"]) == 2:
            st.mvt_interval = [float(args["mvt_interval"][0]), float(args["mvt_interval"][1])]
        payload = await asyncio.to_thread(analyze_and_build_workbench, st)
        _commit_state(ctx, st, payload)
        return {
            "ok": True,
            "summary": f"Comparación actualizada sobre f({st.var}) = {st.expr} (comparadas={st.compare_exprs}, Taylor orden={st.taylor_order}, TVM={st.mvt_interval}).",
            "data": payload,
            "ui_events": _ui_event(payload, open_lab=True),
        }

    async def h_explain_current_state(args: dict[str, Any], ctx: dict[str, Any]) -> dict[str, Any]:
        st = _get_state(ctx)
        payload = await asyncio.to_thread(analyze_and_build_workbench, st)
        _commit_state(ctx, st, payload)
        return {
            "ok": True,
            "summary": summarize_calculus_state_for_prompt(payload),
            "data": payload,
            "ui_events": [],
        }

    async def h_reset_visualization(args: dict[str, Any], ctx: dict[str, Any]) -> dict[str, Any]:
        st = CalculusWorkbenchState()
        payload = await asyncio.to_thread(analyze_and_build_workbench, st)
        _commit_state(ctx, st, payload)
        return {
            "ok": True,
            "summary": "Pizarra de cálculo diferencial restablecida al estado inicial f(x) = x².",
            "data": payload,
            "ui_events": _ui_event(payload, open_lab=True),
        }

    specs = [
        ("calculus.create_function", "Crea y grafica cualquier función arbitraria f(x), parametrizada f(x; a, w) o multivariable f(x, y).", {"type": "object", "properties": {"expr": {"type": "string"}, "var": {"type": "string"}, "params": {"type": "object"}, "physical_context": {"type": "string"}}, "required": ["expr"]}, h_create_function),
        ("calculus.analyze_function", "Analiza dominio, singularidades, asíntotas, puntos críticos, extremos, monotonía, concavidad y puntos de inflexión.", {"type": "object", "properties": {"expr": {"type": "string"}, "xmin": {"type": "number"}, "xmax": {"type": "number"}}}, h_analyze_function),
        ("calculus.compute_limit", "Calcula límites laterales, bilaterales o al infinito y clasifica la continuidad o discontinuidad.", {"type": "object", "properties": {"expr": {"type": "string"}, "point": {"type": "string"}, "direction": {"type": "string"}, "var": {"type": "string"}}, "required": ["point"]}, h_compute_limit),
        ("calculus.compute_derivative", "Calcula derivadas simbólicas exactas de orden n, derivación implícita, parciales/gradiente y definición formal.", {"type": "object", "properties": {"expr": {"type": "string"}, "order": {"type": "integer"}, "var": {"type": "string"}, "point": {"type": "number"}, "implicit_equation": {"type": "string"}}}, h_compute_derivative),
        ("calculus.plot_expression", "Grafica la expresión activa junto con su primera o segunda derivada respetando discontinuidades.", {"type": "object", "properties": {"expr": {"type": "string"}, "xmin": {"type": "number"}, "xmax": {"type": "number"}, "show_derivative": {"type": "boolean"}, "show_second_derivative": {"type": "boolean"}}}, h_plot_expression),
        ("calculus.modify_parameter", "Modifica un parámetro libre (frecuencia, amplitud, x0, incremento h) de la función activa.", {"type": "object", "properties": {"param": {"type": "string"}, "value": {"type": "number"}, "delta": {"type": "number"}}, "required": ["param"]}, h_modify_parameter),
        ("calculus.set_viewport", "Ajusta el rango visible [xmin, xmax, ymin, ymax] de la gráfica.", {"type": "object", "properties": {"xmin": {"type": "number"}, "xmax": {"type": "number"}, "ymin": {"type": "number"}, "ymax": {"type": "number"}}}, h_set_viewport),
        ("calculus.create_tangent", "Muestra o desplaza la recta tangente (aproximación lineal) en el punto x0.", {"type": "object", "properties": {"x0": {"type": "number"}, "delta_x": {"type": "number"}, "show": {"type": "boolean"}}}, h_create_tangent),
        ("calculus.create_secant", "Muestra la recta secante entre x0 y x0 + h comparando su pendiente con la tangente.", {"type": "object", "properties": {"x0": {"type": "number"}, "h": {"type": "number"}, "show": {"type": "boolean"}}}, h_create_secant),
        ("calculus.highlight_region", "Resalta regiones donde la función es creciente, decreciente, cóncava o un intervalo específico, y puntos críticos/inflexión.", {"type": "object", "properties": {"region": {"type": "string"}, "show_critical": {"type": "boolean"}, "show_inflection": {"type": "boolean"}}}, h_highlight_region),
        ("calculus.animate_parameter", "Anima suavemente el incremento h -> 0 (o un parámetro) para visualizar la convergencia secante a tangente.", {"type": "object", "properties": {"param": {"type": "string"}, "from_val": {"type": "number"}, "to_val": {"type": "number"}, "speed": {"type": "number"}}}, h_animate_parameter),
        ("calculus.pause_simulation", "Detiene la animación activa y devuelve el estado matemático exacto actual para explicarlo.", {"type": "object", "properties": {}}, h_pause_simulation),
        ("calculus.compare_expressions", "Compara la función activa con otras expresiones, su derivada, polinomios de Taylor o el Teorema de Rolle/Valor Medio.", {"type": "object", "properties": {"expressions": {"type": "array", "items": {"type": "string"}}, "show_derivative": {"type": "boolean"}, "taylor_order": {"type": "integer"}, "mvt_interval": {"type": "array", "items": {"type": "number"}}}}, h_compare_expressions),
        ("calculus.explain_current_state", "Lee el estado exacto actual de la Pizarra de Cálculo (función, x0, f(x0), f'(x0), h, puntos críticos) para explicarlo.", {"type": "object", "properties": {}}, h_explain_current_state),
        ("calculus.reset_visualization", "Restablece la pizarra interactiva de cálculo diferencial a su estado inicial.", {"type": "object", "properties": {}}, h_reset_visualization),
    ]
    for name, desc, params, handler in specs:
        registry.register(ToolSpec(name=name, description=desc, permission="reversible", parameters=params, handler=handler, family="calculus"))
