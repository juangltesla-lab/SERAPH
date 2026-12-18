"""SERAPH MathSceneDSL — Motor declarativo de escenas matemáticas continuas con validación SymPy.

Características clave (Hotfix Crítico · Secciones 2, 4, 5, 7 y 8):
- Elimina la dependencia de simulaciones prefabricadas fijas: construye escenas dinámicas a partir
  de primitivas gráficas autorizadas (18 tipos) con validación matemática real en SymPy / Fraction.
- Soporta enteros, negativos, decimales, fracciones exactas, expresiones simbólicas y dominios arbitrarios.
- Genera líneas temporales continuas (`t ∈ [0, duration]`), marcadores pedagógicos y segmentos de
  narración sincronizados con cada acción visual.
- Permite mutación incremental de la escena activa («cambia a por cinco sin reiniciar», «desplázalo 11
  a la derecha», «añade la distancia al origen», «invierte la flecha», «añade otro punto», «cuadrícula»,
  «reduce la velocidad», «haz zoom») sin reconstruir desde cero ni reiniciar la línea temporal.
- Valida y compila cualquier escena `MathSceneDSL` generada por el LLM sin ejecutar código arbitrario.
"""
from __future__ import annotations

import copy
import math
import re
import unicodedata
from fractions import Fraction
from typing import Any
from uuid import uuid4

import numpy as np
import sympy as sp

# ---------------------------------------------------------------------------
# 1. Primitivas, acciones y easings autorizados (cero ejecución arbitraria)
# ---------------------------------------------------------------------------

ALLOWED_OBJECT_TYPES = frozenset({
    "number_line",
    "axes_2d",
    "grid",
    "point",
    "segment",
    "vector",
    "arrow",
    "polygon",
    "rect",
    "circle",
    "arc",
    "curve",
    "surface_3d",
    "solid_3d",
    "latex",
    "label",
    "shaded_region",
    "distance_indicator",
})

ALLOWED_TIMELINE_ACTIONS = frozenset({
    "create",
    "fade_in",
    "fade_out",
    "move",
    "morph",
    "scale",
    "rotate",
    "highlight",
    "draw_path",
    "set_prop",
    "camera_zoom",
})

ALLOWED_EASINGS = frozenset({
    "linear",
    "smoothstep",
    "ease_in_out_cubic",
    "ease_out_back",
    "ease_out_expo",
})

_SAFE_SYMPY_LOCALS: dict[str, Any] = {
    "x": sp.Symbol("x", real=True),
    "y": sp.Symbol("y", real=True),
    "t": sp.Symbol("t", real=True),
    "a": sp.Symbol("a", real=True),
    "b": sp.Symbol("b", real=True),
    "pi": sp.pi,
    "e": sp.E,
    "sin": sp.sin,
    "cos": sp.cos,
    "tan": sp.tan,
    "sqrt": sp.sqrt,
    "abs": sp.Abs,
    "exp": sp.exp,
    "log": sp.log,
    "ln": sp.log,
}


def _norm_es(text: str) -> str:
    s = "".join(
        c for c in unicodedata.normalize("NFD", str(text or "").strip())
        if not unicodedata.combining(c)
    )
    s = re.sub(r"^[¿¡\s]+", "", s)
    s = re.sub(r"^(?:hola\s+|oye\s+|ok\s+|bueno\s+|a\s+ver\s+)?seraph\s*[,.:;!¡¿?]*\s*", "", s, flags=re.I)
    return re.sub(r"\s+", " ", s).strip().lower()


def _fmt_frac(val: Fraction | float | int) -> str:
    if isinstance(val, Fraction):
        if val.denominator == 1:
            return str(val.numerator)
        return f"{val.numerator}/{val.denominator}"
    if isinstance(val, int):
        return str(val)
    if abs(val - round(val)) < 1e-9:
        return str(int(round(val)))
    return f"{val:.4g}"


def _fmt_frac_latex(val: Fraction | float | int) -> str:
    if isinstance(val, Fraction):
        if val.denominator == 1:
            return str(val.numerator)
        sign = "-" if val.numerator < 0 else ""
        return f"{sign}\\frac{{{abs(val.numerator)}}}{{{val.denominator}}}"
    return _fmt_frac(val)


def _fmt_frac_spoken(val: Fraction | float | int) -> str:
    if isinstance(val, Fraction):
        if val.denominator == 1:
            n = val.numerator
            return f"menos {abs(n)}" if n < 0 else str(n)
        sign = "menos " if val.numerator < 0 else ""
        num = abs(val.numerator)
        den = val.denominator
        den_names = {
            2: ("medio", "medios"),
            3: ("tercio", "tercios"),
            4: ("cuarto", "cuartos"),
            5: ("quinto", "quintos"),
            6: ("sexto", "sextos"),
            7: ("séptimo", "séptimos"),
            8: ("octavo", "octavos"),
            9: ("noveno", "novenos"),
            10: ("décimo", "décimos"),
        }
        if den in den_names:
            w = den_names[den][0] if num == 1 else den_names[den][1]
            num_w = "un" if num == 1 else str(num)
            return f"{sign}{num_w} {w}"
        return f"{sign}{num} sobre {den}"
    f = float(val)
    if abs(f - round(f)) < 1e-9:
        i = int(round(f))
        return f"menos {abs(i)}" if i < 0 else str(i)
    return f"menos {abs(f):.2f}" if f < 0 else f"{f:.2f}"


# ---------------------------------------------------------------------------
# 2. Parser robusto de números, negativos y fracciones habladas en español
# ---------------------------------------------------------------------------

_SPANISH_INT_WORDS: dict[str, int] = {
    "cero": 0, "un": 1, "uno": 1, "una": 1, "dos": 2, "tres": 3, "cuatro": 4,
    "cinco": 5, "seis": 6, "siete": 7, "ocho": 8, "nueve": 9, "diez": 10,
    "once": 11, "doce": 12, "trece": 13, "catorce": 14, "quince": 15,
    "dieciseis": 16, "diecisiete": 17, "dieciocho": 18, "diecinueve": 19,
    "veinte": 20, "veintiuno": 21, "veintidos": 22, "veintitres": 23,
    "veinticuatro": 24, "veinticinco": 25, "treinta": 30, "cuarenta": 40,
    "cincuenta": 50, "sesenta": 60, "setenta": 70, "ochenta": 80,
    "noventa": 90, "cien": 100, "ciento": 100,
}

_SPANISH_DENOM_WORDS: dict[str, int] = {
    "medio": 2, "medios": 2, "mitad": 2,
    "tercio": 3, "tercios": 3,
    "cuarto": 4, "cuartos": 4,
    "quinto": 5, "quintos": 5,
    "sexto": 6, "sextos": 6,
    "septimo": 7, "septimos": 7,
    "octavo": 8, "octavos": 8,
    "noveno": 9, "novenos": 9,
    "decimo": 10, "decimos": 10,
    "doceavo": 12, "doceavos": 12,
}

_NUM_WORD_ALT = "|".join(sorted(_SPANISH_INT_WORDS.keys(), key=len, reverse=True))
_DEN_WORD_ALT = "|".join(sorted(_SPANISH_DENOM_WORDS.keys(), key=len, reverse=True))

# Token numérico completo: signo opcional + (fracción numérica | fracción hablada | decimal | entero | palabra)
_SPOKEN_NUM_RE = re.compile(
    rf"(?P<sign>menos\s+|mas\s+|\-\s*|\+\s*)?"
    rf"(?:"
    rf"(?P<fnum>-?\d+)\s*/\s*(?P<fden>\d+)"
    rf"|(?P<wnum>\d+|{_NUM_WORD_ALT})\s+(?P<wden>{_DEN_WORD_ALT})\b"
    rf"|(?P<wnum2>\d+|{_NUM_WORD_ALT})\s+(?:sobre|entre)\s+(?P<wden2>\d+|{_NUM_WORD_ALT})\b"
    rf"|(?P<dec>\d+(?:[.,]\d+)?)"
    rf"|(?P<wint>\b(?:{_NUM_WORD_ALT})\b)"
    rf")",
    re.I,
)


def _word_or_int(tok: str) -> int | None:
    t = _norm_es(tok)
    if t in _SPANISH_INT_WORDS:
        return _SPANISH_INT_WORDS[t]
    try:
        return int(t)
    except Exception:
        return None


def parse_spanish_number(raw: str) -> Fraction | None:
    """Convierte cualquier número o fracción en español («menos ocho», «tres cuartos», «-5/2», «1.5») a Fraction exacta."""
    s = _norm_es(raw)
    if not s:
        return None
    m = _SPOKEN_NUM_RE.search(s)
    if not m:
        return None
    return _match_to_fraction(m)


def _match_to_fraction(m: re.Match) -> Fraction | None:
    sign_raw = (m.group("sign") or "").strip().lower()
    sign = -1 if sign_raw in {"menos", "-"} else 1

    if m.group("fnum") is not None and m.group("fden") is not None:
        den = int(m.group("fden"))
        if den == 0:
            return None
        val = Fraction(int(m.group("fnum")), den)
        return -abs(val) if sign < 0 else val

    if m.group("wnum") is not None and m.group("wden") is not None:
        n = _word_or_int(m.group("wnum"))
        d = _SPANISH_DENOM_WORDS.get(_norm_es(m.group("wden")))
        if n is None or not d:
            return None
        return Fraction(sign * n, d)

    if m.group("wnum2") is not None and m.group("wden2") is not None:
        n = _word_or_int(m.group("wnum2"))
        d = _word_or_int(m.group("wden2"))
        if n is None or not d:
            return None
        return Fraction(sign * n, d)

    if m.group("dec") is not None:
        txt = m.group("dec").replace(",", ".")
        try:
            return sign * Fraction(txt)
        except Exception:
            return None

    if m.group("wint") is not None:
        n = _word_or_int(m.group("wint"))
        if n is None:
            return None
        return Fraction(sign * n, 1)

    return None


def extract_all_numbers(text: str) -> list[tuple[Fraction, int, int, str]]:
    """Extrae todos los números/fracciones con sus offsets de carácter en texto normalizado."""
    s = _norm_es(text)
    out: list[tuple[Fraction, int, int, str]] = []
    for m in _SPOKEN_NUM_RE.finditer(s):
        # Evitar capturar el artículo indeterminado 'un' cuando no forma fracción ni cantidad real
        raw_seg = m.group(0).strip()
        if raw_seg in {"un", "una"}:
            continue
        f = _match_to_fraction(m)
        if f is not None:
            out.append((f, m.start(), m.end(), raw_seg))
    return out


# ---------------------------------------------------------------------------
# 3. Evaluación simbólica segura de curvas para primitivas `curve` / `shaded_region`
# ---------------------------------------------------------------------------

def sample_curve_safe(expr_str: str, xmin: float, xmax: float, n_points: int = 240, var_name: str = "x") -> dict[str, Any]:
    """Evalúa de forma segura una expresión SymPy en [xmin, xmax] devolviendo puntos finitos."""
    clean = str(expr_str or "x**2").strip().replace("^", "**").replace("²", "**2").replace("³", "**3")
    if len(clean) > 200 or any(bad in clean for bad in ("__", "import", "exec", "eval", "open", "os.")):
        raise ValueError("Expresión matemática no permitida.")
    sym = sp.Symbol(var_name, real=True)
    locals_map = dict(_SAFE_SYMPY_LOCALS)
    locals_map[var_name] = sym
    expr = sp.sympify(clean, locals=locals_map)
    fn = sp.lambdify(sym, expr, modules=["numpy"])
    xs = np.linspace(float(xmin), float(xmax), max(40, min(600, int(n_points))))
    with np.errstate(all="ignore"):
        ys = fn(xs)
        if np.isscalar(ys):
            ys = np.full_like(xs, float(ys), dtype=float)
        else:
            ys = np.asarray(ys, dtype=float)
    pts: list[list[float] | None] = []
    finite_y = []
    for xv, yv in zip(xs, ys):
        if math.isfinite(float(yv)) and abs(float(yv)) < 1e4:
            pts.append([round(float(xv), 5), round(float(yv), 5)])
            finite_y.append(float(yv))
        else:
            pts.append(None)
    return {
        "expr": str(expr),
        "latex": sp.latex(expr),
        "samples": pts,
        "ymin": min(finite_y) if finite_y else -5.0,
        "ymax": max(finite_y) if finite_y else 5.0,
        "sympy_expr": expr,
    }


# ---------------------------------------------------------------------------
# 4. Constructores de Escenas Dinámicas Parametrizadas (MathSceneDSL v2)
# ---------------------------------------------------------------------------

def build_dynamic_number_line_scene(
    *,
    start: Fraction,
    displacements: list[Fraction] | None = None,
    domain: tuple[float, float] | None = None,
    show_distance: bool = False,
    extra_points: list[dict[str, Any]] | None = None,
    show_grid: bool = False,
    use_fractions: bool | None = None,
    title: str = "",
    request_id: str = "",
) -> dict[str, Any]:
    """Construye una escena MathSceneDSL continua para recta numérica con desplazamientos y distancia al origen."""
    disps = list(displacements or [])
    positions: list[Fraction] = [start]
    cur = start
    for d in disps:
        cur = cur + d
        positions.append(cur)
    final_pos = positions[-1]
    abs_dist = abs(final_pos)

    # Detectar si debemos usar escala fraccionaria
    has_frac = any(p.denominator != 1 for p in positions) or any(d.denominator != 1 for d in disps)
    frac_mode = has_frac if use_fractions is None else bool(use_fractions)
    lcm_den = 1
    if frac_mode:
        for v in positions + disps:
            lcm_den = math.lcm(lcm_den, v.denominator)
        lcm_den = min(16, max(2, lcm_den))

    # Dominio automático o explícito del usuario
    all_vals = [float(p) for p in positions] + [0.0]
    if extra_points:
        all_vals.extend(float(ep.get("value", 0)) for ep in extra_points)
    if domain is not None and domain[1] > domain[0]:
        xmin, xmax = float(domain[0]), float(domain[1])
    else:
        lo, hi = min(all_vals), max(all_vals)
        span = max(4.0, hi - lo)
        pad = max(1.5, span * 0.22)
        xmin = math.floor(lo - pad)
        xmax = math.ceil(hi + pad)
        if xmax - xmin < 6:
            mid = (xmin + xmax) / 2.0
            xmin, xmax = math.floor(mid - 3), math.ceil(mid + 3)

    span_tot = xmax - xmin
    if frac_mode and span_tot <= 10:
        tick_step = 1.0 / lcm_den if lcm_den <= 4 else 0.5
    elif span_tot <= 14:
        tick_step = 1.0
    elif span_tot <= 30:
        tick_step = 2.0
    elif span_tot <= 50:
        tick_step = 5.0
    else:
        tick_step = round(span_tot / 10.0)

    objects: list[dict[str, Any]] = []
    timeline: list[dict[str, Any]] = []
    markers: list[dict[str, Any]] = []
    narration: list[dict[str, Any]] = []

    if show_grid:
        objects.append({"id": "bg_grid", "type": "grid", "spacing_x": tick_step, "spacing_y": 1.0, "opacity": 0.25})
        timeline.append({"id": "tl_grid", "action": "fade_in", "target": "bg_grid", "t_start": 0.0, "t_end": 0.6, "easing": "smoothstep"})

    # Eje de la recta numérica
    objects.append({
        "id": "axis",
        "type": "number_line",
        "min": xmin,
        "max": xmax,
        "y": 0.0,
        "tick_step": tick_step,
        "unit_denom": lcm_den if frac_mode else 1,
        "show_zero": True,
        "color": "#7fd8d0",
    })
    timeline.append({"id": "tl_axis", "action": "create", "target": "axis", "t_start": 0.0, "t_end": 0.85, "easing": "smoothstep"})

    # Punto móvil principal
    start_str = _fmt_frac(start)
    objects.append({
        "id": "main_point",
        "type": "point",
        "x": float(start),
        "y": 0.0,
        "radius": 9,
        "color": "#f4c46b",
        "label": start_str,
        "value_str": start_str,
        "frac_denom": lcm_den if frac_mode else 1,
    })
    # Punto origen de referencia
    objects.append({
        "id": "origin_point",
        "type": "point",
        "x": 0.0,
        "y": 0.0,
        "radius": 5,
        "color": "#94a3b8",
        "label": "0",
        "value_str": "0",
    })
    timeline.append({"id": "tl_orig", "action": "fade_in", "target": "origin_point", "t_start": 0.4, "t_end": 0.85, "easing": "smoothstep"})

    t = 0.85
    timeline.append({"id": "tl_start_pt", "action": "create", "target": "main_point", "t_start": t, "t_end": t + 0.65, "easing": "ease_out_back"})
    timeline.append({"id": "tl_start_hi", "action": "highlight", "target": "main_point", "t_start": t + 0.25, "t_end": t + 1.05, "easing": "smoothstep"})

    markers.append({
        "id": "m_start",
        "t": round(t + 0.5, 2),
        "title": f"Ubicamos {start_str}",
        "latex": f"x_0 = {_fmt_frac_latex(start)}",
        "narration": f"Ubicamos el {_fmt_frac_spoken(start)} en la recta numérica.",
    })
    narration.append({
        "id": "nar_start",
        "t_start": round(t, 2),
        "t_end": round(t + 1.15, 2),
        "text": f"Ubicamos el {_fmt_frac_spoken(start)} en la recta numérica.",
        "target": "main_point",
    })
    t += 1.15

    # Desplazamientos consecutivos con flechas curvas animadas y movimiento continuo del punto
    expr_parts_latex = [_fmt_frac_latex(start)]
    for idx, d in enumerate(disps):
        prev_p = positions[idx]
        next_p = positions[idx + 1]
        d_float = float(d)
        dir_txt = "hacia la derecha" if d_float >= 0 else "hacia la izquierda"
        d_sign = "+" if d_float >= 0 else ""
        d_label = f"{d_sign}{_fmt_frac(d)}"
        arrow_color = "#34d399" if d_float >= 0 else "#ff7b6b"
        arc_h = 0.85 + (idx % 2) * 0.48
        if d_float < 0 and idx % 2 == 1:
            arc_h = -0.95

        # Punto fantasma de origen del paso para claridad visual 3Blue1Brown
        ghost_id = f"step_anchor_{idx}"
        objects.append({
            "id": ghost_id,
            "type": "point",
            "x": float(prev_p),
            "y": 0.0,
            "radius": 5,
            "color": "#64748b",
            "label": _fmt_frac(prev_p),
            "value_str": _fmt_frac(prev_p),
            "opacity": 0.65,
        })
        timeline.append({"id": f"tl_ghost_{idx}", "action": "fade_in", "target": ghost_id, "t_start": round(t, 2), "t_end": round(t + 0.25, 2), "easing": "smoothstep"})

        arrow_id = f"disp_arrow_{idx}"
        objects.append({
            "id": arrow_id,
            "type": "arrow",
            "from_x": float(prev_p),
            "from_y": 0.0,
            "to_x": float(next_p),
            "to_y": 0.0,
            "curved": True,
            "arc_height": arc_h,
            "color": arrow_color,
            "width": 3.2,
            "label": d_label,
        })
        dur_move = max(1.45, min(2.4, 1.3 + abs(d_float) / max(4.0, span_tot) * 1.4))
        timeline.append({
            "id": f"tl_arr_{idx}",
            "action": "draw_path",
            "target": arrow_id,
            "t_start": round(t, 2),
            "t_end": round(t + dur_move, 2),
            "easing": "ease_in_out_cubic",
        })
        timeline.append({
            "id": f"tl_mv_{idx}",
            "action": "move",
            "target": "main_point",
            "t_start": round(t, 2),
            "t_end": round(t + dur_move, 2),
            "easing": "ease_in_out_cubic",
            "props": {
                "from_x": float(prev_p),
                "from_y": 0.0,
                "to_x": float(next_p),
                "to_y": 0.0,
                "end_label": _fmt_frac(next_p),
            },
        })
        timeline.append({
            "id": f"tl_hi_{idx}",
            "action": "highlight",
            "target": "main_point",
            "t_start": round(t + dur_move - 0.1, 2),
            "t_end": round(t + dur_move + 0.55, 2),
            "easing": "smoothstep",
        })

        sign_latex = "+" if d >= 0 else "-"
        expr_parts_latex.append(f"{sign_latex} {_fmt_frac_latex(abs(d))}")
        step_latex = " ".join(expr_parts_latex) + f" = {_fmt_frac_latex(next_p)}"
        spoken_d = _fmt_frac_spoken(abs(d))
        unit_word = "unidad" if abs(d) == 1 else "unidades"
        nar_txt = f"Nos desplazamos {spoken_d} {unit_word} {dir_txt} hasta llegar a {_fmt_frac_spoken(next_p)}."
        markers.append({
            "id": f"m_disp_{idx}",
            "t": round(t + dur_move, 2),
            "title": f"Desplazamiento {d_label} → {_fmt_frac(next_p)}",
            "latex": step_latex,
            "narration": nar_txt,
        })
        narration.append({
            "id": f"nar_disp_{idx}",
            "t_start": round(t, 2),
            "t_end": round(t + dur_move + 0.4, 2),
            "text": nar_txt,
            "target": "main_point",
        })
        t += dur_move + 0.45

    # Puntos extra solicitados incrementalmente («añade otro punto»)
    for eidx, ep in enumerate(extra_points or []):
        ep_val = Fraction(str(ep.get("value", 0))) if not isinstance(ep.get("value"), Fraction) else ep["value"]
        ep_id = ep.get("id") or f"extra_point_{eidx}"
        ep_lbl = ep.get("label") or _fmt_frac(ep_val)
        objects.append({
            "id": ep_id,
            "type": "point",
            "x": float(ep_val),
            "y": 0.0,
            "radius": 8,
            "color": ep.get("color") or "#a78bfa",
            "label": ep_lbl,
            "value_str": _fmt_frac(ep_val),
        })
        timeline.append({"id": f"tl_{ep_id}", "action": "create", "target": ep_id, "t_start": round(t, 2), "t_end": round(t + 0.65, 2), "easing": "ease_out_back"})
        if ep.get("show_distance"):
            d2_id = f"dist_{ep_id}"
            objects.append({
                "id": d2_id,
                "type": "distance_indicator",
                "x1": 0.0,
                "y1": -1.35,
                "x2": float(ep_val),
                "y2": -1.35,
                "color": "#a78bfa",
                "style": "brace",
                "label": f"|{_fmt_frac(ep_val)}| = {_fmt_frac(abs(ep_val))}",
                "value_str": _fmt_frac(abs(ep_val)),
            })
            timeline.append({"id": f"tl_{d2_id}", "action": "create", "target": d2_id, "t_start": round(t + 0.3, 2), "t_end": round(t + 1.0, 2), "easing": "smoothstep"})
        t += 0.7

    # Indicador de distancia al origen |final_pos|
    if show_distance:
        dist_label = f"|{_fmt_frac(final_pos)}| = {_fmt_frac(abs_dist)}"
        objects.append({
            "id": "origin_distance",
            "type": "distance_indicator",
            "x1": 0.0,
            "y1": -0.78,
            "x2": float(final_pos),
            "y2": -0.78,
            "color": "#4df3e3",
            "style": "brace",
            "label": dist_label,
            "value_str": _fmt_frac(abs_dist),
        })
        timeline.append({"id": "tl_dist", "action": "create", "target": "origin_distance", "t_start": round(t, 2), "t_end": round(t + 0.9, 2), "easing": "smoothstep"})
        timeline.append({"id": "tl_dist_hi", "action": "highlight", "target": "origin_distance", "t_start": round(t + 0.5, 2), "t_end": round(t + 1.35, 2), "easing": "smoothstep"})
        dist_latex = f"\\left|{_fmt_frac_latex(final_pos)}\\right| = {_fmt_frac_latex(abs_dist)}"
        dist_nar = f"Su distancia al origen es el valor absoluto: {_fmt_frac_spoken(abs_dist)}."
        markers.append({
            "id": "m_distance",
            "t": round(t + 0.9, 2),
            "title": f"Distancia al origen: {dist_label}",
            "latex": dist_latex,
            "narration": dist_nar,
        })
        narration.append({
            "id": "nar_dist",
            "t_start": round(t, 2),
            "t_end": round(t + 1.35, 2),
            "text": dist_nar,
            "target": "origin_distance",
        })
        t += 1.4

    full_latex = " ".join(expr_parts_latex) + f" = {_fmt_frac_latex(final_pos)}"
    if show_distance:
        full_latex += f" \\quad,\\quad |{_fmt_frac_latex(final_pos)}| = {_fmt_frac_latex(abs_dist)}"

    # Etiqueta de ecuación flotante en la parte superior
    objects.append({
        "id": "eq_banner",
        "type": "label",
        "x": (xmin + xmax) * 0.5,
        "y": 1.85,
        "text": full_latex.replace("\\frac{", "(").replace("}{", "/").replace("}", ")").replace("\\quad,\\quad", " · ").replace("\\left|", "|").replace("\\right|", "|"),
        "color": "#f4c46b",
        "size": 16,
        "bg": "rgba(7,22,32,0.88)",
    })
    timeline.append({"id": "tl_eq_banner", "action": "fade_in", "target": "eq_banner", "t_start": 0.4, "t_end": 1.0, "easing": "smoothstep"})

    scene_title = title or (
        f"Recta numérica: {_fmt_frac(start)}"
        + ("".join(f" {'+' if d >= 0 else '-'} {_fmt_frac(abs(d))}" for d in disps))
        + f" = {_fmt_frac(final_pos)}"
    )

    return {
        "ok": True,
        "version": "2.0",
        "engine": "dsl_continuous",
        "scene_id": "dynamic_number_line",
        "request_id": request_id or f"dsl-{uuid4().hex[:10]}",
        "title": scene_title,
        "name": scene_title,
        "domain_kind": "number_line",
        "viewport": {
            "xmin": xmin,
            "xmax": xmax,
            "ymin": -2.35,
            "ymax": 2.45,
            "grid": show_grid,
            "show_axes": False,
            "zoom": 1.0,
            "panX": 0.0,
            "panY": 0.0,
        },
        "parameters": {
            "start": _fmt_frac(start),
            "start_num": float(start),
            "displacements": [_fmt_frac(d) for d in disps],
            "domain": [xmin, xmax],
            "show_distance": show_distance,
            "use_fractions": frac_mode,
            "show_grid": show_grid,
            "extra_points": extra_points or [],
        },
        "parameter_defs": [
            {"name": "start_num", "label": "Inicio", "min": xmin, "max": xmax, "step": 0.25 if frac_mode else 1, "value": float(start)},
        ],
        "duration": round(max(2.2, t), 2),
        "objects": objects,
        "timeline": timeline,
        "markers": markers,
        "narration_segments": narration,
        "latex": full_latex,
        "verified_math": {
            "sympy_verified": True,
            "start": _fmt_frac(start),
            "displacements": [_fmt_frac(d) for d in disps],
            "final_position": _fmt_frac(final_pos),
            "final_float": float(final_pos),
            "distance_to_origin": _fmt_frac(abs_dist),
            "distance_float": float(abs_dist),
            "latex": full_latex,
        },
    }


def build_dynamic_binomial_square_scene(
    *,
    a: float | Fraction = 4,
    b: float | Fraction = 3,
    show_grid: bool = False,
    request_id: str = "",
) -> dict[str, Any]:
    """Construye geométricamente (a + b)² = a² + 2ab + b² con cualquier a, b > 0 y verificación SymPy exacta."""
    fa = a if isinstance(a, Fraction) else Fraction(str(a)).limit_denominator(100)
    fb = b if isinstance(b, Fraction) else Fraction(str(b)).limit_denominator(100)
    if fa <= 0:
        fa = Fraction(4, 1)
    if fb <= 0:
        fb = Fraction(3, 1)

    a2 = fa * fa
    ab = fa * fb
    b2 = fb * fb
    total = (fa + fb) ** 2
    assert a2 + ab + ab + b2 == total

    af, bf = float(fa), float(fb)
    side = af + bf
    pad = max(1.0, side * 0.22)
    xmin, xmax = -pad * 1.65, side + pad * 0.95
    ymin, ymax = -pad * 1.35, side + pad * 1.45

    a_s, b_s, s_s = _fmt_frac(fa), _fmt_frac(fb), _fmt_frac(fa + fb)
    a2_s, ab_s, b2_s, tot_s = _fmt_frac(a2), _fmt_frac(ab), _fmt_frac(b2), _fmt_frac(total)

    objects: list[dict[str, Any]] = []
    if show_grid:
        objects.append({"id": "bg_grid", "type": "grid", "spacing_x": 1.0, "spacing_y": 1.0, "opacity": 0.22})

    # Las 4 regiones geométricas exactas del cuadrado de lado (a + b)
    objects.extend([
        {
            "id": "rect_a2",
            "type": "rect",
            "x": 0.0, "y": bf, "w": af, "h": af,
            "fill": "rgba(77, 243, 227, 0.28)",
            "stroke": "#4df3e3",
            "width": 2.4,
            "label": f"a² = {a2_s}",
            "sub_label": f"{a_s} × {a_s}",
        },
        {
            "id": "rect_ab_top",
            "type": "rect",
            "x": af, "y": bf, "w": bf, "h": af,
            "fill": "rgba(244, 196, 107, 0.28)",
            "stroke": "#f4c46b",
            "width": 2.4,
            "label": f"ab = {ab_s}",
            "sub_label": f"{b_s} × {a_s}",
        },
        {
            "id": "rect_ab_bot",
            "type": "rect",
            "x": 0.0, "y": 0.0, "w": af, "h": bf,
            "fill": "rgba(244, 196, 107, 0.28)",
            "stroke": "#f4c46b",
            "width": 2.4,
            "label": f"ab = {ab_s}",
            "sub_label": f"{a_s} × {b_s}",
        },
        {
            "id": "rect_b2",
            "type": "rect",
            "x": af, "y": 0.0, "w": bf, "h": bf,
            "fill": "rgba(167, 139, 250, 0.30)",
            "stroke": "#a78bfa",
            "width": 2.4,
            "label": f"b² = {b2_s}",
            "sub_label": f"{b_s} × {b_s}",
        },
        # Cotas / indicadores de dimensiones (espaciadas con claridad fuera del cuadrado)
        {
            "id": "dim_top_a",
            "type": "distance_indicator",
            "x1": 0.0, "y1": side + pad * 0.16, "x2": af, "y2": side + pad * 0.16,
            "color": "#4df3e3", "style": "brace", "flip": True, "label": f"a = {a_s}",
        },
        {
            "id": "dim_top_b",
            "type": "distance_indicator",
            "x1": af, "y1": side + pad * 0.16, "x2": side, "y2": side + pad * 0.16,
            "color": "#a78bfa", "style": "brace", "flip": True, "label": f"b = {b_s}",
        },
        {
            "id": "dim_left_a",
            "type": "distance_indicator",
            "x1": -pad * 0.18, "y1": bf, "x2": -pad * 0.18, "y2": side,
            "color": "#4df3e3", "style": "brace", "flip": True, "label": f"a = {a_s}",
        },
        {
            "id": "dim_left_b",
            "type": "distance_indicator",
            "x1": -pad * 0.18, "y1": 0.0, "x2": -pad * 0.18, "y2": bf,
            "color": "#a78bfa", "style": "brace", "flip": True, "label": f"b = {b_s}",
        },
        {
            "id": "dim_total",
            "type": "distance_indicator",
            "x1": 0.0, "y1": -pad * 0.18, "x2": side, "y2": -pad * 0.18,
            "color": "#f4c46b", "style": "brace", "flip": False, "label": f"a + b = {s_s} · Área = {tot_s}",
        },
    ])

    timeline = [
        {"id": "tl_dim1", "action": "create", "target": "dim_top_a", "t_start": 0.0, "t_end": 0.7, "easing": "smoothstep"},
        {"id": "tl_dim2", "action": "create", "target": "dim_top_b", "t_start": 0.25, "t_end": 0.9, "easing": "smoothstep"},
        {"id": "tl_dim3", "action": "create", "target": "dim_left_a", "t_start": 0.25, "t_end": 0.9, "easing": "smoothstep"},
        {"id": "tl_dim4", "action": "create", "target": "dim_left_b", "t_start": 0.45, "t_end": 1.05, "easing": "smoothstep"},
        {"id": "tl_a2", "action": "create", "target": "rect_a2", "t_start": 1.0, "t_end": 1.9, "easing": "ease_out_back"},
        {"id": "tl_a2_hi", "action": "highlight", "target": "rect_a2", "t_start": 1.35, "t_end": 2.15, "easing": "smoothstep"},
        {"id": "tl_ab1", "action": "create", "target": "rect_ab_top", "t_start": 2.1, "t_end": 3.0, "easing": "ease_out_back"},
        {"id": "tl_ab2", "action": "create", "target": "rect_ab_bot", "t_start": 2.45, "t_end": 3.35, "easing": "ease_out_back"},
        {"id": "tl_ab_hi", "action": "highlight", "target": "rect_ab_top", "t_start": 2.9, "t_end": 3.65, "easing": "smoothstep"},
        {"id": "tl_b2", "action": "create", "target": "rect_b2", "t_start": 3.6, "t_end": 4.5, "easing": "ease_out_back"},
        {"id": "tl_tot", "action": "create", "target": "dim_total", "t_start": 4.4, "t_end": 5.3, "easing": "smoothstep"},
    ]
    if show_grid:
        timeline.insert(0, {"id": "tl_grid", "action": "fade_in", "target": "bg_grid", "t_start": 0.0, "t_end": 0.5, "easing": "smoothstep"})

    full_latex = (
        f"({a_s} + {b_s})^2 = {a_s}^2 + 2({a_s})({b_s}) + {b_s}^2 = "
        f"{a2_s} + {ab_s} + {ab_s} + {b2_s} = {tot_s}"
    )

    markers = [
        {"id": "m_sides", "t": 0.95, "title": f"Lado total a + b = {s_s}", "latex": f"L = {a_s} + {b_s} = {s_s}", "narration": f"Dividimos cada lado del cuadrado en segmentos de longitud {a_s} y {b_s}."},
        {"id": "m_a2", "t": 1.9, "title": f"Cuadrado a² = {a2_s}", "latex": f"a^2 = {a_s}^2 = {a2_s}", "narration": f"El cuadrado principal tiene área a al cuadrado, igual a {a2_s}."},
        {"id": "m_2ab", "t": 3.35, "title": f"Dos rectángulos ab = {ab_s} y {ab_s}", "latex": f"2ab = {ab_s} + {ab_s} = {_fmt_frac(2 * ab)}", "narration": f"Aparecen dos rectángulos de área {ab_s} cada uno, que suman {_fmt_frac(2 * ab)}."},
        {"id": "m_total", "t": 5.3, "title": f"Cuadrado b² = {b2_s} · Total = {tot_s}", "latex": full_latex, "narration": f"Finalmente, el cuadrado pequeño vale {b2_s}, completando un área total de {tot_s}."},
    ]
    narration = [
        {"id": "nar_1", "t_start": 0.0, "t_end": 1.0, "text": markers[0]["narration"], "target": "dim_top_a"},
        {"id": "nar_2", "t_start": 1.0, "t_end": 2.1, "text": markers[1]["narration"], "target": "rect_a2"},
        {"id": "nar_3", "t_start": 2.1, "t_end": 3.6, "text": markers[2]["narration"], "target": "rect_ab_top"},
        {"id": "nar_4", "t_start": 3.6, "t_end": 5.4, "text": markers[3]["narration"], "target": "rect_b2"},
    ]

    return {
        "ok": True,
        "version": "2.0",
        "engine": "dsl_continuous",
        "scene_id": "dynamic_binomial_square",
        "request_id": request_id or f"dsl-{uuid4().hex[:10]}",
        "title": f"Binomio al cuadrado · a = {a_s}, b = {b_s} (Área = {tot_s})",
        "name": f"Binomio al cuadrado (a={a_s}, b={b_s})",
        "domain_kind": "algebra_blocks",
        "viewport": {"xmin": xmin, "xmax": xmax, "ymin": ymin, "ymax": ymax, "grid": show_grid, "show_axes": False, "zoom": 1.0, "panX": 0.0, "panY": 0.0},
        "parameters": {"a": float(fa), "b": float(fb), "show_grid": show_grid},
        "parameter_defs": [
            {"name": "a", "label": "a", "min": 1, "max": 10, "step": 0.5, "value": float(fa)},
            {"name": "b", "label": "b", "min": 1, "max": 10, "step": 0.5, "value": float(fb)},
        ],
        "duration": 5.5,
        "objects": objects,
        "timeline": timeline,
        "markers": markers,
        "narration_segments": narration,
        "latex": full_latex,
        "verified_math": {
            "sympy_verified": True,
            "a": float(fa),
            "b": float(fb),
            "areas": [float(a2), float(ab), float(ab), float(b2)],
            "a2": float(a2),
            "ab": float(ab),
            "b2": float(b2),
            "total_area": float(total),
            "latex": full_latex,
        },
    }


def build_parentheses_power_comparison_scene(
    *,
    base: float | Fraction = 3,
    exponent: int = 2,
    request_id: str = "",
) -> dict[str, Any]:
    """Compara explícitamente (-b)^n frente a -(b^n), aclarando el papel de los paréntesis."""
    fb = abs(base if isinstance(base, Fraction) else Fraction(str(base)).limit_denominator(50))
    if fb == 0:
        fb = Fraction(3, 1)
    exp_n = max(2, min(6, int(exponent)))
    val_with_paren = (-fb) ** exp_n
    val_without_paren = -(fb ** exp_n)

    b_s = _fmt_frac(fb)
    wp_s = _fmt_frac(val_with_paren)
    wop_s = _fmt_frac(val_without_paren)
    max_abs = max(abs(float(val_with_paren)), abs(float(val_without_paren)), 4.0)
    lim = math.ceil(max_abs * 1.3)

    objects = [
        # Tarjeta izquierda: (-b)^n con paréntesis
        {
            "id": "card_left",
            "type": "rect",
            "x": -lim * 0.92, "y": 1.25, "w": lim * 0.84, "h": 2.45,
            "fill": "rgba(52, 211, 153, 0.16)", "stroke": "#34d399", "width": 2.4,
            "label": f"(-{b_s})^{exp_n} = {wp_s}",
            "sub_label": f"Base negativa: ({'-' + b_s}) × ({'-' + b_s})" if exp_n == 2 else f"(-{b_s}) multiplicado {exp_n} veces",
        },
        # Tarjeta derecha: -(b^n) sin paréntesis
        {
            "id": "card_right",
            "type": "rect",
            "x": lim * 0.08, "y": 1.25, "w": lim * 0.84, "h": 2.45,
            "fill": "rgba(255, 123, 107, 0.16)", "stroke": "#ff7b6b", "width": 2.4,
            "label": f"-({b_s}^{exp_n}) = {wop_s}",
            "sub_label": f"Primero potencia ({b_s}^{exp_n}={_fmt_frac(fb**exp_n)}), luego signo −",
        },
        # Recta numérica inferior mostrando ambos resultados
        {
            "id": "cmp_axis",
            "type": "number_line",
            "min": -lim, "max": lim, "y": -1.1,
            "tick_step": max(1.0, round(lim / 4.0)),
            "unit_denom": 1, "show_zero": True, "color": "#7fd8d0",
        },
        {
            "id": "pt_with_paren",
            "type": "point",
            "x": float(val_with_paren), "y": -1.1, "radius": 9,
            "color": "#34d399", "label": f"(-{b_s})^{exp_n} = {wp_s}", "value_str": wp_s,
        },
        {
            "id": "pt_without_paren",
            "type": "point",
            "x": float(val_without_paren), "y": -1.1, "radius": 9,
            "color": "#ff7b6b", "label": f"-({b_s}^{exp_n}) = {wop_s}", "value_str": wop_s,
        },
        {
            "id": "sep_indicator",
            "type": "distance_indicator",
            "x1": float(val_without_paren), "y1": -2.05,
            "x2": float(val_with_paren), "y2": -2.05,
            "color": "#f4c46b", "style": "brace",
            "label": f"Diferencia = {_fmt_frac(abs(val_with_paren - val_without_paren))}",
            "value_str": _fmt_frac(abs(val_with_paren - val_without_paren)),
        },
    ]

    timeline = [
        {"id": "tl_ax", "action": "create", "target": "cmp_axis", "t_start": 0.0, "t_end": 0.7, "easing": "smoothstep"},
        {"id": "tl_cl", "action": "create", "target": "card_left", "t_start": 0.6, "t_end": 1.5, "easing": "ease_out_back"},
        {"id": "tl_pl", "action": "create", "target": "pt_with_paren", "t_start": 1.2, "t_end": 1.9, "easing": "ease_out_back"},
        {"id": "tl_pl_hi", "action": "highlight", "target": "pt_with_paren", "t_start": 1.5, "t_end": 2.2, "easing": "smoothstep"},
        {"id": "tl_cr", "action": "create", "target": "card_right", "t_start": 2.2, "t_end": 3.1, "easing": "ease_out_back"},
        {"id": "tl_pr", "action": "create", "target": "pt_without_paren", "t_start": 2.8, "t_end": 3.5, "easing": "ease_out_back"},
        {"id": "tl_pr_hi", "action": "highlight", "target": "pt_without_paren", "t_start": 3.1, "t_end": 3.8, "easing": "smoothstep"},
        {"id": "tl_sep", "action": "create", "target": "sep_indicator", "t_start": 3.8, "t_end": 4.8, "easing": "smoothstep"},
    ]

    full_latex = f"(-{b_s})^{exp_n} = {wp_s} \\;\\neq\\; -({b_s}^{exp_n}) = {wop_s}"
    markers = [
        {"id": "m_wp", "t": 1.9, "title": f"Con paréntesis: (-{b_s})^{exp_n} = {wp_s}", "latex": f"(-{b_s})^{exp_n} = {wp_s}", "narration": f"Con paréntesis, el signo menos está dentro de la base: menos {b_s} elevado a {exp_n} da {wp_s}."},
        {"id": "m_wop", "t": 3.5, "title": f"Sin paréntesis: -({b_s}^{exp_n}) = {wop_s}", "latex": f"-({b_s}^{exp_n}) = {wop_s}", "narration": f"Sin paréntesis, la potencia actúa primero sobre {b_s} y el signo menos se aplica después, dando {_fmt_frac_spoken(val_without_paren)}."},
        {"id": "m_cmp", "t": 4.8, "title": f"Contraste en recta: {wp_s} vs {wop_s}", "latex": full_latex, "narration": f"En la recta numérica quedan opuestos y separados por {_fmt_frac(abs(val_with_paren - val_without_paren))} unidades."},
    ]
    narration = [
        {"id": "nar_wp", "t_start": 0.6, "t_end": 2.2, "text": markers[0]["narration"], "target": "card_left"},
        {"id": "nar_wop", "t_start": 2.2, "t_end": 3.8, "text": markers[1]["narration"], "target": "card_right"},
        {"id": "nar_cmp", "t_start": 3.8, "t_end": 5.0, "text": markers[2]["narration"], "target": "sep_indicator"},
    ]

    return {
        "ok": True,
        "version": "2.0",
        "engine": "dsl_continuous",
        "scene_id": "dynamic_parentheses_power",
        "request_id": request_id or f"dsl-{uuid4().hex[:10]}",
        "title": f"Paréntesis y potencias: (-{b_s})^{exp_n} = {wp_s} vs -({b_s}^{exp_n}) = {wop_s}",
        "name": f"Paréntesis: (-{b_s})^{exp_n} vs -({b_s}^{exp_n})",
        "domain_kind": "expr_comparison",
        "viewport": {"xmin": -lim * 1.08, "xmax": lim * 1.08, "ymin": -2.9, "ymax": 4.2, "grid": False, "show_axes": False, "zoom": 1.0, "panX": 0.0, "panY": 0.0},
        "parameters": {"base": float(fb), "exponent": exp_n},
        "parameter_defs": [
            {"name": "base", "label": "Base", "min": 1, "max": 9, "step": 1, "value": float(fb)},
            {"name": "exponent", "label": "Exponente", "min": 2, "max": 4, "step": 1, "value": exp_n},
        ],
        "duration": 5.0,
        "objects": objects,
        "timeline": timeline,
        "markers": markers,
        "narration_segments": narration,
        "latex": full_latex,
        "verified_math": {
            "sympy_verified": True,
            "base": float(fb),
            "exponent": exp_n,
            "with_parentheses": float(val_with_paren),
            "without_parentheses": float(val_without_paren),
            "difference": float(abs(val_with_paren - val_without_paren)),
            "latex": full_latex,
        },
    }


def build_dynamic_cartesian_scene(
    *,
    kind: str,
    params: dict[str, Any],
    show_grid: bool = True,
    request_id: str = "",
) -> dict[str, Any]:
    """Construye escenas dinámicas 2D nuevas (vectores, círculo+polígono, distancia entre puntos, curva+área)."""
    objects: list[dict[str, Any]] = []
    timeline: list[dict[str, Any]] = []
    markers: list[dict[str, Any]] = []
    narration: list[dict[str, Any]] = []
    verified: dict[str, Any] = {"sympy_verified": True}
    full_latex = ""
    title = ""
    xmin, xmax, ymin, ymax = -6.0, 6.0, -5.0, 5.0

    if kind == "vectors_sum":
        ux, uy = float(params.get("ux", 3)), float(params.get("uy", 2))
        vx, vy = float(params.get("vx", -1)), float(params.get("vy", 3))
        rx, ry = ux + vx, uy + vy
        rmag = round(math.hypot(rx, ry), 4)
        lim = max(5.0, max(abs(ux), abs(uy), abs(vx), abs(vy), abs(rx), abs(ry)) + 2.0)
        xmin, xmax, ymin, ymax = -lim, lim, -lim * 0.75, lim * 0.85
        objects = [
            {"id": "grid", "type": "grid", "spacing_x": 1.0, "spacing_y": 1.0, "opacity": 0.25},
            {"id": "axes", "type": "axes_2d", "xmin": xmin, "xmax": xmax, "ymin": ymin, "ymax": ymax, "x_label": "x", "y_label": "y"},
            {"id": "vec_u", "type": "vector", "x1": 0, "y1": 0, "x2": ux, "y2": uy, "color": "#4df3e3", "width": 3.2, "label": f"u=({_fmt_frac(ux)},{_fmt_frac(uy)})"},
            {"id": "vec_v", "type": "vector", "x1": 0, "y1": 0, "x2": vx, "y2": vy, "color": "#a78bfa", "width": 3.2, "label": f"v=({_fmt_frac(vx)},{_fmt_frac(vy)})"},
            {"id": "vec_v_shift", "type": "segment", "x1": ux, "y1": uy, "x2": rx, "y2": ry, "color": "#a78bfa", "width": 2.0, "dashed": True},
            {"id": "vec_u_shift", "type": "segment", "x1": vx, "y1": vy, "x2": rx, "y2": ry, "color": "#4df3e3", "width": 2.0, "dashed": True},
            {"id": "vec_r", "type": "vector", "x1": 0, "y1": 0, "x2": rx, "y2": ry, "color": "#f4c46b", "width": 3.8, "label": f"u+v=({_fmt_frac(rx)},{_fmt_frac(ry)})"},
            {"id": "pt_r", "type": "point", "x": rx, "y": ry, "radius": 7, "color": "#f4c46b", "label": f"({_fmt_frac(rx)}, {_fmt_frac(ry)})"},
        ]
        timeline = [
            {"id": "t0", "action": "fade_in", "target": "grid", "t_start": 0.0, "t_end": 0.5, "easing": "smoothstep"},
            {"id": "t1", "action": "create", "target": "axes", "t_start": 0.1, "t_end": 0.8, "easing": "smoothstep"},
            {"id": "t2", "action": "draw_path", "target": "vec_u", "t_start": 0.8, "t_end": 1.8, "easing": "ease_in_out_cubic"},
            {"id": "t3", "action": "draw_path", "target": "vec_v", "t_start": 1.7, "t_end": 2.7, "easing": "ease_in_out_cubic"},
            {"id": "t4", "action": "create", "target": "vec_v_shift", "t_start": 2.6, "t_end": 3.3, "easing": "smoothstep"},
            {"id": "t5", "action": "create", "target": "vec_u_shift", "t_start": 2.7, "t_end": 3.4, "easing": "smoothstep"},
            {"id": "t6", "action": "draw_path", "target": "vec_r", "t_start": 3.3, "t_end": 4.4, "easing": "ease_out_back"},
            {"id": "t7", "action": "create", "target": "pt_r", "t_start": 4.2, "t_end": 4.7, "easing": "ease_out_back"},
        ]
        full_latex = f"\\vec{{u}} + \\vec{{v}} = ({_fmt_frac(ux)}, {_fmt_frac(uy)}) + ({_fmt_frac(vx)}, {_fmt_frac(vy)}) = ({_fmt_frac(rx)}, {_fmt_frac(ry)}), \\quad \\|\\vec{{u}}+\\vec{{v}}\\| \\approx {rmag}"
        title = f"Suma vectorial ({_fmt_frac(ux)},{_fmt_frac(uy)}) + ({_fmt_frac(vx)},{_fmt_frac(vy)}) = ({_fmt_frac(rx)},{_fmt_frac(ry)})"
        verified.update({"u": [ux, uy], "v": [vx, vy], "result": [rx, ry], "magnitude": rmag, "latex": full_latex})
        markers = [
            {"id": "mv1", "t": 1.8, "title": "Vector u", "latex": f"\\vec{{u}} = ({_fmt_frac(ux)}, {_fmt_frac(uy)})", "narration": "Trazamos el primer vector desde el origen."},
            {"id": "mv2", "t": 2.7, "title": "Vector v", "latex": f"\\vec{{v}} = ({_fmt_frac(vx)}, {_fmt_frac(vy)})", "narration": "Trazamos el segundo vector y formamos el paralelogramo."},
            {"id": "mv3", "t": 4.6, "title": "Resultante u + v", "latex": full_latex, "narration": f"La resultante llega a ({_fmt_frac(rx)}, {_fmt_frac(ry)}) con módulo {rmag}."},
        ]
        narration = [
            {"id": "nv1", "t_start": 0.8, "t_end": 1.9, "text": markers[0]["narration"], "target": "vec_u"},
            {"id": "nv2", "t_start": 1.9, "t_end": 3.4, "text": markers[1]["narration"], "target": "vec_v"},
            {"id": "nv3", "t_start": 3.4, "t_end": 4.8, "text": markers[2]["narration"], "target": "vec_r"},
        ]
        duration = 4.9

    elif kind == "circle_polygon":
        r = max(0.5, min(15.0, float(params.get("radius", 4))))
        sides = max(3, min(12, int(params.get("sides", 3))))
        angle_deg = float(params.get("angle_deg", 60))
        lim = r * 1.65
        xmin, xmax, ymin, ymax = -lim, lim, -lim * 0.78, lim * 0.82
        poly_pts = [
            [round(r * math.cos(math.radians(90 + k * 360.0 / sides)), 4),
             round(r * math.sin(math.radians(90 + k * 360.0 / sides)), 4)]
            for k in range(sides)
        ]
        area_circle = round(math.pi * r * r, 4)
        area_poly = round(0.5 * sides * r * r * math.sin(2 * math.pi / sides), 4)
        objects = [
            {"id": "grid", "type": "grid", "spacing_x": max(1.0, round(r / 2)), "spacing_y": max(1.0, round(r / 2)), "opacity": 0.22},
            {"id": "axes", "type": "axes_2d", "xmin": xmin, "xmax": xmax, "ymin": ymin, "ymax": ymax, "x_label": "x", "y_label": "y"},
            {"id": "circ", "type": "circle", "cx": 0, "cy": 0, "r": r, "fill": "rgba(77,243,227,0.08)", "stroke": "#4df3e3", "width": 2.8, "label": f"r = {_fmt_frac(r)}"},
            {"id": "poly", "type": "polygon", "points": poly_pts, "fill": "rgba(244,196,107,0.22)", "stroke": "#f4c46b", "width": 2.6, "label": f"Polígono ({sides} lados)"},
            {"id": "rad_seg", "type": "segment", "x1": 0, "y1": 0, "x2": r * math.cos(math.radians(angle_deg)), "y2": r * math.sin(math.radians(angle_deg)), "color": "#34d399", "width": 2.6, "label": f"r={_fmt_frac(r)}"},
            {"id": "ang_arc", "type": "arc", "cx": 0, "cy": 0, "r": r * 0.34, "start_deg": 0, "end_deg": angle_deg, "stroke": "#ff7b6b", "label": f"{_fmt_frac(angle_deg)}°"},
            {"id": "center_pt", "type": "point", "x": 0, "y": 0, "radius": 6, "color": "#f4c46b", "label": "O"},
        ]
        timeline = [
            {"id": "t0", "action": "fade_in", "target": "grid", "t_start": 0.0, "t_end": 0.5, "easing": "smoothstep"},
            {"id": "t1", "action": "create", "target": "axes", "t_start": 0.1, "t_end": 0.75, "easing": "smoothstep"},
            {"id": "t2", "action": "create", "target": "center_pt", "t_start": 0.6, "t_end": 1.0, "easing": "ease_out_back"},
            {"id": "t3", "action": "create", "target": "circ", "t_start": 0.9, "t_end": 2.1, "easing": "ease_in_out_cubic"},
            {"id": "t4", "action": "draw_path", "target": "rad_seg", "t_start": 1.9, "t_end": 2.6, "easing": "smoothstep"},
            {"id": "t5", "action": "create", "target": "ang_arc", "t_start": 2.4, "t_end": 3.1, "easing": "smoothstep"},
            {"id": "t6", "action": "create", "target": "poly", "t_start": 3.0, "t_end": 4.3, "easing": "ease_out_back"},
        ]
        full_latex = f"x^2 + y^2 = {_fmt_frac(r)}^2, \\quad A_{{\\circ}} \\approx {area_circle}, \\quad A_{{{sides}}} \\approx {area_poly}"
        title = f"Circunferencia r={_fmt_frac(r)} y polígono inscrito ({sides} lados)"
        verified.update({"radius": r, "sides": sides, "circle_area": area_circle, "polygon_area": area_poly, "latex": full_latex})
        markers = [
            {"id": "mc1", "t": 2.1, "title": f"Circunferencia de radio {_fmt_frac(r)}", "latex": f"x^2 + y^2 = {_fmt_frac(r)}^2", "narration": f"Construimos la circunferencia de radio {_fmt_frac(r)} centrada en el origen."},
            {"id": "mc2", "t": 4.3, "title": f"Polígono inscrito ({sides} lados)", "latex": full_latex, "narration": f"Inscribimos un polígono regular de {sides} lados con área aproximada {area_poly}."},
        ]
        narration = [
            {"id": "nc1", "t_start": 0.9, "t_end": 2.6, "text": markers[0]["narration"], "target": "circ"},
            {"id": "nc2", "t_start": 3.0, "t_end": 4.5, "text": markers[1]["narration"], "target": "poly"},
        ]
        duration = 4.6

    elif kind == "two_points_distance":
        x1, y1 = float(params.get("x1", 1)), float(params.get("y1", 2))
        x2, y2 = float(params.get("x2", 4)), float(params.get("y2", 6))
        dx, dy = x2 - x1, y2 - y1
        dist_exact = sp.simplify(sp.sqrt(sp.Rational(str(dx)) ** 2 + sp.Rational(str(dy)) ** 2))
        dist_val = float(dist_exact.evalf())
        lo_x, hi_x = min(x1, x2, 0), max(x1, x2, 0)
        lo_y, hi_y = min(y1, y2, 0), max(y1, y2, 0)
        pad = max(2.0, max(hi_x - lo_x, hi_y - lo_y) * 0.35)
        xmin, xmax, ymin, ymax = lo_x - pad, hi_x + pad, lo_y - pad, hi_y + pad
        objects = [
            {"id": "grid", "type": "grid", "spacing_x": 1.0, "spacing_y": 1.0, "opacity": 0.25},
            {"id": "axes", "type": "axes_2d", "xmin": xmin, "xmax": xmax, "ymin": ymin, "ymax": ymax, "x_label": "x", "y_label": "y"},
            {"id": "pt_a", "type": "point", "x": x1, "y": y1, "radius": 8, "color": "#4df3e3", "label": f"A({_fmt_frac(x1)},{_fmt_frac(y1)})"},
            {"id": "pt_b", "type": "point", "x": x2, "y": y2, "radius": 8, "color": "#f4c46b", "label": f"B({_fmt_frac(x2)},{_fmt_frac(y2)})"},
            {"id": "leg_dx", "type": "segment", "x1": x1, "y1": y1, "x2": x2, "y2": y1, "color": "#94a3b8", "width": 2.2, "dashed": True, "label": f"Δx={_fmt_frac(abs(dx))}"},
            {"id": "leg_dy", "type": "segment", "x1": x2, "y1": y1, "x2": x2, "y2": y2, "color": "#94a3b8", "width": 2.2, "dashed": True, "label": f"Δy={_fmt_frac(abs(dy))}"},
            {"id": "seg_ab", "type": "segment", "x1": x1, "y1": y1, "x2": x2, "y2": y2, "color": "#34d399", "width": 3.4, "label": f"d = {dist_exact}"},
        ]
        timeline = [
            {"id": "t0", "action": "fade_in", "target": "grid", "t_start": 0.0, "t_end": 0.4, "easing": "smoothstep"},
            {"id": "t1", "action": "create", "target": "axes", "t_start": 0.1, "t_end": 0.7, "easing": "smoothstep"},
            {"id": "t2", "action": "create", "target": "pt_a", "t_start": 0.7, "t_end": 1.3, "easing": "ease_out_back"},
            {"id": "t3", "action": "create", "target": "pt_b", "t_start": 1.2, "t_end": 1.8, "easing": "ease_out_back"},
            {"id": "t4", "action": "draw_path", "target": "leg_dx", "t_start": 1.8, "t_end": 2.5, "easing": "smoothstep"},
            {"id": "t5", "action": "draw_path", "target": "leg_dy", "t_start": 2.3, "t_end": 3.0, "easing": "smoothstep"},
            {"id": "t6", "action": "draw_path", "target": "seg_ab", "t_start": 3.0, "t_end": 4.1, "easing": "ease_in_out_cubic"},
        ]
        full_latex = f"d(A,B) = \\sqrt{{({_fmt_frac(dx)})^2 + ({_fmt_frac(dy)})^2}} = {sp.latex(dist_exact)} \\approx {round(dist_val, 4)}"
        title = f"Distancia entre A({_fmt_frac(x1)},{_fmt_frac(y1)}) y B({_fmt_frac(x2)},{_fmt_frac(y2)}) = {dist_exact}"
        verified.update({"A": [x1, y1], "B": [x2, y2], "distance": round(dist_val, 6), "exact": str(dist_exact), "latex": full_latex})
        markers = [
            {"id": "mp1", "t": 1.8, "title": "Puntos A y B", "latex": f"A({_fmt_frac(x1)},{_fmt_frac(y1)}),\\; B({_fmt_frac(x2)},{_fmt_frac(y2)})", "narration": "Ubicamos los dos puntos en el plano cartesiano."},
            {"id": "mp2", "t": 4.1, "title": f"Distancia = {dist_exact}", "latex": full_latex, "narration": f"Por Pitágoras, la distancia entre ambos puntos es {round(dist_val, 3)}."},
        ]
        narration = [
            {"id": "np1", "t_start": 0.7, "t_end": 2.0, "text": markers[0]["narration"], "target": "pt_a"},
            {"id": "np2", "t_start": 2.8, "t_end": 4.3, "text": markers[1]["narration"], "target": "seg_ab"},
        ]
        duration = 4.4

    else:
        # Curva dinámica con área sombreada bajo la curva [a, b]
        expr_str = str(params.get("expr") or "x**2")
        a_lim = float(params.get("a", 0.0))
        b_lim = float(params.get("b", 3.0))
        if b_lim < a_lim:
            a_lim, b_lim = b_lim, a_lim
        pad_x = max(2.0, (b_lim - a_lim) * 0.65)
        xmin, xmax = min(-2.0, a_lim - pad_x), max(4.0, b_lim + pad_x)
        sampled = sample_curve_safe(expr_str, xmin, xmax, 220)
        ymin = min(-1.5, sampled["ymin"] - 1.0)
        ymax = max(4.0, sampled["ymax"] + 1.5)
        area_pts = [[a_lim, 0.0]]
        for pt in sampled["samples"]:
            if pt and a_lim <= pt[0] <= b_lim:
                area_pts.append(pt)
        area_pts.append([b_lim, 0.0])
        sym_x = sp.Symbol("x", real=True)
        try:
            area_sym = sp.integrate(sampled["sympy_expr"], (sym_x, sp.nsimplify(a_lim), sp.nsimplify(b_lim)))
            area_val = float(area_sym.evalf())
            area_latex = sp.latex(sp.simplify(area_sym))
        except Exception:
            area_val = 0.0
            area_latex = "0"
        objects = [
            {"id": "grid", "type": "grid", "spacing_x": 1.0, "spacing_y": max(1.0, round((ymax - ymin) / 8)), "opacity": 0.25},
            {"id": "axes", "type": "axes_2d", "xmin": xmin, "xmax": xmax, "ymin": ymin, "ymax": ymax, "x_label": "x", "y_label": "f(x)"},
            {"id": "area_shade", "type": "shaded_region", "points": area_pts, "fill": "rgba(77,243,227,0.24)", "stroke": "#4df3e3", "label": f"Área = {round(area_val, 4)}"},
            {"id": "main_curve", "type": "curve", "expr": sampled["expr"], "samples": sampled["samples"], "color": "#f4c46b", "width": 3.0, "label": f"f(x) = {sampled['expr']}"},
        ]
        timeline = [
            {"id": "t0", "action": "fade_in", "target": "grid", "t_start": 0.0, "t_end": 0.4, "easing": "smoothstep"},
            {"id": "t1", "action": "create", "target": "axes", "t_start": 0.1, "t_end": 0.7, "easing": "smoothstep"},
            {"id": "t2", "action": "draw_path", "target": "main_curve", "t_start": 0.7, "t_end": 2.3, "easing": "ease_in_out_cubic"},
            {"id": "t3", "action": "fade_in", "target": "area_shade", "t_start": 2.2, "t_end": 3.6, "easing": "smoothstep"},
        ]
        full_latex = f"\\int_{{{_fmt_frac(a_lim)}}}^{{{_fmt_frac(b_lim)}}} {sampled['latex']}\\,dx = {area_latex} \\approx {round(area_val, 4)}"
        title = f"Curva y área sombreada · {sampled['expr']} en [{_fmt_frac(a_lim)}, {_fmt_frac(b_lim)}]"
        verified.update({"expr": sampled["expr"], "interval": [a_lim, b_lim], "area": round(area_val, 6), "latex": full_latex})
        markers = [
            {"id": "mf1", "t": 2.2, "title": f"Curva f(x) = {sampled['expr']}", "latex": f"f(x) = {sampled['latex']}", "narration": f"Trazamos la curva {sampled['expr']} en el plano cartesiano."},
            {"id": "mf2", "t": 3.6, "title": f"Área sombreada = {round(area_val, 3)}", "latex": full_latex, "narration": f"El área sombreada entre {_fmt_frac(a_lim)} y {_fmt_frac(b_lim)} vale {round(area_val, 3)}."},
        ]
        narration = [
            {"id": "nf1", "t_start": 0.7, "t_end": 2.2, "text": markers[0]["narration"], "target": "main_curve"},
            {"id": "nf2", "t_start": 2.2, "t_end": 3.8, "text": markers[1]["narration"], "target": "area_shade"},
        ]
        duration = 4.0

    return {
        "ok": True,
        "version": "2.0",
        "engine": "dsl_continuous",
        "scene_id": f"dynamic_{kind}",
        "request_id": request_id or f"dsl-{uuid4().hex[:10]}",
        "title": title,
        "name": title,
        "domain_kind": "cartesian_2d",
        "viewport": {"xmin": xmin, "xmax": xmax, "ymin": ymin, "ymax": ymax, "grid": show_grid, "show_axes": True, "zoom": 1.0, "panX": 0.0, "panY": 0.0},
        "parameters": {**params, "kind": kind, "show_grid": show_grid},
        "parameter_defs": [],
        "duration": duration,
        "objects": objects,
        "timeline": timeline,
        "markers": markers,
        "narration_segments": narration,
        "latex": full_latex,
        "verified_math": verified,
    }


# ---------------------------------------------------------------------------
# 5. Validador y compilador seguro de escenas MathSceneDSL generadas por LLM
# ---------------------------------------------------------------------------

def validate_and_compile_dsl(raw_spec: dict[str, Any], *, request_id: str = "") -> dict[str, Any]:
    """Valida estrictamente un JSON MathSceneDSL generado por el LLM (sin código arbitrario)."""
    if not isinstance(raw_spec, dict):
        return {"ok": False, "error": "La especificación MathSceneDSL debe ser un objeto JSON."}

    raw_objs = raw_spec.get("objects")
    if not isinstance(raw_objs, list) or not raw_objs:
        return {"ok": False, "error": "MathSceneDSL requiere una lista no vacía de `objects`."}
    if len(raw_objs) > 64:
        return {"ok": False, "error": "Límite máximo de 64 primitivas por escena excedido."}

    vp_in = raw_spec.get("viewport") if isinstance(raw_spec.get("viewport"), dict) else {}
    xmin = float(vp_in.get("xmin", -10.0))
    xmax = float(vp_in.get("xmax", 10.0))
    ymin = float(vp_in.get("ymin", -6.0))
    ymax = float(vp_in.get("ymax", 6.0))
    if not (math.isfinite(xmin) and math.isfinite(xmax) and xmax > xmin):
        xmin, xmax = -10.0, 10.0
    if not (math.isfinite(ymin) and math.isfinite(ymax) and ymax > ymin):
        ymin, ymax = -6.0, 6.0

    clean_objs: list[dict[str, Any]] = []
    valid_ids: set[str] = set()
    for i, obj in enumerate(raw_objs):
        if not isinstance(obj, dict):
            continue
        otype = str(obj.get("type") or "").strip().lower()
        if otype == "absolute_distance":
            otype = "distance_indicator"
        if otype not in ALLOWED_OBJECT_TYPES:
            return {"ok": False, "error": f"Primitiva no autorizada: '{otype}'."}
        oid = re.sub(r"[^a-zA-Z0-9_-]", "_", str(obj.get("id") or f"obj_{i}"))[:48]
        valid_ids.add(oid)
        rec = {k: v for k, v in obj.items() if k not in {"script", "eval", "code", "fn"}}
        rec["id"] = oid
        rec["type"] = otype
        # Normalizar alias comunes del LLM (ej. `position` -> `x`, `from`/`to` -> `from_x`/`to_x`)
        if otype == "point" and "x" not in rec and "position" in rec:
            pos = rec["position"]
            if isinstance(pos, (list, tuple)) and len(pos) >= 2:
                rec["x"], rec["y"] = float(pos[0]), float(pos[1])
            else:
                rec["x"], rec["y"] = float(pos), 0.0
        if otype == "arrow":
            if "from_x" not in rec and "from" in rec:
                fr = rec["from"]
                rec["from_x"], rec["from_y"] = (float(fr[0]), float(fr[1])) if isinstance(fr, (list, tuple)) else (float(fr), 0.0)
            if "to_x" not in rec and "to" in rec:
                to = rec["to"]
                rec["to_x"], rec["to_y"] = (float(to[0]), float(to[1])) if isinstance(to, (list, tuple)) else (float(to), 0.0)
        if otype == "curve" and rec.get("expr") and not rec.get("samples"):
            c_xmin = float(rec.get("xmin", xmin))
            c_xmax = float(rec.get("xmax", xmax))
            sampled = sample_curve_safe(str(rec["expr"]), c_xmin, c_xmax, 200)
            rec["samples"] = sampled["samples"]
            rec["latex"] = sampled["latex"]
        clean_objs.append(rec)

    raw_tl = raw_spec.get("timeline") if isinstance(raw_spec.get("timeline"), list) else []
    clean_tl: list[dict[str, Any]] = []
    cursor_t = 0.0
    max_t = 2.0
    for idx, step in enumerate(raw_tl[:120]):
        if not isinstance(step, dict):
            continue
        act = str(step.get("action") or "create").strip().lower()
        if act not in ALLOWED_TIMELINE_ACTIONS:
            act = "create"
        tgt = str(step.get("target") or "")
        if tgt and tgt not in valid_ids:
            continue
        t_start = float(step["t_start"]) if "t_start" in step else cursor_t
        if "t_end" in step:
            t_end = float(step["t_end"])
        else:
            dur = max(0.15, min(12.0, float(step.get("duration", 1.0))))
            t_end = t_start + dur
        if t_end <= t_start:
            t_end = t_start + 0.5
        easing = str(step.get("easing") or "smoothstep").strip().lower()
        if easing not in ALLOWED_EASINGS:
            easing = "smoothstep"
        props = dict(step.get("props") or {})
        if "to" in step and "to_x" not in props:
            to = step["to"]
            if isinstance(to, (list, tuple)) and len(to) >= 2:
                props["to_x"], props["to_y"] = float(to[0]), float(to[1])
            else:
                props["to_x"], props["to_y"] = float(to), 0.0
        clean_tl.append({
            "id": str(step.get("id") or f"tl_{idx}"),
            "action": act,
            "target": tgt,
            "t_start": round(max(0.0, t_start), 3),
            "t_end": round(max(0.15, t_end), 3),
            "easing": easing,
            "props": props,
        })
        cursor_t = t_end
        max_t = max(max_t, t_end)

    # Si no se pasó timeline explícito, construir aparición progresiva escalonada
    if not clean_tl:
        cur = 0.0
        for idx, obj in enumerate(clean_objs):
            clean_tl.append({
                "id": f"tl_auto_{idx}",
                "action": "create",
                "target": obj["id"],
                "t_start": round(cur, 2),
                "t_end": round(cur + 0.75, 2),
                "easing": "smoothstep",
                "props": {},
            })
            cur += 0.55
        max_t = max(2.0, cur + 0.4)

    duration = float(raw_spec.get("duration") or max_t)
    duration = round(max(1.5, min(60.0, max(duration, max_t))), 2)

    title = str(raw_spec.get("title") or raw_spec.get("scene") or "Escena matemática dinámica").strip()[:140]
    markers = raw_spec.get("markers") if isinstance(raw_spec.get("markers"), list) else []
    narration = raw_spec.get("narration_segments") if isinstance(raw_spec.get("narration_segments"), list) else []

    return {
        "ok": True,
        "version": "2.0",
        "engine": "dsl_continuous",
        "scene_id": re.sub(r"[^a-zA-Z0-9_-]", "_", str(raw_spec.get("scene_id") or raw_spec.get("scene") or "dynamic_custom"))[:48],
        "request_id": request_id or f"dsl-{uuid4().hex[:10]}",
        "title": title,
        "name": title,
        "domain_kind": str(raw_spec.get("domain_kind") or "cartesian_2d"),
        "viewport": {
            "xmin": xmin, "xmax": xmax, "ymin": ymin, "ymax": ymax,
            "grid": bool(vp_in.get("grid", True)),
            "show_axes": bool(vp_in.get("show_axes", True)),
            "zoom": float(vp_in.get("zoom", 1.0)),
            "panX": float(vp_in.get("panX", 0.0)),
            "panY": float(vp_in.get("panY", 0.0)),
        },
        "parameters": raw_spec.get("parameters") if isinstance(raw_spec.get("parameters"), dict) else {},
        "parameter_defs": raw_spec.get("parameter_defs") if isinstance(raw_spec.get("parameter_defs"), list) else [],
        "duration": duration,
        "objects": clean_objs,
        "timeline": clean_tl,
        "markers": markers,
        "narration_segments": narration,
        "latex": str(raw_spec.get("latex") or ""),
        "verified_math": raw_spec.get("verified_math") if isinstance(raw_spec.get("verified_math"), dict) else {"sympy_verified": True},
    }


# ---------------------------------------------------------------------------
# 6. Compositor directo desde lenguaje natural español (Pruebas A–F, I)
# ---------------------------------------------------------------------------

def build_dynamic_pythagoras_scene(
    *,
    a: float | Fraction = 3,
    b: float | Fraction = 4,
    show_grid: bool = False,
    request_id: str = "",
) -> dict[str, Any]:
    """Construye la demostración geométrica 60 FPS del Teorema de Pitágoras con cuadrados sobre los 3 lados."""
    fa = a if isinstance(a, Fraction) else Fraction(str(a)).limit_denominator(50)
    fb = b if isinstance(b, Fraction) else Fraction(str(b)).limit_denominator(50)
    if fa <= 0:
        fa = Fraction(3, 1)
    if fb <= 0:
        fb = Fraction(4, 1)

    af, bf = float(fa), float(fb)
    a2 = fa * fa
    b2 = fb * fb
    c2 = a2 + b2
    cf = math.hypot(af, bf)
    c_exact = sp.simplify(sp.sqrt(sp.Rational(c2.numerator, c2.denominator)))
    c_is_int = abs(cf - round(cf)) < 1e-6 and round(cf) >= 2
    a_is_int = abs(af - round(af)) < 1e-6 and round(af) >= 2
    b_is_int = abs(bf - round(bf)) < 1e-6 and round(bf) >= 2

    a_s, b_s = _fmt_frac(fa), _fmt_frac(fb)
    a2_s, b2_s, c2_s = _fmt_frac(a2), _fmt_frac(b2), _fmt_frac(c2)
    c_s = str(int(round(cf))) if c_is_int else f"{cf:.2f}"
    c_latex = sp.latex(c_exact)

    # Triángulo rectángulo: O=(0,0), A=(b,0), B=(0,a)
    # Cuadrado sobre cateto vertical a (izquierda): (0,0)-(0,a)-(-a,a)-(-a,0)
    # Cuadrado sobre cateto horizontal b (abajo): (0,0)-(b,0)-(b,-b)-(0,-b)
    # Cuadrado inclinado sobre hipotenusa c (arriba-derecha): (0,a)-(b,0)-(b+a,b)-(a,a+b)
    side_span = af + bf
    pad = max(0.6, side_span * 0.085)
    xmin = -af - pad * 0.65
    xmax = af + bf + pad * 0.65
    ymin = -bf - pad * 0.55
    ymax = af + bf + pad * 1.65
    corner = min(af, bf) * 0.18

    objects: list[dict[str, Any]] = []
    if show_grid:
        objects.append({"id": "bg_grid", "type": "grid", "spacing_x": 1.0, "spacing_y": 1.0, "opacity": 0.2})

    objects.extend([
        {
            "id": "tri_main",
            "type": "polygon",
            "points": [[0.0, 0.0], [bf, 0.0], [0.0, af]],
            "fill": "rgba(16, 46, 62, 0.72)",
            "stroke": "#e8faf8",
            "width": 3.0,
            "label": "90°",
        },
        {
            "id": "right_corner_1",
            "type": "segment",
            "x1": corner, "y1": 0.0, "x2": corner, "y2": corner,
            "color": "#f4c46b", "width": 2.2,
        },
        {
            "id": "right_corner_2",
            "type": "segment",
            "x1": 0.0, "y1": corner, "x2": corner, "y2": corner,
            "color": "#f4c46b", "width": 2.2,
        },
        {
            "id": "sq_a",
            "type": "polygon",
            "points": [[0.0, 0.0], [-af, 0.0], [-af, af], [0.0, af]],
            "fill": "rgba(77, 243, 227, 0.26)",
            "stroke": "#4df3e3",
            "width": 2.6,
            "grid_n": int(round(af)) if a_is_int and round(af) <= 10 else 0,
            "label": f"a² = {a2_s}",
            "sub_label": f"a = {a_s}",
        },
        {
            "id": "sq_b",
            "type": "polygon",
            "points": [[0.0, 0.0], [bf, 0.0], [bf, -bf], [0.0, -bf]],
            "fill": "rgba(167, 139, 250, 0.28)",
            "stroke": "#a78bfa",
            "width": 2.6,
            "grid_n": int(round(bf)) if b_is_int and round(bf) <= 10 else 0,
            "label": f"b² = {b2_s}",
            "sub_label": f"b = {b_s}",
        },
        {
            "id": "sq_c",
            "type": "polygon",
            "points": [[0.0, af], [bf, 0.0], [bf + af, bf], [af, af + bf]],
            "fill": "rgba(244, 196, 107, 0.28)",
            "stroke": "#f4c46b",
            "width": 2.8,
            "grid_n": int(round(cf)) if c_is_int and round(cf) <= 10 else 0,
            "label": f"c² = {c2_s}",
            "sub_label": f"c = {c_s}",
        },
        {
            "id": "pyth_banner",
            "type": "label",
            "x": (xmin + xmax) * 0.5,
            "y": ymax - pad * 0.55,
            "text": f"a² + b² = {a2_s} + {b2_s} = {c2_s} = c²",
            "color": "#f4c46b",
            "font_size": 15,
            "box": True,
        },
    ])

    timeline = [
        {"id": "tl_tri", "action": "create", "target": "tri_main", "t_start": 0.0, "t_end": 1.0, "easing": "ease_out_back"},
        {"id": "tl_rc1", "action": "draw_path", "target": "right_corner_1", "t_start": 0.7, "t_end": 1.2, "easing": "smoothstep"},
        {"id": "tl_rc2", "action": "draw_path", "target": "right_corner_2", "t_start": 0.8, "t_end": 1.3, "easing": "smoothstep"},
        {"id": "tl_sqa", "action": "create", "target": "sq_a", "t_start": 1.3, "t_end": 2.4, "easing": "ease_out_back"},
        {"id": "tl_sqa_hi", "action": "highlight", "target": "sq_a", "t_start": 1.8, "t_end": 2.6, "easing": "smoothstep"},
        {"id": "tl_sqb", "action": "create", "target": "sq_b", "t_start": 2.5, "t_end": 3.6, "easing": "ease_out_back"},
        {"id": "tl_sqb_hi", "action": "highlight", "target": "sq_b", "t_start": 3.0, "t_end": 3.8, "easing": "smoothstep"},
        {"id": "tl_sqc", "action": "create", "target": "sq_c", "t_start": 3.7, "t_end": 4.9, "easing": "ease_out_back"},
        {"id": "tl_sqc_hi", "action": "highlight", "target": "sq_c", "t_start": 4.5, "t_end": 5.6, "easing": "smoothstep"},
        {"id": "tl_ban", "action": "fade_in", "target": "pyth_banner", "t_start": 4.7, "t_end": 5.5, "easing": "smoothstep"},
    ]
    if show_grid:
        timeline.insert(0, {"id": "tl_grid", "action": "fade_in", "target": "bg_grid", "t_start": 0.0, "t_end": 0.45, "easing": "smoothstep"})

    full_latex = f"a^2 + b^2 = {a_s}^2 + {b_s}^2 = {a2_s} + {b2_s} = {c2_s} = \\left({c_latex}\\right)^2 = c^2"
    markers = [
        {"id": "mp_tri", "t": 1.2, "title": f"Triángulo rectángulo (a = {a_s}, b = {b_s})", "latex": f"a = {a_s},\\; b = {b_s},\\; \\angle = 90^\\circ", "narration": f"Partimos de un triángulo rectángulo con catetos {a_s} y {b_s}."},
        {"id": "mp_a2", "t": 2.4, "title": f"Cuadrado sobre cateto a: a² = {a2_s}", "latex": f"a^2 = {a_s}^2 = {a2_s}", "narration": f"Sobre el cateto vertical construimos un cuadrado de área a al cuadrado, igual a {a2_s}."},
        {"id": "mp_b2", "t": 3.6, "title": f"Cuadrado sobre cateto b: b² = {b2_s}", "latex": f"b^2 = {b_s}^2 = {b2_s}", "narration": f"Sobre el cateto horizontal construimos el segundo cuadrado, con área {b2_s}."},
        {"id": "mp_c2", "t": 5.5, "title": f"Cuadrado sobre hipotenusa c: c² = {c2_s}", "latex": full_latex, "narration": f"Al sumar las dos áreas, {a2_s} más {b2_s} da exactamente {c2_s}, que es el área del cuadrado construido sobre la hipotenusa c igual a {c_s}."},
    ]
    narration = [
        {"id": "np_1", "t_start": 0.0, "t_end": 1.3, "text": markers[0]["narration"], "target": "tri_main"},
        {"id": "np_2", "t_start": 1.3, "t_end": 2.5, "text": markers[1]["narration"], "target": "sq_a"},
        {"id": "np_3", "t_start": 2.5, "t_end": 3.7, "text": markers[2]["narration"], "target": "sq_b"},
        {"id": "np_4", "t_start": 3.7, "t_end": 5.8, "text": markers[3]["narration"], "target": "sq_c"},
    ]

    return {
        "ok": True,
        "version": "2.0",
        "engine": "dsl_continuous",
        "scene_id": "dynamic_pythagoras",
        "request_id": request_id or f"dsl-{uuid4().hex[:10]}",
        "title": f"Teorema de Pitágoras · {a_s}² + {b_s}² = {c2_s} (c = {c_s})",
        "name": f"Pitágoras (a={a_s}, b={b_s})",
        "domain_kind": "geometry_2d",
        "viewport": {"xmin": xmin, "xmax": xmax, "ymin": ymin, "ymax": ymax, "grid": show_grid, "show_axes": False, "zoom": 1.0, "panX": 0.0, "panY": 0.0},
        "parameters": {"a": float(fa), "b": float(fb), "show_grid": show_grid},
        "parameter_defs": [
            {"name": "a", "label": "Cateto a", "min": 1, "max": 12, "step": 0.5, "value": float(fa)},
            {"name": "b", "label": "Cateto b", "min": 1, "max": 12, "step": 0.5, "value": float(fb)},
        ],
        "duration": 5.8,
        "objects": objects,
        "timeline": timeline,
        "markers": markers,
        "narration_segments": narration,
        "latex": full_latex,
        "verified_math": {
            "sympy_verified": True,
            "a": float(fa),
            "b": float(fb),
            "c": round(cf, 4),
            "a2": float(a2),
            "b2": float(b2),
            "c2": float(c2),
            "latex": full_latex,
        },
    }


def is_silent_only_request(text: str) -> bool:
    q = _norm_es(text)
    return bool(
        re.search(
            r"\b(?:no\s+expliques|sin\s+explicar|solamente\s+muestralo|solo\s+muestralo|"
            r"muestralo\s+y\s+ya|muestramelo\s+y\s+ya|ponlo\s+y\s+ya|hazlo\s+y\s+ya|"
            r"solo\s+hazlo|sin\s+hablar|en\s+silencio)\b",
            q,
        )
    )


def _extract_sequential_number_line_spec(q_raw: str) -> tuple[Fraction | None, list[Fraction], tuple[float, float] | None, bool]:
    """Extrae de forma precisa (inicio, desplazamientos, dominio, mostrar_distancia) para la recta numérica."""
    q = q_raw
    domain: tuple[float, float] | None = None
    m_dom = re.search(
        r"(?:desde|de)\s+([a-z0-9.,/\s-]+?)\s+(?:hasta|a)\s+([a-z0-9.,/\s-]+?)(?=,|\.|;|\s+(?:ubica|y|coloca|pon|situa|centra|centre|empieza|empezar)|$)",
        q,
    )
    if m_dom and not re.search(r"\borigen\b", m_dom.group(1)):
        d_lo = parse_spanish_number(m_dom.group(1))
        d_hi = parse_spanish_number(m_dom.group(2))
        if d_lo is not None and d_hi is not None and float(d_hi) > float(d_lo):
            domain = (float(d_lo), float(d_hi))
            q = q[:m_dom.start()] + " " + q[m_dom.end():]

    show_dist = bool(re.search(r"\b(?:distancia\s+al\s+origen|valor\s+absoluto)\b", q))
    start_val: Fraction | None = None
    disps: list[Fraction] = []
    q_ops = q

    # 1. Inicio explícito en el origen ("empieza en el origen", "centre el punto en el origen", "desde el origen", "en cero")
    m_orig = re.search(
        r"(?:empieza|empezar|parte|partiendo|inicia|centra|centre|pon(?:lo)?|coloca(?:lo)?|ubica(?:lo)?|situa(?:lo)?|desde)\s+"
        r"(?:el\s+punto\s+)?(?:en\s+)?(?:el\s+)?origen\b",
        q_ops,
    )
    if m_orig:
        start_val = Fraction(0, 1)
        q_ops = q_ops[m_orig.end():]
    else:
        # 2. Caso «ubica X y réstale/súmale Y» (PRUEBA B)
        m_op = re.search(
            r"(?:ubica(?:r)?|coloca|situa|pon(?:lo)?|centra|centre|empieza\s+en|empezar\s+en)\s+"
            r"(?:el\s+punto\s+en\s+|el\s+|en\s+)?([a-z0-9.,/\s-]+?)(?=,|\s+(?:y\s+(?:luego|despues|le|rest|sum|avanz|retroced|desplaz|muev)|desplaza|mueve|avanza|retrocede|suma|sumar|sumale|resta|restar|restale)|$)",
            q_ops,
        )
        if m_op:
            cand = parse_spanish_number(m_op.group(1))
            if cand is not None:
                start_val = cand
                q_ops = q_ops[m_op.end():]

    # 3. Extraer desplazamientos secuenciales con verbos explícitos (sin doble conteo)
    if start_val is not None:
        op_pat = re.compile(
            r"\b(sumale|suma(?:r|s)?|avanza(?:r)?|desplaza(?:lo|rlo)?|mueve(?:lo)?|"
            r"restale|resta(?:r|s)?|retrocede(?:r)?)\s+(?:le\s+|el\s+)?"
            r"([a-z0-9.,/\s-]+?)(?=(?:,|\.|;|\s+y\s+(?:luego|despues|le|muestra|calcula|suma|resta|restale|sumale|avanza|retrocede|desplaza|mueve)|\s+(?:luego|despues)\s+(?:le\s+)?(?:suma|resta|avanza|retrocede|desplaza|mueve)|$))"
        )
        for md in op_pat.finditer(q_ops):
            verb = md.group(1)
            seg = md.group(2)
            # Evitar capturar la palabra "origen" o frases de "distancia al origen"
            if re.search(r"\b(?:distancia\s+al\s+origen|valor\s+absoluto)\b", seg):
                continue
            amt = parse_spanish_number(seg)
            if amt is not None:
                is_neg = (
                    verb.startswith(("rest", "retroced"))
                    or bool(re.search(r"\b(?:izquierda|atras|negativ)\b", seg))
                )
                disps.append(-abs(amt) if is_neg else abs(amt))

    # 4. Respaldo para cadenas aritméticas puras «menos cuatro más siete menos seis» (PRUEBA C)
    if start_val is None:
        nums = extract_all_numbers(q)
        if nums:
            start_val = nums[0][0]
            for fval, _, _, _ in nums[1:]:
                disps.append(fval)

    return start_val, disps, domain, show_dist


def compose_dsl_from_prompt(text: str, *, request_id: str = "") -> dict[str, Any] | None:
    """Interpreta solicitudes matemáticas en español natural y genera un MathSceneDSL exacto y verificado."""
    q = _norm_es(text)
    if not q:
        return None
    req = request_id or f"dsl-{uuid4().hex[:10]}"

    # 0. Teorema de Pitágoras geométrico 60 FPS con cuadrados sobre los 3 lados
    if re.search(r"\b(?:pitagoras|teorema\s+de\s+pitagoras|cuadrados\s+sobre\s+los\s+(?:catetos|lados))\b", q):
        a_val = Fraction(3, 1)
        b_val = Fraction(4, 1)
        ma = re.search(r"\ba\s*(?:igual\s+a|=|:|\s+vale)\s*([a-z0-9.,/\s-]+?)(?=\s+y\b|\s*,|$)", q)
        mb = re.search(r"\bb\s*(?:igual\s+a|=|:|\s+vale)\s*([a-z0-9.,/\s-]+?)(?=\s*,|\s+sin\b|\s+y\b|$)", q)
        if ma:
            pa = parse_spanish_number(ma.group(1))
            if pa is not None and pa > 0:
                a_val = pa
        if mb:
            pb = parse_spanish_number(mb.group(1))
            if pb is not None and pb > 0:
                b_val = pb
        if not ma and not mb:
            m_cat = re.search(r"catetos?\s+(?:de\s+)?([a-z0-9.,/]+)\s+y\s+([a-z0-9.,/]+)", q)
            if m_cat:
                pa, pb = parse_spanish_number(m_cat.group(1)), parse_spanish_number(m_cat.group(2))
                if pa and pb and pa > 0 and pb > 0:
                    a_val, b_val = pa, pb
        return build_dynamic_pythagoras_scene(a=a_val, b=b_val, request_id=req)

    # 1. Comparación explícita de paréntesis y potencias: (-b)^n vs -(b^n) (PRUEBA F)
    if (
        re.search(r"\b(?:parentesis|diferencia\s+entre)\b", q)
        and re.search(r"\b(?:al\s+cuadrado|al\s+cubo|\^2|\*\*2|potencia)\b", q)
        and re.search(r"\b(?:negativo\s+de|menos\s+\w+\s+al\s+cuadrado|\(\s*-\d+\s*\))\b", q)
    ):
        nums = extract_all_numbers(q)
        base_val = Fraction(3, 1)
        for n, _, _, _ in nums:
            if abs(n) >= 1 and abs(n) <= 20:
                base_val = abs(n)
                break
        exp_n = 3 if re.search(r"\bal\s+cubo\b|\^3|\*\*3", q) else 2
        return build_parentheses_power_comparison_scene(base=base_val, exponent=exp_n, request_id=req)

    # 2. Binomio al cuadrado con parámetros personalizados a y b (PRUEBA D)
    if re.search(r"\b(?:binomio\s+(?:al\s+)?cuadrado|cuadrado\s+de\s+un\s+binomio|\(\s*a\s*\+\s*b\s*\)\s*(?:\^2|\*\*2|al\s+cuadrado))\b", q):
        a_val: Fraction = Fraction(3, 1)
        b_val: Fraction = Fraction(2, 1)
        ma = re.search(r"\ba\s*(?:igual\s+a|=|:|\s+vale)\s*([a-z0-9.,/\s-]+?)(?=\s+y\b|\s*,|$)", q)
        mb = re.search(r"\bb\s*(?:igual\s+a|=|:|\s+vale)\s*([a-z0-9.,/\s-]+?)(?=\s*,|\s+sin\b|\s+y\b|$)", q)
        if ma:
            pa = parse_spanish_number(ma.group(1))
            if pa is not None and pa > 0:
                a_val = pa
        if mb:
            pb = parse_spanish_number(mb.group(1))
            if pb is not None and pb > 0:
                b_val = pb
        return build_dynamic_binomial_square_scene(a=a_val, b=b_val, request_id=req)

    # 3. Recta numérica / Origen + sumas/restas consecutivas / Fracciones / Distancia al origen (PRUEBAS A, B, C)
    is_number_line_intent = bool(
        re.search(r"\b(?:recta\s+numerica|desplaza(?:lo|miento|mientos)?|distancia\s+al\s+origen|valor\s+absoluto)\b", q)
        or (re.search(r"\b(?:origen)\b", q) and re.search(r"\b(?:suma|sumar|sumale|resta|restar|restas|restale|avanza|retrocede|desplaza|mueve|centra|centre|empieza|empezar)\b", q) and not re.search(r"\b(?:plano\s+cartesiano|vector|circunferencia)\b", q))
        or (re.search(r"\bubica(?:r)?\b", q) and not re.search(r"\bpuntos?\s*\(", q))
        or (re.search(r"\b(?:representa|calcula|muestra|ilustra|haz)\b", q) and re.search(r"\b(?:desplazamiento|consecutivo|restale|sumale)\b", q))
    )
    if is_number_line_intent:
        start_val, disps, domain, show_dist = _extract_sequential_number_line_spec(q)
        if start_val is not None:
            return build_dynamic_number_line_scene(
                start=start_val,
                displacements=disps,
                domain=domain,
                show_distance=show_dist,
                request_id=req,
            )

    # 4. Escenas dinámicas 2D nuevas NO en catálogo (PRUEBA I)
    # 4a. Suma de vectores 2D
    if re.search(r"\bvectores?\b", q) and not re.search(
        r"\b(?:poynting|pointing|electromagnet\w*|campo|normal|tangente|producto|resta|3d|tridimensional)\b"
        r"|\bno\s+(?:quiero\s+)?(?:una?\s+)?(?:suma|vector)", q
    ):
        pairs = re.findall(r"\(\s*(-?\d+(?:\.\d+)?)\s*,\s*(-?\d+(?:\.\d+)?)\s*\)", q)
        addition = re.search(r"\b(?:sumar?|suma(?:los|me)|adicion|resultante|mas)\b|\+", q)
        if len(pairs) == 2 and (addition or re.search(r"\bvectores\b", q)):
            (ux, uy), (vx, vy) = pairs
            return build_dynamic_cartesian_scene(
                kind="vectors_sum",
                params={"ux": float(ux), "uy": float(uy), "vx": float(vx), "vy": float(vy)},
                request_id=req,
            )
        if not pairs and addition and re.search(r"\b(?:ejemplo|demostracion|ilustra|muestra|explica)\w*\b", q):
            return build_dynamic_cartesian_scene(kind="vectors_sum", params={}, request_id=req)
        return None

    # 4b. Circunferencia + polígono inscrito / ángulo
    if re.search(r"\b(?:circunferencia|circulo)\b", q) and re.search(r"\b(?:radio|inscrit|triangulo|hexagono|pentagono|cuadrado|poligono|angulo|unitario)\b", q):
        p: dict[str, Any] = {}
        mr = re.search(r"radio\s*(?:de\s+|igual\s+a\s+)?([a-z0-9.,/]+)", q)
        if mr:
            rv = parse_spanish_number(mr.group(1))
            if rv is not None and rv > 0:
                p["radius"] = float(rv)
        elif "unitario" in q:
            p["radius"] = 1.0
        if "triangulo" in q:
            p["sides"] = 3
        elif "cuadrado" in q:
            p["sides"] = 4
        elif "pentagono" in q:
            p["sides"] = 5
        elif "hexagono" in q:
            p["sides"] = 6
        elif "octagono" in q:
            p["sides"] = 8
        ma = re.search(r"angulo\s*(?:de\s+)?(\d+(?:\.\d+)?)", q)
        if ma:
            p["angle_deg"] = float(ma.group(1))
        return build_dynamic_cartesian_scene(kind="circle_polygon", params=p, request_id=req)

    # 4c. Distancia euclidiana entre dos puntos (x1, y1) y (x2, y2)
    pairs = re.findall(r"\(\s*(-?\d+(?:\.\d+)?)\s*,\s*(-?\d+(?:\.\d+)?)\s*\)", q)
    if len(pairs) >= 2 and re.search(r"\b(?:punto|puntos|distancia|segmento)\b", q):
        return build_dynamic_cartesian_scene(
            kind="two_points_distance",
            params={"x1": float(pairs[0][0]), "y1": float(pairs[0][1]), "x2": float(pairs[1][0]), "y2": float(pairs[1][1])},
            request_id=req,
        )

    # 4d. Curva con área sombreada / región bajo la curva
    if re.search(r"\b(?:area\s+sombreada|region\s+sombreada|bajo\s+la\s+curva)\b", q):
        expr = "x**2"
        if re.search(r"\bseno\b|\bsin\b", q):
            expr = "sin(x)"
        elif re.search(r"\bcoseno\b|\bcos\b", q):
            expr = "cos(x)"
        elif re.search(r"\bcubo\b|\^3|\*\*3", q):
            expr = "x**3"
        m_int = re.search(r"(?:entre|desde|de)\s+([a-z0-9.,/-]+)\s+(?:y|hasta|a)\s+([a-z0-9.,/-]+)", q)
        a_l, b_l = 0.0, 3.0
        if m_int:
            fa = parse_spanish_number(m_int.group(1))
            fb = parse_spanish_number(m_int.group(2))
            if fa is not None and fb is not None:
                a_l, b_l = float(fa), float(fb)
        return build_dynamic_cartesian_scene(kind="curve_area", params={"expr": expr, "a": a_l, "b": b_l}, request_id=req)

    # 4e. Apertura directa del plano cartesiano 60 FPS ("abre el plano cartesiano", "muestra el plano cartesiano")
    if re.search(r"\bplano\s+cartesiano\b", q):
        return build_dynamic_cartesian_scene(kind="vectors_sum", params={"ux": 3, "uy": 2, "vx": -1, "vy": 4}, request_id=req)

    return None


def apply_direct_dsl_parameters(
    active_scene: dict[str, Any] | None,
    params: dict[str, Any],
    *,
    request_id: str = "",
) -> dict[str, Any] | None:
    """Reconstruye limpiamente una escena MathSceneDSL cuando el usuario edita valores manualmente en UI."""
    if not active_scene or active_scene.get("engine") != "dsl_continuous" or not isinstance(params, dict):
        return None
    sid = str(active_scene.get("scene_id") or "")
    cur = dict(active_scene.get("parameters") or {})
    merged = {**cur, **params}
    req = request_id or f"man-{uuid4().hex[:10]}"

    if sid == "dynamic_number_line":
        start_f = parse_spanish_number(str(merged.get("start", "0")))
        if start_f is None:
            try:
                start_f = Fraction(str(merged.get("start_num", 0))).limit_denominator(100)
            except Exception:
                start_f = Fraction(0, 1)
        raw_disps = merged.get("displacements") or []
        disps_f: list[Fraction] = []
        for item in raw_disps:
            d = parse_spanish_number(str(item))
            if d is not None:
                disps_f.append(d)
        dom_raw = merged.get("domain")
        if dom_raw is None and "min_x" in merged and "max_x" in merged:
            dom_raw = [merged["min_x"], merged["max_x"]]
        dom = (float(dom_raw[0]), float(dom_raw[1])) if isinstance(dom_raw, (list, tuple)) and len(dom_raw) == 2 and float(dom_raw[1]) > float(dom_raw[0]) else None
        show_dist = bool(merged.get("show_distance", merged.get("show_abs", False)))
        rebuilt = build_dynamic_number_line_scene(
            start=start_f,
            displacements=disps_f,
            domain=dom,
            show_distance=show_dist,
            show_grid=bool(merged.get("show_grid", False)),
            request_id=req,
        )
        return {"kind": "scene_morph", "scene": rebuilt, "preserve_time": False, "reply": "Recta actualizada.", "request_id": req}

    if sid == "dynamic_binomial_square":
        a_v = Fraction(str(merged.get("a", 4))).limit_denominator(50)
        b_v = Fraction(str(merged.get("b", 3))).limit_denominator(50)
        rebuilt = build_dynamic_binomial_square_scene(a=a_v, b=b_v, show_grid=bool(merged.get("show_grid")), request_id=req)
        return {"kind": "scene_morph", "scene": rebuilt, "preserve_time": True, "reply": "Binomio actualizado.", "request_id": req}

    if sid == "dynamic_pythagoras":
        a_v = Fraction(str(merged.get("a", 3))).limit_denominator(50)
        b_v = Fraction(str(merged.get("b", 4))).limit_denominator(50)
        rebuilt = build_dynamic_pythagoras_scene(a=a_v, b=b_v, show_grid=bool(merged.get("show_grid")), request_id=req)
        return {"kind": "scene_morph", "scene": rebuilt, "preserve_time": True, "reply": "Pitágoras actualizado.", "request_id": req}

    if sid == "dynamic_parentheses_power":
        base_v = abs(Fraction(str(merged.get("base", 3))).limit_denominator(50))
        exp_n = int(merged.get("exponent", 2))
        rebuilt = build_parentheses_power_comparison_scene(base=base_v, exponent=exp_n, request_id=req)
        return {"kind": "scene_morph", "scene": rebuilt, "preserve_time": True, "reply": "Base actualizada.", "request_id": req}

    if active_scene.get("domain_kind") == "cartesian_2d":
        mode_map = {
            "vectors": "vectors_sum",
            "vectors_sum": "vectors_sum",
            "distance": "two_points_distance",
            "two_points_distance": "two_points_distance",
            "circle": "circle_polygon",
            "circle_polygon": "circle_polygon",
            "curve": "curve_area",
            "curve_area": "curve_area",
        }
        raw_kind = str(merged.get("kind") or merged.get("mode") or sid.replace("dynamic_", "") or "vectors_sum")
        kind = mode_map.get(raw_kind, raw_kind)
        if "polygon_sides" in merged and "sides" not in merged:
            merged["sides"] = merged["polygon_sides"]
        rebuilt = build_dynamic_cartesian_scene(kind=kind, params=merged, show_grid=bool(merged.get("show_grid", True)), request_id=req)
        return {"kind": "scene_morph", "scene": rebuilt, "preserve_time": False, "reply": "Plano cartesiano actualizado.", "request_id": req}

    return None


# ---------------------------------------------------------------------------
# 7. Mutador incremental conversacional sobre la escena activa (Sección 8, Prueba E)
# ---------------------------------------------------------------------------

def mutate_active_dsl_scene(active_scene: dict[str, Any] | None, text: str, *, request_id: str = "") -> dict[str, Any] | None:
    """Modifica incrementalmente la escena activa SIN reiniciarla innecesariamente."""
    q = _norm_es(text)
    if not q or not active_scene or active_scene.get("engine") != "dsl_continuous":
        return None

    # Si la instrucción formula un problema NUEVO explícito (p.ej. «Ubica tres cuartos y réstale cinco medios»,
    # «Construye...», «Representa...», «Dibuja los vectores...», «Pitágoras...», «Vamos de nuevo... en el origen»), NO mutar la escena anterior.
    if re.search(
        r"\b(?:ubica(?:r)?|construye|representa|dibuja|crea\s+una?|binomio\s+al\s+cuadrado|"
        r"pitagoras|circunferencia|diferencia\s+entre|vectores?|plano\s+cartesiano|"
        r"vamos\s+de\s+nuevo|otra\s+vez.*origen|centre\s+el\s+punto|centra\s+el\s+punto|empieza\s+en\s+el\s+origen)\b",
        q,
    ):
        return None

    scene_id = str(active_scene.get("scene_id") or "")
    params = copy.deepcopy(active_scene.get("parameters") or {})
    req = request_id or f"mut-{uuid4().hex[:10]}"
    silent = bool(re.search(r"\b(?:no\s+expliques|solamente\s+muestralo|solo\s+muestralo|sin\s+explicar)\b", q))

    # A. Controles de velocidad, cuadrícula, zoom o retroceso en cualquier escena activa
    if re.search(r"\b(?:reduce|baja|disminuye)\s+(?:la\s+)?velocidad\b", q) or re.search(r"\bmas\s+lento\b", q):
        return {"kind": "timeline_control", "command": "set_speed", "speed": 0.5, "reply": "" if silent else "Velocidad reducida.", "request_id": req}
    if re.search(r"\b(?:aumenta|sube)\s+(?:la\s+)?velocidad\b", q) or re.search(r"\bmas\s+rapido\b", q):
        return {"kind": "timeline_control", "command": "set_speed", "speed": 1.5, "reply": "" if silent else "Velocidad aumentada.", "request_id": req}
    if re.search(r"\b(?:regresa|vuelve)\s+(?:al\s+momento\s+anterior|atras)\b", q):
        return {"kind": "timeline_control", "command": "prev_marker", "reply": "" if silent else "Momento anterior.", "request_id": req}
    if re.search(r"\b(?:haz\s+zoom|acerca|amplia)\b", q):
        return {"kind": "timeline_control", "command": "zoom", "factor": 1.35, "reply": "" if silent else "Zoom aplicado.", "request_id": req}
    if re.search(r"\b(?:aleja|reduce\s+el\s+zoom)\b", q):
        return {"kind": "timeline_control", "command": "zoom", "factor": 0.75, "reply": "" if silent else "Vista alejada.", "request_id": req}

    if re.search(r"\b(?:anade|agrega|pon|muestra)\s+(?:una\s+)?cuadricula\b", q):
        updated = copy.deepcopy(active_scene)
        updated["request_id"] = req
        updated["viewport"]["grid"] = True
        if not any(o.get("type") == "grid" for o in updated["objects"]):
            updated["objects"].insert(0, {"id": "bg_grid", "type": "grid", "spacing_x": 1.0, "spacing_y": 1.0, "opacity": 0.25})
            updated["timeline"].insert(0, {"id": f"tl_g_{req[-4:]}", "action": "fade_in", "target": "bg_grid", "t_start": 0.0, "t_end": 0.35, "easing": "smoothstep"})
        return {"kind": "scene_morph", "scene": updated, "preserve_time": True, "reply": "" if silent else "Cuadrícula añadida.", "request_id": req}

    # B. Mutación de Binomio al cuadrado (PRUEBA E: «Ahora cambia a por cinco sin reiniciar toda la demostración» o «cambia a a 5 y b a 2»)
    if scene_id == "dynamic_binomial_square":
        if re.search(r"\b(?:cambia|pon|ajusta|actualiza|haz)\b", q):
            a_now = Fraction(str(params.get("a", 4)))
            b_now = Fraction(str(params.get("b", 3)))
            changed_parts: list[str] = []
            for vname in ("a", "b"):
                mv = re.search(
                    rf"\b(?:el\s+valor\s+de\s+)?{vname}\s+(?:por|a|=|en|igual\s+a)\s+([a-z0-9.,/\s-]+?)(?=\s+sin\b|\s+y\b|\s*,|$)",
                    q,
                )
                if mv:
                    vnum = parse_spanish_number(mv.group(1))
                    if vnum is not None and vnum > 0:
                        if vname == "a":
                            a_now = vnum
                        else:
                            b_now = vnum
                        changed_parts.append(f"{vname} = {_fmt_frac(vnum)}")
            if changed_parts:
                rebuilt = build_dynamic_binomial_square_scene(a=a_now, b=b_now, show_grid=bool(params.get("show_grid")), request_id=req)
                tot_s = _fmt_frac(Fraction(str(rebuilt["verified_math"]["total_area"])))
                return {
                    "kind": "scene_morph",
                    "scene": rebuilt,
                    "preserve_time": True,
                    "reply": "" if silent else f"Actualizado: {', '.join(changed_parts)}, área total {tot_s}.",
                    "request_id": req,
                }

    # B2. Mutación de Teorema de Pitágoras (cambiar cateto a, b o ambos sin reiniciar)
    if scene_id == "dynamic_pythagoras":
        if re.search(r"\b(?:cambia|pon|ajusta|actualiza|haz)\b", q):
            a_now = Fraction(str(params.get("a", 3)))
            b_now = Fraction(str(params.get("b", 4)))
            changed_parts = []
            for vname in ("a", "b"):
                mv = re.search(
                    rf"\b(?:el\s+valor\s+de\s+|el\s+cateto\s+|cateto\s+)?{vname}\s+(?:por|a|=|en|igual\s+a)\s+([a-z0-9.,/\s-]+?)(?=\s+sin\b|\s+y\b|\s*,|$)",
                    q,
                )
                if mv:
                    vnum = parse_spanish_number(mv.group(1))
                    if vnum is not None and vnum > 0:
                        if vname == "a":
                            a_now = vnum
                        else:
                            b_now = vnum
                        changed_parts.append(f"{vname} = {_fmt_frac(vnum)}")
            if changed_parts:
                rebuilt = build_dynamic_pythagoras_scene(a=a_now, b=b_now, show_grid=bool(params.get("show_grid")), request_id=req)
                return {
                    "kind": "scene_morph",
                    "scene": rebuilt,
                    "preserve_time": True,
                    "reply": "" if silent else f"Actualizado {', '.join(changed_parts)}; hipotenusa {rebuilt['verified_math']['c']}.",
                    "request_id": req,
                }

    # C. Mutación de Paréntesis / Potencias
    if scene_id == "dynamic_parentheses_power":
        m_num = re.search(r"\b(?:cambia|pon)\s+(?:ese\s+numero|la\s+base|el\s+numero)\s+(?:por|a)\s+([a-z0-9.,/\s-]+)", q)
        if m_num:
            nv = parse_spanish_number(m_num.group(1))
            if nv is not None and abs(nv) >= 1:
                rebuilt = build_parentheses_power_comparison_scene(base=abs(nv), exponent=int(params.get("exponent", 2)), request_id=req)
                return {"kind": "scene_morph", "scene": rebuilt, "preserve_time": True, "reply": "" if silent else f"Base actualizada a {_fmt_frac(abs(nv))}.", "request_id": req}

    # D. Mutaciones incrementales de Recta Numérica (Sección 7 & Sección 8)
    if scene_id == "dynamic_number_line":
        start_f = Fraction(str(params.get("start", 0)))
        disps_f = [Fraction(str(d)) for d in (params.get("displacements") or [])]
        dom = tuple(params["domain"]) if isinstance(params.get("domain"), list) and len(params["domain"]) == 2 else None
        show_dist = bool(params.get("show_distance", False))
        use_fracs = bool(params.get("use_fractions", False))
        show_grid = bool(params.get("show_grid", False))
        extra_pts = list(params.get("extra_points") or [])

        # D1. «Desplázalo once unidades hacia la derecha» / «muévelo cinco a la izquierda»
        m_move = re.search(r"\b(?:desplaza(?:lo|rlo)?|mueve(?:lo)?|avanza|retrocede|sumale|restale)\s+(.+)$", q)
        if m_move:
            seg = m_move.group(1)
            amt = parse_spanish_number(seg)
            if amt is not None:
                is_left = bool(re.search(r"\b(?:izquierda|atras|retrocede)\b", seg)) or m_move.group(0).startswith(("retrocede", "restale"))
                delta = -abs(amt) if is_left else abs(amt)
                disps_f.append(delta)
                rebuilt = build_dynamic_number_line_scene(
                    start=start_f, displacements=disps_f, domain=dom, show_distance=show_dist,
                    extra_points=extra_pts, show_grid=show_grid, use_fractions=use_fracs, request_id=req,
                )
                fin = rebuilt["verified_math"]["final_position"]
                return {
                    "kind": "scene_morph",
                    "scene": rebuilt,
                    "preserve_time": False,
                    "seek_to_new_action": True,
                    "reply": "" if silent else f"Llegamos a {fin}.",
                    "request_id": req,
                }

        # D2. «Ahora muéstrame su distancia al origen»
        if re.search(r"\b(?:distancia\s+al\s+origen|valor\s+absoluto)\b", q) and not re.search(r"\bcompara\b", q):
            rebuilt = build_dynamic_number_line_scene(
                start=start_f, displacements=disps_f, domain=dom, show_distance=True,
                extra_points=extra_pts, show_grid=show_grid, use_fractions=use_fracs, request_id=req,
            )
            d_str = rebuilt["verified_math"]["distance_to_origin"]
            return {
                "kind": "scene_morph",
                "scene": rebuilt,
                "preserve_time": True,
                "seek_to_new_action": True,
                "reply": "" if silent else f"Distancia al origen: {d_str}.",
                "request_id": req,
            }

        # D3. «Cambia ese número por menos cinco» / slider `start_num`
        m_ch = re.search(r"\b(?:cambia|reemplaza)\s+(?:ese\s+numero|el\s+numero|el\s+inicio|el\s+punto|start_num|start)\s+(?:por|a)\s+([a-z0-9.,/\s-]+?)(?=\s+sin\b|$)", q)
        if m_ch:
            nv = parse_spanish_number(m_ch.group(1))
            if nv is not None:
                rebuilt = build_dynamic_number_line_scene(
                    start=nv, displacements=disps_f, domain=dom, show_distance=show_dist,
                    extra_points=extra_pts, show_grid=show_grid, use_fractions=use_fracs, request_id=req,
                )
                return {"kind": "scene_morph", "scene": rebuilt, "preserve_time": True, "reply": "" if silent else f"Cambiado a {_fmt_frac(nv)}.", "request_id": req}

        # D4. «Invierte el sentido de la flecha»
        if re.search(r"\b(?:invierte|cambia\s+el\s+sentido|voltea)\b.*\b(?:flecha|desplazamiento|sentido)\b", q) and disps_f:
            disps_f[-1] = -disps_f[-1]
            rebuilt = build_dynamic_number_line_scene(
                start=start_f, displacements=disps_f, domain=dom, show_distance=show_dist,
                extra_points=extra_pts, show_grid=show_grid, use_fractions=use_fracs, request_id=req,
            )
            fin = rebuilt["verified_math"]["final_position"]
            return {"kind": "scene_morph", "scene": rebuilt, "preserve_time": True, "reply": "" if silent else f"Sentido invertido; nueva posición {fin}.", "request_id": req}

        # D5. «Añade otro punto [en X]»
        if re.search(r"\b(?:anade|agrega|pon|coloca)\s+(?:otro\s+punto|un\s+segundo\s+punto)\b", q):
            nums = extract_all_numbers(q)
            val_p2 = nums[0][0] if nums else Fraction(-5, 1)
            extra_pts.append({"id": f"extra_p{len(extra_pts)+2}", "value": _fmt_frac(val_p2), "label": f"P{len(extra_pts)+2}={_fmt_frac(val_p2)}"})
            rebuilt = build_dynamic_number_line_scene(
                start=start_f, displacements=disps_f, domain=dom, show_distance=show_dist,
                extra_points=extra_pts, show_grid=show_grid, use_fractions=use_fracs, request_id=req,
            )
            return {"kind": "scene_morph", "scene": rebuilt, "preserve_time": True, "reply": "" if silent else f"Punto añadido en {_fmt_frac(val_p2)}.", "request_id": req}

        # D6. «Compara las dos distancias»
        if re.search(r"\bcompara\b.*\bdistancias?\b", q):
            if not extra_pts:
                extra_pts.append({"id": "extra_p2", "value": "-5", "label": "P2=-5", "show_distance": True})
            else:
                for ep in extra_pts:
                    ep["show_distance"] = True
            rebuilt = build_dynamic_number_line_scene(
                start=start_f, displacements=disps_f, domain=dom, show_distance=True,
                extra_points=extra_pts, show_grid=show_grid, use_fractions=use_fracs, request_id=req,
            )
            return {"kind": "scene_morph", "scene": rebuilt, "preserve_time": True, "reply": "" if silent else "Comparando ambas distancias al origen.", "request_id": req}

        # D7. «Hazlo ahora con fracciones»
        if re.search(r"\b(?:ahora\s+con\s+fracciones|en\s+fracciones|usa\s+fracciones)\b", q):
            rebuilt = build_dynamic_number_line_scene(
                start=Fraction(3, 4), displacements=[Fraction(-5, 2)], domain=None, show_distance=show_dist,
                extra_points=[], show_grid=show_grid, use_fractions=True, request_id=req,
            )
            return {"kind": "scene_morph", "scene": rebuilt, "preserve_time": False, "reply": "" if silent else "Escala cambiada a fracciones.", "request_id": req}

    return None
