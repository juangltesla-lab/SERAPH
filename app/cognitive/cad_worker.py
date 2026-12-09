"""SERAPH CAD Isolated Worker — Motor paramétrico B-Rep sobre build123d / OpenCascade OCCT.

Se ejecuta como subproceso aislado (nunca bloquea FastAPI ni el bucle conversacional):
- Construye geometría CAD B-Rep exacta (croquis, extrusiones, revoluciones, operaciones
  booleanas, patrones de perforación y ensamblajes multi-componente).
- Separa explícitamente la geometría CAD exacta (exportada a STEP ISO-10303 y STL) de las
  mallas trianguladas de visualización (`seraph.sci3d.v1`) con vectores de vista explosionada.
- Valida volumen, área superficial y bounding box exactos en milímetros (mm).
"""
from __future__ import annotations

import ast
import json
import math
import re
import sys
from pathlib import Path
from typing import Any

import numpy as np
import build123d as bd
from build123d import (
    Align,
    Axis,
    Box,
    BuildPart,
    BuildSketch,
    Circle,
    Compound,
    Cone,
    Cylinder,
    Locations,
    Mode,
    Plane,
    Polygon,
    Pos,
    Rectangle,
    RegularPolygon,
    Rot,
    Sphere,
    Torus,
    export_step,
    export_stl,
    extrude,
    loft,
    revolve,
)


def _shape_to_mesh(shape: Any, *, comp_id: str, name: str, color: str, explode_vec: list[float], tolerance: float = 0.25) -> dict[str, Any]:
    """Tesela un sólido B-Rep OCCT a malla triangulada para Three.js preservando métricas B-Rep exactas."""
    verts_raw, tris_raw = shape.tessellate(tolerance)
    verts_mm = np.array([[float(v.X), float(v.Y), float(v.Z)] for v in verts_raw], dtype=np.float64)
    tris = np.array([[int(t[0]), int(t[1]), int(t[2])] for t in tris_raw], dtype=np.int32)

    bb = shape.bounding_box()
    bbox_min = [round(float(bb.min.X), 3), round(float(bb.min.Y), 3), round(float(bb.min.Z), 3)]
    bbox_max = [round(float(bb.max.X), 3), round(float(bb.max.Y), 3), round(float(bb.max.Z), 3)]
    size_mm = [
        round(float(bb.max.X - bb.min.X), 3),
        round(float(bb.max.Y - bb.min.Y), 3),
        round(float(bb.max.Z - bb.min.Z), 3),
    ]
    center_mm = [
        round(0.5 * (bbox_min[0] + bbox_max[0]), 3),
        round(0.5 * (bbox_min[1] + bbox_max[1]), 3),
        round(0.5 * (bbox_min[2] + bbox_max[2]), 3),
    ]
    vol_mm3 = round(float(abs(shape.volume)), 3)
    area_mm2 = round(float(abs(shape.area)), 3)

    return {
        "id": comp_id,
        "kind": "mesh",
        "name": name,
        "color": color,
        "vertices_mm": verts_mm,
        "indices": tris.reshape(-1).tolist(),
        "explode_vec": [round(float(x), 4) for x in explode_vec],
        "brep_metrics": {
            "volume_mm3": vol_mm3,
            "area_mm2": area_mm2,
            "bbox_min_mm": bbox_min,
            "bbox_max_mm": bbox_max,
            "size_mm": size_mm,
            "center_mm": center_mm,
            "triangles": int(len(tris)),
        },
    }


def _build_raspberry_pi_case(p: dict[str, float]) -> list[tuple[str, str, str, list[float], Any]]:
    L = max(65.0, min(160.0, float(p.get("length_mm", 92.0))))
    W = max(50.0, min(120.0, float(p.get("width_mm", 64.0))))
    H = max(18.0, min(60.0, float(p.get("height_mm", 28.0))))
    wall = max(1.5, min(6.0, float(p.get("wall_mm", 2.6))))
    lid_h = max(2.0, min(6.0, wall + 0.6))

    # Base hueca (operación booleana de vaciado + postes de montaje + ranuras USB/HDMI/Ethernet)
    base_h = H - lid_h
    outer = Box(L, W, base_h, align=(Align.CENTER, Align.CENTER, Align.MIN))
    cavity = Pos(0, 0, wall) * Box(L - 2 * wall, W - 2 * wall, base_h, align=(Align.CENTER, Align.CENTER, Align.MIN))
    base = outer - cavity

    # 4 postes internos M2.5 (patrón Raspberry Pi 58x49 mm escalado al interior)
    sx = min(29.0, (L - 2 * wall) * 0.34)
    sy = min(24.5, (W - 2 * wall) * 0.34)
    standoff_h = min(base_h - wall - 1.5, 6.0)
    for dx in (-sx, sx):
        for dy in (-sy, sy):
            post = Pos(dx, dy, wall) * Cylinder(3.2, standoff_h, align=(Align.CENTER, Align.CENTER, Align.MIN))
            bore = Pos(dx, dy, wall) * Cylinder(1.35, standoff_h + 0.5, align=(Align.CENTER, Align.CENTER, Align.MIN))
            base = base + post - bore

    # Recortes booleanos laterales para puertos Ethernet / USB / HDMI / USB-C
    port_usb = Pos(L * 0.5, -W * 0.14, wall + 4.0) * Box(wall * 3.0, 16.0, min(13.0, base_h - wall - 4.0), align=(Align.CENTER, Align.CENTER, Align.MIN))
    port_eth = Pos(L * 0.5, W * 0.20, wall + 4.0) * Box(wall * 3.0, 17.0, min(14.0, base_h - wall - 4.0), align=(Align.CENTER, Align.CENTER, Align.MIN))
    port_hdmi = Pos(-L * 0.18, -W * 0.5, wall + 4.0) * Box(15.0, wall * 3.0, min(8.0, base_h - wall - 4.0), align=(Align.CENTER, Align.CENTER, Align.MIN))
    base = base - port_usb - port_eth - port_hdmi

    # Tapa superior ventilada con labio interno de encaje y ranura GPIO
    lid_top = Pos(0, 0, base_h) * Box(L, W, lid_h, align=(Align.CENTER, Align.CENTER, Align.MIN))
    lip_w = max(1.0, wall * 0.65)
    lip = (
        Pos(0, 0, base_h - 2.2) * Box(L - 2 * wall - 0.5, W - 2 * wall - 0.5, 2.2, align=(Align.CENTER, Align.CENTER, Align.MIN))
        - Pos(0, 0, base_h - 2.4) * Box(L - 2 * wall - 2 * lip_w - 0.5, W - 2 * wall - 2 * lip_w - 0.5, 2.6, align=(Align.CENTER, Align.CENTER, Align.MIN))
    )
    lid = lid_top + lip
    # Ranuras de ventilación en tapa
    n_vents = max(3, min(8, int(round(p.get("vent_slots", 5)))))
    for i in range(n_vents):
        vx = -L * 0.24 + (i / max(1, n_vents - 1)) * (L * 0.48)
        slot = Pos(vx, -W * 0.08, base_h - 1.0) * Box(3.0, W * 0.42, lid_h + 3.0, align=(Align.CENTER, Align.CENTER, Align.MIN))
        lid = lid - slot
    # Ventana GPIO
    gpio_slot = Pos(-L * 0.05, W * 0.34, base_h - 1.0) * Box(min(52.0, L * 0.56), 7.0, lid_h + 3.0, align=(Align.CENTER, Align.CENTER, Align.MIN))
    lid = lid - gpio_slot

    return [
        ("rpi_base", "Base carcasa Raspberry Pi", "#1e3a5f", [0.0, -0.45, 0.0], base),
        ("rpi_lid", "Tapa superior ventilada (GPIO)", "#38bdf8", [0.0, 0.95, 0.0], lid),
    ]


def _build_four_hole_bracket(p: dict[str, float]) -> list[tuple[str, str, str, list[float], Any]]:
    L = max(30.0, min(200.0, float(p.get("length_mm", 90.0))))
    W = max(25.0, min(160.0, float(p.get("width_mm", 60.0))))
    T = max(3.0, min(20.0, float(p.get("thickness_mm", 8.0))))
    H = max(20.0, min(140.0, float(p.get("flange_height_mm", 52.0))))
    hole_d = max(3.0, min(min(L, W) * 0.22, float(p.get("hole_diam_mm", 8.0))))

    # Placa base + pared vertical L + nervio triangular extruido desde croquis
    base = Box(L, W, T, align=(Align.CENTER, Align.CENTER, Align.MIN))
    wall = Pos(0, W * 0.5 - T * 0.5, 0) * Box(L, T, H, align=(Align.CENTER, Align.CENTER, Align.MIN))

    with BuildPart() as rib_builder:
        with BuildSketch(Plane.YZ):
            Polygon([(W * 0.5 - T, T), (-W * 0.25, T), (W * 0.5 - T, H - 4.0)], align=None)
        extrude(amount=T, both=True)
    rib = rib_builder.part

    bracket = base + wall + rib

    # 4 perforaciones pasantes parametrizadas en la placa base + 2 en la pared vertical
    hx = L * 0.34
    hy_front = -W * 0.26
    hy_back = W * 0.14
    for dx in (-hx, hx):
        for dy in (hy_front, hy_back):
            bracket = bracket - (Pos(dx, dy, -2.0) * Cylinder(hole_d * 0.5, T + 6.0, align=(Align.CENTER, Align.CENTER, Align.MIN)))

    # 2 tornillos de referencia opcionales como componente visual separado para vista explosionada
    bolts = None
    for dx in (-hx, hx):
        b = Pos(dx, hy_front, T) * Cylinder(hole_d * 0.45, 14.0, align=(Align.CENTER, Align.CENTER, Align.MIN))
        b = b + Pos(dx, hy_front, T + 14.0) * Cylinder(hole_d * 0.8, 4.5, align=(Align.CENTER, Align.CENTER, Align.MIN))
        bolts = b if bolts is None else (bolts + b)

    return [
        ("bracket_body", "Soporte mecánico en L (4 perforaciones)", "#64748b", [0.0, 0.0, 0.0], bracket),
        ("bracket_bolts", "Pernos de sujeción de referencia", "#e8b86d", [0.0, 0.85, 0.0], bolts),
    ]


def _build_robotic_arm(p: dict[str, float]) -> list[tuple[str, str, str, list[float], Any]]:
    base_d = max(40.0, min(160.0, float(p.get("base_diam_mm", 84.0))))
    L1 = max(50.0, min(220.0, float(p.get("link1_mm", 110.0))))
    L2 = max(40.0, min(200.0, float(p.get("link2_mm", 85.0))))
    j1 = max(-70.0, min(70.0, float(p.get("joint1_deg", 28.0))))
    j2 = max(-110.0, min(110.0, float(p.get("joint2_deg", -45.0))))

    # 1. Pedestal de base por revolución
    with BuildPart() as base_bp:
        with BuildSketch(Plane.XZ):
            Polygon([(0, 0), (base_d * 0.5, 0), (base_d * 0.5, 12.0), (base_d * 0.34, 24.0), (base_d * 0.30, 32.0), (0, 32.0)], align=None)
        revolve(axis=Axis.Z, revolution_arc=360)
    base_part = base_bp.part
    for k in range(4):
        ang = k * math.pi * 0.5
        base_part = base_part - (Pos(math.cos(ang) * base_d * 0.41, math.sin(ang) * base_d * 0.41, -1.0) * Cylinder(3.0, 15.0, align=(Align.CENTER, Align.CENTER, Align.MIN)))

    # 2. Torreta de hombro
    turret = Pos(0, 0, 32.0) * Cylinder(base_d * 0.27, 26.0, align=(Align.CENTER, Align.CENTER, Align.MIN))
    turret = turret + Pos(0, 0, 58.0) * Rot(90, 0, 0) * Cylinder(14.0, 36.0, align=(Align.CENTER, Align.CENTER, Align.CENTER))

    # 3. Eslabón inferior (link 1) rotado en j1
    pivot1_z = 58.0
    link1_raw = (
        Box(22.0, 18.0, L1, align=(Align.CENTER, Align.CENTER, Align.MIN))
        + Cylinder(13.0, 22.0, align=(Align.CENTER, Align.CENTER, Align.CENTER)).rotate(Axis.X, 90)
        + Pos(0, 0, L1) * Cylinder(11.0, 22.0, align=(Align.CENTER, Align.CENTER, Align.CENTER)).rotate(Axis.X, 90)
    )
    link1 = Pos(0, 0, pivot1_z) * Rot(0, j1, 0) * link1_raw

    # Posición del codo tras j1
    j1_rad = math.radians(j1)
    elbow_x = L1 * math.sin(j1_rad)
    elbow_z = pivot1_z + L1 * math.cos(j1_rad)

    # 4. Eslabón superior (link 2) rotado en j1 + j2
    link2_raw = (
        Box(18.0, 15.0, L2, align=(Align.CENTER, Align.CENTER, Align.MIN))
        + Cylinder(10.0, 20.0, align=(Align.CENTER, Align.CENTER, Align.CENTER)).rotate(Axis.X, 90)
        + Pos(0, 0, L2) * Cylinder(10.0, 16.0, align=(Align.CENTER, Align.CENTER, Align.MIN))
    )
    link2 = Pos(elbow_x, 0, elbow_z) * Rot(0, j1 + j2, 0) * link2_raw

    # 5. Brida porta-herramienta (end-effector)
    j12_rad = math.radians(j1 + j2)
    tip_x = elbow_x + L2 * math.sin(j12_rad)
    tip_z = elbow_z + L2 * math.cos(j12_rad)
    ee_raw = (
        Cylinder(16.0, 8.0, align=(Align.CENTER, Align.CENTER, Align.MIN))
        + Pos(-10.0, 0, 8.0) * Box(4.0, 10.0, 24.0, align=(Align.CENTER, Align.CENTER, Align.MIN))
        + Pos(10.0, 0, 8.0) * Box(4.0, 10.0, 24.0, align=(Align.CENTER, Align.CENTER, Align.MIN))
    )
    ee = Pos(tip_x, 0, tip_z) * Rot(0, j1 + j2, 0) * ee_raw

    return [
        ("arm_base", "Base anclada (revolución)", "#334155", [0.0, -0.55, 0.0], base_part),
        ("arm_turret", "Torreta hombro (Eje 1)", "#475569", [0.0, -0.15, 0.0], turret),
        ("arm_link1", "Eslabón inferior (Eje 2)", "#38bdf8", [-0.35, 0.35, 0.0], link1),
        ("arm_link2", "Eslabón superior (Eje 3)", "#0284c7", [0.45, 0.70, 0.0], link2),
        ("arm_ee", "Brida y pinza efectora", "#e8b86d", [0.95, 1.05, 0.0], ee),
    ]


def _build_holographic_capsule_joint(p: dict[str, float]) -> list[tuple[str, str, str, list[float], Any]]:
    od = max(40.0, min(220.0, float(p.get("outer_diam_mm", 110.0))))
    id_mm = max(20.0, min(od - 12.0, float(p.get("inner_diam_mm", 76.0))))
    H = max(14.0, min(80.0, float(p.get("height_mm", 32.0))))
    flange = max(6.0, min(32.0, float(p.get("flange_mm", 14.0))))
    bolt_d = max(3.0, min(10.0, float(p.get("bolt_diam_mm", 5.0))))

    r_in = id_mm * 0.5
    r_out = od * 0.5
    r_fl = r_out + flange

    # Collarín principal por revolución con canal de asentamiento óptico
    with BuildPart() as collar_bp:
        with BuildSketch(Plane.XZ):
            Polygon([
                (r_in, 0), (r_fl, 0), (r_fl, 8.0), (r_out, 8.0),
                (r_out, H), (r_in + 4.0, H), (r_in + 4.0, H - 6.0), (r_in, H - 6.0),
            ], align=None)
        revolve(axis=Axis.Z, revolution_arc=360)
    collar = collar_bp.part

    # 6 perforaciones radiales de tornillería en la brida + 4 ranuras para láminas ópticas
    bolt_r = r_out + flange * 0.52
    for k in range(6):
        ang = k * (math.pi / 3.0)
        collar = collar - (Pos(math.cos(ang) * bolt_r, math.sin(ang) * bolt_r, -1.0) * Cylinder(bolt_d * 0.5, 12.0, align=(Align.CENTER, Align.CENTER, Align.MIN)))
    for k in range(4):
        ang_deg = k * 90.0
        slot = Rot(0, 0, ang_deg) * Pos(r_in + (r_out - r_in) * 0.5, 0, H - 10.0) * Box(r_out - r_in + 2.0, 3.2, 12.0, align=(Align.CENTER, Align.CENTER, Align.MIN))
        collar = collar - slot

    # Anillo superior de retención (segundo componente del ensamblaje)
    retainer = (
        Pos(0, 0, H) * Cylinder(r_out, 5.0, align=(Align.CENTER, Align.CENTER, Align.MIN))
        - Pos(0, 0, H - 1.0) * Cylinder(r_in + 1.0, 8.0, align=(Align.CENTER, Align.CENTER, Align.MIN))
    )
    return [
        ("holo_collar", "Collarín estructural de unión (cápsula)", "#0e7490", [0.0, -0.30, 0.0], collar),
        ("holo_retainer", "Anillo superior de retención óptica", "#e8b86d", [0.0, 0.85, 0.0], retainer),
    ]


def _build_hydraulic_conduit(p: dict[str, float]) -> list[tuple[str, str, str, list[float], Any]]:
    inner_d = max(16.0, min(160.0, float(p.get("inner_diam_mm", 50.0))))
    wall = max(2.5, min(20.0, float(p.get("wall_mm", 6.0))))
    L = max(60.0, min(400.0, float(p.get("length_mm", 180.0))))
    fl_d = max(inner_d + 2 * wall + 18.0, float(p.get("flange_diam_mm", 104.0)))
    fl_t = max(6.0, min(22.0, wall * 1.8))

    r_in = inner_d * 0.5
    r_out = r_in + wall
    r_fl = fl_d * 0.5

    # Tubo cilíndrico hueco + 2 bridas extremas + puerto manométrico superior (booleanos)
    tube = (
        Rot(0, 90, 0) * Cylinder(r_out, L, align=(Align.CENTER, Align.CENTER, Align.CENTER))
        + Pos(-L * 0.5 + fl_t * 0.5, 0, 0) * Rot(0, 90, 0) * Cylinder(r_fl, fl_t, align=(Align.CENTER, Align.CENTER, Align.CENTER))
        + Pos(L * 0.5 - fl_t * 0.5, 0, 0) * Rot(0, 90, 0) * Cylinder(r_fl, fl_t, align=(Align.CENTER, Align.CENTER, Align.CENTER))
        + Pos(0, 0, r_out - 2.0) * Cylinder(11.0, 22.0, align=(Align.CENTER, Align.CENTER, Align.MIN))
    )
    # Perforación axial completa + taladro del puerto de presión + 4 pernos por brida
    bore = Rot(0, 90, 0) * Cylinder(r_in, L + 10.0, align=(Align.CENTER, Align.CENTER, Align.CENTER))
    port_bore = Pos(0, 0, r_in * 0.5) * Cylinder(5.5, r_out + 26.0, align=(Align.CENTER, Align.CENTER, Align.MIN))
    conduit = tube - bore - port_bore

    bolt_r = r_out + (r_fl - r_out) * 0.55
    for end_x in (-L * 0.5 + fl_t * 0.5, L * 0.5 - fl_t * 0.5):
        for k in range(4):
            ang = k * math.pi * 0.5 + math.pi * 0.25
            hole = Pos(end_x, math.cos(ang) * bolt_r, math.sin(ang) * bolt_r) * Rot(0, 90, 0) * Cylinder(4.2, fl_t + 6.0, align=(Align.CENTER, Align.CENTER, Align.CENTER))
            conduit = conduit - hole

    # Empaque / junta elastomérica en un extremo como segundo componente
    gasket = (
        Pos(L * 0.5 + 2.0, 0, 0) * Rot(0, 90, 0) * Cylinder(r_fl * 0.96, 3.0, align=(Align.CENTER, Align.CENTER, Align.CENTER))
        - Pos(L * 0.5 + 2.0, 0, 0) * Rot(0, 90, 0) * Cylinder(r_in, 8.0, align=(Align.CENTER, Align.CENTER, Align.CENTER))
    )
    return [
        ("hydraulic_pipe", "Conducto hidráulico bridado con toma de presión", "#0284c7", [0.0, 0.0, 0.0], conduit),
        ("hydraulic_gasket", "Junta de estanqueidad", "#e8b86d", [0.9, 0.0, 0.0], gasket),
    ]


_SAFE_MATH_FUNCS: dict[str, Any] = {
    "sin": math.sin,
    "cos": math.cos,
    "tan": math.tan,
    "sqrt": math.sqrt,
    "abs": abs,
    "min": min,
    "max": max,
    "round": round,
    "floor": math.floor,
    "ceil": math.ceil,
    "radians": math.radians,
    "degrees": math.degrees,
}

_SAFE_MATH_CONSTS: dict[str, float] = {
    "pi": math.pi,
    "tau": math.tau,
    "e": math.e,
}


def _eval_ast_node(node: ast.AST, env: dict[str, float]) -> float:
    if isinstance(node, ast.Expression):
        return _eval_ast_node(node.body, env)
    if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
        return float(node.value)
    if isinstance(node, ast.Name):
        if node.id in env:
            return float(env[node.id])
        if node.id in _SAFE_MATH_CONSTS:
            return float(_SAFE_MATH_CONSTS[node.id])
        raise ValueError(f"Parámetro desconocido en expresión CAD: {node.id}")
    if isinstance(node, ast.UnaryOp):
        v = _eval_ast_node(node.operand, env)
        if isinstance(node.op, ast.UAdd):
            return +v
        if isinstance(node.op, ast.USub):
            return -v
        raise ValueError("Operador unario no permitido en expresión CAD")
    if isinstance(node, ast.BinOp):
        a = _eval_ast_node(node.left, env)
        b = _eval_ast_node(node.right, env)
        if isinstance(node.op, ast.Add):
            return a + b
        if isinstance(node.op, ast.Sub):
            return a - b
        if isinstance(node.op, ast.Mult):
            return a * b
        if isinstance(node.op, ast.Div):
            return a / (b if abs(b) > 1e-9 else 1e-9)
        if isinstance(node.op, ast.FloorDiv):
            return a // (b if abs(b) > 1e-9 else 1e-9)
        if isinstance(node.op, ast.Mod):
            return a % (b if abs(b) > 1e-9 else 1e-9)
        if isinstance(node.op, ast.Pow):
            return float(a ** max(-6.0, min(6.0, b)))
        raise ValueError("Operador binario no permitido en expresión CAD")
    if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id in _SAFE_MATH_FUNCS:
        args = [_eval_ast_node(arg, env) for arg in node.args]
        return float(_SAFE_MATH_FUNCS[node.func.id](*args))
    raise ValueError(f"Nodo AST no permitido en expresión CAD: {type(node).__name__}")


def _eval_num(val: Any, params: dict[str, float], default: float = 0.0, *, lo: float | None = None, hi: float | None = None) -> float:
    """Evalúa un número o una expresión aritmética segura con referencias `$param`."""
    if val is None:
        out = float(default)
    elif isinstance(val, (int, float)) and not isinstance(val, bool):
        out = float(val)
    elif isinstance(val, str):
        expr = val.strip()
        if not expr:
            out = float(default)
        else:
            # Convertir $param -> param para parseo AST limpio
            cleaned = re.sub(r"\$([A-Za-z_][A-Za-z0-9_]*)", r"\1", expr).replace("^", "**")
            tree = ast.parse(cleaned, mode="eval")
            out = _eval_ast_node(tree, params)
    else:
        out = float(default)
    if not math.isfinite(out):
        out = float(default)
    if lo is not None:
        out = max(lo, out)
    if hi is not None:
        out = min(hi, out)
    return float(out)


def _eval_vec3(val: Any, params: dict[str, float], default: tuple[float, float, float] = (0.0, 0.0, 0.0)) -> tuple[float, float, float]:
    if not isinstance(val, (list, tuple)) or len(val) < 3:
        return default
    return (
        _eval_num(val[0], params, default[0]),
        _eval_num(val[1], params, default[1]),
        _eval_num(val[2], params, default[2]),
    )


def _align_tuple(align_spec: Any) -> tuple[Align, Align, Align]:
    mode = str(align_spec or "center").strip().lower()
    if mode in {"bottom", "min_z", "base", "zmin"}:
        return (Align.CENTER, Align.CENTER, Align.MIN)
    if mode in {"top", "max_z", "zmax"}:
        return (Align.CENTER, Align.CENTER, Align.MAX)
    return (Align.CENTER, Align.CENTER, Align.CENTER)


def _build_spur_gear_solid(op: dict[str, Any], params: dict[str, float]) -> Any:
    """Construye un engranaje recto paramétrico real (perfil trapezoidal involutivo) como sólido B-Rep."""
    teeth = int(round(_eval_num(op.get("teeth"), params, 18.0, lo=6.0, hi=64.0)))
    pitch_d = _eval_num(op.get("pitch_d", op.get("diameter")), params, 0.0, lo=0.0, hi=400.0)
    module_mm = _eval_num(op.get("module_mm", op.get("module")), params, 3.0 if pitch_d <= 0 else pitch_d / teeth, lo=0.8, hi=20.0)
    if pitch_d <= 0:
        pitch_d = module_mm * teeth
    else:
        module_mm = pitch_d / teeth

    thickness = _eval_num(op.get("thickness", op.get("h")), params, 12.0, lo=2.0, hi=120.0)
    bore_d = _eval_num(op.get("bore_d", op.get("bore")), params, pitch_d * 0.24, lo=0.0, hi=pitch_d * 0.72)
    hub_d = _eval_num(op.get("hub_d"), params, max(bore_d * 1.9, pitch_d * 0.42) if bore_d > 0 else 0.0, lo=0.0, hi=pitch_d * 0.85)
    hub_h = _eval_num(op.get("hub_h"), params, thickness * 0.45 if hub_d > 0 else 0.0, lo=0.0, hi=80.0)

    r_pitch = pitch_d * 0.5
    r_add = r_pitch + 0.95 * module_mm
    r_root = max(2.0, r_pitch - 1.15 * module_mm)
    step_ang = (2.0 * math.pi) / teeth

    pts: list[tuple[float, float]] = []
    for k in range(teeth):
        a0 = k * step_ang
        # 4 vértices por diente: raíz izq -> cresta izq -> cresta der -> raíz der
        angles_radii = [
            (a0 + 0.00 * step_ang, r_root),
            (a0 + 0.14 * step_ang, r_root),
            (a0 + 0.24 * step_ang, r_add),
            (a0 + 0.42 * step_ang, r_add),
            (a0 + 0.52 * step_ang, r_root),
        ]
        for ang, rad in angles_radii:
            pts.append((rad * math.cos(ang), rad * math.sin(ang)))

    with BuildPart() as bp:
        with BuildSketch(Plane.XY):
            Polygon(pts, align=None)
        extrude(amount=thickness)
    gear = bp.part

    if hub_d > max(4.0, bore_d + 2.5) and hub_h > 0.5:
        gear = gear + Pos(0, 0, thickness) * Cylinder(hub_d * 0.5, hub_h, align=(Align.CENTER, Align.CENTER, Align.MIN))
    if bore_d > 1.0 and bore_d < r_root * 1.75:
        gear = gear - Pos(0, 0, -2.0) * Cylinder(bore_d * 0.5, thickness + hub_h + 6.0, align=(Align.CENTER, Align.CENTER, Align.MIN))

    if str(op.get("align") or "center").strip().lower() == "center":
        gear = Pos(0, 0, -0.5 * thickness) * gear
    return gear


def _build_primitive(op: dict[str, Any], params: dict[str, float]) -> Any | None:
    kind = str(op.get("op") or op.get("type") or "box").strip().lower()
    al = _align_tuple(op.get("align"))

    if kind == "box":
        sx = _eval_num(op.get("x", op.get("length", op.get("w"))), params, 40.0, lo=0.5, hi=800.0)
        sy = _eval_num(op.get("y", op.get("width", op.get("d"))), params, 40.0, lo=0.5, hi=800.0)
        sz = _eval_num(op.get("z", op.get("height", op.get("h"))), params, 20.0, lo=0.5, hi=800.0)
        return Box(sx, sy, sz, align=al)

    if kind == "cylinder":
        if "d" in op or "diameter" in op:
            r = _eval_num(op.get("d", op.get("diameter")), params, 30.0, lo=0.8, hi=800.0) * 0.5
        else:
            r = _eval_num(op.get("r", op.get("radius")), params, 15.0, lo=0.4, hi=400.0)
        h = _eval_num(op.get("h", op.get("height")), params, 30.0, lo=0.5, hi=800.0)
        return Cylinder(r, h, align=al)

    if kind in {"tube", "pipe", "ring", "hollow_cylinder"}:
        if "outer_d" in op:
            r_out = _eval_num(op.get("outer_d"), params, 50.0, lo=2.0, hi=800.0) * 0.5
        else:
            r_out = _eval_num(op.get("outer_r", op.get("r")), params, 25.0, lo=1.0, hi=400.0)
        if "inner_d" in op:
            r_in = _eval_num(op.get("inner_d"), params, r_out * 1.2, lo=0.4, hi=r_out * 1.92) * 0.5
        else:
            r_in = _eval_num(op.get("inner_r"), params, r_out * 0.65, lo=0.2, hi=r_out * 0.96)
        h = _eval_num(op.get("h", op.get("height")), params, 40.0, lo=0.5, hi=800.0)
        outer = Cylinder(r_out, h, align=al)
        inner = Cylinder(min(r_in, r_out - 0.4), h + 4.0, align=al)
        return outer - inner

    if kind == "cone":
        if "d1" in op:
            r1 = _eval_num(op.get("d1"), params, 40.0, lo=0.5, hi=800.0) * 0.5
        else:
            r1 = _eval_num(op.get("r1", op.get("bottom_r")), params, 20.0, lo=0.25, hi=400.0)
        if "d2" in op:
            r2 = _eval_num(op.get("d2"), params, 16.0, lo=0.0, hi=800.0) * 0.5
        else:
            r2 = _eval_num(op.get("r2", op.get("top_r")), params, 8.0, lo=0.0, hi=400.0)
        h = _eval_num(op.get("h", op.get("height")), params, 30.0, lo=0.5, hi=800.0)
        return Cone(r1, r2, h, align=al)

    if kind == "sphere":
        if "d" in op or "diameter" in op:
            r = _eval_num(op.get("d", op.get("diameter")), params, 40.0, lo=1.0, hi=600.0) * 0.5
        else:
            r = _eval_num(op.get("r", op.get("radius")), params, 20.0, lo=0.5, hi=300.0)
        return Sphere(r)

    if kind == "torus":
        major_r = _eval_num(op.get("major_r", op.get("R")), params, 30.0, lo=2.0, hi=350.0)
        minor_r = _eval_num(op.get("minor_r", op.get("r")), params, min(8.0, major_r * 0.3), lo=0.5, hi=major_r * 0.90)
        return Torus(major_r, minor_r)

    if kind in {"polygon_prism", "prism", "hex_prism", "nut_blank"}:
        sides = int(round(_eval_num(op.get("sides"), params, 6.0, lo=3.0, hi=24.0)))
        if "across_flats" in op or "af" in op:
            af = _eval_num(op.get("across_flats", op.get("af")), params, 24.0, lo=3.0, hi=400.0)
            rad = af / (2.0 * math.cos(math.pi / sides))
        elif "d" in op or "diameter" in op:
            rad = _eval_num(op.get("d", op.get("diameter")), params, 30.0, lo=2.0, hi=600.0) * 0.5
        else:
            rad = _eval_num(op.get("radius", op.get("r")), params, 18.0, lo=1.0, hi=300.0)
        h = _eval_num(op.get("h", op.get("height")), params, 15.0, lo=0.5, hi=600.0)
        with BuildPart() as bp:
            with BuildSketch(Plane.XY):
                RegularPolygon(radius=rad, side_count=sides)
            extrude(amount=h)
        shp = bp.part
        if al[2] == Align.CENTER:
            shp = Pos(0, 0, -0.5 * h) * shp
        elif al[2] == Align.MAX:
            shp = Pos(0, 0, -h) * shp
        return shp

    if kind in {"gear", "spur_gear"}:
        return _build_spur_gear_solid(op, params)

    if kind == "sketch_extrude":
        raw_pts = op.get("points") or [[0, 0], [30, 0], [30, 20], [0, 20]]
        pts = [(_eval_num(pt[0], params), _eval_num(pt[1], params)) for pt in raw_pts if isinstance(pt, (list, tuple)) and len(pt) >= 2]
        if len(pts) < 3:
            raise ValueError("sketch_extrude requiere al menos 3 puntos.")
        pl_name = str(op.get("plane") or "XY").strip().upper()
        plane = {"XY": Plane.XY, "XZ": Plane.XZ, "YZ": Plane.YZ}.get(pl_name, Plane.XY)
        amt = _eval_num(op.get("amount", op.get("h")), params, 10.0, lo=0.5, hi=600.0)
        both = bool(op.get("both", False))
        with BuildPart() as bp:
            with BuildSketch(plane):
                Polygon(pts, align=None)
            extrude(amount=amt, both=both)
        return bp.part

    if kind == "revolve":
        raw_pts = op.get("points") or [[5, 0], [20, 0], [16, 25], [5, 25]]
        pts = [(max(0.0, _eval_num(pt[0], params)), _eval_num(pt[1], params)) for pt in raw_pts if isinstance(pt, (list, tuple)) and len(pt) >= 2]
        if len(pts) < 3:
            raise ValueError("revolve requiere al menos 3 puntos.")
        # Asegurar radio positivo en al menos un punto para evitar degeneración OCCT
        if max(x for x, _ in pts) < 0.25:
            raise ValueError("revolve requiere radios > 0.")
        ang = _eval_num(op.get("angle"), params, 360.0, lo=10.0, hi=360.0)
        with BuildPart() as bp:
            with BuildSketch(Plane.XZ):
                Polygon(pts, align=None)
            revolve(axis=Axis.Z, revolution_arc=ang)
        return bp.part

    if kind == "loft":
        sections = op.get("sections") or []
        if len(sections) < 2:
            raise ValueError("loft requiere al menos 2 secciones.")
        with BuildPart() as bp:
            for sec in sections[:8]:
                z_val = _eval_num(sec.get("z"), params, 0.0)
                s_kind = str(sec.get("shape") or "circle").strip().lower()
                with BuildSketch(Plane.XY.offset(z_val)):
                    if s_kind == "rect":
                        rw = _eval_num(sec.get("w", sec.get("x")), params, 30.0, lo=1.0, hi=600.0)
                        rh = _eval_num(sec.get("h", sec.get("y")), params, 30.0, lo=1.0, hi=600.0)
                        Rectangle(rw, rh)
                    elif s_kind == "polygon":
                        ns = int(round(_eval_num(sec.get("sides"), params, 6.0, lo=3.0, hi=24.0)))
                        rad = _eval_num(sec.get("r", sec.get("radius")), params, 15.0, lo=0.6, hi=300.0)
                        RegularPolygon(radius=rad, side_count=ns)
                    else:
                        if "d" in sec:
                            rad = _eval_num(sec.get("d"), params, 30.0, lo=1.0, hi=600.0) * 0.5
                        else:
                            rad = _eval_num(sec.get("r", sec.get("radius")), params, 15.0, lo=0.5, hi=300.0)
                        Circle(rad)
            loft()
        return bp.part

    return None


def _expand_and_transform_op(op: dict[str, Any], shp: Any, params: dict[str, float]) -> list[Any]:
    """Aplica posición/rotación y patrones (polar_count, linear_count, grid) a un sólido B-Rep."""
    px, py, pz = _eval_vec3(op.get("pos"), params, (0.0, 0.0, 0.0))
    rx, ry, rz = _eval_vec3(op.get("rot"), params, (0.0, 0.0, 0.0))

    # 1. Patrón polar (ej. pernos circulares, aspas de hélice, aletas radiales)
    polar_n = int(round(_eval_num(op.get("polar_count"), params, 0.0, lo=0.0, hi=48.0)))
    if polar_n >= 2:
        p_rad = _eval_num(op.get("polar_radius"), params, 0.0, lo=0.0, hi=400.0)
        p_start = _eval_num(op.get("polar_start_deg"), params, 0.0)
        p_arc = _eval_num(op.get("polar_arc_deg"), params, 360.0, lo=10.0, hi=360.0)
        p_axis = str(op.get("polar_axis") or "Z").strip().upper()
        p_rot = op.get("polar_rotate", True) is not False
        out_list: list[Any] = []
        base_local = Rot(rx, ry, rz) * shp
        for i in range(polar_n):
            frac = i / polar_n if abs(p_arc - 360.0) < 1e-3 else i / max(1, polar_n - 1)
            ang_deg = p_start + frac * p_arc
            ang_rad = math.radians(ang_deg)
            if p_axis == "X":
                inst = Pos(px, py + p_rad * math.cos(ang_rad), pz + p_rad * math.sin(ang_rad)) * (Rot(ang_deg, 0, 0) if p_rot else Pos(0, 0, 0)) * base_local
            elif p_axis == "Y":
                inst = Pos(px + p_rad * math.cos(ang_rad), py, pz + p_rad * math.sin(ang_rad)) * (Rot(0, ang_deg, 0) if p_rot else Pos(0, 0, 0)) * base_local
            else:
                inst = Pos(px + p_rad * math.cos(ang_rad), py + p_rad * math.sin(ang_rad), pz) * (Rot(0, 0, ang_deg) if p_rot else Pos(0, 0, 0)) * base_local
            out_list.append(inst)
        return out_list

    # 2. Patrón lineal (ej. aletas de disipador, pilares, ranuras paralelas)
    lin_n = int(round(_eval_num(op.get("linear_count"), params, 0.0, lo=0.0, hi=40.0)))
    if lin_n >= 2:
        dx, dy, dz = _eval_vec3(op.get("linear_step"), params, (10.0, 0.0, 0.0))
        centered = op.get("linear_centered", True) is not False
        offset0 = -0.5 * (lin_n - 1) if centered else 0.0
        base = Rot(rx, ry, rz) * shp
        return [
            Pos(px + (offset0 + i) * dx, py + (offset0 + i) * dy, pz + (offset0 + i) * dz) * base
            for i in range(lin_n)
        ]

    # 3. Patrón en rejilla 2D (ej. 4 patas de mesa, 4 perforaciones de placa, matriz de postes)
    grid = op.get("grid")
    if isinstance(grid, dict):
        nx = int(round(_eval_num(grid.get("nx"), params, 2.0, lo=1.0, hi=12.0)))
        ny = int(round(_eval_num(grid.get("ny"), params, 2.0, lo=1.0, hi=12.0)))
        gx = _eval_num(grid.get("dx"), params, 30.0)
        gy = _eval_num(grid.get("dy"), params, 30.0)
        base = Rot(rx, ry, rz) * shp
        out_g: list[Any] = []
        for ix in range(nx):
            ox = (ix - 0.5 * (nx - 1)) * gx
            for iy in range(ny):
                oy = (iy - 0.5 * (ny - 1)) * gy
                out_g.append(Pos(px + ox, py + oy, pz) * base)
        return out_g

    return [Pos(px, py, pz) * Rot(rx, ry, rz) * shp]


def _apply_boolean_safe(acc: Any, shp: Any, mode: str) -> Any:
    """Ejecuta unión/corte/intersección B-Rep con recuperación ante degeneraciones coplanares."""
    if acc is None:
        return shp if mode != "cut" else None
    try:
        if mode == "cut":
            return acc - shp
        if mode == "intersect":
            return acc & shp
        return acc + shp
    except Exception:
        # Micro-desplazamiento de 0.02 mm resuelve caras coplanares exactas en OpenCascade
        shifted = Pos(0.017, -0.013, 0.019) * shp
        if mode == "cut":
            return acc - shifted
        if mode == "intersect":
            return acc & shifted
        return acc + shifted


def _compile_op_list(ops: list[dict[str, Any]], params: dict[str, float]) -> Any:
    acc: Any = None
    for op in ops:
        if not isinstance(op, dict):
            continue
        mode = str(op.get("mode") or "union").strip().lower()
        prim = _build_primitive(op, params)
        if prim is None:
            continue
        instances = _expand_and_transform_op(op, prim, params)
        for inst in instances:
            try:
                acc = _apply_boolean_safe(acc, inst, mode)
            except Exception:
                # Si una operación booleana secundaria falla sobre un sólido ya válido, continuar sin abortar
                if acc is None:
                    raise
    return acc


def _build_custom_parametric(spec: dict[str, Any], p: dict[str, float]) -> list[tuple[str, str, str, list[float], Any]]:
    """Compila ensamblajes y operaciones CAD paramétricas declarativas (`seraph.cad.dsl.v1`)."""
    palette = ["#38bdf8", "#0284c7", "#64748b", "#e8b86d", "#0e7490", "#34d399", "#f59e0b"]
    comp_specs = spec.get("components")
    if isinstance(comp_specs, list) and comp_specs:
        built: list[tuple[str, str, str, list[float], Any]] = []
        for idx, cspec in enumerate(comp_specs):
            if not isinstance(cspec, dict):
                continue
            c_ops = cspec.get("operations") or []
            if not c_ops:
                continue
            shp = _compile_op_list(c_ops, p)
            if shp is None:
                continue
            try:
                if abs(float(shp.volume)) < 1e-3:
                    continue
            except Exception:
                pass
            ev = cspec.get("explode_vec")
            evec = [float(ev[0]), float(ev[1]), float(ev[2])] if isinstance(ev, (list, tuple)) and len(ev) >= 3 else [0.0, round(0.45 * idx, 2), 0.0]
            built.append((
                str(cspec.get("id") or f"comp_{idx}"),
                str(cspec.get("name") or f"Componente {idx + 1}"),
                str(cspec.get("color") or palette[idx % len(palette)]),
                evec,
                shp,
            ))
        if built:
            return built

    ops = spec.get("operations") or []
    if not ops:
        # Fallback mínimo solo cuando no llegaron operaciones
        d = float(p.get("diameter_mm", p.get("length_mm", 60.0)))
        h = float(p.get("height_mm", 40.0))
        bore = float(p.get("bore_mm", d * 0.42))
        part = Cylinder(d * 0.5, h, align=(Align.CENTER, Align.CENTER, Align.MIN))
        if bore > 1.0 and bore < d - 3.0:
            part = part - Cylinder(bore * 0.5, h + 4.0, align=(Align.CENTER, Align.CENTER, Align.MIN))
        return [("custom_part", str(spec.get("title") or "Pieza CAD paramétrica"), "#38bdf8", [0.0, 0.0, 0.0], part)]

    components: list[tuple[str, str, str, list[float], Any]] = []
    acc: Any = None
    for idx, op in enumerate(ops):
        if not isinstance(op, dict):
            continue
        mode = str(op.get("mode") or "union").strip().lower()
        prim = _build_primitive(op, p)
        if prim is None:
            continue
        instances = _expand_and_transform_op(op, prim, p)
        if mode == "component":
            comp_shp: Any = None
            for inst in instances:
                comp_shp = _apply_boolean_safe(comp_shp, inst, "union")
            if comp_shp is not None:
                ev = op.get("explode_vec")
                evec = [float(ev[0]), float(ev[1]), float(ev[2])] if isinstance(ev, (list, tuple)) and len(ev) >= 3 else [0.0, round(0.4 * idx, 2), 0.0]
                components.append((
                    str(op.get("id") or f"comp_{idx}"),
                    str(op.get("name") or f"Componente {idx + 1}"),
                    str(op.get("color") or palette[idx % len(palette)]),
                    evec,
                    comp_shp,
                ))
        else:
            for inst in instances:
                try:
                    acc = _apply_boolean_safe(acc, inst, mode)
                except Exception:
                    if acc is None:
                        raise

    if acc is not None:
        components.insert(0, ("custom_main", str(spec.get("title") or "Cuerpo principal CAD"), "#38bdf8", [0.0, 0.0, 0.0], acc))
    return components


def build_cad_model(request: dict[str, Any]) -> dict[str, Any]:
    template = str(request.get("template") or "custom_cad")
    params = {k: float(v["value"] if isinstance(v, dict) else v) for k, v in (request.get("parameters") or {}).items()}
    out_dir = Path(request["export_dir"]).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    model_id = str(request.get("model_id") or "cad_model")
    tolerance = float(request.get("tessellation_tol") or 0.25)

    builders = {
        "raspberry_pi_case": _build_raspberry_pi_case,
        "four_hole_bracket": _build_four_hole_bracket,
        "robotic_arm": _build_robotic_arm,
        "holographic_capsule_joint": _build_holographic_capsule_joint,
        "hydraulic_conduit": _build_hydraulic_conduit,
    }
    if template in builders:
        parts = builders[template](params)
    else:
        parts = _build_custom_parametric(request, params)

    if not parts:
        raise ValueError("El generador CAD no produjo ningún sólido B-Rep válido.")

    compound = Compound(children=[s for _, _, _, _, s in parts])
    step_path = out_dir / f"{model_id}.step"
    stl_path = out_dir / f"{model_id}.stl"
    export_step(compound, str(step_path))
    export_stl(compound, str(stl_path), tolerance=max(0.05, tolerance * 0.5))

    # Calcular centro global y escala visual (mm -> unidades Three.js ~radio 2.5) manteniendo cotas reales en mm
    raw_meshes = [
        _shape_to_mesh(shp, comp_id=cid, name=cname, color=col, explode_vec=evec, tolerance=tolerance)
        for cid, cname, col, evec, shp in parts
    ]
    all_v = np.vstack([m["vertices_mm"] for m in raw_meshes if m["vertices_mm"].size])
    vmin = all_v.min(axis=0)
    vmax = all_v.max(axis=0)
    center = 0.5 * (vmin + vmax)
    max_span = float(max(np.max(vmax - vmin), 1.0))
    vis_scale = 4.6 / max_span  # unidades Three.js por mm

    geometries: list[dict[str, Any]] = []
    components_meta: list[dict[str, Any]] = []
    total_vol = 0.0
    total_area = 0.0
    total_tris = 0

    for m in raw_meshes:
        v_mm = m["vertices_mm"]
        # Mapear CAD (X, Y, Z_up) -> Three.js (X, Z_up, -Y) centrado
        centered = (v_mm - center) * vis_scale
        v_three = np.stack([centered[:, 0], centered[:, 2], -centered[:, 1]], axis=-1)
        bm = m["brep_metrics"]
        total_vol += bm["volume_mm3"]
        total_area += bm["area_mm2"]
        total_tris += bm["triangles"]

        geometries.append({
            "id": m["id"],
            "kind": "mesh",
            "name": m["name"],
            "color": m["color"],
            "vertices": np.round(v_three.reshape(-1), 4).tolist(),
            "indices": m["indices"],
            "explode_vec": m["explode_vec"],
            "material": {"color": m["color"], "roughness": 0.32, "metalness": 0.42, "wireframe_overlay": False, "double_sided": False},
            "metadata": {"brep_metrics": bm},
        })
        components_meta.append({
            "id": m["id"],
            "name": m["name"],
            "color": m["color"],
            "visible": True,
            **bm,
        })

    return {
        "ok": True,
        "engine": f"build123d {getattr(bd, '__version__', '0.14')} (OpenCascade OCCT B-Rep)",
        "model_id": model_id,
        "geometries": geometries,
        "components": components_meta,
        "units": "mm",
        "vis_scale_units_per_mm": round(vis_scale, 6),
        "origin_center_mm": [round(float(x), 3) for x in center],
        "overall_bbox_mm": {
            "min": [round(float(x), 3) for x in vmin],
            "max": [round(float(x), 3) for x in vmax],
            "size": [round(float(x), 3) for x in (vmax - vmin)],
        },
        "total_volume_mm3": round(total_vol, 3),
        "total_area_mm2": round(total_area, 3),
        "total_triangles": total_tris,
        "exports": {
            "step_path": str(step_path),
            "step_bytes": step_path.stat().st_size,
            "stl_path": str(stl_path),
            "stl_bytes": stl_path.stat().st_size,
        },
    }


if __name__ == "__main__":
    if "--serve" in sys.argv:
        # Modo trabajador persistente aislado (evita recargar OCCT DLLs en cada ajuste de parámetro)
        for raw_line in sys.stdin:
            line = raw_line.strip()
            if not line:
                continue
            if line == "__QUIT__":
                break
            req: dict[str, Any] = {}
            try:
                req = json.loads(line)
                out = build_cad_model(req)
                res_path = req.get("result_json_path")
                if res_path:
                    Path(res_path).write_text(json.dumps(out, ensure_ascii=False), encoding="utf-8")
                sys.stdout.write("__SERAPH_CAD_OK__\n")
                sys.stdout.flush()
            except Exception as exc:
                err_obj = {"ok": False, "error_type": type(exc).__name__, "error": str(exc)}
                res_path = req.get("result_json_path") if isinstance(req, dict) else None
                if res_path:
                    try:
                        Path(res_path).write_text(json.dumps(err_obj, ensure_ascii=False), encoding="utf-8")
                    except Exception:
                        pass
                sys.stdout.write("__SERAPH_CAD_ERR__\n")
                sys.stdout.flush()
        sys.exit(0)

    req = {}
    try:
        req = json.loads(sys.stdin.buffer.read().decode("utf-8"))
        out = build_cad_model(req)
        res_path = req.get("result_json_path")
        if res_path:
            Path(res_path).write_text(json.dumps(out, ensure_ascii=False), encoding="utf-8")
        else:
            sys.stdout.write(json.dumps(out, ensure_ascii=False))
    except Exception as exc:
        err_obj = {"ok": False, "error_type": type(exc).__name__, "error": str(exc)}
        res_path = req.get("result_json_path") if isinstance(req, dict) else None
        if res_path:
            try:
                Path(res_path).write_text(json.dumps(err_obj, ensure_ascii=False), encoding="utf-8")
            except Exception:
                pass
        else:
            sys.stdout.write(json.dumps(err_obj, ensure_ascii=False))
        sys.exit(2)
