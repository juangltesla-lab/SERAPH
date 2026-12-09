"""SERAPH CAD Isolated Worker — Motor paramétrico B-Rep sobre build123d / OpenCascade OCCT.

Se ejecuta como subproceso aislado (nunca bloquea FastAPI ni el bucle conversacional):
- Construye geometría CAD B-Rep exacta (croquis, extrusiones, revoluciones, operaciones
  booleanas, patrones de perforación y ensamblajes multi-componente).
- Separa explícitamente la geometría CAD exacta (exportada a STEP ISO-10303 y STL) de las
  mallas trianguladas de visualización (`seraph.sci3d.v1`) con vectores de vista explosionada.
- Valida volumen, área superficial y bounding box exactos en milímetros (mm).
"""
from __future__ import annotations

import json
import math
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
    Rot,
    export_step,
    export_stl,
    extrude,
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


def _build_custom_parametric(spec: dict[str, Any], p: dict[str, float]) -> list[tuple[str, str, str, list[float], Any]]:
    """Compila una lista arbitraria de operaciones CAD declarativas (croquis, extrusiones, revoluciones, booleanos)."""
    ops = spec.get("operations") or []
    if not ops:
        # Pieza paramétrica genérica: bloque o cilindro con taladro central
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
        kind = str(op.get("op") or "box").lower()
        mode = str(op.get("mode") or "union").lower()
        pos = op.get("pos") or [0.0, 0.0, 0.0]
        rot = op.get("rot") or [0.0, 0.0, 0.0]

        if kind == "box":
            shp = Box(float(op.get("x", 40)), float(op.get("y", 40)), float(op.get("z", 20)))
        elif kind == "cylinder":
            shp = Cylinder(float(op.get("r", 15)), float(op.get("h", 30)))
        elif kind == "cone":
            shp = Cone(float(op.get("r1", 20)), float(op.get("r2", 8)), float(op.get("h", 30)))
        elif kind == "sketch_extrude":
            pts = op.get("points") or [[0, 0], [30, 0], [30, 20], [0, 20]]
            with BuildPart() as bp:
                with BuildSketch():
                    Polygon([(float(a), float(b)) for a, b in pts], align=None)
                extrude(amount=float(op.get("amount", 10.0)))
            shp = bp.part
        elif kind == "revolve":
            pts = op.get("points") or [[5, 0], [20, 0], [16, 25], [5, 25]]
            with BuildPart() as bp:
                with BuildSketch(Plane.XZ):
                    Polygon([(float(a), float(b)) for a, b in pts], align=None)
                revolve(axis=Axis.Z, revolution_arc=float(op.get("angle", 360.0)))
            shp = bp.part
        else:
            continue

        shp = Pos(float(pos[0]), float(pos[1]), float(pos[2])) * Rot(float(rot[0]), float(rot[1]), float(rot[2])) * shp
        if mode == "component":
            components.append((
                str(op.get("id") or f"comp_{idx}"),
                str(op.get("name") or f"Componente {idx + 1}"),
                str(op.get("color") or "#38bdf8"),
                list(op.get("explode_vec") or [0.0, 0.4 * idx, 0.0]),
                shp,
            ))
        elif acc is None:
            acc = shp
        elif mode == "cut":
            acc = acc - shp
        elif mode == "intersect":
            acc = acc & shp
        else:
            acc = acc + shp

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
