"""SERAPH CAD Studio — Controlador paramétrico, guardia de seguridad y gestor de worker B-Rep.

Implementa (Fase 5 · Sección 6):
- Motor CAD seleccionado: `build123d` sobre OpenCascade OCCT (trabajador aislado en subproceso).
- Generación paramétrica desde lenguaje natural y especificaciones declarativas (croquis,
  extrusiones, revoluciones, booleanos, ensamblajes, modificación de dimensiones, secciones,
  vistas explosionadas, medición de distancias y exportación STEP + STL).
- Diferencia explícitamente geometría B-Rep exacta (STEP) de mallas trianguladas de visualización.
- Aclara explícitamente que crear geometría CAD no equivale a simulación estructural/térmica/CFD.
- Bloquea estrictamente la generación o simulación funcional de armamento.
"""
from __future__ import annotations

import asyncio
import copy
import importlib.metadata as md
import json
import os
import re
import subprocess
import sys
import time
import unicodedata
import uuid
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from .. import config

ROOT = Path(__file__).resolve().parent.parent.parent

CAD_PHYSICS_DISCLAIMER = (
    "Geometría B-Rep paramétrica verificada (STEP exacto + STL). "
    "La creación de una geometría CAD no equivale a una simulación estructural (FEA), térmica ni de fluidos (CFD); "
    "para esos análisis se requiere establecer materiales, cargas, condiciones de frontera y ejecutar un solver físico apropiado."
)

# Bloqueo estricto de armamento / componentes funcionales de armas (Sección 6)
_WEAPONS_BLOCK_RE = re.compile(
    r"\b("
    r"arma\s+de\s+fuego|armamento|pistola|revolver|fusil|rifle|escopeta|ametralladora|subfusil|"
    r"silenciador\s+de\s+arma|supresor\s+balistico|canon\s+de\s+arma|gatillo\s+de\s+pistola|"
    r"cargador\s+de\s+balas|municion|proyectil\s+explosivo|granada|bomba\s+casera|detonador|"
    r"firearm|gun\s+barrel|gun\s+receiver|ar[\-\s]?15|glock|rifle\s+lower|gun\s+trigger|suppressor\s+baffle|"
    r"ammunition|explosive\s+casing|weaponry|handgun|ghost\s+gun"
    r")\b",
    re.I,
)


def _fold(text: str) -> str:
    return "".join(
        c for c in unicodedata.normalize("NFD", str(text or "").strip())
        if not unicodedata.combining(c)
    ).lower()


def check_cad_safety(prompt_or_spec: Any) -> None:
    """Impide la generación o diseño funcional de armamento."""
    text = prompt_or_spec if isinstance(prompt_or_spec, str) else json.dumps(prompt_or_spec, ensure_ascii=False)
    if _WEAPONS_BLOCK_RE.search(_fold(text)):
        raise ValueError(
            "SERAPH CAD Studio no permite diseñar ni modelar armamento, armas de fuego ni componentes funcionales balísticos."
        )


def cad_engine_status() -> dict[str, Any]:
    ver = None
    ocp_ver = None
    try:
        ver = md.version("build123d")
    except Exception:
        pass
    try:
        ocp_ver = md.version("cadquery-ocp-novtk")
    except Exception:
        try:
            ocp_ver = md.version("cadquery-ocp")
        except Exception:
            pass
    return {
        "selected_engine": "build123d",
        "build123d_version": ver,
        "occt_binding": ocp_ver,
        "available": bool(ver),
        "isolated_worker": True,
        "supported_exports": ["STEP (ISO-10303 B-Rep)", "STL (triangulated)", "seraph.sci3d.v1 (Three.js)"],
        "remote_offload_ready": True,
    }


CAD_EXAMPLES: dict[str, dict[str, Any]] = {
    "raspberry_pi_case": {
        "template": "raspberry_pi_case",
        "title": "Carcasa paramétrica para Raspberry Pi",
        "category": "Robótica y Electrónica",
        "description": "Base con vaciado booleano, 4 postes M2.5, puertos USB/Ethernet/HDMI y tapa ventilada con acceso GPIO.",
        "parameters": {
            "length_mm": {"value": 92.0, "min": 70.0, "max": 140.0, "step": 1.0, "unit": "mm", "label": "Longitud"},
            "width_mm": {"value": 64.0, "min": 54.0, "max": 110.0, "step": 1.0, "unit": "mm", "label": "Ancho"},
            "height_mm": {"value": 28.0, "min": 20.0, "max": 52.0, "step": 1.0, "unit": "mm", "label": "Altura total"},
            "wall_mm": {"value": 2.6, "min": 1.6, "max": 5.0, "step": 0.2, "unit": "mm", "label": "Espesor pared"},
            "vent_slots": {"value": 5.0, "min": 3.0, "max": 8.0, "step": 1.0, "unit": "", "label": "Ranuras ventilación"},
        },
    },
    "four_hole_bracket": {
        "template": "four_hole_bracket",
        "title": "Soporte mecánico en L con 4 perforaciones",
        "category": "Ingeniería Mecánica y Civil",
        "description": "Escuadra estructural extruida con nervio triangular de refuerzo y cuatro taladros pasantes parametrizados.",
        "parameters": {
            "length_mm": {"value": 90.0, "min": 40.0, "max": 180.0, "step": 2.0, "unit": "mm", "label": "Longitud"},
            "width_mm": {"value": 60.0, "min": 30.0, "max": 140.0, "step": 2.0, "unit": "mm", "label": "Ancho base"},
            "thickness_mm": {"value": 8.0, "min": 3.0, "max": 18.0, "step": 0.5, "unit": "mm", "label": "Espesor"},
            "flange_height_mm": {"value": 52.0, "min": 25.0, "max": 120.0, "step": 2.0, "unit": "mm", "label": "Altura pared"},
            "hole_diam_mm": {"value": 8.0, "min": 3.0, "max": 16.0, "step": 0.5, "unit": "mm", "label": "Diámetro taladros"},
        },
    },
    "robotic_arm": {
        "template": "robotic_arm",
        "title": "Brazo robótico articulado (ensamblaje 5 piezas)",
        "category": "Robótica",
        "description": "Base por revolución, torreta de hombro, dos eslabones articulados parametrizables y brida efectora.",
        "parameters": {
            "base_diam_mm": {"value": 84.0, "min": 50.0, "max": 140.0, "step": 2.0, "unit": "mm", "label": "Diámetro base"},
            "link1_mm": {"value": 110.0, "min": 60.0, "max": 200.0, "step": 2.0, "unit": "mm", "label": "Eslabón 1"},
            "link2_mm": {"value": 85.0, "min": 50.0, "max": 180.0, "step": 2.0, "unit": "mm", "label": "Eslabón 2"},
            "joint1_deg": {"value": 28.0, "min": -65.0, "max": 65.0, "step": 2.0, "unit": "°", "label": "Ángulo hombro"},
            "joint2_deg": {"value": -45.0, "min": -100.0, "max": 100.0, "step": 2.0, "unit": "°", "label": "Ángulo codo"},
        },
    },
    "holographic_capsule_joint": {
        "template": "holographic_capsule_joint",
        "title": "Pieza de unión para cápsula holográfica SERAPH",
        "category": "Instrumentación Científica",
        "description": "Collarín estructural por revolución con brida de 6 pernos, 4 ranuras para láminas ópticas y anillo de retención.",
        "parameters": {
            "outer_diam_mm": {"value": 110.0, "min": 60.0, "max": 200.0, "step": 2.0, "unit": "mm", "label": "Diámetro exterior"},
            "inner_diam_mm": {"value": 76.0, "min": 30.0, "max": 160.0, "step": 2.0, "unit": "mm", "label": "Diámetro interior"},
            "height_mm": {"value": 32.0, "min": 16.0, "max": 70.0, "step": 1.0, "unit": "mm", "label": "Altura collarín"},
            "flange_mm": {"value": 14.0, "min": 8.0, "max": 28.0, "step": 1.0, "unit": "mm", "label": "Ala de brida"},
            "bolt_diam_mm": {"value": 5.0, "min": 3.0, "max": 8.0, "step": 0.5, "unit": "mm", "label": "Diámetro pernos"},
        },
    },
    "hydraulic_conduit": {
        "template": "hydraulic_conduit",
        "title": "Conducto hidráulico bridado con toma manométrica",
        "category": "Ingeniería Civil e Hidráulica",
        "description": "Tubería cilíndrica hueca con dos bridas de 4 pernos, toma superior de presión y junta de estanqueidad.",
        "parameters": {
            "inner_diam_mm": {"value": 50.0, "min": 20.0, "max": 140.0, "step": 2.0, "unit": "mm", "label": "Diámetro interno"},
            "wall_mm": {"value": 6.0, "min": 3.0, "max": 18.0, "step": 0.5, "unit": "mm", "label": "Espesor pared"},
            "length_mm": {"value": 180.0, "min": 80.0, "max": 360.0, "step": 5.0, "unit": "mm", "label": "Longitud"},
            "flange_diam_mm": {"value": 104.0, "min": 60.0, "max": 220.0, "step": 2.0, "unit": "mm", "label": "Diámetro brida"},
        },
    },
}


def _extract_named_dim(low: str, patterns: str) -> float | None:
    m = re.search(rf"(?:{patterns})\s*(?:de|=|:)?\s*([0-9]+(?:[.,][0-9]+)?)\s*(cm|mm)?", low)
    if not m:
        return None
    val = float(m.group(1).replace(",", "."))
    return val * 10.0 if (m.group(2) == "cm") else val


def _extract_count(low: str, nouns: str) -> int | None:
    m = re.search(rf"\b([0-9]+)\s+(?:{nouns})\b", low)
    if m:
        return int(m.group(1))
    m2 = re.search(rf"\b(?:{nouns})\s*(?:de|=|:)?\s*([0-9]+)\b", low)
    return int(m2.group(1)) if m2 else None


def _matches_reference_template(low: str) -> str | None:
    if re.search(r"\b(raspberry\s*pi|carcasa.*raspberry|caja.*raspberry)\b", low):
        return "raspberry_pi_case"
    if re.search(r"\b(soporte\s+mecanico|escuadra\s+mecanica|bracket|cuatro\s+perforaciones|4\s+perforaciones|placa\s+con\s+perforaciones)\b", low):
        return "four_hole_bracket"
    if re.search(r"\b(brazo\s+robotico|brazo\s+articulado|robot\s*arm)\b", low):
        return "robotic_arm"
    if re.search(r"\b(capsula\s+holografica|union.*holografic|collarin\s+holografic|anillo.*capsula)\b", low):
        return "holographic_capsule_joint"
    if re.search(r"\b(conducto\s+hidraulico|tuberia\s+hidraulica|instalacion\s+hidraulica|brida\s+hidraulica)\b", low):
        return "hydraulic_conduit"
    return None


def _build_procedural_dsl_spec(raw: str, low: str) -> dict[str, Any]:
    """Genera especificaciones paramétricas ricas (`seraph.cad.dsl.v1`) incluso sin conexión a LLM."""
    title = raw[:92] if raw else "Pieza CAD paramétrica personalizada"

    # 1. Engranaje recto / piñón / rueda dentada
    if re.search(r"\b(engranaje|pinon|rueda\s+dentada|spur\s+gear|gear)\b", low):
        teeth = float(max(8, min(56, _extract_count(low, r"dientes?|teeth") or 20)))
        mod = _extract_named_dim(low, r"modulo|module") or 3.0
        thick = _extract_named_dim(low, r"espesor|grosor|ancho|altura|alto") or 12.0
        bore = _extract_named_dim(low, r"eje|taladro|perforacion|agujero|diametro\s+interno") or max(8.0, teeth * mod * 0.22)
        return {
            "template": "custom_cad",
            "design_source": "parametric_procedural_brep",
            "title": title,
            "category": "Transmisión Mecánica",
            "description": "Engranaje recto B-Rep paramétrico con perfil dentado involutivo, cubo central y taladro de eje.",
            "parameters": {
                "teeth": {"value": teeth, "min": 8.0, "max": 56.0, "step": 1.0, "unit": "", "label": "Dientes"},
                "module_mm": {"value": max(1.0, min(10.0, mod)), "min": 1.0, "max": 10.0, "step": 0.5, "unit": "mm", "label": "Módulo"},
                "thickness_mm": {"value": max(4.0, min(60.0, thick)), "min": 4.0, "max": 60.0, "step": 1.0, "unit": "mm", "label": "Espesor"},
                "bore_mm": {"value": max(0.0, min(80.0, bore)), "min": 0.0, "max": 80.0, "step": 1.0, "unit": "mm", "label": "Diámetro eje"},
            },
            "components": [
                {
                    "id": "gear_wheel",
                    "name": "Rueda dentada paramétrica",
                    "color": "#38bdf8",
                    "explode_vec": [0.0, 0.0, 0.0],
                    "operations": [
                        {
                            "op": "gear",
                            "teeth": "$teeth",
                            "module_mm": "$module_mm",
                            "thickness": "$thickness_mm",
                            "bore_d": "$bore_mm",
                            "hub_d": "max($bore_mm * 1.9, $teeth * $module_mm * 0.36)",
                            "hub_h": "$thickness_mm * 0.45",
                            "align": "bottom",
                        }
                    ],
                }
            ],
        }

    # 2. Disipador de calor / heatsink con aletas
    if re.search(r"\b(disipador|heatsink|aletas\s+de\s+enfriamiento|radiador)\b", low):
        fins = float(max(3, min(20, _extract_count(low, r"aletas?|fins?") or 9)))
        L = _extract_named_dim(low, r"longitud|largo") or 90.0
        W = _extract_named_dim(low, r"ancho|anchura") or 65.0
        H = _extract_named_dim(low, r"altura|alto") or 34.0
        base_t = _extract_named_dim(low, r"base|espesor") or 6.0
        return {
            "template": "custom_cad",
            "design_source": "parametric_procedural_brep",
            "title": title,
            "category": "Gestión Térmica",
            "description": "Disipador térmico extruido con placa base, matriz lineal de aletas de enfriamiento y 4 taladros de anclaje.",
            "parameters": {
                "length_mm": {"value": max(30.0, min(220.0, L)), "min": 30.0, "max": 220.0, "step": 2.0, "unit": "mm", "label": "Longitud"},
                "width_mm": {"value": max(25.0, min(180.0, W)), "min": 25.0, "max": 180.0, "step": 2.0, "unit": "mm", "label": "Ancho"},
                "height_mm": {"value": max(14.0, min(100.0, H)), "min": 14.0, "max": 100.0, "step": 2.0, "unit": "mm", "label": "Altura total"},
                "base_mm": {"value": max(3.0, min(20.0, base_t)), "min": 3.0, "max": 20.0, "step": 0.5, "unit": "mm", "label": "Espesor base"},
                "fin_count": {"value": fins, "min": 3.0, "max": 20.0, "step": 1.0, "unit": "", "label": "N° aletas"},
            },
            "components": [
                {
                    "id": "heatsink_body",
                    "name": "Cuerpo disipador con aletas",
                    "color": "#64748b",
                    "explode_vec": [0.0, 0.0, 0.0],
                    "operations": [
                        {"op": "box", "x": "$length_mm", "y": "$width_mm", "z": "$base_mm", "align": "bottom", "mode": "union"},
                        {
                            "op": "box",
                            "x": "max(1.8, ($length_mm * 0.42) / $fin_count)",
                            "y": "$width_mm",
                            "z": "max(5.0, $height_mm - $base_mm)",
                            "align": "bottom",
                            "pos": [0, 0, "$base_mm"],
                            "linear_count": "$fin_count",
                            "linear_step": ["($length_mm - 6) / max(1, $fin_count - 1)", 0, 0],
                            "mode": "union",
                        },
                        {
                            "op": "cylinder",
                            "d": 4.2,
                            "h": "$base_mm + 6",
                            "align": "bottom",
                            "pos": [0, 0, -2],
                            "grid": {"nx": 2, "ny": 2, "dx": "$length_mm * 0.78", "dy": "$width_mm * 0.72"},
                            "mode": "cut",
                        },
                    ],
                }
            ],
        }

    # 3. Tuerca / tornillo / perno hexagonal
    if re.search(r"\b(tuerca|perno|tornillo|hexagonal|nut|bolt)\b", low):
        m_metric = re.search(r"\bm\s*([0-9]{1,2})\b", low)
        m_size = float(m_metric.group(1)) if m_metric else 12.0
        is_bolt = bool(re.search(r"\b(perno|tornillo|bolt)\b", low))
        af = _extract_named_dim(low, r"caras|ancho|diametro") or max(10.0, m_size * 1.6)
        head_h = _extract_named_dim(low, r"altura|espesor|alto") or max(6.0, m_size * 0.8)
        if is_bolt:
            shaft_l = _extract_named_dim(low, r"longitud|largo") or max(25.0, m_size * 4.0)
            return {
                "template": "custom_cad",
                "design_source": "parametric_procedural_brep",
                "title": title,
                "category": "Fijación Mecánica",
                "description": "Perno hexagonal paramétrico con cabeza de 6 caras, vástago cilíndrico y arandela de asiento.",
                "parameters": {
                    "thread_d_mm": {"value": max(4.0, min(40.0, m_size)), "min": 4.0, "max": 40.0, "step": 1.0, "unit": "mm", "label": "Diámetro nominal (M)"},
                    "across_flats_mm": {"value": max(8.0, min(80.0, af)), "min": 8.0, "max": 80.0, "step": 1.0, "unit": "mm", "label": "Entre caras (hex)"},
                    "head_h_mm": {"value": max(3.0, min(35.0, head_h)), "min": 3.0, "max": 35.0, "step": 0.5, "unit": "mm", "label": "Altura cabeza"},
                    "shaft_len_mm": {"value": max(12.0, min(200.0, shaft_l)), "min": 12.0, "max": 200.0, "step": 2.0, "unit": "mm", "label": "Longitud vástago"},
                },
                "components": [
                    {
                        "id": "bolt_body",
                        "name": "Perno hexagonal",
                        "color": "#94a3b8",
                        "explode_vec": [0.0, 0.0, 0.0],
                        "operations": [
                            {"op": "polygon_prism", "sides": 6, "across_flats": "$across_flats_mm", "h": "$head_h_mm", "align": "bottom", "mode": "union"},
                            {"op": "cylinder", "d": "$thread_d_mm", "h": "$shaft_len_mm", "align": "bottom", "pos": [0, 0, "$head_h_mm"], "mode": "union"},
                        ],
                    },
                    {
                        "id": "bolt_washer",
                        "name": "Arandela plana",
                        "color": "#e8b86d",
                        "explode_vec": [0.0, 0.8, 0.0],
                        "operations": [
                            {"op": "tube", "outer_d": "$across_flats_mm * 1.25", "inner_d": "$thread_d_mm + 1.0", "h": "max(1.5, $head_h_mm * 0.25)", "align": "bottom", "pos": [0, 0, "$head_h_mm + 1.0"]},
                        ],
                    },
                ],
            }
        return {
            "template": "custom_cad",
            "design_source": "parametric_procedural_brep",
            "title": title,
            "category": "Fijación Mecánica",
            "description": "Tuerca hexagonal paramétrica de 6 caras con perforación roscada central.",
            "parameters": {
                "bore_mm": {"value": max(4.0, min(40.0, m_size)), "min": 4.0, "max": 40.0, "step": 1.0, "unit": "mm", "label": "Diámetro rosca (M)"},
                "across_flats_mm": {"value": max(8.0, min(80.0, af)), "min": 8.0, "max": 80.0, "step": 1.0, "unit": "mm", "label": "Entre caras (hex)"},
                "height_mm": {"value": max(4.0, min(40.0, head_h)), "min": 4.0, "max": 40.0, "step": 0.5, "unit": "mm", "label": "Altura"},
            },
            "components": [
                {
                    "id": "hex_nut",
                    "name": "Tuerca hexagonal",
                    "color": "#e8b86d",
                    "explode_vec": [0.0, 0.0, 0.0],
                    "operations": [
                        {"op": "polygon_prism", "sides": 6, "across_flats": "$across_flats_mm", "h": "$height_mm", "align": "bottom", "mode": "union"},
                        {"op": "cylinder", "d": "$bore_mm", "h": "$height_mm + 6", "align": "bottom", "pos": [0, 0, -2], "mode": "cut"},
                    ],
                }
            ],
        }

    # 4. Hélice / turbina / ventilador
    if re.search(r"\b(helice|turbina|ventilador|propeller|impeller|rodete)\b", low):
        blades = float(max(2, min(12, _extract_count(low, r"palas?|aspas?|alabes?|blades?") or 3)))
        D = _extract_named_dim(low, r"diametro") or 130.0
        hub_d = _extract_named_dim(low, r"cubo|eje") or max(18.0, D * 0.20)
        pitch = _extract_named_dim(low, r"angulo|paso|inclinacion") or 26.0
        return {
            "template": "custom_cad",
            "design_source": "parametric_procedural_brep",
            "title": title,
            "category": "Aerodinámica y Turbomáquinas",
            "description": "Hélice paramétrica con cubo aerodinámico, patrón polar de palas con paso angular y eje central.",
            "parameters": {
                "diameter_mm": {"value": max(40.0, min(320.0, D)), "min": 40.0, "max": 320.0, "step": 4.0, "unit": "mm", "label": "Diámetro total"},
                "blades": {"value": blades, "min": 2.0, "max": 12.0, "step": 1.0, "unit": "", "label": "N° de palas"},
                "hub_diam_mm": {"value": max(12.0, min(80.0, hub_d)), "min": 12.0, "max": 80.0, "step": 2.0, "unit": "mm", "label": "Diámetro cubo"},
                "pitch_deg": {"value": max(8.0, min(55.0, pitch)), "min": 8.0, "max": 55.0, "step": 2.0, "unit": "°", "label": "Ángulo de paso"},
            },
            "components": [
                {
                    "id": "prop_hub_blades",
                    "name": "Rotor y palas",
                    "color": "#38bdf8",
                    "explode_vec": [0.0, 0.0, 0.0],
                    "operations": [
                        {"op": "cylinder", "d": "$hub_diam_mm", "h": 22, "align": "center", "mode": "union"},
                        {"op": "cone", "d1": "$hub_diam_mm", "d2": 4, "h": 14, "align": "bottom", "pos": [0, 0, 11], "mode": "union"},
                        {
                            "op": "box",
                            "x": "max(14, ($diameter_mm - $hub_diam_mm) * 0.52)",
                            "y": "max(8, $diameter_mm * 0.14)",
                            "z": 3.4,
                            "align": "center",
                            "rot": ["$pitch_deg", 0, 0],
                            "polar_count": "$blades",
                            "polar_radius": "($hub_diam_mm * 0.45) + ($diameter_mm - $hub_diam_mm) * 0.24",
                            "mode": "union",
                        },
                        {"op": "cylinder", "d": "max(4, $hub_diam_mm * 0.3)", "h": 44, "align": "center", "mode": "cut"},
                    ],
                }
            ],
        }

    # 5. Polea acanalada / volante / rueda
    if re.search(r"\b(polea|volante|rueda|pulley|flywheel)\b", low):
        D = _extract_named_dim(low, r"diametro") or 90.0
        W = _extract_named_dim(low, r"ancho|espesor|altura") or 22.0
        bore = _extract_named_dim(low, r"eje|agujero|taladro") or 14.0
        return {
            "template": "custom_cad",
            "design_source": "parametric_procedural_brep",
            "title": title,
            "category": "Transmisión Mecánica",
            "description": "Polea acanalada en V generada por revolución con cubo reforzado y 6 perforaciones de aligeramiento.",
            "parameters": {
                "outer_diam_mm": {"value": max(30.0, min(240.0, D)), "min": 30.0, "max": 240.0, "step": 2.0, "unit": "mm", "label": "Diámetro exterior"},
                "width_mm": {"value": max(10.0, min(60.0, W)), "min": 10.0, "max": 60.0, "step": 1.0, "unit": "mm", "label": "Ancho garganta"},
                "bore_mm": {"value": max(4.0, min(60.0, bore)), "min": 4.0, "max": 60.0, "step": 1.0, "unit": "mm", "label": "Diámetro eje"},
            },
            "components": [
                {
                    "id": "pulley_main",
                    "name": "Polea acanalada en V",
                    "color": "#0284c7",
                    "explode_vec": [0.0, 0.0, 0.0],
                    "operations": [
                        {
                            "op": "revolve",
                            "points": [
                                ["$bore_mm * 0.5", 0],
                                ["$outer_diam_mm * 0.5", 0],
                                ["$outer_diam_mm * 0.5", "$width_mm * 0.22"],
                                ["$outer_diam_mm * 0.40", "$width_mm * 0.50"],
                                ["$outer_diam_mm * 0.5", "$width_mm * 0.78"],
                                ["$outer_diam_mm * 0.5", "$width_mm"],
                                ["$bore_mm * 0.5", "$width_mm"],
                            ],
                            "mode": "union",
                        },
                        {
                            "op": "cylinder",
                            "d": "max(5, $outer_diam_mm * 0.11)",
                            "h": "$width_mm + 6",
                            "align": "bottom",
                            "pos": [0, 0, -2],
                            "polar_count": 6,
                            "polar_radius": "($bore_mm * 0.5 + $outer_diam_mm * 0.36) * 0.55",
                            "mode": "cut",
                        },
                    ],
                }
            ],
        }

    # 6. Caja / gabinete / carcasa genérica con tapa
    if re.search(r"\b(caja|gabinete|carcasa|recinto|enclosure|box|contenedor|estuche)\b", low):
        L = _extract_named_dim(low, r"longitud|largo") or 100.0
        W = _extract_named_dim(low, r"ancho|anchura") or 70.0
        H = _extract_named_dim(low, r"altura|alto") or 42.0
        wall = _extract_named_dim(low, r"pared|espesor|grosor") or 3.0
        return {
            "template": "custom_cad",
            "design_source": "parametric_procedural_brep",
            "title": title,
            "category": "Envolventes y Carcasas",
            "description": "Caja paramétrica con vaciado interior, postes de esquina y tapa superior removible.",
            "parameters": {
                "length_mm": {"value": max(24.0, min(260.0, L)), "min": 24.0, "max": 260.0, "step": 2.0, "unit": "mm", "label": "Longitud"},
                "width_mm": {"value": max(24.0, min(220.0, W)), "min": 24.0, "max": 220.0, "step": 2.0, "unit": "mm", "label": "Ancho"},
                "height_mm": {"value": max(15.0, min(160.0, H)), "min": 15.0, "max": 160.0, "step": 2.0, "unit": "mm", "label": "Altura"},
                "wall_mm": {"value": max(1.6, min(10.0, wall)), "min": 1.6, "max": 10.0, "step": 0.2, "unit": "mm", "label": "Espesor pared"},
            },
            "components": [
                {
                    "id": "box_base",
                    "name": "Base hueca",
                    "color": "#1e3a5f",
                    "explode_vec": [0.0, -0.4, 0.0],
                    "operations": [
                        {"op": "box", "x": "$length_mm", "y": "$width_mm", "z": "$height_mm - $wall_mm", "align": "bottom", "mode": "union"},
                        {"op": "box", "x": "$length_mm - 2 * $wall_mm", "y": "$width_mm - 2 * $wall_mm", "z": "$height_mm", "align": "bottom", "pos": [0, 0, "$wall_mm"], "mode": "cut"},
                    ],
                },
                {
                    "id": "box_lid",
                    "name": "Tapa superior",
                    "color": "#38bdf8",
                    "explode_vec": [0.0, 0.9, 0.0],
                    "operations": [
                        {"op": "box", "x": "$length_mm", "y": "$width_mm", "z": "$wall_mm", "align": "bottom", "pos": [0, 0, "$height_mm - $wall_mm"], "mode": "union"},
                        {"op": "box", "x": "$length_mm - 2.4 * $wall_mm", "y": "$width_mm - 2.4 * $wall_mm", "z": 3.0, "align": "bottom", "pos": [0, 0, "$height_mm - $wall_mm - 3.0"], "mode": "union"},
                    ],
                },
            ],
        }

    # 7. Taza / vaso / copa / recipiente / tobera / cohete
    if re.search(r"\b(taza|vaso|copa|recipiente|embudo|tobera|boquilla|cohete|rocket)\b", low):
        is_rocket = bool(re.search(r"\b(cohete|rocket)\b", low))
        if is_rocket:
            H = _extract_named_dim(low, r"altura|alto|longitud|largo") or 160.0
            D = _extract_named_dim(low, r"diametro") or 34.0
            fins = float(max(3, min(6, _extract_count(low, r"aletas?|estabilizadores?|fins?") or 4)))
            return {
                "template": "custom_cad",
                "design_source": "parametric_procedural_brep",
                "title": title,
                "category": "Aeroespacial",
                "description": "Cohete paramétrico con fuselaje cilíndrico, ojiva cónica, tobera divergente y aletas estabilizadoras.",
                "parameters": {
                    "height_mm": {"value": max(60.0, min(320.0, H)), "min": 60.0, "max": 320.0, "step": 5.0, "unit": "mm", "label": "Altura total"},
                    "diameter_mm": {"value": max(16.0, min(90.0, D)), "min": 16.0, "max": 90.0, "step": 2.0, "unit": "mm", "label": "Diámetro fuselaje"},
                    "fin_count": {"value": fins, "min": 3.0, "max": 6.0, "step": 1.0, "unit": "", "label": "Aletas"},
                },
                "components": [
                    {
                        "id": "rocket_body",
                        "name": "Fuselaje y aletas",
                        "color": "#e2e8f0",
                        "explode_vec": [0.0, 0.0, 0.0],
                        "operations": [
                            {"op": "cylinder", "d": "$diameter_mm", "h": "$height_mm * 0.62", "align": "bottom", "pos": [0, 0, "$height_mm * 0.12"], "mode": "union"},
                            {
                                "op": "sketch_extrude",
                                "plane": "XZ",
                                "points": [[0, 0], ["$diameter_mm * 0.72", 0], ["$diameter_mm * 0.55", "$height_mm * 0.12"], [0, "$height_mm * 0.24"]],
                                "amount": 2.8,
                                "both": True,
                                "pos": [0, 0, "$height_mm * 0.12"],
                                "polar_count": "$fin_count",
                                "polar_radius": "$diameter_mm * 0.45",
                                "mode": "union",
                            },
                        ],
                    },
                    {
                        "id": "rocket_nose",
                        "name": "Ojiva aerodinámica",
                        "color": "#ef4444",
                        "explode_vec": [0.0, 0.9, 0.0],
                        "operations": [
                            {"op": "cone", "d1": "$diameter_mm", "d2": 1.2, "h": "$height_mm * 0.26", "align": "bottom", "pos": [0, 0, "$height_mm * 0.74"]},
                        ],
                    },
                    {
                        "id": "rocket_nozzle",
                        "name": "Tobera de escape",
                        "color": "#64748b",
                        "explode_vec": [0.0, -0.7, 0.0],
                        "operations": [
                            {"op": "cone", "d1": "$diameter_mm * 0.72", "d2": "$diameter_mm * 0.42", "h": "$height_mm * 0.12", "align": "bottom", "mode": "union"},
                            {"op": "cone", "d1": "$diameter_mm * 0.58", "d2": "$diameter_mm * 0.26", "h": "$height_mm * 0.13", "align": "bottom", "pos": [0, 0, -0.5], "mode": "cut"},
                        ],
                    },
                ],
            }
        D = _extract_named_dim(low, r"diametro") or 80.0
        H = _extract_named_dim(low, r"altura|alto") or 95.0
        wall = _extract_named_dim(low, r"pared|espesor") or 4.0
        has_handle = bool(re.search(r"\b(taza|mug|jarra)\b", low))
        ops_cup: list[dict[str, Any]] = [
            {
                "op": "revolve",
                "points": [
                    [0, 0], ["$diameter_mm * 0.46", 0], ["$diameter_mm * 0.50", "$height_mm"],
                    ["$diameter_mm * 0.50 - $wall_mm", "$height_mm"],
                    ["$diameter_mm * 0.46 - $wall_mm", "$wall_mm + 2"], [0, "$wall_mm + 2"],
                ],
                "mode": "union",
            }
        ]
        if has_handle:
            ops_cup.append({
                "op": "torus",
                "major_r": "$height_mm * 0.28",
                "minor_r": "max(3.5, $wall_mm * 1.15)",
                "rot": [90, 0, 0],
                "pos": ["$diameter_mm * 0.48", 0, "$height_mm * 0.52"],
                "mode": "union",
            })
            ops_cup.append({
                "op": "cylinder",
                "d": "$diameter_mm - 2.1 * $wall_mm",
                "h": "$height_mm",
                "align": "bottom",
                "pos": [0, 0, "$wall_mm + 2"],
                "mode": "cut",
            })
        return {
            "template": "custom_cad",
            "design_source": "parametric_procedural_brep",
            "title": title,
            "category": "Diseño Industrial",
            "description": "Recipiente hueco de revolución B-Rep parametrizado.",
            "parameters": {
                "diameter_mm": {"value": max(30.0, min(200.0, D)), "min": 30.0, "max": 200.0, "step": 2.0, "unit": "mm", "label": "Diámetro superior"},
                "height_mm": {"value": max(30.0, min(220.0, H)), "min": 30.0, "max": 220.0, "step": 2.0, "unit": "mm", "label": "Altura"},
                "wall_mm": {"value": max(2.0, min(12.0, wall)), "min": 2.0, "max": 12.0, "step": 0.5, "unit": "mm", "label": "Espesor pared"},
            },
            "components": [{"id": "vessel_body", "name": "Cuerpo de revolución", "color": "#38bdf8", "explode_vec": [0.0, 0.0, 0.0], "operations": ops_cup}],
        }

    # 8. Satélite CubeSat / dron / mesa / prisma / esfera / toroide / pirámide
    if re.search(r"\b(cubesat|satelite)\b", low):
        side = _extract_named_dim(low, r"lado|tamano|ancho") or 100.0
        return {
            "template": "custom_cad",
            "design_source": "parametric_procedural_brep",
            "title": title,
            "category": "Aeroespacial",
            "description": "Estructura CubeSat 1U paramétrica con chasis hueco, 4 rieles estructurales, óptica y paneles solares desplegables.",
            "parameters": {
                "side_mm": {"value": max(60.0, min(220.0, side)), "min": 60.0, "max": 220.0, "step": 5.0, "unit": "mm", "label": "Lado unidad (1U)"},
                "panel_span_mm": {"value": 120.0, "min": 60.0, "max": 260.0, "step": 5.0, "unit": "mm", "label": "Largo panel solar"},
            },
            "components": [
                {
                    "id": "cubesat_frame",
                    "name": "Chasis estructural 1U",
                    "color": "#94a3b8",
                    "explode_vec": [0.0, 0.0, 0.0],
                    "operations": [
                        {"op": "box", "x": "$side_mm", "y": "$side_mm", "z": "$side_mm", "align": "center", "mode": "union"},
                        {"op": "box", "x": "$side_mm - 16", "y": "$side_mm - 16", "z": "$side_mm + 10", "align": "center", "mode": "cut"},
                        {"op": "box", "x": "$side_mm + 10", "y": "$side_mm - 18", "z": "$side_mm - 18", "align": "center", "mode": "cut"},
                        {"op": "box", "x": "$side_mm - 18", "y": "$side_mm + 10", "z": "$side_mm - 18", "align": "center", "mode": "cut"},
                    ],
                },
                {
                    "id": "cubesat_payload",
                    "name": "Carga útil óptica",
                    "color": "#e8b86d",
                    "explode_vec": [0.0, 0.85, 0.0],
                    "operations": [
                        {"op": "box", "x": "$side_mm * 0.64", "y": "$side_mm * 0.64", "z": "$side_mm * 0.64", "align": "center", "mode": "union"},
                        {"op": "cylinder", "d": "$side_mm * 0.36", "h": "$side_mm * 0.35", "align": "bottom", "pos": [0, 0, "$side_mm * 0.32"], "mode": "union"},
                    ],
                },
                {
                    "id": "cubesat_panels",
                    "name": "Paneles solares",
                    "color": "#0284c7",
                    "explode_vec": [0.9, 0.0, 0.0],
                    "operations": [
                        {"op": "box", "x": "$panel_span_mm", "y": "$side_mm * 0.86", "z": 3.5, "align": "center", "pos": ["($side_mm + $panel_span_mm) * 0.5 + 2", 0, 0], "mode": "union"},
                        {"op": "box", "x": "$panel_span_mm", "y": "$side_mm * 0.86", "z": 3.5, "align": "center", "pos": ["-($side_mm + $panel_span_mm) * 0.5 - 2", 0, 0], "mode": "union"},
                    ],
                },
            ],
        }

    if re.search(r"\b(dron|drone|cuadricoptero|quadcopter)\b", low):
        span = _extract_named_dim(low, r"envergadura|diametro|distancia|largo") or 220.0
        return {
            "template": "custom_cad",
            "design_source": "parametric_procedural_brep",
            "title": title,
            "category": "Robótica Aérea",
            "description": "Chasis cuadricóptero paramétrico en X con placa central, 4 brazos, soportes de motor y rotores.",
            "parameters": {
                "span_mm": {"value": max(120.0, min(420.0, span)), "min": 120.0, "max": 420.0, "step": 10.0, "unit": "mm", "label": "Envergadura"},
                "arm_width_mm": {"value": 14.0, "min": 8.0, "max": 28.0, "step": 1.0, "unit": "mm", "label": "Ancho brazos"},
                "plate_t_mm": {"value": 4.0, "min": 2.0, "max": 10.0, "step": 0.5, "unit": "mm", "label": "Espesor placa"},
            },
            "components": [
                {
                    "id": "drone_frame",
                    "name": "Chasis en X y soportes de motor",
                    "color": "#334155",
                    "explode_vec": [0.0, 0.0, 0.0],
                    "operations": [
                        {"op": "polygon_prism", "sides": 8, "d": "$span_mm * 0.34", "h": "$plate_t_mm", "align": "bottom", "mode": "union"},
                        {"op": "box", "x": "$span_mm", "y": "$arm_width_mm", "z": "$plate_t_mm", "align": "bottom", "rot": [0, 0, 45], "mode": "union"},
                        {"op": "box", "x": "$span_mm", "y": "$arm_width_mm", "z": "$plate_t_mm", "align": "bottom", "rot": [0, 0, -45], "mode": "union"},
                        {"op": "cylinder", "d": "$arm_width_mm * 1.85", "h": "$plate_t_mm + 3", "align": "bottom", "polar_count": 4, "polar_radius": "$span_mm * 0.5", "polar_start_deg": 45, "mode": "union"},
                        {"op": "cylinder", "d": 5.0, "h": "$plate_t_mm + 10", "align": "bottom", "pos": [0, 0, -2], "polar_count": 4, "polar_radius": "$span_mm * 0.5", "polar_start_deg": 45, "mode": "cut"},
                    ],
                },
                {
                    "id": "drone_motors",
                    "name": "Motores brushless y rotores",
                    "color": "#38bdf8",
                    "explode_vec": [0.0, 0.9, 0.0],
                    "operations": [
                        {"op": "cylinder", "d": "$arm_width_mm * 1.5", "h": 14, "align": "bottom", "pos": [0, 0, "$plate_t_mm + 3"], "polar_count": 4, "polar_radius": "$span_mm * 0.5", "polar_start_deg": 45, "mode": "union"},
                        {"op": "tube", "outer_d": "$span_mm * 0.42", "inner_d": "$span_mm * 0.38", "h": 3.0, "align": "bottom", "pos": [0, 0, "$plate_t_mm + 16"], "polar_count": 4, "polar_radius": "$span_mm * 0.5", "polar_start_deg": 45, "mode": "union"},
                    ],
                },
            ],
        }

    if re.search(r"\b(mesa|escritorio|banco|table)\b", low):
        L = _extract_named_dim(low, r"longitud|largo") or 120.0
        W = _extract_named_dim(low, r"ancho|anchura") or 70.0
        H = _extract_named_dim(low, r"altura|alto") or 75.0
        return {
            "template": "custom_cad",
            "design_source": "parametric_procedural_brep",
            "title": title,
            "category": "Mobiliario y Estructuras",
            "description": "Mesa paramétrica con tablero superior, bastidor y 4 patas estructurales.",
            "parameters": {
                "length_mm": {"value": max(40.0, min(300.0, L)), "min": 40.0, "max": 300.0, "step": 5.0, "unit": "mm", "label": "Longitud"},
                "width_mm": {"value": max(30.0, min(200.0, W)), "min": 30.0, "max": 200.0, "step": 5.0, "unit": "mm", "label": "Ancho"},
                "height_mm": {"value": max(30.0, min(160.0, H)), "min": 30.0, "max": 160.0, "step": 5.0, "unit": "mm", "label": "Altura"},
            },
            "components": [
                {
                    "id": "table_top",
                    "name": "Tablero superior",
                    "color": "#e8b86d",
                    "explode_vec": [0.0, 0.8, 0.0],
                    "operations": [
                        {"op": "box", "x": "$length_mm", "y": "$width_mm", "z": 6.0, "align": "bottom", "pos": [0, 0, "$height_mm - 6.0"]},
                    ],
                },
                {
                    "id": "table_legs",
                    "name": "Estructura de 4 patas",
                    "color": "#475569",
                    "explode_vec": [0.0, -0.35, 0.0],
                    "operations": [
                        {"op": "box", "x": 6.0, "y": 6.0, "z": "$height_mm - 6.0", "align": "bottom", "grid": {"nx": 2, "ny": 2, "dx": "$length_mm - 14", "dy": "$width_mm - 14"}},
                    ],
                },
            ],
        }

    if re.search(r"\b(toroide|toro|anillo|aro|arandela|torus|ring)\b", low):
        R = (_extract_named_dim(low, r"diametro") or 70.0) * 0.5
        r = _extract_named_dim(low, r"espesor|grosor|radio\s+menor") or max(5.0, R * 0.25)
        return {
            "template": "custom_cad",
            "design_source": "parametric_procedural_brep",
            "title": title,
            "category": "Geometría Paramétrica",
            "description": "Toroide / anillo B-Rep exacto parametrizado.",
            "parameters": {
                "major_r_mm": {"value": max(10.0, min(140.0, R)), "min": 10.0, "max": 140.0, "step": 1.0, "unit": "mm", "label": "Radio mayor"},
                "minor_r_mm": {"value": max(2.0, min(40.0, r)), "min": 2.0, "max": 40.0, "step": 0.5, "unit": "mm", "label": "Radio sección"},
            },
            "components": [{"id": "torus_body", "name": "Toroide B-Rep", "color": "#38bdf8", "explode_vec": [0.0, 0.0, 0.0], "operations": [{"op": "torus", "major_r": "$major_r_mm", "minor_r": "$minor_r_mm"}]}],
        }

    if re.search(r"\b(esfera|bola|domo|cupula|sphere)\b", low):
        D = _extract_named_dim(low, r"diametro") or 70.0
        hollow = bool(re.search(r"\b(hueca|hueco|cascaron|concha|hollow|domo|cupula)\b", low))
        ops_sp: list[dict[str, Any]] = [{"op": "sphere", "d": "$diameter_mm", "mode": "union"}]
        if hollow:
            ops_sp.append({"op": "sphere", "d": "$diameter_mm - 2 * $wall_mm", "mode": "cut"})
        if re.search(r"\b(domo|cupula|semiesfera)\b", low):
            ops_sp.append({"op": "box", "x": "$diameter_mm + 20", "y": "$diameter_mm + 20", "z": "$diameter_mm", "align": "top", "pos": [0, 0, 0], "mode": "cut"})
        return {
            "template": "custom_cad",
            "design_source": "parametric_procedural_brep",
            "title": title,
            "category": "Geometría Paramétrica",
            "description": "Esfera / cúpula B-Rep paramétrica.",
            "parameters": {
                "diameter_mm": {"value": max(16.0, min(200.0, D)), "min": 16.0, "max": 200.0, "step": 2.0, "unit": "mm", "label": "Diámetro"},
                "wall_mm": {"value": 4.0, "min": 1.5, "max": 20.0, "step": 0.5, "unit": "mm", "label": "Espesor pared"},
            },
            "components": [{"id": "sphere_body", "name": "Sólido esférico", "color": "#38bdf8", "explode_vec": [0.0, 0.0, 0.0], "operations": ops_sp}],
        }

    if re.search(r"\b(piramide|cono|pyramid|cone)\b", low):
        D = _extract_named_dim(low, r"base|diametro|ancho") or 70.0
        H = _extract_named_dim(low, r"altura|alto") or 80.0
        is_pyr = bool(re.search(r"\b(piramide|pyramid)\b", low))
        op_body = (
            {"op": "loft", "sections": [{"z": 0, "shape": "rect", "w": "$base_mm", "h": "$base_mm"}, {"z": "$height_mm", "shape": "rect", "w": 2.0, "h": 2.0}]}
            if is_pyr
            else {"op": "cone", "d1": "$base_mm", "d2": "$top_mm", "h": "$height_mm", "align": "bottom"}
        )
        return {
            "template": "custom_cad",
            "design_source": "parametric_procedural_brep",
            "title": title,
            "category": "Geometría Paramétrica",
            "description": "Pirámide / cono B-Rep parametrizado.",
            "parameters": {
                "base_mm": {"value": max(15.0, min(220.0, D)), "min": 15.0, "max": 220.0, "step": 2.0, "unit": "mm", "label": "Dimensión base"},
                "top_mm": {"value": 12.0 if not is_pyr else 2.0, "min": 0.0, "max": 120.0, "step": 1.0, "unit": "mm", "label": "Dimensión superior"},
                "height_mm": {"value": max(15.0, min(220.0, H)), "min": 15.0, "max": 220.0, "step": 2.0, "unit": "mm", "label": "Altura"},
            },
            "components": [{"id": "pyram_cone", "name": "Pirámide / Cono B-Rep", "color": "#e8b86d", "explode_vec": [0.0, 0.0, 0.0], "operations": [op_body]}],
        }

    if re.search(r"\b(prisma|hexagono|octagono|pentagono|triangulo|cubo|bloque|placa|barra)\b", low):
        is_box = bool(re.search(r"\b(cubo|bloque|placa|barra)\b", low))
        if is_box:
            L = _extract_named_dim(low, r"longitud|largo|lado") or 70.0
            W = _extract_named_dim(low, r"ancho|anchura") or (L if "cubo" in low else 50.0)
            H = _extract_named_dim(low, r"altura|alto|espesor|grosor") or (L if "cubo" in low else 18.0)
            return {
                "template": "custom_cad",
                "design_source": "parametric_procedural_brep",
                "title": title,
                "category": "Geometría Paramétrica",
                "description": "Bloque / placa prismática B-Rep paramétrica.",
                "parameters": {
                    "length_mm": {"value": max(10.0, min(260.0, L)), "min": 10.0, "max": 260.0, "step": 2.0, "unit": "mm", "label": "Longitud"},
                    "width_mm": {"value": max(10.0, min(240.0, W)), "min": 10.0, "max": 240.0, "step": 2.0, "unit": "mm", "label": "Ancho"},
                    "height_mm": {"value": max(3.0, min(200.0, H)), "min": 3.0, "max": 200.0, "step": 1.0, "unit": "mm", "label": "Altura / Espesor"},
                },
                "components": [{"id": "block_body", "name": "Cuerpo prismático", "color": "#38bdf8", "explode_vec": [0.0, 0.0, 0.0], "operations": [{"op": "box", "x": "$length_mm", "y": "$width_mm", "z": "$height_mm", "align": "bottom"}]}],
            }
        sides = 3 if "triang" in low else (5 if "pentag" in low else (8 if "octag" in low else (_extract_count(low, r"lados?|caras?") or 6)))
        D = _extract_named_dim(low, r"diametro|ancho") or 60.0
        H = _extract_named_dim(low, r"altura|alto") or 50.0
        return {
            "template": "custom_cad",
            "design_source": "parametric_procedural_brep",
            "title": title,
            "category": "Geometría Paramétrica",
            "description": f"Prisma poligonal regular de {sides} lados B-Rep paramétrico.",
            "parameters": {
                "sides": {"value": float(max(3, min(20, sides))), "min": 3.0, "max": 20.0, "step": 1.0, "unit": "", "label": "Lados"},
                "diameter_mm": {"value": max(16.0, min(200.0, D)), "min": 16.0, "max": 200.0, "step": 2.0, "unit": "mm", "label": "Diámetro circunscrito"},
                "height_mm": {"value": max(10.0, min(200.0, H)), "min": 10.0, "max": 200.0, "step": 2.0, "unit": "mm", "label": "Altura"},
            },
            "components": [{"id": "prism_body", "name": "Prisma regular", "color": "#38bdf8", "explode_vec": [0.0, 0.0, 0.0], "operations": [{"op": "polygon_prism", "sides": "$sides", "d": "$diameter_mm", "h": "$height_mm", "align": "bottom"}]}],
        }

    # Fallback mecánico genérico con brida y taladro (usado solo si no hay Gemini disponible ni coincidencia procedural)
    return {
        "template": "custom_cad",
        "design_source": "parametric_procedural_brep",
        "title": title,
        "category": "Diseño paramétrico libre",
        "description": "Sólido B-Rep paramétrico generado desde instrucciones naturales.",
        "parameters": {
            "diameter_mm": {"value": 64.0, "min": 16.0, "max": 200.0, "step": 2.0, "unit": "mm", "label": "Diámetro exterior"},
            "bore_mm": {"value": 26.0, "min": 0.0, "max": 150.0, "step": 1.0, "unit": "mm", "label": "Perforación central"},
            "height_mm": {"value": 42.0, "min": 10.0, "max": 180.0, "step": 2.0, "unit": "mm", "label": "Altura"},
        },
        "components": [
            {
                "id": "custom_part",
                "name": title,
                "color": "#38bdf8",
                "explode_vec": [0.0, 0.0, 0.0],
                "operations": [
                    {"op": "cylinder", "d": "$diameter_mm", "h": "$height_mm", "align": "bottom", "mode": "union"},
                    {"op": "cylinder", "d": "$bore_mm", "h": "$height_mm + 6", "align": "bottom", "pos": [0, 0, -2], "mode": "cut"},
                ],
            }
        ],
    }


def parse_cad_prompt(prompt: str) -> dict[str, Any]:
    """Convierte una instrucción en lenguaje natural en una especificación paramétrica CAD determinista."""
    check_cad_safety(prompt)
    raw = str(prompt or "").strip()
    low = _fold(raw)

    ref_tpl = _matches_reference_template(low)
    if ref_tpl:
        spec = copy.deepcopy(CAD_EXAMPLES[ref_tpl])
        spec["design_source"] = "reference_parametric_brep"
    else:
        spec = _build_procedural_dsl_spec(raw, low)

    p = spec["parameters"]
    for pname, pats in [
        ("length_mm", r"longitud|largo"),
        ("width_mm", r"ancho|anchura"),
        ("height_mm", r"altura|alto"),
        ("thickness_mm", r"espesor|grosor"),
        ("wall_mm", r"pared|espesor"),
        ("hole_diam_mm", r"perforacion(?:es)?|taladro(?:s)?|agujero(?:s)?"),
        ("diameter_mm", r"diametro(?:\s+exterior)?"),
        ("inner_diam_mm", r"diametro\s+interno|diametro\s+interior"),
        ("outer_diam_mm", r"diametro\s+exterior"),
    ]:
        if pname in p:
            v = _extract_named_dim(low, pats)
            if v is not None:
                p[pname]["value"] = max(p[pname]["min"], min(p[pname]["max"], v))

    return spec


_CAD_ARCHITECT_SYSTEM_PROMPT = """Eres el arquitecto CAD paramétrico de SERAPH (motor OpenCascade OCCT vía build123d).
Tu tarea es diseñar piezas y ensamblajes mecánicos, civiles, robóticos, aeroespaciales, industriales o científicos REALES y RECONOCIBLES en formato JSON declarativo (`seraph.cad.dsl.v1`), listos para exportar a STEP y STL.

REGLAS ESTRICTAS:
1. Devuelve ÚNICAMENTE un objeto JSON válido (sin markdown, sin comentarios, sin código Python).
2. Todas las dimensiones están en milímetros (mm) y el eje vertical es Z (Z=0 es el plano base).
3. Define entre 2 y 6 parámetros clave en `parameters` con `{ "value", "min", "max", "step", "unit", "label" }`, y referencia esos parámetros como expresiones `"$param"` (ej. `"$length_mm / 2"`, `"$diameter_mm - 2 * $wall_mm"`) dentro de las operaciones para que los sliders del usuario actualicen la geometría real.
4. Usa `components` (1 a 6 componentes distintos) con colores de ingeniería sobrios (`#38bdf8`, `#0284c7`, `#64748b`, `#475569`, `#e8b86d`, `#34d399`, `#e2e8f0`, `#0e7490`) y vectores `explode_vec` `[x, y, z]` en rango [-1.2, 1.2] para vista explosionada.
5. Operaciones permitidas dentro de `operations` de cada componente:
   - `{"op":"box","x":...,"y":...,"z":...,"align":"bottom"|"center","pos":[x,y,z],"rot":[rx,ry,rz],"mode":"union"|"cut"|"intersect"}`
   - `{"op":"cylinder","d":...,"h":...,"align":"bottom"|"center","pos":[x,y,z],"rot":[rx,ry,rz],"mode":"union"|"cut"}`
   - `{"op":"tube","outer_d":...,"inner_d":...,"h":...,"align":"bottom"|"center","pos":[x,y,z],"rot":[rx,ry,rz],"mode":"union"|"cut"}`
   - `{"op":"cone","d1":...,"d2":...,"h":...,"align":"bottom"|"center","pos":[x,y,z],"rot":[rx,ry,rz],"mode":"union"|"cut"}`
   - `{"op":"sphere","d":...,"pos":[x,y,z],"mode":"union"|"cut"}`
   - `{"op":"torus","major_r":...,"minor_r":...,"pos":[x,y,z],"rot":[rx,ry,rz],"mode":"union"|"cut"}`
   - `{"op":"polygon_prism","sides":6,"d":...,"across_flats":...,"h":...,"align":"bottom"|"center","pos":[x,y,z],"rot":[rx,ry,rz],"mode":"union"|"cut"}`
   - `{"op":"gear","teeth":20,"module_mm":3,"thickness":12,"bore_d":12,"hub_d":22,"hub_h":5,"align":"bottom","pos":[x,y,z],"mode":"union"}`
   - `{"op":"sketch_extrude","plane":"XY"|"XZ"|"YZ","points":[[x1,y1],[x2,y2],...],"amount":10,"both":false,"pos":[x,y,z],"rot":[rx,ry,rz],"mode":"union"|"cut"}`
   - `{"op":"revolve","points":[[r1,z1],[r2,z2],...],"angle":360,"pos":[x,y,z],"rot":[rx,ry,rz],"mode":"union"|"cut"}` (todos los radios `r >= 0`, polígono cerrado simple sin auto-intersección)
   - `{"op":"loft","sections":[{"z":0,"shape":"circle"|"rect"|"polygon","d":...,"w":...,"h":...,"sides":...},...],"pos":[x,y,z],"rot":[rx,ry,rz],"mode":"union"|"cut"}`
6. Modificadores de patrón aplicables a CUALQUIER operación:
   - `"polar_count": N, "polar_radius": R, "polar_start_deg": 0, "polar_arc_deg": 360, "polar_axis": "Z"|"X"|"Y", "polar_rotate": true`
   - `"linear_count": N, "linear_step": [dx, dy, dz], "linear_centered": true`
   - `"grid": {"nx": 2, "ny": 2, "dx": ..., "dy": ...}`
7. La primera operación de cada componente SIEMPRE debe ser `"mode": "union"`. Para cortes (`"mode": "cut"`), haz el sólido cortador ligeramente más largo (+2 a +4 mm) que el cuerpo para evitar caras coplanares.
8. Nunca diseñes armas de fuego ni armamento. Asegura que cada componente tenga volumen sólido positivo y proporciones coherentes con el objeto solicitado.

ESQUEMA DE SALIDA:
{
  "title": "Nombre técnico claro en español",
  "category": "Área de ingeniería",
  "description": "Breve descripción de la geometría B-Rep diseñada",
  "parameters": { "param_mm": {"value": 80, "min": 30, "max": 200, "step": 2, "unit": "mm", "label": "Etiqueta"} },
  "components": [
    {
      "id": "comp_base",
      "name": "Nombre del componente",
      "color": "#38bdf8",
      "explode_vec": [0, 0, 0],
      "operations": [ ... ]
    }
  ]
}"""


def _normalize_ai_cad_spec(raw_obj: dict[str, Any], prompt: str) -> dict[str, Any]:
    """Valida y normaliza una especificación CAD JSON generada por Gemini."""
    if not isinstance(raw_obj, dict):
        raise ValueError("La especificación CAD generada no es un objeto JSON.")
    comps = raw_obj.get("components")
    ops = raw_obj.get("operations")
    if (not isinstance(comps, list) or not comps) and (not isinstance(ops, list) or not ops):
        raise ValueError("La especificación CAD generada no contiene `components` ni `operations`.")

    raw_params = raw_obj.get("parameters") or {}
    norm_params: dict[str, dict[str, Any]] = {}
    if isinstance(raw_params, dict):
        for k, v in list(raw_params.items())[:8]:
            clean_k = re.sub(r"[^a-zA-Z0-9_]", "_", str(k).strip()).strip("_")
            if not clean_k or clean_k[0].isdigit():
                continue
            if isinstance(v, dict):
                val = float(v.get("value", 20.0))
                pmin = float(v.get("min", max(0.5, val * 0.4)))
                pmax = float(v.get("max", max(val * 2.0, pmin + 10.0)))
                if pmin > pmax:
                    pmin, pmax = pmax, pmin
                val = max(pmin, min(pmax, val))
                step = float(v.get("step", 1.0 if (pmax - pmin) >= 10 else 0.5))
                if step <= 0:
                    step = 1.0
                norm_params[clean_k] = {
                    "value": round(val, 3),
                    "min": round(pmin, 3),
                    "max": round(pmax, 3),
                    "step": round(step, 3),
                    "unit": str(v.get("unit") or ("mm" if clean_k.endswith("_mm") else "")),
                    "label": str(v.get("label") or clean_k.replace("_", " ").capitalize()),
                }
            elif isinstance(v, (int, float)):
                val = float(v)
                norm_params[clean_k] = {
                    "value": round(val, 3),
                    "min": round(max(0.5, val * 0.4), 3),
                    "max": round(max(val * 2.0, 20.0), 3),
                    "step": 1.0,
                    "unit": "mm" if clean_k.endswith("_mm") else "",
                    "label": clean_k.replace("_", " ").capitalize(),
                }

    spec: dict[str, Any] = {
        "template": "custom_cad",
        "design_source": "gemini_generative_brep",
        "title": str(raw_obj.get("title") or prompt[:90] or "Modelo CAD paramétrico").strip(),
        "category": str(raw_obj.get("category") or "Diseño Generativo CAD").strip(),
        "description": str(raw_obj.get("description") or "Ensamblaje B-Rep paramétrico diseñado por SERAPH.").strip(),
        "parameters": norm_params,
    }
    if isinstance(comps, list) and comps:
        spec["components"] = comps[:8]
    if isinstance(ops, list) and ops:
        spec["operations"] = ops[:40]
    check_cad_safety(spec)
    return spec


def _extract_json_from_text(text: str) -> dict[str, Any]:
    s = str(text or "").strip()
    if s.startswith("```"):
        s = re.sub(r"^```(?:json)?\s*", "", s)
        s = re.sub(r"\s*```$", "", s)
    try:
        return json.loads(s)
    except Exception:
        m = re.search(r"\{[\s\S]*\}", s)
        if not m:
            raise ValueError("No se encontró JSON CAD válido en la respuesta del modelo.")
        return json.loads(m.group(0))


async def generate_cad_spec_with_ai(
    prompt: str,
    *,
    repair_error: str | None = None,
    prior_spec: dict[str, Any] | None = None,
    timeout_s: float = 15.0,
) -> dict[str, Any] | None:
    """Diseña un ensamblaje B-Rep paramétrico nuevo (`seraph.cad.dsl.v1`) usando Gemini."""
    check_cad_safety(prompt)
    if not config.GEMINI_API_KEY:
        return None
    try:
        from google.genai import types
        from .llm_adapter import cognitive_router

        client = cognitive_router._get_gemini_client()
        model_name = cognitive_router.fast_model or config.GEMINI_MODEL_FAST or "gemini-2.5-flash"

        user_msg = f"Diseña en CAD paramétrico 3D B-Rep la siguiente solicitud del usuario:\n{prompt.strip()}"
        if repair_error and prior_spec:
            user_msg += (
                f"\n\nEl diseño anterior falló en el núcleo OpenCascade con el error:\n{repair_error}\n"
                f"Diseño anterior:\n{json.dumps(prior_spec, ensure_ascii=False)[:3500]}\n"
                "Corrige la geometría (revisa radios positivos, polígonos sin auto-intersección, parámetros válidos y cortes no degenerados) y devuelve el JSON corregido."
            )

        cfg_kwargs: dict[str, Any] = {
            "system_instruction": _CAD_ARCHITECT_SYSTEM_PROMPT,
            "temperature": 0.22,
            "max_output_tokens": 3072,
            "response_mime_type": "application/json",
        }
        if "2.5" in model_name:
            cfg_kwargs["thinking_config"] = types.ThinkingConfig(thinking_budget=0)
        gen_cfg = types.GenerateContentConfig(**cfg_kwargs)

        def _call_sync() -> str:
            resp = client.models.generate_content(
                model=model_name,
                contents=user_msg,
                config=gen_cfg,
            )
            return str(getattr(resp, "text", "") or "")

        raw_txt = await asyncio.wait_for(asyncio.to_thread(_call_sync), timeout=timeout_s)
        parsed = _extract_json_from_text(raw_txt)
        return _normalize_ai_cad_spec(parsed, prompt)
    except ValueError:
        raise
    except Exception:
        return None


async def build_cad_from_prompt(
    prompt: str,
    *,
    use_ai: bool = True,
    model_id: str | None = None,
    timeout_s: float = 35.0,
) -> dict[str, Any]:
    """Pipeline generativo CAD completo:
    Seguridad -> plantilla de referencia (si coincide) o Arquitecto IA Gemini + validación OCCT con autocorrección -> respaldo procedural paramétrico.
    """
    check_cad_safety(prompt)
    raw = str(prompt or "").strip()
    low = _fold(raw)

    # 1. Si el usuario pide explícitamente uno de los 5 ejemplos de referencia detallados, compilar al instante
    if _matches_reference_template(low):
        spec = parse_cad_prompt(raw)
        return await run_cad_worker(spec, model_id=model_id, timeout_s=timeout_s)

    # 2. Para cualquier pieza NUEVA fuera de ejemplos: usar SERAPH Cognitive CAD Architect (Gemini -> OCCT B-Rep)
    if use_ai and config.GEMINI_API_KEY:
        ai_spec = await generate_cad_spec_with_ai(raw)
        if ai_spec:
            try:
                model = await run_cad_worker(ai_spec, model_id=model_id, timeout_s=timeout_s)
                model["design_source"] = "gemini_generative_brep"
                return model
            except Exception as exc1:
                # 1 intento acotado de depuración y reparación automática con el error real de OpenCascade
                repaired = await generate_cad_spec_with_ai(raw, repair_error=str(exc1), prior_spec=ai_spec)
                if repaired:
                    try:
                        model = await run_cad_worker(repaired, model_id=model_id, timeout_s=timeout_s)
                        model["design_source"] = "gemini_generative_brep_repaired"
                        return model
                    except Exception:
                        pass

    # 3. Respaldo paramétrico determinista enriquecido (offline / sin clave / sin perder robustez)
    spec = parse_cad_prompt(raw)
    model = await run_cad_worker(spec, model_id=model_id, timeout_s=timeout_s)
    model["design_source"] = spec.get("design_source", "parametric_procedural_brep")
    return model


class _PersistentCadWorker:
    """Mantiene un único subproceso CAD aislado caliente (suspensión automática tras inactividad)."""

    def __init__(self, idle_ttl_s: float = 180.0) -> None:
        self._proc: subprocess.Popen | None = None
        self._lock = asyncio.Lock()
        self._idle_ttl_s = idle_ttl_s
        self._last_used = 0.0

    def _spawn(self, work_dir: Path) -> subprocess.Popen:
        py = sys.executable
        env = {
            "PATH": os.environ.get("PATH", ""),
            "SystemRoot": os.environ.get("SystemRoot", ""),
            "PYTHONUTF8": "1",
            "TEMP": str(work_dir),
            "TMP": str(work_dir),
            "HOME": str(work_dir),
            "USERPROFILE": str(work_dir),
            "APPDATA": str(work_dir),
            "LOCALAPPDATA": str(work_dir),
        }
        if os.name == "nt" and sys.prefix != sys.base_prefix:
            env["__PYVENV_LAUNCHER__"] = sys.executable
            py = getattr(sys, "_base_executable", sys.executable)
        worker_script = str(Path(__file__).resolve().parent / "cad_worker.py")
        return subprocess.Popen(
            [py, "-B", worker_script, "--serve"],
            cwd=str(work_dir),
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            encoding="utf-8",
            env=env,
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
        )

    def stop(self) -> None:
        if self._proc is not None:
            for stream in (self._proc.stdin, self._proc.stdout, self._proc.stderr):
                if stream is not None:
                    try:
                        stream.close()
                    except Exception:
                        pass
            if self._proc.poll() is None:
                try:
                    self._proc.kill()
                    self._proc.wait(timeout=2)
                except Exception:
                    pass
        self._proc = None

    def _roundtrip_sync(self, req_line: str) -> str:
        assert self._proc is not None and self._proc.stdin is not None and self._proc.stdout is not None
        self._proc.stdin.write(req_line + "\n")
        self._proc.stdin.flush()
        while True:
            line = self._proc.stdout.readline()
            if not line:
                return ""
            tok = line.strip()
            if tok in {"__SERAPH_CAD_OK__", "__SERAPH_CAD_ERR__"}:
                return tok

    async def execute(self, worker_req: dict[str, Any], *, base_dir: Path, timeout_s: float = 35.0) -> None:
        async with self._lock:
            cold_spawn = self._proc is None or self._proc.poll() is not None
            if cold_spawn:
                self._proc = self._spawn(base_dir)
            req_line = json.dumps(worker_req, ensure_ascii=False)
            eff_timeout = max(55.0 if cold_spawn else 5.0, float(timeout_s))
            fut = asyncio.create_task(asyncio.to_thread(self._roundtrip_sync, req_line))
            try:
                tok = await asyncio.wait_for(asyncio.shield(fut), timeout=eff_timeout)
                self._last_used = time.monotonic()
                if not tok:
                    self.stop()
            except TimeoutError as exc:
                self.stop()
                raise RuntimeError(f"El trabajador CAD superó el límite de {eff_timeout:.0f} s.") from exc
            except asyncio.CancelledError:
                self.stop()
                raise


_cad_worker_pool = _PersistentCadWorker(idle_ttl_s=180.0)


async def run_cad_worker(spec: dict[str, Any], *, model_id: str | None = None, timeout_s: float = 35.0) -> dict[str, Any]:
    """Ejecuta `app.cognitive.cad_worker` en un subproceso aislado caliente y devuelve geometría + STEP/STL."""
    check_cad_safety(spec)
    t0 = time.perf_counter()
    mid = re.sub(r"[^a-zA-Z0-9_\-]", "", str(model_id or spec.get("model_id") or f"cad_{uuid.uuid4().hex[:8]}"))
    base_dir = (config.DATA / "cad_exports").resolve()
    export_dir = (base_dir / mid).resolve()
    export_dir.mkdir(parents=True, exist_ok=True)
    result_json = export_dir / f"{mid}_result.json"
    if result_json.exists():
        result_json.unlink()

    worker_req = {
        **spec,
        "model_id": mid,
        "export_dir": str(export_dir),
        "result_json_path": str(result_json),
        "tessellation_tol": float(spec.get("tessellation_tol") or 0.25),
    }

    await _cad_worker_pool.execute(worker_req, base_dir=base_dir, timeout_s=timeout_s)

    if not result_json.is_file():
        raise RuntimeError("El trabajador CAD falló sin generar archivo de resultado JSON.")

    data = json.loads(result_json.read_text(encoding="utf-8"))
    if not data.get("ok"):
        raise RuntimeError(f"Error CAD ({data.get('error_type')}): {data.get('error')}")

    elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)
    return {
        "ok": True,
        "schema_version": "seraph.sci3d.v1",
        "scene_id": mid,
        "model_id": mid,
        "revision": int(spec.get("revision") or 1),
        "template": spec.get("template") or "custom_cad",
        "title": spec.get("title") or "Modelo CAD paramétrico",
        "category": spec.get("category") or "CAD",
        "description": spec.get("description") or "",
        "disclaimer": CAD_PHYSICS_DISCLAIMER,
        "engine": data["engine"],
        "units": "mm",
        "vis_scale_units_per_mm": data["vis_scale_units_per_mm"],
        "origin_center_mm": data["origin_center_mm"],
        "overall_bbox_mm": data["overall_bbox_mm"],
        "total_volume_mm3": data["total_volume_mm3"],
        "total_area_mm2": data["total_area_mm2"],
        "total_triangles": data["total_triangles"],
        "parameters": spec.get("parameters") or {},
        "components": data["components"],
        "geometries": data["geometries"],
        "exports": {
            "step_url": f"/api/cad/export/{mid}/step",
            "stl_url": f"/api/cad/export/{mid}/stl",
            "step_bytes": data["exports"]["step_bytes"],
            "stl_bytes": data["exports"]["stl_bytes"],
            "step_path": data["exports"]["step_path"],
            "stl_path": data["exports"]["stl_path"],
        },
        "compute_ms": elapsed_ms,
        "design_source": spec.get("design_source") or "parametric_brep",
        "spec": copy.deepcopy(spec),
    }


@dataclass
class CadSessionStore:
    """Conserva el modelo CAD paramétrico activo y permite mutar dimensiones sin reiniciar."""

    active_model: dict[str, Any] | None = None
    models: dict[str, dict[str, Any]] = field(default_factory=dict)

    def register(self, model: dict[str, Any]) -> dict[str, Any]:
        self.active_model = model
        self.models[model["model_id"]] = model
        return model

    def get_export_path(self, model_id: str, fmt: str) -> Path | None:
        m = self.models.get(model_id)
        if not m:
            # Permitir resolver archivos existentes en disco dentro de cad_exports/
            clean = re.sub(r"[^a-zA-Z0-9_\-]", "", str(model_id or ""))
            ext = "step" if fmt.lower() in {"step", "stp"} else "stl"
            cand = (config.DATA / "cad_exports" / clean / f"{clean}.{ext}").resolve()
            return cand if cand.is_file() else None
        key = "step_path" if fmt.lower() in {"step", "stp"} else "stl_path"
        p = Path(m["exports"][key]).resolve()
        return p if p.is_file() else None
