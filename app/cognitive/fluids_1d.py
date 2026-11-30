"""Motor determinista de hidráulica 1D de circuitos, Bernoulli, bombas centrífugas y NPSH.

Separación explícita de dominio:
- Este módulo modela flujo 1D incompresible en conductos cerrados y turbomáquinas
  mediante conservación de masa, ecuación de energía (ideal y real) y curvas de bomba.
- NO modela campos de velocidad/presión 2D ni formación bifásica de burbujas de cavitación.

Convenciones físicas internas:
- Sistema Internacional (SI) internamente: m, s, kg, Pa, W, rad/s.
- Gravedad estándar explícita y configurable: g = 9.81 m/s².
- Presiones etiquetadas siempre como absolutas o manométricas respecto a p_atm (101325 Pa).
- Datum de elevación explícito (z = 0 m por defecto) y sentido positivo del flujo (Depósito 1 → Depósito 2).
"""
from __future__ import annotations

import math
from typing import Any
from uuid import uuid4

import numpy as np

G_DEFAULT = 9.81  # m/s² (declarado explícitamente)
P_ATM_STD = 101325.0  # Pa


# ==============================================================================
# 1. CONVERSIÓN DE UNIDADES Y PROPIEDADES DEL FLUIDO
# ==============================================================================

def convert_flow(value: float, from_unit: str, to_unit: str = "m3/s") -> float:
    """Convierte caudales entre m³/s, L/s, m³/h, m³/min y gpm."""
    factors_to_m3s = {
        "m3/s": 1.0,
        "m³/s": 1.0,
        "l/s": 1e-3,
        "L/s": 1e-3,
        "m3/h": 1.0 / 3600.0,
        "m³/h": 1.0 / 3600.0,
        "m3/min": 1.0 / 60.0,
        "m³/min": 1.0 / 60.0,
        "gpm": 6.30901964e-5,
    }
    fu = from_unit.strip()
    tu = to_unit.strip()
    if fu not in factors_to_m3s:
        raise ValueError(f"Unidad de caudal no reconocida: {from_unit}")
    if tu not in factors_to_m3s:
        raise ValueError(f"Unidad de caudal destino no reconocida: {to_unit}")
    return float(value) * factors_to_m3s[fu] / factors_to_m3s[tu]


def convert_pressure(
    value: float,
    from_unit: str = "Pa",
    to_unit: str = "Pa",
    *,
    from_ref: str = "absolute",
    to_ref: str = "absolute",
    p_atm_pa: float = P_ATM_STD,
    rho: float = 1000.0,
    g: float = G_DEFAULT,
) -> float:
    """Convierte presión entre Pa, kPa, bar, mbar, atm, psi, mH2O y entre absoluta ↔ manométrica."""
    factors_to_pa = {
        "pa": 1.0,
        "kpa": 1e3,
        "bar": 1e5,
        "mbar": 1e2,
        "atm": P_ATM_STD,
        "psi": 6894.757293168,
        "mh2o": rho * g,
        "mca": rho * g,
    }
    fu = from_unit.strip().lower()
    tu = to_unit.strip().lower()
    if fu not in factors_to_pa:
        raise ValueError(f"Unidad de presión no reconocida: {from_unit}")
    if tu not in factors_to_pa:
        raise ValueError(f"Unidad de presión destino no reconocida: {to_unit}")
    val_pa = float(value) * factors_to_pa[fu]

    f_ref = from_ref.strip().lower()
    t_ref = to_ref.strip().lower()
    if f_ref in ("gauge", "manometrica", "manométrica", "rel", "relativa"):
        p_abs = val_pa + float(p_atm_pa)
    elif f_ref in ("abs", "absolute", "absoluta"):
        p_abs = val_pa
    else:
        raise ValueError(f"Referencia de presión no reconocida: {from_ref}")

    if t_ref in ("gauge", "manometrica", "manométrica", "rel", "relativa"):
        out_pa = p_abs - float(p_atm_pa)
    elif t_ref in ("abs", "absolute", "absoluta"):
        out_pa = p_abs
    else:
        raise ValueError(f"Referencia de presión destino no reconocida: {to_ref}")

    return out_pa / factors_to_pa[tu]


def convert_length(value: float, from_unit: str = "m", to_unit: str = "m") -> float:
    factors = {"m": 1.0, "mm": 1e-3, "cm": 1e-2, "in": 0.0254, "ft": 0.3048}
    fu, tu = from_unit.strip().lower(), to_unit.strip().lower()
    if fu not in factors or tu not in factors:
        raise ValueError(f"Unidad de longitud no reconocida: {from_unit} -> {to_unit}")
    return float(value) * factors[fu] / factors[tu]


def water_properties_at_temp(temp_c: float = 20.0) -> dict[str, float]:
    """Propiedades físicas aproximadas del agua líquida a presión atmosférica (0–100 °C).

    - Presión de vapor: fórmula de Tetens/Antoine (a 20 °C ≈ 2338 Pa).
    - Densidad: ajuste empírico Kell/Tanaka (a 20 °C ≈ 998.2 kg/m³).
    - Viscosidad dinámica: fórmula de Vogel (a 20 °C ≈ 1.002e-3 Pa·s).
    """
    t = max(0.0, min(99.0, float(temp_c)))
    # Presión de vapor (Pa) - Antoine (NIST para agua 1–100 °C)
    p_vap_mmhg = 10.0 ** (8.07131 - 1730.63 / (233.426 + t))
    p_vap_pa = p_vap_mmhg * 133.322368
    # Densidad (kg/m³)
    rho = 999.842594 + 6.793952e-2 * t - 9.095290e-3 * t**2 + 1.001685e-4 * t**3 - 1.120083e-6 * t**4 + 6.536332e-9 * t**5
    # Viscosidad dinámica (Pa·s) - Vogel
    mu = 2.414e-5 * (10.0 ** (247.8 / (t + 273.15 - 140.0)))
    return {
        "temperature_c": t,
        "rho_kg_m3": round(float(rho), 3),
        "mu_pa_s": float(f"{mu:.6g}"),
        "p_vapor_pa": round(float(p_vap_pa), 2),
    }


# ==============================================================================
# 2. BERNOULLI IDEAL Y CONTINUIDAD
# ==============================================================================

def solve_ideal_bernoulli(
    *,
    rho: float = 1000.0,
    g: float = G_DEFAULT,
    alpha1: float = 1.0,
    alpha2: float = 1.0,
    z1_m: float = 0.0,
    z2_m: float = 0.0,
    p1_pa: float | None = 101325.0,
    p2_pa: float | None = None,
    v1_m_s: float | None = None,
    v2_m_s: float | None = None,
    d1_m: float | None = None,
    d2_m: float | None = None,
    q_m3_s: float | None = None,
    pressure_ref: str = "absolute",
    p_atm_pa: float = P_ATM_STD,
    datum_label: str = "z = 0 m (eje horizontal de referencia)",
) -> dict[str, Any]:
    """Resuelve continuidad (A1 V1 = A2 V2 = Q) y Bernoulli ideal estacionario incompresible sin pérdidas.

    Ecuación: z1 + p1/(ρg) + α1 V1²/(2g) = z2 + p2/(ρg) + α2 V2²/(2g).
    Permite resolver p2, p1, V2, V1, Q o z2 cuando los datos determinan la incógnita.
    """
    if rho <= 0 or g <= 0:
        raise ValueError("Densidad ρ y gravedad g deben ser estrictamente positivas.")

    a1 = math.pi * (d1_m ** 2) / 4.0 if (d1_m is not None and d1_m > 0) else None
    a2 = math.pi * (d2_m ** 2) / 4.0 if (d2_m is not None and d2_m > 0) else None

    # Paso 1: Continuidad cuando hay áreas y/o caudal
    q = q_m3_s
    v1 = v1_m_s
    v2 = v2_m_s
    if q is not None:
        if v1 is None and a1 is not None:
            v1 = q / a1
        if v2 is None and a2 is not None:
            v2 = q / a2
    else:
        if v1 is not None and a1 is not None:
            q = v1 * a1
            if v2 is None and a2 is not None:
                v2 = q / a2
        elif v2 is not None and a2 is not None:
            q = v2 * a2
            if v1 is None and a1 is not None:
                v1 = q / a1

    # Paso 2: Resolver la incógnita restante mediante Bernoulli
    solved_unknown = None
    p1 = p1_pa
    p2 = p2_pa
    z1 = float(z1_m)
    z2 = float(z2_m)

    if p1 is not None and p2 is None and v1 is not None and v2 is not None:
        h1 = z1 + p1 / (rho * g) + alpha1 * (v1 ** 2) / (2.0 * g)
        p2 = rho * g * (h1 - z2 - alpha2 * (v2 ** 2) / (2.0 * g))
        solved_unknown = "p2_pa"
    elif p2 is not None and p1 is None and v1 is not None and v2 is not None:
        h2 = z2 + p2 / (rho * g) + alpha2 * (v2 ** 2) / (2.0 * g)
        p1 = rho * g * (h2 - z1 - alpha1 * (v1 ** 2) / (2.0 * g))
        solved_unknown = "p1_pa"
    elif p1 is not None and p2 is not None and v1 is not None and v2 is None:
        h1 = z1 + p1 / (rho * g) + alpha1 * (v1 ** 2) / (2.0 * g)
        dyn2 = h1 - z2 - p2 / (rho * g)
        if dyn2 < -1e-12:
            raise ValueError("Energía insuficiente en la sección 2 (V2² resulta negativa bajo Bernoulli ideal).")
        v2 = math.sqrt(max(0.0, 2.0 * g * dyn2 / max(alpha2, 1e-12)))
        if a2 is not None and q is None:
            q = v2 * a2
        solved_unknown = "v2_m_s"
    elif p1 is not None and p2 is not None and v2 is not None and v1 is None:
        h2 = z2 + p2 / (rho * g) + alpha2 * (v2 ** 2) / (2.0 * g)
        dyn1 = h2 - z1 - p1 / (rho * g)
        if dyn1 < -1e-12:
            raise ValueError("Energía insuficiente en la sección 1 (V1² resulta negativa bajo Bernoulli ideal).")
        v1 = math.sqrt(max(0.0, 2.0 * g * dyn1 / max(alpha1, 1e-12)))
        if a1 is not None and q is None:
            q = v1 * a1
        solved_unknown = "v1_m_s"
    elif p1 is not None and p2 is not None and v1 is None and v2 is None and a1 is not None and a2 is not None:
        # Venturi / boquilla: resolver Q directamente desde Δp y Δz
        rhs = (z1 - z2) + (p1 - p2) / (rho * g)
        denom = (alpha2 / (a2 ** 2) - alpha1 / (a1 ** 2)) / (2.0 * g)
        if abs(denom) < 1e-18:
            raise ValueError("A1 y A2 son iguales; el caudal no queda determinado solo por Δp en Bernoulli ideal.")
        q2 = rhs / denom
        if q2 < 0:
            raise ValueError("El signo de Δp y Δz es incompatible con la relación de áreas proporcionada.")
        q = math.sqrt(q2)
        v1 = q / a1
        v2 = q / a2
        solved_unknown = "q_m3_s"
    elif p1 is not None and p2 is not None and v1 is not None and v2 is not None:
        solved_unknown = "verification"
    else:
        raise ValueError(
            "Datos insuficientes para resolver Bernoulli ideal: se requieren presiones, velocidades/diámetros y cotas con a lo sumo una incógnita."
        )

    h1 = z1 + p1 / (rho * g) + alpha1 * (v1 ** 2) / (2.0 * g)
    h2 = z2 + p2 / (rho * g) + alpha2 * (v2 ** 2) / (2.0 * g)
    hp1 = z1 + p1 / (rho * g)
    hp2 = z2 + p2 / (rho * g)
    delta_p = p2 - p1

    p1_abs = convert_pressure(p1, "Pa", "Pa", from_ref=pressure_ref, to_ref="absolute", p_atm_pa=p_atm_pa)
    p2_abs = convert_pressure(p2, "Pa", "Pa", from_ref=pressure_ref, to_ref="absolute", p_atm_pa=p_atm_pa)

    return {
        "ok": True,
        "model": "Bernoulli ideal + Continuidad (1D estacionario sin pérdidas)",
        "domain_of_validity": "Flujo estacionario, incompresible, no viscoso (sin pérdidas ni trabajo de eje) a lo largo de una línea de corriente.",
        "hypotheses": [
            f"Densidad constante ρ = {rho} kg/m³",
            f"Gravedad g = {g} m/s²",
            f"Coeficientes cinéticos α₁ = {alpha1}, α₂ = {alpha2}",
            f"Datum de elevación: {datum_label}",
            f"Referencia de presión de entrada: {pressure_ref} (p_atm = {p_atm_pa} Pa)",
            "Sin fricción viscosa ni máquinas hidráulicas entre las secciones 1 y 2",
        ],
        "solved_unknown": solved_unknown,
        "g_m_s2": g,
        "rho_kg_m3": rho,
        "alpha1": alpha1,
        "alpha2": alpha2,
        "section_1": {
            "z_m": z1,
            "v_m_s": v1,
            "p_input_pa": p1,
            "p_abs_pa": p1_abs,
            "p_gauge_pa": p1_abs - p_atm_pa,
            "piezometric_head_m": hp1,
            "velocity_head_m": alpha1 * (v1 ** 2) / (2.0 * g),
            "total_head_m": h1,
        },
        "section_2": {
            "z_m": z2,
            "v_m_s": v2,
            "p_input_pa": p2,
            "p_abs_pa": p2_abs,
            "p_gauge_pa": p2_abs - p_atm_pa,
            "piezometric_head_m": hp2,
            "velocity_head_m": alpha2 * (v2 ** 2) / (2.0 * g),
            "total_head_m": h2,
        },
        "delta_p_pa": delta_p,
        "delta_total_head_m": h2 - h1,
        "q_m3_s": q,
        "q_l_s": (q * 1e3) if q is not None else None,
        "q_m3_h": (q * 3600.0) if q is not None else None,
    }


# ==============================================================================
# 3. FACTOR DE FRICCIÓN DE DARCY Y PÉRDIDAS EN TRAMOS/VÁLVULAS
# ==============================================================================

def darcy_friction_factor(reynolds: float, rel_roughness: float = 0.0) -> dict[str, Any]:
    """Calcula el factor de fricción de DARCY f (NO Fanning).

    - Re == 0: límite de caudal nulo (f = 0, h_f = 0).
    - Re < 2300: flujo laminar plenamente desarrollado, f = 64 / Re exacto.
    - 2300 <= Re <= 4000: zona de transición explícita (interpolación cúbica suave entre laminar y Colebrook–White).
    - Re > 4000: flujo turbulento, ecuación implícita de Colebrook–White resuelta iterativamente (<1e-12).
    """
    re = abs(float(reynolds))
    rr = max(0.0, float(rel_roughness))

    if re < 1e-12:
        return {
            "f": 0.0,
            "reynolds": 0.0,
            "relative_roughness": rr,
            "regime": "reposo",
            "correlation": "Límite de caudal cero (V = 0 → h_f = 0)",
            "transition_warning": False,
        }

    if re < 2300.0:
        return {
            "f": 64.0 / re,
            "reynolds": re,
            "relative_roughness": rr,
            "regime": "laminar",
            "correlation": "Hagen–Poiseuille exacto (f_Darcy = 64 / Re)",
            "transition_warning": False,
        }

    def _colebrook(re_val: float, rr_val: float) -> float:
        # Semilla de Haaland (1983)
        inv_sqrt_f = -1.8 * math.log10((rr_val / 3.7) ** 1.11 + 6.9 / re_val)
        inv_sqrt_f = max(inv_sqrt_f, 1.0)
        for _ in range(30):
            arg = rr_val / 3.7 + 2.51 * inv_sqrt_f / re_val
            nxt = -2.0 * math.log10(max(arg, 1e-15))
            if abs(nxt - inv_sqrt_f) < 1e-13:
                inv_sqrt_f = nxt
                break
            inv_sqrt_f = nxt
        return 1.0 / (inv_sqrt_f ** 2)

    if re <= 4000.0:
        f_lam = 64.0 / 2300.0
        f_turb = _colebrook(4000.0, rr)
        xi = (re - 2300.0) / (4000.0 - 2300.0)
        # Hermite suave en [0, 1] para evitar discontinuidades en el solver del punto de operación
        w = 3.0 * xi**2 - 2.0 * xi**3
        f_val = (1.0 - w) * f_lam + w * f_turb
        return {
            "f": f_val,
            "reynolds": re,
            "relative_roughness": rr,
            "regime": "transición",
            "correlation": "Interpolación suave laminar–Colebrook en zona de transición (2300 ≤ Re ≤ 4000)",
            "transition_warning": True,
        }

    return {
        "f": _colebrook(re, rr),
        "reynolds": re,
        "relative_roughness": rr,
        "regime": "turbulento",
        "correlation": "Colebrook–White iterativo (factor de Darcy, residuo < 1e-12)",
        "transition_warning": False,
    }


def valve_opening_to_k(
    opening_pct: float | None = None,
    *,
    k_override: float | None = None,
    valve_type: str = "globe_didactic",
) -> dict[str, Any]:
    """Convierte apertura de válvula (%) a coeficiente de pérdida local K SOLO con curva didáctica explícita, o acepta K directo."""
    if k_override is not None:
        k_val = max(0.0, float(k_override))
        return {
            "k": k_val,
            "opening_pct": opening_pct,
            "mode": "direct_K",
            "source": "Coeficiente K introducido directamente por el usuario.",
        }

    if opening_pct is None:
        opening_pct = 100.0
    op = max(5.0, min(100.0, float(opening_pct)))
    # Curvas didácticas explícitas (inspiradas en valores típicos Crane TP-410 / Idelchik para fines didácticos)
    curves = {
        "globe_didactic": (6.0, 2.4, "Curva didáctica explícita de válvula de globo (K_100%=6.0, K(a)=K₀/(a/100)^2.4)"),
        "gate_didactic": (0.2, 2.8, "Curva didáctica explícita de válvula de compuerta (K_100%=0.2, K(a)=K₀/(a/100)^2.8)"),
        "butterfly_didactic": (0.45, 2.6, "Curva didáctica explícita de válvula mariposa (K_100%=0.45, K(a)=K₀/(a/100)^2.6)"),
    }
    k0, exp_p, desc = curves.get(valve_type, curves["globe_didactic"])
    k_val = k0 / ((op / 100.0) ** exp_p)
    return {
        "k": round(k_val, 4),
        "opening_pct": op,
        "mode": "didactic_curve",
        "valve_type": valve_type,
        "source": desc,
    }


def pipe_segment_losses(
    q_m3_s: float,
    *,
    length_m: float,
    diameter_m: float,
    roughness_m: float = 4.5e-5,
    k_minor: float = 0.0,
    rho: float = 1000.0,
    mu: float = 0.001,
    g: float = G_DEFAULT,
    alpha: float | None = None,
) -> dict[str, Any]:
    """Evalúa pérdidas distribuidas Darcy–Weisbach y pérdidas locales K V²/(2g) en un tramo circular.

    Maneja límite Q = 0 e inversión de flujo (Q < 0, pérdidas con signo opuesto al flujo).
    """
    if diameter_m <= 0:
        raise ValueError("El diámetro de la tubería debe ser estrictamente positivo.")
    if length_m < 0:
        raise ValueError("La longitud del tramo no puede ser negativa.")
    area = math.pi * (diameter_m ** 2) / 4.0
    v = float(q_m3_s) / area
    v_abs = abs(v)
    sign = 1.0 if q_m3_s >= 0 else -1.0
    re = rho * v_abs * diameter_m / max(mu, 1e-12)
    rel_eps = roughness_m / diameter_m
    fric = darcy_friction_factor(re, rel_eps)
    f_val = fric["f"]
    vel_head = (v_abs ** 2) / (2.0 * g)

    h_major = sign * f_val * (length_m / diameter_m) * vel_head if v_abs > 0 else 0.0
    h_minor = sign * float(k_minor) * vel_head if v_abs > 0 else 0.0
    h_total = h_major + h_minor
    dp_pa = rho * g * h_total

    # Coeficiente de corrección cinética explícito (α=2.0 laminar, α=1.05 turbulento, o valor elegido)
    alpha_used = float(alpha) if alpha is not None else (2.0 if fric["regime"] == "laminar" else 1.05)

    return {
        "q_m3_s": float(q_m3_s),
        "area_m2": area,
        "velocity_m_s": v,
        "velocity_head_m": vel_head,
        "alpha": alpha_used,
        "reynolds": re,
        "relative_roughness": rel_eps,
        "darcy_f": f_val,
        "regime": fric["regime"],
        "correlation": fric["correlation"],
        "transition_warning": fric["transition_warning"],
        "h_major_m": h_major,
        "h_minor_m": h_minor,
        "h_total_m": h_total,
        "delta_p_pa": dp_pa,
        "flow_reversed": q_m3_s < 0,
    }


# ==============================================================================
# 4. CURVAS DE BOMBA CENTRÍFUGA, AFINIDAD, SERIE/PARALELO Y NPSH
# ==============================================================================

DEFAULT_DIDACTIC_PUMP = {
    "name": "Bomba centrífuga didáctica SERAPH-150 (1450 rpm)",
    "source": "curva_didactica",
    "source_note": "Curva didáctica explícita (no corresponde a un catálogo comercial real).",
    "speed_rpm_ref": 1450.0,
    "impeller_diameter_mm": 210.0,
    "q_unit": "L/s",
    "h_unit": "m",
    "npsh_basis": "NPSH3",
    "npsh_note": "NPSH3 representa la altura neta positiva de aspiración para una caída de carga del 3 % (criterio estándar Hydraulic Institute / ISO 9906). Un margen positivo por sí solo no certifica ausencia total de cavitación incipiente.",
    # Curva tabulada realista: Q (L/s), H (m), eta (0-1), NPSHr (m)
    "table": [
        {"q": 0.0, "h": 34.0, "eta": 0.00, "npshr": 1.6},
        {"q": 4.0, "h": 33.4, "eta": 0.36, "npshr": 1.7},
        {"q": 8.0, "h": 32.0, "eta": 0.58, "npshr": 1.9},
        {"q": 12.0, "h": 29.8, "eta": 0.72, "npshr": 2.3},
        {"q": 16.0, "h": 26.6, "eta": 0.78, "npshr": 2.9},
        {"q": 20.0, "h": 22.4, "eta": 0.77, "npshr": 3.8},
        {"q": 24.0, "h": 17.0, "eta": 0.69, "npshr": 5.1},
        {"q": 28.0, "h": 10.2, "eta": 0.52, "npshr": 6.9},
        {"q": 30.0, "h": 6.2, "eta": 0.38, "npshr": 8.0},
    ],
}


def _eval_single_pump_base(pump_spec: dict[str, Any], q_m3_s: float) -> dict[str, Any]:
    """Evalúa una sola bomba en su velocidad de referencia (curva tabulada o polinómica)."""
    q_unit = pump_spec.get("q_unit", "L/s")
    q_in = convert_flow(q_m3_s, "m3/s", q_unit)

    if pump_spec.get("poly_h_coeffs") is not None:
        # Polinomio en q_in (p. ej. H_b = 30 - 0.02 q^2 -> [30, 0, -0.02])
        coeffs = pump_spec["poly_h_coeffs"]
        h_val = sum(float(c) * (q_in ** i) for i, c in enumerate(coeffs))
        q_min = float(pump_spec.get("q_min", 0.0))
        q_max = float(pump_spec.get("q_max", 40.0))
        eta_val = pump_spec.get("eta_const")
        npshr_val = pump_spec.get("npshr_const")
        if pump_spec.get("poly_npshr_coeffs") is not None:
            npshr_val = sum(float(c) * (q_in ** i) for i, c in enumerate(pump_spec["poly_npshr_coeffs"]))
        return {
            "h_m": float(h_val),
            "eta": float(eta_val) if eta_val is not None else None,
            "npshr_m": float(npshr_val) if npshr_val is not None else None,
            "in_range": q_min - 1e-9 <= q_in <= q_max + 1e-9,
            "q_min_m3_s": convert_flow(q_min, q_unit, "m3/s"),
            "q_max_m3_s": convert_flow(q_max, q_unit, "m3/s"),
        }

    table = sorted(pump_spec.get("table") or DEFAULT_DIDACTIC_PUMP["table"], key=lambda r: float(r["q"]))
    qs = np.array([float(r["q"]) for r in table], dtype=float)
    hs = np.array([float(r["h"]) for r in table], dtype=float)
    q_min, q_max = float(qs[0]), float(qs[-1])
    in_range = (q_min - 1e-9) <= q_in <= (q_max + 1e-9)
    q_clamped = max(q_min, min(q_max, q_in))
    h_val = float(np.interp(q_clamped, qs, hs))

    has_eta = all(r.get("eta") is not None for r in table)
    eta_val = float(np.interp(q_clamped, qs, np.array([float(r["eta"]) for r in table], dtype=float))) if has_eta else None

    has_npsh = all(r.get("npshr") is not None for r in table)
    npshr_val = float(np.interp(q_clamped, qs, np.array([float(r["npshr"]) for r in table], dtype=float))) if has_npsh else None

    return {
        "h_m": h_val,
        "eta": eta_val,
        "npshr_m": npshr_val,
        "in_range": in_range,
        "q_min_m3_s": convert_flow(q_min, q_unit, "m3/s"),
        "q_max_m3_s": convert_flow(q_max, q_unit, "m3/s"),
    }


def evaluate_pump_station(
    pump_spec: dict[str, Any],
    q_total_m3_s: float,
    *,
    speed_rpm: float | None = None,
    config: str = "single",  # single | series | parallel
    n_pumps: int = 1,
) -> dict[str, Any]:
    """Evalúa estación de bombeo (individual, serie o paralelo) y leyes de afinidad por velocidad."""
    n = max(1, int(n_pumps if config in ("series", "parallel") else 1))
    n_ref = float(pump_spec.get("speed_rpm_ref", 1450.0))
    n_run = float(speed_rpm) if (speed_rpm is not None and speed_rpm > 0) else n_ref
    ratio = n_run / n_ref
    affinity_applied = abs(ratio - 1.0) > 1e-6

    # En paralelo: cada bomba lleva Q_total / n; en serie: cada bomba lleva Q_total y se suman alturas
    q_each = (q_total_m3_s / n) if config == "parallel" else q_total_m3_s
    # Leyes de afinidad: Q_run / Q_ref = N / N_ref => Q_ref_equiv = Q_each / ratio
    q_ref_equiv = q_each / max(ratio, 1e-6)
    base = _eval_single_pump_base(pump_spec, q_ref_equiv)

    h_each = base["h_m"] * (ratio ** 2)
    h_total = (h_each * n) if config == "series" else h_each
    npshr_est = (base["npshr_m"] * (ratio ** 2)) if base["npshr_m"] is not None else None

    q_min_total = base["q_min_m3_s"] * ratio * (n if config == "parallel" else 1)
    q_max_total = base["q_max_m3_s"] * ratio * (n if config == "parallel" else 1)

    return {
        "h_m": h_total,
        "h_each_m": h_each,
        "eta": base["eta"],
        "npshr_m": npshr_est,
        "in_range": base["in_range"],
        "q_min_m3_s": q_min_total,
        "q_max_m3_s": q_max_total,
        "speed_rpm": n_run,
        "speed_rpm_ref": n_ref,
        "affinity_applied": affinity_applied,
        "affinity_note": (
            f"Estimación por leyes de afinidad (N/N₀ = {ratio:.3f}, Q∝N, H∝N², P∝N³, NPSHr≈∝N²; "
            "válida a eficiencia aproximadamente constante y sin efectos de viscosidad/cavitación; usar curvas del fabricante si existen)."
            if affinity_applied else ""
        ),
        "config": config,
        "n_pumps": n,
    }


def compute_pump_bep(pump_spec: dict[str, Any], *, speed_rpm: float | None = None, config: str = "single", n_pumps: int = 1) -> dict[str, Any] | None:
    """Encuentra el punto de máxima eficiencia (BEP) si la bomba dispone de curva de eficiencia tabulada."""
    table = pump_spec.get("table")
    if not table or not all(r.get("eta") is not None for r in table):
        return None
    best = max(table, key=lambda r: float(r["eta"]))
    q_unit = pump_spec.get("q_unit", "L/s")
    q_ref = convert_flow(float(best["q"]), q_unit, "m3/s")
    n_ref = float(pump_spec.get("speed_rpm_ref", 1450.0))
    n_run = float(speed_rpm) if (speed_rpm is not None and speed_rpm > 0) else n_ref
    ratio = n_run / n_ref
    n = max(1, int(n_pumps if config in ("series", "parallel") else 1))
    q_bep = q_ref * ratio * (n if config == "parallel" else 1)
    h_bep = float(best["h"]) * (ratio ** 2) * (n if config == "series" else 1)
    return {
        "q_bep_m3_s": q_bep,
        "q_bep_l_s": q_bep * 1e3,
        "h_bep_m": h_bep,
        "eta_max": float(best["eta"]),
    }


def compute_npsh_analysis(
    *,
    p_surface_abs_pa: float,
    p_vapor_pa: float,
    rho: float = 1000.0,
    g: float = G_DEFAULT,
    z_surface_m: float = 0.0,
    z_pump_ref_m: float = 2.0,
    h_loss_suction_m: float = 1.5,
    v_suction_m_s: float = 0.0,
    z_gauge_m: float | None = None,
    p_flange_static_abs_pa: float | None = None,
    npshr_m: float | None = None,
    npsh_basis: str = "NPSH3",
) -> dict[str, Any]:
    """Calcula NPSHa por las dos rutas equivalentes (depósito de aspiración y brida de aspiración) y verifica concordancia.

    Ruta A (depósito grande con V_superficie ≈ 0):
        NPSHa = (p_superficie_abs - p_vapor)/(ρg) + z_superficie - z_ref_bomba - h_L_asp
    Ruta B (brida de aspiración, presión estática absoluta + carga cinética + corrección de cota):
        NPSHa = (p_brida_estatica_abs - p_vapor)/(ρg) + V_asp²/(2g) + (z_manometro - z_ref_bomba)
    """
    gamma = rho * g
    # Ruta A: desde el depósito
    npsha_tank = (p_surface_abs_pa - p_vapor_pa) / gamma + (z_surface_m - z_pump_ref_m) - h_loss_suction_m

    # Presión estática absoluta consistente en la brida (a cota z_g = z_gauge_m o z_pump_ref_m)
    z_g = z_pump_ref_m if z_gauge_m is None else float(z_gauge_m)
    v_head_s = (v_suction_m_s ** 2) / (2.0 * g)
    if p_flange_static_abs_pa is None:
        # De la ecuación de energía entre superficie del depósito y brida de aspiración (sin doble conteo de h_L_asp):
        # z_surf + p_surf_abs/(ρg) = z_g + p_brida_abs/(ρg) + V_s²/(2g) + h_L_asp
        p_flange_calc = p_surface_abs_pa + gamma * (z_surface_m - z_g - v_head_s - h_loss_suction_m)
    else:
        p_flange_calc = float(p_flange_static_abs_pa)

    # Ruta B: desde la brida de aspiración
    npsha_flange = (p_flange_calc - p_vapor_pa) / gamma + v_head_s + (z_g - z_pump_ref_m)
    route_diff_m = abs(npsha_tank - npsha_flange)

    margin_m = (npsha_tank - npshr_m) if npshr_m is not None else None
    ratio = (npsha_tank / npshr_m) if (npshr_m is not None and npshr_m > 0) else None

    if npshr_m is None:
        status = "npshr_missing"
        status_note = (
            f"NPSHa = {npsha_tank:.3f} m. Falta la curva o valor de NPSHr de la bomba para evaluar el margen de cavitación."
        )
    elif margin_m < 0:
        status = "cavitation_risk_high"
        status_note = (
            f"RIESGO CRÍTICO DE CAVITACIÓN: NPSHa ({npsha_tank:.3f} m) < NPSHr ({npshr_m:.3f} m), margen = {margin_m:.3f} m."
        )
    elif margin_m < 0.6 or (ratio is not None and ratio < 1.15):
        status = "margin_tight"
        status_note = (
            f"Margen de aspiración ajustado: NPSHa = {npsha_tank:.3f} m, NPSHr = {npshr_m:.3f} m, margen = +{margin_m:.3f} m (relación {ratio:.2f})."
        )
    else:
        status = "margin_positive"
        status_note = (
            f"Margen positivo: NPSHa = {npsha_tank:.3f} m, NPSHr = {npshr_m:.3f} m, margen = +{margin_m:.3f} m (relación {ratio:.2f}). "
            "Nota: un margen positivo frente a NPSH3 (caída de carga del 3 %) no certifica por sí solo ausencia total de cavitación incipiente."
        )

    return {
        "npsha_tank_m": npsha_tank,
        "npsha_flange_m": npsha_flange,
        "npsha_m": npsha_tank,
        "routes_agreement_diff_m": route_diff_m,
        "routes_agree": route_diff_m < 1e-6,
        "p_flange_static_abs_pa": p_flange_calc,
        "v_suction_head_m": v_head_s,
        "npshr_m": npshr_m,
        "margin_m": margin_m,
        "ratio": ratio,
        "npsh_basis": npsh_basis,
        "npsh3_explanation": (
            "NPSH3 corresponde al valor de NPSH donde la carga total de la bomba cae un 3 % por desarrollo de vapor en el impulsor; "
            "la cavitación incipiente puede iniciarse a valores mayores de NPSHa."
            if npsh_basis == "NPSH3" else ""
        ),
        "status": status,
        "status_note": status_note,
    }


# ==============================================================================
# 5. CIRCUITO HIDRÁULICO 1D COMPLETO (DEPÓSITOS + TUBERÍAS + VÁLVULAS + BOMBA)
# ==============================================================================

def default_two_reservoir_pump_config() -> dict[str, Any]:
    """Configuración didáctica explícita de dos depósitos conectados por tubería, válvulas y bomba centrífuga."""
    return {
        "title": "Circuito hidráulico 1D: dos depósitos con bomba centrífuga y válvulas",
        "datum_label": "z = 0 m (nivel de referencia en eje del depósito 1)",
        "flow_direction_label": "Positivo: Depósito 1 (aspiración) → Bomba → Depósito 2 (descarga)",
        "g_m_s2": G_DEFAULT,
        "p_atm_pa": P_ATM_STD,
        "temperature_c": 20.0,
        "rho_kg_m3": 998.2,
        "mu_pa_s": 0.001002,
        "p_vapor_pa": 2338.0,
        "alpha": 1.05,
        # Depósito 1 (aspiración)
        "z1_m": 0.0,
        "p1_value": 0.0,
        "p1_unit": "kPa",
        "p1_ref": "gauge",  # abierto a la atmósfera
        # Tramo de aspiración
        "l_suction_m": 12.0,
        "d_suction_mm": 125.0,
        "roughness_suction_mm": 0.045,
        "k_suction_fittings": 1.4,  # entrada con rejilla + codo 90°
        "suction_valve_opening_pct": 100.0,
        "suction_valve_k_override": None,
        "suction_valve_type": "gate_didactic",
        # Bomba centrífuga
        "z_pump_m": 1.5,
        "pump_enabled": True,
        "pump_config": "single",  # single | series | parallel
        "n_pumps": 1,
        "pump_speed_rpm": 1450.0,
        "pump_spec": DEFAULT_DIDACTIC_PUMP,
        # Tramo de descarga
        "l_discharge_m": 140.0,
        "d_discharge_mm": 100.0,
        "roughness_discharge_mm": 0.045,
        "k_discharge_fittings": 2.8,  # válvula check + 2 codos + salida a depósito
        "discharge_valve_opening_pct": 100.0,
        "discharge_valve_k_override": None,
        "discharge_valve_type": "globe_didactic",
        # Depósito 2 (descarga)
        "z2_m": 12.0,
        "p2_value": 0.0,
        "p2_unit": "kPa",
        "p2_ref": "gauge",
        # Visualización / estado interactivo
        "ideal_mode": False,
        "flow_display_unit": "L/s",
        "pressure_display_unit": "kPa",
        "selected_component": None,
        "highlighted_components": [],
    }


def solve_operating_point_generic(
    pump_head_fn,
    system_head_fn,
    q_min: float,
    q_max: float,
    n_scan: int = 320,
) -> dict[str, Any]:
    """Resuelve H_bomba(Q) = H_sistema(Q) detectando raíz única, ausencia de intersección o múltiples raíces."""
    qs = np.linspace(q_min, q_max, n_scan)
    diffs = np.array([float(pump_head_fn(float(q))) - float(system_head_fn(float(q))) for q in qs], dtype=float)
    roots: list[float] = []

    def _bisect(a: float, b: float, fa: float, fb: float) -> float:
        lo, hi, flo = a, b, fa
        for _ in range(60):
            mid = 0.5 * (lo + hi)
            fm = float(pump_head_fn(mid)) - float(system_head_fn(mid))
            if abs(fm) < 1e-11 or abs(hi - lo) < 1e-12:
                return mid
            if (flo <= 0 <= fm) or (fm <= 0 <= flo):
                hi = mid
            else:
                lo, flo = mid, fm
        return 0.5 * (lo + hi)

    for i in range(len(qs) - 1):
        d0, d1 = float(diffs[i]), float(diffs[i + 1])
        if abs(d0) < 1e-11:
            r = float(qs[i])
            if not roots or abs(r - roots[-1]) > 1e-6:
                roots.append(r)
        elif d0 * d1 < 0:
            r = _bisect(float(qs[i]), float(qs[i + 1]), d0, d1)
            if not roots or abs(r - roots[-1]) > 1e-6:
                roots.append(r)

    if not roots:
        if diffs[0] < 0:
            status = "no_intersection_head_too_high"
            reason = (
                f"No existe punto de operación: la carga estática del sistema ({system_head_fn(q_min):.2f} m) "
                f"supera la carga a caudal nulo de la bomba ({pump_head_fn(q_min):.2f} m)."
            )
        else:
            status = "out_of_curve_high_flow"
            reason = (
                f"La intersección cae fuera del rango válido de la curva de la bomba (Q > {q_max * 1e3:.2f} L/s): "
                f"al caudal máximo la bomba aún entrega {pump_head_fn(q_max):.2f} m frente a {system_head_fn(q_max):.2f} m del sistema."
            )
        return {"ok": False, "status": status, "reason": reason, "roots_m3_s": [], "q_op_m3_s": None}

    # Si hay múltiples raíces, preferir la raíz estable donde d(H_sys - H_pump)/dQ > 0 (mayor caudal)
    q_op = roots[-1]
    status = "multiple_intersections" if len(roots) > 1 else "ok"
    reason = (
        f"Se detectaron {len(roots)} intersecciones posibles (Q = {[round(r * 1e3, 2) for r in roots]} L/s); "
        "se selecciona la intersección de mayor caudal (pendiente estable dH_sistema/dQ > dH_bomba/dQ)."
        if len(roots) > 1 else "Punto de operación único dentro del rango válido de la curva."
    )
    return {"ok": True, "status": status, "reason": reason, "roots_m3_s": roots, "q_op_m3_s": q_op}


def solve_pump_system_analytical(
    *,
    pump_poly_h_l_s: list[float],
    system_poly_h_l_s: list[float],
    rho: float = 1000.0,
    g: float = G_DEFAULT,
    eta: float | None = 0.75,
    q_max_l_s: float = 50.0,
) -> dict[str, Any]:
    """Resuelve un par bomba–sistema dado por curvas polinómicas en L/s (caso de prueba de aceptación #3)."""
    def h_pump(q_m3_s: float) -> float:
        ql = q_m3_s * 1e3
        return sum(float(c) * (ql ** i) for i, c in enumerate(pump_poly_h_l_s))

    def h_sys(q_m3_s: float) -> float:
        ql = q_m3_s * 1e3
        return sum(float(c) * (ql ** i) for i, c in enumerate(system_poly_h_l_s))

    sol = solve_operating_point_generic(h_pump, h_sys, 0.0, q_max_l_s * 1e-3)
    if not sol["ok"]:
        return {**sol, "model": "Curva bomba vs sistema 1D (didáctica)"}
    q_op = sol["q_op_m3_s"]
    h_op = h_pump(q_op)
    p_hyd_w = rho * g * q_op * h_op
    p_shaft_w = (p_hyd_w / eta) if (eta is not None and eta > 0) else None
    return {
        "ok": True,
        "status": sol["status"],
        "reason": sol["reason"],
        "g_m_s2": g,
        "rho_kg_m3": rho,
        "q_op_m3_s": q_op,
        "q_op_l_s": q_op * 1e3,
        "q_op_m3_h": q_op * 3600.0,
        "h_op_m": h_op,
        "eta": eta,
        "hydraulic_power_kw": p_hyd_w / 1000.0,
        "shaft_power_kw": (p_shaft_w / 1000.0) if p_shaft_w is not None else None,
        "model": "Cruce H_bomba(Q) = H_sistema(Q) (modelo didáctico 1D)",
    }


def _build_circuit_svg(
    res: dict[str, Any],
    *,
    selected_id: str | None = None,
    highlighted_ids: list[str] | None = None,
) -> str:
    """Construye esquema interactivo SVG con componentes seleccionables y resaltado contextual."""
    hi = set(highlighted_ids or [])
    if selected_id:
        hi.add(selected_id)

    cfg = res["config"]
    op = res["operating_point"]
    st_map = {s["id"]: s for s in res["stations"]}
    max_loss_id = res["loss_breakdown"]["max_loss_component_id"]

    def stroke_for(cid: str, base: str = "#7dc5bd") -> tuple[str, str]:
        if cid in hi:
            return "#ffd37a", "3.2"
        if cid == max_loss_id:
            return "#f08f73", "2.6"
        return base, "2.0"

    def glow_cls(cid: str) -> str:
        if cid in hi:
            return ' class="fluid-comp fluid-highlighted"'
        if cid == max_loss_id:
            return ' class="fluid-comp fluid-maxloss"'
        return ' class="fluid-comp"'

    q_txt = f"{op['q_l_s']:.2f} L/s ({op['q_m3_h']:.1f} m³/h)" if op["ok"] else "Sin flujo / sin intersección"
    h_txt = f"H_op = {op['h_op_m']:.2f} m" if op["ok"] else "—"
    npsh = res["npsh"]
    npsh_txt = (
        f"NPSHa = {npsh['npsha_m']:.2f} m · NPSHr = {npsh['npshr_m']:.2f} m · Margen = {npsh['margin_m']:+.2f} m"
        if npsh.get("npshr_m") is not None
        else f"NPSHa = {npsh['npsha_m']:.2f} m · NPSHr no provisto"
    )

    c_r1, w_r1 = stroke_for("reservoir_1", "#6eb7c4")
    c_sp, w_sp = stroke_for("suction_pipe", "#7dc5bd")
    c_sv, w_sv = stroke_for("suction_valve", "#8bc4b8")
    c_pm, w_pm = stroke_for("pump", "#e7bf7c")
    c_dv, w_dv = stroke_for("discharge_valve", "#8bc4b8")
    c_dp, w_dp = stroke_for("discharge_pipe", "#7dc5bd")
    c_r2, w_r2 = stroke_for("reservoir_2", "#6eb7c4")

    sv_pct = cfg.get("suction_valve_opening_pct", 100.0)
    dv_pct = cfg.get("discharge_valve_opening_pct", 100.0)
    z1 = cfg["z1_m"]
    z2 = cfg["z2_m"]
    zp = cfg["z_pump_m"]

    svg = (
        '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 700 265" width="100%" role="img" '
        'aria-label="Esquema hidráulico interactivo 1D de depósitos, tuberías, válvulas y bomba">'
        '<rect x="0" y="0" width="700" height="265" rx="10" fill="#071218"/>'
        # Encabezado de estado
        f'<text x="16" y="21" fill="#e7bf7c" font-size="11.5" font-family="Consolas,monospace">'
        f'Q = {q_txt} · {h_txt} · {npsh_txt}</text>'
        f'<text x="16" y="38" fill="#9bb2b5" font-size="10.2" font-family="Segoe UI,sans-serif">'
        f'Sentido positivo → · Datum {cfg["datum_label"]} · Clic en cualquier componente para inspeccionar sección</text>'
        # Depósito 1
        f'<g data-fluid-id="reservoir_1"{glow_cls("reservoir_1")} style="cursor:pointer">'
        f'<rect x="26" y="128" width="84" height="92" rx="4" fill="#0d2530" stroke="{c_r1}" stroke-width="{w_r1}"/>'
        f'<rect x="29" y="148" width="78" height="69" fill="#1d5b7266"/>'
        f'<line x1="29" y1="148" x2="107" y2="148" stroke="#8de0f0" stroke-width="1.6" stroke-dasharray="4 2"/>'
        f'<text x="68" y="176" text-anchor="middle" fill="#eaf3f2" font-size="10.5" font-family="Consolas,monospace">Depósito 1</text>'
        f'<text x="68" y="192" text-anchor="middle" fill="#9fd2d9" font-size="9.5" font-family="Consolas,monospace">z₁={z1:.1f} m</text>'
        '</g>'
        # Tubería de aspiración
        f'<g data-fluid-id="suction_pipe"{glow_cls("suction_pipe")} style="cursor:pointer">'
        f'<line x1="110" y1="192" x2="262" y2="192" stroke="{c_sp}" stroke-width="{float(w_sp)+3.2:.1f}" stroke-linecap="round"/>'
        f'<text x="160" y="212" text-anchor="middle" fill="#9fd2d9" font-size="9.5" font-family="Consolas,monospace">'
        f'Aspiración D={cfg["d_suction_mm"]:.0f}mm L={cfg["l_suction_m"]:.0f}m</text>'
        '</g>'
        # Válvula de aspiración
        f'<g data-fluid-id="suction_valve"{glow_cls("suction_valve")} style="cursor:pointer">'
        f'<polygon points="172,180 190,192 172,204" fill="#102933" stroke="{c_sv}" stroke-width="{w_sv}"/>'
        f'<polygon points="208,180 190,192 208,204" fill="#102933" stroke="{c_sv}" stroke-width="{w_sv}"/>'
        f'<line x1="190" y1="192" x2="190" y2="172" stroke="{c_sv}" stroke-width="1.8"/>'
        f'<line x1="180" y1="172" x2="200" y2="172" stroke="{c_sv}" stroke-width="2.0"/>'
        f'<text x="190" y="164" text-anchor="middle" fill="#d8e9e6" font-size="9.2" font-family="Consolas,monospace">V. Asp {sv_pct:.0f}%</text>'
        '</g>'
        # Bomba centrífuga
        f'<g data-fluid-id="pump"{glow_cls("pump")} style="cursor:pointer">'
        f'<circle cx="288" cy="186" r="26" fill="#1b2419" stroke="{c_pm}" stroke-width="{w_pm}"/>'
        f'<polygon points="280,174 306,186 280,198" fill="{c_pm}" opacity="0.88"/>'
        f'<text x="288" y="226" text-anchor="middle" fill="#f3d69b" font-size="10" font-family="Consolas,monospace">'
        f'Bomba ({cfg["pump_config"]}) z={zp:.1f}m</text>'
        f'<text x="288" y="239" text-anchor="middle" fill="#b4c8c9" font-size="9" font-family="Consolas,monospace">'
        f'{cfg["pump_speed_rpm"]:.0f} rpm · H={op["h_op_m"]:.1f}m</text>'
        '</g>'
        # Tubería de descarga
        f'<g data-fluid-id="discharge_pipe"{glow_cls("discharge_pipe")} style="cursor:pointer">'
        f'<polyline fill="none" points="314,186 435,186 485,112 586,112" stroke="{c_dp}" stroke-width="{float(w_dp)+3.2:.1f}" stroke-linejoin="round"/>'
        f'<text x="488" y="156" text-anchor="middle" fill="#9fd2d9" font-size="9.5" font-family="Consolas,monospace">'
        f'Descarga D={cfg["d_discharge_mm"]:.0f}mm L={cfg["l_discharge_m"]:.0f}m</text>'
        '</g>'
        # Válvula de descarga
        f'<g data-fluid-id="discharge_valve"{glow_cls("discharge_valve")} style="cursor:pointer">'
        f'<polygon points="354,174 374,186 354,198" fill="#102933" stroke="{c_dv}" stroke-width="{w_dv}"/>'
        f'<polygon points="394,174 374,186 394,198" fill="#102933" stroke="{c_dv}" stroke-width="{w_dv}"/>'
        f'<line x1="374" y1="186" x2="374" y2="164" stroke="{c_dv}" stroke-width="1.8"/>'
        f'<line x1="363" y1="164" x2="385" y2="164" stroke="{c_dv}" stroke-width="2.2"/>'
        f'<text x="374" y="155" text-anchor="middle" fill="#ffe2a3" font-size="9.5" font-family="Consolas,monospace">V. Desc {dv_pct:.0f}%</text>'
        '</g>'
        # Depósito 2
        f'<g data-fluid-id="reservoir_2"{glow_cls("reservoir_2")} style="cursor:pointer">'
        f'<rect x="586" y="72" width="88" height="96" rx="4" fill="#0d2530" stroke="{c_r2}" stroke-width="{w_r2}"/>'
        f'<rect x="589" y="96" width="82" height="69" fill="#1d5b7266"/>'
        f'<line x1="589" y1="96" x2="671" y2="96" stroke="#8de0f0" stroke-width="1.6" stroke-dasharray="4 2"/>'
        f'<text x="630" y="124" text-anchor="middle" fill="#eaf3f2" font-size="10.5" font-family="Consolas,monospace">Depósito 2</text>'
        f'<text x="630" y="140" text-anchor="middle" fill="#9fd2d9" font-size="9.5" font-family="Consolas,monospace">z₂={z2:.1f} m</text>'
        '</g>'
        # Indicador de mayor pérdida
        f'<text x="16" y="255" fill="#f08f73" font-size="10.2" font-family="Segoe UI,sans-serif">'
        f'Mayor pérdida de carga: {res["loss_breakdown"]["max_loss_label"]} ({res["loss_breakdown"]["max_loss_m"]:.2f} m · {res["loss_breakdown"]["max_loss_pct"]:.1f}% del total {res["loss_breakdown"]["total_loss_m"]:.2f} m)</text>'
        "</svg>"
    )
    return svg


def _build_hgl_egl_and_pump_svg(
    res: dict[str, Any],
    *,
    previous_res: dict[str, Any] | None = None,
) -> str:
    """Grafica lado a lado: (izq) Línea Piezométrica HGL y Línea de Energía EGL; (der) Curva Bomba vs Sistema."""
    w, h = 700, 240
    # Panel izquierdo: HGL / EGL
    stations = res["stations"]
    xs = [s["s_norm"] for s in stations]
    hgls = [s["hgl_m"] for s in stations]
    egls = [s["egl_m"] for s in stations]
    zs = [s["z_m"] for s in stations]

    all_y = list(hgls) + list(egls) + list(zs)
    if previous_res:
        all_y += [s["egl_m"] for s in previous_res["stations"]] + [s["hgl_m"] for s in previous_res["stations"]]
    y_min = min(all_y) - 2.0
    y_max = max(all_y) + 2.5
    if y_max - y_min < 5.0:
        y_max = y_min + 5.0

    lx0, lx1, ly0, ly1 = 44.0, 332.0, 36.0, 202.0

    def map_l(sn: float, yv: float) -> tuple[float, float]:
        px = lx0 + sn * (lx1 - lx0)
        py = ly1 - (yv - y_min) / (y_max - y_min) * (ly1 - ly0)
        return px, py

    def poly_str(pts: list[tuple[float, float]]) -> str:
        return " ".join(f"{x:.1f},{y:.1f}" for x, y in pts)

    egl_pts = poly_str([map_l(x, y) for x, y in zip(xs, egls)])
    hgl_pts = poly_str([map_l(x, y) for x, y in zip(xs, hgls)])
    z_pts = poly_str([map_l(x, y) for x, y in zip(xs, zs)])
    prev_egl_svg = ""
    if previous_res:
        p_st = previous_res["stations"]
        prev_pts = poly_str([map_l(s["s_norm"], s["egl_m"]) for s in p_st])
        prev_egl_svg = f'<polyline fill="none" stroke="#e7bf7c66" stroke-width="1.6" stroke-dasharray="4 3" points="{prev_pts}"/>'

    # Panel derecho: H_bomba(Q) vs H_sistema(Q) con ejes idénticos en comparación
    rx0, rx1, ry0, ry1 = 388.0, 682.0, 36.0, 202.0
    curves = res["curves"]
    q_grid = curves["q_l_s"]
    hp_grid = curves["h_pump_m"]
    hs_grid = curves["h_system_m"]
    hs_ideal_grid = curves["h_system_ideal_m"]

    q_max_ax = max(q_grid) if q_grid else 30.0
    h_vals = list(hp_grid) + [min(v, max(hp_grid) * 1.35 + 10) for v in hs_grid]
    if previous_res and previous_res.get("curves"):
        q_max_ax = max(q_max_ax, max(previous_res["curves"]["q_l_s"]))
        h_vals += list(previous_res["curves"]["h_pump_m"])
    h_min_ax = min(0.0, min(h_vals) - 2.0)
    h_max_ax = max(h_vals) + 3.0

    def map_r(ql: float, hv: float) -> tuple[float, float]:
        px = rx0 + (ql / max(q_max_ax, 1e-6)) * (rx1 - rx0)
        hc = max(h_min_ax, min(h_max_ax, hv))
        py = ry1 - (hc - h_min_ax) / max(h_max_ax - h_min_ax, 1e-6) * (ry1 - ry0)
        return px, py

    pump_pts = poly_str([map_r(q, hv) for q, hv in zip(q_grid, hp_grid)])
    sys_pts = poly_str([map_r(q, hv) for q, hv in zip(q_grid, hs_grid)])
    ideal_pts = poly_str([map_r(q, hv) for q, hv in zip(q_grid, hs_ideal_grid)])

    prev_sys_svg = ""
    if previous_res and previous_res.get("curves"):
        pc = previous_res["curves"]
        p_sys_pts = poly_str([map_r(q, hv) for q, hv in zip(pc["q_l_s"], pc["h_system_m"])])
        prev_sys_svg += f'<polyline fill="none" stroke="#f08f7377" stroke-width="1.6" stroke-dasharray="4 3" points="{p_sys_pts}"/>'
        if previous_res["operating_point"]["ok"]:
            pq, ph = previous_res["operating_point"]["q_l_s"], previous_res["operating_point"]["h_op_m"]
            ppx, ppy = map_r(pq, ph)
            prev_sys_svg += f'<circle cx="{ppx:.1f}" cy="{ppy:.1f}" r="4.2" fill="none" stroke="#f08f73" stroke-width="1.8"/>'

    op_dot = ""
    if res["operating_point"]["ok"]:
        oq, oh = res["operating_point"]["q_l_s"], res["operating_point"]["h_op_m"]
        ox, oy = map_r(oq, oh)
        op_dot = (
            f'<line x1="{ox:.1f}" y1="{oy:.1f}" x2="{ox:.1f}" y2="{ry1:.1f}" stroke="#ffd37a66" stroke-dasharray="3 2"/>'
            f'<line x1="{rx0:.1f}" y1="{oy:.1f}" x2="{ox:.1f}" y2="{oy:.1f}" stroke="#ffd37a66" stroke-dasharray="3 2"/>'
            f'<circle cx="{ox:.1f}" cy="{oy:.1f}" r="5.0" fill="#ffd37a" stroke="#071218" stroke-width="1.4"/>'
        )

    station_dots = []
    for s in stations:
        px, py = map_l(s["s_norm"], s["egl_m"])
        station_dots.append(
            f'<circle cx="{px:.1f}" cy="{py:.1f}" r="3.4" fill="#e7bf7c" data-fluid-id="{s["id"]}" style="cursor:pointer">'
            f'<title>{s["label"]}: z={s["z_m"]:.2f}m, HGL={s["hgl_m"]:.2f}m, EGL={s["egl_m"]:.2f}m, V={s["v_m_s"]:.2f}m/s</title></circle>'
        )

    svg = (
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {w} {h}" width="100%" role="img" '
        'aria-label="Línea piezométrica HGL, línea de energía EGL y curva bomba frente a sistema">'
        f'<rect x="0" y="0" width="{w}" height="{h}" rx="10" fill="#071218"/>'
        # Ejes izquierda
        f'<line x1="{lx0}" y1="{ly0}" x2="{lx0}" y2="{ly1}" stroke="#3e5963"/>'
        f'<line x1="{lx0}" y1="{ly1}" x2="{lx1}" y2="{ly1}" stroke="#3e5963"/>'
        f'<text x="{lx0}" y="22" fill="#e7bf7c" font-size="11" font-family="Consolas,monospace">EGL (dorado) y HGL (cian) [m]</text>'
        f'<text x="8" y="{ly0+6:.0f}" fill="#8ba3a7" font-size="9" font-family="Consolas,monospace">{y_max:.0f}m</text>'
        f'<text x="8" y="{ly1:.0f}" fill="#8ba3a7" font-size="9" font-family="Consolas,monospace">{y_min:.0f}m</text>'
        f'<polyline fill="none" stroke="#536b73" stroke-width="1.3" stroke-dasharray="3 3" points="{z_pts}"/>'
        f'{prev_egl_svg}'
        f'<polyline fill="none" stroke="#7dc5bd" stroke-width="2.1" points="{hgl_pts}"/>'
        f'<polyline fill="none" stroke="#e7bf7c" stroke-width="2.3" points="{egl_pts}"/>'
        + "".join(station_dots)
        + f'<text x="{lx0}" y="222" fill="#9bb2b5" font-size="9.5" font-family="Segoe UI,sans-serif">Cota z (gris) · HGL (cian) · EGL (dorado){" · Anterior (punteado)" if previous_res else ""}</text>'
        # Ejes derecha
        f'<line x1="{rx0}" y1="{ry0}" x2="{rx0}" y2="{ry1}" stroke="#3e5963"/>'
        f'<line x1="{rx0}" y1="{ry1}" x2="{rx1}" y2="{ry1}" stroke="#3e5963"/>'
        f'<text x="{rx0}" y="22" fill="#e7bf7c" font-size="11" font-family="Consolas,monospace">Bomba (dorado) vs Sistema (coral) [m vs L/s]</text>'
        f'<text x="{rx0-34:.0f}" y="{ry0+6:.0f}" fill="#8ba3a7" font-size="9" font-family="Consolas,monospace">{h_max_ax:.0f}m</text>'
        f'<text x="{rx0-34:.0f}" y="{ry1:.0f}" fill="#8ba3a7" font-size="9" font-family="Consolas,monospace">{h_min_ax:.0f}m</text>'
        f'<text x="{rx1-34:.0f}" y="{ry1+14:.0f}" fill="#8ba3a7" font-size="9" font-family="Consolas,monospace">{q_max_ax:.0f} L/s</text>'
        f'<polyline fill="none" stroke="#5d828c" stroke-width="1.3" stroke-dasharray="4 3" points="{ideal_pts}"/>'
        f'{prev_sys_svg}'
        f'<polyline fill="none" stroke="#e7bf7c" stroke-width="2.3" points="{pump_pts}"/>'
        f'<polyline fill="none" stroke="#f08f73" stroke-width="2.3" points="{sys_pts}"/>'
        f'{op_dot}'
        f'<text x="{rx0}" y="222" fill="#9bb2b5" font-size="9.5" font-family="Segoe UI,sans-serif">Ideal (gris) · Real (coral) · Punto de operación (●){" · Anterior (○)" if previous_res else ""}</text>'
        "</svg>"
    )
    return svg


def solve_circuit_1d(
    params: dict[str, Any] | None = None,
    *,
    previous_result: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Resuelve el circuito hidráulico 1D completo (ideal y real), punto de operación, HGL/EGL y NPSH."""
    cfg = default_two_reservoir_pump_config()
    if params:
        for k, v in params.items():
            if v is not None:
                cfg[k] = v

    # Si el usuario cambió temperatura sin fijar manualmente p_vapor/rho/mu, actualizar propiedades del agua
    if params and "temperature_c" in params and "p_vapor_pa" not in params:
        wp = water_properties_at_temp(float(cfg["temperature_c"]))
        cfg["p_vapor_pa"] = wp["p_vapor_pa"]
        if "rho_kg_m3" not in params:
            cfg["rho_kg_m3"] = wp["rho_kg_m3"]
        if "mu_pa_s" not in params:
            cfg["mu_pa_s"] = wp["mu_pa_s"]

    g = float(cfg["g_m_s2"])
    rho = float(cfg["rho_kg_m3"])
    mu = float(cfg["mu_pa_s"])
    p_atm = float(cfg["p_atm_pa"])
    p_vap = float(cfg["p_vapor_pa"])
    alpha = float(cfg["alpha"])

    p1_abs = convert_pressure(cfg["p1_value"], cfg["p1_unit"], "Pa", from_ref=cfg["p1_ref"], to_ref="absolute", p_atm_pa=p_atm, rho=rho, g=g)
    p2_abs = convert_pressure(cfg["p2_value"], cfg["p2_unit"], "Pa", from_ref=cfg["p2_ref"], to_ref="absolute", p_atm_pa=p_atm, rho=rho, g=g)

    z1 = float(cfg["z1_m"])
    z2 = float(cfg["z2_m"])
    z_pump = float(cfg["z_pump_m"])

    d_s = convert_length(cfg["d_suction_mm"], "mm", "m")
    l_s = float(cfg["l_suction_m"])
    eps_s = convert_length(cfg["roughness_suction_mm"], "mm", "m")
    d_d = convert_length(cfg["d_discharge_mm"], "mm", "m")
    l_d = float(cfg["l_discharge_m"])
    eps_d = convert_length(cfg["roughness_discharge_mm"], "mm", "m")

    sv_info = valve_opening_to_k(
        cfg.get("suction_valve_opening_pct"),
        k_override=cfg.get("suction_valve_k_override"),
        valve_type=cfg.get("suction_valve_type", "gate_didactic"),
    )
    dv_info = valve_opening_to_k(
        cfg.get("discharge_valve_opening_pct"),
        k_override=cfg.get("discharge_valve_k_override"),
        valve_type=cfg.get("discharge_valve_type", "globe_didactic"),
    )
    k_s_fit = float(cfg["k_suction_fittings"])
    k_d_fit = float(cfg["k_discharge_fittings"])
    k_s_total = k_s_fit + sv_info["k"]
    k_d_total = k_d_fit + dv_info["k"]

    # Carga estática total (desnivel geométrico + diferencia de presión entre depósitos)
    geometric_lift = z2 - z1
    pressure_head_diff = (p2_abs - p1_abs) / (rho * g)
    h_static = geometric_lift + pressure_head_diff

    ideal_mode = bool(cfg.get("ideal_mode", False))
    pump_spec = cfg.get("pump_spec") or DEFAULT_DIDACTIC_PUMP
    pump_cfg = str(cfg.get("pump_config") or "single")
    n_pumps = int(cfg.get("n_pumps") or (2 if pump_cfg in ("series", "parallel") else 1))
    speed_rpm = float(cfg.get("pump_speed_rpm") or pump_spec.get("speed_rpm_ref", 1450.0))

    def system_head_real(q_m3_s: float) -> float:
        s_loss = pipe_segment_losses(q_m3_s, length_m=l_s, diameter_m=d_s, roughness_m=eps_s, k_minor=k_s_total, rho=rho, mu=mu, g=g, alpha=alpha)
        d_loss = pipe_segment_losses(q_m3_s, length_m=l_d, diameter_m=d_d, roughness_m=eps_d, k_minor=k_d_total, rho=rho, mu=mu, g=g, alpha=alpha)
        return h_static + s_loss["h_total_m"] + d_loss["h_total_m"]

    def system_head_used(q_m3_s: float) -> float:
        return h_static if ideal_mode else system_head_real(q_m3_s)

    probe0 = evaluate_pump_station(pump_spec, 0.0, speed_rpm=speed_rpm, config=pump_cfg, n_pumps=n_pumps)
    q_min = probe0["q_min_m3_s"]
    q_max = probe0["q_max_m3_s"]

    def pump_head(q_m3_s: float) -> float:
        if not cfg.get("pump_enabled", True):
            return 0.0
        return evaluate_pump_station(pump_spec, q_m3_s, speed_rpm=speed_rpm, config=pump_cfg, n_pumps=n_pumps)["h_m"]

    op_raw = solve_operating_point_generic(pump_head, system_head_used, q_min, q_max)
    q_op = op_raw["q_op_m3_s"] if op_raw["ok"] else 0.0
    p_eval = evaluate_pump_station(pump_spec, q_op, speed_rpm=speed_rpm, config=pump_cfg, n_pumps=n_pumps)
    h_op = p_eval["h_m"] if (op_raw["ok"] and cfg.get("pump_enabled", True)) else 0.0

    # Evaluar pérdidas detalladas en el punto de operación (siempre reales + comparación ideal)
    s_seg = pipe_segment_losses(q_op, length_m=l_s, diameter_m=d_s, roughness_m=eps_s, k_minor=k_s_total, rho=rho, mu=mu, g=g, alpha=alpha)
    d_seg = pipe_segment_losses(q_op, length_m=l_d, diameter_m=d_d, roughness_m=eps_d, k_minor=k_d_total, rho=rho, mu=mu, g=g, alpha=alpha)

    v_s_head = s_seg["velocity_head_m"]
    v_d_head = d_seg["velocity_head_m"]
    sign_q = 1.0 if q_op >= 0 else -1.0

    h_loss_s_pipe = 0.0 if ideal_mode else s_seg["h_major_m"]
    h_loss_s_fit = 0.0 if ideal_mode else sign_q * k_s_fit * v_s_head
    h_loss_s_valve = 0.0 if ideal_mode else sign_q * sv_info["k"] * v_s_head
    h_loss_s_tot = h_loss_s_pipe + h_loss_s_fit + h_loss_s_valve

    h_loss_d_pipe = 0.0 if ideal_mode else d_seg["h_major_m"]
    h_loss_d_fit = 0.0 if ideal_mode else sign_q * k_d_fit * v_d_head
    h_loss_d_valve = 0.0 if ideal_mode else sign_q * dv_info["k"] * v_d_head
    h_loss_d_tot = h_loss_d_pipe + h_loss_d_fit + h_loss_d_valve
    h_loss_total = h_loss_s_tot + h_loss_d_tot

    # Desglose de pérdidas por componente (para identificar y resaltar dónde se pierde más carga)
    loss_items = [
        {"id": "suction_pipe", "label": "Tubería de aspiración (Darcy–Weisbach)", "kind": "distributed", "h_loss_m": abs(h_loss_s_pipe)},
        {"id": "suction_fittings", "label": "Accesorios de aspiración (K)", "kind": "minor", "h_loss_m": abs(h_loss_s_fit)},
        {"id": "suction_valve", "label": f"Válvula de aspiración (apertura {sv_info['opening_pct']:.0f}%, K={sv_info['k']:.2f})", "kind": "minor", "h_loss_m": abs(h_loss_s_valve)},
        {"id": "discharge_valve", "label": f"Válvula de descarga (apertura {dv_info['opening_pct']:.0f}%, K={dv_info['k']:.2f})", "kind": "minor", "h_loss_m": abs(h_loss_d_valve)},
        {"id": "discharge_pipe", "label": "Tubería de descarga (Darcy–Weisbach)", "kind": "distributed", "h_loss_m": abs(h_loss_d_pipe)},
        {"id": "discharge_fittings", "label": "Accesorios y salida en descarga (K)", "kind": "minor", "h_loss_m": abs(h_loss_d_fit)},
    ]
    total_abs_loss = sum(it["h_loss_m"] for it in loss_items)
    for it in loss_items:
        it["pct"] = (100.0 * it["h_loss_m"] / total_abs_loss) if total_abs_loss > 1e-12 else 0.0
    max_item = max(loss_items, key=lambda it: it["h_loss_m"])

    # Estaciones a lo largo de la instalación (para HGL, EGL y clic interactivo)
    gamma = rho * g
    h1_total = z1 + (p1_abs - p_atm) / gamma  # carga total manométrica en superficie del depósito 1 (V ≈ 0)
    kin_s = alpha * v_s_head
    kin_d = alpha * v_d_head

    def _mk_station(sid: str, label: str, s_norm: float, z_m: float, egl_m: float, v_m_s: float, kin_m: float, loss_here: float, note: str = "") -> dict[str, Any]:
        hgl_m = egl_m - kin_m
        p_gauge_pa = (hgl_m - z_m) * gamma
        p_abs_st = p_gauge_pa + p_atm
        return {
            "id": sid,
            "label": label,
            "s_norm": s_norm,
            "z_m": round(z_m, 4),
            "v_m_s": round(v_m_s, 4),
            "p_gauge_pa": round(p_gauge_pa, 2),
            "p_gauge_kpa": round(p_gauge_pa / 1000.0, 3),
            "p_abs_pa": round(p_abs_st, 2),
            "p_abs_kpa": round(p_abs_st / 1000.0, 3),
            "hgl_m": round(hgl_m, 4),
            "egl_m": round(egl_m, 4),
            "velocity_head_m": round(kin_m, 4),
            "h_loss_m": round(loss_here, 4),
            "note": note,
        }

    egl_after_s_in = h1_total - h_loss_s_fit - 0.5 * h_loss_s_pipe
    egl_after_sv = egl_after_s_in - h_loss_s_valve
    egl_pump_in = h1_total - h_loss_s_tot
    egl_pump_out = egl_pump_in + h_op
    egl_after_dv = egl_pump_out - h_loss_d_valve
    egl_before_r2 = egl_after_dv - h_loss_d_pipe
    egl_r2 = z2 + (p2_abs - p_atm) / gamma

    stations = [
        _mk_station("reservoir_1", "Depósito 1 (superficie libre)", 0.00, z1, h1_total, 0.0, 0.0, 0.0, f"p₁ = {p1_abs/1000:.2f} kPa abs"),
        _mk_station("suction_pipe", "Tubería de aspiración", 0.16, 0.5 * (z1 + z_pump), egl_after_s_in, s_seg["velocity_m_s"], kin_s, h_loss_s_pipe, f"Re={s_seg['reynolds']:.0f} ({s_seg['regime']}), f={s_seg['darcy_f']:.4f}"),
        _mk_station("suction_valve", "Válvula de aspiración", 0.28, z_pump, egl_after_sv, s_seg["velocity_m_s"], kin_s, h_loss_s_valve, sv_info["source"]),
        _mk_station("pump_suction", "Entrada de la bomba (brida de aspiración)", 0.38, z_pump, egl_pump_in, s_seg["velocity_m_s"], kin_s, 0.0, "Sección de evaluación de NPSHa en brida"),
        _mk_station("pump", "Bomba centrífuga (salida)", 0.45, z_pump, egl_pump_out, d_seg["velocity_m_s"], kin_d, 0.0, f"ΔH_bomba = +{h_op:.2f} m"),
        _mk_station("discharge_valve", "Válvula de descarga", 0.58, z_pump, egl_after_dv, d_seg["velocity_m_s"], kin_d, h_loss_d_valve, dv_info["source"]),
        _mk_station("discharge_pipe", "Tubería de descarga", 0.80, 0.5 * (z_pump + z2), egl_before_r2, d_seg["velocity_m_s"], kin_d, h_loss_d_pipe, f"Re={d_seg['reynolds']:.0f} ({d_seg['regime']}), f={d_seg['darcy_f']:.4f}"),
        _mk_station("reservoir_2", "Depósito 2 (superficie libre)", 1.00, z2, egl_r2, 0.0, 0.0, h_loss_d_fit, f"p₂ = {p2_abs/1000:.2f} kPa abs"),
    ]

    # Potencias y comparación con BEP
    eta = p_eval["eta"]
    p_hyd_kw = (rho * g * q_op * h_op) / 1000.0 if op_raw["ok"] else 0.0
    p_shaft_kw = (p_hyd_kw / eta) if (op_raw["ok"] and eta is not None and eta > 0.01) else None
    bep = compute_pump_bep(pump_spec, speed_rpm=speed_rpm, config=pump_cfg, n_pumps=n_pumps)
    bep_pct = (100.0 * q_op / bep["q_bep_m3_s"]) if (bep and bep["q_bep_m3_s"] > 0 and op_raw["ok"]) else None

    # Análisis NPSH (ambas rutas + comprobación de concordancia)
    npsh = compute_npsh_analysis(
        p_surface_abs_pa=p1_abs,
        p_vapor_pa=p_vap,
        rho=rho,
        g=g,
        z_surface_m=z1,
        z_pump_ref_m=z_pump,
        h_loss_suction_m=h_loss_s_tot,
        v_suction_m_s=abs(s_seg["velocity_m_s"]),
        npshr_m=p_eval["npshr_m"],
        npsh_basis=pump_spec.get("npsh_basis", "NPSH3"),
    )

    # Curvas para graficación (malla uniforme de caudal)
    q_plot = np.linspace(q_min, q_max, 65)
    curves = {
        "q_l_s": [round(float(q) * 1e3, 4) for q in q_plot],
        "h_pump_m": [round(float(pump_head(float(q))), 4) for q in q_plot],
        "h_system_m": [round(float(system_head_real(float(q))), 4) for q in q_plot],
        "h_system_ideal_m": [round(float(h_static), 4) for _ in q_plot],
    }

    # Comparación directa ideal (sin pérdidas) vs real
    ideal_op = solve_operating_point_generic(pump_head, lambda _q: h_static, q_min, q_max)
    ideal_vs_real = {
        "ideal_q_l_s": round(ideal_op["q_op_m3_s"] * 1e3, 3) if ideal_op["ok"] else None,
        "ideal_h_m": round(h_static, 3),
        "real_q_l_s": round(q_op * 1e3, 3) if op_raw["ok"] else None,
        "real_h_m": round(h_op, 3) if op_raw["ok"] else None,
        "head_lost_to_friction_m": round(h_loss_total, 3),
        "flow_reduction_l_s": round((ideal_op["q_op_m3_s"] - q_op) * 1e3, 3) if (ideal_op["ok"] and op_raw["ok"]) else None,
    }

    # Distinción explícita de las 4 magnitudes de carga
    head_definitions = {
        "geometric_lift_m": round(geometric_lift, 4),
        "section_head_diff_m": round(egl_r2 - h1_total, 4),
        "system_required_tdh_m": round(system_head_used(q_op), 4),
        "pump_delivered_head_m": round(h_op, 4),
        "total_head_loss_m": round(h_loss_total, 4),
    }

    # Comparación antes/después si hay escenario previo
    comparison = None
    if previous_result and previous_result.get("operating_point"):
        prev_op = previous_result["operating_point"]
        prev_npsh = previous_result.get("npsh") or {}
        if prev_op.get("ok") and op_raw["ok"]:
            comparison = {
                "before": {
                    "q_l_s": prev_op["q_l_s"],
                    "q_m3_h": prev_op["q_m3_h"],
                    "h_op_m": prev_op["h_op_m"],
                    "hydraulic_power_kw": prev_op["hydraulic_power_kw"],
                    "shaft_power_kw": prev_op["shaft_power_kw"],
                    "npsha_m": prev_npsh.get("npsha_m"),
                    "npshr_m": prev_npsh.get("npshr_m"),
                    "npsh_margin_m": prev_npsh.get("margin_m"),
                    "total_loss_m": previous_result.get("loss_breakdown", {}).get("total_loss_m"),
                    "discharge_valve_opening_pct": previous_result.get("config", {}).get("discharge_valve_opening_pct"),
                    "suction_valve_opening_pct": previous_result.get("config", {}).get("suction_valve_opening_pct"),
                },
                "after": {
                    "q_l_s": round(q_op * 1e3, 3),
                    "q_m3_h": round(q_op * 3600.0, 2),
                    "h_op_m": round(h_op, 3),
                    "hydraulic_power_kw": round(p_hyd_kw, 3),
                    "shaft_power_kw": round(p_shaft_kw, 3) if p_shaft_kw is not None else None,
                    "npsha_m": round(npsh["npsha_m"], 3),
                    "npshr_m": round(npsh["npshr_m"], 3) if npsh["npshr_m"] is not None else None,
                    "npsh_margin_m": round(npsh["margin_m"], 3) if npsh["margin_m"] is not None else None,
                    "total_loss_m": round(total_abs_loss, 3),
                    "discharge_valve_opening_pct": cfg["discharge_valve_opening_pct"],
                    "suction_valve_opening_pct": cfg["suction_valve_opening_pct"],
                },
                "delta": {
                    "q_l_s": round(q_op * 1e3 - prev_op["q_l_s"], 3),
                    "h_op_m": round(h_op - prev_op["h_op_m"], 3),
                    "npsha_m": round(npsh["npsha_m"] - prev_npsh.get("npsha_m", npsh["npsha_m"]), 3),
                    "npshr_m": round(npsh["npshr_m"] - prev_npsh["npshr_m"], 3) if (npsh["npshr_m"] is not None and prev_npsh.get("npshr_m") is not None) else None,
                    "npsh_margin_m": round(npsh["margin_m"] - prev_npsh["margin_m"], 3) if (npsh["margin_m"] is not None and prev_npsh.get("margin_m") is not None) else None,
                },
            }

    out: dict[str, Any] = {
        "ok": True,
        "engine_family": "hydraulics_1d",
        "model_name": "Hidráulica 1D de circuitos (Energía + Darcy–Weisbach/Colebrook–White + Curva de bomba + NPSH)",
        "domain_of_validity": "Flujo estacionario, incompresible, isotérmico 1D en tuberías circulares llenas. No modela cavitación bifásica ni campo 3D del impulsor.",
        "hypotheses": [
            f"Gravedad g = {g} m/s²; densidad ρ = {rho} kg/m³; viscosidad μ = {mu} Pa·s (T = {cfg['temperature_c']} °C, p_vapor = {p_vap} Pa).",
            f"Coeficiente de corrección cinética explícito α = {alpha}.",
            f"Datum de elevación: {cfg['datum_label']}; p_atm = {p_atm} Pa.",
            f"Curva de bomba: {pump_spec.get('name', 'Bomba')} ({pump_spec.get('source_note', pump_spec.get('source', 'didáctica'))}).",
            f"Válvulas: aspiración ({sv_info['source']}); descarga ({dv_info['source']}).",
            "Modo ideal (h_L = 0)" if ideal_mode else "Modo real con pérdidas distribuidas (Darcy–Weisbach) y locales (K V²/2g).",
        ],
        "governing_equations": [
            r"H_1 + H_{\mathrm{bomba}} - H_{\mathrm{turbina}} = H_2 + h_L,\quad H = z + \frac{p}{\rho g} + \alpha\frac{V^2}{2g}",
            r"h_L = \sum f\frac{L}{D}\frac{V^2}{2g} + \sum K\frac{V^2}{2g},\quad \frac{1}{\sqrt{f}} = -2\log_{10}\!\left(\frac{\varepsilon/D}{3.7} + \frac{2.51}{\mathrm{Re}\sqrt{f}}\right)",
            r"\mathrm{NPSH}_a = \frac{p_{\mathrm{sup,abs}} - p_v}{\rho g} + z_{\mathrm{sup}} - z_{\mathrm{bomba}} - h_{L,\mathrm{asp}},\quad P_{\mathrm{hid}} = \rho g Q H",
        ],
        "config": cfg,
        "operating_point": {
            "ok": op_raw["ok"],
            "status": op_raw["status"],
            "reason": op_raw["reason"],
            "q_m3_s": round(q_op, 6),
            "q_l_s": round(q_op * 1e3, 3),
            "q_m3_h": round(q_op * 3600.0, 2),
            "h_op_m": round(h_op, 3),
            "eta": round(eta, 4) if eta is not None else None,
            "hydraulic_power_kw": round(p_hyd_kw, 3),
            "shaft_power_kw": round(p_shaft_kw, 3) if p_shaft_kw is not None else None,
            "bep": bep,
            "bep_ratio_pct": round(bep_pct, 1) if bep_pct is not None else None,
            "affinity_applied": p_eval["affinity_applied"],
            "affinity_note": p_eval["affinity_note"],
        },
        "head_definitions": head_definitions,
        "ideal_vs_real": ideal_vs_real,
        "segments": {
            "suction": s_seg,
            "discharge": d_seg,
        },
        "valves": {
            "suction": sv_info,
            "discharge": dv_info,
        },
        "loss_breakdown": {
            "items": loss_items,
            "total_loss_m": round(total_abs_loss, 4),
            "max_loss_component_id": max_item["id"],
            "max_loss_label": max_item["label"],
            "max_loss_m": round(max_item["h_loss_m"], 4),
            "max_loss_pct": round(max_item["pct"], 1),
        },
        "npsh": npsh,
        "stations": stations,
        "curves": curves,
        "comparison": comparison,
        "selected_component": cfg.get("selected_component"),
        "highlighted_components": list(cfg.get("highlighted_components") or []),
    }

    out["schematic_svg"] = _build_circuit_svg(
        out,
        selected_id=cfg.get("selected_component"),
        highlighted_ids=cfg.get("highlighted_components"),
    )
    out["charts_svg"] = _build_hgl_egl_and_pump_svg(out, previous_res=previous_result)
    return out


def build_fluid_1d_simulation_spec(
    params: dict[str, Any] | None = None,
    *,
    sim_id: str | None = None,
    previous_result: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Envuelve solve_circuit_1d en el formato estándar de simulación del Laboratorio SERAPH."""
    res = solve_circuit_1d(params, previous_result=previous_result)
    cfg = res["config"]
    op = res["operating_point"]
    npsh = res["npsh"]
    lb = res["loss_breakdown"]

    summary = (
        f"Punto de operación: Q = {op['q_l_s']:.2f} L/s ({op['q_m3_h']:.1f} m³/h), H = {op['h_op_m']:.2f} m, "
        f"P_hid = {op['hydraulic_power_kw']:.2f} kW"
        + (f", P_eje = {op['shaft_power_kw']:.2f} kW (η={op['eta']*100:.0f}%)" if op["shaft_power_kw"] is not None else "")
        + f". Mayor pérdida en {lb['max_loss_label']} ({lb['max_loss_m']:.2f} m, {lb['max_loss_pct']:.1f}%). "
        + f"NPSHa = {npsh['npsha_m']:.2f} m"
        + (f", NPSHr = {npsh['npshr_m']:.2f} m, margen = {npsh['margin_m']:+.2f} m." if npsh["npshr_m"] is not None else " (falta NPSHr).")
    ) if op["ok"] else op["reason"]

    return {
        "id": sim_id or uuid4().hex[:12],
        "kind": "fluid_circuit_1d",
        "title": cfg["title"],
        "discipline": "Mecánica de fluidos · Hidráulica 1D",
        "phenomenon": "Conservación de masa, ecuación de energía, punto de operación bomba–sistema y margen NPSH",
        "mathematical_model": res["model_name"],
        "rigor_level": "Simulación numérica determinista (1D)",
        "hypotheses": res["hypotheses"],
        "governing_equations": res["governing_equations"],
        "initial_conditions": f"z₁={cfg['z1_m']} m, z₂={cfg['z2_m']} m, z_bomba={cfg['z_pump_m']} m, T={cfg['temperature_c']} °C, g={cfg['g_m_s2']} m/s²",
        "domain": res["domain_of_validity"],
        "numerical_method": "Darcy–Weisbach + Colebrook–White (<1e-12) + bisección acotada H_bomba(Q)=H_sistema(Q)",
        "parameters": [
            {"key": "discharge_valve_opening_pct", "label": "Apertura válvula descarga", "min": 10, "max": 100, "step": 5, "value": cfg["discharge_valve_opening_pct"], "units": "%", "category": "physical"},
            {"key": "suction_valve_opening_pct", "label": "Apertura válvula aspiración", "min": 15, "max": 100, "step": 5, "value": cfg["suction_valve_opening_pct"], "units": "%", "category": "physical"},
            {"key": "pump_speed_rpm", "label": "Velocidad de bomba", "min": 900, "max": 1800, "step": 25, "value": cfg["pump_speed_rpm"], "units": "rpm", "category": "physical"},
            {"key": "z2_m", "label": "Elevación depósito 2 (z₂)", "min": 0, "max": 28, "step": 1, "value": cfg["z2_m"], "units": "m", "category": "physical"},
            {"key": "d_discharge_mm", "label": "Diámetro descarga", "min": 50, "max": 200, "step": 5, "value": cfg["d_discharge_mm"], "units": "mm", "category": "physical"},
            {"key": "l_discharge_m", "label": "Longitud descarga", "min": 20, "max": 400, "step": 10, "value": cfg["l_discharge_m"], "units": "m", "category": "physical"},
            {"key": "temperature_c", "label": "Temperatura del agua", "min": 5, "max": 85, "step": 5, "value": cfg["temperature_c"], "units": "°C", "category": "physical"},
            {"key": "pump_config", "label": "Arreglo de bombas", "type": "select", "options": [{"value": "single", "label": "1 bomba (individual)"}, {"value": "series", "label": "2 bombas en serie"}, {"value": "parallel", "label": "2 bombas en paralelo"}], "value": cfg["pump_config"], "category": "physical"},
            {"key": "ideal_mode", "label": "Modo ideal (sin pérdidas h_L=0)", "type": "boolean", "value": bool(cfg["ideal_mode"]), "category": "physical"},
        ],
        "svg": res["schematic_svg"],
        "fluid_1d": res,
        "summary": summary,
        "limitations": [
            "Modelo 1D estacionario monofásico: no resuelve transitorios de golpe de ariete ni burbujas de cavitación.",
            "Las curvas de bomba y válvula integradas por defecto son curvas didácticas explícitas; sustituibles por datos del fabricante.",
        ],
        "validation_status": "verified",
        "running": True,
        "saved": False,
    }
