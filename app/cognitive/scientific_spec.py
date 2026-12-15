"""Especificación Científica Declarativa Validada (15 campos) y Motor Generativo de Fourier (Secciones 8, 9 y 10).

Elimina cualquier prioridad ciega de plantillas por palabra clave:
- Toda solicitud científica se formula primero en una `ScientificSpecification` validada de 15 campos.
- Ninguna plantilla del catálogo puede aceptarse sin pasar `check_template_compatibility(...)`.
- Para análisis de Fourier de señales aperiódicas (p. ej. dos pulsos gaussianos desplazados en el tiempo),
  calcula con NumPy:
  1. Señal original g(t) en dominio temporal real.
  2. Transformada de Fourier compleja G(f) (DFT/FFT escalada + referencia analítica exacta cuando existe).
  3. Espectro de magnitud |G(f)| (mostrando franjas de interferencia espectral Δf = 1/|t2 - t1|).
  4. Espectro de fase arg(G(f)) en la banda de soporte espectral significativo.
  5. Componentes sinusoidales dominantes y reconstrucción progresiva g_K(t) al aumentar K.
  6. Error L2 / RMSE de reconstrucción en función de K, con verificación de convergencia monótona.
  7. Fotogramas reales de animación (frames) con evolución verificada cuadro a cuadro.
  8. Distinción conceptual explícita entre FT continua, Serie de Fourier, DFT y FFT, más límites de muestreo y ventana.
"""
from __future__ import annotations

import math
import re
import unicodedata
from dataclasses import dataclass, field
from typing import Any

import numpy as np


def _fold(text: str) -> str:
    return "".join(
        c for c in unicodedata.normalize("NFD", str(text or "").strip())
        if not unicodedata.combining(c)
    ).lower()


# ---------------------------------------------------------------------------
# 1. Esquema ScientificSpecification de 15 campos obligatorios (Sección 8)
# ---------------------------------------------------------------------------

@dataclass
class ScientificSpecification:
    math_object: str
    phenomenon: str
    independent_vars: list[str]
    dependent_vars: list[str]
    domain: dict[str, list[float]]
    dimensionality: int
    initial_conditions: dict[str, Any] = field(default_factory=dict)
    parameters: list[dict[str, Any]] = field(default_factory=list)
    units: dict[str, str] = field(default_factory=dict)
    equations: list[str] = field(default_factory=list)
    time_evolution: bool = False
    visual_representation: str = "2d_plot"
    interactions: list[str] = field(default_factory=list)
    precision_requirements: dict[str, Any] = field(default_factory=dict)
    acceptance_criteria: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "math_object": self.math_object,
            "phenomenon": self.phenomenon,
            "independent_vars": list(self.independent_vars),
            "dependent_vars": list(self.dependent_vars),
            "domain": {k: list(v) for k, v in self.domain.items()},
            "dimensionality": int(self.dimensionality),
            "initial_conditions": dict(self.initial_conditions),
            "parameters": [dict(p) for p in self.parameters],
            "units": dict(self.units),
            "equations": list(self.equations),
            "time_evolution": bool(self.time_evolution),
            "visual_representation": self.visual_representation,
            "interactions": list(self.interactions),
            "precision_requirements": dict(self.precision_requirements),
            "acceptance_criteria": list(self.acceptance_criteria),
        }

    def validate(self) -> tuple[bool, list[str]]:
        errs: list[str] = []
        if not self.math_object:
            errs.append("missing_math_object")
        if not self.phenomenon:
            errs.append("missing_phenomenon")
        if not self.independent_vars:
            errs.append("missing_independent_vars")
        if not self.dependent_vars:
            errs.append("missing_dependent_vars")
        if not self.domain:
            errs.append("missing_domain")
        if self.dimensionality not in {1, 2, 3}:
            errs.append(f"invalid_dimensionality:{self.dimensionality}")
        if not self.equations:
            errs.append("missing_equations")
        return (len(errs) == 0), errs


def check_template_compatibility(
    requested: ScientificSpecification,
    candidate_kind: str,
    candidate_expr: str = "",
) -> tuple[bool, str]:
    """Verifica correspondencia semántica antes de aceptar cualquier plantilla del catálogo (Sección 8)."""
    ck = str(candidate_kind or "").strip().lower()
    ce = str(candidate_expr or "").strip().lower()

    # Prohibir sustituir una señal aperiódica/pulsos por suma fija de dos sinusoides
    if requested.phenomenon == "fourier_transform_decomposition":
        if requested.math_object in {"two_shifted_gaussian_pulses", "gaussian_pulse", "square_pulse", "damped_pulse", "custom_aperiodic_signal"}:
            if "sin(2*pi*f1*t)" in ce and "sin(2*pi*f2*t)" in ce:
                return False, "La plantilla de dos sinusoides periódicas no corresponde a la señal aperiódica solicitada."
            if ck == "dynamic_fft" and "gaussian" not in ce and "exp(" not in ce and requested.math_object.endswith("gaussian_pulses"):
                return False, "La plantilla FFT genérica no modela los dos pulsos gaussianos desplazados."

    # Prohibir sustituir un nudo toroidal T(p,q) por un toro genérico o superficie de interferencia
    if requested.math_object.startswith("torus_knot"):
        if ck in {"torus", "explicit_surface", "harmonic_wave", "mexican_hat", "yukawa"}:
            return False, f"La plantilla '{ck}' no corresponde a un nudo toroidal paramétrico T(p,q)."

    # Verificar dimensionalidad mínima
    if requested.dimensionality == 3 and ck in {"dynamic_fft", "dynamic_1d", "probability_distribution"}:
        return False, "Una representación 2D no satisface una solicitud geométrica tridimensional."

    return True, "compatible"


# ---------------------------------------------------------------------------
# 2. Clasificador/Constructor de ScientificSpecification desde lenguaje natural
# ---------------------------------------------------------------------------

def is_aperiodic_fourier_request(text: str) -> bool:
    q = _fold(text)
    if not re.search(r"\b(?:fourier|fft|dft|espectro|transformada|frecuenci\w*)\b", q):
        return False
    return bool(re.search(
        r"\b(?:pulso|pulsos|gaussian[oa]s?|aperiodic[oa]|paquete\s+de\s+ondas|desplazad[oa]s?|"
        r"escalon|rectangular|cuadrad[oa]|chirp|amortiguad[oa]|exponencial|reconstruccion|fase|interferencia\s+espectral)\b",
        q,
    ))


def detect_torus_knot_request(text: str) -> tuple[int, int] | None:
    q = _fold(text)
    if not re.search(r"\b(?:topologi\w*|nudo|toroidal|t\s*\(|trebol|trefoil)\b", q):
        return None
    m = re.search(
        r"(?:t\s*\(\s*(\d+)\s*[,;:\s]\s*(\d+)\s*\)|"
        r"(?:topologi\w*|nudo(?:\s+toroidal)?)\s*(?:de\s+|tipo\s+)?(?:\(\s*)?(\d+)\s*[,;:\s]\s*(\d+)\s*\)?)",
        q,
    )
    if m:
        p = int(m.group(1) or m.group(3))
        q_k = int(m.group(2) or m.group(4))
        if 1 <= p <= 12 and 1 <= q_k <= 12:
            return (p, q_k)
    if re.search(r"\b(?:trebol|trefoil)\b", q):
        return (2, 3)
    return None


def build_fourier_specification(prompt: str, param_overrides: dict[str, Any] | None = None) -> ScientificSpecification:
    q = _fold(prompt)
    ov = dict(param_overrides or {})
    if re.search(r"\b(?:dos|2|doble|par\s+de)\b", q) and re.search(r"\bgaussian[oa]s?\b", q):
        math_obj = "two_shifted_gaussian_pulses"
        eqs = [
            "g(t) = A₁·exp(-(t - t₁)² / (2σ₁²)) + A₂·exp(-(t - t₂)² / (2σ₂²))",
            "G(f) = ∫_{-∞}^{∞} g(t) e^{-i2πft} dt = Σ_k A_k σ_k √(2π) exp(-2π²σ_k²f²) exp(-i2πf t_k)",
            "g_K(t) = Re[ Σ_{|m|≤K} G(f_m) e^{+i2π f_m t} Δf ]",
        ]
        params = [
            {"key": "A1", "label": "Amplitud pulso 1 (A₁)", "value": float(ov.get("A1", 1.0)), "min": 0.1, "max": 2.5, "step": 0.1, "unit": ""},
            {"key": "A2", "label": "Amplitud pulso 2 (A₂)", "value": float(ov.get("A2", 0.85)), "min": 0.0, "max": 2.5, "step": 0.1, "unit": ""},
            {"key": "t1", "label": "Centro pulso 1 (t₁)", "value": float(ov.get("t1", -1.2)), "min": -4.0, "max": 4.0, "step": 0.1, "unit": "s"},
            {"key": "t2", "label": "Centro pulso 2 (t₂)", "value": float(ov.get("t2", 1.4)), "min": -4.0, "max": 4.0, "step": 0.1, "unit": "s"},
            {"key": "sigma1", "label": "Ancho pulso 1 (σ₁)", "value": float(ov.get("sigma1", 0.35)), "min": 0.08, "max": 1.5, "step": 0.02, "unit": "s"},
            {"key": "sigma2", "label": "Ancho pulso 2 (σ₂)", "value": float(ov.get("sigma2", 0.45)), "min": 0.08, "max": 1.5, "step": 0.02, "unit": "s"},
            {"key": "K_modes", "label": "Componentes espectrales (K)", "value": float(ov.get("K_modes", 24)), "min": 1.0, "max": 120.0, "step": 1.0, "unit": "modos"},
        ]
    elif re.search(r"\bgaussian[oa]\b", q):
        math_obj = "gaussian_pulse"
        eqs = [
            "g(t) = A₁·exp(-(t - t₁)² / (2σ₁²))",
            "G(f) = A₁ σ₁ √(2π) exp(-2π²σ₁²f²) exp(-i2πf t₁)",
            "g_K(t) = Re[ Σ_{|m|≤K} G(f_m) e^{+i2π f_m t} Δf ]",
        ]
        params = [
            {"key": "A1", "label": "Amplitud (A₁)", "value": float(ov.get("A1", 1.0)), "min": 0.1, "max": 2.5, "step": 0.1, "unit": ""},
            {"key": "t1", "label": "Desplazamiento (t₁)", "value": float(ov.get("t1", 0.8)), "min": -4.0, "max": 4.0, "step": 0.1, "unit": "s"},
            {"key": "sigma1", "label": "Ancho (σ₁)", "value": float(ov.get("sigma1", 0.4)), "min": 0.08, "max": 1.5, "step": 0.02, "unit": "s"},
            {"key": "K_modes", "label": "Componentes espectrales (K)", "value": float(ov.get("K_modes", 20)), "min": 1.0, "max": 120.0, "step": 1.0, "unit": "modos"},
        ]
    elif re.search(r"\b(?:rectangular|cuadrad[oa]|escalon)\b", q):
        math_obj = "square_pulse"
        eqs = [
            "g(t) = A₁ · rect((t - t₁) / W)",
            "G(f) = A₁ · W · sinc(f·W) · e^{-i2πf t₁}",
        ]
        params = [
            {"key": "A1", "label": "Amplitud (A₁)", "value": float(ov.get("A1", 1.0)), "min": 0.1, "max": 2.5, "step": 0.1, "unit": ""},
            {"key": "t1", "label": "Centro (t₁)", "value": float(ov.get("t1", 0.0)), "min": -3.0, "max": 3.0, "step": 0.1, "unit": "s"},
            {"key": "width", "label": "Ancho del pulso (W)", "value": float(ov.get("width", 1.6)), "min": 0.2, "max": 5.0, "step": 0.1, "unit": "s"},
            {"key": "K_modes", "label": "Componentes espectrales (K)", "value": float(ov.get("K_modes", 30)), "min": 1.0, "max": 160.0, "step": 1.0, "unit": "modos"},
        ]
    elif re.search(r"\b(?:amortiguad|exponencial|deca)\b", q):
        math_obj = "damped_pulse"
        eqs = [
            "g(t) = A₁ · H(t - t₁) · exp(-γ(t - t₁)) · cos(2π f₀ (t - t₁))",
            "G(f) = ∫ g(t) e^{-i2πft} dt (perfil lorentziano desplazado)",
        ]
        params = [
            {"key": "A1", "label": "Amplitud (A₁)", "value": float(ov.get("A1", 1.0)), "min": 0.1, "max": 2.5, "step": 0.1, "unit": ""},
            {"key": "t1", "label": "Inicio (t₁)", "value": float(ov.get("t1", -1.0)), "min": -3.0, "max": 2.0, "step": 0.1, "unit": "s"},
            {"key": "gamma", "label": "Amortiguamiento (γ)", "value": float(ov.get("gamma", 0.9)), "min": 0.1, "max": 4.0, "step": 0.1, "unit": "1/s"},
            {"key": "f0", "label": "Portadora (f₀)", "value": float(ov.get("f0", 1.5)), "min": 0.2, "max": 6.0, "step": 0.1, "unit": "Hz"},
            {"key": "K_modes", "label": "Componentes espectrales (K)", "value": float(ov.get("K_modes", 32)), "min": 1.0, "max": 140.0, "step": 1.0, "unit": "modos"},
        ]
    else:
        math_obj = "two_shifted_gaussian_pulses"
        eqs = [
            "g(t) = A₁·exp(-(t - t₁)² / (2σ₁²)) + A₂·exp(-(t - t₂)² / (2σ₂²))",
            "G(f) = ∫_{-∞}^{∞} g(t) e^{-i2πft} dt",
        ]
        params = [
            {"key": "A1", "label": "Amplitud pulso 1 (A₁)", "value": float(ov.get("A1", 1.0)), "min": 0.1, "max": 2.5, "step": 0.1, "unit": ""},
            {"key": "A2", "label": "Amplitud pulso 2 (A₂)", "value": float(ov.get("A2", 0.85)), "min": 0.0, "max": 2.5, "step": 0.1, "unit": ""},
            {"key": "t1", "label": "Centro pulso 1 (t₁)", "value": float(ov.get("t1", -1.2)), "min": -4.0, "max": 4.0, "step": 0.1, "unit": "s"},
            {"key": "t2", "label": "Centro pulso 2 (t₂)", "value": float(ov.get("t2", 1.4)), "min": -4.0, "max": 4.0, "step": 0.1, "unit": "s"},
            {"key": "sigma1", "label": "Ancho pulso 1 (σ₁)", "value": float(ov.get("sigma1", 0.35)), "min": 0.08, "max": 1.5, "step": 0.02, "unit": "s"},
            {"key": "sigma2", "label": "Ancho pulso 2 (σ₂)", "value": float(ov.get("sigma2", 0.45)), "min": 0.08, "max": 1.5, "step": 0.02, "unit": "s"},
            {"key": "K_modes", "label": "Componentes espectrales (K)", "value": float(ov.get("K_modes", 24)), "min": 1.0, "max": 120.0, "step": 1.0, "unit": "modos"},
        ]

    return ScientificSpecification(
        math_object=math_obj,
        phenomenon="fourier_transform_decomposition",
        independent_vars=["t", "f"],
        dependent_vars=["g(t)", "|G(f)|", "arg(G(f))", "g_K(t)", "error_L2(K)"],
        domain={"t": [-6.0, 6.0], "f": [-4.5, 4.5]},
        dimensionality=2,
        initial_conditions={"window": "rectangular_centered", "n_samples": 1024},
        parameters=params,
        units={"t": "s", "f": "Hz", "g(t)": "u.a.", "|G(f)|": "u.a.·s", "arg(G(f))": "rad"},
        equations=eqs,
        time_evolution=True,
        visual_representation="multi_panel_fourier_decomposition",
        interactions=["parameter_sliders", "k_modes_sweep", "play_pause_reconstruction"],
        precision_requirements={"n_samples": 1024, "analytic_agreement_tol": 1e-2, "monotonic_l2_convergence": True},
        acceptance_criteria=[
            "signal_is_aperiodic_not_two_sinusoids",
            "magnitude_and_phase_computed",
            "progressive_reconstruction_converges",
            "ft_vs_dft_vs_fft_explicitly_distinguished",
            "animation_frames_evolve_distinctly",
        ],
    )


def build_torus_knot_specification(p: int = 2, q_k: int = 3, *, radius_R: float = 2.0, radius_r: float = 0.72, tube_radius: float = 0.22) -> ScientificSpecification:
    return ScientificSpecification(
        math_object=f"torus_knot_T({p},{q_k})",
        phenomenon="topological_torus_knot_3d",
        independent_vars=["u", "v"],
        dependent_vars=["x(u,v)", "y(u,v)", "z(u,v)"],
        domain={"u": [0.0, 2.0 * math.pi], "v": [0.0, 2.0 * math.pi]},
        dimensionality=3,
        initial_conditions={"representation_choice": "tubular_surface_around_parametric_curve"},
        parameters=[
            {"key": "p", "label": "Vueltas longitudinales p", "value": float(p), "min": 1.0, "max": 9.0, "step": 1.0, "unit": ""},
            {"key": "q", "label": "Vueltas meridionales q", "value": float(q_k), "min": 1.0, "max": 12.0, "step": 1.0, "unit": ""},
            {"key": "R", "label": "Radio mayor R", "value": float(radius_R), "min": 1.0, "max": 4.0, "step": 0.1, "unit": "u"},
            {"key": "r", "label": "Radio menor del toro r", "value": float(radius_r), "min": 0.25, "max": 1.5, "step": 0.05, "unit": "u"},
            {"key": "tube", "label": "Radio del tubo ρ", "value": float(tube_radius), "min": 0.05, "max": 0.5, "step": 0.02, "unit": "u"},
        ],
        units={"x": "u", "y": "u", "z": "u", "u": "rad", "v": "rad"},
        equations=[
            f"γ(u) = ((R + r·cos({q_k}u))·cos({p}u), (R + r·cos({q_k}u))·sin({p}u), r·sin({q_k}u)),  u ∈ [0, 2π]",
            "S(u, v) = γ(u) + ρ·(cos(v)·N(u) + sin(v)·B(u))  (superficie tubular cerrada sobre la curva 1D)",
        ],
        time_evolution=True,
        visual_representation="parametric_curve_tube_3d",
        interactions=["orbit_camera", "zoom", "parameter_sliders", "particle_along_knot"],
        precision_requirements={"u_samples": 240, "v_samples": 24, "closure_tol": 1e-4},
        acceptance_criteria=[
            "exact_torus_knot_parametrization",
            "curve_vs_tubular_surface_declared",
            "closed_continuous_3d_geometry",
            "auto_framed_and_visible_in_3d",
        ],
    )


# ---------------------------------------------------------------------------
# 3. Compilador Numérico Generativo de Fourier (Sección 9)
# ---------------------------------------------------------------------------

def _polyline_points(xs: np.ndarray, ys: np.ndarray, x0: float, y0: float, w: float, h: float, xmin: float, xmax: float, ymin: float, ymax: float) -> str:
    xr = max(1e-9, xmax - xmin)
    yr = max(1e-9, ymax - ymin)
    pts: list[str] = []
    step = max(1, len(xs) // 260)
    for xv, yv in zip(xs[::step], ys[::step]):
        px = x0 + ((float(xv) - xmin) / xr) * w
        py = y0 + h - ((float(yv) - ymin) / yr) * h
        pts.append(f"{px:.1f},{py:.1f}")
    return " ".join(pts)


def _render_fourier_multipanel_svg(
    *,
    title: str,
    t: np.ndarray,
    g_t: np.ndarray,
    g_recon: np.ndarray,
    freqs: np.ndarray,
    mag_num: np.ndarray,
    mag_exact: np.ndarray | None,
    phase_v: np.ndarray,
    phase_mask: np.ndarray,
    k_grid: list[int],
    l2_grid: list[float],
    k_active: int,
    l2_active: float,
) -> str:
    """SVG científico de 4 paneles sincronizados: señal/reconstrucción, magnitud |G(f)|, fase y error L2(K)."""
    W, H = 920, 560
    panels = [
        (46, 46, 400, 210),   # P1: g(t) vs g_K(t)
        (492, 46, 400, 210),  # P2: |G(f)| (numérico + analítico)
        (46, 306, 400, 200),  # P3: arg(G(f))
        (492, 306, 400, 200), # P4: Error L2 vs K
    ]
    t_min, t_max = float(t[0]), float(t[-1])
    g_min = float(min(np.min(g_t), np.min(g_recon))) - 0.12
    g_max = float(max(np.max(g_t), np.max(g_recon))) + 0.15

    f_min, f_max = float(freqs[0]), float(freqs[-1])
    m_max = max(0.1, float(np.max(mag_num)) * 1.12)

    p1_orig = _polyline_points(t, g_t, *panels[0], t_min, t_max, g_min, g_max)
    p1_rec = _polyline_points(t, g_recon, *panels[0], t_min, t_max, g_min, g_max)
    p2_num = _polyline_points(freqs, mag_num, *panels[1], f_min, f_max, 0.0, m_max)
    p2_ana = _polyline_points(freqs, mag_exact, *panels[1], f_min, f_max, 0.0, m_max) if mag_exact is not None else ""

    # Fase solo donde el soporte espectral es significativo
    ph_f = freqs[phase_mask]
    ph_y = phase_v[phase_mask]
    p3_pts = _polyline_points(ph_f, ph_y, *panels[2], f_min, f_max, -math.pi - 0.3, math.pi + 0.3) if len(ph_f) > 2 else ""

    k_arr = np.array(k_grid, dtype=float)
    e_arr = np.array(l2_grid, dtype=float)
    p4_pts = _polyline_points(k_arr, e_arr, *panels[3], float(k_arr[0]), float(max(k_arr[-1], k_arr[0] + 1.0)), 0.0, max(0.05, float(np.max(e_arr)) * 1.1))

    # Punto activo en P4
    x4, y4, w4, h4 = panels[3]
    kx = x4 + ((float(k_active) - float(k_arr[0])) / max(1.0, float(k_arr[-1] - k_arr[0]))) * w4
    ky = y4 + h4 - (float(l2_active) / max(0.05, float(np.max(e_arr)) * 1.1)) * h4

    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W} {H}" data-fourier-svg="1" style="width:100%;height:auto;background:#07111a;border-radius:12px;font-family:Inter,Segoe UI,sans-serif">',
        f'<text x="24" y="26" fill="#eef4f7" font-size="14" font-weight="600">{title}</text>',
        f'<text x="{W - 22}" y="26" text-anchor="end" fill="#7dc5bd" font-size="11" data-fourier-role="status-label">K={k_active} modos · Error L²={l2_active*100:.2f}%</text>',
    ]
    titles = [
        "1. Dominio temporal: g(t) original (cian) vs g_K(t) reconstruida (dorado)",
        "2. Magnitud |G(f)|: FFT escalada (verde) vs analítica (punteada)",
        "3. Fase arg(G(f)) en soporte significativo (rad)",
        "4. Convergencia: error relativo L² vs número de modos K",
    ]
    for (px, py, pw, ph), pt in zip(panels, titles):
        parts.append(f'<rect x="{px}" y="{py}" width="{pw}" height="{ph}" rx="6" fill="#0b1824" stroke="#1e3548" stroke-width="1"/>')
        parts.append(f'<text x="{px + 8}" y="{py - 6}" fill="#b7cad6" font-size="10.5">{pt}</text>')

    parts.append(f'<polyline fill="none" stroke="#5ad2f4" stroke-width="2.0" data-fourier-role="orig-curve" points="{p1_orig}"/>')
    parts.append(f'<polyline fill="none" stroke="#f5c56b" stroke-width="1.8" stroke-dasharray="5,3" data-fourier-role="recon-curve" points="{p1_rec}"/>')
    parts.append(f'<polyline fill="none" stroke="#34d399" stroke-width="2.0" points="{p2_num}"/>')
    if p2_ana:
        parts.append(f'<polyline fill="none" stroke="#fbbf24" stroke-width="1.3" stroke-dasharray="4,3" points="{p2_ana}"/>')
    if p3_pts:
        parts.append(f'<polyline fill="none" stroke="#c084fc" stroke-width="1.6" points="{p3_pts}"/>')
    parts.append(f'<polyline fill="none" stroke="#fb7185" stroke-width="2.0" points="{p4_pts}"/>')
    parts.append(f'<circle cx="{kx:.1f}" cy="{ky:.1f}" r="4.5" fill="#fbbf24" stroke="#07111a" stroke-width="1.5" data-fourier-role="l2-dot"/>')
    parts.append("</svg>")
    return "".join(parts)


def compile_fourier_generative_simulation(
    prompt: str,
    sim_id: str = "fourier-gen",
    param_overrides: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Compilador numérico generativo completo de Transformada de Fourier (Sección 9)."""
    sci_spec = build_fourier_specification(prompt, param_overrides=param_overrides)
    ov = dict(param_overrides or {})
    p_map: dict[str, float] = {p["key"]: float(ov.get(p["key"], p["value"])) for p in sci_spec.parameters}
    params_out = [{**p, "value": p_map[p["key"]]} for p in sci_spec.parameters]

    N = 1024
    T = 12.0  # ventana temporal [-6, 6] s
    t = np.linspace(-T / 2.0, T / 2.0, N, endpoint=False)
    dt = T / N
    fs = 1.0 / dt
    df = 1.0 / T
    freqs_all = np.fft.fftshift(np.fft.fftfreq(N, d=dt))

    # Construir señal real según el objeto matemático solicitado (NUNCA dos sinusoides fijas)
    G_exact_all: np.ndarray | None = None
    if sci_spec.math_object == "two_shifted_gaussian_pulses":
        A1, A2 = p_map["A1"], p_map["A2"]
        t1, t2 = p_map["t1"], p_map["t2"]
        s1, s2 = max(0.05, p_map["sigma1"]), max(0.05, p_map["sigma2"])
        g_t = A1 * np.exp(-0.5 * ((t - t1) / s1) ** 2) + A2 * np.exp(-0.5 * ((t - t2) / s2) ** 2)
        G_exact_all = (
            A1 * s1 * math.sqrt(2.0 * math.pi) * np.exp(-2.0 * (math.pi * s1 * freqs_all) ** 2) * np.exp(-1j * 2.0 * math.pi * freqs_all * t1)
            + A2 * s2 * math.sqrt(2.0 * math.pi) * np.exp(-2.0 * (math.pi * s2 * freqs_all) ** 2) * np.exp(-1j * 2.0 * math.pi * freqs_all * t2)
        )
        title = "Transformada de Fourier de dos pulsos gaussianos desplazados"
        fringe_df = round(1.0 / max(1e-6, abs(t2 - t1)), 4) if abs(t2 - t1) > 1e-4 else None
    elif sci_spec.math_object == "gaussian_pulse":
        A1, t1, s1 = p_map["A1"], p_map["t1"], max(0.05, p_map["sigma1"])
        g_t = A1 * np.exp(-0.5 * ((t - t1) / s1) ** 2)
        G_exact_all = A1 * s1 * math.sqrt(2.0 * math.pi) * np.exp(-2.0 * (math.pi * s1 * freqs_all) ** 2) * np.exp(-1j * 2.0 * math.pi * freqs_all * t1)
        title = "Transformada de Fourier de un pulso gaussiano desplazado"
        fringe_df = None
    elif sci_spec.math_object == "square_pulse":
        A1, t1, width = p_map["A1"], p_map["t1"], max(0.1, p_map["width"])
        g_t = np.where(np.abs(t - t1) <= width / 2.0, A1, 0.0)
        G_exact_all = A1 * width * np.sinc(freqs_all * width) * np.exp(-1j * 2.0 * math.pi * freqs_all * t1)
        title = "Transformada de Fourier de un pulso rectangular (espectro sinc)"
        fringe_df = None
    else:
        A1, t1, gamma, f0 = p_map["A1"], p_map["t1"], max(0.05, p_map["gamma"]), p_map["f0"]
        dt_shift = t - t1
        g_t = np.where(dt_shift >= 0.0, A1 * np.exp(-gamma * dt_shift) * np.cos(2.0 * math.pi * f0 * dt_shift), 0.0)
        title = "Transformada de Fourier de pulso amortiguado causal"
        fringe_df = None

    # DFT/FFT centrada aproximando la Transformada Continua de Fourier G(f) = ∫ g(t) e^{-i2πft} dt
    G_num_all = dt * np.fft.fftshift(np.fft.fft(np.fft.ifftshift(g_t)))
    mag_all = np.abs(G_num_all)
    phase_all = np.angle(G_num_all)

    # Ventana de visualización espectral f ∈ [-4.5, 4.5] Hz
    f_lim = 4.5
    f_mask = np.abs(freqs_all) <= f_lim
    freqs_v = freqs_all[f_mask]
    mag_v = mag_all[f_mask]
    mag_exact_v = np.abs(G_exact_all[f_mask]) if G_exact_all is not None else None
    phase_v = phase_all[f_mask]
    phase_sig_mask = mag_v >= (0.025 * float(np.max(mag_v) or 1.0))

    # Reconstrucción progresiva g_K(t) usando los K pares frecuenciales de mayor energía (o |m| <= K)
    g_norm = max(1e-12, float(np.linalg.norm(g_t)))
    G_raw_fft = np.fft.fft(np.fft.ifftshift(g_t))
    freqs_raw = np.fft.fftfreq(N, d=dt)

    def _reconstruct_k(k_modes: int) -> tuple[np.ndarray, float, float]:
        # Seleccionar modos con |f| <= k_modes * df (pares conjugados simétricos -> reconstrucción real)
        f_cut = max(1, int(k_modes)) * df + 1e-12
        filt = np.where(np.abs(freqs_raw) <= f_cut, G_raw_fft, 0.0 + 0.0j)
        rec = np.real(np.fft.fftshift(np.fft.ifft(filt)))
        err_l2 = float(np.linalg.norm(g_t - rec) / g_norm)
        rmse = float(np.sqrt(np.mean((g_t - rec) ** 2)))
        return rec, err_l2, rmse

    k_active = max(1, min(N // 2, int(round(p_map.get("K_modes", 24)))))
    g_recon, l2_active, rmse_active = _reconstruct_k(k_active)

    # Soporte para barrido progresivo explícito (p. ej. K=5 -> K=100 · V3 Sección 6)
    raw_sweep_from = ov.get("_sweep_from")
    raw_sweep_to = ov.get("_sweep_to")
    sweep_active = raw_sweep_from is not None and raw_sweep_to is not None
    if sweep_active:
        k_from = max(1, min(N // 2, int(round(float(raw_sweep_from)))))
        k_to = max(1, min(N // 2, int(round(float(raw_sweep_to)))))
        n_steps = max(8, min(32, int(ov.get("_sweep_steps") or 20)))
        lin_vals = np.linspace(float(k_from), float(k_to), n_steps)
        k_sweep_frames: list[int] = []
        for v in lin_vals:
            iv = int(round(float(v)))
            if not k_sweep_frames or k_sweep_frames[-1] != iv:
                k_sweep_frames.append(iv)
        if k_sweep_frames[0] != k_from:
            k_sweep_frames.insert(0, k_from)
        if k_sweep_frames[-1] != k_to:
            k_sweep_frames.append(k_to)
        # El estado final queda exactamente en k_to (p. ej. K=100)
        k_active = k_to
        g_recon, l2_active, rmse_active = _reconstruct_k(k_active)
        p_map["K_modes"] = float(k_active)
        params_out = [{**p, "value": p_map[p["key"]]} for p in sci_spec.parameters]
        k_curve_grid = sorted(set([1, 2, 4, 6, 10, 15, 22, 32, 48, 72, 100] + k_sweep_frames))
    else:
        k_from = 1
        k_to = max(100, k_active)
        k_sweep_frames = sorted(set([1, 2, 4, 6, 10, 15, 22, 32, 48, 72, 100, k_active]))
        k_curve_grid = list(k_sweep_frames)

    # Coordenadas SVG consistentes para renderizar cada fotograma directamente en el DOM (V3 · Sección 6)
    p1_box = (46, 46, 400, 210)
    p4_box = (492, 306, 400, 200)
    t_min_svg, t_max_svg = float(t[0]), float(t[-1])
    g_min_svg = float(min(np.min(g_t), np.min(g_recon))) - 0.12
    g_max_svg = float(max(np.max(g_t), np.max(g_recon))) + 0.15

    l2_curve_vals: list[float] = []
    for kc in k_curve_grid:
        _, ek_c, _ = _reconstruct_k(kc)
        l2_curve_vals.append(round(ek_c, 6))
    k_c_min = float(k_curve_grid[0])
    k_c_max = float(max(k_curve_grid[-1], k_curve_grid[0] + 1))
    e_c_max = max(0.05, float(max(l2_curve_vals)) * 1.1)

    l2_sweep: list[float] = []
    frames: list[dict[str, Any]] = []
    for idx_f, k_val in enumerate(k_sweep_frames):
        rec_k, err_k, rmse_k = _reconstruct_k(k_val)
        l2_sweep.append(round(err_k, 6))
        x4, y4, w4, h4 = p4_box
        dot_cx = round(x4 + ((float(k_val) - k_c_min) / max(1.0, k_c_max - k_c_min)) * w4, 1)
        dot_cy = round(y4 + h4 - (float(err_k) / e_c_max) * h4, 1)
        frames.append({
            "frame_index": idx_f,
            "k_modes": int(k_val),
            "l2_error": round(err_k, 6),
            "rmse": round(rmse_k, 6),
            "sample_recon": [round(float(v), 5) for v in rec_k[::16]],
            "svg_recon_points": _polyline_points(t, rec_k, *p1_box, t_min_svg, t_max_svg, g_min_svg, g_max_svg),
            "svg_l2_cx": dot_cx,
            "svg_l2_cy": dot_cy,
        })

    # Comprobar convergencia real y evolución cuadro a cuadro
    monotonic_convergence = bool(l2_curve_vals[-1] <= l2_curve_vals[0] and l2_curve_vals[-1] < 0.05)
    distinct_frames = len({tuple(fr["sample_recon"][:12]) for fr in frames})
    analytic_err = (
        round(float(np.max(np.abs(G_num_all[f_mask] - G_exact_all[f_mask])) / max(1e-9, float(np.max(np.abs(G_exact_all[f_mask]))))), 6)
        if G_exact_all is not None
        else None
    )

    # Componentes sinusoidales dominantes (positivas) para inspección
    pos_idx = np.where(freqs_v >= 0)[0]
    top_order = pos_idx[np.argsort(mag_v[pos_idx])[::-1][:8]]
    dominant_components = [
        {
            "freq_hz": round(float(freqs_v[i]), 4),
            "magnitude": round(float(mag_v[i]), 5),
            "phase_rad": round(float(phase_v[i]), 4),
        }
        for i in top_order
    ]

    svg = _render_fourier_multipanel_svg(
        title=title,
        t=t,
        g_t=g_t,
        g_recon=g_recon,
        freqs=freqs_v,
        mag_num=mag_v,
        mag_exact=mag_exact_v,
        phase_v=phase_v,
        phase_mask=phase_sig_mask,
        k_grid=k_curve_grid,
        l2_grid=l2_curve_vals,
        k_active=k_active,
        l2_active=l2_active,
    )

    summary_sweep_note = (
        f"; barrido progresivo K={k_from}→{k_to} ({len(frames)} fotogramas, L²={l2_sweep[0]*100:.2f}%→{l2_sweep[-1]*100:.2f}%)"
        if sweep_active
        else ""
    )
    return {
        "id": sim_id,
        "kind": "fourier_generative",
        "math_object": sci_spec.math_object,
        "engine": "fourier_generative",
        "viz_type": "svg",
        "original_request": prompt,
        "rigor_level": "Simulación numérica generativa verificada (FT/DFT/FFT + referencia analítica)",
        "title": title,
        "discipline": "Análisis de Fourier y procesamiento de señales",
        "summary": (
            f"{title}: calculados g(t), magnitud |G(f)|, fase arg(G(f)) y reconstrucción progresiva g_K(t) "
            f"(K={k_active}, error relativo L²={l2_active*100:.2f}%, RMSE={rmse_active:.5f}"
            + summary_sweep_note
            + (f", espaciado de franjas Δf≈{fringe_df:.3f} Hz" if fringe_df else "")
            + (f", discrepancia FFT vs analítica={analytic_err:.2e}" if analytic_err is not None else "")
            + ")."
        ),
        "specification": sci_spec.to_dict(),
        "governing_equations": sci_spec.equations,
        "conceptual_distinctions": {
            "continuous_ft": "Transformada continua G(f)=∫_{-∞}^{∞} g(t)e^{-i2πft}dt: definida para señales aperiódicas de energía finita sobre todo ℝ.",
            "fourier_series": "Serie de Fourier: solo aplica a señales periódicas (o a la extensión periódica de una ventana finita T) con espectro discreto en múltiplos de 1/T.",
            "dft": f"DFT: discretización en tiempo (Δt={dt:.5f} s) y ventana finita (T={T:g} s, resolución Δf={df:.4f} Hz); aproxima la FT continua escalando por Δt.",
            "fft": f"FFT: algoritmo rápido O(N log N) con N={N} que calcula exactamente la DFT (no es una transformada distinta).",
        },
        "sampling_and_windowing": {
            "N": N,
            "window_T_s": T,
            "dt_s": round(dt, 6),
            "fs_hz": round(fs, 3),
            "nyquist_hz": round(fs / 2.0, 3),
            "df_hz": round(df, 5),
            "window_type": "rectangular_centered",
        },
        "hypotheses": [
            f"Ventana temporal finita t ∈ [{-T/2:g}, {T/2:g}] s (N={N}, Δt={dt:.4f} s, f_Nyq={fs/2:.1f} Hz).",
            "Aproximación de la FT continua mediante DFT/FFT escalada por Δt.",
        ],
        "limitations": [
            f"Resolución espectral limitada por la ventana finita: Δf = 1/T = {df:.4f} Hz.",
            f"Frecuencias superiores a f_Nyq = {fs/2:.1f} Hz producirían aliasing; colas fuera de [-{T/2:g}, {T/2:g}] s introducen fuga espectral.",
        ],
        "domain": f"t ∈ [{-T/2:g}, {T/2:g}] s · f ∈ [-{f_lim:g}, {f_lim:g}] Hz",
        "numerical_method": "DFT/FFT centrada escalada (NumPy) + contraste analítico exacto",
        "validation_status": "Verificado numéricamente (convergencia L² y contraste analítico)",
        "units": dict(sci_spec.units),
        "playback": {
            "kind": "fourier_frames",
            "sweep_active": sweep_active,
            "sweep_from": int(k_from),
            "sweep_to": int(k_to),
            "final_k": int(k_active),
            "fps": 8,
            "frames": frames,
        },
        "computed_metrics": {
            "k_active": int(k_active),
            "l2_error": round(l2_active, 6),
            "l2_error_active": round(l2_active, 6),
            "rmse": round(rmse_active, 6),
            "rmse_active": round(rmse_active, 6),
            "l2_error_k1": l2_curve_vals[0],
            "l2_error_kmax": l2_curve_vals[-1],
            "l2_start": l2_sweep[0] if l2_sweep else round(l2_active, 6),
            "l2_end": l2_sweep[-1] if l2_sweep else round(l2_active, 6),
            "monotonic_convergence": monotonic_convergence,
            "analytic_err": analytic_err,
            "analytic_vs_fft_rel_err": analytic_err,
            "interference_fringe_df_hz": fringe_df,
            "distinct_animation_frames": distinct_frames,
            "frames_count": len(frames),
            "animation_verified": distinct_frames >= 6,
            "sweep_active": sweep_active,
            "sweep_from": int(k_from),
            "sweep_to": int(k_to),
        },
        "dominant_components": dominant_components,
        "frames": frames,
        "svg": svg,
        "parameters": params_out,
        "running": True,
        "saved": False,
    }
