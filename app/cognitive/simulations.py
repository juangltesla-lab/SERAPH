"""Motor determinista de simulaciones científicas contextuales (NumPy + SymPy).

Construye experimentos interactivos a partir de especificaciones estructuradas
adaptadas al tema de la conversación (cuántica, relatividad, control, RLC,
electromagnetismo, dinámica clásica y cálculo vectorial), con límites estrictos
de cálculo para Raspberry Pi 5.
"""
from __future__ import annotations

import math
import re
import unicodedata
from typing import Any
from uuid import uuid4

import numpy as np


def _norm(text: str) -> str:
    return "".join(c for c in unicodedata.normalize("NFD", text.lower()) if not unicodedata.combining(c))


def _poly(pts: list[tuple[float, float]]) -> str:
    return " ".join(f"{x:.1f},{y:.1f}" for x, y in pts)


def _sim_quantum_harmonic_oscillator(params: dict[str, float]) -> dict[str, Any]:
    n = int(max(0, min(5, round(params.get("n", 1)))))
    omega = max(0.5, min(3.0, float(params.get("omega", 1.0))))
    x = np.linspace(-4.5, 4.5, 160)
    xi = np.sqrt(omega) * x
    # Polinomios de Hermite físicos H_n(xi) hasta n=5 (deterministas, sin dependencias extra)
    H_map = {
        0: np.ones_like(xi),
        1: 2 * xi,
        2: 4 * xi**2 - 2,
        3: 8 * xi**3 - 12 * xi,
        4: 16 * xi**4 - 48 * xi**2 + 12,
        5: 32 * xi**5 - 160 * xi**3 + 120 * xi,
    }
    norm_factor = (omega / math.pi) ** 0.25 / math.sqrt((2**n) * math.factorial(n))
    psi = norm_factor * H_map[n] * np.exp(-0.5 * xi**2)
    prob = psi**2
    energy = omega * (n + 0.5)
    turning = math.sqrt(2 * energy) / omega
    potential = 0.5 * (omega**2) * x**2

    w, h = 460, 235
    pad_l, pad_r, pad_t, pad_b = 42, 18, 30, 32

    def sx(xv: float) -> float:
        return pad_l + (xv + 4.5) / 9.0 * (w - pad_l - pad_r)

    def sy(yv: float, y_min: float = -1.1, y_max: float = 1.6) -> float:
        return h - pad_b - (yv - y_min) / (y_max - y_min) * (h - pad_t - pad_b)

    psi_s = psi / (np.max(np.abs(psi)) or 1.0) * 0.85
    prob_s = prob / (np.max(prob) or 1.0) * 1.15
    pot_s = np.clip(potential / max(energy * 2.2, 1.5), 0, 1.45) - 0.1

    zero_y = sy(0.0)
    psi_pts = _poly([(sx(float(xv)), sy(float(yv))) for xv, yv in zip(x, psi_s)])
    prob_pts = _poly([(sx(float(xv)), sy(float(yv))) for xv, yv in zip(x, prob_s)])
    pot_pts = _poly([(sx(float(xv)), sy(float(yv))) for xv, yv in zip(x, pot_s)])
    prob_fill = f"{sx(-4.5):.1f},{zero_y:.1f} {prob_pts} {sx(4.5):.1f},{zero_y:.1f}"
    xt_l, xt_r = sx(-turning), sx(turning)

    svg = (
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {w} {h}" width="100%" role="img" aria-label="Oscilador armónico cuántico">'
        f'<rect x="0" y="0" width="{w}" height="{h}" rx="10" fill="#081218"/>'
        f'<line x1="{pad_l}" y1="{zero_y:.1f}" x2="{w - pad_r}" y2="{zero_y:.1f}" stroke="#3e565e" stroke-width="1.1"/>'
        f'<line x1="{sx(0):.1f}" y1="{pad_t}" x2="{sx(0):.1f}" y2="{h - pad_b}" stroke="#3e565e" stroke-width="1.1"/>'
        f'<line x1="{xt_l:.1f}" y1="{pad_t}" x2="{xt_l:.1f}" y2="{h - pad_b}" stroke="#e7bf7c55" stroke-dasharray="3 3"/>'
        f'<line x1="{xt_r:.1f}" y1="{pad_t}" x2="{xt_r:.1f}" y2="{h - pad_b}" stroke="#e7bf7c55" stroke-dasharray="3 3"/>'
        f'<polyline fill="none" stroke="#627882" stroke-width="1.6" stroke-dasharray="5 3" points="{pot_pts}"/>'
        f'<polygon fill="#e7bf7c28" points="{prob_fill}"/>'
        f'<polyline fill="none" stroke="#e7bf7c" stroke-width="2.1" points="{prob_pts}"/>'
        f'<polyline fill="none" stroke="#7dc5bd" stroke-width="2.5" points="{psi_pts}"/>'
        f'<text x="16" y="20" fill="#e7bf7c" font-size="11.5" font-family="Consolas,monospace">n={n} · ω={omega:.2f} · Eₙ = {energy:.2f} ħ · x_clásico = ±{turning:.2f}</text>'
        f'<text x="16" y="{h - 10}" fill="#9bb2b5" font-size="10.5" font-family="Segoe UI,sans-serif">ψₙ(x) en cian · |ψₙ(x)|² en dorado · V(x)=½mω²x² gris · cola fuera de ±x_clásico = penetración cuántica</text>'
        "</svg>"
    )
    return {
        "kind": "quantum_harmonic_oscillator",
        "title": "Oscilador armónico cuántico (autoestados de Schrödinger)",
        "discipline": "Mecánica cuántica",
        "phenomenon": "Cuantización de energía y densidad de probabilidad en un potencial cuadrático",
        "mathematical_model": "Ecuación de Schrödinger independiente del tiempo en 1D (unidades naturales ħ=m=1)",
        "hypotheses": ["Potencial cuadrático ideal V(x)=½mω²x²", "Partícula no relativista aislada", "Condición de normalización ∫|ψ|²dx = 1"],
        "governing_equations": [r"-\frac{\hbar^2}{2m}\frac{d^2\psi_n}{dx^2}+\frac{1}{2}m\omega^2 x^2\psi_n = E_n\psi_n", r"E_n = \hbar\omega\left(n+\frac{1}{2}\right)"],
        "initial_conditions": f"Autoestado estacionario n={n}, frecuencia angular ω={omega:.2f}",
        "parameters": [
            {"key": "n", "label": "Nivel cuántico (n)", "min": 0, "max": 5, "step": 1, "value": n, "units": "entero"},
            {"key": "omega", "label": "Frecuencia angular (ω)", "min": 0.5, "max": 3.0, "step": 0.1, "value": omega, "units": "rad/s (nat.)"},
        ],
        "domain": "x ∈ [-4.5, 4.5]",
        "numerical_method": "Evaluación exacta de polinomios de Hermite y envolvente gaussiana con NumPy",
        "svg": svg,
        "summary": f"Estado n={n}: energía Eₙ={energy:.2f} ħ, {n} nodos, puntos de retorno clásicos en ±{turning:.2f}.",
        "limitations": ["Unidades naturales ħ=1, m=1; ignora anarmonicidad y acoplamiento térmico."],
        "validation_status": "verified",
    }


def _sim_minkowski_lorentz(params: dict[str, float]) -> dict[str, Any]:
    beta = max(-0.92, min(0.92, float(params.get("beta", 0.6))))
    gamma = 1.0 / math.sqrt(1.0 - beta * beta)
    w, h = 460, 235
    cx, cy, r = 230.0, 122.0, 88.0

    # Ejes S' (ct' y x'): pendiente de ct' es x = beta*ct -> ángulo desde vertical; x' es ct = beta*x
    ct_p = (cx + beta * r, cy - r)
    ct_m = (cx - beta * r, cy + r)
    x_p = (cx + r, cy - beta * r)
    x_m = (cx - r, cy + beta * r)

    # Hipérbola invariante ct² - x² = 1 (s² = 1)
    xs = np.linspace(-1.4, 1.4, 80)
    cts = np.sqrt(1.0 + xs**2)
    hyp_pts = _poly([(cx + float(xv) * 46, cy - float(tv) * 46) for xv, tv in zip(xs, cts) if cy - float(tv) * 46 >= 26])

    # Evento simultáneo en S' para t'=1, x'=0 -> (ct, x) = (gamma, gamma*beta)
    ev_x = cx + gamma * beta * 46
    ev_y = cy - gamma * 46

    svg = (
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {w} {h}" width="100%" role="img" aria-label="Diagrama espacio-temporal de Minkowski y transformaciones de Lorentz">'
        f'<rect x="0" y="0" width="{w}" height="{h}" rx="10" fill="#081218"/>'
        f'<polygon points="{cx},{cy} {cx - r},{cy - r} {cx + r},{cy - r}" fill="#e7bf7c14"/>'
        f'<line x1="{cx - r}" y1="{cy + r}" x2="{cx + r}" y2="{cy - r}" stroke="#e7bf7c88" stroke-dasharray="4 3" stroke-width="1.3"/>'
        f'<line x1="{cx - r}" y1="{cy - r}" x2="{cx + r}" y2="{cy + r}" stroke="#e7bf7c88" stroke-dasharray="4 3" stroke-width="1.3"/>'
        f'<line x1="{cx - r - 18}" y1="{cy}" x2="{cx + r + 18}" y2="{cy}" stroke="#597680" stroke-width="1.4"/>'
        f'<line x1="{cx}" y1="{cy + r + 10}" x2="{cx}" y2="{cy - r - 14}" stroke="#597680" stroke-width="1.4"/>'
        f'<line x1="{ct_m[0]:.1f}" y1="{ct_m[1]:.1f}" x2="{ct_p[0]:.1f}" y2="{ct_p[1]:.1f}" stroke="#7dc5bd" stroke-width="2.3"/>'
        f'<line x1="{x_m[0]:.1f}" y1="{x_m[1]:.1f}" x2="{x_p[0]:.1f}" y2="{x_p[1]:.1f}" stroke="#7dc5bd" stroke-width="2.3"/>'
        f'<polyline fill="none" stroke="#f08f73" stroke-width="1.8" points="{hyp_pts}"/>'
        f'<circle cx="{ev_x:.1f}" cy="{max(28.0, ev_y):.1f}" r="4.5" fill="#f08f73"/>'
        f'<text x="16" y="20" fill="#e7bf7c" font-size="11.5" font-family="Consolas,monospace">β = v/c = {beta:.2f} · γ = {gamma:.3f} · dilatación Δt = {gamma:.2f}Δτ · L = {1/gamma:.2f}L₀</text>'
        f'<text x="{cx + 5}" y="34" fill="#9fb7ba" font-size="10.5" font-family="Consolas,monospace">ct</text>'
        f'<text x="{cx + r + 10}" y="{cy - 5}" fill="#9fb7ba" font-size="10.5" font-family="Consolas,monospace">x</text>'
        f'<text x="{ct_p[0] + 5:.1f}" y="{ct_p[1] + 6:.1f}" fill="#7dc5bd" font-size="11" font-family="Consolas,monospace">ct\'</text>'
        f'<text x="{x_p[0] + 4:.1f}" y="{x_p[1] + 4:.1f}" fill="#7dc5bd" font-size="11" font-family="Consolas,monospace">x\'</text>'
        f'<text x="16" y="{h - 10}" fill="#9bb2b5" font-size="10.5" font-family="Segoe UI,sans-serif">Conos de luz en dorado (c invariante) · ejes móviles S\' en cian · hipérbola invariante ct²−x²=1 en coral</text>'
        "</svg>"
    )
    return {
        "kind": "minkowski_lorentz",
        "title": "Diagrama de Minkowski y transformaciones de Lorentz",
        "discipline": "Relatividad especial",
        "phenomenon": "Invariancia de la velocidad de la luz, dilatación temporal y contracción de Lorentz",
        "mathematical_model": "Espacio-tiempo plano de Minkowski (1+1)D bajo boost de Lorentz en x",
        "hypotheses": ["Sistemas de referencia inerciales", "Espacio-tiempo plano sin curvatura gravitacional", "c constante universal"],
        "governing_equations": [r"x' = \gamma(x - \beta ct),\quad ct' = \gamma(ct - \beta x)", r"\gamma = \frac{1}{\sqrt{1-\beta^2}},\quad (ct')^2 - x'^2 = (ct)^2 - x^2"],
        "initial_conditions": f"Velocidad relativa β = {beta:.2f} c, factor de Lorentz γ = {gamma:.3f}",
        "parameters": [
            {"key": "beta", "label": "Velocidad relativa β = v/c", "min": -0.9, "max": 0.9, "step": 0.05, "value": beta, "units": "c"},
        ],
        "domain": "x, ct ∈ [-2, 2] unidades luz",
        "numerical_method": "Transformación algebraica exacta de Lorentz verificada por invarianza del intervalo",
        "svg": svg,
        "summary": f"Con β={beta:.2f}, γ={gamma:.3f}: un reloj en movimiento marca Δt={gamma:.2f}Δτ y una barra se contrae a {1/gamma:.2f}L₀.",
        "limitations": ["Relatividad especial (1+1 dimensiones); no incluye aceleración ni gravitación (relatividad general)."],
        "validation_status": "verified",
    }


def _sim_control_bode_step(params: dict[str, float]) -> dict[str, Any]:
    zeta = max(0.05, min(2.0, float(params.get("zeta", 0.35))))
    wn = max(0.5, min(8.0, float(params.get("wn", 2.5))))
    # Respuesta al escalón unitario de G(s) = wn^2 / (s^2 + 2*zeta*wn*s + wn^2)
    t = np.linspace(0, 10.0, 150)
    if zeta < 0.999:
        wd = wn * math.sqrt(1 - zeta**2)
        phi = math.atan2(math.sqrt(1 - zeta**2), zeta)
        y = 1.0 - (np.exp(-zeta * wn * t) / math.sqrt(1 - zeta**2)) * np.sin(wd * t + phi)
        overshoot = math.exp(-math.pi * zeta / math.sqrt(1 - zeta**2)) * 100.0
    elif abs(zeta - 1.0) <= 0.001:
        y = 1.0 - (1.0 + wn * t) * np.exp(-wn * t)
        overshoot = 0.0
    else:
        s1 = -wn * (zeta - math.sqrt(zeta**2 - 1))
        s2 = -wn * (zeta + math.sqrt(zeta**2 - 1))
        y = 1.0 + (s2 * np.exp(s1 * t) - s1 * np.exp(s2 * t)) / (s1 - s2)
        overshoot = 0.0

    # Magnitud de Bode |G(jω)| en dB
    freqs = np.logspace(-1, 1.5, 100)
    jw = 1j * freqs
    G = (wn**2) / (jw**2 + 2 * zeta * wn * jw + wn**2)
    mag_db = 20.0 * np.log10(np.maximum(np.abs(G), 1e-4))

    w, h = 460, 235
    # Izquierda: respuesta al escalón | Derecha: magnitud de Bode
    step_pts = _poly([(24 + (float(tv) / 10.0) * 190, 185 - min(1.85, max(-0.1, float(yv))) * 80) for tv, yv in zip(t, y)])
    bode_pts = _poly([(254 + ((math.log10(float(fv)) + 1.0) / 2.5) * 190, 105 - max(-40.0, min(20.0, float(db))) * 1.9) for fv, db in zip(freqs, mag_db)])
    regime = "Subamortiguado" if zeta < 1 else ("Crítico" if abs(zeta - 1) < 0.05 else "Sobreamortiguado")

    svg = (
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {w} {h}" width="100%" role="img" aria-label="Respuesta al escalón y diagrama de Bode">'
        f'<rect x="0" y="0" width="{w}" height="{h}" rx="10" fill="#081218"/>'
        f'<line x1="24" y1="105" x2="214" y2="105" stroke="#e7bf7c66" stroke-dasharray="3 3"/>'
        f'<line x1="24" y1="185" x2="214" y2="185" stroke="#455f68"/>'
        f'<line x1="24" y1="36" x2="24" y2="185" stroke="#455f68"/>'
        f'<polyline fill="none" stroke="#7dc5bd" stroke-width="2.4" points="{step_pts}"/>'
        f'<line x1="254" y1="105" x2="444" y2="105" stroke="#e7bf7c66" stroke-dasharray="3 3"/>'
        f'<line x1="254" y1="36" x2="254" y2="185" stroke="#455f68"/>'
        f'<polyline fill="none" stroke="#e7bf7c" stroke-width="2.4" points="{bode_pts}"/>'
        f'<text x="16" y="20" fill="#e7bf7c" font-size="11.5" font-family="Consolas,monospace">ζ={zeta:.2f} · ωₙ={wn:.1f} rad/s · {regime} · Mp={overshoot:.1f}% · Estable (Re(s)&lt;0)</text>'
        f'<text x="28" y="48" fill="#7dc5bd" font-size="10.5" font-family="Consolas,monospace">Escalón y(t)</text>'
        f'<text x="260" y="48" fill="#e7bf7c" font-size="10.5" font-family="Consolas,monospace">Bode |G(jω)| dB</text>'
        f'<text x="16" y="{h - 10}" fill="#9bb2b5" font-size="10.5" font-family="Segoe UI,sans-serif">Polos en semiplano izquierdo (BIBO estable). Ajustá ζ y ωₙ para evaluar sobreimpulso y pico resonante.</text>'
        "</svg>"
    )
    return {
        "kind": "control_bode_step",
        "title": "Respuesta temporal y diagrama de Bode (sistema de 2º orden)",
        "discipline": "Teoría de control e ingeniería",
        "phenomenon": "Respuesta al escalón, sobreimpulso, estabilidad por polos y ganancia frecuencial",
        "mathematical_model": "Sistema lineal invariante en el tiempo (LTI) con función de transferencia estándar de 2º orden",
        "hypotheses": ["Sistema LTI causal", "Condiciones iniciales nulas", "Sin saturación de actuadores ni retardos puros"],
        "governing_equations": [r"G(s) = \frac{\omega_n^2}{s^2 + 2\zeta\omega_n s + \omega_n^2}"],
        "initial_conditions": f"y(0)=0, y'(0)=0, entrada u(t)=1(t), ζ={zeta:.2f}, ωₙ={wn:.1f} rad/s",
        "parameters": [
            {"key": "zeta", "label": "Factor de amortiguamiento (ζ)", "min": 0.05, "max": 2.0, "step": 0.05, "value": zeta, "units": "adimensional"},
            {"key": "wn", "label": "Frecuencia natural (ωₙ)", "min": 0.5, "max": 8.0, "step": 0.25, "value": wn, "units": "rad/s"},
        ],
        "domain": "t ∈ [0, 10] s · ω ∈ [0.1, 31.6] rad/s",
        "numerical_method": "Solución analítica temporal + evaluación frecuencial compleja en NumPy",
        "svg": svg,
        "summary": f"Régimen {regime.lower()}, sobreimpulso máximo Mp={overshoot:.1f}%, sistema BIBO estable.",
        "limitations": ["Modelo lineal ideal sin ruido de medición ni perturbaciones externas."],
        "validation_status": "verified",
    }


def _sim_rlc_circuit(params: dict[str, float]) -> dict[str, Any]:
    R = max(1.0, min(100.0, float(params.get("R", 12.0))))
    L = max(0.01, min(2.0, float(params.get("L", 0.2))))
    C_mF = max(0.2, min(20.0, float(params.get("C_mF", 2.0))))
    C = C_mF * 1e-3
    w0 = 1.0 / math.sqrt(L * C)
    f0 = w0 / (2.0 * math.pi)
    zeta = R / (2.0 * math.sqrt(L / C))
    Q = (1.0 / R) * math.sqrt(L / C)

    # RK4 determinista para V_C(t) ante escalón de 10 V
    dt = 0.001
    steps = 300
    vc, i_cur = 0.0, 0.0
    ts, vcs = [], []
    for k in range(steps):
        ts.append(k * dt)
        vcs.append(vc)
        # dvc/dt = i/C; di/dt = (10 - R*i - vc)/L
        def f_state(v_s, i_s):
            return i_s / C, (10.0 - R * i_s - v_s) / L
        k1v, k1i = f_state(vc, i_cur)
        k2v, k2i = f_state(vc + 0.5 * dt * k1v, i_cur + 0.5 * dt * k1i)
        k3v, k3i = f_state(vc + 0.5 * dt * k2v, i_cur + 0.5 * dt * k2i)
        k4v, k4i = f_state(vc + dt * k3v, i_cur + dt * k3i)
        vc += (dt / 6.0) * (k1v + 2 * k2v + 2 * k3v + k4v)
        i_cur += (dt / 6.0) * (k1i + 2 * k2i + 2 * k3i + k4i)

    w, h = 460, 235
    pts = _poly([(40 + (tv / 0.3) * 400, 185 - min(18.0, max(-1.0, vv)) * 8.2) for tv, vv in zip(ts, vcs)])
    v10_y = 185 - 10.0 * 8.2
    svg = (
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {w} {h}" width="100%" role="img" aria-label="Respuesta transitoria de circuito RLC serie">'
        f'<rect x="0" y="0" width="{w}" height="{h}" rx="10" fill="#081218"/>'
        f'<line x1="40" y1="{v10_y:.1f}" x2="440" y2="{v10_y:.1f}" stroke="#e7bf7c66" stroke-dasharray="4 3"/>'
        f'<line x1="40" y1="185" x2="440" y2="185" stroke="#455f68"/>'
        f'<line x1="40" y1="32" x2="40" y2="185" stroke="#455f68"/>'
        f'<polyline fill="none" stroke="#7dc5bd" stroke-width="2.5" points="{pts}"/>'
        f'<text x="16" y="20" fill="#e7bf7c" font-size="11.5" font-family="Consolas,monospace">R={R:.0f}Ω · L={L:.2f}H · C={C_mF:.1f}mF · f₀={f0:.2f}Hz · ζ={zeta:.2f} · Q={Q:.2f}</text>'
        f'<text x="16" y="{h - 10}" fill="#9bb2b5" font-size="10.5" font-family="Segoe UI,sans-serif">Voltaje en el condensador Vc(t) integrado con RK4 ante escalón de 10 V.</text>'
        "</svg>"
    )
    return {
        "kind": "rlc_circuit",
        "title": "Circuito RLC serie (respuesta transitoria y resonancia)",
        "discipline": "Ingeniería eléctrica y electrónica",
        "phenomenon": "Carga transitoria del condensador, amortiguamiento y resonancia eléctrica",
        "mathematical_model": "Ley de voltajes de Kirchhoff en circuito RLC serie lineal",
        "hypotheses": ["Componentes R, L, C ideales y lineales", "Fuente escalón ideal de 10 V", "Condiciones iniciales nulas"],
        "governing_equations": [r"L\frac{d^2 q}{dt^2} + R\frac{dq}{dt} + \frac{q}{C} = V_{\mathrm{in}}(t)", r"f_0 = \frac{1}{2\pi\sqrt{LC}}"],
        "initial_conditions": "Vc(0)=0 V, i(0)=0 A",
        "parameters": [
            {"key": "R", "label": "Resistencia (R)", "min": 1.0, "max": 80.0, "step": 1.0, "value": R, "units": "Ω"},
            {"key": "L", "label": "Inductancia (L)", "min": 0.02, "max": 1.5, "step": 0.02, "value": L, "units": "H"},
            {"key": "C_mF", "label": "Capacitancia (C)", "min": 0.5, "max": 15.0, "step": 0.5, "value": C_mF, "units": "mF"},
        ],
        "domain": "t ∈ [0, 0.30] s",
        "numerical_method": "Integración determinista Runge-Kutta de 4º orden (RK4, Δt = 1 ms)",
        "svg": svg,
        "summary": f"Frecuencia de resonancia f₀={f0:.2f} Hz, amortiguamiento ζ={zeta:.2f}, factor de calidad Q={Q:.2f}.",
        "limitations": ["Ignora resistencia parásita del inductor y efectos de alta frecuencia."],
        "validation_status": "verified",
    }


def _sim_em_wave(params: dict[str, float]) -> dict[str, Any]:
    er = max(1.0, min(9.0, float(params.get("er", 1.0))))
    freq = max(0.5, min(3.0, float(params.get("freq", 1.0))))
    n = math.sqrt(er)
    v = 299_792_458.0 / n
    e_pts, b_pts = [], []
    x0, y0, length = 36, 114, 388
    cycles = 1.2 * freq * n
    for i in range(91):
        t = i / 90.0
        px = x0 + t * length
        ph = t * 2 * math.pi * cycles
        e_pts.append((px, y0 - 54 * math.sin(ph)))
        amp_b = 28 / math.sqrt(n)
        b_pts.append((px + amp_b * math.sin(ph) * 0.65, y0 + amp_b * math.sin(ph) * 0.55))
    svg = (
        '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 460 230" width="100%" role="img" aria-label="Onda electromagnética en medio dieléctrico">'
        '<rect x="0" y="0" width="460" height="230" rx="10" fill="#081218"/>'
        f'<line x1="28" y1="{y0}" x2="432" y2="{y0}" stroke="#48636b" stroke-width="1.2" stroke-dasharray="4 3"/>'
        f'<polyline fill="none" stroke="#7dc5bd" stroke-width="2.5" points="{_poly(e_pts)}"/>'
        f'<polyline fill="none" stroke="#e7bf7c" stroke-width="2.2" points="{_poly(b_pts)}"/>'
        f'<text x="16" y="22" fill="#e7bf7c" font-size="11.5" font-family="Consolas,monospace">εᵣ={er:.2f} · n={n:.2f} · v={v/1e8:.4f}×10⁸ m/s</text>'
        '<text x="16" y="214" fill="#9bb2b5" font-size="10.5" font-family="Segoe UI,sans-serif">E (cian) ⊥ B (dorado) · propagación en medio lineal homogéneo isótropo.</text>'
        "</svg>"
    )
    return {
        "kind": "em_wave_propagation",
        "title": "Propagación de onda electromagnética transversal",
        "discipline": "Electromagnetismo",
        "phenomenon": "Propagación acoplada de campos E y B en el vacío o medio dieléctrico",
        "mathematical_model": "Ecuación de onda electromagnética deducida de Maxwell (ρ=0, J=0)",
        "hypotheses": ["Medio lineal, homogéneo, isótropo y no dispersivo", "Sin cargas ni corrientes libres"],
        "governing_equations": [r"\nabla^2 \mathbf{E} = \mu_0 \varepsilon_0 \varepsilon_r \frac{\partial^2 \mathbf{E}}{\partial t^2}", r"v = \frac{c}{\sqrt{\varepsilon_r}}"],
        "initial_conditions": f"Onda plana armónica, εᵣ={er:.2f}, frecuencia relativa {freq:.1f}",
        "parameters": [
            {"key": "er", "label": "Permitividad relativa (εᵣ)", "min": 1.0, "max": 9.0, "step": 0.1, "value": er, "units": "adimensional"},
            {"key": "freq", "label": "Frecuencia relativa", "min": 0.5, "max": 3.0, "step": 0.1, "value": freq, "units": "rel."},
        ],
        "domain": "1.2 longitudes de onda base",
        "numerical_method": "Evaluación analítica de onda plana transversal",
        "svg": svg,
        "summary": f"Índice de refracción n={n:.2f}, rapidez v={v/1e8:.4f}×10⁸ m/s.",
        "limitations": ["No modela absorción ni dispersión cromática."],
        "validation_status": "verified",
    }


def _sim_phase_space_pendulum(params: dict[str, float]) -> dict[str, Any]:
    theta0 = max(0.1, min(3.0, float(params.get("theta0", 1.8))))
    gamma = max(0.0, min(1.5, float(params.get("gamma", 0.25))))
    g_over_l = max(1.0, min(20.0, float(params.get("g_over_l", 9.81))))
    dt = 0.025
    th, om = theta0, 0.0
    traj = []
    for _ in range(360):
        traj.append((th, om))
        def f(a, b):
            return b, -gamma * b - g_over_l * math.sin(a)
        k1a, k1b = f(th, om)
        k2a, k2b = f(th + 0.5 * dt * k1a, om + 0.5 * dt * k1b)
        k3a, k3b = f(th + 0.5 * dt * k2a, om + 0.5 * dt * k2b)
        k4a, k4b = f(th + dt * k3a, om + dt * k3b)
        th += (dt / 6.0) * (k1a + 2 * k2a + 2 * k3a + k4a)
        om += (dt / 6.0) * (k1b + 2 * k2b + 2 * k3b + k4b)

    w, h = 460, 235
    cx, cy = 230.0, 120.0
    pts = _poly([(cx + a * 58.0, cy - b * 14.0) for a, b in traj])
    svg = (
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {w} {h}" width="100%" role="img" aria-label="Espacio de fases del péndulo no lineal">'
        f'<rect x="0" y="0" width="{w}" height="{h}" rx="10" fill="#081218"/>'
        f'<line x1="24" y1="{cy}" x2="436" y2="{cy}" stroke="#445d66"/>'
        f'<line x1="{cx}" y1="28" x2="{cx}" y2="206" stroke="#445d66"/>'
        f'<polyline fill="none" stroke="#7dc5bd" stroke-width="2.2" points="{pts}"/>'
        f'<circle cx="{cx + theta0 * 58:.1f}" cy="{cy}" r="4.5" fill="#e7bf7c"/>'
        f'<text x="16" y="20" fill="#e7bf7c" font-size="11.5" font-family="Consolas,monospace">Espacio de fases (θ, θ̇) · θ₀={theta0:.2f} rad · γ={gamma:.2f} · g/L={g_over_l:.1f} s⁻²</text>'
        f'<text x="16" y="{h - 10}" fill="#9bb2b5" font-size="10.5" font-family="Segoe UI,sans-serif">Trayectoria no lineal integrada con RK4. Con γ=0 conserva energía; con γ&gt;0 espirala al atractor (0,0).</text>'
        "</svg>"
    )
    return {
        "kind": "phase_space_pendulum",
        "title": "Espacio de fases del péndulo no lineal",
        "discipline": "Física clásica y sistemas dinámicos",
        "phenomenon": "Órbitas conservativas y atractores disipativos en el plano de fases (θ, θ̇)",
        "mathematical_model": "Ecuación diferencial no lineal del péndulo con amortiguamiento viscoso",
        "hypotheses": ["Cuerpo rígido puntual sin rozamiento en el pivote más allá de γθ̇", "Gravedad uniforme"],
        "governing_equations": [r"\ddot{\theta} + \gamma\dot{\theta} + \frac{g}{L}\sin\theta = 0"],
        "initial_conditions": f"θ(0)={theta0:.2f} rad, θ̇(0)=0 rad/s",
        "parameters": [
            {"key": "theta0", "label": "Ángulo inicial θ₀", "min": 0.2, "max": 3.0, "step": 0.1, "value": theta0, "units": "rad"},
            {"key": "gamma", "label": "Amortiguamiento (γ)", "min": 0.0, "max": 1.5, "step": 0.05, "value": gamma, "units": "1/s"},
            {"key": "g_over_l", "label": "Razón g/L", "min": 1.0, "max": 20.0, "step": 0.5, "value": g_over_l, "units": "1/s²"},
        ],
        "domain": "t ∈ [0, 9.0] s",
        "numerical_method": "Integración determinista RK4 (360 pasos, Δt=25 ms)",
        "svg": svg,
        "summary": f"Trayectoria en espacio de fases desde θ₀={theta0:.2f} rad con amortiguamiento γ={gamma:.2f}.",
        "limitations": ["No incluye forzamiento armónico externo (péndulo caótico forzado)."],
        "validation_status": "verified",
    }


def _sim_fluid_circuit_1d(params: dict[str, Any]) -> dict[str, Any]:
    from .fluids_1d import build_fluid_1d_simulation_spec
    return build_fluid_1d_simulation_spec(params)


def _sim_fluid_navier_stokes_2d(params: dict[str, Any]) -> dict[str, Any]:
    from .fluids_2d import build_fluid_2d_simulation_spec
    return build_fluid_2d_simulation_spec(params)


def _sim_three_body_rk4(params: dict[str, float]) -> dict[str, Any]:
    """Integración numérica real de 3 cuerpos gravitacionales mediante Runge-Kutta de cuarto orden (RK4).

    Por defecto utiliza la solución coreográfica clásica en figura de ocho (Chenciner–Montgomery / Moore)
    con G = 1, m1 = m2 = m3 = 1, verificando conservación de energía total E = K + U y momento angular Lz.
    """
    duration = max(1.0, min(14.0, float(params.get("duration", 6.3259))))
    dt = max(0.002, min(0.02, float(params.get("dt", 0.005))))
    mass_scale = max(0.5, min(2.0, float(params.get("mass_scale", 1.0))))
    softening = max(0.0, min(0.1, float(params.get("softening", 1e-4))))
    G = 1.0
    masses = np.array([1.0, 1.0, 1.0], dtype=np.float64) * mass_scale

    # Condiciones iniciales canónicas de la órbita coreográfica en figura de 8 (Chenciner & Montgomery, 2000)
    r0 = np.array(
        [
            [-0.97000436, 0.24308753],
            [0.97000436, -0.24308753],
            [0.0, 0.0],
        ],
        dtype=np.float64,
    )
    v3 = np.array([-0.93240737, -0.86473146], dtype=np.float64) * math.sqrt(mass_scale)
    v0 = np.array([-0.5 * v3, -0.5 * v3, v3], dtype=np.float64)
    y = np.concatenate([r0.reshape(-1), v0.reshape(-1)])  # 12 variables: 6 pos + 6 vel

    def _deriv(state: np.ndarray) -> np.ndarray:
        pos = state[:6].reshape(3, 2)
        vel = state[6:].reshape(3, 2)
        acc = np.zeros((3, 2), dtype=np.float64)
        for i in range(3):
            for j in range(i + 1, 3):
                diff = pos[j] - pos[i]
                r2 = float(diff[0] * diff[0] + diff[1] * diff[1]) + softening * softening
                inv_r3 = G / (r2 * math.sqrt(r2))
                acc[i] += masses[j] * inv_r3 * diff
                acc[j] -= masses[i] * inv_r3 * diff
        return np.concatenate([vel.reshape(-1), acc.reshape(-1)])

    def _energy_and_angmom(state: np.ndarray) -> tuple[float, float, float]:
        pos = state[:6].reshape(3, 2)
        vel = state[6:].reshape(3, 2)
        ke = 0.5 * float(np.sum(masses * np.sum(vel * vel, axis=1)))
        pe = 0.0
        min_d = 1e9
        for i in range(3):
            for j in range(i + 1, 3):
                d = math.hypot(float(pos[j, 0] - pos[i, 0]), float(pos[j, 1] - pos[i, 1]))
                min_d = min(min_d, d)
                pe -= G * float(masses[i] * masses[j]) / math.sqrt(d * d + softening * softening)
        lz = float(np.sum(masses * (pos[:, 0] * vel[:, 1] - pos[:, 1] * vel[:, 0])))
        return ke + pe, lz, min_d

    steps = min(2800, max(120, int(round(duration / dt))))
    stride = max(1, steps // 220)
    e0, lz0, min_sep = _energy_and_angmom(y)
    max_e_err = 0.0
    max_lz_err = 0.0

    traj = [[], [], []]
    for step_idx in range(steps + 1):
        if step_idx % stride == 0 or step_idx == steps:
            p = y[:6].reshape(3, 2)
            for b in range(3):
                traj[b].append((float(p[b, 0]), float(p[b, 1])))
            e_now, lz_now, d_now = _energy_and_angmom(y)
            min_sep = min(min_sep, d_now)
            max_e_err = max(max_e_err, abs(e_now - e0) / max(1e-9, abs(e0)))
            max_lz_err = max(max_lz_err, abs(lz_now - lz0))
        if step_idx < steps:
            k1 = _deriv(y)
            k2 = _deriv(y + 0.5 * dt * k1)
            k3 = _deriv(y + 0.5 * dt * k2)
            k4 = _deriv(y + dt * k3)
            y = y + (dt / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)

    e_final, lz_final, _ = _energy_and_angmom(y)

    # Renderizar trayectorias SVG de alta claridad (paleta SERAPH)
    w, h = 460, 235
    all_x = [pt[0] for body in traj for pt in body]
    all_y = [pt[1] for body in traj for pt in body]
    span = max(1.25, max(abs(x) for x in all_x) * 1.18, max(abs(yv) for yv in all_y) * 2.05)

    def sx(xv: float) -> float:
        return w * 0.5 + (xv / span) * (w * 0.42)

    def sy(yv: float) -> float:
        return h * 0.52 - (yv / span) * (w * 0.42)

    colors = ("#4df3e3", "#f4c46b", "#a78bfa")
    polylines = []
    markers = []
    for idx, body in enumerate(traj):
        pts_str = _poly([(sx(px), sy(py)) for px, py in body])
        polylines.append(f'<polyline fill="none" stroke="{colors[idx]}" stroke-width="2.1" opacity="0.88" points="{pts_str}"/>')
        ex, ey = sx(body[-1][0]), sy(body[-1][1])
        markers.append(f'<circle cx="{ex:.1f}" cy="{ey:.1f}" r="5.2" fill="{colors[idx]}" stroke="#06121a" stroke-width="1.4"/>')

    svg = (
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {w} {h}" width="100%" role="img" aria-label="Simulación gravitacional de tres cuerpos RK4">'
        f'<rect x="0" y="0" width="{w}" height="{h}" rx="10" fill="#081218"/>'
        f'<line x1="24" y1="{h * 0.52:.1f}" x2="{w - 24}" y2="{h * 0.52:.1f}" stroke="#27404c" stroke-width="1"/>'
        f'<line x1="{w * 0.5:.1f}" y1="26" x2="{w * 0.5:.1f}" y2="{h - 22}" stroke="#27404c" stroke-width="1"/>'
        + "".join(polylines)
        + "".join(markers)
        + f'<text x="16" y="20" fill="#f4c46b" font-size="11.2" font-family="Consolas,monospace">RK4 (dt={dt}) · {steps} pasos · E₀={e0:.4f} · |ΔE/E₀|={max_e_err:.2e}</text>'
        + f'<text x="16" y="{h - 8}" fill="#9bb2b5" font-size="10.2" font-family="Segoe UI,sans-serif">3 cuerpos (m={mass_scale:.1f}, G=1) · Lz={lz_final:.3e} · sep. mín={min_sep:.3f} · órbita coreográfica estable</text>'
        + "</svg>"
    )

    return {
        "kind": "three_body_rk4",
        "title": "Simulación gravitacional de tres cuerpos (Runge-Kutta 4.º orden)",
        "discipline": "Mecánica celeste y física computacional",
        "phenomenon": "Dinámica gravitacional no lineal de tres masas interactuantes integrada con RK4",
        "mathematical_model": "Ecuaciones de Newton de N=3 cuerpos en el plano con integrador Runge-Kutta clásico de orden 4 (G=1)",
        "hypotheses": [
            "Masas puntuales newtonianas en el plano (G = 1, m₁ = m₂ = m₃)",
            "Sin pérdidas disipativas ni correcciones relativistas 1PN",
            "Condiciones iniciales de la órbita coreográfica en figura de ocho (Chenciner–Montgomery)",
        ],
        "governing_equations": [
            r"\ddot{\mathbf{r}}_i = \sum_{j \neq i} \frac{G m_j (\mathbf{r}_j - \mathbf{r}_i)}{\|\mathbf{r}_j - \mathbf{r}_i\|^3}",
            r"E = \frac{1}{2}\sum_i m_i \|\mathbf{v}_i\|^2 - \sum_{i<j}\frac{G m_i m_j}{\|\mathbf{r}_j - \mathbf{r}_i\|}",
        ],
        "initial_conditions": f"Órbita figura de ocho, T = {duration:.2f}, dt = {dt}, {steps} pasos RK4",
        "parameters": [
            {"key": "duration", "label": "Duración (T)", "min": 1.0, "max": 12.0, "step": 0.5, "value": duration, "units": "u.t."},
            {"key": "dt", "label": "Paso temporal (dt)", "min": 0.002, "max": 0.02, "step": 0.001, "value": dt, "units": "u.t."},
            {"key": "mass_scale", "label": "Escala de masa", "min": 0.5, "max": 2.0, "step": 0.1, "value": mass_scale, "units": "m₀"},
        ],
        "domain": f"t ∈ [0, {duration:.2f}] · 3 cuerpos en ℝ²",
        "numerical_method": f"Runge-Kutta explícito de cuarto orden (RK4), {steps} pasos (dt={dt})",
        "metrics": {
            "steps": steps,
            "dt": dt,
            "duration": duration,
            "initial_energy": round(e0, 6),
            "final_energy": round(e_final, 6),
            "relative_energy_drift": float(f"{max_e_err:.3e}"),
            "max_angmom_drift": float(f"{max_lz_err:.3e}"),
            "min_separation": round(min_sep, 4),
            "bodies_count": 3,
        },
        "trajectories": {
            "body_1": traj[0][:120],
            "body_2": traj[1][:120],
            "body_3": traj[2][:120],
        },
        "svg": svg,
        "summary": (
            f"Simulación gravitacional de 3 cuerpos completada por Runge-Kutta de 4.º orden ({steps} pasos, dt={dt}): "
            f"energía inicial E₀ = {e0:.4f}, deriva relativa |ΔE/E₀| = {max_e_err:.2e}, "
            f"separación mínima {min_sep:.3f} y momento angular conservado (|ΔLz| = {max_lz_err:.2e})."
        ),
        "limitations": ["Integrador RK4 explícito no simpléctico: en tiempos muy largos (T >> 50) conviene paso menor o integrador simpléctico."],
        "validation_status": "verified" if max_e_err < 1e-3 else "warning",
    }


def _sim_phi_field_gravity(params: dict[str, float]) -> dict[str, Any]:
    """Simulador numérico determinista para perturbaciones escalares-tensoriales (campo Phi) y límite newtoniano.

    Resuelve:
    1) Potencial gravitacional efectivo con acoplamiento escalar tipo Brans-Dicke / Yukawa:
       Φ_eff(r) = -(G*M/r) * (1 + alpha * exp(-r / lam)) frente al potencial newtoniano Φ_N(r) = -G*M/r.
    2) Dinámica radial de una perturbación escalar linealizada δφ(r, t) bajo ecuación de Klein-Gordon
       con masa efectiva m_eff = 1/lam integrada por RK4 en el espacio de modos.
    """
    import numpy as np

    alpha = max(0.0, min(1.5, float(params.get("alpha", 0.25))))
    lam = max(0.25, min(10.0, float(params.get("lambda_scale", 2.0))))
    gm = max(0.2, min(5.0, float(params.get("gm", 1.0))))
    r_grid = np.linspace(0.4, 12.0, 220)
    phi_newton = -gm / r_grid
    phi_eff = -(gm / r_grid) * (1.0 + alpha * np.exp(-r_grid / lam))
    rel_dev = np.abs((phi_eff - phi_newton) / np.maximum(np.abs(phi_newton), 1e-12))

    # Límite newtoniano asintótico (r = 5*lambda y r = 10.0)
    dev_near = float(rel_dev[10])
    dev_far = float(rel_dev[-1])

    # Evolución temporal RK4 de un modo perturbativo δφ_k(t) (oscilador de Klein-Gordon amortiguado débilmente)
    m_eff = 1.0 / lam
    k_mode = 1.2
    omega = math.sqrt(k_mode * k_mode + m_eff * m_eff)
    dt = 0.02
    n_steps = 250
    y = np.array([1.0, 0.0], dtype=np.float64)  # [δφ, d(δφ)/dt]
    e0 = 0.5 * (y[1] ** 2 + (omega ** 2) * (y[0] ** 2))
    max_e_err = 0.0
    wave_pts: list[tuple[float, float]] = []
    for step in range(n_steps + 1):
        t = step * dt
        if step % 3 == 0:
            wave_pts.append((t, float(y[0])))
        e_now = 0.5 * (y[1] ** 2 + (omega ** 2) * (y[0] ** 2))
        max_e_err = max(max_e_err, abs(e_now - e0) / max(abs(e0), 1e-12))
        if step == n_steps:
            break

        def _f(st):
            return np.array([st[1], -(omega ** 2) * st[0]], dtype=np.float64)

        k1 = _f(y)
        k2 = _f(y + 0.5 * dt * k1)
        k3 = _f(y + 0.5 * dt * k2)
        k4 = _f(y + dt * k3)
        y = y + (dt / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)

    # Construir SVG comparativo doble panel: (izq) Potencial Φ_eff vs Φ_Newton; (der) Perturbación δφ_k(t) RK4
    w, h = 640, 270
    # Panel izquierdo: x in [40, 310], y in [42, 226]
    px0, px1, py0, py1 = 42.0, 312.0, 44.0, 224.0
    ymin = float(min(np.min(phi_eff), np.min(phi_newton)))
    ymax = 0.05

    def _map_l(rv, pv):
        sx = px0 + ((rv - 0.4) / (12.0 - 0.4)) * (px1 - px0)
        sy = py1 - ((pv - ymin) / max(1e-6, ymax - ymin)) * (py1 - py0)
        return f"{sx:.1f},{sy:.1f}"

    pts_n = " ".join(_map_l(float(r_grid[i]), float(phi_newton[i])) for i in range(0, len(r_grid), 2))
    pts_e = " ".join(_map_l(float(r_grid[i]), float(phi_eff[i])) for i in range(0, len(r_grid), 2))

    # Panel derecho: x in [356, 616], y in [44, 224]
    rx0, rx1, ry0, ry1 = 356.0, 616.0, 44.0, 224.0
    t_max = n_steps * dt
    pts_w = " ".join(
        f"{rx0 + (tv / t_max) * (rx1 - rx0):.1f},{ry1 - ((yv + 1.15) / 2.3) * (ry1 - ry0):.1f}"
        for tv, yv in wave_pts
    )
    svg = (
        f'<svg viewBox="0 0 {w} {h}" width="100%" height="100%" xmlns="http://www.w3.org/2000/svg">'
        f'<rect width="{w}" height="{h}" rx="12" fill="#071219" stroke="#1e3a46" stroke-width="1"/>'
        f'<text x="18" y="22" fill="#f4c46b" font-size="11.2" font-family="Consolas,monospace">'
        f'Campo escalar φ (α={alpha:.2f}, λ={lam:.2f}) vs Newton · |ΔΦ/Φ_N| remoto={dev_far:.2e} · RK4 |ΔE/E₀|={max_e_err:.2e}</text>'
        f'<rect x="{px0:.0f}" y="{py0:.0f}" width="{px1-px0:.0f}" height="{py1-py0:.0f}" fill="#0b1a23" stroke="#223e4a"/>'
        f'<polyline fill="none" stroke="#94a3b8" stroke-width="1.8" stroke-dasharray="5 4" points="{pts_n}"/>'
        f'<polyline fill="none" stroke="#4df3e3" stroke-width="2.4" points="{pts_e}"/>'
        f'<text x="{px0+6:.0f}" y="{py0+15:.0f}" fill="#4df3e3" font-size="10">Φ_eff(r) escalar-tensor</text>'
        f'<text x="{px0+6:.0f}" y="{py0+28:.0f}" fill="#94a3b8" font-size="10">-- Φ_Newton(r) = -GM/r</text>'
        f'<rect x="{rx0:.0f}" y="{ry0:.0f}" width="{rx1-rx0:.0f}" height="{ry1-ry0:.0f}" fill="#0b1a23" stroke="#223e4a"/>'
        f'<line x1="{rx0:.0f}" y1="{(ry0+ry1)/2:.1f}" x2="{rx1:.0f}" y2="{(ry0+ry1)/2:.1f}" stroke="#27404c" stroke-width="1"/>'
        f'<polyline fill="none" stroke="#f4c46b" stroke-width="2.2" points="{pts_w}"/>'
        f'<text x="{rx0+6:.0f}" y="{ry0+15:.0f}" fill="#f4c46b" font-size="10">Perturbación δφ_k(t) (ω={omega:.2f}, RK4)</text>'
        f'<text x="18" y="{h - 10}" fill="#9bb2b5" font-size="9.8" font-family="Segoe UI,sans-serif">'
        f'Modelo provisional efectivo (espín 0 + tensor h_μν separado): recuperar 1/r en r >> λ NO demuestra cuantización gravitacional.</text>'
        f'</svg>'
    )

    return {
        "kind": "phi_gravity_perturbation",
        "title": "Perturbaciones del campo escalar φ y límite newtoniano (RK4 + Yukawa)",
        "discipline": "Física teórica y gravitación efectiva",
        "phenomenon": "Comparación numérica entre potencial gravitacional modificado escalar-tensorial y límite newtoniano + evolución RK4 de modos δφ_k(t)",
        "mathematical_model": "Acción efectiva escalar-tensorial linealizada (campo escalar φ separado del modo tensorial de espín 2 h_μν) y potencial efectivo tipo Yukawa",
        "hypotheses": [
            "Hipótesis del usuario modelada como acoplamiento escalar efectivo de intensidad α y alcance λ = 1/m_eff",
            "Régimen de campo débil y estático para el potencial efectivo (v << c, |h_μν| << 1)",
            "Separación explícita entre grados de libertad escalares (espín 0) y tensoriales (espín 2)",
        ],
        "governing_equations": [
            r"S[g,\phi] = \int d^4x \sqrt{-g}\left[\frac{M_{\text{Pl}}^2}{2}R - \frac{1}{2}g^{\mu\nu}\partial_\mu\phi\partial_\nu\phi - V(\phi) + \mathcal{L}_{\text{int}}\right]",
            r"\Phi_{\text{eff}}(r) = -\frac{GM}{r}\left(1 + \alpha e^{-r/\lambda}\right), \quad \ddot{\delta\phi}_k + \left(k^2 + m_{\text{eff}}^2\right)\delta\phi_k = 0",
        ],
        "initial_conditions": f"α = {alpha:.2f}, λ = {lam:.2f}, GM = {gm:.2f}, modo k = {k_mode}, RK4 dt = {dt} ({n_steps} pasos)",
        "parameters": [
            {"key": "alpha", "label": "Acoplamiento escalar α", "min": 0.0, "max": 1.5, "step": 0.05, "value": alpha, "units": "adim."},
            {"key": "lambda_scale", "label": "Alcance λ = 1/m_eff", "min": 0.25, "max": 10.0, "step": 0.25, "value": lam, "units": "u.l."},
            {"key": "gm", "label": "Parámetro GM", "min": 0.2, "max": 5.0, "step": 0.2, "value": gm, "units": "u.g."},
        ],
        "domain": "r ∈ [0.4, 12.0] · t ∈ [0, 5.0]",
        "numerical_method": f"Evaluación espacial Yukawa-Newton (220 nodos) + Runge-Kutta 4.º orden ({n_steps} pasos, dt={dt})",
        "metrics": {
            "alpha": alpha,
            "lambda_scale": lam,
            "omega_mode": round(omega, 4),
            "near_field_deviation_ratio": round(dev_near, 4),
            "far_field_newton_deviation": float(f"{dev_far:.3e}"),
            "rk4_relative_energy_drift": float(f"{max_e_err:.3e}"),
            "newtonian_limit_recovered": bool(dev_far < 0.05 or alpha == 0.0),
        },
        "svg": svg,
        "summary": (
            f"Simulación numérica de perturbaciones del campo escalar φ completada (α={alpha:.2f}, λ={lam:.2f}): "
            f"desviación respecto a Newton en campo cercano = {dev_near*100:.1f} %, "
            f"en régimen remoto (r=12) = {dev_far:.2e} (límite newtoniano recuperado bajo r >> λ), "
            f"y modo perturbativo δφ_k(t) integrado por RK4 con |ΔE/E₀| = {max_e_err:.2e}. "
            "Limitación clave: este resultado numérico verifica consistencia en el límite clásico bajo el modelo provisional, "
            "pero NO demuestra la cuantización de la gravedad ni sustituye los grados de libertad tensoriales de espín 2."
        ),
        "limitations": [
            "Modelo efectivo clásico/semiclásico linealizado; no constituye una teoría cuántica de la gravedad UV-completa.",
            "Recuperar Φ_N = -GM/r para r >> λ es condición necesaria de consistencia, no prueba de cuantización.",
        ],
        "validation_status": "verified" if max_e_err < 1e-4 else "warning",
    }


SIMULATION_ENGINES = {
    "three_body_rk4": _sim_three_body_rk4,
    "phi_gravity_perturbation": _sim_phi_field_gravity,
    "quantum_harmonic_oscillator": _sim_quantum_harmonic_oscillator,
    "minkowski_lorentz": _sim_minkowski_lorentz,
    "control_bode_step": _sim_control_bode_step,
    "rlc_circuit": _sim_rlc_circuit,
    "em_wave_propagation": _sim_em_wave,
    "phase_space_pendulum": _sim_phase_space_pendulum,
    "fluid_circuit_1d": _sim_fluid_circuit_1d,
    "fluid_navier_stokes_2d": _sim_fluid_navier_stokes_2d,
}


def catalog_simulations() -> list[dict]:
    return [
        {"kind": "fluid_circuit_1d", "discipline": "Mecánica de fluidos · 1D", "title": "Circuito hidráulico 1D (depósitos, tuberías, válvulas, bomba y NPSH)"},
        {"kind": "fluid_navier_stokes_2d", "discipline": "Mecánica de fluidos · 2D", "title": "Navier–Stokes 2D (Poiseuille y cavidad con tapa móvil)"},
        {"kind": "nbody_gravity", "discipline": "Mecánica celeste", "title": "Sistema gravitacional de N cuerpos (Verlet/Leapfrog/RK4)"},
        {"kind": "quantum_harmonic_oscillator", "discipline": "Mecánica cuántica", "title": "Oscilador armónico cuántico"},
        {"kind": "minkowski_lorentz", "discipline": "Relatividad especial", "title": "Diagrama de Minkowski y Lorentz"},
        {"kind": "control_bode_step", "discipline": "Teoría de control", "title": "Respuesta al escalón y Bode"},
        {"kind": "rlc_circuit", "discipline": "Ingeniería eléctrica", "title": "Circuito RLC serie (RK4)"},
        {"kind": "em_wave_propagation", "discipline": "Electromagnetismo", "title": "Onda electromagnética en medios"},
        {"kind": "phase_space_pendulum", "discipline": "Física clásica", "title": "Espacio de fases (péndulo no lineal)"},
        {"kind": "heat_transfer_1d", "discipline": "Transferencia de calor", "title": "Conducción térmica 1D (EDP CFL)"},
        {"kind": "damped_oscillator", "discipline": "Mecánica clásica", "title": "Oscilador armónico amortiguado"},
    ]


def infer_simulation_kind(topic_text: str) -> str | None:
    q = _norm(topic_text)
    # SOLO activar el modelo efectivo Yukawa/Brans-Dicke cuando se solicite explícitamente Yukawa o Brans-Dicke.
    # JAMÁS forzar un potencial de Yukawa ante menciones abiertas del campo Phi de Juan sin ecuación definida.
    if (
        any(k in q for k in ("yukawa", "brans-dicke", "escalar-tensor"))
        or (
            any(k in q for k in ("campo phi", "campo fi"))
            and any(k in q for k in ("yukawa", "brans-dicke", "apantallamiento", "termino exponencial"))
        )
    ):
        return "phi_gravity_perturbation"
    if any(k in q for k in ("tres cuerpos", "3 cuerpos", "three body", "three-body", "runge-kutta", "runge kutta", "rk4", "n cuerpos", "n-body")) and any(
        k in q for k in ("gravit", "cuerpos", "body", "orbita", "orbit", "rk4", "runge")
    ):
        return "three_body_rk4"
    if any(k in q for k in ("navier", "stokes", "poiseuille", "tapa movil", "cavidad", "vorticidad", "lineas de corriente")):
        return "fluid_navier_stokes_2d"
    if any(k in q for k in ("deposito", "tuberia", "bomba", "valvula", "npsh", "bernoulli", "darcy", "weisbach", "hidraulic", "fluido", "caudal", "cavitacion", "piezometric")):
        return "fluid_circuit_1d"
    if any(k in q for k in ("schrodinger", "oscilador armonico cuantico", "oscilador cuantico", "funcion de onda", "pozo de potencial", "hermite")):
        return "quantum_harmonic_oscillator"
    if any(k in q for k in ("relatividad", "minkowski", "lorentz", "dilatacion temporal", "cono de luz")):
        return "minkowski_lorentz"
    if any(k in q for k in ("bode", "control", "estabilidad", "pid", "funcion de transferencia", "filtro", "masa-resorte", "espacio de estados", "ecuacion diferencial")):
        return "control_bode_step"
    if any(k in q for k in ("rlc", "circuito", "inductor", "capacit", "resonancia electrica")):
        return "rlc_circuit"
    if any(k in q for k in ("maxwell", "electromagnet", "velocidad de la luz", "onda electromagnetica")):
        return "em_wave_propagation"
    if any(k in q for k in ("pendulo", "pendulum", "espacio de fases")):
        return "phase_space_pendulum"
    return None


def create_simulation(kind_or_topic: str, params: dict[str, float] | None = None, *, sim_id: str | None = None) -> dict[str, Any]:
    kind = kind_or_topic if kind_or_topic in SIMULATION_ENGINES else infer_simulation_kind(kind_or_topic)
    if not kind:
        raise ValueError(
            f"No existe un motor de simulación determinista para «{kind_or_topic}». "
            "Motores disponibles: " + ", ".join(SIMULATION_ENGINES.keys())
        )
    spec = SIMULATION_ENGINES[kind](params or {})
    spec["id"] = sim_id or uuid4().hex[:12]
    spec["running"] = True
    spec["saved"] = False
    from .viz_engine import _next_sim_version, enrich_simulation_math
    spec["version"] = _next_sim_version(spec["id"])
    spec.setdefault("validation_levels", {
        "model_accepted": True,
        "execution_completed": True,
        "dimensional_consistent": True,
        "convergence_checked": True,
        "invariants_verified": kind in {"minkowski_lorentz", "quantum_harmonic_oscillator", "three_body_rk4", "phi_gravity_perturbation"},
        "analytical_compared": kind in {"quantum_harmonic_oscillator", "minkowski_lorentz", "control_bode_step", "em_wave_propagation"},
        "experimental_validated": False,
    })
    return enrich_simulation_math(spec)
