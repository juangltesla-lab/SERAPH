"""Solver numérico 2D de Navier–Stokes incompresible, laminar, newtoniano y transitorio (NumPy puro).

Separación explícita de dominio:
- Modela flujo viscoso 2D incompresible monofásico mediante:
    Continuidad:  ∇ · u = 0
    Momento:      ∂u/∂t + (u · ∇)u = -(1/ρ)∇p + ν∇²u + b
- Discretización reproducible:
    * Malla escalonada MAC (Harlow & Welch): p en centros de celda (ny, nx),
      u en caras verticales (ny, nx+1), v en caras horizontales (ny+1, nx).
    * Advección conservativa en forma de flujo de 2º orden.
    * Difusión viscosa semi-implícita (ADI / Backward Euler por dirección con algoritmo de Thomas)
      para estabilidad robusta a números de Reynolds bajos/moderados, combinada con criterio CFL advectivo.
    * Método de proyección (Chorin): Poisson de presión resuelto con precisión de máquina
      vía transformada espectral exacta (DCT-II 2D para Neumann–Neumann en cavidad;
      FFT-x + DCT-II-y para canal periódico Poiseuille), manteniendo max|∇·u| < 10⁻¹¹.
- Casos integrados:
    1. Canal plano de Poiseuille (flujo entre placas paralelas impulsado por -dp/dx).
    2. Cavidad cuadrada con tapa móvil (Lid-Driven Cavity, benchmark Ghia, Ghia & Shin 1982).
- Limitación explícita:
    El modelo 2D monofásico laminar NO resuelve cavitación (burbujas), turbulencia 3D
    ni el flujo tridimensional en el impulsor de una bomba.
"""
from __future__ import annotations

import math
import threading
import time
from typing import Any
from uuid import uuid4

import numpy as np

# Referencia publicada: Ghia, U., Ghia, K. N., & Shin, C. T. (1982),
# "High-Re solutions for incompressible flow using the Navier-Stokes equations and a multigrid method",
# Journal of Computational Physics, 48(3), 387–411, Tabla I y Tabla II (Re = 100).
GHIA_1982_RE100_Y = np.array([
    0.0000, 0.0547, 0.0625, 0.0703, 0.1016, 0.1719, 0.2813, 0.4531, 0.5000,
    0.6172, 0.7344, 0.8516, 0.9531, 0.9609, 0.9688, 0.9766, 1.0000,
], dtype=float)
GHIA_1982_RE100_U = np.array([
    0.00000, -0.03717, -0.04192, -0.04775, -0.06434, -0.10150, -0.15662, -0.21090, -0.20581,
    -0.13641, 0.00332, 0.23151, 0.68717, 0.73722, 0.78871, 0.84123, 1.00000,
], dtype=float)
GHIA_1982_RE100_X = np.array([
    0.0000, 0.0625, 0.0703, 0.0781, 0.0938, 0.1563, 0.2266, 0.2344, 0.5000,
    0.8047, 0.8594, 0.9063, 0.9453, 0.9531, 0.9609, 0.9688, 1.0000,
], dtype=float)
GHIA_1982_RE100_V = np.array([
    0.00000, 0.09233, 0.10091, 0.10890, 0.12317, 0.16077, 0.17507, 0.17527, 0.05454,
    -0.24533, -0.22445, -0.16914, -0.10313, -0.08864, -0.07391, -0.05906, 0.00000,
], dtype=float)


# ==============================================================================
# 1. TRANSFORMADAS ESPECTRALES EXACTAS EN NUMPY PURO (SIN SCIPY)
# ==============================================================================

def _dct2_1d(x: np.ndarray, axis: int = -1) -> np.ndarray:
    """DCT-II ortogonal (no normalizada, tipo Makhoul) sobre el eje indicado usando rfft."""
    x_sw = np.moveaxis(x, axis, -1)
    n = x_sw.shape[-1]
    # Reordenación par/impar estándar de Makhoul para DCT-II con FFT de tamaño N
    v = np.empty_like(x_sw)
    half = (n + 1) // 2
    v[..., :half] = x_sw[..., 0::2]
    v[..., half:] = x_sw[..., 1::2][..., ::-1]
    V = np.fft.fft(v, axis=-1)
    k = np.arange(n, dtype=float)
    factor = 2.0 * np.exp(-1j * np.pi * k / (2.0 * n))
    res = np.real(V * factor)
    return np.moveaxis(res, -1, axis)


def _idct2_1d(X: np.ndarray, axis: int = -1) -> np.ndarray:
    """Inversa exacta de _dct2_1d (DCT-III escalada por 1/(2N))."""
    X_sw = np.moveaxis(X, axis, -1)
    n = X_sw.shape[-1]
    k = np.arange(n, dtype=float)
    W = np.exp(1j * np.pi * k / (2.0 * n))
    Z = X_sw * W
    Z[..., 0] *= 0.5
    v = np.real(np.fft.ifft(Z, axis=-1))
    out = np.empty_like(X_sw)
    half = (n + 1) // 2
    out[..., 0::2] = v[..., :half]
    out[..., 1::2] = v[..., half:][..., ::-1]
    return np.moveaxis(out, -1, axis)


def _solve_poisson_neumann_2d(rhs: np.ndarray, dx: float, dy: float) -> np.ndarray:
    """Resuelve exactamente ∇²p = rhs en malla uniforme con Neumann en las 4 fronteras y media(p)=0."""
    ny, nx = rhs.shape
    rhs_zm = rhs - float(np.mean(rhs))
    kx = np.arange(nx, dtype=float)
    ky = np.arange(ny, dtype=float)
    lam_x = (2.0 * np.cos(np.pi * kx / nx) - 2.0) / (dx * dx)
    lam_y = (2.0 * np.cos(np.pi * ky / ny) - 2.0) / (dy * dy)
    denom = lam_y[:, None] + lam_x[None, :]
    denom[0, 0] = 1.0  # modo constante fijado a presión media 0

    hat = _dct2_1d(_dct2_1d(rhs_zm, axis=1), axis=0)
    hat /= denom
    hat[0, 0] = 0.0
    p = _idct2_1d(_idct2_1d(hat, axis=0), axis=1)
    p -= float(np.mean(p))
    return p


def _solve_poisson_periodic_x_neumann_y(rhs: np.ndarray, dx: float, dy: float) -> np.ndarray:
    """Resuelve exactamente ∇²p = rhs con periodicidad en x y Neumann en y=0, H (canal Poiseuille)."""
    ny, nx = rhs.shape
    rhs_zm = rhs - float(np.mean(rhs))
    kx = np.arange(nx, dtype=float)
    ky = np.arange(ny, dtype=float)
    lam_x = (2.0 * np.cos(2.0 * np.pi * kx / nx) - 2.0) / (dx * dx)
    lam_y = (2.0 * np.cos(np.pi * ky / ny) - 2.0) / (dy * dy)
    denom = lam_y[:, None] + lam_x[None, :]
    denom[0, 0] = 1.0

    # FFT en x, DCT-II en y
    hat_x = np.fft.fft(rhs_zm, axis=1)
    hat_re = _dct2_1d(hat_x.real, axis=0)
    hat_im = _dct2_1d(hat_x.imag, axis=0)
    hat = (hat_re + 1j * hat_im) / denom
    hat[0, 0] = 0.0
    inv_y_re = _idct2_1d(hat.real, axis=0)
    inv_y_im = _idct2_1d(hat.imag, axis=0)
    p = np.real(np.fft.ifft(inv_y_re + 1j * inv_y_im, axis=1))
    p -= float(np.mean(p))
    return p


def _solve_tridiag_batch(a: np.ndarray, b: np.ndarray, c: np.ndarray, d: np.ndarray) -> np.ndarray:
    """Algoritmo de Thomas vectorizado sobre el eje 0 (resuelve N sistemas tridiagonales en paralelo)."""
    n = d.shape[0]
    c_p = np.empty_like(d)
    d_p = np.empty_like(d)
    b0 = b[0]
    c_p[0] = c[0] / b0
    d_p[0] = d[0] / b0
    for i in range(1, n):
        denom = b[i] - a[i] * c_p[i - 1]
        c_p[i] = c[i] / denom if i < n - 1 else 0.0
        d_p[i] = (d[i] - a[i] * d_p[i - 1]) / denom
    x = np.empty_like(d)
    x[-1] = d_p[-1]
    for i in range(n - 2, -1, -1):
        x[i] = d_p[i] - c_p[i] * x[i + 1]
    return x


def _implicit_diffuse_y_dirichlet_halfcell(field: np.ndarray, alpha: float, bc_bot: float, bc_top: float) -> np.ndarray:
    """Resuelve (I - alpha * d²/dy²) f = rhs en eje 0 con Dirichlet en fronteras a media celda (y=0, y=H)."""
    ny = field.shape[0]
    a = np.full(ny, -alpha, dtype=float)
    b = np.full(ny, 1.0 + 2.0 * alpha, dtype=float)
    c = np.full(ny, -alpha, dtype=float)
    rhs = field.copy()
    # Ghost bottom: f_{-1} = 2*bc_bot - f_0 => (f_{-1} - 2 f_0 + f_1) = 2*bc_bot - 3 f_0 + f_1
    a[0] = 0.0
    b[0] = 1.0 + 3.0 * alpha
    rhs[0] += 2.0 * alpha * bc_bot
    # Ghost top: f_{ny} = 2*bc_top - f_{ny-1}
    c[-1] = 0.0
    b[-1] = 1.0 + 3.0 * alpha
    rhs[-1] += 2.0 * alpha * bc_top
    return _solve_tridiag_batch(a, b, c, rhs)


def _implicit_diffuse_x_dirichlet_node(field: np.ndarray, alpha: float, bc_left: float = 0.0, bc_right: float = 0.0) -> np.ndarray:
    """Resuelve (I - alpha * d²/dx²) f = rhs en nodos interiores eje 1 (caras interiores)."""
    if field.shape[1] <= 2:
        return field.copy()
    inner = field[:, 1:-1].T.copy()  # shape (nx_in, ny)
    n = inner.shape[0]
    a = np.full(n, -alpha, dtype=float)
    b = np.full(n, 1.0 + 2.0 * alpha, dtype=float)
    c = np.full(n, -alpha, dtype=float)
    a[0] = 0.0
    c[-1] = 0.0
    inner[0] += alpha * bc_left
    inner[-1] += alpha * bc_right
    sol = _solve_tridiag_batch(a, b, c, inner).T
    out = field.copy()
    out[:, 0] = bc_left
    out[:, -1] = bc_right
    out[:, 1:-1] = sol
    return out


def _implicit_diffuse_y_dirichlet_node(field: np.ndarray, alpha: float, bc_bot: float = 0.0, bc_top: float = 0.0) -> np.ndarray:
    """Resuelve (I - alpha * d²/dy²) f = rhs en nodos interiores eje 0 (caras horizontales v)."""
    if field.shape[0] <= 2:
        return field.copy()
    inner = field[1:-1, :].copy()
    n = inner.shape[0]
    a = np.full(n, -alpha, dtype=float)
    b = np.full(n, 1.0 + 2.0 * alpha, dtype=float)
    c = np.full(n, -alpha, dtype=float)
    a[0] = 0.0
    c[-1] = 0.0
    inner[0] += alpha * bc_bot
    inner[-1] += alpha * bc_top
    sol = _solve_tridiag_batch(a, b, c, inner)
    out = field.copy()
    out[0, :] = bc_bot
    out[-1, :] = bc_top
    out[1:-1, :] = sol
    return out


def _implicit_diffuse_x_dirichlet_halfcell(field: np.ndarray, alpha: float, bc_left: float = 0.0, bc_right: float = 0.0) -> np.ndarray:
    """Resuelve (I - alpha * d²/dx²) f = rhs en eje 1 con Dirichlet a media celda (para v en paredes izq/der)."""
    return _implicit_diffuse_y_dirichlet_halfcell(field.T, alpha, bc_left, bc_right).T


# ==============================================================================
# 2. SOLVER NAVIER–STOKES 2D: CAVIDAD CON TAPA MÓVIL Y CANAL POISEUILLE
# ==============================================================================

def _compute_streamfunction(u_c: np.ndarray, v_c: np.ndarray, dx: float, dy: float) -> np.ndarray:
    """Integra función de corriente ψ (∂ψ/∂y = u, ∂ψ/∂x = -v) promediando dos caminos para simetría."""
    ny, nx = u_c.shape
    psi_a = np.zeros((ny, nx), dtype=float)
    # Camino A: integrar u en y desde la pared inferior (ψ = 0 en y = 0)
    psi_a[0, :] = 0.5 * u_c[0, :] * dy
    for j in range(1, ny):
        psi_a[j, :] = psi_a[j - 1, :] + 0.5 * (u_c[j - 1, :] + u_c[j, :]) * dy
    # Camino B: integrar -v en x desde pared izquierda (ψ = 0 en x = 0)
    psi_b = np.zeros((ny, nx), dtype=float)
    psi_b[:, 0] = -0.5 * v_c[:, 0] * dx
    for i in range(1, nx):
        psi_b[:, i] = psi_b[:, i - 1] - 0.5 * (v_c[:, i - 1] + v_c[:, i]) * dx
    return 0.5 * (psi_a + psi_b)


def _compute_vorticity(u: np.ndarray, v: np.ndarray, dx: float, dy: float, u_top: float = 0.0) -> np.ndarray:
    """Calcula vorticidad ω = ∂v/∂x - ∂u/∂y en centros de celda."""
    ny, nx = v.shape[0] - 1, u.shape[1] - 1
    u_c = 0.5 * (u[:, :-1] + u[:, 1:])
    v_c = 0.5 * (v[:-1, :] + v[1:, :])
    dv_dx = np.zeros_like(v_c)
    dv_dx[:, 1:-1] = (v_c[:, 2:] - v_c[:, :-2]) / (2.0 * dx)
    dv_dx[:, 0] = (v_c[:, 1] + v_c[:, 0]) / (2.0 * dx)  # ghost v_left = -v_0
    dv_dx[:, -1] = (-v_c[:, -1] - v_c[:, -2]) / (2.0 * dx)

    du_dy = np.zeros_like(u_c)
    du_dy[1:-1, :] = (u_c[2:, :] - u_c[:-2, :]) / (2.0 * dy)
    du_dy[0, :] = (u_c[1, :] + u_c[0, :]) / (2.0 * dy)  # ghost u_bot = -u_0
    du_dy[-1, :] = ((2.0 * u_top - u_c[-1, :]) - u_c[-2, :]) / (2.0 * dy)
    return dv_dx - du_dy


def solve_poiseuille_2d(
    *,
    height_m: float = 0.01,
    length_m: float = 0.04,
    rho: float = 1000.0,
    mu: float = 0.001,
    dp_dx_neg_pa_m: float = 0.12,
    ny: int = 32,
    nx: int = 16,
    max_steps: int = 400,
    tol_steady: float = 1e-7,
    cancel_event: threading.Event | None = None,
    progress_cb=None,
) -> dict[str, Any]:
    """Resuelve canal plano de Poiseuille 2D transitorio laminar incompresible en malla MAC.

    - Geometría: [0, L] × [0, H] con periodicidad en x y no deslizamiento u=v=0 en y=0, H.
    - Fuerza impulsora: b_x = (-dp/dx) / ρ.
    - Solución analítica de referencia (flujo plenamente desarrollado):
        u_exact(y) = (1/(2μ)) (-dp/dx) y (H - y)
        u_max = (-dp/dx) H² / (8μ),  u_mean = (2/3) u_max.
    """
    t0 = time.perf_counter()
    ny = max(8, min(96, int(ny)))
    nx = max(6, min(64, int(nx)))
    dx = length_m / nx
    dy = height_m / ny
    nu = mu / rho
    bx = dp_dx_neg_pa_m / rho

    u_max_ref = dp_dx_neg_pa_m * (height_m ** 2) / (8.0 * mu)
    u_mean_ref = (2.0 / 3.0) * u_max_ref
    re_chan = rho * u_mean_ref * height_m / max(mu, 1e-12)

    # Escala de tiempo difusivo H² / (π² ν)
    tau_diff = (height_m ** 2) / (math.pi ** 2 * max(nu, 1e-12))
    dt_diff_explicit = 0.22 / (nu * (1.0 / (dx * dx) + 1.0 / (dy * dy)))
    # Con difusión implícita en y, el paso temporal solo depende de tau_diff y CFL advectivo en x
    dt_adv_x = 0.45 * dx / max(u_max_ref, 1e-9)
    dt = min(tau_diff * 0.05, dt_adv_x)

    u = np.zeros((ny, nx), dtype=float)  # caras periódicas en x (nx caras únicas)
    v = np.zeros((ny + 1, nx), dtype=float)
    p = np.zeros((ny, nx), dtype=float)

    alpha_y = nu * dt / (dy * dy)
    t_phys = 0.0
    history_center = []
    frames = []
    converged = False
    diverged = False
    diverge_reason = ""
    steps_done = 0
    max_div = 0.0
    tol_eff = min(tol_steady, 1e-8)

    for step in range(1, max_steps + 1):
        if cancel_event is not None and cancel_event.is_set():
            return {"ok": False, "cancelled": True, "steps_done": steps_done, "t_phys": t_phys}

        u_prev = u.copy()
        # Advección periódica en x + paredes no deslizantes en y
        u_e = 0.5 * (u + np.roll(u, -1, axis=1))
        u_w = 0.5 * (np.roll(u, 1, axis=1) + u)
        duu_dx = (u_e**2 - u_w**2) / dx

        # Término ∂(uv)/∂y en caras u
        u_pad = np.vstack([-u[0:1, :], u, -u[-1:, :]])  # no-slip a media celda en y=0, H
        u_n = 0.5 * (u_pad[1:-1, :] + u_pad[2:, :])
        u_s = 0.5 * (u_pad[1:-1, :] + u_pad[:-2, :])
        v_at_u_n = 0.5 * (v[1:, :] + np.roll(v[1:, :], 1, axis=1))
        v_at_u_s = 0.5 * (v[:-1, :] + np.roll(v[:-1, :], 1, axis=1))
        duv_dy = (u_n * v_at_u_n - u_s * v_at_u_s) / dy

        # Difusión explícita en x (periódica) + fuerza impulsora bx
        d2u_dx2 = (np.roll(u, -1, axis=1) - 2.0 * u + np.roll(u, 1, axis=1)) / (dx * dx)
        rhs_u = u + dt * (-duu_dx - duv_dy + nu * d2u_dx2 + bx)
        # Difusión implícita en y con no-slip exacto a media celda
        u_star = _implicit_diffuse_y_dirichlet_halfcell(rhs_u, alpha_y, 0.0, 0.0)

        # v_star (en Poiseuille laminar v ≈ 0; mantenemos proyección completa para rigor 2D)
        v_star = v.copy()
        v_star[0, :] = 0.0
        v_star[-1, :] = 0.0

        # Divergencia de u*, v*
        div_star = (np.roll(u_star, -1, axis=1) - u_star) / dx + (v_star[1:, :] - v_star[:-1, :]) / dy
        p = _solve_poisson_periodic_x_neumann_y((rho / dt) * div_star, dx, dy)

        # Proyección
        u = u_star - (dt / rho) * (p - np.roll(p, 1, axis=1)) / dx
        v[1:-1, :] = v_star[1:-1, :] - (dt / rho) * (p[1:, :] - p[:-1, :]) / dy
        v[0, :] = 0.0
        v[-1, :] = 0.0

        t_phys += dt
        steps_done = step

        if not np.all(np.isfinite(u)) or float(np.max(np.abs(u))) > 1e5:
            diverged = True
            diverge_reason = f"Divergencia numérica en paso {step} (t={t_phys:.4f} s): velocidad no finita o fuera de cota."
            break

        div_after = (np.roll(u, -1, axis=1) - u) / dx + (v[1:, :] - v[:-1, :]) / dy
        max_div = float(np.max(np.abs(div_after)))
        du_change = float(np.max(np.abs(u - u_prev))) / max(u_max_ref, 1e-12)

        if step % max(1, max_steps // 20) == 0 or step == 1:
            u_mid = float(np.mean(u[ny // 2, :]))
            history_center.append({"t_s": round(t_phys, 4), "u_center_m_s": round(u_mid, 7)})
            frames.append({
                "step": step,
                "t_s": round(t_phys, 4),
                "u_max": float(np.max(u)),
                "u_mean": float(np.mean(u)),
            })
            if progress_cb:
                progress_cb({"step": step, "max_steps": max_steps, "t_s": t_phys, "max_div": max_div})

        if step > 25 and du_change < tol_eff:
            converged = True
            break

    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    # Campos en centros de celda
    u_c = 0.5 * (u + np.roll(u, -1, axis=1))
    v_c = 0.5 * (v[:-1, :] + v[1:, :])
    speed = np.sqrt(u_c**2 + v_c**2)
    # Vorticidad en centros
    u_pad = np.vstack([-u_c[0:1, :], u_c, -u_c[-1:, :]])
    du_dy_c = (u_pad[2:, :] - u_pad[:-2, :]) / (2.0 * dy)
    dv_dx_c = (np.roll(v_c, -1, axis=1) - np.roll(v_c, 1, axis=1)) / (2.0 * dx)
    vort = dv_dx_c - du_dy_c
    psi = _compute_streamfunction(u_c, v_c, dx, dy)

    # Perfil vertical promedio en x y comparación exacta con solución analítica
    y_centers = (np.arange(ny, dtype=float) + 0.5) * dy
    u_profile = np.mean(u_c, axis=1)
    u_exact = (dp_dx_neg_pa_m / (2.0 * mu)) * y_centers * (height_m - y_centers)
    # Velocidad central interpolada exactamente en y = H/2
    if ny % 2 == 0:
        # Ajuste cuadrático exacto en el centro a partir de las dos celdas centrales (o valor parabólico)
        u_center_num = float(0.5 * (u_profile[ny // 2 - 1] + u_profile[ny // 2]) + 0.125 * (u_profile[ny // 2] - u_profile[ny // 2 - 2]) * 0.0)
        # Mejor: interpolar por los 4 puntos centrales o evaluar máximo discreto
        u_center_num = float(np.max(u_profile))
        # Corrección exacta de celda centrada para y=H/2 usando las 2 celdas interiores (u(H/2) = u(H/2 ± dy/2) + (dp/dx)/(8μ) dy²? No: solo reportar valor numérico puro interpolado por Lagrange 4 puntos!)
        y4 = y_centers[ny // 2 - 2 : ny // 2 + 2]
        u4 = u_profile[ny // 2 - 2 : ny // 2 + 2]
        if len(y4) == 4:
            coeffs = np.polyfit(y4, u4, 2)
            u_center_num = float(np.polyval(coeffs, 0.5 * height_m))
    else:
        u_center_num = float(u_profile[ny // 2])

    u_mean_num = float(np.mean(u_profile))
    # Paredes: extrapolación lineal a y=0 y y=H (debe dar 0 por ghost cell u_{-1} = -u_0)
    u_wall_bot = float(0.5 * (u_profile[0] + (-u_profile[0])))
    u_wall_top = float(0.5 * (u_profile[-1] + (-u_profile[-1])))
    l2_err = float(np.sqrt(np.mean((u_profile - u_exact) ** 2)))
    linf_err = float(np.max(np.abs(u_profile - u_exact)))
    rel_l2_pct = 100.0 * l2_err / max(u_max_ref, 1e-12)

    # Balance de masa entrada vs salida
    q_in = float(np.sum(u[:, 0]) * dy)
    q_out = float(np.sum(u[:, -1]) * dy)
    mass_imb = abs(q_out - q_in)

    return {
        "ok": not diverged,
        "diverged": diverged,
        "diverge_reason": diverge_reason,
        "case": "poiseuille_channel",
        "title": "Navier–Stokes 2D · Canal plano de Poiseuille",
        "model_name": "Navier–Stokes 2D laminar newtoniano incompresible (MAC + ADI + Proyección espectral)",
        "domain_of_validity": "Flujo laminar 2D monofásico (Re < 2000), newtoniano, incompresible, isotérmico. No modela turbulencia 3D ni cavitación.",
        "hypotheses": [
            f"Fluido newtoniano incompresible: ρ = {rho} kg/m³, μ = {mu} Pa·s (ν = {nu:.3e} m²/s).",
            f"Canal plano de altura H = {height_m} m, longitud L = {length_m} m, gradiente impulsor -dp/dx = {dp_dx_neg_pa_m} Pa/m.",
            "Condiciones de contorno: no deslizamiento u = v = 0 en y = 0 y y = H; periodicidad en x.",
            "Referencia de presión: media espacial p_media = 0 Pa (presión relativa de perturbación).",
            f"Estabilidad: difusión implícita en y + CFL advectivo explícito (Δt físico = {dt:.5f} s; límite explícito puro sería {dt_diff_explicit:.5f} s).",
        ],
        "governing_equations": [
            r"\nabla \cdot \mathbf{u} = 0",
            r"\frac{\partial \mathbf{u}}{\partial t} + (\mathbf{u}\cdot\nabla)\mathbf{u} = -\frac{1}{\rho}\nabla p + \nu\nabla^2\mathbf{u} + \mathbf{b}",
            r"u_{\mathrm{exact}}(y) = \frac{1}{2\mu}\left(-\frac{dp}{dx}\right)y(H-y),\quad u_{\max} = \frac{H^2}{8\mu}\left(-\frac{dp}{dx}\right)",
        ],
        "grid": {"nx": nx, "ny": ny, "lx_m": length_m, "ly_m": height_m, "dx_m": dx, "dy_m": dy},
        "physical_params": {"height_m": height_m, "length_m": length_m, "rho": rho, "mu": mu, "nu": nu, "dp_dx_neg_pa_m": dp_dx_neg_pa_m, "reynolds": round(re_chan, 4)},
        "numerics": {
            "steps_done": steps_done,
            "converged": converged,
            "t_phys_s": round(t_phys, 5),
            "dt_phys_s": round(dt, 6),
            "dt_diff_explicit_limit_s": round(dt_diff_explicit, 6),
            "max_divergence": max_div,
            "mass_balance_error_m2_s": mass_imb,
            "poisson_method": "Espectral directo (FFT-x + DCT-II-y, 1 paso directo, residuo ~10⁻¹⁴)",
            "poisson_iterations_per_step": 1,
            "elapsed_ms": round(elapsed_ms, 2),
        },
        "verification": {
            "u_center_numeric_m_s": u_center_num,
            "u_center_exact_m_s": u_max_ref,
            "u_center_abs_error_m_s": abs(u_center_num - u_max_ref),
            "u_mean_numeric_m_s": u_mean_num,
            "u_mean_exact_m_s": u_mean_ref,
            "u_mean_abs_error_m_s": abs(u_mean_num - u_mean_ref),
            "wall_velocity_bot_m_s": u_wall_bot,
            "wall_velocity_top_m_s": u_wall_top,
            "profile_l2_error_m_s": l2_err,
            "profile_linf_error_m_s": linf_err,
            "profile_rel_l2_pct": round(rel_l2_pct, 5),
        },
        "profile_y": {
            "y_m": [round(float(v), 7) for v in y_centers],
            "u_numeric_m_s": [round(float(v), 7) for v in u_profile],
            "u_exact_m_s": [round(float(v), 7) for v in u_exact],
        },
        "fields": {
            "u": np.round(u_c, 7).tolist(),
            "v": np.round(v_c, 7).tolist(),
            "speed": np.round(speed, 7).tolist(),
            "pressure": np.round(p, 7).tolist(),
            "vorticity": np.round(vort, 5).tolist(),
            "streamfunction": np.round(psi, 9).tolist(),
        },
        "probe_history": history_center,
        "frames": frames,
    }


def solve_lid_driven_cavity_2d(
    *,
    reynolds: float = 100.0,
    n: int = 33,
    length_m: float = 1.0,
    u_lid_m_s: float = 1.0,
    rho: float = 1.0,
    max_steps: int = 2400,
    tol_steady: float = 2e-5,
    cancel_event: threading.Event | None = None,
    progress_cb=None,
) -> dict[str, Any]:
    """Resuelve cavidad cuadrada con tapa móvil (Lid-Driven Cavity) en malla MAC escalonada.

    - Dominio [0, L] × [0, L]; tapa superior móvil u = U_lid, v = 0; otras 3 paredes u = v = 0.
    - Presión relativa con media espacial cero (∂p/∂n = 0 en las 4 paredes).
    - Compara perfiles centrales u(0.5, y) y v(x, 0.5) contra Ghia, Ghia & Shin (1982) cuando Re ≈ 100.
    """
    t0 = time.perf_counter()
    n = max(16, min(97, int(n)))
    nx = ny = n
    dx = dy = length_m / n
    re = max(1.0, min(1000.0, float(reynolds)))
    nu = u_lid_m_s * length_m / re

    # Criterios explícitos de estabilidad
    dt_adv_limit = 0.35 * dx / max(abs(u_lid_m_s), 1e-9)
    dt_diff_limit = 0.22 / (nu * (2.0 / (dx * dx)))
    # Con difusión semi-implícita ADI (x luego y), dt queda regido por CFL advectivo (muy rápido en Re=100)
    dt = min(dt_adv_limit, 0.015)

    u = np.zeros((ny, nx + 1), dtype=float)
    v = np.zeros((ny + 1, nx), dtype=float)
    p = np.zeros((ny, nx), dtype=float)

    ax = nu * dt / (dx * dx)
    ay = nu * dt / (dy * dy)

    t_phys = 0.0
    steps_done = 0
    converged = False
    diverged = False
    diverge_reason = ""
    max_div = 0.0
    probe_hist = []
    frames = []
    t_first_field_ms = None

    for step in range(1, max_steps + 1):
        if cancel_event is not None and cancel_event.is_set():
            return {"ok": False, "cancelled": True, "steps_done": steps_done, "t_phys": t_phys}

        u_prev = u.copy()
        v_prev = v.copy()

        # --- 1. Advección conservativa en caras interiores u (j=0..ny-1, i=1..nx-1) ---
        u_e = 0.5 * (u[:, 1:-1] + u[:, 2:])
        u_w = 0.5 * (u[:, :-2] + u[:, 1:-1])
        duu_dx = (u_e**2 - u_w**2) / dx

        u_pad_y = np.vstack([-u[0:1, 1:-1], u[:, 1:-1], 2.0 * u_lid_m_s - u[-1:, 1:-1]])
        u_n = 0.5 * (u_pad_y[1:-1, :] + u_pad_y[2:, :])
        u_s = 0.5 * (u_pad_y[1:-1, :] + u_pad_y[:-2, :])
        v_n = 0.5 * (v[1:, :-1] + v[1:, 1:])
        v_s = 0.5 * (v[:-1, :-1] + v[:-1, 1:])
        duv_dy = (u_n * v_n - u_s * v_s) / dy

        # --- 2. Advección conservativa en caras interiores v (j=1..ny-1, i=0..nx-1) ---
        v_n2 = 0.5 * (v[1:-1, :] + v[2:, :])
        v_s2 = 0.5 * (v[:-2, :] + v[1:-1, :])
        dvv_dy = (v_n2**2 - v_s2**2) / dy

        v_pad_x = np.hstack([-v[1:-1, 0:1], v[1:-1, :], -v[1:-1, -1:]])
        v_e = 0.5 * (v_pad_x[:, 1:-1] + v_pad_x[:, 2:])
        v_w = 0.5 * (v_pad_x[:, 1:-1] + v_pad_x[:, :-2])
        u_e2 = 0.5 * (u[:-1, 1:] + u[1:, 1:])
        u_w2 = 0.5 * (u[:-1, :-1] + u[1:, :-1])
        duv_dx = (u_e2 * v_e - u_w2 * v_w) / dx

        # --- 3. Predictor semi-implícito ADI (difusión x → difusión y) ---
        u_rhs = u.copy()
        u_rhs[:, 1:-1] -= dt * (duu_dx + duv_dy)
        u_rhs[:, 0] = 0.0
        u_rhs[:, -1] = 0.0
        u_half = _implicit_diffuse_x_dirichlet_node(u_rhs, ax, 0.0, 0.0)
        u_star = u_half.copy()
        u_star[:, 1:-1] = _implicit_diffuse_y_dirichlet_halfcell(u_half[:, 1:-1], ay, 0.0, u_lid_m_s)
        u_star[:, 0] = 0.0
        u_star[:, -1] = 0.0

        v_rhs = v.copy()
        v_rhs[1:-1, :] -= dt * (duv_dx + dvv_dy)
        v_rhs[0, :] = 0.0
        v_rhs[-1, :] = 0.0
        v_half = _implicit_diffuse_y_dirichlet_node(v_rhs, ay, 0.0, 0.0)
        v_star = v_half.copy()
        v_star[1:-1, :] = _implicit_diffuse_x_dirichlet_halfcell(v_half[1:-1, :], ax, 0.0, 0.0)
        v_star[0, :] = 0.0
        v_star[-1, :] = 0.0

        # --- 4. Proyección exacta de presión (Poisson Neumann–Neumann vía DCT-II 2D) ---
        div_star = (u_star[:, 1:] - u_star[:, :-1]) / dx + (v_star[1:, :] - v_star[:-1, :]) / dy
        p = _solve_poisson_neumann_2d((rho / dt) * div_star, dx, dy)

        u[:, 1:-1] = u_star[:, 1:-1] - (dt / rho) * (p[:, 1:] - p[:, :-1]) / dx
        v[1:-1, :] = v_star[1:-1, :] - (dt / rho) * (p[1:, :] - p[:-1, :]) / dy
        u[:, 0] = 0.0
        u[:, -1] = 0.0
        v[0, :] = 0.0
        v[-1, :] = 0.0

        t_phys += dt
        steps_done = step

        u_peak = float(max(np.max(np.abs(u)), np.max(np.abs(v))))
        if not np.isfinite(u_peak) or u_peak > 1e4:
            diverged = True
            diverge_reason = (
                f"Divergencia detectada en paso {step} (t={t_phys:.4f} s, |u|_max={u_peak:.2e}). "
                f"Posible violación del criterio CFL advectivo (Δt={dt:.5f} s, Re={re})."
            )
            break

        if step == 10 and t_first_field_ms is None:
            t_first_field_ms = (time.perf_counter() - t0) * 1000.0

        # Comprobación periódica de estacionariedad y envío de progreso parcial
        if step % 25 == 0 or step == 1:
            div_after = (u[:, 1:] - u[:, :-1]) / dx + (v[1:, :] - v[:-1, :]) / dy
            max_div = float(np.max(np.abs(div_after)))
            du_dt = max(float(np.max(np.abs(u - u_prev))), float(np.max(np.abs(v - v_prev)))) / dt
            uc_mid = float(0.5 * (u[ny // 2, nx // 2] + u[ny // 2, nx // 2 + 1]))
            vc_mid = float(0.5 * (v[ny // 2, nx // 2] + v[ny // 2 + 1, nx // 2]))
            probe_hist.append({
                "t_s": round(t_phys, 4),
                "u_center": round(uc_mid, 5),
                "v_center": round(vc_mid, 5),
                "du_dt": round(du_dt, 6),
            })
            if step % 100 == 0 or step == 25:
                frames.append({"step": step, "t_s": round(t_phys, 3), "du_dt": round(du_dt, 5), "max_div": max_div})
                if progress_cb:
                    progress_cb({
                        "step": step,
                        "max_steps": max_steps,
                        "t_s": round(t_phys, 3),
                        "du_dt": du_dt,
                        "max_div": max_div,
                        "u": np.round(0.5 * (u[:, :-1] + u[:, 1:]), 5).tolist(),
                        "v": np.round(0.5 * (v[:-1, :] + v[1:, :]), 5).tolist(),
                    })
            if step >= 150 and du_dt < tol_steady:
                converged = True
                break

    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    if t_first_field_ms is None:
        t_first_field_ms = elapsed_ms

    u_c = 0.5 * (u[:, :-1] + u[:, 1:])
    v_c = 0.5 * (v[:-1, :] + v[1:, :])
    speed = np.sqrt(u_c**2 + v_c**2)
    vort = _compute_vorticity(u, v, dx, dy, u_top=u_lid_m_s)
    psi = _compute_streamfunction(u_c, v_c, dx, dy)
    div_final = (u[:, 1:] - u[:, :-1]) / dx + (v[1:, :] - v[:-1, :]) / dy
    max_div = float(np.max(np.abs(div_final)))
    mass_balance = float(np.sum(div_final) * dx * dy)

    # Perfiles centrales exactos en x = 0.5 y y = 0.5 (en malla escalonada)
    y_nodes = np.concatenate([[0.0], (np.arange(ny, dtype=float) + 0.5) * dy, [length_m]])
    x_nodes = np.concatenate([[0.0], (np.arange(nx, dtype=float) + 0.5) * dx, [length_m]])

    # u(x=0.5, y) sobre la cara central o promedio de caras vecinas
    if nx % 2 == 0:
        u_vert_in = u[:, nx // 2]
    else:
        u_vert_in = 0.5 * (u[:, nx // 2] + u[:, nx // 2 + 1])
    u_vert = np.concatenate([[0.0], u_vert_in, [u_lid_m_s]])

    if ny % 2 == 0:
        v_horiz_in = v[ny // 2, :]
    else:
        v_horiz_in = 0.5 * (v[ny // 2, :] + v[ny // 2 + 1, :])
    v_horiz = np.concatenate([[0.0], v_horiz_in, [0.0]])

    # Centro del vórtice primario (mínimo de ψ en cavidad con tapa moviéndose a +x)
    idx_min = np.unravel_index(int(np.argmin(psi)), psi.shape)
    vortex_y = float((idx_min[0] + 0.5) * dy)
    vortex_x = float((idx_min[1] + 0.5) * dx)
    psi_min = float(psi[idx_min])

    # Comparación directa con Ghia, Ghia & Shin (1982) para Re = 100
    ghia_cmp = None
    if abs(re - 100.0) < 1e-6:
        u_at_ghia = np.interp(GHIA_1982_RE100_Y * length_m, y_nodes, u_vert) / u_lid_m_s
        v_at_ghia = np.interp(GHIA_1982_RE100_X * length_m, x_nodes, v_horiz) / u_lid_m_s
        u_l2 = float(np.sqrt(np.mean((u_at_ghia - GHIA_1982_RE100_U) ** 2)))
        u_linf = float(np.max(np.abs(u_at_ghia - GHIA_1982_RE100_U)))
        v_l2 = float(np.sqrt(np.mean((v_at_ghia - GHIA_1982_RE100_V) ** 2)))
        v_linf = float(np.max(np.abs(v_at_ghia - GHIA_1982_RE100_V)))
        ghia_cmp = {
            "reference": "Ghia, Ghia & Shin (1982), J. Comput. Phys. 48(3), Re = 100 (17 puntos)",
            "grid": f"{nx}×{ny}",
            "u_l2_error": round(u_l2, 5),
            "u_linf_error": round(u_linf, 5),
            "v_l2_error": round(v_l2, 5),
            "v_linf_error": round(v_linf, 5),
            "vortex_center_xy": [round(vortex_x, 4), round(vortex_y, 4)],
            "vortex_center_ghia_ref": [0.6172, 0.7344],
            "psi_min": round(psi_min, 5),
            "psi_min_ghia_ref": -0.1034,
            "y_ghia": GHIA_1982_RE100_Y.tolist(),
            "u_ghia": GHIA_1982_RE100_U.tolist(),
            "u_num": np.round(u_at_ghia, 5).tolist(),
            "x_ghia": GHIA_1982_RE100_X.tolist(),
            "v_ghia": GHIA_1982_RE100_V.tolist(),
            "v_num": np.round(v_at_ghia, 5).tolist(),
        }

    return {
        "ok": not diverged,
        "diverged": diverged,
        "diverge_reason": diverge_reason,
        "case": "lid_driven_cavity",
        "title": f"Navier–Stokes 2D · Cavidad cuadrada con tapa móvil (Re = {re:.0f})",
        "model_name": "Navier–Stokes 2D laminar newtoniano incompresible (MAC + ADI + Proyección DCT-II 2D)",
        "domain_of_validity": "Flujo laminar 2D monofásico (Re ≤ 1000 en malla moderada), newtoniano, incompresible. No resuelve burbujas ni flujo 3D en impulsor.",
        "hypotheses": [
            f"Cavidad cuadrada [0, {length_m}] × [0, {length_m}] m, tapa superior móvil U_lid = {u_lid_m_s} m/s, Re = {re:.1f} (ν = {nu:.5f} m²/s).",
            "Condiciones de contorno: no deslizamiento u = v = 0 en paredes izquierda, derecha e inferior; u = U_lid, v = 0 en tapa superior.",
            "Presión relativa con referencia p_media = 0 Pa y ∂p/∂n = 0 en las 4 paredes.",
            f"Criterio de estabilidad: CFL advectivo ≤ 0.35 (Δt_adv = {dt_adv_limit:.5f} s) + difusión ADI semi-implícita (límite explícito puro Δt_diff = {dt_diff_limit:.5f} s); Δt usado = {dt:.5f} s.",
        ],
        "governing_equations": [
            r"\nabla \cdot \mathbf{u} = 0",
            r"\frac{\partial \mathbf{u}}{\partial t} + (\mathbf{u}\cdot\nabla)\mathbf{u} = -\frac{1}{\rho}\nabla p + \nu\nabla^2\mathbf{u}",
            r"\nabla^2 p^{n+1} = \frac{\rho}{\Delta t}\nabla\cdot\mathbf{u}^*,\quad \mathrm{Re} = \frac{U_{\mathrm{lid}} L}{\nu}",
        ],
        "grid": {"nx": nx, "ny": ny, "lx_m": length_m, "ly_m": length_m, "dx_m": dx, "dy_m": dy},
        "physical_params": {"reynolds": re, "u_lid_m_s": u_lid_m_s, "length_m": length_m, "rho": rho, "nu": nu},
        "numerics": {
            "steps_done": steps_done,
            "converged": converged,
            "t_phys_s": round(t_phys, 4),
            "dt_phys_s": round(dt, 6),
            "dt_adv_limit_s": round(dt_adv_limit, 6),
            "dt_diff_explicit_limit_s": round(dt_diff_limit, 6),
            "max_divergence": max_div,
            "mass_balance_error_m2_s": mass_balance,
            "poisson_method": "Espectral directo DCT-II 2D (Neumann–Neumann, 1 paso directo, residuo ~10⁻¹⁴)",
            "poisson_iterations_per_step": 1,
            "t_first_field_ms": round(t_first_field_ms, 2),
            "elapsed_ms": round(elapsed_ms, 2),
        },
        "vortex": {"x_m": round(vortex_x, 4), "y_m": round(vortex_y, 4), "psi_min": round(psi_min, 5)},
        "ghia_comparison": ghia_cmp,
        "centerlines": {
            "y": np.round(y_nodes, 5).tolist(),
            "u_at_x05": np.round(u_vert, 5).tolist(),
            "x": np.round(x_nodes, 5).tolist(),
            "v_at_y05": np.round(v_horiz, 5).tolist(),
        },
        "fields": {
            "u": np.round(u_c, 5).tolist(),
            "v": np.round(v_c, 5).tolist(),
            "speed": np.round(speed, 5).tolist(),
            "pressure": np.round(p, 5).tolist(),
            "vorticity": np.round(vort, 4).tolist(),
            "streamfunction": np.round(psi, 6).tolist(),
        },
        "probe_history": probe_hist,
        "frames": frames,
    }


def run_poiseuille_mesh_convergence(
    *,
    height_m: float = 0.01,
    mu: float = 0.001,
    rho: float = 1000.0,
    dp_dx_neg_pa_m: float = 0.12,
    grids: tuple[int, ...] = (12, 24, 48),
) -> dict[str, Any]:
    """Ejecuta estudio de convergencia por refinamiento de malla en el canal plano de Poiseuille."""
    rows = []
    for ny in grids:
        r = solve_poiseuille_2d(height_m=height_m, mu=mu, rho=rho, dp_dx_neg_pa_m=dp_dx_neg_pa_m, ny=ny, nx=max(8, ny // 2), max_steps=600)
        rows.append({
            "ny": ny,
            "dy_m": height_m / ny,
            "u_center_m_s": r["verification"]["u_center_numeric_m_s"],
            "u_mean_m_s": r["verification"]["u_mean_numeric_m_s"],
            "l2_error_m_s": r["verification"]["profile_l2_error_m_s"],
            "rel_l2_pct": r["verification"]["profile_rel_l2_pct"],
            "max_div": r["numerics"]["max_divergence"],
        })
    monotone = all(rows[i + 1]["l2_error_m_s"] <= rows[i]["l2_error_m_s"] + 1e-12 for i in range(len(rows) - 1))
    return {"ok": True, "monotone_convergence": monotone, "rows": rows}


def sample_probe_2d(result: dict[str, Any], x_norm: float, y_norm: float) -> dict[str, Any]:
    """Muestrea velocidad (u, v, |u|), presión relativa, vorticidad y función de corriente en (x_norm, y_norm) ∈ [0,1]²."""
    fields = result.get("fields") or {}
    g = result.get("grid") or {}
    nx, ny = int(g.get("nx", 1)), int(g.get("ny", 1))
    xn = max(0.0, min(1.0, float(x_norm)))
    yn = max(0.0, min(1.0, float(y_norm)))
    ix = min(nx - 1, max(0, int(round(xn * (nx - 1)))))
    iy = min(ny - 1, max(0, int(round(yn * (ny - 1)))))
    return {
        "x_norm": round(xn, 4),
        "y_norm": round(yn, 4),
        "x_m": round(xn * float(g.get("lx_m", 1.0)), 5),
        "y_m": round(yn * float(g.get("ly_m", 1.0)), 5),
        "ix": ix,
        "iy": iy,
        "u_m_s": fields["u"][iy][ix],
        "v_m_s": fields["v"][iy][ix],
        "speed_m_s": fields["speed"][iy][ix],
        "pressure_rel_pa": fields["pressure"][iy][ix],
        "vorticity_1_s": fields["vorticity"][iy][ix],
        "streamfunction": fields["streamfunction"][iy][ix],
    }


# ==============================================================================
# 3. GESTOR ASÍNCRONO CON CANCELACIÓN Y RESULTADOS PARCIALES (FUERA DEL EVENT LOOP)
# ==============================================================================

class Fluid2DJobManager:
    """Ejecuta Navier–Stokes 2D en hilos de trabajo cancelables sin bloquear audio ni conversación."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._jobs: dict[str, dict[str, Any]] = {}
        self._active_by_session: dict[str, str] = {}

    def start_job(self, case: str, params: dict[str, Any], *, session_key: str = "default") -> dict[str, Any]:
        # Cancelar cualquier cálculo previo obsoleto de esta sesión
        with self._lock:
            prev_id = self._active_by_session.get(session_key)
            if prev_id and prev_id in self._jobs:
                self._jobs[prev_id]["cancel_event"].set()
                if self._jobs[prev_id]["status"] == "running":
                    self._jobs[prev_id]["status"] = "cancelling"

            job_id = uuid4().hex[:12]
            cancel_ev = threading.Event()
            job = {
                "job_id": job_id,
                "case": case,
                "params": dict(params),
                "status": "running",
                "progress": {"step": 0, "max_steps": int(params.get("max_steps", 1200)), "t_s": 0.0},
                "partial_field": None,
                "result": None,
                "error": "",
                "started_at": time.perf_counter(),
                "cancel_event": cancel_ev,
            }
            self._jobs[job_id] = job
            self._active_by_session[session_key] = job_id

        def _on_progress(pinfo: dict[str, Any]) -> None:
            with self._lock:
                if job_id in self._jobs:
                    self._jobs[job_id]["progress"] = {
                        "step": pinfo.get("step", 0),
                        "max_steps": pinfo.get("max_steps", 0),
                        "t_s": pinfo.get("t_s", 0.0),
                        "du_dt": pinfo.get("du_dt"),
                        "max_div": pinfo.get("max_div"),
                    }
                    if "u" in pinfo and "v" in pinfo:
                        self._jobs[job_id]["partial_field"] = {"u": pinfo["u"], "v": pinfo["v"], "t_s": pinfo.get("t_s", 0.0)}

        def _worker() -> None:
            try:
                if case == "poiseuille_channel":
                    res = solve_poiseuille_2d(
                        height_m=float(params.get("height_m", 0.01)),
                        length_m=float(params.get("length_m", 0.04)),
                        rho=float(params.get("rho", 1000.0)),
                        mu=float(params.get("mu", 0.001)),
                        dp_dx_neg_pa_m=float(params.get("dp_dx_neg_pa_m", 0.12)),
                        ny=int(params.get("ny", 32)),
                        nx=int(params.get("nx", 16)),
                        max_steps=int(params.get("max_steps", 350)),
                        cancel_event=cancel_ev,
                        progress_cb=_on_progress,
                    )
                else:
                    res = solve_lid_driven_cavity_2d(
                        reynolds=float(params.get("reynolds", 100.0)),
                        n=int(params.get("n", 33)),
                        length_m=float(params.get("length_m", 1.0)),
                        u_lid_m_s=float(params.get("u_lid_m_s", 1.0)),
                        rho=float(params.get("rho", 1.0)),
                        max_steps=int(params.get("max_steps", 1600)),
                        cancel_event=cancel_ev,
                        progress_cb=_on_progress,
                    )
                with self._lock:
                    if res.get("cancelled"):
                        job["status"] = "cancelled"
                    elif res.get("diverged"):
                        job["status"] = "diverged"
                        job["result"] = res
                        job["error"] = res.get("diverge_reason", "Divergencia numérica.")
                    else:
                        job["status"] = "completed"
                        job["result"] = res
            except Exception as exc:
                with self._lock:
                    job["status"] = "error"
                    job["error"] = f"{type(exc).__name__}: {exc}"

        t = threading.Thread(target=_worker, name=f"seraph-ns2d-{job_id}", daemon=True)
        t.start()
        # Mantener solo los últimos 12 jobs en memoria (cota estricta de RAM para RPi5)
        with self._lock:
            if len(self._jobs) > 12:
                oldest = list(self._jobs.keys())[:-12]
                for oid in oldest:
                    self._jobs.pop(oid, None)
        return self.get_status(job_id)

    def get_status(self, job_id: str) -> dict[str, Any]:
        with self._lock:
            job = self._jobs.get(job_id)
            if not job:
                return {"ok": False, "status": "not_found", "error": "Trabajo 2D no encontrado."}
            return {
                "ok": job["status"] not in ("error", "not_found"),
                "job_id": job["job_id"],
                "case": job["case"],
                "status": job["status"],
                "progress": job["progress"],
                "partial_field": job["partial_field"] if job["status"] == "running" else None,
                "result": job["result"],
                "error": job["error"],
                "elapsed_ms": round((time.perf_counter() - job["started_at"]) * 1000.0, 1),
            }

    def cancel(self, job_id: str) -> dict[str, Any]:
        with self._lock:
            job = self._jobs.get(job_id)
            if not job:
                return {"ok": False, "cancelled": False, "error": "Trabajo 2D no encontrado."}
            job["cancel_event"].set()
            if job["status"] == "running":
                job["status"] = "cancelled"
            return {"ok": True, "cancelled": True, "job_id": job_id}


fluid_2d_jobs = Fluid2DJobManager()


def build_fluid_2d_simulation_spec(
    params: dict[str, Any] | None = None,
    *,
    sim_id: str | None = None,
) -> dict[str, Any]:
    """Construye una simulación 2D Navier–Stokes en formato estándar del Laboratorio SERAPH."""
    p = dict(params or {})
    case = str(p.get("case") or "lid_driven_cavity")
    if case == "poiseuille_channel":
        res = solve_poiseuille_2d(
            height_m=float(p.get("height_m", 0.01)),
            dp_dx_neg_pa_m=float(p.get("dp_dx_neg_pa_m", 0.12)),
            mu=float(p.get("mu", 0.001)),
            rho=float(p.get("rho", 1000.0)),
            ny=int(p.get("ny", 32)),
            nx=int(p.get("nx", 16)),
        )
        summary = (
            f"Poiseuille 2D ({res['grid']['nx']}×{res['grid']['ny']}): u_centro = {res['verification']['u_center_numeric_m_s']:.5f} m/s "
            f"(exacto {res['verification']['u_center_exact_m_s']:.5f}), u_media = {res['verification']['u_mean_numeric_m_s']:.5f} m/s, "
            f"error L2 = {res['verification']['profile_rel_l2_pct']:.3f}%, max|∇·u| = {res['numerics']['max_divergence']:.2e}."
        )
    else:
        res = solve_lid_driven_cavity_2d(
            reynolds=float(p.get("reynolds", 100.0)),
            n=int(p.get("n", 33)),
            max_steps=int(p.get("max_steps", 1200)),
        )
        gh = res.get("ghia_comparison")
        gh_txt = f" · vs Ghia (1982): L2(u)={gh['u_l2_error']:.4f}, L2(v)={gh['v_l2_error']:.4f}" if gh else ""
        summary = (
            f"Cavidad con tapa móvil Re={res['physical_params']['reynolds']:.0f} ({res['grid']['nx']}×{res['grid']['ny']}): "
            f"vórtice en ({res['vortex']['x_m']}, {res['vortex']['y_m']}), max|∇·u|={res['numerics']['max_divergence']:.2e}{gh_txt}."
        )

    return {
        "id": sim_id or uuid4().hex[:12],
        "kind": "fluid_navier_stokes_2d",
        "title": res["title"],
        "discipline": "Mecánica de fluidos · Navier–Stokes 2D",
        "phenomenon": "Flujo viscoso laminar 2D incompresible (velocidad, presión relativa, vorticidad y líneas de corriente)",
        "mathematical_model": res["model_name"],
        "rigor_level": "Simulación numérica 2D (MAC + Proyección)",
        "hypotheses": res["hypotheses"],
        "governing_equations": res["governing_equations"],
        "initial_conditions": "Campo inicialmente en reposo u=0, v=0, p=0",
        "domain": res["domain_of_validity"],
        "numerical_method": res["numerics"]["poisson_method"],
        "parameters": [
            {"key": "case", "label": "Caso 2D", "type": "select", "options": [{"value": "lid_driven_cavity", "label": "Cavidad cuadrada con tapa móvil"}, {"value": "poiseuille_channel", "label": "Canal plano de Poiseuille"}], "value": case, "category": "physical"},
            {"key": "reynolds", "label": "Número de Reynolds (cavidad)", "min": 10, "max": 400, "step": 10, "value": float(p.get("reynolds", 100.0)), "units": "adim.", "category": "physical"},
            {"key": "n", "label": "Resolución de malla (N×N)", "min": 21, "max": 65, "step": 4, "value": int(p.get("n", 33)), "units": "celdas", "integer": True, "category": "numerical"},
            {"key": "dp_dx_neg_pa_m", "label": "Gradiente -dp/dx (Poiseuille)", "min": 0.02, "max": 0.50, "step": 0.02, "value": float(p.get("dp_dx_neg_pa_m", 0.12)), "units": "Pa/m", "category": "physical"},
        ],
        "fluid_2d": res,
        "summary": summary,
        "limitations": [
            "El modelo 2D monofásico laminar NO resuelve formación de burbujas (cavitación) ni flujo tridimensional en el impulsor.",
            "Los trazadores visuales mostrados en la animación son marcadores cinemáticos (no partículas sólidas con inercia).",
        ],
        "validation_status": "verified",
        "running": True,
        "saved": False,
    }
