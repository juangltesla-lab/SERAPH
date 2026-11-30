"""Generador ligero de diagramas y gráficas SVG para tarjetas científicas.

Diseñado sin dependencias externas pesadas para rendir de forma instantánea
en Raspberry Pi 5 y navegadores de escritorio o móviles.
"""
from __future__ import annotations

import math
from typing import Callable


def em_wave_svg() -> str:
    """Diagrama vectorial de onda electromagnética transversal (E ⊥ B ⊥ k) propagándose a velocidad c."""
    e_pts = []
    b_pts = []
    e_arrows = []
    b_arrows = []
    x0, y0 = 42, 118
    length = 340
    for i in range(0, 69):
        t = i / 68.0
        px = x0 + t * length
        phase = t * 2.0 * math.pi * 1.5
        ey = y0 - 54 * math.sin(phase)
        bx = px + 26 * math.sin(phase) * 0.65
        by = y0 + 26 * math.sin(phase) * 0.52
        e_pts.append(f"{px:.1f},{ey:.1f}")
        b_pts.append(f"{bx:.1f},{by:.1f}")
        if i % 6 == 0 and abs(math.sin(phase)) > 0.25:
            e_arrows.append(f'<line x1="{px:.1f}" y1="{y0}" x2="{px:.1f}" y2="{ey:.1f}" stroke="#7dc5bd" stroke-width="1.2" opacity="0.65"/>')
            b_arrows.append(f'<line x1="{px:.1f}" y1="{y0}" x2="{bx:.1f}" y2="{by:.1f}" stroke="#e7bf7c" stroke-width="1.2" opacity="0.65"/>')

    return (
        '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 430 225" width="100%" role="img" aria-label="Onda electromagnética transversal con campo eléctrico E y campo magnético B perpendiculares a la dirección de propagación">'
        '<rect x="0" y="0" width="430" height="225" rx="8" fill="#0b151b"/>'
        '<line x1="34" y1="118" x2="402" y2="118" stroke="#537077" stroke-width="1.4" stroke-dasharray="4 3"/>'
        '<polygon points="402,118 393,113 393,123" fill="#9fb9bd"/>'
        '<line x1="42" y1="196" x2="42" y2="28" stroke="#537077" stroke-width="1.2"/>'
        '<polygon points="42,28 38,37 46,37" fill="#7dc5bd"/>'
        '<line x1="42" y1="118" x2="108" y2="170" stroke="#537077" stroke-width="1.2"/>'
        '<polygon points="108,170 98,168 103,161" fill="#e7bf7c"/>'
        + "".join(e_arrows)
        + "".join(b_arrows)
        + f'<polyline fill="none" stroke="#7dc5bd" stroke-width="2.4" points="{" ".join(e_pts)}"/>'
        + f'<polyline fill="none" stroke="#e7bf7c" stroke-width="2.2" points="{" ".join(b_pts)}"/>'
        + '<text x="52" y="34" fill="#7dc5bd" font-size="12" font-family="Consolas,monospace">E (campo eléctrico)</text>'
        + '<text x="112" y="182" fill="#e7bf7c" font-size="12" font-family="Consolas,monospace">B (campo magnético)</text>'
        + '<text x="278" y="106" fill="#d8e6e4" font-size="12" font-family="Consolas,monospace">c = 1/√(μ₀ε₀) →</text>'
        + '<text x="24" y="212" fill="#95a9ab" font-size="11" font-family="Segoe UI,sans-serif">E ⊥ B ⊥ dirección de propagación (vacío: ρ = 0, J = 0)</text>'
        + "</svg>"
    )


def function_plot_svg(
    fn: Callable[[float], float],
    x_min: float,
    x_max: float,
    title: str,
    x_label: str = "x",
    y_label: str = "y(x)",
) -> str:
    """Traza una curva 2D ligera en SVG."""
    w, h = 420, 215
    pad_l, pad_r, pad_t, pad_b = 44, 18, 28, 32
    xs = [x_min + (x_max - x_min) * i / 90.0 for i in range(91)]
    ys = []
    for xv in xs:
        try:
            yv = float(fn(xv))
            if math.isfinite(yv):
                ys.append((xv, yv))
        except Exception:
            continue
    if len(ys) < 2:
        return ""
    min_y = min(y for _, y in ys)
    max_y = max(y for _, y in ys)
    if abs(max_y - min_y) < 1e-9:
        min_y -= 1.0
        max_y += 1.0
    margin = (max_y - min_y) * 0.12
    min_y -= margin
    max_y += margin

    def sx(x: float) -> float:
        return pad_l + (x - x_min) / (x_max - x_min) * (w - pad_l - pad_r)

    def sy(y: float) -> float:
        return h - pad_b - (y - min_y) / (max_y - min_y) * (h - pad_t - pad_b)

    pts = " ".join(f"{sx(x):.1f},{sy(y):.1f}" for x, y in ys)
    zero_y = sy(0.0) if min_y <= 0.0 <= max_y else h - pad_b
    zero_x = sx(0.0) if x_min <= 0.0 <= x_max else pad_l

    return (
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {w} {h}" width="100%" role="img" aria-label="{title}">'
        f'<rect x="0" y="0" width="{w}" height="{h}" rx="8" fill="#0b151b"/>'
        f'<line x1="{pad_l}" y1="{zero_y:.1f}" x2="{w - pad_r}" y2="{zero_y:.1f}" stroke="#445c63" stroke-width="1.2"/>'
        f'<line x1="{zero_x:.1f}" y1="{pad_t}" x2="{zero_x:.1f}" y2="{h - pad_b}" stroke="#445c63" stroke-width="1.2"/>'
        f'<polyline fill="none" stroke="#7dc5bd" stroke-width="2.4" points="{pts}"/>'
        f'<text x="{pad_l}" y="18" fill="#e7bf7c" font-size="11.5" font-family="Consolas,monospace">{title}</text>'
        f'<text x="{w - 22}" y="{zero_y - 5:.1f}" fill="#a8b5b6" font-size="11" font-family="Consolas,monospace">{x_label}</text>'
        f'<text x="{zero_x + 6:.1f}" y="{pad_t + 10}" fill="#a8b5b6" font-size="11" font-family="Consolas,monospace">{y_label}</text>'
        f'<text x="{pad_l}" y="{h - 10}" fill="#8da0a2" font-size="10" font-family="Consolas,monospace">[{x_min:.1f}, {x_max:.1f}] · rango [{min_y:.2f}, {max_y:.2f}]</text>'
        "</svg>"
    )


def cross_product_svg(a: tuple[float, float, float], b: tuple[float, float, float], c: tuple[float, float, float]) -> str:
    """Proyección isométrica ligera del paralelogramo formado por a, b y el vector perpendicular a × b."""
    ox, oy = 185.0, 150.0
    max_norm = max(
        math.sqrt(sum(v * v for v in a)),
        math.sqrt(sum(v * v for v in b)),
        math.sqrt(sum(v * v for v in c)) * 0.55,
        1.0,
    )
    scale = 76.0 / max_norm

    def proj(v: tuple[float, float, float]) -> tuple[float, float]:
        x, y, z = v[0] * scale, v[1] * scale, v[2] * scale
        px = ox + (x - 0.55 * y)
        py = oy - (0.35 * x + 0.42 * y + 0.85 * z)
        return px, py

    ax, ay = proj(a)
    bx, by = proj(b)
    abx, aby = proj((a[0] + b[0], a[1] + b[1], a[2] + b[2]))
    # Normalizamos ligeramente c si es muy largo para que no se recorte
    c_norm = math.sqrt(sum(v * v for v in c)) or 1.0
    c_draw = tuple(v * min(1.0, (max_norm * 1.15) / c_norm) for v in c)
    cx, cy = proj(c_draw)

    return (
        '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 420 225" width="100%" role="img" aria-label="Diagrama geométrico del producto vectorial a cruz b y el área del paralelogramo">'
        '<rect x="0" y="0" width="420" height="225" rx="8" fill="#0b151b"/>'
        f'<polygon points="{ox:.1f},{oy:.1f} {ax:.1f},{ay:.1f} {abx:.1f},{aby:.1f} {bx:.1f},{by:.1f}" fill="#7dc5bd26" stroke="#7dc5bd88" stroke-dasharray="4 3"/>'
        f'<line x1="{ox:.1f}" y1="{oy:.1f}" x2="{ax:.1f}" y2="{ay:.1f}" stroke="#7dc5bd" stroke-width="2.6"/>'
        f'<line x1="{ox:.1f}" y1="{oy:.1f}" x2="{bx:.1f}" y2="{by:.1f}" stroke="#e7bf7c" stroke-width="2.6"/>'
        f'<line x1="{ox:.1f}" y1="{oy:.1f}" x2="{cx:.1f}" y2="{cy:.1f}" stroke="#f08f73" stroke-width="2.8"/>'
        f'<circle cx="{ox:.1f}" cy="{oy:.1f}" r="3.2" fill="#ecede7"/>'
        f'<text x="{ax + 6:.1f}" y="{ay:.1f}" fill="#7dc5bd" font-size="12" font-family="Consolas,monospace">a</text>'
        f'<text x="{bx + 6:.1f}" y="{by:.1f}" fill="#e7bf7c" font-size="12" font-family="Consolas,monospace">b</text>'
        f'<text x="{cx + 6:.1f}" y="{cy:.1f}" fill="#f08f73" font-size="12" font-family="Consolas,monospace">a × b (⊥ al plano)</text>'
        '<text x="16" y="210" fill="#9fb2b4" font-size="11" font-family="Segoe UI,sans-serif">Área sombreada = ‖a × b‖ = ‖a‖·‖b‖·sen(θ) · Regla de la mano derecha</text>'
        "</svg>"
    )


def partial_slice_svg() -> str:
    """Diagrama intuitivo de una derivada parcial: corte manteniendo y constante y recta tangente."""
    w, h = 420, 210
    pts = []
    for i in range(70):
        u = i / 69.0
        x = -2.0 + 4.0 * u
        y = 0.45 * x * x
        px = 45 + u * 330
        py = 168 - y * 58
        pts.append(f"{px:.1f},{py:.1f}")
    # Punto x = 1 -> y = 0.45, pendiente = 0.9
    x1 = 45 + (3.0 / 4.0) * 330
    y1 = 168 - 0.45 * 58
    t1x, t1y = x1 - 78, y1 + 0.9 * (78 * 4.0 / 330.0) * 58
    t2x, t2y = x1 + 65, y1 - 0.9 * (65 * 4.0 / 330.0) * 58
    return (
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {w} {h}" width="100%" role="img" aria-label="Corte de una superficie manteniendo la variable y constante y su recta tangente">'
        f'<rect x="0" y="0" width="{w}" height="{h}" rx="8" fill="#0b151b"/>'
        '<line x1="40" y1="168" x2="388" y2="168" stroke="#476168" stroke-width="1.2"/>'
        '<line x1="210" y1="24" x2="210" y2="178" stroke="#476168" stroke-width="1.2"/>'
        f'<polyline fill="none" stroke="#7dc5bd" stroke-width="2.5" points="{" ".join(pts)}"/>'
        f'<line x1="{t1x:.1f}" y1="{t1y:.1f}" x2="{t2x:.1f}" y2="{t2y:.1f}" stroke="#e7bf7c" stroke-width="2.2" stroke-dasharray="5 3"/>'
        f'<circle cx="{x1:.1f}" cy="{y1:.1f}" r="4.5" fill="#e7bf7c"/>'
        '<text x="20" y="22" fill="#e7bf7c" font-size="11.5" font-family="Consolas,monospace">Corte con y = y₀ constante → pendiente = ∂f/∂x</text>'
        '<text x="366" y="162" fill="#a8b5b6" font-size="11" font-family="Consolas,monospace">x</text>'
        '<text x="216" y="34" fill="#a8b5b6" font-size="11" font-family="Consolas,monospace">f(x, y₀)</text>'
        '<text x="20" y="198" fill="#95a9ab" font-size="11" font-family="Segoe UI,sans-serif">Congelar y convierte la superficie en una curva 2D cuya pendiente es la derivada parcial.</text>'
        "</svg>"
    )
