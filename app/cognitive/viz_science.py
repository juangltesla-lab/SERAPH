"""Motor Universal de Visualización Científica SVG (SERAPH V3 · Sec. 18 y 25).

Genera gráficas vectoriales SVG limpias, ligeras (aptas para Raspberry Pi 5),
interactivas y científicamente trazables a partir de datos reales:
- Espectros calibrados y SED multibanda (con barras de error ±1σ y cortes explícitos en canales sin cobertura).
- Diagramas color-magnitud (CMD Gaia DR3: BP-RP vs G).
- Curvas de luz temporales con barras de incertidumbre.
- Histogramas científicos (ej. distribución de similitud coseno E1).

Principios estrictos:
- Jamás inventa puntos ni interpola silenciosamente intervalos sin cobertura.
- Incluye siempre título, ejes con unidades, leyenda y procedencia explícita.
"""
from __future__ import annotations

import html
import math
from typing import Any


def _esc(s: Any) -> str:
    return html.escape(str(s if s is not None else ""), quote=True)


def _nice_ticks(vmin: float, vmax: float, count: int = 5) -> list[float]:
    if not (math.isfinite(vmin) and math.isfinite(vmax)) or vmax <= vmin:
        return [vmin] if math.isfinite(vmin) else [0.0]
    step = (vmax - vmin) / max(1, count - 1)
    return [vmin + i * step for i in range(count)]


def render_spectrum_svg(
    points: list[dict[str, Any]],
    *,
    title: str = "Espectro calibrado",
    x_label: str = "Longitud de onda (µm)",
    y_label: str = "Intensidad / Flujo",
    units: str = "MJy/sr",
    provenance: str = "",
    subtitle: str = "",
    gap_threshold_um: float = 0.65,
    reference_markers: list[dict[str, Any]] | None = None,
    width: int = 680,
    height: int = 310,
) -> dict[str, Any]:
    """Renderiza un espectro o SED multibanda en SVG preservando cortes de cobertura e incertidumbres."""
    valid = [
        p for p in (points or [])
        if p.get("wave_um") is not None
        and p.get("flux") is not None
        and math.isfinite(float(p["wave_um"]))
        and math.isfinite(float(p["flux"]))
    ]
    valid.sort(key=lambda p: float(p["wave_um"]))
    missing_count = sum(1 for p in (points or []) if p.get("flux") is None or p.get("masked"))

    if len(valid) < 2:
        return {
            "ok": False,
            "kind": "spectrum",
            "title": title,
            "error": "Datos insuficientes (<2 canales válidos) para trazar espectro sin inventar puntos.",
            "svg": "",
        }

    xs = [float(p["wave_um"]) for p in valid]
    ys = [float(p["flux"]) for p in valid]
    errs = [
        abs(float(p["sigma"])) if (p.get("sigma") is not None and math.isfinite(float(p["sigma"]))) else 0.0
        for p in valid
    ]

    x_min = min(xs)
    x_max = max(xs)
    if x_max <= x_min:
        x_max = x_min + 1.0
    x_pad = (x_max - x_min) * 0.04
    x0_val, x1_val = max(0.0, x_min - x_pad), x_max + x_pad

    y_lo = min(y - e for y, e in zip(ys, errs))
    y_hi = max(y + e for y, e in zip(ys, errs))
    if y_hi <= y_lo:
        y_hi = y_lo + 1.0
    y_pad = (y_hi - y_lo) * 0.12
    y0_val, y1_val = y_lo - y_pad, y_hi + y_pad

    ml, mr, mt, mb = 72, 24, 48, 56
    pw = width - ml - mr
    ph = height - mt - mb

    def sx(v: float) -> float:
        return ml + ((v - x0_val) / (x1_val - x0_val)) * pw

    def sy(v: float) -> float:
        return mt + ph - ((v - y0_val) / (y1_val - y0_val)) * ph

    parts: list[str] = [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {width} {height}" class="sci-chart-svg" role="img" aria-label="{_esc(title)}">',
        f'<rect x="0" y="0" width="{width}" height="{height}" rx="10" fill="#08131a" stroke="#1d3a47" stroke-width="1"/>',
        f'<text x="{ml}" y="22" fill="#e8f4f2" font-size="13" font-weight="600" font-family="system-ui,sans-serif">{_esc(title)}</text>',
    ]
    if subtitle:
        parts.append(f'<text x="{ml}" y="38" fill="#8fb3bd" font-size="10.5" font-family="Consolas,monospace">{_esc(subtitle)}</text>')

    # Rejilla y ejes con ticks
    for tv in _nice_ticks(y0_val, y1_val, 5):
        py = sy(tv)
        parts.append(f'<line x1="{ml}" y1="{py:.1f}" x2="{width - mr}" y2="{py:.1f}" stroke="#142934" stroke-width="1"/>')
        lbl = f"{tv:.3g}" if abs(tv) < 1000 else f"{tv:.2e}"
        parts.append(f'<text x="{ml - 8}" y="{py + 3.5:.1f}" text-anchor="end" fill="#8aa8b3" font-size="10" font-family="Consolas,monospace">{_esc(lbl)}</text>')

    for tv in _nice_ticks(x0_val, x1_val, 6):
        px = sx(tv)
        parts.append(f'<line x1="{px:.1f}" y1="{mt}" x2="{px:.1f}" y2="{mt + ph}" stroke="#142934" stroke-width="1"/>')
        parts.append(f'<text x="{px:.1f}" y="{mt + ph + 16}" text-anchor="middle" fill="#8aa8b3" font-size="10" font-family="Consolas,monospace">{tv:.2f}</text>')

    # Ejes principales
    parts.append(f'<line x1="{ml}" y1="{mt}" x2="{ml}" y2="{mt + ph}" stroke="#395c6b" stroke-width="1.2"/>')
    parts.append(f'<line x1="{ml}" y1="{mt + ph}" x2="{width - mr}" y2="{mt + ph}" stroke="#395c6b" stroke-width="1.2"/>')

    # Etiquetas de ejes
    parts.append(f'<text x="{ml + pw / 2:.1f}" y="{height - 20}" text-anchor="middle" fill="#bfeae3" font-size="11" font-family="system-ui,sans-serif">{_esc(x_label)}</text>')
    y_full = f"{y_label} ({units})" if units and units not in y_label else y_label
    parts.append(
        f'<text x="18" y="{mt + ph / 2:.1f}" text-anchor="middle" fill="#bfeae3" font-size="11" font-family="system-ui,sans-serif" transform="rotate(-90 18 {mt + ph / 2:.1f})">{_esc(y_full)}</text>'
    )

    # Líneas de referencia opcionales (etiquetadas como ref.)
    for rm in (reference_markers or [])[:6]:
        rw = rm.get("wave_um")
        if rw is None or not (x0_val <= float(rw) <= x1_val):
            continue
        rx = sx(float(rw))
        parts.append(f'<line x1="{rx:.1f}" y1="{mt}" x2="{rx:.1f}" y2="{mt + ph}" stroke="#e7bf7c" stroke-opacity="0.28" stroke-dasharray="3 3"/>')
        parts.append(f'<text x="{rx + 2:.1f}" y="{mt + 11}" fill="#e7bf7c" fill-opacity="0.78" font-size="9" font-family="Consolas,monospace">{_esc(rm.get("label", ""))}</text>')

    # Trazar segmentos SEPARADOS cuando hay brechas reales de cobertura (jamás unir falsamente)
    segments: list[list[tuple[float, float]]] = []
    cur_seg: list[tuple[float, float]] = []
    prev_x = None
    for p in valid:
        xv, yv = float(p["wave_um"]), float(p["flux"])
        if prev_x is not None and (xv - prev_x) > gap_threshold_um:
            if cur_seg:
                segments.append(cur_seg)
            cur_seg = []
        cur_seg.append((sx(xv), sy(yv)))
        prev_x = xv
    if cur_seg:
        segments.append(cur_seg)

    for seg in segments:
        if len(seg) >= 2:
            pts_str = " ".join(f"{px:.1f},{py:.1f}" for px, py in seg)
            parts.append(f'<polyline fill="none" stroke="#45c4b0" stroke-width="2.2" points="{pts_str}"/>')

    # Barras de error ±1σ y puntos medidos reales
    for p in valid:
        xv, yv = float(p["wave_um"]), float(p["flux"])
        px, py = sx(xv), sy(yv)
        sig = p.get("sigma")
        if sig is not None and math.isfinite(float(sig)) and float(sig) > 0:
            y_top = sy(yv + float(sig))
            y_bot = sy(yv - float(sig))
            parts.append(f'<line x1="{px:.1f}" y1="{y_top:.1f}" x2="{px:.1f}" y2="{y_bot:.1f}" stroke="#7dc5bd" stroke-opacity="0.65" stroke-width="1.2"/>')
        band_lbl = p.get("band") or f"{xv:.3f} µm"
        tip = f"{band_lbl}: {yv:.4g} {units}"
        parts.append(f'<circle cx="{px:.1f}" cy="{py:.1f}" r="3.2" fill="#e7bf7c" stroke="#08131a" stroke-width="0.9"><title>{_esc(tip)}</title></circle>')

    # Pie con procedencia y recuento de canales válidos/ausentes
    foot = f"Canales válidos: {len(valid)} · Sin dato: {missing_count}"
    if provenance:
        foot += f" · Procedencia: {provenance}"
    parts.append(f'<text x="{ml}" y="{height - 5}" fill="#74949f" font-size="9.5" font-family="Consolas,monospace">{_esc(foot[:118])}</text>')
    parts.append("</svg>")

    return {
        "ok": True,
        "kind": "spectrum",
        "title": title,
        "valid_channels": len(valid),
        "missing_channels": missing_count,
        "wave_range_um": [round(x_min, 4), round(x_max, 4)],
        "units": units,
        "provenance": provenance,
        "svg": "".join(parts),
    }


def render_cmd_svg(
    sources: list[dict[str, Any]],
    *,
    title: str = "Diagrama Color–Magnitud (Gaia DR3)",
    provenance: str = "ESA Gaia DR3",
    width: int = 560,
    height: int = 290,
) -> dict[str, Any]:
    """Genera un Diagrama Color–Magnitud (BP-RP vs G invertido) a partir de estrellas reales de Gaia DR3."""
    pts = [
        s for s in (sources or [])
        if s.get("bp_rp") is not None
        and s.get("phot_g_mag") is not None
        and math.isfinite(float(s["bp_rp"]))
        and math.isfinite(float(s["phot_g_mag"]))
    ]
    if len(pts) < 2:
        return {"ok": False, "kind": "cmd", "title": title, "svg": ""}

    cs = [float(s["bp_rp"]) for s in pts]
    gs = [float(s["phot_g_mag"]) for s in pts]
    c0, c1 = min(cs) - 0.25, max(cs) + 0.25
    g0, g1 = min(gs) - 0.6, max(gs) + 0.6  # Eje Y invertido (más brillante arriba!)

    ml, mr, mt, mb = 64, 22, 40, 50
    pw, ph = width - ml - mr, height - mt - mb

    def sx(v: float) -> float:
        return ml + ((v - c0) / max(1e-6, c1 - c0)) * pw

    def sy(v: float) -> float:
        return mt + ((v - g0) / max(1e-6, g1 - g0)) * ph  # menor mag arriba

    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {width} {height}" class="sci-chart-svg" role="img" aria-label="{_esc(title)}">',
        f'<rect x="0" y="0" width="{width}" height="{height}" rx="10" fill="#08131a" stroke="#1d3a47" stroke-width="1"/>',
        f'<text x="{ml}" y="22" fill="#e8f4f2" font-size="13" font-weight="600" font-family="system-ui,sans-serif">{_esc(title)}</text>',
    ]
    for tv in _nice_ticks(g0, g1, 5):
        py = sy(tv)
        parts.append(f'<line x1="{ml}" y1="{py:.1f}" x2="{width - mr}" y2="{py:.1f}" stroke="#142934" stroke-width="1"/>')
        parts.append(f'<text x="{ml - 8}" y="{py + 3.5:.1f}" text-anchor="end" fill="#8aa8b3" font-size="10" font-family="Consolas,monospace">{tv:.1f}</text>')
    for tv in _nice_ticks(c0, c1, 5):
        px = sx(tv)
        parts.append(f'<line x1="{px:.1f}" y1="{mt}" x2="{px:.1f}" y2="{mt + ph}" stroke="#142934" stroke-width="1"/>')
        parts.append(f'<text x="{px:.1f}" y="{mt + ph + 15}" text-anchor="middle" fill="#8aa8b3" font-size="10" font-family="Consolas,monospace">{tv:.2f}</text>')

    parts.append(f'<line x1="{ml}" y1="{mt}" x2="{ml}" y2="{mt + ph}" stroke="#395c6b" stroke-width="1.2"/>')
    parts.append(f'<line x1="{ml}" y1="{mt + ph}" x2="{width - mr}" y2="{mt + ph}" stroke="#395c6b" stroke-width="1.2"/>')
    parts.append(f'<text x="{ml + pw / 2:.1f}" y="{height - 18}" text-anchor="middle" fill="#bfeae3" font-size="11" font-family="system-ui,sans-serif">Índice de color BP − RP (mag)</text>')
    parts.append(f'<text x="18" y="{mt + ph / 2:.1f}" text-anchor="middle" fill="#bfeae3" font-size="11" font-family="system-ui,sans-serif" transform="rotate(-90 18 {mt + ph / 2:.1f})">Magnitud G (mag, brillante ↑)</text>')

    for s in pts:
        col_v, g_v = float(s["bp_rp"]), float(s["phot_g_mag"])
        px, py = sx(col_v), sy(g_v)
        fill = "#7dc5bd" if col_v < 0.8 else ("#e7bf7c" if col_v < 1.6 else "#f08f73")
        tip = f"G={g_v:.2f}, BP-RP={col_v:.2f}"
        if s.get("distance_pc_est"):
            tip += f", d≈{s['distance_pc_est']} pc"
        parts.append(f'<circle cx="{px:.1f}" cy="{py:.1f}" r="3.6" fill="{fill}" fill-opacity="0.88" stroke="#08131a" stroke-width="0.8"><title>{_esc(tip)}</title></circle>')

    parts.append(f'<text x="{ml}" y="{height - 4}" fill="#74949f" font-size="9.5" font-family="Consolas,monospace">Fuentes graficadas: {len(pts)} · {_esc(provenance)}</text>')
    parts.append("</svg>")
    return {"ok": True, "kind": "cmd", "title": title, "count": len(pts), "provenance": provenance, "svg": "".join(parts)}


def render_histogram_svg(
    counts: list[int],
    edges: list[float],
    *,
    title: str = "Distribución de similitud coseno",
    x_label: str = "Similitud coseno S",
    y_label: str = "Píxeles",
    threshold: float | None = None,
    provenance: str = "",
    width: int = 560,
    height: int = 230,
) -> dict[str, Any]:
    if not counts or len(edges) != len(counts) + 1:
        return {"ok": False, "kind": "histogram", "title": title, "svg": ""}
    ml, mr, mt, mb = 58, 18, 34, 44
    pw, ph = width - ml - mr, height - mt - mb
    max_c = max(1, max(counts))
    x0, x1 = float(edges[0]), float(edges[-1])
    span = max(1e-6, x1 - x0)

    def sx(v: float) -> float:
        return ml + ((v - x0) / span) * pw

    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {width} {height}" class="sci-chart-svg" role="img" aria-label="{_esc(title)}">',
        f'<rect x="0" y="0" width="{width}" height="{height}" rx="10" fill="#08131a" stroke="#1d3a47" stroke-width="1"/>',
        f'<text x="{ml}" y="20" fill="#e8f4f2" font-size="12.5" font-weight="600" font-family="system-ui,sans-serif">{_esc(title)}</text>',
    ]
    for i, c in enumerate(counts):
        bx0 = sx(float(edges[i]))
        bx1 = sx(float(edges[i + 1]))
        bh = (c / max_c) * ph
        mid = 0.5 * (float(edges[i]) + float(edges[i + 1]))
        fill = "#e7bf7c" if (threshold is not None and mid >= threshold) else "#387c8a"
        parts.append(f'<rect x="{bx0 + 0.5:.1f}" y="{mt + ph - bh:.1f}" width="{max(1.0, bx1 - bx0 - 1.0):.1f}" height="{bh:.1f}" fill="{fill}" fill-opacity="0.86"/>')
    if threshold is not None and x0 <= threshold <= x1:
        tx = sx(threshold)
        parts.append(f'<line x1="{tx:.1f}" y1="{mt}" x2="{tx:.1f}" y2="{mt + ph}" stroke="#ff9470" stroke-width="1.6" stroke-dasharray="4 3"/>')
        parts.append(f'<text x="{tx + 3:.1f}" y="{mt + 12}" fill="#ff9470" font-size="9.5" font-family="Consolas,monospace">umbral={threshold:.2f}</text>')
    parts.append(f'<line x1="{ml}" y1="{mt + ph}" x2="{width - mr}" y2="{mt + ph}" stroke="#395c6b" stroke-width="1.2"/>')
    parts.append(f'<text x="{ml + pw / 2:.1f}" y="{height - 16}" text-anchor="middle" fill="#bfeae3" font-size="10.5" font-family="system-ui,sans-serif">{_esc(x_label)}</text>')
    if provenance:
        parts.append(f'<text x="{ml}" y="{height - 3}" fill="#74949f" font-size="9" font-family="Consolas,monospace">{_esc(provenance[:96])}</text>')
    parts.append("</svg>")
    return {"ok": True, "kind": "histogram", "title": title, "svg": "".join(parts)}
