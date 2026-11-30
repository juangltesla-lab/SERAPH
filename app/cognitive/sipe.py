"""Scientific Information Processing Engine — SIPE (SERAPH V3 · Sec. 5, 9, 11, 26 y 29).

Capa universal de procesamiento científico entre las herramientas/APIs externas y el
razonamiento semántico, las tarjetas estructuradas y el canal de voz:

  Herramienta / API / Simulación / FITS / Sensor
       ↓ (RAW_DATA aislado)
  SIPE: Normalización tipada + Validación esférica/dimensional + Deduplicación + Cálculo determinista
       ↓
  ProcessedScientificResult:
    - scientific_brief : resumen denso y verificado para el LLM (sin volcados JSON)
    - speech_summary   : explicación natural en español lista para SPEECH_CONTENT
    - structured_card  : tarjeta científica organizada (Resumen, Magnitudes, Gráficas SVG, Tablas, Fuentes, Limitaciones, Datos técnicos expandibles)
    - raw_data         : preservado en canal RAW_DATA bajo demanda (jamás enviado al TTS)
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any

from .viz_science import render_cmd_svg, render_histogram_svg, render_spectrum_svg


def angular_separation_arcsec(ra1_deg: float, dec1_deg: float, ra2_deg: float, dec2_deg: float) -> float:
    """Separación angular esférica exacta (fórmula de Haversine) en segundos de arco."""
    r1 = math.radians(float(ra1_deg))
    d1 = math.radians(float(dec1_deg))
    r2 = math.radians(float(ra2_deg))
    d2 = math.radians(float(dec2_deg))
    sin_d = math.sin(0.5 * (d2 - d1))
    sin_r = math.sin(0.5 * (r2 - r1))
    a = sin_d * sin_d + math.cos(d1) * math.cos(d2) * sin_r * sin_r
    c = 2.0 * math.asin(min(1.0, math.sqrt(max(0.0, a))))
    return round(math.degrees(c) * 3600.0, 2)


def compute_gaia_derived_quantities(src: dict[str, Any]) -> dict[str, Any]:
    """Calcula de forma determinista y auditable distancia, movimiento propio total e índice de color BP-RP.

    Conserva `source_id` SIEMPRE como cadena exacta de texto (protección 64-bit) y jamás convierte `None` en `0`.
    """
    out = dict(src)
    # 1. Preservar ID Gaia DR3 de 64 bits como string exacto (Sec. 9)
    raw_id = out.get("source_id") if out.get("source_id") is not None else out.get("designation")
    out["source_id_str"] = str(raw_id).strip() if raw_id is not None else ""
    out["source_id"] = out["source_id_str"]

    # 2. Paralaje -> Distancia aproximada con evaluación rigurosa de SNR y RUWE (Sec. 11)
    plx = out.get("parallax_mas") if out.get("parallax_mas") is not None else out.get("parallax")
    plx_err = out.get("parallax_error_mas") if out.get("parallax_error_mas") is not None else out.get("parallax_error")
    snr = out.get("parallax_over_error")
    ruwe = out.get("ruwe")

    if snr is None and isinstance(plx, (int, float)) and isinstance(plx_err, (int, float)) and plx_err > 0:
        snr = float(plx) / float(plx_err)
    out["parallax_mas"] = float(plx) if isinstance(plx, (int, float)) and math.isfinite(float(plx)) else None
    out["parallax_error_mas"] = float(plx_err) if isinstance(plx_err, (int, float)) and math.isfinite(float(plx_err)) else None
    out["parallax_over_error"] = round(float(snr), 2) if isinstance(snr, (int, float)) and math.isfinite(float(snr)) else None

    dist_pc = None
    dist_err_pc = None
    reliable = False
    quality_flags: list[str] = []
    if out["parallax_mas"] is not None and out["parallax_mas"] > 0 and (out["parallax_over_error"] or 0.0) >= 5.0:
        dist_pc = 1000.0 / out["parallax_mas"]
        if out["parallax_error_mas"] is not None and out["parallax_error_mas"] > 0:
            dist_err_pc = dist_pc * (out["parallax_error_mas"] / out["parallax_mas"])
        reliable = True
    else:
        quality_flags.append("paralaje_no_invertible_directamente")
    if isinstance(ruwe, (int, float)) and ruwe > 1.4:
        quality_flags.append(f"ruwe_elevado({ruwe:.2f})")

    out["distance_reliable"] = reliable
    out["distance_pc_est"] = round(dist_pc, 2) if dist_pc is not None else None
    out["distance_err_pc"] = round(dist_err_pc, 2) if dist_err_pc is not None else None
    out["distance_ly_est"] = round(dist_pc * 3.26156, 1) if dist_pc is not None else None

    # 3. Movimiento propio total: mu = sqrt(pmra^2 + pmdec^2)
    pmra = out.get("pmra_mas_yr") if out.get("pmra_mas_yr") is not None else out.get("pmra")
    pmdec = out.get("pmdec_mas_yr") if out.get("pmdec_mas_yr") is not None else out.get("pmdec")
    pm_tot = None
    if isinstance(pmra, (int, float)) and isinstance(pmdec, (int, float)) and math.isfinite(pmra) and math.isfinite(pmdec):
        pm_tot = math.hypot(float(pmra), float(pmdec))
    out["pmra_mas_yr"] = float(pmra) if isinstance(pmra, (int, float)) and math.isfinite(float(pmra)) else None
    out["pmdec_mas_yr"] = float(pmdec) if isinstance(pmdec, (int, float)) and math.isfinite(float(pmdec)) else None
    out["pm_total_mas_yr"] = round(pm_tot, 2) if pm_tot is not None else None

    # 4. Índice de color BP - RP
    bp_rp = out.get("bp_rp")
    mag_bp = out.get("mag_bp") if out.get("mag_bp") is not None else out.get("phot_bp_mean_mag")
    mag_rp = out.get("mag_rp") if out.get("mag_rp") is not None else out.get("phot_rp_mean_mag")
    if bp_rp is None and isinstance(mag_bp, (int, float)) and isinstance(mag_rp, (int, float)):
        bp_rp = float(mag_bp) - float(mag_rp)
    out["bp_rp"] = round(float(bp_rp), 3) if isinstance(bp_rp, (int, float)) and math.isfinite(float(bp_rp)) else None
    g_mag = out.get("phot_g_mag") if out.get("phot_g_mag") is not None else out.get("mag_g")
    out["phot_g_mag"] = round(float(g_mag), 3) if isinstance(g_mag, (int, float)) and math.isfinite(float(g_mag)) else None
    out["quality_flags"] = quality_flags
    return out


@dataclass
class ProcessedScientificResult:
    tool_name: str
    domain: str
    ok: bool
    scientific_brief: str
    speech_summary: str
    structured_card: dict[str, Any]
    charts: list[dict[str, Any]] = field(default_factory=list)
    tables: list[dict[str, Any]] = field(default_factory=list)
    limitations: list[str] = field(default_factory=list)
    provenance: dict[str, Any] = field(default_factory=dict)
    raw_data: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "tool_name": self.tool_name,
            "domain": self.domain,
            "ok": self.ok,
            "scientific_brief": self.scientific_brief,
            "speech_summary": self.speech_summary,
            "structured_card": self.structured_card,
            "charts": self.charts,
            "tables": self.tables,
            "limitations": self.limitations,
            "provenance": self.provenance,
        }


def _deduplicate_records(rows: list[dict[str, Any]], key_fn) -> tuple[list[dict[str, Any]], int]:
    seen: set[str] = set()
    unique: list[dict[str, Any]] = []
    dups = 0
    for r in rows:
        k = key_fn(r)
        if k and k in seen:
            dups += 1
            continue
        if k:
            seen.add(k)
        unique.append(r)
    return unique, dups


def _process_gaia(tool_name: str, data: dict[str, Any], raw_summary: str) -> ProcessedScientificResult:
    raw_sources = list(data.get("sources") or [])
    derived = [compute_gaia_derived_quantities(s) for s in raw_sources]
    unique, n_dups = _deduplicate_records(derived, lambda s: s.get("source_id_str") or "")
    unique.sort(key=lambda s: s["phot_g_mag"] if s.get("phot_g_mag") is not None else 99.0)

    reliable_srcs = [s for s in unique if s.get("distance_reliable")]
    top = unique[0] if unique else None
    closest = min(reliable_srcs, key=lambda s: s["distance_pc_est"]) if reliable_srcs else None

    magnitudes: list[dict[str, str]] = [
        {"label": "Fuentes únicas Gaia DR3", "value": str(len(unique))},
        {"label": "Con distancia astrométrica fiable (SNR ≥ 5)", "value": str(len(reliable_srcs))},
    ]
    if top and top.get("phot_g_mag") is not None:
        magnitudes.append({"label": "Fuente más brillante (banda G)", "value": f"G = {top['phot_g_mag']:.2f} mag"})
    if closest:
        magnitudes.append({
            "label": "Fuente más cercana con paralaje fiable",
            "value": f"d ≈ {closest['distance_pc_est']:.1f} ± {closest['distance_err_pc'] or 0:.1f} pc (~{closest['distance_ly_est']:.0f} años luz)",
        })
        if closest.get("pm_total_mas_yr") is not None:
            magnitudes.append({"label": "Movimiento propio total", "value": f"μ = {closest['pm_total_mas_yr']:.2f} mas/año"})
        if closest.get("bp_rp") is not None:
            magnitudes.append({"label": "Índice de color BP − RP", "value": f"{closest['bp_rp']:.2f} mag"})

    table_rows = []
    for s in unique[:10]:
        table_rows.append([
            s["source_id_str"],
            f"{s['phot_g_mag']:.2f}" if s.get("phot_g_mag") is not None else "—",
            f"{s['bp_rp']:.2f}" if s.get("bp_rp") is not None else "—",
            f"{s['parallax_mas']:.2f} ± {s['parallax_error_mas']:.2f}" if (s.get("parallax_mas") is not None and s.get("parallax_error_mas") is not None) else "—",
            f"{s['distance_pc_est']:.1f} pc" if s.get("distance_reliable") else "No invertible",
            f"{s['pm_total_mas_yr']:.2f}" if s.get("pm_total_mas_yr") is not None else "—",
        ])

    tables = [{
        "title": f"Muestra astrométrica y fotométrica ESA Gaia DR3 (top {len(table_rows)} por brillo)",
        "headers": ["ID Gaia DR3 (exacto)", "Mag G", "Color BP−RP", "Paralaje (mas)", "Distancia (1/ϖ)", "Mov. propio μ (mas/año)"],
        "rows": table_rows,
    }] if table_rows else []

    charts = []
    cmd = render_cmd_svg(unique, title="Diagrama Color–Magnitud (Gaia DR3)")
    if cmd.get("ok"):
        charts.append(cmd)

    limitations = [
        "La inversión simple d ≈ 1000/ϖ solo se aplica cuando ϖ > 0 y SNR ≥ 5; fuentes más débiles o lejanas requieren estimadores bayesianos (p. ej. Bailer-Jones).",
        "El índice de color BP − RP aporta información fotométrica pero no confirma por sí solo tipo espectral sin corregir enrojecimiento interestelar.",
    ]
    if n_dups:
        limitations.append(f"Se filtraron {n_dups} registro(s) duplicado(s) antes del análisis.")

    if not unique:
        speech = "Consulté Gaia DR3 en la región seleccionada y no se recuperaron fuentes dentro del radio especificado."
    elif closest:
        color_part = f" Su índice de color BP menos RP es de {closest['bp_rp']:.2f} magnitudes, lo que aporta orientación fotométrica aunque no basta por sí solo para una clasificación espectral concluyente." if closest.get("bp_rp") is not None else ""
        pm_part = f" con un movimiento propio total cercano a {closest['pm_total_mas_yr']:.1f} milisegundos de arco por año" if closest.get("pm_total_mas_yr") is not None else ""
        speech = (
            f"Encontré {len(unique)} fuentes catalogadas en Gaia DR3 en esta región, de las cuales {len(reliable_srcs)} tienen paralaje con buena señal a ruido. "
            f"La estrella más cercana con distancia fiable se sitúa alrededor de {closest['distance_pc_est']:.1f} parsecs{pm_part}.{color_part}"
        )
    else:
        speech = (
            f"Encontré {len(unique)} fuentes en Gaia DR3 en esta región (la más brillante de magnitud {top['phot_g_mag']:.2f} en banda G), "
            "pero ninguna presenta paralaje con relación señal a ruido suficiente para invertir directamente una distancia fiable."
        )

    brief = (
        f"[SIPE · Gaia DR3 procesado] Fuentes únicas={len(unique)} (fiables SNR>=5: {len(reliable_srcs)}, duplicados eliminados={n_dups}). "
        + (f"Más brillante: G={top['phot_g_mag']} mag. " if top and top.get("phot_g_mag") is not None else "")
        + (f"Más cercana fiable: d≈{closest['distance_pc_est']}±{closest['distance_err_pc']} pc (~{closest['distance_ly_est']} al), μ={closest['pm_total_mas_yr']} mas/año, BP-RP={closest['bp_rp']} mag." if closest else "Sin paralajes invertibles SNR>=5.")
    )

    card = {
        "summary": speech,
        "key_findings": [f"{m['label']}: {m['value']}" for m in magnitudes],
        "physical_magnitudes": magnitudes,
        "equations": [
            r"d_{\mathrm{pc}} \simeq \frac{1000}{\varpi_{\mathrm{mas}}}",
            r"\mu = \sqrt{\mu_{\alpha*}^2 + \mu_\delta^2}",
            r"\mathrm{Color} = G_{\mathrm{BP}} - G_{\mathrm{RP}}",
        ],
        "charts": charts,
        "tables": tables,
        "methodology": "Consulta TAP/ADQL a ESA Gaia DR3, preservación exacta de identificadores de 64 bits, filtrado por SNR de paralaje ≥ 5 y cálculo determinista de distancia, movimiento propio total e índice de color.",
        "sources": [data.get("provenance", {}).get("reference") or "ESA Gaia DR3 (gaiadr3.gaia_source)"],
        "limitations": limitations,
        "raw_data_expandable": {"count": len(unique), "sample": unique[:15]},
    }
    return ProcessedScientificResult(
        tool_name=tool_name,
        domain="astronomy_gaia",
        ok=True,
        scientific_brief=brief,
        speech_summary=speech,
        structured_card=card,
        charts=charts,
        tables=tables,
        limitations=limitations,
        provenance=data.get("provenance") or {},
        raw_data=data,
    )


def _process_identify(tool_name: str, data: dict[str, Any], raw_summary: str) -> ProcessedScientificResult:
    ra0 = data.get("ra_deg")
    dec0 = data.get("dec_deg")
    rad_arcsec = float(data.get("search_radius_arcsec") or 180.0)
    raw_all = list(data.get("under_crosshair") or []) + list(data.get("field_candidates") or [])
    unique, n_dups = _deduplicate_records(
        raw_all,
        lambda c: f"{str(c.get('main_id') or '').strip().lower()}|{round(float(c['ra_deg']), 3) if c.get('ra_deg') is not None else ''}",
    )

    # Validación esférica estricta contra el radio de búsqueda (Sec. 14)
    inside: list[dict[str, Any]] = []
    outside_nearby: list[dict[str, Any]] = []
    for c in unique:
        sep = c.get("sep_arcsec")
        if ra0 is not None and dec0 is not None and c.get("ra_deg") is not None and c.get("dec_deg") is not None:
            sep = angular_separation_arcsec(float(ra0), float(dec0), float(c["ra_deg"]), float(c["dec_deg"]))
            c = {**c, "sep_arcsec": sep, "spherical_verified": True}
        if sep is not None and float(sep) <= rad_arcsec + 0.5:
            c["within_requested_radius"] = True
            inside.append(c)
        else:
            c["within_requested_radius"] = False
            outside_nearby.append(c)
    inside.sort(key=lambda x: x["sep_arcsec"] if x.get("sep_arcsec") is not None else 99999.0)

    top = inside[0] if inside else None
    table_rows = [
        [
            c.get("main_id", "—"),
            c.get("otype_label", c.get("otype", "—")),
            f"{c['sep_arcsec']:.2f}″" if c.get("sep_arcsec") is not None else "—",
            f"V={c['vmag']}" if c.get("vmag") is not None else "—",
            c.get("sp_type") or "—",
            c.get("catalog", "—"),
        ]
        for c in inside[:10]
    ]
    tables = [{
        "title": f"Objetos catalogados dentro del radio verificado ({rad_arcsec:.0f}″)",
        "headers": ["Identificador", "Tipo", "Separación esférica", "Magnitud", "Tipo espectral", "Catálogo"],
        "rows": table_rows,
    }] if table_rows else []

    limitations = []
    if data.get("foreground_star_caveat"):
        limitations.append(data["foreground_star_caveat"])
    if outside_nearby:
        limitations.append(
            f"Se excluyeron {len(outside_nearby)} candidato(s) cuyo centro supera el radio de búsqueda de {rad_arcsec:.0f}″."
        )
    if n_dups:
        limitations.append(f"Se eliminaron {n_dups} registro(s) duplicado(s) de catálogo.")

    if top:
        sp = f", de tipo espectral {top['sp_type']}" if top.get("sp_type") else ""
        dist = f" y a una distancia aproximada de {top['approx_distance_ly']} años luz" if top.get("approx_distance_ly") else ""
        fg = " Es una estrella de primer plano de nuestra galaxia, proyectada solo por línea de visión." if top.get("is_foreground_galactic_star") else ""
        speech = (
            f"En la región analizada, el objeto catalogado más cercano dentro del radio de {rad_arcsec:.0f} segundos de arco es "
            f"{top['main_id']}, clasificado como {top.get('otype_label', 'fuente astronómica')}{sp}{dist}, a {top['sep_arcsec']:.1f} segundos de arco del centro.{fg}"
        )
    else:
        speech = f"No encontré ningún objeto catalogado cuyo centro esté dentro del radio de {rad_arcsec:.0f} segundos de arco en los catálogos consultados."

    brief = (
        f"[SIPE · Identificación posicional verificada] Centro ICRS ({ra0}, {dec0}), radio estricto {rad_arcsec:.0f}″. "
        f"Objetos dentro del radio={len(inside)} (excluidos fuera de radio={len(outside_nearby)}). "
        + (f"Principal: {top['main_id']} ({top.get('otype_label')}, sep={top['sep_arcsec']}″, sp={top.get('sp_type','')}, V={top.get('vmag')}, dist_al={top.get('approx_distance_ly')}). " if top else "Sin objeto dentro del radio. ")
        + (data.get("foreground_star_caveat") or "")
    )
    card = {
        "summary": speech,
        "key_findings": [f"{c['main_id']} ({c.get('otype_label','')}) a {c['sep_arcsec']:.1f}″" for c in inside[:5]],
        "physical_magnitudes": [
            {"label": "Centro ICRS", "value": f"AR {ra0}°, Dec {dec0}°"},
            {"label": "Radio verificado", "value": f"{rad_arcsec:.0f}″ ({rad_arcsec/60.0:.2f}′)"},
            {"label": "Coincidencias dentro del radio", "value": str(len(inside))},
        ],
        "equations": [],
        "charts": [],
        "tables": tables,
        "methodology": "Búsqueda cónica en catálogos SIMBAD/VizieR (Bright Star, Hipparcos, NGC 2000.0, ATNF) con verificación geométrica esférica (Haversine) y deduplicación.",
        "sources": [c["name"] for c in (data.get("catalogs_queried") or []) if c.get("ok")],
        "limitations": limitations,
        "raw_data_expandable": {"inside_radius": inside[:12], "excluded_outside_radius": outside_nearby[:6]},
    }
    return ProcessedScientificResult(
        tool_name=tool_name,
        domain="astronomy_catalog",
        ok=True,
        scientific_brief=brief,
        speech_summary=speech,
        structured_card=card,
        tables=tables,
        limitations=limitations,
        provenance=data.get("provenance") or {},
        raw_data=data,
    )


def _process_spectrum_or_kronox(tool_name: str, data: dict[str, Any], raw_summary: str) -> ProcessedScientificResult:
    charts: list[dict[str, Any]] = []
    tables: list[dict[str, Any]] = []
    limitations: list[str] = []

    spec_pts_raw = data.get("spectrum") or (data.get("spectrum_data") or {}).get("spectrum") or data.get("region_mean_spectrum") or []
    units = data.get("bunit") or data.get("units") or "MJy/sr"
    spec_kind = data.get("spectrum_kind") or "Espectro calibrado SPHEREx"
    prov_label = data.get("provenance_label") or (data.get("provenance") or {}).get("mission") or "NASA/IPAC IRSA / SPHEREx"

    chart_pts = []
    for p in spec_pts_raw:
        f_val = p.get("flux_mjy_sr") if p.get("flux_mjy_sr") is not None else (p.get("flux_mjy") if p.get("flux_mjy") is not None else p.get("flux"))
        s_val = p.get("sigma_mjy_sr") if p.get("sigma_mjy_sr") is not None else (p.get("sigma_mjy") if p.get("sigma_mjy") is not None else p.get("sigma"))
        chart_pts.append({
            "wave_um": p.get("wave_um"),
            "flux": f_val,
            "sigma": s_val,
            "band": p.get("band") or p.get("filter") or "",
            "masked": bool(p.get("masked")),
        })

    if isinstance(data.get("chart"), dict) and data["chart"].get("ok") and data["chart"].get("svg"):
        charts.append(data["chart"])
    elif len([p for p in chart_pts if p.get("flux") is not None]) >= 2:
        sky = data.get("sky") or data.get("center_sky") or {}
        sub_txt = f"AR {sky.get('ra_deg')}°, Dec {sky.get('dec_deg')}° · {spec_kind}" if sky.get("ra_deg") is not None else spec_kind
        ref_marks = [r for r in (data.get("reference_positions") or []) if "Máx." in str(r.get("status") or "")]
        svg_chart = render_spectrum_svg(
            chart_pts,
            title=data.get("chart_title") or "Espectro / SED de la región seleccionada",
            y_label="Flujo / Brillo superficial" if "sr" in str(units) else "Densidad de flujo",
            units=str(units),
            provenance=str(prov_label),
            subtitle=sub_txt,
            reference_markers=ref_marks,
            gap_threshold_um=3.8 if data.get("mode") == "multiband_photometric_sed" else 0.65,
        )
        if svg_chart.get("ok"):
            charts.append(svg_chart)

    # Histograma de similitud coseno si proviene de E1
    sim_hist = data.get("similarity_histogram") or (data.get("e1") or {}).get("similarity_histogram")
    if isinstance(sim_hist, dict) and sim_hist.get("counts") and sim_hist.get("edges"):
        thr = data.get("threshold") if data.get("threshold") is not None else (data.get("e1") or {}).get("threshold")
        h_chart = render_histogram_svg(
            sim_hist["counts"],
            sim_hist["edges"],
            title="Distribución de similitud coseno en espacio latente E1",
            threshold=float(thr) if thr is not None else None,
            provenance="Modelo latente Kronox E1 (64D)",
        )
        if h_chart.get("ok"):
            charts.append(h_chart)

    valid_pts = [p for p in chart_pts if p.get("flux") is not None and p.get("wave_um") is not None]
    peak = max(valid_pts, key=lambda p: float(p["flux"])) if valid_pts else None
    trough = min(valid_pts, key=lambda p: float(p["flux"])) if valid_pts else None

    magnitudes = []
    if valid_pts:
        magnitudes.append({"label": "Canales válidos", "value": f"{len(valid_pts)} (rango {min(float(p['wave_um']) for p in valid_pts):.2f}–{max(float(p['wave_um']) for p in valid_pts):.2f} µm)"})
    if peak:
        magnitudes.append({"label": "Máximo de intensidad", "value": f"{float(peak['flux']):.4g} {units} en {float(peak['wave_um']):.3f} µm ({peak.get('band') or 'banda'})"})
    if trough:
        magnitudes.append({"label": "Mínimo de intensidad", "value": f"{float(trough['flux']):.4g} {units} en {float(trough['wave_um']):.3f} µm"})
    if data.get("matched_pixels") is not None:
        magnitudes.append({"label": "Píxeles con similitud sobre umbral", "value": f"{data['matched_pixels']} px ({data.get('matched_area_arcsec2')} arcsec²)"})

    if valid_pts:
        tables.append({
            "title": f"Valores calibrados del espectro ({units})",
            "headers": ["Banda / Canal", "λ (µm)", f"Flujo ({units})", "Incertidumbre (±1σ)"],
            "rows": [
                [
                    p.get("band") or "—",
                    f"{float(p['wave_um']):.3f}",
                    f"{float(p['flux']):.4g}",
                    f"{float(p['sigma']):.4g}" if p.get("sigma") is not None else "—",
                ]
                for p in valid_pts[:18]
            ],
        })

    if data.get("sed_caveat"):
        limitations.append(str(data["sed_caveat"]))
    if data.get("scientific_note"):
        limitations.append(str(data["scientific_note"]))
    if data.get("reference_positions_note"):
        limitations.append(str(data["reference_positions_note"]))
    if not limitations:
        limitations.append("Un máximo local en espectrofotometría de baja resolución (R≈35–130) o SED multibanda no confirma por sí solo una especie química sin análisis de líneas y relación señal a ruido.")

    speech = raw_summary
    if peak and len(valid_pts) >= 2 and not raw_summary:
        speech = (
            f"Extraje {len(valid_pts)} bandas calibradas entre {min(float(p['wave_um']) for p in valid_pts):.2f} y {max(float(p['wave_um']) for p in valid_pts):.2f} micrómetros. "
            f"El pico principal aparece cerca de {float(peak['wave_um']):.2f} micrómetros con {float(peak['flux']):.3g} {units}. La gráfica y la tabla ya están visibles en tu tarjeta."
        )

    card = {
        "summary": speech,
        "key_findings": [f"{m['label']}: {m['value']}" for m in magnitudes],
        "physical_magnitudes": magnitudes,
        "equations": [],
        "charts": charts,
        "tables": tables,
        "methodology": f"Extracción científica calibrada ({spec_kind}) con preservación de unidades ({units}), incertidumbres y cortes reales de cobertura.",
        "sources": [str(prov_label)],
        "limitations": limitations,
        "raw_data_expandable": {"valid_channels": len(valid_pts), "units": units, "dataset": data.get("dataset_id") or data.get("collection") or ""},
    }
    return ProcessedScientificResult(
        tool_name=tool_name,
        domain="astronomy_spectroscopy",
        ok=True,
        scientific_brief=f"[SIPE · Espectro/Kronox procesado] {raw_summary} | Canales={len(valid_pts)}, gráfica_SVG={'sí' if charts else 'no'}.",
        speech_summary=speech,
        structured_card=card,
        charts=charts,
        tables=tables,
        limitations=limitations,
        provenance=data.get("provenance") or {},
        raw_data=data,
    )


def _process_archive_observations(tool_name: str, data: dict[str, Any], raw_summary: str) -> ProcessedScientificResult:
    obs = list(data.get("observations") or [])
    det_cov = data.get("detector_coverage") or {}
    prod_sum = data.get("product_summary") or {}

    magnitudes = [{"label": "Observaciones localizadas", "value": str(data.get("count") or len(obs))}]
    if det_cov:
        avail_dets = [k for k, v in det_cov.items() if v.get("status") == "DISPONIBLE"]
        miss_dets = [k for k, v in det_cov.items() if v.get("status") != "DISPONIBLE"]
        magnitudes.append({"label": "Detectores SPHEREx con cobertura", "value": ", ".join(avail_dets) or "Ninguno"})
        if miss_dets:
            magnitudes.append({"label": "Detectores SIN COBERTURA", "value": ", ".join(miss_dets)})
    if prod_sum:
        magnitudes.append({"label": "Imágenes calibradas (I2D/DRZ)", "value": str(prod_sum.get("images_i2d_drz", 0))})
        n_sp = prod_sum.get("spectra_x1d", 0) + prod_sum.get("spectra_s2d", 0) + prod_sum.get("spectra_s3d", 0)
        magnitudes.append({"label": "Espectros calibrados (X1D/S2D/S3D)", "value": str(n_sp)})

    table_rows = [
        [
            str(o.get("obs_id") or "")[:34],
            str(o.get("instrument") or o.get("collection") or "—"),
            str(o.get("filters") or o.get("wavelength_um") or "—"),
            f"D{o['detector']}" if o.get("detector") is not None else str(o.get("subgroup") or o.get("dataproduct_type") or "—"),
            str(o.get("data_rights") or "PUBLIC"),
        ]
        for o in obs[:10]
    ]
    tables = [{
        "title": f"Productos observacionales reales ({data.get('mission') or data.get('collection') or 'Archivo'})",
        "headers": ["ID observación", "Instrumento", "Filtro / λ", "Det. / Producto", "Acceso"],
        "rows": table_rows,
    }] if table_rows else []

    limitations = []
    if data.get("spectrum_availability_note"):
        limitations.append(str(data["spectrum_availability_note"]))
    limitations.append("La localización de archivos FITS en un archivo público no equivale por sí sola a un espectro calibrado extraído hasta procesar las extensiones científicas.")

    card = {
        "summary": raw_summary,
        "key_findings": [f"{m['label']}: {m['value']}" for m in magnitudes],
        "physical_magnitudes": magnitudes,
        "equations": [],
        "charts": [],
        "tables": tables,
        "methodology": f"Consulta oficial a archivo astronómico ({data.get('collection') or data.get('mission') or tool_name}) filtrada por posición ICRS y derechos públicos.",
        "sources": [(data.get("provenance") or {}).get("mission") or tool_name],
        "limitations": limitations,
        "raw_data_expandable": {"count": len(obs), "collection": data.get("collection") or data.get("mission") or ""},
    }
    return ProcessedScientificResult(
        tool_name=tool_name,
        domain="astronomy_archive",
        ok=bool(data.get("ok", True)),
        scientific_brief=f"[SIPE · Archivo procesado] {raw_summary}",
        speech_summary=raw_summary,
        structured_card=card,
        tables=tables,
        limitations=limitations,
        provenance=data.get("provenance") or {},
        raw_data=data,
    )


def _process_general_science(tool_name: str, data: dict[str, Any], raw_summary: str) -> ProcessedScientificResult:
    """Adaptador universal no astronómico (Mecánica de Fluidos, Simulaciones N-cuerpos/Física, CAS, Robótica HIL)."""
    domain = "general_science"
    magnitudes: list[dict[str, str]] = []
    limitations: list[str] = []

    if tool_name.startswith("fluid."):
        domain = "fluid_mechanics"
        f1 = data.get("fluid_1d") or data
        op = f1.get("operating_point") or {}
        npsh = f1.get("npsh") or {}
        if op.get("q_l_s") is not None:
            magnitudes.append({"label": "Caudal de operación", "value": f"{op['q_l_s']} L/s ({op.get('q_m3_h')} m³/h)"})
        if op.get("h_op_m") is not None:
            magnitudes.append({"label": "Altura dinámica total", "value": f"{op['h_op_m']} m"})
        if npsh.get("margin_m") is not None:
            magnitudes.append({"label": "Margen NPSH (NPSHa − NPSHr)", "value": f"{npsh['margin_m']} m"})
        limitations.append("Hidráulica 1D estacionaria incompresible con factor de fricción Darcy–Weisbach/Colebrook; no modela transitorios de golpe de ariete.")
    elif tool_name.startswith("simulation."):
        domain = "physics_simulation"
        cm = data.get("computed_metrics") or {}
        for k, v in list(cm.items())[:6]:
            magnitudes.append({"label": str(k).replace("_", " "), "value": str(v)})
        limitations.append("Los resultados dependen del paso de integración, condiciones iniciales y régimen de validez del modelo físico.")

    card = {
        "summary": raw_summary,
        "key_findings": [f"{m['label']}: {m['value']}" for m in magnitudes],
        "physical_magnitudes": magnitudes,
        "equations": [],
        "charts": [],
        "tables": [],
        "methodology": f"Ejecución determinista de herramienta científica `{tool_name}`.",
        "sources": [tool_name],
        "limitations": limitations,
        "raw_data_expandable": {k: v for k, v in data.items() if k not in ("svg", "playback", "overlay_png_data_url")} if isinstance(data, dict) else {},
    }
    return ProcessedScientificResult(
        tool_name=tool_name,
        domain=domain,
        ok=bool(data.get("ok", True)) if isinstance(data, dict) else True,
        scientific_brief=f"[SIPE · {domain}] {raw_summary}",
        speech_summary=raw_summary,
        structured_card=card,
        limitations=limitations,
        raw_data=data if isinstance(data, dict) else {},
    )


def process_tool_result(
    tool_name: str,
    tool_result: dict[str, Any],
) -> ProcessedScientificResult:
    """Punto de entrada universal de SIPE: transforma cualquier salida cruda en conocimiento científico estructurado."""
    data = tool_result.get("data") if isinstance(tool_result.get("data"), dict) else {}
    summary = str(tool_result.get("summary") or tool_result.get("error") or "").strip()
    if not tool_result.get("ok", True):
        return ProcessedScientificResult(
            tool_name=tool_name,
            domain="error",
            ok=False,
            scientific_brief=f"[SIPE · Fallo en {tool_name}] {summary}",
            speech_summary=summary,
            structured_card={"summary": summary, "limitations": [summary]},
            limitations=[summary],
            raw_data=data,
        )

    t = (tool_name or "").strip().lower()
    if t == "astro.query_gaia" or ("sources" in data and "reliable_3d_sources" in data):
        return _process_gaia(tool_name, data, summary)
    if t == "astro.identify_at_position" or ("under_crosshair" in data and "field_candidates" in data):
        return _process_identify(tool_name, data, summary)
    if t in {
        "astro.extract_spectrum", "astro.extract_region_spectrum",
        "astro.kronox_e1", "astro.kronox_auto_analyze", "astro.kronox_compare",
    } or "spectrum" in data or "region_mean_spectrum" in data or "similarity_histogram" in data:
        return _process_spectrum_or_kronox(tool_name, data, summary)
    if t in {"astro.query_irsa", "astro.query_mast"} or "observations" in data:
        return _process_archive_observations(tool_name, data, summary)
    return _process_general_science(tool_name, data, summary)
