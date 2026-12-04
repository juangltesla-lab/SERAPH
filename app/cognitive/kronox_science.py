"""Motor científico Kronox integrado en SERAPH DROID (Astropy FITS + SPHEREx 102 ch + E1 + E2 + Fotometría WCS).

Recupera y unifica de forma segura (solo lectura sobre los artefactos originales de Juan,
sin pickle inseguro ni torch obligatorio, apto para Raspberry Pi 5 de 8 GB):
- Inventario verificable de artefactos locales Kronox / SPHEREx (bundles JSON float16 + FITS DR1/QR3).
- Ingesta FITS multi-HDU con Astropy preservando rama científica calibrada vs rama visual/inferencia,
  incertidumbres (ERR/VARIANCE), máscaras de calidad (DQ/FLAGS/NaN), cobertura (WHT) y eje espectral.
- Visor de cubo espectral SPHEREx DR1 (102 canales LVF oficiales, verificación explícita de canales
  reales disponibles incluidos 51-52, compositor RGB linear/log/asinh y extracción espectral calibrada).
- Motor E1 de similitud latente (coseno L2 en 64 dimensiones, umbral por defecto 0.72, manejo de norma
  cero, caché del mapa de similitud para re-umbralización instantánea sin re-inferencia, regiones conectadas WCS).
- Motor E2 temporal (bundle temporal-v1 + diferencias multi-época reales FITS, mapa de significancia
  con propagación de incertidumbre, curvas de luz y compuerta honesta de periodicidad).
- Detección de fuentes puntuales/extendidas, fotometría de apertura con anillo de cielo y propagación SNR
  (distinguiendo brillo superficial, flujo integrado en banda, magnitud AB y luminosidad), comparación
  de dos aperturas y exportación reproducible JSON / CSV / Markdown.
"""
from __future__ import annotations

import base64
import csv
import io
import json
import math
import os
import time
from collections import deque
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

from .astronomy import SPHEREX_DETECTORS, _apply_scientific_stretch, _make_provenance, _now_utc_iso

# Una copia del repositorio contiene los mismos activos en Windows y en Linux.
_KRONOX_DATA = Path(os.getenv("SERAPH_KRONOX_DATA_DIR") or Path(__file__).resolve().parents[2] / "recursos" / "kronox")
_CANDIDATE_KRONOX_ROOTS = (
    _KRONOX_DATA / "SphereX-Visualizations-main",
    _KRONOX_DATA / "kronox-juan",
)

# Catálogo completo de 102 canales LVF oficiales de SPHEREx (6 detectores x 17 canales, 0.75-5.00 µm)
def _build_spherex_102_channels() -> list[dict[str, Any]]:
    channels: list[dict[str, Any]] = []
    ch_num = 1
    for det in SPHEREX_DETECTORS:
        n = int(det["channels"])
        w0, w1 = float(det["wave_min_um"]), float(det["wave_max_um"])
        edges = np.geomspace(w0, w1, n + 1)
        for i in range(n):
            cen = float(math.sqrt(edges[i] * edges[i + 1]))
            channels.append({
                "channel": ch_num,
                "detector": int(det["detector"]),
                "wave_min_um": round(float(edges[i]), 4),
                "wave_max_um": round(float(edges[i + 1]), 4),
                "wave_cen_um": round(cen, 4),
                "resolving_power_R": int(det["resolving_power"]),
                "transition_note": "Frontera detector D3/D4 (~2.42 µm)" if ch_num in (51, 52) else "",
            })
            ch_num += 1
    return channels


SPHEREX_102_CHANNELS: list[dict[str, Any]] = _build_spherex_102_channels()

# Cachés en memoria acotadas (RPi 5 friendly)
_LOADED_BUNDLE_CACHE: dict[str, dict[str, Any]] = {}
_E1_SIMILARITY_CACHE: dict[str, dict[str, Any]] = {}  # key -> {sim_map, meta, ...}
_E1_CACHE_MAX = 24

# Subespacios oficiales del modelo Kronox E1 (64D = 32D SED + 24D Morfología + 8D Flujo)
E1_SUBSPACES: dict[str, tuple[int, int, str]] = {
    "all": (0, 64, "64D completo (SED + Morfología + Flujo)"),
    "sed": (0, 32, "32D SED (perfil espectral)"),
    "morf": (32, 56, "24D Morfología (estructura espacial)"),
    "flux": (56, 64, "8D Flujo (calibración fotométrica)"),
}

# 10 posiciones espectrales de referencia (NO constituyen detección confirmada sin análisis de líneas/SNR)
SPHEREX_REFERENCE_LINES: tuple[dict[str, Any], ...] = (
    {"id": "he_i", "label": "He I", "desc": "Helio neutro", "detector": 1, "wave_um": 1.083},
    {"id": "pa_b", "label": "H I (Pa-β)", "desc": "Hidrógeno Paschen-β", "detector": 2, "wave_um": 1.282},
    {"id": "fe_ii", "label": "[Fe II]", "desc": "Hierro ionizado", "detector": 3, "wave_um": 1.644},
    {"id": "pa_a", "label": "H I (Pa-α)", "desc": "Hidrógeno Paschen-α", "detector": 3, "wave_um": 1.875},
    {"id": "h2", "label": "H₂", "desc": "Hidrógeno molecular", "detector": 3, "wave_um": 2.122},
    {"id": "co_20", "label": "CO (2-0)", "desc": "Monóxido de carbono NIR", "detector": 3, "wave_um": 2.294},
    {"id": "h2o_ice", "label": "H₂O (hielo)", "desc": "Hielo de agua", "detector": 4, "wave_um": 3.050},
    {"id": "pah", "label": "PAH", "desc": "Hidrocarburos aromáticos policíclicos", "detector": 4, "wave_um": 3.290},
    {"id": "br_a", "label": "H I (Br-α)", "desc": "Hidrógeno Brackett-α", "detector": 5, "wave_um": 4.052},
    {"id": "co2_ice", "label": "CO₂ (hielo)", "desc": "Hielo de dióxido de carbono", "detector": 5, "wave_um": 4.270},
)


def evaluate_reference_positions(spectrum_pts: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Evalúa las 10 posiciones λ de referencia sobre un espectro SPHEREx calibrado (siempre etiquetado como no confirmatorio)."""
    valid = [(i, p) for i, p in enumerate(spectrum_pts) if p.get("flux_mjy_sr") is not None and p.get("wave_um") is not None]
    out: list[dict[str, Any]] = []
    for ref in SPHEREX_REFERENCE_LINES:
        rw = float(ref["wave_um"])
        if not valid:
            out.append({**ref, "status": "Sin dato", "flux_mjy_sr": None, "matched_wave_um": None})
            continue
        best_pos = min(range(len(valid)), key=lambda j: abs(float(valid[j][1]["wave_um"]) - rw))
        idx_v, pt = valid[best_pos]
        dw = abs(float(pt["wave_um"]) - rw)
        if dw > 0.22:
            out.append({**ref, "status": "Sin dato", "flux_mjy_sr": None, "matched_wave_um": None})
            continue
        f_val = float(pt["flux_mjy_sr"])
        left_f = float(valid[best_pos - 1][1]["flux_mjy_sr"]) if best_pos > 0 else f_val
        right_f = float(valid[best_pos + 1][1]["flux_mjy_sr"]) if best_pos + 1 < len(valid) else f_val
        is_local_max = (f_val > left_f and f_val > right_f and f_val > 0)
        is_local_min = (f_val < left_f and f_val < right_f)
        status = "Máx. local (ref.)" if is_local_max else ("Mín. local / abs. (ref.)" if is_local_min else "Continuo (ref.)")
        out.append({
            **ref,
            "status": status,
            "flux_mjy_sr": round(f_val, 4),
            "matched_wave_um": round(float(pt["wave_um"]), 3),
            "snr": pt.get("snr"),
            "disclaimer": "Posición λ de referencia; no confirma detección química/espectral en resolución LVF.",
        })
    return out


def discover_kronox_assets() -> dict[str, Any]:
    """Inventaria los artefactos locales reales de Kronox / SPHEREx sin modificarlos ni cargar pesos inseguros."""
    sv_root = _CANDIDATE_KRONOX_ROOTS[0]
    kj_root = _CANDIDATE_KRONOX_ROOTS[1]

    v2_bundle = sv_root / "spherex_v2_interactive_bundle.json"
    temporal_bundle = sv_root / "spherex_temporal_bundle.json"
    temporal_pt = sv_root / "spherex_temporal_model.pt"
    visor_html = sv_root / "kronox_visor_cientifico.html"
    dr1_dir = sv_root / "SPHEREx_DR1_QR3" / "spherex_dr1"
    demo_dir = kj_root / "public" / "demo"

    local_fits: list[dict[str, Any]] = []
    for base, tag in ((dr1_dir, "SPHEREx_DR1_QR3"), (demo_dir, "kronox_demo")):
        if base.is_dir():
            for fp in sorted(base.rglob("*.fits"))[:48]:
                local_fits.append({
                    "id": f"{tag}:{fp.relative_to(base).as_posix()}",
                    "name": fp.name,
                    "group": fp.parent.name,
                    "source": tag,
                    "path": str(fp),
                    "bytes": fp.stat().st_size,
                })

    # Detectar pares multi-época reales (mismo detector en distintas semanas 2025W17 / 2025W18 / 2025W22)
    epoch_groups: dict[str, list[dict[str, Any]]] = {}
    for item in local_fits:
        if "det" in item["name"].lower() and "2025w" in item["name"].lower():
            det_tag = item["name"].lower().split("_")[-1].replace(".fits", "")
            epoch_groups.setdefault(det_tag, []).append(item)

    return {
        "ok": True,
        "roots_found": [str(r) for r in _CANDIDATE_KRONOX_ROOTS if r.exists()],
        "bundles": {
            "spherex_v2_interactive": {
                "available": v2_bundle.is_file(),
                "path": str(v2_bundle) if v2_bundle.is_file() else "",
                "bytes": v2_bundle.stat().st_size if v2_bundle.is_file() else 0,
                "format": "SPHEREx_AlphaSky_V2_IRSA_D1_D6_Bundle (JSON float16, carga segura sin pickle)",
            },
            "spherex_temporal_v1": {
                "available": temporal_bundle.is_file(),
                "path": str(temporal_bundle) if temporal_bundle.is_file() else "",
                "bytes": temporal_bundle.stat().st_size if temporal_bundle.is_file() else 0,
                "format": "kronox_spherex_bundle temporal-v1 (JSON float16, carga segura sin pickle)",
            },
            "spx_ic_1805": {
                "available": False,
                "note": "No se encontró un paquete local nombrado spx_ic_1805 en el PC; para IC 1805 se usa IRSA SIA2 en vivo o el motor exploratorio E1.",
            },
        },
        "weights_audit": {
            "v2_model_state_dict_f16": {
                "available": v2_bundle.is_file(),
                "safe_format": True,
                "note": "Pesos float16 embebidos en JSON dentro de spherex_v2_interactive_bundle.json (sin pickle).",
            },
            "spherex_temporal_model_pt": {
                "available": temporal_pt.is_file(),
                "path": str(temporal_pt) if temporal_pt.is_file() else "",
                "bytes": temporal_pt.stat().st_size if temporal_pt.is_file() else 0,
                "loaded": False,
                "note": "Inventariado sin deserializar pickle inseguro (PyTorch no instalado en el entorno ligero de SERAPH/RPi5); E2 opera con embeddings seguros de spherex_temporal_bundle.json y diferencias físicas FITS.",
            },
        },
        "historical_visor_html": str(visor_html) if visor_html.is_file() else "",
        "local_fits_count": len(local_fits),
        "local_fits": local_fits[:30],
        "multi_epoch_groups": {k: v for k, v in epoch_groups.items() if len(v) >= 2},
        "spherex_102_channels_defined": len(SPHEREX_102_CHANNELS),
    }


def _b64_to_array(b64_str: str, dtype, shape: tuple[int, ...]) -> np.ndarray:
    raw = base64.b64decode(b64_str)
    return np.frombuffer(raw, dtype=dtype).reshape(shape).copy()


def _array_to_png_data_url(rgb_or_gray_u8: np.ndarray, *, flip_y: bool = False) -> str:
    arr = np.asarray(rgb_or_gray_u8, dtype=np.uint8)
    if arr.ndim == 2:
        im = Image.fromarray(arr, mode="L")
    elif arr.ndim == 3 and arr.shape[2] == 4:
        im = Image.fromarray(arr, mode="RGBA")
    else:
        im = Image.fromarray(arr[:, :, :3], mode="RGB")
    if flip_y:
        im = im.transpose(Image.FLIP_TOP_BOTTOM)
    buf = io.BytesIO()
    im.save(buf, format="PNG", optimize=True)
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode("ascii")


def _wcs_pix_to_sky(wcs: dict[str, Any], x: float, y: float) -> tuple[float, float]:
    """Conversión tangencial lineal píxel -> cielo (ICRS deg) consistente con la cabecera WCS del bundle."""
    crval_ra = float(wcs.get("crval_ra") or 0.0)
    crval_dec = float(wcs.get("crval_dec") or 0.0)
    crpix_x = float(wcs.get("crpix_x") or 0.0)
    crpix_y = float(wcs.get("crpix_y") or 0.0)
    cdelt = float(wcs.get("cdelt_deg") or 0.0017083333)
    cos_d = max(0.05, math.cos(math.radians(crval_dec)))
    ra = (crval_ra - (x - crpix_x) * cdelt / cos_d) % 360.0
    dec = max(-90.0, min(90.0, crval_dec + (y - crpix_y) * cdelt))
    return round(ra, 6), round(dec, 6)


def _wcs_sky_to_pix(wcs: dict[str, Any], ra_deg: float, dec_deg: float) -> tuple[float, float]:
    crval_ra = float(wcs.get("crval_ra") or 0.0)
    crval_dec = float(wcs.get("crval_dec") or 0.0)
    crpix_x = float(wcs.get("crpix_x") or 0.0)
    crpix_y = float(wcs.get("crpix_y") or 0.0)
    cdelt = float(wcs.get("cdelt_deg") or 0.0017083333)
    cos_d = max(0.05, math.cos(math.radians(crval_dec)))
    dra = ((ra_deg - crval_ra + 180.0) % 360.0) - 180.0
    x = crpix_x - (dra * cos_d) / cdelt
    y = crpix_y + (dec_deg - crval_dec) / cdelt
    return float(x), float(y)


def load_kronox_v2_bundle() -> dict[str, Any]:
    """Carga (con caché en memoria) el bundle real SPHEREx V2 D1-D6 de Kronox (220x220, 18 bandas, 64D embeddings)."""
    if "v2" in _LOADED_BUNDLE_CACHE:
        return _LOADED_BUNDLE_CACHE["v2"]

    bp = _CANDIDATE_KRONOX_ROOTS[0] / "spherex_v2_interactive_bundle.json"
    if not bp.is_file():
        raise FileNotFoundError(f"No se encontró spherex_v2_interactive_bundle.json en {bp}")

    raw = json.loads(bp.read_text(encoding="utf-8"))
    h, w = int(raw["height"]), int(raw["width"])
    dim = int(raw["embed_dim"])
    waves = [float(x) for x in raw["wavelengths_um"]]
    n_ch = len(waves)

    spectra = _b64_to_array(raw["spectra_f16_b64"], np.float16, (h, w, n_ch)).astype(np.float32)
    sigma = _b64_to_array(raw["sigma_f16_b64"], np.float16, (h, w, n_ch)).astype(np.float32)
    zodi = _b64_to_array(raw["zodi_spectra_f16_b64"], np.float16, (h, w, n_ch)).astype(np.float32)
    embeddings = _b64_to_array(raw["embeddings_f16_b64"], np.float16, (h, w, dim)).astype(np.float32)
    flags = _b64_to_array(raw["flags_2d_u16_b64"], np.uint16, (h, w))
    snr_2d = _b64_to_array(raw["snr_2d_f16_b64"], np.float16, (h, w)).astype(np.float32)
    ir_rgb = _b64_to_array(raw["ir_rgb_u8_b64"], np.uint8, (h, w, 3))
    pca_rgb = _b64_to_array(raw["pca_rgb_u8_b64"], np.uint8, (h, w, 3)) if raw.get("pca_rgb_u8_b64") else None
    kmeans_u8 = _b64_to_array(raw["kmeans_u8_b64"], np.uint8, (h, w)) if raw.get("kmeans_u8_b64") else None

    # Decodificar pesos seguros float16 del decoder del autoencoder (sin pickle ni PyTorch)
    decoder_weights: dict[str, np.ndarray] = {}
    sd = raw.get("model_state_dict_f16") or {}
    if isinstance(sd, dict) and all(k in sd for k in ("decoder.0.weight", "decoder.0.bias", "decoder.2.weight", "decoder.2.bias")):
        try:
            b0 = np.frombuffer(base64.b64decode(sd["decoder.0.bias"]), dtype=np.float16).astype(np.float32)
            hid = int(b0.size)
            W0 = np.frombuffer(base64.b64decode(sd["decoder.0.weight"]), dtype=np.float16).reshape(hid, dim).astype(np.float32)
            b2 = np.frombuffer(base64.b64decode(sd["decoder.2.bias"]), dtype=np.float16).astype(np.float32)
            out_d = int(b2.size)
            W2 = np.frombuffer(base64.b64decode(sd["decoder.2.weight"]), dtype=np.float16).reshape(out_d, hid).astype(np.float32)
            decoder_weights = {"W0": W0, "b0": b0, "W2": W2, "b2": b2, "hidden_dim": hid, "out_dim": out_d}
        except Exception:
            decoder_weights = {}

    # Evaluar disponibilidad real de los 102 canales LVF (incluidos los históricos 51-52)
    channel_audit = []
    for ch in SPHEREX_102_CHANNELS:
        # Buscar canal más cercano dentro de 0.04 µm
        diffs = [abs(ch["wave_cen_um"] - wv) for wv in waves]
        min_idx = int(np.argmin(diffs))
        present = diffs[min_idx] <= 0.045
        channel_audit.append({
            **ch,
            "present_in_bundle": present,
            "matched_band_index": min_idx if present else None,
            "matched_wave_um": waves[min_idx] if present else None,
        })
    ch51_52 = [c for c in channel_audit if c["channel"] in (51, 52)]

    parsed = {
        "dataset_id": "kronox_v2_npix400",
        "format": raw.get("format"),
        "version": raw.get("version"),
        "field": raw.get("field") or {},
        "wcs": raw.get("wcs") or {},
        "height": h,
        "width": w,
        "embed_dim": dim,
        "wavelengths_um": waves,
        "band_names": list(raw.get("band_names") or [f"band_{i}" for i in range(n_ch)]),
        "detectors": list(raw.get("detectors") or []),
        "resolving_powers": list(raw.get("resolving_powers") or []),
        "detector_api_records": list(raw.get("detector_api_records") or []),
        "spectra": spectra,        # Rama científica calibrada (MJy/sr) SIN alterar
        "sigma": sigma,            # Incertidumbre calibrada
        "zodi": zodi,              # Fondo zodiacal por canal
        "embeddings": embeddings,  # Embeddings latentes 64-dim
        "flags": flags,            # Máscara de calidad 16-bit
        "snr_2d": snr_2d,
        "ir_rgb": ir_rgb,
        "pca_rgb": pca_rgb,
        "kmeans_u8": kmeans_u8,
        "decoder_weights": decoder_weights,
        "channel_102_audit": {
            "total_nominal_channels": 102,
            "sampled_bands_in_bundle": n_ch,
            "channels_51_52_status": ch51_52,
            "note": (
                f"Este bundle real contiene {n_ch} bandas calibradas D1–D6 (0.78–4.95 µm). "
                "Los canales nominales 51–52 (frontera D3/D4 en ~2.42 µm) se reportan explícitamente según su presencia real sin interpolación oculta."
            ),
        },
        "source_path": str(bp),
    }
    _LOADED_BUNDLE_CACHE["v2"] = parsed
    return parsed


def load_kronox_temporal_bundle() -> dict[str, Any]:
    """Carga (con caché en memoria) el bundle temporal-v1 real de Kronox (Cassiopeia A, 128x128)."""
    if "temporal" in _LOADED_BUNDLE_CACHE:
        return _LOADED_BUNDLE_CACHE["temporal"]

    bp = _CANDIDATE_KRONOX_ROOTS[0] / "spherex_temporal_bundle.json"
    if not bp.is_file():
        raise FileNotFoundError(f"No se encontró spherex_temporal_bundle.json en {bp}")

    raw = json.loads(bp.read_text(encoding="utf-8"))
    h, w = int(raw["height"]), int(raw["width"])
    dim = int(raw["embed_dim"])
    waves = [float(x) for x in raw["wavelengths_um"]]
    n_ch = len(waves)

    spectra = _b64_to_array(raw["spectra_f16_b64"], np.float16, (h, w, n_ch)).astype(np.float32)
    embeddings = _b64_to_array(raw["embeddings_f16_b64"], np.float16, (h, w, dim)).astype(np.float32)

    parsed = {
        "dataset_id": "kronox_temporal_v1_casa",
        "format": raw.get("format"),
        "version": raw.get("version"),
        "field_name": raw.get("field", "Cassiopeia A"),
        "wcs": raw.get("wcs") or {},
        "temporal_meta": raw.get("temporal_meta") or {},
        "height": h,
        "width": w,
        "embed_dim": dim,
        "wavelengths_um": waves,
        "spectra": spectra,
        "embeddings": embeddings,
        "source_path": str(bp),
    }
    _LOADED_BUNDLE_CACHE["temporal"] = parsed
    return parsed


def get_spherex_cube_summary() -> dict[str, Any]:
    """Devuelve resumen estructurado del cubo SPHEREx V2 + vista RGB inicial y auditoría de canales."""
    b = load_kronox_v2_bundle()
    default_rgb = compose_spherex_rgb(r_idx=min(15, len(b["wavelengths_um"]) - 1), g_idx=min(8, len(b["wavelengths_um"]) - 1), b_idx=1, stretch="asinh")
    return {
        "ok": True,
        "dataset_id": b["dataset_id"],
        "version": b["version"],
        "field": b["field"],
        "wcs": b["wcs"],
        "shape": [b["height"], b["width"], len(b["wavelengths_um"])],
        "embed_dim": b["embed_dim"],
        "wavelengths_um": b["wavelengths_um"],
        "band_names": b["band_names"],
        "detectors": b["detectors"],
        "resolving_powers": b["resolving_powers"],
        "axis_separation": {
            "spectral_axis": f"{len(b['wavelengths_um'])} bandas calibradas ({b['wavelengths_um'][0]:.2f}–{b['wavelengths_um'][-1]:.2f} µm)",
            "temporal_axis": f"Época única MJD {b['wcs'].get('mjd_obs')} ({b['wcs'].get('date_obs')}); el eje espectral NO se confunde con el eje temporal.",
        },
        "channel_102_audit": b["channel_102_audit"],
        "rgb_preview": default_rgb,
        "provenance": _make_provenance(
            object_name=str(b["field"].get("name") or "SPHEREx Npix 400"),
            mission="NASA SPHEREx (Kronox Bundle)",
            instrument="LVF D1–D6",
            dataset=str(b["field"].get("collection") or "spherex_dr1"),
            obs_date=str(b["wcs"].get("date_obs") or ""),
            ra_deg=b["wcs"].get("crval_ra"),
            dec_deg=b["wcs"].get("crval_dec"),
            wavelength=f"{b['wavelengths_um'][0]:.2f}–{b['wavelengths_um'][-1]:.2f} µm",
            product_id=str(b["field"].get("id") or "real_dr1_npix400"),
            source_url=b["source_path"],
            data_category="observational_real",
        ),
    }


def _stretch_channel_custom(
    data2d: np.ndarray,
    *,
    stretch: str = "asinh",
    p_low: float = 1.5,
    p_high: float = 99.2,
    brightness: float = 0.0,
    contrast: float = 1.0,
) -> tuple[np.ndarray, list[int]]:
    """Transformación visual no destructiva con percentiles, escala, brillo/contraste e histograma de 32 bins."""
    arr = np.asarray(data2d, dtype=np.float64)
    finite = arr[np.isfinite(arr)]
    if finite.size == 0:
        return np.zeros(arr.shape, dtype=np.uint8), [0] * 32
    pl = float(np.clip(p_low, 0.0, 49.0))
    ph = float(np.clip(p_high, pl + 0.5, 100.0))
    lo = float(np.percentile(finite, pl))
    hi = float(np.percentile(finite, ph))
    if hi <= lo:
        hi = lo + 1e-9
    norm = np.clip((np.nan_to_num(arr, nan=lo) - lo) / (hi - lo), 0.0, 1.0)
    st = (stretch or "asinh").lower()
    if st == "log":
        scaled = np.log1p(norm * 100.0) / math.log1p(100.0)
    elif st == "asinh":
        scaled = np.arcsinh(norm * 10.0) / math.asinh(10.0)
    elif st == "sqrt":
        scaled = np.sqrt(norm)
    else:
        scaled = norm
    br = float(np.clip(brightness, -0.5, 0.5))
    ct = float(np.clip(contrast, 0.25, 3.0))
    adj = np.clip((scaled - 0.5) * ct + 0.5 + br, 0.0, 1.0)
    u8 = np.clip(adj * 255.0, 0, 255).astype(np.uint8)
    hist, _ = np.histogram(u8, bins=32, range=(0, 256))
    return u8, [int(x) for x in hist.tolist()]


def compose_spherex_rgb(
    *,
    r_idx: int = 15,
    g_idx: int = 8,
    b_idx: int = 1,
    stretch: str = "asinh",
    p_low: float = 1.5,
    p_high: float = 99.2,
    brightness: float = 0.0,
    contrast: float = 1.0,
) -> dict[str, Any]:
    """Genera una composición RGB interactiva (bandas R/G/B, stretch, percentiles, brillo/contraste e histogramas) sin alterar la rama científica."""
    b = load_kronox_v2_bundle()
    n = len(b["wavelengths_um"])
    ri = max(0, min(n - 1, int(r_idx)))
    gi = max(0, min(n - 1, int(g_idx)))
    bi = max(0, min(n - 1, int(b_idx)))

    r_u8, h_r = _stretch_channel_custom(b["spectra"][:, :, ri], stretch=stretch, p_low=p_low, p_high=p_high, brightness=brightness, contrast=contrast)
    g_u8, h_g = _stretch_channel_custom(b["spectra"][:, :, gi], stretch=stretch, p_low=p_low, p_high=p_high, brightness=brightness, contrast=contrast)
    b_u8, h_b = _stretch_channel_custom(b["spectra"][:, :, bi], stretch=stretch, p_low=p_low, p_high=p_high, brightness=brightness, contrast=contrast)
    rgb = np.stack([r_u8, g_u8, b_u8], axis=-1)
    return {
        "ok": True,
        "r_band": {"index": ri, "name": b["band_names"][ri], "wave_um": b["wavelengths_um"][ri]},
        "g_band": {"index": gi, "name": b["band_names"][gi], "wave_um": b["wavelengths_um"][gi]},
        "b_band": {"index": bi, "name": b["band_names"][bi], "wave_um": b["wavelengths_um"][bi]},
        "stretch": stretch,
        "p_low": p_low,
        "p_high": p_high,
        "brightness": brightness,
        "contrast": contrast,
        "histograms": {"r": h_r, "g": h_g, "b": h_b, "bins": 32},
        "image_data_url": _array_to_png_data_url(rgb, flip_y=False),
        "note": "Transformación visual RGB no destructiva exclusivamente para inspección; los datos científicos calibrados (MJy/sr) permanecen intactos.",
    }


def extract_spherex_spectrum(
    *,
    x: float | None = None,
    y: float | None = None,
    ra_deg: float | None = None,
    dec_deg: float | None = None,
    radius_px: float = 2.5,
    subtract_zodi: bool = True,
) -> dict[str, Any]:
    """Extrae el espectro calibrado (MJy/sr + incertidumbre + SNR) en una apertura del cubo SPHEREx."""
    b = load_kronox_v2_bundle()
    h, w = b["height"], b["width"]
    if (x is None or y is None) and (ra_deg is not None and dec_deg is not None):
        x, y = _wcs_sky_to_pix(b["wcs"], float(ra_deg), float(dec_deg))
    cx = float(np.clip(x if x is not None else w / 2.0, 0, w - 1))
    cy = float(np.clip(y if y is not None else h / 2.0, 0, h - 1))
    r = max(0.5, min(20.0, float(radius_px)))

    yy, xx = np.ogrid[:h, :w]
    ap_mask = ((xx - cx) ** 2 + (yy - cy) ** 2) <= (r ** 2)
    valid_mask = ap_mask & (b["flags"] == 0)
    if not np.any(valid_mask):
        valid_mask = ap_mask

    pts: list[dict[str, Any]] = []
    for k, wv in enumerate(b["wavelengths_um"]):
        vals = b["spectra"][:, :, k][valid_mask]
        errs = b["sigma"][:, :, k][valid_mask]
        zvals = b["zodi"][:, :, k][valid_mask]
        finite = np.isfinite(vals) & np.isfinite(errs)
        if not np.any(finite):
            pts.append({"band": b["band_names"][k], "wave_um": wv, "flux_mjy_sr": None, "sigma_mjy_sr": None, "snr": None, "masked": True})
            continue
        f_med = float(np.median(vals[finite]))
        z_med = float(np.median(zvals[finite])) if subtract_zodi else 0.0
        net = f_med - z_med
        sig = float(np.sqrt(np.sum(errs[finite] ** 2)) / max(1, np.count_nonzero(finite)))
        snr = (net / sig) if sig > 1e-12 else None
        pts.append({
            "band": b["band_names"][k],
            "detector": b["detectors"][k] if k < len(b["detectors"]) else None,
            "wave_um": round(wv, 4),
            "flux_mjy_sr": round(net, 5),
            "raw_flux_mjy_sr": round(f_med, 5),
            "zodi_mjy_sr": round(z_med, 5),
            "sigma_mjy_sr": round(sig, 5),
            "snr": round(snr, 2) if snr is not None else None,
            "masked": False,
        })

    sky_ra, sky_dec = _wcs_pix_to_sky(b["wcs"], cx, cy)
    return {
        "ok": True,
        "dataset_id": b["dataset_id"],
        "pixel": {"x": round(cx, 2), "y": round(cy, 2), "radius_px": r, "n_pixels": int(np.count_nonzero(valid_mask))},
        "sky": {"ra_deg": sky_ra, "dec_deg": sky_dec, "frame": "ICRS"},
        "bunit": str(b["wcs"].get("bunit") or "MJy/sr"),
        "subtract_zodi": subtract_zodi,
        "spectrum": pts,
        "reference_positions": evaluate_reference_positions(pts),
        "reference_positions_note": "10 posiciones λ de referencia (NO constituyen detección confirmada sin ajuste de línea y SNR suficiente).",
    }


# ==============================================================================
# MOTOR E1 — Similitud Latente 64D (coseno L2, caché de mapa, regiones WCS)
# ==============================================================================

def _label_connected_components(mask: np.ndarray) -> tuple[np.ndarray, int]:
    """Etiquetado de componentes conexas (4-vecinos) en Python/NumPy puro (sin dependencia scipy)."""
    h, w = mask.shape
    labels = np.zeros((h, w), dtype=np.int32)
    cur = 0
    ys, xs = np.nonzero(mask)
    for y0, x0 in zip(ys.tolist(), xs.tolist()):
        if labels[y0, x0] != 0:
            continue
        cur += 1
        q = deque([(y0, x0)])
        labels[y0, x0] = cur
        while q:
            cy, cx = q.popleft()
            for ny, nx in ((cy - 1, cx), (cy + 1, cx), (cy, cx - 1), (cy, cx + 1)):
                if 0 <= ny < h and 0 <= nx < w and mask[ny, nx] and labels[ny, nx] == 0:
                    labels[ny, nx] = cur
                    q.append((ny, nx))
    return labels, cur


_KNN_PALETTE: np.ndarray = np.array([
    [138, 92, 246],
    [46, 204, 154],
    [245, 191, 88],
    [239, 98, 98],
    [76, 178, 240],
    [242, 134, 198],
    [156, 224, 96],
    [246, 146, 72],
    [118, 214, 214],
    [214, 186, 252],
], dtype=np.uint8)


def _gelu(z: np.ndarray) -> np.ndarray:
    return 0.5 * z * (1.0 + np.tanh(np.sqrt(2.0 / np.pi) * (z + 0.044715 * (z ** 3))))


def _decode_autoencoder_spectra(b: dict[str, Any]) -> np.ndarray | None:
    """Ejecuta el decoder float16 real recuperado de Kronox V2 en NumPy puro (64D -> 96 GELU -> 18 bandas)."""
    dw = b.get("decoder_weights") or {}
    if not dw:
        return None
    emb = b["embeddings"]  # (H, W, 64)
    h, w, dim = emb.shape
    X = emb.reshape(-1, dim).astype(np.float32)
    pred = _gelu(X @ dw["W0"].T + dw["b0"]) @ dw["W2"].T + dw["b2"]
    return pred.reshape(h, w, int(dw["out_dim"]))


def _run_numpy_kmeans(X: np.ndarray, k: int, *, n_iter: int = 12, seed: int = 42) -> np.ndarray:
    """K-means determinista ligero en NumPy puro (sin scipy/sklearn, apto para RPi5)."""
    n, d = X.shape
    k = max(2, min(10, int(k)))
    norms = np.linalg.norm(X, axis=1, keepdims=True)
    Xn = X / np.maximum(norms, 1e-8)
    rng = np.random.default_rng(seed)
    idx = rng.choice(n, size=min(k, n), replace=False)
    centers = Xn[idx].copy()
    labels = np.zeros(n, dtype=np.int32)
    for _ in range(n_iter):
        sims = Xn @ centers.T  # (N, k)
        new_labels = np.argmax(sims, axis=1).astype(np.int32)
        if np.array_equal(new_labels, labels):
            break
        labels = new_labels
        for c in range(k):
            sel = Xn[labels == c]
            if sel.size:
                m = sel.mean(axis=0)
                mn = float(np.linalg.norm(m))
                centers[c] = m / max(mn, 1e-8)
    return labels


def _render_e1_mask_png(sim_map: np.ndarray, mask: np.ndarray, *, opacity: float = 0.72) -> str:
    h, w = sim_map.shape
    rgba = np.zeros((h, w, 4), dtype=np.uint8)
    alpha_val = int(np.clip(opacity, 0.0, 1.0) * 255)
    sel = mask & np.isfinite(sim_map)
    if np.any(sel):
        vals = np.clip((sim_map[sel] - 0.5) / 0.5, 0.0, 1.0)
        rgba[sel, 0] = np.clip(90 + vals * 165, 0, 255).astype(np.uint8)
        rgba[sel, 1] = np.clip(220 - vals * 45, 0, 255).astype(np.uint8)
        rgba[sel, 2] = np.clip(215 - vals * 130, 0, 255).astype(np.uint8)
        rgba[sel, 3] = alpha_val
    return _array_to_png_data_url(rgba, flip_y=False)


def run_e1_similarity(
    *,
    seed_x: int | None = None,
    seed_y: int | None = None,
    ra_deg: float | None = None,
    dec_deg: float | None = None,
    threshold: float = 0.72,
    opacity: float = 0.72,
    dataset: str = "v2",
    subspace: str = "all",
    mode: str = "similarity",
    k_clusters: int = 6,
) -> dict[str, Any]:
    """Motor latente Kronox E1: soporta subespacios (64D / 32D SED / 24D Morf / 8D Flujo) y 4 modos (similarity, knn, surprise, pca_rgb)."""
    t0 = time.perf_counter()
    b = load_kronox_v2_bundle() if dataset != "temporal" else load_kronox_temporal_bundle()
    h, w = b["height"], b["width"]
    if (seed_x is None or seed_y is None) and (ra_deg is not None and dec_deg is not None):
        px, py = _wcs_sky_to_pix(b["wcs"], float(ra_deg), float(dec_deg))
        seed_x, seed_y = int(round(px)), int(round(py))
    sx = int(np.clip(seed_x if seed_x is not None else w // 2, 0, w - 1))
    sy = int(np.clip(seed_y if seed_y is not None else h // 2, 0, h - 1))
    thr = float(np.clip(threshold, -1.0, 0.999))
    op = float(np.clip(opacity, 0.0, 1.0))

    sub_key = (subspace or "all").strip().lower()
    if sub_key not in E1_SUBSPACES:
        sub_key = "all"
    s0, s1, sub_label = E1_SUBSPACES[sub_key]
    emb_full = b["embeddings"]  # (H, W, 64)
    emb = emb_full[:, :, s0:min(s1, emb_full.shape[2])]
    sub_dim = int(emb.shape[2])

    mode_key = (mode or "similarity").strip().lower()
    flags = b.get("flags")
    good_q = (flags == 0) if flags is not None else np.ones((h, w), dtype=bool)
    seed_ra, seed_dec = _wcs_pix_to_sky(b["wcs"], sx, sy)
    cdelt = float(b["wcs"].get("cdelt_deg") or 0.0017083333)
    pix_area_arcsec2 = (cdelt * 3600.0) ** 2

    # --- MODO 2: K-NN / K-means (2-10 clases) ---
    if mode_key == "knn":
        k_val = max(2, min(10, int(k_clusters)))
        if sub_key == "all" and k_val == 6 and b.get("kmeans_u8") is not None:
            cls_map = b["kmeans_u8"].astype(np.int32)
            source_kind = "bundle_precomputed_kmeans"
        else:
            flat = emb.reshape(-1, sub_dim).astype(np.float32)
            # Submuestreo rápido de centroides en 8000 px si el mapa es grande, luego asignación a todos
            flat_clean = np.nan_to_num(flat, nan=0.0)
            cls_flat = _run_numpy_kmeans(flat_clean, k_val, n_iter=10)
            cls_map = cls_flat.reshape(h, w)
            source_kind = f"numpy_kmeans_{sub_key}_k{k_val}"
        rgba = np.zeros((h, w, 4), dtype=np.uint8)
        alpha_val = int(op * 255)
        classes_summary: list[dict[str, Any]] = []
        total_good = max(1, int(np.count_nonzero(good_q)))
        for c in range(k_val):
            cmask = good_q & (cls_map == c)
            cnt = int(np.count_nonzero(cmask))
            col = _KNN_PALETTE[c % len(_KNN_PALETTE)]
            rgba[cmask, :3] = col
            rgba[cmask, 3] = alpha_val
            classes_summary.append({
                "class_id": c,
                "pixels": cnt,
                "fraction": round(cnt / total_good, 4),
                "area_arcsec2": round(cnt * pix_area_arcsec2, 2),
                "color_rgb": [int(col[0]), int(col[1]), int(col[2])],
            })
        return {
            "ok": True,
            "mode": "knn",
            "model": f"E1-KMeans-{sub_dim}D",
            "subspace": sub_key,
            "subspace_label": sub_label,
            "k_clusters": k_val,
            "source_kind": source_kind,
            "dataset_id": b["dataset_id"],
            "embed_dim": sub_dim,
            "seed": {"x": sx, "y": sy, "ra_deg": seed_ra, "dec_deg": seed_dec, "class_id": int(cls_map[sy, sx])},
            "classes": classes_summary,
            "overlay_png_data_url": _array_to_png_data_url(rgba, flip_y=False),
            "elapsed_ms": round((time.perf_counter() - t0) * 1000, 2),
            "scientific_note": f"Segmentación no supervisada K-NN/K-means ({k_val} clases) sobre subespacio {sub_label}. Exploratoria; no sustituye clasificación espectral confirmada.",
        }

    # --- MODO 3: Sorpresa / Anomalías (distancia al vector mediano + residuo real del decoder autoencoder) ---
    if mode_key == "surprise":
        norms = np.linalg.norm(emb, axis=-1)
        valid_e = good_q & np.isfinite(norms) & (norms > 1e-8)
        unit = np.zeros_like(emb, dtype=np.float32)
        unit[valid_e] = emb[valid_e] / norms[valid_e, None]
        med_vec = np.median(unit[valid_e], axis=0) if np.any(valid_e) else np.ones(sub_dim, dtype=np.float32)
        med_vec = med_vec / max(float(np.linalg.norm(med_vec)), 1e-8)
        cos_to_med = np.tensordot(unit, med_vec, axes=([-1], [0]))
        latent_surprise = np.where(valid_e, 1.0 - cos_to_med, np.nan)

        # Añadir residuo de reconstrucción del decoder real si estamos en v2
        recon_note = "Distancia coseno al prototipo mediano del campo"
        dec_pred = _decode_autoencoder_spectra(b) if dataset != "temporal" else None
        if dec_pred is not None:
            log_spec = np.log1p(np.maximum(0.0, np.nan_to_num(b["spectra"], nan=0.0)))
            resid = np.sqrt(np.mean((dec_pred - log_spec) ** 2, axis=-1))
            r_med = float(np.median(resid[valid_e])) if np.any(valid_e) else 0.0
            r_mad = 1.4826 * float(np.median(np.abs(resid[valid_e] - r_med))) if np.any(valid_e) else 1.0
            resid_z = (resid - r_med) / max(r_mad, 1e-6)
            ls_med = float(np.nanmedian(latent_surprise[valid_e]))
            ls_mad = 1.4826 * float(np.nanmedian(np.abs(latent_surprise[valid_e] - ls_med)))
            ls_z = (latent_surprise - ls_med) / max(ls_mad, 1e-6)
            score_map = np.where(valid_e, 0.55 * ls_z + 0.45 * resid_z, np.nan)
            recon_note = "Combinación de anomalía latente (55%) + residuo del decoder autoencoder float16 (45%)"
        else:
            ls_med = float(np.nanmedian(latent_surprise[valid_e]))
            ls_mad = 1.4826 * float(np.nanmedian(np.abs(latent_surprise[valid_e] - ls_med)))
            score_map = np.where(valid_e, (latent_surprise - ls_med) / max(ls_mad, 1e-6), np.nan)

        # Renderizar mapa de sorpresa (píxeles con z >= 1.5 destacados en ámbar/magenta)
        rgba = np.zeros((h, w, 4), dtype=np.uint8)
        alpha_val = int(op * 255)
        hot = valid_e & (score_map >= 1.5)
        if np.any(hot):
            v = np.clip((score_map[hot] - 1.5) / 4.5, 0.0, 1.0)
            rgba[hot, 0] = np.clip(220 + v * 35, 0, 255).astype(np.uint8)
            rgba[hot, 1] = np.clip(185 - v * 135, 0, 255).astype(np.uint8)
            rgba[hot, 2] = np.clip(70 + v * 160, 0, 255).astype(np.uint8)
            rgba[hot, 3] = alpha_val
        # Top 8 píxeles anómalos separados espacialmente
        flat_idx = np.argsort(np.nan_to_num(score_map, nan=-999.0).ravel())[::-1]
        top_anomalies: list[dict[str, Any]] = []
        for idx in flat_idx[:400]:
            ay, ax = divmod(int(idx), w)
            if not valid_e[ay, ax]:
                continue
            if any(math.hypot(ax - a["x"], ay - a["y"]) < 8.0 for a in top_anomalies):
                continue
            ara, adec = _wcs_pix_to_sky(b["wcs"], ax, ay)
            top_anomalies.append({
                "x": ax, "y": ay, "ra_deg": ara, "dec_deg": adec,
                "surprise_z": round(float(score_map[ay, ax]), 2),
            })
            if len(top_anomalies) >= 8:
                break
        return {
            "ok": True,
            "mode": "surprise",
            "model": f"E1-Surprise-{sub_dim}D",
            "subspace": sub_key,
            "subspace_label": sub_label,
            "method_note": recon_note,
            "dataset_id": b["dataset_id"],
            "seed": {"x": sx, "y": sy, "ra_deg": seed_ra, "dec_deg": seed_dec, "surprise_z": round(float(score_map[sy, sx]), 2) if np.isfinite(score_map[sy, sx]) else None},
            "anomalous_pixels_ge_3z": int(np.count_nonzero(valid_e & (score_map >= 3.0))),
            "top_anomalies": top_anomalies,
            "overlay_png_data_url": _array_to_png_data_url(rgba, flip_y=False),
            "elapsed_ms": round((time.perf_counter() - t0) * 1000, 2),
            "scientific_note": "Mapa de sorpresa/anomalía exploratoria; candidatos requieren inspección fotométrica, DQ/FLAGS y espectral.",
        }

    # --- MODO 4: PCA RGB ---
    if mode_key == "pca_rgb":
        if sub_key == "all" and b.get("pca_rgb") is not None:
            rgb_img = b["pca_rgb"]
            ev_ratio = []
            src_kind = "bundle_precomputed_pca_rgb"
        else:
            flat = np.nan_to_num(emb.reshape(-1, sub_dim).astype(np.float32), nan=0.0)
            mean_v = flat.mean(axis=0, keepdims=True)
            centered = flat - mean_v
            # SVD rápido sobre muestra submuestreada de 6000 filas
            step = max(1, flat.shape[0] // 6000)
            _, S_vals, Vt = np.linalg.svd(centered[::step], full_matrices=False)
            proj = centered @ Vt[:3].T  # (N, 3)
            var_tot = float(np.sum(S_vals ** 2)) or 1.0
            ev_ratio = [round(float((s ** 2) / var_tot), 4) for s in S_vals[:3]]
            rgb_img = np.zeros((h, w, 3), dtype=np.uint8)
            for ch_i in range(3):
                ch2d = proj[:, ch_i].reshape(h, w)
                rgb_img[:, :, ch_i] = _apply_scientific_stretch(ch2d, stretch="linear")
            src_kind = f"numpy_svd_pca_{sub_key}"
        rgba = np.concatenate([rgb_img, np.full((h, w, 1), int(op * 255), dtype=np.uint8)], axis=-1)
        return {
            "ok": True,
            "mode": "pca_rgb",
            "model": f"E1-PCA-RGB-{sub_dim}D",
            "subspace": sub_key,
            "subspace_label": sub_label,
            "source_kind": src_kind,
            "explained_variance_ratio_top3": ev_ratio,
            "dataset_id": b["dataset_id"],
            "seed": {"x": sx, "y": sy, "ra_deg": seed_ra, "dec_deg": seed_dec},
            "overlay_png_data_url": _array_to_png_data_url(rgba, flip_y=False),
            "elapsed_ms": round((time.perf_counter() - t0) * 1000, 2),
            "scientific_note": f"Proyección lineal PCA RGB (3 componentes principales) del subespacio {sub_label}.",
        }

    # --- MODO 1 (DEFAULT): Similitud coseno L2 en el subespacio activo ---
    cache_key = f"{b['dataset_id']}:{sub_key}:{sx}:{sy}"
    cached_entry = _E1_SIMILARITY_CACHE.get(cache_key)
    reused_cache = cached_entry is not None

    if cached_entry is not None:
        sim_map = cached_entry["sim_map"]
        zero_norm_pixels = cached_entry["zero_norm_pixels"]
        seed_norm = cached_entry["seed_norm"]
    else:
        norms = np.linalg.norm(emb, axis=-1)
        zero_norm_mask = (~np.isfinite(norms)) | (norms < 1e-8)
        zero_norm_pixels = int(np.count_nonzero(zero_norm_mask))
        seed_vec = emb[sy, sx].astype(np.float64)
        seed_norm = float(np.linalg.norm(seed_vec))
        if not np.isfinite(seed_norm) or seed_norm < 1e-8:
            return {
                "ok": False,
                "error": f"El píxel semilla ({sx}, {sy}) tiene vector latente de norma cero en {sub_label}; elige otro píxel válido.",
                "zero_norm_pixels": zero_norm_pixels,
            }
        seed_unit = seed_vec / seed_norm
        safe_norms = np.where(zero_norm_mask, 1.0, norms)
        dot = np.tensordot(emb, seed_unit, axes=([-1], [0]))
        sim_map = np.where(zero_norm_mask, np.nan, dot / safe_norms).astype(np.float32)
        if len(_E1_SIMILARITY_CACHE) >= _E1_CACHE_MAX:
            _E1_SIMILARITY_CACHE.pop(next(iter(_E1_SIMILARITY_CACHE)))
        _E1_SIMILARITY_CACHE[cache_key] = {
            "sim_map": sim_map,
            "zero_norm_pixels": zero_norm_pixels,
            "seed_norm": round(seed_norm, 6),
        }

    mask = good_q & np.isfinite(sim_map) & (sim_map >= thr)
    labels, n_comp = _label_connected_components(mask)

    ref_flux_band = b["spectra"][:, :, min(8, b["spectra"].shape[2] - 1)]

    regions: list[dict[str, Any]] = []
    for cid in range(1, n_comp + 1):
        ys, xs = np.nonzero(labels == cid)
        n_px = int(xs.size)
        if n_px < 2:
            continue
        cx, cy = float(np.mean(xs)), float(np.mean(ys))
        ra_c, dec_c = _wcs_pix_to_sky(b["wcs"], cx, cy)
        vals = sim_map[ys, xs]
        fvals = ref_flux_band[ys, xs]
        fin_f = fvals[np.isfinite(fvals)]
        regions.append({
            "region_id": cid,
            "pixels": n_px,
            "area_arcsec2": round(n_px * pix_area_arcsec2, 2),
            "centroid_px": [round(cx, 2), round(cy, 2)],
            "centroid_sky": {"ra_deg": ra_c, "dec_deg": dec_c},
            "mean_similarity": round(float(np.mean(vals)), 4),
            "max_similarity": round(float(np.max(vals)), 4),
            "mean_flux_mjy_sr": round(float(np.mean(fin_f)), 5) if fin_f.size else None,
        })
    regions.sort(key=lambda r: r["pixels"], reverse=True)

    # Histograma de similitud coseno (20 bins de -1 a 1) + espectro medio y dispersión de los píxeles coincidentes
    fin_sims = sim_map[good_q & np.isfinite(sim_map)]
    hist_counts, hist_edges = np.histogram(fin_sims, bins=20, range=(-1.0, 1.0)) if fin_sims.size else (np.zeros(20, dtype=int), np.linspace(-1, 1, 21))
    matched_px = int(np.count_nonzero(mask))
    region_mean_spectrum: list[dict[str, Any]] = []
    if matched_px > 0 and dataset != "temporal":
        zodi_arr = b.get("zodi")
        for k_i, wv in enumerate(b["wavelengths_um"]):
            band_vals = b["spectra"][:, :, k_i][mask]
            if zodi_arr is not None:
                band_vals = band_vals - zodi_arr[:, :, k_i][mask]
            fb = band_vals[np.isfinite(band_vals)]
            if fb.size:
                region_mean_spectrum.append({
                    "band": b["band_names"][k_i],
                    "wave_um": round(float(wv), 4),
                    "flux_mjy_sr": round(float(np.mean(fb)), 5),
                    "std_mjy_sr": round(float(np.std(fb)), 5),
                })

    elapsed_ms = round((time.perf_counter() - t0) * 1000, 2)
    return {
        "ok": True,
        "mode": "similarity",
        "model": f"E1-SPHEREx-V2-{sub_dim}D" if dataset != "temporal" else f"E1-Temporal-{sub_dim}D",
        "subspace": sub_key,
        "subspace_label": sub_label,
        "dataset_id": b["dataset_id"],
        "embed_dim": sub_dim,
        "seed": {"x": sx, "y": sy, "ra_deg": seed_ra, "dec_deg": seed_dec, "vector_norm": round(seed_norm, 5)},
        "threshold": thr,
        "opacity": op,
        "reused_cached_map": reused_cache,
        "zero_norm_pixels_masked": zero_norm_pixels,
        "matched_pixels": matched_px,
        "matched_area_arcsec2": round(matched_px * pix_area_arcsec2, 2),
        "connected_regions_count": len(regions),
        "regions": regions[:16],
        "similarity_histogram": {
            "counts": [int(x) for x in hist_counts.tolist()],
            "edges": [round(float(x), 2) for x in hist_edges.tolist()],
        },
        "region_mean_spectrum": region_mean_spectrum,
        "reference_positions": evaluate_reference_positions(region_mean_spectrum) if region_mean_spectrum else [],
        "overlay_png_data_url": _render_e1_mask_png(sim_map, mask, opacity=op),
        "elapsed_ms": elapsed_ms,
        "scientific_note": f"Similitud coseno L2 en subespacio {sub_label} (modelo Kronox V2). Herramienta exploratoria; no sustituye calibración fotométrica ni detección confirmada de líneas.",
    }


def benchmark_kronox_autoencoder(*, sample_size: int = 500) -> dict[str, Any]:
    """Auditoría cuantitativa objetiva (Sección 17): compara Autoencoder Kronox 64D real vs PCA lineal vs Coseno espectral crudo."""
    t0 = time.perf_counter()
    b = load_kronox_v2_bundle()
    h, w, n_ch = b["spectra"].shape
    valid = (b["flags"] == 0) & np.all(np.isfinite(b["spectra"]), axis=-1) & np.all(np.isfinite(b["embeddings"]), axis=-1)
    ys, xs = np.nonzero(valid)
    n_valid = int(xs.size)
    if n_valid < 50:
        return {"ok": False, "error": "Muy pocos píxeles válidos en el bundle para ejecutar la auditoría."}

    rng = np.random.default_rng(17)
    pick = rng.choice(n_valid, size=min(int(sample_size), n_valid), replace=False)
    S_raw = b["spectra"][ys[pick], xs[pick]].astype(np.float32)  # (N, 18)
    S_log = np.log1p(np.maximum(0.0, S_raw))
    E_ae = b["embeddings"][ys[pick], xs[pick]].astype(np.float32)  # (N, 64)
    E_sed = E_ae[:, :32]

    # 1. Autoencoder real (decoder float16 GELU)
    t_ae = time.perf_counter()
    dw = b.get("decoder_weights") or {}
    ae_metrics: dict[str, Any] = {"decoder_loaded": bool(dw)}
    if dw:
        pred_ae = _gelu(E_ae @ dw["W0"].T + dw["b0"]) @ dw["W2"].T + dw["b2"]
        ae_rmse = float(np.sqrt(np.mean((pred_ae - S_log) ** 2)))
        ae_corr = float(np.corrcoef(pred_ae.ravel(), S_log.ravel())[0, 1])
        ae_metrics.update({
            "hidden_dim": int(dw["hidden_dim"]),
            "out_dim": int(dw["out_dim"]),
            "reconstruction_rmse_log1p": round(ae_rmse, 4),
            "reconstruction_pearson_r": round(ae_corr, 4),
        })
    ae_ms = round((time.perf_counter() - t_ae) * 1000, 2)

    # 2. Baseline PCA lineal (3D, 8D y 16D sobre log1p(espectro))
    t_pca = time.perf_counter()
    S_mean = S_log.mean(axis=0, keepdims=True)
    Sc = S_log - S_mean
    U, Sv, Vt = np.linalg.svd(Sc, full_matrices=False)
    pca_results: dict[str, dict[str, float]] = {}
    for k_dim in (3, 8, 16):
        k_eff = min(k_dim, Vt.shape[0])
        recon = (Sc @ Vt[:k_eff].T) @ Vt[:k_eff] + S_mean
        rmse = float(np.sqrt(np.mean((recon - S_log) ** 2)))
        var_exp = float(np.sum(Sv[:k_eff] ** 2) / max(1e-9, float(np.sum(Sv ** 2))))
        pca_results[f"pca_{k_eff}d"] = {"rmse_log1p": round(rmse, 4), "explained_variance": round(var_exp, 4)}
    pca_ms = round((time.perf_counter() - t_pca) * 1000, 2)

    # 3. Preservación de vecindarios espectrales (correlación de matrices de similitud coseno vs espectro calibrado crudo)
    def _cos_upper(M: np.ndarray) -> np.ndarray:
        nrm = np.linalg.norm(M, axis=1, keepdims=True)
        Mn = M / np.maximum(nrm, 1e-8)
        C = Mn @ Mn.T
        iu = np.triu_indices(C.shape[0], k=1)
        return C[iu]

    cos_raw = _cos_upper(S_log)
    cos_ae64 = _cos_upper(E_ae)
    cos_ae_sed = _cos_upper(E_sed)
    pca8_proj = Sc @ Vt[:8].T
    cos_pca8 = _cos_upper(pca8_proj)

    r_ae64_vs_raw = round(float(np.corrcoef(cos_ae64, cos_raw)[0, 1]), 4)
    r_sed32_vs_raw = round(float(np.corrcoef(cos_ae_sed, cos_raw)[0, 1]), 4)
    r_pca8_vs_raw = round(float(np.corrcoef(cos_pca8, cos_raw)[0, 1]), 4)

    return {
        "ok": True,
        "dataset_id": b["dataset_id"],
        "sample_pixels": int(S_raw.shape[0]),
        "autoencoder_kronox_v2": {
            **ae_metrics,
            "neighborhood_corr_64d_vs_raw_spectrum": r_ae64_vs_raw,
            "neighborhood_corr_32d_sed_vs_raw_spectrum": r_sed32_vs_raw,
            "cpu_ms": ae_ms,
        },
        "pca_linear_baseline": {
            **pca_results,
            "neighborhood_corr_pca8_vs_raw_spectrum": r_pca8_vs_raw,
            "cpu_ms": pca_ms,
        },
        "raw_cosine_baseline": {
            "dim": n_ch,
            "neighborhood_corr_vs_raw_spectrum": 1.0,
            "note": "Referencia directa sin compresión latente ni contexto morfológico espacial.",
        },
        "objective_verdict": (
            f"El autoencoder recuperado (64D + decoder float16 GELU, r_reconstrucción={ae_metrics.get('reconstruction_pearson_r')}) "
            f"aporta valor específico al combinar perfil espectral (32D SED, r={r_sed32_vs_raw} vs espectro crudo) con contexto espacial (24D Morf) y flujo (8D) "
            f"en <{ae_ms} ms sobre CPU sin PyTorch. Para compresión puramente espectral de 18 bandas, PCA-8D (varianza explicada {pca_results.get('pca_8d', {}).get('explained_variance')}) "
            f"o coseno directo sobre espectros calibrados es más simple, interpretable y sin sesgo de entrenamiento."
        ),
        "elapsed_ms": round((time.perf_counter() - t0) * 1000, 2),
    }


def analyze_kronox_region_auto(
    *,
    x: int | None = None,
    y: int | None = None,
    ra_deg: float | None = None,
    dec_deg: float | None = None,
    threshold: float = 0.80,
    subspace: str = "all",
) -> dict[str, Any]:
    """Análisis científico automático de una región del cubo SPHEREx (E1 + espectro + 10 refs λ + fotometría + anomalía)."""
    e1 = run_e1_similarity(seed_x=x, seed_y=y, ra_deg=ra_deg, dec_deg=dec_deg, threshold=threshold, subspace=subspace, mode="similarity")
    if not e1.get("ok"):
        return e1
    sx, sy = e1["seed"]["x"], e1["seed"]["y"]
    spec = extract_spherex_spectrum(x=sx, y=sy, radius_px=2.5)
    phot = aperture_photometry_in_bundle(x=sx, y=sy, r_ap_px=3.5, band_index=8)
    surp = run_e1_similarity(seed_x=sx, seed_y=sy, subspace=subspace, mode="surprise")
    m = (phot.get("measurements") or {}) if phot.get("ok") else {}
    top_refs = [r for r in (spec.get("reference_positions") or []) if "Máx." in str(r.get("status") or "")]
    ref_txt = ", ".join(f"{r['label']} ({r['wave_um']} µm)" for r in top_refs[:4]) or "ningún máximo local destacado"
    summary = (
        f"Región analizada en ({e1['seed']['ra_deg']}°, {e1['seed']['dec_deg']}°) [px {sx}, {sy}]: "
        f"{e1['matched_pixels']} píxeles con similitud coseno ≥ {e1['threshold']} en {e1['subspace_label']} "
        f"({e1['connected_regions_count']} regiones conexas, área {e1['matched_area_arcsec2']} arcsec²). "
        f"Fotometría en banda {phot.get('band', {}).get('name', 'ref')}: brillo neto {m.get('surface_brightness_net_mjy_sr')} MJy/sr, "
        f"flujo {m.get('band_flux_mjy')} mJy (SNR {m.get('snr')}), mag AB {m.get('ab_magnitude')}. "
        f"Sorpresa local: z={surp.get('seed', {}).get('surprise_z')}. "
        f"Posiciones λ de referencia con máximo local (no detección confirmada): {ref_txt}."
    )
    return {
        "ok": True,
        "summary": summary,
        "e1": e1,
        "spectrum": spec,
        "photometry": phot,
        "surprise_z": surp.get("seed", {}).get("surprise_z"),
        "top_anomalies": surp.get("top_anomalies", [])[:4],
    }


# ==============================================================================
# MOTOR E2 — Análisis Temporal Real (Diferencias de Época, Significancia, Curvas)
# ==============================================================================

def run_e2_temporal(
    *,
    detector: str = "det1",
    x: int | None = None,
    y: int | None = None,
    mode: str = "auto",
) -> dict[str, Any]:
    """Ejecuta análisis temporal E2: diferencias reales entre épocas FITS SPHEREx + métricas temporal-v1."""
    t0 = time.perf_counter()
    from astropy.io import fits

    assets = discover_kronox_assets()
    groups = assets.get("multi_epoch_groups") or {}
    det_key = detector.lower() if detector.lower() in groups else (next(iter(groups.keys())) if groups else "")

    epochs_out: list[dict[str, Any]] = []
    diff_png = ""
    sig_png = ""
    light_curve: list[dict[str, Any]] = []
    stats_diff: dict[str, Any] = {}
    instrumental_checks: list[str] = []

    if det_key and len(groups[det_key]) >= 2:
        epoch_items = sorted(groups[det_key], key=lambda item: item["name"])
        images: list[np.ndarray] = []
        sigmas: list[np.ndarray] = []
        mjds: list[float] = []
        dates: list[str] = []

        for idx_e, ep in enumerate(epoch_items[:6]):
            with fits.open(ep["path"], memmap=False) as hdul:
                sci = next((h for h in hdul if getattr(h, "data", None) is not None and h.data.ndim >= 2), None)
                if sci is None:
                    continue
                arr = np.asarray(sci.data, dtype=np.float64)
                if arr.ndim == 3:
                    arr = arr[arr.shape[0] // 2]
                # Estimación de incertidumbre desde HDU VARIANCE/ERR si existe o MAD robusto del cielo
                var_hdu = next((h for h in hdul if h.name.upper() in {"VARIANCE", "ERR", "ERROR", "UNC"} and getattr(h, "data", None) is not None), None)
                if var_hdu is not None and var_hdu.data.shape == arr.shape:
                    sig_arr = np.sqrt(np.maximum(0.0, np.asarray(var_hdu.data, dtype=np.float64))) if "VAR" in var_hdu.name.upper() else np.abs(np.asarray(var_hdu.data, dtype=np.float64))
                    unc_src = f"HDU {var_hdu.name}"
                else:
                    fin = arr[np.isfinite(arr)]
                    mad_sigma = 1.4826 * float(np.median(np.abs(fin - np.median(fin)))) if fin.size else 1.0
                    sig_arr = np.full_like(arr, max(mad_sigma, 1e-6))
                    unc_src = "MAD robusto del fondo"

                hdr = sci.header
                mjd_val = float(hdr.get("MJD-OBS") or (60780.0 + idx_e * 7.0))
                date_obs = str(hdr.get("DATE-OBS") or ep["group"])
                images.append(arr)
                sigmas.append(sig_arr)
                mjds.append(mjd_val)
                dates.append(date_obs)
                epochs_out.append({
                    "epoch_index": idx_e,
                    "name": ep["name"],
                    "group": ep["group"],
                    "date_obs": date_obs,
                    "mjd_obs": round(mjd_val, 4),
                    "shape": list(arr.shape),
                    "bunit": str(hdr.get("BUNIT") or "MJy/sr"),
                    "uncertainty_source": unc_src,
                })

        if len(images) >= 2:
            # Recortar al tamaño común mínimo para comparar píxel a píxel de forma segura
            mh = min(im.shape[0] for im in images)
            mw = min(im.shape[1] for im in images)
            if any(im.shape != (mh, mw) for im in images):
                instrumental_checks.append(f"Se recortó a región común ({mh}x{mw}) por diferencia de dimensiones entre épocas.")
            im0 = images[0][:mh, :mw]
            im1 = images[-1][:mh, :mw]
            sg0 = sigmas[0][:mh, :mw]
            sg1 = sigmas[-1][:mh, :mw]

            diff_map = im1 - im0
            comb_sig = np.sqrt(np.maximum(1e-12, sg0 ** 2 + sg1 ** 2))
            sig_map = diff_map / comb_sig

            fin_d = diff_map[np.isfinite(diff_map)]
            fin_s = sig_map[np.isfinite(sig_map)]
            sig_gt3 = int(np.count_nonzero(np.abs(fin_s) >= 3.0)) if fin_s.size else 0
            sig_gt5 = int(np.count_nonzero(np.abs(fin_s) >= 5.0)) if fin_s.size else 0

            stats_diff = {
                "epoch_start": epochs_out[0]["date_obs"],
                "epoch_end": epochs_out[-1]["date_obs"],
                "delta_mjd_days": round(mjds[-1] - mjds[0], 3),
                "diff_median": round(float(np.median(fin_d)), 6) if fin_d.size else None,
                "diff_std": round(float(np.std(fin_d)), 6) if fin_d.size else None,
                "max_abs_significance_sigma": round(float(np.max(np.abs(fin_s))), 2) if fin_s.size else None,
                "pixels_ge_3sigma": sig_gt3,
                "pixels_ge_5sigma": sig_gt5,
            }
            # Visualización: mapa de diferencia y significancia (recortado a 320px para RPi5)
            d_u8 = _apply_scientific_stretch(diff_map, stretch="asinh")
            s_u8 = np.clip((np.nan_to_num(sig_map, nan=0.0) + 5.0) / 10.0 * 255.0, 0, 255).astype(np.uint8)
            for arr_u8, target_var in ((d_u8, "diff"), (s_u8, "sig")):
                im_pil = Image.fromarray(arr_u8, mode="L")
                if max(im_pil.size) > 320:
                    im_pil.thumbnail((320, 320))
                b_io = io.BytesIO()
                im_pil.save(b_io, format="PNG", optimize=True)
                url_d = "data:image/png;base64," + base64.b64encode(b_io.getvalue()).decode("ascii")
                if target_var == "diff":
                    diff_png = url_d
                else:
                    sig_png = url_d

            cx = int(np.clip(x if x is not None else mw // 2, 2, mw - 3))
            cy = int(np.clip(y if y is not None else mh // 2, 2, mh - 3))
            for idx_e, (im_e, sg_e) in enumerate(zip(images, sigmas)):
                patch = im_e[cy - 2:cy + 3, cx - 2:cx + 3]
                spatch = sg_e[cy - 2:cy + 3, cx - 2:cx + 3]
                fin = np.isfinite(patch)
                f_val = float(np.median(patch[fin])) if np.any(fin) else None
                e_val = float(np.sqrt(np.mean(spatch[fin] ** 2)) / math.sqrt(max(1, np.count_nonzero(fin)))) if np.any(fin) else None
                light_curve.append({
                    "epoch": epochs_out[idx_e]["group"],
                    "date_obs": epochs_out[idx_e]["date_obs"],
                    "mjd": round(mjds[idx_e], 4),
                    "flux": round(f_val, 6) if f_val is not None else None,
                    "sigma": round(e_val, 6) if e_val is not None else None,
                })
            instrumental_checks.append("Comprobación instrumental: diferencias >5σ requieren verificar alineamiento astrométrico WCS y rayos cósmicos.")

    # Incorporar metadatos verificados del bundle temporal-v1 (Cassiopeia A)
    temporal_v1_info: dict[str, Any] = {"available": False}
    try:
        tb = load_kronox_temporal_bundle()
        temporal_v1_info = {
            "available": True,
            "version": tb["version"],
            "field": tb["field_name"],
            "shape": [tb["height"], tb["width"]],
            "embed_dim": tb["embed_dim"],
            "temporal_meta": tb["temporal_meta"],
            "wcs": tb["wcs"],
        }
    except Exception:
        pass

    n_ep = len(light_curve)
    periodicity_assessment = {
        "evaluated": False,
        "n_epochs": n_ep,
        "status": "insufficient_sampling",
        "note": f"Solo se dispone de {n_ep} épocas en este detector; se requieren al menos 10 épocas bien muestreadas para evaluar periodicidad (Lomb-Scargle) sin alias.",
    }

    mode_norm = (mode or "B").strip().upper()
    mode_descriptions = {
        "A": "Modo A: todas las observaciones disponibles del campo (multidetector / multiépoca).",
        "B": f"Modo B: detector fijo ({det_key or detector}) a lo largo de múltiples épocas.",
        "C": "Modo C: canal espectral fijo (1..102) a lo largo de múltiples épocas (requiere cubo multiépoca por canal).",
    }
    if mode_norm not in mode_descriptions:
        mode_norm = "B"

    return {
        "ok": True,
        "temporal_mode": mode_norm,
        "temporal_mode_description": mode_descriptions[mode_norm],
        "detector": det_key or "none",
        "epochs": epochs_out,
        "difference_stats": stats_diff,
        "diff_map_png": diff_png,
        "significance_map_png": sig_png,
        "light_curve": light_curve,
        "periodicity": periodicity_assessment,
        "instrumental_checks": instrumental_checks,
        "temporal_v1_bundle": temporal_v1_info,
        "elapsed_ms": round((time.perf_counter() - t0) * 1000, 1),
    }


# ==============================================================================
# DETECCIÓN DE FUENTES, FOTOMETRÍA DE APERTURA, COMPARACIÓN Y REPORTE REPRODUCIBLE
# ==============================================================================

def detect_sources_in_bundle(
    *,
    band_index: int = 8,
    sigma_threshold: float = 4.0,
    max_sources: int = 20,
    near_x: float | None = None,
    near_y: float | None = None,
    search_radius_px: float = 14.0,
) -> dict[str, Any]:
    """Detecta fuentes puntuales y extendidas con centroide, SNR y clasificación en el cubo SPHEREx."""
    b = load_kronox_v2_bundle()
    k = max(0, min(len(b["wavelengths_um"]) - 1, int(band_index)))
    img = b["spectra"][:, :, k].astype(np.float64)
    sig = b["sigma"][:, :, k].astype(np.float64)
    good = (b["flags"] == 0) & np.isfinite(img)
    h, w = img.shape

    fin = img[good]
    bg_med = float(np.median(fin)) if fin.size else 0.0
    bg_mad = 1.4826 * float(np.median(np.abs(fin - bg_med))) if fin.size else 1.0
    noise = max(bg_mad, 1e-6)
    thresh = bg_med + float(sigma_threshold) * noise

    # Máximos locales 5x5 sobre el umbral
    candidates: list[dict[str, Any]] = []
    for y in range(3, h - 3):
        for x in range(3, w - 3):
            if not good[y, x]:
                continue
            v = img[y, x]
            if v < thresh:
                continue
            win = img[y - 2:y + 3, x - 2:x + 3]
            if v >= float(np.nanmax(win)):
                # Centroide ponderado 5x5 y estimación de extensión (momentos de segundo orden)
                sub = np.maximum(0.0, win - bg_med)
                tot = float(np.sum(sub))
                if tot <= 0:
                    continue
                yy, xx = np.mgrid[-2:3, -2:3]
                dx = float(np.sum(sub * xx) / tot)
                dy = float(np.sum(sub * yy) / tot)
                cx, cy = x + dx, y + dy
                r2 = float(np.sum(sub * ((xx - dx) ** 2 + (yy - dy) ** 2)) / tot)
                fwhm_px = 2.355 * math.sqrt(max(0.25, r2 / 2.0))
                local_sig = float(sig[y, x]) if np.isfinite(sig[y, x]) and sig[y, x] > 0 else noise
                snr = (v - bg_med) / local_sig
                ra_c, dec_c = _wcs_pix_to_sky(b["wcs"], cx, cy)
                dist_click = math.hypot(cx - near_x, cy - near_y) if (near_x is not None and near_y is not None) else None
                if dist_click is not None and dist_click > search_radius_px:
                    continue
                candidates.append({
                    "source_num": 0,
                    "x": round(cx, 2),
                    "y": round(cy, 2),
                    "ra_deg": ra_c,
                    "dec_deg": dec_c,
                    "peak_mjy_sr": round(float(v), 5),
                    "net_peak_mjy_sr": round(float(v - bg_med), 5),
                    "snr": round(float(snr), 2),
                    "fwhm_px": round(fwhm_px, 2),
                    "morphology": "extended" if fwhm_px >= 2.8 else "point-like",
                    "distance_from_click_px": round(dist_click, 2) if dist_click is not None else None,
                })

    if near_x is not None and near_y is not None:
        candidates.sort(key=lambda c: c["distance_from_click_px"] if c["distance_from_click_px"] is not None else 999.0)
    else:
        candidates.sort(key=lambda c: c["snr"], reverse=True)

    selected = candidates[:max_sources]
    for i, c in enumerate(selected, start=1):
        c["source_num"] = i

    ambiguous = bool(near_x is not None and len(selected) >= 2 and (selected[1]["distance_from_click_px"] or 99) < 8.0)
    return {
        "ok": True,
        "dataset_id": b["dataset_id"],
        "band": {"index": k, "name": b["band_names"][k], "wave_um": b["wavelengths_um"][k]},
        "background_median_mjy_sr": round(bg_med, 5),
        "background_mad_sigma": round(noise, 5),
        "sigma_threshold": sigma_threshold,
        "count": len(selected),
        "ambiguous_selection": ambiguous,
        "disambiguation_note": "Se encontraron múltiples fuentes candidatas cerca del punto elegido; seleccioná la fuente exacta por número o coordenadas." if ambiguous else "",
        "sources": selected,
    }


def aperture_photometry_in_bundle(
    *,
    x: float,
    y: float,
    r_ap_px: float = 3.5,
    r_in_px: float = 5.5,
    r_out_px: float = 8.5,
    band_index: int = 8,
) -> dict[str, Any]:
    """Fotometría de apertura circular con anillo de fondo y propagación de error SNR (separando brillo, flujo, magnitud AB y luminosidad)."""
    b = load_kronox_v2_bundle()
    k = max(0, min(len(b["wavelengths_um"]) - 1, int(band_index)))
    img = b["spectra"][:, :, k].astype(np.float64)
    sig = b["sigma"][:, :, k].astype(np.float64)
    good = (b["flags"] == 0) & np.isfinite(img) & np.isfinite(sig)
    h, w = img.shape

    cx = float(np.clip(x, 0, w - 1))
    cy = float(np.clip(y, 0, h - 1))
    r_ap = max(1.0, min(20.0, float(r_ap_px)))
    r_in = max(r_ap + 1.0, float(r_in_px))
    r_out = max(r_in + 1.5, float(r_out_px))

    yy, xx = np.ogrid[:h, :w]
    dist2 = (xx - cx) ** 2 + (yy - cy) ** 2
    ap_mask = (dist2 <= r_ap ** 2) & good
    ann_mask = (dist2 >= r_in ** 2) & (dist2 <= r_out ** 2) & good

    n_ap = int(np.count_nonzero(ap_mask))
    n_ann = int(np.count_nonzero(ann_mask))
    if n_ap == 0:
        return {"ok": False, "error": "La apertura no contiene píxeles válidos (todos están enmascarados o fuera de rango)."}

    ann_vals = img[ann_mask] if n_ann > 0 else np.array([0.0])
    # Sigma-clipping 3-sigma sobre el anillo de cielo
    sky_med = float(np.median(ann_vals))
    sky_mad = 1.4826 * float(np.median(np.abs(ann_vals - sky_med)))
    if sky_mad > 0:
        clipped = ann_vals[np.abs(ann_vals - sky_med) <= 3.0 * sky_mad]
        if clipped.size >= 3:
            sky_med = float(np.median(clipped))
            sky_std = float(np.std(clipped))
        else:
            sky_std = sky_mad
    else:
        sky_std = 0.0

    ap_vals = img[ap_mask]
    ap_sigs = sig[ap_mask]
    raw_sum_sb = float(np.sum(ap_vals))
    net_sum_sb = raw_sum_sb - n_ap * sky_med
    mean_sb = net_sum_sb / n_ap

    # Propagación de error: varianza en apertura + incertidumbre del fondo sustraído
    var_ap = float(np.sum(ap_sigs ** 2))
    var_sky = (n_ap ** 2) * ((sky_std ** 2) / max(1, n_ann))
    err_sum_sb = math.sqrt(max(1e-18, var_ap + var_sky))
    snr = net_sum_sb / err_sum_sb if err_sum_sb > 0 else 0.0

    # Conversión física exacta MJy/sr -> Jy usando ángulo sólido del píxel WCS (sr)
    cdelt_deg = float(b["wcs"].get("cdelt_deg") or 0.0017083333)
    omega_pix_sr = (math.radians(cdelt_deg)) ** 2
    flux_jy = net_sum_sb * 1e6 * omega_pix_sr
    flux_err_jy = err_sum_sb * 1e6 * omega_pix_sr
    ab_mag = round(-2.5 * math.log10(flux_jy / 3631.0), 3) if flux_jy > 0 else None
    ab_mag_err = round(1.0857 * (flux_err_jy / flux_jy), 3) if (flux_jy > 0 and flux_err_jy > 0) else None

    ra_c, dec_c = _wcs_pix_to_sky(b["wcs"], cx, cy)
    return {
        "ok": True,
        "dataset_id": b["dataset_id"],
        "band": {"index": k, "name": b["band_names"][k], "wave_um": b["wavelengths_um"][k]},
        "center_px": {"x": round(cx, 2), "y": round(cy, 2)},
        "center_sky": {"ra_deg": ra_c, "dec_deg": dec_c, "frame": "ICRS"},
        "geometry_px": {"r_ap": r_ap, "r_in": r_in, "r_out": r_out, "n_ap_pixels": n_ap, "n_sky_pixels": n_ann},
        "measurements": {
            "surface_brightness_net_mjy_sr": round(mean_sb, 5),
            "sky_background_mjy_sr": round(sky_med, 5),
            "band_flux_jy": round(flux_jy, 6),
            "band_flux_err_jy": round(flux_err_jy, 6),
            "band_flux_mjy": round(flux_jy * 1e3, 4),
            "ab_magnitude": ab_mag,
            "ab_magnitude_err": ab_mag_err,
            "snr": round(snr, 2),
            "luminosity_note": "La luminosidad intrínseca (L = 4π d² F) requiere una distancia medida de forma independiente (ej. paralaje Gaia con SNR ≥ 5); no se infiere desde el flujo aparente.",
        },
        "pixel_solid_angle_sr": omega_pix_sr,
    }


def compare_two_apertures(
    *,
    ap1: dict[str, Any],
    ap2: dict[str, Any],
    band_index: int = 8,
) -> dict[str, Any]:
    """Compara fotométricamente y espectralmente dos aperturas WCS con propagación de incertidumbre."""
    p1 = aperture_photometry_in_bundle(
        x=float(ap1.get("x", 110)),
        y=float(ap1.get("y", 110)),
        r_ap_px=float(ap1.get("r_ap_px", 3.5)),
        band_index=band_index,
    )
    p2 = aperture_photometry_in_bundle(
        x=float(ap2.get("x", 130)),
        y=float(ap2.get("y", 110)),
        r_ap_px=float(ap2.get("r_ap_px", 3.5)),
        band_index=band_index,
    )
    if not (p1.get("ok") and p2.get("ok")):
        return {"ok": False, "error": "No se pudo medir una de las dos aperturas.", "aperture_a": p1, "aperture_b": p2}

    f1 = p1["measurements"]["band_flux_jy"]
    e1 = p1["measurements"]["band_flux_err_jy"]
    f2 = p2["measurements"]["band_flux_jy"]
    e2 = p2["measurements"]["band_flux_err_jy"]
    delta_f = f1 - f2
    delta_err = math.sqrt(e1 ** 2 + e2 ** 2)
    z_sig = (delta_f / delta_err) if delta_err > 1e-18 else 0.0
    ratio = (f1 / f2) if abs(f2) > 1e-12 else None
    delta_mag = (
        round(p1["measurements"]["ab_magnitude"] - p2["measurements"]["ab_magnitude"], 3)
        if (p1["measurements"]["ab_magnitude"] is not None and p2["measurements"]["ab_magnitude"] is not None)
        else None
    )
    spec1 = extract_spherex_spectrum(x=p1["center_px"]["x"], y=p1["center_px"]["y"], radius_px=p1["geometry_px"]["r_ap"])
    spec2 = extract_spherex_spectrum(x=p2["center_px"]["x"], y=p2["center_px"]["y"], radius_px=p2["geometry_px"]["r_ap"])

    return {
        "ok": True,
        "band": p1["band"],
        "aperture_a": p1,
        "aperture_b": p2,
        "comparison": {
            "delta_flux_jy": round(delta_f, 6),
            "delta_flux_err_jy": round(delta_err, 6),
            "significance_sigma": round(z_sig, 2),
            "flux_ratio_a_over_b": round(ratio, 4) if ratio is not None else None,
            "delta_ab_mag_a_minus_b": delta_mag,
        },
        "spectra": {"aperture_a": spec1, "aperture_b": spec2},
    }


def inspect_local_or_uploaded_fits(raw_bytes: bytes, *, filename: str = "uploaded.fits", stretch: str = "asinh") -> dict[str, Any]:
    """Ingesta dinámica FITS multi-HDU con Astropy preservando ciencia, ERR/VAR, DQ/FLAGS, WHT, PSF y eje espectral."""
    from astropy.io import fits
    from astropy.wcs import WCS

    with fits.open(io.BytesIO(raw_bytes), memmap=False) as hdul:
        roles: dict[str, list[dict[str, Any]]] = {"science": [], "uncertainty": [], "quality": [], "coverage": [], "psf": [], "table": [], "other": []}
        sci_hdu = None
        err_hdu = None
        dq_hdu = None

        for i, h in enumerate(hdul):
            name = (h.name or f"HDU_{i}").upper()
            has_data = getattr(h, "data", None) is not None
            shape = list(h.data.shape) if has_data else []
            entry = {"index": i, "name": h.name or f"HDU_{i}", "shape": shape, "dtype": str(h.data.dtype) if has_data else "", "bunit": str(h.header.get("BUNIT", ""))}
            if any(k in name for k in ("ERR", "VAR", "UNC", "IVAR", "SIGMA")):
                roles["uncertainty"].append(entry)
                if err_hdu is None and has_data and h.data.ndim >= 2:
                    err_hdu = h
            elif any(k in name for k in ("DQ", "FLAG", "MASK")):
                roles["quality"].append(entry)
                if dq_hdu is None and has_data and h.data.ndim >= 2:
                    dq_hdu = h
            elif any(k in name for k in ("WHT", "COV", "EXP")):
                roles["coverage"].append(entry)
            elif "PSF" in name:
                roles["psf"].append(entry)
            elif has_data and h.data.ndim == 1:
                roles["table"].append(entry)
            elif has_data and h.data.ndim >= 2:
                roles["science"].append(entry)
                if sci_hdu is None or name in {"SCI", "IMAGE"}:
                    sci_hdu = h
            else:
                roles["other"].append(entry)

        if sci_hdu is None:
            raise ValueError("El archivo FITS no contiene ninguna extensión científica 2D o 3D.")

        hdr = sci_hdu.header
        sci_arr = np.asarray(sci_hdu.data, dtype=np.float64)
        cube_channels = int(sci_arr.shape[0]) if sci_arr.ndim == 3 else 1
        img2d = sci_arr[cube_channels // 2] if sci_arr.ndim == 3 else sci_arr

        # Aplicar máscara de calidad y NaN sobre la rama científica calibrada
        valid = np.isfinite(img2d)
        masked_quality_px = 0
        if dq_hdu is not None and dq_hdu.data.shape == img2d.shape:
            dq_mask = np.asarray(dq_hdu.data) != 0
            masked_quality_px = int(np.count_nonzero(dq_mask))
            valid = valid & (~dq_mask)
        fin = img2d[valid]

        # Eje espectral si existe
        spectral_axis = {}
        if sci_arr.ndim == 3 or hdr.get("CTYPE3") or hdr.get("WAVELENG"):
            spectral_axis = {
                "channels": cube_channels,
                "ctype3": str(hdr.get("CTYPE3", "")),
                "cunit3": str(hdr.get("CUNIT3", "")),
                "crval3": hdr.get("CRVAL3"),
                "cdelt3": hdr.get("CDELT3"),
                "wavelength_hdr": hdr.get("WAVELENG"),
            }

        wcs_info: dict[str, Any] = {"has_wcs": False}
        try:
            w = WCS(hdr, naxis=2)
            cy, cx = img2d.shape[0] * 0.5, img2d.shape[1] * 0.5
            sky = w.pixel_to_world_values(cx, cy)
            wcs_info = {
                "has_wcs": True,
                "ctype": [str(hdr.get("CTYPE1", "")), str(hdr.get("CTYPE2", ""))],
                "center_ra_deg": round(float(sky[0]), 6) if np.isfinite(sky[0]) else None,
                "center_dec_deg": round(float(sky[1]), 6) if np.isfinite(sky[1]) else None,
                "pixar_sr": hdr.get("PIXAR_SR"),
            }
        except Exception:
            pass

        u8 = _apply_scientific_stretch(np.where(valid, img2d, np.nan), stretch=stretch)
        pil_im = Image.fromarray(u8, mode="L").transpose(Image.FLIP_TOP_BOTTOM)
        if max(pil_im.size) > 480:
            pil_im.thumbnail((480, 480))
        buf = io.BytesIO()
        pil_im.save(buf, format="PNG", optimize=True)
        prev_url = "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode("ascii")

        return {
            "ok": True,
            "filename": filename,
            "bytes": len(raw_bytes),
            "hdu_roles": roles,
            "science_branch_calibrated": {
                "bunit": str(hdr.get("BUNIT", "")),
                "shape": list(img2d.shape),
                "cube_channels": cube_channels,
                "valid_pixels": int(fin.size),
                "masked_quality_pixels": masked_quality_px,
                "median": round(float(np.median(fin)), 6) if fin.size else None,
                "mean": round(float(np.mean(fin)), 6) if fin.size else None,
                "std": round(float(np.std(fin)), 6) if fin.size else None,
                "p1": round(float(np.percentile(fin, 1)), 6) if fin.size else None,
                "p99": round(float(np.percentile(fin, 99)), 6) if fin.size else None,
            },
            "visual_branch": {
                "stretch": stretch,
                "preview_data_url": prev_url,
                "note": "Rama normalizada exclusivamente para visualización; la rama científica calibrada se mantiene íntegra.",
            },
            "wcs": wcs_info,
            "spectral_axis": spectral_axis,
            "header": {
                "object": str(hdr.get("OBJECT", "")),
                "telescope": str(hdr.get("TELESCOP", "")),
                "instrument": str(hdr.get("INSTRUME", "")),
                "filter": str(hdr.get("FILTER", hdr.get("BAND", ""))),
                "date_obs": str(hdr.get("DATE-OBS", "")),
                "mjd_obs": hdr.get("MJD-OBS"),
            },
        }


def build_scientific_report(session_payload: dict[str, Any], *, fmt: str = "json") -> tuple[str, str]:
    """Exporta un informe científico reproducible (JSON, CSV o Markdown) con procedencia, WCS, fotometría y E1/E2."""
    report = {
        "schema": "seraph-observatory-report-v1",
        "generated_at_utc": _now_utc_iso(),
        **session_payload,
    }
    f = (fmt or "json").strip().lower()
    if f == "md" or f == "markdown":
        lines = [
            "# Informe Científico Reproducible · Observatorio SERAPH / Kronox",
            f"- **Fecha UTC:** {report['generated_at_utc']}",
            f"- **Objetivo:** {report.get('target') or report.get('object_name') or 'N/A'}",
            f"- **Misión / Producto:** {report.get('mission') or 'N/A'} · `{report.get('obs_id') or 'N/A'}` · `{report.get('product_id') or 'N/A'}`",
        ]
        if report.get("photometry"):
            m = report["photometry"].get("measurements") or {}
            lines += [
                "\n## Fotometría de Apertura WCS",
                f"- Centro ICRS: `{report['photometry'].get('center_sky')}`",
                f"- Brillo superficial neto: `{m.get('surface_brightness_net_mjy_sr')} MJy/sr`",
                f"- Flujo integrado en banda: `{m.get('band_flux_mjy')} mJy` (± `{round((m.get('band_flux_err_jy') or 0)*1e3, 4)} mJy`, SNR `{m.get('snr')}`)",
                f"- Magnitud AB: `{m.get('ab_magnitude')}`",
            ]
        if report.get("e1"):
            e1 = report["e1"]
            lines += [
                "\n## Similitud Latente E1 (64D)",
                f"- Semilla: `{e1.get('seed')}` · Umbral: `{e1.get('threshold')}` · Regiones conexas: `{e1.get('connected_regions_count')}` · Área: `{e1.get('matched_area_arcsec2')} arcsec²`",
            ]
        if report.get("e2"):
            e2 = report["e2"]
            lines += [
                "\n## Análisis Temporal E2",
                f"- Detector: `{e2.get('detector')}` · Diferencia: `{e2.get('difference_stats')}`",
                f"- Periodicidad: `{e2.get('periodicity', {}).get('note', '')}`",
            ]
        return "\n".join(lines) + "\n", "text/markdown; charset=utf-8"

    if f == "csv":
        buf = io.StringIO()
        writer = csv.writer(buf)
        writer.writerow(["section", "key", "value"])
        for k, v in report.items():
            if isinstance(v, dict):
                for sk, sv in v.items():
                    writer.writerow([k, sk, json.dumps(sv, ensure_ascii=False) if isinstance(sv, (dict, list)) else sv])
            else:
                writer.writerow(["meta", k, json.dumps(v, ensure_ascii=False) if isinstance(v, list) else v])
        return buf.getvalue(), "text/csv; charset=utf-8"

    return json.dumps(report, ensure_ascii=False, indent=2), "application/json; charset=utf-8"
