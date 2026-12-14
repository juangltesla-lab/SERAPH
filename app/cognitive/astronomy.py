"""Subsistema de investigación astronómica observacional y astrofísica computacional para SERAPH DROID.

Integra directamente las interfaces oficiales de:
- CDS Sesame / SIMBAD / VizieR (resolución de objetos, coordenadas, clasificaciones y catálogos)
- NASA/IPAC IRSA (SIA2, TAP/ADQL, descubrimiento de colecciones y datos SPHEREx / 2MASS / WISE)
- Procesamiento real de archivos FITS + WCS con Astropy (separando datos científicos de escalas de visualización)
- ESA Gaia Archive (TAP/ADQL sobre gaiadr3.gaia_source con evaluación rigurosa de paralaje/incertidumbre)
- NASA Exoplanet Archive (TAP/ADQL sobre pscomppars / ps)
- NASA/JPL Horizons (vectores de estado y efemérides verificables para simulaciones orbitales)

Principios de diseño (Raspberry Pi 5 · 8 GB RAM):
- Carga diferida de Astropy y caché local acotada en disco con fecha de recuperación explícita.
- Trazabilidad y procedencia científica completa en cada respuesta (nunca inventa datos ni confunde
  observaciones reales con simulaciones o reconstrucciones conceptuales).
"""
from __future__ import annotations

import asyncio
import base64
import hashlib
import io
import json
import math
import re
import time
import urllib.parse
import xml.etree.ElementTree as ET
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import httpx
import numpy as np

from .. import config
from ..telemetry import record
from .capabilities import report_service_status

# Endpoints oficiales verificados (priorizando espejos estables CfA Harvard + IRSA + STScI)
SESAME_ENDPOINTS = (
    "https://vizier.cfa.harvard.edu/viz-bin/nph-sesame/-oxp/SNV",
    "https://cdsweb.u-strasbg.fr/cgi-bin/nph-sesame/-oxp/SNV",
    "https://cds.unistra.fr/cgi-bin/nph-sesame/-oxp/SNV",
)
NED_LOOKUP_URL = "https://ned.ipac.caltech.edu/srs/ObjectLookup"
SIMBAD_TAP_SYNC = "https://simbad.cfa.harvard.edu/simbad/sim-tap/sync"
SIMBAD_TAP_ENDPOINTS = (
    "https://simbad.cfa.harvard.edu/simbad/sim-tap/sync",
    "https://simbad.cds.unistra.fr/simbad/sim-tap/sync",
)
VIZIER_TAP_SYNC = "https://tapvizier.cds.unistra.fr/TAPVizieR/tap/sync"
VIZIER_ASU_ENDPOINTS = (
    "https://vizier.cfa.harvard.edu/viz-bin/asu-tsv",
    "https://vizier.cds.unistra.fr/viz-bin/asu-tsv",
)
IRSA_SIA_URL = "https://irsa.ipac.caltech.edu/SIA"
IRSA_TAP_SYNC = "https://irsa.ipac.caltech.edu/TAP/sync"
MAST_INVOKE_URL = "https://mast.stsci.edu/api/v0/invoke"
MAST_DOWNLOAD_URL = "https://mast.stsci.edu/api/v0.1/Download/file"
GAIA_TAP_SYNC = "https://gea.esac.esa.int/tap-server/tap/sync"
GAIA_TAP_ENDPOINTS = (
    "https://gea.esac.esa.int/tap-server/tap/sync",
    "https://gaia.ari.uni-heidelberg.de/tap/sync",
)
EXOPLANET_TAP_SYNC = "https://exoplanetarchive.ipac.caltech.edu/TAP/sync"
HORIZONS_API_URL = "https://ssd.jpl.nasa.gov/api/horizons.api"

# Catálogo verificado de subregiones astronómicas (distintas del centro del objeto padre en SIMBAD)
SUBREGION_CATALOG: dict[str, dict[str, Any]] = {
    "pilares de la creacion": {
        "canonical_name": "M16 · Pilares de la Creación",
        "parent_object": "M16 (Nebulosa del Águila)",
        "ra_deg": 274.72623,
        "dec_deg": -13.84324,
        "recommended_fov_deg": 0.085,
        "search_radius_deg": 0.08,
        "otype": "HII Subregion (Pillars of Creation in M16)",
        "preferred_proposals": ["2739"],
        "aliases": ["Pillars of Creation", "Pilares de la Creación", "M16 Pillars", "JWST Program 2739", "Eagle Nebula Pillars"],
        "subfeatures": {
            "pilar central": {"ra_deg": 274.7255, "dec_deg": -13.8425, "fov_deg": 0.025, "label": "Pilar central de M16"},
            "central pillar": {"ra_deg": 274.7255, "dec_deg": -13.8425, "fov_deg": 0.025, "label": "Pilar central de M16"},
            "pilar izquierdo": {"ra_deg": 274.7150, "dec_deg": -13.8350, "fov_deg": 0.028, "label": "Pilar izquierdo (principal) de M16"},
            "pilar derecho": {"ra_deg": 274.7360, "dec_deg": -13.8515, "fov_deg": 0.025, "label": "Pilar derecho de M16"},
        },
        "subregion_note": "Subregión de los Pilares de la Creación dentro de M16 (Nebulosa del Águila), observada por JWST Programa 2739 (NIRCam y MIRI).",
    },
    "pillars of creation": {
        "alias_of": "pilares de la creacion",
    },
    "pilares del aguila": {
        "alias_of": "pilares de la creacion",
    },
    "m16 pillars": {
        "alias_of": "pilares de la creacion",
    },
    "acantilados cosmicos": {
        "canonical_name": "NGC 3324 · Acantilados Cósmicos (Carina)",
        "parent_object": "Complejo de Carina (NGC 3324 / NGC 3372)",
        "ra_deg": 159.2225,
        "dec_deg": -58.6225,
        "recommended_fov_deg": 0.11,
        "search_radius_deg": 0.12,
        "otype": "HII Subregion (Cosmic Cliffs, NGC 3324)",
        "preferred_proposals": ["2731"],
        "aliases": ["Cosmic Cliffs", "Acantilados Cósmicos", "NGC 3324", "JWST Program 2731"],
        "subregion_note": "Borde noroeste de la cavidad de NGC 3324 en el complejo de Carina, observado por JWST Programa 2731 (ERO).",
    },
    "cosmic cliffs": {
        "alias_of": "acantilados cosmicos",
    },
    "quinteto de stephan": {
        "canonical_name": "Quinteto de Stephan (HCG 92)",
        "parent_object": "HCG 92",
        "ra_deg": 338.9946,
        "dec_deg": 33.9658,
        "recommended_fov_deg": 0.12,
        "search_radius_deg": 0.12,
        "otype": "Compact Galaxy Group",
        "preferred_proposals": ["2732"],
        "aliases": ["Stephan's Quintet", "Quinteto de Stephan", "HCG 92", "NGC 7318", "JWST Program 2732"],
        "subregion_note": "Grupo compacto de galaxias HCG 92 observado por JWST Programa 2732 (NIRCam y MIRI).",
    },
    "stephan's quintet": {
        "alias_of": "quinteto de stephan",
    },
    "stephans quintet": {
        "alias_of": "quinteto de stephan",
    },
    "smacs 0723": {
        "canonical_name": "SMACS J0723.3-7327 (Primer Campo Profundo de Webb)",
        "parent_object": "SMACS 0723",
        "ra_deg": 110.8375,
        "dec_deg": -73.4547,
        "recommended_fov_deg": 0.06,
        "search_radius_deg": 0.08,
        "otype": "Galaxy Cluster (Gravitational Lens)",
        "preferred_proposals": ["2736"],
        "aliases": ["SMACS 0723", "SMACS J0723.3-7327", "Webb First Deep Field", "JWST Program 2736"],
        "subregion_note": "Cúmulo de galaxias lente SMACS 0723 observado en el programa ERO JWST 2736.",
    },
    "nebulosa del anillo sur": {
        "canonical_name": "NGC 3132 · Nebulosa del Anillo Sur",
        "parent_object": "NGC 3132",
        "ra_deg": 151.7573,
        "dec_deg": -40.4364,
        "recommended_fov_deg": 0.05,
        "search_radius_deg": 0.06,
        "otype": "Planetary Nebula",
        "preferred_proposals": ["2733"],
        "aliases": ["Southern Ring Nebula", "NGC 3132", "Nebulosa del Anillo Sur", "JWST Program 2733"],
        "subregion_note": "Nebulosa planetaria NGC 3132 observada por JWST Programa 2733 (NIRCam y MIRI).",
    },
    "southern ring nebula": {
        "alias_of": "nebulosa del anillo sur",
    },
    "nebulosa de la tarantula": {
        "canonical_name": "30 Doradus · Nebulosa de la Tarántula",
        "parent_object": "30 Doradus (NGC 2070, LMC)",
        "ra_deg": 84.67665,
        "dec_deg": -69.10092,
        "recommended_fov_deg": 0.14,
        "search_radius_deg": 0.12,
        "otype": "Giant HII Region",
        "preferred_proposals": ["2729"],
        "aliases": ["30 Dor", "30 Doradus", "Tarantula Nebula", "NGC 2070"],
        "subregion_note": "Región de formación estelar gigante 30 Doradus en la Gran Nube de Magallanes.",
    },
    "nebulosa de carina": {
        "canonical_name": "NGC 3324 / NGC 3372 · Nebulosa de Carina (Acantilados Cósmicos)",
        "parent_object": "Nebulosa de Carina (NGC 3372)",
        "ra_deg": 159.2225,
        "dec_deg": -58.6225,
        "recommended_fov_deg": 0.12,
        "search_radius_deg": 0.14,
        "otype": "HII Region / Carina Complex",
        "preferred_proposals": ["2731"],
        "aliases": ["Carina Nebula", "NGC 3324", "NGC 3372", "Cosmic Cliffs", "Acantilados Cósmicos"],
        "subregion_note": "Campo de los Acantilados Cósmicos (NGC 3324) en el complejo de la Nebulosa de Carina (JWST Programa 2731).",
    },
    "carina nebula": {
        "alias_of": "nebulosa de carina",
    },
    "barra de orion": {
        "canonical_name": "M42 · Barra de Orión (Orion Bar)",
        "parent_object": "M42 (Nebulosa de Orión)",
        "ra_deg": 83.8350,
        "dec_deg": -5.4170,
        "recommended_fov_deg": 0.06,
        "search_radius_deg": 0.08,
        "otype": "Photodissociation Region (PDR)",
        "preferred_proposals": ["1288"],
        "aliases": ["Orion Bar", "Barra de Orión", "M42 PDR", "PDRs4All"],
        "subregion_note": "Región de fotodisociación Barra de Orión en M42 (Programa ERS JWST 1288 PDRs4All).",
    },
    "orion bar": {
        "alias_of": "barra de orion",
    },
}

# Términos genuinamente ambiguos que requieren desambiguación explícita si no se especifica el cuerpo/región
AMBIGUOUS_TARGETS: dict[str, dict[str, Any]] = {
    "titan": {
        "reason": "«Titán» puede referirse a la luna de Saturno (cuerpo móvil del Sistema Solar sin coordenadas fijas en el cielo profundo) o a otras designaciones de catálogo.",
        "candidates": [
            {"label": "Titán (luna de Saturno · Sistema Solar / JPL Horizons)", "query": "Titan", "kind": "solar_system", "archive": "horizons_or_jwst_moving"},
            {"label": "Saturno (planeta anfitrión · JWST / Horizons)", "query": "Saturn", "kind": "solar_system"},
        ],
    },
    "europa": {
        "reason": "«Europa» es un cuerpo móvil del Sistema Solar (luna de Júpiter) cuyas coordenadas celestes dependen de la fecha de observación.",
        "candidates": [
            {"label": "Europa (luna de Júpiter · JPL Horizons / JWST)", "query": "Europa", "kind": "solar_system"},
            {"label": "Júpiter (planeta anfitrión)", "query": "Jupiter", "kind": "solar_system"},
        ],
    },
    "vela": {
        "reason": "«Vela» puede referirse a la constelación completa, al remanente de supernova de Vela (Vela SNR) o al púlsar de Vela (PSR B0833-45).",
        "candidates": [
            {"label": "Púlsar de Vela (PSR B0833-45)", "query": "PSR B0833-45", "ra_deg": 128.836, "dec_deg": -45.176},
            {"label": "Remanente de Supernova de Vela (Vela SNR)", "query": "Vela SNR", "ra_deg": 128.5, "dec_deg": -45.2},
            {"label": "Vela X-1 (binaria de rayos X)", "query": "Vela X-1", "ra_deg": 135.529, "dec_deg": -40.555},
        ],
    },
}

# Alias en español -> designación canónica internacional para resolución exacta en CDS Sesame
SPANISH_ASTRO_ALIASES: dict[str, str] = {
    "nebulosa del corazon": "IC 1805",
    "nebulosa del corazón": "IC 1805",
    "heart nebula": "IC 1805",
    "estrella de barnard": "Barnard's Star",
    "barnard": "Barnard's Star",
    "nebulosa de orion": "M42",
    "nebulosa de orión": "M42",
    "orion": "M42",
    "andromeda": "M31",
    "andrómeda": "M31",
    "galaxia de andromeda": "M31",
    "galaxia de andrómeda": "M31",
    "nebulosa de carina": "NGC 3372",
    "carina": "NGC 3372",
    "nebulosa del cangrejo": "M1",
    "nebulosa del aguila": "M16",
    "nebulosa del águila": "M16",
    "eagle nebula": "M16",
    "nebulosa del anillo": "M57",
    "ring nebula": "M57",
    "nebulosa del iris": "NGC 7023",
    "centro galactico": "Sgr A*",
    "centro galáctico": "Sgr A*",
    "sagitario a": "Sgr A*",
    "sagitario a*": "Sgr A*",
    "proxima centauri": "Proxima Cen",
    "próxima centauri": "Proxima Cen",
    "sirio": "Sirius",
    "betelgeuse": "Betelgeuse",
    "vega": "Vega",
    "pleyades": "M45",
    "pléyades": "M45",
    "galaxia del remolino": "M51",
    "galaxia del cigarro": "M82",
    "galaxia del sombrero": "M104",
    "galaxia fantasma": "M74",
    "phantom galaxy": "M74",
    "rueda de carro": "Cartwheel Galaxy",
    "galaxia rueda de carro": "Cartwheel Galaxy",
    "cartwheel": "Cartwheel Galaxy",
    "casiopea a": "Cas A",
    "cassiopeia a": "Cas A",
    "tarantula": "30 Dor",
    "nebulosa de la tarantula": "30 Dor",
    "nebulosa de la tarántula": "30 Dor",
    "nu andromedae": "nu And",
    "nu de andromeda": "nu And",
    "nu de andrómeda": "nu And",
    "galaxia del molinete": "M101",
    "molinete": "M101",
    "nebulosa cabeza de caballo": "Horsehead Nebula",
    "cabeza de caballo": "Horsehead Nebula",
    "nebulosa del velo": "Veil Nebula",
    "omega centauri": "NGC 5139",
    "cumulo de hercules": "M13",
    "cúmulo de hércules": "M13",
    "nebulosa de la laguna": "M8",
    "nebulosa trifida": "M20",
    "nebulosa trífida": "M20",
    "nebulosa roseta": "NGC 2237",
    "nebulosa norteamerica": "NGC 7000",
    "nebulosa norteamérica": "NGC 7000",
    "galaxia del triangulo": "M33",
    "galaxia del triángulo": "M33",
    "galaxia de bode": "M81",
    "estrella polar": "Polaris",
    "alfa centauri": "Alpha Cen",
    "altair": "Altair",
    "deneb": "Deneb",
    "rigel": "Rigel",
    "aldebaran": "Aldebaran",
    "aldebarán": "Aldebaran",
    "antares": "Antares",
    "arturo": "Arcturus",
    "canopus": "Canopus",
    "fomalhaut": "Fomalhaut",
    "espiga": "Spica",
    "capella": "Capella",
    "procion": "Procyon",
    "proción": "Procyon",
}

# Pares ópticos simultáneos de detectores SPHEREx (divisor dicroico: 2 campos de visión simultáneos)
SPHEREX_DETECTOR_PAIRS: dict[str, list[int]] = {
    "D1+D4": [1, 4],
    "D2+D5": [2, 5],
    "D3+D6": [3, 6],
}

# Detectores LVF oficiales de SPHEREx (6 detectores, 0.75 - 5.00 µm, 102 canales espectrales totales)
SPHEREX_DETECTORS: list[dict[str, Any]] = [
    {"detector": 1, "wave_min_um": 0.75, "wave_max_um": 1.11, "channels": 17, "resolving_power": 41, "science": "Continuo óptico/NIR, Paschen-γ"},
    {"detector": 2, "wave_min_um": 1.11, "wave_max_um": 1.64, "channels": 17, "resolving_power": 41, "science": "Banda J/H, Paschen-β, pico estelar H⁻"},
    {"detector": 3, "wave_min_um": 1.64, "wave_max_um": 2.42, "channels": 17, "resolving_power": 41, "science": "Choques [Fe II], Paschen-α, H₂"},
    {"detector": 4, "wave_min_um": 2.42, "wave_max_um": 3.82, "channels": 17, "resolving_power": 35, "science": "Hielo de H₂O (3.05 µm), PAH (3.3 µm)"},
    {"detector": 5, "wave_min_um": 3.82, "wave_max_um": 4.42, "channels": 17, "resolving_power": 110, "science": "Hielo de CO₂ (4.27 µm), Brackett-α"},
    {"detector": 6, "wave_min_um": 4.42, "wave_max_um": 5.00, "channels": 17, "resolving_power": 130, "science": "Hielo de CO (4.67 µm), polvo tibio"},
]

# Códigos NAIF estándar para NASA/JPL Horizons (Sistema Solar)
HORIZONS_BODY_IDS: dict[str, tuple[str, str]] = {
    "sol": ("10", "Sun"),
    "sun": ("10", "Sun"),
    "mercurio": ("199", "Mercury"),
    "mercury": ("199", "Mercury"),
    "venus": ("299", "Venus"),
    "tierra": ("399", "Earth"),
    "earth": ("399", "Earth"),
    "luna": ("301", "Moon"),
    "moon": ("301", "Moon"),
    "marte": ("499", "Mars"),
    "mars": ("499", "Mars"),
    "jupiter": ("599", "Jupiter"),
    "júpiter": ("599", "Jupiter"),
    "saturno": ("699", "Saturn"),
    "saturn": ("699", "Saturn"),
    "urano": ("799", "Uranus"),
    "uranus": ("799", "Uranus"),
    "neptuno": ("899", "Neptune"),
    "neptune": ("899", "Neptune"),
    "pluton": ("999", "Pluto"),
    "plutón": ("999", "Pluto"),
    "ceres": ("1;", "1 Ceres"),
}

# Registro honesto de integraciones futuras planificadas (Sección 24 — nunca declaradas operativas hasta comprobarse)
FUTURE_INTEGRATIONS: list[dict[str, str]] = [
    {"id": "ads", "name": "NASA Astrophysics Data System", "status": "planned", "note": "Requiere token ADS API"},
    {"id": "arxiv", "name": "arXiv OAI/Atom API", "status": "planned", "note": "Adaptador bibliográfico extensible"},
    {"id": "crossref", "name": "Crossref Metadata API", "status": "planned", "note": "Resolución DOI bibliográfica"},
    {"id": "openalex", "name": "OpenAlex Scholarly Graph", "status": "planned", "note": "Grafo académico abierto"},
    {"id": "chandra", "name": "Chandra Data Archive", "status": "planned", "note": "Rayos X CSC/TAP planificado"},
    {"id": "esa_archives", "name": "ESA Sky / XMM / Euclid Archives", "status": "planned", "note": "Extensión TAP ESA"},
]

# Caché acotada para Raspberry Pi 5 (cache-first + coalescing de peticiones concurrentes)
_CACHE_DIR = config.DATA / "astro_cache"
_OVERLAY_CACHE_DIR = _CACHE_DIR / "overlays"
_MEMORY_CACHE: dict[str, tuple[float, float, dict[str, Any]]] = {}  # key -> (ts, ttl, payload)
_INFLIGHT_TASKS: dict[str, asyncio.Task] = {}
_CACHE_SCHEMA_VERSION = "v2"
_CACHE_TTL_S = 1800.0
_EMPTY_CACHE_TTL_S = 300.0
_MAX_CACHE_ITEMS = 96
_MAX_FITS_BYTES = 15 * 1024 * 1024  # Límite estricto 15 MB para RPi 5
_CACHE_STATS: dict[str, int] = {"hits": 0, "misses": 0, "coalesced": 0, "network_calls": 0}


def astro_cache_stats() -> dict[str, int]:
    return dict(_CACHE_STATS)


def clear_astro_cache(*, memory_only: bool = True) -> None:
    _MEMORY_CACHE.clear()
    if not memory_only and _CACHE_DIR.exists():
        for p in _CACHE_DIR.glob("*.json"):
            p.unlink(missing_ok=True)


def _now_utc_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def _normalize_text_key(raw: str) -> str:
    import unicodedata
    s = "".join(c for c in unicodedata.normalize("NFD", (raw or "").strip()) if not unicodedata.combining(c))
    return re.sub(r"\s+", " ", s).strip().lower()


def _cache_get(key: str) -> dict[str, Any] | None:
    now = time.monotonic()
    entry = _MEMORY_CACHE.get(key)
    if entry and (now - entry[0]) < entry[1]:
        _CACHE_STATS["hits"] += 1
        res = dict(entry[2])
        res["cached"] = True
        res["cache_tier"] = "memory"
        return res
    disk_file = _CACHE_DIR / f"{hashlib.sha256(key.encode('utf-8')).hexdigest()[:24]}.json"
    if disk_file.is_file():
        try:
            age = time.time() - disk_file.stat().st_mtime
            data = json.loads(disk_file.read_text(encoding="utf-8"))
            if isinstance(data, dict):
                ttl = _EMPTY_CACHE_TTL_S if data.get("empty") else _CACHE_TTL_S
                if age < ttl:
                    _CACHE_STATS["hits"] += 1
                    _MEMORY_CACHE[key] = (now, ttl, dict(data))
                    data["cached"] = True
                    data["cache_tier"] = "disk"
                    return data
        except Exception:
            pass
    _CACHE_STATS["misses"] += 1
    return None


def _cache_put(key: str, payload: dict[str, Any], *, ttl_s: float | None = None) -> None:
    # Nunca cachear fallos de red/servicio como resultados válidos
    if payload.get("status") == "service_error" or (payload.get("ok") is False and not payload.get("ambiguous")):
        return
    ttl = ttl_s if ttl_s is not None else (_EMPTY_CACHE_TTL_S if payload.get("empty") else _CACHE_TTL_S)
    if len(_MEMORY_CACHE) >= _MAX_CACHE_ITEMS:
        oldest = min(_MEMORY_CACHE.items(), key=lambda kv: kv[1][0])[0]
        _MEMORY_CACHE.pop(oldest, None)
    _MEMORY_CACHE[key] = (time.monotonic(), ttl, dict(payload))
    try:
        _CACHE_DIR.mkdir(parents=True, exist_ok=True)
        disk_file = _CACHE_DIR / f"{hashlib.sha256(key.encode('utf-8')).hexdigest()[:24]}.json"
        disk_file.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")
        # Mantener caché de disco acotada en RPi 5
        files = sorted(_CACHE_DIR.glob("*.json"), key=lambda p: p.stat().st_mtime)
        for old in files[:-120]:
            old.unlink(missing_ok=True)
    except Exception:
        pass


async def _coalesced_call(key: str, factory):
    """Coalesce concurrent identical network queries so duplicate requests share one upstream call."""
    existing = _INFLIGHT_TASKS.get(key)
    if existing is not None and not existing.done():
        _CACHE_STATS["coalesced"] += 1
        return await asyncio.shield(existing)
    task = asyncio.create_task(factory())
    _INFLIGHT_TASKS[key] = task
    try:
        return await task
    finally:
        if _INFLIGHT_TASKS.get(key) is task:
            _INFLIGHT_TASKS.pop(key, None)


def _make_provenance(
    *,
    object_name: str = "",
    mission: str = "",
    instrument: str = "",
    dataset: str = "",
    data_release: str = "",
    obs_date: str = "",
    ra_deg: float | None = None,
    dec_deg: float | None = None,
    reference_frame: str = "ICRS (J2000)",
    wavelength: str = "",
    detector: str = "",
    product_id: str = "",
    source_url: str = "",
    reference: str = "",
    doi: str = "",
    transformations: list[str] | None = None,
    data_category: str = "observational_catalog",
) -> dict[str, Any]:
    return {
        "object": object_name,
        "mission": mission,
        "instrument": instrument,
        "dataset": dataset,
        "data_release": data_release,
        "obs_date": obs_date,
        "queried_at": _now_utc_iso(),
        "coords": {"ra_deg": round(ra_deg, 6), "dec_deg": round(dec_deg, 6)} if (ra_deg is not None and dec_deg is not None) else None,
        "reference_frame": reference_frame,
        "wavelength": wavelength,
        "detector": detector,
        "product_id": product_id,
        "source_url": source_url,
        "reference": reference,
        "doi": doi,
        "transformations": list(transformations or []),
        "data_category": data_category,
    }


def _parse_votable_rows(xml_text: str, *, max_rows: int = 40) -> tuple[list[str], list[dict[str, Any]]]:
    """Parsea un VOTable XML estándar IVOA (usado por IRSA SIA2/TAP, Gaia TAP, VizieR TAP)."""
    root = ET.fromstring(xml_text)
    fields: list[str] = []
    for elem in root.iter():
        tag = elem.tag.split("}")[-1]
        if tag == "FIELD":
            fields.append(elem.attrib.get("name") or elem.attrib.get("ID") or f"col_{len(fields)}")
    rows: list[dict[str, Any]] = []
    for elem in root.iter():
        if elem.tag.split("}")[-1] == "TR":
            vals = [(td.text or "").strip() for td in elem if td.tag.split("}")[-1] == "TD"]
            row: dict[str, Any] = {}
            for i, col in enumerate(fields):
                raw_v = vals[i] if i < len(vals) else ""
                if raw_v == "":
                    row[col] = None
                else:
                    try:
                        if "." in raw_v or "e" in raw_v.lower():
                            row[col] = float(raw_v)
                        else:
                            row[col] = int(raw_v)
                    except ValueError:
                        row[col] = raw_v
            rows.append(row)
            if len(rows) >= max_rows:
                break
    return fields, rows


def _canonical_query_name(raw: str) -> str:
    q = re.sub(r"\s+", " ", (raw or "").strip())
    low = q.lower()
    if low in SPANISH_ASTRO_ALIASES:
        return SPANISH_ASTRO_ALIASES[low]
    for k, v in SPANISH_ASTRO_ALIASES.items():
        if k in low:
            return v
    return q


def _lookup_subregion(raw: str) -> dict[str, Any] | None:
    norm = _normalize_text_key(raw)
    # Quitar artículos iniciales
    norm = re.sub(r"^(?:los|las|el|la|the)\s+", "", norm).strip()
    entry = SUBREGION_CATALOG.get(norm)
    if entry is None:
        for k, v in SUBREGION_CATALOG.items():
            if k in norm:
                entry = v
                break
    if entry is None:
        return None
    if "alias_of" in entry:
        entry = SUBREGION_CATALOG.get(entry["alias_of"])
    return dict(entry) if entry else None


def _parse_coordinates_with_frame(raw: str) -> dict[str, Any] | None:
    """Parsea coordenadas explícitas (grados decimales ICRS/FK5/GAL o sexagesimales HMS/DMS)."""
    text = (raw or "").strip()
    frame = "ICRS"
    if re.search(r"\b(?:gal(?:actic[oa]?)?|l\s*[,=].*b\s*[,=])\b", text, re.I):
        frame = "Galactic"
    elif re.search(r"\bfk5|j2000\b", text, re.I):
        frame = "FK5 (J2000)"

    cleaned = re.sub(r"\b(?:icrs|fk5|j2000|gal(?:actic[oa]?)?|ra|dec|ar|coord(?:enadas?)?)\b[:=]?", " ", text, flags=re.I)
    cleaned = re.sub(r"[°º]", " ", cleaned).strip()

    # 1. Sexagesimal: 18h18m54.3s -13d50m35s  o  18:18:54.3 -13:50:35
    m_sex = re.search(
        r"(\d{1,2})\s*[h:]\s*(\d{1,2})\s*[m:]\s*(\d{1,2}(?:\.\d+)?)s?\s*[,;\s]+\s*([+-]?\d{1,2})\s*[d°:]\s*(\d{1,2})\s*[m':]\s*(\d{1,2}(?:\.\d+)?)[\"s]?",
        cleaned,
        re.I,
    )
    if m_sex:
        rh, rm, rs = float(m_sex.group(1)), float(m_sex.group(2)), float(m_sex.group(3))
        dd_s = m_sex.group(4)
        sign = -1.0 if dd_s.startswith("-") else 1.0
        dd, dm, ds = abs(float(dd_s)), float(m_sex.group(5)), float(m_sex.group(6))
        ra = (rh + rm / 60.0 + rs / 3600.0) * 15.0
        dec = sign * (dd + dm / 60.0 + ds / 3600.0)
        if 0.0 <= ra <= 360.0 and -90.0 <= dec <= 90.0:
            return {"ra_deg": round(ra, 6), "dec_deg": round(dec, 6), "frame": frame, "units": "HMS/DMS -> deg"}

    # 2. Decimal: 274.700, -13.807  o  274.700 -13.807
    m_dec = re.match(r"^\s*([+-]?\d+(?:\.\d+)?)\s*[,;\s]+\s*([+-]?\d+(?:\.\d+)?)\s*$", cleaned)
    if m_dec:
        c1, c2 = float(m_dec.group(1)), float(m_dec.group(2))
        if frame == "Galactic":
            if not (0.0 <= c1 <= 360.0 and -90.0 <= c2 <= 90.0):
                raise ValueError("Coordenadas galácticas fuera de rango (l ∈ [0, 360], b ∈ [-90, 90]).")
            from astropy.coordinates import SkyCoord
            import astropy.units as u
            icrs = SkyCoord(l=c1 * u.deg, b=c2 * u.deg, frame="galactic").icrs
            return {
                "ra_deg": round(float(icrs.ra.deg), 6),
                "dec_deg": round(float(icrs.dec.deg), 6),
                "frame": f"Galactic ({c1:.4f}, {c2:.4f}) -> ICRS",
                "units": "deg",
            }
        if not (0.0 <= c1 <= 360.0 and -90.0 <= c2 <= 90.0):
            raise ValueError("Coordenadas fuera de rango válido (RA ∈ [0, 360], Dec ∈ [-90, 90]).")
        return {"ra_deg": round(c1, 6), "dec_deg": round(c2, 6), "frame": frame, "units": "deg"}
    return None


# ==============================================================================
# 1. CDS SESAME / SIMBAD / VIZIER + SUBREGIONES + CACHE-FIRST
# ==============================================================================

async def resolve_astronomical_object(
    http: httpx.AsyncClient,
    query: str,
    *,
    allow_cache: bool = True,
    mission_hint: str = "",
) -> dict[str, Any]:
    """Resuelve un nombre astronómico, subregión verificada o coordenadas explícitas (cache-first + coalescing)."""
    q_raw = (query or "").strip()
    if not q_raw:
        raise ValueError("Especifica un nombre de objeto astronómico o coordenadas (RA, Dec).")

    # 1) Coordenadas directas con marco y unidades explícitas (ICRS / FK5 / Galactic / HMS-DMS)
    parsed_coord = _parse_coordinates_with_frame(q_raw)
    if parsed_coord is not None:
        ra, dec = parsed_coord["ra_deg"], parsed_coord["dec_deg"]
        cname = f"ICRS ({ra:.5f}, {dec:.5f})"
        return {
            "ok": True,
            "query": q_raw,
            "canonical_name": cname,
            "ra_deg": ra,
            "dec_deg": dec,
            "otype": "Coordinates",
            "object_type": "Coordinates",
            "reference_frame": parsed_coord["frame"],
            "units": parsed_coord["units"],
            "aliases": [],
            "resolver": f"Direct Coordinates ({parsed_coord['frame']})",
            "cached": False,
            "is_subregion": False,
            "provenance": _make_provenance(
                object_name=cname,
                dataset="Direct input",
                ra_deg=ra,
                dec_deg=dec,
                reference_frame=parsed_coord["frame"],
                data_category="observational_catalog",
            ),
        }

    norm_q = _normalize_text_key(q_raw)

    # 2) Detección honesta de nombres ambiguos (ej. "Titán", "Europa", "Vela")
    if norm_q in AMBIGUOUS_TARGETS:
        amb = AMBIGUOUS_TARGETS[norm_q]
        return {
            "ok": False,
            "ambiguous": True,
            "status": "ambiguous",
            "query": q_raw,
            "error": amb["reason"],
            "candidates": amb["candidates"],
            "cached": False,
        }

    # 3) Subregiones científicas verificadas (distingue ej. Pilares de la Creación del centro global de M16)
    sub = _lookup_subregion(q_raw)
    if sub is not None:
        return {
            "ok": True,
            "query": q_raw,
            "resolved_query": sub["canonical_name"],
            "canonical_name": sub["canonical_name"],
            "parent_object": sub.get("parent_object", ""),
            "ra_deg": sub["ra_deg"],
            "dec_deg": sub["dec_deg"],
            "recommended_fov_deg": sub.get("recommended_fov_deg", 0.1),
            "search_radius_deg": sub.get("search_radius_deg", 0.08),
            "preferred_proposals": list(sub.get("preferred_proposals") or []),
            "subfeatures": dict(sub.get("subfeatures") or {}),
            "is_subregion": True,
            "subregion_note": sub.get("subregion_note", ""),
            "otype": sub.get("otype", "Subregion"),
            "object_type": sub.get("otype", "Subregion"),
            "aliases": list(sub.get("aliases") or []),
            "resolver": "SERAPH Verified Subregion Catalog (STScI / SIMBAD cross-checked)",
            "cached": False,
            "provenance": _make_provenance(
                object_name=sub["canonical_name"],
                mission="STScI / CDS",
                dataset="Verified Subregion Reference",
                ra_deg=sub["ra_deg"],
                dec_deg=sub["dec_deg"],
                reference=sub.get("subregion_note", ""),
                data_category="observational_catalog",
            ),
        }

    canonical_q = _canonical_query_name(q_raw)
    cache_key = f"sesame:{_CACHE_SCHEMA_VERSION}:{canonical_q.lower()}"

    # 4) CACHE-FIRST (antes de tocar la red!)
    if allow_cache:
        cached = _cache_get(cache_key)
        if cached:
            return cached

    async def _fetch_sesame() -> dict[str, Any]:
        t0 = time.perf_counter()
        last_err = ""
        budget_deadline = t0 + 12.0
        for endpoint in SESAME_ENDPOINTS:
            rem = budget_deadline - time.perf_counter()
            if rem <= 0.4:
                last_err = "Presupuesto de tiempo agotado para CDS Sesame"
                break
            url = f"{endpoint}?{urllib.parse.quote(canonical_q)}"
            try:
                _CACHE_STATS["network_calls"] += 1
                resp = await http.get(url, timeout=min(5.0, rem), follow_redirects=True)
                if resp.status_code != 200:
                    last_err = f"HTTP {resp.status_code}"
                    continue
                root = ET.fromstring(resp.text)
                resolvers_hit: list[dict[str, Any]] = []
                for res_el in root.findall(".//Resolver"):
                    jra = res_el.find("jradeg")
                    jde = res_el.find("jdedeg")
                    if jra is None or jde is None or not jra.text or not jde.text:
                        continue
                    oname_el = res_el.find("oname")
                    otype_el = res_el.find("otype")
                    aliases = [a.text.strip() for a in res_el.findall("alias") if a.text and a.text.strip()][:12]
                    resolvers_hit.append({
                        "resolver": res_el.attrib.get("name", "CDS Sesame"),
                        "canonical_name": (oname_el.text.strip() if (oname_el is not None and oname_el.text) else canonical_q),
                        "ra_deg": float(jra.text),
                        "dec_deg": float(jde.text),
                        "otype": (otype_el.text.strip() if (otype_el is not None and otype_el.text) else ""),
                        "aliases": aliases,
                    })
                if resolvers_hit:
                    best = resolvers_hit[0]
                    out = {
                        "ok": True,
                        "query": q_raw,
                        "resolved_query": canonical_q,
                        "canonical_name": best["canonical_name"],
                        "ra_deg": best["ra_deg"],
                        "dec_deg": best["dec_deg"],
                        "otype": best["otype"],
                        "object_type": best["otype"],
                        "aliases": best["aliases"],
                        "resolver": best["resolver"],
                        "alternatives": resolvers_hit[1:] if len(resolvers_hit) > 1 else [],
                        "is_subregion": False,
                        "cached": False,
                        "provenance": _make_provenance(
                            object_name=best["canonical_name"],
                            mission="CDS Strasbourg",
                            dataset="SIMBAD / NED / VizieR (Sesame)",
                            ra_deg=best["ra_deg"],
                            dec_deg=best["dec_deg"],
                            source_url=url,
                            reference="CDS Sesame Name Resolver",
                            data_category="observational_catalog",
                        ),
                    }
                    _cache_put(cache_key, out)
                    report_service_status("sesame_cds", True, best["canonical_name"])
                    record("astro", "astro_query", (time.perf_counter() - t0) * 1000, "ok", f"sesame:{best['canonical_name']}")
                    return out
                last_err = f"Objeto «{q_raw}» no encontrado en SIMBAD/NED/VizieR."
                # Antes de declarar no encontrado, intentar respaldo NED (extragaláctico) y SIMBAD TAP
                break
            except Exception as exc:
                last_err = f"{type(exc).__name__}: {str(exc)[:120]}"

        # Respaldo 0: STScI MAST Name Lookup (rápido y estable incluso si CDS/CfA limita tasa)
        try:
            mast_req = {"service": "Mast.Name.Lookup", "params": {"input": canonical_q, "format": "json"}}
            mr = await http.post(
                MAST_INVOKE_URL,
                data={"request": json.dumps(mast_req)},
                timeout=5.5,
                follow_redirects=True,
            )
            if mr.status_code == 200:
                mj = mr.json()
                rcoords = mj.get("resolvedCoordinate") or []
                if rcoords and rcoords[0].get("ra") is not None and rcoords[0].get("decl") is not None:
                    c0 = rcoords[0]
                    ra_v = float(c0["ra"])
                    dec_v = float(c0["decl"])
                    cname = str(c0.get("canonicalName") or canonical_q)
                    otype = str(c0.get("objectType") or "")
                    out = {
                        "ok": True,
                        "query": q_raw,
                        "resolved_query": canonical_q,
                        "canonical_name": cname,
                        "ra_deg": round(ra_v, 6),
                        "dec_deg": round(dec_v, 6),
                        "otype": otype,
                        "object_type": otype,
                        "aliases": [],
                        "resolver": f"STScI MAST Name.Lookup ({c0.get('resolver', 'SIMBAD/NED')})",
                        "alternatives": [],
                        "is_subregion": False,
                        "cached": False,
                        "provenance": _make_provenance(
                            object_name=cname,
                            mission="STScI MAST",
                            dataset="Mast.Name.Lookup",
                            ra_deg=ra_v,
                            dec_deg=dec_v,
                            source_url=MAST_INVOKE_URL,
                            reference="STScI MAST Name Resolver",
                            data_category="observational_catalog",
                        ),
                    }
                    _cache_put(cache_key, out)
                    report_service_status("mast_stsci", True, f"resolve:{cname}")
                    record("astro", "astro_query", (time.perf_counter() - t0) * 1000, "ok", f"mast_resolve:{cname}")
                    return out
        except Exception as exc:
            last_err = f"{last_err}; MAST-Name: {type(exc).__name__}"

        # Respaldo 1: NASA/IPAC NED ObjectLookup (útil si Sesame cae o para galaxias/grupos)
        try:
            ned_resp = await http.get(
                NED_LOOKUP_URL,
                params={"name": canonical_q, "of": "json"},
                timeout=4.5,
                follow_redirects=True,
            )
            if ned_resp.status_code == 200:
                ned_j = ned_resp.json()
                pref = (ned_j.get("Preferred") or {})
                pos = (pref.get("Position") or {})
                if pos.get("RA") is not None and pos.get("Dec") is not None:
                    ra_v = float(pos["RA"])
                    dec_v = float(pos["Dec"])
                    cname = str(pref.get("Name") or canonical_q)
                    otype = str((pref.get("ObjectType") or {}).get("Value") or "")
                    out = {
                        "ok": True,
                        "query": q_raw,
                        "resolved_query": canonical_q,
                        "canonical_name": cname,
                        "ra_deg": round(ra_v, 6),
                        "dec_deg": round(dec_v, 6),
                        "otype": otype,
                        "object_type": otype,
                        "aliases": [],
                        "resolver": "NASA/IPAC NED ObjectLookup",
                        "alternatives": [],
                        "is_subregion": False,
                        "cached": False,
                        "provenance": _make_provenance(
                            object_name=cname,
                            mission="NASA/IPAC NED",
                            dataset="NED ObjectLookup",
                            ra_deg=ra_v,
                            dec_deg=dec_v,
                            source_url=str(ned_resp.url),
                            reference="NASA/IPAC Extragalactic Database",
                            data_category="observational_catalog",
                        ),
                    }
                    _cache_put(cache_key, out)
                    report_service_status("ned_ipac", True, cname)
                    record("astro", "astro_query", (time.perf_counter() - t0) * 1000, "ok", f"ned:{cname}")
                    return out
        except Exception as exc:
            last_err = f"{last_err}; NED: {type(exc).__name__}"

        # Respaldo 2: SIMBAD TAP directo por identificador
        safe_id = canonical_q.replace("'", "''")
        sim_adql = (
            f"SELECT TOP 3 b.main_id, b.otype, b.ra, b.dec "
            f"FROM basic AS b JOIN ident AS i ON b.oid = i.oidref "
            f"WHERE i.id = '{safe_id}'"
        )
        for ep in SIMBAD_TAP_ENDPOINTS:
            try:
                sr = await http.post(
                    ep,
                    data={"REQUEST": "doQuery", "LANG": "ADQL", "FORMAT": "json", "QUERY": sim_adql},
                    timeout=5.0,
                    follow_redirects=True,
                )
                if sr.status_code == 200:
                    sj = sr.json()
                    rows_s = sj.get("data") or []
                    if rows_s:
                        cols_s = [c["name"] for c in (sj.get("metadata") or [])]
                        d0 = dict(zip(cols_s, rows_s[0]))
                        if d0.get("ra") is not None and d0.get("dec") is not None:
                            cname = str(d0.get("main_id") or canonical_q).strip()
                            ra_v, dec_v = float(d0["ra"]), float(d0["dec"])
                            otype = str(d0.get("otype") or "")
                            out = {
                                "ok": True,
                                "query": q_raw,
                                "resolved_query": canonical_q,
                                "canonical_name": cname,
                                "ra_deg": round(ra_v, 6),
                                "dec_deg": round(dec_v, 6),
                                "otype": otype,
                                "object_type": otype,
                                "aliases": [],
                                "resolver": "SIMBAD TAP",
                                "alternatives": [],
                                "is_subregion": False,
                                "cached": False,
                                "provenance": _make_provenance(
                                    object_name=cname,
                                    mission="CDS SIMBAD",
                                    dataset="SIMBAD TAP ident/basic",
                                    ra_deg=ra_v,
                                    dec_deg=dec_v,
                                    source_url=ep,
                                    reference="CDS SIMBAD TAP",
                                    data_category="observational_catalog",
                                ),
                            }
                            _cache_put(cache_key, out)
                            report_service_status("simbad_tap", True, cname)
                            record("astro", "astro_query", (time.perf_counter() - t0) * 1000, "ok", f"simbad_tap:{cname}")
                            return out
            except Exception:
                pass

        if "no encontrado" in last_err.lower():
            not_found_out = {
                "ok": False,
                "status": "not_found",
                "empty": True,
                "query": q_raw,
                "error": f"Objeto «{q_raw}» no encontrado en SIMBAD/NED/VizieR.",
                "cached": False,
            }
            _cache_put(cache_key, not_found_out, ttl_s=_EMPTY_CACHE_TTL_S)
            record("astro", "astro_query", (time.perf_counter() - t0) * 1000, "empty", f"not_found:{canonical_q}")
            return not_found_out

        report_service_status("sesame_cds", False, last_err[:80])
        record("astro", "astro_query", (time.perf_counter() - t0) * 1000, "error", f"sesame:{last_err}")
        return {
            "ok": False,
            "status": "service_error",
            "query": q_raw,
            "error": f"No se pudo resolver «{q_raw}» en CDS Sesame / NED / SIMBAD: {last_err}",
        }

    return await _coalesced_call(cache_key, _fetch_sesame)


async def query_vizier_catalog(
    http: httpx.AsyncClient,
    *,
    ra_deg: float,
    dec_deg: float,
    radius_arcmin: float = 5.0,
    catalog: str = "II/246/out",
    limit: int = 15,
) -> dict[str, Any]:
    """Consulta catálogos científicos en CDS VizieR mediante TAP/ADQL (por defecto 2MASS II/246/out)."""
    rad_deg = max(0.002, min(1.0, float(radius_arcmin) / 60.0))
    lim = max(1, min(50, int(limit)))
    safe_cat = re.sub(r"[^A-Za-z0-9_./-]", "", catalog) or "II/246/out"
    adql = (
        f'SELECT TOP {lim} * FROM "{safe_cat}" '
        f"WHERE 1=CONTAINS(POINT('ICRS', RAJ2000, DEJ2000), CIRCLE('ICRS', {ra_deg:.6f}, {dec_deg:.6f}, {rad_deg:.6f}))"
    )
    t0 = time.perf_counter()
    try:
        resp = await http.post(
            VIZIER_TAP_SYNC,
            data={"REQUEST": "doQuery", "LANG": "ADQL", "FORMAT": "votable", "QUERY": adql},
            timeout=16.0,
        )
        if resp.status_code != 200:
            return {"ok": False, "error": f"VizieR TAP devolvió HTTP {resp.status_code}."}
        fields, rows = _parse_votable_rows(resp.text, max_rows=lim)
        record("astro", "astro_query", (time.perf_counter() - t0) * 1000, "ok", f"vizier:{safe_cat} n={len(rows)}")
        return {
            "ok": True,
            "catalog": safe_cat,
            "count": len(rows),
            "columns": fields[:20],
            "sources": rows,
            "cached": False,
            "provenance": _make_provenance(
                mission="CDS VizieR",
                dataset=safe_cat,
                ra_deg=ra_deg,
                dec_deg=dec_deg,
                source_url=VIZIER_TAP_SYNC,
                data_category="observational_catalog",
            ),
        }
    except Exception as exc:
        record("astro", "astro_query", (time.perf_counter() - t0) * 1000, "error", f"vizier:{exc}")
        return {"ok": False, "error": f"Error consultando VizieR TAP: {str(exc)[:140]}"}


# ==============================================================================
# 2. NASA/IPAC IRSA — SIA2, TAP & SPHEREx (Secciones 16-18)
# ==============================================================================

async def discover_irsa_collections(http: httpx.AsyncClient, keyword: str = "spherex") -> dict[str, Any]:
    """Descubre colecciones y tablas reales en NASA/IPAC IRSA TAP_SCHEMA (sin inventar nombres)."""
    kw = re.sub(r"[^A-Za-z0-9_%-]", "", keyword or "spherex").lower()
    adql = f"SELECT TOP 30 table_name, description FROM TAP_SCHEMA.tables WHERE LOWER(table_name) LIKE '%{kw}%'"
    t0 = time.perf_counter()
    try:
        resp = await http.post(
            IRSA_TAP_SYNC,
            data={"REQUEST": "doQuery", "LANG": "ADQL", "FORMAT": "votable", "QUERY": adql},
            timeout=16.0,
        )
        if resp.status_code != 200:
            return {"ok": False, "error": f"IRSA TAP_SCHEMA devolvió HTTP {resp.status_code}."}
        _, rows = _parse_votable_rows(resp.text, max_rows=30)
        record("astro", "astro_query", (time.perf_counter() - t0) * 1000, "ok", f"irsa_discover:{kw} n={len(rows)}")
        return {
            "ok": True,
            "keyword": kw,
            "tables": rows,
            "provenance": _make_provenance(
                mission="NASA/IPAC IRSA",
                dataset="TAP_SCHEMA.tables",
                source_url=IRSA_TAP_SYNC,
                data_category="observational_catalog",
            ),
        }
    except Exception as exc:
        return {"ok": False, "error": f"No se pudo consultar IRSA TAP_SCHEMA: {str(exc)[:140]}"}


_SPITZER_COLLECTIONS: tuple[str, ...] = ("spitzer_seip", "spitzer_sings", "spitzer_lvl", "spitzer_s4g", "spitzer_sha")
_MISSION_FAMILIES: dict[str, tuple[str, ...]] = {
    "spitzer": _SPITZER_COLLECTIONS,
    "irac": _SPITZER_COLLECTIONS,
    "mips": _SPITZER_COLLECTIONS,
    "irs": ("spitzer_sings", "spitzer_seip", "spitzer_sha"),
    "spherex": ("spherex_qr3", "spherex_dr1", "spherex_qr2"),
    "spherex_qr3": ("spherex_qr3", "spherex_dr1", "spherex_qr2"),
    "spherex_dr1": ("spherex_dr1", "spherex_qr3"),
    "2mass": ("twomass",),
    "twomass": ("twomass",),
    "allwise": ("allwise",),
    "wise": ("allwise", "neowise"),
    "neowise": ("neowise", "allwise"),
}


def _canonical_mission_from_collection(col: str) -> str:
    cl = str(col or "").strip().lower()
    if cl.startswith("spitzer") or cl in {"irac", "mips", "irs"}:
        return "spitzer"
    if cl.startswith("spherex"):
        return "spherex"
    if "2mass" in cl or "twomass" in cl:
        return "twomass"
    if "wise" in cl:
        return "allwise"
    return cl or "irsa"


async def query_irsa_observations(
    http: httpx.AsyncClient,
    *,
    ra_deg: float,
    dec_deg: float,
    radius_deg: float = 0.15,
    collection: str = "spherex_qr3",
    detector: int | None = None,
    max_records: int = 20,
    object_name: str = "",
    allow_cache: bool = True,
    total_budget_s: float = 28.0,
    strict_mission: bool | None = None,
) -> dict[str, Any]:
    """Consulta observaciones reales en NASA/IPAC IRSA vía SIA2 con soporte Spitzer y rigor anti-sustitución (Sección 11)."""
    rad = max(0.01, min(1.5, float(radius_deg)))
    lim = max(1, min(50, int(max_records)))
    col_raw = (collection or "auto").strip()
    col_low = col_raw.lower()

    # Si el usuario pidió una misión específica (p. ej. Spitzer, SPHEREx, 2MASS, AllWISE),
    # JAMÁS sustituir silenciosamente por otra misión distinta.
    is_strict = (col_low not in {"", "auto"}) if strict_mission is None else bool(strict_mission)
    requested_mission = _canonical_mission_from_collection(col_low) if col_low not in {"", "auto"} else "auto"

    if col_low in {"", "auto"}:
        collections_to_try = ["spherex_qr3", "spherex_dr1", "allwise", "twomass"]
    elif col_low in _MISSION_FAMILIES:
        collections_to_try = list(_MISSION_FAMILIES[col_low])
    elif col_low.startswith("spitzer"):
        collections_to_try = [col_low] + [c for c in _SPITZER_COLLECTIONS if c != col_low]
    else:
        collections_to_try = [col_raw]

    cache_key = (
        f"irsa_sia:{_CACHE_SCHEMA_VERSION}:ICRS:{col_low}:strict={int(is_strict)}:"
        f"{ra_deg:.4f}:{dec_deg:.4f}:{rad:.3f}:det={detector}:lim={lim}"
    )
    if allow_cache:
        cached = _cache_get(cache_key)
        if cached:
            return cached

    async def _fetch_irsa() -> dict[str, Any]:
        t0 = time.perf_counter()
        deadline = t0 + max(6.0, float(total_budget_s))
        last_err = ""
        had_service_error = False
        tried_collections: list[str] = []
        for col in collections_to_try:
            rem = deadline - time.perf_counter()
            if rem <= 0.5:
                last_err = f"{last_err}; presupuesto de {total_budget_s:.0f}s agotado".strip("; ")
                had_service_error = True
                break
            tried_collections.append(col)
            params = {
                "COLLECTION": col,
                "POS": f"CIRCLE {ra_deg:.6f} {dec_deg:.6f} {rad:.4f}",
                "MAXREC": str(lim),
            }
            try:
                _CACHE_STATS["network_calls"] += 1
                resp = await http.get(IRSA_SIA_URL, params=params, timeout=min(18.0, rem), follow_redirects=True)
                if resp.status_code != 200:
                    last_err = f"{col}: HTTP {resp.status_code}"
                    had_service_error = True
                    continue
                _, rows = _parse_votable_rows(resp.text, max_rows=lim)
                if not rows:
                    last_err = f"{col}: sin cobertura en esta región"
                    continue
                observations: list[dict[str, Any]] = []
                product_types_summary: dict[str, int] = {}
                for r in rows:
                    acc_url = str(r.get("access_url") or "")
                    det_val = None
                    m_det = re.search(r"D(\d)", str(r.get("obs_id") or "") + " " + acc_url)
                    if m_det:
                        det_val = int(m_det.group(1))
                    if detector is not None and det_val is not None and det_val != detector:
                        continue
                    wmin = r.get("em_min")
                    wmax = r.get("em_max")
                    w_um = ""
                    if isinstance(wmin, (int, float)) and isinstance(wmax, (int, float)):
                        w_um = f"{wmin * 1e6:.2f}–{wmax * 1e6:.2f} µm"
                    cutout_url = ""
                    if acc_url and "fits" in acc_url.lower():
                        sep = "&" if "?" in acc_url else "?"
                        cutout_url = f"{acc_url}{sep}center={ra_deg:.5f},{dec_deg:.5f}&size={min(0.2, max(0.05, rad)):.3f}deg"
                    dp_type = str(r.get("dataproduct_type") or "image").strip().lower()
                    product_types_summary[dp_type] = product_types_summary.get(dp_type, 0) + 1
                    observations.append({
                        "obs_id": str(r.get("obs_id") or r.get("obs_publisher_did") or ""),
                        "collection": str(r.get("obs_collection") or col),
                        "instrument": str(r.get("instrument_name") or r.get("facility_name") or col),
                        "facility": str(r.get("facility_name") or ("Spitzer" if col.startswith("spitzer") else col)),
                        "dataproduct_type": dp_type,
                        "calib_level": r.get("calib_level"),
                        "t_min_mjd": r.get("t_min"),
                        "t_max_mjd": r.get("t_max"),
                        "s_ra": r.get("s_ra"),
                        "s_dec": r.get("s_dec"),
                        "wavelength_um": w_um,
                        "detector": det_val,
                        "energy_band": str(r.get("energy_bandpassname") or ""),
                        "access_url": acc_url,
                        "cutout_url": cutout_url,
                        "access_format": str(r.get("access_format") or ""),
                    })
                if not observations:
                    last_err = f"{col}: sin registros para detector {detector}"
                    continue
                is_spx = "spherex" in col.lower()
                actual_mission = _canonical_mission_from_collection(col)
                mission_label = "Spitzer" if actual_mission == "spitzer" else ("SPHEREx" if is_spx else col.upper())
                detector_coverage: dict[str, dict[str, Any]] = {}
                if is_spx:
                    for det_meta in SPHEREX_DETECTORS:
                        d_num = int(det_meta["detector"])
                        d_obs = [o for o in observations if o.get("detector") == d_num]
                        detector_coverage[f"D{d_num}"] = {
                            "detector": d_num,
                            "wave_um": f"{det_meta['wave_min_um']:.2f}–{det_meta['wave_max_um']:.2f} µm",
                            "resolving_power_R": det_meta["resolving_power"],
                            "count": len(d_obs),
                            "status": "DISPONIBLE" if d_obs else "SIN COBERTURA",
                        }
                out = {
                    "ok": True,
                    "status": "found",
                    "collection": col,
                    "mission": actual_mission,
                    "mission_label": mission_label,
                    "requested_mission": requested_mission,
                    "requested_collection": col_raw,
                    "substituted": False,
                    "tried_collections": tried_collections,
                    "product_types_summary": product_types_summary,
                    "count": len(observations),
                    "observations": observations[:lim],
                    "spherex_detectors": SPHEREX_DETECTORS if is_spx else [],
                    "spherex_detector_pairs": SPHEREX_DETECTOR_PAIRS if is_spx else {},
                    "detector_coverage": detector_coverage,
                    "temporal_modes_supported": (
                        {
                            "mode_a": "Modo A: todas las observaciones disponibles del campo (multidetector / multiépoca)",
                            "mode_b": "Modo B: detector fijo (D1..D6) a lo largo de múltiples épocas",
                            "mode_c": "Modo C: canal espectral fijo (1..102) a lo largo de múltiples épocas",
                        }
                        if is_spx
                        else {}
                    ),
                    "cached": False,
                    "elapsed_ms": round((time.perf_counter() - t0) * 1000, 1),
                    "provenance": _make_provenance(
                        object_name=object_name,
                        mission=mission_label,
                        instrument=observations[0].get("instrument", col),
                        dataset=col,
                        ra_deg=ra_deg,
                        dec_deg=dec_deg,
                        wavelength=observations[0].get("wavelength_um", ""),
                        product_id=observations[0].get("obs_id", ""),
                        source_url=str(resp.url),
                        data_category="observational_real",
                    ),
                }
                _cache_put(cache_key, out)
                report_service_status("irsa_spherex", True, f"{col} n={len(observations)}")
                record("astro", "astro_query", (time.perf_counter() - t0) * 1000, "ok", f"irsa:{col} n={len(observations)}")
                return out
            except Exception as exc:
                had_service_error = True
                last_err = f"{col}: {type(exc).__name__}: {str(exc)[:100]}"

        elapsed_ms = round((time.perf_counter() - t0) * 1000, 1)
        alternatives = [m for m in ("allwise", "twomass", "spherex_qr3") if _canonical_mission_from_collection(m) != requested_mission]
        if not had_service_error:
            empty_out = {
                "ok": False if is_strict else True,
                "empty": True,
                "status": "mission_unavailable" if is_strict else "no_coverage",
                "mission": requested_mission,
                "requested_mission": requested_mission,
                "collection": col_raw,
                "substituted": False,
                "tried_collections": tried_collections,
                "available_alternatives": alternatives,
                "count": 0,
                "observations": [],
                "error": (
                    f"No se encontraron observaciones directas de {requested_mission.upper()} en NASA/IPAC IRSA "
                    f"para ({ra_deg:.4f}, {dec_deg:.4f}) tras consultar {', '.join(tried_collections)}. "
                    f"No sustituí la misión por otro catálogo sin tu autorización; alternativas explícitas: {', '.join(alternatives)}."
                    if is_strict
                    else f"Sin cobertura en IRSA SIA2 para ({ra_deg:.4f}, {dec_deg:.4f}): {last_err}"
                ),
                "spherex_detectors": SPHEREX_DETECTORS if requested_mission == "spherex" else [],
                "elapsed_ms": elapsed_ms,
                "cached": False,
            }
            _cache_put(cache_key, empty_out, ttl_s=_EMPTY_CACHE_TTL_S)
            record("astro", "astro_query", elapsed_ms, "empty", last_err)
            return empty_out
        record("astro", "astro_query", elapsed_ms, "error", last_err)
        return {
            "ok": False,
            "status": "service_error",
            "mission": requested_mission,
            "requested_mission": requested_mission,
            "collection": col_raw,
            "substituted": False,
            "tried_collections": tried_collections,
            "available_alternatives": alternatives,
            "error": f"No se pudieron consultar observaciones de {requested_mission.upper()} en IRSA SIA2 para ({ra_deg:.4f}, {dec_deg:.4f}): {last_err}",
            "spherex_detectors": SPHEREX_DETECTORS if requested_mission == "spherex" else [],
            "elapsed_ms": elapsed_ms,
        }

    return await _coalesced_call(cache_key, _fetch_irsa)


def _apply_scientific_stretch(data2d: np.ndarray, stretch: str = "asinh") -> np.ndarray:
    """Transformación exclusivamente visual (NO modifica el arreglo científico original)."""
    arr = np.asarray(data2d, dtype=np.float64)
    finite = arr[np.isfinite(arr)]
    if finite.size == 0:
        return np.zeros(arr.shape, dtype=np.uint8)
    lo = float(np.percentile(finite, 1.5))
    hi = float(np.percentile(finite, 99.2))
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
    return np.clip(scaled * 255.0, 0, 255).astype(np.uint8)


def _inspect_fits_bytes(raw_bytes: bytes, *, stretch: str = "asinh", source_url: str = "") -> dict[str, Any]:
    """Procesamiento real de FITS + WCS con Astropy (preservando datos, unidades, máscaras y procedencia)."""
    from astropy.io import fits
    from astropy.wcs import WCS
    from PIL import Image

    with fits.open(io.BytesIO(raw_bytes), memmap=False) as hdul:
        extensions = [
            {
                "index": i,
                "name": h.name or f"HDU_{i}",
                "shape": list(h.data.shape) if getattr(h, "data", None) is not None else [],
                "dtype": str(h.data.dtype) if getattr(h, "data", None) is not None else "",
            }
            for i, h in enumerate(hdul)
        ]
        # Elegir primera extensión científica con imagen 2D o cubo 3D
        sci_hdu = None
        for h in hdul:
            if getattr(h, "data", None) is not None and h.data.ndim >= 2:
                sci_hdu = h
                if h.name.upper() in {"IMAGE", "SCI", "PRIMARY"}:
                    break
        if sci_hdu is None:
            raise ValueError("El archivo FITS no contiene ninguna extensión de imagen/cubo 2D+.")

        hdr = sci_hdu.header
        raw_arr = np.asarray(sci_hdu.data, dtype=np.float64)
        cube_channels = 1
        if raw_arr.ndim == 3:
            cube_channels = int(raw_arr.shape[0])
            img2d = raw_arr[cube_channels // 2]
        else:
            img2d = raw_arr

        # Estadísticas sobre los datos científicos ORIGINALES sin alterar
        finite = img2d[np.isfinite(img2d)]
        stats = {
            "shape": list(img2d.shape),
            "cube_channels": cube_channels,
            "finite_pixels": int(finite.size),
            "min": round(float(np.min(finite)), 6) if finite.size else None,
            "max": round(float(np.max(finite)), 6) if finite.size else None,
            "median": round(float(np.median(finite)), 6) if finite.size else None,
            "std": round(float(np.std(finite)), 6) if finite.size else None,
            "p1": round(float(np.percentile(finite, 1)), 6) if finite.size else None,
            "p99": round(float(np.percentile(finite, 99)), 6) if finite.size else None,
        }

        # Metadatos WCS reales
        wcs_info: dict[str, Any] = {}
        try:
            w = WCS(hdr, naxis=2)
            cy, cx = img2d.shape[0] * 0.5, img2d.shape[1] * 0.5
            sky = w.pixel_to_world_values(cx, cy)
            wcs_info = {
                "has_wcs": True,
                "ctype": [str(hdr.get("CTYPE1", "")), str(hdr.get("CTYPE2", ""))],
                "center_ra_deg": round(float(sky[0]), 6) if np.isfinite(sky[0]) else None,
                "center_dec_deg": round(float(sky[1]), 6) if np.isfinite(sky[1]) else None,
                "equinox": str(hdr.get("EQUINOX", hdr.get("RADESYS", "ICRS"))),
            }
        except Exception:
            wcs_info = {"has_wcs": False}

        # Detectar extensiones de incertidumbre / máscara de calidad si existen (ej. SPHEREx MEF: IMAGE, FLAGS, VARIANCE)
        has_flags = any("FLAG" in e["name"].upper() or "MASK" in e["name"].upper() for e in extensions)
        has_variance = any("VAR" in e["name"].upper() or "ERR" in e["name"].upper() or "UNC" in e["name"].upper() for e in extensions)

        # Generar vista previa PNG separada para visualización (escala científica elegida, paleta celestial/viridis-like)
        u8 = _apply_scientific_stretch(img2d, stretch=stretch)
        # Reducir resolución solo para vista previa si excede 512px (eficiente en Raspberry Pi 5)
        pil_gray = Image.fromarray(u8, mode="L").transpose(Image.FLIP_TOP_BOTTOM)
        if max(pil_gray.size) > 512:
            pil_gray.thumbnail((512, 512))
        buf = io.BytesIO()
        pil_gray.save(buf, format="PNG", optimize=True)
        preview_b64 = "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode("ascii")

        header_meta = {
            "object": str(hdr.get("OBJECT", "")),
            "telescope": str(hdr.get("TELESCOP", "")),
            "instrument": str(hdr.get("INSTRUME", "")),
            "date_obs": str(hdr.get("DATE-OBS", hdr.get("MJD-OBS", ""))),
            "bunit": str(hdr.get("BUNIT", "")),
            "filter": str(hdr.get("FILTER", hdr.get("BAND", ""))),
            "detector": str(hdr.get("DETECTOR", hdr.get("DET_ID", ""))),
            "exptime": hdr.get("EXPTIME"),
            "origin": str(hdr.get("ORIGIN", "")),
        }

        return {
            "ok": True,
            "bytes": len(raw_bytes),
            "extensions": extensions,
            "has_quality_mask": has_flags,
            "has_uncertainty_hdu": has_variance,
            "header": header_meta,
            "wcs": wcs_info,
            "science_stats": stats,
            "display_stretch": stretch,
            "preview_data_url": preview_b64,
            "provenance": _make_provenance(
                object_name=header_meta["object"],
                mission=header_meta["telescope"] or header_meta["origin"],
                instrument=header_meta["instrument"],
                obs_date=header_meta["date_obs"],
                ra_deg=wcs_info.get("center_ra_deg"),
                dec_deg=wcs_info.get("center_dec_deg"),
                detector=header_meta["detector"],
                wavelength=header_meta["filter"],
                source_url=source_url,
                transformations=[f"display_preview_only:{stretch}_percentile_1.5_99.2"],
                data_category="observational_processed_preview",
            ),
        }


async def fetch_and_inspect_fits(
    http: httpx.AsyncClient,
    fits_url: str,
    *,
    stretch: str = "asinh",
) -> dict[str, Any]:
    """Descarga un recorte FITS científico desde un archivo oficial (con límite de tamaño RPi5) y lo analiza con Astropy."""
    parsed = urllib.parse.urlsplit(fits_url)
    allowed_hosts = (
        "irsa.ipac.caltech.edu",
        "gea.esac.esa.int",
        "alasky.cds.unistra.fr",
        "archive.stsci.edu",
        "mast.stsci.edu",
    )
    if parsed.scheme not in {"https", "http"} or not any(parsed.netloc.lower().endswith(h) for h in allowed_hosts):
        return {"ok": False, "error": f"Dominio FITS no autorizado: {parsed.netloc}."}

    t0 = time.perf_counter()
    try:
        chunks = bytearray()
        async with http.stream("GET", fits_url, timeout=25.0, follow_redirects=True) as resp:
            if resp.status_code != 200:
                return {"ok": False, "error": f"Servidor FITS devolvió HTTP {resp.status_code}."}
            async for chunk in resp.aiter_bytes(65536):
                chunks.extend(chunk)
                if len(chunks) > _MAX_FITS_BYTES:
                    return {"ok": False, "error": "El archivo FITS supera el límite de 15 MB para Raspberry Pi 5; usa un recorte menor."}
        result = await asyncio.to_thread(_inspect_fits_bytes, bytes(chunks), stretch=stretch, source_url=fits_url)
        record("astro", "astro_query", (time.perf_counter() - t0) * 1000, "ok", f"fits_bytes={len(chunks)}")
        return result
    except Exception as exc:
        record("astro", "astro_query", (time.perf_counter() - t0) * 1000, "error", f"fits:{exc}")
        return {"ok": False, "error": f"No se pudo descargar o analizar el FITS: {str(exc)[:160]}"}


# ==============================================================================
# 3. ESA GAIA ARCHIVE (Sección 19)
# ==============================================================================

async def query_gaia_region(
    http: httpx.AsyncClient,
    *,
    ra_deg: float,
    dec_deg: float,
    radius_arcmin: float = 5.0,
    limit: int = 20,
    object_name: str = "",
) -> dict[str, Any]:
    """Consulta ESA Gaia DR3 vía TAP/ADQL con evaluación rigurosa de incertidumbre de paralaje."""
    rad_deg = max(0.002, min(0.75, float(radius_arcmin) / 60.0))
    lim = max(1, min(60, int(limit)))
    adql = (
        f"SELECT TOP {lim} source_id, ra, dec, parallax, parallax_error, parallax_over_error, "
        f"pmra, pmdec, phot_g_mean_mag, bp_rp, radial_velocity, ruwe "
        f"FROM gaiadr3.gaia_source "
        f"WHERE 1=CONTAINS(POINT('ICRS', ra, dec), CIRCLE('ICRS', {ra_deg:.6f}, {dec_deg:.6f}, {rad_deg:.6f}))"
    )
    cache_key = f"gaia:{ra_deg:.4f}:{dec_deg:.4f}:{rad_deg:.4f}:{lim}"
    t0 = time.perf_counter()
    last_err = ""
    payload = None
    used_endpoint = GAIA_TAP_SYNC
    for endpoint in GAIA_TAP_ENDPOINTS:
        try:
            resp = await http.post(
                endpoint,
                data={"REQUEST": "doQuery", "LANG": "ADQL", "FORMAT": "json", "QUERY": adql},
                timeout=8.0 if "gea.esac.esa.int" in endpoint else 18.0,
                follow_redirects=True,
            )
            ctype = (resp.headers.get("content-type") or "").lower()
            if resp.status_code != 200 or "json" not in ctype:
                last_err = f"{endpoint}: HTTP {resp.status_code} ({ctype or 'no-json'})"
                continue
            cand = resp.json()
            if isinstance(cand, dict) and "data" in cand and "metadata" in cand:
                payload = cand
                used_endpoint = endpoint
                break
            last_err = f"{endpoint}: respuesta JSON inesperada"
        except Exception as exc:
            last_err = f"{endpoint}: {type(exc).__name__}: {str(exc)[:100]}"

    try:
        if payload is None:
            # Respaldo oficial en Harvard CfA / CDS VizieR I/355/gaiadr3 cuando ESA TAP no responde
            viz_params = {
                "-source": "I/355/gaiadr3",
                "-c": f"{ra_deg:.6f} {dec_deg:+.6f}",
                "-c.rm": f"{max(0.2, min(45.0, float(radius_arcmin))):.2f}",
                "-out": "Source,RA_ICRS,DE_ICRS,Plx,e_Plx,RPlx,pmRA,pmDE,Gmag,BPmag,RPmag,BP-RP,RV,RUWE,_r",
                "-sort": "Gmag",
                "-out.max": str(lim),
            }
            viz_rows: list[dict[str, Any]] = []
            for ep in VIZIER_ASU_ENDPOINTS:
                try:
                    vr = await http.get(ep, params=viz_params, timeout=11.0, follow_redirects=True)
                    if vr.status_code == 200:
                        viz_rows = _parse_vizier_asu_tsv(vr.text)
                        used_endpoint = f"{ep} (I/355/gaiadr3)"
                        break
                except Exception as exc_v:
                    last_err = f"{last_err}; VizieR-Gaia: {type(exc_v).__name__}"
            if viz_rows:
                # Preservar source_id exacto como texto leyendo sin conversión float desde la columna Source
                raw_source_ids: list[str] = []
                for ln in [l for l in vr.text.splitlines() if l.strip() and not l.startswith("#")][3:]:
                    raw_source_ids.append(ln.split("\t")[0].strip())
                payload = {
                    "metadata": [
                        {"name": n} for n in (
                            "source_id", "ra", "dec", "parallax", "parallax_error", "parallax_over_error",
                            "pmra", "pmdec", "phot_g_mean_mag", "phot_bp_mean_mag", "phot_rp_mean_mag",
                            "bp_rp", "radial_velocity", "ruwe",
                        )
                    ],
                    "data": [
                        [
                            raw_source_ids[i] if i < len(raw_source_ids) else str(r.get("Source", "")),
                            r.get("RA_ICRS"), r.get("DE_ICRS"), r.get("Plx"), r.get("e_Plx"), r.get("RPlx"),
                            r.get("pmRA"), r.get("pmDE"), r.get("Gmag"), r.get("BPmag"), r.get("RPmag"),
                            r.get("BP-RP"), r.get("RV"), r.get("RUWE"),
                        ]
                        for i, r in enumerate(viz_rows)
                    ],
                }
        if payload is None:
            raise RuntimeError(last_err or "Todos los servidores TAP/VizieR de Gaia DR3 no respondieron datos válidos.")
        cols = [c["name"] for c in payload.get("metadata") or []]
        sources: list[dict[str, Any]] = []
        reliable_3d_count = 0
        seen_ids: set[str] = set()
        for raw_row in payload.get("data") or []:
            row = dict(zip(cols, raw_row))
            sid_str = str(row.get("source_id", "")).strip()
            if sid_str and sid_str in seen_ids:
                continue
            if sid_str:
                seen_ids.add(sid_str)
            plx = row.get("parallax")
            plx_err = row.get("parallax_error")
            snr = row.get("parallax_over_error")
            if snr is None and isinstance(plx, (int, float)) and isinstance(plx_err, (int, float)) and plx_err > 0:
                snr = round(float(plx) / float(plx_err), 2)
            reliable = bool(isinstance(plx, (int, float)) and plx > 0 and isinstance(snr, (int, float)) and snr >= 5.0)
            dist_pc = None
            dist_note = "Paralaje no invertible de forma fiable (negativo o SNR < 5; requiere estimación bayesiana tipo Bailer-Jones)."
            pos_3d_pc = None
            if reliable:
                dist_pc = round(1000.0 / float(plx), 2)
                frac_err = abs(float(plx_err) / float(plx)) if isinstance(plx_err, (int, float)) and plx else 0.0
                dist_note = f"Estimación 1/ϖ ≈ {dist_pc} pc (±{round(dist_pc * frac_err, 2)} pc, SNR={snr:.1f})."
                if isinstance(row.get("ra"), (int, float)) and isinstance(row.get("dec"), (int, float)):
                    ra_r = math.radians(float(row["ra"]))
                    dec_r = math.radians(float(row["dec"]))
                    pos_3d_pc = [
                        round(dist_pc * math.cos(dec_r) * math.cos(ra_r), 3),
                        round(dist_pc * math.cos(dec_r) * math.sin(ra_r), 3),
                        round(dist_pc * math.sin(dec_r), 3),
                    ]
                reliable_3d_count += 1
            pmra = row.get("pmra")
            pmdec = row.get("pmdec")
            pm_tot = round(math.hypot(float(pmra), float(pmdec)), 2) if (isinstance(pmra, (int, float)) and isinstance(pmdec, (int, float))) else None
            bp_rp_v = row.get("bp_rp")
            if bp_rp_v is None and isinstance(row.get("phot_bp_mean_mag"), (int, float)) and isinstance(row.get("phot_rp_mean_mag"), (int, float)):
                bp_rp_v = round(float(row["phot_bp_mean_mag"]) - float(row["phot_rp_mean_mag"]), 3)
            sources.append({
                "source_id": sid_str,
                "ra_deg": row.get("ra"),
                "dec_deg": row.get("dec"),
                "parallax_mas": plx,
                "parallax_error_mas": plx_err,
                "parallax_over_error": snr,
                "distance_reliable": reliable,
                "distance_pc_est": dist_pc,
                "distance_note": dist_note,
                "pos_3d_pc": pos_3d_pc,
                "pmra_mas_yr": pmra,
                "pmdec_mas_yr": pmdec,
                "pm_total_mas_yr": pm_tot,
                "phot_g_mag": row.get("phot_g_mean_mag"),
                "mag_bp": row.get("phot_bp_mean_mag"),
                "mag_rp": row.get("phot_rp_mean_mag"),
                "bp_rp": bp_rp_v,
                "radial_velocity_km_s": row.get("radial_velocity"),
                "ruwe": row.get("ruwe"),
            })
        sources.sort(key=lambda s: float(s["phot_g_mag"]) if isinstance(s.get("phot_g_mag"), (int, float)) else 99.0)
        out = {
            "ok": True,
            "data_release": "Gaia DR3 (gaiadr3.gaia_source)",
            "count": len(sources),
            "reliable_3d_sources": reliable_3d_count,
            "sources": sources,
            "cached": False,
            "provenance": _make_provenance(
                object_name=object_name,
                mission="ESA Gaia",
                dataset="gaiadr3.gaia_source",
                data_release="DR3",
                ra_deg=ra_deg,
                dec_deg=dec_deg,
                reference_frame="ICRS (Epoch J2016.0)",
                source_url=used_endpoint,
                reference="Gaia Collaboration (2023), A&A 674, A1",
                doi="10.1051/0004-6361/202243940",
                data_category="observational_catalog",
            ),
        }
        _cache_put(cache_key, out)
        record("astro", "astro_query", (time.perf_counter() - t0) * 1000, "ok", f"gaia_dr3 n={len(sources)}")
        return out
    except Exception as exc:
        cached = _cache_get(cache_key)
        if cached:
            return cached
        record("astro", "astro_query", (time.perf_counter() - t0) * 1000, "error", f"gaia:{exc}")
        return {"ok": False, "error": f"No se pudo consultar ESA Gaia DR3: {str(exc)[:150]}"}


# ==============================================================================
# 4. NASA EXOPLANET ARCHIVE (Sección 20)
# ==============================================================================

async def query_exoplanets(
    http: httpx.AsyncClient,
    *,
    query: str,
    table: str = "pscomppars",
    limit: int = 12,
) -> dict[str, Any]:
    """Consulta el archivo oficial NASA Exoplanet Archive (TAP) para exoplanetas confirmados."""
    safe_tbl = "ps" if str(table).lower() == "ps" else "pscomppars"
    lim = max(1, min(30, int(limit)))
    cleaned = re.sub(r"[';\"]", "", (query or "").strip())
    if not cleaned:
        raise ValueError("Especifica el nombre de un exoplaneta o estrella anfitriona (ej. TRAPPIST-1, Proxima Cen b, 51 Peg b).")
    pattern = cleaned.lower().replace("'", "")
    adql = (
        f"SELECT TOP {lim} pl_name, hostname, discoverymethod, disc_year, pl_orbper, pl_orbsmax, "
        f"pl_rade, pl_bmasse, pl_orbeccen, pl_eqt, st_teff, st_rad, st_mass, sy_dist, ra, dec "
        f"FROM {safe_tbl} "
        f"WHERE LOWER(pl_name) LIKE '%{pattern}%' OR LOWER(hostname) LIKE '%{pattern}%' "
        f"ORDER BY pl_name ASC"
    )
    cache_key = f"exo:{safe_tbl}:{pattern}:{lim}"
    t0 = time.perf_counter()
    try:
        resp = await http.get(
            EXOPLANET_TAP_SYNC,
            params={"query": adql, "format": "json"},
            timeout=18.0,
        )
        if resp.status_code != 200:
            raise RuntimeError(f"HTTP {resp.status_code}")
        rows = resp.json()
        if not isinstance(rows, list):
            rows = []
        planets = []
        for r in rows:
            planets.append({
                "pl_name": r.get("pl_name"),
                "hostname": r.get("hostname"),
                "discoverymethod": r.get("discoverymethod"),
                "disc_year": r.get("disc_year"),
                "orbital_period_days": r.get("pl_orbper"),
                "semi_major_axis_au": r.get("pl_orbsmax"),
                "radius_earth": r.get("pl_rade"),
                "mass_earth": r.get("pl_bmasse"),
                "eccentricity": r.get("pl_orbeccen"),
                "eq_temp_k": r.get("pl_eqt"),
                "star_teff_k": r.get("st_teff"),
                "star_radius_solar": r.get("st_rad"),
                "star_mass_solar": r.get("st_mass"),
                "distance_pc": r.get("sy_dist"),
                "ra_deg": r.get("ra"),
                "dec_deg": r.get("dec"),
                "parameter_origin": "composite_default_parameters" if safe_tbl == "pscomppars" else "individual_published_measurement",
            })
        out = {
            "ok": True,
            "query": cleaned,
            "table": safe_tbl,
            "count": len(planets),
            "planets": planets,
            "scientific_note": (
                "Tabla pscomppars reúne parámetros compuestos por defecto de varias publicaciones; "
                "los valores de temperatura de equilibrio son derivados bajo hipótesis de albedo y no confirman composición atmosférica ni habitabilidad."
            ),
            "cached": False,
            "provenance": _make_provenance(
                object_name=planets[0]["pl_name"] if planets else cleaned,
                mission="NASA Exoplanet Science Institute (NExScI)",
                dataset=safe_tbl,
                ra_deg=planets[0].get("ra_deg") if planets else None,
                dec_deg=planets[0].get("dec_deg") if planets else None,
                source_url=str(resp.url),
                doi="10.26133/NEA12",
                data_category="observational_catalog",
            ),
        }
        _cache_put(cache_key, out)
        record("astro", "astro_query", (time.perf_counter() - t0) * 1000, "ok", f"exoplanet:{cleaned} n={len(planets)}")
        return out
    except Exception as exc:
        cached = _cache_get(cache_key)
        if cached:
            return cached
        record("astro", "astro_query", (time.perf_counter() - t0) * 1000, "error", f"exo:{exc}")
        return {"ok": False, "query": cleaned, "error": f"No se pudo consultar NASA Exoplanet Archive: {str(exc)[:150]}"}


# ==============================================================================
# 5. NASA/JPL HORIZONS — Efemérides y Vectores de Estado (Sección 23)
# ==============================================================================

async def query_horizons_vectors(
    http: httpx.AsyncClient,
    *,
    body: str,
    center: str = "500@10",
    epoch_utc: str = "",
) -> dict[str, Any]:
    """Recupera vectores de estado verificables (X, Y, Z, VX, VY, VZ en AU y AU/d) desde NASA/JPL Horizons."""
    key = (body or "").strip().lower()
    if key in HORIZONS_BODY_IDS:
        command, label = HORIZONS_BODY_IDS[key]
    else:
        command, label = (body or "399").strip(), (body or "399").strip()

    now_dt = datetime.now(timezone.utc)
    if epoch_utc and re.match(r"^\d{4}-\d{2}-\d{2}", epoch_utc):
        start_s = epoch_utc[:10]
    else:
        start_s = now_dt.strftime("%Y-%m-%d")
    # Pedir 2 días para garantizar exactamente una época limpia
    dt_start = datetime.strptime(start_s, "%Y-%m-%d").replace(tzinfo=timezone.utc)
    stop_s = (dt_start.replace(day=dt_start.day) + __import__("datetime").timedelta(days=1)).strftime("%Y-%m-%d")

    params = {
        "format": "json",
        "COMMAND": f"'{command}'",
        "OBJ_DATA": "'YES'",
        "MAKE_EPHEM": "'YES'",
        "EPHEM_TYPE": "'VECTORS'",
        "CENTER": f"'{center}'",
        "START_TIME": f"'{start_s}'",
        "STOP_TIME": f"'{stop_s}'",
        "STEP_SIZE": "'1 d'",
        "OUT_UNITS": "'AU-D'",
        "REF_PLANE": "'ECLIPTIC'",
        "REF_SYSTEM": "'ICRF'",
        "CSV_FORMAT": "'YES'",
    }
    cache_key = f"horizons:{command}:{center}:{start_s}"
    t0 = time.perf_counter()
    try:
        resp = await http.get(HORIZONS_API_URL, params=params, timeout=18.0)
        if resp.status_code != 200:
            raise RuntimeError(f"HTTP {resp.status_code}")
        data = resp.json()
        raw_text = str(data.get("result") or "")
        m_soe = re.search(r"\$\$SOE([\s\S]*?)\$\$EOE", raw_text)
        if not m_soe:
            return {"ok": False, "body": label, "error": "Horizons no devolvió bloque $$SOE/$$EOE para ese identificador."}
        lines = [ln.strip() for ln in m_soe.group(1).splitlines() if ln.strip()]
        if not lines:
            return {"ok": False, "body": label, "error": "Sin filas de vectores en Horizons."}
        parts = [p.strip() for p in lines[0].split(",")]
        # CSV VECTORS: JDTDB, Calendar Date (TDB), X, Y, Z, VX, VY, VZ, LT, RG, RR
        vec = {
            "jd_tdb": float(parts[0]),
            "epoch_tdb": parts[1],
            "position_au": [float(parts[2]), float(parts[3]), float(parts[4])],
            "velocity_au_per_day": [float(parts[5]), float(parts[6]), float(parts[7])],
            "r_au": round(math.sqrt(float(parts[2]) ** 2 + float(parts[3]) ** 2 + float(parts[4]) ** 2), 6),
            "v_au_per_day": round(math.sqrt(float(parts[5]) ** 2 + float(parts[6]) ** 2 + float(parts[7]) ** 2), 6),
        }
        out = {
            "ok": True,
            "body": label,
            "command": command,
            "center": center,
            "reference_frame": "ICRF / Ecliptic J2000",
            "time_scale": "TDB",
            "units": {"position": "AU", "velocity": "AU/day"},
            "state_vector": vec,
            "cached": False,
            "provenance": _make_provenance(
                object_name=label,
                mission="NASA/JPL Solar System Dynamics",
                dataset="JPL Horizons Ephemeris System",
                obs_date=vec["epoch_tdb"],
                reference_frame="ICRF / Ecliptic J2000 (TDB)",
                source_url=str(resp.url),
                data_category="observational_ephemeris",
            ),
        }
        _cache_put(cache_key, out)
        record("astro", "astro_query", (time.perf_counter() - t0) * 1000, "ok", f"horizons:{label}")
        return out
    except Exception as exc:
        cached = _cache_get(cache_key)
        if cached:
            return cached
        record("astro", "astro_query", (time.perf_counter() - t0) * 1000, "error", f"horizons:{exc}")
        return {"ok": False, "body": label, "error": f"No se pudo consultar NASA/JPL Horizons: {str(exc)[:150]}"}


# ==============================================================================
# 6. STScI MAST (JWST / HST / HLSP) — Búsqueda, Ranking y Capa FITS/WCS Ligera
# ==============================================================================

_JWST_PREFERRED_FILTERS = {
    "NIRCAM": ("F090W", "F200W", "F335M", "F444W", "F187N", "F277W", "F150W", "F115W"),
    "MIRI": ("F1130W", "F770W", "F1500W", "F1000W", "F1800W", "F1280W", "F2100W"),
    "NIRISS": ("F200W", "F150W", "F115W", "F277W"),
}


def _angular_sep_deg(ra1: float, dec1: float, ra2: float, dec2: float) -> float:
    d_ra = (ra1 - ra2) * math.cos(math.radians(0.5 * (dec1 + dec2)))
    d_dec = dec1 - dec2
    return math.hypot(d_ra, d_dec)


def _parse_s_region_polygon(s_region: str) -> list[list[float]]:
    """Extrae vértices [[ra, dec], ...] de un campo STC-S POLYGON de MAST CAOM."""
    if not s_region:
        return []
    nums = [float(x) for x in re.findall(r"[+-]?\d+(?:\.\d+)?(?:[eE][+-]?\d+)?", str(s_region))]
    pts: list[list[float]] = []
    for i in range(0, len(nums) - 1, 2):
        ra_v, dec_v = nums[i], nums[i + 1]
        if 0.0 <= ra_v <= 360.0 and -90.0 <= dec_v <= 90.0:
            pts.append([round(ra_v, 6), round(dec_v, 6)])
    return pts


def _point_in_polygon(ra: float, dec: float, poly: list[list[float]]) -> bool:
    if len(poly) < 3:
        return False
    inside = False
    j = len(poly) - 1
    for i in range(len(poly)):
        xi, yi = poly[i]
        xj, yj = poly[j]
        if ((yi > dec) != (yj > dec)) and (ra < (xj - xi) * (dec - yi) / ((yj - yi) or 1e-12) + xi):
            inside = not inside
        j = i
    return inside


def _product_subgroup(data_uri: str, dataproduct_type: str = "") -> str:
    low = (data_uri or "").lower()
    if low.endswith("_i2d.fits"):
        return "I2D"
    if low.endswith("_s2d.fits"):
        return "S2D"
    if low.endswith("_x1d.fits"):
        return "X1D"
    if low.endswith("_s3d.fits"):
        return "S3D"
    if low.endswith("_cal.fits"):
        return "CAL"
    if low.endswith("_drz.fits") or low.endswith("_drc.fits"):
        return "DRZ"
    return "SPECTRUM" if str(dataproduct_type).lower() == "spectrum" else "FITS"


def _score_mast_observation(
    obs: dict[str, Any],
    *,
    ra_deg: float,
    dec_deg: float,
    requested_mission: str = "JWST",
    requested_instrument: str = "",
    requested_filter: str = "",
    requested_product_type: str = "image",
    preferred_proposals: list[str] | None = None,
    requested_hlsp: str = "",
) -> tuple[float, list[str]]:
    """Puntúa y explica transparentemente la selección de observación y producto MAST."""
    score = 0.0
    reasons: list[str] = []

    col = str(obs.get("obs_collection") or "").upper()
    instr = str(obs.get("instrument_name") or "").upper()
    filt = str(obs.get("filters") or "").upper()
    ptype = str(obs.get("dataproduct_type") or "").lower()
    rights = str(obs.get("dataRights") or "").upper()
    calib = int(obs.get("calib_level") or 0)
    prop = str(obs.get("proposal_id") or "")
    data_uri = str(obs.get("dataURL") or "")
    jpeg_uri = str(obs.get("jpegURL") or "")
    subgroup = _product_subgroup(data_uri, ptype)

    if requested_hlsp:
        if requested_hlsp.upper() in str(obs.get("provenance_name") or "").upper() or requested_hlsp.upper() in str(obs.get("obs_id") or "").upper():
            score += 45.0
            reasons.append(f"HLSP:{requested_hlsp}")
    if col == requested_mission.upper():
        score += 35.0
        reasons.append(f"misión:{col}")
    elif col == "HLSP" and requested_mission.upper() == "JWST":
        score += 20.0
        reasons.append("HLSP-JWST")

    if rights == "PUBLIC":
        score += 30.0
    elif rights:
        score -= 80.0
        reasons.append(f"acceso:{rights}")

    # Tipo de producto (imagen vs espectro)
    want_spec = requested_product_type.lower() == "spectrum"
    if want_spec:
        if ptype == "spectrum" or subgroup in {"X1D", "S2D", "S3D"}:
            score += 45.0
            reasons.append(f"espectro:{subgroup}")
        else:
            score -= 35.0
    else:
        if ptype == "image" and subgroup in {"I2D", "DRZ", "CAL"}:
            score += 45.0
            reasons.append(f"imagen:{subgroup}")
        elif ptype == "spectrum":
            score -= 50.0
            reasons.append("solo_espectro")

    # Calibración
    if calib == 3:
        score += 22.0
        reasons.append("nivel3_mosaico")
    elif calib == 2:
        score += 10.0

    # Propuesta preferida (ej. Programa 2739 para Pilares de la Creación)
    if preferred_proposals and prop in preferred_proposals:
        score += 28.0
        reasons.append(f"programa:{prop}")

    # Instrumento solicitado o preferido para visualización
    req_i = requested_instrument.upper().strip()
    if req_i:
        if req_i in instr:
            score += 42.0
            reasons.append(f"instrumento:{req_i}")
        else:
            score -= 22.0
    else:
        if not want_spec:
            if "NIRCAM" in instr:
                score += 14.0
            elif "MIRI" in instr:
                score += 9.0
            elif "NIRISS" in instr:
                score += 6.0
        elif "NIRSPEC" in instr:
            score += 16.0

    # Filtro solicitado o icónico
    req_f = requested_filter.upper().strip()
    if req_f:
        if req_f in filt:
            score += 38.0
            reasons.append(f"filtro:{req_f}")
        else:
            score -= 12.0
    else:
        base_instr = instr.split("/")[0]
        pref_list = _JWST_PREFERRED_FILTERS.get(base_instr, ())
        for idx, pf in enumerate(pref_list):
            if pf == filt or (pf in filt and ";" not in filt):
                score += max(2.0, 12.0 - idx * 1.4)
                break

    # Cobertura espacial real (footprint s_region o distancia angular)
    poly = _parse_s_region_polygon(str(obs.get("s_region") or ""))
    if poly and _point_in_polygon(ra_deg, dec_deg, poly):
        score += 18.0
        reasons.append("footprint_cubre_objetivo")
    elif obs.get("s_ra") is not None and obs.get("s_dec") is not None:
        sep = _angular_sep_deg(ra_deg, dec_deg, float(obs["s_ra"]), float(obs["s_dec"]))
        score += max(-15.0, 14.0 - sep * 180.0)

    if jpeg_uri:
        score += 6.0
    if data_uri.lower().endswith(".fits"):
        score += 6.0

    return round(score, 2), reasons


def _format_mast_item(row: dict[str, Any], *, score: float = 0.0, reasons: list[str] | None = None) -> dict[str, Any]:
    obs_id = str(row.get("obs_id") or "")
    obsid_num = str(row.get("obsid") or "")
    data_uri = str(row.get("dataURL") or "")
    jpeg_uri = str(row.get("jpegURL") or "")
    ptype = str(row.get("dataproduct_type") or "")
    subgroup = _product_subgroup(data_uri, ptype)
    poly = _parse_s_region_polygon(str(row.get("s_region") or ""))
    # Calcular FoV aproximado desde el polígono s_region
    fov_deg = None
    if len(poly) >= 3:
        ras = [p[0] for p in poly]
        decs = [p[1] for p in poly]
        cos_d = max(0.1, math.cos(math.radians(sum(decs) / len(decs))))
        span_ra = (max(ras) - min(ras)) * cos_d
        span_dec = max(decs) - min(decs)
        fov_deg = round(max(span_ra, span_dec) * 1.25, 5)
    t_min_mjd = row.get("t_min")
    obs_date_iso = ""
    if isinstance(t_min_mjd, (int, float)) and t_min_mjd > 40000:
        try:
            from astropy.time import Time
            obs_date_iso = Time(float(t_min_mjd), format="mjd").isot[:19] + "Z"
        except Exception:
            obs_date_iso = f"MJD {t_min_mjd:.2f}"

    overlay_url = ""
    preview_url = ""
    if data_uri and jpeg_uri and subgroup in {"I2D", "DRZ", "CAL"}:
        overlay_url = (
            f"/api/astro/jwst/overlay.fits?obs_id={urllib.parse.quote(obs_id)}"
            f"&data_uri={urllib.parse.quote(data_uri)}"
            f"&jpeg_uri={urllib.parse.quote(jpeg_uri)}"
        )
    if jpeg_uri:
        preview_url = f"/api/astro/jwst/preview.jpg?uri={urllib.parse.quote(jpeg_uri)}"

    return {
        "obsid": obsid_num,
        "obs_id": obs_id,
        "product_id": data_uri,
        "product_filename": data_uri.split("/")[-1] if data_uri else "",
        "subgroup": subgroup,
        "mission": str(row.get("obs_collection") or "JWST"),
        "project": str(row.get("project") or row.get("obs_collection") or ""),
        "provenance_name": str(row.get("provenance_name") or ""),
        "proposal_id": str(row.get("proposal_id") or ""),
        "target_name": str(row.get("target_name") or ""),
        "instrument": str(row.get("instrument_name") or ""),
        "instrument_short": str(row.get("instrument_name") or "").split("/")[0],
        "filters": str(row.get("filters") or ""),
        "dataproduct_type": ptype,
        "calib_level": row.get("calib_level"),
        "data_rights": str(row.get("dataRights") or ""),
        "is_public": str(row.get("dataRights") or "").upper() == "PUBLIC",
        "s_ra": row.get("s_ra"),
        "s_dec": row.get("s_dec"),
        "t_exptime_s": row.get("t_exptime"),
        "t_min_mjd": t_min_mjd,
        "obs_date": obs_date_iso,
        "s_region": str(row.get("s_region") or ""),
        "footprint_polygon": poly[:40],
        "recommended_fov_deg": fov_deg,
        "data_uri": data_uri,
        "jpeg_uri": jpeg_uri,
        "mast_download_url": f"{MAST_DOWNLOAD_URL}?uri={urllib.parse.quote(data_uri)}" if data_uri else "",
        "mast_preview_url": f"{MAST_DOWNLOAD_URL}?uri={urllib.parse.quote(jpeg_uri)}" if jpeg_uri else "",
        "overlay_fits_url": overlay_url,
        "preview_proxy_url": preview_url,
        "rank_score": score,
        "rank_reasons": list(reasons or []),
    }


async def query_mast_observations(
    http: httpx.AsyncClient,
    *,
    ra_deg: float,
    dec_deg: float,
    radius_deg: float = 0.08,
    mission: str = "JWST",
    instrument: str = "",
    filters: str = "",
    product_type: str = "image",
    hlsp: str = "",
    preferred_proposals: list[str] | None = None,
    object_name: str = "",
    limit: int = 30,
    allow_cache: bool = True,
    total_budget_s: float = 12.0,
) -> dict[str, Any]:
    """Consulta observaciones reales en STScI MAST (JWST / HST / HLSP) con cache-first, coalescing y ranking verificable."""
    rad = max(0.01, min(0.5, float(radius_deg)))
    lim = max(5, min(60, int(limit)))
    m_up = (mission or "JWST").strip().upper()
    i_up = (instrument or "").strip().upper()
    f_up = (filters or "").strip().upper()
    pt_low = (product_type or "image").strip().lower()
    hlsp_up = (hlsp or "").strip().upper()
    prop_key = ",".join(sorted(preferred_proposals or []))

    cache_key = (
        f"mast:{_CACHE_SCHEMA_VERSION}:ICRS:{m_up}:{hlsp_up}:{i_up}:{f_up}:{pt_low}:"
        f"{ra_deg:.4f}:{dec_deg:.4f}:{rad:.3f}:p={prop_key}:lim={lim}"
    )
    if allow_cache:
        cached = _cache_get(cache_key)
        if cached:
            return cached

    async def _fetch_mast() -> dict[str, Any]:
        t0 = time.perf_counter()
        collections = ["HLSP"] if hlsp_up else [m_up]
        caom_filters: list[dict[str, Any]] = [
            {"paramName": "obs_collection", "values": collections},
            {"paramName": "calib_level", "values": ["3", "2"]},
        ]
        if hlsp_up:
            caom_filters.append({"paramName": "provenance_name", "values": [hlsp_up]})

        payload = {
            "service": "Mast.Caom.Filtered.Position",
            "format": "json",
            "params": {
                "columns": (
                    "obsid,obs_id,obs_collection,provenance_name,project,instrument_name,filters,"
                    "dataproduct_type,calib_level,dataRights,proposal_id,target_name,"
                    "s_ra,s_dec,s_region,t_exptime,t_min,jpegURL,dataURL"
                ),
                "filters": caom_filters,
                "position": f"{ra_deg:.6f}, {dec_deg:.6f}, {rad:.4f}",
            },
            "pagesize": lim,
            "page": 1,
            "removenullcolumns": True,
        }
        try:
            _CACHE_STATS["network_calls"] += 1
            resp = await http.post(
                MAST_INVOKE_URL,
                data={"request": json.dumps(payload)},
                timeout=min(12.0, float(total_budget_s)),
                follow_redirects=True,
            )
            if resp.status_code != 200:
                raise RuntimeError(f"STScI MAST devolvió HTTP {resp.status_code}")
            body = resp.json()
            rows = body.get("data") or []
            elapsed_ms = round((time.perf_counter() - t0) * 1000, 1)

            if not rows:
                # Sin cobertura en la misión solicitada: ofrecer alternativas explícitamente etiquetadas por misión
                alternatives = [
                    {"mission": "DSS2", "survey": "P/DSS2/color", "label": "Relevamiento óptico DSS2 (NO es James Webb)"},
                    {"mission": "2MASS", "survey": "P/2MASS/color", "label": "Infrarrojo cercano 2MASS (NO es James Webb)"},
                    {"mission": "AllWISE", "survey": "P/allWISE/color", "label": "Infrarrojo medio AllWISE (NO es James Webb)"},
                    {"mission": "SPHEREx / IRSA", "action": "irsa", "label": "Consultar espectrofotometría SPHEREx en NASA/IPAC IRSA"},
                ]
                out = {
                    "ok": True,
                    "empty": True,
                    "status": "no_coverage",
                    "mission": m_up,
                    "jwst_coverage": False,
                    "count": 0,
                    "observations": [],
                    "images": [],
                    "spectra": [],
                    "selected": None,
                    "alternatives": alternatives,
                    "message": (
                        f"STScI MAST no reporta observaciones calibradas de {m_up} en un radio de {rad:.2f}° "
                        f"alrededor de {object_name or f'({ra_deg:.4f}, {dec_deg:.4f})'}. "
                        "Podés explorar relevamientos explícitamente etiquetados de otras misiones (DSS2, 2MASS, AllWISE o SPHEREx)."
                    ),
                    "elapsed_ms": elapsed_ms,
                    "cached": False,
                    "provenance": _make_provenance(
                        object_name=object_name,
                        mission=f"STScI MAST ({m_up})",
                        dataset="Mast.Caom.Filtered.Position",
                        ra_deg=ra_deg,
                        dec_deg=dec_deg,
                        source_url=MAST_INVOKE_URL,
                        data_category="observational_catalog",
                    ),
                }
                _cache_put(cache_key, out, ttl_s=_EMPTY_CACHE_TTL_S)
                record("astro", "mast_query", elapsed_ms, "empty", f"{m_up}:{object_name}:0")
                return out

            # Clasificar y puntuar todas las observaciones reales devueltas por MAST
            scored_items: list[dict[str, Any]] = []
            for r in rows:
                sc, reasons = _score_mast_observation(
                    r,
                    ra_deg=ra_deg,
                    dec_deg=dec_deg,
                    requested_mission=m_up,
                    requested_instrument=i_up,
                    requested_filter=f_up,
                    requested_product_type=pt_low,
                    preferred_proposals=preferred_proposals,
                    requested_hlsp=hlsp_up,
                )
                scored_items.append(_format_mast_item(r, score=sc, reasons=reasons))
            scored_items.sort(key=lambda x: x["rank_score"], reverse=True)

            public_items = [x for x in scored_items if x["is_public"]]
            restricted_items = [x for x in scored_items if not x["is_public"]]
            image_items = [x for x in public_items if x["dataproduct_type"] == "image"]
            spectrum_items = [x for x in public_items if x["dataproduct_type"] == "spectrum"]

            status = "found"
            selected = None
            status_note = ""

            if not public_items and restricted_items:
                status = "restricted"
                selected = restricted_items[0]
                status_note = (
                    f"Existen {len(restricted_items)} observación(es) de {m_up} en MAST, pero están bajo acceso "
                    "restringido/exclusivo (no públicas aún)."
                )
            elif pt_low == "image" and not image_items and spectrum_items:
                status = "no_image_only_spectrum"
                selected = spectrum_items[0]
                status_note = (
                    f"No hay imágenes calibradas (I2D) públicas de {m_up} en esta región; "
                    f"se encontraron {len(spectrum_items)} espectro(s) ({selected['instrument']} · {selected['filters']})."
                )
            elif pt_low == "spectrum" and not spectrum_items and image_items:
                status = "no_spectrum_only_image"
                selected = image_items[0]
                status_note = (
                    f"No se encontraron espectros públicos de {m_up} en este radio; "
                    f"hay {len(image_items)} imagen(es) calibradas disponibles."
                )
            else:
                pool = spectrum_items if pt_low == "spectrum" else (image_items or public_items)
                selected = pool[0] if pool else scored_items[0]
                status_note = (
                    f"{selected['mission']} · {selected['instrument']} · filtro {selected['filters']} · "
                    f"Programa {selected['proposal_id']} · producto {selected['subgroup']} ({selected['data_rights']})."
                )

            # Instrumentos y filtros disponibles para conmutación rápida en UI/voz ("abrí el otro filtro" / "MIRI")
            available_instruments = sorted({x["instrument_short"] for x in public_items if x["instrument_short"]})
            available_filters = [
                {
                    "obs_id": x["obs_id"],
                    "instrument": x["instrument_short"],
                    "filters": x["filters"],
                    "proposal_id": x["proposal_id"],
                    "subgroup": x["subgroup"],
                    "overlay_fits_url": x["overlay_fits_url"],
                    "preview_proxy_url": x["preview_proxy_url"],
                }
                for x in (image_items if pt_low != "spectrum" else spectrum_items)[:16]
            ]

            # Clasificar productos científicos explícitamente (imagen I2D/DRZ vs espectros X1D/S2D/S3D)
            product_summary = {
                "images_i2d_drz": sum(1 for x in public_items if x["subgroup"] in {"I2D", "DRZ", "CAL"} or x["dataproduct_type"] == "image"),
                "spectra_x1d": sum(1 for x in public_items if x["subgroup"] == "X1D"),
                "spectra_s2d": sum(1 for x in public_items if x["subgroup"] == "S2D"),
                "spectra_s3d": sum(1 for x in public_items if x["subgroup"] == "S3D"),
                "spectra_other": sum(1 for x in public_items if x["dataproduct_type"] == "spectrum" and x["subgroup"] not in {"X1D", "S2D", "S3D"}),
            }
            spectrum_availability_note = (
                f"Se encontraron {len(spectrum_items)} producto(s) espectroscópicos públicos "
                f"(X1D={product_summary['spectra_x1d']}, S2D={product_summary['spectra_s2d']}, S3D={product_summary['spectra_s3d']})."
                if spectrum_items
                else f"No hay espectros calibrados (X1D/S2D/S3D) públicos de {m_up} en este radio; solo existen imágenes o productos sin espectro (no se simula ni inventa un espectro inexistente)."
            )

            out = {
                "ok": True,
                "empty": False,
                "status": status,
                "status_note": status_note,
                "mission": m_up,
                "jwst_coverage": bool(public_items) if m_up == "JWST" else False,
                "object_name": object_name,
                "ra_deg": ra_deg,
                "dec_deg": dec_deg,
                "radius_deg": rad,
                "count": len(scored_items),
                "public_count": len(public_items),
                "restricted_count": len(restricted_items),
                "image_count": len(image_items),
                "spectrum_count": len(spectrum_items),
                "product_summary": product_summary,
                "spectrum_availability_note": spectrum_availability_note,
                "selected": selected,
                "observations": scored_items[:lim],
                "images": image_items[:lim],
                "spectra": spectrum_items[:lim],
                "available_instruments": available_instruments,
                "available_filters": available_filters,
                "elapsed_ms": elapsed_ms,
                "cached": False,
                "provenance": _make_provenance(
                    object_name=object_name or (selected.get("target_name", "") if selected else ""),
                    mission=f"STScI MAST ({m_up})",
                    instrument=selected.get("instrument", "") if selected else "",
                    dataset="Mast.Caom.Filtered.Position",
                    obs_date=selected.get("obs_date", "") if selected else "",
                    ra_deg=selected.get("s_ra") if (selected and selected.get("s_ra") is not None) else ra_deg,
                    dec_deg=selected.get("s_dec") if (selected and selected.get("s_dec") is not None) else dec_deg,
                    wavelength=selected.get("filters", "") if selected else "",
                    product_id=selected.get("product_id", "") if selected else "",
                    source_url=selected.get("mast_download_url", MAST_INVOKE_URL) if selected else MAST_INVOKE_URL,
                    reference=f"JWST Program {selected.get('proposal_id')}" if (selected and selected.get("proposal_id")) else "STScI MAST CAOM",
                    data_category="observational_real",
                ),
            }
            _cache_put(cache_key, out)
            report_service_status("mast_stsci", True, f"{m_up} n={len(scored_items)}")
            record("astro", "mast_query", elapsed_ms, "ok", f"{m_up}:{object_name}:n={len(scored_items)}")
            return out
        except Exception as exc:
            elapsed_ms = round((time.perf_counter() - t0) * 1000, 1)
            record("astro", "mast_query", elapsed_ms, "error", f"{m_up}:{type(exc).__name__}")
            return {
                "ok": False,
                "status": "service_error",
                "mission": m_up,
                "error": f"No se pudo consultar STScI MAST ({m_up}): {type(exc).__name__}: {str(exc)[:140]}",
                "elapsed_ms": elapsed_ms,
            }

    return await _coalesced_call(cache_key, _fetch_mast)


def _validate_mast_uri(uri: str) -> str:
    u = (uri or "").strip()
    if not u or not re.match(r"^mast:(?:JWST|HST|HLSP|TESS)/[A-Za-z0-9._/\-+]+$", u):
        raise ValueError(f"URI MAST no permitida o inválida: {u[:80]}")
    return u


def _extract_sci_wcs_cards_from_bytes(header_bytes: bytes) -> dict[str, Any]:
    """Extrae tarjetas WCS de la extensión SCI (o primaria) desde los primeros ~96 KB de un FITS JWST."""
    txt = header_bytes.decode("latin1", errors="ignore")
    # Los encabezados FITS vienen en bloques de 80 caracteres; localizar la extensión SCI si existe
    cards: list[str] = [txt[i:i + 80] for i in range(0, len(txt) - 79, 80)]
    sci_start = 0
    for idx, card in enumerate(cards):
        if card.startswith("EXTNAME") and ("'SCI" in card or '"SCI' in card):
            # Retroceder hasta XTENSION de este HDU
            for back in range(idx, max(-1, idx - 15), -1):
                if cards[back].startswith("XTENSION"):
                    sci_start = back
                    break
            break

    want_keys = {
        "NAXIS1", "NAXIS2", "CTYPE1", "CTYPE2", "CRVAL1", "CRVAL2", "CRPIX1", "CRPIX2",
        "CDELT1", "CDELT2", "PC1_1", "PC1_2", "PC2_1", "PC2_2", "CD1_1", "CD1_2", "CD2_1", "CD2_2",
        "CUNIT1", "CUNIT2", "RADESYS", "EQUINOX", "INSTRUME", "FILTER", "TELESCOP", "DATE-OBS",
        "BUNIT", "PIXAR_SR", "TARGNAME", "PROGRAM",
    }
    parsed: dict[str, Any] = {}
    # Primero leer metadatos primarios (TELESCOP, INSTRUME, FILTER, DATE-OBS, PROGRAM)
    for card in cards[: min(len(cards), max(sci_start, 200))]:
        if card.startswith("END     "):
            break
        key = card[:8].strip()
        if key in {"TELESCOP", "INSTRUME", "FILTER", "DATE-OBS", "TARGNAME", "PROGRAM"} and "=" in card:
            val_part = card.split("=", 1)[1].split("/", 1)[0].strip()
            parsed[key] = val_part.strip("'\" ")

    # Luego leer la extensión SCI (WCS + NAXIS1/NAXIS2)
    for card in cards[sci_start:]:
        if card.startswith("END     "):
            if "CRVAL1" in parsed and "NAXIS1" in parsed:
                break
            continue
        key = card[:8].strip()
        if key not in want_keys or "=" not in card:
            continue
        val_part = card.split("=", 1)[1].split("/", 1)[0].strip()
        if val_part.startswith("'") or val_part.startswith('"'):
            parsed[key] = val_part.strip("'\" ")
        else:
            try:
                parsed[key] = int(val_part) if key in {"NAXIS1", "NAXIS2"} else float(val_part)
            except ValueError:
                parsed[key] = val_part
    return parsed


def _build_overlay_fits_bytes_sync(
    jpeg_bytes: bytes,
    wcs_cards: dict[str, Any],
    *,
    obs_id: str,
    data_uri: str,
    max_edge: int = 768,
) -> bytes:
    """Construye un archivo FITS WCS ligero (~1 MB, seguro en RPi5) combinando WCS oficial _i2d.fits y vista _i2d.jpg."""
    from astropy.io import fits
    from PIL import Image

    im = Image.open(io.BytesIO(jpeg_bytes)).convert("L")
    jpg_w, jpg_h = im.size
    if max(jpg_w, jpg_h) > max_edge:
        im.thumbnail((max_edge, max_edge), Image.Resampling.LANCZOS)
    out_w, out_h = im.size
    # Los JPEG de vista rápida MAST tienen origen arriba-izquierda; FITS tiene fila 0 abajo-izquierda
    arr = np.asarray(im.transpose(Image.FLIP_TOP_BOTTOM), dtype=np.float32)
    # Enmascarar como NaN el borde blanco exterior del mosaico rotado MAST para transparencia limpia en Aladin
    if arr.size:
        h_a, w_a = arr.shape
        border_white = np.zeros((h_a, w_a), dtype=bool)
        q_px: list[tuple[int, int]] = []
        for x0 in range(w_a):
            if arr[0, x0] >= 248.0:
                border_white[0, x0] = True; q_px.append((0, x0))
            if arr[h_a - 1, x0] >= 248.0:
                border_white[h_a - 1, x0] = True; q_px.append((h_a - 1, x0))
        for y0 in range(h_a):
            if arr[y0, 0] >= 248.0 and not border_white[y0, 0]:
                border_white[y0, 0] = True; q_px.append((y0, 0))
            if arr[y0, w_a - 1] >= 248.0 and not border_white[y0, w_a - 1]:
                border_white[y0, w_a - 1] = True; q_px.append((y0, w_a - 1))
        idx_q = 0
        while idx_q < len(q_px):
            cy, cx = q_px[idx_q]
            idx_q += 1
            for ny, nx in ((cy - 1, cx), (cy + 1, cx), (cy, cx - 1), (cy, cx + 1)):
                if 0 <= ny < h_a and 0 <= nx < w_a and not border_white[ny, nx] and arr[ny, nx] >= 245.0:
                    border_white[ny, nx] = True
                    q_px.append((ny, nx))
        if np.any(border_white):
            arr = arr.copy()
            arr[border_white] = np.nan

    orig_w = float(wcs_cards.get("NAXIS1") or jpg_w)
    orig_h = float(wcs_cards.get("NAXIS2") or jpg_h)
    sx = orig_w / float(out_w)
    sy = orig_h / float(out_h)

    hdu = fits.PrimaryHDU(data=arr)
    hdr = hdu.header
    hdr["TELESCOP"] = str(wcs_cards.get("TELESCOP") or "JWST")[:60]
    hdr["INSTRUME"] = str(wcs_cards.get("INSTRUME") or "JWST")[:60]
    hdr["FILTER"] = str(wcs_cards.get("FILTER") or "")[:60]
    hdr["OBJECT"] = str(wcs_cards.get("TARGNAME") or obs_id)[:60]
    hdr["DATE-OBS"] = str(wcs_cards.get("DATE-OBS") or "")[:60]
    hdr["BUNIT"] = "DN_PREVIEW_8BIT"
    hdr["RADESYS"] = str(wcs_cards.get("RADESYS") or "ICRS")[:16]
    hdr["CTYPE1"] = str(wcs_cards.get("CTYPE1") or "RA---TAN")[:16]
    hdr["CTYPE2"] = str(wcs_cards.get("CTYPE2") or "DEC--TAN")[:16]
    hdr["CUNIT1"] = str(wcs_cards.get("CUNIT1") or "deg")[:16]
    hdr["CUNIT2"] = str(wcs_cards.get("CUNIT2") or "deg")[:16]
    hdr["CRVAL1"] = float(wcs_cards["CRVAL1"])
    hdr["CRVAL2"] = float(wcs_cards["CRVAL2"])
    # Reescalar CRPIX y escala de píxel exactamente al tamaño reducido
    hdr["CRPIX1"] = (float(wcs_cards["CRPIX1"]) - 0.5) / sx + 0.5
    hdr["CRPIX2"] = (float(wcs_cards["CRPIX2"]) - 0.5) / sy + 0.5

    if "CD1_1" in wcs_cards:
        hdr["CD1_1"] = float(wcs_cards["CD1_1"]) * sx
        hdr["CD1_2"] = float(wcs_cards.get("CD1_2", 0.0)) * sy
        hdr["CD2_1"] = float(wcs_cards.get("CD2_1", 0.0)) * sx
        hdr["CD2_2"] = float(wcs_cards.get("CD2_2", wcs_cards["CD1_1"])) * sy
    else:
        hdr["CDELT1"] = float(wcs_cards.get("CDELT1", -3.0e-5)) * sx
        hdr["CDELT2"] = float(wcs_cards.get("CDELT2", abs(float(wcs_cards.get("CDELT1", 3.0e-5))))) * sy
        hdr["PC1_1"] = float(wcs_cards.get("PC1_1", -1.0))
        hdr["PC1_2"] = float(wcs_cards.get("PC1_2", 0.0))
        hdr["PC2_1"] = float(wcs_cards.get("PC2_1", 0.0))
        hdr["PC2_2"] = float(wcs_cards.get("PC2_2", 1.0))

    hdr["COMMENT"] = f"SERAPH WCS overlay from official STScI header ({data_uri[:48]})"
    hdr["COMMENT"] = "Display pixels from calibrated STScI MAST i2d quicklook; WCS exact."
    buf = io.BytesIO()
    hdu.writeto(buf, overwrite=True)
    return buf.getvalue()


async def build_jwst_wcs_overlay_fits(
    http: httpx.AsyncClient,
    *,
    obs_id: str,
    data_uri: str,
    jpeg_uri: str,
    max_edge: int = 768,
) -> tuple[bytes, dict[str, Any]]:
    """Genera (y cachea en disco) un FITS WCS ligero desde cabecera oficial STScI _i2d.fits (64KB Range) + _i2d.jpg."""
    d_uri = _validate_mast_uri(data_uri)
    j_uri = _validate_mast_uri(jpeg_uri)
    _OVERLAY_CACHE_DIR.mkdir(parents=True, exist_ok=True)
    cache_id = hashlib.sha256(f"{d_uri}|{j_uri}|{max_edge}".encode("utf-8")).hexdigest()[:24]
    fits_path = _OVERLAY_CACHE_DIR / f"{cache_id}.fits"
    meta_path = _OVERLAY_CACHE_DIR / f"{cache_id}.json"

    if fits_path.is_file() and meta_path.is_file():
        try:
            meta = json.loads(meta_path.read_text(encoding="utf-8"))
            meta["cached"] = True
            return fits_path.read_bytes(), meta
        except Exception:
            pass

    t0 = time.perf_counter()
    fits_url = f"{MAST_DOWNLOAD_URL}?uri={urllib.parse.quote(d_uri)}"
    jpg_url = f"{MAST_DOWNLOAD_URL}?uri={urllib.parse.quote(j_uri)}"

    # Descargar cabecera WCS (solo 96 KB vía Range) y quicklook calibrado en paralelo
    hdr_resp, jpg_resp = await asyncio.gather(
        http.get(fits_url, headers={"Range": "bytes=0-98303"}, timeout=15.0, follow_redirects=True),
        http.get(jpg_url, timeout=18.0, follow_redirects=True),
    )
    if hdr_resp.status_code not in (200, 206):
        raise RuntimeError(f"MAST WCS header HTTP {hdr_resp.status_code}")
    if jpg_resp.status_code != 200 or len(jpg_resp.content) < 512:
        raise RuntimeError(f"MAST quicklook JPEG HTTP {jpg_resp.status_code}")

    wcs_cards = _extract_sci_wcs_cards_from_bytes(hdr_resp.content)
    if "CRVAL1" not in wcs_cards or "CRVAL2" not in wcs_cards:
        raise RuntimeError("No se encontraron tarjetas WCS (CRVAL1/CRVAL2) en la cabecera STScI _i2d.fits.")

    fits_bytes = await asyncio.to_thread(
        _build_overlay_fits_bytes_sync,
        jpg_resp.content,
        wcs_cards,
        obs_id=obs_id,
        data_uri=d_uri,
        max_edge=max_edge,
    )
    meta = {
        "obs_id": obs_id,
        "data_uri": d_uri,
        "jpeg_uri": j_uri,
        "orig_shape": [wcs_cards.get("NAXIS2"), wcs_cards.get("NAXIS1")],
        "crval": [wcs_cards.get("CRVAL1"), wcs_cards.get("CRVAL2")],
        "instrument": wcs_cards.get("INSTRUME", ""),
        "filter": wcs_cards.get("FILTER", ""),
        "bunit_science": wcs_cards.get("BUNIT", ""),
        "pixar_sr": wcs_cards.get("PIXAR_SR"),
        "overlay_bytes": len(fits_bytes),
        "elapsed_ms": round((time.perf_counter() - t0) * 1000, 1),
        "cached": False,
    }
    try:
        fits_path.write_bytes(fits_bytes)
        meta_path.write_text(json.dumps(meta), encoding="utf-8")
        # Mantener caché de overlays acotada (máx 24 archivos ~25 MB en RPi 5)
        old_files = sorted(_OVERLAY_CACHE_DIR.glob("*.fits"), key=lambda p: p.stat().st_mtime)
        for old in old_files[:-24]:
            old.unlink(missing_ok=True)
            old.with_suffix(".json").unlink(missing_ok=True)
    except Exception:
        pass
    record("astro", "jwst_overlay_build", meta["elapsed_ms"], "ok", f"{obs_id}:{len(fits_bytes)}B")
    return fits_bytes, meta


async def fetch_mast_preview_jpeg(http: httpx.AsyncClient, jpeg_uri: str) -> bytes:
    """Descarga y cachea el quicklook oficial STScI MAST (_i2d.jpg) para el panel acreditado separado."""
    j_uri = _validate_mast_uri(jpeg_uri)
    _OVERLAY_CACHE_DIR.mkdir(parents=True, exist_ok=True)
    cid = hashlib.sha256(j_uri.encode("utf-8")).hexdigest()[:24]
    jpg_path = _OVERLAY_CACHE_DIR / f"{cid}.jpg"
    if jpg_path.is_file():
        return jpg_path.read_bytes()
    url = f"{MAST_DOWNLOAD_URL}?uri={urllib.parse.quote(j_uri)}"
    resp = await http.get(url, timeout=18.0, follow_redirects=True)
    if resp.status_code != 200 or len(resp.content) < 512:
        raise RuntimeError(f"MAST JPEG devolvió HTTP {resp.status_code}")
    try:
        jpg_path.write_bytes(resp.content)
    except Exception:
        pass
    return resp.content


# ==============================================================================
# 7. IDENTIFICACIÓN POR COORDENADAS (SIMBAD TAP + VizieR ATNF B/psr/psr)
# ==============================================================================

_SIMBAD_OTYPE_LABELS: dict[str, str] = {
    "Psr": "Púlsar",
    "Pulsar": "Púlsar",
    "NS*": "Estrella de neutrones",
    "Neutron*": "Estrella de neutrones",
    "*": "Estrella",
    "Star": "Estrella",
    "PM*": "Estrella de alto movimiento propio",
    "V*": "Estrella variable",
    "SB*": "Binaria espectroscópica",
    "EB*": "Binaria eclipsante",
    "WD*": "Enana blanca",
    "G": "Galaxia",
    "Galaxy": "Galaxia",
    "GiG": "Galaxia en grupo",
    "GiC": "Galaxia en cúmulo",
    "AGN": "Núcleo galáctico activo (AGN)",
    "QSO": "Cuásar (QSO)",
    "Sy1": "Galaxia Seyfert 1",
    "Sy2": "Galaxia Seyfert 2",
    "HII": "Región H II",
    "PN": "Nebulosa planetaria",
    "SNR": "Remanente de supernova",
    "X": "Fuente de rayos X (no confirma púlsar sin periodicidad)",
    "Rad": "Fuente de radio",
    "IR": "Fuente infrarroja",
    "UV": "Fuente ultravioleta",
    "gam": "Fuente de rayos gamma",
    "Cl*": "Cúmulo estelar",
    "GlC": "Cúmulo globular",
    "OpC": "Cúmulo abierto",
}


def format_icrs_hms_dms(ra_deg: float, dec_deg: float) -> str:
    """Convierte (RA, Dec) en grados decimales ICRS a formato sexagesimal HHh MMm SS.ss, ±DD° MM′ SS.s″."""
    ra_h = (float(ra_deg) % 360.0) / 15.0
    rh = int(ra_h)
    rm = int((ra_h - rh) * 60.0)
    rs = ((ra_h - rh) * 60.0 - rm) * 60.0
    sign = "+" if float(dec_deg) >= 0 else "−"
    ad = abs(float(dec_deg))
    dd = int(ad)
    dm = int((ad - dd) * 60.0)
    ds = ((ad - dd) * 60.0 - dm) * 60.0
    return f"{rh:02d} h {rm:02d} min {rs:05.2f} s, {sign}{dd:02d}° {dm:02d}′ {ds:04.1f}″"


def _describe_simbad_otype(otype: str) -> str:
    code = (otype or "").strip()
    if code in _SIMBAD_OTYPE_LABELS:
        return f"{_SIMBAD_OTYPE_LABELS[code]} ({code})"
    low = code.lower()
    if "psr" in low or "pulsar" in low:
        return f"Púlsar ({code})"
    if "g" == low or "gal" in low:
        return f"Galaxia ({code})"
    if "*" in code:
        return f"Estrella ({code})"
    return code or "Tipo no especificado"


def _is_simbad_pulsar(otype: str, main_id: str = "") -> bool:
    ot = (otype or "").strip().lower()
    mid = (main_id or "").strip().upper()
    if ot in {"psr", "pulsar"} or "psr" in ot or "pulsar" in ot:
        return True
    if mid.startswith("PSR "):
        return True
    return False


def _parse_vizier_asu_tsv(text: str) -> list[dict[str, Any]]:
    """Parsea respuestas tabulares TSV de VizieR ASU (`-source=B/psr/psr`)."""
    lines = [ln for ln in (text or "").splitlines() if ln.strip() and not ln.startswith("#")]
    if len(lines) < 4:
        return []
    headers = [h.strip() for h in lines[0].split("\t")]
    # Saltar filas de unidades (línea 1) y separador "---" (línea 2)
    rows: list[dict[str, Any]] = []
    for ln in lines[3:]:
        parts = [p.strip() for p in ln.split("\t")]
        if len(parts) < 2:
            continue
        row: dict[str, Any] = {}
        for i, h in enumerate(headers):
            val = parts[i] if i < len(parts) else ""
            if val == "":
                row[h] = None
            else:
                try:
                    row[h] = float(val)
                except ValueError:
                    row[h] = val
        rows.append(row)
    return rows


async def identify_objects_at_coordinates(
    http: httpx.AsyncClient,
    *,
    ra_deg: float,
    dec_deg: float,
    fov_deg: float = 0.15,
    radius_arcsec: float | None = None,
    check_pulsar: bool = False,
    allow_cache: bool = True,
) -> dict[str, Any]:
    """Identifica fuentes reales en (RA, Dec) consultando SIMBAD TAP y el catálogo ATNF de púlsares (VizieR B/psr/psr)."""
    ra = float(ra_deg) % 360.0
    dec = max(-90.0, min(90.0, float(dec_deg)))
    fov = max(0.005, min(60.0, float(fov_deg or 0.15)))
    # Radio de asociación adaptado al zoom (acotado entre 15" y 180")
    if radius_arcsec is None:
        rad_arcsec = max(20.0, min(180.0, fov * 3600.0 * 0.18))
    else:
        rad_arcsec = max(5.0, min(600.0, float(radius_arcsec)))
    rad_deg = rad_arcsec / 3600.0
    # Tolerancia estricta "bajo la mira" vs "candidato en el campo"
    crosshair_tol_arcsec = max(6.0, min(20.0, fov * 3600.0 * 0.035))

    cache_key = f"identify:{_CACHE_SCHEMA_VERSION}:ICRS:{ra:.5f}:{dec:.5f}:r={rad_arcsec:.1f}"
    if allow_cache:
        cached = _cache_get(cache_key)
        if cached:
            return cached

    async def _query_both() -> dict[str, Any]:
        t0 = time.perf_counter()

        async def _q_simbad() -> dict[str, Any]:
            adql = (
                f"SELECT TOP 10 main_id, otype, ra, dec, sp_type, "
                f"DISTANCE(POINT('ICRS', ra, dec), POINT('ICRS', {ra:.6f}, {dec:.6f}))*3600 AS sep_arcsec "
                f"FROM basic WHERE CONTAINS(POINT('ICRS', ra, dec), CIRCLE('ICRS', {ra:.6f}, {dec:.6f}, {rad_deg:.6f}))=1 "
                f"ORDER BY sep_arcsec ASC"
            )
            last_err = ""
            for ep in SIMBAD_TAP_ENDPOINTS:
                t_ep = time.perf_counter()
                try:
                    _CACHE_STATS["network_calls"] += 1
                    resp = await http.post(
                        ep,
                        data={"REQUEST": "doQuery", "LANG": "ADQL", "FORMAT": "json", "QUERY": adql},
                        timeout=6.5,
                        follow_redirects=True,
                    )
                    if resp.status_code != 200:
                        last_err = f"{ep}: HTTP {resp.status_code}"
                        continue
                    j = resp.json()
                    cols = [c["name"] for c in (j.get("metadata") or [])]
                    items = []
                    for r in j.get("data") or []:
                        d = dict(zip(cols, r))
                        sep = round(float(d.get("sep_arcsec") or 0.0), 2)
                        ot = str(d.get("otype") or "")
                        mid = str(d.get("main_id") or "").strip()
                        items.append({
                            "catalog": "SIMBAD",
                            "main_id": mid,
                            "otype": ot,
                            "otype_label": _describe_simbad_otype(ot),
                            "is_pulsar": _is_simbad_pulsar(ot, mid),
                            "ra_deg": round(float(d["ra"]), 6) if d.get("ra") is not None else None,
                            "dec_deg": round(float(d["dec"]), 6) if d.get("dec") is not None else None,
                            "sp_type": str(d.get("sp_type") or "").strip(),
                            "sep_arcsec": sep,
                            "position_relation": "under_crosshair" if sep <= crosshair_tol_arcsec else "field_candidate",
                        })
                    return {
                        "ok": True,
                        "catalog": "SIMBAD TAP",
                        "endpoint": ep,
                        "elapsed_ms": round((time.perf_counter() - t_ep) * 1000, 1),
                        "items": items,
                    }
                except Exception as exc:
                    last_err = f"{ep}: {type(exc).__name__}: {str(exc)[:90]}"
            return {"ok": False, "catalog": "SIMBAD TAP", "error": last_err, "items": []}

        async def _q_atnf() -> dict[str, Any]:
            # Consultar catálogo oficial ATNF de púlsares (VizieR B/psr/psr) con radio mínimo de 120" (2 arcmin)
            rad_arcmin = max(2.0, rad_arcsec / 60.0)
            params = {
                "-source": "B/psr/psr",
                "-c": f"{ra:.6f} {dec:+.6f}",
                "-c.rm": f"{rad_arcmin:.2f}",
                "-out": "PSRJ,Name,RAJ2000,DEJ2000,P0,DM,S1400,_r",
                "-sort": "_r",
                "-out.max": "8",
            }
            last_err = ""
            for ep in VIZIER_ASU_ENDPOINTS:
                t_ep = time.perf_counter()
                try:
                    _CACHE_STATS["network_calls"] += 1
                    resp = await http.get(ep, params=params, timeout=10.0, follow_redirects=True)
                    if resp.status_code != 200:
                        last_err = f"{ep}: HTTP {resp.status_code}"
                        continue
                    rows = _parse_vizier_asu_tsv(resp.text)
                    items = []
                    for r in rows:
                        # En VizieR ASU, _r viene en arcmin
                        sep_am = r.get("_r")
                        sep_as = round(float(sep_am) * 60.0, 2) if isinstance(sep_am, (int, float)) else None
                        psr_name = str(r.get("PSRJ") or r.get("Name") or "").strip()
                        if not psr_name:
                            continue
                        items.append({
                            "catalog": "VizieR B/psr/psr (ATNF Pulsar Catalog)",
                            "main_id": f"PSR {psr_name}" if not psr_name.upper().startswith("PSR") else psr_name,
                            "otype": "Psr",
                            "otype_label": "Púlsar catalogado (ATNF B/psr/psr)",
                            "is_pulsar": True,
                            "period_s": r.get("P0"),
                            "dm_pc_cm3": r.get("DM"),
                            "s1400_mjy": r.get("S1400"),
                            "ra_str": str(r.get("RAJ2000") or ""),
                            "dec_str": str(r.get("DEJ2000") or ""),
                            "sep_arcsec": sep_as,
                            "position_relation": "under_crosshair" if (sep_as is not None and sep_as <= crosshair_tol_arcsec) else "field_candidate",
                        })
                    return {
                        "ok": True,
                        "catalog": "VizieR B/psr/psr (ATNF)",
                        "endpoint": ep,
                        "elapsed_ms": round((time.perf_counter() - t_ep) * 1000, 1),
                        "search_radius_arcsec": round(rad_arcmin * 60.0, 1),
                        "items": items,
                    }
                except Exception as exc:
                    last_err = f"{ep}: {type(exc).__name__}: {str(exc)[:90]}"
            return {"ok": False, "catalog": "VizieR B/psr/psr (ATNF)", "error": last_err, "items": []}

        async def _q_vizier_stars() -> dict[str, Any]:
            """Consulta VizieR Yale Bright Star Catalog (V/50/catalog) + Hipparcos (I/239/hip_main) vía CfA.
            Garantiza identificación exacta de estrellas brillantes en primer plano (ej. Nu Andromedae / HD 4727 / HIP 3881)
            con tipo espectral, magnitud V y paralaje incluso si SIMBAD TAP falla o está congestionado."""
            rad_arcmin = max(1.0, min(15.0, rad_arcsec / 60.0))
            found_items: list[dict[str, Any]] = []
            last_err = ""
            used_ep = ""
            t_ep = time.perf_counter()
            # 1) Yale Bright Star Catalog (nombres Bayer/Flamsteed + HD + SpType + Vmag)
            bsc_params = {
                "-source": "V/50/catalog",
                "-c": f"{ra:.6f} {dec:+.6f}",
                "-c.rm": f"{rad_arcmin:.2f}",
                "-out": "HR,Name,HD,Vmag,SpType,_RAJ2000,_DEJ2000,_r",
                "-sort": "_r",
                "-out.max": "5",
            }
            # 2) Hipparcos Main Catalog (HIP, HD, Vmag, Plx, SpType)
            hip_params = {
                "-source": "I/239/hip_main",
                "-c": f"{ra:.6f} {dec:+.6f}",
                "-c.rm": f"{rad_arcmin:.2f}",
                "-out": "HIP,HD,Vmag,Plx,e_Plx,SpType,_RAJ2000,_DEJ2000,_r",
                "-sort": "_r",
                "-out.max": "5",
            }
            # 3) NGC2000.0 Deep-Sky Catalog (galaxias, nebulosas, cúmulos — garantiza identificación de M101/M31/M42/NGC si SIMBAD TAP cae)
            ngc_params = {
                "-source": "VII/118/ngc2000",
                "-c": f"{ra:.6f} {dec:+.6f}",
                "-c.rm": f"{rad_arcmin:.2f}",
                "-out": "Name,Type,mag,_RAJ2000,_DEJ2000,_r",
                "-sort": "_r",
                "-out.max": "5",
            }
            bsc_rows: list[dict[str, Any]] = []
            hip_rows: list[dict[str, Any]] = []
            ngc_rows: list[dict[str, Any]] = []
            for ep in VIZIER_ASU_ENDPOINTS:
                try:
                    _CACHE_STATS["network_calls"] += 3
                    r_bsc, r_hip, r_ngc = await asyncio.gather(
                        http.get(ep, params=bsc_params, timeout=10.0, follow_redirects=True),
                        http.get(ep, params=hip_params, timeout=10.0, follow_redirects=True),
                        http.get(ep, params=ngc_params, timeout=10.0, follow_redirects=True),
                    )
                    if r_bsc.status_code == 200:
                        bsc_rows = _parse_vizier_asu_tsv(r_bsc.text)
                        used_ep = ep
                    if r_hip.status_code == 200:
                        hip_rows = _parse_vizier_asu_tsv(r_hip.text)
                        used_ep = ep
                    if r_ngc.status_code == 200:
                        ngc_rows = _parse_vizier_asu_tsv(r_ngc.text)
                        used_ep = ep
                    if r_bsc.status_code == 200 or r_hip.status_code == 200 or r_ngc.status_code == 200:
                        break
                    last_err = f"{ep}: HTTP {r_bsc.status_code}/{r_hip.status_code}/{r_ngc.status_code}"
                except Exception as exc:
                    last_err = f"{ep}: {type(exc).__name__}: {str(exc)[:80]}"

            # Indexar Hipparcos por HD para fusionar paralaje + HIP en estrellas del Bright Star Catalog
            hip_by_hd: dict[str, dict[str, Any]] = {}
            for hr in hip_rows:
                hd_v = hr.get("HD")
                if hd_v is not None:
                    hip_by_hd[str(int(hd_v)) if isinstance(hd_v, (int, float)) else str(hd_v).strip()] = hr

            used_hds: set[str] = set()
            for br in bsc_rows:
                sep_am = br.get("_r")
                sep_as = round(float(sep_am) * 60.0, 2) if isinstance(sep_am, (int, float)) else None
                b_name = re.sub(r"\s+", " ", str(br.get("Name") or "")).strip()
                hd_raw = br.get("HD")
                hd_str = str(int(hd_raw)) if isinstance(hd_raw, (int, float)) else str(hd_raw or "").strip()
                hr_raw = br.get("HR")
                hr_str = str(int(hr_raw)) if isinstance(hr_raw, (int, float)) else str(hr_raw or "").strip()
                hip_match = hip_by_hd.get(hd_str) if hd_str else None
                if hd_str:
                    used_hds.add(hd_str)
                hip_id = ""
                plx_mas = None
                dist_ly = None
                if hip_match:
                    hip_num = hip_match.get("HIP")
                    if hip_num is not None:
                        hip_id = f"HIP {int(hip_num) if isinstance(hip_num, (int, float)) else hip_num}"
                    plx_v = hip_match.get("Plx")
                    if isinstance(plx_v, (int, float)) and plx_v > 0.2:
                        plx_mas = round(float(plx_v), 2)
                        dist_ly = round((1000.0 / float(plx_v)) * 3.26156, 1)
                aliases = [x for x in (b_name, f"HD {hd_str}" if hd_str else "", hip_id, f"HR {hr_str}" if hr_str else "") if x]
                display_id = b_name or (f"HD {hd_str}" if hd_str else hip_id or f"HR {hr_str}")
                found_items.append({
                    "catalog": "VizieR V/50 + I/239 (Bright Star / Hipparcos)",
                    "main_id": display_id,
                    "aliases": aliases,
                    "otype": "*",
                    "otype_label": "Estrella galáctica (Bright Star / Hipparcos)",
                    "is_pulsar": False,
                    "is_foreground_galactic_star": True,
                    "ra_deg": round(float(br["_RAJ2000"]), 6) if isinstance(br.get("_RAJ2000"), (int, float)) else None,
                    "dec_deg": round(float(br["_DEJ2000"]), 6) if isinstance(br.get("_DEJ2000"), (int, float)) else None,
                    "vmag": br.get("Vmag"),
                    "sp_type": str(br.get("SpType") or "").strip(),
                    "parallax_mas": plx_mas,
                    "approx_distance_ly": dist_ly,
                    "sep_arcsec": sep_as,
                    "position_relation": "under_crosshair" if (sep_as is not None and sep_as <= crosshair_tol_arcsec) else "field_candidate",
                })

            for hr in hip_rows:
                hd_raw = hr.get("HD")
                hd_str = str(int(hd_raw)) if isinstance(hd_raw, (int, float)) else str(hd_raw or "").strip()
                if hd_str and hd_str in used_hds:
                    continue
                sep_am = hr.get("_r")
                sep_as = round(float(sep_am) * 60.0, 2) if isinstance(sep_am, (int, float)) else None
                hip_num = hr.get("HIP")
                hip_id = f"HIP {int(hip_num) if isinstance(hip_num, (int, float)) else hip_num}" if hip_num is not None else ""
                if not hip_id:
                    continue
                plx_v = hr.get("Plx")
                plx_mas = round(float(plx_v), 2) if isinstance(plx_v, (int, float)) and plx_v > 0 else None
                dist_ly = round((1000.0 / float(plx_v)) * 3.26156, 1) if isinstance(plx_v, (int, float)) and plx_v > 0.2 else None
                found_items.append({
                    "catalog": "VizieR I/239/hip_main (Hipparcos)",
                    "main_id": hip_id,
                    "aliases": [x for x in (hip_id, f"HD {hd_str}" if hd_str else "") if x],
                    "otype": "*",
                    "otype_label": "Estrella galáctica (Hipparcos)",
                    "is_pulsar": False,
                    "is_foreground_galactic_star": True,
                    "ra_deg": round(float(hr["_RAJ2000"]), 6) if isinstance(hr.get("_RAJ2000"), (int, float)) else None,
                    "dec_deg": round(float(hr["_DEJ2000"]), 6) if isinstance(hr.get("_DEJ2000"), (int, float)) else None,
                    "vmag": hr.get("Vmag"),
                    "sp_type": str(hr.get("SpType") or "").strip(),
                    "parallax_mas": plx_mas,
                    "approx_distance_ly": dist_ly,
                    "sep_arcsec": sep_as,
                    "position_relation": "under_crosshair" if (sep_as is not None and sep_as <= crosshair_tol_arcsec) else "field_candidate",
                })

            _ngc_to_messier = {
                "5457": "M 101", "224": "M 31", "598": "M 33", "1976": "M 42", "1952": "M 1",
                "6611": "M 16", "5194": "M 51", "3031": "M 81", "3034": "M 82", "4594": "M 104",
                "6720": "M 57", "6205": "M 13", "6523": "M 8", "6514": "M 20", "4486": "M 87",
            }
            _ngc_type_map = {
                "Gx": ("G", "Galaxia (NGC 2000.0)"),
                "Nb": ("HII", "Nebulosa (NGC 2000.0)"),
                "Pl": ("PN", "Nebulosa planetaria (NGC 2000.0)"),
                "OC": ("OpC", "Cúmulo abierto (NGC 2000.0)"),
                "Gb": ("GlC", "Cúmulo globular (NGC 2000.0)"),
                "C+N": ("HII", "Cúmulo y nebulosa (NGC 2000.0)"),
                "Kt": ("HII", "Nudo nebular / región H II (NGC 2000.0)"),
            }
            for nr in ngc_rows:
                raw_n = nr.get("Name")
                if raw_n is None:
                    continue
                n_str = str(int(raw_n)) if isinstance(raw_n, (int, float)) else str(raw_n).strip()
                if not n_str:
                    continue
                sep_am = nr.get("_r")
                sep_as = round(float(sep_am) * 60.0, 2) if isinstance(sep_am, (int, float)) else None
                code = f"IC {n_str[1:].strip()}" if n_str.upper().startswith("I") else f"NGC {n_str}"
                messier = _ngc_to_messier.get(n_str, "")
                display_id = f"{messier} ({code})" if messier else code
                ot_code, ot_lbl = _ngc_type_map.get(str(nr.get("Type") or "").strip(), ("DSO", "Objeto de cielo profundo (NGC 2000.0)"))
                found_items.append({
                    "catalog": "VizieR VII/118/ngc2000 (NGC/IC 2000.0)",
                    "main_id": display_id,
                    "aliases": [x for x in (messier, code) if x],
                    "otype": ot_code,
                    "otype_label": ot_lbl,
                    "is_pulsar": False,
                    "is_foreground_galactic_star": False,
                    "ra_deg": round(float(nr["_RAJ2000"]), 6) if isinstance(nr.get("_RAJ2000"), (int, float)) else None,
                    "dec_deg": round(float(nr["_DEJ2000"]), 6) if isinstance(nr.get("_DEJ2000"), (int, float)) else None,
                    "vmag": nr.get("mag"),
                    "sp_type": "",
                    "sep_arcsec": sep_as,
                    "position_relation": "under_crosshair" if (sep_as is not None and sep_as <= crosshair_tol_arcsec) else "field_candidate",
                })

            return {
                "ok": bool(used_ep),
                "catalog": "VizieR V/50 + I/239 (Bright Star / Hipparcos)",
                "endpoint": used_ep,
                "elapsed_ms": round((time.perf_counter() - t_ep) * 1000, 1),
                "items": found_items,
                "error": "" if used_ep else last_err,
            }

        sim_res, atnf_res, star_res = await asyncio.gather(_q_simbad(), _q_atnf(), _q_vizier_stars())
        elapsed_ms = round((time.perf_counter() - t0) * 1000, 1)

        report_service_status("simbad_tap", sim_res["ok"], sim_res.get("error", "")[:80] if not sim_res["ok"] else f"n={len(sim_res.get('items') or [])}")
        report_service_status("vizier_cfa", atnf_res["ok"] or star_res["ok"], "ok" if (atnf_res["ok"] or star_res["ok"]) else "error")

        all_failed = (not sim_res["ok"]) and (not atnf_res["ok"]) and (not star_res["ok"])
        if all_failed:
            record("astro", "identify_coords", elapsed_ms, "error", "all_catalogs_failed")
            return {
                "ok": False,
                "status": "service_error",
                "verdict": "catalog_error",
                "ra_deg": round(ra, 6),
                "dec_deg": round(dec, 6),
                "hms_dms": format_icrs_hms_dms(ra, dec),
                "search_radius_arcsec": round(rad_arcsec, 1),
                "crosshair_tolerance_arcsec": round(crosshair_tol_arcsec, 1),
                "catalogs_queried": [
                    {"name": sim_res["catalog"], "ok": False, "error": sim_res.get("error", "")},
                    {"name": atnf_res["catalog"], "ok": False, "error": atnf_res.get("error", "")},
                    {"name": star_res["catalog"], "ok": False, "error": star_res.get("error", "")},
                ],
                "error": "No se pudo contactar a SIMBAD TAP ni a VizieR (ATNF / Bright Star / Hipparcos); no se puede confirmar ni descartar el tipo de objeto sin respuesta de catálogo.",
                "elapsed_ms": elapsed_ms,
            }

        sim_items = sim_res.get("items") or []
        atnf_items = atnf_res.get("items") or []
        star_items = star_res.get("items") or []
        all_pulsars = list(atnf_items) + [s for s in sim_items if s.get("is_pulsar")]

        # Fusionar candidatos sin duplicar la misma estrella si ya apareció en SIMBAD (enriqueciendo con alias/Vmag/distancia)
        all_candidates: list[dict[str, Any]] = list(sim_items)
        for st in star_items:
            matched_existing = None
            for existing in all_candidates:
                if existing.get("sep_arcsec") is not None and st.get("sep_arcsec") is not None:
                    if abs(existing["sep_arcsec"] - st["sep_arcsec"]) <= 8.0 and ("*" in str(existing.get("otype") or "") or "star" in str(existing.get("otype_label") or "").lower()):
                        matched_existing = existing
                        break
            if matched_existing is not None:
                matched_existing.setdefault("aliases", [])
                for al in st.get("aliases") or []:
                    if al not in matched_existing["aliases"]:
                        matched_existing["aliases"].append(al)
                if st.get("vmag") is not None and matched_existing.get("vmag") is None:
                    matched_existing["vmag"] = st["vmag"]
                if st.get("parallax_mas") is not None and matched_existing.get("parallax_mas") is None:
                    matched_existing["parallax_mas"] = st["parallax_mas"]
                if st.get("approx_distance_ly") is not None and matched_existing.get("approx_distance_ly") is None:
                    matched_existing["approx_distance_ly"] = st["approx_distance_ly"]
                matched_existing["is_foreground_galactic_star"] = True
            else:
                all_candidates.append(st)

        for p in atnf_items:
            if not any(p["main_id"].lower() in c["main_id"].lower() for c in all_candidates):
                all_candidates.append(p)

        # Deduplicación estricta + verificación esférica Haversine de separación angular (Sec. 8 y 12)
        def _haversine_arcsec(r1: float, d1: float, r2: float, d2: float) -> float:
            rr1, dd1 = math.radians(r1), math.radians(d1)
            rr2, dd2 = math.radians(r2), math.radians(d2)
            a = math.sin(0.5 * (dd2 - dd1)) ** 2 + math.cos(dd1) * math.cos(dd2) * math.sin(0.5 * (rr2 - rr1)) ** 2
            return round(math.degrees(2.0 * math.asin(min(1.0, math.sqrt(max(0.0, a))))) * 3600.0, 2)

        deduped_candidates: list[dict[str, Any]] = []
        seen_cand_keys: set[str] = set()
        for c in all_candidates:
            # Recalcular separación exacta si tiene coordenadas ICRS
            if c.get("ra_deg") is not None and c.get("dec_deg") is not None:
                c["sep_arcsec"] = _haversine_arcsec(ra, dec, float(c["ra_deg"]), float(c["dec_deg"]))
            sep_v = c.get("sep_arcsec")
            if sep_v is not None:
                c["within_radius"] = bool(float(sep_v) <= rad_arcsec + 0.5 or c.get("is_pulsar"))
                c["position_relation"] = (
                    "under_crosshair"
                    if float(sep_v) <= crosshair_tol_arcsec
                    else ("field_candidate" if c["within_radius"] else "outside_radius_nearby")
                )
            key_c = re.sub(r"\s+", " ", str(c.get("main_id") or "").strip().lower())
            if key_c and key_c in seen_cand_keys:
                continue
            if key_c:
                seen_cand_keys.add(key_c)
            deduped_candidates.append(c)

        deduped_candidates.sort(key=lambda x: x["sep_arcsec"] if x.get("sep_arcsec") is not None else 9999.0)
        all_candidates = [c for c in deduped_candidates if c.get("position_relation") != "outside_radius_nearby"]
        outside_radius_nearby = [c for c in deduped_candidates if c.get("position_relation") == "outside_radius_nearby"]

        under_crosshair = [c for c in all_candidates if c.get("position_relation") == "under_crosshair"]
        field_candidates = [c for c in all_candidates if c.get("position_relation") == "field_candidate"]
        pulsar_under_crosshair = [p for p in all_pulsars if p.get("position_relation") == "under_crosshair"]

        if pulsar_under_crosshair:
            verdict = "confirmed_pulsar"
        elif all_pulsars:
            verdict = "pulsar_in_field_not_under_crosshair"
        elif len(under_crosshair) >= 2 and abs((under_crosshair[0]["sep_arcsec"] or 0) - (under_crosshair[1]["sep_arcsec"] or 0)) <= 4.0:
            verdict = "ambiguous_candidates"
        elif under_crosshair:
            verdict = "non_pulsar_object"
        elif field_candidates:
            verdict = "no_direct_match_field_candidates"
        else:
            verdict = "no_catalog_match"

        top_c = all_candidates[0] if all_candidates else None
        fg_caveat = ""
        if top_c and (top_c.get("is_foreground_galactic_star") or "*" in str(top_c.get("otype") or "")):
            dist_txt = f" (distancia paraláctica aproximada ~{top_c['approx_distance_ly']} años luz)" if top_c.get("approx_distance_ly") else ""
            fg_caveat = (
                f"Estrella galáctica en primer plano de la Vía Láctea{dist_txt}: "
                "incluso si el campo está cerca de una galaxia externa (como M31/Andrómeda), esta estrella solo coincide por proyección en la línea de visión y NO forma parte de los brazos espirales de la galaxia de fondo."
            )

        out = {
            "ok": True,
            "status": "found" if all_candidates else "empty",
            "empty": not bool(all_candidates),
            "verdict": verdict,
            "ra_deg": round(ra, 6),
            "dec_deg": round(dec, 6),
            "hms_dms": format_icrs_hms_dms(ra, dec),
            "search_radius_arcsec": round(rad_arcsec, 1),
            "atnf_search_radius_arcsec": atnf_res.get("search_radius_arcsec", round(max(120.0, rad_arcsec), 1)),
            "crosshair_tolerance_arcsec": round(crosshair_tol_arcsec, 1),
            "under_crosshair": under_crosshair[:6],
            "field_candidates": field_candidates[:8],
            "outside_radius_nearby": outside_radius_nearby[:4],
            "pulsars_found": all_pulsars[:5],
            "top_candidate": top_c,
            "foreground_star_caveat": fg_caveat,
            "catalogs_queried": [
                {"name": sim_res["catalog"], "ok": sim_res["ok"], "endpoint": sim_res.get("endpoint", ""), "count": len(sim_items), "elapsed_ms": sim_res.get("elapsed_ms"), "error": sim_res.get("error", "")},
                {"name": atnf_res["catalog"], "ok": atnf_res["ok"], "endpoint": atnf_res.get("endpoint", ""), "count": len(atnf_items), "elapsed_ms": atnf_res.get("elapsed_ms"), "error": atnf_res.get("error", "")},
                {"name": star_res["catalog"], "ok": star_res["ok"], "endpoint": star_res.get("endpoint", ""), "count": len(star_items), "elapsed_ms": star_res.get("elapsed_ms"), "error": star_res.get("error", "")},
            ],
            "dss2_caveat": "El brillo óptico en DSS2 por sí solo no identifica ni confirma un púlsar; se requiere confirmación en catálogos de radio/rayos X/periodicidad (como ATNF B/psr/psr y SIMBAD).",
            "elapsed_ms": elapsed_ms,
            "cached": False,
            "provenance": _make_provenance(
                object_name=top_c["main_id"] if top_c else f"ICRS ({ra:.5f}, {dec:.5f})",
                mission="CDS SIMBAD + VizieR (ATNF / Bright Star / Hipparcos)",
                dataset="SIMBAD basic + B/psr/psr + V/50 + I/239",
                ra_deg=ra,
                dec_deg=dec,
                source_url=sim_res.get("endpoint") or star_res.get("endpoint") or atnf_res.get("endpoint") or SIMBAD_TAP_SYNC,
                data_category="observational_catalog",
            ),
        }
        _cache_put(cache_key, out)
        record("astro", "identify_coords", elapsed_ms, "ok", f"verdict={verdict}:n={len(all_candidates)}")
        return out

    return await _coalesced_call(cache_key, _query_both)


# ==============================================================================
# 8. EXTRACCIÓN DE SED FOTOMÉTRICA MULTIBANDA CALIBRADA (Gaia DR3 + 2MASS + AllWISE)
# ==============================================================================

# Puntos cero oficiales Vega en Jy (Riello+2021 Gaia DR3; Cohen+2003 2MASS; Wright+2010 WISE)
_MULTIBAND_SPEC: tuple[dict[str, Any], ...] = (
    {"band": "Gaia BP", "wave_um": 0.504, "f0_jy": 3552.01, "survey": "Gaia DR3 (I/355/gaiadr3)", "mag_col": "BPmag", "err_col": "e_BPmag"},
    {"band": "Gaia G", "wave_um": 0.622, "f0_jy": 3228.75, "survey": "Gaia DR3 (I/355/gaiadr3)", "mag_col": "Gmag", "err_col": "e_Gmag"},
    {"band": "Gaia RP", "wave_um": 0.773, "f0_jy": 2554.95, "survey": "Gaia DR3 (I/355/gaiadr3)", "mag_col": "RPmag", "err_col": "e_RPmag"},
    {"band": "2MASS J", "wave_um": 1.235, "f0_jy": 1594.0, "survey": "2MASS (II/246/out)", "mag_col": "Jmag", "err_col": "e_Jmag"},
    {"band": "2MASS H", "wave_um": 1.662, "f0_jy": 1024.0, "survey": "2MASS (II/246/out)", "mag_col": "Hmag", "err_col": "e_Hmag"},
    {"band": "2MASS Ks", "wave_um": 2.159, "f0_jy": 666.7, "survey": "2MASS (II/246/out)", "mag_col": "Kmag", "err_col": "e_Kmag"},
    {"band": "WISE W1", "wave_um": 3.353, "f0_jy": 309.540, "survey": "AllWISE (II/328/allwise)", "mag_col": "W1mag", "err_col": "e_W1mag"},
    {"band": "WISE W2", "wave_um": 4.603, "f0_jy": 171.787, "survey": "AllWISE (II/328/allwise)", "mag_col": "W2mag", "err_col": "e_W2mag"},
    {"band": "WISE W3", "wave_um": 11.561, "f0_jy": 31.674, "survey": "AllWISE (II/328/allwise)", "mag_col": "W3mag", "err_col": "e_W3mag"},
    {"band": "WISE W4", "wave_um": 22.088, "f0_jy": 8.363, "survey": "AllWISE (II/328/allwise)", "mag_col": "W4mag", "err_col": "e_W4mag"},
)


async def query_multiband_sed_vizier(
    http: httpx.AsyncClient,
    *,
    ra_deg: float,
    dec_deg: float,
    radius_arcsec: float = 25.0,
    object_name: str = "",
) -> dict[str, Any]:
    """Extrae una SED fotométrica calibrada REAL (0.50–22.1 µm) desde VizieR CfA (Gaia DR3 + 2MASS + AllWISE).

    Nunca inventa ni interpola bandas faltantes; cada banda ausente queda explícitamente con `flux_mjy: None, masked: True`.
    """
    ra = float(ra_deg) % 360.0
    dec = max(-90.0, min(90.0, float(dec_deg)))
    rad_am = max(0.08, min(5.0, float(radius_arcsec) / 60.0))
    cache_key = f"sed:{_CACHE_SCHEMA_VERSION}:{ra:.5f}:{dec:.5f}:r={rad_am:.3f}"
    cached = _cache_get(cache_key)
    if cached:
        return cached

    t0 = time.perf_counter()

    async def _fetch_cat(source: str, cols: str) -> tuple[dict[str, Any] | None, str]:
        params = {
            "-source": source,
            "-c": f"{ra:.6f} {dec:+.6f}",
            "-c.rm": f"{rad_am:.3f}",
            "-out": cols,
            "-sort": "_r",
            "-out.max": "3",
        }
        for ep in VIZIER_ASU_ENDPOINTS:
            try:
                resp = await http.get(ep, params=params, timeout=10.0, follow_redirects=True)
                if resp.status_code == 200:
                    rows = _parse_vizier_asu_tsv(resp.text)
                    return (rows[0] if rows else None), ep
            except Exception:
                continue
        return None, ""

    (gaia_row, ep_g), (tmass_row, ep_2m), (wise_row, ep_w) = await asyncio.gather(
        _fetch_cat("I/355/gaiadr3", "Source,Gmag,e_Gmag,BPmag,e_BPmag,RPmag,e_RPmag,_r"),
        _fetch_cat("II/246/out", "2MASS,Jmag,e_Jmag,Hmag,e_Hmag,Kmag,e_Kmag,_r"),
        _fetch_cat("II/328/allwise", "AllWISE,W1mag,e_W1mag,W2mag,e_W2mag,W3mag,e_W3mag,W4mag,e_W4mag,_r"),
    )

    row_by_survey = {
        "Gaia DR3 (I/355/gaiadr3)": gaia_row,
        "2MASS (II/246/out)": tmass_row,
        "AllWISE (II/328/allwise)": wise_row,
    }

    points: list[dict[str, Any]] = []
    valid_count = 0
    for spec in _MULTIBAND_SPEC:
        row = row_by_survey.get(spec["survey"])
        mag = row.get(spec["mag_col"]) if isinstance(row, dict) else None
        err = row.get(spec["err_col"]) if isinstance(row, dict) else None
        if isinstance(mag, (int, float)) and math.isfinite(float(mag)):
            flux_mjy = float(spec["f0_jy"]) * (10.0 ** (-0.4 * float(mag))) * 1000.0
            sigma_mjy = (
                flux_mjy * 0.921034 * abs(float(err))
                if isinstance(err, (int, float)) and math.isfinite(float(err)) and float(err) > 0
                else None
            )
            snr = round(flux_mjy / sigma_mjy, 1) if (sigma_mjy and sigma_mjy > 0) else None
            valid_count += 1
            points.append({
                "band": spec["band"],
                "wave_um": spec["wave_um"],
                "mag": round(float(mag), 3),
                "mag_err": round(float(err), 3) if isinstance(err, (int, float)) else None,
                "flux": round(flux_mjy, 4),
                "flux_mjy": round(flux_mjy, 4),
                "sigma": round(sigma_mjy, 4) if sigma_mjy is not None else None,
                "sigma_mjy": round(sigma_mjy, 4) if sigma_mjy is not None else None,
                "snr": snr,
                "survey": spec["survey"],
                "masked": False,
            })
        else:
            points.append({
                "band": spec["band"],
                "wave_um": spec["wave_um"],
                "mag": None,
                "mag_err": None,
                "flux": None,
                "flux_mjy": None,
                "sigma": None,
                "sigma_mjy": None,
                "snr": None,
                "survey": spec["survey"],
                "masked": True,
            })

    elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 1)
    used_surveys = [
        name for name, r in row_by_survey.items() if isinstance(r, dict)
    ]
    out = {
        "ok": valid_count >= 2,
        "mode": "multiband_photometric_sed",
        "spectrum_kind": "Distribución Espectral de Energía (SED) fotométrica calibrada",
        "object_name": object_name or f"ICRS ({ra:.5f}, {dec:+.5f})",
        "sky": {"ra_deg": round(ra, 6), "dec_deg": round(dec, 6), "hms_dms": format_icrs_hms_dms(ra, dec)},
        "search_radius_arcsec": round(rad_am * 60.0, 1),
        "bunit": "mJy",
        "valid_channels": valid_count,
        "total_channels": len(points),
        "missing_channels": len(points) - valid_count,
        "surveys_matched": used_surveys,
        "spectrum": points,
        "sed_caveat": (
            "Esta gráfica corresponde a una Distribución Espectral de Energía (SED) fotométrica de banda ancha "
            "(Gaia DR3 + 2MASS + AllWISE convertida a densidad de flujo en mJy con puntos cero Vega oficiales); "
            "no es un espectro continuo de alta resolución ni sustituye espectrometría SPHEREx/JWST."
        ),
        "elapsed_ms": elapsed_ms,
        "provenance": _make_provenance(
            object_name=object_name or f"ICRS ({ra:.5f}, {dec:+.5f})",
            mission="VizieR CfA (Gaia DR3 + 2MASS + AllWISE)",
            dataset="I/355/gaiadr3 + II/246/out + II/328/allwise",
            ra_deg=ra,
            dec_deg=dec,
            source_url=ep_g or ep_2m or ep_w or VIZIER_ASU_ENDPOINTS[0],
            data_category="observational_multiband_sed",
        ),
    }
    if not out["ok"]:
        out["error"] = (
            f"No se encontraron al menos 2 bandas fotométricas calibradas (Gaia/2MASS/AllWISE) dentro de {rad_am * 60.0:.0f}″ "
            f"de AR {ra:.5f}°, Dec {dec:+.5f}°; no se fabrica ningún espectro sintético."
        )
    else:
        _cache_put(cache_key, out)
    record("astro", "multiband_sed", elapsed_ms, "ok" if out["ok"] else "empty", f"bands={valid_count}/10")
    return out
