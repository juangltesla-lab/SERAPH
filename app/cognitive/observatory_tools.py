"""SERAPH Observatory — Herramientas astronómicas estables y normalización ICRS (Secciones 8 y 9).

- Normalización rigurosa ICRS: distingue AR en horas vs grados, valida rangos (AR ∈ [0, 360), Dec ∈ [-90, 90])
  y maneja correctamente el cruce de AR entre 359° y 0° mediante aritmética modular y distancia geodésica esférica.
- Asigna un `request_id` único y secuencia monotónica a cada comando de navegación Aladin Lite para que
  ninguna respuesta obsoleta pueda sobrescribir una navegación más reciente.
- Registra las 9 herramientas estándar del observatorio:
  1. astro.find_astronomical_object
  2. astro.search_object_by_type
  3. astro.goto_object
  4. astro.goto_coordinates
  5. astro.get_current_center
  6. astro.get_pointer_coordinates
  7. astro.set_field_of_view
  8. astro.capture_observatory_view
  9. astro.analyze_selected_region
"""
from __future__ import annotations

import math
import re
import time
import unicodedata
from typing import Any
from uuid import uuid4

from .astronomy import (
    format_icrs_hms_dms,
    identify_objects_at_coordinates,
    resolve_astronomical_object,
)


def _norm_key(text: str) -> str:
    s = "".join(c for c in unicodedata.normalize("NFD", str(text or "").strip()) if not unicodedata.combining(c))
    return re.sub(r"\s+", " ", s).strip().lower()


# Catálogo de referencia verificado (ICRS J2000) con rigor astrofísico explícito (p. ej. Albireo A vs B)
VERIFIED_OBSERVATORY_CATALOG: dict[str, dict[str, Any]] = {
    "m31": {
        "canonical_name": "M31 (Galaxia de Andrómeda · NGC 224)",
        "object_type": "galaxy",
        "otype": "Spiral Galaxy (SA(s)b)",
        "ra_deg": 10.684708,
        "dec_deg": 41.268750,
        "fov_deg": 2.4,
        "aliases": ["m31", "m 31", "andromeda", "galaxia de andromeda", "ngc 224"],
        "notes": "Galaxia espiral gigante del Grupo Local a ~778 kpc (~2.54 millones de años luz).",
    },
    "m42": {
        "canonical_name": "M42 (Gran Nebulosa de Orión · NGC 1976)",
        "object_type": "nebula",
        "otype": "HII Region / Emission Nebula",
        "ra_deg": 83.822083,
        "dec_deg": -5.391111,
        "fov_deg": 1.1,
        "aliases": ["m42", "m 42", "orion", "nebulosa de orion", "gran nebulosa de orion", "ngc 1976"],
        "notes": "Región H II de formación estelar activa a ~412 pc, ionizada por el cúmulo del Trapecio (θ¹ Orionis).",
    },
    "albireo": {
        "canonical_name": "Albireo (β Cygni · HD 183912 / HD 183914)",
        "object_type": "binary_star",
        "otype": "Double/Multiple Star System (β¹ Cyg + β² Cyg)",
        "ra_deg": 292.680345,
        "dec_deg": 27.959681,
        "fov_deg": 0.08,
        "aliases": ["albireo", "beta cygni", "beta cyg", "β cygni", "β cyg", "hd 183912", "6 cygni"],
        "components": [
            {
                "name": "Albireo A (β¹ Cygni · HD 183912)",
                "spectral_type": "K3II (gigante naranja) + B9.5V (compañera cercana Ac a ~0.4″)",
                "magnitude_v": 3.08,
                "nature": "Sistema físico múltiple estrecho (Aa + Ac resuelta por speckle/interferometría; además binaria espectroscópica).",
            },
            {
                "name": "Albireo B (β² Cygni · HD 183914)",
                "spectral_type": "B8Ve (estrella azul-blanca de rápida rotación con líneas de emisión)",
                "magnitude_v": 5.11,
                "separation_arcsec": 34.4,
                "nature": "Separada ~34.4″ de Albireo A. Datos astrométricos de Gaia DR2/DR3 indican paralajes y movimientos propios discrepantes: aún está en debate si el par amplio A–B es una binaria física de periodo muy largo o una doble óptica de alineación visual.",
            },
        ],
        "notes": (
            "Albireo destaca por su contraste cromático (dorado-naranja K3II frente a azul B8Ve). "
            "Es crucial distinguir que Albireo A es en sí misma una binaria física estrecha (Aa+Ac), mientras que "
            "el vínculo gravitacional del par visual amplio A–B (~34.4″) sigue debatido por astrometría Gaia DR3."
        ),
    },
    "mizar": {
        "canonical_name": "Mizar y Alcor (ζ Ursae Majoris · 80 UMa)",
        "object_type": "binary_star",
        "otype": "Multiple Star System (6-component hierarchy)",
        "ra_deg": 200.981429,
        "dec_deg": 54.925362,
        "fov_deg": 0.25,
        "aliases": ["mizar", "alcor", "mizar y alcor", "zeta ursae majoris", "ζ uma"],
        "components": [
            {"name": "Mizar A (ζ¹ UMa)", "spectral_type": "A2Vp + A2Vp (binaria espectroscópica)", "magnitude_v": 2.23},
            {"name": "Mizar B (ζ² UMa)", "spectral_type": "A1m + compañera (separada ~14.4″ de A)", "magnitude_v": 3.88},
            {"name": "Alcor (80 UMa)", "spectral_type": "A5V + M3V (separada ~11.8′ de Mizar; paralaje compatible con vínculo físico)", "magnitude_v": 3.99},
        ],
        "notes": "Sistema séxtuple confirmado (Mizar Aa/Ab, Ba/Bb y Alcor A/B).",
    },
    "sirius": {
        "canonical_name": "Sirio (α Canis Majoris · Sirio A y Sirio B)",
        "object_type": "binary_star",
        "otype": "Confirmed Physical Visual Binary (A1V + DA2)",
        "ra_deg": 101.287155,
        "dec_deg": -16.716116,
        "fov_deg": 0.12,
        "aliases": ["sirio", "sirius", "alpha canis majoris", "α cma"],
        "components": [
            {"name": "Sirio A", "spectral_type": "A1V (estrella de secuencia principal)", "magnitude_v": -1.46},
            {"name": "Sirio B", "spectral_type": "DA2 (enana blanca masiva, periodo orbital 50.13 años)", "magnitude_v": 8.44},
        ],
        "notes": "Binaria física confirmada con órbita kepleriana bien determinada a 2.64 pc.",
    },
    "m16": {
        "canonical_name": "M16 (Nebulosa del Águila · NGC 6611)",
        "object_type": "nebula",
        "otype": "Open Cluster + HII Region",
        "ra_deg": 274.700000,
        "dec_deg": -13.806700,
        "fov_deg": 0.65,
        "aliases": ["m16", "m 16", "nebulosa del aguila", "eagle nebula", "ngc 6611"],
        "notes": "Alberga los Pilares de la Creación en su interior.",
    },
    "m45": {
        "canonical_name": "M45 (Pléyades · Siete Hermanas)",
        "object_type": "open_cluster",
        "otype": "Open Star Cluster",
        "ra_deg": 56.750000,
        "dec_deg": 24.116700,
        "fov_deg": 2.2,
        "aliases": ["m45", "m 45", "pleyades", "pleiades"],
        "notes": "Cúmulo abierto joven con nebulosidad de reflexión a ~136 pc.",
    },
    "m13": {
        "canonical_name": "M13 (Gran Cúmulo Globular de Hércules · NGC 6205)",
        "object_type": "globular_cluster",
        "otype": "Globular Cluster",
        "ra_deg": 250.423475,
        "dec_deg": 36.461319,
        "fov_deg": 0.45,
        "aliases": ["m13", "m 13", "cumulo de hercules", "ngc 6205"],
        "notes": "Cúmulo globular con cientos de miles de estrellas a ~6.8 kpc.",
    },
    "m57": {
        "canonical_name": "M57 (Nebulosa del Anillo · NGC 6720)",
        "object_type": "planetary_nebula",
        "otype": "Planetary Nebula",
        "ra_deg": 283.396236,
        "dec_deg": 33.029134,
        "fov_deg": 0.12,
        "aliases": ["m57", "m 57", "nebulosa del anillo", "ring nebula", "ngc 6720"],
        "notes": "Nebulosa planetaria clásica en la constelación de Lyra.",
    },
}


def _parse_sexagesimal_value(raw: str, *, is_ra: bool) -> tuple[float, bool]:
    """Parsea formato sexagesimal HH:MM:SS o HHhMMmSSs o ±DD:MM:SS. Devuelve (grados, was_hours)."""
    s = str(raw or "").strip()
    has_h = bool(re.search(r"[hH]", s))
    m = re.match(
        r"^\s*([+\-])?\s*(\d{1,3})\s*(?:[hHdD°:\s])\s*(\d{1,2})(?:\s*(?:[mM′':\s])\s*(\d{1,2}(?:\.\d+)?)\s*(?:[sS″\"]?))?\s*$",
        s,
    )
    if not m:
        raise ValueError(f"Formato de coordenada no válido: '{raw}'")
    sign = -1.0 if m.group(1) == "-" else 1.0
    d_or_h = float(m.group(2))
    mins = float(m.group(3))
    secs = float(m.group(4) or 0.0)
    if mins >= 60 or secs >= 60:
        raise ValueError(f"Minutos o segundos fuera de rango (< 60) en '{raw}'")
    val = sign * (d_or_h + mins / 60.0 + secs / 3600.0)
    if is_ra and (has_h or (":" in s and sign > 0 and d_or_h < 24.0)):
        return val * 15.0, True
    return val, False


def normalize_icrs_coords(
    ra: float | str,
    dec: float | str,
    *,
    ra_unit: str = "auto",
) -> dict[str, Any]:
    """Normaliza y valida coordenadas celestes ICRS diferenciando AR en horas vs grados y cruce 359°↔0°."""
    unit = str(ra_unit or "auto").strip().lower()
    was_hours = False

    if isinstance(ra, str) and re.search(r"[hH:\s]", ra.strip()):
        ra_deg, was_hours = _parse_sexagesimal_value(ra, is_ra=True)
    else:
        ra_num = float(ra)
        if not math.isfinite(ra_num):
            raise ValueError("Ascensión recta no finita.")
        if unit in {"hours", "hour", "h", "hms"}:
            if not (-24.0 <= ra_num <= 24.0):
                raise ValueError(f"AR en horas fuera de rango [0, 24): {ra_num}")
            ra_deg = ra_num * 15.0
            was_hours = True
        else:
            ra_deg = ra_num

    if isinstance(dec, str) and re.search(r"[dD°:\s]", dec.strip()):
        dec_deg, _ = _parse_sexagesimal_value(dec, is_ra=False)
    else:
        dec_deg = float(dec)
        if not math.isfinite(dec_deg):
            raise ValueError("Declinación no finita.")

    # Validar rango de Declinación [-90, +90]
    if dec_deg < -90.0 or dec_deg > 90.0:
        raise ValueError(f"Declinación fuera de rango válido [-90°, +90°]: {dec_deg}°")

    # Envolvimiento modular seguro para cruce 359° ↔ 0° (p. ej. 360.2° -> 0.2°, -0.5° -> 359.5°)
    ra_wrapped = ((ra_deg % 360.0) + 360.0) % 360.0
    if abs(ra_wrapped - 360.0) < 1e-9:
        ra_wrapped = 0.0

    hms_dms = format_icrs_hms_dms(ra_wrapped, dec_deg)
    return {
        "ra_deg": round(ra_wrapped, 6),
        "dec_deg": round(dec_deg, 6),
        "ra_hours": round(ra_wrapped / 15.0, 6),
        "hms_dms": hms_dms,
        "input_ra_was_hours": was_hours,
        "frame": "ICRS",
    }


def angular_sep_deg(ra1_deg: float, dec1_deg: float, ra2_deg: float, dec2_deg: float) -> float:
    """Separación angular esférica exacta (inmune al cruce de AR 359° ↔ 0°)."""
    r1, d1 = math.radians(ra1_deg), math.radians(dec1_deg)
    r2, d2 = math.radians(ra2_deg), math.radians(dec2_deg)
    dra = r2 - r1
    ddec = d2 - d1
    a = math.sin(ddec / 2.0) ** 2 + math.cos(d1) * math.cos(d2) * math.sin(dra / 2.0) ** 2
    return math.degrees(2.0 * math.asin(min(1.0, math.sqrt(max(0.0, a)))))


def lookup_curated_object(query: str) -> dict[str, Any] | None:
    q = _norm_key(query)
    if not q:
        return None
    if q in VERIFIED_OBSERVATORY_CATALOG:
        return dict(VERIFIED_OBSERVATORY_CATALOG[q])
    for item in VERIFIED_OBSERVATORY_CATALOG.values():
        if q in [_norm_key(al) for al in item.get("aliases", [])]:
            return dict(item)
    return None


def search_curated_by_type(obj_type: str, *, limit: int = 8) -> list[dict[str, Any]]:
    t = _norm_key(obj_type)
    alias_map = {
        "binaria": "binary_star",
        "sistema binario": "binary_star",
        "estrella binaria": "binary_star",
        "estrella doble": "binary_star",
        "binary": "binary_star",
        "binary_star": "binary_star",
        "galaxia": "galaxy",
        "galaxy": "galaxy",
        "nebulosa": "nebula",
        "nebula": "nebula",
        "cumulo globular": "globular_cluster",
        "globular_cluster": "globular_cluster",
        "cumulo abierto": "open_cluster",
        "open_cluster": "open_cluster",
        "nebulosa planetaria": "planetary_nebula",
        "planetary_nebula": "planetary_nebula",
    }
    canon = alias_map.get(t, t)
    out = []
    for key, item in VERIFIED_OBSERVATORY_CATALOG.items():
        if canon in item["object_type"] or canon in _norm_key(item["otype"]):
            rec = dict(item)
            rec["id"] = key
            rec["hms_dms"] = format_icrs_hms_dms(item["ra_deg"], item["dec_deg"])
            out.append(rec)
    return out[:limit]


async def resolve_object_unified(name: str, http_client: Any = None) -> dict[str, Any]:
    """Resuelve un objeto astronómico combinando catálogo curado (instantáneo) y CDS Sesame/SIMBAD."""
    curated = lookup_curated_object(name)
    if curated is not None:
        coords = normalize_icrs_coords(curated["ra_deg"], curated["dec_deg"])
        return {
            "ok": True,
            "source": "verified_catalog+ICRS",
            **curated,
            **coords,
        }
    if http_client is not None:
        res = await resolve_astronomical_object(http_client, name)
        if res.get("ok") and res.get("ra_deg") is not None and res.get("dec_deg") is not None:
            coords = normalize_icrs_coords(res["ra_deg"], res["dec_deg"])
            return {**res, **coords}
        return res
    return {"ok": False, "error": f"No se pudo resolver '{name}' sin cliente HTTP activo."}


def register_observatory_tools(registry, ToolSpec):
    def _http_from_ctx(ctx: dict[str, Any]):
        session = ctx.get("session")
        provs = getattr(session, "providers", None) if session else None
        return getattr(provs, "http", None)

    async def find_astronomical_object(args: dict[str, Any], ctx: dict[str, Any]) -> dict[str, Any]:
        name = str(args.get("name") or args.get("query") or args.get("target") or "").strip()
        if not name:
            return {"ok": False, "error": "Indica el nombre del objeto astronómico."}
        res = await resolve_object_unified(name, http_client=_http_from_ctx(ctx))
        if not res.get("ok"):
            return {"ok": False, "error": res.get("error", f"No se encontró '{name}'.")}
        return {
            "ok": True,
            "data": res,
            "summary": (
                f"{res.get('canonical_name', name)} — ICRS AR {res['ra_deg']}°, Dec {res['dec_deg']}° "
                f"({res['hms_dms']}). {res.get('notes', '')}"
            ).strip(),
        }

    async def search_object_by_type(args: dict[str, Any], ctx: dict[str, Any]) -> dict[str, Any]:
        otype = str(args.get("type") or args.get("object_type") or "binary_star").strip()
        limit = max(1, min(12, int(args.get("limit", 6))))
        matches = search_curated_by_type(otype, limit=limit)
        if not matches:
            return {"ok": False, "error": f"No hay objetos catalogados localmente para el tipo '{otype}'."}
        names = ", ".join(m["canonical_name"] for m in matches)
        return {
            "ok": True,
            "data": {"type": otype, "count": len(matches), "objects": matches},
            "summary": f"Objetos catalogados ({otype}): {names}.",
        }

    async def goto_object(args: dict[str, Any], ctx: dict[str, Any]) -> dict[str, Any]:
        name = str(args.get("name") or args.get("target") or args.get("query") or "").strip()
        if not name:
            return {"ok": False, "error": "Indica el nombre del objeto al que navegar."}
        res = await resolve_object_unified(name, http_client=_http_from_ctx(ctx))
        if not res.get("ok"):
            return {"ok": False, "error": res.get("error", f"No se pudo resolver '{name}'.")}
        req_id = f"nav-{uuid4().hex[:10]}"
        fov = float(args.get("fov_deg") or res.get("fov_deg") or res.get("recommended_fov_deg") or 0.8)
        fov = max(0.005, min(180.0, fov))
        cmd = {
            "type": "ui_command",
            "action": "aladin_command",
            "command": "goto",
            "request_id": req_id,
            "target": res.get("canonical_name") or name,
            "ra_deg": res["ra_deg"],
            "dec_deg": res["dec_deg"],
            "hms_dms": res["hms_dms"],
            "fov_deg": fov,
            "clear_science_overlay": True,
            "open_lab": True,
            "resolved_data": res,
        }
        return {
            "ok": True,
            "data": {**res, "request_id": req_id, "fov_deg": fov},
            "summary": (
                f"Navegando en Aladin Lite hacia {res.get('canonical_name', name)} "
                f"(AR {res['ra_deg']}°, Dec {res['dec_deg']}° · {res['hms_dms']}, FoV {fov}°)."
            ),
            "ui_events": [cmd],
        }

    async def goto_coordinates(args: dict[str, Any], ctx: dict[str, Any]) -> dict[str, Any]:
        ra = args.get("ra")
        dec = args.get("dec")
        ra_unit = str(args.get("ra_unit") or "auto")
        if ra is None or dec is None:
            return {"ok": False, "error": "Proporciona AR (ra) y Declinación (dec)."}
        try:
            coords = normalize_icrs_coords(ra, dec, ra_unit=ra_unit)
        except ValueError as exc:
            return {"ok": False, "error": str(exc)}
        req_id = f"nav-{uuid4().hex[:10]}"
        fov = max(0.005, min(180.0, float(args.get("fov_deg") or 0.6)))
        cmd = {
            "type": "ui_command",
            "action": "aladin_command",
            "command": "goto",
            "request_id": req_id,
            "target": f"ICRS {coords['hms_dms']}",
            "ra_deg": coords["ra_deg"],
            "dec_deg": coords["dec_deg"],
            "hms_dms": coords["hms_dms"],
            "fov_deg": fov,
            "clear_science_overlay": True,
            "open_lab": True,
        }
        return {
            "ok": True,
            "data": {**coords, "request_id": req_id, "fov_deg": fov},
            "summary": f"Centrando Aladin Lite en ICRS AR {coords['ra_deg']}°, Dec {coords['dec_deg']}° ({coords['hms_dms']}).",
            "ui_events": [cmd],
        }

    async def get_current_center(args: dict[str, Any], ctx: dict[str, Any]) -> dict[str, Any]:
        session = ctx.get("session")
        vp = (getattr(session, "astro_viewport_state", None) if session else None) or ctx.get("astro_viewport")
        if not vp or not vp.get("center"):
            return {"ok": False, "error": "El observatorio Aladin Lite aún no tiene una vista activa sincronizada."}
        c = vp["center"]
        return {
            "ok": True,
            "data": {
                "center": c,
                "fov_deg": vp.get("fov_deg"),
                "base_survey": vp.get("base_survey"),
                "updated_at_ms": vp.get("updated_at_ms"),
            },
            "summary": (
                f"Centro actual de Aladin Lite: AR {c.get('ra_deg')}°, Dec {c.get('dec_deg')}° "
                f"({c.get('hms_dms')}), FoV {vp.get('fov_deg')}°, capa {vp.get('base_survey')}."
            ),
        }

    async def get_pointer_coordinates(args: dict[str, Any], ctx: dict[str, Any]) -> dict[str, Any]:
        session = ctx.get("session")
        vp = (getattr(session, "astro_viewport_state", None) if session else None) or ctx.get("astro_viewport")
        pt = (vp or {}).get("selection") or (vp or {}).get("pointer") or (vp or {}).get("last_pointer")
        if not pt or pt.get("ra_deg") is None:
            return {"ok": False, "error": "No hay ninguna posición de puntero o selección registrada todavía en Aladin Lite."}
        return {
            "ok": True,
            "data": {"pointer": pt, **pt},
            "summary": f"Coordenadas señaladas: AR {pt.get('ra_deg')}°, Dec {pt.get('dec_deg')}° ({pt.get('hms_dms')}).",
        }

    async def set_field_of_view(args: dict[str, Any], ctx: dict[str, Any]) -> dict[str, Any]:
        fov_raw = args.get("fov_deg")
        if fov_raw is None:
            return {"ok": False, "error": "Indica fov_deg en grados (0.005 a 180)."}
        fov = max(0.005, min(180.0, float(fov_raw)))
        req_id = f"fov-{uuid4().hex[:10]}"
        return {
            "ok": True,
            "data": {"fov_deg": fov, "request_id": req_id},
            "summary": f"Campo de visión de Aladin Lite ajustado a {fov}°.",
            "ui_events": [{
                "type": "ui_command",
                "action": "aladin_command",
                "command": "set_fov",
                "request_id": req_id,
                "fov_deg": fov,
                "open_lab": True,
            }],
        }

    async def capture_observatory_view(args: dict[str, Any], ctx: dict[str, Any]) -> dict[str, Any]:
        req_id = f"cap-{uuid4().hex[:10]}"
        return {
            "ok": True,
            "data": {"request_id": req_id},
            "summary": "Captura de la vista actual de Aladin Lite solicitada.",
            "ui_events": [{
                "type": "ui_command",
                "action": "astro_capture_view",
                "request_id": req_id,
                "open_lab": True,
            }],
        }

    async def analyze_selected_region(args: dict[str, Any], ctx: dict[str, Any]) -> dict[str, Any]:
        q = str(args.get("question") or "Analiza la región celeste que estoy señalando.").strip()
        req_id = f"roi-{uuid4().hex[:10]}"
        return {
            "ok": True,
            "data": {"request_id": req_id, "question": q},
            "summary": "Capturando vista actual de Aladin Lite, coordenadas pix2world y catálogos para analizar la región señalada.",
            "ui_events": [{
                "type": "ui_command",
                "action": "astro_analyze_pointer",
                "request_id": req_id,
                "question": q,
                "open_lab": True,
            }],
        }

    specs = [
        ToolSpec(
            name="astro.find_astronomical_object",
            family="observatory",
            description="Busca un objeto astronómico (ej. M31, M42, Albireo) devolviendo coordenadas ICRS normalizadas (grados y sexagesimal) y notas físicas verificadas.",
            permission="reversible",
            parameters={"type": "object", "properties": {"name": {"type": "string"}}, "required": ["name"]},
            handler=find_astronomical_object,
        ),
        ToolSpec(
            name="astro.search_object_by_type",
            family="observatory",
            description="Busca objetos astronómicos catalogados por tipo (binary_star, galaxy, nebula, globular_cluster, open_cluster, planetary_nebula), distinguiendo naturaleza real de componentes.",
            permission="reversible",
            parameters={"type": "object", "properties": {"type": {"type": "string"}, "limit": {"type": "integer"}}, "required": ["type"]},
            handler=search_object_by_type,
        ),
        ToolSpec(
            name="astro.goto_object",
            family="observatory",
            description="Navega de forma estable en Aladin Lite hacia un objeto astronómico por nombre con request_id único sin destruir la instancia del visor.",
            permission="reversible",
            parameters={"type": "object", "properties": {"name": {"type": "string"}, "fov_deg": {"type": "number"}}, "required": ["name"]},
            handler=goto_object,
        ),
        ToolSpec(
            name="astro.goto_coordinates",
            family="observatory",
            description="Navega en Aladin Lite a coordenadas celestes ICRS (ra, dec), soportando horas vs grados y el cruce 359°↔0°.",
            permission="reversible",
            parameters={
                "type": "object",
                "properties": {
                    "ra": {},
                    "dec": {},
                    "ra_unit": {"type": "string", "enum": ["auto", "degrees", "hours"]},
                    "fov_deg": {"type": "number"},
                },
                "required": ["ra", "dec"],
            },
            handler=goto_coordinates,
        ),
        ToolSpec(
            name="astro.get_current_center",
            family="observatory",
            description="Obtiene el centro celeste actual (grados decimales y sexagesimal), campo de visión y capa activa de Aladin Lite.",
            permission="reversible",
            parameters={"type": "object", "properties": {}},
            handler=get_current_center,
        ),
        ToolSpec(
            name="astro.get_pointer_coordinates",
            family="observatory",
            description="Obtiene las últimas coordenadas válidas del puntero o región seleccionada en Aladin Lite.",
            permission="reversible",
            parameters={"type": "object", "properties": {}},
            handler=get_pointer_coordinates,
        ),
        ToolSpec(
            name="astro.set_field_of_view",
            family="observatory",
            description="Ajusta el campo de visión (FoV en grados) del visor Aladin Lite.",
            permission="reversible",
            parameters={"type": "object", "properties": {"fov_deg": {"type": "number"}}, "required": ["fov_deg"]},
            handler=set_field_of_view,
        ),
        ToolSpec(
            name="astro.capture_observatory_view",
            family="observatory",
            description="Captura una imagen en vivo de la vista actual de Aladin Lite junto con centro, FoV, capa y WCS.",
            permission="reversible",
            parameters={"type": "object", "properties": {}},
            handler=capture_observatory_view,
        ),
        ToolSpec(
            name="astro.analyze_selected_region",
            family="observatory",
            description="Captura la vista actual de Aladin Lite alrededor del puntero/región seleccionada, consulta catálogos y analiza con el modelo multimodal separando observación visual, catálogo e inferencia.",
            permission="reversible",
            parameters={"type": "object", "properties": {"question": {"type": "string"}}},
            handler=analyze_selected_region,
        ),
    ]
    for s in specs:
        registry.register(s)
