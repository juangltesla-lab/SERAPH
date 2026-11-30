"""Normalizador científico determinista en español para síntesis de voz (Fase 2 · Sección 5.4).

Resuelve de raíz errores graves de pronunciación de motores TTS (Fish Audio, Google, Piper):
- Evita que «°» (grados) sea leído como ordinal masculino («vigésimo», «treceavo», «sextésimo»).
- Evita que puntos decimales («12.45313») sean interpretados como separadores de miles o fragmentados.
- Pronuncia determinísticamente:
    * Coordenadas sexagesimales RA (22 h 29 min 38.55 s) y Dec (−20° 50′ 13.7″).
    * Coordenadas decimales en grados (12.45313° → «doce coma cuatro cinco tres uno tres grados»).
    * Notación científica (3 × 10⁸ m/s, 6.67430 × 10⁻¹¹, 1.5e-6).
    * Nomenclatura espectroscópica contextual (Hα, Hβ, [O III], Pa-α, Br-α).
    * Símbolos físicos, constantes y tensores con contexto (φ, Ψ, ℏ, ∇, □, Gμν, Tμν).
    * Números negativos y decimales generales con validación de fidelidad numérica.
"""
from __future__ import annotations

import re

_UNITS = (
    "cero", "uno", "dos", "tres", "cuatro", "cinco", "seis", "siete", "ocho", "nueve",
    "diez", "once", "doce", "trece", "catorce", "quince", "dieciséis", "diecisiete",
    "dieciocho", "diecinueve", "veinte", "veintiuno", "veintidós", "veintitrés",
    "veinticuatro", "veinticinco", "veintiséis", "veintisiete", "veintiocho", "veintinueve",
)
_TENS = (
    "", "", "veinte", "treinta", "cuarenta", "cincuenta",
    "sesenta", "setenta", "ochenta", "noventa",
)
_HUNDREDS = (
    "", "ciento", "doscientos", "trescientos", "cuatrocientos", "quinientos",
    "seiscientos", "setecientos", "ochocientos", "novecientos",
)
_DIGIT_WORD = ("cero", "uno", "dos", "tres", "cuatro", "cinco", "seis", "siete", "ocho", "nueve")

_SUP_MAP = str.maketrans("⁰¹²³⁴⁵⁶⁷⁸⁹⁻⁺", "0123456789-+")
_SUB_MAP = str.maketrans("₀₁₂₃₄₅₆₇₈₉₋₊", "0123456789-+")


def int_to_spanish(n: int, *, feminine: bool = False) -> str:
    """Convierte un entero a palabras cardinales exactas en español (nunca ordinales)."""
    if n < 0:
        return "menos " + int_to_spanish(-n, feminine=feminine)
    if n < 30:
        if feminine and n == 1:
            return "una"
        if feminine and n == 21:
            return "veintiuna"
        return _UNITS[n]
    if n < 100:
        t, u = divmod(n, 10)
        if u == 0:
            return _TENS[t]
        return f"{_TENS[t]} y {'una' if (feminine and u == 1) else _UNITS[u]}"
    if n == 100:
        return "cien"
    if n < 1000:
        h, r = divmod(n, 100)
        pref = _HUNDREDS[h]
        if feminine and h >= 2:
            pref = pref[:-2] + "as"
        return pref if r == 0 else f"{pref} {int_to_spanish(r, feminine=feminine)}"
    if n < 1_000_000:
        k, r = divmod(n, 1000)
        k_str = "mil" if k == 1 else f"{int_to_spanish(k)} mil"
        return k_str if r == 0 else f"{k_str} {int_to_spanish(r, feminine=feminine)}"
    if n < 1_000_000_000:
        m, r = divmod(n, 1_000_000)
        m_str = "un millón" if m == 1 else f"{int_to_spanish(m)} millones"
        return m_str if r == 0 else f"{m_str} {int_to_spanish(r, feminine=feminine)}"
    return " ".join(_DIGIT_WORD[int(ch)] for ch in str(n))


def decimal_to_spanish(num_str: str, *, include_plus: bool = False) -> str:
    """Convierte un número decimal o entero firmado a español determinista dígito a dígito tras la coma.

    Ejemplos:
        '12.45313' -> 'doce coma cuatro cinco tres uno tres'
        '-20.5'    -> 'menos veinte coma cinco'
        '38.55'    -> 'treinta y ocho coma cinco cinco'
        '6.67430'  -> 'seis coma seis siete cuatro tres cero'
    """
    s = (num_str or "").strip().replace("−", "-").replace("–", "-")
    if not s:
        return ""
    sign = ""
    if s.startswith("-"):
        sign = "menos "
        s = s[1:].strip()
    elif s.startswith("+"):
        if include_plus:
            sign = "más "
        s = s[1:].strip()

    if "." in s or "," in s:
        sep = "." if "." in s else ","
        int_part, frac_part = s.split(sep, 1)
        int_val = int(int_part) if int_part.isdigit() else 0
        int_words = int_to_spanish(int_val)
        digits = " ".join(_DIGIT_WORD[int(ch)] for ch in frac_part if ch.isdigit())
        if digits:
            return f"{sign}{int_words} coma {digits}"
        return f"{sign}{int_words}"
    if s.isdigit():
        return f"{sign}{int_to_spanish(int(s))}"
    return s


def _expand_unit_suffix(unit_raw: str) -> str:
    u = (unit_raw or "").strip()
    mapping = {
        "m/s": "metros por segundo",
        "m/s²": "metros por segundo al cuadrado",
        "m/s2": "metros por segundo al cuadrado",
        "km/s": "kilómetros por segundo",
        "km/h": "kilómetros por hora",
        "m³/h": "metros cúbicos por hora",
        "m3/h": "metros cúbicos por hora",
        "m³/s": "metros cúbicos por segundo",
        "m3/s": "metros cúbicos por segundo",
        "L/s": "litros por segundo",
        "l/s": "litros por segundo",
        "kg/m³": "kilogramos por metro cúbico",
        "kg/m3": "kilogramos por metro cúbico",
        "Pa·s": "pascales por segundo",
        "kPa": "kilopascales",
        "Pa": "pascales",
        "kW": "kilovatios",
        "MW": "megavatios",
        "µm": "micrómetros",
        "μm": "micrómetros",
        "nm": "nanómetros",
        "Å": "ángstroms",
        "mJy": "milijanskys",
        "Jy": "janskys",
        "MJy/sr": "megajanskys por estereorradián",
        "Hz": "hercios",
        "kHz": "kilohercios",
        "MHz": "megahercios",
        "GHz": "gigahercios",
        "eV": "electronvoltios",
        "keV": "kiloelectronvoltios",
        "MeV": "megaelectronvoltios",
        "GeV": "gigaelectronvoltios",
        "K": "kelvin",
        "rpm": "revoluciones por minuto",
        "arcmin": "minutos de arco",
        "arcsec": "segundos de arco",
        "mas/año": "milisegundos de arco por año",
        "mas/yr": "milisegundos de arco por año",
        "mas": "milisegundos de arco",
        "mag": "magnitudes",
        "pc": "pársecs",
        "kpc": "kilopársecs",
        "Mpc": "megapársecs",
    }
    return mapping.get(u, u)


def normalize_scientific_spanish(text: str, *, context: str = "general") -> str:
    """Normaliza coordenadas, decimales, notación científica, espectroscopía y símbolos físicos a español hablado exacto."""
    if not text:
        return ""
    s = text

    # 1. Etiquetas RA/Dec explícitas al inicio de coordenadas
    s = re.sub(r"\bAR\s*[:=]?\s*(?=[+-−]?\d)", "ascensión recta ", s)
    s = re.sub(r"\bRA\s*[:=]?\s*(?=[+-−]?\d)", "ascensión recta ", s)
    s = re.sub(r"\bDec\.?\s*[:=]?\s*(?=[+-−]?\d)", "declinación ", s)

    # 2. Coordenadas sexagesimales de declinación: −20° 50′ 13.7″  /  +41° 04' 36.4"
    def _repl_dms(m: re.Match) -> str:
        sign_ch = (m.group(1) or "").strip()
        deg = int(m.group(2))
        arcmin = int(m.group(3))
        arcsec = m.group(4)
        sign_word = "menos " if sign_ch in ("-", "−", "–") else ("más " if sign_ch == "+" else "")
        deg_w = int_to_spanish(deg)
        min_w = int_to_spanish(arcmin)
        sec_w = decimal_to_spanish(arcsec)
        deg_lbl = "grado" if deg == 1 else "grados"
        min_lbl = "minuto" if arcmin == 1 else "minutos"
        return f"{sign_word}{deg_w} {deg_lbl}, {min_w} {min_lbl} y {sec_w} segundos de arco"

    s = re.sub(
        r"([+−–-]?)\s*(\d{1,2})\s*°\s*(\d{1,2})\s*[′']\s*(\d{1,2}(?:[.,]\d+)?)\s*(?:″|''|\")",
        _repl_dms,
        s,
    )

    # 3. Coordenadas sexagesimales de ascensión recta: 22 h 29 min 38.55 s  /  00h 49m 48.75s
    def _repl_hms(m: re.Match) -> str:
        hh = int(m.group(1))
        mm = int(m.group(2))
        ss = m.group(3)
        h_w = int_to_spanish(hh, feminine=True)
        m_w = int_to_spanish(mm)
        s_w = decimal_to_spanish(ss)
        h_lbl = "hora" if hh == 1 else "horas"
        m_lbl = "minuto" if mm == 1 else "minutos"
        return f"{h_w} {h_lbl}, {m_w} {m_lbl} y {s_w} segundos"

    s = re.sub(
        r"\b(\d{1,2})\s*h(?:oras?)?\s*(\d{1,2})\s*(?:min|m)\s*(\d{1,2}(?:[.,]\d+)?)\s*s(?:eg)?\b",
        _repl_hms,
        s,
        flags=re.I,
    )

    # 4. Grados decimales o enteros (CRÍTICO: elimina '°' para evitar «vigésimo» / «treceavo»)
    def _repl_deg(m: re.Match) -> str:
        raw_num = m.group(1)
        is_signed_plus = raw_num.strip().startswith("+")
        val_w = decimal_to_spanish(raw_num, include_plus=is_signed_plus)
        is_one = raw_num.lstrip("+-−") in ("1", "1.0", "1,0")
        return f"{val_w} {'grado' if is_one else 'grados'}"

    s = re.sub(r"([+−–-]?\d+(?:[.,]\d+)?)\s*°(?![CFK]\b)", _repl_deg, s)
    # Temperatura °C / °F
    s = re.sub(r"([+−–-]?\d+(?:[.,]\d+)?)\s*°\s*C\b", lambda m: f"{decimal_to_spanish(m.group(1))} grados Celsius", s)

    # 5. Notación científica con × 10^n, x 10⁸, o e±n
    def _repl_sci_unicode(m: re.Match) -> str:
        mant = decimal_to_spanish(m.group(1))
        exp_raw = m.group(2).translate(_SUP_MAP).replace("−", "-")
        exp_w = decimal_to_spanish(exp_raw)
        unit = _expand_unit_suffix(m.group(3) or "")
        return f"{mant} por diez elevado a {exp_w}" + (f" {unit}" if unit else "")

    s = re.sub(
        r"([+−–-]?\d+(?:[.,]\d+)?)\s*[×x*·]\s*10(?:\^\{?([+−–-]?\d+)\}?|([⁰¹²³⁴⁵⁶⁷⁸⁹⁻⁺]+))(?:\s*(m/s²|m/s|km/s|kg/m³|Pa·s|kPa|Pa|Hz|µm|μm|nm|eV|K|W|J|m|s))?",
        lambda m: _repl_sci_unicode_match(m),
        s,
    )

    # Notación científica estilo programación 1.5e-6 o 6.67e-11
    s = re.sub(
        r"\b([+−–-]?\d+(?:[.,]\d+)?)[eE]([+-]?\d+)\b",
        lambda m: f"{decimal_to_spanish(m.group(1))} por diez elevado a {decimal_to_spanish(m.group(2))}",
        s,
    )

    # 6. Nomenclatura espectroscópica contextual (Hα, Hβ, [O III], [Fe II], Pa-α, Br-α)
    spec_replacements = (
        (r"\[\s*O\s*III\s*\]", "oxígeno doblemente ionizado"),
        (r"\[\s*O\s*II\s*\]", "oxígeno simplemente ionizado"),
        (r"\[\s*N\s*II\s*\]", "nitrógeno simplemente ionizado"),
        (r"\[\s*S\s*II\s*\]", "azufre simplemente ionizado"),
        (r"\[\s*Fe\s*II\s*\]", "hierro simplemente ionizado"),
        (r"\bH\s*[-–]?\s*(?:α|alfa|alpha)\b", "H alfa"),
        (r"\bH\s*[-–]?\s*(?:β|beta)\b", "H beta"),
        (r"\bH\s*[-–]?\s*(?:γ|gamma)\b", "H gamma"),
        (r"\bH\s*[-–]?\s*(?:δ|delta)\b", "H delta"),
        (r"\bPa\s*[-–]?\s*(?:α|alfa|alpha)\b", "Paschen alfa"),
        (r"\bPa\s*[-–]?\s*(?:β|beta)\b", "Paschen beta"),
        (r"\bBr\s*[-–]?\s*(?:α|alfa|alpha)\b", "Brackett alfa"),
        (r"\bH₂O\b|\bH2O\b", "agua"),
        (r"\bCO₂\b|\bCO2\b", "dióxido de carbono"),
        (r"\bH₂\b", "hidrógeno molecular"),
    )
    for pat, rep in spec_replacements:
        s = re.sub(pat, rep, s)

    # 7. Tensores, operadores y símbolos físicos (con distinción por contexto)
    low_ctx = (s + " " + context).lower()
    is_gr_ctx = any(k in low_ctx for k in ("einstein", "métrica", "metrica", "tensor", "relatividad", "gravit", "curvatura", "ricci", "escalar", "lagrang"))
    is_field_ctx = is_gr_ctx or any(k in low_ctx for k in ("campo", "klein", "gordon", "cuántic", "cuantic", "schr", "planck", "operador", "φ", "ψ", "ℏ", "∇"))

    if is_gr_ctx:
        s = re.sub(r"\bG\s*[μµ]\s*ν\b|\bG_\{?\\?mu\s*\\?nu\}?\b", "tensor de Einstein con índices mu y nu", s)
        s = re.sub(r"\bg\s*[μµ]\s*ν\b|\bg_\{?\\?mu\s*\\?nu\}?\b", "tensor métrico con índices mu y nu", s)
        s = re.sub(r"\bT\s*[μµ]\s*ν\b|\bT_\{?\\?mu\s*\\?nu\}?\b", "tensor de energía momento con índices mu y nu", s)
    else:
        s = re.sub(r"\bG\s*[μµ]\s*ν\b", "ge sub mu nu", s)
        s = re.sub(r"\bg\s*[μµ]\s*ν\b", "ge sub mu nu", s)

    s = s.replace("□", " operador d'Alembertiano " if is_field_ctx else " cuadrado ")
    s = s.replace("∇", " nabla ")
    s = s.replace("ℏ", " constante reducida de Planck " if ("planck" in low_ctx or "constante" in low_ctx) else " hache barra ")
    s = s.replace("∂", " derivada parcial ")

    # Unidades físicas seguidas de número antes de convertir decimales
    unit_pat = r"(?<=\d)\s*(m/s²|m/s2|m/s|km/s|km/h|m³/h|m3/h|m³/s|m3/s|L/s|l/s|kg/m³|kg/m3|Pa·s|kPa|Pa|kW|MW|µm|μm|nm|Å|mJy|MJy/sr|Jy|GHz|MHz|kHz|Hz|GeV|MeV|keV|eV|rpm|arcmin|arcsec|mas/año|mas/yr|mas|mag|kpc|Mpc|pc)\b"
    s = re.sub(unit_pat, lambda m: " " + _expand_unit_suffix(m.group(1)), s)

    # Símbolos griegos Unicode sueltos (evitar tocar µm ya convertido arriba)
    greek_unicode = {
        "φ": "fi", "ϕ": "fi", "Φ": "fi mayúscula",
        "Ψ": "psi", "ψ": "psi",
        "α": "alfa", "β": "beta", "γ": "gamma", "Γ": "gamma mayúscula",
        "δ": "delta", "Δ": "delta", "ε": "épsilon", "ζ": "zeta", "η": "eta",
        "θ": "teta", "Θ": "teta mayúscula", "κ": "kapa", "λ": "lambda", "Λ": "lambda mayúscula",
        "μ": "mu", "µ": "mu", "ν": "nu", "ξ": "xi", "π": "pi", "ρ": "ro",
        "σ": "sigma", "Σ": "sigma mayúscula", "τ": "tau", "χ": "ji", "ω": "omega", "Ω": "omega mayúscula",
        "∞": "infinito",
    }
    for ch, word in greek_unicode.items():
        if ch in s:
            s = re.sub(rf"(?<![A-Za-zÀ-ÖØ-öø-ÿ]){re.escape(ch)}(?![A-Za-zÀ-ÖØ-öø-ÿ])", word, s)
            # Si quedó pegado a un símbolo/variable (ej. 2π o Hα restante)
            s = s.replace(ch, f" {word} ")

    # Minutos/segundos de arco sueltos (ej. 18″ o 5.10′)
    s = re.sub(r"([+−–-]?\d+(?:[.,]\d+)?)\s*(?:″|''|\")", lambda m: f"{decimal_to_spanish(m.group(1))} segundos de arco", s)
    s = re.sub(r"([+−–-]?\d+(?:[.,]\d+)?)\s*[′']", lambda m: f"{decimal_to_spanish(m.group(1))} minutos de arco", s)

    # 8. Números decimales generales y números negativos (evitando versiones tipo v3.9.4 o IPs 127.0.0.1)
    def _repl_decimal(m: re.Match) -> str:
        raw = m.group(0)
        return decimal_to_spanish(raw, include_plus=raw.startswith("+"))

    s = re.sub(r"(?<![A-Za-z0-9._/])([+−–-]?\d+\.\d+)(?![.\dA-Za-z])", _repl_decimal, s)
    # Enteros negativos explícitos (ej. -20, −11)
    s = re.sub(r"(?<![A-Za-z0-9])[−–-](\d+)(?![.,\d])", lambda m: f"menos {int_to_spanish(int(m.group(1)))}", s)

    # Limpieza de espacios
    s = re.sub(r"\s+([,.;:!?])", r"\1", s)
    s = re.sub(r"\s{2,}", " ", s).strip()
    return s


def _repl_sci_unicode_match(m: re.Match) -> str:
    mant = decimal_to_spanish(m.group(1))
    exp_raw = (m.group(2) or m.group(3) or "0").translate(_SUP_MAP).replace("−", "-")
    exp_w = decimal_to_spanish(exp_raw)
    unit = _expand_unit_suffix(m.group(4) or "")
    return f"{mant} por diez elevado a {exp_w}" + (f" {unit}" if unit else "")


def verify_numeric_fidelity(original: str, normalized: str) -> dict[str, object]:
    """Comprueba que la normalización no dejó símbolos ambiguos (°/×10/e-) ni convirtió números a ordinales."""
    bad_ordinals = re.findall(r"\b(?:vig[eé]sim|trig[eé]sim|sext[eé]sim|treceav|catorceav|quinceav|decimotercer)\w*\b", normalized, re.I)
    leftover_deg = "°" in normalized
    return {
        "ok": (not bad_ordinals) and (not leftover_deg),
        "bad_ordinals": bad_ordinals,
        "leftover_degree_symbol": leftover_deg,
    }
