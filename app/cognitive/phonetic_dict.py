"""SERAPH — Diccionario fonético científico extensible y adaptadores por proveedor TTS.

Principios arquitectónicos (FASE 4 · Secciones 9 y 10):
- Mantiene la ortografía científica estándar en pantalla (`display_text`), mientras adapta
  términos extranjeros, epónimos y símbolos griegos únicamente en el canal hablado.
- Adaptador por proveedor:
  * Google Cloud TTS (`provider="google"`): soporta SSML seguro con `<phoneme alphabet="ipa">`
    y `<sub alias="...">` (XML estrictamente escapado).
  * Fish Audio / Piper / OS local (`provider in {"fish", "piper", "local", "windows", "compatible"}`):
    JAMÁS recibe etiquetas SSML/XML; recibe exclusivamente texto plano en español latinoamericano
    fonéticamente verificable.
- Extensible mediante diccionario editable en `app/cognitive/phonetic_overrides.json` (opcional)
  o en tiempo de ejecución vía `register_phonetic_entry(...)`.
"""
from __future__ import annotations

import json
import re
from dataclasses import dataclass
from pathlib import Path
from xml.sax.saxutils import escape as xml_escape


@dataclass(frozen=True)
class PhoneticEntry:
    canonical: str
    pattern: str  # Regex insensible a mayúsculas (con límites de palabra)
    plain_es: str  # Ortografía fonética verificada para Fish Audio / Piper / SAPI (texto plano)
    ipa_es: str  # Transcripción IPA para proveedores SSML (Google Cloud TTS)
    ssml_alias: str = ""  # Alias limpio para <sub alias> si se prefiere sobre IPA
    case_sensitive: bool = False


# Diccionario científico universal base (español latinoamericano)
# Cada forma plain_es fue diseñada para evitar secuencias no nativas (ö, ü, d'A, schr, chr, th, ph)
# que provocan alucinaciones fonéticas o cambios involuntarios de idioma en TTS neuronales.
DEFAULT_PHONETIC_ENTRIES: tuple[PhoneticEntry, ...] = (
    # Operador de d'Alembert / d'Alembertiano (corrige "talentertiano" / "de al en vertían no")
    PhoneticEntry(
        canonical="d'Alembertiano",
        pattern=r"\b(?:operador\s+)?(?:d['’`´]?\s*alembertiano|dalembertiano)\b",
        plain_es="operador de Alembert",
        ipa_es="opeɾaˈðoɾ ðe alɑ̃ˈbɛʁ",
        ssml_alias="operador de Alembert",
    ),
    PhoneticEntry(
        canonical="D'Alembert",
        pattern=r"\bd['’`´]\s*alembert\b",
        plain_es="de Alembert",
        ipa_es="de alɑ̃ˈbɛʁ",
        ssml_alias="de Alembert",
    ),
    # Mecánica cuántica, física teórica y análisis matemático
    PhoneticEntry(
        canonical="Schrödinger",
        pattern=r"\bschr[öo]dinger\b",
        plain_es="Shródinger",
        ipa_es="ˈʃʁøːdɪŋɐ",
        ssml_alias="Shródinger",
    ),
    PhoneticEntry(
        canonical="Heisenberg",
        pattern=r"\bheisenberg\b",
        plain_es="Jaisenberg",
        ipa_es="ˈhaɪzn̩bɛʁk",
        ssml_alias="Jaisenberg",
    ),
    PhoneticEntry(
        canonical="Schwarzschild",
        pattern=r"\bschwarzschild\b",
        plain_es="Esvarshild",
        ipa_es="ˈʃvaʁtsʃɪlt",
        ssml_alias="Svarshild",
    ),
    PhoneticEntry(
        canonical="Christoffel",
        pattern=r"\bchristoffel\b",
        plain_es="Cristófel",
        ipa_es="kɾisˈtofel",
        ssml_alias="Cristófel",
    ),
    PhoneticEntry(
        canonical="Noether",
        pattern=r"\bnoether\b",
        plain_es="Neter",
        ipa_es="ˈnøːtɐ",
        ssml_alias="Neter",
    ),
    PhoneticEntry(
        canonical="Euler",
        pattern=r"\beuler\b",
        plain_es="Oiler",
        ipa_es="ˈɔʏlɐ",
        ssml_alias="Oiler",
    ),
    PhoneticEntry(
        canonical="Fourier",
        pattern=r"\bfourier\b",
        plain_es="Furié",
        ipa_es="fuˈɾje",
        ssml_alias="Furié",
    ),
    PhoneticEntry(
        canonical="Lagrange",
        pattern=r"\blagrange\b",
        plain_es="Lagranj",
        ipa_es="laˈɡɾanʒ",
        ssml_alias="Lagranj",
    ),
    PhoneticEntry(
        canonical="Lagrangiano",
        pattern=r"\blagrangiano\b",
        plain_es="lagrangiano",
        ipa_es="laɡɾanˈxjano",
    ),
    PhoneticEntry(
        canonical="Hamilton",
        pattern=r"\bhamilton\b",
        plain_es="Jamilton",
        ipa_es="ˈxamilton",
        ssml_alias="Jamilton",
    ),
    PhoneticEntry(
        canonical="Hamiltoniano",
        pattern=r"\bhamiltoniano\b",
        plain_es="jamiltoniano",
        ipa_es="xamiltoˈnjano",
        ssml_alias="jamiltoniano",
    ),
    PhoneticEntry(
        canonical="Klein-Gordon",
        pattern=r"\bklein\s*[-–—]\s*gordon\b",
        plain_es="Klain Gordon",
        ipa_es="klaɪn ˈɡoɾðon",
        ssml_alias="Klain Gordon",
    ),
    PhoneticEntry(
        canonical="Laplace",
        pattern=r"\blaplace\b",
        plain_es="Laplás",
        ipa_es="laˈplas",
        ssml_alias="Laplás",
    ),
    PhoneticEntry(
        canonical="Laplaciano",
        pattern=r"\blaplaciano\b",
        plain_es="laplaciano",
        ipa_es="laplaˈsjano",
    ),
    PhoneticEntry(
        canonical="Ricci",
        pattern=r"\bricci\b",
        plain_es="Richi",
        ipa_es="ˈritʃi",
        ssml_alias="Richi",
    ),
    PhoneticEntry(
        canonical="Riemann",
        pattern=r"\briemann\b",
        plain_es="Ríman",
        ipa_es="ˈriman",
        ssml_alias="Ríman",
    ),
    PhoneticEntry(
        canonical="Riemanniano",
        pattern=r"\briemannian([oa]s?)\b",
        plain_es=r"rimanian\1",
        ipa_es="rimaˈnjano",
    ),
    PhoneticEntry(
        canonical="Gauss",
        pattern=r"\bgauss\b",
        plain_es="Gaus",
        ipa_es="ɡaws",
        ssml_alias="Gaus",
    ),
    PhoneticEntry(
        canonical="Gaussiano",
        pattern=r"\bgaussian([oa]s?)\b",
        plain_es=r"gausian\1",
        ipa_es="ɡawˈsjano",
    ),
    PhoneticEntry(
        canonical="Lorentz",
        pattern=r"\blorentz\b",
        plain_es="Lórents",
        ipa_es="ˈloɾents",
        ssml_alias="Lórents",
    ),
    PhoneticEntry(
        canonical="Planck",
        pattern=r"\bplanck\b",
        plain_es="Plank",
        ipa_es="plaŋk",
        ssml_alias="Plank",
    ),
    PhoneticEntry(
        canonical="Higgs",
        pattern=r"\bhiggs\b",
        plain_es="Jigs",
        ipa_es="xiɡs",
        ssml_alias="Jigs",
    ),
    PhoneticEntry(
        canonical="Poincaré",
        pattern=r"\bpoincar[eé]\b",
        plain_es="Puancaré",
        ipa_es="pwaŋkaˈɾe",
        ssml_alias="Puancaré",
    ),
    PhoneticEntry(
        canonical="Cauchy",
        pattern=r"\bcauchy\b",
        plain_es="Coshí",
        ipa_es="koˈʃi",
        ssml_alias="Coshí",
    ),
    PhoneticEntry(
        canonical="Stokes",
        pattern=r"\bstokes\b",
        plain_es="Estóuks",
        ipa_es="esˈtowks",
        ssml_alias="Estóuks",
    ),
    PhoneticEntry(
        canonical="Navier-Stokes",
        pattern=r"\bnavier\s*[-–—]\s*stokes\b",
        plain_es="Navier Estóuks",
        ipa_es="naˈβjeɾ esˈtowks",
        ssml_alias="Navier Estóuks",
    ),
    PhoneticEntry(
        canonical="Bernoulli",
        pattern=r"\bbernoulli\b",
        plain_es="Bernuli",
        ipa_es="beɾˈnuli",
        ssml_alias="Bernuli",
    ),
    PhoneticEntry(
        canonical="Poiseuille",
        pattern=r"\bpoiseuille\b",
        plain_es="Puasél",
        ipa_es="pwaˈsel",
        ssml_alias="Puasél",
    ),
    PhoneticEntry(
        canonical="Reynolds",
        pattern=r"\breynolds\b",
        plain_es="Rénolds",
        ipa_es="ˈrenolds",
        ssml_alias="Rénolds",
    ),
    PhoneticEntry(
        canonical="Einstein",
        pattern=r"\beinstein\b",
        plain_es="Áinstein",
        ipa_es="ˈajnstajn",
        ssml_alias="Áinstein",
    ),
    PhoneticEntry(
        canonical="Maxwell",
        pattern=r"\bmaxwell\b",
        plain_es="Máxuel",
        ipa_es="ˈmakswel",
        ssml_alias="Máxuel",
    ),
    PhoneticEntry(
        canonical="Boltzmann",
        pattern=r"\bboltzmann\b",
        plain_es="Bóltsman",
        ipa_es="ˈboltsman",
        ssml_alias="Bóltsman",
    ),
    PhoneticEntry(
        canonical="Dirac",
        pattern=r"\bdirac\b",
        plain_es="Dirác",
        ipa_es="diˈɾak",
        ssml_alias="Dirác",
    ),
    PhoneticEntry(
        canonical="Feynman",
        pattern=r"\bfeynman\b",
        plain_es="Fáinman",
        ipa_es="ˈfajnman",
        ssml_alias="Fáinman",
    ),
    PhoneticEntry(
        canonical="Hubble",
        pattern=r"\bhubble\b",
        plain_es="Jóbol",
        ipa_es="ˈxobol",
        ssml_alias="Jóbol",
    ),
    PhoneticEntry(
        canonical="Kirchhoff",
        pattern=r"\bkirchhoff\b",
        plain_es="Kírjof",
        ipa_es="ˈkiɾxof",
        ssml_alias="Kírjof",
    ),
    PhoneticEntry(
        canonical="Leibniz",
        pattern=r"\bleibniz\b",
        plain_es="Láibnits",
        ipa_es="ˈlajbnits",
        ssml_alias="Láibnits",
    ),
    PhoneticEntry(
        canonical="Taylor",
        pattern=r"\btaylor\b",
        plain_es="Téilor",
        ipa_es="ˈtejloɾ",
        ssml_alias="Téilor",
    ),
    PhoneticEntry(
        canonical="Bayes",
        pattern=r"\bbayes\b",
        plain_es="Beyes",
        ipa_es="ˈbejes",
        ssml_alias="Beyes",
    ),
    PhoneticEntry(
        canonical="Minkowski",
        pattern=r"\bminkowski\b",
        plain_es="Minkovski",
        ipa_es="miŋˈkofski",
        ssml_alias="Minkovski",
    ),
    PhoneticEntry(
        canonical="Kerr",
        pattern=r"\bkerr\b",
        plain_es="Ker",
        ipa_es="keɾ",
        ssml_alias="Ker",
    ),
    PhoneticEntry(
        canonical="Bianchi",
        pattern=r"\bbianchi\b",
        plain_es="Bianki",
        ipa_es="ˈbjaŋki",
        ssml_alias="Bianki",
    ),
    PhoneticEntry(
        canonical="Joule",
        pattern=r"\bjoules?\b",
        plain_es="yuls",
        ipa_es="dʒuls",
        ssml_alias="yuls",
    ),
    PhoneticEntry(
        canonical="Hertz",
        pattern=r"\bhertz\b",
        plain_es="hercios",
        ipa_es="ˈeɾsjos",
        ssml_alias="hercios",
    ),
    PhoneticEntry(
        canonical="SPHEREx",
        pattern=r"\bspherex\b",
        plain_es="Esférex",
        ipa_es="esˈfeɾeks",
        ssml_alias="Esférex",
    ),
    PhoneticEntry(
        canonical="Aladin",
        pattern=r"\baladin\s+lite\b",
        plain_es="Aladín Lait",
        ipa_es="alaˈðin lajt",
        ssml_alias="Aladín Lait",
    ),
    # Letras griegas problemáticas en texto suelto (evitar que "phi" se lea "pi" o "psi" como "p-s-i" / "say")
    PhoneticEntry(
        canonical="phi",
        pattern=r"\bphi\b",
        plain_es="fi",
        ipa_es="fi",
        ssml_alias="fi",
    ),
    PhoneticEntry(
        canonical="psi",
        pattern=r"\bpsi\b",
        plain_es="psí",
        ipa_es="psi",
        ssml_alias="psí",
    ),
    PhoneticEntry(
        canonical="xi",
        pattern=r"\bxi\b",
        plain_es="ksi",
        ipa_es="ksi",
        ssml_alias="ksi",
    ),
    PhoneticEntry(
        canonical="lambda",
        pattern=r"\blambda\b",
        plain_es="lamda",
        ipa_es="ˈlamda",
        ssml_alias="lamda",
    ),
    PhoneticEntry(
        canonical="nabla",
        pattern=r"\bnabla\b",
        plain_es="nabla",
        ipa_es="ˈnaβla",
        ssml_alias="nabla",
    ),
)

_OVERRIDE_FILE = Path(__file__).with_name("phonetic_overrides.json")
_DYNAMIC_ENTRIES: list[PhoneticEntry] = []


def _load_file_overrides() -> list[PhoneticEntry]:
    if not _OVERRIDE_FILE.is_file():
        return []
    try:
        raw = json.loads(_OVERRIDE_FILE.read_text(encoding="utf-8"))
        entries: list[PhoneticEntry] = []
        for item in raw if isinstance(raw, list) else []:
            if not isinstance(item, dict) or not item.get("pattern") or not item.get("plain_es"):
                continue
            entries.append(
                PhoneticEntry(
                    canonical=str(item.get("canonical") or item["plain_es"]),
                    pattern=str(item["pattern"]),
                    plain_es=str(item["plain_es"]),
                    ipa_es=str(item.get("ipa_es") or ""),
                    ssml_alias=str(item.get("ssml_alias") or item["plain_es"]),
                    case_sensitive=bool(item.get("case_sensitive", False)),
                )
            )
        return entries
    except Exception:
        return []


def register_phonetic_entry(entry: PhoneticEntry) -> None:
    """Permite extender el diccionario fonético en caliente sin modificar el núcleo."""
    _DYNAMIC_ENTRIES.append(entry)


def all_phonetic_entries() -> list[PhoneticEntry]:
    return [*_DYNAMIC_ENTRIES, *_load_file_overrides(), *DEFAULT_PHONETIC_ENTRIES]


def apply_phonetic_adaptation(
    text: str,
    *,
    provider: str = "fish",
    lang: str = "es",
) -> tuple[str, list[dict]]:
    """Aplica adaptación fonética controlada según proveedor TTS.

    - Para proveedores de texto plano (`fish`, `piper`, `local`, `windows`, `compatible`):
      sustituye únicamente las formas difíciles por ortografía fonética verificada en español,
      SIN introducir jamás etiquetas SSML/XML.
    - Para Google Cloud TTS (`google` / `google_ssml`): devuelve SSML válido `<speak>...</speak>`
      con `<sub alias="...">` o `<phoneme alphabet="ipa">`, escapando todo el texto restante.
    - Retorna `(texto_adaptado, lista_de_reemplazos_aplicados)` para auditoría transparente.
    """
    src = (text or "").strip()
    if not src or lang != "es":
        return src, []

    prov = (provider or "fish").strip().lower()
    use_ssml = prov in {"google_ssml"}
    entries = all_phonetic_entries()
    applied: list[dict] = []

    if not use_ssml:
        out = src
        for entry in entries:
            flags = 0 if entry.case_sensitive else re.I
            rx = re.compile(entry.pattern, flags)
            if rx.search(out):
                def _sub(m: re.Match, ent: PhoneticEntry = entry) -> str:
                    applied.append({"canonical": ent.canonical, "matched": m.group(0), "spoken": ent.plain_es})
                    if "\\" in ent.plain_es:
                        return m.expand(ent.plain_es)
                    return ent.plain_es

                out = rx.sub(_sub, out)
        # Evitar duplicaciones accidentales como "de de Alembert" o "operador de Alembert operador de Alembert"
        out = re.sub(r"\b(?:operador\s+)?de\s+de\s+Alembert\b", "operador de Alembert", out, flags=re.I)
        out = re.sub(r"\boperador\s+de\s+Alembert(?:\s*,?\s*operador\s+de\s+Alembert)+\b", "operador de Alembert", out, flags=re.I)
        out = re.sub(r"\boperador\s+operador\b", "operador", out, flags=re.I)
        out = re.sub(r"\bde\s+de\b", "de", out, flags=re.I)
        out = re.sub(r"\bel\s+el\b", "el", out, flags=re.I)
        out = re.sub(r"\s{2,}", " ", out).strip()
        return out, applied

    # Adaptador SSML exclusivo para Google Cloud TTS (jamás enviado a Fish/Piper/OS)
    escaped = xml_escape(src)
    tokens: list[str] = []
    for entry in entries:
        flags = 0 if entry.case_sensitive else re.I
        rx = re.compile(entry.pattern, flags)
        if rx.search(escaped):
            def _ssml_sub(m: re.Match, ent: PhoneticEntry = entry) -> str:
                matched = m.group(0)
                alias = ent.ssml_alias or ent.plain_es
                if "\\" in alias:
                    alias = m.expand(alias)
                applied.append({"canonical": ent.canonical, "matched": matched, "spoken": alias, "ssml": True})
                if ent.ipa_es and "\\" not in ent.plain_es:
                    tag = f'<phoneme alphabet="ipa" ph="{xml_escape(ent.ipa_es)}">{matched}</phoneme>'
                else:
                    tag = f'<sub alias="{xml_escape(alias)}">{matched}</sub>'
                idx = len(tokens)
                tokens.append(tag)
                return f"__SSMLTOK{idx}__"

            escaped = rx.sub(_ssml_sub, escaped)
    for idx, tag in enumerate(tokens):
        escaped = escaped.replace(f"__SSMLTOK{idx}__", tag)
    return f"<speak>{escaped}</speak>", applied
