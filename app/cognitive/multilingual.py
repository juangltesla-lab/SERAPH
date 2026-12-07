"""Motor multilingüe de SERAPH (Sección 9): detección dinámica, mezcla de idiomas e intenciones universales.

Idiomas prioritarios soportados sin multiplicar modelos pesados:
- Español colombiano (`es`, predeterminado)
- Inglés (`en`)
- Francés (`fr`)
- Alemán (`de`)
- Italiano (`it`)
- Portugués (`pt`)
- Japonés (`ja`)

Normaliza órdenes operativas a intenciones internas independientes del idioma
(p. ej. «Detente», «Stop», «Arrête», «Stopp», «Fermati», «Pare», «止まって» -> `hard_stop`).
"""
from __future__ import annotations

import re
import unicodedata
from typing import Any

SUPPORTED_LANGUAGES: dict[str, dict[str, str]] = {
    "es": {"name": "Español (Colombia)", "locale": "es-CO", "edge_voice": "es-CL-LorenzoNeural"},
    "en": {"name": "English", "locale": "en-US", "edge_voice": "en-US-AndrewNeural"},
    "fr": {"name": "Français", "locale": "fr-FR", "edge_voice": "fr-FR-HenriNeural"},
    "de": {"name": "Deutsch", "locale": "de-DE", "edge_voice": "de-DE-ConradNeural"},
    "it": {"name": "Italiano", "locale": "it-IT", "edge_voice": "it-IT-DiegoNeural"},
    "pt": {"name": "Português", "locale": "pt-BR", "edge_voice": "pt-BR-AntonioNeural"},
    "ja": {"name": "日本語", "locale": "ja-JP", "edge_voice": "ja-JP-KeitaNeural"},
}

_JA_RE = re.compile(r"[\u3040-\u30ff\u31f0-\u31ff\u4e00-\u9fff]")

_LANG_MARKERS: dict[str, re.Pattern[str]] = {
    "es": re.compile(
        r"\b(hola|gracias|que|qué|como|cómo|por\s+que|por\s+qué|cual|cuál|explica|explícame|demuestra|calcula|"
        r"nuestra|nuestro|sobre|para|una|unos|unas|los|las|con|sin|puedes|quiero|necesito|dime|háblame|ahora|"
        r"buenos|buenas|estás|estas|también|tambien|porque|pero|todo|bien|parcero|socio|hermano|jefe)\b",
        re.I,
    ),
    "en": re.compile(
        r"\b(the|what|how|why|where|when|explain|tell|can|could|would|should|please|about|with|from|this|that|"
        r"your|our|mission|vision|hello|hi|hey|thanks|thank|write|calculate|prove|show|between|are|you|doing|"
        r"today|switch|english|speaking|good|morning|evening|help|me|let's|lets)\b",
        re.I,
    ),
    "fr": re.compile(
        r"\b(bonjour|salut|bonsoir|merci|pourquoi|comment|quel|quelle|quels|quelles|peux|pouvez|explique|expliquer|"
        r"notre|votre|avec|dans|pour|une|des|les|est-ce|qu'est|démontre|calcule|parle|français|francais|oui|très|tres|"
        r"s'il|ça|va|aujourd'hui|bien|vous|nous|je|suis|arrête|arrete)\b",
        re.I,
    ),
    "de": re.compile(
        r"\b(hallo|guten|danke|bitte|warum|wie|was|wer|wo|wann|kannst|können|konnen|erkläre|erklare|erklär|erklar|"
        r"berechne|beweise|zeige|und|nicht|oder|aber|mit|von|für|fur|das|der|die|den|dem|ein|eine|ich|du|wir|ist|sind|"
        r"deutsch|sprechen|geht|dir|mir|stopp|weiter|gut)\b",
        re.I,
    ),
    "it": re.compile(
        r"\b(ciao|buongiorno|buonasera|grazie|prego|perché|perche|come|cosa|dove|quando|puoi|potresti|spiega|spiegami|"
        r"dimmi|calcola|dimostra|mostra|questo|questa|questi|sono|siamo|bene|italiano|parla|fermati|continua|molto|anche)\b",
        re.I,
    ),
    "pt": re.compile(
        r"\b(olá|ola|oi|obrigado|obrigada|você|voce|vocês|não|nao|como|por\s+que|porque|explica|explique|mostra|calcula|"
        r"tudo\s+bem|português|portugues|fala|falar|quero|posso|pode|mais|muito|também|tambem|aqui|agora|isso|comigo|beleza)\b",
        re.I,
    ),
}


def _fold_ascii(text: str) -> str:
    clean = "".join(
        c for c in unicodedata.normalize("NFD", str(text or "").strip())
        if not unicodedata.combining(c)
    )
    clean = re.sub(r"^[¿¡\s]+", "", clean)
    clean = re.sub(r"^(?:hola\s+|oye\s+|ok\s+|hey\s+|hi\s+|hello\s+|hallo\s+|ciao\s+|bonjour\s+|ol[aá]\s+)?seraph\s*[,.:;!¡¿?]*\s*", "", clean, flags=re.I)
    return re.sub(r"[¿?¡!.,;。、！？]+$", "", clean).strip().lower()


def detect_language_info(text: str, *, fallback: str = "es") -> dict[str, Any]:
    """Detecta idioma principal entre los 7 idiomas prioritarios y señala mezcla multilingüe."""
    raw = str(text or "").strip()
    if not raw:
        code = fallback if fallback in SUPPORTED_LANGUAGES else "es"
        return {"code": code, "mixed": False, "secondary": None, **SUPPORTED_LANGUAGES[code]}

    # Limpiar código cercado e identificadores de extensión antes de contar marcadores
    cleaned = re.sub(r"```[\s\S]*?```", " ", raw)
    cleaned = re.sub(r"`[^`]+`", " ", cleaned)
    cleaned = re.sub(r"\.[a-z0-9]{1,5}\b", " ", cleaned, flags=re.I)

    # 1. Japonés (Hiragana / Katakana / Kanji)
    ja_chars = len(_JA_RE.findall(cleaned))
    if ja_chars >= 2:
        latin_words = re.findall(r"\b[a-z]{3,}\b", cleaned, re.I)
        return {
            "code": "ja",
            "mixed": len(latin_words) >= 3,
            "secondary": "en" if len(latin_words) >= 3 else None,
            **SUPPORTED_LANGUAGES["ja"],
        }

    # 2. Peticiones explícitas de cambio de idioma («switch to German», «hablemos en inglés», «sprechen wir Deutsch»)
    low = cleaned.lower()
    explicit_switch = [
        ("de", r"\b(?:in\s+german|to\s+german|en\s+alem[aá]n|auf\s+deutsch|sprechen\s+wir\s+deutsch|sprich\s+deutsch)\b"),
        ("en", r"\b(?:in\s+english|to\s+english|en\s+ingl[eé]s|speak\s+english|switch\s+to\s+english)\b"),
        ("fr", r"\b(?:in\s+french|en\s+franc[eé]s|en\s+fran[cç]ais|parle\s+fran[cç]ais)\b"),
        ("it", r"\b(?:in\s+italian|en\s+italiano|in\s+italiano|parla\s+italiano)\b"),
        ("pt", r"\b(?:in\s+portuguese|en\s+portugu[eé]s|em\s+portugu[eê]s|fala\s+portugu[eê]s)\b"),
        ("ja", r"\b(?:in\s+japanese|en\s+japon[eé]s|nihongo)\b"),
        ("es", r"\b(?:en\s+espa[nñ]ol|in\s+spanish|habla\s+espa[nñ]ol|volvamos\s+al\s+espa[nñ]ol)\b"),
    ]
    for code, pat in explicit_switch:
        if re.search(pat, low):
            return {"code": code, "mixed": True, "secondary": None, **SUPPORTED_LANGUAGES[code]}

    scores: dict[str, int] = {code: len(rx.findall(cleaned)) for code, rx in _LANG_MARKERS.items()}

    # Señales ortográficas distintivas por idioma
    if re.search(r"[¿¡ñ]", cleaned, re.I):
        scores["es"] += 3
    elif re.search(r"[áíóú]", cleaned, re.I) and not re.search(r"[ãõçàâêô]", cleaned, re.I):
        scores["es"] += 1
    if re.search(r"[ßäöü]", cleaned, re.I):
        scores["de"] += 3
    if re.search(r"[ãõ]", cleaned, re.I):
        scores["pt"] += 4
    if re.search(r"\b(?:voc[eê]s?|ol[aá]|tudo\s+bem|obrigad[oa]|hoje|comigo|portugu[eê]s|n[aã]o)\b|ç[aã][oe]s?\b", low):
        scores["pt"] += 3
    if re.search(r"[èëïùûœ]|(?:qu|c|j|n|d|l|s)'[a-z]|\bça\b|aujourd'hui", cleaned, re.I):
        scores["fr"] += 3
    elif re.search(r"[àâêô]", cleaned, re.I) and scores["pt"] == 0:
        scores["fr"] += 1
    if re.search(r"\b(?:che|chi|gli|dello|della|degli|perch[eé]|pi[uù]|cos[iì])\b", low):
        scores["it"] += 2

    ranked = sorted(scores.items(), key=lambda kv: kv[1], reverse=True)
    top_code, top_score = ranked[0]
    sec_code, sec_score = ranked[1]

    if top_score == 0:
        chosen = fallback if fallback in SUPPORTED_LANGUAGES else "es"
        return {"code": chosen, "mixed": False, "secondary": None, **SUPPORTED_LANGUAGES[chosen]}

    # En empates con español, preferir el idioma de fallback/español
    if top_score == sec_score and fallback in {top_code, sec_code}:
        top_code = fallback
        sec_code = ranked[0][0] if ranked[1][0] == fallback else ranked[1][0]

    # Evitar falsos positivos de 1 sola palabra en inglés cuando el texto es corto y ambiguo salvo saludos claros
    if top_code != "es" and top_score == 1 and sec_score == 0:
        clear_single = {
            "en": r"\b(?:hello|hi|thanks|stop|pause|resume|english|please|explain|continue)\b",
            "de": r"\b(?:hallo|danke|stopp|halt|bitte|weiter|deutsch|warum|erkl[aä]r)\b",
            "fr": r"\b(?:bonjour|salut|merci|arr[eê]te|pourquoi|explique)\b",
            "it": r"\b(?:ciao|grazie|fermati|perch[eé]|spiega)\b",
            "pt": r"\b(?:ol[aá]|obrigad[oa]|voc[eê]|n[aã]o|beleza)\b",
        }
        if not re.search(clear_single.get(top_code, r"$^"), low):
            top_code = fallback if fallback in SUPPORTED_LANGUAGES else "es"

    mixed = sec_score >= 2 and (top_score - sec_score) <= 2
    return {
        "code": top_code,
        "mixed": mixed,
        "secondary": sec_code if mixed else None,
        **SUPPORTED_LANGUAGES[top_code],
    }


def detect_language_code(text: str, *, fallback: str = "es") -> str:
    return str(detect_language_info(text, fallback=fallback)["code"])


def edge_voice_for_language(lang: str, *, default_es_voice: str = "es-CL-LorenzoNeural") -> str:
    code = (lang or "es").strip().lower()[:2]
    if code == "es":
        return default_es_voice or SUPPORTED_LANGUAGES["es"]["edge_voice"]
    return SUPPORTED_LANGUAGES.get(code, SUPPORTED_LANGUAGES["es"])["edge_voice"]


# ---------------------------------------------------------------------------
# Normalización de intenciones operativas independientes del idioma (Sección 9)
# ---------------------------------------------------------------------------

_MULTI_STOP_EXACT = {
    # Español
    "detente", "deten todo", "para", "para todo", "para ya", "silencio", "callate", "basta", "alto", "cancela", "interrumpe",
    # Inglés
    "stop", "stop it", "stop talking", "hold on", "be quiet", "quiet", "silence", "cancel", "shut up",
    # Francés
    "arrete", "arrete tout", "tais-toi", "silence", "stoppe",
    # Alemán
    "stopp", "halt", "hor auf", "ruhe", "still", "abbrechen",
    # Italiano
    "fermati", "ferma tutto", "silenzio", "basta cosi",
    # Portugués
    "pare", "pare tudo", "cala a boca", "chega", "silencio",
    # Japonés
    "止まって", "ストップ", "やめて", "静かにして", "とまって",
}

_MULTI_PAUSE_EXACT = {
    "pausa", "pausar", "pause", "pause it", "mets en pause", "pausiere", "pausieren",
    "metti in pausa", "pausa il video", "一時停止", "ポーズ",
}

_MULTI_RESUME_EXACT = {
    "continua", "continuar", "sigue", "reanuda", "reanudar", "continue", "resume", "go on", "keep going",
    "continuez", "reprends", "weiter", "mach weiter", "fortsetzen", "riprendi", "continua cosi",
    "続けて", "再開", "つづけて",
}

_MULTI_HIGH_FIVE_RE = re.compile(
    r"(?:\b(?:high\s*five|hi\s*five|hai\s*faiv|choca(?:me)?\s+(?:las|los|esos)\s+cinco|chocalas|"
    r"dame\s+(?:esos|los|las)?\s*cinco|tape\s+m'?en\s+cinq|gib\s+mir\s+f[uü]nf|batti\s+il\s+cinque|"
    r"tope\s+l[aá]|bate\s+aqui)\b|ハイタッチ)",
    re.I,
)

_ACK_BY_LANG: dict[str, dict[str, str]] = {
    "es": {"pause": "Pausado.", "resume": "Seguimos.", "vol_down": "Volumen reducido.", "vol_up": "Volumen aumentado.", "next": "Siguiente.", "prev": "Anterior."},
    "en": {"pause": "Paused.", "resume": "Continuing.", "vol_down": "Volume lowered.", "vol_up": "Volume raised.", "next": "Next step.", "prev": "Previous step."},
    "fr": {"pause": "En pause.", "resume": "On continue.", "vol_down": "Volume baissé.", "vol_up": "Volume augmenté.", "next": "Étape suivante.", "prev": "Étape précédente."},
    "de": {"pause": "Pausiert.", "resume": "Weiter geht's.", "vol_down": "Leiser gestellt.", "vol_up": "Lauter gestellt.", "next": "Nächster Schritt.", "prev": "Vorheriger Schritt."},
    "it": {"pause": "In pausa.", "resume": "Continuiamo.", "vol_down": "Volume abbassato.", "vol_up": "Volume alzato.", "next": "Passo successivo.", "prev": "Passo precedente."},
    "pt": {"pause": "Pausado.", "resume": "Continuando.", "vol_down": "Volume reduzido.", "vol_up": "Volume aumentado.", "next": "Próximo passo.", "prev": "Passo anterior."},
    "ja": {"pause": "一時停止しました。", "resume": "続けます。", "vol_down": "音量を下げました。", "vol_up": "音量を上げました。", "next": "次のステップです。", "prev": "前のステップです。"},
}


def normalize_multilingual_intent(text: str, *, fallback_lang: str = "es") -> dict[str, Any] | None:
    """Convierte comandos operativos en 7 idiomas a intenciones internas unificadas."""
    raw = str(text or "").strip()
    if not raw:
        return None
    lang = detect_language_code(raw, fallback=fallback_lang)
    folded = _fold_ascii(raw)
    ja_clean = raw.strip(" 。、！？!?")
    ack = _ACK_BY_LANG.get(lang, _ACK_BY_LANG["es"])

    if folded in _MULTI_STOP_EXACT or ja_clean in _MULTI_STOP_EXACT:
        return {
            "action": "hard_stop",
            "canonical_intent": "STOP",
            "intent_class": "STOP",
            "language": lang,
            "requires_ack": False,
            "reply": "",
        }
    if folded in _MULTI_PAUSE_EXACT or ja_clean in _MULTI_PAUSE_EXACT:
        return {
            "action": "pause_all",
            "canonical_intent": "PAUSE",
            "intent_class": "ACTION",
            "language": lang,
            "requires_ack": True,
            "reply": ack["pause"],
        }
    if folded in _MULTI_RESUME_EXACT or ja_clean in _MULTI_RESUME_EXACT:
        return {
            "action": "resume_all",
            "canonical_intent": "RESUME",
            "intent_class": "ACTION",
            "language": lang,
            "requires_ack": True,
            "reply": ack["resume"],
        }
    if _MULTI_HIGH_FIVE_RE.search(raw):
        return {
            "action": "high_five",
            "canonical_intent": "HIGH_FIVE",
            "intent_class": "ACTION",
            "language": lang,
            "requires_ack": True,
        }
    if re.fullmatch(r"(?:next\s+step|etape\s+suivante|nachster\s+schritt|passo\s+successivo|proximo\s+passo)", folded) or ja_clean == "次のステップ":
        return {"action": "studio_or_card_step", "canonical_intent": "NEXT_STEP", "delta": 1, "intent_class": "ACTION", "language": lang, "requires_ack": True, "reply": ack["next"]}
    if re.fullmatch(r"(?:previous\s+step|etape\s+precedente|vorheriger\s+schritt|passo\s+precedente|passo\s+anterior)", folded) or ja_clean == "前のステップ":
        return {"action": "studio_or_card_step", "canonical_intent": "PREV_STEP", "delta": -1, "intent_class": "ACTION", "language": lang, "requires_ack": True, "reply": ack["prev"]}
    if re.fullmatch(r"(?:volume\s+down|lower\s+(?:the\s+)?volume|leiser|baisse\s+le\s+volume|abbassa\s+il\s+volume|baixa\s+o\s+volume)", folded) or "音量を下げ" in ja_clean:
        return {"action": "volume_step", "canonical_intent": "VOLUME_DOWN", "delta": -0.25, "intent_class": "ACTION", "language": lang, "requires_ack": True, "reply": ack["vol_down"]}
    if re.fullmatch(r"(?:volume\s+up|raise\s+(?:the\s+)?volume|louder|lauter|monte\s+le\s+volume|alza\s+il\s+volume|aumenta\s+o\s+volume)", folded) or "音量を上げ" in ja_clean:
        return {"action": "volume_step", "canonical_intent": "VOLUME_UP", "delta": 0.25, "intent_class": "ACTION", "language": lang, "requires_ack": True, "reply": ack["vol_up"]}
    return None
