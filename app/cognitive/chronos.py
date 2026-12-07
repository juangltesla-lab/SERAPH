"""SERAPH Chronos — Motor temporal monotónico e intérprete de lenguaje natural en español.

Características:
- Basado estrictamente en reloj monotónico (`time.monotonic()`), completamente desacoplado de
  los FPS visuales o cambios de pestaña.
- Extrae automáticamente duración (segundos, minutos, horas en dígitos o palabras en español),
  propósito y nombre de actividad.
- Estados explícitos: `idle | running | paused | completed`.
- Finalización inteligente con pregunta contextual (`awaiting_decision = True`) sin reiniciar ni
  extender automáticamente sin autorización.
"""
from __future__ import annotations

import re
import time
import unicodedata
from typing import Any
from uuid import uuid4

_SPANISH_NUMS: dict[str, int] = {
    "un": 1, "uno": 1, "una": 1, "dos": 2, "tres": 3, "cuatro": 4, "cinco": 5,
    "seis": 6, "siete": 7, "ocho": 8, "nueve": 9, "diez": 10, "once": 11,
    "doce": 12, "trece": 13, "catorce": 14, "quince": 15, "dieciseis": 16,
    "diecisiete": 17, "dieciocho": 18, "diecinueve": 19, "veinte": 20,
    "veintiun": 21, "veintiuno": 21, "veintidos": 22, "veintitres": 23,
    "veinticuatro": 24, "veinticinco": 25, "veintiseis": 26, "veintisiete": 27,
    "veintiocho": 28, "veintinueve": 29, "treinta": 30, "cuarenta": 40,
    "cuarenta y cinco": 45, "cincuenta": 50, "sesenta": 60, "noventa": 90,
}


def _norm(text: str) -> str:
    clean = "".join(
        c for c in unicodedata.normalize("NFD", str(text or "").strip())
        if not unicodedata.combining(c)
    )
    clean = re.sub(r"^[¿¡\s]+", "", clean)
    clean = re.sub(r"^(?:hola\s+|oye\s+|ok\s+|bueno\s+|a\s+ver\s+)?seraph\s*[,.:;!¡¿?]*\s*", "", clean, flags=re.I)
    clean = re.sub(r"^(?:por\s+favor\s*[,.:;]?\s*)+", "", clean, flags=re.I)
    clean = re.sub(r"(?:\s*[,.:;]?\s*por\s+favor)+$", "", clean, flags=re.I)
    return re.sub(r"[¿?¡!.,;]+$", "", clean).strip().lower()


def _parse_num_token(raw: str) -> float | None:
    s = re.sub(r"\s+", " ", (raw or "").strip().lower())
    if not s:
        return None
    if s in _SPANISH_NUMS:
        return float(_SPANISH_NUMS[s])
    m = re.fullmatch(r"(\d+(?:[.,]\d+)?)", s)
    if m:
        return float(m.group(1).replace(",", "."))
    # Compuestos como "treinta y cinco"
    m_comp = re.fullmatch(r"(treinta|cuarenta|cincuenta|sesenta|setenta|ochenta|noventa)\s+y\s+([a-z]+)", s)
    if m_comp:
        tens = {"treinta": 30, "cuarenta": 40, "cincuenta": 50, "sesenta": 60, "setenta": 70, "ochenta": 80, "noventa": 90}
        unit = _SPANISH_NUMS.get(m_comp.group(2))
        if unit is not None:
            return float(tens[m_comp.group(1)] + unit)
    return None


def parse_spanish_duration_seconds(text: str) -> tuple[float | None, tuple[int, int] | None]:
    """Extrae duración total en segundos desde español natural y retorna (segundos, (start, end))."""
    q = _norm(text)
    if not q:
        return None, None

    # Casos idiomáticos rápidos
    m_half_h = re.search(r"\bmedia\s+hora\b", q)
    if m_half_h:
        return 1800.0, m_half_h.span()
    m_h_half = re.search(r"\b(?:una\s+)?hora\s+y\s+media\b", q)
    if m_h_half:
        return 5400.0, m_h_half.span()
    m_q_h = re.search(r"\bun\s+cuarto\s+de\s+hora\b", q)
    if m_q_h:
        return 900.0, m_q_h.span()

    num_words = "|".join(sorted(_SPANISH_NUMS.keys(), key=len, reverse=True))
    num_pat = rf"(?:\d+(?:[.,]\d+)?|(?:treinta|cuarenta|cincuenta)\s+y\s+(?:un|uno|una|dos|tres|cuatro|cinco|seis|siete|ocho|nueve)|{num_words})"
    unit_pat = r"(horas?|hrs?|h|minutos?|mins?|m|segundos?|segs?|s)\b"

    total_s = 0.0
    first_start: int | None = None
    last_end: int | None = None
    for m in re.finditer(rf"\b({num_pat})\s*{unit_pat}(?:\s+y\s+medio|\s+y\s+media)?", q):
        val = _parse_num_token(m.group(1))
        if val is None or val <= 0:
            continue
        unit = m.group(2)
        extra_half = bool(re.search(r"y\s+medi[oa]$", m.group(0)))
        if unit.startswith("h"):
            total_s += (val + (0.5 if extra_half else 0.0)) * 3600.0
        elif unit.startswith("m"):
            total_s += (val + (0.5 if extra_half else 0.0)) * 60.0
        else:
            total_s += val + (0.5 if extra_half else 0.0)
        if first_start is None:
            first_start = m.start()
        last_end = m.end()

    if total_s > 0 and first_start is not None and last_end is not None:
        return round(min(total_s, 12 * 3600.0), 2), (first_start, last_end)
    return None, None


def format_clock(seconds: float) -> str:
    sec = max(0, int(round(seconds)))
    h, rem = divmod(sec, 3600)
    m, s = divmod(rem, 60)
    if h > 0:
        return f"{h:02d}:{m:02d}:{s:02d}"
    return f"{m:02d}:{s:02d}"


def format_spoken_duration(seconds: float) -> str:
    sec = max(0, int(round(seconds)))
    if sec == 0:
        return "cero segundos"
    h, rem = divmod(sec, 3600)
    m, s = divmod(rem, 60)
    parts: list[str] = []
    if h:
        parts.append("1 hora" if h == 1 else f"{h} horas")
    if m:
        parts.append("1 minuto" if m == 1 else f"{m} minutos")
    if s and (h == 0 or m == 0):
        parts.append("1 segundo" if s == 1 else f"{s} segundos")
    if len(parts) == 1:
        return parts[0]
    return " y ".join(parts)


def extract_activity_and_purpose(raw_text: str) -> tuple[str, str]:
    """Extrae (activity_name, purpose) limpios desde la frase original preservando tildes."""
    txt = str(raw_text or "").strip().rstrip("?!.,; ")
    # Buscar cláusula de propósito ("para ...", "de ...") después de la unidad de tiempo
    m_para = re.search(
        r"\b(?:para|sobre|con\s+el\s+fin\s+de|dedicado\s+a)\s+(.+)$",
        txt,
        flags=re.I,
    )
    if m_para:
        purpose = m_para.group(1).strip(" .,;:")
        purpose = re.sub(r"\s+(?:en\s+pantalla\s+completa|en\s+ventana\s+flotante|minimizado)$", "", purpose, flags=re.I).strip()
        if purpose:
            # Nombre conciso capitalizado (sin artículo inicial redundante para título)
            title_src = re.sub(r"^(?:la|el|los|las|un|una)\s+", "", purpose, flags=re.I).strip()
            activity_name = (title_src[:1].upper() + title_src[1:]) if title_src else "Sesión activa"
            return activity_name[:80], purpose[:140]
    return "Sesión activa", ""


class ChronosTimer:
    """Temporizador monotónico de alta precisión por sesión."""

    def __init__(self) -> None:
        self.timer_id: str = ""
        self.state: str = "idle"  # idle | running | paused | completed
        self.initial_duration_s: float = 0.0
        self.total_duration_s: float = 0.0
        self.anchor_mono: float = 0.0
        self.anchor_remaining_s: float = 0.0
        self.activity_name: str = "Sesión activa"
        self.purpose: str = ""
        self.view_mode: str = "fullscreen"  # fullscreen (centro holográfico 3D) | floating | minimized
        self.awaiting_decision: bool = False
        self.extension_count: int = 0
        self.completion_announced: bool = False

    def _now_remaining(self) -> float:
        if self.state == "running":
            dt = max(0.0, time.monotonic() - self.anchor_mono)
            rem = max(0.0, self.anchor_remaining_s - dt)
            if rem <= 0.0:
                self.state = "completed"
                self.anchor_remaining_s = 0.0
                self.anchor_mono = time.monotonic()
                self.awaiting_decision = True
            return rem
        if self.state == "paused":
            return max(0.0, self.anchor_remaining_s)
        return 0.0

    def is_active(self) -> bool:
        _ = self._now_remaining()
        return self.state in {"running", "paused", "completed"}

    def start(
        self,
        duration_s: float,
        *,
        purpose: str = "",
        activity_name: str = "",
        mode: str | None = None,
    ) -> dict[str, Any]:
        dur = max(1.0, min(float(duration_s), 12 * 3600.0))
        self.timer_id = f"chr-{uuid4().hex[:8]}"
        self.initial_duration_s = dur
        self.total_duration_s = dur
        self.anchor_remaining_s = dur
        self.anchor_mono = time.monotonic()
        self.state = "running"
        self.awaiting_decision = False
        self.completion_announced = False
        self.extension_count = 0
        clean_purpose = str(purpose or "").strip()
        clean_name = str(activity_name or "").strip()
        if not clean_name and clean_purpose:
            src = re.sub(r"^(?:la|el|los|las|un|una)\s+", "", clean_purpose, flags=re.I).strip()
            clean_name = (src[:1].upper() + src[1:]) if src else "Sesión activa"
        self.activity_name = clean_name or "Sesión activa"
        self.purpose = clean_purpose
        if mode in {"fullscreen", "floating", "minimized"}:
            self.view_mode = mode
        elif self.view_mode == "minimized":
            self.view_mode = "fullscreen"
        return self.status()

    def pause(self) -> dict[str, Any]:
        rem = self._now_remaining()
        if self.state == "running":
            self.anchor_remaining_s = rem
            self.anchor_mono = time.monotonic()
            self.state = "paused"
        return self.status()

    def resume(self) -> dict[str, Any]:
        if self.state == "paused" and self.anchor_remaining_s > 0:
            self.anchor_mono = time.monotonic()
            self.state = "running"
        return self.status()

    def extend(self, delta_s: float) -> dict[str, Any]:
        add = max(1.0, min(float(delta_s), 6 * 3600.0))
        rem = self._now_remaining()
        if self.state == "idle":
            return self.start(add, purpose=self.purpose, activity_name=self.activity_name)
        self.total_duration_s += add
        self.anchor_remaining_s = rem + add
        self.anchor_mono = time.monotonic()
        self.extension_count += 1
        self.awaiting_decision = False
        self.completion_announced = False
        if self.state == "completed":
            self.state = "running"
        return self.status()

    def restart(self) -> dict[str, Any]:
        dur = self.initial_duration_s if self.initial_duration_s > 0 else 300.0
        return self.start(dur, purpose=self.purpose, activity_name=self.activity_name, mode=self.view_mode)

    def set_mode(self, mode: str) -> dict[str, Any]:
        if mode in {"fullscreen", "floating", "minimized"}:
            self.view_mode = mode
        return self.status()

    def mark_completed(self) -> dict[str, Any]:
        if self.state in {"running", "paused"}:
            self.anchor_remaining_s = 0.0
            self.anchor_mono = time.monotonic()
            self.state = "completed"
            self.awaiting_decision = True
        return self.status()

    def stop(self) -> dict[str, Any]:
        self.state = "idle"
        self.anchor_remaining_s = 0.0
        self.anchor_mono = time.monotonic()
        self.awaiting_decision = False
        self.completion_announced = False
        return self.status()

    def completion_prompt(self) -> str:
        """Genera la pregunta natural contextual al finalizar el tiempo."""
        p = (self.purpose or "").strip()
        if p:
            low = p.lower()
            if re.match(r"^(?:evaluar|estudiar|resolver|practicar|analizar|revisar|hacer|completar|trabajar|preparar)\b", low):
                return f"Jefe, hemos completado el tiempo para {p}. ¿Desea extender la sesión o darla por terminada?"
            clean_p = re.sub(r"^(?:la|el)\s+", "", p, flags=re.I).strip()
            return f"Jefe, hemos completado el tiempo de {clean_p}. ¿Desea extender la sesión o darla por terminada?"
        if self.activity_name and self.activity_name.lower() != "sesión activa":
            return f"Jefe, hemos completado el tiempo de {self.activity_name.lower()}. ¿Desea extender la sesión o darla por terminada?"
        return "Jefe, hemos completado el tiempo de la sesión. ¿Desea extender la sesión o darla por terminada?"

    def spoken_status(self) -> str:
        st = self.status()
        if st["state"] == "idle":
            return "No hay ningún contador activo en este momento."
        if st["state"] == "completed":
            return self.completion_prompt()
        rem_txt = format_spoken_duration(st["remaining_s"])
        ctx = f" para {self.purpose}" if self.purpose else ""
        if st["state"] == "paused":
            return f"El contador está pausado con {rem_txt} restantes{ctx}."
        return f"Quedan {rem_txt}{ctx}."

    def status(self) -> dict[str, Any]:
        rem = self._now_remaining()
        tot = max(1.0, self.total_duration_s) if self.total_duration_s > 0 else 1.0
        elapsed = max(0.0, self.total_duration_s - rem) if self.state != "idle" else 0.0
        pct = min(100.0, max(0.0, (elapsed / tot) * 100.0)) if self.state != "idle" else 0.0
        if self.state == "completed":
            pct = 100.0
        return {
            "timer_id": self.timer_id,
            "state": self.state,
            "initial_duration_s": round(self.initial_duration_s, 2),
            "total_duration_s": round(self.total_duration_s, 2),
            "remaining_s": round(rem, 3),
            "elapsed_s": round(elapsed, 3),
            "progress_pct": round(pct, 1),
            "remaining_clock": format_clock(rem),
            "elapsed_clock": format_clock(elapsed),
            "activity_name": self.activity_name,
            "purpose": self.purpose,
            "view_mode": self.view_mode,
            "awaiting_decision": self.awaiting_decision,
            "extension_count": self.extension_count,
            "server_epoch_ms": int(time.time() * 1000),
            "completion_message": self.completion_prompt() if self.state == "completed" else "",
        }


def parse_chronos_command(text: str, *, chronos_state: dict[str, Any] | None = None) -> dict[str, Any] | None:
    """Enrutador determinista local de SERAPH Chronos (Sección 1 y 4)."""
    q = _norm(text)
    if not q or len(q) > 320:
        return None

    st = chronos_state or {}
    c_state = str(st.get("state") or "idle")
    awaiting = bool(st.get("awaiting_decision"))
    is_live = c_state in {"running", "paused", "completed"}

    # 1. Consultar tiempo restante («¿Cuánto tiempo nos queda?», «¿Cuánto falta?»)
    if re.search(
        r"\b(?:cuanto\s+(?:tiempo\s+)?(?:nos\s+)?(?:queda|falta)|"
        r"que\s+tiempo\s+(?:nos\s+)?queda|"
        r"estado\s+del\s+(?:contador|temporizador|chronos)|"
        r"como\s+va\s+el\s+(?:contador|temporizador))\b",
        q,
    ):
        return {
            "action": "chronos_status",
            "intent_class": "SHORT_ANSWER",
            "requires_ack": False,
        }

    # 2. Minimizar / Maximizar / Pantalla completa / Flotante
    if re.search(r"\b(?:minimiza|minimizar|encoge|haz\s+pequeno|reduce)\s+(?:el\s+)?(?:contador|temporizador|reloj|chronos)\b", q):
        return {
            "action": "chronos_mode",
            "mode": "minimized",
            "intent_class": "ACTION",
            "requires_ack": True,
            "reply": "Contador minimizado.",
        }
    if re.search(
        r"\b(?:(?:pon|ponme|abre|muestra|pasa|centra)\s+(?:el\s+)?(?:contador|temporizador|chronos)\s+(?:en\s+)?(?:pantalla\s+completa|el\s+centro|centro|holograma)|"
        r"(?:maximiza|maximizar|agranda|expande|centra)\s+(?:el\s+)?(?:contador|temporizador|chronos))\b",
        q,
    ):
        return {
            "action": "chronos_mode",
            "mode": "fullscreen",
            "intent_class": "ACTION",
            "requires_ack": True,
            "reply": "Contador en el centro.",
        }
    if re.search(
        r"\b(?:(?:pon|muestra|abre|restaura)\s+(?:el\s+)?(?:contador|temporizador|chronos)\s+en\s+ventana\s+flotante|"
        r"ventana\s+flotante\s+del\s+(?:contador|temporizador))\b",
        q,
    ) and not parse_spanish_duration_seconds(q)[0]:
        return {
            "action": "chronos_mode",
            "mode": "floating",
            "intent_class": "ACTION",
            "requires_ack": True,
            "reply": "Contador en ventana flotante.",
        }
    if re.search(
        r"\b(?:(?:pon|muestra|abre|restaura)\s+(?:el\s+)?(?:contador|temporizador|chronos))\b",
        q,
    ) and not parse_spanish_duration_seconds(q)[0]:
        return {
            "action": "chronos_mode",
            "mode": "fullscreen",
            "intent_class": "ACTION",
            "requires_ack": True,
            "reply": "Contador visible.",
        }

    # 3. Pausar contador explícito
    if re.search(r"\b(?:pausa|pausar|deten\s+un\s+momento)\s+(?:el\s+)?(?:contador|temporizador|reloj|chronos)\b", q):
        return {
            "action": "chronos_pause",
            "intent_class": "ACTION",
            "requires_ack": True,
            "reply": "Contador pausado.",
        }

    # 4. Reanudar / Continuar contador explícito (o «Continúa» cuando el contador está pausado)
    if re.search(r"\b(?:continua|continuar|reanuda|reanudar|sigue|retoma)\s+(?:el\s+)?(?:contador|temporizador|reloj|chronos)\b", q) or (
        c_state == "paused" and re.fullmatch(r"(?:continua|continuar|reanuda|reanudar|sigue)", q)
    ):
        return {
            "action": "chronos_resume",
            "intent_class": "ACTION",
            "requires_ack": True,
            "reply": "Contador reanudado.",
        }

    # 5. Reiniciar contador
    if re.search(r"\b(?:reinicia|reiniciar|resetea|empieza\s+de\s+nuevo)\s+(?:el\s+)?(?:contador|temporizador|reloj|chronos)\b", q):
        return {
            "action": "chronos_restart",
            "intent_class": "ACTION",
            "requires_ack": True,
            "reply": "Contador reiniciado.",
        }

    # 6. Terminar sesión / detener contador
    if re.search(
        r"\b(?:termina(?:r)?\s+(?:la\s+sesion|(?:el\s+)?(?:contador|temporizador|reloj|chronos))|"
        r"finaliza(?:r)?\s+(?:la\s+sesion|(?:el\s+)?(?:contador|temporizador|reloj|chronos))|"
        r"da(?:r(?:lo|la|le)?)?\s+(?:la\s+sesion\s+)?por\s+terminad[oa]|"
        r"demos(?:lo|la|le)?\s+por\s+terminad[oa]|"
        r"(?:deten|detener|para|parar|cancela|cancelar|cierra|cerrar|apaga|apagar|quita|quitar|borra|borrar)\s+(?:el\s+)?(?:contador|temporizador|reloj|chronos))\b",
        q,
    ) or ((is_live or awaiting) and re.fullmatch(r"(?:terminamos|listo\s+terminamos|ya\s+terminamos|darla\s+por\s+terminada|darlo\s+por\s+terminado|demosle\s+por\s+terminado|demoslo\s+por\s+terminado|terminala|terminalo|finaliza(?:r)?\s+la\s+sesion)", q)):
        return {
            "action": "chronos_stop",
            "intent_class": "ACTION",
            "requires_ack": True,
            "reply": "Sesión terminada.",
        }

    # 7. Extender o reajustar duración de contador activo («Añade cinco minutos más», «Redúcelo a 30 segundos», «Cámbialo a 3 minutos»)
    dur_s, _ = parse_spanish_duration_seconds(q)
    if dur_s is not None:
        is_extend = bool(
            re.search(r"\b(?:anade|anadir|agrega|agregar|suma|sumar|extiende(?:lo|la)?|extender|alarga(?:lo)?|aumenta|dame\s+.*\s+mas|pon(?:le)?\s+.*\s+mas)\b", q)
            or (is_live and re.search(r"\bmas\b", q) and not re.search(r"\b(?:pon\s+un|inicia|crea|nuevo)\b", q))
            or (awaiting and re.fullmatch(r"(?:dame\s+|pon\s+)?[\w\s.,]+\s+(?:horas?|minutos?|mins?|segundos?|segs?)(?:\s+mas)?", q))
        )
        if is_extend:
            return {
                "action": "chronos_extend",
                "duration_s": dur_s,
                "intent_class": "ACTION",
                "requires_ack": True,
                "reply": f"Añadidos {format_spoken_duration(dur_s)}.",
            }

        is_resize = bool(
            is_live
            and re.search(
                r"\b(?:reduce(?:lo|la)?|reducir(?:lo)?|baja(?:lo)?|cambia(?:lo)?|ajusta(?:lo)?|pon(?:lo)?|deja(?:lo)?)\s+(?:a|en)\b",
                q,
            )
        )
        if is_resize:
            act_name, purpose = extract_activity_and_purpose(text)
            keep_name = act_name if purpose else str(st.get("activity_name") or "Sesión activa")
            keep_purpose = purpose if purpose else str(st.get("purpose") or "")
            dur_spoken = format_spoken_duration(dur_s)
            return {
                "action": "chronos_start",
                "duration_s": dur_s,
                "activity_name": keep_name,
                "purpose": keep_purpose,
                "mode": str(st.get("view_mode") or "fullscreen"),
                "intent_class": "ACTION",
                "requires_ack": True,
                "reply": f"Contador ajustado a {dur_spoken}.",
            }

        # 8. Iniciar nuevo temporizador («Pon un contador de 15 minutos para...», «Dame 20 minutos para...»)
        is_start = bool(
            re.search(
                r"\b(?:contador|temporizador|cronometro|chronos|alarma|cuenta\s+regresiva)\b|"
                r"^(?:dame|pon(?:me)?|inicia|activa|programa|configura|arranca|quiero)\s+",
                q,
            )
        )
        if is_start:
            act_name, purpose = extract_activity_and_purpose(text)
            if re.search(r"\b(?:flotante|esquina|a\s+un\s+lado)\b", q):
                mode = "floating"
            elif re.search(r"\bminimizad[oa]\b", q):
                mode = "minimized"
            else:
                mode = "fullscreen"
            dur_spoken = format_spoken_duration(dur_s)
            short_ctx = f" para {purpose}" if (purpose and len(purpose) <= 44) else ""
            return {
                "action": "chronos_start",
                "duration_s": dur_s,
                "activity_name": act_name,
                "purpose": purpose,
                "mode": mode,
                "intent_class": "ACTION",
                "requires_ack": True,
                "reply": f"Contador de {dur_spoken} iniciado{short_ctx}.",
            }

    return None
