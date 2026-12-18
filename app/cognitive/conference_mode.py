"""SERAPH CONFERENCE Mode — Asistencia pasiva de alta precisión para exposiciones científicas (Sección 7).

Comportamiento obligatorio en modo CONFERENCE (independiente del modo conversacional ordinario):
1. Jamás intervenir verbalmente sin autorización explícita de Juan (nombre «SERAPH, ...»,
   «SERAPH, intervén», push-to-talk o botón directo).
2. Ignorar automáticamente preguntas o comentarios de terceros / audiencia sin disparar
   órdenes ni interrumpir la exposición, pero conservando contexto pasivo reciente para
   responder con rigor si Juan luego dice «SERAPH, intervén» o «SERAPH, responde esa objeción».
3. Permitir trabajo silencioso (voz silenciada) con indicador visual discreto de resultados
   listos (ecuaciones, demostraciones, simulaciones) sin efectos visuales distractores.
4. Interrupción manual inmediata (< 50 ms vía botón o tecla Esc).
5. Conservar toda la personalidad de SERAPH, su relación con Juan y rigor científico crítico
   (jamás aprobar automáticamente la hipótesis del campo Phi).
"""
from __future__ import annotations

import re
import time
import unicodedata
from dataclasses import asdict, dataclass, field
from typing import Any


CONFERENCE_SYSTEM_DIRECTIVE = (
    "\n[MODO CONFERENCIA CIENTÍFICA ACTIVO (exposición ante especialistas en física):\n"
    "- Has sido invocado explícitamente por Juan durante su ponencia.\n"
    "- Mantén un tono sereno, preciso, técnico y seguro (conservando tu identidad SERAPH y tu alianza con Juan, "
    "sin teatralidad ni muletillas informales innecesarias frente al comité).\n"
    "- Si piden una explicación técnica, conserva toda la profundidad matemática y física.\n"
    "- RIGOR EPISTÉMICO ESTRICTO: jamás valides automáticamente la hipótesis del campo escalar φ como teoría demostrada; "
    "distingue claramente conocimiento establecido (RG / QFT), hipótesis exploratoria, supuestos, derivaciones, "
    "resultados numéricos verificados y limitaciones abiertas (espín 0 vs espín 2, renormalización, alcance Yukawa).]"
)

_ACTIVATE_CONF_RE = re.compile(
    r"\b(?:activa(?:r)?\s+(?:el\s+)?modo\s+conferencia|entra(?:r)?\s+(?:en|al)\s+modo\s+conferencia|"
    r"modo\s+conferencia\s+(?:on|activo|activado)|modo\s+exposici[oó]n|"
    r"no\s+(?:puedes?|vayas\s+a)\s+(?:meter\s+la\s+cucharada|intervenir)\s+sino\s+cuando\s+(?:yo\s+)?(?:te|le)\s+(?:diga|llame)|"
    r"no\s+intervengas\s+sin\s+(?:que\s+te\s+llame|mi\s+autorizaci[oó]n)|"
    r"activar?\s+silencio\s+operacional\s+de\s+conferencia|enable\s+conference\s+mode)\b",
    re.I,
)

_DEACTIVATE_CONF_RE = re.compile(
    r"\b(?:desactiva(?:r)?\s+(?:el\s+)?modo\s+conferencia|sal(?:ir)?\s+del\s+modo\s+conferencia|"
    r"modo\s+conferencia\s+(?:off|apagado|desactivado)|termina(?:r)?\s+(?:el\s+)?modo\s+conferencia|"
    r"vuelve\s+al\s+modo\s+(?:normal|conversacional)|disable\s+conference\s+mode)\b",
    re.I,
)

_EXPLICIT_WAKE_PREFIX_RE = re.compile(
    r"^[¿¡\s]*(?:(?:oye|hey|hola|bueno|ahora|por\s+favor|ok(?:ay)?|listo)[,\s]+)*"
    r"(?:seraph|seraf|serap)\b[\s,:;.!?-]*",
    re.I,
)

_EXPLICIT_INTERVENE_ANYWHERE_RE = re.compile(
    r"\b(?:seraph|seraf|serap)\s*[,.:;]?\s*(?:interv[eé]n|responde|explica|muestra|abre|simula|calcula|"
    r"deriva|formula|adelante|tu\s+turno|por\s+favor|ay[uú]dame|contesta|proyecta|aclara|speak|respond|show)\b|"
    r"\b(?:interv[eé]n|adelante|tu\s+turno|responde)\s*[,.:;]?\s*(?:seraph|seraf|serap)\b",
    re.I,
)

_SILENT_WORK_REQ_RE = re.compile(
    r"\b(?:en\s+silencio|sin\s+hablar|sin\s+voz|solo\s+(?:en\s+pantalla|muestra|prepara)|silenciosamente|silently)\b",
    re.I,
)

_SPEAK_EXPLICIT_RE = re.compile(
    r"\b(?:interv[eé]n|responde|habla|di(?:les|me)?|explica(?:les|nos|me)?|contesta|speak|respond|explain)\b",
    re.I,
)


def _fold(text: str) -> str:
    return "".join(
        c for c in unicodedata.normalize("NFD", str(text or "").strip())
        if not unicodedata.combining(c)
    ).lower()


_ENTER_SILENT_LISTENING_RE = re.compile(
    r"\b(?:quiero\s+que\s+te\s+calles|c[aá]llate(?:\s+un\s+momento)?|haz\s+silencio|"
    r"qu[eé]date\s+callado(?:\s+hasta\s+(?:que\s+)?(?:vuelva\s+a\s+dirigirme\s+a\s+ti|te\s+llame|te\s+hable|te\s+diga|nueva\s+orden))?|"
    r"guarda\s+silencio(?:\s+(?:por\s+favor|un\s+momento|hasta\s+(?:que\s+)?(?:te\s+llame|vuelva\s+a\s+(?:hablarte|dirigirme)|te\s+diga|nueva\s+orden)))?|"
    r"mant[eé]n\s+silencio(?:\s+hasta\s+(?:que\s+)?(?:te\s+llame|vuelva\s+a\s+(?:hablarte|dirigirme)|te\s+diga|nueva\s+orden))?|"
    r"no\s+hables\s+hasta\s+(?:que\s+)?(?:te\s+llame|te\s+diga|vuelva\s+a\s+(?:hablarte|dirigirme)|nueva\s+orden)|"
    r"silencio\s+hasta\s+(?:que\s+)?(?:te\s+llame|vuelva\s+a\s+(?:hablarte|dirigirme)|nueva\s+orden)|"
    r"activa(?:r)?\s+(?:el\s+)?modo\s+(?:de\s+)?escucha\s+silenciosa|"
    r"stay\s+quiet(?:\s+until\s+i\s+(?:call|talk\s+to|address)\s+you)?|silent\s+listening\s+mode)\b",
    re.I,
)

_RESTORE_SPEECH_FROM_SILENT_RE = re.compile(
    r"\b(?:quiero\s+que\s+hables|desil[eé]nciate|vuelve\s+a\s+hablar|ya\s+puedes\s+hablar|puedes\s+volver\s+a\s+hablar|"
    r"sal(?:ir)?\s+del\s+(?:modo\s+)?silencio|desactiva(?:r)?\s+(?:el\s+)?(?:modo\s+)?(?:silencio|escucha\s+silenciosa)|"
    r"necesito\s+que\s+me\s+ayudes|hablemos\s+normal|vuelve\s+al\s+modo\s+normal|"
    r"you\s+can\s+talk\s+again|resume\s+speaking|exit\s+silent\s+mode)\b",
    re.I,
)

_SINGLE_TURN_SILENT_WAKE_RE = re.compile(
    r"\b(?:mu[eé]strame\s+el\s+resultado|dime\s+solo|responde\s+(?:solo|esta\s+pregunta)|"
    r"solo\s+dime|una\s+sola\s+cosa|mu[eé]strame\s+solo)\b",
    re.I,
)


def split_voice_restore(text: str) -> tuple[bool, str]:
    """Separar la reactivación de la orden adjunta sin perder sus argumentos."""
    raw = text.strip()
    directed = _EXPLICIT_WAKE_PREFIX_RE.match(raw)
    body = raw[directed.end():] if directed else raw
    match = _RESTORE_SPEECH_FROM_SILENT_RE.match(body)
    if not match or (not directed and not re.match(r"desil[eé]nciate\b", body, re.I)):
        return False, raw
    rest = body[match.end():].strip(" ,.:;!?¿¡")
    rest = re.sub(r"^(?:otra vez|de nuevo|por favor|ahora|ya)\b[ ,.:;!?]*", "", rest, flags=re.I)
    rest = re.sub(r"^(?:y|e)\s+", "", rest, flags=re.I)
    return True, rest


def parse_silent_listening_command(text: str) -> dict[str, Any] | None:
    """Detecta órdenes naturales para activar o desactivar el modo persistente SILENT_LISTENING (Sección 12)."""
    raw = str(text or "").strip()
    if not raw:
        return None
    if _ENTER_SILENT_LISTENING_RE.search(raw):
        return {
            "action": "silent_listening_mode",
            "enabled": True,
            "reply": "Entendido, permaneceré en escucha silenciosa hasta que vuelvas a dirigirte a mí.",
        }
    restores, rest = split_voice_restore(raw)
    if restores and not rest:
        return {
            "action": "silent_listening_mode",
            "enabled": False,
            "reply": "Listo, volvemos a conversación normal. ¿En qué trabajamos?",
        }
    return None


def parse_conference_command(text: str) -> dict[str, Any] | None:
    """Detecta comandos explícitos para activar/desactivar el modo CONFERENCE o SILENT_LISTENING por voz o texto."""
    raw = str(text or "").strip()
    if not raw:
        return None
    sl = parse_silent_listening_command(raw)
    if sl is not None:
        return sl
    if _DEACTIVATE_CONF_RE.search(raw):
        return {
            "action": "conference_mode",
            "enabled": False,
            "silent_work": False,
            "reply": "Modo conferencia desactivado. Volvemos a conversación normal.",
        }
    if _ACTIVATE_CONF_RE.search(raw):
        silent = bool(re.search(r"\b(silencio|sin\s+voz|mudo|callado)\b", raw, re.I))
        return {
            "action": "conference_mode",
            "enabled": True,
            "silent_work": silent,
            "reply": (
                "Modo conferencia activado en silencio operacional. Solo intervendré cuando me llames explícitamente o pulses el botón."
                if silent
                else "Modo conferencia activado. Escucharé el contexto en silencio y solo intervendré cuando digas «SERAPH, intervén» o me lo pidas directamente."
            ),
        }
    return None


@dataclass
class PassiveNote:
    note_id: str
    text: str
    ts: float = field(default_factory=time.time)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class ReadyResultNotice:
    result_id: str
    title: str
    summary: str
    kind: str = "analysis"
    created_at: float = field(default_factory=time.time)
    seen: bool = False

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


class ConferenceModeController:
    """Controla el estado y las reglas estrictas del modo CONFERENCE por sesión."""

    def __init__(self) -> None:
        self.enabled: bool = False
        self.silent_listening: bool = False
        self.silent_work: bool = False
        self.ptt_active: bool = False
        self.topic: str = "Exposición científica"
        self.activated_at: float = 0.0
        self.ignored_count: int = 0
        self.interventions_count: int = 0
        self.passive_notes: list[PassiveNote] = []
        self.ready_results: list[ReadyResultNotice] = []
        self._note_seq: int = 0

    @property
    def is_gated(self) -> bool:
        return bool(self.enabled or self.silent_listening)

    def configure(
        self,
        *,
        enabled: bool | None = None,
        silent_listening: bool | None = None,
        silent_work: bool | None = None,
        topic: str | None = None,
        ptt_active: bool | None = None,
    ) -> dict[str, Any]:
        if enabled is not None:
            self.enabled = bool(enabled)
            if self.enabled and not self.activated_at:
                self.activated_at = time.time()
            elif not self.enabled:
                self.ptt_active = False
        if silent_listening is not None:
            self.silent_listening = bool(silent_listening)
            if self.silent_listening:
                self.ptt_active = False
            if self.silent_listening and not self.activated_at:
                self.activated_at = time.time()
        if silent_work is not None:
            self.silent_work = bool(silent_work)
        if topic is not None and str(topic).strip():
            self.topic = str(topic).strip()[:140]
        if ptt_active is not None:
            self.ptt_active = bool(ptt_active)
        return self.snapshot()

    def record_passive_context(self, text: str) -> PassiveNote | None:
        clean = re.sub(r"\s+", " ", str(text or "")).strip()
        if not clean:
            return None
        self._note_seq += 1
        note = PassiveNote(note_id=f"conf-{self._note_seq:03d}", text=clean[:500])
        self.passive_notes.append(note)
        if len(self.passive_notes) > 20:
            self.passive_notes = self.passive_notes[-20:]
        return note

    def push_ready_result(self, *, result_id: str, title: str, summary: str, kind: str = "analysis") -> dict[str, Any]:
        item = ReadyResultNotice(
            result_id=result_id,
            title=str(title or "Resultado listo")[:100],
            summary=str(summary or "")[:240],
            kind=kind,
        )
        self.ready_results.append(item)
        if len(self.ready_results) > 10:
            self.ready_results = self.ready_results[-10:]
        return item.to_dict()

    def mark_results_seen(self) -> None:
        for r in self.ready_results:
            r.seen = True

    def build_context_block(self) -> str:
        if not self.enabled:
            return ""
        parts = [CONFERENCE_SYSTEM_DIRECTIVE]
        if self.topic:
            parts.append(f"[Tema de la exposición: {self.topic}]")
        if self.passive_notes:
            recent_lines = "\n".join(f"- {n.text}" for n in self.passive_notes[-5:])
            parts.append(
                "[Contexto reciente captado pasivamente en sala (NO responder a esto salvo que Juan lo pida; "
                "útil si Juan dice «responde esa pregunta» o «intervén»):\n"
                + recent_lines
                + "]"
            )
        return "\n".join(parts)

    def evaluate_input(
        self,
        text: str,
        *,
        source: str = "voice",  # voice | ptt | button | text
        audio_muted: bool = False,
        dry_run: bool = False,
    ) -> dict[str, Any]:
        """Decide si SERAPH puede responder y si puede hablar en voz alta (CONFERENCE y SILENT_LISTENING).

        Con `dry_run=True` (para transcripciones parciales), aplica exactamente la misma
        decisión contextual sin incrementar contadores ni mutar estado persistente.
        """
        raw = str(text or "").strip()

        # Compuerta persistente SILENT_LISTENING independiente (Sección 12)
        if self.silent_listening:
            wants_silent = bool(_SILENT_WORK_REQ_RE.search(raw))
            if source in {"ptt", "button"} or self.ptt_active:
                if not dry_run:
                    self.interventions_count += 1
                return {
                    "allow_response": True,
                    "allow_speech": (not audio_muted) and (not wants_silent),
                    "effective_text": raw,
                    "stored_passive": False,
                    "restored_normal": False,
                    "single_turn_wake": True,
                    "reason": "silent_listening_ptt_wake",
                }
            if source == "text":
                # Entrada escrita explícita del usuario responde en pantalla sin violar silencio vocal salvo que pida restaurar
                restores = bool(_RESTORE_SPEECH_FROM_SILENT_RE.search(raw))
                if restores and not dry_run:
                    self.silent_listening = False
                if not dry_run:
                    self.interventions_count += 1
                return {
                    "allow_response": True,
                    "allow_speech": (not audio_muted) and restores,
                    "effective_text": raw,
                    "stored_passive": False,
                    "restored_normal": restores,
                    "single_turn_wake": not restores,
                    "reason": "silent_listening_text_restored" if restores else "silent_listening_text_silent",
                }
            wake_command, remainder = split_voice_restore(raw)
            has_wake = bool(wake_command or _EXPLICIT_WAKE_PREFIX_RE.search(raw) or _EXPLICIT_INTERVENE_ANYWHERE_RE.search(raw))
            if not has_wake:
                if not dry_run:
                    self.ignored_count += 1
                    self.record_passive_context(raw)
                return {
                    "allow_response": False,
                    "allow_speech": False,
                    "effective_text": "",
                    "stored_passive": not dry_run,
                    "restored_normal": False,
                    "single_turn_wake": False,
                    "reason": "silent_listening_ignored",
                }
            if not dry_run:
                self.interventions_count += 1
            stripped = remainder if wake_command else _EXPLICIT_WAKE_PREFIX_RE.sub("", raw).strip(" ,.:;!?")
            is_single_turn = bool(_SINGLE_TURN_SILENT_WAKE_RE.search(raw)) and not bool(_RESTORE_SPEECH_FROM_SILENT_RE.search(raw))
            restores = bool(_RESTORE_SPEECH_FROM_SILENT_RE.search(raw))
            if restores and not dry_run:
                self.silent_listening = False
            return {
                "allow_response": True,
                "allow_speech": (not audio_muted) and (not wants_silent),
                "effective_text": stripped or raw,
                "stored_passive": False,
                "restored_normal": restores,
                "single_turn_wake": is_single_turn or (not restores),
                "reason": "silent_listening_restored_normal" if restores else "silent_listening_single_turn_wake",
            }

        if not self.enabled:
            return {
                "allow_response": True,
                "allow_speech": (not audio_muted),
                "effective_text": raw,
                "stored_passive": False,
                "restored_normal": False,
                "single_turn_wake": False,
                "reason": "conference_disabled",
            }

        wants_silent = bool(_SILENT_WORK_REQ_RE.search(raw))
        explicit_speak = bool(_SPEAK_EXPLICIT_RE.search(raw))

        # 1. Activación explícita mediante Push-to-Talk o botón de conferencia
        if source in {"ptt", "button"} or self.ptt_active:
            if not dry_run:
                self.interventions_count += 1
            allow_voice = (not audio_muted) and (not wants_silent) and ((not self.silent_work) or explicit_speak)
            return {
                "allow_response": True,
                "allow_speech": allow_voice,
                "effective_text": raw,
                "stored_passive": False,
                "reason": f"conference_explicit_{source}",
            }

        # 2. Entrada manual por teclado de Juan (silenciosa por defecto en sala para no interrumpir ponencia)
        if source == "text":
            if not dry_run:
                self.interventions_count += 1
            allow_voice = (not audio_muted) and (not wants_silent) and explicit_speak and (not self.silent_work)
            return {
                "allow_response": True,
                "allow_speech": allow_voice,
                "effective_text": raw,
                "stored_passive": False,
                "reason": "conference_manual_text",
            }

        # 3. Voz ambiental / micrófono: exigir dirección EXPLÍCITA a SERAPH («SERAPH, intervén», «SERAPH, ...»)
        has_wake = bool(_EXPLICIT_WAKE_PREFIX_RE.search(raw) or _EXPLICIT_INTERVENE_ANYWHERE_RE.search(raw))
        if not has_wake:
            # Discurso de la exposición o pregunta de terceros -> NO responder ni hablar; guardar contexto pasivo
            if not dry_run:
                self.ignored_count += 1
                self.record_passive_context(raw)
            return {
                "allow_response": False,
                "allow_speech": False,
                "effective_text": "",
                "stored_passive": not dry_run,
                "reason": "conference_passive_non_addressed",
            }

        # Dirección explícita a SERAPH confirmada
        if not dry_run:
            self.interventions_count += 1
        stripped = _EXPLICIT_WAKE_PREFIX_RE.sub("", raw).strip(" ,.:;!?")
        # Si Juan solo dijo «SERAPH, intervén» o «SERAPH, responde», enlazar con el último contexto pasivo captado
        if re.fullmatch(r"(?:interv[eé]n|adelante|tu\s+turno|responde|contesta|habla)?", _fold(stripped)):
            if self.passive_notes:
                last_note = self.passive_notes[-1].text
                stripped = f"Intervén brevemente y con rigor técnico respecto a lo último planteado en sala: «{last_note}»"
            else:
                stripped = "Juan te dio la palabra en la conferencia. Saluda brevemente al auditorio y queda listo para la consulta técnica."

        allow_voice = (not audio_muted) and (not wants_silent) and ((not self.silent_work) or explicit_speak)
        return {
            "allow_response": True,
            "allow_speech": allow_voice,
            "effective_text": stripped or raw,
            "stored_passive": False,
            "reason": "conference_explicit_wake",
        }

    def snapshot(self) -> dict[str, Any]:
        unseen = sum(1 for r in self.ready_results if not r.seen)
        mode_str = "CONFERENCE" if self.enabled else ("SILENT_LISTENING" if self.silent_listening else "NORMAL")
        return {
            "enabled": self.enabled,
            "silent_listening": self.silent_listening,
            "mode": mode_str,
            "silent_work": self.silent_work,
            "ptt_active": self.ptt_active,
            "topic": self.topic,
            "activated_at": self.activated_at,
            "ignored_count": self.ignored_count,
            "interventions_count": self.interventions_count,
            "passive_notes_count": len(self.passive_notes),
            "latest_passive_note": self.passive_notes[-1].text if self.passive_notes else "",
            "ready_results": [r.to_dict() for r in self.ready_results[-5:]],
            "unseen_results_count": unseen,
        }
