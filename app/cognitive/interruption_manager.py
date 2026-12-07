"""Árbitro inteligente de interrupciones (Sección 5 — InterruptionManager).

Clasifica cualquier actividad acústica o intervención recibida mientras SERAPH está hablando
o ejecutando tareas cognitivas/herramientas y decide QUÉ subsistema concreto debe modificarse,
sin destruir jamás tareas científicas activas por ruido, silenciamiento de voz o preguntas breves.

Categorías canónicas:
- STOP_SPEECH: detener/silenciar únicamente la reproducción de voz (`AudioOutputManager`).
- PAUSE_PRESENTATION: pausar explicación y animaciones sin cancelar el cálculo.
- CANCEL_TASK: cancelar una tarea cognitiva específica.
- CANCEL_ALL: cancelar todas las tareas activas y la voz cuando se solicita explícitamente.
- ADD_INFORMATION: añadir una condición/hipótesis a la tarea en ejecución (invalidación selectiva).
- MODIFY_TASK: modificar parámetros o enfoque de la tarea en ejecución.
- NEW_CONVERSATION: responder a otra interacción compatible concurrentemente sin destruir tareas.
- BACKGROUND_NOISE: ignorar ruido ambiental (lavadora, ventilador, zumbido).
- NONVERBAL_SOUND: ignorar tos, bostezos, respiración, golpes o muletillas sin intención comunicativa.
"""
from __future__ import annotations

import re
import unicodedata
from dataclasses import asdict, dataclass
from typing import Any

from .audio_filters import AudioClassification

INTERRUPTION_INTENTS = (
    "STOP_SPEECH",
    "PAUSE_PRESENTATION",
    "CANCEL_TASK",
    "CANCEL_ALL",
    "ADD_INFORMATION",
    "MODIFY_TASK",
    "NEW_CONVERSATION",
    "BACKGROUND_NOISE",
    "NONVERBAL_SOUND",
)

_NONVERBAL_TEXT_SET = {
    "", "eh", "em", "ah", "hm", "hmm", "mm", "mmm", "uh", "um", "uhm",
    "uff", "uf", "ay", "oh", "shh", "cof", "ajam", "aja", "silencio",
}

_STOP_SPEECH_ONLY_RE = re.compile(
    r"\b(?:deja\s+de\s+hablar|silencia\s+la\s+voz|solo\s+silencio|silencio\s+pero\s+sigue|"
    r"calla(?:te)?\s+pero\s+(?:sigue|termina|continua)|no\s+hables\s+(?:pero|y\s+sigue)|"
    r"stop\s+speaking\s+but|mute\s+(?:voice|yourself)|quiet\s+while\s+you\s+work|"
    r"sigue\s+calculando\s+en\s+silencio|sin\s+voz\s+pero\s+sigue)\b",
    re.I,
)

_STOP_SPEECH_SIMPLE_RE = re.compile(
    r"^(?:silencia(?:te)?|silencio|calla(?:te)?|mute|quiet|stop\s+talking|deja\s+de\s+hablar)$",
    re.I,
)

_PAUSE_PRESENTATION_RE = re.compile(
    r"\b(?:pausa(?:\s+la\s+explicacion|\s+un\s+momento|\s+todo)?|espera\s+un\s+momento|"
    r"aguanta\s+un\s+segundo|un\s+momento\s+por\s+favor|pause(?:\s+the\s+explanation)?|hold\s+on)\b",
    re.I,
)

_CANCEL_ALL_RE = re.compile(
    r"\b(?:cancela\s+todo|deten\s+todo|para\s+todo|aborta\s+todo|detente\s+del\s+todo|"
    r"cancel\s+everything|stop\s+everything|abort\s+all)\b",
    re.I,
)

_CANCEL_TASK_RE = re.compile(
    r"\b(?:cancela(?:\s+la\s+simulacion|\s+el\s+calculo|\s+la\s+tarea|\s+esa\s+tarea|\s+eso)?|"
    r"deten\s+(?:la\s+simulacion|el\s+calculo|esa\s+tarea)|aborta\s+(?:la\s+simulacion|la\s+tarea)|"
    r"cancel\s+(?:the\s+)?(?:simulation|task|calculation))\b",
    re.I,
)

_ADD_INFO_RE = re.compile(
    r"\b(?:(?:espera[,\s]+)?(?:anade|agrega|incluye|incorpora|ten\s+en\s+cuenta|considera\s+tambien|"
    r"tambien\s+(?:anade|agrega|incluye|verifica|calcula|analiza|estudia)|"
    r"add\s+(?:also|the)|also\s+(?:include|consider|check|add)))\b",
    re.I,
)

_MODIFY_TASK_RE = re.compile(
    r"\b(?:cambia(?:\s+el|\s+la|\s+los)?|modifica(?:\s+el|\s+la)?|ajusta(?:\s+el|\s+la)?|"
    r"reemplaza|en\s+vez\s+de|en\s+lugar\s+de|mejor\s+usa|usa\s+(?:un\s+)?paso|"
    r"change\s+the|modify\s+the|update\s+the|instead\s+of)\b",
    re.I,
)

_CONTINUE_TASK_RE = re.compile(
    r"\b(?:continua|sigue\s+explicando|reanuda|no\s+te\s+preocupes.*continua|resume|keep\s+going)\b",
    re.I,
)


def _fold(text: str) -> str:
    clean = "".join(
        c for c in unicodedata.normalize("NFD", str(text or "").strip())
        if not unicodedata.combining(c)
    )
    clean = re.sub(r"^[¿¡\s]+", "", clean)
    clean = re.sub(r"^(?:hola\s+|oye\s+|hey\s+|ok(?:ay)?\s+)?seraph\s*[,.:;!¡¿?]*\s*", "", clean, flags=re.I)
    return re.sub(r"[¿?¡!.,;]+$", "", clean).strip().lower()


@dataclass
class InterruptionDecision:
    intent: str
    stop_speech: bool = False
    pause_presentation: bool = False
    cancel_task: bool = False
    cancel_all: bool = False
    modify_active_task: bool = False
    add_info_to_task: bool = False
    allow_concurrent_chat: bool = False
    ignore: bool = False
    payload_text: str = ""
    reason: str = ""

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


class InterruptionManager:
    """Árbitro central de interrupciones: coordina qué subsistema responde sin dañar tareas activas."""

    def classify(
        self,
        *,
        transcript: str = "",
        audio_classification: AudioClassification | None = None,
        has_active_task: bool = False,
        is_speaking: bool = False,
    ) -> InterruptionDecision:
        # 1. Filtrado acústico previo (siempre prioritario frente a amplitud cruda)
        if audio_classification is not None and not audio_classification.is_speech:
            if audio_classification.category == "BACKGROUND_NOISE":
                return InterruptionDecision(
                    intent="BACKGROUND_NOISE",
                    ignore=True,
                    reason=audio_classification.reason or "ruido ambiental estacionario",
                )
            return InterruptionDecision(
                intent="NONVERBAL_SOUND",
                ignore=True,
                reason=audio_classification.reason or "sonido breve o no verbal",
            )

        raw = str(transcript or "").strip()
        folded = _fold(raw)
        if not folded or folded in _NONVERBAL_TEXT_SET:
            return InterruptionDecision(
                intent="NONVERBAL_SOUND",
                ignore=True,
                reason="transcripción vacía o muletilla no verbal",
            )

        # 2. Detener SOLO voz manteniendo cálculo activo («Deja de hablar, pero sigue calculando»)
        if _STOP_SPEECH_ONLY_RE.search(folded) or (_STOP_SPEECH_SIMPLE_RE.fullmatch(folded) and has_active_task):
            return InterruptionDecision(
                intent="STOP_SPEECH",
                stop_speech=True,
                cancel_task=False,
                payload_text=raw,
                reason="silenciar únicamente AudioOutputManager conservando CognitiveTaskManager",
            )

        # 3. Cancelación explícita global («Cancela todo», «Detén todo»)
        if _CANCEL_ALL_RE.search(folded):
            return InterruptionDecision(
                intent="CANCEL_ALL",
                stop_speech=True,
                cancel_task=True,
                cancel_all=True,
                payload_text=raw,
                reason="cancelación global explícita solicitada por el usuario",
            )

        # 4. Cancelación explícita de la tarea activa («Cancela la simulación»)
        if has_active_task and _CANCEL_TASK_RE.search(folded):
            return InterruptionDecision(
                intent="CANCEL_TASK",
                stop_speech=True,
                cancel_task=True,
                payload_text=raw,
                reason="cancelación explícita de tarea cognitiva activa",
            )

        # 5. Pausar explicación / presentación sin cancelar cálculo
        if _PAUSE_PRESENTATION_RE.search(folded) and not _ADD_INFO_RE.search(folded):
            return InterruptionDecision(
                intent="PAUSE_PRESENTATION",
                stop_speech=False,
                pause_presentation=True,
                payload_text=raw,
                reason="pausa temporal de voz/animación conservando estado cognitivo",
            )

        # 6. Añadir información o hipótesis a la tarea científica en curso (Prueba G)
        if has_active_task and _ADD_INFO_RE.search(folded):
            return InterruptionDecision(
                intent="ADD_INFORMATION",
                stop_speech=False,
                add_info_to_task=True,
                payload_text=raw,
                reason="condición o hipótesis añadida a la tarea científica activa",
            )

        # 7. Modificar parámetros/enfoque de la tarea en curso
        if has_active_task and _MODIFY_TASK_RE.search(folded):
            return InterruptionDecision(
                intent="MODIFY_TASK",
                stop_speech=False,
                modify_active_task=True,
                payload_text=raw,
                reason="modificación dirigida a la tarea activa con invalidación selectiva",
            )

        # 8. Si solo pidió detener la voz sin tarea activa
        if _STOP_SPEECH_SIMPLE_RE.fullmatch(folded) and is_speaking:
            return InterruptionDecision(
                intent="STOP_SPEECH",
                stop_speech=True,
                payload_text=raw,
                reason="detención de reproducción de voz activa",
            )

        # 9. Interacción nueva compatible concurrentemente (NO destruye la tarea científica en curso)
        return InterruptionDecision(
            intent="NEW_CONVERSATION",
            stop_speech=is_speaking,
            allow_concurrent_chat=True,
            cancel_task=False,
            payload_text=raw,
            reason="nueva conversación compatible concurrente sin destruir tareas activas",
        )


interruption_manager = InterruptionManager()
