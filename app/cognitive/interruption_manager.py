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
    "IGNORE",
    "STOP_SPEECH",
    "CONTINUE_SPEECH",
    "SUPERSEDE_TURN",
    "PAUSE_SPEECH",
    "PAUSE_PRESENTATION",
    "CANCEL_TASK",
    "CANCEL_ALL",
    "REPLACE_TASK",
    "ADD_INFORMATION",
    "MODIFY_TASK",
    "ASK_RELATED_QUESTION",
    "NEW_TASK",
    "NEW_CONVERSATION",
    "BACKGROUND_NOISE",
    "NONVERBAL_SOUND",
)

_NONVERBAL_TEXT_SET = {
    "", "eh", "em", "ah", "hm", "hmm", "mm", "mmm", "uh", "um", "uhm",
    "uff", "uf", "ay", "oh", "shh", "cof", "ajam", "aja", "gracias", "ok", "bueno", "listo", "ya",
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

_REPLACE_TASK_RE = re.compile(
    r"\b(?:olvida\s+(?:eso|lo\s+anterior|esa\s+tarea)|descarta\s+(?:eso|lo\s+anterior)|"
    r"mejor\s+(?:haz|empieza\s+con)\s+otra\s+cosa|reemplaza\s+la\s+tarea|en\s+vez\s+de\s+eso\s+(?:haz|calcula|simula)|"
    r"forget\s+that\s+and|replace\s+the\s+task)\b",
    re.I,
)

_ADD_INFO_RE = re.compile(
    r"\b(?:(?:espera[,\s]+)?(?:anade|agrega|incluye|incorpora|ten\s+en\s+cuenta|considera\s+tambien|"
    r"tambien\s+(?:anade|agrega|incluye|verifica|calcula|analiza|estudia|muestra|mira)|"
    r"y\s+tambien\s+(?:calcula|incluye|verifica|muestra|haz)|"
    r"add\s+(?:also|the)|also\s+(?:include|consider|check|add)))\b",
    re.I,
)

_MODIFY_TASK_RE = re.compile(
    r"\b(?:cambia(?:\s+el|\s+la|\s+los)?|modifica(?:\s+el|\s+la)?|ajusta(?:\s+el|\s+la)?|"
    r"reemplaza|en\s+vez\s+de|en\s+lugar\s+de|mejor\s+usa|usa\s+(?:un\s+)?paso|"
    r"change\s+the|modify\s+the|update\s+the|instead\s+of)\b",
    re.I,
)

_ASK_RELATED_RE = re.compile(
    r"\b(?:por\s+que\s+(?:eso|ese|esa|esta|ocurre|pasa|usaste|tomas)|que\s+significa|"
    r"como\s+va\s+(?:el\s+calculo|la\s+simulacion|eso)|que\s+unidades|que\s+supuestos|"
    r"cual\s+es\s+(?:la\s+hipotesis|el\s+valor|el\s+limite)|explicame\s+eso\s+breve)\b",
    re.I,
)

_UNDIRECTED_BACKGROUND_RE = re.compile(
    r"\b(?:ya\s+vengo|pasame\s+el|cierra\s+la\s+puerta|en\s+un\s+minuto\s+bajo|hola\s+(?:mama|papa|bro|parce|hermano|amor)|"
    r"como\s+asi\s+que|si\s+senor|ya\s+voy|dame\s+un\s+segundo\s+que\s+me\s+llaman)\b",
    re.I,
)

_DIRECTED_TO_SERAPH_RE = re.compile(r"\bseraph\b", re.I)

_CONTINUE_TASK_RE = re.compile(
    r"\b(?:continua|sigue\s+(?:explicando|en\s+lo\s+que\s+ibas|con\s+lo\s+(?:anterior|tuyo))|"
    r"reanuda|retoma(?:lo)?|(?:no\s+te\s+preocupes|tranquil[oa]|no\s+pasa\s+nada).*(?:continua|sigue|retoma)|"
    r"resume|keep\s+going)\b",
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
    continue_speech: bool = False
    supersede_turn: bool = False
    pause_presentation: bool = False
    cancel_task: bool = False
    cancel_all: bool = False
    replace_task: bool = False
    modify_active_task: bool = False
    add_info_to_task: bool = False
    ask_related_question: bool = False
    allow_concurrent_chat: bool = False
    ignore: bool = False
    payload_text: str = ""
    reason: str = ""
    # Cadena de interpretación contextual en tres niveles (Sección 10)
    canonical_action: str = ""
    level_1_acoustic: str = "HUMAN_SPEECH"
    level_2_linguistic: str = "MEANINGFUL_UTTERANCE"
    level_3_context: str = "DIRECTED_TO_SERAPH"

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


class InterruptionManager:
    """Árbitro central de interrupciones en 3 niveles (acústico → lingüístico → intención contextual)."""

    def classify(
        self,
        *,
        transcript: str = "",
        audio_classification: AudioClassification | None = None,
        has_active_task: bool = False,
        is_speaking: bool = False,
        silent_listening: bool = False,
    ) -> InterruptionDecision:
        # NIVEL 1: Actividad acústica (jamás cancelar por clic, silla, teclado, bostezo o ruido estacionario)
        if audio_classification is not None and not audio_classification.is_speech:
            if audio_classification.category == "BACKGROUND_NOISE":
                return InterruptionDecision(
                    intent="BACKGROUND_NOISE",
                    canonical_action="IGNORE",
                    ignore=True,
                    level_1_acoustic="BACKGROUND_NOISE",
                    level_2_linguistic="NONE",
                    level_3_context="UNDIRECTED_BACKGROUND_TALK",
                    reason=audio_classification.reason or "ruido ambiental estacionario",
                )
            return InterruptionDecision(
                intent="NONVERBAL_SOUND",
                canonical_action="IGNORE",
                ignore=True,
                level_1_acoustic=audio_classification.category or "NONVERBAL_SOUND",
                level_2_linguistic="NONE",
                level_3_context="UNDIRECTED_BACKGROUND_TALK",
                reason=audio_classification.reason or "sonido breve, clic, silla o no verbal",
            )

        # NIVEL 2: Actividad lingüística (descartar vacíos, fragmentos incoherentes y muletillas sin intención)
        raw = str(transcript or "").strip()
        directed_explicit = bool(_DIRECTED_TO_SERAPH_RE.search(raw))
        folded = _fold(raw)
        if not folded or (folded in _NONVERBAL_TEXT_SET and not directed_explicit):
            return InterruptionDecision(
                intent="NONVERBAL_SOUND",
                canonical_action="IGNORE",
                ignore=True,
                level_1_acoustic="HUMAN_SPEECH",
                level_2_linguistic="FILLER",
                level_3_context="UNDIRECTED_BACKGROUND_TALK",
                reason="transcripción vacía o muletilla breve sin intención comunicativa",
            )
        words = re.findall(r"[a-z0-9]+", folded)
        if len(words) == 1 and len(words[0]) <= 2 and not directed_explicit:
            return InterruptionDecision(
                intent="NONVERBAL_SOUND",
                canonical_action="IGNORE",
                ignore=True,
                level_1_acoustic="HUMAN_SPEECH",
                level_2_linguistic="FRAGMENT",
                level_3_context="UNDIRECTED_BACKGROUND_TALK",
                reason="fragmento monosilábico ambiguo ignorado para proteger tarea activa",
            )

        # NIVEL 3: Intención comunicativa contextual (habla no dirigida a SERAPH vs instrucciones reales)
        if not directed_explicit and _UNDIRECTED_BACKGROUND_RE.search(folded) and (has_active_task or silent_listening):
            return InterruptionDecision(
                intent="IGNORE",
                canonical_action="IGNORE",
                ignore=True,
                level_1_acoustic="HUMAN_SPEECH",
                level_2_linguistic="MEANINGFUL_UTTERANCE",
                level_3_context="UNDIRECTED_BACKGROUND_TALK",
                payload_text=raw,
                reason="habla humana no dirigida a SERAPH ignorada sin afectar tareas activas",
            )

        # 1b. Continuar frase / explicación sin detener voz ni cancelar tarea («continúa», «sigue hablando», «reanuda»)
        if _CONTINUE_TASK_RE.search(folded) and not _STOP_SPEECH_ONLY_RE.search(folded):
            return InterruptionDecision(
                intent="CONTINUE_SPEECH",
                canonical_action="CONTINUE_SPEECH",
                stop_speech=False,
                continue_speech=True,
                supersede_turn=False,
                cancel_task=False,
                payload_text=raw,
                level_3_context="CONTROL_COMMAND",
                reason="continuar frase/explicación activa sin cancelar turno ni tarea cognitiva",
            )

        # 2. Detener SOLO voz manteniendo cálculo activo («Deja de hablar, pero sigue calculando»)
        if _STOP_SPEECH_ONLY_RE.search(folded) or (_STOP_SPEECH_SIMPLE_RE.fullmatch(folded) and has_active_task):
            return InterruptionDecision(
                intent="STOP_SPEECH",
                canonical_action="STOP_SPEECH",
                stop_speech=True,
                continue_speech=False,
                supersede_turn=False,
                cancel_task=False,
                payload_text=raw,
                level_3_context="CONTROL_COMMAND",
                reason="silenciar únicamente AudioOutputManager conservando CognitiveTaskManager",
            )

        # 3. Cancelación explícita global («Cancela todo», «Detén todo»)
        if _CANCEL_ALL_RE.search(folded):
            return InterruptionDecision(
                intent="CANCEL_ALL",
                canonical_action="CANCEL_ALL",
                stop_speech=True,
                cancel_task=True,
                cancel_all=True,
                payload_text=raw,
                level_3_context="CONTROL_COMMAND",
                reason="cancelación global explícita solicitada por el usuario",
            )

        # 4. Reemplazo explícito de la tarea activa («Olvida eso y mejor calcula...»)
        if has_active_task and _REPLACE_TASK_RE.search(folded):
            return InterruptionDecision(
                intent="REPLACE_TASK",
                canonical_action="REPLACE_TASK",
                stop_speech=True,
                cancel_task=True,
                replace_task=True,
                payload_text=raw,
                level_3_context="ACTIVE_TASK_UPDATE",
                reason="reemplazo explícito de la tarea científica activa por una nueva",
            )

        # 5. Cancelación explícita de la tarea activa («Cancela la simulación»)
        if has_active_task and _CANCEL_TASK_RE.search(folded):
            return InterruptionDecision(
                intent="CANCEL_TASK",
                canonical_action="CANCEL_TASK",
                stop_speech=True,
                cancel_task=True,
                payload_text=raw,
                level_3_context="CONTROL_COMMAND",
                reason="cancelación explícita de tarea cognitiva activa",
            )

        # 6. Pausar explicación / presentación sin cancelar cálculo
        if _PAUSE_PRESENTATION_RE.search(folded) and not _ADD_INFO_RE.search(folded):
            return InterruptionDecision(
                intent="PAUSE_PRESENTATION",
                canonical_action="PAUSE_SPEECH",
                stop_speech=False,
                pause_presentation=True,
                payload_text=raw,
                level_3_context="CONTROL_COMMAND",
                reason="pausa temporal de voz/animación conservando estado cognitivo",
            )

        # 7. Añadir información o hipótesis a la tarea científica en curso
        if has_active_task and _ADD_INFO_RE.search(folded):
            return InterruptionDecision(
                intent="ADD_INFORMATION",
                canonical_action="ADD_INFORMATION",
                stop_speech=False,
                add_info_to_task=True,
                payload_text=raw,
                level_3_context="ACTIVE_TASK_UPDATE",
                reason="condición o hipótesis añadida a la tarea científica activa",
            )

        # 8. Modificar parámetros/enfoque de la tarea en curso
        if has_active_task and _MODIFY_TASK_RE.search(folded):
            return InterruptionDecision(
                intent="MODIFY_TASK",
                canonical_action="MODIFY_TASK",
                stop_speech=False,
                modify_active_task=True,
                payload_text=raw,
                level_3_context="ACTIVE_TASK_UPDATE",
                reason="modificación dirigida a la tarea activa con invalidación selectiva",
            )

        # 9. Pregunta relacionada con la tarea en curso (sin destruir ni reiniciar la tarea)
        if has_active_task and _ASK_RELATED_RE.search(folded):
            return InterruptionDecision(
                intent="ASK_RELATED_QUESTION",
                canonical_action="ASK_RELATED_QUESTION",
                stop_speech=False,
                ask_related_question=True,
                allow_concurrent_chat=True,
                cancel_task=False,
                payload_text=raw,
                level_3_context="ACTIVE_TASK_UPDATE",
                reason="pregunta contextual sobre la tarea activa respondida sin cancelar el cálculo",
            )

        # 10. Si solo pidió detener la voz sin tarea activa
        if _STOP_SPEECH_SIMPLE_RE.fullmatch(folded) and is_speaking:
            return InterruptionDecision(
                intent="STOP_SPEECH",
                canonical_action="STOP_SPEECH",
                stop_speech=True,
                continue_speech=False,
                supersede_turn=False,
                cancel_task=False,
                payload_text=raw,
                level_3_context="CONTROL_COMMAND",
                reason="detención de reproducción de voz activa",
            )

        # 11. Interacción nueva compatible concurrentemente: sustituye turno conversacional (SUPERSEDE_TURN)
        # y corta TTS si hablaba, pero JAMÁS destruye tareas científicas activas en CognitiveTaskManager.
        return InterruptionDecision(
            intent="NEW_CONVERSATION",
            canonical_action="SUPERSEDE_TURN",
            stop_speech=is_speaking,
            continue_speech=False,
            supersede_turn=True,
            allow_concurrent_chat=True,
            cancel_task=False,
            payload_text=raw,
            level_3_context="DIRECTED_TO_SERAPH",
            reason="nueva conversación compatible concurrente: sustituye turno conversacional sin destruir tareas activas",
        )


interruption_manager = InterruptionManager()
