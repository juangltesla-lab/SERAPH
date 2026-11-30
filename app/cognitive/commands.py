"""Comandos de navegación y control por voz/texto sobre estados reales de SERAPH."""
from __future__ import annotations

import re
import unicodedata

ORDINALS = {
    "primer": 1, "primero": 1, "uno": 1, "1": 1,
    "segundo": 2, "dos": 2, "2": 2,
    "tercer": 3, "tercero": 3, "tres": 3, "3": 3,
    "cuarto": 4, "cuatro": 4, "4": 4,
    "quinto": 5, "cinco": 5, "5": 5,
    "sexto": 6, "seis": 6, "6": 6,
    "septimo": 7, "siete": 7, "7": 7,
    "octavo": 8, "ocho": 8, "8": 8,
}


def _norm(text: str) -> str:
    clean = "".join(c for c in unicodedata.normalize("NFD", text.strip()) if not unicodedata.combining(c))
    clean = re.sub(r"^(?:hola\s+)?seraph\s*[,.:;!¡¿?]*\s*", "", clean, flags=re.I)
    return re.sub(r"[¿?¡!.,;]+$", "", clean).strip().lower()


def parse_voice_command(text: str) -> dict | None:
    """Detecta comandos operativos reales para cambiar modo, navegar pasos, guardar o controlar audio."""
    q = _norm(text)
    if not q or len(q) > 140:
        return None

    # 1. Volver al inicio / Modo Entidad
    if re.fullmatch(
        r"(?:vuelve|volver|regresa|regresar|ir|ve)\s+al\s+inicio|modo\s+entidad|pantalla\s+principal|inicio",
        q,
    ):
        return {
            "action": "mode",
            "mode": "entity",
            "reply": "Listo, volvemos al modo entidad.",
        }

    # 2. Detener / pausar explicación
    if re.fullmatch(
        r"(?:deten|detene|para|pausa|silencia|callate|para la explicacion|deten la explicacion|pausa la explicacion|detener explicacion)",
        q,
    ):
        return {
            "action": "pause_explanation",
            "reply": "",
        }

    # 3. Continuar desde donde quedamos / reanudar
    if re.fullmatch(
        r"(?:continua|continuar|sigue|segui|reanuda|reanudar)(?:\s+(?:desde\s+donde\s+quedamos|la\s+explicacion|con\s+la\s+explicacion))?",
        q,
    ):
        return {
            "action": "resume_explanation",
            "reply": "",
        }

    # 4. Mostrar demostración / Modo Pedagógico
    if re.fullmatch(
        r"(?:muestrame|mostrame|abre|ver|ir\s+a)\s+(?:la\s+)?(?:demostracion|explicacion|tarjetas)|modo\s+pedagogico",
        q,
    ):
        return {
            "action": "mode",
            "mode": "pedagogy",
            "reply": "Abriendo el modo pedagógico con la demostración paso a paso.",
        }

    # 5. Ampliar gráfica / ecuación / Modo Laboratorio
    if re.fullmatch(
        r"(?:amplia|ampliar|agranda|muestrame|abre)\s+(?:la\s+)?(?:grafica|grafico|ecuacion|simulacion|diagrama|laboratorio)|modo\s+laboratorio",
        q,
    ):
        focus = "equation" if "ecuacion" in q else "visual"
        return {
            "action": "mode",
            "mode": "lab",
            "focus": focus,
            "reply": "Pasamos al modo laboratorio para verlo con amplitud y controles interactivos.",
        }

    # 6. Repetir paso N (ej. "Repite el segundo paso", "Repite el paso 3")
    m_rep = re.fullmatch(
        r"(?:repite|repeti|vuelve\s+a\s+leer|lee\s+de\s+nuevo)\s+(?:el\s+)?(?:paso\s+)?([a-z0-9]+)(?:\s+paso)?",
        q,
    )
    if m_rep and m_rep.group(1) in ORDINALS:
        step_num = ORDINALS[m_rep.group(1)]
        return {
            "action": "replay_step",
            "step_number": step_num,
            "reply": "",
        }
    if re.fullmatch(r"(?:repite|repeti)\s+(?:este\s+paso|el\s+paso|eso|la\s+respuesta)", q):
        return {
            "action": "replay_current",
            "reply": "",
        }

    # 7. Navegación paso siguiente / anterior
    if re.fullmatch(r"(?:siguiente\s+paso|avanza(?:\s+al\s+siguiente\s+paso)?|paso\s+siguiente)", q):
        return {"action": "step_nav", "delta": 1, "reply": ""}
    if re.fullmatch(r"(?:paso\s+anterior|retrocede(?:\s+un\s+paso)?|anterior\s+paso|devuelvete)", q):
        return {"action": "step_nav", "delta": -1, "reply": ""}

    # 8. Guardar tarjeta actual
    if re.fullmatch(r"(?:guarda|guardar|almacena)\s+(?:esta\s+)?(?:tarjeta|demostracion|respuesta)", q):
        return {
            "action": "save_card",
            "reply": "Tarjeta guardada en tu memoria local para revisarla cuando querás.",
        }

    # 9. Abrir última conversación / Modo Memoria
    if re.fullmatch(
        r"(?:abre|abrir|muestrame|mostrame)\s+(?:nuestra\s+)?(?:ultima\s+conversacion|historial|memoria|tarjetas\s+guardadas)|modo\s+memoria",
        q,
    ):
        return {
            "action": "mode",
            "mode": "memory",
            "open_latest": "ultima" in q,
            "reply": "Abriendo el modo memoria con tus conversaciones y tarjetas guardadas.",
        }

    # 10. Mostrar cámara ("Muéstrame lo que estás viendo")
    if re.fullmatch(
        r"(?:muestrame|mostrame)\s+lo\s+que\s+(?:estas|ves)\s*viendo|(?:abre|enciende|activa)\s+la\s+camara",
        q,
    ):
        return {
            "action": "open_camera",
            "reply": "Activando la vista de cámara para mostrarte lo que observo.",
        }

    # 11. Explicar la ecuación actual ("Explícame esa ecuación")
    if re.fullmatch(r"(?:explicame|explica)\s+(?:esa|esta|la)\s+(?:ecuacion|formula)", q):
        return {
            "action": "explain_current_equation",
            "reply": "",
        }

    return None
