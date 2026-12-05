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

    # 12. Frase de prueba de voz dentro del flujo normal de SERAPH
    if re.fullmatch(r"(?:prueba|probar|test|frase)\s+de\s+voz|prueba\s+tu\s+voz", q):
        return {
            "action": "voice_test",
            "display_text": (
                "## Prueba de voz de SERAPH\n"
                "- **Voz activa:** masculina nativa en español con consonantes claras, volumen estable y pausas breves.\n"
                "- **Ejemplo astronómico:** Nebulosa del Corazón (IC 1805).\n"
                "- **Ejemplo físico:** temperatura mínima de −5 °C y velocidad de 3 × 10⁸ m/s."
            ),
            "reply": (
                "Prueba de voz de SERAPH. Esta es mi voz activa en español, con consonantes claras, "
                "volumen estable y ritmo directo. Por ejemplo: la nebulosa del Corazón también se conoce como "
                "I C, mil ochocientos cinco, y en esa región se registran menos cinco grados Celsius."
            ),
        }

    # 13. Modo docente del Laboratorio de Cálculo (clase presencial, alta legibilidad, sin monólogos)
    if re.fullmatch(
        r"(?:activa|activar|enciende|encender|pon|poner|abre|abrir|entra(?:\s+en)?|pasa(?:\s+a)?)\s+(?:el\s+)?modo\s+docente|modo\s+docente",
        q,
    ):
        return {
            "action": "teaching_mode",
            "enabled": True,
            "reply": "Modo docente activado.",
        }
    if re.fullmatch(
        r"(?:desactiva|desactivar|apaga|apagar|quita|quitar|sal(?:\s+del)?|cerrar|cierra)\s+(?:el\s+)?modo\s+docente|salir\s+del\s+modo\s+docente",
        q,
    ):
        return {
            "action": "teaching_mode",
            "enabled": False,
            "reply": "Modo docente desactivado.",
        }

    # 14. Control gestual tridimensional (activar, desactivar y restablecer orientación)
    if re.fullmatch(
        r"(?:activa|activar|enciende|encender|habilita|habilitar|inicia|iniciar|pon)\s+(?:el\s+)?(?:control\s+gestual|modo\s+gestual|los\s+gestos|gestos(?:\s+3d)?)",
        q,
    ):
        return {
            "action": "gesture_control",
            "enabled": True,
            "reply": "Control gestual activado en la simulación tridimensional.",
        }
    if re.fullmatch(
        r"(?:desactiva|desactivar|apaga|apagar|deshabilita|deten|para|quita)\s+(?:el\s+)?(?:control\s+gestual|modo\s+gestual|los\s+gestos|gestos(?:\s+3d)?)",
        q,
    ):
        return {
            "action": "gesture_control",
            "enabled": False,
            "reply": "Control gestual desactivado.",
        }
    if re.fullmatch(
        r"(?:restablece|restablecer|reinicia|reiniciar|centra|centrar)\s+(?:la\s+)?(?:orientacion(?:\s+3d)?|camara\s+3d|vista\s+3d)",
        q,
    ):
        return {
            "action": "reset_3d_orientation",
            "reply": "Orientación tridimensional restablecida.",
        }

    return None


KNOWN_ASTRO_OBJECTS_ES: tuple[str, ...] = (
    "Nebulosa del Corazón",
    "Nebulosa del Alma",
    "Nebulosa de Orión",
    "Nebulosa de la Laguna",
    "Nebulosa del Águila",
    "Nebulosa de Carina",
    "Nebulosa de la Tarántula",
    "Nebulosa del Cangrejo",
    "Nebulosa del Anillo",
    "Nebulosa de la Hélice",
    "Nebulosa del Velo",
    "Nebulosa de la Roseta",
    "Nebulosa Trífida",
    "Nebulosa de Norteamérica",
    "Nebulosa Cabeza de Caballo",
    "Nebulosa de la Mariposa",
    "Nebulosa de la Burbuja",
    "Nebulosa de la Flama",
    "Nebulosa Ojo de Gato",
    "Nebulosa del Cono",
    "Pilares de la Creación",
    "Galaxia de Andrómeda",
    "Galaxia del Sombrero",
    "Galaxia del Remolino",
    "Galaxia del Triángulo",
)


def suggest_astro_candidates(raw_query: str, *, limit: int = 3) -> list[str]:
    """Sugiere objetos astronómicos cercanos fonética u ortográficamente ante nombres ambiguos."""
    import difflib

    q_norm = _norm(raw_query)
    if not q_norm:
        return list(KNOWN_ASTRO_OBJECTS_ES[:limit])
    # Quitar prefijo genérico ("nebulosa de", "galaxia de") para comparar el núcleo del nombre
    core = re.sub(r"^(?:la\s+|el\s+)?(?:nebulosa|galaxia|estrella)\s+(?:de\s+la\s+|del\s+|de\s+)?", "", q_norm).strip()
    is_neb = "nebulosa" in q_norm
    pool = [o for o in KNOWN_ASTRO_OBJECTS_ES if (not is_neb or "nebulosa" in o.lower())]
    norm_to_orig: dict[str, str] = {}
    for item in pool:
        item_core = re.sub(r"^(?:nebulosa|galaxia|estrella)\s+(?:de\s+la\s+|del\s+|de\s+)?", "", _norm(item)).strip()
        norm_to_orig[item_core] = item
    matches = difflib.get_close_matches(core or q_norm, list(norm_to_orig.keys()), n=limit, cutoff=0.35)
    out = [norm_to_orig[m] for m in matches]
    if len(out) < limit:
        for fallback in ("Nebulosa de la Laguna", "Nebulosa del Corazón", "Nebulosa de Orión"):
            if fallback not in out and len(out) < limit:
                out.append(fallback)
    return out


def detect_ambiguous_stt_request(text: str) -> str | None:
    """Detecta peticiones incompletas o deformadas por ruido/STT donde un nombre ambiguo cambiaría la acción."""
    q = _norm(text)
    if not q:
        return None
    # Petición genérica truncada sin nombre propio ("realiza nebulosa", "busca nebulosa", "busca la nebulosa")
    if re.fullmatch(r"(?:realiza|busca|buscar|muestra|muestrame|abre|investiga|localiza)\s+(?:una\s+|la\s+|el\s+)?(?:nebulosa|galaxia|estrella|objeto)", q):
        return (
            "Me llegó una petición incompleta sobre una nebulosa. "
            "¿Qué objeto quieres buscar exactamente, por ejemplo la nebulosa del Corazón, Orión o la Laguna?"
        )
    return None
