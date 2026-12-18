"""Guardián de Pertinencia de Herramientas — Prioridad P0 (Sección 4).

Valida CADA invocación de herramienta (comandos rápidos, Gemini Function Calling,
rondas posteriores, recuperaciones automáticas y reintentos) antes de ejecutarla:

1. Qué objetivo activo justifica la acción.
2. Qué requisito de la solicitud satisface.
3. Qué entidad pretende modificar.
4. Qué efectos secundarios producirá.
5. Qué evidencia permitirá verificar su resultado.
6. Si dispone de permisos suficientes.

Previene de raíz que mencionar un elemento («captura de pantalla», «notificación»,
«no veo la gráfica», «analicemos los datos») dispare modificaciones no solicitadas
(p. ej. las 15 mutaciones de `appearance.*` del turno 976e5985facd).
"""
from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any


def _fold(text: str) -> str:
    clean = "".join(
        c for c in unicodedata.normalize("NFD", str(text or "").strip())
        if not unicodedata.combining(c)
    )
    return re.sub(r"\s+", " ", clean).strip().lower()


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


# Verbos explícitos de modificación de apariencia/personalización de SERAPH
_EXPLICIT_MUTATION_VERB_RE = re.compile(
    r"\b(?:cambia|cambiar|modifica|modificar|ajusta|ajustar|pon|poner|configura|configurar|"
    r"sube|subir|baja|bajar|aumenta|aumentar|reduce|reducir|quita|quitar|activa|activar|"
    r"desactiva|desactivar|restablece|restablecer|guarda|guardar|carga|cargar|usa|usar|"
    r"personaliza|personalizar|vuelve\s+a\s+poner|haz(?:me)?\s+(?:el|la|los|las|tu|tus))\b",
    re.I,
)

# Objetivos explícitos de personalización estética del avatar SERAPH
_APPEARANCE_TARGET_RE = re.compile(
    r"\b(?:apariencia|estetica|color(?:es)?(?:\s+de(?:l|\s+tu|\s+tus))?|fondo(?:\s+de\s+seraph)?|"
    r"(?:tu|tus|los)\s+anillos|anillos\s+(?:orbitales|de\s+seraph|de\s+color)|\d+\s+anillos|"
    r"ojo\s+(?:de\s+seraph|central)|iris|pupila|parpadeo|parpadea|expresividad|luminosidad|brillo|"
    r"dinamismo|velocidad\s+de\s+(?:animacion|rotacion|los\s+anillos)|preset\s+(?:visual|de\s+apariencia)|"
    r"calidad\s+(?:grafica|visual))\b",
    re.I,
)

_PERSONALITY_TARGET_RE = re.compile(
    r"\b(?:personalidad|llamame|dime\s+(?:jefe|parce|juan|senor)|tratame\s+de|"
    r"(?:mas|menos)\s+(?:formal|directo|espontaneo|riguroso)|sarcasmo|humor)\b",
    re.I,
)

_DELETE_INTENT_RE = re.compile(
    r"\b(?:elimina|eliminar|borra|borrar|suprime|suprimir|destruye|destruir|descarta|descartar|poda|podar|archiva|archivar|quita|quitar)\b",
    re.I,
)

_EXPORT_INTENT_RE = re.compile(
    r"\b(?:exporta|exportar|genera\s+un\s+(?:informe|reporte|pdf|csv)|guarda\s+(?:el\s+)?(?:informe|reporte))\b",
    re.I,
)

# Cláusulas explicativas donde mencionar «pantalla» / «notificación» NO es una orden
_INCIDENTAL_MENTION_RE = re.compile(
    r"\b(?:captura\s+de\s+pantalla|screenshot|fue\s+una\s+(?:captura|notificacion|alerta|ventana)|"
    r"era\s+una\s+(?:captura|notificacion)|solo\s+fue\s+una\s+(?:captura|notificacion))\b",
    re.I,
)

# Herramientas de solo lectura / observación pura (sin efectos secundarios mutantes)
_READ_ONLY_TOOL_PATTERNS = (
    "archive.search",
    "archive.list_",
    "archive.read_",
    "archive.get_",
    "archive.analyze_",
    "archive.find_",
    "archive.propose_",
    "archive.prioritize_",
    "archive.summary",
    "archive.projects",
    "os.discover_",
    "os.search_",
    "os.read_",
    "os.list_",
    "os.find_",
    "os.get_",
    "envmap.get_",
    "governor.get_",
    "permissions.get_",
    "memory.query",
    "gesture.list",
    "astro.resolve_",
    "astro.query_",
    "astro.discover_",
    "astro.inspect_",
    "astro.get_",
    "astro.identify_",
    "time.",
    "timer.status",
    "chronos.status",
    "settings.get",
    "system.status",
    "system.diagnostics",
    "conversation.list",
    "card.list",
)


def classify_tool_side_effect(tool_name: str) -> str:
    """Clasifica el tipo de efecto secundario de una herramienta."""
    t = str(tool_name or "").strip().lower()
    if any(t == p or t.startswith(p) for p in _READ_ONLY_TOOL_PATTERNS):
        return "read_only"
    if t.startswith(("appearance.", "animation.")):
        return "visual_appearance_mutation"
    if t.startswith("personality.") or t == "gesture.configure":
        return "personality_or_sensor_mutation"
    if "delete" in t or "purge" in t or "clear" in t or "remove" in t:
        return "destructive_mutation"
    if "export" in t or "build_scientific_report" in t:
        return "export_artifact"
    if t.startswith(("archive.create_", "archive.update_", "archive.link_", "archive.expand_", "archive.move_", "archive.merge_", "archive.split_", "archive.archive_", "archive.restore_", "archive.invalidate_", "archive.reformulate_", "archive.apply_", "archive.rollback_")):
        return "document_mutation"
    if t.startswith(("archive.open_", "archive.focus_")):
        return "ui_navigation"
    if t.startswith(("os.launch_", "os.control_", "os.arrange_", "os.open_", "os.create_", "os.organize_", "os.run_", "os.save_", "os.restore_", "governor.set_", "governor.release_")):
        return "os_mutation"
    if t.startswith(("simulation.", "physics.", "sci3d.", "calculus.", "math_studio.", "cad.", "fluid.")):
        return "scientific_compute"
    if t.startswith(("interface.", "audio.", "settings.", "camera.")):
        return "ui_navigation"
    return "general_action"


def expected_verification_for_tool(tool_name: str) -> str:
    t = str(tool_name or "").strip().lower()
    if t == "archive.open_note":
        return "correlated_obsidian_note_open_ack_with_active_file"
    if t in {"archive.open_view", "archive.focus_node"}:
        return "correlated_ophanim_workspace_context_visible"
    if t.startswith(("archive.create_", "archive.update_", "archive.link_", "archive.expand_")):
        return "vault_file_exists_and_indexed_with_relations"
    if t in {"os.launch_app", "os.control_window", "os.arrange_side_by_side"}:
        return "win32_hwnd_state_and_bounds_verified"
    if t.startswith(("simulation.", "sci3d.", "calculus.", "math_studio.")):
        return "numerical_validation_and_frontend_render_ack"
    if t.startswith("astro."):
        return "external_catalog_metadata_and_provenance"
    return "structured_tool_output_verified"


@dataclass
class PertinenceVerdict:
    allowed: bool
    tool_name: str
    reason: str
    justifying_goal: str = ""
    satisfied_requirement: str = ""
    target_entity: str = ""
    side_effects: str = "read_only"
    expected_verification: str = ""
    timestamp: str = field(default_factory=_utc_now)

    def to_dict(self) -> dict[str, Any]:
        return {
            "allowed": self.allowed,
            "tool_name": self.tool_name,
            "reason": self.reason,
            "justifying_goal": self.justifying_goal,
            "satisfied_requirement": self.satisfied_requirement,
            "target_entity": self.target_entity,
            "side_effects": self.side_effects,
            "expected_verification": self.expected_verification,
            "timestamp": self.timestamp,
        }


def is_explicit_appearance_request(text: str) -> bool:
    """Solo devuelve True cuando el usuario ordena explícitamente cambiar la estética/apariencia de SERAPH."""
    q = _fold(text)
    if not q:
        return False
    # Descartar menciones incidentales de captura de pantalla / notificación sin verbo de personalización visual
    if _INCIDENTAL_MENTION_RE.search(q) and not _APPEARANCE_TARGET_RE.search(q):
        return False
    return bool(_EXPLICIT_MUTATION_VERB_RE.search(q) and _APPEARANCE_TARGET_RE.search(q))


class ToolPertinenceGuard:
    """Guardián central de pertinencia que bloquea efectos secundarios ajenos a la intención del usuario."""

    def __init__(self) -> None:
        self.rejected_log: list[dict[str, Any]] = []

    def _record_rejection(self, verdict: PertinenceVerdict, *, user_text: str, source: str) -> PertinenceVerdict:
        entry = {
            **verdict.to_dict(),
            "user_text": str(user_text or "")[:240],
            "source": source,
        }
        self.rejected_log.append(entry)
        if len(self.rejected_log) > 120:
            self.rejected_log = self.rejected_log[-120:]
        return verdict

    def evaluate(
        self,
        tool_name: str,
        args: dict[str, Any] | None,
        *,
        user_text: str = "",
        active_goal: Any = None,
        executive_state: Any = None,
        source: str = "tool_registry",
    ) -> PertinenceVerdict:
        t = str(tool_name or "").strip()
        tl = t.lower()
        q = _fold(user_text)
        side_fx = classify_tool_side_effect(t)
        expected_ver = expected_verification_for_tool(t)
        goal_desc = ""
        if active_goal is not None:
            goal_desc = str(getattr(active_goal, "objective", "") or (active_goal.get("objective", "") if isinstance(active_goal, dict) else ""))
        elif executive_state is not None and getattr(executive_state, "active_goal", None) is not None:
            goal_desc = str(getattr(executive_state.active_goal, "objective", "") or "")

        target_ent = ""
        if isinstance(args, dict):
            for k in ("target", "note_id", "rel_path", "path", "title", "topic", "app_name", "object_name", "query", "branch_id", "project_id", "mode"):
                if args.get(k):
                    target_ent = str(args[k])[:120]
                    break

        # A new object cannot be implemented by moving a slider on an unrelated scene.
        if tl == "simulation.update_parameters" and executive_state is not None:
            from .grounded_requests import model_for
            current = getattr(executive_state, "active_simulation", None) or {}
            kind = current.get("kind")
            wanted = model_for(q)
            geometry = re.search(r"\b(?:superficie|helicoide|enneper|nudo|esfera|paraboloide)\b", q)
            if (wanted and kind and wanted != kind) or (geometry and kind in {"fourier_generative", "chirp", "single_slit"}):
                return self._record_rejection(PertinenceVerdict(
                    allowed=False, tool_name=t, reason="different_scientific_target",
                    justifying_goal=goal_desc, satisfied_requirement="La petición requiere otro modelo.",
                    target_entity=target_ent, side_effects=side_fx, expected_verification=expected_ver,
                ), user_text=user_text, source=source)

        # 1. Las herramientas de solo lectura / consulta siempre son seguras en pertinencia (respetan permisos propios)
        if side_fx == "read_only":
            return PertinenceVerdict(
                allowed=True,
                tool_name=t,
                reason="read_only_observation",
                justifying_goal=goal_desc or q[:120],
                satisfied_requirement="observacion_o_consulta",
                target_entity=target_ent,
                side_effects=side_fx,
                expected_verification=expected_ver,
            )

        # 2. P0 CRÍTICO — Personalización visual (`appearance.*`, `animation.*`):
        #    NUNCA permitirla si el usuario no pidió explícitamente cambiar estética/colores/anillos/ojo/calidad.
        if side_fx == "visual_appearance_mutation":
            if not is_explicit_appearance_request(user_text):
                return self._record_rejection(
                    PertinenceVerdict(
                        allowed=False,
                        tool_name=t,
                        reason="unrelated_visual_mutation",
                        justifying_goal=goal_desc,
                        satisfied_requirement="ninguno — el usuario no solicitó modificar apariencia ni estética",
                        target_entity=target_ent,
                        side_effects=side_fx,
                        expected_verification=expected_ver,
                    ),
                    user_text=user_text,
                    source=source,
                )

        # 3. Personalidad / configuración de gestos: exige petición explícita
        if side_fx == "personality_or_sensor_mutation":
            if tl.startswith("personality.") and not _PERSONALITY_TARGET_RE.search(q):
                return self._record_rejection(
                    PertinenceVerdict(
                        allowed=False,
                        tool_name=t,
                        reason="unrelated_personality_mutation",
                        justifying_goal=goal_desc,
                        satisfied_requirement="ninguno — sin petición de cambiar personalidad",
                        target_entity=target_ent,
                        side_effects=side_fx,
                        expected_verification=expected_ver,
                    ),
                    user_text=user_text,
                    source=source,
                )
            if tl == "gesture.configure" and not re.search(r"\b(?:configura|asigna|reasigna|cambia)\b.*\bgesto", q):
                return self._record_rejection(
                    PertinenceVerdict(
                        allowed=False,
                        tool_name=t,
                        reason="unrelated_gesture_mutation",
                        justifying_goal=goal_desc,
                        satisfied_requirement="ninguno — sin petición de reconfigurar gestos",
                        target_entity=target_ent,
                        side_effects=side_fx,
                        expected_verification=expected_ver,
                    ),
                    user_text=user_text,
                    source=source,
                )

        # 4. Eliminaciones / destrucciones: prohibidas si no hay intención explícita de eliminar/archivar/podar
        if side_fx == "destructive_mutation":
            if q and not _DELETE_INTENT_RE.search(q):
                return self._record_rejection(
                    PertinenceVerdict(
                        allowed=False,
                        tool_name=t,
                        reason="unrelated_destructive_mutation",
                        justifying_goal=goal_desc,
                        satisfied_requirement="ninguno — la solicitud no autoriza eliminación ni borrado",
                        target_entity=target_ent,
                        side_effects=side_fx,
                        expected_verification=expected_ver,
                    ),
                    user_text=user_text,
                    source=source,
                )

        # 5. Exportación arbitraria de informes (ej. «Analicemos los datos» no autoriza exportar informes)
        if side_fx == "export_artifact":
            if q and not _EXPORT_INTENT_RE.search(q):
                return self._record_rejection(
                    PertinenceVerdict(
                        allowed=False,
                        tool_name=t,
                        reason="unrelated_export_artifact",
                        justifying_goal=goal_desc,
                        satisfied_requirement="ninguno — analizar datos no autoriza exportar informes arbitrarios",
                        target_entity=target_ent,
                        side_effects=side_fx,
                        expected_verification=expected_ver,
                    ),
                    user_text=user_text,
                    source=source,
                )

        # 6. Aislamiento de dominio en continuaciones explícitas:
        #    «Continúa con la simulación» NO autoriza cambiar Ophanim/Obsidian ni modificar notas.
        if re.search(r"\bcontinua\s+con\s+la\s+simulacion\b", q) and tl.startswith("archive."):
            return self._record_rejection(
                PertinenceVerdict(
                    allowed=False,
                    tool_name=t,
                    reason="cross_domain_side_effect",
                    justifying_goal=goal_desc,
                    satisfied_requirement="ninguno — continuar una simulación no autoriza alterar Ophanim ni Neural Archive",
                    target_entity=target_ent,
                    side_effects=side_fx,
                    expected_verification=expected_ver,
                ),
                user_text=user_text,
                source=source,
            )

        # 7. Mención incidental de captura de pantalla / notificación:
        #    No autoriza `interface.*` ni `os.control_window` ni `camera.*` salvo orden explícita sobre ellos.
        if _INCIDENTAL_MENTION_RE.search(q) and tl.startswith(("interface.", "camera.")):
            if not re.search(r"\b(?:abre|ve\s+a|cambia\s+a|activa|desactiva)\s+(?:el\s+|la\s+)?(?:laboratorio|camara|ajustes|tarjetas|memoria|inicio)\b", q):
                return self._record_rejection(
                    PertinenceVerdict(
                        allowed=False,
                        tool_name=t,
                        reason="mention_only_not_command",
                        justifying_goal=goal_desc,
                        satisfied_requirement="ninguno — mención incidental de captura de pantalla/notificación",
                        target_entity=target_ent,
                        side_effects=side_fx,
                        expected_verification=expected_ver,
                    ),
                    user_text=user_text,
                    source=source,
                )

        return PertinenceVerdict(
            allowed=True,
            tool_name=t,
            reason="authorized",
            justifying_goal=goal_desc or q[:120],
            satisfied_requirement="alineado_con_intencion_o_objetivo_activo",
            target_entity=target_ent,
            side_effects=side_fx,
            expected_verification=expected_ver,
        )


tool_pertinence_guard = ToolPertinenceGuard()
