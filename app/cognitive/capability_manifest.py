"""Manifiesto Estructurado y Descubrimiento Contextual de Capacidades de SERAPH (V3 · Sección 3).

Responsabilidades:
1. Mantener un manifiesto estructurado por herramienta con los 8 campos obligatorios:
   - name, functional_goal, parameters, available_state, preconditions,
     side_effects, expected_result, verification_method.
2. Enriquecer DINÁMICAMENTE los contratos de parámetros (`simulation.update_parameters`,
   `sci3d.update_scene_parameter`, `scene.update_parameter`) con los parámetros reales
   del artefacto científico activo (nombre, unidad, valor actual, rango, paso y operaciones).
3. Descubrir únicamente el subconjunto relevante de capacidades a partir de:
   - objetivo semántico,
   - entidades reconocidas,
   - historial operativo multidominio,
   - estado actual del frontend (pestaña/visor),
   - aplicación y ventana activa,
   - simulación o escena activa,
   - tarea u objetivo pendiente,
   - permisos disponibles (respetando aislamiento SERAPH Droid).
4. Soportar ampliación dinámica acotada (`expand_level=1`) cuando el primer intento es insuficiente,
   sin volcar indiscriminadamente todo el catálogo ni exponer `appearance` sin petición explícita.
"""
from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass, field
from typing import Any

from .tool_pertinence import is_explicit_appearance_request


def _fold_cap(text: str) -> str:
    nfd = unicodedata.normalize("NFD", str(text or "").lower())
    return "".join(c for c in nfd if not unicodedata.combining(c)).strip()


# Metadatos estructurales por familia / prefijo de herramienta
_FAMILY_META: dict[str, dict[str, str]] = {
    "archive": {
        "side_effects": "vault_read_or_obsidian_ui",
        "expected_result": "verified_archive_entity_or_obsidian_ack",
        "verification_method": "archive_index_and_obsidian_active_file_ack",
        "preconditions": "neural_archive_indexed",
    },
    "simulation": {
        "side_effects": "artifact_mutation_and_lab_ui",
        "expected_result": "confirmed_lab_revision_and_visible_frames",
        "verification_method": "frontend_ack_revision_and_first_frame",
        "preconditions": "lab_renderer_available",
    },
    "sci3d": {
        "side_effects": "artifact_mutation_and_3d_ui",
        "expected_result": "confirmed_3d_scene_revision",
        "verification_method": "frontend_ack_3d_first_frame",
        "preconditions": "webgl_3d_stage_available",
    },
    "calculus": {
        "side_effects": "artifact_mutation_and_calculus_ui",
        "expected_result": "confirmed_calculus_plot",
        "verification_method": "frontend_ack_calculus",
        "preconditions": "calculus_lab_available",
    },
    "math_studio": {
        "side_effects": "artifact_mutation_and_studio_ui",
        "expected_result": "confirmed_math_studio_scene",
        "verification_method": "frontend_ack_studio_ready",
        "preconditions": "math_studio_available",
    },
    "astronomy": {
        "side_effects": "external_catalog_query_and_aladin_ui",
        "expected_result": "confirmed_aladin_viewport_or_catalog_data",
        "verification_method": "aladin_viewport_ack_and_mission_match",
        "preconditions": "aladin_or_network_available",
    },
    "system": {
        "side_effects": "os_window_or_file_control",
        "expected_result": "verified_windows_state",
        "verification_method": "os_window_and_process_check",
        "preconditions": "desktop_os_agent_enabled",
    },
    "interface": {
        "side_effects": "seraph_ui_navigation",
        "expected_result": "confirmed_ui_state",
        "verification_method": "frontend_ack",
        "preconditions": "frontend_connected",
    },
    "settings": {
        "side_effects": "seraph_runtime_configuration",
        "expected_result": "verified_setting_value",
        "verification_method": "settings_readback",
        "preconditions": "session_active",
    },
    "temporal": {
        "side_effects": "timer_or_reminder_schedule",
        "expected_result": "verified_timer_or_schedule_id",
        "verification_method": "scheduler_state_readback",
        "preconditions": "temporal_engine_active",
    },
    "fluid": {
        "side_effects": "fluid_simulation_render",
        "expected_result": "confirmed_fluid_frame",
        "verification_method": "frontend_ack_fluid",
        "preconditions": "fluid_lab_available",
    },
    "cad": {
        "side_effects": "cad_geometry_generation",
        "expected_result": "confirmed_cad_mesh",
        "verification_method": "frontend_ack_cad",
        "preconditions": "cad_worker_available",
    },
    "appearance": {
        "side_effects": "visual_theme_mutation",
        "expected_result": "confirmed_theme_applied",
        "verification_method": "frontend_ack_appearance",
        "preconditions": "explicit_user_appearance_request",
    },
}

_WRITE_TOOLS_PREFIXES = (
    "archive.create_", "archive.update_", "archive.delete_", "archive.archive_",
    "archive.restore_", "archive.add_", "archive.link_", "archive.expand_",
    "archive.prune_", "os.create_", "os.organize_",
)

_SUPPORTED_PARAM_OPS: tuple[str, ...] = (
    "set",
    "increment",
    "decrement",
    "multiply",
    "divide",
    "double",
    "halve",
    "sweep",
    "animate",
    "compare",
    "reset",
)


@dataclass
class CapabilityEntry:
    """Entrada canónica del manifiesto de capacidades de SERAPH (V3 · Sección 3)."""

    name: str
    family: str
    functional_goal: str
    parameters: dict[str, Any] = field(default_factory=dict)
    available_state: str = "available"
    preconditions: list[str] = field(default_factory=list)
    side_effects: str = "read_only"
    expected_result: str = "tool_ok"
    verification_method: str = "tool_result_check"

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "family": self.family,
            "functional_goal": self.functional_goal,
            "parameters": dict(self.parameters),
            "available_state": self.available_state,
            "preconditions": list(self.preconditions),
            "side_effects": self.side_effects,
            "expected_result": self.expected_result,
            "verification_method": self.verification_method,
        }

    def to_compact_prompt_line(self) -> str:
        props = (self.parameters.get("properties") or {}) if isinstance(self.parameters, dict) else {}
        p_keys = ", ".join(list(props.keys())[:8]) or "ninguno"
        return (
            f"- {self.name} [{self.available_state}]: {self.functional_goal[:140]} "
            f"(params: {p_keys}; verifica: {self.verification_method})"
        )


def extract_active_artifact_parameter_contract(session: Any = None, exec_state: Any = None) -> dict[str, Any] | None:
    """Construye el contrato dinámico de parámetros del artefacto científico actualmente activo."""
    sim_obj: dict[str, Any] | None = None
    if exec_state is not None:
        canon = getattr(exec_state, "canonical_lab_artifact", None)
        if isinstance(canon, dict) and canon.get("artifact_id"):
            sim_obj = canon
        elif isinstance(getattr(exec_state, "active_simulation", None), dict):
            sim_obj = exec_state.active_simulation
    if sim_obj is None and session is not None:
        raw_sim = getattr(session, "active_simulation", None)
        if isinstance(raw_sim, dict):
            sim_obj = raw_sim
        else:
            sci_store = getattr(session, "_sci3d_store", None)
            if sci_store is not None and isinstance(getattr(sci_store, "active_payload", None), dict):
                sim_obj = sci_store.active_payload
    if not isinstance(sim_obj, dict):
        return None

    # Extraer controles / parámetros reales con significado, unidad, valor, rango y paso
    controls = sim_obj.get("controls") or (sim_obj.get("spec") or {}).get("controls") or []
    params_map = sim_obj.get("parameters") or sim_obj.get("params") or {}
    units_map = sim_obj.get("units") or {}

    schema_items: list[dict[str, Any]] = []
    seen: set[str] = set()
    if isinstance(controls, list):
        for ctrl in controls:
            if not isinstance(ctrl, dict):
                continue
            key = str(ctrl.get("key") or ctrl.get("name") or "").strip()
            if not key or key in seen:
                continue
            seen.add(key)
            val = params_map.get(key, ctrl.get("value"))
            schema_items.append({
                "key": key,
                "label": str(ctrl.get("label") or key),
                "unit": str(ctrl.get("unit") or units_map.get(key) or ""),
                "value": val,
                "min": ctrl.get("min"),
                "max": ctrl.get("max"),
                "step": ctrl.get("step"),
                "allowed_ops": list(_SUPPORTED_PARAM_OPS),
            })

    if isinstance(params_map, dict):
        for k, v in params_map.items():
            ks = str(k).strip()
            if not ks or ks in seen or ks.startswith("_"):
                continue
            if isinstance(v, (int, float, str, bool)):
                seen.add(ks)
                schema_items.append({
                    "key": ks,
                    "label": ks,
                    "unit": str(units_map.get(ks) or ""),
                    "value": v,
                    "min": None,
                    "max": None,
                    "step": None,
                    "allowed_ops": list(_SUPPORTED_PARAM_OPS),
                })

    if not schema_items and not sim_obj.get("scene_id") and not sim_obj.get("artifact_id") and not sim_obj.get("id"):
        return None

    return {
        "artifact_id": str(sim_obj.get("artifact_id") or sim_obj.get("simulation_id") or sim_obj.get("scene_id") or sim_obj.get("id") or ""),
        "scene_id": str(sim_obj.get("scene_id") or sim_obj.get("id") or ""),
        "kind": str(sim_obj.get("scientific_kind") or sim_obj.get("kind") or sim_obj.get("renderer") or ""),
        "title": str(sim_obj.get("title") or ""),
        "revision": sim_obj.get("revision"),
        "parameters": schema_items,
        "valid_keys": [it["key"] for it in schema_items],
        "allowed_ops": list(_SUPPORTED_PARAM_OPS),
    }


def _enrich_tool_schema(tool_name: str, base_params: dict[str, Any], contract: dict[str, Any] | None) -> tuple[dict[str, Any], str]:
    """Inyecta en el esquema y descripción de herramientas de edición los parámetros reales del artefacto activo."""
    params = dict(base_params or {"type": "object", "properties": {}})
    extra_desc = ""
    if contract and tool_name in {"simulation.update_parameters", "sci3d.update_scene_parameter", "scene.update_parameter"}:
        valid_items = contract.get("parameters") or []
        if valid_items:
            parts = []
            for it in valid_items[:12]:
                rng = ""
                if it.get("min") is not None and it.get("max") is not None:
                    rng = f" [{it['min']}..{it['max']}]"
                unit = f" {it['unit']}" if it.get("unit") else ""
                parts.append(f"{it['key']}={it.get('value')}{unit}{rng} ({it['label']})")
            extra_desc = (
                f" | ARTEFACTO ACTIVO «{contract.get('title') or contract.get('artifact_id')}» "
                f"(id={contract.get('artifact_id')}, rev={contract.get('revision')}). "
                f"USA EXCLUSIVAMENTE estas claves exactas: {'; '.join(parts)}. "
                f"Soporta `operations`: set/increment/decrement/multiply/divide/double/halve/sweep/animate/compare/reset."
            )
            props = dict(params.get("properties") or {})
            if tool_name == "simulation.update_parameters":
                props["operations"] = {
                    "type": "array",
                    "description": (
                        "Lista opcional de operaciones semánticas exactas sobre parámetros válidos "
                        f"({', '.join(contract.get('valid_keys', [])[:10])}). "
                        "Ejemplo: [{\"op\": \"set\", \"param\": \"K_modes\", \"value\": 5}], "
                        "[{\"op\": \"sweep\", \"param\": \"K_modes\", \"from\": 5, \"to\": 100}], "
                        "[{\"op\": \"double\", \"param\": \"sigma1\"}]."
                    ),
                }
                params["properties"] = props
    return params, extra_desc


def build_capability_manifest(
    tool_registry: Any,
    *,
    families: set[str] | None = None,
    session: Any = None,
    exec_state: Any = None,
) -> list[CapabilityEntry]:
    """Genera el manifiesto estructurado de capacidades para las familias solicitadas."""
    from ..system_agent import is_desktop_os_agent_enabled

    os_enabled = is_desktop_os_agent_enabled()
    contract = extract_active_artifact_parameter_contract(session=session, exec_state=exec_state)
    ophanim_connected = bool((getattr(exec_state, "ophanim_state", None) or {}).get("connected"))
    entries: list[CapabilityEntry] = []

    raw_tools = getattr(tool_registry, "_tools", {}) or {}
    for spec in raw_tools.values():
        if not getattr(spec, "available", True):
            continue
        fam = str(getattr(spec, "family", "") or "")
        if families is not None and fam not in families:
            continue
        tname = str(getattr(spec, "name", "") or "")
        if fam == "system" and not os_enabled and tname.startswith(("os.", "envmap.", "governor.", "permissions.")):
            continue

        fmeta = _FAMILY_META.get(fam, {})
        enriched_params, extra_desc = _enrich_tool_schema(tname, getattr(spec, "parameters", {}), contract)
        goal = str(getattr(spec, "description", "") or tname) + extra_desc

        side_eff = fmeta.get("side_effects", "read_only")
        if any(tname.startswith(p) for p in _WRITE_TOOLS_PREFIXES):
            side_eff = "vault_or_file_write"
        elif tname.startswith(("archive.search", "archive.list_", "archive.read_", "archive.get_", "astro.get_")):
            side_eff = "read_only"

        preconds: list[str] = []
        if fmeta.get("preconditions"):
            preconds.append(fmeta["preconditions"])
        if tname in {"simulation.update_parameters", "sci3d.update_scene_parameter", "scene.update_parameter"}:
            preconds.append("active_simulation_or_scene")
        if tname == "archive.open_note":
            preconds.append("verified_note_identity_or_query")

        avail_state = "available"
        if tname == "simulation.update_parameters" and contract is None:
            avail_state = "needs_active_simulation"
        elif fam == "archive" and tname in {"archive.open_note", "archive.open_view", "archive.focus_node"}:
            avail_state = "obsidian_connected" if ophanim_connected else "available_local_or_uri"

        entries.append(
            CapabilityEntry(
                name=tname,
                family=fam,
                functional_goal=goal,
                parameters=enriched_params,
                available_state=avail_state,
                preconditions=preconds,
                side_effects=side_eff,
                expected_result=fmeta.get("expected_result", "tool_ok"),
                verification_method=fmeta.get("verification_method", "tool_result_check"),
            )
        )
    return entries


# Señales semánticas generales (NO dependen de palabras literales como «laboratorio», «Obsidian», «simulación» o «ejecutar»)
_LAB_MODIFICATION_CUE_RE = re.compile(
    r"\b(?:reduc\w*|disminu\w*|baj\w*|aument\w*|sub\w*|increment\w*|duplic\w*|triplic\w*|"
    r"mitad|doble|multiplica\w*|divide|divid\w*|cambia\w*|ajust\w*|modific\w*|pon(?:lo|la|le)?|"
    r"lleva(?:lo|la)?\s+(?:a|hasta)|varia\w*|barrido|progresiv\w*|gradual\w*|anim\w*|compara\w*|"
    r"restablec\w*|reinici\w*|component\w*|espectral\w*|modos?|armonic\w*|pulso\w*|ancho|sigma|"
    r"frecuenci\w*|amplitud\w*|fase|resolucion|malla|parametr\w*|escala|rango|eje|tiempo|"
    r"espectro|reconstrucci\w*|error|gauss\w*|fourier|topolog\w*|superficie|curva|nudo|campo)\b",
    re.I,
)

_ARCHIVE_SEMANTIC_CUE_RE = re.compile(
    r"\b(?:cerebro|ophanim|boveda|archive|archivos?\s+del\s+conocimiento|obsidian|"
    r"investigacion\w*|proyecto\w*|nota\w*|documento\w*|apunte\w*|hipotesis|hito\w*|"
    r"linea\s+de\s+tiempo|cronologia|timeline|grafo|nodos?|competencia\w*|dependencia\w*|"
    r"fotonica|metasuperficie\w*|cristal\w*\s+foton\w*|teoria\s+de\s+control|campo\s+phi|"
    r"guardamos|ubicaste|anadido|añadido|registr\w*|vincul\w*|relacion\w*|poda|rama)\b",
    re.I,
)

_ASTRO_SEMANTIC_CUE_RE = re.compile(
    r"\b(?:nebulosa|galaxia|estrella|pulsar|cuasar|cumulo|agujero\s+negro|planeta|exoplaneta|"
    r"cielo|firmamento|constelacion|telescopio|observatorio|espectro\s+estelar|infrarrojo|"
    r"spitzer|jwst|webb|hubble|gaia|simbad|mast|irsa|vizier|aladin|spherex|"
    r"ic\s*\d+|ngc\s*\d+|messier\s*\d+|\bm\d{1,3}\b|corazon|orion|andromeda|cangrejo|aguila)\b",
    re.I,
)

_WINDOWS_SEMANTIC_CUE_RE = re.compile(
    r"\b(?:ventana\w*|bloc\s+de\s+notas|notepad|vs\s*code|vscode|matlab|navegador|chrome|edge|"
    r"minimiza\w*|maximiza\w*|restaura\w*|al\s+lado|junto\s+a|divide\s+la\s+pantalla|"
    r"escritorio|carpeta\w*|archivo\w*\s+local\w*|procesos?|ram|cpu|gpu|disco|memoria\s+del\s+equipo)\b",
    re.I,
)

_DEICTIC_OR_COMPLAINT_CUE_RE = re.compile(
    r"\b(?:muestramel\w*|ensename\w*|abrel\w*|abril\w*|correl\w*|ejecutal\w*|hazlo|hazla|"
    r"continua|sigue|retoma|en\s+lo\s+que\s+ibas|quiero\s+verl\w*|no\s+lo\s+veo|no\s+se\s+ve|"
    r"no\s+aparece|todavia\s+no|pense\s+que\s+ya|ese\s+mismo|esa\s+misma|el\s+anterior|"
    r"la\s+anterior|el\s+segundo|la\s+segunda|cualquiera|donde\s+lo\s+ubicaste|llevame\s+a)\b",
    re.I,
)


def discover_contextual_capabilities(
    text: str,
    *,
    tool_registry: Any,
    session: Any = None,
    exec_state: Any = None,
    semantic_intent: str = "",
    expand_level: int = 0,
) -> dict[str, Any]:
    """Descubre dinámicamente familias, manifiesto y declaraciones relevantes según contexto real (V3 · Sección 3)."""
    q = _fold_cap(text)
    fams: set[str] = set()
    reasons: list[str] = []

    # 0. Respetar señal directa ya existente en ToolRegistry (si no es solo appearance accidental)
    base_fams = set(tool_registry.families_for_query(text, session=session) or set())
    if "appearance" in base_fams and not is_explicit_appearance_request(text):
        base_fams.discard("appearance")
    fams |= base_fams

    # 1. Objetivo semántico explícito (si viene del SemanticPlanner)
    intent_low = str(semantic_intent or "").strip().lower()
    if intent_low.startswith("archive_"):
        fams.add("archive")
        reasons.append(f"intent:{intent_low}")
    elif intent_low.startswith("lab_"):
        fams.update({"simulation", "sci3d"})
        reasons.append(f"intent:{intent_low}")
    elif intent_low == "astronomy_query":
        fams.add("astronomy")
        reasons.append(f"intent:{intent_low}")
    elif intent_low == "windows_control":
        fams.add("system")
        reasons.append(f"intent:{intent_low}")
    elif intent_low == "compound_workflow":
        # No volcar todo el catálogo; combinar dominios con señales reales
        reasons.append("intent:compound_workflow")

    # 2. Estado activo del laboratorio / artefacto científico (sin requerir palabras como «simulación» o «laboratorio»)
    contract = extract_active_artifact_parameter_contract(session=session, exec_state=exec_state)
    has_active_sim = contract is not None
    has_pending_sim = bool(getattr(exec_state, "pending_simulation_spec", None)) if exec_state is not None else False
    has_active_3d = bool(
        session is not None
        and getattr(session, "_sci3d_store", None) is not None
        and getattr(session._sci3d_store, "active_payload", None) is not None
    )
    active_tab = str(getattr(session, "active_tab", "") or "").lower() if session is not None else ""
    recent_domain = str(getattr(exec_state, "_recent_domain", "") or "") if exec_state is not None else ""

    if (has_active_sim or has_pending_sim or has_active_3d) and (
        _LAB_MODIFICATION_CUE_RE.search(q) or _DEICTIC_OR_COMPLAINT_CUE_RE.search(q) or active_tab in {"sim", "simulacion", "calculo", "lab"}
    ):
        fams.add("simulation")
        if has_active_3d or (contract and "3d" in str(contract.get("kind", "")).lower()):
            fams.add("sci3d")
        reasons.append("active_lab_artifact_context")
    elif _LAB_MODIFICATION_CUE_RE.search(q) and any(
        k in q for k in ("fourier", "espectr", "pulso", "gauss", "armonic", "topolog", "superficie", "nudo", "campo")
    ):
        fams.update({"simulation", "sci3d"})
        reasons.append("scientific_entity_cue")

    # 3. Señales semánticas de Neural Archive / Ophanim / "tu cerebro"
    if _ARCHIVE_SEMANTIC_CUE_RE.search(q):
        fams.add("archive")
        reasons.append("archive_semantic_cue")

    # 4. Señales semánticas astronómicas (sin necesitar «aladin» ni «catálogo»)
    if _ASTRO_SEMANTIC_CUE_RE.search(q) or (
        session is not None and getattr(session, "astro_viewport_state", None) and _DEICTIC_OR_COMPLAINT_CUE_RE.search(q)
    ):
        fams.add("astronomy")
        reasons.append("astronomy_semantic_cue")

    # 5. Señales semánticas de Windows / sistema (respetando permiso Desktop vs Droid)
    from ..system_agent import is_desktop_os_agent_enabled
    if is_desktop_os_agent_enabled() and _WINDOWS_SEMANTIC_CUE_RE.search(q):
        fams.add("system")
        reasons.append("windows_semantic_cue")

    # 6. Continuidad operativa / deícticos / quejas de visibilidad -> heredar dominio pertinente
    if _DEICTIC_OR_COMPLAINT_CUE_RE.search(q) and exec_state is not None:
        dom_ctxs = getattr(exec_state, "domain_contexts", {}) or {}
        if recent_domain == "lab" or (has_active_sim and not _ARCHIVE_SEMANTIC_CUE_RE.search(q)):
            fams.add("simulation")
            if has_active_3d:
                fams.add("sci3d")
            reasons.append("deictic_from_lab_domain")
        if recent_domain == "archive" or dom_ctxs.get("archive", {}).get("active_project") or dom_ctxs.get("archive", {}).get("active_document") or getattr(exec_state, "last_search_results", None):
            if recent_domain == "archive" or _ARCHIVE_SEMANTIC_CUE_RE.search(q) or not has_active_sim:
                fams.add("archive")
                reasons.append("deictic_from_archive_domain")
        if recent_domain == "astronomy" or dom_ctxs.get("astronomy", {}).get("last_target"):
            if recent_domain == "astronomy" or _ASTRO_SEMANTIC_CUE_RE.search(q):
                fams.add("astronomy")
                reasons.append("deictic_from_astronomy_domain")
        if is_desktop_os_agent_enabled() and (recent_domain == "windows" or getattr(exec_state, "active_window", None)):
            if recent_domain == "windows" or _WINDOWS_SEMANTIC_CUE_RE.search(q):
                fams.add("system")
                reasons.append("deictic_from_windows_domain")

    # 7. Ampliación dinámica acotada si el primer intento fue insuficiente (`expand_level >= 1`)
    if expand_level >= 1:
        if "simulation" in fams:
            fams.update({"sci3d", "calculus", "math_studio"})
        if "archive" in fams and is_desktop_os_agent_enabled():
            fams.add("system")
        if not fams:
            # Ampliación mínima a familias ejecutivas base (sin appearance)
            fams.update({"archive", "simulation", "astronomy"})
            if is_desktop_os_agent_enabled():
                fams.add("system")
        reasons.append(f"dynamic_expand_L{expand_level}")

    # Defensa estricta P0.1: JAMÁS incluir appearance salvo petición estética explícita
    if not is_explicit_appearance_request(text):
        fams.discard("appearance")

    entries = build_capability_manifest(
        tool_registry,
        families=fams,
        session=session,
        exec_state=exec_state,
    ) if fams else []

    declarations = [
        {
            "name": e.name.replace(".", "__"),
            "description": e.functional_goal,
            "parameters": e.parameters,
        }
        for e in entries
    ]

    return {
        "families": sorted(fams),
        "reasons": reasons,
        "manifest": entries,
        "tool_names": [e.name for e in entries],
        "declarations": declarations or None,
        "active_artifact_contract": contract,
        "prompt_block": "\n".join(e.to_compact_prompt_line() for e in entries[:32]),
    }
