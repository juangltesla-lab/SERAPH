"""Registro centralizado de herramientas autónomas de SERAPH (Function Calling + Local Router).

Cada herramienta tiene:
- nombre inequívoco (ej. conversation.create, card.delete, simulation.create, animation.set_speed)
- parámetros tipados (JSON Schema)
- nivel de permiso: reversible | trashable | destructive | admin
- deduplicación mediante execution_id (nunca se ejecuta dos veces durante una conmutación)
- auditoría persistente en SQLite (`action_log`) y papelera recuperable (`trash`).
"""
from __future__ import annotations

import asyncio
import re
import time
import unicodedata
from dataclasses import dataclass
from typing import Any, Awaitable, Callable
from uuid import uuid4

import httpx

from .cognitive.astronomy import (
    discover_irsa_collections,
    fetch_and_inspect_fits,
    format_icrs_hms_dms,
    identify_objects_at_coordinates,
    query_exoplanets,
    query_gaia_region,
    query_horizons_vectors,
    query_irsa_observations,
    query_mast_observations,
    query_multiband_sed_vizier,
    query_vizier_catalog,
    resolve_astronomical_object,
)
from .cognitive.sipe import process_tool_result
from .cognitive.viz_science import render_spectrum_svg
from .cognitive.kronox_science import (
    analyze_kronox_region_auto,
    aperture_photometry_in_bundle,
    benchmark_kronox_autoencoder,
    build_scientific_report,
    compare_two_apertures,
    compose_spherex_rgb,
    detect_sources_in_bundle,
    discover_kronox_assets,
    extract_spherex_spectrum,
    get_spherex_cube_summary,
    run_e1_similarity,
    run_e2_temporal,
)
from .cognitive.llm_adapter import cognitive_router
from .cognitive.simulations import catalog_simulations, create_simulation
from .cognitive.viz_engine import (
    compose_simulation_with_llm,
    enrich_simulation_math,
    infer_dynamic_viz_from_question,
    is_conversational_modifier,
    update_dynamic_simulation,
)
from .cognitive.web_access import inspect_public_url, web_search_external
from .telemetry import record, set_runtime_state
from .tts_manager import tts_manager


def _norm(text: str) -> str:
    s = "".join(c for c in unicodedata.normalize("NFD", text.strip()) if not unicodedata.combining(c))
    s = re.sub(r"^[¿¡\s]+", "", s)
    s = re.sub(r"^(?:hola\s+)?seraph\s*[,.:;!¡¿?]*\s*", "", s, flags=re.I)
    return re.sub(r"[¿?¡!.,;]+$", "", s).strip().lower()


def _infer_family(name: str) -> str:
    if name.lower().startswith("astro.kronox_"):
        return "kronox"
    prefix = (name.split(".", 1)[0] if "." in name else name).lower()
    mapping = {
        "time": "temporal",
        "timer": "temporal",
        "chronos": "temporal",
        "reminder": "temporal",
        "agenda": "temporal",
        "simulation": "simulation",
        "physics": "simulation",
        "sci3d": "sci3d",
        "cad": "cad",
        "calculus": "calculus",
        "astro": "astronomy",
        "web": "web",
        "interface": "interface",
        "animation": "appearance",
        "appearance": "appearance",
        "audio": "interface",
        "conversation": "workspace",
        "card": "workspace",
        "memory": "workspace",
        "personality": "workspace",
        "system": "system",
        "os": "system",
        "envmap": "system",
        "governor": "system",
        "permissions": "system",
        "settings": "settings",
        "camera": "perception",
        "gesture": "perception",
        "archive": "archive",
    }
    return mapping.get(prefix, "general")


@dataclass
class ToolSpec:
    name: str
    description: str
    permission: str  # reversible | trashable | destructive | admin
    parameters: dict[str, Any]
    handler: Callable[[dict[str, Any], dict[str, Any]], Awaitable[dict[str, Any]]]
    family: str = ""
    timeout_s: float = 22.0
    recoverable: bool = True
    cancellable: bool = True
    available: bool = True

    def __post_init__(self):
        if not self.family:
            self.family = _infer_family(self.name)


class ToolRegistry:
    def __init__(self):
        self._tools: dict[str, ToolSpec] = {}
        self._executed_ids: set[str] = set()
        self._register_builtin_tools()
        from .cognitive.calculus_tools import register_calculus_tools
        from .cognitive.chronos_tools import register_chronos_tools
        from .cognitive.math_studio_tools import register_math_studio_tools
        from .cognitive.perception_tools import register_perception_tools
        from .cognitive.observatory_tools import register_observatory_tools
        from .cognitive.sci3d_tools import register_sci3d_tools
        from .cognitive.settings_controller import register_settings_tools
        from .neural_archive.tools import register_neural_archive_tools
        from .system_agent import is_desktop_os_agent_enabled
        register_calculus_tools(self, ToolSpec)
        register_chronos_tools(self, ToolSpec)
        register_math_studio_tools(self, ToolSpec)
        register_perception_tools(self, ToolSpec)
        register_observatory_tools(self, ToolSpec)
        register_sci3d_tools(self, ToolSpec)
        register_settings_tools(self, ToolSpec)
        register_neural_archive_tools(self, ToolSpec)
        if is_desktop_os_agent_enabled():
            from .system_agent.tools import register_system_agent_tools
            register_system_agent_tools(self, ToolSpec)

    def register(self, spec: ToolSpec):
        if spec.name.startswith("astro.kronox_"):
            spec.family = "kronox"
        self._tools[spec.name] = spec

    def list_tools(self) -> list[dict[str, Any]]:
        return [
            {
                "name": t.name,
                "family": t.family,
                "description": t.description,
                "permission": t.permission,
                "timeout_s": t.timeout_s,
                "recoverable": t.recoverable,
                "cancellable": t.cancellable,
                "available": t.available,
                "parameters": t.parameters,
            }
            for t in self._tools.values()
        ]

    def families_for_query(self, text: str, session: Any = None) -> set[str]:
        """Descubrimiento selectivo de familias de herramientas según intención Y contexto activo de sesión."""
        q = _norm(text)
        fams: set[str] = set()
        if re.search(
            r"\b(que\s+hora\s+es|hora\s+actual|que\s+fecha|reloj|zona\s+horaria|temporizador|contador|chronos|alarma|"
            r"recuerdame|avisame|recordatorio|agenda|cronometro|(?:pon|dame|inicia|anade|extiende)\s+(?:un\s+)?(?:contador|temporizador|\d+\s+minutos?))\b",
            q,
        ):
            fams.add("temporal")
        if re.search(
            r"\b(neural\s+archive|ophanim|obsidian|boveda|archivo\s+neural|"
            r"campo\s+(?:phi|fi)|proyecto\s+(?:phi|fi)|"
            r"arbol\s+(?:de\s+)?(?:investigacion|competencias|trabajo|phi|fi)|"
            r"prerrequisitos?|competencias?|hitos?|contradiccion(?:es)?|"
            r"registra(?:r)?\s+(?:esta\s+|la\s+)?(?:deduccion|sesion|contradiccion|nota|evidencia)|"
            r"(?:que|cuales?|busca(?:r)?|lista(?:r)?|abre|abrir|muestra(?:me)?|lee(?:r)?)\s+(?:todas?\s+las?\s+|las?\s+|mis\s+|la\s+|el\s+)?(?:notas?|apuntes?|documentos?)|"
            r"notas?\s+(?:tenemos|tengo|hay|relacionadas?|activas?)|\.md\b|"
            r"donde\s+nos\s+quedamos|sesion\s+de\s+estudio|tareas?\s+pendientes?|"
            r"knowledge\s+graph|grafo\s+(?:de\s+conocimiento|cognitivo)|"
            r"podar?|poda\s+cognitiva|archiva(?:r)?\s+la?\s+rama|restaura(?:r)?\s+la?\s+rama|"
            r"reformula(?:r)?\s+(?:la\s+|el\s+)?(?:investigacion|proyecto|rama)|invalida(?:r)?|"
            r"dependencias?\s+epistemologicas?|frontera\s+consistente|transaccion(?:es)?\s+cognitivas?|"
            r"rollback|expande\s+(?:la\s+)?rama|divide\s+(?:esta\s+)?investigacion|fusiona\s+ramas?)\b",
            q,
        ):
            fams.add("archive")
        if re.search(
            r"\b(simul\w*|abrir?\s+(?:el\s+)?laboratorio|en\s+el\s+laboratorio|orbita\w*|tres\s+cuerpos|3\s+cuerpos|n\s+cuerpos|"
            r"runge|kutta|rk4|three[\s-]*body|oscilador|pendulo|rlc|bode|lorenz|fourier|perturbacion(?:es)?\s+del\s+campo|"
            r"contrasta\w*.*(?:newton|modelo|cuerpos|campo))\b",
            q,
        ):
            fams.add("simulation")
        if re.search(
            r"\b(kronox|spherex|cubo\s+espectral|autoencoder|\be1\b|\be2\b|fotometria\s+de\s+apertura|subespacio)\b",
            q,
        ):
            fams.add("kronox")
        if re.search(
            r"\b(aladin|atlas\s+celeste|observatorio|navega\s+a|apunta\s+a|centra\s+en|puntero|senalando|"
            r"campo\s+de\s+vision|fov|albireo|binaria|estrella\s+doble|m31|m42|m16|m45|m13|m57|andromeda|orion)\b",
            q,
        ):
            fams.add("observatory")
        if re.search(
            r"\b(estrella|nebulosa|galaxia|astrono|astrofis|gaia|exoplaneta|trappist|proxima|"
            r"spherex|irsa|fits|wcs|vizier|simbad|sesame|horizons|efemeride|vectores\s+de\s+estado|"
            r"aladin|atlas\s+celeste|mapa\s+del\s+cielo|infrarrojo|2mass|wise|paralaje|campo\s+de\s+vision|"
            r"webb|jwst|mast|nircam|miri|nirspec|niriss|hubble|hst|hlsp|phangs|ceers|jades|"
            r"spitzer|irac|mips|irs|molinete|pinwheel|telescopio|"
            r"pilares|pillars|m16|m101|aguila|carina|stephan|smacs|tarantula|kronox|"
            r"pulsar|mira|coordenadas|donde\s+estoy|estoy\s+situado|flujo|medi(?:r)?|candidato|seleccion\w*|"
            r"senal\w*|region\w*|zona\w*|espectr\w*|grafic\w*|sed|exhaustiv\w*|"
            r"filtro|filtros|apertura|aperturas|umbral|opacidad|fotometria|epoca|epocas|informe|exporta\w*|"
            r"corazon|barnard|andromeda|orion|marte|jupiter|saturno|mercurio|venus)\b",
            q,
        ):
            fams.add("astronomy")
        # Contexto activo de sesión: si el observatorio o fluidos están abiertos y el usuario pide analizar/continuar,
        # SIEMPRE exponer herramientas reales para que Gemini jamás alucine bloques <tool_code>.
        if session is not None:
            has_astro = bool(getattr(session, "astro_viewport_state", None) or getattr(session, "active_astro_context", None))
            has_fluid = bool(getattr(session, "fluid_state", None) or getattr(session, "fluid_current_1d", None))
            if has_astro and re.search(
                r"\b(analiza\w*|analisis|habla\w*|dime|hazlo|continua\w*|procede|profund\w*|detall\w*|aqui|aca|esto|eso|objeto|fuente|datos|grafic\w*)\b",
                q,
            ):
                fams.add("astronomy")
                fams.add("observatory")
            if has_fluid and re.search(
                r"\b(analiza\w*|cambia\w*|ajusta\w*|aqui|aca|esto|eso|perdida|presion|velocidad|caudal|compara\w*)\b",
                q,
            ):
                fams.add("fluids")
        if re.search(
            r"\b(internet|web|pagina|sitio|url|http|precio|comprar|tienda|noticias|"
            r"articulo|articulos|enlace|busca\s+(?:en|donde|precios|info|sobre)|investiga\s+en)\b",
            q,
        ):
            fams.add("web")
        if re.search(
            r"\b(derivad\w*|limite\w*|asintot\w*|tangent\w*|secant\w*|critico\w*|inflexion|concav\w*|curvatura|"
            r"creciente|decreciente|maximo\w*|minimo\w*|extremo\w*|monotonia|taylor|rolle|valor\s+medio|incremento\s+h|"
            r"pendiente|funcion(?:es)?|grafica\w*|desplaza\w*|traslada\w*|refleja\w*|dilata\w*|comprime\w*|"
            r"transformacion\w*|amplitud|fase|slider\w*|deslizador\w*|"
            r"epsilon|delta|tiende\s+a|infinito|discontinuidad\w*|paridad|periodicidad|valor\s+absoluto|composicion|"
            r"acerca\s+(?:lentamente\s+)?los\s+(?:dos\s+)?puntos|amplia\s+esta\s+region|"
            r"frecuencia\s+de\s+la\s+funcion|deten\s+la\s+animacion|calculo(?:\s+diferencial)?|gradiente|parcial\w*|"
            r"binomio|pitagoras|fraccion\w*|denominador|enteros\s+negativos|recta\s+numerica|radical\w*|raiz|"
            r"exponente\w*|potencia\w*|parentesis|jerarquia|factoriz\w*|balanza|math\s+studio|escena\s+matematica|"
            r"plano\s+cartesiano|vector(?:es)?|circunferencia|triangulo\s+rectangulo|teorema\s+de\s+pitagoras|origen)\b",
            q,
        ) and not re.search(r"\bcomo\s+funciona\s+(?:el|la)\s+(?:camara|microfono|voz|sistema)\b", q):
            fams.add("calculus")
        if session is not None and (
            getattr(session, "calculus_payload", None) is not None
            or getattr(session, "math_studio_scene", None) is not None
            or re.search(r"\b(calculo|funcion|derivad|concav|inflexion|tangente|recta|binomio|pitagoras|cartesiano)\b", _norm(getattr(session, "active_scientific_topic", "") or ""))
        ):
            if re.search(
                r"\b(cambia\w*|ajusta\w*|mueve\w*|desplaz\w*|traslad\w*|refleja\w*|escala\w*|reduce\w*|aumenta\w*|"
                r"amplia\w*|acerca\w*|resalta\w*|compara\w*|deten\w*|pausa\w*|anima\w*|simula\w*|analiza\w*|"
                r"reinicia\w*|restablece\w*|explica\w*|desarrolla\w*|corrig\w*|centr\w*|repite\w*|suma\w*|resta\w*|"
                r"agrega\w*|anade\w*|quita\w*|vamos\s+de\s+nuevo|parametro\w*|punto\w*|curva|grafica|modo|"
                r"izquierda|derecha|arriba|abajo|hazlo|pon\w*|otra|laboratorio|origen|escena|cuadrado\w*|cateto\w*)\b",
                q,
            ):
                fams.add("calculus")
        if re.search(
            r"\b(fluido|fluidos|hidraulic\w*|deposito|depositos|tuberia|tuberias|bomba|bombas|"
            r"valvula|valvulas|caudal|npsh|cavitacion|bernoulli|darcy|weisbach|colebrook|"
            r"piezometric\w*|carga\s+(?:neta|dinamica|total|perdida)|aspiracion|descarga|"
            r"navier|stokes|poiseuille|tapa\s+movil|cavidad|vorticidad|lineas\s+de\s+corriente)\b",
            q,
        ):
            fams.add("fluids")
        if re.search(
            r"\b(esfera|elipsoide|toro|toroide|cinta\s+de\s+m[oö]bius|m[oö]bius|helicoide|giroide|gyroid|"
            r"enneper|klein|cilindro|cono|paraboloide|hiperboloide|superficie\w*|campo\s+escalar|"
            r"campo\s+vectorial|plano\s+tangente|curvas?\s+de\s+nivel|vectores?\s+(?:normales?|tangentes?)|"
            r"hessian\w*|gradiente|secci[oó]n\s+transversal|multivariable|simulaci[oó]n\s+3d|motor\s+generativo|"
            r"part[ií]cula|trayectoria|deshaz|rehaz|deshacer|rehacer|modo\s+(?:malla|s[oó]lido|transparente|puntos|l[ií]neas)|"
            r"cambia\s+a\s+(?:malla|s[oó]lido|transparente|wireframe|puntos|l[ií]neas)|"
            r"(?:a[nñ]ade|agrega|quita|elimina|modifica)\s+(?:un|una|el|la)?\s*(?:objeto|part[ií]cula|trayectoria|curva)|"
            r"c[oó]digo\s+(?:generado|cient[ií]fico)|geogebra|manim|"
            r"(?:abre|ve\s+a|llevame\s+a|muestra)\s+(?:el\s+|la\s+)?(?:laboratorio|simulaci[oó]n(?:\s+3d)?|c[aá]lculo|cad|fluidos|astronom[ií]a|math\s+studio))\b|"
            r"\bz\s*(?:\(\s*x\s*,\s*y\s*\))?\s*=|\bf\s*\(\s*x\s*,\s*y\s*\)\s*=|\br\s*\(\s*u\s*,\s*v\s*\)|"
            r"\b(?:genera|crea|dibuja|construye|grafica|muestra(?:me)?|simula)\s+(?:un\s+|una\s+)?anillo\b",
            q,
        ):
            fams.add("sci3d")
        if session is not None:
            sci_store = getattr(session, "_sci3d_store", None)
            if sci_store is not None and getattr(sci_store, "active_payload", None) is not None:
                if re.search(
                    r"\b(cambia\w*|ajusta\w*|modifica\w*|pon\w*|radio|ancho|altura|velocidad|semieje\w*|parametro\w*|gradiente|"
                    r"plano\s+tangente|normal(?:es)?|tangente(?:s)?|seccion|corte|curvas?\s+de\s+nivel|"
                    r"hessian\w*|rotacional|divergencia|tiempo|pausa|reanuda|escena\s+activa|herramientas|"
                    r"malla|solido|transparente|puntos|lineas|camara|objeto|particula|trayectoria|deshaz|rehaz)\b",
                    q,
                ):
                    fams.add("sci3d")
        # P0: separar personalización estética (`appearance`) de navegación (`interface`);
        # una mención incidental como «captura de pantalla» JAMÁS debe exponer herramientas de personalización visual.
        from .cognitive.tool_pertinence import is_explicit_appearance_request
        if is_explicit_appearance_request(text):
            fams.add("appearance")
        if re.search(
            r"\b(voz|volumen|silencia|fish|piper|google|"
            r"modo\s+(?:entidad|pedagogico|laboratorio|memoria)|"
            r"pantalla\s+completa|(?:abre|ve\s+a|cambia\s+a|muestrame)\s+(?:la\s+|el\s+|los\s+)?(?:interfaz|inicio|ajustes|tarjetas|memoria|laboratorio)|"
            r"amplia\w*\s+(?:esa|la)\s+ecuacion)\b",
            q,
        ):
            fams.add("interface")
        if re.search(
            r"\b(camara|que\s+ves|estas\s+viendo|mira\s+(?:la\s+camara|esto|aqui)|sensor(?:es)?|detecta\w*\s+mano|"
            r"gesto(?:s)?|capacidad(?:es)?\s+(?:visuales|de\s+camara)|puedes\s+ver|tienes\s+camara|seguimiento\s+visual)\b",
            q,
        ):
            fams.add("perception")
        if re.search(
            r"\b(conversacion(?:es)?\s+(?:guardad|anteriores|nueva)|tarjeta(?:s)?|guarda\w*\s+en\s+memoria|historial|"
            r"recuerda\s+que|cambia\s+(?:tu\s+)?personalidad|llamame)\b",
            q,
        ):
            fams.add("workspace")
        if re.search(
            r"\b(camara|gestos?(?:\s+3d)?|sensibilidad|suavizado|zona\s+muerta|volumen|silencio|callado|"
            r"guarda\s+silencio|vuelve\s+a\s+hablar|escucha\s+silenciosa|"
            r"modo\s+(?:conferencia|docente|silencio|normal)|sensores|tareas\s+activas|"
            r"modulo\s+de|(?:abre|ve\s+a|cambia\s+a)\s+(?:el\s+|la\s+)?(?:laboratorio|cad|simulacion(?:\s+3d)?|calculo|multivariable|math\s+studio|fluidos|astronomia))\b",
            q,
        ):
            fams.add("settings")
        if re.search(
            r"\b(estado\s+(?:del\s+sistema|de\s+seraph|de\s+los\s+motores|tecnico|actual\s+del\s+sistema)|"
            r"diagnostico(?:\s+tecnico)?|modo\s+(?:local|gemini|automatico|cientifico|conferencia)|"
            r"nucleo\s+local|papelera|"
            r"ventanas?|espacio\s+de\s+trabajo|workspace|aplicacion(?:es)?\s+(?:abiertas?|instaladas?)|"
            r"bloc\s+de\s+notas|notepad|vs\s*code|vscode|visual\s+studio\s+code|matlab|arduino|powershell|"
            r"minimiza\w*|maximiza\w*|vuelve\s+a\s+traer\w*|al\s+lado\s+de|junto\s+a|"
            r"archivos?\s+(?:autorizados?|duplicados?|locales?)|organiza(?:r)?\s+(?:la\s+)?carpeta|"
            r"procesos?\s+(?:activos?|que\s+estan\s+consumiendo)|consumo\s+de\s+(?:ram|cpu|gpu|recursos)|"
            r"telemetria\s+del\s+sistema|perfil\s+(?:operativo|rendimiento|reposo|academico|investigacion|ingenieria|cinematico)|"
            r"libera(?:r)?\s+(?:los\s+)?recursos|mapa\s+digital|permisos?\s+de\s+sistema|auditoria\s+del\s+sistema)\b",
            q,
        ):
            fams.add("system")

        # Descubrimiento dinámico contextual (Sección 8): heredar herramientas relevantes desde el estado operativo activo
        exec_st = getattr(session, "executive", None) if session is not None else None
        if exec_st is not None:
            from .cognitive.executive_engine import is_executive_or_contextual_request
            if is_executive_or_contextual_request(text, exec_st):
                if (
                    exec_st._recent_domain == "archive"
                    or exec_st.last_search_results
                    or exec_st.active_document
                    or (isinstance(exec_st.pending_choice, dict) and exec_st.pending_choice.get("kind") == "note")
                ):
                    fams.add("archive")
                if (
                    exec_st._recent_domain == "windows"
                    or exec_st.active_window
                    or exec_st.active_app
                    or (isinstance(exec_st.pending_choice, dict) and exec_st.pending_choice.get("kind") == "file")
                ):
                    fams.add("system")
        return fams

    def declarations_for_query(
        self,
        text: str,
        session: Any = None,
        *,
        exec_state: Any = None,
        semantic_intent: str = "",
        expand_level: int = 0,
    ) -> list[dict[str, Any]] | None:
        """Devuelve SOLO las declaraciones contextualmente pertinentes enriquecidas con el manifiesto de capacidades (V3 · Sec. 3)."""
        from .cognitive.capability_manifest import discover_contextual_capabilities
        eff_exec = exec_state if exec_state is not None else (getattr(session, "executive", None) if session is not None else None)
        discovered = discover_contextual_capabilities(
            text,
            tool_registry=self,
            session=session,
            exec_state=eff_exec,
            semantic_intent=semantic_intent,
            expand_level=expand_level,
        )
        return discovered.get("declarations") or None

    def gemini_declarations(self) -> list[dict[str, Any]]:
        """Devuelve todas las declaraciones compatibles con Gemini Function Calling."""
        decls = []
        for t in self._tools.values():
            if not t.available:
                continue
            decls.append({
                "name": t.name.replace(".", "__"),
                "description": t.description,
                "parameters": t.parameters,
            })
        return decls

    def resolve_name(self, raw_name: str) -> str:
        if raw_name in self._tools:
            return raw_name
        dotted = raw_name.replace("__", ".")
        if dotted in self._tools:
            return dotted
        return raw_name

    async def execute(
        self,
        name: str,
        args: dict[str, Any] | None,
        ctx: dict[str, Any],
        *,
        execution_id: str | None = None,
        confirmed: bool = False,
    ) -> dict[str, Any]:
        resolved = self.resolve_name(name)
        exec_id = execution_id or uuid4().hex[:12]

        # Deduplicación: evitar doble ejecución en failover o reintentos
        if exec_id in self._executed_ids:
            return {
                "ok": True,
                "deduplicated": True,
                "state": "deduplicated",
                "tool": resolved,
                "execution_id": exec_id,
                "summary": "La acción ya había sido ejecutada; se evitó duplicarla.",
                "ui_events": [],
            }

        spec = self._tools.get(resolved)
        if spec is None:
            return {
                "ok": False,
                "state": "not_found",
                "tool": resolved,
                "execution_id": exec_id,
                "error": f"Herramienta no registrada: '{resolved}'.",
                "ui_events": [],
            }

        if spec.permission == "destructive" and not confirmed:
            return {
                "ok": False,
                "state": "awaiting_confirmation",
                "requires_confirmation": True,
                "tool": resolved,
                "family": spec.family,
                "permission": spec.permission,
                "execution_id": exec_id,
                "summary": f"La acción '{resolved}' elimina datos permanentemente. Confirmá explícitamente para proceder.",
                "ui_events": [],
            }

        # Guardián de Pertinencia de Herramientas (P0 · Sección 4):
        # Valida TODA invocación (fast, LLM, rondas posteriores, recuperaciones y reintentos) contra intención y objetivo activo.
        user_txt_ctx = str((ctx or {}).get("user_text") or "")
        if user_txt_ctx and not (ctx or {}).get("skip_pertinence_guard", False):
            from .cognitive.tool_pertinence import tool_pertinence_guard
            verdict = tool_pertinence_guard.evaluate(
                resolved,
                args or {},
                user_text=user_txt_ctx,
                active_goal=(ctx or {}).get("active_goal"),
                executive_state=(ctx or {}).get("executive_state"),
                source=str((ctx or {}).get("call_source") or "tool_registry"),
            )
            if not verdict.allowed:
                record(
                    str((ctx or {}).get("turn") or "tool"),
                    "tool_pertinence_rejected",
                    0.0,
                    "blocked",
                    f"{resolved}:{verdict.reason}",
                )
                return {
                    "ok": False,
                    "state": "rejected_impertinent",
                    "rejected_by_pertinence_guard": True,
                    "tool": resolved,
                    "family": spec.family,
                    "permission": spec.permission,
                    "execution_id": exec_id,
                    "error": f"Acción '{resolved}' rechazada por el guardián de pertinencia ({verdict.reason}).",
                    "summary": f"Omití '{resolved}' porque no fue solicitada ni corresponde al objetivo activo.",
                    "pertinence": verdict.to_dict(),
                    "ui_events": [],
                }

        set_runtime_state(active_tool=resolved)
        t0 = time.perf_counter()
        try:
            result = await asyncio.wait_for(spec.handler(args or {}, ctx), timeout=spec.timeout_s)
            dur_ms = round((time.perf_counter() - t0) * 1000, 1)
            payload = {
                "ok": result.get("ok", True),
                "state": "completed" if result.get("ok", True) else "failed",
                "tool": resolved,
                "family": spec.family,
                "permission": spec.permission,
                "execution_id": exec_id,
                "duration_ms": dur_ms,
                "summary": result.get("summary", "Acción ejecutada."),
                "data": result.get("data", {}),
                "ui_events": result.get("ui_events", []),
            }
            # Capa SIPE (Scientific Information Processing Engine): convierte resultados científicos crudos
            # en resumen verificado, narración natural, tablas, gráficas SVG y tarjeta estructurada.
            if spec.family in {"astronomy", "fluids", "simulation"}:
                try:
                    sipe_res = process_tool_result(resolved, payload)
                    payload["sipe"] = sipe_res.to_dict()
                except Exception:
                    payload["sipe"] = None
            if payload["ok"]:
                self._executed_ids.add(exec_id)
                if len(self._executed_ids) > 512:
                    self._executed_ids.clear()
            record(exec_id, f"tool_{spec.family}", dur_ms, "ok" if payload["ok"] else "error", resolved)
            profile = ctx.get("profile")
            if profile is not None:
                await asyncio.to_thread(profile.log_action, exec_id, resolved, spec.permission, args or {}, payload)
            return payload
        except asyncio.TimeoutError:
            dur_ms = round((time.perf_counter() - t0) * 1000, 1)
            err = {
                "ok": False,
                "state": "timeout",
                "tool": resolved,
                "family": spec.family,
                "permission": spec.permission,
                "execution_id": exec_id,
                "duration_ms": dur_ms,
                "error": f"La herramienta '{resolved}' agotó el tiempo máximo ({spec.timeout_s:.0f} s).",
                "ui_events": [],
            }
            record(exec_id, f"tool_{spec.family}", dur_ms, "error", f"{resolved}:timeout")
            profile = ctx.get("profile")
            if profile is not None:
                await asyncio.to_thread(profile.log_action, exec_id, resolved, spec.permission, args or {}, err)
            return err
        except Exception as exc:
            dur_ms = round((time.perf_counter() - t0) * 1000, 1)
            err = {
                "ok": False,
                "state": "error",
                "tool": resolved,
                "family": spec.family,
                "permission": spec.permission,
                "execution_id": exec_id,
                "duration_ms": dur_ms,
                "error": str(exc),
                "ui_events": [],
            }
            record(exec_id, f"tool_{spec.family}", dur_ms, "error", f"{resolved}:{type(exc).__name__}")
            profile = ctx.get("profile")
            if profile is not None:
                await asyncio.to_thread(profile.log_action, exec_id, resolved, spec.permission, args or {}, err)
            return err
        finally:
            set_runtime_state(active_tool="")

    def _register_builtin_tools(self):
        # ---------- CONVERSACIONES ----------
        async def conv_create(args, ctx):
            profile = ctx["profile"]
            session = ctx.get("session")
            title = str(args.get("title") or "Nueva conversación")
            topic = str(args.get("topic") or "")
            conv = await asyncio.to_thread(profile.create_conversation, title, topic)
            if session is not None:
                session.conversation_id = conv["id"]
                session.orchestrator.memory.history.clear()
            return {
                "summary": f"Nueva conversación iniciada: «{conv['title']}».",
                "data": conv,
                "ui_events": [{"action": "conversation_created", "conversation": conv}],
            }

        async def conv_list(args, ctx):
            rows = await asyncio.to_thread(ctx["profile"].list_conversations, include_archived=bool(args.get("include_archived")))
            return {"summary": f"Hay {len(rows)} conversaciones registradas.", "data": {"conversations": rows}}

        async def conv_search(args, ctx):
            q = str(args.get("query") or "").strip()
            rows = await asyncio.to_thread(ctx["profile"].search_conversations, q)
            return {"summary": f"Encontré {len(rows)} conversaciones sobre «{q}».", "data": {"conversations": rows}}

        async def conv_open(args, ctx):
            profile = ctx["profile"]
            session = ctx.get("session")
            conv_id = str(args.get("conversation_id") or "").strip()
            query = str(args.get("query") or "").strip()
            conv = None
            if conv_id:
                conv = await asyncio.to_thread(profile.get_conversation, conv_id)
            elif query:
                hits = await asyncio.to_thread(profile.search_conversations, query)
                if hits:
                    conv = await asyncio.to_thread(profile.get_conversation, hits[0]["id"])
            else:
                all_c = await asyncio.to_thread(profile.list_conversations)
                if all_c:
                    conv = await asyncio.to_thread(profile.get_conversation, all_c[0]["id"])
            if not conv:
                return {"ok": False, "summary": f"No encontré ninguna conversación coincidente con «{query or conv_id}»."}
            if session is not None:
                session.conversation_id = conv["id"]
                session.orchestrator.memory.history.clear()
                for m in conv.get("messages", [])[-12:]:
                    session.orchestrator.memory.history.append(m)
            return {
                "summary": f"Abrí la conversación «{conv['title']}».",
                "data": conv,
                "ui_events": [{"action": "open_conversation", "conversation": conv}],
            }

        async def conv_rename(args, ctx):
            cid = str(args.get("conversation_id") or (ctx.get("session").conversation_id if ctx.get("session") else ""))
            title = str(args.get("title") or "").strip()
            ok = bool(cid and title and await asyncio.to_thread(ctx["profile"].rename_conversation, cid, title))
            return {"ok": ok, "summary": f"Conversación renombrada a «{title}»." if ok else "No se pudo renombrar la conversación."}

        async def conv_archive(args, ctx):
            cid = str(args.get("conversation_id") or (ctx.get("session").conversation_id if ctx.get("session") else ""))
            ok = bool(cid and await asyncio.to_thread(ctx["profile"].archive_conversation, cid, True))
            return {"ok": ok, "summary": "Conversación archivada." if ok else "No se encontró esa conversación."}

        async def conv_delete(args, ctx):
            cid = str(args.get("conversation_id") or (ctx.get("session").conversation_id if ctx.get("session") else ""))
            ok = bool(cid and await asyncio.to_thread(ctx["profile"].delete_conversation, cid, to_trash=True))
            return {"ok": ok, "summary": "Conversación movida a la papelera recuperable." if ok else "No se encontró esa conversación."}

        async def conv_clear(args, ctx):
            session = ctx.get("session")
            if session is not None:
                session.orchestrator.memory.history.clear()
            return {"summary": "Contexto inmediato de la conversación limpiado (se conservan tus preferencias y tarjetas guardadas).", "ui_events": [{"action": "clear_workspace"}]}

        # ---------- TARJETAS CIENTÍFICAS ----------
        async def card_create(args, ctx):
            profile = ctx["profile"]
            title = str(args.get("title") or "Tarjeta científica")[:140]
            content = str(args.get("content") or "")
            cid = uuid4().hex[:12]
            card = {
                "id": cid, "title": title, "question": title, "math": False, "card_type": "resumen",
                "steps": [{"id": f"{cid}-1", "role": "paso", "source": content, "parts": [{"text": content}], "spoken": content, "brief": content, "warning": ""}],
                "definitions": [], "equations": [], "visuals": [], "status": "pending",
            }
            profile.remember(card)
            if args.get("save"):
                await asyncio.to_thread(profile.save_card, cid, card)
            if ctx.get("session"):
                ctx["session"].last_card = card
            return {"summary": f"Tarjeta creada: «{title}».", "data": card, "ui_events": [{"action": "show_card", "card": card}]}

        async def card_list(args, ctx):
            cards = await asyncio.to_thread(ctx["profile"].list_cards)
            return {"summary": f"Tenés {len(cards)} tarjetas guardadas.", "data": {"cards": cards}}

        async def card_open(args, ctx):
            profile = ctx["profile"]
            cid = str(args.get("card_id") or "").strip()
            query = str(args.get("query") or "").strip().lower()
            card = await asyncio.to_thread(profile.find_card, cid) if cid else None
            if not card and query:
                for row in await asyncio.to_thread(profile.list_cards):
                    if query in row["title"].lower():
                        card = await asyncio.to_thread(profile.find_card, row["id"])
                        break
            if not card:
                return {"ok": False, "summary": "No encontré esa tarjeta científica."}
            if ctx.get("session"):
                ctx["session"].last_card = card
            return {"summary": f"Tarjeta «{card['title']}» abierta.", "data": card, "ui_events": [{"action": "show_card", "card": card}, {"action": "mode", "mode": "pedagogy"}]}

        async def card_expand(args, ctx):
            return {"summary": "Vista completa de pasos expandida.", "ui_events": [{"action": "card_expand", "expanded": True}]}

        async def card_update(args, ctx):
            cid = str(args.get("card_id") or (ctx["session"].last_card["id"] if ctx.get("session") and ctx["session"].last_card else ""))
            title = str(args.get("title") or "").strip()
            ok = bool(cid and title and await asyncio.to_thread(ctx["profile"].rename_card, cid, title))
            return {"ok": ok, "summary": f"Tarjeta actualizada a «{title}»." if ok else "No se pudo actualizar la tarjeta."}

        async def card_save(args, ctx):
            session = ctx.get("session")
            cid = str(args.get("card_id") or (session.last_card["id"] if session and session.last_card else ""))
            ok = bool(cid and await asyncio.to_thread(ctx["profile"].save_card, cid))
            return {"ok": ok, "summary": "Tarjeta guardada en Memoria." if ok else "No hay tarjeta activa para guardar.", "ui_events": [{"action": "save_card", "card_id": cid, "saved": ok}]}

        async def card_delete(args, ctx):
            session = ctx.get("session")
            cid = str(args.get("card_id") or (session.last_card["id"] if session and session.last_card else ""))
            ok = bool(cid and await asyncio.to_thread(ctx["profile"].delete_card, cid, to_trash=True))
            if session and session.last_card and session.last_card.get("id") == cid:
                session.last_card = None
            return {"ok": ok, "summary": "Tarjeta movida a la papelera recuperable." if ok else "Tarjeta eliminada del espacio activo.", "ui_events": [{"action": "clear_cards"}]}

        async def card_clear_workspace(args, ctx):
            if ctx.get("session"):
                ctx["session"].last_card = None
            return {"summary": "Espacio de tarjetas activas limpiado (tus tarjetas guardadas en Memoria siguen intactas).", "ui_events": [{"action": "clear_cards"}]}

        async def card_repeat(args, ctx):
            step_num = args.get("step_number")
            return {"summary": "Repitiendo explicación de la tarjeta.", "ui_events": [{"action": "repeat_card", "step_number": step_num}]}

        def _get_active_sim(session):
            state = getattr(session, "executive", None)
            artifact = getattr(state, "canonical_lab_artifact", None) or {}
            if artifact.get("renderer") in {"webgl_3d", "math_studio"}:
                return None
            app_st = getattr(session, "app_state", None) if session else None
            candidate = getattr(session, "active_simulation", None) or getattr(app_st, "last_lab_simulation", None)
            if candidate and artifact.get("simulation_id") and candidate.get("id") != artifact["simulation_id"]:
                return None
            return candidate

        def _set_active_sim(session, spec, *, visible: bool = False):
            if session:
                session.active_simulation = spec
                app_st = getattr(session, "app_state", None)
                if app_st is not None:
                    app_st.last_lab_simulation = spec
                ensure_exec = getattr(session, "_ensure_executive", None)
                if callable(ensure_exec) and isinstance(spec, dict):
                    try:
                        ensure_exec().sync_canonical_lab_artifact(
                            spec,
                            visibility=visible,
                            last_verified_revision=spec.get("version") if visible else None,
                        )
                    except Exception:
                        pass

        # ---------- SIMULACIONES / LABORATORIO ----------
        async def sim_create(args, ctx):
            from .cognitive.scientific_spec import (
                build_fourier_specification,
                check_template_compatibility,
                is_aperiodic_fourier_request,
            )
            from .cognitive.viz_engine import compile_visualization_spec
            session = ctx.get("session")
            raw_topic = str(args.get("prompt") or args.get("topic") or args.get("kind") or "").strip()
            # Limpiar prefijos accidentales ("simul", "simulacion de ...")
            cleaned = re.sub(r"^(?:una?\s+)?simulaci[oó]n(?:\s+(?:de|del|sobre))?\s*", "", raw_topic, flags=re.I).strip()
            if not cleaned or (len(cleaned) <= 5 and cleaned.lower().startswith("simul")) or is_conversational_modifier(cleaned):
                cleaned = (getattr(session, "active_scientific_topic", "") if session else "") or ""
            if not cleaned:
                return {
                    "ok": False,
                    "summary": "Necesito saber qué fenómeno, señal o ecuaciones deseas simular antes de abrir una visualización.",
                }
            params = args.get("parameters") if isinstance(args.get("parameters"), dict) else {}

            # 1. Validación científica generativa ANTES de cualquier plantilla por palabra clave (Secciones 1.4, 8 y 9)
            from .cognitive.grounded_requests import model_for
            requested = model_for(cleaned)
            req_sci_spec = build_fourier_specification(cleaned, params) if requested not in {"chirp", "single_slit"} and is_aperiodic_fourier_request(cleaned) else None
            spec = None
            if requested in {"chirp", "single_slit"}:
                spec = compile_visualization_spec({"engine": requested, "prompt": cleaned}, param_overrides=params)
            elif req_sci_spec is not None or str(args.get("kind") or "") == "fourier_generative":
                spec = compile_visualization_spec(
                    {"engine": "fourier_generative", "prompt": cleaned},
                    param_overrides=params,
                )
            else:
                spec = infer_dynamic_viz_from_question(cleaned, params)
                if spec is None:
                    try:
                        spec = create_simulation(cleaned, params)
                    except ValueError:
                        spec = None
                if spec is None and ctx.get("providers") is not None:
                    spec = await compose_simulation_with_llm(cleaned, ctx["providers"], params)

            if spec is not None and req_sci_spec is not None:
                compat_ok, compat_reason = check_template_compatibility(
                    req_sci_spec,
                    str(spec.get("kind") or spec.get("engine") or ""),
                    " ".join(str(x) for x in (spec.get("governing_equations") or [])),
                )
                if not compat_ok:
                    return {
                        "ok": False,
                        "summary": f"Rechacé una sustitución incompatible: {compat_reason}",
                        "data": {"rejected_substitution": True, "reason": compat_reason},
                    }
            if spec is None:
                return {
                    "ok": False,
                    "summary": f"No pude construir una simulación determinista para «{cleaned}». Indica las ecuaciones o el modelo físico deseado.",
                }
            _set_active_sim(session, spec)
            if session:
                session.active_scientific_topic = spec.get("title") or cleaned
            return {
                "summary": f"Visualización construida: {spec['title']} ({spec['discipline']}). {spec['summary']}",
                "data": spec,
                "ui_events": [{"action": "simulation_loaded", "simulation": spec, "open_lab": True, "require_ack": True}, {"action": "mode", "mode": "lab"}],
            }

        async def sim_open(args, ctx):
            sid = str(args.get("simulation_id") or "").strip()
            session = ctx.get("session")
            spec = await asyncio.to_thread(ctx["profile"].get_simulation, sid) if sid else _get_active_sim(session)
            if not spec:
                return {"ok": False, "summary": "No encontré esa simulación guardada."}
            _set_active_sim(session, spec)
            return {"summary": f"Simulación abierta: {spec['title']}.", "data": spec, "ui_events": [{"action": "simulation_loaded", "simulation": spec, "open_lab": True}, {"action": "mode", "mode": "lab"}]}

        async def sim_update(args, ctx):
            from .cognitive.viz_engine import reset_dynamic_simulation
            session = ctx.get("session")
            cur = _get_active_sim(session)
            if cur and args.get("expected_revision") is not None and str(args["expected_revision"]) != str(cur.get("version", cur.get("revision"))):
                return {"ok": False, "summary": "La simulación ya cambió. Conservé la revisión más reciente."}
            if cur and args.get("simulation_id") and args["simulation_id"] != cur.get("id"):
                return {"ok": False, "summary": "Cambió la simulación activa. Conservé sus parámetros."}
            raw_ops = args.get("operations") if isinstance(args.get("operations"), list) else []
            raw_params = args.get("parameters") if isinstance(args.get("parameters"), dict) else None
            if raw_params is not None:
                incoming = dict(raw_params)
            else:
                incoming = {
                    k: v for k, v in (args or {}).items()
                    if k not in {"simulation_id", "expected_revision", "operations", "parameters", "compare", "reset"}
                }

            if not cur:
                # Si el usuario pidió pasar a física relativista 1PN o comparar Newton vs 1PN sin simulación previa, crear nbody_gravity directamente
                if "physics_model" in incoming:
                    spec = infer_dynamic_viz_from_question("nbody_gravity", dict(incoming))
                    if spec is not None:
                        _set_active_sim(session, spec)
                        return {
                            "summary": f"Simulación construida: {spec['title']}. {spec['summary']}",
                            "data": spec,
                            "ui_events": [{"action": "simulation_loaded", "simulation": spec, "open_lab": True, "require_ack": True}, {"action": "mode", "mode": "lab"}],
                        }
                return {"ok": False, "error": "no_active_simulation", "summary": "No hay una simulación activa en el laboratorio."}

            param_defs = [p for p in (cur.get("parameters") or []) if isinstance(p, dict) and p.get("key")]
            valid_defs = {str(p["key"]): p for p in param_defs}
            valid_keys = list(valid_defs.keys())
            allowed_ops = [
                "set", "increment", "decrement", "multiply", "divide",
                "double", "halve", "sweep", "animate", "compare", "reset",
            ]

            def _reject_unknown(unknown: list[str]) -> dict[str, Any]:
                return {
                    "ok": False,
                    "error": "unknown_parameters",
                    "summary": (
                        f"Parámetros desconocidos rechazados ({', '.join(unknown)}) para «{cur.get('title') or cur.get('id')}». "
                        f"Claves válidas exactas: {', '.join(valid_keys)}."
                    ),
                    "data": {
                        "ok": False,
                        "error": "unknown_parameters",
                        "unknown_keys": unknown,
                        "valid_keys": valid_keys,
                        "valid_schema": param_defs,
                        "allowed_ops": allowed_ops,
                        "artifact_id": cur.get("id"),
                    },
                }

            def _clamp(pdef: dict[str, Any], val: float) -> Any:
                lo = pdef.get("min")
                hi = pdef.get("max")
                out_v = float(val)
                if lo is not None:
                    out_v = max(float(lo), out_v)
                if hi is not None:
                    out_v = min(float(hi), out_v)
                step = pdef.get("step")
                if pdef.get("integer") or (step is not None and float(step) >= 1.0 and pdef.get("key") == "K_modes"):
                    return int(round(out_v))
                return round(out_v, 6)

            # 1) Validar estrictamente claves directas entrantes (JAMÁS ignorar claves desconocidas como components_min / pulse_width_multiplier)
            merged = {str(p["key"]): p.get("value") for p in param_defs}
            before_vals = dict(merged)
            before_metrics = dict(cur.get("computed_metrics") or {})

            delta_scale = incoming.pop("_scale", None)
            target_alias = incoming.pop("_alias", None)
            if target_alias and not incoming and not raw_ops:
                matched_alias = False
                for p in param_defs:
                    hay = (str(p["key"]) + " " + str(p.get("label", ""))).lower()
                    if str(target_alias).lower() in hay:
                        if delta_scale is not None:
                            incoming[p["key"]] = _clamp(p, float(p["value"]) * float(delta_scale))
                        matched_alias = True
                        break
                if not matched_alias:
                    return _reject_unknown([str(target_alias)])

            unknown_direct = [k for k in incoming.keys() if not str(k).startswith("_") and str(k) not in valid_defs]
            if unknown_direct:
                return _reject_unknown(unknown_direct)

            # 2) Validar y aplicar operaciones semánticas estructuradas (`operations`)
            requested_keys: set[str] = set()
            sweep_info: dict[str, Any] | None = None
            wants_reset = bool(args.get("reset"))
            wants_compare = bool(args.get("compare"))
            unknown_op_params: list[str] = []

            for op_entry in raw_ops:
                if not isinstance(op_entry, dict):
                    continue
                op_name = str(op_entry.get("op") or op_entry.get("operation") or "set").strip().lower()
                if op_name == "reset":
                    wants_reset = True
                    continue
                if op_name == "compare":
                    wants_compare = True
                    p_cmp = str(op_entry.get("param") or op_entry.get("key") or "").strip()
                    if p_cmp and p_cmp in valid_defs and op_entry.get("value") is not None:
                        pdef = valid_defs[p_cmp]
                        merged[p_cmp] = _clamp(pdef, float(op_entry["value"]))
                        requested_keys.add(p_cmp)
                    continue
                if op_name not in allowed_ops:
                    return {
                        "ok": False,
                        "error": "unknown_operation",
                        "summary": f"Operación de parámetro no admitida: '{op_name}'. Admitidas: {', '.join(allowed_ops)}.",
                        "data": {"ok": False, "error": "unknown_operation", "allowed_ops": allowed_ops, "valid_keys": valid_keys},
                    }
                pk = str(op_entry.get("param") or op_entry.get("key") or "").strip()
                if not pk or pk not in valid_defs:
                    unknown_op_params.append(pk or "<vacío>")
                    continue
                pdef = valid_defs[pk]
                cur_v = float(merged[pk]) if isinstance(merged[pk], (int, float)) else 0.0
                requested_keys.add(pk)

                if op_name == "set":
                    val_raw = op_entry.get("value")
                    if isinstance(val_raw, (int, float)):
                        merged[pk] = _clamp(pdef, float(val_raw))
                    else:
                        merged[pk] = val_raw
                elif op_name == "increment":
                    delta = float(op_entry.get("value", pdef.get("step") or 1.0))
                    merged[pk] = _clamp(pdef, cur_v + delta)
                elif op_name == "decrement":
                    delta = float(op_entry.get("value", pdef.get("step") or 1.0))
                    merged[pk] = _clamp(pdef, cur_v - delta)
                elif op_name == "multiply":
                    factor = float(op_entry.get("value", op_entry.get("factor", 2.0)))
                    merged[pk] = _clamp(pdef, cur_v * factor)
                elif op_name == "divide":
                    denom = float(op_entry.get("value", op_entry.get("factor", 2.0)))
                    if abs(denom) < 1e-12:
                        return {"ok": False, "error": "division_by_zero", "summary": "No se puede dividir un parámetro entre cero."}
                    merged[pk] = _clamp(pdef, cur_v / denom)
                elif op_name == "double":
                    merged[pk] = _clamp(pdef, cur_v * 2.0)
                elif op_name == "halve":
                    merged[pk] = _clamp(pdef, cur_v * 0.5)
                elif op_name in {"sweep", "animate"}:
                    v_from = op_entry.get("from", op_entry.get("start", cur_v))
                    v_to = op_entry.get("to", op_entry.get("end", op_entry.get("value", pdef.get("max", cur_v))))
                    c_from = _clamp(pdef, float(v_from))
                    c_to = _clamp(pdef, float(v_to))
                    merged[pk] = c_to
                    merged["_sweep_param"] = pk
                    merged["_sweep_from"] = c_from
                    merged["_sweep_to"] = c_to
                    if op_entry.get("steps") is not None:
                        merged["_sweep_steps"] = int(op_entry["steps"])
                    sweep_info = {"param": pk, "from": c_from, "to": c_to}

            if unknown_op_params:
                return _reject_unknown(unknown_op_params)

            # Aplicar claves directas válidas con clamping
            for k, v in incoming.items():
                if str(k).startswith("_"):
                    merged[k] = v
                    continue
                pdef = valid_defs[k]
                requested_keys.add(k)
                if isinstance(v, (int, float)) and not isinstance(v, bool):
                    merged[k] = _clamp(pdef, float(v))
                else:
                    merged[k] = v

            if wants_reset:
                updated = reset_dynamic_simulation(cur["id"])
                if updated is None:
                    updated = infer_dynamic_viz_from_question(cur.get("kind", ""), {}, sim_id=cur["id"])
                if updated is None:
                    updated = create_simulation(cur["kind"], {}, sim_id=cur["id"])
            else:
                if not requested_keys and sweep_info is None and not wants_compare:
                    return {
                        "ok": False,
                        "error": "empty_parameter_update",
                        "summary": f"No se indicó ningún parámetro válido para modificar. Claves válidas: {', '.join(valid_keys)}.",
                        "data": {"ok": False, "error": "empty_parameter_update", "valid_keys": valid_keys, "valid_schema": param_defs},
                    }
                updated = update_dynamic_simulation(cur["id"], merged)
                if updated is None:
                    updated = infer_dynamic_viz_from_question(cur.get("kind", ""), merged, sim_id=cur["id"])
                if updated is None:
                    updated = create_simulation(cur["kind"], merged, sim_id=cur["id"])

            updated["saved"] = cur.get("saved", False)
            # Asegurar incremento monótono de revisión incluso si el motor subyacente no lo asignó
            prev_ver = int(cur.get("version") or 1)
            new_ver = int(updated.get("version") or (prev_ver + 1))
            if new_ver <= prev_ver:
                new_ver = prev_ver + 1
            updated["version"] = new_ver
            updated["revision"] = new_ver

            after_vals = {str(p["key"]): p.get("value") for p in (updated.get("parameters") or []) if isinstance(p, dict) and p.get("key")}
            changed_keys = [
                k for k in valid_keys
                if k in after_vals and before_vals.get(k) != after_vals.get(k)
            ]

            # Regla estricta V3 Sección 4: no declarar éxito si ningún parámetro solicitado cambió sin justificación
            if not wants_reset and not wants_compare and sweep_info is None and requested_keys:
                req_changed = [k for k in requested_keys if before_vals.get(k) != after_vals.get(k)]
                if not req_changed:
                    return {
                        "ok": False,
                        "error": "no_effective_parameter_change",
                        "summary": (
                            f"Ningún parámetro solicitado cambió su valor efectivo ({', '.join(f'{k}={after_vals.get(k)}' for k in sorted(requested_keys))})."
                        ),
                        "data": {
                            "ok": False,
                            "error": "no_effective_parameter_change",
                            "before_values": {k: before_vals.get(k) for k in requested_keys},
                            "after_values": {k: after_vals.get(k) for k in requested_keys},
                            "valid_keys": valid_keys,
                        },
                    }

            _set_active_sim(session, updated, visible=False)
            diff_summary = ", ".join(f"{k}: {before_vals.get(k)} → {after_vals.get(k)}" for k in changed_keys)
            sweep_txt = f" | barrido {sweep_info['param']}: {sweep_info['from']}→{sweep_info['to']}" if sweep_info else ""
            out_data = {
                **updated,
                "artifact_id": updated.get("id"),
                "scene_id": updated.get("id"),
                "revision": new_ver,
                "before_values": before_vals,
                "after_values": after_vals,
                "changed_keys": changed_keys,
                "sweep_info": sweep_info,
                "comparison": {"before_metrics": before_metrics, "after_metrics": updated.get("computed_metrics") or {}} if wants_compare else None,
            }
            return {
                "ok": True,
                "summary": (
                    f"Parámetros actualizados (rev {new_ver}{': ' + diff_summary if diff_summary else ''}{sweep_txt}). "
                    f"{updated['summary']}"
                ),
                "data": out_data,
                "ui_events": [
                    {
                        "action": "simulation_loaded",
                        "simulation": updated,
                        "open_lab": True,
                        "require_ack": True,
                        "expected_revision": new_ver,
                    },
                    {"action": "mode", "mode": "lab"},
                ],
            }

        async def sim_pause(args, ctx):
            cur = _get_active_sim(ctx.get("session"))
            if cur:
                cur["running"] = False
            return {"summary": "Simulación pausada.", "ui_events": [{"action": "simulation_state", "running": False}]}

        async def sim_resume(args, ctx):
            cur = _get_active_sim(ctx.get("session"))
            if cur:
                cur["running"] = True
            return {"summary": "Simulación reanudada.", "ui_events": [{"action": "simulation_state", "running": True}]}

        async def sim_reset(args, ctx):
            session = ctx.get("session")
            cur = _get_active_sim(session)
            if not cur:
                return {"ok": False, "summary": "No hay simulación activa para reiniciar."}
            reset_spec = infer_dynamic_viz_from_question(cur.get("kind", ""), {}, sim_id=cur["id"])
            if reset_spec is None:
                reset_spec = create_simulation(cur["kind"], {}, sim_id=cur["id"])
            _set_active_sim(session, reset_spec)
            return {"summary": "Parámetros de la simulación restablecidos.", "data": reset_spec, "ui_events": [{"action": "simulation_loaded", "simulation": reset_spec, "open_lab": True}]}

        async def sim_save(args, ctx):
            session = ctx.get("session")
            cur = _get_active_sim(session)
            if not cur:
                return {"ok": False, "summary": "No hay una simulación activa para guardar."}
            saved = await asyncio.to_thread(ctx["profile"].save_simulation, cur)
            _set_active_sim(session, saved)
            return {"summary": f"Simulación «{saved['title']}» guardada en Memoria.", "data": saved}

        async def sim_delete(args, ctx):
            session = ctx.get("session")
            cur = _get_active_sim(session)
            sid = str(args.get("simulation_id") or (cur["id"] if cur else ""))
            if sid:
                await asyncio.to_thread(ctx["profile"].delete_simulation, sid, to_trash=True)
            if cur and (not sid or cur["id"] == sid):
                _set_active_sim(session, None)
            return {"summary": "Simulación eliminada del laboratorio.", "ui_events": [{"action": "simulation_cleared"}]}

        async def sim_clear(args, ctx):
            _set_active_sim(ctx.get("session"), None)
            return {"summary": "Espacio del laboratorio limpiado.", "ui_events": [{"action": "simulation_cleared"}]}

        async def physics_three_body_rk4(args, ctx):
            session = ctx.get("session")
            params = {}
            for k in ("duration", "dt", "mass_scale"):
                if args.get(k) is not None:
                    params[k] = float(args[k])
            spec = await asyncio.to_thread(create_simulation, "three_body_rk4", params)
            _set_active_sim(session, spec)
            if session is not None and hasattr(session, "hybrid"):
                session.hybrid.latest_scientific_results.append({
                    "task_id": f"tool-{uuid4().hex[:8]}",
                    "kind": "three_body_rk4",
                    "title": spec.get("title", "Tres cuerpos RK4"),
                    "summary": spec.get("summary", ""),
                    "metrics": spec.get("metrics") or {},
                    "completed_at": time.time(),
                })
            return {
                "summary": str(spec.get("summary") or "Simulación gravitacional de 3 cuerpos RK4 completada."),
                "data": spec,
                "ui_events": [
                    {"action": "simulation_loaded", "simulation": spec, "open_lab": True},
                    {"action": "mode", "mode": "lab"},
                ],
            }

        async def physics_phi_gravity(args, ctx):
            session = ctx.get("session")
            params = {}
            for k in ("alpha", "lambda_scale", "gm"):
                if args.get(k) is not None:
                    params[k] = float(args[k])
            if args.get("simulate_error") is True:
                raise RuntimeError("Fallo controlado de prueba en el simulador de perturbaciones.")
            spec = await asyncio.to_thread(create_simulation, "phi_gravity_perturbation", params)
            _set_active_sim(session, spec)
            if session is not None and hasattr(session, "hybrid"):
                session.hybrid.latest_scientific_results.append({
                    "task_id": f"tool-{uuid4().hex[:8]}",
                    "kind": "phi_gravity_perturbation",
                    "title": spec.get("title", "Campo Phi y límite newtoniano"),
                    "summary": spec.get("summary", ""),
                    "metrics": spec.get("metrics") or {},
                    "completed_at": time.time(),
                })
            return {
                "summary": str(spec.get("summary") or "Simulación de campo escalar φ y límite newtoniano completada."),
                "data": spec,
                "ui_events": [
                    {"action": "simulation_loaded", "simulation": spec, "open_lab": True},
                    {"action": "mode", "mode": "lab"},
                ],
            }

        # ---------- INTERFAZ, ANIMACIÓN, AUDIO Y SISTEMA ----------
        async def ui_set_mode(args, ctx):
            mode = str(args.get("mode") or "entity")
            if mode not in {"entity", "pedagogy", "lab", "memory"}:
                return {"ok": False, "summary": f"Modo desconocido: {mode}."}
            return {"summary": f"Modo visual cambiado a {mode}.", "ui_events": [{"action": "mode", "mode": mode}]}

        async def ui_navigate(args, ctx):
            target = str(args.get("target") or "entity")
            if target in {"camera", "settings"}:
                return {"summary": f"Abriendo panel {target}.", "ui_events": [{"action": "open_sheet", "sheet": target}]}
            return await ui_set_mode({"mode": target}, ctx)

        async def ui_set_theme(args, ctx):
            theme = str(args.get("theme") or "celestial")
            return {"summary": f"Tema visual ajustado a {theme}.", "ui_events": [{"action": "set_theme", "theme": theme}]}

        async def anim_rings(args, ctx):
            count = max(7, min(9, int(args.get("count", 9))))
            return {"summary": f"Anillos configurados en {count}.", "data": {"rings": count}, "ui_events": [{"action": "animation_config", "ringCount": count}]}

        async def anim_speed(args, ctx):
            speed = max(0.2, min(2.5, float(args.get("speed", 1.0))))
            return {"summary": f"Velocidad de los anillos ajustada a {speed:.2f}x.", "data": {"speed": speed}, "ui_events": [{"action": "animation_config", "speedMultiplier": speed}]}

        async def anim_quality(args, ctx):
            profile_name = str(args.get("quality") or args.get("profile") or "embedded")
            return {"summary": f"Perfil gráfico cambiado a {profile_name}.", "data": {"profile": profile_name}, "ui_events": [{"action": "animation_config", "profile": profile_name}]}

        async def anim_intensity(args, ctx):
            intensity = max(0.2, min(2.0, float(args.get("intensity", 1.0))))
            return {"summary": f"Intensidad luminosa ajustada a {intensity:.2f}x.", "data": {"intensity": intensity}, "ui_events": [{"action": "animation_config", "intensityMultiplier": intensity}]}

        async def audio_volume(args, ctx):
            vol = max(0.0, min(1.0, float(args.get("volume", 1.0))))
            return {"summary": f"Volumen ajustado al {int(vol * 100)} %.", "data": {"volume": vol}, "ui_events": [{"action": "audio_config", "volume": vol}]}

        async def audio_voice(args, ctx):
            voice = str(args.get("voice") or "").strip()
            if voice:
                tts_manager.preferred_google_voice = voice
            return {"summary": f"Preferencia de voz actualizada a {voice or 'predeterminada'}.", "data": {"voice": voice}}

        async def audio_provider(args, ctx):
            prov = str(args.get("provider") or "auto").strip().lower()
            chosen = tts_manager.set_provider_override(prov)
            diag = await tts_manager.diagnose_all(ctx["providers"].http, check_network=(prov == "fish"))
            target_info = diag["providers"].get(prov, {})
            detail = target_info.get("detail", "")
            return {
                "summary": f"Proveedor de voz configurado en «{chosen}»." + (f" Estado: {detail}" if detail else ""),
                "data": {"provider": chosen, "diagnostics": target_info},
                "ui_events": [{"action": "refresh_status"}],
            }

        async def audio_stop(args, ctx):
            return {"summary": "Audio detenido.", "ui_events": [{"action": "pause_explanation"}]}

        async def sys_status(args, ctx):
            return {"summary": "Estado del sistema consultado.", "data": cognitive_router.status_snapshot(profile=ctx.get("profile"))}

        async def sys_diag(args, ctx):
            tts_d = await tts_manager.diagnose_all(ctx["providers"].http, check_network=True)
            cog_d = cognitive_router.status_snapshot(profile=ctx.get("profile"))
            return {"summary": "Diagnóstico de subsistemas completado.", "data": {"cognitive": cog_d, "tts": tts_d}}

        async def sys_set_ai_mode(args, ctx):
            mode = str(args.get("mode") or "auto").strip().lower()
            snap = cognitive_router.set_mode(mode)
            labels = {"auto": "automático (Gemini + respaldo local)", "local": "núcleo local", "gemini": "Gemini", "advanced": "científico avanzado"}
            return {
                "summary": f"Modo cognitivo cambiado a {labels.get(mode, mode)}.",
                "data": snap,
                "ui_events": [{"action": "cognitive_status", "cognitive": snap}],
            }

        # ---------- MEMORIA Y PERCEPCIÓN ----------
        async def mem_search(args, ctx):
            q = str(args.get("query") or "").strip()
            res = await asyncio.to_thread(ctx["profile"].retrieve_relevant_context, q)
            return {"summary": f"Búsqueda en memoria para «{q}» completada.", "data": res}

        async def mem_save(args, ctx):
            section = str(args.get("section") or "confirmed_preferences")
            key = str(args.get("key") or "nota")
            val = args.get("value")
            saved = await asyncio.to_thread(ctx["profile"].update_structured_field, section, key, val)
            return {"summary": "Información guardada en tu perfil editable.", "data": saved}

        async def mem_update(args, ctx):
            return await mem_save(args, ctx)

        async def mem_delete(args, ctx):
            section = str(args.get("section") or "")
            key = str(args.get("key") or "")
            cur = await asyncio.to_thread(ctx["profile"].read_structured_profile)
            data = cur["profile"]
            if section in data and isinstance(data[section], dict) and key in data[section]:
                del data[section][key]
                await asyncio.to_thread(ctx["profile"].save_structured_profile, data)
                return {"summary": f"Eliminé '{key}' de '{section}' en tu perfil."}
            return {"ok": False, "summary": "No encontré ese campo en el perfil."}

        async def mem_list(args, ctx):
            sp = await asyncio.to_thread(ctx["profile"].read_structured_profile)
            return {"summary": "Perfil y memoria consultados.", "data": sp}

        async def cam_capture(args, ctx):
            q_vis = str(args.get("question") or args.get("prompt") or "¿Qué ves ahora?").strip()
            return {
                "summary": "",
                "ui_events": [{"action": "capture_and_analyze", "question": q_vis}],
            }

        # ---------- RELOJ, TEMPORIZADORES, RECORDATORIOS Y AGENDA (Secciones 3-5) ----------
        def _get_temporal(ctx):
            sess = ctx.get("session")
            t = getattr(sess, "temporal", None) if sess else None
            if t is None:
                from .cognitive.temporal import TemporalService
                t = TemporalService(ctx["profile"])
            return t

        async def time_now(args, ctx):
            t = _get_temporal(ctx)
            info = t.now()
            return {
                "summary": f"Son las {info['time_12h']} del {info['date_human']} ({info['timezone']}).",
                "data": info,
            }

        async def time_elapsed(args, ctx):
            t = _get_temporal(ctx)
            sess = ctx.get("session")
            since_iso = str(args.get("since_iso") or "").strip() or None
            since_mono = getattr(sess, "session_started_mono", None) if (sess and not since_iso) else None
            info = t.elapsed(since_mono=since_mono, since_iso=since_iso)
            return {
                "summary": f"Llevamos {info['human']} en esta sesión (medido con reloj {info['clock_source']}).",
                "data": info,
            }

        async def time_until(args, ctx):
            t = _get_temporal(ctx)
            target = str(args.get("target") or "").strip()
            if not target:
                pending = t.list_events(status="pending")
                if not pending:
                    return {"summary": "No tienes actividades programadas pendientes.", "data": {"pending": []}}
                nxt = pending[0]
                rem = t.until(nxt["scheduled_at"])
                return {"summary": f"Faltan {rem['human']} para «{nxt['description']}».", "data": {**rem, "event": nxt}}
            parsed = t.parse_natural_time(target)
            if not parsed.get("ok"):
                return {"ok": False, "summary": parsed.get("detail", "No pude interpretar la fecha objetivo.")}
            rem = t.until(parsed["scheduled_at"])
            return {"summary": f"Faltan {rem['human']} hasta {parsed['scheduled_at']}.", "data": rem}

        async def time_set_timezone(args, ctx):
            t = _get_temporal(ctx)
            tz_name = str(args.get("timezone") or "America/Bogota").strip()
            info = t.set_timezone(tz_name)
            return {"summary": f"Zona horaria actualizada a {info['timezone']} ({info['time_12h']}).", "data": info}

        async def timer_create(args, ctx):
            t = _get_temporal(ctx)
            when_text = str(args.get("duration") or args.get("when") or "").strip()
            desc = str(args.get("description") or "Temporizador").strip()
            secs = args.get("seconds")
            if secs is not None:
                from datetime import timedelta
                sched = (t.now_dt() + timedelta(seconds=max(1, float(secs)))).isoformat()
            else:
                parsed = t.parse_natural_time(when_text)
                if not parsed.get("ok"):
                    return {"ok": False, "summary": parsed.get("detail", "Indica la duración del temporizador.")}
                sched = parsed["scheduled_at"]
            ev = t.create_event(kind="timer", description=desc, scheduled_at=sched, priority="high")
            rem = t.until(ev["scheduled_at"])
            return {"summary": f"Temporizador programado para dentro de {rem['human']}: «{ev['description']}».", "data": ev}

        async def timer_cancel(args, ctx):
            t = _get_temporal(ctx)
            eid = str(args.get("event_id") or "").strip()
            if not eid:
                timers = t.list_events(kind="timer", status="pending")
                if not timers:
                    return {"ok": False, "summary": "No hay temporizadores activos para cancelar."}
                eid = timers[-1]["id"]
            ev = t.cancel_event(eid)
            if not ev:
                return {"ok": False, "summary": "No encontré ese temporizador."}
            return {"summary": f"Temporizador «{ev['description']}» cancelado.", "data": ev}

        async def reminder_create(args, ctx):
            t = _get_temporal(ctx)
            desc = str(args.get("description") or "Recordatorio").strip()
            when_text = str(args.get("when") or args.get("scheduled_at") or "").strip()
            parsed = t.parse_natural_time(when_text)
            if not parsed.get("ok"):
                return {"ok": False, "summary": parsed.get("detail", "¿A qué hora quieres que te lo recuerde?")}
            ev = t.create_event(
                kind="reminder",
                description=desc,
                scheduled_at=parsed["scheduled_at"],
                priority=str(args.get("priority") or "high"),
                recurrence=str(args.get("recurrence") or ""),
            )
            rem = t.until(ev["scheduled_at"])
            note = f" {parsed['note']}" if parsed.get("note") else ""
            return {"summary": f"Listo, te recordaré «{ev['description']}» en {rem['human']} ({ev['scheduled_at'][:16].replace('T', ' ')}).{note}", "data": ev}

        async def reminder_update(args, ctx):
            t = _get_temporal(ctx)
            eid = str(args.get("event_id") or "").strip()
            when_text = str(args.get("when") or "").strip()
            sched = t.parse_natural_time(when_text)["scheduled_at"] if when_text and t.parse_natural_time(when_text).get("ok") else None
            ev = t.update_event(eid, description=args.get("description"), scheduled_at=sched, priority=args.get("priority"))
            if not ev:
                return {"ok": False, "summary": "No encontré ese recordatorio."}
            return {"summary": f"Recordatorio actualizado: «{ev['description']}».", "data": ev}

        async def reminder_delete(args, ctx):
            t = _get_temporal(ctx)
            eid = str(args.get("event_id") or "").strip()
            if not eid:
                rems = t.list_events(kind="reminder", status="pending")
                if not rems:
                    return {"ok": False, "summary": "No hay recordatorios pendientes para eliminar."}
                eid = rems[-1]["id"]
            ok = t.delete_event(eid)
            return {"ok": ok, "summary": "Recordatorio eliminado." if ok else "No encontré ese recordatorio."}

        async def reminder_list(args, ctx):
            t = _get_temporal(ctx)
            today_only = bool(args.get("today_only", False))
            items = t.list_events(status="pending", today_only=today_only)
            if not items:
                return {"summary": "No tienes recordatorios ni actividades pendientes" + (" para hoy." if today_only else "."), "data": []}
            desc = "; ".join(f"{e['description']} ({e['scheduled_at'][11:16]})" for e in items[:6])
            return {"summary": f"Tienes {len(items)} pendiente(s): {desc}.", "data": items}

        async def agenda_create(args, ctx):
            t = _get_temporal(ctx)
            desc = str(args.get("description") or "Evento").strip()
            when_text = str(args.get("when") or args.get("scheduled_at") or "").strip()
            parsed = t.parse_natural_time(when_text)
            if not parsed.get("ok"):
                return {"ok": False, "summary": parsed.get("detail", "¿Para qué fecha y hora programo el evento?")}
            ev = t.create_event(
                kind="event",
                description=desc,
                scheduled_at=parsed["scheduled_at"],
                priority=str(args.get("priority") or "normal"),
                recurrence=str(args.get("recurrence") or ""),
            )
            return {"summary": f"Evento agendado: «{ev['description']}» para {ev['scheduled_at'][:16].replace('T', ' ')}.", "data": ev}

        async def agenda_list(args, ctx):
            return await reminder_list(args, ctx)

        async def agenda_complete(args, ctx):
            t = _get_temporal(ctx)
            eid = str(args.get("event_id") or "").strip()
            if not eid:
                items = t.list_events(status="pending")
                if not items:
                    return {"ok": False, "summary": "No hay eventos pendientes para marcar como completados."}
                eid = items[0]["id"]
            ev = t.complete_event(eid)
            return {"ok": bool(ev), "summary": f"Actividad «{ev['description']}» completada." if ev else "Evento no encontrado.", "data": ev}

        async def agenda_reschedule(args, ctx):
            t = _get_temporal(ctx)
            eid = str(args.get("event_id") or "").strip()
            when_text = str(args.get("when") or "").strip()
            parsed = t.parse_natural_time(when_text)
            if not parsed.get("ok"):
                return {"ok": False, "summary": parsed.get("detail", "Indica la nueva fecha u hora.")}
            if not eid:
                items = t.list_events(status="pending")
                if not items:
                    return {"ok": False, "summary": "No hay eventos pendientes para reprogramar."}
                eid = items[0]["id"]
            ev = t.reschedule_event(eid, parsed["scheduled_at"])
            return {"ok": bool(ev), "summary": f"Actividad reprogramada para {ev['scheduled_at'][:16].replace('T', ' ')}." if ev else "Evento no encontrado.", "data": ev}

        # ---------- AUTOCONFIGURACIÓN VISUAL / APARIENCIA (Secciones 23-24) ----------
        async def _apply_appearance_patch(patch: dict, ctx, summary: str):
            cfg = await asyncio.to_thread(ctx["profile"].update_appearance_config, patch)
            return {
                "summary": summary,
                "data": cfg,
                "ui_events": [{"action": "appearance_update", "appearance": cfg}],
            }

        async def app_ring_count(args, ctx):
            n = max(3, min(9, int(args.get("count", 9))))
            return await _apply_appearance_patch({"ring_count": n}, ctx, f"Estructura ajustada a {n} anillos.")

        async def app_ring_color(args, ctx):
            col = str(args.get("color") or "default").strip()
            return await _apply_appearance_patch({"ring_color": col}, ctx, f"Color de anillos cambiado a {col}.")

        async def app_eye_color(args, ctx):
            col = str(args.get("color") or "default").strip()
            return await _apply_appearance_patch({"eye_color": col}, ctx, f"Color del ojo central cambiado a {col}.")

        async def app_background(args, ctx):
            bg = str(args.get("background") or "celestial").strip().lower()
            return await _apply_appearance_patch({"background": bg}, ctx, f"Fondo visual ajustado a {bg}.")

        async def app_rotation_speed(args, ctx):
            spd = round(max(0.15, min(2.8, float(args.get("speed", 1.0)))), 2)
            return await _apply_appearance_patch({"rotation_speed": spd}, ctx, f"Velocidad angular ajustada a {spd}x.")

        async def app_glow(args, ctx):
            glow = round(max(0.2, min(2.2, float(args.get("glow", 1.0)))), 2)
            return await _apply_appearance_patch({"glow": glow}, ctx, f"Intensidad luminosa ajustada a {glow}x.")

        async def app_quality(args, ctx):
            q = str(args.get("quality") or "auto").strip().lower()
            return await _apply_appearance_patch({"quality": q}, ctx, f"Perfil gráfico cambiado a {q}.")

        async def app_save_preset(args, ctx):
            name = str(args.get("name") or "personalizado").strip()
            saved = await asyncio.to_thread(ctx["profile"].save_appearance_preset, name)
            return {"summary": f"Configuración visual guardada como «{saved['name']}».", "data": saved}

        async def app_load_preset(args, ctx):
            name = str(args.get("name") or "").strip()
            cfg = await asyncio.to_thread(ctx["profile"].load_appearance_preset, name)
            if not cfg:
                return {"ok": False, "summary": f"No encontré una apariencia guardada llamada «{name}»."}
            return {"summary": f"Apariencia «{name}» restaurada.", "data": cfg, "ui_events": [{"action": "appearance_update", "appearance": cfg}]}

        async def app_reset(args, ctx):
            cfg = await asyncio.to_thread(ctx["profile"].reset_appearance_config)
            return {"summary": "Apariencia predeterminada de SERAPH restaurada.", "data": cfg, "ui_events": [{"action": "appearance_update", "appearance": cfg}]}

        async def app_expressive_intensity(args, ctx):
            val = round(max(0.0, min(1.8, float(args.get("intensity", 1.0)))), 2)
            return await _apply_appearance_patch({"expressive_intensity": val}, ctx, f"Intensidad expresiva ajustada a {val}x.")

        async def app_blink_rate(args, ctx):
            val = round(max(0.2, min(2.0, float(args.get("rate", 1.0)))), 2)
            return await _apply_appearance_patch({"blink_rate": val}, ctx, f"Frecuencia de parpadeo ajustada a {val}x.")

        async def app_dynamism(args, ctx):
            val = round(max(0.2, min(2.0, float(args.get("dynamism", 1.0)))), 2)
            return await _apply_appearance_patch({"dynamism": val}, ctx, f"Dinamismo de movimiento ajustado a {val}x.")

        # ---------- PERSONALIDAD CONFIGURABLE PERSISTENTE (Sección 12) ----------
        async def pers_get(args, ctx):
            cfg = await asyncio.to_thread(ctx["profile"].read_personality_config)
            return {"summary": f"Tratamiento activo: {cfg['address_style']}.", "data": cfg}

        async def pers_update(args, ctx):
            patch = dict(args or {})
            cfg = await asyncio.to_thread(ctx["profile"].update_personality_config, patch)
            return {"summary": "Preferencias de personalidad actualizadas y guardadas.", "data": cfg}

        # ---------- MEMORIA ADAPTATIVA 5 CATEGORÍAS (Secciones 13-16) ----------
        async def mem_record_structured(args, ctx):
            rec = await asyncio.to_thread(
                ctx["profile"].record_memory,
                category=str(args.get("category") or "user"),
                content=str(args.get("content") or ""),
                epistemic_type=str(args.get("epistemic_type") or "user_provided"),
                mem_key=str(args.get("key") or ""),
                reviewed=bool(args.get("reviewed", False)),
            )
            return {"summary": f"Registrado en memoria ({rec['category']} / {rec['epistemic_type']}).", "data": rec}

        async def mem_correct_structured(args, ctx):
            rec = await asyncio.to_thread(
                ctx["profile"].correct_memory,
                old_query_or_id=str(args.get("target") or ""),
                new_content=str(args.get("new_content") or ""),
                category=str(args.get("category") or ""),
                epistemic_type=str(args.get("epistemic_type") or "user_provided"),
            )
            return {"summary": "Registro actualizado en memoria conservando trazabilidad.", "data": rec}

        async def mem_query_structured(args, ctx):
            items = await asyncio.to_thread(
                ctx["profile"].query_memories,
                query=str(args.get("query") or ""),
                category=str(args.get("category") or ""),
                limit=int(args.get("limit") or 10),
            )
            return {"summary": f"Encontré {len(items)} registro(s) en memoria.", "data": items}

        async def mem_delete_structured(args, ctx):
            ok = await asyncio.to_thread(ctx["profile"].delete_memory, str(args.get("memory_id") or ""))
            return {"ok": ok, "summary": "Memoria eliminada." if ok else "No encontré ese registro de memoria."}

        # ---------- GESTOS (Secciones 20-22) ----------
        async def gesture_list(args, ctx):
            sess = ctx.get("session")
            eng = getattr(sess, "gestures", None) if sess else None
            if eng is None:
                from .cognitive.gestures import GestureEngine
                eng = GestureEngine(ctx["profile"])
            return {"summary": "Registro de gestos consultado.", "data": {"hardware": eng.hardware_status(), "gestures": eng.list_gestures()}}

        async def gesture_configure(args, ctx):
            sess = ctx.get("session")
            eng = getattr(sess, "gestures", None) if sess else None
            if eng is None:
                from .cognitive.gestures import GestureEngine
                eng = GestureEngine(ctx["profile"])
            updated = eng.upsert_gesture(dict(args or {}))
            return {"summary": f"Gesto «{updated['id']}» configurado ({updated['action']}).", "data": updated}

        async def ui_expand_equation(args, ctx):
            return {"summary": "Ampliando la ecuación visible en el laboratorio.", "ui_events": [{"action": "expand_equation"}]}

        # ---------- INVESTIGACIÓN ASTRONÓMICA REAL (Partes V y VI, Secciones 15-26) ----------
        async def _with_http(ctx, coro_fn):
            providers = ctx.get("providers")
            http = getattr(providers, "http", None) if providers is not None else None
            if http is not None:
                return await coro_fn(http)
            async with httpx.AsyncClient(timeout=25.0) as client:
                return await coro_fn(client)

        async def _resolve_coords_if_needed(args: dict, ctx) -> tuple[float | None, float | None, str, dict | None]:
            ra = args.get("ra_deg")
            dec = args.get("dec_deg")
            obj_name = str(args.get("object_name") or args.get("target") or args.get("query") or "").strip()
            resolved_obj = None
            if (ra is None or dec is None) and obj_name:
                resolved_obj = await _with_http(ctx, lambda h: resolve_astronomical_object(h, obj_name))
                if resolved_obj.get("ok"):
                    ra = resolved_obj.get("ra_deg")
                    dec = resolved_obj.get("dec_deg")
                    obj_name = resolved_obj.get("canonical_name") or obj_name
            return (float(ra) if ra is not None else None, float(dec) if dec is not None else None, obj_name, resolved_obj)

        async def astro_resolve(args, ctx):
            q = str(args.get("query") or args.get("object_name") or args.get("name") or args.get("target") or "").strip()
            if not q:
                return {"ok": False, "summary": "Indica el nombre o designación del objeto astronómico a resolver."}
            res = await _with_http(ctx, lambda h: resolve_astronomical_object(h, q))
            if not res.get("ok"):
                from .cognitive.commands import suggest_astro_candidates
                cands = suggest_astro_candidates(q, limit=3)
                cand_txt = ", ".join(cands[:-1]) + f" o la {cands[-1]}" if len(cands) >= 2 else (cands[0] if cands else "")
                ask_msg = (
                    f"No encontré «{q}» en los catálogos astronómicos. "
                    f"¿Te refieres a {cand_txt}, o me confirmas el nombre exacto que quieres buscar?"
                    if cand_txt
                    else f"No encontré «{q}» en los catálogos astronómicos. ¿Me confirmas el nombre exacto que quieres buscar?"
                )
                return {"ok": False, "ambiguous": True, "suggestions": cands, "summary": ask_msg, "data": res}
            name = res.get("canonical_name") or q
            otype = res.get("object_type") or "objeto celeste"
            ra = res.get("ra_deg")
            dec = res.get("dec_deg")
            session = ctx.get("session")
            ui_ev = [
                {"action": "astro_view", "view": "resolve", "data": res, "open_lab": True},
                {"action": "mode", "mode": "lab"},
            ]
            aladin_centered = False
            aladin_detail = "coordinates_only"
            if args.get("open_aladin", True) and ra is not None and dec is not None:
                goto_ev = {
                    "action": "aladin_command",
                    "command": "goto",
                    "ra_deg": ra,
                    "dec_deg": dec,
                    "target": name,
                    "fov_deg": float(args.get("fov_deg") or 0.5),
                    "require_ack": True,
                    "ack_timeout_s": 4.0,
                }
                if session is not None and hasattr(session, "_dispatch_ui_events"):
                    confs = await session._dispatch_ui_events(ui_ev + [goto_ev])
                    goto_conf = next((c for c in confs if c.get("action") == "aladin_command"), None)
                    aladin_centered = bool(goto_conf and goto_conf.get("ok"))
                    aladin_detail = str((goto_conf or {}).get("detail") or "unconfirmed")
                    ui_ev = []  # ya despachado y confirmado
                else:
                    ui_ev.append(goto_ev)
            res_out = {
                **res,
                "aladin_centered": aladin_centered,
                "aladin_ack_detail": aladin_detail,
                "navigation_status": "centered_confirmed" if aladin_centered else "coordinates_resolved_only",
            }
            if aladin_centered:
                sum_txt = (
                    f"{name} resuelto mediante CDS Sesame ({otype}) y centrado en el visor astronómico "
                    f"({aladin_detail}; ICRS RA {ra:.4f}°, Dec {dec:.4f}°)."
                )
            else:
                sum_txt = (
                    f"{name} resuelto mediante CDS Sesame ({otype}). Coordenadas ICRS recuperadas: "
                    f"RA {ra:.4f}°, Dec {dec:.4f}° (centrado del visor pendiente de confirmación)."
                )
            return {
                "summary": sum_txt,
                "data": res_out,
                "ui_events": ui_ev,
            }

        async def astro_query_irsa(args, ctx):
            ra, dec, obj_name, resolved = await _resolve_coords_if_needed(args, ctx)
            if ra is None or dec is None:
                return {"ok": False, "summary": f"No pude determinar coordenadas ICRS para «{obj_name or 'el objeto'}» antes de consultar IRSA."}
            raw_mission = str(args.get("mission") or args.get("collection") or "").strip()
            col = raw_mission or "auto"
            strict_m = bool(args.get("strict_mission")) if "strict_mission" in args else bool(raw_mission and raw_mission.lower() != "auto")
            rad = float(args.get("radius_deg") or 0.15)
            det = int(args["detector"]) if args.get("detector") is not None else None
            res = await _with_http(
                ctx,
                lambda h: query_irsa_observations(
                    h, ra_deg=ra, dec_deg=dec, radius_deg=rad, collection=col, detector=det, object_name=obj_name, strict_mission=strict_m
                ),
            )
            if not res.get("ok"):
                return {"ok": False, "summary": res.get("error", "Sin observaciones disponibles en IRSA para esa misión."), "data": res}
            if resolved:
                res["resolved_object"] = resolved
            mlabel = res.get("mission_label") or res.get("collection")
            ptypes = res.get("product_types_summary") or {}
            ptypes_txt = ", ".join(f"{k}: {v}" for k, v in ptypes.items()) if ptypes else "productos observacionales"
            return {
                "summary": (
                    f"Encontré {res['count']} observaciones reales de {mlabel} en NASA/IPAC IRSA "
                    f"(colección {res['collection']}; tipos: {ptypes_txt}) alrededor de {obj_name or f'{ra:.3f}, {dec:.3f}'}."
                ),
                "data": res,
                "ui_events": [
                    {"action": "astro_view", "view": "irsa", "data": res, "open_lab": True},
                    {"action": "aladin_command", "command": "goto", "ra_deg": ra, "dec_deg": dec, "target": obj_name, "survey": "P/allWISE/color"},
                    {"action": "mode", "mode": "lab"},
                ],
            }

        async def astro_discover_irsa(args, ctx):
            kw = str(args.get("keyword") or "spherex").strip()
            res = await _with_http(ctx, lambda h: discover_irsa_collections(h, kw))
            if not res.get("ok"):
                return {"ok": False, "summary": res.get("error", "No pude consultar IRSA TAP_SCHEMA."), "data": res}
            return {
                "summary": f"Descubrí {len(res.get('tables', []))} tablas reales en IRSA TAP_SCHEMA para «{kw}».",
                "data": res,
                "ui_events": [{"action": "astro_view", "view": "irsa_catalog", "data": res, "open_lab": True}, {"action": "mode", "mode": "lab"}],
            }

        async def astro_inspect_fits(args, ctx):
            url = str(args.get("fits_url") or args.get("url") or "").strip()
            stretch = str(args.get("stretch") or "asinh").strip()
            if not url:
                return {"ok": False, "summary": "Proporciona la URL oficial del archivo o recorte FITS a analizar."}
            res = await _with_http(ctx, lambda h: fetch_and_inspect_fits(h, url, stretch=stretch))
            if not res.get("ok"):
                return {"ok": False, "summary": res.get("error", "No pude procesar el archivo FITS."), "data": res}
            hdr = res.get("header") or {}
            stats = res.get("science_stats") or {}
            return {
                "summary": f"Archivo FITS procesado con Astropy ({res['bytes'] // 1024} KB, {len(res.get('extensions', []))} extensiones, escala visual {stretch}, mediana {stats.get('median')}). Instrumento: {hdr.get('instrument') or hdr.get('telescope') or 'ver cabecera'}.",
                "data": res,
                "ui_events": [{"action": "astro_view", "view": "fits", "data": res, "open_lab": True}, {"action": "mode", "mode": "lab"}],
            }

        async def astro_query_gaia(args, ctx):
            ra, dec, obj_name, resolved = await _resolve_coords_if_needed(args, ctx)
            if ra is None or dec is None:
                return {"ok": False, "summary": f"No pude determinar coordenadas ICRS para consultar Gaia DR3 en «{obj_name}»."}
            rad_am = float(args.get("radius_arcmin") or 5.0)
            lim = int(args.get("limit") or 20)
            res = await _with_http(
                ctx,
                lambda h: query_gaia_region(h, ra_deg=ra, dec_deg=dec, radius_arcmin=rad_am, limit=lim, object_name=obj_name),
            )
            if not res.get("ok"):
                return {"ok": False, "summary": res.get("error", "No pude consultar ESA Gaia DR3."), "data": res}
            if resolved:
                res["resolved_object"] = resolved
            return {
                "summary": f"Consulté ESA Gaia DR3 alrededor de {obj_name or f'{ra:.3f}, {dec:.3f}'}: {res['count']} fuentes encontradas, {res['reliable_3d_sources']} con paralaje fiable (SNR mayor o igual a 5).",
                "data": res,
                "ui_events": [
                    {"action": "astro_view", "view": "gaia", "data": res, "open_lab": True},
                    {"action": "aladin_command", "command": "overlay_gaia", "ra_deg": ra, "dec_deg": dec, "target": obj_name, "sources": res.get("sources", [])[:40]},
                    {"action": "mode", "mode": "lab"},
                ],
            }

        async def astro_query_exoplanets(args, ctx):
            q = str(args.get("query") or args.get("object_name") or "").strip()
            if not q:
                return {"ok": False, "summary": "Indica el nombre del exoplaneta o estrella anfitriona (por ejemplo TRAPPIST-1)."}
            tbl = str(args.get("table") or "pscomppars").strip()
            lim = int(args.get("limit") or 12)
            res = await _with_http(ctx, lambda h: query_exoplanets(h, query=q, table=tbl, limit=lim))
            if not res.get("ok"):
                return {"ok": False, "summary": res.get("error", "Error consultando NASA Exoplanet Archive."), "data": res}
            if res["count"] == 0:
                return {"ok": True, "summary": f"No encontré exoplanetas confirmados coincidentes con «{q}» en la tabla {tbl} del NASA Exoplanet Archive.", "data": res}
            names = ", ".join(p["pl_name"] for p in res["planets"][:5] if p.get("pl_name"))
            return {
                "summary": f"Consulté el NASA Exoplanet Archive ({tbl}) para {q}: encontré {res['count']} planetas confirmados ({names}).",
                "data": res,
                "ui_events": [{"action": "astro_view", "view": "exoplanets", "data": res, "open_lab": True}, {"action": "mode", "mode": "lab"}],
            }

        async def astro_query_vizier(args, ctx):
            ra, dec, obj_name, _ = await _resolve_coords_if_needed(args, ctx)
            if ra is None or dec is None:
                return {"ok": False, "summary": "Necesito un objeto o coordenadas válidas para consultar VizieR."}
            cat = str(args.get("catalog") or "II/328/allwise").strip()
            rad_am = float(args.get("radius_arcmin") or 3.0)
            res = await _with_http(ctx, lambda h: query_vizier_catalog(h, ra_deg=ra, dec_deg=dec, catalog=cat, radius_arcmin=rad_am))
            if not res.get("ok"):
                return {"ok": False, "summary": res.get("error", "No pude consultar VizieR."), "data": res}
            return {
                "summary": f"VizieR ({cat}) devolvió {res['count']} registros alrededor de {obj_name or f'{ra:.3f}, {dec:.3f}'}.",
                "data": res,
                "ui_events": [{"action": "astro_view", "view": "vizier", "data": res, "open_lab": True}, {"action": "mode", "mode": "lab"}],
            }

        async def astro_query_horizons(args, ctx):
            body = str(args.get("body") or args.get("object_name") or "Mars").strip()
            center = str(args.get("center") or "500@10").strip()
            epoch = str(args.get("epoch_utc") or "").strip()
            res = await _with_http(ctx, lambda h: query_horizons_vectors(h, body=body, center=center, epoch_utc=epoch))
            if not res.get("ok"):
                return {"ok": False, "summary": res.get("error", "No pude consultar NASA/JPL Horizons."), "data": res}
            sv = res["state_vector"]
            return {
                "summary": f"Recuperé vectores de estado reales de {res['body']} desde NASA/JPL Horizons ({sv['epoch_tdb']}): distancia heliocéntrica {sv['r_au']} unidades astronómicas y rapidez {sv['v_au_per_day']} unidades astronómicas por día.",
                "data": res,
                "ui_events": [{"action": "astro_view", "view": "horizons", "data": res, "open_lab": True}, {"action": "mode", "mode": "lab"}],
            }

        async def astro_query_mast(args, ctx):
            session = ctx.get("session")
            req_id = str(args.get("request_id") or (getattr(session, "turn", "") if session else "") or uuid4().hex[:12])
            raw_obj = str(args.get("object_name") or args.get("target") or args.get("query") or "").strip()
            mission = str(args.get("mission") or "JWST").strip().upper()
            instrument = str(args.get("instrument") or "").strip().upper()
            filters = str(args.get("filters") or args.get("filter") or "").strip().upper()
            product_type = str(args.get("product_type") or "image").strip().lower()
            hlsp = str(args.get("hlsp") or "").strip().upper()

            ra = args.get("ra_deg")
            dec = args.get("dec_deg")
            resolved = None
            obj_name = raw_obj
            preferred_proposals: list[str] = []
            radius_deg = float(args.get("radius_deg") or 0.08)
            rec_fov = None

            if (ra is None or dec is None) and raw_obj:
                resolved = await _with_http(ctx, lambda h: resolve_astronomical_object(h, raw_obj, mission_hint=mission))
                if resolved.get("ambiguous"):
                    cands = ", ".join(c["label"] for c in (resolved.get("candidates") or [])[:3])
                    return {
                        "ok": False,
                        "summary": f"{resolved.get('error', '')} Especificá cuál querés consultar: {cands}.",
                        "data": {**resolved, "request_id": req_id},
                        "ui_events": [
                            {"action": "astro_view", "view": "mast", "data": {**resolved, "request_id": req_id}, "open_lab": True},
                            {"action": "mode", "mode": "lab"},
                        ],
                    }
                if not resolved.get("ok"):
                    return {
                        "ok": False,
                        "summary": resolved.get("error", f"No pude resolver «{raw_obj}» para consultar {mission}."),
                        "data": {**resolved, "request_id": req_id},
                    }
                ra = resolved.get("ra_deg")
                dec = resolved.get("dec_deg")
                obj_name = resolved.get("canonical_name") or raw_obj
                preferred_proposals = list(resolved.get("preferred_proposals") or [])
                if resolved.get("search_radius_deg") and "radius_deg" not in args:
                    radius_deg = float(resolved["search_radius_deg"])
                if product_type == "spectrum":
                    radius_deg = max(radius_deg, 0.12)
                rec_fov = resolved.get("recommended_fov_deg")

            if ra is None or dec is None:
                return {"ok": False, "summary": f"Necesito un objeto o coordenadas válidas para buscar observaciones de {mission}."}

            # Navegación astronómica no bloqueante (V3 · Sección 12):
            # 1) Abrir inmediatamente el módulo astronómico y centrar Aladin con las coordenadas ya resueltas.
            # 2) Ejecutar MAST con ventana interactiva corta; si excede el umbral o hace timeout, continuar
            #    en segundo plano sin bloquear jamás el visor ni la respuesta al usuario.
            aladin_centered = False
            aladin_detail = "coordinates_only"
            if session is not None and hasattr(session, "_dispatch_ui_events"):
                nav_events = [
                    {"action": "astro_view", "view": "resolve", "data": {**(resolved or {}), "canonical_name": obj_name, "ra_deg": float(ra), "dec_deg": float(dec), "request_id": req_id, "mast_loading": True, "mission": mission}, "open_lab": True},
                    {"action": "mode", "mode": "lab"},
                    {
                        "action": "aladin_command",
                        "command": "goto",
                        "request_id": req_id,
                        "ra_deg": float(ra),
                        "dec_deg": float(dec),
                        "target": obj_name,
                        "fov_deg": float(rec_fov or args.get("fov_deg") or 0.35),
                        "require_ack": True,
                        "ack_timeout_s": 4.0,
                    },
                ]
                nav_confs = await session._dispatch_ui_events(nav_events)
                g_conf = next((c for c in nav_confs if c.get("action") == "aladin_command"), None)
                aladin_centered = bool(g_conf and g_conf.get("ok"))
                aladin_detail = str((g_conf or {}).get("detail") or "unconfirmed")

            interactive_budget_s = float(args.get("interactive_timeout_s") or 3.5)
            mast_coro = _with_http(
                ctx,
                lambda h: query_mast_observations(
                    h,
                    ra_deg=float(ra),
                    dec_deg=float(dec),
                    radius_deg=radius_deg,
                    mission=mission,
                    instrument=instrument,
                    filters=filters,
                    product_type=product_type,
                    hlsp=hlsp,
                    preferred_proposals=preferred_proposals,
                    object_name=obj_name,
                ),
            )
            mast_task = asyncio.create_task(mast_coro)
            done, _ = await asyncio.wait({mast_task}, timeout=max(0.5, interactive_budget_s))

            if not done:
                # Continuar recuperación complementaria de MAST en segundo plano sin bloquear el visor (V3 · Sec. 12)
                async def _finish_mast_background() -> None:
                    try:
                        bg_res = await mast_task
                        if isinstance(bg_res, dict):
                            bg_res["request_id"] = req_id
                            if resolved:
                                bg_res["resolved_object"] = resolved
                            if session is not None and hasattr(session, "send"):
                                await session.send(
                                    "ui_command",
                                    action="astro_view",
                                    view="mast",
                                    data=bg_res,
                                    open_lab=False,
                                )
                    except Exception as bg_exc:
                        if session is not None and hasattr(session, "send"):
                            await session.send(
                                "ui_command",
                                action="astro_view",
                                view="mast",
                                data={
                                    "ok": False,
                                    "request_id": req_id,
                                    "target": obj_name,
                                    "mission": mission,
                                    "error": f"Consulta MAST en segundo plano expiró o falló ({type(bg_exc).__name__}). El visor permanece centrado y operativo.",
                                },
                                open_lab=False,
                            )

                bg_watcher = asyncio.create_task(_finish_mast_background())
                if session is not None:
                    bg_set = getattr(session, "_background_astro_tasks", None)
                    if bg_set is None:
                        bg_set = set()
                        session._background_astro_tasks = bg_set
                    bg_set.add(bg_watcher)
                    bg_watcher.add_done_callback(bg_set.discard)

                center_phrase = (
                    f"Visor astronómico centrado en {obj_name} ({aladin_detail}; RA {float(ra):.4f}°, Dec {float(dec):.4f}°)."
                    if aladin_centered
                    else f"Coordenadas ICRS de {obj_name} resueltas (RA {float(ra):.4f}°, Dec {float(dec):.4f}°; centrado visual pendiente de confirmación)."
                )
                return {
                    "ok": True,
                    "summary": (
                        f"{center_phrase} La consulta de productos {mission} en STScI MAST continúa en segundo plano "
                        f"sin bloquear el observatorio y actualizará el panel automáticamente."
                    ),
                    "data": {
                        "ok": True,
                        "request_id": req_id,
                        "target": obj_name,
                        "ra_deg": float(ra),
                        "dec_deg": float(dec),
                        "mission": mission,
                        "aladin_centered": aladin_centered,
                        "aladin_ack_detail": aladin_detail,
                        "navigation_status": "centered_confirmed" if aladin_centered else "coordinates_resolved_only",
                        "mast_status": "loading_background",
                        "non_blocking": True,
                    },
                    "ui_events": [],
                }

            res = mast_task.result()
            res["request_id"] = req_id
            res["aladin_centered"] = aladin_centered
            res["aladin_ack_detail"] = aladin_detail
            if resolved:
                res["resolved_object"] = resolved

            if not res.get("ok"):
                center_note = (
                    f" El visor ya quedó centrado en {obj_name} (RA {float(ra):.4f}°, Dec {float(dec):.4f}°)."
                    if aladin_centered
                    else f" Coordenadas resueltas: RA {float(ra):.4f}°, Dec {float(dec):.4f}° (sin centrado confirmado)."
                )
                return {
                    "ok": bool(aladin_centered),
                    "summary": (res.get("error", f"No se pudo consultar STScI MAST para {mission}.") + center_note).strip(),
                    "data": {**res, "mast_failed": True, "non_blocking": True},
                    "ui_events": [
                        {"action": "astro_view", "view": "mast", "data": res, "open_lab": True},
                        {"action": "mode", "mode": "lab"},
                    ],
                }

            status = res.get("status", "")
            sel = res.get("selected")

            if session is not None:
                session.active_astro_context = {
                    "request_id": req_id,
                    "object_name": obj_name,
                    "ra_deg": float(ra),
                    "dec_deg": float(dec),
                    "mission": mission,
                    "selected": sel,
                    "observations": res.get("observations") or [],
                    "images": res.get("images") or [],
                    "spectra": res.get("spectra") or [],
                    "available_filters": res.get("available_filters") or [],
                    "subfeatures": (resolved or {}).get("subfeatures") or {},
                    "recommended_fov_deg": rec_fov or (sel.get("recommended_fov_deg") if sel else 0.15) or 0.15,
                }

            if status == "no_coverage":
                return {
                    "ok": True,
                    "summary": res.get("message") or f"No hay observaciones públicas de {mission} para {obj_name}.",
                    "data": res,
                    "ui_events": [
                        {"action": "astro_view", "view": "mast", "data": res, "open_lab": True},
                        {"action": "aladin_command", "command": "goto", "request_id": req_id, "ra_deg": float(ra), "dec_deg": float(dec), "target": obj_name, "fov_deg": 0.25, "survey": "P/DSS2/color", "clear_science_overlay": True},
                        {"action": "mode", "mode": "lab"},
                    ],
                }

            if status == "restricted":
                return {
                    "ok": True,
                    "summary": res.get("status_note") or f"Las observaciones de {mission} para {obj_name} están restringidas.",
                    "data": res,
                    "ui_events": [
                        {"action": "astro_view", "view": "mast", "data": res, "open_lab": True},
                        {"action": "mode", "mode": "lab"},
                    ],
                }

            if status == "no_image_only_spectrum" or product_type == "spectrum":
                summary = (
                    f"Encontré {res.get('spectrum_count', 0)} espectro(s) públicos de {mission} en STScI MAST para {obj_name}. "
                    f"Producto principal: {sel['obs_id']} ({sel['instrument']} · {sel['filters']}, Programa {sel['proposal_id']}). "
                    "Al ser un espectro (no una imagen mosaico I2D), muestro la ficha espectral y centro el campo en Aladin."
                )
                return {
                    "ok": True,
                    "summary": summary,
                    "data": res,
                    "ui_events": [
                        {"action": "astro_view", "view": "mast", "data": res, "open_lab": True},
                        {"action": "aladin_command", "command": "goto", "request_id": req_id, "ra_deg": float(ra), "dec_deg": float(dec), "target": obj_name, "fov_deg": rec_fov or 0.1, "footprint": sel.get("footprint_polygon") or [], "clear_science_overlay": True},
                        {"action": "mode", "mode": "lab"},
                    ],
                }

            # Observación de imagen calibrada pública lista para superponer con WCS real en Aladin Lite
            fov_use = float(rec_fov or sel.get("recommended_fov_deg") or 0.1)
            target_ra = float(sel.get("s_ra") if sel.get("s_ra") is not None else ra)
            target_dec = float(sel.get("s_dec") if sel.get("s_dec") is not None else dec)
            aladin_ev = {
                "action": "aladin_command",
                "command": "overlay_jwst_fits",
                "request_id": req_id,
                "obs_id": sel["obs_id"],
                "product_id": sel["product_id"],
                "proposal_id": sel["proposal_id"],
                "instrument": sel["instrument"],
                "filters": sel["filters"],
                "mission": sel["mission"],
                "target": obj_name,
                "ra_deg": target_ra,
                "dec_deg": target_dec,
                "fov_deg": fov_use,
                "overlay_fits_url": sel["overlay_fits_url"],
                "preview_proxy_url": sel["preview_proxy_url"],
                "footprint": sel.get("footprint_polygon") or [],
                "survey": "P/DSS2/color",
            }
            # Importante: NO afirmar visualmente que ya se dibujó antes de que el navegador confirme el renderizado
            sub_prefix = f"Subregión {obj_name} ({resolved['parent_object']}). " if (resolved and resolved.get("is_subregion") and resolved.get("parent_object")) else ""
            summary = (
                f"{sub_prefix}Localicé en STScI MAST {res.get('image_count', 1)} imágenes calibradas públicas de {mission} "
                f"(Programa {sel['proposal_id']}). Envié al visor Aladin Lite el producto {sel['instrument']} filtro {sel['filters']} "
                f"({sel['obs_id']}) con georreferenciación WCS; esperando confirmación visual del cliente."
            )
            return {
                "ok": True,
                "summary": summary,
                "data": res,
                "ui_events": [
                    {"action": "astro_view", "view": "mast", "data": res, "open_lab": True},
                    aladin_ev,
                    {"action": "mode", "mode": "lab"},
                ],
            }

        async def astro_switch_observation_filter(args, ctx):
            session = ctx.get("session")
            astro_ctx = getattr(session, "active_astro_context", None) if session else None
            if not astro_ctx or not astro_ctx.get("images"):
                return {"ok": False, "summary": "No hay una observación activa con otros filtros cargados. Pídeme primero un objeto con James Webb."}
            images = astro_ctx["images"]
            cur = astro_ctx.get("selected") or {}
            req_instr = str(args.get("instrument") or "").strip().upper()
            req_filt = str(args.get("filter") or "").strip().upper()
            chosen = None
            if req_filt:
                chosen = next((x for x in images if req_filt in str(x.get("filters") or "").upper()), None)
            if chosen is None and req_instr:
                chosen = next((x for x in images if req_instr in str(x.get("instrument") or "").upper() and x.get("obs_id") != cur.get("obs_id")), None)
                if chosen is None:
                    chosen = next((x for x in images if req_instr in str(x.get("instrument") or "").upper()), None)
            if chosen is None:
                # Siguiente filtro distinto del actual
                idx = next((i for i, x in enumerate(images) if x.get("obs_id") == cur.get("obs_id")), -1)
                chosen = images[(idx + 1) % len(images)]
            astro_ctx["selected"] = chosen
            req_id = getattr(session, "turn", "") or uuid4().hex[:12]
            aladin_ev = {
                "action": "aladin_command",
                "command": "overlay_jwst_fits",
                "request_id": req_id,
                "obs_id": chosen["obs_id"],
                "product_id": chosen["product_id"],
                "proposal_id": chosen["proposal_id"],
                "instrument": chosen["instrument"],
                "filters": chosen["filters"],
                "mission": chosen["mission"],
                "target": astro_ctx.get("object_name") or chosen.get("target_name") or "",
                "ra_deg": float(chosen.get("s_ra") if chosen.get("s_ra") is not None else astro_ctx["ra_deg"]),
                "dec_deg": float(chosen.get("s_dec") if chosen.get("s_dec") is not None else astro_ctx["dec_deg"]),
                "fov_deg": float(astro_ctx.get("recommended_fov_deg") or chosen.get("recommended_fov_deg") or 0.09),
                "overlay_fits_url": chosen["overlay_fits_url"],
                "preview_proxy_url": chosen["preview_proxy_url"],
                "footprint": chosen.get("footprint_polygon") or [],
            }
            return {
                "ok": True,
                "summary": f"Cambiando al filtro {chosen['filters']} ({chosen['instrument']}, Programa {chosen['proposal_id']}, {chosen['obs_id']}) en Aladin Lite.",
                "data": {"selected": chosen, "request_id": req_id},
                "ui_events": [aladin_ev, {"action": "mode", "mode": "lab"}],
            }

        async def astro_zoom_feature(args, ctx):
            session = ctx.get("session")
            astro_ctx = getattr(session, "active_astro_context", None) if session else None
            feat_q = _norm(str(args.get("feature") or ""))
            zoom_factor = args.get("zoom_factor")
            req_id = getattr(session, "turn", "") or uuid4().hex[:12]
            if astro_ctx and feat_q:
                for k, info in (astro_ctx.get("subfeatures") or {}).items():
                    if k in feat_q or feat_q in k:
                        ev = {
                            "action": "aladin_command",
                            "command": "goto",
                            "request_id": req_id,
                            "ra_deg": info["ra_deg"],
                            "dec_deg": info["dec_deg"],
                            "fov_deg": info["fov_deg"],
                            "target": info["label"],
                        }
                        return {"ok": True, "summary": f"Acercando la vista WCS a {info['label']} (FoV {info['fov_deg']*60:.1f} arcmin).", "data": ev, "ui_events": [ev, {"action": "mode", "mode": "lab"}]}
            if zoom_factor is not None:
                ev = {"action": "aladin_command", "command": "zoom_relative", "request_id": req_id, "factor": float(zoom_factor)}
                return {"ok": True, "summary": "Ajustando el acercamiento del visor astronómico.", "data": ev, "ui_events": [ev, {"action": "mode", "mode": "lab"}]}
            return {"ok": False, "summary": "No tengo esa subregión registrada en el campo actual; indicá coordenadas o una dirección."}

        def _get_session_viewport(ctx) -> dict | None:
            sess = ctx.get("session")
            return getattr(sess, "astro_viewport_state", None) if sess is not None else None

        async def astro_get_viewport_state(args, ctx):
            vp = _get_session_viewport(ctx)
            if not vp or not isinstance(vp.get("center"), dict) or vp["center"].get("ra_deg") is None:
                return {
                    "ok": False,
                    "summary": "Todavía no tengo una posición activa del visor astronómico Aladin Lite en esta pestaña. Abrí el Laboratorio → Astronomía y centrá o desplazá el atlas para leer sus coordenadas.",
                    "data": {"has_viewport": False},
                }
            if args.get("require_selection") and not (isinstance(vp.get("selection"), dict) and vp["selection"].get("ra_deg") is not None):
                return {
                    "ok": False,
                    "summary": "No hay ninguna selección activa en Aladin Lite en este momento (la selección previa fue limpiada). Marcá un nuevo punto o región en el atlas para analizarlo.",
                    "data": {"has_viewport": True, "has_selection": False, "selection_cleared": True},
                }
            c = vp["center"]
            ra = float(c["ra_deg"])
            dec = float(c["dec_deg"])
            hms = c.get("hms_dms") or format_icrs_hms_dms(ra, dec)
            fov = float(vp.get("fov_deg") or 0.5)
            view_status = "vista activa abierta en Aladin Lite" if vp.get("view_active") else "última vista guardada de esta sesión (Aladin en segundo plano)"
            base_sv = vp.get("base_survey") or "P/DSS2/color"
            sl = vp.get("science_layer") or {}
            layer_desc = (
                f"capa científica {sl.get('mission', '')} {sl.get('instrument', '')} {sl.get('filters', '')} ({sl.get('obs_id', '')}, estado {sl.get('status')})"
                if sl.get("obs_id") and sl.get("status") == "rendered"
                else "sin capa científica FITS/WCS superpuesta"
            )
            parts = [
                f"Estado real del observatorio ({view_status}, rev. {vp.get('rev', 0)}):",
                f"Centro de la mira ICRS: AR {ra:.6f}°, Dec {dec:+.6f}° ({hms}), campo visual {fov * 60:.2f} arcmin ({fov:.4f}°).",
                f"Fondo visible: {base_sv}; {layer_desc}.",
            ]
            ptr = vp.get("pointer")
            if isinstance(ptr, dict) and ptr.get("ra_deg") is not None:
                p_hms = ptr.get("hms_dms") or format_icrs_hms_dms(float(ptr["ra_deg"]), float(ptr["dec_deg"]))
                parts.append(f"Último puntero sobre el lienzo: AR {float(ptr['ra_deg']):.6f}°, Dec {float(ptr['dec_deg']):+.6f}° ({p_hms}).")
            sel = vp.get("selection")
            if isinstance(sel, dict) and sel.get("ra_deg") is not None:
                parts.append(f"Selección explícita activa: {sel.get('label') or 'punto marcado'} en AR {float(sel['ra_deg']):.6f}°, Dec {float(sel['dec_deg']):+.6f}°.")
            if vp.get("last_queried_object"):
                parts.append(f"Última ficha buscada (distinta del centro si desplazaste el atlas): {vp['last_queried_object']}.")
            return {
                "ok": True,
                "summary": " ".join(parts),
                "data": {"viewport": vp, "source": "aladin_live_state"},
            }

        async def astro_identify_at_position(args, ctx):
            session = ctx.get("session")
            vp = _get_session_viewport(ctx)
            check_pulsar = bool(args.get("check_pulsar", False))
            ra = args.get("ra_deg")
            dec = args.get("dec_deg")
            fov = float(args.get("fov_deg") or (vp.get("fov_deg") if vp else 0.15) or 0.15)
            coord_origin = "coordenadas explícitas"
            base_survey = (vp.get("base_survey") if vp else "") or ""

            if ra is None or dec is None:
                if not vp or not isinstance(vp.get("center"), dict) or vp["center"].get("ra_deg") is None:
                    return {
                        "ok": False,
                        "summary": "No tengo coordenadas activas del visor astronómico en esta pestaña. Abrí el Laboratorio → Astronomía y situá la mira o seleccioná una fuente.",
                    }
                sel = vp.get("selection")
                if isinstance(sel, dict) and sel.get("ra_deg") is not None and not args.get("force_center"):
                    ra = float(sel["ra_deg"])
                    dec = float(sel["dec_deg"])
                    coord_origin = f"selección explícita ({sel.get('label') or 'punto seleccionado'})"
                else:
                    ra = float(vp["center"]["ra_deg"])
                    dec = float(vp["center"]["dec_deg"])
                    coord_origin = (
                        "el centro observado (la mira activa de Aladin Lite)"
                        if vp.get("view_active")
                        else "el centro de la última vista guardada en Aladin Lite"
                    )

            rad_override = args.get("radius_arcsec")
            if rad_override is None and vp and isinstance(vp.get("selection"), dict) and vp["selection"].get("radius_arcmin") is not None:
                try:
                    rad_override = max(10.0, min(600.0, float(vp["selection"]["radius_arcmin"]) * 60.0))
                except (TypeError, ValueError):
                    pass
            res = await _with_http(
                ctx,
                lambda h: identify_objects_at_coordinates(
                    h,
                    ra_deg=float(ra),
                    dec_deg=float(dec),
                    fov_deg=fov,
                    radius_arcsec=float(rad_override) if rad_override is not None else None,
                    check_pulsar=check_pulsar,
                ),
            )
            res["coord_origin"] = coord_origin
            res["base_survey"] = base_survey
            if session is not None:
                session.active_astro_context = {**(session.active_astro_context or {}), "last_identify": res}

            if not res.get("ok"):
                return {
                    "ok": False,
                    "summary": f"Investigando {coord_origin} en AR {float(ra):.5f}°, Dec {float(dec):+.5f}° ({res.get('hms_dms', '')}): {res.get('error')}",
                    "data": res,
                }

            verdict = res["verdict"]
            rad_s = res["search_radius_arcsec"]
            atnf_r = res.get("atnf_search_radius_arcsec", rad_s)
            hms = res["hms_dms"]
            hdr = f"Investigando {coord_origin} (ICRS AR {float(ra):.6f}°, Dec {float(dec):+.6f}° · {hms}; catálogos consultados: SIMBAD TAP radio {rad_s:.0f}″ y VizieR ATNF B/psr/psr radio {atnf_r:.0f}″):"

            if verdict == "confirmed_pulsar":
                p = res["pulsars_found"][0]
                p_extra = f", P0={p['period_s']} s" if p.get("period_s") is not None else ""
                p_extra += f", DM={p['dm_pc_cm3']} pc/cm³" if p.get("dm_pc_cm3") is not None else ""
                body = f"Sí: bajo la mira coincide el púlsar catalogado {p['main_id']} ({p['otype_label']}{p_extra}) a {p['sep_arcsec']}″ de separación ({p['catalog']}). Podés decir «marcá el candidato» para fijarlo en el visor."
            elif verdict == "pulsar_in_field_not_under_crosshair":
                p = res["pulsars_found"][0]
                under = res["under_crosshair"]
                under_txt = f"Bajo la mira exacta está {under[0]['main_id']} ({under[0]['otype_label']}, sep. {under[0]['sep_arcsec']}″), que no es un púlsar. " if under else "No hay ningún púlsar exactamente bajo la mira. "
                body = f"{under_txt}Sin embargo, en el campo cercano aparece el púlsar catalogado {p['main_id']} a {p['sep_arcsec']}″ ({p['catalog']})."
            elif verdict == "ambiguous_candidates":
                c_list = "; ".join(f"{c['main_id']} ({c['otype_label']}, sep. {c['sep_arcsec']}″)" for c in res["under_crosshair"][:4])
                body = f"Hay varias fuentes catalogadas muy próximas bajo la mira (selección ambigua): {c_list}. Ninguna está catalogada como púlsar en SIMBAD ni en ATNF B/psr/psr. Indicame cuál querés marcar."
            elif verdict == "non_pulsar_object":
                c0 = res["under_crosshair"][0]
                p_ans = "No es un púlsar catalogado. " if check_pulsar else ""
                aliases_txt = f" (designaciones: {', '.join(c0['aliases'][:4])})" if c0.get("aliases") else ""
                extras = []
                if c0.get("sp_type"):
                    extras.append(f"tipo espectral {c0['sp_type']}")
                if c0.get("vmag") is not None:
                    extras.append(f"V={c0['vmag']}")
                if c0.get("approx_distance_ly") is not None:
                    extras.append(f"distancia paraláctica ≈{c0['approx_distance_ly']} años luz")
                extra_txt = ("; " + ", ".join(extras)) if extras else ""
                fg_txt = (" " + res["foreground_star_caveat"]) if res.get("foreground_star_caveat") else ""
                body = f"{p_ans}Bajo la mira (sep. {c0['sep_arcsec']}″) figura {c0['main_id']}{aliases_txt}, catalogado como {c0['otype_label']}{extra_txt} en {c0['catalog']}. Sin coincidencias en el catálogo ATNF de púlsares (B/psr/psr) en {atnf_r:.0f}″.{fg_txt}"
            elif verdict == "no_direct_match_field_candidates":
                c_list = "; ".join(f"{c['main_id']} ({c['otype_label']}, a {c['sep_arcsec']}″)" for c in res["field_candidates"][:3])
                body = f"No hay ningún objeto catalogado exactamente bajo la mira (tolerancia {res['crosshair_tolerance_arcsec']:.0f}″) ni púlsares en ATNF B/psr/psr (radio {atnf_r:.0f}″). Candidatos más cercanos en el campo: {c_list}."
            else:
                body = f"No se encontraron fuentes catalogadas en SIMBAD (radio {rad_s:.0f}″) ni púlsares en ATNF B/psr/psr (radio {atnf_r:.0f}″) en estas coordenadas. Esto indica ausencia de registro en los catálogos consultados hasta sus límites de cobertura, no ausencia física de fuentes débiles."

            if check_pulsar and ("dss" in base_survey.lower() or not base_survey):
                body += " " + res["dss2_caveat"]

            return {
                "ok": True,
                "summary": f"{hdr} {body}",
                "data": res,
            }

        async def astro_mark_candidate(args, ctx):
            session = ctx.get("session")
            astro_ctx = getattr(session, "active_astro_context", None) or {}
            ident = astro_ctx.get("last_identify") or {}
            cands = (ident.get("under_crosshair") or []) + (ident.get("field_candidates") or [])
            idx = max(0, int(args.get("index", 1)) - 1)
            chosen = cands[idx] if idx < len(cands) else (cands[0] if cands else None)
            if not chosen or chosen.get("ra_deg") is None:
                return {"ok": False, "summary": "No hay un candidato identificado con coordenadas ICRS para marcar. Preguntame primero qué hay en la mira."}
            vp = _get_session_viewport(ctx) or {}
            if session is not None and vp.get("selection"):
                session.astro_previous_selection = dict(vp["selection"])
            sel_obj = {
                "ra_deg": float(chosen["ra_deg"]),
                "dec_deg": float(chosen["dec_deg"]),
                "label": f"{chosen['main_id']} ({chosen.get('otype_label', '')})",
                "catalog_id": chosen["main_id"],
                "otype": chosen.get("otype", ""),
                "source": chosen.get("catalog", "SIMBAD"),
            }
            if session is not None:
                session.update_astro_viewport_state({"selection": sel_obj})
            return {
                "ok": True,
                "summary": f"Marqué el candidato {sel_obj['label']} en AR {sel_obj['ra_deg']:.6f}°, Dec {sel_obj['dec_deg']:+.6f}° en Aladin Lite.",
                "data": sel_obj,
                "ui_events": [
                    {"action": "aladin_command", "command": "mark_selection", "selection": sel_obj, "ra_deg": sel_obj["ra_deg"], "dec_deg": sel_obj["dec_deg"], "target": chosen["main_id"]},
                    {"action": "mode", "mode": "lab"},
                ],
            }

        async def astro_restore_selection(args, ctx):
            session = ctx.get("session")
            prev_sel = getattr(session, "astro_previous_selection", None) if session else None
            if not prev_sel or prev_sel.get("ra_deg") is None:
                return {"ok": False, "summary": "No tengo una selección anterior guardada en esta sesión para restaurar."}
            if session is not None:
                session.update_astro_viewport_state({"selection": prev_sel})
            return {
                "ok": True,
                "summary": f"Restauré la selección anterior: {prev_sel.get('label', 'punto previo')} (AR {float(prev_sel['ra_deg']):.6f}°, Dec {float(prev_sel['dec_deg']):+.6f}°).",
                "data": prev_sel,
                "ui_events": [
                    {"action": "aladin_command", "command": "mark_selection", "selection": prev_sel, "ra_deg": float(prev_sel["ra_deg"]), "dec_deg": float(prev_sel["dec_deg"])},
                    {"action": "mode", "mode": "lab"},
                ],
            }

        def _check_calibrated_kronox_ready(ctx) -> tuple[bool, dict, str]:
            vp = _get_session_viewport(ctx) or {}
            ks = vp.get("kronox_state") or {}
            astro_ctx = getattr(ctx.get("session"), "active_astro_context", None) or {}
            has_cube = bool(ks.get("active") or astro_ctx.get("kronox_active"))
            if not has_cube:
                base_sv = vp.get("base_survey") or "DSS2 óptico"
                sl = vp.get("science_layer") or {}
                if sl.get("status") == "rendered" and sl.get("obs_id"):
                    return (
                        False,
                        vp,
                        f"Ahora mismo tienes superpuesta la vista WCS ligera de {sl.get('obs_id')} (basada en quicklook de visualización). "
                        "Para medir flujo físico calibrado o extraer espectros reales necesitás cargar un cubo calibrado SPHEREx DR1 (abrí la Mesa Kronox) "
                        "o subir/analizar el archivo FITS científico calibrado (`_i2d.fits` con `BUNIT` y `PIXAR_SR`).",
                    )
                return (
                    False,
                    vp,
                    f"Actualmente el atlas muestra solo el fondo de visualización {base_sv} sin un producto científico calibrado cargado. "
                    "Sobre DSS2 de visualización no es físicamente válido medir flujo ni espectro calibrado: cargá primero el cubo calibrado SPHEREx en «Mesa Kronox» o subí un FITS científico con cabeceras de flujo (`BUNIT`) e incertidumbre (`ERR`/`VARIANCE`).",
                )
            return True, vp, ""

        async def astro_select_roi(args, ctx):
            session = ctx.get("session")
            ok_cal, vp, err_msg = _check_calibrated_kronox_ready(ctx)
            if not ok_cal:
                return {"ok": False, "summary": err_msg}
            x = args.get("x")
            y = args.get("y")
            which = str(args.get("slot") or "apA").strip()
            if x is None or y is None:
                return {"ok": False, "summary": "Indicá el píxel `(x, y)` o hacé clic sobre el cubo SPHEREx en la Mesa Kronox para fijar la región."}
            ix, iy = int(round(float(x))), int(round(float(y)))
            if not (0 <= ix < 220 and 0 <= iy < 220):
                return {"ok": False, "summary": f"El píxel ({ix}, {iy}) queda fuera de los límites del cubo SPHEREx activo (220×220)."}
            r_ap = float(args.get("r_ap_px") or 3.5)
            ks = dict(vp.get("kronox_state") or {})
            if which == "apB":
                ks["apB"] = {"x": ix, "y": iy, "r_ap_px": r_ap}
            else:
                ks["apA"] = {"x": ix, "y": iy, "r_ap_px": r_ap}
                ks["seed"] = [ix, iy]
            ks["active"] = True
            if session is not None:
                session.update_astro_viewport_state({"kronox_state": ks})
                session.active_astro_context = {**(session.active_astro_context or {}), "kronox_active": True, "kronox_seed": [ix, iy]}
            return {
                "ok": True,
                "summary": f"Región {which} fijada en el píxel ({ix}, {iy}) (radio {r_ap:.1f} px) del cubo SPHEREx activo.",
                "data": {"slot": which, "x": ix, "y": iy, "r_ap_px": r_ap},
                "ui_events": [{"action": "astro_view", "view": "kronox_roi", "data": {"slot": which, "x": ix, "y": iy, "r_ap_px": r_ap}, "open_lab": True}, {"action": "mode", "mode": "lab"}],
            }

        async def astro_measure_flux(args, ctx):
            ok_cal, vp, err_msg = _check_calibrated_kronox_ready(ctx)
            if not ok_cal:
                return {"ok": False, "summary": err_msg, "data": {"calibrated_data_required": True}}
            ks = vp.get("kronox_state") or {}
            ap_a = ks.get("apA")
            x = args.get("x") if args.get("x") is not None else (ap_a.get("x") if isinstance(ap_a, dict) else None)
            y = args.get("y") if args.get("y") is not None else (ap_a.get("y") if isinstance(ap_a, dict) else None)
            if x is None or y is None:
                return {"ok": False, "summary": "No hay una apertura o píxel seleccionado en el cubo SPHEREx activo. Hacé clic en el lienzo de la Mesa Kronox (modo Apertura A) para elegir dónde medir el flujo."}
            band_idx = int(args.get("band_index") if args.get("band_index") is not None else ks.get("band_index", 8))
            r_ap = float(args.get("r_ap_px") or (ap_a.get("r_ap_px", 3.5) if isinstance(ap_a, dict) else 3.5))
            res = await asyncio.to_thread(aperture_photometry_in_bundle, x=float(x), y=float(y), r_ap_px=r_ap, band_index=band_idx)
            if not res.get("ok"):
                return {"ok": False, "summary": res.get("error", "No se pudo medir el flujo en esa apertura."), "data": res}
            m = res["measurements"]
            session = ctx.get("session")
            if session is not None:
                session.active_astro_context = {**(session.active_astro_context or {}), "last_photometry": res}
            return {
                "ok": True,
                "summary": (
                    f"Fotometría de apertura calibrada en {res['band']['name']} ({res['band']['wave_um']} µm) sobre ({res['center_px']['x']}, {res['center_px']['y']}) "
                    f"[ICRS AR {res['center_sky']['ra_deg']}°, Dec {res['center_sky']['dec_deg']}°]: brillo superficial neto {m['surface_brightness_net_mjy_sr']} MJy/sr, "
                    f"flujo integrado en banda {m['band_flux_mjy']} ± {round((m['band_flux_err_jy'] or 0)*1e3, 4)} mJy (SNR {m['snr']}), magnitud AB {m['ab_magnitude'] if m['ab_magnitude'] is not None else 'no definida (flujo ≤ 0)'}."
                ),
                "data": res,
                "ui_events": [{"action": "astro_view", "view": "kronox_photometry", "data": res, "open_lab": True}, {"action": "mode", "mode": "lab"}],
            }

        async def astro_extract_spectrum(args, ctx):
            ok_cal, vp, err_msg = _check_calibrated_kronox_ready(ctx)
            if not ok_cal:
                return {"ok": False, "summary": err_msg, "data": {"calibrated_data_required": True}}
            ks = vp.get("kronox_state") or {}
            ap_a = ks.get("apA")
            x = args.get("x") if args.get("x") is not None else (ap_a.get("x") if isinstance(ap_a, dict) else None)
            y = args.get("y") if args.get("y") is not None else (ap_a.get("y") if isinstance(ap_a, dict) else None)
            if x is None or y is None:
                return {"ok": False, "summary": "Seleccioná primero un píxel o apertura en la Mesa Kronox para extraer su espectro calibrado."}
            r_px = float(args.get("radius_px") or (ap_a.get("r_ap_px", 2.5) if isinstance(ap_a, dict) else 2.5))
            res = await asyncio.to_thread(extract_spherex_spectrum, x=float(x), y=float(y), radius_px=r_px)
            valid_pts = [pt for pt in res.get("spectrum", []) if pt.get("flux_mjy_sr") is not None]
            peak = max(valid_pts, key=lambda p: p["flux_mjy_sr"]) if valid_pts else None
            peak_txt = f" Pico en {peak['wave_um']} µm ({peak['flux_mjy_sr']} ± {peak['sigma_mjy_sr']} MJy/sr, SNR {peak['snr']})." if peak else ""
            session = ctx.get("session")
            if session is not None:
                session.active_astro_context = {**(session.active_astro_context or {}), "last_spectrum": res}
            return {
                "ok": True,
                "summary": f"Espectro calibrado SPHEREx extraído en ({res['pixel']['x']}, {res['pixel']['y']}) [ICRS {res['sky']['ra_deg']}°, {res['sky']['dec_deg']}°] con {len(valid_pts)} bandas ({res['bunit']}).{peak_txt}",
                "data": res,
                "ui_events": [{"action": "astro_view", "view": "kronox_spectrum", "data": res, "open_lab": True}, {"action": "mode", "mode": "lab"}],
            }

        async def astro_extract_region_spectrum(args, ctx):
            """Extrae un espectro calibrado real + gráfica SVG para CUALQUIER selección/región del cielo:
            1) Cubo calibrado SPHEREx Kronox si está activo y las coordenadas/apertura corresponden;
            2) De lo contrario, SED fotométrica calibrada real (Gaia DR3 + 2MASS + AllWISE en mJy, 0.50–22.1 µm)
               junto con cobertura real de NASA/IPAC IRSA SPHEREx (D1–D6). Jamás fabrica puntos sintéticos.
            """
            session = ctx.get("session")
            vp = _get_session_viewport(ctx) or {}
            ks = vp.get("kronox_state") or {}
            astro_ctx = getattr(session, "active_astro_context", None) or {}

            # Opción 1: si Kronox está activo con apertura/semilla explícita y NO se pidieron coordenadas externas lejanas
            use_kronox = bool(args.get("use_kronox")) or (
                bool(ks.get("active") or astro_ctx.get("kronox_active"))
                and args.get("ra_deg") is None
                and not (isinstance(vp.get("selection"), dict) and vp["selection"].get("ra_deg") is not None)
            )
            if use_kronox:
                ap_a = ks.get("apA")
                seed = ks.get("seed") or astro_ctx.get("kronox_seed") or [110, 110]
                x_px = float(args["x"]) if args.get("x") is not None else (float(ap_a["x"]) if isinstance(ap_a, dict) and ap_a.get("x") is not None else float(seed[0]))
                y_px = float(args["y"]) if args.get("y") is not None else (float(ap_a["y"]) if isinstance(ap_a, dict) and ap_a.get("y") is not None else float(seed[1]))
                r_px = float(args.get("radius_px") or (ap_a.get("r_ap_px", 2.5) if isinstance(ap_a, dict) else 2.5))
                res_k = await asyncio.to_thread(extract_spherex_spectrum, x=x_px, y=y_px, radius_px=r_px)
                if res_k.get("ok"):
                    pts_k = [
                        {"wave_um": pt.get("wave_um"), "flux": pt.get("flux_mjy_sr"), "sigma": pt.get("sigma_mjy_sr"), "band": pt.get("band") or pt.get("detector"), "masked": pt.get("flux_mjy_sr") is None}
                        for pt in (res_k.get("spectrum") or [])
                    ]
                    svg_obj = render_spectrum_svg(
                        pts_k,
                        title=f"Espectro calibrado SPHEREx · ({res_k['pixel']['x']}, {res_k['pixel']['y']})",
                        subtitle=f"ICRS AR {res_k['sky']['ra_deg']}°, Dec {res_k['sky']['dec_deg']}° · {res_k.get('bunit', 'MJy/sr')}",
                        y_label="Brillo superficial",
                        units=str(res_k.get("bunit") or "MJy/sr"),
                        provenance="SPHEREx DR1 (NASA/IPAC IRSA)",
                    )
                    res_k["chart"] = svg_obj
                    if session is not None:
                        session.active_astro_context = {**astro_ctx, "last_spectrum": res_k}
                    valid_k = [p for p in pts_k if p.get("flux") is not None]
                    return {
                        "ok": True,
                        "summary": f"Espectro calibrado SPHEREx extraído con {len(valid_k)} bandas válidas en AR {res_k['sky']['ra_deg']}°, Dec {res_k['sky']['dec_deg']}° ({res_k.get('bunit', 'MJy/sr')}). Gráfica vectorial lista en pantalla.",
                        "data": res_k,
                        "ui_events": [
                            {"action": "astro_view", "view": "region_spectrum", "data": res_k, "open_lab": True},
                            {"action": "mode", "mode": "lab"},
                        ],
                    }

            # Opción 2: cualquier coordenada / selección activa en Aladin Lite -> SED fotométrica calibrada real + cobertura SPHEREx IRSA
            ra = args.get("ra_deg")
            dec = args.get("dec_deg")
            obj_name = str(args.get("object_name") or "").strip()
            rad_arcsec = float(args.get("radius_arcsec") or 25.0)
            if (ra is None or dec is None) and obj_name:
                r_obj = await _with_http(ctx, lambda h: resolve_astronomical_object(h, obj_name))
                if r_obj.get("ok"):
                    ra, dec = float(r_obj["ra_deg"]), float(r_obj["dec_deg"])
                    obj_name = r_obj.get("canonical_name") or obj_name
            if ra is None or dec is None:
                sel = vp.get("selection")
                if isinstance(sel, dict) and sel.get("ra_deg") is not None:
                    ra, dec = float(sel["ra_deg"]), float(sel["dec_deg"])
                    obj_name = obj_name or str(sel.get("label") or "")
                    if sel.get("radius_arcmin") is not None:
                        rad_arcsec = max(15.0, min(120.0, float(sel["radius_arcmin"]) * 60.0))
                elif isinstance(vp.get("center"), dict) and vp["center"].get("ra_deg") is not None:
                    ra, dec = float(vp["center"]["ra_deg"]), float(vp["center"]["dec_deg"])
                    obj_name = obj_name or str(vp.get("last_queried_object") or "")
            if ra is None or dec is None:
                return {
                    "ok": False,
                    "summary": "Necesito una selección activa, coordenadas ICRS o un objeto para extraer su espectro o SED fotométrica.",
                }

            async def _fetch_both_sed_irsa(h):
                sed_r, irsa_r = await asyncio.gather(
                    query_multiband_sed_vizier(h, ra_deg=float(ra), dec_deg=float(dec), radius_arcsec=rad_arcsec, object_name=obj_name),
                    query_irsa_observations(h, ra_deg=float(ra), dec_deg=float(dec), radius_deg=0.12, collection="spherex_qr3", object_name=obj_name),
                )
                return sed_r, irsa_r

            sed_res, irsa_res = await _with_http(ctx, _fetch_both_sed_irsa)
            spherex_cov = irsa_res.get("detector_coverage") if isinstance(irsa_res, dict) else {}
            spherex_count = int(irsa_res.get("count") or 0) if isinstance(irsa_res, dict) and irsa_res.get("ok") else 0
            sed_res["spherex_irsa_count"] = spherex_count
            sed_res["spherex_detector_coverage"] = spherex_cov

            if not sed_res.get("ok"):
                return {
                    "ok": False,
                    "summary": (
                        f"En AR {float(ra):.5f}°, Dec {float(dec):+.5f}° no se encontraron suficientes bandas calibradas "
                        f"(Gaia DR3 / 2MASS / AllWISE) dentro de {rad_arcsec:.0f}″ para trazar una SED sin inventar datos. "
                        f"En IRSA SPHEREx figuran {spherex_count} observaciones en el campo."
                    ),
                    "data": sed_res,
                }

            svg_chart = render_spectrum_svg(
                sed_res["spectrum"],
                title=f"SED fotométrica calibrada · {sed_res['object_name']}",
                subtitle=f"ICRS AR {sed_res['sky']['ra_deg']}°, Dec {sed_res['sky']['dec_deg']}° · {sed_res['valid_channels']}/{sed_res['total_channels']} bandas reales · IRSA SPHEREx: {spherex_count} obs.",
                x_label="Longitud de onda (µm)",
                y_label="Densidad de flujo Fν",
                units="mJy",
                provenance="VizieR CfA (Gaia DR3 + 2MASS + AllWISE)",
                gap_threshold_um=3.8,
            )
            sed_res["chart"] = svg_chart
            if session is not None:
                session.active_astro_context = {**astro_ctx, "last_spectrum": sed_res}

            valid_pts = [p for p in sed_res["spectrum"] if p.get("flux_mjy") is not None]
            peak = max(valid_pts, key=lambda p: p["flux_mjy"]) if valid_pts else None
            peak_txt = f" El mayor flujo observado aparece en {peak['band']} ({peak['wave_um']} µm) con {peak['flux_mjy']:.2f} mJy." if peak else ""
            sp_txt = (
                f" Además se detectaron {spherex_count} observaciones de NASA/IPAC SPHEREx en esta región."
                if spherex_count > 0
                else " Sin observaciones públicas de SPHEREx disponibles en IRSA para esta coordenada."
            )
            return {
                "ok": True,
                "summary": (
                    f"Extraje la distribución espectral de energía fotométrica calibrada ({sed_res['valid_channels']} de {sed_res['total_channels']} bandas reales entre "
                    f"{valid_pts[0]['wave_um']} y {valid_pts[-1]['wave_um']} micrómetros, en milijaynskys) a partir de {', '.join(sed_res['surveys_matched'])}.{peak_txt}{sp_txt} "
                    "Nota: se trata de fotometría multibanda de banda ancha, no de un espectro continuo de alta resolución."
                ),
                "data": sed_res,
                "ui_events": [
                    {"action": "astro_view", "view": "region_spectrum", "data": sed_res, "open_lab": True},
                    {"action": "mode", "mode": "lab"},
                ],
            }

        async def astro_kronox_rgb(args, ctx):
            r_i = int(args.get("r_idx", 15))
            g_i = int(args.get("g_idx", 8))
            b_i = int(args.get("b_idx", 1))
            stretch = str(args.get("stretch") or "asinh").strip().lower()
            res = await asyncio.to_thread(compose_spherex_rgb, r_idx=r_i, g_idx=g_i, b_idx=b_i, stretch=stretch)
            return {
                "ok": True,
                "summary": f"Composición RGB SPHEREx actualizada: R={res['r_band']['wave_um']} µm, G={res['g_band']['wave_um']} µm, B={res['b_band']['wave_um']} µm (estiramiento {stretch}).",
                "data": res,
                "ui_events": [{"action": "astro_view", "view": "kronox_rgb", "data": res, "open_lab": True}, {"action": "mode", "mode": "lab"}],
            }

        async def astro_export_report(args, ctx):
            session = ctx.get("session")
            vp = _get_session_viewport(ctx) or {}
            astro_ctx = getattr(session, "active_astro_context", None) or {}
            fmt = str(args.get("format") or "md").strip().lower()
            if fmt not in {"json", "csv", "md"}:
                fmt = "md"
            payload = {
                "target": vp.get("last_queried_object") or astro_ctx.get("object_name") or (vp.get("kronox_state") or {}).get("dataset_id") or "Observatorio SERAPH",
                "mission": (vp.get("science_layer") or {}).get("mission") or ("SPHEREx / Kronox" if (vp.get("kronox_state") or {}).get("active") else vp.get("base_survey", "")),
                "obs_id": (vp.get("science_layer") or {}).get("obs_id") or "",
                "product_id": (vp.get("science_layer") or {}).get("product_id") or "",
                "viewport": {
                    "center": vp.get("center"),
                    "fov_deg": vp.get("fov_deg"),
                    "selection": vp.get("selection"),
                    "base_survey": vp.get("base_survey"),
                },
                "identification": astro_ctx.get("last_identify"),
                "photometry": astro_ctx.get("last_photometry"),
                "spectrum": astro_ctx.get("last_spectrum"),
                "e1": astro_ctx.get("last_e1"),
            }
            content, media = await asyncio.to_thread(build_scientific_report, payload, fmt=fmt)
            return {
                "ok": True,
                "summary": f"Informe científico reproducible generado en formato {fmt.upper()} ({len(content)} bytes) con coordenadas WCS, procedencia y mediciones activas; iniciando descarga en tu navegador.",
                "data": {"format": fmt, "bytes": len(content), "media_type": media, "preview": content[:420]},
                "ui_events": [{"action": "download_astro_report", "format": fmt, "filename": f"seraph_observatory_report.{fmt}", "content": content, "media_type": media}],
            }

        async def astro_kronox_open(args, ctx):
            cube = await asyncio.to_thread(get_spherex_cube_summary)
            assets = await asyncio.to_thread(discover_kronox_assets)
            data = {"cube": cube, "assets": assets}
            session = ctx.get("session")
            if session is not None:
                session.active_astro_context = {**(session.active_astro_context or {}), "kronox_active": True, "kronox_threshold": 0.72}
                session.update_astro_viewport_state({"kronox_state": {"active": True, "dataset_id": cube["dataset_id"], "threshold": 0.72, "band_index": 8}})
            return {
                "ok": True,
                "summary": f"Mesa científica Kronox abierta con cubo SPHEREx calibrado ({cube['field'].get('name')}, {len(cube['wavelengths_um'])} bandas D1–D6, embeddings 64D listos para E1/E2 y fotometría WCS). Hacé clic en el lienzo para elegir semilla E1 o aperturas A/B.",
                "data": data,
                "ui_events": [{"action": "astro_view", "view": "kronox", "data": data, "open_lab": True}, {"action": "mode", "mode": "lab"}],
            }

        async def astro_kronox_e1(args, ctx):
            session = ctx.get("session")
            vp = _get_session_viewport(ctx) or {}
            ks = vp.get("kronox_state") or {}
            astro_ctx = getattr(session, "active_astro_context", None) or {}
            mode = str(args.get("mode") or "similarity").strip().lower()
            subspace = str(args.get("subspace") or "all").strip().lower()
            k_clusters = int(args.get("k_clusters") or 6)
            seed = None
            if args.get("seed_x") is not None and args.get("seed_y") is not None:
                seed = [int(args["seed_x"]), int(args["seed_y"])]
            elif isinstance(ks.get("seed"), (list, tuple)) and len(ks["seed"]) == 2:
                seed = [int(ks["seed"][0]), int(ks["seed"][1])]
            elif isinstance(ks.get("apA"), dict) and ks["apA"].get("x") is not None:
                seed = [int(round(ks["apA"]["x"])), int(round(ks["apA"]["y"]))]
            elif astro_ctx.get("kronox_seed"):
                seed = list(astro_ctx["kronox_seed"])
            elif mode in {"knn", "surprise", "pca_rgb"} or args.get("allow_center_seed"):
                seed = [110, 110]
            if seed is None:
                return {
                    "ok": False,
                    "summary": "Para ejecutar similitud latente E1 necesito un píxel semilla real dentro del cubo SPHEREx cargado. Abrí la Mesa Kronox y hacé clic sobre la fuente o región que querés usar como semilla.",
                }
            sx, sy = int(seed[0]), int(seed[1])
            thr = float(args.get("threshold") if args.get("threshold") is not None else astro_ctx.get("kronox_threshold", ks.get("threshold", 0.72)))
            op = float(args.get("opacity") if args.get("opacity") is not None else astro_ctx.get("kronox_opacity", ks.get("opacity", 0.72)))
            res = await asyncio.to_thread(
                run_e1_similarity,
                seed_x=sx, seed_y=sy, threshold=thr, opacity=op,
                subspace=subspace, mode=mode, k_clusters=k_clusters,
            )
            if not res.get("ok"):
                return {"ok": False, "summary": res.get("error", "Error ejecutando motor latente E1."), "data": res}
            if session is not None:
                session.active_astro_context = {**astro_ctx, "kronox_active": True, "kronox_seed": [sx, sy], "kronox_threshold": thr, "kronox_opacity": op, "last_e1": res}
            if mode == "knn":
                summ = f"Segmentación K-NN ({res['k_clusters']} clases) en {res['subspace_label']} completada ({res['elapsed_ms']} ms)."
            elif mode == "surprise":
                summ = f"Mapa de sorpresa/anomalía en {res['subspace_label']} calculado ({res['anomalous_pixels_ge_3z']} píxeles ≥ 3σ, {res['elapsed_ms']} ms). {res.get('method_note', '')}"
            elif mode == "pca_rgb":
                summ = f"Proyección PCA RGB sobre {res['subspace_label']} completada ({res['elapsed_ms']} ms)."
            else:
                cache_note = "reutilizando el mapa de similitud en caché sin re-inferencia" if res.get("reused_cached_map") else f"calculando similitud coseno L2 en {res['subspace_label']}"
                summ = f"Similitud E1 actualizada en semilla ({sx}, {sy}) [AR {res['seed']['ra_deg']}°, Dec {res['seed']['dec_deg']}°], umbral {thr:.2f}, opacidad {op:.2f} ({cache_note}, {res['elapsed_ms']} ms): {res['matched_pixels']} píxeles coincidentes en {res['connected_regions_count']} regiones conexas ({res['matched_area_arcsec2']} arcsec²)."
            return {
                "ok": True,
                "summary": summ,
                "data": res,
                "ui_events": [{"action": "astro_view", "view": "kronox_e1", "data": res, "open_lab": True}, {"action": "mode", "mode": "lab"}],
            }

        async def astro_kronox_auto_analyze(args, ctx):
            session = ctx.get("session")
            vp = _get_session_viewport(ctx) or {}
            ks = vp.get("kronox_state") or {}
            astro_ctx = getattr(session, "active_astro_context", None) or {}
            sx = args.get("x")
            sy = args.get("y")
            if sx is None or sy is None:
                if isinstance(ks.get("seed"), (list, tuple)) and len(ks["seed"]) == 2:
                    sx, sy = int(ks["seed"][0]), int(ks["seed"][1])
                elif astro_ctx.get("kronox_seed"):
                    sx, sy = int(astro_ctx["kronox_seed"][0]), int(astro_ctx["kronox_seed"][1])
                else:
                    sx, sy = 110, 110
            thr = float(args.get("threshold") or 0.80)
            sub = str(args.get("subspace") or "all").strip().lower()
            res = await asyncio.to_thread(analyze_kronox_region_auto, x=int(sx), y=int(sy), threshold=thr, subspace=sub)
            if not res.get("ok"):
                return {"ok": False, "summary": res.get("error", "No se pudo analizar la región."), "data": res}
            if session is not None:
                session.active_astro_context = {**astro_ctx, "kronox_active": True, "kronox_seed": [int(sx), int(sy)], "last_e1": res["e1"], "last_spectrum": res["spectrum"], "last_photometry": res["photometry"]}
            return {
                "ok": True,
                "summary": res["summary"],
                "data": res,
                "ui_events": [{"action": "astro_view", "view": "kronox_e1", "data": res["e1"], "open_lab": True}, {"action": "mode", "mode": "lab"}],
            }

        async def astro_kronox_benchmark(args, ctx):
            res = await asyncio.to_thread(benchmark_kronox_autoencoder, sample_size=int(args.get("sample_size") or 500))
            if not res.get("ok"):
                return {"ok": False, "summary": res.get("error", "No se pudo ejecutar la auditoría del autoencoder."), "data": res}
            return {
                "ok": True,
                "summary": res["objective_verdict"],
                "data": res,
            }

        async def astro_kronox_e2(args, ctx):
            det = str(args.get("detector") or "det1")
            res = await asyncio.to_thread(run_e2_temporal, detector=det)
            st = res.get("difference_stats") or {}
            return {
                "ok": True,
                "summary": (
                    f"Análisis temporal E2 completado sobre {res.get('detector')} ({len(res.get('epochs', []))} épocas reales): "
                    f"máxima significancia {st.get('max_abs_significance_sigma')} sigma, {st.get('pixels_ge_3sigma', 0)} píxeles ≥ 3σ. "
                    f"{res.get('periodicity', {}).get('note', '')}"
                ),
                "data": res,
                "ui_events": [{"action": "astro_view", "view": "kronox_e2", "data": res, "open_lab": True}, {"action": "mode", "mode": "lab"}],
            }

        async def astro_kronox_sources(args, ctx):
            res = await asyncio.to_thread(
                detect_sources_in_bundle,
                band_index=int(args.get("band_index") or 8),
                near_x=args.get("x"),
                near_y=args.get("y"),
            )
            top = (res.get("sources") or [])[:3]
            desc = "; ".join(f"#{s['source_num']} ({s['morphology']}, SNR {s['snr']}, RA {s['ra_deg']:.4f}°)" for s in top)
            return {
                "ok": True,
                "summary": f"Detecté {res['count']} fuentes sobre el fondo en {res['band']['name']}: {desc}." + (" " + res["disambiguation_note"] if res.get("ambiguous_selection") else ""),
                "data": res,
                "ui_events": [{"action": "astro_view", "view": "kronox_sources", "data": res, "open_lab": True}, {"action": "mode", "mode": "lab"}],
            }

        async def astro_kronox_compare(args, ctx):
            ok_cal, vp, err_msg = _check_calibrated_kronox_ready(ctx)
            if not ok_cal:
                return {"ok": False, "summary": err_msg, "data": {"calibrated_data_required": True}}
            ks = vp.get("kronox_state") or {}
            ap1 = args.get("ap1") or ks.get("apA")
            ap2 = args.get("ap2") or ks.get("apB")
            if not (isinstance(ap1, dict) and ap1.get("x") is not None and isinstance(ap2, dict) and ap2.get("x") is not None):
                return {"ok": False, "summary": "Para comparar dos aperturas necesito ambas selecciones (Apertura A y Apertura B) marcadas en el cubo SPHEREx de la Mesa Kronox."}
            band_idx = int(args.get("band_index") if args.get("band_index") is not None else ks.get("band_index", 8))
            res = await asyncio.to_thread(compare_two_apertures, ap1=ap1, ap2=ap2, band_index=band_idx)
            if not res.get("ok"):
                return {"ok": False, "summary": res.get("error", "No se pudieron comparar las aperturas."), "data": res}
            c = res["comparison"]
            return {
                "ok": True,
                "summary": (
                    f"Comparación de aperturas A ({ap1['x']}, {ap1['y']}) y B ({ap2['x']}, {ap2['y']}) en {res['band']['name']}: razón de flujo A/B = {c['flux_ratio_a_over_b']}, "
                    f"ΔF = {c['delta_flux_jy']*1e3:.3f} mJy (significancia {c['significance_sigma']}σ), Δmag AB = {c['delta_ab_mag_a_minus_b']}. "
                    "Espectros calibrados extraídos para ambas aperturas."
                ),
                "data": res,
                "ui_events": [{"action": "astro_view", "view": "kronox_compare", "data": res, "open_lab": True}, {"action": "mode", "mode": "lab"}],
            }

        async def astro_aladin_control(args, ctx):
            cmd = str(args.get("command") or "goto").strip()
            target = str(args.get("target") or args.get("object_name") or "").strip()
            survey = str(args.get("survey") or "").strip()
            fov_deg = args.get("fov_deg")
            ra = args.get("ra_deg")
            dec = args.get("dec_deg")
            resolved = None
            if target and (ra is None or dec is None):
                resolved = await _with_http(ctx, lambda h: resolve_astronomical_object(h, target))
                if resolved.get("ok"):
                    ra = resolved.get("ra_deg")
                    dec = resolved.get("dec_deg")
                    target = resolved.get("canonical_name") or target
            ev: dict[str, Any] = {"action": "aladin_command", "command": cmd}
            if target:
                ev["target"] = target
            if ra is not None and dec is not None:
                ev["ra_deg"] = float(ra)
                ev["dec_deg"] = float(dec)
            if survey:
                ev["survey"] = survey
            if fov_deg is not None:
                ev["fov_deg"] = float(fov_deg)
            parts = []
            if target:
                parts.append(f"centrando el atlas celeste en {target}")
            if survey:
                parts.append(f"cambiando el relevamiento a {survey}")
            if fov_deg is not None:
                parts.append(f"ajustando el campo de visión a {float(fov_deg):.3f} grados")
            ui_events = [ev, {"action": "mode", "mode": "lab"}]
            if resolved and resolved.get("ok"):
                ui_events.insert(0, {"action": "astro_view", "view": "resolve", "data": resolved, "open_lab": True})
            return {
                "summary": "Atlas celeste Aladin Lite actualizado: " + (", ".join(parts) or cmd) + ".",
                "data": {"command": ev, "resolved": resolved},
                "ui_events": ui_events,
            }

        # ---------- MOTOR DE MECÁNICA DE FLUIDOS (HIDRÁULICA 1D + NAVIER–STOKES 2D) ----------
        from .cognitive.fluids_1d import (
            build_fluid_1d_simulation_spec,
            solve_ideal_bernoulli,
        )
        from .cognitive.fluids_2d import build_fluid_2d_simulation_spec

        def _get_active_fluid_1d(session) -> tuple[dict | None, str | None]:
            if session and getattr(session, "fluid_current_1d", None):
                sid = (session.active_simulation or {}).get("id") if getattr(session, "active_simulation", None) else None
                return session.fluid_current_1d, sid
            cur = _get_active_sim(session)
            if cur and cur.get("kind") == "fluid_circuit_1d" and isinstance(cur.get("fluid_1d"), dict):
                return cur["fluid_1d"], cur.get("id")
            return None, None

        async def fluid_create_circuit(args, ctx):
            session = ctx.get("session")
            params = dict(args.get("parameters") or {})
            for k in (
                "z1_m", "z2_m", "z_pump_m", "d_suction_mm", "l_suction_m", "d_discharge_mm", "l_discharge_m",
                "suction_valve_opening_pct", "discharge_valve_opening_pct", "suction_valve_k_override",
                "discharge_valve_k_override", "pump_speed_rpm", "pump_config", "n_pumps", "temperature_c",
                "ideal_mode", "alpha",
            ):
                if k in args and args[k] is not None:
                    params[k] = args[k]
            show_losses = bool(args.get("show_losses", True))
            spec = await asyncio.to_thread(build_fluid_1d_simulation_spec, params)
            f1 = spec["fluid_1d"]
            lb = f1["loss_breakdown"]
            max_id = lb["max_loss_component_id"]
            if show_losses and not params.get("highlighted_components"):
                params["highlighted_components"] = [max_id, "pump"]
                spec = await asyncio.to_thread(build_fluid_1d_simulation_spec, params, sim_id=spec["id"])
                f1 = spec["fluid_1d"]
                lb = f1["loss_breakdown"]
            spec = enrich_simulation_math(spec)
            _set_active_sim(session, spec)
            if session:
                session.fluid_current_1d = f1
                session.fluid_previous_1d = None
                session.fluid_state = {**(session.fluid_state or {}), "mode": "1d", "selected_component": max_id, "highlighted_components": list(f1.get("highlighted_components") or [])}
                session.active_scientific_topic = spec["title"]
            op = f1["operating_point"]
            npsh = f1["npsh"]
            top3 = sorted(lb["items"], key=lambda it: it["h_loss_m"], reverse=True)[:3]
            loss_lines = "; ".join(f"{it['label']}: {it['h_loss_m']:.2f} m ({it['pct']:.1f}%)" for it in top3)
            if op["ok"]:
                summary = (
                    f"[Modelo: Hidráulica 1D · curva de bomba y válvulas didácticas explícitas, g={f1['config']['g_m_s2']} m/s²] "
                    f"Circuito de dos depósitos (z₁={f1['config']['z1_m']} m → z₂={f1['config']['z2_m']} m) con bomba centrífuga ({f1['config']['pump_speed_rpm']:.0f} rpm). "
                    f"Punto de operación: Q = {op['q_l_s']:.2f} L/s ({op['q_m3_h']:.1f} m³/h), H_bomba = H_sistema = {op['h_op_m']:.2f} m, "
                    f"P_hid = {op['hydraulic_power_kw']:.2f} kW"
                    + (f", P_eje = {op['shaft_power_kw']:.2f} kW (η={op['eta']*100:.0f}%)" if op["shaft_power_kw"] is not None else "")
                    + f". NPSHa = {npsh['npsha_m']:.2f} m, NPSHr = {npsh['npshr_m']:.2f} m, margen = {npsh['margin_m']:+.2f} m ({npsh['npsh_basis']}). "
                    f"La mayor pérdida de carga ({lb['total_loss_m']:.2f} m totales) está en **{lb['max_loss_label']}** ({lb['max_loss_m']:.2f} m, {lb['max_loss_pct']:.1f}%), resaltada en el esquema. "
                    f"Desglose principal: {loss_lines}."
                )
            else:
                summary = f"[Modelo: Hidráulica 1D] {op['reason']} NPSHa estático = {npsh['npsha_m']:.2f} m."
            return {
                "summary": summary,
                "data": {"simulation": spec, "fluid_1d": f1},
                "ui_events": [
                    {"action": "fluid_loaded", "mode": "1d", "simulation": spec, "fluid_1d": f1, "open_lab": True},
                    {"action": "mode", "mode": "lab"},
                ],
            }

        async def fluid_modify_circuit(args, ctx):
            session = ctx.get("session")
            prev_f1, cur_sim_id = _get_active_fluid_1d(session)
            if prev_f1 is None:
                # Si aún no estaba abierto, partir del circuito base didáctico
                base_spec = await asyncio.to_thread(build_fluid_1d_simulation_spec, {})
                prev_f1 = base_spec["fluid_1d"]
                cur_sim_id = base_spec["id"]

            new_cfg = dict(prev_f1["config"])
            highlights = list(args.get("highlight_components") or [])

            if args.get("close_discharge_valve"):
                cur_op = float(new_cfg.get("discharge_valve_opening_pct", 100.0))
                target_pct = float(args.get("discharge_valve_opening_pct") or (35.0 if cur_op >= 70.0 else max(15.0, round(cur_op * 0.5, 1))))
                new_cfg["discharge_valve_opening_pct"] = target_pct
                new_cfg["discharge_valve_k_override"] = None
                if "discharge_valve" not in highlights:
                    highlights.append("discharge_valve")
                if "pump" not in highlights:
                    highlights.append("pump")
            elif args.get("close_suction_valve"):
                cur_op = float(new_cfg.get("suction_valve_opening_pct", 100.0))
                target_pct = float(args.get("suction_valve_opening_pct") or (35.0 if cur_op >= 70.0 else max(15.0, round(cur_op * 0.5, 1))))
                new_cfg["suction_valve_opening_pct"] = target_pct
                new_cfg["suction_valve_k_override"] = None
                if "suction_valve" not in highlights:
                    highlights.append("suction_valve")
                if "pump" not in highlights:
                    highlights.append("pump")

            for k in (
                "discharge_valve_opening_pct", "suction_valve_opening_pct", "discharge_valve_k_override",
                "suction_valve_k_override", "pump_speed_rpm", "pump_config", "n_pumps",
                "z1_m", "z2_m", "z_pump_m", "d_discharge_mm", "l_discharge_m", "d_suction_mm", "l_suction_m",
                "temperature_c", "ideal_mode", "alpha",
            ):
                if k in args and args[k] is not None and not (k == "discharge_valve_opening_pct" and args.get("close_discharge_valve")) and not (k == "suction_valve_opening_pct" and args.get("close_suction_valve")):
                    new_cfg[k] = args[k]
            if not highlights:
                highlights = ["discharge_valve", "pump"]
            new_cfg["highlighted_components"] = highlights
            new_cfg["selected_component"] = highlights[0]

            spec = await asyncio.to_thread(build_fluid_1d_simulation_spec, new_cfg, sim_id=cur_sim_id, previous_result=prev_f1)
            spec = enrich_simulation_math(spec)
            f1 = spec["fluid_1d"]
            _set_active_sim(session, spec)
            if session:
                session.fluid_previous_1d = prev_f1
                session.fluid_current_1d = f1
                session.fluid_state = {**(session.fluid_state or {}), "mode": "1d", "selected_component": highlights[0], "highlighted_components": highlights}

            cmp = f1.get("comparison")
            op = f1["operating_point"]
            npsh = f1["npsh"]
            lb = f1["loss_breakdown"]
            if cmp:
                b, a, d = cmp["before"], cmp["after"], cmp["delta"]
                dv_b = prev_f1["valves"]["discharge"]["k"]
                dv_a = f1["valves"]["discharge"]["k"]
                sv_b = prev_f1["valves"]["suction"]["k"]
                sv_a = f1["valves"]["suction"]["k"]
                valve_note = (
                    f"Válvula de descarga cerrada de {b['discharge_valve_opening_pct']:.0f}% a {a['discharge_valve_opening_pct']:.0f}% (K: {dv_b:.2f} → {dv_a:.2f})."
                    if b["discharge_valve_opening_pct"] != a["discharge_valve_opening_pct"]
                    else f"Válvula de aspiración cambiada de {b['suction_valve_opening_pct']:.0f}% a {a['suction_valve_opening_pct']:.0f}% (K: {sv_b:.2f} → {sv_a:.2f})."
                )
                npsh_phys = (
                    "Al estrangular la descarga baja el caudal, disminuyen las pérdidas en aspiración (sube NPSHa) y baja NPSHr en la curva de bomba, por lo que el margen de NPSH aumenta."
                    if b["discharge_valve_opening_pct"] != a["discharge_valve_opening_pct"]
                    else "Al estrangular la aspiración aumentan las pérdidas aguas arriba de la bomba, reduciendo directamente NPSHa y acercando la instalación al riesgo de cavitación."
                )
                summary = (
                    f"[Experimento actualizado · Hidráulica 1D · resaltados en el esquema: {', '.join(highlights)}] {valve_note} "
                    f"Caudal: {b['q_l_s']:.2f} → {a['q_l_s']:.2f} L/s ({b['q_m3_h']:.1f} → {a['q_m3_h']:.1f} m³/h, ΔQ = {d['q_l_s']:+.2f} L/s). "
                    f"Punto de operación (H_op): {b['h_op_m']:.2f} → {a['h_op_m']:.2f} m (ΔH = {d['h_op_m']:+.2f} m). "
                    f"Potencia hidráulica: {b['hydraulic_power_kw']:.2f} → {a['hydraulic_power_kw']:.2f} kW"
                    + (f" (al eje: {b['shaft_power_kw']:.2f} → {a['shaft_power_kw']:.2f} kW)" if (b.get("shaft_power_kw") and a.get("shaft_power_kw")) else "")
                    + f". NPSHa: {b['npsha_m']:.2f} → {a['npsha_m']:.2f} m (Δ = {d['npsha_m']:+.2f} m); "
                    + (f"NPSHr ({npsh['npsh_basis']}): {b['npshr_m']:.2f} → {a['npshr_m']:.2f} m; margen de NPSH: {b['npsh_margin_m']:+.2f} → {a['npsh_margin_m']:+.2f} m (Δ = {d['npsh_margin_m']:+.2f} m). " if d.get("npsh_margin_m") is not None else "falta NPSHr para margen. ")
                    + f"{npsh_phys} Mayor pérdida ahora: {lb['max_loss_label']} ({lb['max_loss_m']:.2f} m, {lb['max_loss_pct']:.1f}%). "
                    "Recordatorio: un margen positivo frente a NPSH3 (caída de carga del 3 %) no garantiza por sí solo ausencia de cavitación incipiente."
                )
            else:
                summary = spec["summary"]

            return {
                "summary": summary,
                "data": {"simulation": spec, "fluid_1d": f1, "previous_1d": prev_f1},
                "ui_events": [
                    {"action": "fluid_loaded", "mode": "1d", "simulation": spec, "fluid_1d": f1, "previous_1d": prev_f1, "open_lab": True},
                    {"action": "mode", "mode": "lab"},
                ],
            }

        async def fluid_inspect_component(args, ctx):
            session = ctx.get("session")
            f1, _ = _get_active_fluid_1d(session)
            if f1 is None:
                return {"ok": False, "summary": "No hay un circuito hidráulico 1D abierto. Pedime primero construir el sistema de depósitos, tuberías y bomba."}
            query_kind = str(args.get("query_kind") or "component")
            if query_kind == "net_head_disambiguate":
                hd = f1["head_definitions"]
                npsh = f1["npsh"]
                return {
                    "summary": (
                        "«Carga neta» puede referirse a magnitudes distintas en esta instalación — indícame cuál querés analizar o tomá el valor que corresponda: "
                        f"(1) Desnivel geométrico Δz = {hd['geometric_lift_m']:.2f} m; "
                        f"(2) Carga entre secciones H₂−H₁ = {hd['section_head_diff_m']:.2f} m; "
                        f"(3) Carga dinámica total requerida por el sistema (TDH) = {hd['system_required_tdh_m']:.2f} m; "
                        f"(4) Carga entregada por la bomba H_bomba = {hd['pump_delivered_head_m']:.2f} m; "
                        f"(5) Carga neta positiva de aspiración disponible NPSHa = {npsh['npsha_m']:.2f} m."
                    ),
                    "data": {"head_definitions": hd, "npsh": npsh},
                }
            if query_kind == "ideal_vs_real":
                ivr = f1["ideal_vs_real"]
                return {
                    "summary": (
                        f"Comparación ideal (h_L = 0) vs. real (Darcy–Weisbach + pérdidas locales) en el circuito abierto: "
                        f"En el caso ideal el sistema solo requiere la carga estática H = {ivr['ideal_h_m']:.2f} m (Q_ideal = {ivr['ideal_q_l_s']} L/s). "
                        f"En el caso real las pérdidas suman {ivr['head_lost_to_friction_m']:.2f} m, llevando el punto de operación a Q = {ivr['real_q_l_s']} L/s y H = {ivr['real_h_m']} m "
                        f"(reducción de caudal de {ivr['flow_reduction_l_s']} L/s por fricción y accesorios)."
                    ),
                    "data": ivr,
                }
            comp_id = str(args.get("component_id") or (session.fluid_state or {}).get("selected_component") or f1.get("selected_component") or "pump_suction")
            st_map = {s["id"]: s for s in f1["stations"]}
            st = st_map.get(comp_id) or st_map.get("pump_suction") or f1["stations"][0]
            extra = ""
            if comp_id in ("pump_suction", "pump"):
                npsh = f1["npsh"]
                extra = f" En la entrada de la bomba: NPSHa = {npsh['npsha_m']:.2f} m (verificado por depósito y brida, diferencia {npsh['routes_agreement_diff_m']:.2e} m), NPSHr = {npsh['npshr_m']} m, margen = {npsh['margin_m']} m."
            return {
                "summary": (
                    f"Sección «{st['label']}» (componente `{st['id']}`): cota z = {st['z_m']:.2f} m, "
                    f"presión = {st['p_abs_kpa']:.2f} kPa abs ({st['p_gauge_kpa']:+.2f} kPa man.), "
                    f"velocidad V = {st['v_m_s']:.3f} m/s, HGL = {st['hgl_m']:.2f} m, EGL (carga total) = {st['egl_m']:.2f} m, "
                    f"pérdida en este componente = {st['h_loss_m']:.3f} m.{extra}"
                ),
                "data": st,
                "ui_events": [{"action": "fluid_highlight", "components": [st["id"]]}],
            }

        async def fluid_solve_bernoulli(args, ctx):
            res = await asyncio.to_thread(
                solve_ideal_bernoulli,
                rho=float(args.get("rho", 1000.0)),
                g=float(args.get("g", 9.81)),
                alpha1=float(args.get("alpha1", 1.0)),
                alpha2=float(args.get("alpha2", 1.0)),
                z1_m=float(args.get("z1_m", 0.0)),
                z2_m=float(args.get("z2_m", 0.0)),
                p1_pa=args.get("p1_pa", 101325.0),
                p2_pa=args.get("p2_pa"),
                v1_m_s=args.get("v1_m_s"),
                v2_m_s=args.get("v2_m_s"),
                d1_m=args.get("d1_m"),
                d2_m=args.get("d2_m"),
                q_m3_s=args.get("q_m3_s"),
                pressure_ref=str(args.get("pressure_ref", "absolute")),
            )
            s1, s2 = res["section_1"], res["section_2"]
            return {
                "summary": (
                    f"[Bernoulli ideal + continuidad, ρ={res['rho_kg_m3']} kg/m³, g={res['g_m_s2']} m/s², α={res['alpha1']}] "
                    f"Sección 1: V₁={s1['v_m_s']:.3f} m/s, p₁={s1['p_abs_pa']:.1f} Pa abs, H₁={s1['total_head_m']:.4f} m. "
                    f"Sección 2: V₂={s2['v_m_s']:.3f} m/s, p₂={s2['p_abs_pa']:.1f} Pa abs, H₂={s2['total_head_m']:.4f} m. "
                    f"Δp = p₂−p₁ = {res['delta_p_pa']:+.2f} Pa; conservación de carga total ΔH = {res['delta_total_head_m']:.2e} m."
                ),
                "data": res,
            }

        async def fluid_run_navier_stokes(args, ctx):
            session = ctx.get("session")
            case = str(args.get("case") or "lid_driven_cavity")
            p = {
                "case": case,
                "reynolds": float(args.get("reynolds", 100.0)),
                "n": int(args.get("n", 33)),
                "height_m": float(args.get("height_m", 0.01)),
                "dp_dx_neg_pa_m": float(args.get("dp_dx_neg_pa_m", 0.12)),
                "ny": int(args.get("ny", 32)),
                "nx": int(args.get("nx", 16)),
            }
            spec = await asyncio.to_thread(build_fluid_2d_simulation_spec, p)
            spec = enrich_simulation_math(spec)
            f2 = spec["fluid_2d"]
            _set_active_sim(session, spec)
            if session:
                session.fluid_current_2d = f2
                session.fluid_state = {**(session.fluid_state or {}), "mode": "2d", "case": case}
                session.active_scientific_topic = spec["title"]
            return {
                "summary": f"[Modelo: Navier–Stokes 2D laminar incompresible] {spec['summary']}",
                "data": {"simulation": spec, "fluid_2d": f2},
                "ui_events": [
                    {"action": "fluid_loaded", "mode": "2d", "simulation": spec, "fluid_2d": f2, "open_lab": True},
                    {"action": "mode", "mode": "lab"},
                ],
            }

        # ---------- CONECTIVIDAD WEB Y NAVEGACIÓN CONTROLADA (Parte VII, Secciones 27-29) ----------
        async def web_search_tool(args, ctx):
            q = str(args.get("query") or "").strip()
            urls = args.get("urls") if isinstance(args.get("urls"), list) else None
            if not q:
                return {"ok": False, "summary": "Indica qué deseas buscar en internet."}
            res = await _with_http(ctx, lambda h: web_search_external(h, q, urls=urls, profile=ctx.get("profile")))
            if not res.get("ok"):
                return {"ok": False, "summary": res.get("error", f"No pude completar la búsqueda externa para «{q}»."), "data": res}
            n_src = len(res.get("sources") or [])
            summary = res.get("summary") or f"Encontré {n_src} fuentes verificables para «{q}»."
            return {
                "summary": summary,
                "data": res,
                "ui_events": [{"action": "web_panel", "view": "search", "data": res, "open_lab": True}, {"action": "mode", "mode": "lab"}],
            }

        async def web_open_page_tool(args, ctx):
            url = str(args.get("url") or "").strip()
            if not url:
                return {"ok": False, "summary": "Indica la dirección URL pública que deseas abrir o inspeccionar."}
            res = await _with_http(ctx, lambda h: inspect_public_url(h, url))
            if not res.get("ok"):
                return {"ok": False, "summary": res.get("error", f"No pude acceder a {url}."), "data": res}
            mode_msg = (
                "Se cargó en el visor web interno con sandbox."
                if res.get("iframe_allowed")
                else f"Este sitio restringe carga embebida ({res.get('iframe_reason', 'X-Frame-Options')}); dejé el enlace listo para abrir en el navegador externo."
            )
            return {
                "summary": f"Página inspeccionada: {res.get('title', url)}. {mode_msg}",
                "data": res,
                "ui_events": [{"action": "web_panel", "view": "page", "data": res, "open_lab": True}, {"action": "mode", "mode": "lab"}],
            }

        # Registrar todas las herramientas con sus esquemas tipados y permisos
        specs = [
            ToolSpec("conversation.create", "Crea e inicia una conversación nueva manteniendo las guardadas.", "reversible",
                     {"type": "object", "properties": {"title": {"type": "string"}, "topic": {"type": "string"}}}, conv_create),
            ToolSpec("conversation.list", "Lista conversaciones guardadas.", "reversible",
                     {"type": "object", "properties": {"include_archived": {"type": "boolean"}}}, conv_list),
            ToolSpec("conversation.search", "Busca conversaciones por tema o contenido.", "reversible",
                     {"type": "object", "properties": {"query": {"type": "string"}}, "required": ["query"]}, conv_search),
            ToolSpec("conversation.open", "Abre y recupera una conversación por ID o búsqueda.", "reversible",
                     {"type": "object", "properties": {"conversation_id": {"type": "string"}, "query": {"type": "string"}}}, conv_open),
            ToolSpec("conversation.rename", "Renombra una conversación.", "reversible",
                     {"type": "object", "properties": {"conversation_id": {"type": "string"}, "title": {"type": "string"}}, "required": ["title"]}, conv_rename),
            ToolSpec("conversation.archive", "Archiva una conversación.", "reversible",
                     {"type": "object", "properties": {"conversation_id": {"type": "string"}}}, conv_archive),
            ToolSpec("conversation.delete", "Envía una conversación a la papelera recuperable.", "trashable",
                     {"type": "object", "properties": {"conversation_id": {"type": "string"}}}, conv_delete),
            ToolSpec("conversation.clear", "Limpia el contexto inmediato de la sesión actual.", "reversible",
                     {"type": "object", "properties": {}}, conv_clear),

            ToolSpec("card.create", "Crea una tarjeta científica en el espacio de trabajo.", "reversible",
                     {"type": "object", "properties": {"title": {"type": "string"}, "content": {"type": "string"}, "save": {"type": "boolean"}}, "required": ["title"]}, card_create),
            ToolSpec("card.list", "Lista las tarjetas científicas guardadas.", "reversible",
                     {"type": "object", "properties": {}}, card_list),
            ToolSpec("card.open", "Abre una tarjeta científica guardada por ID o tema.", "reversible",
                     {"type": "object", "properties": {"card_id": {"type": "string"}, "query": {"type": "string"}}}, card_open),
            ToolSpec("card.expand", "Expande todos los pasos de la tarjeta actual.", "reversible",
                     {"type": "object", "properties": {}}, card_expand),
            ToolSpec("card.update", "Actualiza el título de una tarjeta guardada.", "reversible",
                     {"type": "object", "properties": {"card_id": {"type": "string"}, "title": {"type": "string"}}, "required": ["title"]}, card_update),
            ToolSpec("card.save", "Guarda la tarjeta científica activa en SQLite.", "reversible",
                     {"type": "object", "properties": {"card_id": {"type": "string"}}}, card_save),
            ToolSpec("card.delete", "Elimina una tarjeta específica (enviándola a papelera recuperable).", "trashable",
                     {"type": "object", "properties": {"card_id": {"type": "string"}}}, card_delete),
            ToolSpec("card.clear_workspace", "Limpia las tarjetas activas de la pantalla sin borrar las guardadas.", "reversible",
                     {"type": "object", "properties": {}}, card_clear_workspace),
            ToolSpec("card.repeat_explanation", "Repite la explicación verbal de la tarjeta o de un paso.", "reversible",
                     {"type": "object", "properties": {"step_number": {"type": "integer"}}}, card_repeat),

            ToolSpec("simulation.create", "Construye y ejecuta una simulación científica determinista contextual (cuántica, relatividad, control, RLC, ondas EM, péndulo).", "reversible",
                     {"type": "object", "properties": {"topic": {"type": "string"}, "parameters": {"type": "object"}}, "required": ["topic"]}, sim_create),
            ToolSpec("simulation.open", "Abre una simulación guardada.", "reversible",
                     {"type": "object", "properties": {"simulation_id": {"type": "string"}}}, sim_open),
            ToolSpec(
                "simulation.update_parameters",
                "Actualiza parámetros físicos exactos de la simulación activa (rechaza claves desconocidas; soporta operaciones semánticas: set, increment, decrement, multiply, divide, double, halve, sweep, animate, compare, reset).",
                "reversible",
                {
                    "type": "object",
                    "properties": {
                        "parameters": {"type": "object", "description": "Mapa de claves exactas válidas del artefacto activo -> nuevo valor."},
                        "operations": {
                            "type": "array",
                            "description": "Lista de operaciones semánticas sobre parámetros válidos: {op, param, value?, from?, to?, steps?}.",
                        },
                        "compare": {"type": "boolean"},
                        "reset": {"type": "boolean"},
                    },
                },
                sim_update,
            ),
            ToolSpec("simulation.pause", "Pausa la simulación activa.", "reversible", {"type": "object", "properties": {}}, sim_pause),
            ToolSpec("simulation.resume", "Reanuda la simulación activa.", "reversible", {"type": "object", "properties": {}}, sim_resume),
            ToolSpec("simulation.reset", "Restablece parámetros por defecto de la simulación activa.", "reversible", {"type": "object", "properties": {}}, sim_reset),
            ToolSpec("simulation.save", "Guarda la simulación actual en Memoria.", "reversible", {"type": "object", "properties": {}}, sim_save),
            ToolSpec("simulation.delete", "Elimina la simulación actual o indicada (papelera recuperable).", "trashable",
                     {"type": "object", "properties": {"simulation_id": {"type": "string"}}}, sim_delete),
            ToolSpec("simulation.clear_workspace", "Limpia el espacio del laboratorio.", "reversible", {"type": "object", "properties": {}}, sim_clear),
            ToolSpec(
                "physics.simulate_three_body_rk4",
                "Integra numéricamente el problema gravitacional de tres cuerpos (órbita figura-8) mediante Runge-Kutta de cuarto orden (RK4) verificando conservación de energía y momento angular.",
                "reversible",
                {
                    "type": "object",
                    "properties": {
                        "duration": {"type": "number", "description": "Tiempo adimensional total de integración (2.0–14.0)."},
                        "dt": {"type": "number", "description": "Paso de integración RK4 (0.001–0.02)."},
                        "mass_scale": {"type": "number", "description": "Escala uniforme de masas gravitacionales (0.5–3.0)."},
                    },
                },
                physics_three_body_rk4,
            ),

            ToolSpec(
                "physics.simulate_phi_gravity",
                "SOLO cuando el usuario solicite EXPLÍCITAMENTE el potencial efectivo tipo Yukawa escalar-tensorial (campo φ con acoplamiento α y alcance λ) comparado con el límite newtoniano. JAMÁS la uses como sustituto silencioso para un campo escalar genérico o un campo φ cuya ecuación aún no se ha definido.",
                "reversible",
                {
                    "type": "object",
                    "properties": {
                        "alpha": {"type": "number", "description": "Intensidad del acoplamiento escalar α (0.0–1.5)."},
                        "lambda_scale": {"type": "number", "description": "Longitud de alcance λ = 1/m_eff (0.25–10.0)."},
                        "gm": {"type": "number", "description": "Parámetro gravitacional GM (0.2–5.0)."},
                    },
                },
                physics_phi_gravity,
            ),

            ToolSpec("interface.navigate", "Navega a un modo o panel (entity, pedagogy, lab, memory, camera, settings).", "reversible",
                     {"type": "object", "properties": {"target": {"type": "string"}}, "required": ["target"]}, ui_navigate),
            ToolSpec("interface.set_mode", "Cambia el modo de visualización (entity, pedagogy, lab, memory).", "reversible",
                     {"type": "object", "properties": {"mode": {"type": "string"}}, "required": ["mode"]}, ui_set_mode),
            ToolSpec("interface.set_theme", "Cambia el tema visual de SERAPH.", "reversible",
                     {"type": "object", "properties": {"theme": {"type": "string"}}}, ui_set_theme),
            ToolSpec("animation.set_ring_count", "Configura la cantidad de anillos concéntricos 3D (7 a 9).", "reversible",
                     {"type": "object", "properties": {"count": {"type": "integer", "minimum": 7, "maximum": 9}}, "required": ["count"]}, anim_rings),
            ToolSpec("animation.set_speed", "Ajusta el multiplicador de velocidad de rotación de los anillos (0.2 a 2.5).", "reversible",
                     {"type": "object", "properties": {"speed": {"type": "number"}}, "required": ["speed"]}, anim_speed),
            ToolSpec("animation.set_quality", "Cambia el perfil gráfico (auto, embedded, balanced, desktop).", "reversible",
                     {"type": "object", "properties": {"quality": {"type": "string"}}, "required": ["quality"]}, anim_quality),
            ToolSpec("animation.set_intensity", "Ajusta la intensidad luminosa de los anillos (0.2 a 2.0).", "reversible",
                     {"type": "object", "properties": {"intensity": {"type": "number"}}, "required": ["intensity"]}, anim_intensity),
            ToolSpec("audio.set_volume", "Ajusta el volumen de reproducción (0.0 a 1.0).", "reversible",
                     {"type": "object", "properties": {"volume": {"type": "number"}}, "required": ["volume"]}, audio_volume),
            ToolSpec("audio.set_voice", "Selecciona la voz preferida para el sintetizador.", "reversible",
                     {"type": "object", "properties": {"voice": {"type": "string"}}, "required": ["voice"]}, audio_voice),
            ToolSpec("audio.set_provider", "Cambia el proveedor TTS activo (auto, fish, google, piper, local) y comprueba su disponibilidad.", "reversible",
                     {"type": "object", "properties": {"provider": {"type": "string"}}, "required": ["provider"]}, audio_provider),
            ToolSpec("audio.stop", "Detiene la reproducción de voz actual.", "reversible", {"type": "object", "properties": {}}, audio_stop),
            ToolSpec("system.get_status", "Consulta el estado cognitivo y de presupuesto de SERAPH.", "reversible", {"type": "object", "properties": {}}, sys_status),
            ToolSpec("system.get_diagnostics", "Ejecuta diagnóstico completo de motores cognitivos y de voz.", "reversible", {"type": "object", "properties": {}}, sys_diag),
            ToolSpec("system.set_ai_mode", "Cambia el modo cognitivo (auto, local, gemini, advanced).", "reversible",
                     {"type": "object", "properties": {"mode": {"type": "string"}}, "required": ["mode"]}, sys_set_ai_mode),

            ToolSpec("memory.search", "Busca selectivamente en memoria, tarjetas y conversaciones.", "reversible",
                     {"type": "object", "properties": {"query": {"type": "string"}}, "required": ["query"]}, mem_search),
            ToolSpec("memory.save", "Guarda una preferencia o dato en el perfil estructurado.", "reversible",
                     {"type": "object", "properties": {"section": {"type": "string"}, "key": {"type": "string"}, "value": {"type": "string"}}, "required": ["key", "value"]}, mem_save),
            ToolSpec("memory.update", "Actualiza un campo del perfil estructurado.", "reversible",
                     {"type": "object", "properties": {"section": {"type": "string"}, "key": {"type": "string"}, "value": {"type": "string"}}, "required": ["key", "value"]}, mem_update),
            ToolSpec("memory.delete", "Elimina un campo del perfil estructurado (requiere confirmación explícita si es masivo).", "destructive",
                     {"type": "object", "properties": {"section": {"type": "string"}, "key": {"type": "string"}}, "required": ["section", "key"]}, mem_delete),
            ToolSpec("memory.list", "Consulta el perfil editable del usuario.", "reversible", {"type": "object", "properties": {}}, mem_list),
            ToolSpec("camera.capture", "Abre la cámara física para capturar y analizar un cuadro.", "reversible", {"type": "object", "properties": {}}, cam_capture),
            ToolSpec("camera.analyze_frame", "Abre la cámara física para observar y analizar la escena actual.", "reversible", {"type": "object", "properties": {}}, cam_capture),
            ToolSpec("interface.expand_equation", "Amplía la ecuación actualmente visible.", "reversible", {"type": "object", "properties": {}}, ui_expand_equation),

            # Herramientas temporales reales (Sección 4)
            ToolSpec("time.now", "Consulta la fecha, hora local y zona horaria real del sistema operativo.", "reversible", {"type": "object", "properties": {}}, time_now),
            ToolSpec("time.elapsed", "Calcula el tiempo transcurrido en la sesión actual o desde una fecha ISO.", "reversible",
                     {"type": "object", "properties": {"since_iso": {"type": "string"}}}, time_elapsed),
            ToolSpec("time.until", "Calcula el tiempo restante hasta una fecha u próxima actividad pendiente.", "reversible",
                     {"type": "object", "properties": {"target": {"type": "string"}}}, time_until),
            ToolSpec("time.set_timezone", "Cambia y persiste la zona horaria del reloj (ej. America/Bogota).", "reversible",
                     {"type": "object", "properties": {"timezone": {"type": "string"}}, "required": ["timezone"]}, time_set_timezone),
            ToolSpec("timer.create", "Crea un temporizador persistente en SQLite.", "reversible",
                     {"type": "object", "properties": {"duration": {"type": "string"}, "seconds": {"type": "number"}, "description": {"type": "string"}}}, timer_create),
            ToolSpec("timer.cancel", "Cancela un temporizador pendiente.", "reversible",
                     {"type": "object", "properties": {"event_id": {"type": "string"}}}, timer_cancel),
            ToolSpec("reminder.create", "Crea un recordatorio persistente en SQLite.", "reversible",
                     {"type": "object", "properties": {"description": {"type": "string"}, "when": {"type": "string"}, "priority": {"type": "string"}, "recurrence": {"type": "string"}}, "required": ["description", "when"]}, reminder_create),
            ToolSpec("reminder.update", "Actualiza un recordatorio existente.", "reversible",
                     {"type": "object", "properties": {"event_id": {"type": "string"}, "description": {"type": "string"}, "when": {"type": "string"}, "priority": {"type": "string"}}, "required": ["event_id"]}, reminder_update),
            ToolSpec("reminder.delete", "Elimina un recordatorio.", "reversible",
                     {"type": "object", "properties": {"event_id": {"type": "string"}}}, reminder_delete),
            ToolSpec("reminder.list", "Lista recordatorios y actividades pendientes.", "reversible",
                     {"type": "object", "properties": {"today_only": {"type": "boolean"}}}, reminder_list),
            ToolSpec("agenda.create_event", "Crea un evento programado en la agenda persistente.", "reversible",
                     {"type": "object", "properties": {"description": {"type": "string"}, "when": {"type": "string"}, "priority": {"type": "string"}, "recurrence": {"type": "string"}}, "required": ["description", "when"]}, agenda_create),
            ToolSpec("agenda.list_events", "Lista eventos de la agenda.", "reversible",
                     {"type": "object", "properties": {"today_only": {"type": "boolean"}}}, agenda_list),
            ToolSpec("agenda.complete_event", "Marca un evento de agenda como completado.", "reversible",
                     {"type": "object", "properties": {"event_id": {"type": "string"}}}, agenda_complete),
            ToolSpec("agenda.reschedule_event", "Reprograma un evento de agenda a otra fecha u hora.", "reversible",
                     {"type": "object", "properties": {"event_id": {"type": "string"}, "when": {"type": "string"}}, "required": ["when"]}, agenda_reschedule),

            # Herramientas de autoconfiguración visual (Sección 24)
            ToolSpec("appearance.set_ring_count", "Modifica la cantidad de anillos visibles (3 a 9).", "reversible",
                     {"type": "object", "properties": {"count": {"type": "integer", "minimum": 3, "maximum": 9}}, "required": ["count"]}, app_ring_count),
            ToolSpec("appearance.set_ring_color", "Cambia el color de los anillos (ej. rojo, azul, dorado, violeta, verde, cian, #hex, default).", "reversible",
                     {"type": "object", "properties": {"color": {"type": "string"}}, "required": ["color"]}, app_ring_color),
            ToolSpec("appearance.set_eye_color", "Cambia el color del ojo central.", "reversible",
                     {"type": "object", "properties": {"color": {"type": "string"}}, "required": ["color"]}, app_eye_color),
            ToolSpec("appearance.set_background", "Cambia el fondo visual (celestial, dark, obsidian, minimal).", "reversible",
                     {"type": "object", "properties": {"background": {"type": "string"}}, "required": ["background"]}, app_background),
            ToolSpec("appearance.set_rotation_speed", "Ajusta la velocidad de rotación de los anillos (0.15 a 2.8).", "reversible",
                     {"type": "object", "properties": {"speed": {"type": "number"}}, "required": ["speed"]}, app_rotation_speed),
            ToolSpec("appearance.set_glow", "Ajusta la intensidad luminosa y brillo (0.2 a 2.2).", "reversible",
                     {"type": "object", "properties": {"glow": {"type": "number"}}, "required": ["glow"]}, app_glow),
            ToolSpec("appearance.set_quality", "Cambia el perfil gráfico (auto, embedded, balanced, desktop).", "reversible",
                     {"type": "object", "properties": {"quality": {"type": "string"}}, "required": ["quality"]}, app_quality),
            ToolSpec("appearance.save_preset", "Guarda la apariencia actual bajo un nombre.", "reversible",
                     {"type": "object", "properties": {"name": {"type": "string"}}, "required": ["name"]}, app_save_preset),
            ToolSpec("appearance.load_preset", "Carga una apariencia guardada previamente.", "reversible",
                     {"type": "object", "properties": {"name": {"type": "string"}}, "required": ["name"]}, app_load_preset),
            ToolSpec("appearance.reset", "Restaura la apariencia original predeterminada de SERAPH.", "reversible",
                     {"type": "object", "properties": {}}, app_reset),
            ToolSpec("appearance.set_expressive_intensity", "Ajusta la intensidad expresiva facial y corporal del núcleo 3D (0.0 a 1.8).", "reversible",
                     {"type": "object", "properties": {"intensity": {"type": "number"}}, "required": ["intensity"]}, app_expressive_intensity),
            ToolSpec("appearance.set_blink_rate", "Ajusta la frecuencia natural de parpadeo del ojo central (0.2 a 2.0).", "reversible",
                     {"type": "object", "properties": {"rate": {"type": "number"}}, "required": ["rate"]}, app_blink_rate),
            ToolSpec("appearance.set_dynamism", "Ajusta el dinamismo y energía de los anillos y la postura (0.2 a 2.0).", "reversible",
                     {"type": "object", "properties": {"dynamism": {"type": "number"}}, "required": ["dynamism"]}, app_dynamism),

            # Personalidad persistente, memoria estructurada y gestos
            ToolSpec("personality.get", "Consulta los parámetros persistentes de personalidad.", "reversible", {"type": "object", "properties": {}}, pers_get),
            ToolSpec("personality.update", "Modifica y persiste parámetros de personalidad o forma de tratamiento.", "reversible",
                     {"type": "object", "properties": {"address_style": {"type": "string"}, "formality": {"type": "number"}, "humor": {"type": "number"}, "spontaneity": {"type": "number"}, "initiative": {"type": "number"}, "regional_slang": {"type": "number"}, "pedagogical_depth": {"type": "number"}, "brevity": {"type": "number"}, "critical_thinking": {"type": "number"}}}, pers_update),
            ToolSpec("memory.record", "Guarda un registro clasificado en la memoria adaptativa de 5 categorías.", "reversible",
                     {"type": "object", "properties": {"category": {"type": "string"}, "content": {"type": "string"}, "epistemic_type": {"type": "string"}, "key": {"type": "string"}}, "required": ["content"]}, mem_record_structured),
            ToolSpec("memory.correct", "Corrige una memoria previa manteniendo trazabilidad.", "reversible",
                     {"type": "object", "properties": {"target": {"type": "string"}, "new_content": {"type": "string"}, "category": {"type": "string"}}, "required": ["target", "new_content"]}, mem_correct_structured),
            ToolSpec("memory.query", "Consulta registros de la memoria adaptativa.", "reversible",
                     {"type": "object", "properties": {"query": {"type": "string"}, "category": {"type": "string"}}}, mem_query_structured),
            ToolSpec("memory.delete_entry", "Elimina un registro específico de la memoria adaptativa.", "reversible",
                     {"type": "object", "properties": {"memory_id": {"type": "string"}}, "required": ["memory_id"]}, mem_delete_structured),
            ToolSpec("gesture.list", "Lista los gestos registrados y el estado real del hardware de cámara.", "reversible", {"type": "object", "properties": {}}, gesture_list),
            ToolSpec("gesture.configure", "Configura o reasigna un gesto (prohibido vincular a actuadores físicos).", "reversible",
                     {"type": "object", "properties": {"id": {"type": "string"}, "action": {"type": "string"}, "enabled": {"type": "boolean"}, "confidence_threshold": {"type": "number"}, "min_hold_ms": {"type": "integer"}}, "required": ["id"]}, gesture_configure),

            # Investigación astronómica real (Partes V-VI)
            ToolSpec("astro.resolve_object", "Resuelve un objeto astronómico (nebulosa, estrella, galaxia) vía CDS Sesame/SIMBAD con coordenadas ICRS reales y procedencia.", "reversible",
                     {"type": "object", "properties": {"query": {"type": "string"}, "open_aladin": {"type": "boolean"}, "fov_deg": {"type": "number"}}, "required": ["query"]}, astro_resolve, family="astronomy", timeout_s=22.0),
            ToolSpec("astro.query_irsa", "Consulta observaciones reales en NASA/IPAC IRSA SIA2 (Spitzer SEIP/SINGS/LVL, SPHEREx, 2MASS, AllWISE, NEOWISE) sin sustitución silenciosa de misión.", "reversible",
                     {"type": "object", "properties": {"object_name": {"type": "string"}, "target": {"type": "string"}, "ra_deg": {"type": "number"}, "dec_deg": {"type": "number"}, "mission": {"type": "string"}, "collection": {"type": "string"}, "strict_mission": {"type": "boolean"}, "radius_deg": {"type": "number"}, "detector": {"type": "integer"}}}, astro_query_irsa, family="astronomy", timeout_s=32.0),
            ToolSpec("astro.discover_irsa", "Descubre tablas y colecciones reales disponibles en NASA/IPAC IRSA TAP_SCHEMA.", "reversible",
                     {"type": "object", "properties": {"keyword": {"type": "string"}}}, astro_discover_irsa, family="astronomy", timeout_s=20.0),
            ToolSpec("astro.inspect_fits", "Descarga y analiza un archivo o recorte FITS científico con Astropy (WCS, cabeceras, estadísticas y vista previa con escala visual separada).", "reversible",
                     {"type": "object", "properties": {"fits_url": {"type": "string"}, "stretch": {"type": "string"}}, "required": ["fits_url"]}, astro_inspect_fits, family="astronomy", timeout_s=30.0),
            ToolSpec("astro.query_gaia", "Consulta fuentes astrométricas reales en ESA Gaia DR3 TAP/ADQL evaluando fiabilidad de paralaje.", "reversible",
                     {"type": "object", "properties": {"object_name": {"type": "string"}, "ra_deg": {"type": "number"}, "dec_deg": {"type": "number"}, "radius_arcmin": {"type": "number"}, "limit": {"type": "integer"}}}, astro_query_gaia, family="astronomy", timeout_s=25.0),
            ToolSpec("astro.query_exoplanets", "Consulta exoplanetas confirmados reales en NASA Exoplanet Archive TAP (pscomppars o ps).", "reversible",
                     {"type": "object", "properties": {"query": {"type": "string"}, "table": {"type": "string"}, "limit": {"type": "integer"}}, "required": ["query"]}, astro_query_exoplanets, family="astronomy", timeout_s=25.0),
            ToolSpec("astro.query_vizier", "Consulta catálogos observacionales en CDS VizieR TAP.", "reversible",
                     {"type": "object", "properties": {"object_name": {"type": "string"}, "ra_deg": {"type": "number"}, "dec_deg": {"type": "number"}, "catalog": {"type": "string"}, "radius_arcmin": {"type": "number"}}}, astro_query_vizier, family="astronomy", timeout_s=24.0),
            ToolSpec("astro.query_horizons", "Recupera efemérides y vectores de estado reales ICRF/TDB desde NASA/JPL Horizons.", "reversible",
                     {"type": "object", "properties": {"body": {"type": "string"}, "center": {"type": "string"}, "epoch_utc": {"type": "string"}}, "required": ["body"]}, astro_query_horizons, family="astronomy", timeout_s=25.0),
            ToolSpec("astro.query_mast", "Busca observaciones reales de James Webb (JWST), Hubble (HST) o colecciones HLSP (PHANGS-JWST, CEERS, JADES) en STScI MAST con ranking transparente y superposición FITS/WCS en Aladin Lite.", "reversible",
                     {"type": "object", "properties": {"object_name": {"type": "string"}, "ra_deg": {"type": "number"}, "dec_deg": {"type": "number"}, "mission": {"type": "string"}, "instrument": {"type": "string"}, "filters": {"type": "string"}, "product_type": {"type": "string"}, "hlsp": {"type": "string"}, "radius_deg": {"type": "number"}}}, astro_query_mast, family="astronomy", timeout_s=24.0),
            ToolSpec("astro.switch_observation_filter", "Cambia al siguiente filtro o instrumento disponible (ej. NIRCam ↔ MIRI, F444W, F1130W) de la observación astronómica activa.", "reversible",
                     {"type": "object", "properties": {"instrument": {"type": "string"}, "filter": {"type": "string"}}}, astro_switch_observation_filter, family="astronomy", timeout_s=18.0),
            ToolSpec("astro.zoom_feature", "Acerca la vista WCS de Aladin Lite a una subestructura del campo activo (ej. pilar central) o aplica zoom relativo.", "reversible",
                     {"type": "object", "properties": {"feature": {"type": "string"}, "zoom_factor": {"type": "number"}}}, astro_zoom_feature, family="astronomy", timeout_s=12.0),
            ToolSpec("astro.get_viewport_state", "Lee el estado real actual del visor Aladin Lite de esta pestaña (centro ICRS, FoV, puntero, selección explícita, fondo, capas y vista activa vs guardada).", "reversible",
                     {"type": "object", "properties": {}}, astro_get_viewport_state, family="astronomy", timeout_s=8.0),
            ToolSpec("astro.identify_at_position", "Identifica qué objeto está en la selección explícita o bajo la mira de Aladin Lite consultando SIMBAD TAP y el catálogo ATNF de púlsares (VizieR B/psr/psr) con separación angular real.", "reversible",
                     {"type": "object", "properties": {"ra_deg": {"type": "number"}, "dec_deg": {"type": "number"}, "radius_arcsec": {"type": "number"}, "check_pulsar": {"type": "boolean"}, "force_center": {"type": "boolean"}}}, astro_identify_at_position, family="astronomy", timeout_s=18.0),
            ToolSpec("astro.mark_candidate", "Marca en Aladin Lite el candidato identificado en la última consulta de catálogo.", "reversible",
                     {"type": "object", "properties": {"index": {"type": "integer"}}}, astro_mark_candidate, family="astronomy", timeout_s=10.0),
            ToolSpec("astro.restore_selection", "Vuelve a la selección explícita anterior en Aladin Lite.", "reversible",
                     {"type": "object", "properties": {}}, astro_restore_selection, family="astronomy", timeout_s=10.0),
            ToolSpec("astro.select_roi", "Selecciona un píxel o apertura A/B dentro del cubo SPHEREx activo en la Mesa Kronox.", "reversible",
                     {"type": "object", "properties": {"x": {"type": "number"}, "y": {"type": "number"}, "slot": {"type": "string"}, "r_ap_px": {"type": "number"}}, "required": ["x", "y"]}, astro_select_roi, family="astronomy", timeout_s=10.0),
            ToolSpec("astro.measure_flux", "Mide fotometría de apertura calibrada (brillo superficial, flujo en mJy con incertidumbre, SNR y mag AB) sobre datos científicos calibrados activos (nunca fabrica flujo sobre DSS2).", "reversible",
                     {"type": "object", "properties": {"x": {"type": "number"}, "y": {"type": "number"}, "r_ap_px": {"type": "number"}, "band_index": {"type": "integer"}}}, astro_measure_flux, family="astronomy", timeout_s=15.0),
            ToolSpec("astro.extract_spectrum", "Extrae el espectro calibrado (MJy/sr + sigma + SNR) en la selección o apertura activa sobre datos científicos calibrados.", "reversible",
                     {"type": "object", "properties": {"x": {"type": "number"}, "y": {"type": "number"}, "radius_px": {"type": "number"}}}, astro_extract_spectrum, family="astronomy", timeout_s=15.0),
            ToolSpec("astro.extract_region_spectrum", "Extrae un espectro calibrado real (SPHEREx Kronox o SED multibanda Gaia DR3 + 2MASS + AllWISE + cobertura IRSA SPHEREx) y genera su gráfica SVG para cualquier selección o coordenada.", "reversible",
                     {"type": "object", "properties": {"ra_deg": {"type": "number"}, "dec_deg": {"type": "number"}, "object_name": {"type": "string"}, "radius_arcsec": {"type": "number"}, "use_kronox": {"type": "boolean"}}}, astro_extract_region_spectrum, family="astronomy", timeout_s=24.0),
            ToolSpec("astro.kronox_rgb", "Compone una imagen RGB calibrada SPHEREx eligiendo 3 índices de banda y estiramiento (linear, log, asinh, sqrt).", "reversible",
                     {"type": "object", "properties": {"r_idx": {"type": "integer"}, "g_idx": {"type": "integer"}, "b_idx": {"type": "integer"}, "stretch": {"type": "string"}}}, astro_kronox_rgb, family="astronomy", timeout_s=14.0),
            ToolSpec("astro.export_report", "Exporta un informe científico reproducible (JSON, CSV o Markdown) con estado WCS, identificaciones, mediciones y procedencia.", "reversible",
                     {"type": "object", "properties": {"format": {"type": "string"}}}, astro_export_report, family="astronomy", timeout_s=14.0),
            ToolSpec("astro.kronox_open", "Abre la mesa científica Kronox (cubo SPHEREx 102 ch, compositor RGB, E1, E2, fotometría WCS y exportación).", "reversible",
                     {"type": "object", "properties": {}}, astro_kronox_open, family="astronomy", timeout_s=20.0),
            ToolSpec("astro.kronox_e1", "Ejecuta o re-umbraliza el motor latente Kronox E1 en 64D o subespacios (all/sed/morf/flux) y modos (similarity, knn, surprise, pca_rgb).", "reversible",
                     {"type": "object", "properties": {"seed_x": {"type": "integer"}, "seed_y": {"type": "integer"}, "threshold": {"type": "number"}, "opacity": {"type": "number"}, "subspace": {"type": "string"}, "mode": {"type": "string"}, "k_clusters": {"type": "integer"}, "allow_center_seed": {"type": "boolean"}}}, astro_kronox_e1, family="astronomy", timeout_s=18.0),
            ToolSpec("astro.kronox_auto_analyze", "Analiza automáticamente una región del cubo SPHEREx (similitud coseno E1, espectro medio, 10 posiciones λ de referencia, fotometría WCS y sorpresa).", "reversible",
                     {"type": "object", "properties": {"x": {"type": "integer"}, "y": {"type": "integer"}, "threshold": {"type": "number"}, "subspace": {"type": "string"}}}, astro_kronox_auto_analyze, family="astronomy", timeout_s=20.0),
            ToolSpec("astro.kronox_benchmark", "Ejecuta la auditoría cuantitativa objetiva comparando el autoencoder Kronox float16 recuperado contra PCA lineal y similitud coseno directa.", "reversible",
                     {"type": "object", "properties": {"sample_size": {"type": "integer"}}}, astro_kronox_benchmark, family="astronomy", timeout_s=18.0),
            ToolSpec("astro.kronox_e2", "Ejecuta análisis temporal E2 multi-época (modos A/B/C, diferencias, mapa de significancia y curva de luz).", "reversible",
                     {"type": "object", "properties": {"detector": {"type": "string"}, "mode": {"type": "string"}}}, astro_kronox_e2, family="astronomy", timeout_s=20.0),
            ToolSpec("astro.kronox_sources", "Detecta y desambigua fuentes puntuales/extendidas con WCS en el cubo SPHEREx.", "reversible",
                     {"type": "object", "properties": {"band_index": {"type": "integer"}, "x": {"type": "number"}, "y": {"type": "number"}}}, astro_kronox_sources, family="astronomy", timeout_s=16.0),
            ToolSpec("astro.kronox_compare", "Compara fotométricamente dos aperturas WCS y extrae sus espectros SPHEREx calibrados.", "reversible",
                     {"type": "object", "properties": {"ap1": {"type": "object"}, "ap2": {"type": "object"}, "band_index": {"type": "integer"}}}, astro_kronox_compare, family="astronomy", timeout_s=18.0),
            ToolSpec("astro.aladin_control", "Controla el atlas celeste interactivo Aladin Lite (centrar en objeto, cambiar survey HiPS óptico/infrarrojo, ajustar FOV).", "reversible",
                     {"type": "object", "properties": {"command": {"type": "string"}, "target": {"type": "string"}, "survey": {"type": "string"}, "fov_deg": {"type": "number"}}}, astro_aladin_control, family="astronomy", timeout_s=20.0),

            # Motor de mecánica de fluidos (Hidráulica 1D + Navier–Stokes 2D)
            ToolSpec("fluid.create_circuit", "Construye y resuelve un circuito hidráulico 1D de depósitos, tuberías, válvulas y bomba centrífuga con HGL/EGL, punto de operación, pérdidas y NPSH.", "reversible",
                     {"type": "object", "properties": {"z1_m": {"type": "number"}, "z2_m": {"type": "number"}, "z_pump_m": {"type": "number"}, "discharge_valve_opening_pct": {"type": "number"}, "suction_valve_opening_pct": {"type": "number"}, "pump_speed_rpm": {"type": "number"}, "pump_config": {"type": "string"}, "ideal_mode": {"type": "boolean"}, "show_losses": {"type": "boolean"}}}, fluid_create_circuit, family="fluids", timeout_s=15.0),
            ToolSpec("fluid.modify_circuit", "Modifica el circuito hidráulico 1D abierto (cerrar/abrir válvula de descarga o aspiración, cambiar velocidad, serie/paralelo o modo ideal) comparando antes y después y resaltando componentes en el esquema.", "reversible",
                     {"type": "object", "properties": {"close_discharge_valve": {"type": "boolean"}, "close_suction_valve": {"type": "boolean"}, "discharge_valve_opening_pct": {"type": "number"}, "suction_valve_opening_pct": {"type": "number"}, "discharge_valve_k_override": {"type": "number"}, "suction_valve_k_override": {"type": "number"}, "pump_speed_rpm": {"type": "number"}, "pump_config": {"type": "string"}, "n_pumps": {"type": "integer"}, "ideal_mode": {"type": "boolean"}, "z2_m": {"type": "number"}, "temperature_c": {"type": "number"}}}, fluid_modify_circuit, family="fluids", timeout_s=15.0),
            ToolSpec("fluid.inspect_component", "Inspecciona una sección o componente del circuito hidráulico 1D visible (aquí, esta válvula, entrada de la bomba, carga neta o comparación ideal vs real).", "reversible",
                     {"type": "object", "properties": {"component_id": {"type": "string"}, "query_kind": {"type": "string"}}}, fluid_inspect_component, family="fluids", timeout_s=10.0),
            ToolSpec("fluid.solve_bernoulli", "Resuelve continuidad y Bernoulli ideal estacionario incompresible sin pérdidas entre dos secciones.", "reversible",
                     {"type": "object", "properties": {"rho": {"type": "number"}, "g": {"type": "number"}, "v1_m_s": {"type": "number"}, "v2_m_s": {"type": "number"}, "p1_pa": {"type": "number"}, "p2_pa": {"type": "number"}, "z1_m": {"type": "number"}, "z2_m": {"type": "number"}, "d1_m": {"type": "number"}, "d2_m": {"type": "number"}, "q_m3_s": {"type": "number"}}}, fluid_solve_bernoulli, family="fluids", timeout_s=10.0),
            ToolSpec("fluid.run_navier_stokes", "Ejecuta el solver 2D de Navier–Stokes laminar incompresible (canal plano de Poiseuille o cavidad cuadrada con tapa móvil) con velocidad, presión relativa, vorticidad, líneas de corriente y verificación.", "reversible",
                     {"type": "object", "properties": {"case": {"type": "string"}, "reynolds": {"type": "number"}, "n": {"type": "integer"}, "dp_dx_neg_pa_m": {"type": "number"}, "height_m": {"type": "number"}}}, fluid_run_navier_stokes, family="fluids", timeout_s=25.0),

            # Conectividad externa y navegador controlado (Parte VII)
            ToolSpec("web.search", "Realiza una búsqueda pública verificable en internet (Gemini Grounding o respaldo DuckDuckGo) devolviendo fuentes con URL real.", "reversible",
                     {"type": "object", "properties": {"query": {"type": "string"}, "urls": {"type": "array", "items": {"type": "string"}}}, "required": ["query"]}, web_search_tool, family="web", timeout_s=25.0),
            ToolSpec("web.open_page", "Inspecciona una página pública de forma segura (protección SSRF), verifica compatibilidad iframe y la abre en visor interno o navegador externo.", "reversible",
                     {"type": "object", "properties": {"url": {"type": "string"}}, "required": ["url"]}, web_open_page_tool, family="web", timeout_s=20.0),
        ]
        for s in specs:
            self.register(s)

    def match_local_autonomous_plan(self, text: str) -> list[tuple[str, dict[str, Any]]] | None:
        """Enrutador determinista local para ejecutar acciones autónomas incluso sin internet."""
        q = _norm(text)
        if not q or len(q) > 420:
            return None
        plan: list[tuple[str, dict[str, Any]]] = []

        # 0. Motor de mecánica de fluidos (Hidráulica 1D + Navier–Stokes 2D)
        if re.search(r"\b(?:cierra|cerra|estrangula|reduce|baja|ajusta)\b.{0,45}\bvalvula\s+de\s+descarga\b", q) or (
            re.search(r"\bvalvula\s+de\s+descarga\b", q) and re.search(r"\b(?:cierra|cerra|parcialmente|estrangula|apertura|abre|abri)\b", q)
        ):
            m_pct = re.search(r"(\d+(?:[.,]\d+)?)\s*%", q)
            args_mod: dict[str, Any] = {"close_discharge_valve": True}
            if m_pct:
                args_mod["discharge_valve_opening_pct"] = float(m_pct.group(1).replace(",", "."))
            plan.append(("fluid.modify_circuit", args_mod))
        elif re.search(r"\b(?:cierra|cerra|estrangula|reduce|baja|ajusta)\b.{0,45}\bvalvula\s+de\s+aspiracion\b", q) or (
            re.search(r"\bvalvula\s+de\s+aspiracion\b", q) and re.search(r"\b(?:cierra|cerra|parcialmente|estrangula|apertura|abre|abri)\b", q)
        ):
            m_pct = re.search(r"(\d+(?:[.,]\d+)?)\s*%", q)
            args_mod = {"close_suction_valve": True}
            if m_pct:
                args_mod["suction_valve_opening_pct"] = float(m_pct.group(1).replace(",", "."))
            plan.append(("fluid.modify_circuit", args_mod))
        elif re.search(r"\b(?:bombas?\s+en\s+paralelo|en\s+paralelo\s+.*bomba)\b", q):
            plan.append(("fluid.modify_circuit", {"pump_config": "parallel", "n_pumps": 2}))
        elif re.search(r"\b(?:bombas?\s+en\s+serie|en\s+serie\s+.*bomba)\b", q):
            plan.append(("fluid.modify_circuit", {"pump_config": "series", "n_pumps": 2}))
        elif re.search(r"\b(?:dos\s+depositos|deposito\w*.*tuberia|tuberia.*bomba|circuito\s+hidraulic|sistema\s+de\s+bombeo|donde\s+se\s+pierde\s+la\s+carga)\b", q) and not re.search(r"\b(?:navier|stokes|poiseuille|cavidad)\b", q):
            plan.append(("fluid.create_circuit", {"show_losses": True}))
        elif re.search(r"\b(?:compara\w*|diferencia)\b.*\bideal\b.*\breal\b|\bideal\s+(?:vs|contra|con\s+el)\s+real\b", q) and re.search(r"\b(?:fluido|bomba|tuberia|carga|caudal|circuito|hidraulic|perdida)\b", q):
            plan.append(("fluid.inspect_component", {"query_kind": "ideal_vs_real"}))
        elif re.search(r"\bcarga\s+neta\b", q) and not re.search(r"\bnpsh\b", q):
            plan.append(("fluid.inspect_component", {"query_kind": "net_head_disambiguate"}))
        elif re.search(r"\b(?:entrada\s+de\s+la\s+bomba|brida\s+de\s+aspiracion|esta\s+valvula)\b", q):
            cid = "pump_suction" if ("entrada" in q or "brida" in q) else ""
            plan.append(("fluid.inspect_component", {"component_id": cid, "query_kind": "component"}))
        elif re.search(r"\b(?:navier[- ]?stokes|cavidad\s+(?:cuadrada\s+)?con\s+tapa\s+movil|tapa\s+movil|lid[- ]?driven|canal\s+(?:plano\s+)?de\s+poiseuille|flujo\s+de\s+poiseuille)\b", q):
            is_pois = bool(re.search(r"\bpoiseuille|canal\s+plano\b", q))
            m_re = re.search(r"\bre(?:ynolds)?\s*=?\s*(\d+(?:\.\d+)?)\b", q)
            ns_args: dict[str, Any] = {"case": "poiseuille_channel" if is_pois else "lid_driven_cavity"}
            if m_re:
                ns_args["reynolds"] = float(m_re.group(1))
            plan.append(("fluid.run_navier_stokes", ns_args))

        if plan:
            return plan

        # 1. Cambiar modos cognitivos por voz (Sección 43)
        if re.search(r"\b(?:activa(?:r)?|usa(?:r)?|utiliza(?:r)?|pasa(?:r)?\s+a|cambia(?:r)?\s+a)\s+(?:tu\s+|el\s+)?(?:nucleo|modo)\s+local\b", q):
            plan.append(("system.set_ai_mode", {"mode": "local"}))
        elif re.search(r"\b(?:activa(?:r)?|usa(?:r)?|utiliza(?:r)?|pasa(?:r)?\s+a|cambia(?:r)?\s+a)\s+(?:el\s+)?modo\s+cientifico\s+avanzado\b", q):
            plan.append(("system.set_ai_mode", {"mode": "advanced"}))
        elif re.search(r"\b(?:utiliza(?:r)?|usa(?:r)?|activa(?:r)?|pasa(?:r)?\s+a|cambia(?:r)?\s+a)\s+gemini\b", q):
            plan.append(("system.set_ai_mode", {"mode": "gemini"}))
        elif re.search(r"\b(?:vuelve|regresa|activa(?:r)?|cambia(?:r)?)\s+(?:al\s+)?modo\s+automatico\b", q):
            plan.append(("system.set_ai_mode", {"mode": "auto"}))

        # 2. Eliminar tarjetas activas / iniciar nueva conversación
        if re.search(r"\b(?:elimina|borra|limpia)\s+(?:estas\s+)?tarjetas\b", q):
            plan.append(("card.clear_workspace", {}))
        if re.search(r"\b(?:empecemos|inicia|crea|abre)\s+(?:una\s+)?(?:nueva\s+conversacion|conversacion\s+nueva)\b", q):
            plan.append(("conversation.create", {"title": "Nueva conversación"}))

        # 3. Borrar simulación, construir simulación contextual o modificar parámetros verbalmente (Sección 13)
        if re.search(r"\b(?:regresa|vuelve|volver)\s+a\s+la\s+(?:demostracion|pizarra|explicacion|tarjeta)\b", q):
            plan.append(("ui.set_mode", {"mode": "pedagogy"}))
        if re.search(r"\b(?:borra|elimina|limpia)\s+(?:esta\s+)?simulacion\b", q):
            plan.append(("simulation.delete", {}))

        # 3b. Conversión a física relativista 1PN o comparación directa Newton vs 1PN (Secciones 31-32)
        if re.search(r"\b(?:compara(?:r|cion)?|contrastar?|diferencia)\b", q) and re.search(
            r"\b(?:newton|newtonian[oa]|clasic[oa])\b", q
        ) and re.search(r"\b(?:1pn|postnewton|relativist|einstein)\b", q):
            plan.append(("simulation.create", {"topic": "nbody_gravity", "parameters": {"physics_model": "compare_newton_1pn"}}))
        elif re.search(
            r"\b(?:convierte|cambia|pasa|haz|agrega|anade|activa|usa)\b.{0,45}\b(?:relativist[ao]|1pn|postnewtonian[oa]|einstein[- ]infeld[- ]hoffmann)\b",
            q,
        ):
            plan.append(("simulation.update_parameters", {"parameters": {"physics_model": "eih_1pn"}}))

        # Modificación verbal directa de parámetros de la simulación activa
        m_mass = re.search(r"\b(?:cambia|pon|ajusta|fija|establece)\s+(?:la\s+)?masa(?:\s+del\s+agujero\s+negro)?\s+(?:a|en)\s+(\d+(?:[.,]\d+)?)\b", q)
        if m_mass:
            plan.append(("simulation.update_parameters", {"parameters": {"mass_solar": float(m_mass.group(1).replace(",", "."))}}))
        elif re.search(r"\b(?:aumenta|sube|duplica)\s+(?:la\s+)?masa(?:\s+del\s+agujero\s+negro)?\b", q):
            plan.append(("simulation.update_parameters", {"parameters": {"_alias": "masa", "_scale": 2.0}}))
        elif re.search(r"\b(?:reduce|baja|disminuye)\s+(?:la\s+)?masa(?:\s+del\s+agujero\s+negro)?\b", q):
            plan.append(("simulation.update_parameters", {"parameters": {"_alias": "masa", "_scale": 0.5}}))
        elif re.search(r"\b(?:resalta|destaca|muestra)\s+(?:el\s+)?horizonte\s+de\s+eventos\b", q):
            plan.append(("simulation.update_parameters", {"parameters": {"highlight_horizon": 1.0}}))
        elif re.search(r"\b(?:cambia|ajusta|pon)\s+(?:el\s+parametro\s+)?([a-z0-9_]+)\s+(?:a|en)\s+(-?\d+(?:[.,]\d+)?)\b", q):
            mp = re.search(r"\b(?:cambia|ajusta|pon)\s+(?:el\s+parametro\s+)?([a-z0-9_]+)\s+(?:a|en)\s+(-?\d+(?:[.,]\d+)?)\b", q)
            if mp and mp.group(1) not in {"modo", "voz", "perfil", "volumen", "anillos"}:
                plan.append(("simulation.update_parameters", {"parameters": {mp.group(1): float(mp.group(2).replace(",", "."))}}))

        # EDO personalizada directa en texto libre (ej. "Simula dx1/dt = x2, dx2/dt = -x1 - 0.3*x2")
        if not any(t[0].startswith("simulation.") for t in plan) and re.search(r"(?:d\s*[a-z][a-z0-9_]*\s*/\s*dt|[a-z][a-z0-9_]*\s*')\s*=", q):
            plan.append(("simulation.create", {"topic": text.strip()}))

        m_sim = re.search(r"\b(?:construye|crea|genera|simula|haz)\s+(?:una?\s+)?(?:otra\s+)?(?:simulacion\s+)?(?:sobre|de|del|un|una)\s+(.+)$", q)
        if m_sim and not m_mass and not any(t[0].startswith("simulation.") for t in plan):
            candidate = re.sub(r"^(?:una?\s+)?simulacion\s+(?:de|del|sobre)\s+", "", m_sim.group(1).strip())
            if candidate and not candidate.startswith("simul") and (
                "simul" in q
                or any(k in q for k in (
                    "oscilador", "minkowski", "lorentz", "bode", "rlc", "pendulo", "cuantic", "onda",
                    "hawking", "agujero negro", "schwarzschild", "paraboloide", "esfera", "cono",
                    "van der pol", "lotka", "volterra", "lorenz", "fft", "fourier", "espectro",
                    "gaussiana", "probabilidad", "maxwell-boltzmann", "kepler", "orbita", "campo vectorial",
                    "cuerpos", "gravitacional", "gravitacion", "nbody", "calor", "termic", "relativist", "1pn",
                ))
            ):
                plan.append(("simulation.create", {"topic": candidate}))

        # 4. Ajustes de anillos y perfil gráfico
        if re.search(r"\b(?:reduce|baja|disminuye)\s+(?:la\s+)?velocidad\s+(?:de\s+)?(?:tus\s+)?anillos\b", q):
            plan.append(("animation.set_speed", {"speed": 0.55}))
        elif re.search(r"\b(?:aumenta|sube|acelera)\s+(?:la\s+)?velocidad\s+(?:de\s+)?(?:tus\s+)?anillos\b", q):
            plan.append(("animation.set_speed", {"speed": 1.6}))
        m_rings = re.search(r"\b(?:pon|cambia|ajusta|usa)\s+(?:a\s+)?([789])\s+anillos\b", q)
        if m_rings:
            plan.append(("animation.set_ring_count", {"count": int(m_rings.group(1))}))
        if re.search(r"\b(?:activa|cambia|usa)\s+(?:el\s+)?perfil\s+(embebido|raspberry|rpi5|equilibrado|escritorio|automatico)\b", q):
            raw_p = re.search(r"perfil\s+(embebido|raspberry|rpi5|equilibrado|escritorio|automatico)", q).group(1)
            mapped = {"embebido": "embedded", "raspberry": "embedded", "rpi5": "embedded", "equilibrado": "balanced", "escritorio": "desktop", "automatico": "auto"}[raw_p]
            plan.append(("animation.set_quality", {"quality": mapped}))

        # 5. Abrir conversación por tema ("Abre la conversación en la que estudiamos relatividad")
        m_conv = re.search(r"\babre\s+(?:la\s+)?conversacion\s+(?:en\s+la\s+que\s+estudiamos|sobre|de)\s+(.+)$", q)
        if m_conv:
            plan.append(("conversation.open", {"query": m_conv.group(1).strip()}))

        # 6. Cambiar proveedor de voz ("Cambia tu voz por la de Fish Audio / Piper / Google Cloud")
        if re.search(r"\b(?:cambia|usa|activa)\s+(?:tu\s+)?voz\s+(?:por|a)\s+(?:la\s+de\s+)?fish\b", q):
            plan.append(("audio.set_provider", {"provider": "fish"}))
        elif re.search(r"\b(?:cambia|usa|activa)\s+(?:tu\s+)?voz\s+(?:por|a)\s+(?:la\s+de\s+)?piper\b", q):
            plan.append(("audio.set_provider", {"provider": "piper"}))
        elif re.search(r"\b(?:cambia|usa|activa)\s+(?:tu\s+)?voz\s+(?:por|a)\s+(?:la\s+de\s+)?google\b", q):
            plan.append(("audio.set_provider", {"provider": "google"}))

        # 7. Interrupción durante el discurso (Sección 19)
        if re.fullmatch(r"(?:espera|detente|un momento|dejame hablar|no sigas|para|silencio|callate)", q):
            plan.append(("audio.stop", {}))

        # 8. Reloj, temporizadores, recordatorios y agenda (Parte IV, Secciones 11-14 — TODOS los órdenes de frase en español)
        es_num = (
            r"(?:un|una|uno|dos|tres|cuatro|cinco|seis|siete|ocho|nueve|diez|once|doce|"
            r"trece|catorce|quince|veinte|veinticinco|treinta|cuarenta|cuarenta\s+y\s+cinco|"
            r"cincuenta|sesenta|medio|media|\d+(?:[.,]\d+)?)"
        )
        time_expr_re = (
            rf"((?:ma[ñn]ana\s+)?a\s+las?\s+(?:\d{{1,2}}(?::\d{{2}})?|{es_num})(?:\s*(?:am|pm|de\s+la\s+(?:ma[ñn]ana|tarde|noche)))?"
            rf"|(?:en|dentro\s+de|despues\s+de)\s+{es_num}\s+(?:segundos?|seg|s|minutos?|min|horas?|h)"
            r"|(?:en|dentro\s+de|despues\s+de)\s+media\s+hora"
            r"|ma[ñn]ana)"
        )
        if re.search(r"\b(?:que hora es|dime la hora|hora actual|que dia es hoy|que fecha es)\b", q):
            plan.append(("time.now", {}))
        elif re.search(r"\b(?:hace cuanto comenzamos|cuanto tiempo llevo|duracion de la sesion|cuanto llevamos)\b", q):
            plan.append(("time.elapsed", {}))
        elif re.search(r"\b(?:que teniamos pendiente|que tengo pendiente|mis recordatorios|agenda de hoy|pendientes para hoy)\b", q):
            plan.append(("reminder.list", {"today_only": "hoy" in q}))
        elif re.search(r"\b(?:cancela|deten|borra)\s+(?:el\s+)?(?:temporizador|recordatorio)\b", q):
            if "recordatorio" in q:
                plan.append(("reminder.delete", {}))
            else:
                plan.append(("timer.cancel", {}))
        elif re.search(r"\b(?:recuerdame|recordarme|programar?\s+un\s+recordatorio|crea(?:r)?\s+un\s+recordatorio)\b", q):
            m_when = re.search(time_expr_re, q)
            when_part = m_when.group(1).strip() if m_when else ""
            # Extraer descripción preservando tildes del texto original
            raw_clean = re.sub(r"^(?:hola\s+)?seraph\s*[,.:;!¡¿?]*\s*", "", text.strip(), flags=re.I)
            raw_clean = re.sub(
                r"(?:(?:mañana\s+)?a\s+las?\s+\d{1,2}(?::\d{2})?(?:\s*(?:am|pm|de\s+la\s+(?:mañana|tarde|noche)))?"
                r"|(?:en|dentro\s+de|despu[eé]s\s+de)\s+(?:un|una|medio|media|\d+(?:[.,]\d+)?)\s+(?:segundos?|seg|s|minutos?|min|horas?|h)"
                r"|(?:en|dentro\s+de|despu[eé]s\s+de)\s+media\s+hora"
                r"|mañana)",
                "",
                raw_clean,
                flags=re.I,
            )
            raw_clean = re.sub(
                r"\b(?:por\s+favor|recu[eé]rdame|recordarme|programa(?:r)?\s+un\s+recordatorio(?:\s+para)?|crea(?:r)?\s+un\s+recordatorio(?:\s+para)?)\b",
                "",
                raw_clean,
                flags=re.I,
            )
            raw_clean = re.sub(r"^\s*(?:que\s+(?:debo|tengo\s+que)\s+|para\s+|de\s+|,|\.)+", "", raw_clean, flags=re.I).strip(" ,.-?!¿¡")
            if when_part:
                plan.append(("reminder.create", {"description": raw_clean or "Recordatorio", "when": when_part}))
        elif re.search(r"\b(?:avisame|pon(?:er)?\s+un\s+temporizador|temporizador|alarma)\b", q):
            m_when = re.search(time_expr_re, q)
            if not m_when:
                m_dur = re.search(r"(?:de\s+)?(\d+(?:[.,]\d+)?|un|una|media)\s+(segundos?|seg|s|minutos?|min|horas?|h)\b", q)
                when_part = f"en {m_dur.group(1)} {m_dur.group(2)}" if m_dur else ""
            else:
                when_part = m_when.group(1).strip()
            if when_part:
                raw_clean = re.sub(r"^(?:hola\s+)?seraph\s*[,.:;!¡¿?]*\s*", "", text.strip(), flags=re.I)
                raw_clean = re.sub(r"\b(?:av[ií]same|pon(?:er)?\s+un\s+temporizador|temporizador|alarma|por\s+favor)\b", "", raw_clean, flags=re.I)
                raw_clean = re.sub(
                    r"(?:(?:en|dentro\s+de|despu[eé]s\s+de|de)\s+(?:un|una|medio|media|\d+(?:[.,]\d+)?)\s+(?:segundos?|seg|s|minutos?|min|horas?|h))",
                    "",
                    raw_clean,
                    flags=re.I,
                ).strip(" ,.-?!¿¡")
                raw_clean = re.sub(r"^(?:para|que)\s+", "", raw_clean, flags=re.I).strip()
                plan.append(("timer.create", {"duration": when_part, "description": raw_clean or "Temporizador"}))

        # 8b. Investigación astronómica real (estado del visor, identificación SIMBAD/ATNF, JWST/MAST, Kronox/SPHEREx, IRSA, Gaia, Exoplanets, Horizons, Aladin Lite)
        if not plan:
            # Lectura directa del visor activo / última vista guardada ("mirá las coordenadas donde estoy")
            if re.search(r"\b(?:mira\w*|dime|cuales\s+son|lee|muestra\w*|ver)\s+(?:las\s+)?coordenadas\b.*\b(?:donde\s+estoy|actuales|del\s+visor|de\s+la\s+mira|del\s+atlas|del\s+laboratorio)\b|\b(?:hablo\s+del\s+laboratorio.*coordenadas|en\s+que\s+coordenadas\s+estoy|donde\s+estoy\s+(?:apuntando|situado)\s+en\s+el\s+(?:atlas|visor|laboratorio))\b", q):
                plan.append(("astro.get_viewport_state", {}))
            # Identificación real en SIMBAD + ATNF B/psr/psr ("¿lo que está en la mira es un púlsar?", "¿y aquí?")
            elif re.search(r"\b(?:es\s+un\s+pulsar|en\s+lo\s+que\s+estoy\s+situado.*pulsar|lo\s+que\s+esta\s+en\s+la\s+mira.*pulsar|hay\s+un\s+pulsar\s+(?:aqui|aca|en\s+la\s+mira))\b", q):
                plan.append(("astro.identify_at_position", {"check_pulsar": True}))
            elif re.search(r"^(?:y\s+(?:aqui|aca)|que\s+(?:hay|estoy\s+viendo|objeto\s+hay|estrella\s+(?:es|estoy\s+viendo))\s*(?:aqui|aca|en\s+la\s+mira|donde\s+estoy)?|identifica\w*\s+(?:este\s+objeto|esta\s+fuente|esta\s+estrella|lo\s+que\s+esta\s+en\s+la\s+mira))$", q):
                plan.append(("astro.identify_at_position", {"check_pulsar": False}))
            elif re.search(r"\b(?:busca\w*|encuentra\w*|muestra\w*)\b.*\bpixeles\b.*\bsimilitud\s+coseno\b.*?(?:superior|mayor|>=?)\s*(?:a\s+)?(0[.,]\d+)\b", q):
                m_cos = re.search(r"(0[.,]\d+)", q)
                plan.append(("astro.kronox_e1", {"threshold": float(m_cos.group(1).replace(",", ".")), "mode": "similarity", "allow_center_seed": True}))
            elif re.search(r"\b(?:analiza\w*\s+automaticamente\s+esta\s+region|analisis\s+automatico\s+de\s+esta\s+region)\b", q):
                plan.append(("astro.kronox_auto_analyze", {}))
            elif re.search(r"\b(?:audita\w*|compara\w*|evalua\w*)\b.*\bautoencoder\b.*\bpca\b", q):
                plan.append(("astro.kronox_benchmark", {}))
            elif re.search(r"\b(?:cambia\w*|pasa\w*|pon\w*|muestra\w*)\b.*\b(?:relevamiento|survey|capa\s+base|banda)\b.*\b(2mass|allwise|wise|dss2|optico|spherex)\b", q):
                m_sv = re.search(r"\b(2mass|allwise|wise|dss2|optico|spherex)\b", q)
                sv_map = {"2mass": "P/2MASS/color", "allwise": "P/allWISE/color", "wise": "P/allWISE/color", "dss2": "P/DSS2/color", "optico": "P/DSS2/color", "spherex": "P/SPHEREx/color"}
                plan.append(("astro.aladin_control", {"command": "survey", "survey": sv_map[m_sv.group(1)]}))
            elif re.search(r"\b(?:marca\w*|fija\w*)\s+(?:el\s+|al\s+|ese\s+)?candidato(?:\s+(\d+))?\b", q):
                mc = re.search(r"candidato\s+(\d+)", q)
                plan.append(("astro.mark_candidate", {"index": int(mc.group(1)) if mc else 1}))
            elif re.search(r"\b(?:volve|vuelve|restaura\w*)\s+a\s+la\s+seleccion\s+anterior\b", q):
                plan.append(("astro.restore_selection", {}))
            # Medición de flujo, espectro y exportación atados al dataset/ROI activo (rechaza DSS2 sin datos calibrados)
            elif re.search(r"\b(?:medi\w*|mide|calcula\w*)\s+(?:el\s+)?flujo(?:\s+(?:aca|aqui|en\s+esta\s+apertura|en\s+esta\s+fuente))?\b", q):
                plan.append(("astro.measure_flux", {}))
            elif re.search(r"\b(?:mostra\w*|muestra\w*|extrae\w*|saca\w*)\s+(?:su\s+|el\s+)?espectro(?:\s+(?:aca|aqui))?\b", q) and not re.search(r"\b(?:jwst|webb|nirspec|pilares)\b", q):
                plan.append(("astro.extract_spectrum", {}))
            elif re.search(r"\b(?:exporta\w*|descarga\w*|genera\w*)\s+(?:el\s+)?(?:informe|reporte)(?:\s+cientifico)?(?:\s+en\s+(json|csv|markdown|md))?\b", q):
                mf = re.search(r"\b(json|csv|markdown|md)\b", q)
                fmt = "md" if (not mf or mf.group(1) == "markdown") else mf.group(1)
                plan.append(("astro.export_report", {"format": fmt}))
            # Comandos directos de mesa científica Kronox / E1 / E2 / Fotometría / Espectros por voz
            elif re.search(r"\b(?:cambia|ajusta|pon|fija)\w*\s+(?:el\s+)?umbral(?:\s+e1)?\s+(?:a|en)\s+(0[.,]\d+|1(?:[.,]0)?)\b", q):
                m_thr = re.search(r"\b(?:cambia|ajusta|pon|fija)\w*\s+(?:el\s+)?umbral(?:\s+e1)?\s+(?:a|en)\s+(0[.,]\d+|1(?:[.,]0)?)\b", q)
                plan.append(("astro.kronox_e1", {"threshold": float(m_thr.group(1).replace(",", "."))}))
            elif re.search(r"\b(?:cambia|ajusta|pon|fija)\w*\s+(?:la\s+)?opacidad(?:\s+e1)?\s+(?:a|en)\s+(0[.,]\d+|1(?:[.,]0)?)\b", q):
                m_op = re.search(r"\b(?:cambia|ajusta|pon|fija)\w*\s+(?:la\s+)?opacidad(?:\s+e1)?\s+(?:a|en)\s+(0[.,]\d+|1(?:[.,]0)?)\b", q)
                plan.append(("astro.kronox_e1", {"opacity": float(m_op.group(1).replace(",", "."))}))
            elif re.search(r"\b(?:que\s+cambio\s+entre\s+estas\s+fechas|cambios?\s+entre\s+(?:estas\s+)?(?:fechas|epocas)|analisis\s+temporal\s+e2|modo\s+e2)\b", q):
                plan.append(("astro.kronox_e2", {}))
            elif re.search(r"\b(?:compara\w*\s+(?:estas\s+dos\s+aperturas|aperturas|la\s+con\s+esta\s+otra\s+apertura)|comparala\s+con\s+esta\s+otra\s+apertura|extrae\w*\s+sus\s+espectros)\b", q):
                plan.append(("astro.kronox_compare", {}))
            elif re.search(r"\b(?:marca\w*\s+esta\s+estrella|detecta\w*\s+fuentes)\b", q):
                plan.append(("astro.kronox_sources", {}))
            elif re.search(r"\b(?:abri|abre|mostrame|muestrame)\s+(?:la\s+mesa\s+)?(?:kronox|cubo\s+spherex|visor\s+kronox)\b", q):
                plan.append(("astro.kronox_open", {}))
            # Conmutación rápida de filtro/instrumento y zoom por voz sobre la observación activa
            elif re.search(r"\b(?:abri|abre|cambia|pasa|muestra|mostra)\w*\s+(?:el\s+|al\s+)?(?:otro\s+filtro|siguiente\s+filtro)\b", q):
                plan.append(("astro.switch_observation_filter", {}))
            elif re.search(r"\b(?:cambia|pasa|abri|abre|muestra|mostra)\w*\s+(?:a\s+|al\s+|con\s+)?(?:el\s+filtro\s+)?(f\d{3,4}[wmn]|miri|nircam|niriss)\b", q) and not re.search(r"\b(?:pilares|m16|carina|nebulosa|galaxia|estrella|ngc|ic\s*\d)\b", q):
                m_sw = re.search(r"\b(f\d{3,4}[wmn]|miri|nircam|niriss)\b", q)
                tok = m_sw.group(1).upper()
                if tok.startswith("F"):
                    plan.append(("astro.switch_observation_filter", {"filter": tok}))
                else:
                    plan.append(("astro.switch_observation_filter", {"instrument": tok}))
            elif re.search(r"\b(?:acercate|acerca|enfoca|zoom)\b.*?\b(pilar\s+(?:central|izquierdo|derecho)|central\s+pillar)\b", q):
                mf = re.search(r"\b(pilar\s+(?:central|izquierdo|derecho)|central\s+pillar)\b", q)
                plan.append(("astro.zoom_feature", {"feature": mf.group(1)}))
            elif re.search(r"\b(?:james\s+webb|jwst|mast|nircam|miri|nirspec|niriss|phangs[- ]?jwst|ceers|jades)\b", q):
                # Detectar instrumento, filtro, tipo de producto (espectro vs imagen) y HLSP
                instr_m = re.search(r"\b(nircam|miri|nirspec|niriss)\b", q)
                filt_m = re.search(r"\b(f\d{3,4}[wmn])\b", q)
                hlsp_m = re.search(r"\b(phangs[- ]?jwst|ceers|jades)\b", q)
                want_spec = bool(re.search(r"\b(?:espectro|espectros|spectrum|spectra|nirspec)\b", q))
                mission = "JWST"
                if re.search(r"\b(?:hubble|hst)\b", q) and not re.search(r"\b(?:webb|jwst)\b", q):
                    mission = "HST"
                # Extraer objeto o coordenadas limpiando verbos y frases de telescopio
                obj_clean = q
                obj_clean = re.sub(r"\b(?:tal\s+como\s+(?:los|las|lo|la)\s+observo|como\s+(?:los|las|lo|la)\s+observo|observad[oa]s?\s+por|capturad[oa]s?\s+por|vist[oa]s?\s+por)\s+(?:el\s+)?(?:telescopio\s+)?(?:espacial\s+)?(?:james\s+webb|jwst|hubble|hst)\b", "", obj_clean)
                obj_clean = re.sub(r"\b(?:con|por|de|del|en|usando)\s+(?:el\s+)?(?:telescopio\s+)?(?:espacial\s+)?(?:james\s+webb|jwst|mast|nircam|miri|nirspec|niriss|hubble|hst)\b", "", obj_clean)
                obj_clean = re.sub(r"\b(?:james\s+webb|jwst|mast|nircam|miri|nirspec|niriss|phangs[- ]?jwst|ceers|jades)\b", "", obj_clean)
                obj_clean = re.sub(r"\b(?:mostrame|muestrame|mostrar|muestra|busca|buscar|abre|abri|abrir|consulta|consultar|ver|ensename|quiero\s+ver|traeme)\b", "", obj_clean)
                obj_clean = re.sub(r"\b(?:las?\s+|los?\s+)?(?:observaciones|imagenes|fotos|datos|espectros|espectro|productos|coordenadas|del\s+telescopio|telescopio|filtro\s+f\d{3,4}[wmn]|f\d{3,4}[wmn])\b", "", obj_clean)
                obj_clean = re.sub(r"^\s*(?:de|del|de\s+la|de\s+los|de\s+las|la|el|los|las|en|sobre|para)\s+", "", obj_clean).strip(" ,.;:¿?¡!")
                obj_clean = re.sub(r"\s+", " ", obj_clean).strip()
                # Si quedan coordenadas explícitas en la frase original, priorizarlas limpiamente
                m_c = re.search(r"([+-]?\d+(?:\.\d+)?)\s*[,;\s]+\s*([+-]?\d+(?:\.\d+)?)", q)
                if m_c and not re.search(r"\b(?:m\s*\d+|ngc\s*\d+|ic\s*\d+|smacs\s*\d+|30\s+dor)\b", q):
                    obj_clean = f"{m_c.group(1)} {m_c.group(2)}"
                mast_args: dict[str, Any] = {
                    "object_name": obj_clean or "Pilares de la Creación",
                    "mission": mission,
                    "product_type": "spectrum" if want_spec else "image",
                }
                if instr_m:
                    mast_args["instrument"] = instr_m.group(1).upper()
                if filt_m:
                    mast_args["filters"] = filt_m.group(1).upper()
                if hlsp_m:
                    mast_args["hlsp"] = hlsp_m.group(1).upper().replace(" ", "-")
                plan.append(("astro.query_mast", mast_args))
            elif re.search(r"\b(?:superpon|superponer|muestra(?:me)?|mostra(?:me)?|consulta(?:r)?|busca(?:r)?)\s+(?:las\s+)?(?:fuentes|estrellas|datos)?\s*(?:de\s+)?gaia\b", q):
                m_obj = re.search(r"\b(?:en|de|sobre|alrededor\s+de|cerca\s+de)\s+(.+)$", q)
                plan.append(("astro.query_gaia", {"object_name": m_obj.group(1).strip() if m_obj else "IC 1805"}))
            elif re.search(r"\b(?:observaciones|datos|imagenes|recortes|busca|mostrame|muestrame|abre|abri)\b.*\b(spherex|irsa|2mass|allwise|wise)\b|\b(spherex|irsa)\b", q):
                col_m = re.search(r"\b(spherex|irsa|2mass|allwise|wise)\b", q).group(1)
                col_map = {"spherex": "spherex_qr3", "irsa": "spherex_qr3", "2mass": "2mass", "allwise": "allwise", "wise": "allwise"}
                obj_q = re.sub(r"\b(?:busca|buscar|mostrame|muestrame|abre|abri|consulta|observaciones|datos|imagenes|recortes|de|del|en|sobre|para|con)\b", " ", q)
                obj_q = re.sub(r"\b(?:spherex|irsa|2mass|allwise|wise|dr1|qr3|qr2)\b", " ", obj_q)
                obj_q = re.sub(r"\s+", " ", obj_q).strip(" ,.;:¿?¡!")
                plan.append(("astro.query_irsa", {"object_name": obj_q or "IC 1805", "collection": col_map[col_m]}))
            elif re.search(r"\bexoplaneta[s]?\b", q) or re.search(r"\btrappist[-\s]?1\b", q):
                m_exo = re.search(r"(?:exoplaneta[s]?\s+(?:de|del|en|sistema)?\s*|sistema\s+)(.+)$", q)
                target_exo = (m_exo.group(1).strip() if m_exo else ("TRAPPIST-1" if "trappist" in q else q))
                target_exo = re.sub(r"^(?:la\s+estrella|el\s+sistema)\s+", "", target_exo).strip()
                plan.append(("astro.query_exoplanets", {"query": target_exo}))
            elif re.search(r"\b(?:horizons|efemerides|vectores\s+de\s+estado)\b", q):
                m_body = re.search(r"\b(sol|mercurio|venus|tierra|luna|marte|jupiter|saturno|urano|neptuno|pluton|mars|earth|jupiter|saturn|mercury|venus|moon)\b", q)
                plan.append(("astro.query_horizons", {"body": m_body.group(1) if m_body else "Marte"}))
            elif re.search(r"\b(?:centra(?:r)?\s+(?:la\s+vista|el\s+mapa|aladin)|muestrame\s+en\s+aladin|mostrame\s+en\s+aladin|abre\s+aladin|abri\s+aladin)\b", q):
                m_t = re.search(r"\b(?:en|sobre)\s+(?:la\s+|el\s+)?(.+)$", q)
                plan.append(("astro.aladin_control", {"command": "goto", "target": m_t.group(1).strip() if m_t else "IC 1805"}))
            elif re.search(r"\bcambia(?:r)?\s+(?:el\s+atlas\s+|la\s+vista\s+)?(?:al|a)\s+(infrarrojo|optico|2mass|wise|allwise|dss)\b", q):
                sv = re.search(r"(infrarrojo|optico|2mass|wise|allwise|dss)", q).group(1)
                sv_map = {"infrarrojo": "P/allWISE/color", "wise": "P/allWISE/color", "allwise": "P/allWISE/color", "2mass": "P/2MASS/color", "optico": "P/DSS2/color", "dss": "P/DSS2/color"}
                plan.append(("astro.aladin_control", {"command": "survey", "survey": sv_map[sv]}))
            elif re.search(r"\b(?:reduce|ajusta|cambia)\s+(?:el\s+)?campo\s+de\s+vision\s+a\s+(\d+(?:[.,]\d+)?)\s*(minutos?\s+de\s+arco|arcmin|grados?|deg)\b", q):
                mf = re.search(r"(\d+(?:[.,]\d+)?)\s*(minutos?\s+de\s+arco|arcmin|grados?|deg)", q)
                val = float(mf.group(1).replace(",", "."))
                fov_deg = val / 60.0 if ("min" in mf.group(2) or "arcmin" in mf.group(2)) else val
                plan.append(("astro.aladin_control", {"command": "fov", "fov_deg": fov_deg}))
            elif re.search(r"\b(?:busca(?:r)?|resuelve|investiga(?:r)?|muestrame|mostrame|localiza(?:r)?)\s+(?:la\s+|el\s+|los\s+)?(pilares\s+de\s+la\s+creacion|nebulosa\s+[\w\s]+|estrella\s+de\s+[\w\s]+|galaxia\s+[\w\s]+|ic\s*\d+|ngc\s*\d+|m\s*\d{1,3}|sgr\s*a\*?|proxima\s+centauri)\b", q):
                m_o = re.search(r"(pilares\s+de\s+la\s+creacion|nebulosa\s+[\w\s]+|estrella\s+de\s+[\w\s]+|galaxia\s+[\w\s]+|ic\s*\d+|ngc\s*\d+|m\s*\d{1,3}|sgr\s*a\*?|proxima\s+centauri)", q)
                if m_o:
                    plan.append(("astro.resolve_object", {"query": m_o.group(1).strip(), "open_aladin": True}))

        # 8c. Búsqueda web segura y apertura controlada de URL pública (Parte VII)
        if not plan:
            m_url = re.search(r"(https?://[^\s]+)", text.strip(), re.I)
            if m_url and re.search(r"\b(?:abre|abrir|inspecciona|carga|muestra|visita|lee)\b", q):
                plan.append(("web.open_page", {"url": m_url.group(1).rstrip(".,;)")}))
            elif re.search(r"\b(?:busca(?:r)?\s+en\s+(?:internet|la\s+web|google)|busca(?:r)?\s+donde\s+comprar|busca(?:r)?\s+precios\s+de|busca(?:r)?\s+articulos\s+(?:recientes\s+)?sobre|investiga(?:r)?\s+en\s+internet)\b", q):
                clean_wq = re.sub(
                    r"^(?:busca(?:r)?\s+en\s+(?:internet|la\s+web|google)|investiga(?:r)?\s+en\s+internet)\s*(?:sobre|acerca\s+de)?\s*",
                    "",
                    re.sub(r"^(?:hola\s+)?seraph\s*[,.:;!¡¿?]*\s*", "", text.strip(), flags=re.I),
                    flags=re.I,
                ).strip()
                plan.append(("web.search", {"query": clean_wq or text.strip()}))

        # 9. Autoconfiguración visual compuesta (Secciones 23-24 — determinista y en vivo sin reconstruir WebGL)
        color_pat = r"(rojo|azul|verde|dorado|oro|violeta|morado|purpura|cian|turquesa|blanco|naranja|rosa|magenta|amarillo|original|predeterminado|#[0-9a-f]{6})"
        m_rc = re.search(rf"\b(?:cambia|pon|pinta|haz)\s+(?:tus\s+|los\s+)?anillos\s+(?:a\s+|de\s+)?(?:color\s+)?{color_pat}\b", q)
        if m_rc:
            plan.append(("appearance.set_ring_color", {"color": m_rc.group(1)}))
        m_ec = re.search(rf"\b(?:ojo|iris)\s+(?:sea\s+|a\s+|de\s+|en\s+)?(?:color\s+)?{color_pat}\b", q)
        if m_ec:
            plan.append(("appearance.set_eye_color", {"color": m_ec.group(1)}))
        m_rcount = re.search(r"\b(?:pon|cambia|ajusta|usa|reduce(?:\s+tu\s+estructura)?\s+a|aumenta\s+a)\s+(?:a\s+)?(3|4|5|6|7|8|9|tres|cuatro|cinco|seis|siete|ocho|nueve)\s+anillos\b", q)
        if m_rcount:
            w2n = {"tres": 3, "cuatro": 4, "cinco": 5, "seis": 6, "siete": 7, "ocho": 8, "nueve": 9}
            raw_n = m_rcount.group(1)
            plan.append(("appearance.set_ring_count", {"count": w2n.get(raw_n, int(raw_n) if raw_n.isdigit() else 9)}))
        if re.search(r"\b(?:cambia|pon)\s+(?:el\s+)?fondo\s+(?:por|a)\s+(?:uno\s+)?(oscuro|negro|celestial|estelar|minimalista|obsidiana)\b", q):
            bg_m = re.search(r"(oscuro|negro|celestial|estelar|minimalista|obsidiana)", q).group(1)
            bg_map = {"oscuro": "dark", "negro": "obsidian", "obsidiana": "obsidian", "celestial": "celestial", "estelar": "celestial", "minimalista": "minimal"}
            plan.append(("appearance.set_background", {"background": bg_map[bg_m]}))
        if re.search(r"\bestetica\s+(?:mas\s+)?minimalista\b", q):
            plan.append(("appearance.set_background", {"background": "minimal"}))
            plan.append(("appearance.set_ring_count", {"count": 5}))
            plan.append(("appearance.set_glow", {"glow": 0.65}))
        if re.search(r"\b(?:recupera|restaura|vuelve\s+a)\s+(?:tu\s+)?apariencia\s+(?:original|anterior|predeterminada)\b", q):
            plan.append(("appearance.reset", {}))
        if re.search(r"\b(?:se|ponte|hazte)\s+(?:un\s+poco\s+)?mas\s+expresiv[oa]\b", q):
            plan.append(("appearance.set_expressive_intensity", {"intensity": 1.45}))
        elif re.search(r"\b(?:se|ponte|hazte)\s+(?:un\s+poco\s+)?menos\s+expresiv[oa]|movimientos?\s+mas\s+sutiles\b", q):
            plan.append(("appearance.set_expressive_intensity", {"intensity": 0.55}))
            plan.append(("appearance.set_dynamism", {"dynamism": 0.6}))
        if re.search(r"\bparpadea\s+menos\b", q):
            plan.append(("appearance.set_blink_rate", {"rate": 0.5}))
        elif re.search(r"\bparpadea\s+mas\b", q):
            plan.append(("appearance.set_blink_rate", {"rate": 1.55}))
        if re.search(r"\b(?:mas|mayor)\s+dinamismo\b", q):
            plan.append(("appearance.set_dynamism", {"dynamism": 1.5}))
        elif re.search(r"\b(?:menos|menor)\s+dinamismo\b", q):
            plan.append(("appearance.set_dynamism", {"dynamism": 0.55}))
        m_save_ap = re.search(r"\bguarda\s+(?:esta\s+)?(?:apariencia|configuracion\s+visual)\s+como\s+([a-z0-9_\s]{2,32})$", q)
        if m_save_ap:
            plan.append(("appearance.save_preset", {"name": m_save_ap.group(1).strip()}))
        m_load_ap = re.search(r"\b(?:carga|usa|recupera)\s+(?:la\s+)?(?:apariencia|preset)\s+([a-z0-9_\s]{2,32})$", q)
        if m_load_ap and m_load_ap.group(1).strip() not in {"original", "anterior", "predeterminada"}:
            plan.append(("appearance.load_preset", {"name": m_load_ap.group(1).strip()}))

        # 10. Personalidad y tratamiento por voz (Sección 12)
        if re.search(r"\b(?:llamame|dime|tratame\s+de|dime\s+siempre)\s+jefe\b", q):
            plan.append(("personality.update", {"address_style": "jefe"}))
        elif re.search(r"\b(?:llamame|dime|tratame\s+de)\s+senor\s+juan\b", q):
            plan.append(("personality.update", {"address_style": "senor_juan"}))
        elif re.search(r"\b(?:llamame|dime)\s+parce\b", q):
            plan.append(("personality.update", {"address_style": "parce"}))
        elif re.search(r"\b(?:llamame|dime)\s+juan\b", q):
            plan.append(("personality.update", {"address_style": "juan"}))
        if re.search(r"\b(?:se|habla)\s+(?:un\s+poco\s+)?menos\s+formal\b", q):
            plan.append(("personality.update", {"formality": 0.2}))
        elif re.search(r"\b(?:se|habla)\s+(?:un\s+poco\s+)?mas\s+formal\b", q):
            plan.append(("personality.update", {"formality": 0.8}))
        if re.search(r"\b(?:reduce|baja|quita)\s+(?:tu\s+)?(?:sarcasmo|humor)\b", q):
            plan.append(("personality.update", {"humor": 0.15}))
        if re.search(r"\bse\s+mas\s+directo\b", q):
            plan.append(("personality.update", {"brevity": 0.85}))
        if re.search(r"\b(?:mas\s+espontaneo|quiero\s+que\s+seas\s+mas\s+espontaneo)\b", q):
            plan.append(("personality.update", {"spontaneity": 0.85}))
        if re.search(r"\b(?:mayor\s+rigor|mas\s+riguroso|mayor\s+profundidad)\b", q):
            plan.append(("personality.update", {"pedagogical_depth": 0.95}))

        # 11. Navegación integral por lenguaje natural (Sección 17)
        if re.search(r"\b(?:abre(?:\s+el)?|ve\s+al|muestrame(?:\s+el)?|ir\s+al)\s+laboratorio\b", q):
            plan.append(("interface.navigate", {"target": "lab"}))
        elif re.search(r"\b(?:muestrame|abre)\s+la\s+ultima\s+simulacion\b", q):
            plan.append(("simulation.open", {}))
        elif re.search(r"\b(?:regresa|vuelve|ve)\s+a\s+(?:tu\s+interfaz\s+principal|inicio|el\s+inicio|modo\s+entidad)\b", q):
            plan.append(("interface.set_mode", {"mode": "entity"}))
        elif re.search(r"\b(?:abre|muestrame)\s+(?:las\s+)?tarjetas\b", q):
            plan.append(("interface.set_mode", {"mode": "pedagogy"}))
        elif re.search(
            r"\b(?:que\s+ves(?:\s+ahora|\s+aqui|\s+frente\s+a\s+ti)?|que\s+estas\s+viendo|que\s+tengo(?:\s+en\s+la\s+mano|\s+aqui|\s+puesto)?|"
            r"que\s+hay\s+(?:aqui|frente\s+a\s+la\s+camara|alrededor)|describe\s+lo\s+que\s+ves|mira\s+esto|observa\s+esto|que\s+cambio\s+en\s+la\s+camara)\b",
            q,
        ):
            plan.append(("camera.capture", {"question": text.strip()}))
        elif re.search(r"\b(?:muestrame\s+lo\s+que\s+estas\s+viendo|abre\s+la\s+camara)\b", q):
            plan.append(("camera.capture", {"question": "¿Qué ves ahora?"}))
        elif re.search(r"\b(?:muestrame|abre)\s+(?:tus\s+|los\s+)?ajustes\b", q):
            plan.append(("interface.navigate", {"target": "settings"}))
        elif re.search(r"\b(?:abre|muestrame)\s+(?:la\s+memoria|el\s+historial)\b", q):
            plan.append(("interface.set_mode", {"mode": "memory"}))
        elif re.search(r"\b(?:repite|repiteme)\s+(?:el\s+)?ultimo\s+paso\b", q):
            plan.append(("card.repeat_explanation", {}))
        elif re.search(r"\b(?:amplia|agranda)\s+(?:esa|la)\s+ecuacion\b", q):
            plan.append(("interface.expand_equation", {}))
        elif re.search(r"\bdesactiva\s+(?:el\s+)?modo\s+cientifico\b", q):
            plan.append(("system.set_ai_mode", {"mode": "auto"}))

        return plan if plan else None

    def may_need_tools(self, text: str) -> bool:
        """Indica si una consulta podría requerir Gemini Function Calling (descubrimiento selectivo)."""
        return bool(self.families_for_query(text))


tool_registry = ToolRegistry()
