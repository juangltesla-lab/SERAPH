"""Arquitectura cognitiva de 9 capas de SERAPH DROID."""
from .commands import parse_voice_command
from .llm_adapter import cognitive_router
from .orchestrator import CognitiveOrchestrator
from .schema import (
    RING_IDENTITIES,
    CardVisual,
    DefinitionItem,
    EquationItem,
    StructuredResponse,
    ValidationReport,
    VisualState,
)
from .pedagogy import detect_language
from .simulations import catalog_simulations, create_simulation, infer_simulation_kind
from .validation import audit_llm_response, check_dimensional_equation, solve_scientific_query
from .verbal import (
    has_forbidden_speech_artifacts,
    latex_to_natural_spanish,
    reformulate_speech_segment,
    validate_speech_text,
)
from .visual_state import build_visual_state, ring_catalog
from .viz_engine import (
    compile_visualization_spec,
    compose_simulation_with_llm,
    infer_dynamic_viz_from_question,
    is_conversational_modifier,
    update_dynamic_simulation,
)

__all__ = [
    "RING_IDENTITIES",
    "CardVisual",
    "CognitiveOrchestrator",
    "DefinitionItem",
    "EquationItem",
    "StructuredResponse",
    "ValidationReport",
    "VisualState",
    "audit_llm_response",
    "build_visual_state",
    "catalog_simulations",
    "check_dimensional_equation",
    "cognitive_router",
    "compile_visualization_spec",
    "compose_simulation_with_llm",
    "create_simulation",
    "detect_language",
    "has_forbidden_speech_artifacts",
    "infer_dynamic_viz_from_question",
    "infer_simulation_kind",
    "is_conversational_modifier",
    "latex_to_natural_spanish",
    "parse_voice_command",
    "reformulate_speech_segment",
    "ring_catalog",
    "solve_scientific_query",
    "update_dynamic_simulation",
    "validate_speech_text",
]
