"""Esquema estructurado de doble canal (visual + verbal) y estados cognitivos de SERAPH."""
from dataclasses import asdict, dataclass, field
from typing import Any

RING_IDENTITIES = (
    {"index": 1, "id": "percepcion", "label": "Percepción"},
    {"index": 2, "id": "memoria", "label": "Memoria"},
    {"index": 3, "id": "lenguaje", "label": "Lenguaje"},
    {"index": 4, "id": "razonamiento_logico", "label": "Razonamiento lógico"},
    {"index": 5, "id": "razonamiento_matematico", "label": "Razonamiento matemático"},
    {"index": 6, "id": "conocimiento_cientifico", "label": "Conocimiento científico"},
    {"index": 7, "id": "pedagogia", "label": "Pedagogía"},
    {"index": 8, "id": "personalidad", "label": "Personalidad"},
    {"index": 9, "id": "integracion_respuesta", "label": "Integración y respuesta"},
)


@dataclass
class EquationItem:
    latex: str
    spoken: str
    mathml: str = ""
    label: str = ""
    meaning: str = ""
    block: bool = True

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class DefinitionItem:
    symbol: str
    name: str
    meaning: str
    units: str = "adimensional"
    kind: str = "escalar"  # escalar | vector | tensor | operador | constante

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class ValidationReport:
    status: str = "unverified"  # verified | partially_verified | unverified | contradiction_detected | unconfirmed
    verified: bool = False
    method: str = "ninguno"
    dimensional_check: dict[str, Any] = field(default_factory=lambda: {"checked": False, "valid": None, "detail": ""})
    algebraic_check: dict[str, Any] = field(default_factory=lambda: {"checked": False, "valid": None, "detail": ""})
    hypotheses: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    contradictions: list[str] = field(default_factory=list)
    limitations: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class VisualState:
    state: str = "reposo"
    label: str = "Reposo"
    active_rings: list[int] = field(default_factory=list)
    ring_weights: list[float] = field(default_factory=lambda: [0.22] * 9)
    intensity: float = 0.35
    cognitive_layer: str = "reposo"

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class CardVisual:
    kind: str  # grafica | diagrama | simulacion
    title: str
    svg: str
    caption: str = ""

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class StructuredResponse:
    display_text: str
    speech_text: str
    equations: list[dict[str, Any]] = field(default_factory=list)
    definitions: list[dict[str, Any]] = field(default_factory=list)
    validation: dict[str, Any] = field(default_factory=lambda: ValidationReport().to_dict())
    visual_state: dict[str, Any] = field(default_factory=lambda: VisualState().to_dict())
    card_type: str = "general"  # demostracion | ecuaciones | definicion | grafica | diagrama | codigo | resumen | investigacion | general
    visuals: list[dict[str, Any]] = field(default_factory=list)
    steps: list[dict[str, Any]] = field(default_factory=list)
    pedagogy: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)
