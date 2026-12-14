"""SERAPH Neural Archive Engine — Motor documental, grafo semántico y recuperación híbrida.

Módulo completamente desacoplado del núcleo conversacional/científico y sin dependencias
de Windows. Mantiene los archivos Markdown/YAML/Canvas/Bases de la bóveda de Obsidian
como única fuente canónica de verdad; todos los índices y vectores son derivados y
reconstruibles localmente.
"""
from __future__ import annotations

from .engine import NeuralArchiveEngine, get_neural_archive_engine
from .schema import (
    DOMAIN_COLORS,
    ENTITY_TYPES,
    EPISTEMIC_STATUSES,
    MILESTONE_STATUSES,
    RELATION_TYPES,
)
from .vault_io import (
    DestructiveConfirmationRequired,
    PathSecurityError,
    StaleNoteRevisionError,
)

__all__ = [
    "DOMAIN_COLORS",
    "DestructiveConfirmationRequired",
    "ENTITY_TYPES",
    "EPISTEMIC_STATUSES",
    "MILESTONE_STATUSES",
    "NeuralArchiveEngine",
    "PathSecurityError",
    "RELATION_TYPES",
    "StaleNoteRevisionError",
    "get_neural_archive_engine",
]
