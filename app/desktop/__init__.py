"""SERAPH Desktop, Runtime persistente y Workspace integrado (Sección 18)."""

from .runtime import SeraphRuntimeSupervisor
from .workspace import WorkspaceLayoutManager, compute_split_bounds

__all__ = [
    "SeraphRuntimeSupervisor",
    "WorkspaceLayoutManager",
    "compute_split_bounds",
]
