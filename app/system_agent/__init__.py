"""Capa de inteligencia del sistema operativo Windows para SERAPH Desktop (Secciones 28–32).

Aislamiento estricto:
- Este paquete pertenece exclusivamente al perfil `desktop` (Windows).
- No debe extender dependencias nativas de Windows al perfil `droid`.
"""
from __future__ import annotations

import os
import sys


def is_desktop_os_agent_enabled() -> bool:
    """Devuelve True solo cuando SERAPH opera en perfil Desktop (nunca en perfil Droid)."""
    profile = str(os.getenv("SERAPH_PROFILE", "desktop")).strip().lower()
    return profile != "droid"


def is_windows_host() -> bool:
    return sys.platform == "win32"
