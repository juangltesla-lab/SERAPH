"""SERAPH GeoGebra 3D Bridge — Prueba de concepto e integración real vía GeoGebra Apps API (Sección 6).

Referencias oficiales:
- https://geogebra.github.io/docs/reference/en/GeoGebra_Apps_Embedding/
- https://geogebra.github.io/docs/reference/en/GeoGebra_Apps_API/
- https://www.geogebra.org/license

Licencia y alcance:
- GeoGebra ofrece uso gratuito para fines educativos y no comerciales; el uso comercial
  o redistribución comercial requiere licencia comercial oficial de GeoGebra GmbH.
- Se emplea como complemento geométrico interactivo (`appName="3d"`, `ggbApplet.evalCommand`),
  sin sustituir los solvers numéricos de NumPy/SciPy/SymPy para simulaciones físicas avanzadas.
"""
from __future__ import annotations

import re
import uuid
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any


GEOGEBRA_LICENSE_NOTE = (
    "GeoGebra Apps API (deployggb.js · appName='3d'): uso gratuito con fines educativos/no comerciales "
    "según https://www.geogebra.org/license; distribución comercial sujeta a licencia comercial de GeoGebra GmbH."
)

# Validación de comandos GeoGebra: bloquea inyección HTML/JS o caracteres de control
_FORBIDDEN_GGB_RE = re.compile(r"(?:<script|javascript:|eval\s*\(|window\.|document\.|fetch\s*\(|import\s*\()", re.I)


def validate_geogebra_commands(commands: list[str]) -> list[str]:
    clean: list[str] = []
    for raw in commands:
        cmd = str(raw or "").strip()
        if not cmd:
            continue
        if len(cmd) > 360:
            raise ValueError(f"Comando GeoGebra demasiado largo (>360 caracteres): '{cmd[:40]}...'")
        if _FORBIDDEN_GGB_RE.search(cmd) or any(ord(ch) < 32 and ch not in "\t" for ch in cmd):
            raise ValueError(f"Comando GeoGebra rechazado por seguridad: '{cmd[:60]}'")
        clean.append(cmd)
    if not clean:
        raise ValueError("Se requiere al menos un comando válido para GeoGebra 3D.")
    return clean


@dataclass
class GeoGebraBridgeState:
    last_request_id: str = ""
    command_history: list[dict[str, Any]] = field(default_factory=list)
    last_objects: list[dict[str, Any]] = field(default_factory=list)
    last_inspection_at: str = ""

    def queue_commands(self, commands: list[str], *, reset_first: bool = False, title: str = "") -> dict[str, Any]:
        validated = validate_geogebra_commands(commands)
        req_id = f"ggb-{uuid.uuid4().hex[:8]}"
        self.last_request_id = req_id
        entry = {
            "request_id": req_id,
            "title": title or "Construcción GeoGebra 3D",
            "commands": validated,
            "reset_first": bool(reset_first),
            "created_at": datetime.now(timezone.utc).isoformat(),
        }
        self.command_history.append(entry)
        if len(self.command_history) > 30:
            self.command_history.pop(0)
        return entry

    def record_inspection(self, *, request_id: str = "", objects: list[dict[str, Any]] | None = None) -> dict[str, Any]:
        self.last_objects = list(objects or [])
        self.last_inspection_at = datetime.now(timezone.utc).isoformat()
        return {
            "request_id": request_id or self.last_request_id,
            "object_count": len(self.last_objects),
            "objects": self.last_objects,
            "inspected_at": self.last_inspection_at,
        }

    def status(self) -> dict[str, Any]:
        return {
            "engine": "geogebra_3d",
            "applet_url": "/geogebra-3d",
            "api_script": "https://www.geogebra.org/apps/deployggb.js",
            "app_name": "3d",
            "requires_network_for_cdn": True,
            "license_note": GEOGEBRA_LICENSE_NOTE,
            "queued_batches": len(self.command_history),
            "last_request_id": self.last_request_id,
            "inspected_objects": self.last_objects,
            "last_inspection_at": self.last_inspection_at,
        }


geogebra_bridge = GeoGebraBridgeState()
