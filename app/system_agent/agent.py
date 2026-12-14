"""SERAPH System Agent — Orquestador coordinado entre el SO Windows, Digital Env Map, Resource Governor y Neural Archive (Secciones 28–32)."""
from __future__ import annotations

import threading
from pathlib import Path
from typing import TYPE_CHECKING, Any

from .apps import WindowsAppManager
from .env_map import DigitalEnvironmentMap
from .files import AuthorizedFileManager
from .permissions import AuthorityLevel, PermissionManager
from .resource_governor import ResourceGovernor

if TYPE_CHECKING:
    from app.neural_archive.engine import NeuralArchiveEngine


class SeraphSystemAgent:
    """Coordinador desacoplado del modelo conversacional que ejecuta flujos verificables bajo permisos explícitos."""

    def __init__(
        self,
        *,
        archive_engine: NeuralArchiveEngine | None = None,
        state_dir: Path | None = None,
        initial_roots: list[Path | str] | None = None,
    ):
        self.archive_engine = archive_engine
        self.permissions = PermissionManager(state_dir=state_dir, initial_roots=initial_roots)
        self.files = AuthorizedFileManager(self.permissions)
        self.apps = WindowsAppManager(self.permissions, files=self.files)
        self.env_map = DigitalEnvironmentMap(self.permissions, self.files, self.apps, archive_engine=archive_engine)
        self.governor = ResourceGovernor(self.permissions, archive_engine=archive_engine)

    def attach_archive_engine(self, engine: NeuralArchiveEngine) -> None:
        self.archive_engine = engine
        self.env_map.archive_engine = engine
        self.governor.archive_engine = engine

    def coordinate_scientific_task(
        self,
        objective: str,
        *,
        query: str = "",
        run_script: str | None = None,
        record_project: str | None = None,
        explicit_approval: bool = False,
        origin: str = "user",
    ) -> dict[str, Any]:
        """Flujo completo Sección 32: objetivo -> Neural Archive -> mapa digital -> permisos -> ejecución -> registro."""
        trace: list[dict[str, Any]] = []
        q = str(query or objective).strip()

        # 1. Validar permiso base de observación y barrera anti-inyección de origen
        self.permissions.authorize("system.coordinate_task", AuthorityLevel.L1_OBSERVE, origin=origin, target=q, mutating=False)
        trace.append({"step": "permission_observe", "ok": True, "origin": origin})

        # 2. Consultar Neural Archive y Digital Environment Map
        archive_hits: list[dict[str, Any]] = []
        if self.archive_engine is not None:
            s_res = self.archive_engine.search(q, limit=6, emit_events=False)
            archive_hits = s_res.get("results") or []
        trace.append({"step": "archive_query", "hits": len(archive_hits)})

        fs_hits = self.files.search_files(q, limit=15, origin=origin).get("files") or []
        trace.append({"step": "filesystem_search", "hits": len(fs_hits)})

        # 3. Ejecución autorizada de script científico si fue solicitada explícitamente
        exec_res: dict[str, Any] | None = None
        if run_script:
            exec_res = self.apps.run_authorized_python_script(
                run_script,
                explicit_approval=explicit_approval,
                origin=origin,
            )
            trace.append({"step": "script_execution", "ok": exec_res["ok"], "returncode": exec_res["returncode"]})

            # 4. Registrar resultado real verificable en Neural Archive si se especificó proyecto
            if record_project and self.archive_engine is not None and exec_res["ok"]:
                note_out = self.archive_engine.create_note(
                    {
                        "title": f"Ejecución verificada: {Path(run_script).name}",
                        "type": "experiment",
                        "domain": "computing",
                        "project": record_project,
                        "status": "completed",
                        "epistemic_status": "experimental-result",
                        "body": (
                            f"# Ejecución verificada: {Path(run_script).name}\n\n"
                            f"- **Script:** `{exec_res['script']}`\n"
                            f"- **Código de salida:** `{exec_res['returncode']}`\n"
                            f"- **Duración:** `{exec_res['elapsed_ms']} ms`\n\n"
                            f"## Salida verificada\n\n```text\n{exec_res['stdout'][:2500]}\n```\n"
                        ),
                    },
                    actor="seraph-system-agent",
                )
                trace.append({"step": "archive_update", "ok": True, "note_id": note_out["note_id"]})

        return {
            "ok": True,
            "objective": objective,
            "query": q,
            "archive_hits": [{"note_id": h["note_id"], "title": h["title"], "rel_path": h["rel_path"]} for h in archive_hits],
            "file_hits": fs_hits,
            "execution": exec_res,
            "trace": trace,
        }


_AGENT_LOCK = threading.RLock()
_AGENT_SINGLETON: SeraphSystemAgent | None = None


def get_system_agent(*, archive_engine: NeuralArchiveEngine | None = None) -> SeraphSystemAgent:
    global _AGENT_SINGLETON
    with _AGENT_LOCK:
        if _AGENT_SINGLETON is None:
            _AGENT_SINGLETON = SeraphSystemAgent(archive_engine=archive_engine)
        elif archive_engine is not None and _AGENT_SINGLETON.archive_engine is None:
            _AGENT_SINGLETON.attach_archive_engine(archive_engine)
        return _AGENT_SINGLETON
