"""SERAPH Resource Governor — Monitorización real, prioridades seguras, presupuestos y 6 perfiles (Sección 30).

Límites éticos y de estabilidad del sistema operativo:
- Jamás usa `REALTIME_PRIORITY_CLASS`.
- Jamás reserva memoria física indiscriminadamente ni deshabilita el archivo de paginación.
- Jamás termina procesos esenciales de Windows para liberar memoria.
- Solo descarga/ajusta componentes propios de SERAPH (p. ej. embeddings ONNX, caché GC, calidad gráfica de Ophanim)
  conservando siempre la disponibilidad del Runtime conversacional y documental.
"""
from __future__ import annotations

import gc
import json
import os
import shutil
import subprocess
import sys
import threading
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import TYPE_CHECKING, Any

import psutil

from .permissions import AuthorityLevel, PermissionDeniedError, PermissionManager

if TYPE_CHECKING:
    from app.neural_archive.engine import NeuralArchiveEngine

OPERATIONAL_PROFILES: dict[str, dict[str, Any]] = {
    "standby": {
        "label": "Standby",
        "description": "Runtime disponible, consumo mínimo y motores pesados descargados.",
        "ophanim_quality": "eco",
        "neural_embeddings_policy": "unloaded",
        "max_concurrent_simulations": 1,
        "ram_soft_budget_mb": 280,
        "bg_indexing_priority": "below_normal",
    },
    "academic": {
        "label": "Academic",
        "description": "Prioriza Neural Archive, documentos, matemáticas y herramientas de estudio.",
        "ophanim_quality": "balanced",
        "neural_embeddings_policy": "on_demand",
        "max_concurrent_simulations": 1,
        "ram_soft_budget_mb": 450,
        "bg_indexing_priority": "below_normal",
    },
    "research": {
        "label": "Research",
        "description": "Prioriza análisis científico, recuperación híbrida y simulaciones verificadas.",
        "ophanim_quality": "balanced",
        "neural_embeddings_policy": "enabled",
        "max_concurrent_simulations": 2,
        "ram_soft_budget_mb": 650,
        "bg_indexing_priority": "below_normal",
    },
    "engineering": {
        "label": "Engineering",
        "description": "Prioriza entornos de programación, modelado y desarrollo tecnológico.",
        "ophanim_quality": "balanced",
        "neural_embeddings_policy": "on_demand",
        "max_concurrent_simulations": 2,
        "ram_soft_budget_mb": 550,
        "bg_indexing_priority": "below_normal",
    },
    "performance": {
        "label": "Performance",
        "description": "Asigna recursos ampliados a una operación científica autorizada con márgenes de seguridad.",
        "ophanim_quality": "balanced",
        "neural_embeddings_policy": "enabled",
        "max_concurrent_simulations": 3,
        "ram_soft_budget_mb": 900,
        "bg_indexing_priority": "normal",
    },
    "cinematic": {
        "label": "Cinematic",
        "description": "Prioriza la calidad visual 3D de Ophanim cuando la memoria disponible lo permite.",
        "ophanim_quality": "cinematic",
        "neural_embeddings_policy": "on_demand",
        "max_concurrent_simulations": 1,
        "ram_soft_budget_mb": 700,
        "bg_indexing_priority": "below_normal",
    },
}

_SAFE_WIN_PRIORITIES: dict[str, int] = {
    "idle": psutil.IDLE_PRIORITY_CLASS if hasattr(psutil, "IDLE_PRIORITY_CLASS") else 0,
    "below_normal": psutil.BELOW_NORMAL_PRIORITY_CLASS if hasattr(psutil, "BELOW_NORMAL_PRIORITY_CLASS") else 0,
    "normal": psutil.NORMAL_PRIORITY_CLASS if hasattr(psutil, "NORMAL_PRIORITY_CLASS") else 0,
    "above_normal": psutil.ABOVE_NORMAL_PRIORITY_CLASS if hasattr(psutil, "ABOVE_NORMAL_PRIORITY_CLASS") else 0,
}


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def _win_hidden_subprocess_kwargs() -> dict[str, Any]:
    if sys.platform != "win32":
        return {}
    kwargs: dict[str, Any] = {
        "creationflags": getattr(subprocess, "CREATE_NO_WINDOW", 0x08000000),
    }
    si_cls = getattr(subprocess, "STARTUPINFO", None)
    if si_cls is not None:
        si = si_cls()
        si.dwFlags |= getattr(subprocess, "STARTF_USESHOWWINDOW", 0x00000001)
        si.wShowWindow = getattr(subprocess, "SW_HIDE", 0)
        kwargs["startupinfo"] = si
    return kwargs


def _probe_gpu_real() -> dict[str, Any]:
    """Consulta GPU real (NVIDIA SMI o Win32_VideoController) sin fabricar cifras si no hay telemetría."""
    nvidia_smi = shutil.which("nvidia-smi")
    if nvidia_smi:
        try:
            r = subprocess.run(
                [nvidia_smi, "--query-gpu=name,utilization.gpu,memory.used,memory.total,temperature.gpu,power.draw", "--format=csv,noheader,nounits"],
                capture_output=True,
                text=True,
                timeout=3.0,
                **_win_hidden_subprocess_kwargs(),
            )
            if r.returncode == 0 and r.stdout.strip():
                parts = [p.strip() for p in r.stdout.strip().splitlines()[0].split(",")]
                return {
                    "available": True,
                    "source": "nvidia-smi",
                    "name": parts[0] if len(parts) > 0 else "",
                    "utilization_pct": float(parts[1]) if len(parts) > 1 and parts[1].replace(".", "", 1).isdigit() else None,
                    "vram_used_mb": float(parts[2]) if len(parts) > 2 and parts[2].replace(".", "", 1).isdigit() else None,
                    "vram_total_mb": float(parts[3]) if len(parts) > 3 and parts[3].replace(".", "", 1).isdigit() else None,
                    "temperature_c": float(parts[4]) if len(parts) > 4 and parts[4].replace(".", "", 1).isdigit() else None,
                    "power_w": float(parts[5]) if len(parts) > 5 and parts[5].replace(".", "", 1).isdigit() else None,
                }
        except Exception:
            pass
    if sys.platform == "win32":
        try:
            r = subprocess.run(
                [
                    "powershell",
                    "-NoProfile",
                    "-Command",
                    "Get-CimInstance Win32_VideoController | Select-Object -First 1 Name,AdapterRAM | ConvertTo-Json -Compress",
                ],
                capture_output=True,
                text=True,
                timeout=3.5,
                **_win_hidden_subprocess_kwargs(),
            )
            if r.returncode == 0 and r.stdout.strip():
                obj = json.loads(r.stdout.strip())
                if isinstance(obj, list) and obj:
                    obj = obj[0]
                return {
                    "available": True,
                    "source": "Win32_VideoController",
                    "name": str(obj.get("Name") or ""),
                    "adapter_ram_mb": round(float(obj.get("AdapterRAM") or 0) / (1024 * 1024), 1),
                    "utilization_pct": None,
                    "temperature_c": None,
                }
        except Exception:
            pass
    return {"available": False, "source": "none", "name": "", "utilization_pct": None, "temperature_c": None}


class ResourceGovernor:
    """Gobernador de recursos de SERAPH Desktop: telemetría, presupuestos, descarga controlada y 6 perfiles."""

    def __init__(
        self,
        permissions: PermissionManager,
        *,
        archive_engine: NeuralArchiveEngine | None = None,
    ):
        self.permissions = permissions
        self.archive_engine = archive_engine
        self.state_path = permissions.state_dir / "governor_state.json"
        self._lock = threading.RLock()
        self._gpu_cache: tuple[float, dict[str, Any]] = (0.0, {})
        self._state = self._load_state()

    def _load_state(self) -> dict[str, Any]:
        if self.state_path.is_file():
            try:
                data = json.loads(self.state_path.read_text(encoding="utf-8"))
                if isinstance(data, dict) and data.get("profile") in OPERATIONAL_PROFILES:
                    return data
            except Exception:
                pass
        st = {
            "profile": "research",
            "min_system_free_ram_mb": 512,
            "auto_unload_on_pressure": True,
            "updated_utc": _utc_now(),
        }
        self._save_state(st)
        return st

    def _save_state(self, st: dict[str, Any]) -> None:
        st["updated_utc"] = _utc_now()
        self.state_path.write_text(json.dumps(st, ensure_ascii=False, indent=2), encoding="utf-8")

    def get_telemetry(self, *, top_processes: int = 8, include_gpu: bool = True, origin: str = "user") -> dict[str, Any]:
        """Obtiene métricas reales de RAM, CPU, disco, GPU, working set de SERAPH y procesos top."""
        self.permissions.authorize("governor.get_telemetry", AuthorityLevel.L1_OBSERVE, origin=origin, mutating=False)
        vm = psutil.virtual_memory()
        swap = psutil.swap_memory()
        cpu_total = psutil.cpu_percent(interval=0.05)
        disk_io = psutil.disk_io_counters()
        disk_usage_info: dict[str, Any] = {"total_gb": 0.0, "free_gb": 0.0, "used_gb": 0.0, "percent": 0.0}
        try:
            du = psutil.disk_usage(os.path.abspath(os.sep))
            disk_usage_info = {
                "total_gb": round(du.total / (1024 ** 3), 2),
                "free_gb": round(du.free / (1024 ** 3), 2),
                "used_gb": round(du.used / (1024 ** 3), 2),
                "percent": float(du.percent),
            }
        except Exception:
            pass
        me = psutil.Process(os.getpid())
        me_mem = me.memory_info()
        children_mb = 0.0
        for ch in me.children(recursive=True):
            try:
                children_mb += ch.memory_info().rss / (1024 * 1024)
            except (psutil.NoSuchProcess, psutil.AccessDenied):
                continue

        # Procesos más consumidores reales
        procs: list[dict[str, Any]] = []
        for p in psutil.process_iter(["pid", "name", "memory_info", "cpu_percent"]):
            try:
                info = p.info
                rss = round((info["memory_info"].rss / (1024 * 1024)) if info.get("memory_info") else 0.0, 2)
                procs.append({"pid": int(info["pid"]), "name": str(info.get("name") or ""), "rss_mb": rss, "cpu_percent": float(info.get("cpu_percent") or 0.0)})
            except (psutil.NoSuchProcess, psutil.AccessDenied):
                continue
        procs.sort(key=lambda x: x["rss_mb"], reverse=True)

        gpu_info: dict[str, Any] = {"available": False, "source": "skipped"}
        if include_gpu:
            now_t = time.time()
            if now_t - self._gpu_cache[0] > 30.0 or not self._gpu_cache[1]:
                self._gpu_cache = (now_t, _probe_gpu_real())
            gpu_info = self._gpu_cache[1]

        batt_info: dict[str, Any] | None = None
        try:
            b = psutil.sensors_battery()
            if b is not None:
                batt_info = {"percent": round(float(b.percent), 1), "power_plugged": bool(b.power_plugged)}
        except Exception:
            pass

        avail_mb = round(vm.available / (1024 * 1024), 1)
        pressure = avail_mb < float(self._state.get("min_system_free_ram_mb", 512))
        prof_key = self._state["profile"]

        return {
            "ok": True,
            "ts_utc": _utc_now(),
            "profile": prof_key,
            "profile_spec": OPERATIONAL_PROFILES[prof_key],
            "memory": {
                "total_mb": round(vm.total / (1024 * 1024), 1),
                "available_mb": avail_mb,
                "used_mb": round(vm.used / (1024 * 1024), 1),
                "percent": float(vm.percent),
                "swap_used_mb": round(swap.used / (1024 * 1024), 1),
                "swap_total_mb": round(swap.total / (1024 * 1024), 1),
                "memory_pressure": pressure,
            },
            "cpu": {
                "percent": float(cpu_total),
                "cores_logical": psutil.cpu_count(logical=True) or 1,
                "cores_physical": psutil.cpu_count(logical=False) or 1,
            },
            "disk": disk_usage_info,
            "disk_io": {
                "read_mb": round(disk_io.read_bytes / (1024 * 1024), 1) if disk_io else 0.0,
                "write_mb": round(disk_io.write_bytes / (1024 * 1024), 1) if disk_io else 0.0,
            },
            "gpu": gpu_info,
            "battery": batt_info,
            "seraph_process": {
                "pid": os.getpid(),
                "rss_mb": round(me_mem.rss / (1024 * 1024), 2),
                "children_rss_mb": round(children_mb, 2),
                "embeddings_status": self.archive_engine.embeddings.status() if self.archive_engine else None,
            },
            "top_processes": procs[: max(1, min(25, int(top_processes)))],
        }

    def set_profile(self, profile: str, *, origin: str = "user") -> dict[str, Any]:
        """Cambia el perfil operativo (standby/academic/research/engineering/performance/cinematic) y aplica políticas."""
        key = str(profile or "").strip().lower()
        alias = {"reposo": "standby", "academico": "academic", "académico": "academic", "investigacion": "research", "investigación": "research", "ingenieria": "engineering", "ingeniería": "engineering", "rendimiento": "performance", "cinematico": "cinematic", "cinemático": "cinematic"}
        key = alias.get(key, key)
        if key not in OPERATIONAL_PROFILES:
            raise ValueError(f"Perfil operativo no válido: '{profile}'. Disponibles: {', '.join(OPERATIONAL_PROFILES.keys())}.")
        self.permissions.authorize("governor.set_profile", AuthorityLevel.L2_DAILY_OP, origin=origin, target=key, mutating=True)

        spec = OPERATIONAL_PROFILES[key]
        actions_taken: list[str] = []
        with self._lock:
            self._state["profile"] = key
            self._save_state(self._state)

        # Ajustar componentes propios de SERAPH según perfil
        if spec["neural_embeddings_policy"] == "unloaded" and self.archive_engine is not None:
            self.archive_engine.unload_neural_embeddings()
            actions_taken.append("unloaded_onnx_embeddings")

        if self.archive_engine is not None:
            self.archive_engine.events.publish(
                "governor.profile_changed",
                {"profile": key, "ophanim_quality": spec["ophanim_quality"], "ram_soft_budget_mb": spec["ram_soft_budget_mb"]},
                entity_id=key,
                source="governor",
            )
            actions_taken.append(f"ophanim_quality={spec['ophanim_quality']}")

        return {"ok": True, "profile": key, "spec": spec, "actions_taken": actions_taken}

    def set_safe_priority(self, priority: str = "below_normal", *, pid: int | None = None, origin: str = "user") -> dict[str, Any]:
        """Ajusta prioridad de procesos propios dentro de niveles seguros (prohibido REALTIME_PRIORITY_CLASS)."""
        p_key = str(priority or "normal").strip().lower()
        if p_key == "realtime":
            raise PermissionDeniedError(
                "REALTIME_PRIORITY_CLASS está estrictamente prohibido por política de estabilidad de Windows (Sección 30.2).",
                level=5,
                action="governor.set_priority",
                reason="realtime_priority_forbidden",
            )
        if p_key not in _SAFE_WIN_PRIORITIES:
            raise ValueError(f"Prioridad segura no válida: '{priority}'. Permitidas: {', '.join(_SAFE_WIN_PRIORITIES.keys())}.")
        self.permissions.authorize("governor.set_priority", AuthorityLevel.L4_ADVANCED_AUTOMATION, origin=origin, target=f"{pid or os.getpid()}:{p_key}", mutating=True)

        target_pid = int(pid or os.getpid())
        # Solo permitir ajustar el proceso propio de SERAPH o sus hijos directos
        me = psutil.Process(os.getpid())
        allowed_pids = {os.getpid()} | {c.pid for c in me.children(recursive=True)}
        if target_pid not in allowed_pids:
            raise PermissionDeniedError(
                f"Por seguridad solo se permite ajustar prioridad de procesos propios de SERAPH (PID {target_pid} no pertenece a SERAPH).",
                level=5,
                action="governor.set_priority",
                reason="external_process_forbidden",
            )
        proc = psutil.Process(target_pid)
        if sys.platform == "win32":
            proc.nice(_SAFE_WIN_PRIORITIES[p_key])
        return {"ok": True, "pid": target_pid, "priority": p_key}

    def release_unneeded_resources(self, *, origin: str = "user") -> dict[str, Any]:
        """Descarga motores pesados propios (embeddings ONNX + cachés + GC) manteniendo Runtime y Archive disponibles."""
        self.permissions.authorize("governor.release_resources", AuthorityLevel.L2_DAILY_OP, origin=origin, mutating=True)
        me = psutil.Process(os.getpid())
        rss_before = round(me.memory_info().rss / (1024 * 1024), 2)
        released: list[str] = []

        if self.archive_engine is not None:
            u = self.archive_engine.unload_neural_embeddings()
            if u.get("unloaded"):
                released.append("neural_archive_onnx_embeddings")
            self.archive_engine.events.publish("governor.resources_released", {"released": released, "ophanim_quality": "eco"}, source="governor")

        collected = gc.collect()
        released.append(f"python_gc_collected:{collected}")
        rss_after = round(me.memory_info().rss / (1024 * 1024), 2)
        return {
            "ok": True,
            "rss_before_mb": rss_before,
            "rss_after_mb": rss_after,
            "freed_mb": round(max(0.0, rss_before - rss_after), 2),
            "released_components": released,
            "runtime_available": True,
        }

    def adapt_to_memory_pressure(self, *, origin: str = "user") -> dict[str, Any]:
        """Evalúa presión real de RAM y descarga automáticamente componentes pesados propios si excede el umbral."""
        tel = self.get_telemetry(include_gpu=False, top_processes=3, origin=origin)
        if tel["memory"]["memory_pressure"] and self._state.get("auto_unload_on_pressure", True):
            rel = self.release_unneeded_resources(origin=origin)
            return {"ok": True, "pressure_detected": True, "available_mb": tel["memory"]["available_mb"], "action": rel}
        return {"ok": True, "pressure_detected": False, "available_mb": tel["memory"]["available_mb"], "action": None}
