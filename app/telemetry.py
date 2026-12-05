"""Telemetría trazable por solicitud, uso de recursos (RAM/CPU/Temp RPi5) y errores técnicos."""
import ctypes
import json
import logging
import os
import time
from collections import defaultdict, deque
from contextlib import contextmanager
from datetime import datetime, timezone
from logging.handlers import RotatingFileHandler
from pathlib import Path

log = logging.getLogger("seraph.stages")

_RECENT_METRICS: dict[str, deque] = defaultdict(lambda: deque(maxlen=80))
_RECENT_ERRORS: deque = deque(maxlen=30)
_RECENT_TRACES: deque = deque(maxlen=40)
_TURN_PIPELINES: deque = deque(maxlen=60)
_STAGE_PIPELINE_SAMPLES: dict[str, deque] = defaultdict(lambda: deque(maxlen=80))
_ROUTE_TOTAL_SAMPLES: dict[str, deque] = defaultdict(lambda: deque(maxlen=80))
_FRONTEND_METRICS: dict[str, float | str | int] = {
    "fps": 0.0,
    "frame_ms": 0.0,
    "profile": "auto",
    "rings": 9,
    "dpr": 1.0,
}
_RUNTIME_STATE: dict[str, str] = {
    "stage": "reposo",
    "active_tool": "",
    "cognitive_provider": "gemini",
    "cognitive_model": "",
    "voice_provider": "fish",
}


def process_memory_mb() -> float:
    """Devuelve la memoria RSS real del proceso en MB (Windows x64 y Linux/Raspberry Pi 5)."""
    try:
        if os.name == "nt":
            class PROCESS_MEMORY_COUNTERS(ctypes.Structure):
                _fields_ = [
                    ("cb", ctypes.c_ulong),
                    ("PageFaultCount", ctypes.c_ulong),
                    ("PeakWorkingSetSize", ctypes.c_size_t),
                    ("WorkingSetSize", ctypes.c_size_t),
                    ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
                    ("QuotaPagedPoolUsage", ctypes.c_size_t),
                    ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
                    ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
                    ("PagefileUsage", ctypes.c_size_t),
                    ("PeakPagefileUsage", ctypes.c_size_t),
                ]
            counters = PROCESS_MEMORY_COUNTERS()
            counters.cb = ctypes.sizeof(PROCESS_MEMORY_COUNTERS)
            get_proc = ctypes.windll.kernel32.GetCurrentProcess
            get_proc.restype = ctypes.c_void_p
            get_mem = ctypes.windll.psapi.GetProcessMemoryInfo
            get_mem.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_ulong]
            get_mem.restype = ctypes.c_int
            handle = get_proc()
            if get_mem(handle, ctypes.byref(counters), counters.cb):
                return round(counters.WorkingSetSize / (1024 * 1024), 2)
        else:
            status_path = Path("/proc/self/status")
            if status_path.is_file():
                for line in status_path.read_text(encoding="utf-8", errors="ignore").splitlines():
                    if line.startswith("VmRSS:"):
                        return round(int(line.split()[1]) / 1024, 2)
    except Exception:
        pass
    return 0.0


def cpu_temperature_c() -> float | None:
    """Lee temperatura térmica en Raspberry Pi 5 (/sys/class/thermal); None si no aplica."""
    try:
        thermal = Path("/sys/class/thermal/thermal_zone0/temp")
        if thermal.is_file():
            return round(int(thermal.read_text(encoding="utf-8").strip()) / 1000.0, 1)
    except Exception:
        pass
    return None


def cpu_load_percent() -> float | None:
    """Devuelve carga relativa de CPU en Linux/RPi5 (os.getloadavg) o None si no disponible."""
    try:
        if hasattr(os, "getloadavg"):
            load1, _, _ = os.getloadavg()
            cores = os.cpu_count() or 1
            return round(min(100.0, (load1 / cores) * 100.0), 1)
    except Exception:
        pass
    return None


def set_runtime_state(**updates: str):
    for key, val in updates.items():
        if key in _RUNTIME_STATE and val is not None:
            _RUNTIME_STATE[key] = str(val)


def setup_log(directory: Path):
    directory.mkdir(parents=True, exist_ok=True)
    if not log.handlers:
        handler = RotatingFileHandler(directory / "etapas.jsonl", maxBytes=2_500_000, backupCount=3, encoding="utf-8")
        handler.setFormatter(logging.Formatter("%(message)s"))
        log.addHandler(handler)
        log.setLevel(logging.INFO)
        log.propagate = False


def record(turn: str, stage: str, ms: float, result: str = "ok", detail: str = ""):
    rounded = round(ms, 1)
    entry = {
        "utc": datetime.now(timezone.utc).isoformat(),
        "turno": turn,
        "etapa": stage,
        "ms": rounded,
        "resultado": result,
        "detalle": detail,
    }
    _RECENT_METRICS[stage].append({"ms": rounded, "result": result, "detail": detail})
    _RECENT_TRACES.append(entry)
    if result == "error":
        _RECENT_ERRORS.append(entry)
    log.info(json.dumps(entry, ensure_ascii=False))


def record_frontend_metrics(fps: float, frame_ms: float, profile: str, rings: int, dpr: float):
    _FRONTEND_METRICS.update({
        "fps": round(fps, 1),
        "frame_ms": round(frame_ms, 2),
        "profile": profile,
        "rings": rings,
        "dpr": round(dpr, 2),
    })


def _percentile(sorted_vals: list[float], pct: float) -> float:
    if not sorted_vals:
        return 0.0
    if len(sorted_vals) == 1:
        return round(sorted_vals[0], 1)
    k = (len(sorted_vals) - 1) * (pct / 100.0)
    lo = int(k)
    hi = min(len(sorted_vals) - 1, lo + 1)
    val = sorted_vals[lo] + (k - lo) * (sorted_vals[hi] - sorted_vals[lo])
    return round(val, 1)


def record_turn_pipeline(
    turn: str,
    *,
    route: str = "llm_full",
    intent_class: str = "SHORT_ANSWER",
    stages_ms: dict[str, float] | None = None,
    total_ms: float = 0.0,
    detail: str = "",
) -> dict:
    """Registra la línea temporal instrumentada de un turno completo para métricas reales p50/p95."""
    clean_stages: dict[str, float] = {}
    for k, v in (stages_ms or {}).items():
        if v is not None and isinstance(v, (int, float)) and v >= 0:
            rv = round(float(v), 1)
            clean_stages[k] = rv
            _STAGE_PIPELINE_SAMPLES[k].append(rv)
    tot = round(max(0.0, float(total_ms or 0.0)), 1)
    if tot > 0:
        _ROUTE_TOTAL_SAMPLES[route].append(tot)
    entry = {
        "utc": datetime.now(timezone.utc).isoformat(),
        "turn": turn,
        "route": route,
        "intent_class": intent_class,
        "stages_ms": clean_stages,
        "total_ms": tot,
        "detail": detail[:160],
    }
    _TURN_PIPELINES.append(entry)
    log.info(json.dumps({"etapa": "turn_pipeline", **entry}, ensure_ascii=False))
    return entry


def latency_report() -> dict:
    """Devuelve p50/p95 reales de cada etapa instrumentada e identifica el cuello de botella dominante."""
    stage_stats: dict[str, dict] = {}
    bottleneck_stage = ""
    bottleneck_p50 = -1.0
    for st, dq in _STAGE_PIPELINE_SAMPLES.items():
        vals = sorted(dq)
        if not vals:
            continue
        p50 = _percentile(vals, 50.0)
        p95 = _percentile(vals, 95.0)
        stage_stats[st] = {
            "samples": len(vals),
            "p50_ms": p50,
            "p95_ms": p95,
            "last_ms": vals[-1],
        }
        if st not in {"silence_window_ms", "total_turn_ms"} and p50 > bottleneck_p50:
            bottleneck_p50 = p50
            bottleneck_stage = st

    route_stats: dict[str, dict] = {}
    for rt, dq in _ROUTE_TOTAL_SAMPLES.items():
        vals = sorted(dq)
        if not vals:
            continue
        route_stats[rt] = {
            "samples": len(vals),
            "p50_ms": _percentile(vals, 50.0),
            "p95_ms": _percentile(vals, 95.0),
        }

    return {
        "bottleneck_stage": bottleneck_stage or "sin_muestras",
        "bottleneck_p50_ms": round(bottleneck_p50, 1) if bottleneck_p50 >= 0 else 0.0,
        "stages": stage_stats,
        "routes": route_stats,
        "recent_turns": list(_TURN_PIPELINES)[-15:],
    }


def metrics_snapshot() -> dict:
    stages = {}
    cog_vals: list[float] = []
    voice_vals: list[float] = []
    tool_vals: list[float] = []

    for stage, entries in _RECENT_METRICS.items():
        if not entries:
            continue
        values = sorted(item["ms"] for item in entries if item["result"] == "ok")
        errors = sum(1 for item in entries if item["result"] == "error")
        stages[stage] = {
            "count": len(entries),
            "errors": errors,
            "last_ms": entries[-1]["ms"],
            "avg_ms": round(sum(values) / len(values), 1) if values else 0.0,
            "p50_ms": _percentile(values, 50.0),
            "p95_ms": _percentile(values, 95.0),
        }
        if stage in {"primer_token_gemini", "primer_token_local", "modelo_gemini", "modelo_texto"}:
            cog_vals.extend(values)
        elif stage in {"tiempo_primer_audio", "ttfa_desde_turno", "sintesis"}:
            voice_vals.extend(values)
        elif stage.startswith("tool_") or stage in {"herramienta_cientifica", "astro_query", "web_search"}:
            tool_vals.extend(values)

    cog_vals.sort()
    voice_vals.sort()
    tool_vals.sort()
    return {
        "memory_rss_mb": process_memory_mb(),
        "cpu_load_pct": cpu_load_percent(),
        "cpu_temp_c": cpu_temperature_c(),
        "graphics": dict(_FRONTEND_METRICS),
        "runtime": dict(_RUNTIME_STATE),
        "latency_summary": {
            "cognitive": {"samples": len(cog_vals), "p50_ms": _percentile(cog_vals, 50.0), "p95_ms": _percentile(cog_vals, 95.0)},
            "voice": {"samples": len(voice_vals), "p50_ms": _percentile(voice_vals, 50.0), "p95_ms": _percentile(voice_vals, 95.0)},
            "tools": {"samples": len(tool_vals), "p50_ms": _percentile(tool_vals, 50.0), "p95_ms": _percentile(tool_vals, 95.0)},
        },
        "stages": stages,
        "latency_pipeline": latency_report(),
        "recent_errors": list(_RECENT_ERRORS)[-12:],
        "recent_traces": list(_RECENT_TRACES)[-20:],
    }


@contextmanager
def timing(turn: str, stage: str):
    start = time.perf_counter()
    set_runtime_state(stage=stage)
    try:
        yield
    except BaseException as exc:
        detail = f"{type(exc).__name__}: {str(exc)[:180]}" if str(exc) else type(exc).__name__
        code = getattr(exc, "provider_status", None) or getattr(getattr(exc, "response", None), "status_code", None)
        if code:
            detail += f" [HTTP {code}]"
        record(turn, stage, (time.perf_counter() - start) * 1000, "cancelado" if type(exc).__name__ == "CancelledError" else "error", detail)
        raise
    else:
        record(turn, stage, (time.perf_counter() - start) * 1000)
