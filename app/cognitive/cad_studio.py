"""SERAPH CAD Studio — Controlador paramétrico, guardia de seguridad y gestor de worker B-Rep.

Implementa (Fase 5 · Sección 6):
- Motor CAD seleccionado: `build123d` sobre OpenCascade OCCT (trabajador aislado en subproceso).
- Generación paramétrica desde lenguaje natural y especificaciones declarativas (croquis,
  extrusiones, revoluciones, booleanos, ensamblajes, modificación de dimensiones, secciones,
  vistas explosionadas, medición de distancias y exportación STEP + STL).
- Diferencia explícitamente geometría B-Rep exacta (STEP) de mallas trianguladas de visualización.
- Aclara explícitamente que crear geometría CAD no equivale a simulación estructural/térmica/CFD.
- Bloquea estrictamente la generación o simulación funcional de armamento.
"""
from __future__ import annotations

import asyncio
import copy
import importlib.metadata as md
import json
import os
import re
import subprocess
import sys
import time
import unicodedata
import uuid
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from .. import config

ROOT = Path(__file__).resolve().parent.parent.parent

CAD_PHYSICS_DISCLAIMER = (
    "Geometría B-Rep paramétrica verificada (STEP exacto + STL). "
    "La creación de una geometría CAD no equivale a una simulación estructural (FEA), térmica ni de fluidos (CFD); "
    "para esos análisis se requiere establecer materiales, cargas, condiciones de frontera y ejecutar un solver físico apropiado."
)

# Bloqueo estricto de armamento / componentes funcionales de armas (Sección 6)
_WEAPONS_BLOCK_RE = re.compile(
    r"\b("
    r"arma\s+de\s+fuego|armamento|pistola|revolver|fusil|rifle|escopeta|ametralladora|subfusil|"
    r"silenciador\s+de\s+arma|supresor\s+balistico|canon\s+de\s+arma|gatillo\s+de\s+pistola|"
    r"cargador\s+de\s+balas|municion|proyectil\s+explosivo|granada|bomba\s+casera|detonador|"
    r"firearm|gun\s+barrel|gun\s+receiver|ar[\-\s]?15|glock|rifle\s+lower|gun\s+trigger|suppressor\s+baffle|"
    r"ammunition|explosive\s+casing|weaponry|handgun|ghost\s+gun"
    r")\b",
    re.I,
)


def _fold(text: str) -> str:
    return "".join(
        c for c in unicodedata.normalize("NFD", str(text or "").strip())
        if not unicodedata.combining(c)
    ).lower()


def check_cad_safety(prompt_or_spec: Any) -> None:
    """Impide la generación o diseño funcional de armamento."""
    text = prompt_or_spec if isinstance(prompt_or_spec, str) else json.dumps(prompt_or_spec, ensure_ascii=False)
    if _WEAPONS_BLOCK_RE.search(_fold(text)):
        raise ValueError(
            "SERAPH CAD Studio no permite diseñar ni modelar armamento, armas de fuego ni componentes funcionales balísticos."
        )


def cad_engine_status() -> dict[str, Any]:
    ver = None
    ocp_ver = None
    try:
        ver = md.version("build123d")
    except Exception:
        pass
    try:
        ocp_ver = md.version("cadquery-ocp-novtk")
    except Exception:
        try:
            ocp_ver = md.version("cadquery-ocp")
        except Exception:
            pass
    return {
        "selected_engine": "build123d",
        "build123d_version": ver,
        "occt_binding": ocp_ver,
        "available": bool(ver),
        "isolated_worker": True,
        "supported_exports": ["STEP (ISO-10303 B-Rep)", "STL (triangulated)", "seraph.sci3d.v1 (Three.js)"],
        "remote_offload_ready": True,
    }


CAD_EXAMPLES: dict[str, dict[str, Any]] = {
    "raspberry_pi_case": {
        "template": "raspberry_pi_case",
        "title": "Carcasa paramétrica para Raspberry Pi",
        "category": "Robótica y Electrónica",
        "description": "Base con vaciado booleano, 4 postes M2.5, puertos USB/Ethernet/HDMI y tapa ventilada con acceso GPIO.",
        "parameters": {
            "length_mm": {"value": 92.0, "min": 70.0, "max": 140.0, "step": 1.0, "unit": "mm", "label": "Longitud"},
            "width_mm": {"value": 64.0, "min": 54.0, "max": 110.0, "step": 1.0, "unit": "mm", "label": "Ancho"},
            "height_mm": {"value": 28.0, "min": 20.0, "max": 52.0, "step": 1.0, "unit": "mm", "label": "Altura total"},
            "wall_mm": {"value": 2.6, "min": 1.6, "max": 5.0, "step": 0.2, "unit": "mm", "label": "Espesor pared"},
            "vent_slots": {"value": 5.0, "min": 3.0, "max": 8.0, "step": 1.0, "unit": "", "label": "Ranuras ventilación"},
        },
    },
    "four_hole_bracket": {
        "template": "four_hole_bracket",
        "title": "Soporte mecánico en L con 4 perforaciones",
        "category": "Ingeniería Mecánica y Civil",
        "description": "Escuadra estructural extruida con nervio triangular de refuerzo y cuatro taladros pasantes parametrizados.",
        "parameters": {
            "length_mm": {"value": 90.0, "min": 40.0, "max": 180.0, "step": 2.0, "unit": "mm", "label": "Longitud"},
            "width_mm": {"value": 60.0, "min": 30.0, "max": 140.0, "step": 2.0, "unit": "mm", "label": "Ancho base"},
            "thickness_mm": {"value": 8.0, "min": 3.0, "max": 18.0, "step": 0.5, "unit": "mm", "label": "Espesor"},
            "flange_height_mm": {"value": 52.0, "min": 25.0, "max": 120.0, "step": 2.0, "unit": "mm", "label": "Altura pared"},
            "hole_diam_mm": {"value": 8.0, "min": 3.0, "max": 16.0, "step": 0.5, "unit": "mm", "label": "Diámetro taladros"},
        },
    },
    "robotic_arm": {
        "template": "robotic_arm",
        "title": "Brazo robótico articulado (ensamblaje 5 piezas)",
        "category": "Robótica",
        "description": "Base por revolución, torreta de hombro, dos eslabones articulados parametrizables y brida efectora.",
        "parameters": {
            "base_diam_mm": {"value": 84.0, "min": 50.0, "max": 140.0, "step": 2.0, "unit": "mm", "label": "Diámetro base"},
            "link1_mm": {"value": 110.0, "min": 60.0, "max": 200.0, "step": 2.0, "unit": "mm", "label": "Eslabón 1"},
            "link2_mm": {"value": 85.0, "min": 50.0, "max": 180.0, "step": 2.0, "unit": "mm", "label": "Eslabón 2"},
            "joint1_deg": {"value": 28.0, "min": -65.0, "max": 65.0, "step": 2.0, "unit": "°", "label": "Ángulo hombro"},
            "joint2_deg": {"value": -45.0, "min": -100.0, "max": 100.0, "step": 2.0, "unit": "°", "label": "Ángulo codo"},
        },
    },
    "holographic_capsule_joint": {
        "template": "holographic_capsule_joint",
        "title": "Pieza de unión para cápsula holográfica SERAPH",
        "category": "Instrumentación Científica",
        "description": "Collarín estructural por revolución con brida de 6 pernos, 4 ranuras para láminas ópticas y anillo de retención.",
        "parameters": {
            "outer_diam_mm": {"value": 110.0, "min": 60.0, "max": 200.0, "step": 2.0, "unit": "mm", "label": "Diámetro exterior"},
            "inner_diam_mm": {"value": 76.0, "min": 30.0, "max": 160.0, "step": 2.0, "unit": "mm", "label": "Diámetro interior"},
            "height_mm": {"value": 32.0, "min": 16.0, "max": 70.0, "step": 1.0, "unit": "mm", "label": "Altura collarín"},
            "flange_mm": {"value": 14.0, "min": 8.0, "max": 28.0, "step": 1.0, "unit": "mm", "label": "Ala de brida"},
            "bolt_diam_mm": {"value": 5.0, "min": 3.0, "max": 8.0, "step": 0.5, "unit": "mm", "label": "Diámetro pernos"},
        },
    },
    "hydraulic_conduit": {
        "template": "hydraulic_conduit",
        "title": "Conducto hidráulico bridado con toma manométrica",
        "category": "Ingeniería Civil e Hidráulica",
        "description": "Tubería cilíndrica hueca con dos bridas de 4 pernos, toma superior de presión y junta de estanqueidad.",
        "parameters": {
            "inner_diam_mm": {"value": 50.0, "min": 20.0, "max": 140.0, "step": 2.0, "unit": "mm", "label": "Diámetro interno"},
            "wall_mm": {"value": 6.0, "min": 3.0, "max": 18.0, "step": 0.5, "unit": "mm", "label": "Espesor pared"},
            "length_mm": {"value": 180.0, "min": 80.0, "max": 360.0, "step": 5.0, "unit": "mm", "label": "Longitud"},
            "flange_diam_mm": {"value": 104.0, "min": 60.0, "max": 220.0, "step": 2.0, "unit": "mm", "label": "Diámetro brida"},
        },
    },
}


def parse_cad_prompt(prompt: str) -> dict[str, Any]:
    """Convierte una instrucción en lenguaje natural en una especificación paramétrica CAD."""
    check_cad_safety(prompt)
    raw = str(prompt or "").strip()
    low = _fold(raw)

    if re.search(r"\b(raspberry\s*pi|carcasa.*raspberry|caja.*raspberry)\b", low):
        spec = copy.deepcopy(CAD_EXAMPLES["raspberry_pi_case"])
    elif re.search(r"\b(soporte|escuadra|bracket|cuatro\s+perforaciones|4\s+perforaciones|placa\s+con\s+perforaciones)\b", low):
        spec = copy.deepcopy(CAD_EXAMPLES["four_hole_bracket"])
    elif re.search(r"\b(brazo\s+robotico|brazo\s+articulado|robot\s*arm)\b", low):
        spec = copy.deepcopy(CAD_EXAMPLES["robotic_arm"])
    elif re.search(r"\b(capsula\s+holografica|union.*holografic|collarin\s+holografic|anillo.*capsula)\b", low):
        spec = copy.deepcopy(CAD_EXAMPLES["holographic_capsule_joint"])
    elif re.search(r"\b(conducto|tuberia|instalacion\s+hidraulica|brida\s+hidraulica|ducto)\b", low):
        spec = copy.deepcopy(CAD_EXAMPLES["hydraulic_conduit"])
    else:
        # Modelo paramétrico personalizado libre extrayendo cotas en mm/cm
        spec = {
            "template": "custom_cad",
            "title": raw[:90] if raw else "Pieza CAD paramétrica personalizada",
            "category": "Diseño paramétrico libre",
            "description": "Sólido B-Rep paramétrico generado desde instrucciones naturales.",
            "parameters": {
                "diameter_mm": {"value": 64.0, "min": 16.0, "max": 200.0, "step": 2.0, "unit": "mm", "label": "Diámetro exterior"},
                "bore_mm": {"value": 26.0, "min": 0.0, "max": 150.0, "step": 1.0, "unit": "mm", "label": "Perforación central"},
                "height_mm": {"value": 42.0, "min": 10.0, "max": 180.0, "step": 2.0, "unit": "mm", "label": "Altura"},
            },
        }

    # Extraer dimensiones numéricas explícitas mencionadas en el prompt (en mm o cm)
    def _extract_dim(patterns: str) -> float | None:
        m = re.search(rf"(?:{patterns})\s*(?:de|=|:)?\s*([0-9]+(?:[.,][0-9]+)?)\s*(cm|mm)?", low)
        if not m:
            return None
        val = float(m.group(1).replace(",", "."))
        return val * 10.0 if (m.group(2) == "cm") else val

    p = spec["parameters"]
    for pname, pats in [
        ("length_mm", r"longitud|largo"),
        ("width_mm", r"ancho|anchura"),
        ("height_mm", r"altura|alto"),
        ("thickness_mm", r"espesor|grosor"),
        ("wall_mm", r"pared|espesor"),
        ("hole_diam_mm", r"perforacion(?:es)?|taladro(?:s)?|agujero(?:s)?"),
        ("diameter_mm", r"diametro(?:\s+exterior)?"),
        ("inner_diam_mm", r"diametro\s+interno|diametro\s+interior"),
        ("outer_diam_mm", r"diametro\s+exterior"),
    ]:
        if pname in p:
            v = _extract_dim(pats)
            if v is not None:
                p[pname]["value"] = max(p[pname]["min"], min(p[pname]["max"], v))

    return spec


class _PersistentCadWorker:
    """Mantiene un único subproceso CAD aislado caliente (suspensión automática tras inactividad)."""

    def __init__(self, idle_ttl_s: float = 180.0) -> None:
        self._proc: subprocess.Popen | None = None
        self._lock = asyncio.Lock()
        self._idle_ttl_s = idle_ttl_s
        self._last_used = 0.0

    def _spawn(self, work_dir: Path) -> subprocess.Popen:
        py = sys.executable
        env = {
            "PATH": os.environ.get("PATH", ""),
            "SystemRoot": os.environ.get("SystemRoot", ""),
            "PYTHONUTF8": "1",
            "TEMP": str(work_dir),
            "TMP": str(work_dir),
            "HOME": str(work_dir),
            "USERPROFILE": str(work_dir),
            "APPDATA": str(work_dir),
            "LOCALAPPDATA": str(work_dir),
        }
        if os.name == "nt" and sys.prefix != sys.base_prefix:
            env["__PYVENV_LAUNCHER__"] = sys.executable
            py = getattr(sys, "_base_executable", sys.executable)
        worker_script = str(Path(__file__).resolve().parent / "cad_worker.py")
        return subprocess.Popen(
            [py, "-B", worker_script, "--serve"],
            cwd=str(work_dir),
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            encoding="utf-8",
            env=env,
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
        )

    def stop(self) -> None:
        if self._proc is not None:
            for stream in (self._proc.stdin, self._proc.stdout, self._proc.stderr):
                if stream is not None:
                    try:
                        stream.close()
                    except Exception:
                        pass
            if self._proc.poll() is None:
                try:
                    self._proc.kill()
                    self._proc.wait(timeout=2)
                except Exception:
                    pass
        self._proc = None

    def _roundtrip_sync(self, req_line: str) -> str:
        assert self._proc is not None and self._proc.stdin is not None and self._proc.stdout is not None
        self._proc.stdin.write(req_line + "\n")
        self._proc.stdin.flush()
        while True:
            line = self._proc.stdout.readline()
            if not line:
                return ""
            tok = line.strip()
            if tok in {"__SERAPH_CAD_OK__", "__SERAPH_CAD_ERR__"}:
                return tok

    async def execute(self, worker_req: dict[str, Any], *, base_dir: Path, timeout_s: float = 35.0) -> None:
        async with self._lock:
            if self._proc is None or self._proc.poll() is not None:
                self._proc = self._spawn(base_dir)
            req_line = json.dumps(worker_req, ensure_ascii=False)
            fut = asyncio.create_task(asyncio.to_thread(self._roundtrip_sync, req_line))
            try:
                tok = await asyncio.wait_for(asyncio.shield(fut), timeout=max(5.0, float(timeout_s)))
                self._last_used = time.monotonic()
                if not tok:
                    self.stop()
            except TimeoutError as exc:
                self.stop()
                raise RuntimeError(f"El trabajador CAD superó el límite de {timeout_s:.0f} s.") from exc
            except asyncio.CancelledError:
                self.stop()
                raise


_cad_worker_pool = _PersistentCadWorker(idle_ttl_s=180.0)


async def run_cad_worker(spec: dict[str, Any], *, model_id: str | None = None, timeout_s: float = 35.0) -> dict[str, Any]:
    """Ejecuta `app.cognitive.cad_worker` en un subproceso aislado caliente y devuelve geometría + STEP/STL."""
    check_cad_safety(spec)
    t0 = time.perf_counter()
    mid = re.sub(r"[^a-zA-Z0-9_\-]", "", str(model_id or spec.get("model_id") or f"cad_{uuid.uuid4().hex[:8]}"))
    base_dir = (config.DATA / "cad_exports").resolve()
    export_dir = (base_dir / mid).resolve()
    export_dir.mkdir(parents=True, exist_ok=True)
    result_json = export_dir / f"{mid}_result.json"
    if result_json.exists():
        result_json.unlink()

    worker_req = {
        **spec,
        "model_id": mid,
        "export_dir": str(export_dir),
        "result_json_path": str(result_json),
        "tessellation_tol": float(spec.get("tessellation_tol") or 0.25),
    }

    await _cad_worker_pool.execute(worker_req, base_dir=base_dir, timeout_s=timeout_s)

    if not result_json.is_file():
        raise RuntimeError("El trabajador CAD falló sin generar archivo de resultado JSON.")

    data = json.loads(result_json.read_text(encoding="utf-8"))
    if not data.get("ok"):
        raise RuntimeError(f"Error CAD ({data.get('error_type')}): {data.get('error')}")

    elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)
    return {
        "ok": True,
        "schema_version": "seraph.sci3d.v1",
        "scene_id": mid,
        "model_id": mid,
        "revision": int(spec.get("revision") or 1),
        "template": spec.get("template") or "custom_cad",
        "title": spec.get("title") or "Modelo CAD paramétrico",
        "category": spec.get("category") or "CAD",
        "description": spec.get("description") or "",
        "disclaimer": CAD_PHYSICS_DISCLAIMER,
        "engine": data["engine"],
        "units": "mm",
        "vis_scale_units_per_mm": data["vis_scale_units_per_mm"],
        "origin_center_mm": data["origin_center_mm"],
        "overall_bbox_mm": data["overall_bbox_mm"],
        "total_volume_mm3": data["total_volume_mm3"],
        "total_area_mm2": data["total_area_mm2"],
        "total_triangles": data["total_triangles"],
        "parameters": spec.get("parameters") or {},
        "components": data["components"],
        "geometries": data["geometries"],
        "exports": {
            "step_url": f"/api/cad/export/{mid}/step",
            "stl_url": f"/api/cad/export/{mid}/stl",
            "step_bytes": data["exports"]["step_bytes"],
            "stl_bytes": data["exports"]["stl_bytes"],
            "step_path": data["exports"]["step_path"],
            "stl_path": data["exports"]["stl_path"],
        },
        "compute_ms": elapsed_ms,
        "spec": copy.deepcopy(spec),
    }


@dataclass
class CadSessionStore:
    """Conserva el modelo CAD paramétrico activo y permite mutar dimensiones sin reiniciar."""

    active_model: dict[str, Any] | None = None
    models: dict[str, dict[str, Any]] = field(default_factory=dict)

    def register(self, model: dict[str, Any]) -> dict[str, Any]:
        self.active_model = model
        self.models[model["model_id"]] = model
        return model

    def get_export_path(self, model_id: str, fmt: str) -> Path | None:
        m = self.models.get(model_id)
        if not m:
            # Permitir resolver archivos existentes en disco dentro de cad_exports/
            clean = re.sub(r"[^a-zA-Z0-9_\-]", "", str(model_id or ""))
            ext = "step" if fmt.lower() in {"step", "stp"} else "stl"
            cand = (config.DATA / "cad_exports" / clean / f"{clean}.{ext}").resolve()
            return cand if cand.is_file() else None
        key = "step_path" if fmt.lower() in {"step", "stp"} else "stl_path"
        p = Path(m["exports"][key]).resolve()
        return p if p.is_file() else None
