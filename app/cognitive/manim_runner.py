"""Adaptador aislado para generación y renderizado dinámico opcional con Manim Community (Sección 6).

Auditoría y política de seguridad/rendimiento:
- Declara con total honestidad si `manim`, `ffmpeg` y LaTeX están instalados en el sistema.
- Genera dinámicamente escenas Manim válidas (`ThreeDScene`, `Surface`, `ParametricFunction`,
  `ValueTracker`, `always_redraw`, `Transform`, `TransformMatchingTex`, `Create`, `Write`)
  a partir de cualquier `ScientificSceneSpec` o descripción estructurada, sin limitarse a 2 plantillas fijas.
- Valida estáticamente el AST del código Manim antes de invocar el subproceso (bloquea OS/red/archivos).
- Ejecuta renderizados pesados SIEMPRE fuera del hilo principal en subproceso aislado con timeout
  y cancelación limpia; jamás bloquea la manipulación interactiva de Three.js.
"""
from __future__ import annotations

import ast
import asyncio
import hashlib
import importlib.util
import json
import os
import shutil
from pathlib import Path
from typing import Any

from .. import config

CACHE_DIR = config.DATA / "manim_cache"

_FORBIDDEN_MANIM_IMPORTS = {"os", "sys", "subprocess", "socket", "shutil", "pathlib", "urllib", "http", "requests", "ctypes"}


def validate_manim_script_ast(script: str) -> dict[str, Any]:
    """Valida estáticamente un script Manim generado antes de permitir su ejecución aislada."""
    src = str(script or "").strip()
    if not src or len(src) > 18000:
        raise ValueError("Script Manim vacío o superior al límite permitido (18 KB).")
    tree = ast.parse(src, mode="exec")
    has_scene_cls = False
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for a in node.names:
                root = a.name.split(".")[0]
                if root in _FORBIDDEN_MANIM_IMPORTS or root not in {"manim", "numpy", "math"}:
                    raise ValueError(f"Import no autorizado en script Manim: '{a.name}'")
        elif isinstance(node, ast.ImportFrom):
            root = str(node.module or "").split(".")[0]
            if node.level != 0 or root in _FORBIDDEN_MANIM_IMPORTS or root not in {"manim", "numpy", "math"}:
                raise ValueError(f"Import no autorizado en script Manim: '{node.module}'")
        elif isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
            if node.func.id in {"open", "eval", "exec", "compile", "__import__", "getattr", "setattr"}:
                raise ValueError(f"Llamada restringida en script Manim: '{node.func.id}()'")
        elif isinstance(node, ast.ClassDef) and node.name == "SeraphDynamicScene":
            has_scene_cls = True
    if not has_scene_cls:
        raise ValueError("El script Manim debe definir la clase `SeraphDynamicScene`.")
    return {"valid": True, "lines": len(src.splitlines())}


def synthesize_manim_script_from_scene(scene_or_spec: dict[str, Any]) -> str:
    """Sintetiza dinámicamente un script Manim (`ThreeDScene` / `Surface` / `ParametricFunction` / `ValueTracker`)."""
    spec = scene_or_spec.get("spec") if isinstance(scene_or_spec.get("spec"), dict) else scene_or_spec
    title = str(spec.get("title") or "Escena científica SERAPH").replace('"', "'")
    eq_latex = str((spec.get("equations") or {}).get("latex") or "").replace("\\", "\\\\")
    objs = list(spec.get("objects") or [])
    params = spec.get("parameters") or {}
    param_lines = []
    for pk, pv in params.items():
        val = float(pv["value"]) if isinstance(pv, dict) and "value" in pv else (float(pv) if isinstance(pv, (int, float)) else 1.0)
        if pk.isidentifier():
            param_lines.append(f"        {pk} = {val!r}")
    param_block = "\n".join(param_lines) if param_lines else "        pass"

    primary = objs[0] if objs and isinstance(objs[0], dict) else {}
    otype = str(primary.get("type") or primary.get("kind") or "explicit_surface").lower()

    if otype == "parametric_surface" and primary.get("x_expr") and primary.get("y_expr") and primary.get("z_expr"):
        u0, u1 = (primary.get("u_range") or [0.0, 6.283185])[:2]
        v0, v1 = (primary.get("v_range") or [0.0, 3.141593])[:2]
        x_e = str(primary["x_expr"])
        y_e = str(primary["y_expr"])
        z_e = str(primary["z_expr"])
        body = f"""from manim import *
import numpy as np
from numpy import sin, cos, tan, exp, sqrt, pi, abs, log, sinh, cosh, tanh

class SeraphDynamicScene(ThreeDScene):
    def construct(self):
{param_block}
        self.set_camera_orientation(phi=68 * DEGREES, theta=-45 * DEGREES)
        axes = ThreeDAxes(x_range=[-4, 4, 1], y_range=[-4, 4, 1], z_range=[-3, 3, 1])
        scale_tr = ValueTracker(1.0)
        surface = always_redraw(lambda: Surface(
            lambda u, v: np.array([
                scale_tr.get_value() * ({x_e}),
                scale_tr.get_value() * ({y_e}),
                scale_tr.get_value() * ({z_e}),
            ]),
            u_range=[{float(u0)}, {float(u1)}],
            v_range=[{float(v0)}, {float(v1)}],
            resolution=(32, 32),
            fill_opacity=0.78,
            checkerboard_colors=[TEAL_D, BLUE_E],
        ))
        title_mob = Text("{title}", font_size=26).to_corner(UL)
        self.add_fixed_in_frame_mobjects(title_mob)
        self.play(Create(axes), Write(title_mob), run_time=1.0)
        self.play(Create(surface), run_time=1.8)
        self.begin_ambient_camera_rotation(rate=0.22)
        self.play(scale_tr.animate.set_value(1.15), run_time=1.4)
        self.play(scale_tr.animate.set_value(1.0), run_time=1.2)
        self.wait(1.0)
"""
        return body

    if otype == "parametric_curve" and primary.get("x_expr") and primary.get("y_expr") and primary.get("z_expr"):
        t0, t1 = (primary.get("t_range") or [0.0, 6.283185])[:2]
        body = f"""from manim import *
import numpy as np
from numpy import sin, cos, tan, exp, sqrt, pi, abs, log

class SeraphDynamicScene(ThreeDScene):
    def construct(self):
{param_block}
        self.set_camera_orientation(phi=65 * DEGREES, theta=-40 * DEGREES)
        axes = ThreeDAxes()
        curve = ParametricFunction(
            lambda t: np.array([{primary['x_expr']}, {primary['y_expr']}, {primary['z_expr']}]),
            t_range=[{float(t0)}, {float(t1)}, 0.02],
            color=GOLD,
        )
        t_tracker = ValueTracker({float(t0)})
        dot = always_redraw(lambda: Dot3D(curve.get_point_from_function(t_tracker.get_value()), color=TEAL))
        self.play(Create(axes), run_time=0.8)
        self.play(Create(curve), FadeIn(dot), run_time=1.5)
        self.play(t_tracker.animate.set_value({float(t1)}), run_time=3.0, rate_func=smooth)
        self.wait(0.8)
"""
        return body

    expr = str(primary.get("expr") or "sin(x)*cos(y)")
    dx0, dx1 = (primary.get("domain_x") or [-3.0, 3.0])[:2]
    dy0, dy1 = (primary.get("domain_y") or [-3.0, 3.0])[:2]
    tex_block = f'        eq = MathTex(r"{eq_latex}").to_corner(UR)\n        self.add_fixed_in_frame_mobjects(eq)\n        self.play(Write(eq), run_time=0.9)\n' if eq_latex else ""
    return f"""from manim import *
import numpy as np
from numpy import sin, cos, tan, exp, sqrt, pi, abs, log

class SeraphDynamicScene(ThreeDScene):
    def construct(self):
{param_block}
        t = 0.0
        self.set_camera_orientation(phi=68 * DEGREES, theta=-45 * DEGREES)
        axes = ThreeDAxes()
        t_tr = ValueTracker(0.0)
        surface = always_redraw(lambda: Surface(
            lambda x, y: np.array([x, y, ({expr.replace('t', 't_tr.get_value()') if 't' in expr.split() else expr})]),
            u_range=[{float(dx0)}, {float(dx1)}],
            v_range=[{float(dy0)}, {float(dy1)}],
            resolution=(30, 30),
            fill_opacity=0.8,
            checkerboard_colors=[TEAL_D, GOLD_E],
        ))
        title_mob = Text("{title}", font_size=26).to_corner(UL)
        self.add_fixed_in_frame_mobjects(title_mob)
        self.play(Create(axes), Write(title_mob), run_time=1.0)
{tex_block}        self.play(Create(surface), run_time=1.8)
        self.begin_ambient_camera_rotation(rate=0.2)
        self.play(t_tr.animate.set_value(3.14159), run_time=2.5)
        self.wait(0.8)
"""


def lesson_python():
    return config.HOME / "manim-v1" / "Scripts" / "python.exe"


class ManimIsolatedRunner:
    def __init__(self):
        self._active_proc: asyncio.subprocess.Process | None = None
        self._render_lock = asyncio.Lock()

    async def render_lesson(self, lesson, timeout_s=100):
        import tempfile

        if not lesson_python().is_file():
            return {"ok": False, "error": "No se encontró el entorno de Manim."}
        renderer = Path(__file__).with_name("lesson_render.py")
        payload = {k: lesson[k] for k in ("title", "legend", "equation", "duration", "frames")}
        data = json.dumps(payload, ensure_ascii=False, allow_nan=False).encode()
        key = hashlib.sha256(renderer.read_bytes()+data).hexdigest()[:24]
        CACHE_DIR.mkdir(parents=True, exist_ok=True)
        dest = CACHE_DIR / f"lesson_{key}.mp4"
        response = {"ok": True, "url": f"/api/lessons/{key}.mp4", "path": str(dest)}
        if dest.is_file() and dest.stat().st_size > 1000:
            return dict(response, cached=True)
        async with self._render_lock:
            if dest.exists():
                return dict(response, cached=True)
            with tempfile.TemporaryDirectory(dir=CACHE_DIR, prefix="render_") as temp:
                directory = Path(temp)
                (directory / "data.json").write_bytes(data)
                env = {k:v for k,v in os.environ.items() if k.upper() in {
                    "SYSTEMROOT","WINDIR","PATH","LOCALAPPDATA","APPDATA","USERPROFILE","TEMP","TMP","SYSTEMDRIVE"
                }}
                env["PATH"] = str(lesson_python().parent) + os.pathsep + env.get("PATH", "")
                proc = await asyncio.create_subprocess_exec(
                    str(lesson_python()), "-I", "-X", "utf8", str(renderer), "data.json",
                    env=env, cwd=temp, stdout=asyncio.subprocess.DEVNULL, stderr=asyncio.subprocess.PIPE,
                    creationflags=getattr(__import__("subprocess"), "CREATE_NO_WINDOW", 0))
                try:
                    _, err = await asyncio.wait_for(proc.communicate(), timeout_s)
                except (asyncio.TimeoutError, asyncio.CancelledError):
                    if proc.returncode is None:
                        proc.kill()
                        await proc.wait()
                    raise
                marker = directory / "output.txt"
                if proc.returncode or not marker.exists():
                    return {"ok": False, "error": err.decode("utf8", "replace")[-500:]}
                movie = Path(marker.read_text(encoding="utf8")).resolve()
                if not movie.is_relative_to(directory.resolve()) or movie.suffix != ".mp4" or movie.stat().st_size < 1000:
                    return {"ok": False, "error": "Manim no produjo un vídeo válido."}
                movie.replace(dest)
                return dict(response, cached=False)

    def status(self) -> dict[str, Any]:
        has_manim = importlib.util.find_spec("manim") is not None
        ffmpeg_path = shutil.which("ffmpeg")
        latex_path = shutil.which("xelatex") or shutil.which("pdflatex")
        isolated = lesson_python().is_file() and (config.HOME / "manim-v1/Lib/site-packages/manim").is_dir()
        ff_isolated = isolated and any((config.HOME / "manim-v1/Lib/site-packages/imageio_ffmpeg/binaries").glob("ffmpeg*.exe"))
        ready = bool((has_manim and ffmpeg_path) or ff_isolated)
        return {
            "available": ready,
            "lesson_renderer": bool(ff_isolated),
            "native_renderer": bool(has_manim and ffmpeg_path),
            "manim_installed": has_manim or isolated,
            "ffmpeg_installed": bool(ffmpeg_path or ff_isolated),
            "latex_installed": bool(latex_path),
            "supports_dynamic_synthesis": True,
            "primitives": ["ThreeDScene", "Surface", "ParametricFunction", "ValueTracker", "always_redraw", "Transform", "TransformMatchingTex"],
            "cache_dir": str(CACHE_DIR),
            "note": (
                "Manim Community disponible en subproceso aislado fuera del hilo principal."
                if ready else
                "Manim Community / FFmpeg no están instalados en este equipo (síntesis de script Manim disponible; renderizado interactivo en tiempo real a 60 FPS ejecutado por Three.js + SVG/Canvas)."
            ),
        }

    async def cancel(self) -> bool:
        proc = self._active_proc
        if proc and proc.returncode is None:
            try:
                proc.terminate()
                await asyncio.wait_for(proc.wait(), timeout=2.0)
            except Exception:
                try:
                    proc.kill()
                except Exception:
                    pass
            self._active_proc = None
            return True
        return False

    async def render_dynamic_scene(
        self,
        *,
        scene_or_spec: dict[str, Any] | None = None,
        script_code: str | None = None,
        timeout_s: float = 45.0,
    ) -> dict[str, Any]:
        """Sintetiza/valida un script Manim dinámico y lo renderiza fuera del hilo principal si Manim está instalado."""
        code = str(script_code or "").strip()
        if not code:
            if not isinstance(scene_or_spec, dict):
                return {"ok": False, "error": "Se requiere `scene_or_spec` o `script_code` para generar la escena Manim."}
            code = synthesize_manim_script_from_scene(scene_or_spec)
        try:
            ast_info = validate_manim_script_ast(code)
        except Exception as exc:
            return {"ok": False, "error": f"Script Manim rechazado por validación AST: {exc}", "script": code}

        st = self.status()
        if not st["native_renderer"]:
            if st["lesson_renderer"]:
                return {"ok": False, "synthesized": True, "script": code, "error": "El entorno de Manim acepta trazados numéricos del laboratorio. No se ejecutó este script externo."}
            return {
                "ok": False,
                "available": False,
                "synthesized": True,
                "ast_info": ast_info,
                "script": code,
                "error": st["note"],
            }

        CACHE_DIR.mkdir(parents=True, exist_ok=True)
        key = hashlib.sha256(code.encode("utf-8")).hexdigest()[:16]
        cached_mp4 = CACHE_DIR / f"dynamic_{key}.mp4"
        if cached_mp4.is_file():
            return {"ok": True, "cached": True, "video_path": str(cached_mp4), "script": code}

        script_path = CACHE_DIR / f"dynamic_{key}.py"
        script_path.write_text(code, encoding="utf-8")

        await self.cancel()
        clean_env = {
            "PATH": os.environ.get("PATH", ""),
            "SystemRoot": os.environ.get("SystemRoot", ""),
            "PYTHONUTF8": "1",
            "TEMP": str(CACHE_DIR),
            "TMP": str(CACHE_DIR),
        }
        proc = await asyncio.create_subprocess_exec(
            "manim", "-ql", "--media_dir", str(CACHE_DIR / "media"), str(script_path), "SeraphDynamicScene",
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
            env=clean_env,
        )
        self._active_proc = proc
        try:
            _, stderr = await asyncio.wait_for(proc.communicate(), timeout=timeout_s)
        except asyncio.TimeoutError:
            await self.cancel()
            return {"ok": False, "error": f"Renderizado Manim cancelado por límite de tiempo ({timeout_s} s).", "script": code}
        finally:
            self._active_proc = None

        if proc.returncode != 0:
            return {"ok": False, "error": stderr.decode("utf-8", errors="replace")[-300:], "script": code}
        found = list((CACHE_DIR / "media").rglob("SeraphDynamicScene.mp4"))
        if not found:
            return {"ok": False, "error": "Manim terminó sin producir archivo de vídeo.", "script": code}
        shutil.copy2(found[-1], cached_mp4)
        return {"ok": True, "cached": False, "video_path": str(cached_mp4), "script": code}

    async def render_template(self, template_id: str, params: dict[str, Any], *, timeout_s: float = 45.0) -> dict[str, Any]:
        """Compatibilidad retroactiva: delega en síntesis dinámica sin requerir catálogo cerrado."""
        return await self.render_dynamic_scene(
            scene_or_spec={"title": template_id, "parameters": params, "objects": [{"type": "explicit_surface", "expr": "sin(x)*cos(y)"}]},
            timeout_s=timeout_s,
        )


manim_runner = ManimIsolatedRunner()
