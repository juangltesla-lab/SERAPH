"""Adaptador aislado y seguro para renderizado opcional con Manim Community (Sección 5).

Política de seguridad y rendimiento:
- NUNCA ejecuta código Python arbitrario generado por el LLM. Solo admite plantillas parametrizadas verificadas.
- Se ejecuta en subproceso aislado con límite de tiempo (`timeout_s=45`), cancelación limpia y caché en disco.
- Declara honestamente si Manim Community / FFmpeg están instalados en el sistema; si no lo están,
  SERAPH utiliza de inmediato el motor interactivo SVG/Canvas/Three.js de 60 FPS sin bloquear el hilo principal.
"""
from __future__ import annotations

import asyncio
import hashlib
import importlib.util
import json
import shutil
from pathlib import Path
from typing import Any

from .. import config

CACHE_DIR = config.DATA / "manim_cache"

APPROVED_TEMPLATES: dict[str, str] = {
    "binomial_square": """
from manim import *
class SeraphScene(Scene):
    def construct(self):
        a, b = {a}, {b}
        sq_a = Square(side_length=a*0.5, color=TEAL, fill_opacity=0.45)
        lbl = MathTex(r"(a+b)^2 = a^2 + 2ab + b^2").to_edge(UP)
        self.play(Write(lbl), Create(sq_a))
        self.wait(1)
""",
    "pythagorean_rearrangement": """
from manim import *
class SeraphScene(Scene):
    def construct(self):
        lbl = MathTex(r"a^2 + b^2 = c^2").to_edge(UP)
        tri = Polygon([0,0,0], [{a}*0.6,0,0], [0,{b}*0.6,0], color=GOLD, fill_opacity=0.4)
        self.play(Write(lbl), Create(tri))
        self.wait(1)
""",
}


class ManimIsolatedRunner:
    def __init__(self):
        self._active_proc: asyncio.subprocess.Process | None = None

    def status(self) -> dict[str, Any]:
        has_manim = importlib.util.find_spec("manim") is not None
        ffmpeg_path = shutil.which("ffmpeg")
        latex_path = shutil.which("xelatex") or shutil.which("pdflatex")
        ready = bool(has_manim and ffmpeg_path)
        return {
            "available": ready,
            "manim_installed": has_manim,
            "ffmpeg_installed": bool(ffmpeg_path),
            "latex_installed": bool(latex_path),
            "approved_templates": list(APPROVED_TEMPLATES.keys()),
            "cache_dir": str(CACHE_DIR),
            "note": (
                "Manim Community disponible en proceso aislado."
                if ready else
                "Manim Community / FFmpeg no instalados en este portátil; SERAPH Math Studio opera en tiempo real con SVG/Canvas/Three.js + SymPy."
            ),
        }

    def _cache_key(self, template_id: str, params: dict[str, Any]) -> str:
        raw = json.dumps({"t": template_id, "p": params}, sort_keys=True)
        return hashlib.sha256(raw.encode("utf-8")).hexdigest()[:16]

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

    async def render_template(self, template_id: str, params: dict[str, Any], *, timeout_s: float = 45.0) -> dict[str, Any]:
        st = self.status()
        if template_id not in APPROVED_TEMPLATES:
            return {"ok": False, "error": f"Plantilla '{template_id}' no autorizada. No se ejecuta código arbitrario."}
        if not st["available"]:
            return {"ok": False, "available": False, "error": st["note"]}

        CACHE_DIR.mkdir(parents=True, exist_ok=True)
        key = self._cache_key(template_id, params)
        cached_mp4 = CACHE_DIR / f"{template_id}_{key}.mp4"
        if cached_mp4.is_file():
            return {"ok": True, "cached": True, "video_path": str(cached_mp4)}

        safe_a = max(0.5, min(8.0, float(params.get("a", 3.0))))
        safe_b = max(0.5, min(8.0, float(params.get("b", 2.0))))
        script_path = CACHE_DIR / f"{template_id}_{key}.py"
        script_path.write_text(APPROVED_TEMPLATES[template_id].format(a=safe_a, b=safe_b), encoding="utf-8")

        await self.cancel()
        proc = await asyncio.create_subprocess_exec(
            "manim", "-ql", "--media_dir", str(CACHE_DIR / "media"), str(script_path), "SeraphScene",
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
        )
        self._active_proc = proc
        try:
            _, stderr = await asyncio.wait_for(proc.communicate(), timeout=timeout_s)
        except asyncio.TimeoutError:
            await self.cancel()
            return {"ok": False, "error": f"Renderizado Manim cancelado por límite de tiempo ({timeout_s} s)."}
        finally:
            self._active_proc = None

        if proc.returncode != 0:
            return {"ok": False, "error": stderr.decode("utf-8", errors="replace")[-240:]}
        found = list((CACHE_DIR / "media").rglob("SeraphScene.mp4"))
        if not found:
            return {"ok": False, "error": "Manim terminó sin producir archivo de vídeo."}
        shutil.copy2(found[-1], cached_mp4)
        return {"ok": True, "cached": False, "video_path": str(cached_mp4)}


manim_runner = ManimIsolatedRunner()
