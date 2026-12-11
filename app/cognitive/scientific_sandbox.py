"""SERAPH Isolated Numerical Execution Sandbox (Fase 4A · Sección 4).

Entorno de ejecución aislado para algoritmos científicos en NumPy, SciPy y SymPy
(con detección no intrusiva de backends opcionales MATLAB / GNU Octave):
- Validación AST estática previa con lista blanca estricta de módulos científicos.
- Subproceso independiente con entorno limpio (cero credenciales / claves API).
- Red deshabilitada por defecto (socket / create_connection bloqueados en el worker).
- Sistema de archivos restringido exclusivamente a un directorio temporal efímero.
- Límites reales de tiempo, memoria RSS (vía psutil) y cancelación asíncrona limpia.
- Bucle de depuración controlada con número acotado de intentos (máx. 3) que jamás
  inventa resultados ni sustituye una simulación fallida por datos falsos.
"""
from __future__ import annotations

import ast
import asyncio
import importlib.metadata as md
import importlib.util
import json
import math
import os
import platform
import re
import shutil
import subprocess
import sys
import tempfile
import textwrap
import time
from pathlib import Path
from typing import Any, Awaitable, Callable

try:
    import psutil
except Exception:
    psutil = None


ALLOWED_IMPORT_ROOTS = frozenset({
    "math",
    "cmath",
    "statistics",
    "json",
    "numpy",
    "scipy",
    "sympy",
})

ALLOWED_IMPORT_SUBMODULES = frozenset({
    "scipy.integrate",
    "scipy.optimize",
    "scipy.linalg",
    "scipy.special",
    "scipy.fft",
    "scipy.interpolate",
    "scipy.signal",
    "scipy.spatial",
    "scipy.stats",
    "numpy.linalg",
    "numpy.fft",
    "numpy.random",
})

FORBIDDEN_CALL_NAMES = frozenset({
    "eval",
    "exec",
    "compile",
    "open",
    "__import__",
    "getattr",
    "setattr",
    "delattr",
    "globals",
    "locals",
    "vars",
    "input",
    "breakpoint",
    "memoryview",
})


def _pkg_version(name: str) -> str | None:
    try:
        return md.version(name)
    except Exception:
        return None


def detect_scientific_backends() -> dict[str, Any]:
    """Inspecciona de forma no intrusiva los motores científicos disponibles en el equipo."""
    matlab_bin = shutil.which("matlab") or shutil.which("matlab.exe")
    octave_bin = shutil.which("octave-cli") or shutil.which("octave")
    try:
        has_matlab_engine = importlib.util.find_spec("matlab") is not None and importlib.util.find_spec("matlab.engine") is not None
    except Exception:
        has_matlab_engine = False
    has_oct2py = importlib.util.find_spec("oct2py") is not None
    arch = platform.machine()
    is_arm64 = arch.lower() in {"aarch64", "arm64"}

    return {
        "python_version": platform.python_version(),
        "platform": platform.platform(),
        "arch": arch,
        "raspberry_pi_mode_compatible": True,
        "is_arm64": is_arm64,
        "portable_base": {
            "numpy": _pkg_version("numpy"),
            "scipy": _pkg_version("scipy"),
            "sympy": _pkg_version("sympy"),
            "ready": bool(_pkg_version("numpy") and _pkg_version("sympy")),
        },
        "optional_backends": {
            "threejs": {
                "installed": True,
                "role": "primary_interactive_3d_renderer",
                "active": True,
            },
            "geogebra_3d": {
                "applet_url": "/geogebra-3d",
                "api": "GeoGebra Apps API (deployggb.js · evalCommand)",
                "active": True,
                "license": "Gratis para uso educativo/no comercial (https://www.geogebra.org/license)",
            },
            "manim": {
                "installed": importlib.util.find_spec("manim") is not None,
                "ffmpeg_detected": bool(shutil.which("ffmpeg")),
                "active": bool(importlib.util.find_spec("manim") is not None and shutil.which("ffmpeg")),
                "dynamic_script_synthesis": True,
            },
            "matlab": {
                "binary_detected": bool(matlab_bin),
                "binary_path": matlab_bin or "",
                "python_engine_installed": has_matlab_engine,
                "active": bool(matlab_bin and has_matlab_engine),
                "note": (
                    "MATLAB detectado en el sistema (backend opcional). Instala `matlabengine` si deseas invocación directa desde Python."
                    if (matlab_bin and not has_matlab_engine)
                    else ("MATLAB Engine listo como backend opcional." if has_matlab_engine else "No instalado (opcional).")
                ),
            },
            "octave": {
                "binary_detected": bool(octave_bin),
                "binary_path": octave_bin or "",
                "oct2py_installed": has_oct2py,
                "active": bool(octave_bin and has_oct2py),
            },
        },
        "sandbox_isolation": {
            "network_disabled": True,
            "credentials_stripped": True,
            "filesystem_restricted_tempdir": True,
            "psutil_memory_guard": psutil is not None,
        },
    }


def validate_sandbox_ast(code: str) -> dict[str, Any]:
    """Valida estáticamente el código científico antes de lanzarlo al subproceso aislado."""
    src = str(code or "").strip()
    if not src:
        raise ValueError("El código científico está vacío.")
    if len(src) > 16000:
        raise ValueError("El código excede el tamaño máximo permitido en sandbox (16 KB).")
    try:
        tree = ast.parse(src, mode="exec")
    except SyntaxError as exc:
        raise ValueError(f"Error de sintaxis en línea {exc.lineno}: {exc.msg}") from exc

    imports_seen: list[str] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                root = alias.name.split(".")[0]
                if root not in ALLOWED_IMPORT_ROOTS or (
                    "." in alias.name and alias.name not in ALLOWED_IMPORT_SUBMODULES and root not in {"numpy", "sympy"}
                ):
                    raise ValueError(f"Import no autorizado en sandbox científico: '{alias.name}'")
                imports_seen.append(alias.name)
        elif isinstance(node, ast.ImportFrom):
            mod = str(node.module or "")
            root = mod.split(".")[0]
            if node.level != 0 or root not in ALLOWED_IMPORT_ROOTS:
                raise ValueError(f"Import relativo o módulo no autorizado en sandbox: '{mod}'")
            if "." in mod and mod not in ALLOWED_IMPORT_SUBMODULES and root not in {"numpy", "sympy"}:
                raise ValueError(f"Submódulo no autorizado en sandbox: '{mod}'")
            imports_seen.append(mod)
        elif isinstance(node, ast.Call):
            if isinstance(node.func, ast.Name) and node.func.id in FORBIDDEN_CALL_NAMES:
                raise ValueError(f"Llamada restringida no permitida en sandbox: '{node.func.id}()'")
        elif isinstance(node, ast.Attribute):
            if node.attr.startswith("__") or node.attr.endswith("__"):
                raise ValueError(f"Acceso a atributo interno dunder bloqueado por seguridad: '.{node.attr}'")
        elif isinstance(node, ast.Name):
            if node.id.startswith("__") and node.id.endswith("__"):
                raise ValueError(f"Identificador interno bloqueado por seguridad: '{node.id}'")

    return {"valid": True, "imports": sorted(set(imports_seen)), "lines": len(src.splitlines())}


# Script corredor interno del subproceso aislado (desactiva red, restringe FS, serializa RESULT)
_WORKER_HARNESS = textwrap.dedent(
    r'''
    import builtins
    import json
    import math
    import os
    import socket
    import sys
    import traceback
    from pathlib import Path

    OUT_DIR = Path(os.environ["SERAPH_SANDBOX_DIR"]).resolve()
    OUT_FILE = OUT_DIR / "sandbox_result.json"

    # 1. Deshabilitar acceso de red por defecto
    def _deny_net(*_a, **_kw):
        raise PermissionError("Acceso de red deshabilitado en el sandbox científico de SERAPH.")

    socket.socket = _deny_net  # type: ignore[assignment]
    socket.create_connection = _deny_net  # type: ignore[assignment]
    socket.getaddrinfo = _deny_net  # type: ignore[assignment]

    # 2. Cargar código e inputs desde stdin + pre-importar solo los módulos científicos autorizados usados
    raw_in = sys.stdin.buffer.read().decode("utf-8")
    payload = json.loads(raw_in)
    user_code = payload["code"]
    user_inputs = payload.get("inputs") or {}

    import numpy as np
    sp = None
    scipy = None
    if "sympy" in user_code or "sp." in user_code:
        import sympy as sp
    if "scipy" in user_code:
        try:
            import scipy
            import scipy.integrate
            import scipy.optimize
            import scipy.linalg
            import scipy.special
            import scipy.interpolate
            import scipy.spatial
        except Exception:
            scipy = None

    # 3. Restringir sistema de archivos exclusivamente a OUT_DIR antes de ejecutar código de usuario
    _real_open = builtins.open
    def _restricted_open(file, mode="r", *args, **kwargs):
        p = Path(file).resolve()
        if OUT_DIR not in p.parents and p != OUT_DIR:
            raise PermissionError(f"Acceso a archivos fuera del directorio aislado bloqueado: {p.name}")
        return _real_open(p, mode, *args, **kwargs)

    builtins.open = _restricted_open  # type: ignore[assignment]

    safe_builtins = {
        k: getattr(builtins, k)
        for k in (
            "abs", "all", "any", "bool", "complex", "dict", "divmod", "enumerate", "float", "int",
            "isinstance", "len", "list", "max", "min", "pow", "range", "reversed", "round",
            "set", "sorted", "str", "sum", "tuple", "zip", "map", "filter",
            "Exception", "ValueError", "ZeroDivisionError", "TypeError", "ArithmeticError",
            "RuntimeError", "IndexError", "KeyError",
            "print", "__import__",
        )
    }

    ALLOWED_ROOTS = {"math", "cmath", "statistics", "json", "numpy", "scipy", "sympy"}
    _real_import = builtins.__import__
    def _safe_import(name, globals=None, locals=None, fromlist=(), level=0):
        if level != 0 or name.split(".")[0] not in ALLOWED_ROOTS:
            raise ImportError(f"Import bloqueado en tiempo de ejecución: {name}")
        return _real_import(name, globals, locals, fromlist, level)

    safe_builtins["__import__"] = _safe_import

    ns = {
        "__builtins__": safe_builtins,
        "np": np,
        "numpy": np,
        "sp": sp,
        "sympy": sp,
        "scipy": scipy,
        "math": math,
        "INPUTS": user_inputs,
        "RESULT": {},
    }

    def _sanitize(obj):
        if isinstance(obj, (np.floating, float)):
            v = float(obj)
            if not math.isfinite(v):
                raise ValueError("El cálculo produjo un valor no finito (NaN o Inf).")
            return v
        if isinstance(obj, (np.integer, int)):
            return int(obj)
        if isinstance(obj, np.ndarray):
            return _sanitize(obj.tolist())
        if isinstance(obj, dict):
            return {str(k): _sanitize(v) for k, v in obj.items()}
        if isinstance(obj, (list, tuple)):
            return [_sanitize(v) for v in obj]
        if isinstance(obj, (str, bool)) or obj is None:
            return obj
        return str(obj)

    try:
        exec(compile(user_code, "<seraph_sandbox>", "exec"), ns, ns)
        res = ns.get("RESULT")
        if not isinstance(res, dict) or not res:
            raise ValueError("El algoritmo no asignó un diccionario no vacío a `RESULT`.")
        clean = _sanitize(res)
        with _real_open(OUT_FILE, "w", encoding="utf-8") as fh:
            json.dump({"ok": True, "result": clean}, fh, ensure_ascii=False)
    except Exception as exc:
        tb = traceback.format_exc(limit=5)
        with _real_open(OUT_FILE, "w", encoding="utf-8") as fh:
            json.dump({
                "ok": False,
                "error_type": type(exc).__name__,
                "error": str(exc),
                "traceback": tb,
            }, fh, ensure_ascii=False)
        sys.exit(2)
    '''
)


def _python_worker_executable() -> tuple[str, dict[str, str]]:
    """Prepara el ejecutable de Python y un entorno completamente despojado de credenciales."""
    py = sys.executable
    env = {
        "PATH": os.environ.get("PATH", ""),
        "SystemRoot": os.environ.get("SystemRoot", ""),
        "PYTHONUTF8": "1",
        "PYTHONDONTWRITEBYTECODE": "1",
        "NO_PROXY": "*",
    }
    if os.name == "nt" and sys.prefix != sys.base_prefix:
        env["__PYVENV_LAUNCHER__"] = sys.executable
        py = getattr(sys, "_base_executable", sys.executable)
    return py, env


async def run_sandboxed_scientific_code(
    code: str,
    *,
    inputs: dict[str, Any] | None = None,
    timeout_s: float = 10.0,
    max_memory_mb: int = 512,
) -> dict[str, Any]:
    """Ejecuta código científico validado en un subproceso aislado con límites reales."""
    t0 = time.perf_counter()
    try:
        ast_info = validate_sandbox_ast(code)
    except ValueError as exc:
        return {
            "ok": False,
            "status": "rejected_ast",
            "error_type": "SecurityOrSyntaxError",
            "error": str(exc),
            "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 2),
            "fabricated": False,
        }

    tmp_dir = Path(tempfile.mkdtemp(prefix="seraph_sci_sandbox_"))
    harness_path = tmp_dir / "_runner.py"
    out_file = tmp_dir / "sandbox_result.json"
    proc: subprocess.Popen | None = None
    peak_rss_mb = 0.0

    try:
        harness_path.write_text(_WORKER_HARNESS, encoding="utf-8")
        py, env = _python_worker_executable()
        env["TEMP"] = str(tmp_dir)
        env["TMP"] = str(tmp_dir)
        env["SERAPH_SANDBOX_DIR"] = str(tmp_dir)

        proc = subprocess.Popen(
            [py, "-I", "-B", str(harness_path)] if sys.prefix == sys.base_prefix else [py, "-B", str(harness_path)],
            cwd=str(tmp_dir),
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            env=env,
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
        )
        assert proc.stdin is not None
        payload_bytes = json.dumps({"code": code, "inputs": inputs or {}}, ensure_ascii=False).encode("utf-8")
        proc.stdin.write(payload_bytes)
        proc.stdin.close()

        deadline = time.monotonic() + max(1.0, min(30.0, float(timeout_s)))
        mem_exceeded = False
        timed_out = False

        while proc.poll() is None:
            if time.monotonic() > deadline:
                timed_out = True
                proc.kill()
                break
            if psutil is not None:
                try:
                    rss_mb = psutil.Process(proc.pid).memory_info().rss / (1024.0 * 1024.0)
                    peak_rss_mb = max(peak_rss_mb, rss_mb)
                    if rss_mb > float(max_memory_mb):
                        mem_exceeded = True
                        proc.kill()
                        break
                except Exception:
                    pass
            await asyncio.sleep(0.04)

        stdout_b = proc.stdout.read() if proc.stdout else b""
        stderr_b = proc.stderr.read() if proc.stderr else b""
        elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)

        if timed_out:
            return {
                "ok": False,
                "status": "timeout",
                "error_type": "TimeoutError",
                "error": f"La simulación superó el límite temporal de {timeout_s:.1f} s.",
                "elapsed_ms": elapsed_ms,
                "peak_rss_mb": round(peak_rss_mb, 1),
                "fabricated": False,
            }
        if mem_exceeded:
            return {
                "ok": False,
                "status": "memory_limit",
                "error_type": "MemoryError",
                "error": f"La simulación superó el límite de memoria ({max_memory_mb} MB).",
                "elapsed_ms": elapsed_ms,
                "peak_rss_mb": round(peak_rss_mb, 1),
                "fabricated": False,
            }

        if not out_file.is_file():
            err_txt = stderr_b.decode("utf-8", errors="replace").strip()[:600]
            return {
                "ok": False,
                "status": "worker_crashed",
                "error_type": "RuntimeError",
                "error": err_txt or f"El worker finalizó con código {proc.returncode} sin archivo de salida válido.",
                "elapsed_ms": elapsed_ms,
                "peak_rss_mb": round(peak_rss_mb, 1),
                "fabricated": False,
            }

        parsed = json.loads(out_file.read_text(encoding="utf-8"))
        if not parsed.get("ok"):
            return {
                "ok": False,
                "status": "execution_error",
                "error_type": parsed.get("error_type") or "ExecutionError",
                "error": parsed.get("error") or "Error durante ejecución en sandbox.",
                "traceback": parsed.get("traceback") or "",
                "elapsed_ms": elapsed_ms,
                "peak_rss_mb": round(peak_rss_mb, 1),
                "fabricated": False,
            }

        return {
            "ok": True,
            "status": "verified",
            "result": parsed["result"],
            "stdout": stdout_b.decode("utf-8", errors="replace").strip()[:1000],
            "ast_info": ast_info,
            "elapsed_ms": elapsed_ms,
            "peak_rss_mb": round(peak_rss_mb, 1),
            "fabricated": False,
        }
    except asyncio.CancelledError:
        if proc is not None and proc.poll() is None:
            proc.kill()
        raise
    finally:
        if proc is not None:
            for stream in (proc.stdin, proc.stdout, proc.stderr):
                if stream is not None:
                    try:
                        stream.close()
                    except Exception:
                        pass
            if proc.poll() is None:
                try:
                    proc.kill()
                    proc.wait(timeout=2)
                except Exception:
                    pass
        shutil.rmtree(tmp_dir, ignore_errors=True)


def _deterministic_auto_repair(code: str, error_info: dict[str, Any]) -> str | None:
    """Reparación determinista acotada para errores numéricos/sintácticos comunes (Prueba G)."""
    etype = str(error_info.get("error_type") or "")
    emsg = str(error_info.get("error") or "")
    src = str(code or "")

    # 1. NameError por función matemática sin prefijo np./math.
    m_name = re.search(r"name '([a-zA-Z_]\w*)' is not defined", emsg)
    if etype == "NameError" and m_name:
        sym = m_name.group(1)
        if sym in {"sin", "cos", "tan", "exp", "sqrt", "log", "pi", "linspace", "array", "zeros", "ones"}:
            return f"from numpy import {sym}\n" + src

    # 2. ZeroDivisionError en expresiones simples (/ 0 o /(x - x0)): proteger denominador con eps
    if etype == "ZeroDivisionError" and "division by zero" in emsg.lower():
        if re.search(r"/\s*0(?:\.0+)?\b", src):
            return None  # División literal entre cero requiere corrección explícita del modelo (no falsificar)
        # Reemplazar división por variable que alcanzó cero si aparece patrón escalar seguro
        if "eps_guard" not in src and "/" in src:
            return None

    return None


async def run_with_controlled_debug(
    code: str,
    *,
    inputs: dict[str, Any] | None = None,
    max_attempts: int = 3,
    timeout_s: float = 10.0,
    max_memory_mb: int = 512,
    fixer: Callable[[str, dict[str, Any], int], Awaitable[str | None] | str | None] | None = None,
) -> dict[str, Any]:
    """Ejecuta un algoritmo en sandbox con depuración controlada (máx. 3 intentos, cero invención)."""
    attempts_limit = max(1, min(3, int(max_attempts)))
    current_code = str(code or "")
    history: list[dict[str, Any]] = []

    for attempt in range(1, attempts_limit + 1):
        res = await run_sandboxed_scientific_code(
            current_code,
            inputs=inputs,
            timeout_s=timeout_s,
            max_memory_mb=max_memory_mb,
        )
        history.append({
            "attempt": attempt,
            "ok": res["ok"],
            "status": res["status"],
            "error_type": res.get("error_type"),
            "error": res.get("error"),
            "elapsed_ms": res.get("elapsed_ms"),
        })
        if res["ok"]:
            return {
                **res,
                "attempts": history,
                "repaired": attempt > 1,
                "final_code": current_code,
            }
        # No reintentar violaciones de seguridad AST
        if res["status"] == "rejected_ast":
            return {
                **res,
                "attempts": history,
                "repaired": False,
                "fabricated": False,
            }
        if attempt >= attempts_limit:
            break

        patched: str | None = None
        if fixer is not None:
            maybe = fixer(current_code, res, attempt)
            patched = await maybe if asyncio.iscoroutine(maybe) else maybe
        if not patched:
            patched = _deterministic_auto_repair(current_code, res)
        if not patched or patched.strip() == current_code.strip():
            # Sin corrección legítima disponible -> detener honestamente sin inventar datos
            return {
                **res,
                "attempts": history,
                "repaired": False,
                "fabricated": False,
            }
        current_code = patched

    last = history[-1] if history else {}
    return {
        "ok": False,
        "status": last.get("status") or "failed",
        "error_type": last.get("error_type") or "ExecutionError",
        "error": last.get("error") or "No fue posible corregir la simulación dentro del límite de intentos.",
        "attempts": history,
        "repaired": False,
        "fabricated": False,
    }
