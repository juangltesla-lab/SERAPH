"""Diagnóstico multiplataforma (Windows PC / Linux / Raspberry Pi 5 ARM64) para SERAPH DROID.
Nunca imprime valores de credenciales ni secretos de .env.
"""
from __future__ import annotations

import importlib
import json
import os
import platform
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def main() -> int:
    report = {
        "platform": platform.platform(),
        "machine": platform.machine(),
        "python": sys.version.split()[0],
        "is_arm64": platform.machine().lower() in {"aarch64", "arm64"},
        "env_file_exists": (ROOT / ".env").is_file(),
        "aladin_vendored": (ROOT / "app" / "static" / "vendor" / "aladin" / "aladin.js").is_file(),
        "node_available": shutil.which("node") is not None,
        "katex_ok": False,
        "python_libs": {},
    }
    for mod in ("fastapi", "uvicorn", "httpx", "numpy", "sympy", "astropy", "pint", "PIL"):
        try:
            m = importlib.import_module(mod)
            report["python_libs"][mod] = getattr(m, "__version__", "ok")
        except Exception as exc:
            report["python_libs"][mod] = f"MISSING ({type(exc).__name__})"

    if report["node_available"]:
        try:
            proc = subprocess.run(
                ["node", str(ROOT / "app" / "math.cjs")],
                input=json.dumps([{"latex": r"G_{\mu\nu} = \frac{8\pi G}{c^4} T_{\mu\nu}", "block": True}]),
                text=True,
                capture_output=True,
                timeout=10,
                check=True,
            )
            res = json.loads(proc.stdout)
            report["katex_ok"] = bool(res and res[0].get("valid"))
        except Exception as exc:
            report["katex_error"] = str(exc)[:120]

    print(json.dumps(report, indent=2, ensure_ascii=False))
    critical_ok = (
        report["aladin_vendored"]
        and report["katex_ok"]
        and not any(str(v).startswith("MISSING") for v in report["python_libs"].values())
    )
    return 0 if critical_ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
