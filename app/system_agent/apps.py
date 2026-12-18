"""Administrador de aplicaciones, ventanas Win32, espacios de trabajo y orquestación científica (Secciones 28.2, 28.4, 28.5).

Reglas de seguridad y honestidad:
- Descubre realmente qué herramientas y aplicaciones están instaladas en Windows; JAMÁS simula compatibilidad con software ausente.
- Para cerrar ventanas utiliza `WM_CLOSE` (cierre normal para que el usuario decida sobre cambios sin guardar); jamás termina procesos indiscriminadamente.
- Valida toda acción mediante `PermissionManager` antes de interactuar con el sistema operativo.
"""
from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import TYPE_CHECKING, Any

from .permissions import AuthorityLevel, PermissionDeniedError, PermissionManager

if TYPE_CHECKING:
    from .files import AuthorizedFileManager

_KNOWN_TOOL_PROBES: dict[str, dict[str, Any]] = {
    "python": {"cmds": ["python", "python3", "py"], "extra_paths": [sys.executable]},
    "git": {"cmds": ["git"], "extra_paths": [r"C:\Program Files\Git\cmd\git.exe"]},
    "vscode": {
        "cmds": ["code", "code.cmd"],
        "extra_paths": [
            str(Path(os.getenv("LOCALAPPDATA") or "") / "Programs" / "Microsoft VS Code" / "Code.exe"),
            r"C:\Program Files\Microsoft VS Code\Code.exe",
        ],
    },
    "obsidian": {
        "cmds": ["obsidian"],
        "extra_paths": [
            str(Path(os.getenv("LOCALAPPDATA") or "") / "Programs" / "obsidian" / "Obsidian.exe"),
            str(Path(os.getenv("LOCALAPPDATA") or "") / "Obsidian" / "Obsidian.exe"),
        ],
    },
    "jupyter": {"cmds": ["jupyter", "jupyter-lab", "jupyter-notebook"], "extra_paths": [str(Path(sys.executable).parent / "jupyter.exe")]},
    "matlab": {"cmds": ["matlab"], "extra_paths": [r"C:\Program Files\MATLAB"]},
    "vivado": {"cmds": ["vivado"], "extra_paths": [r"C:\Xilinx\Vivado"]},
    "arduino_ide": {"cmds": ["arduino-ide", "arduino"], "extra_paths": [str(Path(os.getenv("LOCALAPPDATA") or "") / "Programs" / "Arduino IDE" / "Arduino IDE.exe")]},
    "powershell": {"cmds": ["pwsh", "powershell"], "extra_paths": [r"C:\Windows\System32\WindowsPowerShell\v1.0\powershell.exe"]},
    "notepad": {"cmds": ["notepad"], "extra_paths": [r"C:\Windows\System32\notepad.exe"]},
    "explorer": {"cmds": ["explorer"], "extra_paths": [r"C:\Windows\explorer.exe"]},
}

# Procesos críticos del sistema operativo que jamás deben cerrarse ni alterarse
_PROTECTED_PROCESSES = frozenset(
    {
        "system", "registry", "smss.exe", "csrss.exe", "wininit.exe",
        "services.exe", "lsass.exe", "svchost.exe", "winlogon.exe",
        "dwm.exe", "explorer.exe", "memory compression",
    }
)


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


class WindowsAppManager:
    """Descubrimiento real de capacidades, gestión de ventanas Win32, workspaces y ejecución científica."""

    def __init__(self, permissions: PermissionManager, files: AuthorizedFileManager | None = None):
        self.permissions = permissions
        self.files = files
        self.workspaces_path = permissions.state_dir / "workspaces.json"
        self._caps_cache: tuple[float, dict[str, Any] | None] = (0.0, None)

    def discover_capabilities(self, *, origin: str = "user", force_refresh: bool = False) -> dict[str, Any]:
        """Descubre realmente qué herramientas científicas, apps y APIs de Windows están disponibles en este equipo (con caché TTL de 30s)."""
        self.permissions.authorize("os.discover_capabilities", AuthorityLevel.L1_OBSERVE, origin=origin, mutating=False)
        now_m = time.monotonic()
        if not force_refresh and self._caps_cache[1] is not None and (now_m - self._caps_cache[0]) < 30.0:
            return dict(self._caps_cache[1])
        tools: dict[str, dict[str, Any]] = {}
        for key, spec in _KNOWN_TOOL_PROBES.items():
            found_path = ""
            for cmd in spec["cmds"]:
                w = shutil.which(cmd)
                if w:
                    found_path = w
                    break
            if not found_path:
                for ep in spec["extra_paths"]:
                    if not ep:
                        continue
                    p = Path(ep)
                    if p.is_file():
                        found_path = str(p)
                        break
                    if p.is_dir():
                        # Directorio de instalación (p. ej. C:\Program Files\MATLAB\R2024a\bin\matlab.exe)
                        exe_name = f"{key}.exe"
                        matches = list(p.glob(f"*/bin/{exe_name}"))
                        if matches:
                            found_path = str(matches[0])
                            break
            tools[key] = {"available": bool(found_path), "path": found_path}

        # Bibliotecas científicas Python disponibles realmente
        py_libs: dict[str, bool] = {}
        for mod in ("numpy", "scipy", "sympy", "matplotlib", "psutil", "pyvista", "fastapi"):
            try:
                __import__(mod)
                py_libs[mod] = True
            except Exception:
                py_libs[mod] = False

        win32_apis = {
            "platform": sys.platform,
            "win32_user32": sys.platform == "win32",
            "powershell": tools["powershell"]["available"],
            "psutil": py_libs.get("psutil", False),
        }
        res_caps = {
            "ok": True,
            "tools": tools,
            "python_libraries": py_libs,
            "windows_apis": win32_apis,
            "discovered_utc": _utc_now(),
        }
        self._caps_cache = (time.monotonic(), dict(res_caps))
        return res_caps

    def list_windows(self, *, origin: str = "user") -> dict[str, Any]:
        """Enumera ventanas top-level visibles en Windows con sus coordenadas, proceso y HWND reales."""
        self.permissions.authorize("os.list_windows", AuthorityLevel.L1_OBSERVE, origin=origin, mutating=False)
        windows: list[dict[str, Any]] = []
        if sys.platform != "win32":
            return {"ok": True, "platform": sys.platform, "count": 0, "windows": windows}

        import ctypes
        from ctypes import wintypes

        user32 = ctypes.windll.user32
        try:
            import psutil
        except Exception:
            psutil = None  # type: ignore[assignment]

        EnumWindowsProc = ctypes.WINFUNCTYPE(wintypes.BOOL, wintypes.HWND, wintypes.LPARAM)

        def _cb(hwnd: int, _lp: int) -> bool:
            if not user32.IsWindowVisible(hwnd):
                return True
            length = user32.GetWindowTextLengthW(hwnd)
            if length <= 0:
                return True
            buf = ctypes.create_unicode_buffer(length + 1)
            user32.GetWindowTextW(hwnd, buf, length + 1)
            title = buf.value.strip()
            if not title:
                return True
            rect = wintypes.RECT()
            user32.GetWindowRect(hwnd, ctypes.byref(rect))
            pid = wintypes.DWORD(0)
            user32.GetWindowThreadProcessId(hwnd, ctypes.byref(pid))
            proc = ""
            if psutil is not None:
                try:
                    proc = psutil.Process(pid.value).name()
                except Exception:
                    proc = ""
            windows.append(
                {
                    "hwnd": int(hwnd),
                    "title": title,
                    "pid": int(pid.value),
                    "process": proc,
                    "bounds": {
                        "x": int(rect.left),
                        "y": int(rect.top),
                        "width": int(rect.right - rect.left),
                        "height": int(rect.bottom - rect.top),
                    },
                    "minimized": bool(user32.IsIconic(hwnd)),
                    "maximized": bool(user32.IsZoomed(hwnd)),
                }
            )
            return True

        user32.EnumWindows(EnumWindowsProc(_cb), 0)
        return {"ok": True, "platform": "win32", "count": len(windows), "windows": windows}

    def list_running_apps(self, *, limit: int = 40, origin: str = "user") -> dict[str, Any]:
        self.permissions.authorize("os.list_running_apps", AuthorityLevel.L1_OBSERVE, origin=origin, mutating=False)
        import psutil

        apps: list[dict[str, Any]] = []
        for proc in psutil.process_iter(["pid", "name", "memory_info", "cpu_percent", "status"]):
            try:
                info = proc.info
                mem_mb = round((info["memory_info"].rss / (1024 * 1024)) if info.get("memory_info") else 0.0, 2)
                apps.append(
                    {
                        "pid": int(info["pid"]),
                        "name": str(info.get("name") or ""),
                        "rss_mb": mem_mb,
                        "cpu_percent": float(info.get("cpu_percent") or 0.0),
                        "status": str(info.get("status") or ""),
                    }
                )
            except (psutil.NoSuchProcess, psutil.AccessDenied):
                continue
        apps.sort(key=lambda x: x["rss_mb"], reverse=True)
        return {"ok": True, "count": len(apps), "processes": apps[: max(1, min(120, int(limit)))]}

    def _inspect_hwnd_state(self, hwnd: int) -> dict[str, Any]:
        """Inspecciona el estado real Win32 de una ventana (minimizada, maximizada, primer plano y bounds)."""
        if sys.platform != "win32" or not hwnd:
            return {"exists": False, "window_state": "unknown", "is_foreground": False, "bounds": None}
        import ctypes
        import ctypes.wintypes as wt

        user32 = ctypes.windll.user32
        if not user32.IsWindow(hwnd):
            return {"exists": False, "window_state": "closed", "is_foreground": False, "bounds": None}
        is_min = bool(user32.IsIconic(hwnd))
        is_max = bool(user32.IsZoomed(hwnd))
        is_fg = int(user32.GetForegroundWindow()) == int(hwnd)
        rect = wt.RECT()
        user32.GetWindowRect(hwnd, ctypes.byref(rect))
        bounds = {
            "x": int(rect.left),
            "y": int(rect.top),
            "width": int(rect.right - rect.left),
            "height": int(rect.bottom - rect.top),
        }
        st = "minimized" if is_min else ("maximized" if is_max else "normal")
        return {"exists": True, "window_state": st, "is_foreground": is_fg, "bounds": bounds}

    def get_active_window(self, *, origin: str = "user") -> dict[str, Any]:
        """Identifica realmente la ventana y aplicación actualmente en primer plano en Windows (Sección 7)."""
        self.permissions.authorize("os.get_active_window", AuthorityLevel.L1_OBSERVE, origin=origin, mutating=False)
        if sys.platform != "win32":
            return {"ok": False, "error": "Solo disponible en Windows."}
        import ctypes
        import ctypes.wintypes as wt

        user32 = ctypes.windll.user32
        hwnd = int(user32.GetForegroundWindow() or 0)
        if not hwnd:
            return {"ok": False, "error": "No se detectó ventana activa en primer plano."}
        ln = user32.GetWindowTextLengthW(hwnd)
        buf = ctypes.create_unicode_buffer(ln + 1)
        user32.GetWindowTextW(hwnd, buf, ln + 1)
        pid = wt.DWORD()
        user32.GetWindowThreadProcessId(hwnd, ctypes.byref(pid))
        proc_name = ""
        try:
            proc_name = psutil.Process(int(pid.value)).name()
        except Exception:
            pass
        st = self._inspect_hwnd_state(hwnd)
        return {
            "ok": True,
            "verified": True,
            "hwnd": hwnd,
            "pid": int(pid.value),
            "process": proc_name,
            "title": buf.value.strip(),
            "window_state": st["window_state"],
            "is_foreground": True,
            "bounds": st["bounds"],
        }

    def launch_app(
        self,
        app_name: str,
        *,
        args: list[str] | None = None,
        cwd: str | None = None,
        wait_window_s: float = 2.6,
        origin: str = "user",
    ) -> dict[str, Any]:
        """Lanza una aplicación instalada y verifica la aparición real de su ventana Win32 (Sección 7)."""
        key = str(app_name or "").strip().lower()
        self.permissions.authorize("os.launch_app", AuthorityLevel.L2_DAILY_OP, origin=origin, target=key, mutating=True)
        caps = self.discover_capabilities(origin="user")["tools"]
        alias = {
            "code": "vscode",
            "vs code": "vscode",
            "visual studio code": "vscode",
            "bloc de notas": "notepad",
            "block de notas": "notepad",
            "arduino": "arduino_ide",
            "explorador": "explorer",
            "explorador de archivos": "explorer",
            "terminal": "powershell",
        }
        norm_key = alias.get(key, key)
        info = caps.get(norm_key)
        if not info or not info.get("available"):
            return {
                "ok": False,
                "verified": False,
                "window_verified": False,
                "app": norm_key,
                "available": False,
                "error": f"La aplicación '{app_name}' no está instalada o disponible en este equipo (no se simula ejecución).",
            }
        exe = info["path"]
        cmd = [exe] + [str(a) for a in (args or [])]
        work_dir = cwd
        if work_dir and not self.permissions.is_path_authorized(work_dir):
            raise PermissionDeniedError(
                f"Directorio de trabajo no autorizado: '{work_dir}'.",
                level=4,
                action="os.launch_app",
                reason="cwd_not_authorized",
            )

        expected_procs = {
            "notepad": ("notepad.exe",),
            "obsidian": ("obsidian.exe",),
            "vscode": ("code.exe",),
            "matlab": ("matlab.exe",),
            "arduino_ide": ("arduino ide.exe", "arduino.exe"),
            "explorer": ("explorer.exe",),
            "powershell": ("powershell.exe", "windowsterminal.exe", "pwsh.exe"),
        }.get(norm_key, (Path(exe).name.lower(),))

        before_hwnds: set[int] = set()
        gui_app = sys.platform == "win32" and norm_key in {"notepad", "obsidian", "vscode", "matlab", "arduino_ide", "explorer", "powershell"} and not args and wait_window_s > 0
        if gui_app:
            try:
                before_hwnds = {int(w["hwnd"]) for w in self.list_windows(origin="user")["windows"]}
            except Exception:
                before_hwnds = set()

        proc = subprocess.Popen(cmd, cwd=work_dir or None)
        matched_win: dict[str, Any] | None = None

        if gui_app:
            deadline = time.monotonic() + float(wait_window_s)
            while time.monotonic() < deadline:
                try:
                    wins = self.list_windows(origin="user")["windows"]
                except Exception:
                    wins = []
                # 1. Priorizar una ventana NUEVA del proceso esperado o del PID lanzado
                for w in wins:
                    pl = str(w.get("process") or "").lower()
                    if int(w["hwnd"]) not in before_hwnds and (int(w.get("pid") or 0) == int(proc.pid) or pl in expected_procs):
                        matched_win = w
                        break
                if matched_win:
                    break
                # 2. En Windows 11 apps single-instance (p. ej. Notepad con pestañas o Obsidian ya abierto) activan su ventana existente
                for w in wins:
                    pl = str(w.get("process") or "").lower()
                    if pl in expected_procs:
                        st = self._inspect_hwnd_state(int(w["hwnd"]))
                        if st["is_foreground"] or time.monotonic() > (deadline - 0.6):
                            matched_win = w
                            break
                if matched_win:
                    break
                time.sleep(0.12)

        win_verified = matched_win is not None
        if matched_win is not None:
            st = self._inspect_hwnd_state(int(matched_win["hwnd"]))
            return {
                "ok": True,
                "verified": True,
                "window_verified": True,
                "visible": st["window_state"] != "minimized",
                "stage": "visible" if st["window_state"] != "minimized" else "verified",
                "app": norm_key,
                "path": exe,
                "pid": int(matched_win.get("pid") or proc.pid),
                "hwnd": int(matched_win["hwnd"]),
                "process": str(matched_win.get("process") or expected_procs[0]),
                "window_title": str(matched_win.get("title") or norm_key),
                "bounds": st["bounds"] or matched_win.get("bounds"),
                "window_state": st["window_state"],
                "args": args or [],
            }
        # Si no es GUI o la ventana no confirmó dentro del timeout, reportar con honestidad `window_verified=False`
        return {
            "ok": not gui_app,
            "verified": not gui_app,
            "window_verified": False,
            "visible": False,
            "stage": "launched_unverified" if gui_app else "executed",
            "app": norm_key,
            "path": exe,
            "pid": int(proc.pid),
            "process": expected_procs[0],
            "args": args or [],
            "error": "" if not gui_app else f"Se inició el proceso de '{norm_key}' (PID {proc.pid}), pero no se confirmó una ventana visible en {wait_window_s:.1f}s.",
        }

    def control_window(
        self,
        target: str | int,
        action: str,
        *,
        bounds: dict[str, int] | None = None,
        origin: str = "user",
    ) -> dict[str, Any]:
        """Controla y VERIFICA una ventana real Win32: restore, minimize, maximize, focus, move_resize o request_close."""
        act = str(action or "").strip().lower()
        self.permissions.authorize("os.control_window", AuthorityLevel.L2_DAILY_OP, origin=origin, target=f"{target}:{act}", mutating=True)
        if sys.platform != "win32":
            return {"ok": False, "verified": False, "error": "Control de ventanas Win32 solo disponible en Windows."}

        import ctypes

        wins = self.list_windows(origin="user")["windows"]
        chosen: dict[str, Any] | None = None
        if isinstance(target, int) or (isinstance(target, str) and target.isdigit()):
            want_hwnd = int(target)
            chosen = next((w for w in wins if w["hwnd"] == want_hwnd), None)
        else:
            q = str(target or "").strip().lower()
            alias_q = {"bloc de notas": "notepad", "vs code": "code", "visual studio code": "code"}.get(q, q)
            if alias_q == "seraph":
                chosen = next((w for w in wins if w["title"].lower().startswith("seraph")
                               and "scientific intelligence system" in w["title"].lower()), None)
            else:
                chosen = next((w for w in wins if w["process"].lower().removesuffix(".exe") == alias_q), None)
                if not chosen:
                    chosen = next((w for w in wins if alias_q in w["title"].lower() or alias_q in w["process"].lower() or q in w["title"].lower()), None)

        if chosen is None:
            return {"ok": False, "verified": False, "error": f"No se encontró ventana visible que coincida con '{target}'."}

        hwnd = int(chosen["hwnd"])
        user32 = ctypes.windll.user32
        if act == "minimize":
            user32.ShowWindow(hwnd, 6)  # SW_MINIMIZE
        elif act == "maximize":
            user32.ShowWindow(hwnd, 3)  # SW_MAXIMIZE
        elif act == "restore":
            user32.ShowWindow(hwnd, 9)  # SW_RESTORE
        elif act == "focus":
            user32.ShowWindow(hwnd, 9)
            user32.BringWindowToTop(hwnd)
            user32.SetForegroundWindow(hwnd)
        elif act == "move_resize":
            if not bounds:
                raise ValueError("Se requiere `bounds` ({x, y, width, height}) para `move_resize`.")
            user32.ShowWindow(hwnd, 9)
            user32.MoveWindow(
                hwnd,
                int(bounds.get("x", 0)),
                int(bounds.get("y", 0)),
                max(240, int(bounds.get("width", 800))),
                max(200, int(bounds.get("height", 600))),
                True,
            )
        elif act == "request_close":
            if chosen["process"].lower() in _PROTECTED_PROCESSES:
                raise PermissionDeniedError(
                    f"No se permite solicitar cierre del proceso protegido del SO '{chosen['process']}'.",
                    level=5,
                    action="os.control_window",
                    reason="protected_os_process",
                )
            # WM_CLOSE = 0x0010 -> cierre cortés que respeta diálogos de cambios sin guardar
            user32.PostMessageW(hwnd, 0x0010, 0, 0)
        else:
            raise ValueError(f"Acción de ventana no soportada: '{act}'.")

        time.sleep(0.08)
        st = self._inspect_hwnd_state(hwnd)
        if act == "minimize":
            verified = st["window_state"] == "minimized"
        elif act == "maximize":
            verified = st["window_state"] == "maximized"
        elif act == "focus":
            verified = st["exists"] and st["is_foreground"]
        elif act == "restore":
            verified = st["exists"] and st["window_state"] != "minimized"
        elif act == "move_resize":
            verified = st["exists"] and st["bounds"] is not None and all(
                abs(st["bounds"][key] - int(bounds[key])) <= 12 for key in ("x", "y", "width", "height")
            )
        elif act == "request_close":
            verified = True  # WM_CLOSE enviado cortésmente (puede haber diálogo de guardar)
        else:
            verified = st["exists"]

        return {
            "ok": verified,
            "verified": verified,
            "hwnd": hwnd,
            "title": chosen["title"],
            "process": chosen["process"],
            "action": act,
            "window_state": st["window_state"],
            "is_foreground": st["is_foreground"],
            "bounds": bounds,
            "actual_bounds": st["bounds"],
        }

    def arrange_side_by_side(
        self,
        left_target: str | int,
        right_target: str | int,
        *,
        ratio: float = 0.5,
        origin: str = "user",
    ) -> dict[str, Any]:
        """Ubica dos ventanas reales lado a lado usando el área de trabajo real de Windows y verifica sus bounds (Sección 7)."""
        self.permissions.authorize("os.arrange_side_by_side", AuthorityLevel.L2_DAILY_OP, origin=origin, target=f"{left_target}|{right_target}", mutating=True)
        if sys.platform != "win32":
            return {"ok": False, "verified": False, "error": "Distribución lado a lado solo disponible en Windows."}
        import ctypes
        import ctypes.wintypes as wt

        user32 = ctypes.windll.user32
        work = wt.RECT()
        SPI_GETWORKAREA = 0x0030
        if not user32.SystemParametersInfoW(SPI_GETWORKAREA, 0, ctypes.byref(work), 0):
            work.left, work.top, work.right, work.bottom = 0, 0, 1280, 720

        total_w = max(640, int(work.right - work.left))
        total_h = max(400, int(work.bottom - work.top))
        clamped_ratio = max(0.25, min(0.75, float(ratio)))
        left_w = int(total_w * clamped_ratio)
        right_w = total_w - left_w

        left_bounds = {"x": int(work.left), "y": int(work.top), "width": left_w, "height": total_h}
        right_bounds = {"x": int(work.left + left_w), "y": int(work.top), "width": right_w, "height": total_h}

        res_left = self.control_window(left_target, "move_resize", bounds=left_bounds, origin=origin)
        res_right = self.control_window(right_target, "move_resize", bounds=right_bounds, origin=origin)
        ok_both = bool(res_left.get("verified")) and bool(res_right.get("verified"))
        if ok_both:
            try:
                user32.BringWindowToTop(int(res_left["hwnd"]))
            except Exception:
                pass
        return {
            "ok": ok_both,
            "verified": ok_both,
            "window_verified": ok_both,
            "left": res_left,
            "right": res_right,
            "hwnd": res_left.get("hwnd"),
            "title": res_left.get("title") or str(left_target),
            "process": res_left.get("process") or "",
            "window_state": "side_by_side",
            "actual_bounds": res_left.get("actual_bounds"),
            "error": "" if ok_both else f"No se pudieron posicionar ambas ventanas (izq={res_left.get('ok')}, der={res_right.get('ok')}).",
        }

    def open_document(self, path: Path | str, *, origin: str = "user") -> dict[str, Any]:
        resolved = Path(path).resolve()
        if not self.permissions.is_path_authorized(resolved):
            raise PermissionDeniedError(
                f"No se puede abrir documento fuera de ubicaciones autorizadas: '{resolved}'.",
                level=4,
                action="os.open_document",
                reason="path_not_authorized",
            )
        self.permissions.authorize("os.open_document", AuthorityLevel.L2_DAILY_OP, origin=origin, target=str(resolved), mutating=True)
        if not resolved.exists():
            raise FileNotFoundError(f"Documento no encontrado: '{resolved}'.")
        if sys.platform == "win32":
            os.startfile(str(resolved))  # type: ignore[attr-defined]
            time.sleep(0.25)
            fg = self.get_active_window(origin="user")
            return {"ok": True, "verified": True, "visible": bool(fg.get("ok")), "opened": str(resolved), "active_window": fg}
        return {"ok": True, "verified": True, "visible": True, "opened": str(resolved)}

    # --- Espacios de trabajo persistentes (Sección 28.4 / 28.6) ---
    def _load_workspaces(self) -> dict[str, Any]:
        if self.workspaces_path.is_file():
            try:
                data = json.loads(self.workspaces_path.read_text(encoding="utf-8"))
                if isinstance(data, dict):
                    return data
            except Exception:
                pass
        return {}

    def save_workspace(
        self,
        name: str,
        *,
        archive_project: str = "",
        archive_mode: str = "ophanim",
        notes: str = "",
        origin: str = "user",
    ) -> dict[str, Any]:
        clean = str(name or "").strip()
        if not clean:
            raise ValueError("Se requiere nombre para guardar el espacio de trabajo.")
        self.permissions.authorize("os.save_workspace", AuthorityLevel.L2_DAILY_OP, origin=origin, target=clean, mutating=True)
        wins = self.list_windows(origin="user")["windows"]
        # Conservar ventanas relevantes de trabajo (excluir capas vacías)
        relevant = [
            {"title": w["title"], "process": w["process"], "bounds": w["bounds"], "maximized": w["maximized"]}
            for w in wins
            if w["bounds"]["width"] >= 200 and w["bounds"]["height"] >= 150
        ][:20]
        ws_map = self._load_workspaces()
        entry = {
            "name": clean,
            "saved_utc": _utc_now(),
            "archive_project": archive_project,
            "archive_mode": archive_mode,
            "notes": notes,
            "windows": relevant,
        }
        ws_map[clean.lower()] = entry
        self.workspaces_path.write_text(json.dumps(ws_map, ensure_ascii=False, indent=2), encoding="utf-8")
        return {"ok": True, **entry, "windows_captured": len(relevant)}

    def list_workspaces(self, *, origin: str = "user") -> dict[str, Any]:
        self.permissions.authorize("os.list_workspaces", AuthorityLevel.L1_OBSERVE, origin=origin, mutating=False)
        ws_map = self._load_workspaces()
        return {"ok": True, "count": len(ws_map), "workspaces": list(ws_map.values())}

    def restore_workspace(self, name: str, *, origin: str = "user") -> dict[str, Any]:
        clean = str(name or "").strip()
        self.permissions.authorize("os.restore_workspace", AuthorityLevel.L2_DAILY_OP, origin=origin, target=clean, mutating=True)
        ws_map = self._load_workspaces()
        entry = ws_map.get(clean.lower())
        if entry is None:
            raise FileNotFoundError(f"Espacio de trabajo no encontrado: '{clean}'.")
        current = self.list_windows(origin="user")["windows"]
        repositioned: list[str] = []
        not_running: list[str] = []
        for saved_w in entry.get("windows") or []:
            proc_l = str(saved_w.get("process") or "").lower()
            match = next((cw for cw in current if cw["process"].lower() == proc_l and proc_l), None)
            if match is None:
                not_running.append(str(saved_w.get("process") or saved_w.get("title")))
                continue
            b = saved_w.get("bounds") or {}
            if saved_w.get("maximized"):
                self.control_window(match["hwnd"], "maximize", origin=origin)
            elif b.get("width", 0) >= 240 and b.get("height", 0) >= 200:
                self.control_window(match["hwnd"], "move_resize", bounds=b, origin=origin)
            repositioned.append(match["title"])
        return {
            "ok": True,
            "name": entry["name"],
            "archive_project": entry.get("archive_project", ""),
            "archive_mode": entry.get("archive_mode", "ophanim"),
            "repositioned_windows": repositioned,
            "not_currently_running": not_running,
        }

    # --- Orquestación científica controlada (Sección 28.5 / 28.6) ---
    def run_authorized_python_script(
        self,
        script_path: Path | str,
        *,
        args: list[str] | None = None,
        timeout_s: float = 30.0,
        explicit_approval: bool = False,
        origin: str = "user",
    ) -> dict[str, Any]:
        """Ejecuta un script Python ubicado dentro de rutas autorizadas con tiempo límite, auditoría y captura real."""
        resolved = Path(script_path).resolve()
        if not self.permissions.is_path_authorized(resolved):
            raise PermissionDeniedError(
                f"Script fuera de ubicaciones autorizadas: '{resolved}'.",
                level=4,
                action="os.run_python_script",
                reason="path_not_authorized",
            )
        if resolved.suffix.lower() != ".py":
            raise ValueError("Solo se permite ejecutar scripts `.py` verificados mediante esta herramienta.")
        if not resolved.is_file():
            raise FileNotFoundError(f"Script no encontrado: '{resolved}'.")

        self.permissions.authorize(
            "os.run_python_script",
            AuthorityLevel.L4_ADVANCED_AUTOMATION,
            origin=origin,
            target=str(resolved),
            mutating=True,
            explicit_approval=explicit_approval,
        )
        t0 = time.perf_counter()
        proc = subprocess.run(
            [sys.executable, str(resolved)] + [str(a) for a in (args or [])],
            cwd=str(resolved.parent),
            capture_output=True,
            text=True,
            timeout=max(1.0, min(120.0, float(timeout_s))),
        )
        return {
            "ok": proc.returncode == 0,
            "script": str(resolved),
            "returncode": proc.returncode,
            "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 2),
            "stdout": (proc.stdout or "")[:8000],
            "stderr": (proc.stderr or "")[:4000],
        }
