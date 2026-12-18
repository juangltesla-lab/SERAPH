"""SERAPH Workspace Manager: distribución 35% SERAPH / 65% Obsidian Neural Archive (Sección 18.4).

Todo código específico de Win32 (`ctypes.windll.user32`) permanece estrictamente encapsulado aquí,
sin contaminar el núcleo de SERAPH ni `app/neural_archive/`.
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
import time
from pathlib import Path
from typing import Any
from urllib.parse import quote


def compute_split_bounds(
    work_area: tuple[int, int, int, int],
    *,
    seraph_ratio: float = 0.35,
    gap_px: int = 0,
) -> dict[str, tuple[int, int, int, int]]:
    """Calcula coordenadas exactas `(x, y, width, height)` para SERAPH (izq.) y Obsidian (der.)."""
    wx, wy, ww, wh = [int(v) for v in work_area]
    ratio = max(0.25, min(0.55, float(seraph_ratio)))
    total_w = max(640, ww)
    total_h = max(480, wh)
    left_w = max(360, int(round(total_w * ratio)) - gap_px // 2)
    right_x = wx + left_w + gap_px
    right_w = max(420, (wx + total_w) - right_x)
    return {
        "seraph": (wx, wy, left_w, total_h),
        "obsidian": (right_x, wy, right_w, total_h),
        "work_area": (wx, wy, total_w, total_h),
    }


def _find_obsidian_executable() -> Path | None:
    local_app = Path(os.getenv("LOCALAPPDATA") or (Path.home() / "AppData" / "Local"))
    prog_files = Path(os.getenv("ProgramFiles") or r"C:\Program Files")
    candidates = [
        local_app / "Programs" / "obsidian" / "Obsidian.exe",
        local_app / "Obsidian" / "Obsidian.exe",
        prog_files / "Obsidian" / "Obsidian.exe",
    ]
    for p in candidates:
        if p.is_file():
            return p
    return None


def _discover_vault_name() -> str:
    env_p = os.getenv("SERAPH_VAULT_PATH", "").strip()
    if env_p:
        return Path(env_p).name
    return "SERAPH Neural Archive"


class WorkspaceLayoutManager:
    """Coordina el arranque de Obsidian + distribución y restauración del Workspace 35/65."""

    def __init__(self, *, state_dir: Path | None = None, seraph_ratio: float = 0.35):
        base = Path(os.getenv("SERAPH_HOME") or (Path(os.getenv("LOCALAPPDATA") or Path.home()) / "Seraph-PC"))
        self.state_dir = Path(state_dir or (base / "desktop"))
        self.state_dir.mkdir(parents=True, exist_ok=True)
        self.state_file = self.state_dir / "workspace_state.json"
        self.seraph_ratio = float(seraph_ratio)

    def load_state(self) -> dict[str, Any]:
        default = {
            "seraph_ratio": self.seraph_ratio,
            "last_work_area": None,
            "last_bounds": None,
            "last_arranged_utc": None,
        }
        if not self.state_file.is_file():
            return default
        try:
            loaded = json.loads(self.state_file.read_text(encoding="utf-8"))
            if isinstance(loaded, dict):
                default.update(loaded)
        except Exception:
            pass
        return default

    def save_state(self, state: dict[str, Any]) -> None:
        self.state_file.write_text(json.dumps(state, ensure_ascii=False, indent=2), encoding="utf-8")

    def get_primary_work_area(self) -> tuple[int, int, int, int]:
        """Obtiene el área útil del escritorio (excluyendo barra de tareas)."""
        if sys.platform != "win32":
            return (0, 0, 1920, 1040)
        try:
            import ctypes
            from ctypes import wintypes

            rect = wintypes.RECT()
            # SPI_GETWORKAREA = 0x0030
            ok = ctypes.windll.user32.SystemParametersInfoW(0x0030, 0, ctypes.byref(rect), 0)
            if ok:
                return (int(rect.left), int(rect.top), int(rect.right - rect.left), int(rect.bottom - rect.top))
        except Exception:
            pass
        return (0, 0, 1920, 1040)

    def find_target_windows(self) -> dict[str, list[dict[str, Any]]]:
        """Localiza ventanas visibles top-level de SERAPH Desktop y Obsidian."""
        result: dict[str, list[dict[str, Any]]] = {"seraph": [], "obsidian": []}
        if sys.platform != "win32":
            return result
        try:
            import ctypes
            from ctypes import wintypes

            user32 = ctypes.windll.user32
            try:
                import psutil
            except Exception:
                psutil = None  # type: ignore[assignment]

            EnumWindowsProc = ctypes.WINFUNCTYPE(wintypes.BOOL, wintypes.HWND, wintypes.LPARAM)
            windows: list[dict[str, Any]] = []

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

                pid = wintypes.DWORD(0)
                user32.GetWindowThreadProcessId(hwnd, ctypes.byref(pid))
                proc_name = ""
                if psutil is not None:
                    try:
                        proc_name = psutil.Process(pid.value).name().lower()
                    except Exception:
                        proc_name = ""

                windows.append({"hwnd": int(hwnd), "title": title, "pid": int(pid.value), "proc": proc_name})
                return True

            user32.EnumWindows(EnumWindowsProc(_cb), 0)

            for w in windows:
                t_low = w["title"].lower()
                p_low = w["proc"]
                if t_low == "seraph · scientific intelligence system" and p_low in {
                    "", "pythonw.exe", "python.exe", "seraph.exe"
                }:
                    result["seraph"].append(w)
                elif p_low == "obsidian.exe" or (not p_low and " - obsidian" in t_low):
                    result["obsidian"].append(w)
        except Exception:
            pass
        return result

    @staticmethod
    def vault_windows(windows: list[dict[str, Any]], name: str) -> list[dict[str, Any]]:
        # También admite guiones dentro del nombre de la bóveda.
        return [win for win in windows if
                (" - " + win["title"].casefold()).rsplit(" - obsidian", 1)[0].endswith(" - " + name.casefold())]

    def ensure_obsidian_open(self, *, vault_name: str | None = None, wait_window_s: float = 30.0) -> dict[str, Any]:
        """Abre la bóveda en Obsidian de forma segura; informa limpiamente si no está disponible."""
        vname = vault_name or _discover_vault_name()
        existing = self.vault_windows(self.find_target_windows()["obsidian"], vname)
        if existing:
            return {"ok": True, "already_open": True, "windows": len(existing)}
        uri = f"obsidian://open?vault={quote(vname)}"
        launched = False
        err_msg = ""

        if sys.platform == "win32":
            try:
                os.startfile(uri)  # type: ignore[attr-defined]
                launched = True
            except Exception as exc:
                err_msg = str(exc)

            if not launched:
                exe = _find_obsidian_executable()
                if exe is not None:
                    try:
                        subprocess.Popen([str(exe), uri], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
                        launched = True
                    except Exception as exc:
                        err_msg = str(exc)

        if not launched:
            return {"ok": False, "already_open": False, "error": err_msg or "Obsidian no disponible."}

        deadline = time.monotonic() + max(1.0, float(wait_window_s))
        while time.monotonic() < deadline:
            wins = self.vault_windows(self.find_target_windows()["obsidian"], vname)
            if wins:
                return {"ok": True, "already_open": False, "windows": len(wins)}
            time.sleep(0.35)

        return {"ok": False, "already_open": False, "error": "Obsidian tardó más de lo esperado en mostrar su ventana."}

    def open_workspace(self, *, wait_seraph_s: float = 8.0) -> dict[str, Any]:
        obs = self.ensure_obsidian_open()
        if not obs["ok"]:
            return {"ok": False, "obsidian": obs, "split": None}
        deadline = time.monotonic() + wait_seraph_s
        while not self.find_target_windows()["seraph"] and time.monotonic() < deadline:
            time.sleep(0.2)
        ratio = self.load_state()["seraph_ratio"]
        # Electron puede restaurar la maximización después de mostrar el título
        # de la bóveda. Comprobar el tamaño de las dos ventanas tras el arranque.
        for attempt in range(4):
            split = self.apply_split_layout(seraph_ratio=ratio)
            if split["ok"] and all(split["placed"].values()):
                if obs["already_open"] or attempt:
                    break
            if attempt < 3:
                time.sleep(0.7)
        return {"ok": bool(split["ok"] and all(split["placed"].values())), "obsidian": obs, "split": split}

    def apply_split_layout(self, *, seraph_ratio: float | None = None, restore_minimized: bool = True) -> dict[str, Any]:
        """Posiciona SERAPH a la izquierda (35 %) y Obsidian a la derecha (65 %) dentro del área útil."""
        ratio = float(seraph_ratio if seraph_ratio is not None else self.seraph_ratio)
        work_area = self.get_primary_work_area()
        bounds = compute_split_bounds(work_area, seraph_ratio=ratio)
        targets = self.find_target_windows()
        targets["obsidian"] = self.vault_windows(targets["obsidian"], _discover_vault_name())
        placed = {"seraph": False, "obsidian": False}

        if sys.platform == "win32":
            try:
                import ctypes

                user32 = ctypes.windll.user32
                from ctypes import wintypes
                SW_RESTORE = 9
                SWP_SHOWWINDOW = 0x0040

                for key in ("seraph", "obsidian"):
                    win_list = targets.get(key) or []
                    if not win_list:
                        continue
                    hwnd = int(win_list[0]["hwnd"])
                    if user32.IsZoomed(hwnd) or (restore_minimized and user32.IsIconic(hwnd)):
                        user32.ShowWindow(hwnd, SW_RESTORE)
                    x, y, w, h = bounds[key]
                    ok = user32.SetWindowPos(hwnd, 0, int(x), int(y), int(w), int(h), SWP_SHOWWINDOW)
                    rect = wintypes.RECT()
                    placed[key] = bool(
                        ok and user32.IsWindowVisible(hwnd) and not user32.IsIconic(hwnd)
                        and not user32.IsZoomed(hwnd) and user32.GetWindowRect(hwnd, ctypes.byref(rect))
                        and all(abs(actual - expected) <= 8 for actual, expected in zip(
                            (rect.left, rect.top, rect.right, rect.bottom), (x, y, x+w, y+h)
                        ))
                    )
            except Exception as exc:
                return {"ok": False, "error": str(exc), "bounds": bounds, "placed": placed}

        state = self.load_state()
        state.update(
            {
                "seraph_ratio": ratio,
                "obsidian_maximized": False,
                "last_work_area": list(work_area),
                "last_bounds": {k: list(v) for k, v in bounds.items()},
                "placed": placed,
                "last_arranged_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            }
        )
        self.save_state(state)
        return {"ok": True, "bounds": bounds, "placed": placed, "targets_found": {k: len(v) for k, v in targets.items()}}

    def set_split_ratio(self, seraph_ratio: float) -> float:
        """Persiste una proporción personalizada SERAPH / Neural Archive (0.25..0.55)."""
        clamped = max(0.25, min(0.55, float(seraph_ratio)))
        self.seraph_ratio = clamped
        state = self.load_state()
        state["seraph_ratio"] = clamped
        self.save_state(state)
        return clamped

    def maximize_obsidian(self) -> dict[str, Any]:
        """Maximiza temporalmente Obsidian Ophanim guardando el layout anterior para restaurarlo luego."""
        state = self.load_state()
        targets = self.find_target_windows()
        targets["obsidian"] = self.vault_windows(targets["obsidian"], _discover_vault_name())
        maximized = False
        if sys.platform == "win32" and targets.get("obsidian"):
            try:
                import ctypes

                user32 = ctypes.windll.user32
                hwnd = int(targets["obsidian"][0]["hwnd"])
                # SW_MAXIMIZE = 3
                user32.ShowWindow(hwnd, 3)
                user32.SetForegroundWindow(hwnd)
                maximized = True
            except Exception as exc:
                return {"ok": False, "error": str(exc)}
        state["obsidian_maximized"] = True
        self.save_state(state)
        return {"ok": True, "maximized": maximized, "saved_ratio": float(state.get("seraph_ratio") or self.seraph_ratio)}

    def restore_workspace_layout(self) -> dict[str, Any]:
        """Restaura el espacio de trabajo dividido anterior tras maximizar Ophanim."""
        state = self.load_state()
        saved_ratio = float(state.get("seraph_ratio") or self.seraph_ratio)
        if sys.platform == "win32":
            targets = self.find_target_windows()
            targets["obsidian"] = self.vault_windows(targets["obsidian"], _discover_vault_name())
            if targets.get("obsidian"):
                try:
                    import ctypes

                    ctypes.windll.user32.ShowWindow(int(targets["obsidian"][0]["hwnd"]), 9)
                except Exception:
                    pass
        return self.apply_split_layout(seraph_ratio=saved_ratio, restore_minimized=True)
