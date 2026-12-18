"""SERAPH Desktop: aplicación WebView2 persistente, bandeja del sistema y atajo global (Sección 18.1–18.7)."""
from __future__ import annotations

import argparse
import ctypes
import os
import sys
import threading
import time
from ctypes import wintypes
from pathlib import Path
from typing import Any

from .. import config
from .runtime import SeraphRuntimeSupervisor, SingleInstanceGuard, default_desktop_state_dir
from .workspace import WorkspaceLayoutManager, compute_split_bounds


def build_seraph_tray_image(size: int = 64):
    """Genera el icono visual Ophanim de SERAPH sin depender de archivos externos."""
    from PIL import Image, ImageDraw

    img = Image.new("RGBA", (size, size), (8, 9, 16, 255))
    draw = ImageDraw.Draw(img)
    cx = size // 2
    cy = size // 2

    # Anillos concéntricos dorado / violeta
    draw.ellipse((4, 4, size - 5, size - 5), outline=(139, 92, 246, 255), width=max(2, size // 18))
    draw.ellipse((10, 10, size - 11, size - 11), outline=(251, 191, 36, 210), width=max(1, size // 26))

    # Vesica del ojo central
    pad_x = max(12, size // 5)
    pad_y = max(18, size // 3)
    draw.ellipse((pad_x, pad_y, size - pad_x, size - pad_y), fill=(20, 20, 33, 255), outline=(96, 165, 250, 255), width=2)

    # Iris y pupila
    iris_r = max(5, size // 7)
    pupil_r = max(2, size // 15)
    draw.ellipse((cx - iris_r, cy - iris_r, cx + iris_r, cy + iris_r), fill=(96, 165, 250, 255))
    draw.ellipse((cx - pupil_r, cy - pupil_r, cx + pupil_r, cy + pupil_r), fill=(8, 9, 16, 255))
    return img


class _GlobalHotkeyListener:
    """Atajo global de Windows (`Ctrl+Alt+S` por defecto) sin permisos de administrador."""

    WM_HOTKEY = 0x0312
    MOD_ALT = 0x0001
    MOD_CONTROL = 0x0002
    MOD_NOREPEAT = 0x4000
    VK_S = 0x53

    def __init__(self, on_trigger):
        self.on_trigger = on_trigger
        self._thread: threading.Thread | None = None
        self._thread_id: int = 0
        self._stop = threading.Event()
        self.registered = False

    def start(self) -> None:
        if sys.platform != "win32":
            return
        if self._thread and self._thread.is_alive():
            return
        self._stop.clear()
        self._thread = threading.Thread(target=self._run, daemon=True, name="SeraphGlobalHotkey")
        self._thread.start()

    def _run(self) -> None:
        try:
            user32 = ctypes.windll.user32
            k32 = ctypes.windll.kernel32
            self._thread_id = int(k32.GetCurrentThreadId())
            ok = bool(
                user32.RegisterHotKey(
                    None,
                    1,
                    self.MOD_CONTROL | self.MOD_ALT | self.MOD_NOREPEAT,
                    self.VK_S,
                )
            )
            self.registered = ok
            if not ok:
                return
            msg = wintypes.MSG()
            while not self._stop.is_set():
                # PeekMessageW no bloqueante para permitir cierre limpio
                if user32.PeekMessageW(ctypes.byref(msg), None, 0, 0, 1):
                    if msg.message == self.WM_HOTKEY and int(msg.wParam) == 1:
                        try:
                            self.on_trigger()
                        except Exception:
                            pass
                else:
                    time.sleep(0.08)
            user32.UnregisterHotKey(None, 1)
        except Exception:
            self.registered = False

    def stop(self) -> None:
        self._stop.set()


class SeraphDesktopApp:
    """Aplicación Desktop unificada: WebView2 + Tray + SERAPH Runtime + Workspace 35/65."""

    def __init__(
        self,
        *,
        port: int = config.PORT,
        open_workspace: bool = False,
        start_minimized: bool = False,
        state_dir: Path | None = None,
    ):
        self.port = int(port)
        self.open_workspace = bool(open_workspace)
        self.start_minimized = bool(start_minimized)
        self.state_dir = Path(state_dir or default_desktop_state_dir())
        self.state_dir.mkdir(parents=True, exist_ok=True)

        self.guard = SingleInstanceGuard(self.state_dir)
        self.runtime = SeraphRuntimeSupervisor(port=self.port, state_dir=self.state_dir)
        self.workspace = WorkspaceLayoutManager(state_dir=self.state_dir, seraph_ratio=0.35)
        self._window: Any = None
        self._tray: Any = None
        self._hotkey: _GlobalHotkeyListener | None = None
        self._explicit_exit = False
        self._visible = not start_minimized
        self._startup_brief: dict[str, Any] | None = None

    def show_window(self) -> None:
        self._visible = True
        if self._window is not None:
            try:
                self._window.show()
                self._window.restore()
            except Exception:
                pass
        if sys.platform == "win32":
            wins = self.workspace.find_target_windows().get("seraph") or []
            if wins:
                try:
                    user32 = ctypes.windll.user32
                    hwnd = int(wins[0]["hwnd"])
                    user32.ShowWindow(hwnd, 9)
                    user32.SetForegroundWindow(hwnd)
                except Exception:
                    pass

    def hide_window(self) -> None:
        """Minimiza a la bandeja sin apagar SERAPH Runtime ni destruir tareas."""
        self._visible = False
        if self._window is not None:
            try:
                self._window.hide()
            except Exception:
                pass

    def toggle_window(self) -> None:
        if self._visible:
            self.hide_window()
        else:
            self.show_window()

    def arrange_workspace(self) -> dict[str, Any]:
        return self.workspace.open_workspace()

    def toggle_voice_or_silence(self) -> None:
        if self._window is not None:
            try:
                self._window.evaluate_js(
                    "(function(){var m=document.getElementById('mute'); if(m){m.checked=!m.checked; m.dispatchEvent(new Event('change',{bubbles:true}));} else {document.getElementById('mic')?.click();}})();"
                )
            except Exception:
                pass

    def request_explicit_shutdown(self) -> None:
        """Salida explícita completa: detiene tray, hotkey, WebView2 y SERAPH Runtime."""
        self._explicit_exit = True
        if self._hotkey is not None:
            self._hotkey.stop()
        if self._window is not None:
            try:
                self._window.destroy()
            except Exception:
                pass
        if self._tray is not None:
            try:
                self._tray.stop()
            except Exception:
                pass
        self.runtime.stop_all()
        self.guard.release()

    def _start_tray(self) -> None:
        try:
            import pystray

            menu = pystray.Menu(
                pystray.MenuItem("Mostrar / Ocultar SERAPH", lambda _icon, _item: self.toggle_window(), default=True),
                pystray.MenuItem("Abrir Neural Archive + Distribuir Workspace", lambda _icon, _item: self.arrange_workspace()),
                pystray.MenuItem("Maximizar Ophanim (Obsidian)", lambda _icon, _item: self.workspace.maximize_obsidian()),
                pystray.MenuItem("Restaurar división Workspace", lambda _icon, _item: self.workspace.restore_workspace_layout()),
                pystray.MenuItem("Alternar silencio / escucha", lambda _icon, _item: self.toggle_voice_or_silence()),
                pystray.MenuItem("Reiniciar SERAPH Runtime", lambda _icon, _item: self.runtime.restart()),
                pystray.MenuItem("Salir por completo (Detener SERAPH)", lambda _icon, _item: self.request_explicit_shutdown()),
            )
            self._tray = pystray.Icon(
                "SERAPH",
                build_seraph_tray_image(64),
                "SERAPH · Runtime persistente (Ctrl+Alt+S)",
                menu,
            )
            threading.Thread(target=self._tray.run, daemon=True, name="SeraphTrayThread").start()
        except Exception:
            self._tray = None

    def _start_wakeup_watcher(self) -> None:
        def _watch() -> None:
            while not self._explicit_exit:
                if self.guard.consume_wakeup_signal():
                    self.show_window()
                time.sleep(0.35)

        threading.Thread(target=_watch, daemon=True, name="SeraphWakeupWatcher").start()

    def run(self) -> int:
        if not self.guard.acquire():
            self.guard.signal_existing_instance()
            if self.open_workspace:
                # El proceso residente solo recibe "mostrar". Completar aquí la
                # solicitud incluso si la instancia abierta es de una versión previa.
                deadline = time.monotonic() + 2.0
                while self.guard.wakeup_path.exists() and time.monotonic() < deadline:
                    time.sleep(0.1)
                return 0 if self.arrange_workspace()["ok"] else 1
            return 0

        ready = self.runtime.start(wait_ready_s=90.0)
        if not ready:
            self.guard.release()
            return 1

        self._startup_brief = self.runtime.fetch_startup_brief()

        self._start_tray()
        self._start_wakeup_watcher()
        self._hotkey = _GlobalHotkeyListener(self.toggle_window)
        self._hotkey.start()

        import webview

        work_area = self.workspace.get_primary_work_area()
        bounds = compute_split_bounds(work_area, seraph_ratio=0.35)
        sx, sy, sw, sh = bounds["seraph"]

        self._window = webview.create_window(
            "SERAPH · Scientific Intelligence System",
            url=f"http://127.0.0.1:{self.port}/?desktop=1",
            x=sx,
            y=sy,
            width=sw,
            height=sh,
            resizable=True,
            hidden=self.start_minimized,
            text_select=True,
        )

        def _on_closing() -> bool:
            if self._explicit_exit:
                return True
            self.hide_window()
            return False

        self._window.events.closing += _on_closing

        def _on_loaded() -> None:
            if self._startup_brief and self._startup_brief.get("summary_text") and self._window is not None:
                try:
                    import json

                    brief_js = json.dumps(self._startup_brief["summary_text"], ensure_ascii=False)
                    self._window.evaluate_js(
                        f"window.dispatchEvent(new CustomEvent('seraph-archive-brief', {{detail: {brief_js}}}));"
                        f"if(typeof showSystemToast==='function') showSystemToast('Neural Archive · ' + {brief_js}, 'info');"
                    )
                except Exception:
                    pass
            if self.open_workspace:
                self.open_workspace = False
                threading.Thread(target=self.arrange_workspace, daemon=True, name="SeraphWorkspaceArrange").start()

        self._window.events.loaded += _on_loaded

        try:
            webview.start(gui="edgechromium" if sys.platform == "win32" else None, private_mode=False)
        finally:
            self.request_explicit_shutdown()
        return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="SERAPH Desktop & Runtime")
    parser.add_argument("--port", type=int, default=config.PORT)
    parser.add_argument("--workspace", action="store_true", help="Abrir Obsidian Neural Archive y aplicar 35/65")
    parser.add_argument("--minimized", action="store_true", help="Iniciar minimizado en la bandeja del sistema")
    parser.add_argument("--runtime-only", action="store_true", help="Ejecutar solo SERAPH Runtime sin ventana")
    args = parser.parse_args(argv)

    if args.runtime_only:
        guard = SingleInstanceGuard()
        if not guard.acquire():
            return 0
        rt = SeraphRuntimeSupervisor(port=args.port)
        rt.start(wait_ready_s=22.0)
        try:
            while True:
                time.sleep(1.0)
        except KeyboardInterrupt:
            rt.stop_all()
            guard.release()
            return 0

    app = SeraphDesktopApp(
        port=args.port,
        open_workspace=args.workspace,
        start_minimized=args.minimized,
    )
    return app.run()


if __name__ == "__main__":
    raise SystemExit(main())
