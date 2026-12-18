"""SERAPH Runtime persistente: instancia única, supervisión del servidor y autorecuperación (Sección 18.2 / 18.7)."""
from __future__ import annotations

import json
import os
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any, Callable


_LOOPBACK_OPENER = urllib.request.build_opener(urllib.request.ProxyHandler({}))


def default_desktop_state_dir() -> Path:
    base = Path(os.getenv("SERAPH_HOME") or (Path(os.getenv("LOCALAPPDATA") or Path.home()) / "Seraph-PC"))
    p = base / "desktop"
    p.mkdir(parents=True, exist_ok=True)
    return p


def _is_pid_alive(pid: int) -> bool:
    if pid <= 0:
        return False
    try:
        import psutil

        return psutil.pid_exists(pid)
    except Exception:
        try:
            os.kill(pid, 0)
            return True
        except OSError:
            return False


class SingleInstanceGuard:
    """Garantiza instancia única de SERAPH Desktop / Runtime con archivo PID y Mutex local."""

    def __init__(self, state_dir: Path | None = None, name: str = "Local\\SeraphDesktopRuntimeMutex"):
        self.state_dir = Path(state_dir or default_desktop_state_dir())
        self.state_dir.mkdir(parents=True, exist_ok=True)
        self.lock_path = self.state_dir / "runtime.lock"
        self.wakeup_path = self.state_dir / "wakeup.signal"
        self.mutex_name = name
        self._mutex_handle: Any = None
        self._acquired = False

    def acquire(self) -> bool:
        # 1. Verificación rápida de Mutex Win32 cuando estamos en Windows
        if sys.platform == "win32":
            try:
                import ctypes

                k32 = ctypes.windll.kernel32
                handle = k32.CreateMutexW(None, False, self.mutex_name)
                last_err = k32.GetLastError()
                # ERROR_ALREADY_EXISTS = 183
                if handle and last_err == 183:
                    k32.CloseHandle(handle)
                    return False
                self._mutex_handle = handle
            except Exception:
                pass

        # 2. Verificación portable vía lockfile con PID vivo
        if self.lock_path.is_file():
            try:
                data = json.loads(self.lock_path.read_text(encoding="utf-8"))
                old_pid = int(data.get("pid") or 0)
                if old_pid and old_pid != os.getpid() and _is_pid_alive(old_pid):
                    if sys.platform == "win32" and self._mutex_handle:
                        try:
                            import ctypes

                            ctypes.windll.kernel32.CloseHandle(self._mutex_handle)
                        except Exception:
                            pass
                        self._mutex_handle = None
                    return False
            except Exception:
                pass

        self.lock_path.write_text(
            json.dumps(
                {
                    "pid": os.getpid(),
                    "started_at": time.time(),
                },
                indent=2,
            ),
            encoding="utf-8",
        )
        self._acquired = True
        return True

    def signal_existing_instance(self) -> None:
        """Envía señal a la instancia activa para traer su ventana al frente."""
        self.wakeup_path.write_text(str(time.time()), encoding="utf-8")

    def consume_wakeup_signal(self) -> bool:
        if self.wakeup_path.is_file():
            try:
                self.wakeup_path.unlink()
            except OSError:
                pass
            return True
        return False

    def release(self) -> None:
        if self._acquired and self.lock_path.is_file():
            try:
                data = json.loads(self.lock_path.read_text(encoding="utf-8"))
                if int(data.get("pid") or 0) == os.getpid():
                    self.lock_path.unlink()
            except Exception:
                pass
        self._acquired = False
        if self._mutex_handle and sys.platform == "win32":
            try:
                import ctypes

                ctypes.windll.kernel32.CloseHandle(self._mutex_handle)
            except Exception:
                pass
            self._mutex_handle = None


class SeraphRuntimeSupervisor:
    """Mantiene vivo el núcleo SERAPH independientemente de cerrar la ventana de interfaz."""

    def __init__(
        self,
        *,
        host: str = "127.0.0.1",
        port: int = 8765,
        repo_root: Path | None = None,
        state_dir: Path | None = None,
        server_cmd: list[str] | None = None,
        health_url: str | None = None,
        health_interval_s: float = 3.0,
        max_restarts: int = 8,
        on_status: Callable[[dict[str, Any]], None] | None = None,
    ):
        self.host = host
        self.port = int(port)
        self.repo_root = Path(repo_root) if repo_root else Path(__file__).resolve().parents[2]
        self.state_dir = Path(state_dir or default_desktop_state_dir())
        self.state_dir.mkdir(parents=True, exist_ok=True)
        self.log_path = self.state_dir / "seraph_runtime.log"
        self.server_cmd = server_cmd or [
            sys.executable,
            "-m",
            "uvicorn",
            "app.main:app",
            "--host",
            self.host,
            "--port",
            str(self.port),
            "--log-level",
            "warning",
        ]
        self.health_url = health_url or f"http://{self.host}:{self.port}/"
        self.health_interval_s = max(0.25, float(health_interval_s))
        self.max_restarts = max(1, int(max_restarts))
        self.on_status = on_status

        self._proc: subprocess.Popen[str] | None = None
        self._thread: threading.Thread | None = None
        self._stop_event = threading.Event()
        self._restart_requested = threading.Event()
        self._lock = threading.RLock()

        self.status_state: str = "stopped"
        self.restart_count: int = 0
        self.last_error: str = ""
        self.started_at: float = 0.0

    def is_backend_healthy(self, timeout_s: float = 1.5) -> bool:
        try:
            req = urllib.request.Request(self.health_url, method="GET")
            with _LOOPBACK_OPENER.open(req, timeout=timeout_s) as resp:
                return 200 <= int(getattr(resp, "status", 200)) < 500
        except Exception:
            return False

    def _port_in_use(self) -> bool:
        # Una petición HTTP lenta no implica que se haya liberado el puerto.
        import socket
        # En Windows la conexión a un puerto libre también puede expirar.
        # Probar el enlace sin escuchar ni enviar datos.
        family = socket.AF_INET6 if ":" in self.host else socket.AF_INET
        with socket.socket(family, socket.SOCK_STREAM) as probe:
            if sys.platform == "win32":
                probe.setsockopt(socket.SOL_SOCKET, socket.SO_EXCLUSIVEADDRUSE, 1)
            else:
                probe.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            try:
                probe.bind((self.host, self.port))
                return False
            except OSError:
                return True

    def _spawn_process(self) -> subprocess.Popen[str]:
        env = os.environ.copy()
        env.setdefault("PYTHONIOENCODING", "utf-8")
        creationflags = 0
        if sys.platform == "win32":
            creationflags = getattr(subprocess, "CREATE_NO_WINDOW", 0)
        log_fh = open(self.log_path, "a", encoding="utf-8")
        try:
            proc = subprocess.Popen(
                self.server_cmd,
                cwd=str(self.repo_root),
                env=env,
                stdout=log_fh,
                stderr=subprocess.STDOUT,
                text=True,
                creationflags=creationflags,
            )
        except Exception:
            log_fh.close()
            raise
        self._log_handle = log_fh
        return proc

    def _terminate_process(self) -> None:
        with self._lock:
            p = self._proc
            self._proc = None
            fh = getattr(self, "_log_handle", None)
            self._log_handle = None
        if p is not None:
            try:
                try:
                    import psutil

                    parent = psutil.Process(p.pid)
                    children = parent.children(recursive=True)
                except Exception:
                    parent = None
                    children = []

                if p.poll() is None:
                    p.terminate()
                for ch in children:
                    try:
                        ch.terminate()
                    except Exception:
                        pass
                try:
                    p.wait(timeout=4.0)
                except subprocess.TimeoutExpired:
                    for ch in children:
                        try:
                            ch.kill()
                        except Exception:
                            pass
                    p.kill()
                    try:
                        p.wait(timeout=3.0)
                    except Exception:
                        pass
                for ch in children:
                    try:
                        if ch.is_running():
                            ch.kill()
                            ch.wait(timeout=2.0)
                    except Exception:
                        pass
            except Exception:
                pass
        if fh is not None:
            try:
                fh.close()
            except Exception:
                pass

    def _emit_status(self, state: str, error: str = "") -> None:
        self.status_state = state
        if error:
            self.last_error = error
        if self.on_status:
            try:
                self.on_status(self.snapshot())
            except Exception:
                pass

    def start(self, *, wait_ready_s: float = 20.0) -> bool:
        """Inicia la supervisión persistente del servidor SERAPH (reutiliza si ya responde)."""
        with self._lock:
            if self._thread and self._thread.is_alive():
                return self.wait_until_ready(timeout_s=wait_ready_s)
            self._stop_event.clear()
            self._restart_requested.clear()
            self.started_at = time.time()
            self._emit_status("starting")
            self._thread = threading.Thread(target=self._supervise_loop, daemon=True, name="SeraphRuntimeSupervisor")
            self._thread.start()
        return self.wait_until_ready(timeout_s=wait_ready_s)

    def wait_until_ready(self, timeout_s: float = 20.0) -> bool:
        deadline = time.monotonic() + max(0.5, float(timeout_s))
        while time.monotonic() < deadline:
            if self._stop_event.is_set():
                return False
            if self.is_backend_healthy(timeout_s=1.0):
                self._emit_status("running")
                return True
            time.sleep(0.25)
        return self.is_backend_healthy(timeout_s=0.8)

    def _supervise_loop(self) -> None:
        backoff = 0.5
        while not self._stop_event.is_set():
            # Si otro proceso SERAPH legítimo ya está respondiendo y no pedimos reinicio, supervisar pasivamente
            if self._proc is None and not self._restart_requested.is_set() and self.is_backend_healthy(timeout_s=0.8):
                self._emit_status("running")
                self._stop_event.wait(self.health_interval_s)
                continue

            if self._restart_requested.is_set():
                self._restart_requested.clear()
                self._terminate_process()

            if self._proc is None:
                if self._port_in_use():
                    self._emit_status("waiting", "Puerto ocupado. Esperando al servidor activo.")
                    self._stop_event.wait(self.health_interval_s)
                    continue
                try:
                    with self._lock:
                        if self._stop_event.is_set():
                            break
                        self._proc = self._spawn_process()
                    self._emit_status("starting")
                    backoff = 0.5
                except Exception as exc:
                    self._emit_status("error", f"No se pudo iniciar proceso servidor: {exc}")
                    self._stop_event.wait(min(5.0, backoff))
                    backoff = min(5.0, backoff * 1.8)
                    continue

            # Supervisar proceso activo
            self._stop_event.wait(self.health_interval_s)
            if self._stop_event.is_set():
                break

            if self._restart_requested.is_set():
                continue

            rc = self._proc.poll() if self._proc is not None else None
            if rc is not None:
                # Caída inesperada -> autorecuperación real
                self.restart_count += 1
                self._emit_status("recovering", f"Proceso finalizado inesperadamente (código {rc}); recuperando #{self.restart_count}")
                self._terminate_process()
                if self.restart_count > self.max_restarts:
                    self._emit_status("failed", f"Se alcanzó el máximo de reinicios ({self.max_restarts}).")
                    break
                self._stop_event.wait(min(4.0, backoff))
                backoff = min(4.0, backoff * 1.6)
            else:
                if self.status_state != "running" and self.is_backend_healthy(timeout_s=1.0):
                    self._emit_status("running")

        self._terminate_process()
        self._emit_status("stopped")

    def restart(self, *, wait_ready_s: float = 20.0) -> bool:
        self._restart_requested.set()
        return self.wait_until_ready(timeout_s=wait_ready_s)

    def stop_all(self) -> None:
        """Detiene por completo SERAPH Runtime (solo ante salida explícita del usuario)."""
        self._stop_event.set()
        self._terminate_process()
        if self._thread and self._thread.is_alive():
            self._thread.join(timeout=5.0)
        self._terminate_process()
        self._emit_status("stopped")

    def fetch_startup_brief(self) -> dict[str, Any] | None:
        """Consulta el estado real de inicio desde Neural Archive sin cifras inventadas."""
        tok_file = self.state_dir.parent / "neural_archive" / "archive_token.key"
        if not tok_file.is_file():
            tok_file = default_desktop_state_dir().parent / "neural_archive" / "archive_token.key"
        token = tok_file.read_text(encoding="utf-8").strip() if tok_file.is_file() else ""
        if not token:
            return None
        url = f"http://{self.host}:{self.port}/api/archive/startup-brief"
        req = urllib.request.Request(url, headers={"X-Seraph-Archive-Token": token}, method="GET")
        try:
            with _LOOPBACK_OPENER.open(req, timeout=2.5) as resp:
                return json.loads(resp.read().decode("utf-8"))
        except (urllib.error.URLError, TimeoutError, json.JSONDecodeError, OSError):
            return None

    def snapshot(self) -> dict[str, Any]:
        return {
            "state": self.status_state,
            "host": self.host,
            "port": self.port,
            "pid": self._proc.pid if self._proc else None,
            "restart_count": self.restart_count,
            "last_error": self.last_error,
            "log_path": str(self.log_path),
        }
