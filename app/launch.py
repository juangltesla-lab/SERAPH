"""Arranque local en Windows. Ctrl+C cierra también el modelo iniciado aquí."""
import contextlib
import socket
import subprocess
import time
from urllib.error import URLError
from urllib.request import urlopen

import uvicorn

from . import config
from .assets import ENGINE, MODELS, PROJECTOR, WEIGHTS, asset, unpack


def port_in_use(port: int) -> bool:
    with socket.socket() as sock:
        sock.settimeout(0.5)
        return sock.connect_ex(("127.0.0.1", port)) == 0


def main():
    if port_in_use(config.PORT):
        raise SystemExit(f"El puerto {config.PORT} está ocupado. Revisá la instancia abierta o SERAPH_PORT.")
    if config.STT.kind == "vosk" and not (config.VOSK_PATH / "am/final.mdl").is_file():
        if config.VOSK_PATH != MODELS / "vosk-model-small-es-0.42":
            raise SystemExit("SERAPH_VOSK_PATH no contiene el modelo indicado.")
        unpack("vosk.zip", MODELS, config.VOSK_PATH / "am/final.mdl")
    with contextlib.ExitStack() as stack:
        if "local" in {config.CHAT.kind, config.VISION.kind}:
            reuse_local = False
            if port_in_use(config.LOCAL_PORT):
                try:
                    with urlopen(f"http://127.0.0.1:{config.LOCAL_PORT}/health", timeout=2) as response:
                        if response.status == 200:
                            reuse_local = True
                            print(f"Reutilizando núcleo local llama.cpp ya activo en puerto {config.LOCAL_PORT}…", flush=True)
                except (URLError, TimeoutError):
                    pass
                if not reuse_local:
                    raise SystemExit(f"El puerto del modelo {config.LOCAL_PORT} está ocupado. Revisá SERAPH_LOCAL_PORT.")
            if not reuse_local:
                binary = ENGINE / "llama-server.exe"
                unpack("llama.zip", ENGINE, binary)
                model = asset(WEIGHTS)
                command = [str(binary), "-m", str(model), "--alias", "seraph-local", "--host", "127.0.0.1",
                           "--port", str(config.LOCAL_PORT), "-t", "3", "-np", "2", "-c", "16384",
                           "--no-warmup", "--no-webui", "--log-disable"]
                if config.VISION.kind == "local":
                    command += ["--mmproj", str(asset(PROJECTOR)), "--image-max-tokens", "512"]
                config.DATA.mkdir(parents=True, exist_ok=True)
                print("Cargando el modelo científico en CPU…", flush=True)
                process = subprocess.Popen(command, stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL,
                                           stderr=subprocess.DEVNULL, creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
                def stop():
                    if process.poll() is None:
                        process.terminate()
                        try:
                            process.wait(timeout=8)
                        except subprocess.TimeoutExpired:
                            process.kill()
                            process.wait()
                stack.callback(stop)
                deadline = time.monotonic() + 120
                while time.monotonic() < deadline:
                    if process.poll() is not None:
                        raise SystemExit(f"llama.cpp terminó con código {process.returncode}. Comprobá memoria y compatibilidad de CPU.")
                    try:
                        with urlopen(f"http://127.0.0.1:{config.LOCAL_PORT}/health", timeout=2) as response:
                            if response.status == 200:
                                break
                    except (URLError, TimeoutError):
                        time.sleep(0.5)
                else:
                    raise SystemExit("llama.cpp tardó más de dos minutos en cargar.")
        print(f"SERAPH en http://127.0.0.1:{config.PORT}   |   Ctrl+C para cerrar", flush=True)
        uvicorn.run("app.main:app", host="127.0.0.1", port=config.PORT, access_log=False, ws_max_size=65536)


if __name__ == "__main__":
    main()

