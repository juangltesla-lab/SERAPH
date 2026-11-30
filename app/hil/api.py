"""Sesión de banco exclusiva, asociada a la conexión abierta del laboratorio."""
import asyncio
import threading
from concurrent.futures import ThreadPoolExecutor

from fastapi import WebSocket, WebSocketDisconnect


_reservation = threading.Lock()


async def serve(socket: WebSocket):
    await socket.accept()
    if not _reservation.acquire(blocking=False):
        await socket.send_json({"type": "error", "message": "El banco está ocupado en otra sesión."})
        await socket.close()
        return
    bench = cameras = None
    listener = None
    executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="hil-camera")
    loop = asyncio.get_running_loop()
    try:
        setup = await asyncio.wait_for(socket.receive_json(), timeout=8)
        if not isinstance(setup, dict) or setup.get("mode") not in ("software", "usb"):
            raise ValueError("Elegí modo USB o software.")
        port = setup.get("port") if setup["mode"] == "usb" else None
        if setup["mode"] == "usb" and (not isinstance(port, str) or not port.strip()):
            raise ValueError("Elegí un puerto para el controlador físico.")
        # Importar las bibliotecas nativas fuera del bucle principal.
        def prepare():
            from .bench import Bench
            from .physics import CameraPair
            return Bench(port), CameraPair
        bench, camera_class = await asyncio.to_thread(prepare)
        bench.thread.start()
        listener = asyncio.create_task(socket.receive())
        camera_error = ""
        try:
            cameras = await loop.run_in_executor(executor, camera_class)
        except Exception as exc:
            camera_error = f"No se pudo iniciar el render 3D: {exc}"
        last_seq = 0
        while not listener.done():
            if bench.failure:
                raise ValueError(bench.failure)
            with bench.lock:
                sample = bench.latest
            if sample and sample[0]["seq"] != last_seq:
                state, pose = sample
                last_seq = state["seq"]
                views = {}
                if cameras and not camera_error:
                    try:
                        views, thumb = await loop.run_in_executor(executor, cameras.render, pose, state["led"])
                        with bench.lock:
                            bench.eye_sample = (state["t_s"], thumb)
                    except Exception as exc:
                        camera_error = f"Render interrumpido: {exc}"
                        with bench.lock:
                            bench.eye_sample = None
                await socket.send_json({"type": "frame", "state": state, "views": views, "camera_error": camera_error})
            await asyncio.sleep(.09)
    except WebSocketDisconnect:
        pass
    except (OSError, RuntimeError, ValueError, TimeoutError, ImportError) as exc:
        try:
            await socket.send_json({"type": "error", "message": str(exc) or "Falló la conexión HIL."})
        except (OSError, RuntimeError):
            pass
    finally:
        try:
            if listener:
                listener.cancel()
                await asyncio.gather(listener, return_exceptions=True)
            if bench:
                bench.stop.set()
                if bench.thread.ident is not None:
                    await asyncio.to_thread(bench.thread.join)
            if cameras:
                await loop.run_in_executor(executor, cameras.close)
        finally:
            executor.shutdown(wait=False, cancel_futures=True)
            _reservation.release()
            try:
                await socket.close()
            except (OSError, RuntimeError):
                pass
