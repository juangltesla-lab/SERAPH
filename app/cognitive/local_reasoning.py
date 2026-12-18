"""On-demand text inference using the installed SERAPH runtime. No downloads."""
from __future__ import annotations

import asyncio
import atexit
import os
import secrets
import socket
import subprocess
import threading
import time
from contextlib import asynccontextmanager
from pathlib import Path

import httpx

from .. import config

_lock = threading.Lock()
_child = None
_address = ""
_key = ""
_idle = None
_leases = 0


def _owned_stop():
    global _child
    with _lock:
        if _leases or not _child:
            return
        proc, _child = _child, None
        if proc.poll() is None:
            proc.terminate()
            try:
                proc.wait(timeout=3)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait(timeout=2)


atexit.register(_owned_stop)


def installed():
    from ..assets import ENGINE, MODELS, WEIGHTS
    return (Path(ENGINE) / "llama-server.exe", Path(MODELS) / WEIGHTS)


def _lease():
    global _child, _address, _key, _leases
    with _lock:
        if _idle:
            _idle.cancel()
        if not _child or _child.poll() is not None:
            server, model = installed()
            if not server.is_file() or not model.is_file():
                raise OSError("No hay un modelo de texto instalado.")
            with socket.socket() as sock:
                sock.bind(("127.0.0.1", 0))
                port = sock.getsockname()[1]
            _address, _key = f"http://127.0.0.1:{port}/v1", secrets.token_hex(20)
            cmd = [str(server), "-m", str(model), "--alias", "seraph-local", "--host", "127.0.0.1",
                   "--port", str(port), "--api-key", _key, "--no-warmup", "--no-webui", "--log-disable",
                   "--sleep-idle-seconds", "100", "-np", "1", "-c", "4096", "-t", "3"]
            _child = subprocess.Popen(cmd, cwd=server.parent, stdin=subprocess.DEVNULL,
                                      stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                                      creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
        _leases += 1
        return _address, _key, _child


def _release():
    global _leases, _idle
    with _lock:
        _leases -= 1
        if not _leases:
            _idle = threading.Timer(90, _owned_stop)
            _idle.daemon = True
            _idle.start()


@asynccontextmanager
async def local_endpoint():
    """Prefer the configured, already running local core. Never stop another process."""
    if config.CHAT.kind != "local":
        raise OSError("El núcleo local no está configurado.")
    async with httpx.AsyncClient(trust_env=False, timeout=.45) as client:
        try:
            r = await client.get(config.CHAT.url + "/models")
            available = any(m.get("id") == config.CHAT.model for m in r.json().get("data", []))
        except (httpx.HTTPError, ValueError, TypeError, AttributeError):
            available = False
        if available:
            yield config.CHAT.url, {}
            return
        url, key, proc = _lease()
        try:
            headers = {"Authorization": "Bearer " + key}
            # Only extend startup for a process that actually reports loading.
            until = time.monotonic() + 18
            loading_deadline = until + 20
            while time.monotonic() < until and proc.poll() is None:
                try:
                    res = await client.get(url + "/models", headers=headers)
                except httpx.RequestError:
                    res = None
                if res is not None and res.is_success:
                    yield url, headers
                    return
                if res is not None and res.status_code == 503 and "loading model" in res.text.lower():
                    until = loading_deadline
                await asyncio.sleep(.3)
            raise OSError("No arrancó el núcleo local.")
        finally:
            _release()


async def local_json(prompt, *, tokens=220, timeout=30, schema=None):
    """Bounded JSON generation for reasoning. Send only the supplied task to loopback."""
    response_format = {"type":"json_object"}
    if schema:
        response_format["schema"] = schema
    body = {"model":"seraph-local", "temperature":.1, "max_tokens":tokens,
            "messages":[{"role":"user", "content":prompt}],
            "response_format":response_format}
    try:
        async with asyncio.timeout(timeout), local_endpoint() as (url, headers):
            async with httpx.AsyncClient(trust_env=False, timeout=timeout) as client:
                response = await client.post(url + "/chat/completions", headers=headers, json=body)
                response.raise_for_status()
                return response.json()["choices"][0]["message"]["content"] or ""
    except (httpx.HTTPError, OSError, TimeoutError, KeyError, ValueError, TypeError, IndexError):
        return ""
