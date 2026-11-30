"""Instalación reproducible de los componentes locales de Windows x64."""
import hashlib
import os
import shutil
import subprocess
import tempfile
import zipfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from .config import HOME

MODELS = HOME / "models"
ENGINE = HOME / "llama-b12651"
HF = "https://huggingface.co/ggml-org/Qwen2.5-VL-3B-Instruct-GGUF/resolve/5037fcf163dd95d1e41d1974465f0898ed108ca2/"
WEIGHTS = "Qwen2.5-VL-3B-Instruct-Q4_K_M.gguf"
PROJECTOR = "mmproj-Qwen2.5-VL-3B-Instruct-Q8_0.gguf"
FILES = {
    WEIGHTS: (HF + WEIGHTS, 1929901056, "d02fe9b69ad8cadbbd228e387667af66612c44bed29ffc8eb1e7caf9ac486c12"),
    PROJECTOR: (HF + PROJECTOR, 844757728, "980c9b2f78c04e6cff93d277ada09e768394f112d75db3b4e9dea8a69f9fb904"),
    "llama.zip": ("https://github.com/ggml-org/llama.cpp/releases/download/b12651/llama-b12651-bin-win-cpu-x64.zip",
                  25096571, "b2d794fa7587aba29f654d717ff9b73e31caeabf50a7766692903008bbe0855d"),
    "vosk.zip": ("https://alphacephei.com/vosk/models/vosk-model-small-es-0.42.zip",
                 39817833, "09b239888f633ef2f0b4e09736e3d9936acfd810bc65d53fad45261762c6511f"),
}


def asset(name: str) -> Path:
    url, size, digest = FILES[name]
    MODELS.mkdir(parents=True, exist_ok=True)
    target = MODELS / name
    if target.is_file() and target.stat().st_size == size:
        with target.open("rb") as stream:
            if hashlib.file_digest(stream, "sha256").hexdigest() == digest:
                return target
    print(f"Descargando {name} ({size // 1_000_000} MB)...", flush=True)
    with tempfile.TemporaryDirectory(dir=MODELS) as temp:
        folder = Path(temp)
        combined = folder / "descarga"
        curl = ["curl", "-fLsS", "--retry", "3", "--connect-timeout", "20", "--max-time", "240"]
        if name.endswith(".gguf"):
            step = 8 * 1024 * 1024

            def fetch(start: int) -> Path:
                end = min(start + step, size) - 1
                part = folder / str(start)
                subprocess.run([*curl, "--range", f"{start}-{end}", url + f"?part={start}", "-o", str(part)], check=True)
                if part.stat().st_size != end-start+1:
                    raise RuntimeError(f"Descarga parcial no válida: {name} ({start})")
                return part

            with ThreadPoolExecutor(max_workers=4) as pool, combined.open("wb") as out:
                for part in pool.map(fetch, range(0, size, step)):
                    with part.open("rb") as stream:
                        shutil.copyfileobj(stream, out)
                    part.unlink()
        else:
            subprocess.run([*curl, url, "-o", str(combined)], check=True)
        with combined.open("rb") as stream:
            if hashlib.file_digest(stream, "sha256").hexdigest() != digest:
                raise RuntimeError(f"SHA-256 incorrecto: {name}")
        os.replace(combined, target)
    return target


def unpack(name: str, destination: Path, marker: Path):
    if marker.is_file():
        return
    archive = asset(name)
    destination.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=destination.parent) as temp:
        with zipfile.ZipFile(archive) as files:
            files.extractall(temp)
        shutil.copytree(temp, destination, dirs_exist_ok=True)

