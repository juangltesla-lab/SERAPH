#!/usr/bin/env bash
# Instalador reproducible de SERAPH DROID para Raspberry Pi 5 (ARM64 · 8 GB RAM) / Linux
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT_DIR"

echo "[SERAPH] Verificando dependencias del sistema (ARM64/Linux)..."
command -v python3 >/dev/null 2>&1 || { echo "Error: python3 no encontrado."; exit 1; }
command -v node >/dev/null 2>&1 || { echo "Aviso: node no encontrado; instálalo (sudo apt install nodejs npm) para renderizado KaTeX MathML."; }

VENV_DIR="${SERAPH_VENV:-$HOME/.local/share/seraph/venv}"
mkdir -p "$(dirname "$VENV_DIR")"

if [ ! -d "$VENV_DIR" ]; then
  echo "[SERAPH] Creando entorno virtual en $VENV_DIR..."
  python3 -m venv "$VENV_DIR"
fi

"$VENV_DIR/bin/python" -m pip install --upgrade pip wheel
"$VENV_DIR/bin/pip" install -r requirements.txt

if command -v npm >/dev/null 2>&1; then
  JS_DIR="$HOME/.local/share/seraph/js"
  mkdir -p "$JS_DIR"
  if [ ! -d "$JS_DIR/node_modules/katex" ]; then
    echo "[SERAPH] Instalando KaTeX local en $JS_DIR..."
    (cd "$JS_DIR" && npm init -y >/dev/null 2>&1 || true && npm install katex)
  fi
fi

if [ ! -f "$ROOT_DIR/.env" ]; then
  cp "$ROOT_DIR/.env.example" "$ROOT_DIR/.env"
  chmod 600 "$ROOT_DIR/.env"
  echo "[SERAPH] Se creó .env desde .env.example. Completa tus claves antes de iniciar."
fi

echo "[SERAPH] Ejecutando diagnóstico de instalación..."
"$VENV_DIR/bin/python" scripts/diagnose_seraph.py
echo "[SERAPH] Instalación completada. Usa ./scripts/start_seraph_rpi5.sh para arrancar."
