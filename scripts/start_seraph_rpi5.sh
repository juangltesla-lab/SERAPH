#!/usr/bin/env bash
# Arranque ligero de SERAPH DROID optimizado para Raspberry Pi 5 (8 GB ARM64)
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
VENV_DIR="${SERAPH_VENV:-$HOME/.local/share/seraph/venv}"

export SERAPH_HOST="${SERAPH_HOST:-127.0.0.1}"
export SERAPH_PORT="${SERAPH_PORT:-8765}"
export SERAPH_GRAPHICS_PROFILE="${SERAPH_GRAPHICS_PROFILE:-embedded}"
export NODE_PATH="$HOME/.local/share/seraph/js/node_modules:${NODE_PATH:-}"

cd "$ROOT_DIR"
exec "$VENV_DIR/bin/python" -m uvicorn app.main:app --host "$SERAPH_HOST" --port "$SERAPH_PORT" --workers 1
