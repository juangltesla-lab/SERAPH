#!/usr/bin/env bash
# Arranque en modo kiosco para SERAPH DROID sobre Raspberry Pi 5 (8 GB RAM)
# Pantalla táctil horizontal integrada en el torso del robot.
set -euo pipefail

APP_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PORT="${SERAPH_PORT:-8765}"
URL="http://127.0.0.1:${PORT}/"

export SERAPH_GRAPHICS_PROFILE="${SERAPH_GRAPHICS_PROFILE:-embedded}"
export SERAPH_RINGS_COUNT="${SERAPH_RINGS_COUNT:-9}"
export SERAPH_TTS_FALLBACK="${SERAPH_TTS_FALLBACK:-1}"
export SERAPH_ABRIR="0"
export PYTHONUTF8="1"

cd "$APP_DIR"

# Iniciar backend si el puerto aún no responde
if ! curl -sf "${URL}api/status" >/dev/null 2>&1; then
  PYTHON_BIN="${SERAPH_PYTHON:-python3}"
  "$PYTHON_BIN" -m uvicorn app.main:app --host 127.0.0.1 --port "$PORT" --log-level warning &
  SERVER_PID=$!
  trap 'kill "$SERVER_PID" 2>/dev/null || true' EXIT
  for _ in $(seq 1 40); do
    if curl -sf "${URL}api/status" >/dev/null 2>&1; then
      break
    fi
    sleep 0.25
  done
fi

CHROMIUM_BIN="$(command -v chromium-browser || command -v chromium || true)"
if [ -z "$CHROMIUM_BIN" ]; then
  echo "No se encontró Chromium instalado en esta Raspberry Pi." >&2
  exit 1
fi

exec "$CHROMIUM_BIN" \
  --kiosk \
  --app="$URL" \
  --noerrdialogs \
  --disable-infobars \
  --disable-session-crashed-bubble \
  --disable-features=TranslateUI \
  --enable-webgl \
  --ignore-gpu-blocklist \
  --autoplay-policy=no-user-gesture-required \
  --check-for-update-interval=31536000 \
  --overscroll-history-navigation=0
