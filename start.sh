#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR"

HOST="${HOLODECK_HOST:-127.0.0.1}"
PORT="${HOLODECK_PORT:-8080}"
VENV_DIR="$SCRIPT_DIR/.venv"
LOG_DIR="$SCRIPT_DIR/data"
LOG_FILE="$LOG_DIR/holodeck.log"

IS_TERMUX=0
if [[ -n "${TERMUX_VERSION:-}" ]] || [[ "${PREFIX:-}" == *"com.termux"* ]]; then
  IS_TERMUX=1
fi

echo "=============================================="
echo "  HoloDeck — Holographic AI Assistant HUD"
echo "=============================================="

if ! command -v python3 >/dev/null 2>&1; then
  echo "[ERROR] python3 not found."
  if [[ "$IS_TERMUX" -eq 1 ]]; then
    echo "Termux detected. Install prerequisites first:"
    echo "  pkg update && pkg install -y python git openssl libffi clang"
    echo "Optional for battery stats:"
    echo "  pkg install -y termux-api"
  else
    echo "Please install Python 3.10+ and re-run ./start.sh."
  fi
  exit 1
fi

if [[ "$IS_TERMUX" -eq 1 ]]; then
  echo "[INFO] Termux environment detected."
  if ! command -v termux-battery-status >/dev/null 2>&1; then
    echo "[TIP] Install 'pkg install termux-api' + the Termux:API Android app for battery telemetry."
  fi
fi

# Create virtual environment if missing
if [[ ! -x "$VENV_DIR/bin/python" ]]; then
  echo "[INFO] Creating Python virtual environment at $VENV_DIR ..."
  python3 -m venv "$VENV_DIR"
fi

# Activate virtual environment
# shellcheck disable=SC1091
source "$VENV_DIR/bin/activate"

# Install missing requirements
if ! python -c "import fastapi, uvicorn, websockets, httpx, pydantic, dotenv, psutil" >/dev/null 2>&1; then
  echo "[INFO] Installing Python dependencies from requirements.txt ..."
  pip install --upgrade pip
  pip install -r "$SCRIPT_DIR/requirements.txt"
fi

mkdir -p "$LOG_DIR"
touch "$LOG_FILE"

echo "[INFO] Starting HoloDeck on http://${HOST}:${PORT}"
echo "[INFO] Logs streaming to ${LOG_FILE}"
echo "[INFO] Open http://${HOST}:${PORT} in Chrome (or mirror via ScreenOnAuto for Android Auto)."

exec uvicorn backend.server:app --host "$HOST" --port "$PORT" 2>&1 | tee -a "$LOG_FILE"
