#!/usr/bin/env bash
set -euo pipefail

export WORKSPACE_DIR="${WORKSPACE_DIR:-/workspace}"
export SERVER_DIR="${WORKSPACE_DIR}/vast-pyworker"
export MODEL_LOG="${MODEL_LOG:-${WORKSPACE_DIR}/serve.log}"
export PYWORKER_REPO="${PYWORKER_REPO:-https://github.com/SatyaRy/frost-tts-pyworker}"
export WORKER_PORT="${WORKER_PORT:-3000}"
export USE_SSL="${USE_SSL:-true}"

mkdir -p "$WORKSPACE_DIR"

echo "==> [Frost Serverless] Cloning/updating ${PYWORKER_REPO} -> ${SERVER_DIR}"
if [[ ! -d "$SERVER_DIR" ]]; then
  git clone --depth 1 "$PYWORKER_REPO" "$SERVER_DIR"
else
  (cd "$SERVER_DIR" && git pull --ff-only) || true
fi

echo "==> [Frost Serverless] Installing VoxCPM2 model server dependencies..."
if [[ -f /venv/main/bin/activate ]]; then
  # shellcheck disable=SC1091
  source /venv/main/bin/activate
fi
PIP_FLAGS=""
if [[ -z "${VIRTUAL_ENV:-}" ]]; then
  PIP_FLAGS="--break-system-packages"
fi
pip install -q $PIP_FLAGS voxcpm fastapi "uvicorn[standard]" httpx soundfile pydantic huggingface_hub

echo "==> [Frost Serverless] Starting VoxCPM2-Khmer FastAPI server on 127.0.0.1:8000..."
pkill -f "serve_voxcpm2.py" || true
: > "$MODEL_LOG"
export VOXCPM_MODEL_ID="${VOXCPM_MODEL_ID:-ravuthz/VoxCPM2-khmer}"
export VOXCPM_VOICES_DIR="${SERVER_DIR}/voices"
export VOXCPM_DEFAULT_VOICE_PRESET="${VOXCPM_DEFAULT_VOICE_PRESET:-frost}"
export HOST="127.0.0.1"
export PORT="8000"
nohup python3 "${SERVER_DIR}/serve_voxcpm2.py" >> "$MODEL_LOG" 2>&1 &

echo "==> [Frost Serverless] Launching Vast.ai official start_server.sh (PyWorker on port ${WORKER_PORT})..."
exec bash -c "curl -fsSL https://raw.githubusercontent.com/vast-ai/pyworker/main/start_server.sh | bash"
