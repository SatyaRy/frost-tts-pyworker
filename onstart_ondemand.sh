#!/usr/bin/env bash
set -euo pipefail

export WORKSPACE_DIR="${WORKSPACE_DIR:-/workspace}"
export SERVER_DIR="${WORKSPACE_DIR}/frost-tts-pyworker"
export MODEL_LOG="${MODEL_LOG:-${WORKSPACE_DIR}/serve.log}"
export PYWORKER_REPO="${PYWORKER_REPO:-https://github.com/SatyaRy/frost-tts-pyworker}"

mkdir -p "$WORKSPACE_DIR"

exec > >(tee -a "${WORKSPACE_DIR}/onstart.log") 2>&1

echo "==> [Frost On-Demand] Cloning/updating ${PYWORKER_REPO} -> ${SERVER_DIR}"
if [[ ! -d "$SERVER_DIR" ]]; then
  git clone --depth 1 "$PYWORKER_REPO" "$SERVER_DIR"
else
  (cd "$SERVER_DIR" && git pull --ff-only) || true
fi

if [[ -f /venv/main/bin/activate ]]; then
  # shellcheck disable=SC1091
  source /venv/main/bin/activate
fi

PIP_FLAGS=""
if [[ -z "${VIRTUAL_ENV:-}" ]]; then
  PIP_FLAGS="--break-system-packages"
fi

echo "==> [Frost On-Demand] Installing VoxCPM2 FastAPI dependencies..."
pip install -q $PIP_FLAGS voxcpm fastapi "uvicorn[standard]" httpx soundfile pydantic huggingface_hub

echo "==> [Frost On-Demand] Starting serve_voxcpm2.py on 0.0.0.0:8000..."
pkill -f "serve_voxcpm2.py" || true
export VOXCPM_MODEL_ID="${VOXCPM_MODEL_ID:-ravuthz/VoxCPM2-khmer}"
export VOXCPM_VOICES_DIR="${SERVER_DIR}/voices"
export VOXCPM_DEFAULT_VOICE_PRESET="${VOXCPM_DEFAULT_VOICE_PRESET:-frost}"
export HOST="0.0.0.0"
export PORT="8000"

nohup python3 "${SERVER_DIR}/serve_voxcpm2.py" >> "$MODEL_LOG" 2>&1 &
echo "==> [Frost On-Demand] Worker launched (PID=$!), logging to ${MODEL_LOG}"
