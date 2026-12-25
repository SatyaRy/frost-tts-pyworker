#!/usr/bin/env bash
set -euo pipefail

export WORKSPACE_DIR="${WORKSPACE_DIR:-/workspace}"
export SERVER_DIR="${WORKSPACE_DIR}/frost-tts-pyworker"
export MODEL_DIR="${WORKSPACE_DIR}/models/VoxCPM2-khmer"
export MODEL_LOG="${MODEL_LOG:-${WORKSPACE_DIR}/serve.log}"
export PYWORKER_REPO="${PYWORKER_REPO:-https://github.com/SatyaRy/frost-tts-pyworker}"
export DEPS_MARKER="${WORKSPACE_DIR}/.frost_deps_v1"

mkdir -p "$WORKSPACE_DIR" "${WORKSPACE_DIR}/models"

exec > >(tee -a "${WORKSPACE_DIR}/onstart.log") 2>&1
date -u

if [[ -f /venv/main/bin/activate ]]; then
  # shellcheck disable=SC1091
  source /venv/main/bin/activate
fi

# 1. Fast code sync (fast-resume skips clone; pulls latest voices/scripts in <1s)
if [[ ! -d "$SERVER_DIR" ]]; then
  echo "==> [Frost FastBoot] Cloning ${PYWORKER_REPO} -> ${SERVER_DIR}"
  git clone --depth 1 "$PYWORKER_REPO" "$SERVER_DIR"
else
  echo "==> [Frost FastBoot] Updating existing repo at ${SERVER_DIR}"
  (cd "$SERVER_DIR" && git pull --ff-only) || true
fi

# 2. Install Python dependencies ONCE per persistent container disk
if [[ ! -f "$DEPS_MARKER" ]]; then
  echo "==> [Frost FastBoot] First boot: installing VoxCPM2 + FastAPI dependencies..."
  PIP_FLAGS=""
  if [[ -z "${VIRTUAL_ENV:-}" ]]; then
    PIP_FLAGS="--break-system-packages"
  fi
  pip install -q $PIP_FLAGS voxcpm fastapi "uvicorn[standard]" httpx soundfile pydantic huggingface_hub
  touch "$DEPS_MARKER"
else
  echo "==> [Frost FastBoot] Cached dependencies found (${DEPS_MARKER}) — skipping pip install!"
fi

# 3. Pre-download VoxCPM2-Khmer weights ONCE onto local NVMe disk for ~6s fast-resume loads
if [[ ! -f "${MODEL_DIR}/model.safetensors" ]]; then
  echo "==> [Frost FastBoot] First boot: caching ${VOXCPM_MODEL_ID:-ravuthz/VoxCPM2-khmer} to ${MODEL_DIR}..."
  python3 -c "from huggingface_hub import snapshot_download; snapshot_download('${VOXCPM_MODEL_ID:-ravuthz/VoxCPM2-khmer}', local_dir='${MODEL_DIR}')"
else
  echo "==> [Frost FastBoot] Cached NVMe weights found (${MODEL_DIR}) — skipping HuggingFace download!"
fi

# 4. Optional RCB LoRA checkpoint (only create directory if archive actually downloads cleanly)
RCB_LORA_URL="${VOXCPM_RCB_LORA_URL:-https://github.com/SatyaRy/frost-tts-pyworker/releases/download/rcb-lora-v1/rcb_lora.tar.gz}"
if [[ ! -f "${SERVER_DIR}/lora/rcb/lora_config.json" ]]; then
  if curl -fsSL "$RCB_LORA_URL" -o /tmp/rcb_lora.tar.gz 2>/dev/null; then
    mkdir -p "${SERVER_DIR}/lora/rcb"
    tar -xzf /tmp/rcb_lora.tar.gz -C "${SERVER_DIR}/lora/rcb"
    rm -f /tmp/rcb_lora.tar.gz
    echo "==> [Frost FastBoot] Loaded RCB LoRA checkpoint into ${SERVER_DIR}/lora/rcb"
  else
    rm -rf "${SERVER_DIR}/lora/rcb" /tmp/rcb_lora.tar.gz
  fi
fi

# 5. Launch fast VoxCPM2 server (VOXCPM_OPTIMIZE=false avoids 2-3 min torch.compile stall with zero quality loss)
echo "==> [Frost FastBoot] Starting serve_voxcpm2.py on 0.0.0.0:8000..."
pkill -f "serve_voxcpm2.py" || true
export VOXCPM_LOCAL_MODEL_DIR="${MODEL_DIR}"
export VOXCPM_MODEL_ID="${VOXCPM_MODEL_ID:-ravuthz/VoxCPM2-khmer}"
export VOXCPM_OPTIMIZE="${VOXCPM_OPTIMIZE:-false}"
export VOXCPM_VOICES_DIR="${SERVER_DIR}/voices"
export VOXCPM_DEFAULT_VOICE_PRESET="${VOXCPM_DEFAULT_VOICE_PRESET:-frost}"
export HOST="0.0.0.0"
export PORT="8000"

nohup python3 "${SERVER_DIR}/serve_voxcpm2.py" >> "$MODEL_LOG" 2>&1 &
echo "==> [Frost FastBoot] Worker launched (PID=$!), logging to ${MODEL_LOG}"
