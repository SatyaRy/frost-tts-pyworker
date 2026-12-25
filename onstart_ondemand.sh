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

# 2. Install Python dependencies ONCE per persistent container disk (use uv for ~5x faster cold boot)
if [[ ! -f "$DEPS_MARKER" ]]; then
  echo "==> [Frost FastBoot] First boot: installing VoxCPM2 + FastAPI dependencies..."
  TORCH_CUDA_TAG=$(python3 -c "import torch; c=(torch.version.cuda or '12.6').replace('.',''); print(f'cu{c}')" 2>/dev/null || echo "cu126")
  TORCH_VER=$(python3 -c "import torch; print(torch.__version__.split('+')[0])" 2>/dev/null || echo "")
  if command -v uv >/dev/null 2>&1; then
    uv pip install --python "$(which python3)" voxcpm fastapi "uvicorn[standard]" httpx soundfile pydantic huggingface_hub
    # Ensure torchaudio matches the container's CUDA runtime (avoid PyPI cu13 mismatch on cu12x images)
    if [[ "$TORCH_CUDA_TAG" == cu12* ]]; then
      uv pip install --python "$(which python3)" --reinstall --no-deps --index-url "https://download.pytorch.org/whl/${TORCH_CUDA_TAG}" "torchaudio${TORCH_VER:+==${TORCH_VER}}" || \
      uv pip install --python "$(which python3)" --reinstall --no-deps --index-url "https://download.pytorch.org/whl/${TORCH_CUDA_TAG}" torchaudio || true
    fi
  else
    PIP_FLAGS=""
    if [[ -z "${VIRTUAL_ENV:-}" ]]; then
      PIP_FLAGS="--break-system-packages"
    fi
    pip install -q $PIP_FLAGS voxcpm fastapi "uvicorn[standard]" httpx soundfile pydantic huggingface_hub
  fi
  touch "$DEPS_MARKER"
else
  echo "==> [Frost FastBoot] Cached dependencies found (${DEPS_MARKER}) — skipping pip install!"
fi

# 3. Pre-download VoxCPM2-Khmer weights ONCE onto local NVMe disk for ~6s fast-resume loads
if [[ ! -f "${MODEL_DIR}/model.safetensors" ]]; then
  echo "==> [Frost FastBoot] First boot: caching ${VOXCPM_MODEL_ID:-ravuthz/VoxCPM2-khmer} to ${MODEL_DIR}..."
  HF_XET_HIGH_PERFORMANCE=1 python3 -c "from huggingface_hub import snapshot_download; snapshot_download('${VOXCPM_MODEL_ID:-ravuthz/VoxCPM2-khmer}', local_dir='${MODEL_DIR}')"
else
  echo "==> [Frost FastBoot] Cached NVMe weights found (${MODEL_DIR}) — skipping HuggingFace download!"
fi

# 3b. Pre-download RCB Mood LoRA (r=64, alpha=128) ONCE onto local NVMe disk for instant mood acting
export RCB_LORA_DIR="${WORKSPACE_DIR}/models/lora/rcb"
export RCB_LORA_RELEASE_TAG="${RCB_LORA_RELEASE_TAG:-rcb-mood-lora-v1}"
mkdir -p "$RCB_LORA_DIR"
if [[ ! -f "${RCB_LORA_DIR}/lora_weights.safetensors" || ! -f "${RCB_LORA_DIR}/lora_config.json" ]]; then
  echo "==> [Frost FastBoot] Caching RCB Mood LoRA (${RCB_LORA_RELEASE_TAG}) to ${RCB_LORA_DIR}..."
  curl -fsSL "https://github.com/SatyaRy/frost-tts-pyworker/releases/download/${RCB_LORA_RELEASE_TAG}/lora_config.json" -o "${RCB_LORA_DIR}/lora_config.json" || true
  curl -fsSL "https://github.com/SatyaRy/frost-tts-pyworker/releases/download/${RCB_LORA_RELEASE_TAG}/lora_weights.safetensors" -o "${RCB_LORA_DIR}/lora_weights.safetensors" || true
else
  echo "==> [Frost FastBoot] Cached RCB Mood LoRA found (${RCB_LORA_DIR}) — skipping download!"
fi

# 4. Launch fast VoxCPM2 server (VOXCPM_OPTIMIZE=false avoids 2-3 min torch.compile stall with zero quality loss)
echo "==> [Frost FastBoot] Starting serve_voxcpm2.py on 0.0.0.0:8000..."
pkill -f "serve_voxcpm2.py" || true
# Prefer venv NVIDIA cuDNN/cuBLAS libs + host libcuda over /usr/local/cuda/compat (fixes Vast CUDA Error 804)
NVIDIA_LIBS=$(find /venv/main/lib/python*/site-packages/nvidia -maxdepth 2 -name lib -type d 2>/dev/null | paste -sd: - || true)
export LD_LIBRARY_PATH="${NVIDIA_LIBS:+${NVIDIA_LIBS}:}/usr/lib/x86_64-linux-gnu:/usr/local/nvidia/lib64"
export VOXCPM_LOCAL_MODEL_DIR="${MODEL_DIR}"
export VOXCPM_MODEL_ID="${VOXCPM_MODEL_ID:-ravuthz/VoxCPM2-khmer}"
export VOXCPM_OPTIMIZE="${VOXCPM_OPTIMIZE:-false}"
export VOXCPM_VOICES_DIR="${SERVER_DIR}/voices"
export VOXCPM_RCB_LORA_PATH="${RCB_LORA_DIR}"
export VOXCPM_DEFAULT_VOICE_PRESET="${VOXCPM_DEFAULT_VOICE_PRESET:-frost}"
export HOST="0.0.0.0"
export PORT="8000"

nohup python3 "${SERVER_DIR}/serve_voxcpm2.py" >> "$MODEL_LOG" 2>&1 &
echo "==> [Frost FastBoot] Worker launched (PID=$!), logging to ${MODEL_LOG}"
