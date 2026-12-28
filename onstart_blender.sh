#!/usr/bin/env bash
set -euo pipefail

export WORKSPACE_DIR="${WORKSPACE_DIR:-/workspace}"
export WORKER_DIR="${WORKSPACE_DIR}/frost-tts-pyworker"
export BAKED_WORKER_DIR="/opt/frost-tts-pyworker"
export BLENDER_VERSION="${BLENDER_VERSION:-5.3.1}"
export BLENDER_DIR="${WORKSPACE_DIR}/blender"
export BAKED_BLENDER_DIR="/opt/blender"
export PYWORKER_REPO="${PYWORKER_REPO:-https://github.com/SatyaRy/frost-tts-pyworker}"
export SYS_MARKER="${WORKSPACE_DIR}/.blender_sys_v2"
export PY_MARKER="${WORKSPACE_DIR}/.blender_py_v1"
export WORKER_LOG="${WORKSPACE_DIR}/blender_serve.log"

mkdir -p "$WORKSPACE_DIR"
exec > >(tee -a "${WORKSPACE_DIR}/blender_onstart.log") 2>&1
date -u

PREBUILT_IMAGE="false"
if [[ -f "/.frost_image_ready" && -x "${BAKED_BLENDER_DIR}/blender" ]]; then
  BAKED_VER=$("${BAKED_BLENDER_DIR}/blender" --version 2>/dev/null | head -n 1 || true)
  if [[ "$BAKED_VER" == *"${BLENDER_VERSION}"* ]]; then
    PREBUILT_IMAGE="true"
    export BLENDER_DIR="$BAKED_BLENDER_DIR"
    echo "==> [Frost Blender ${BLENDER_VERSION}] Prebuilt Docker image detected (${BAKED_VER}) — skipping apt, Blender download, and pip!"
  fi
fi

if [[ "$PREBUILT_IMAGE" != "true" ]]; then
  # 1. Install minimal headless EGL/OpenGL/Vulkan + ffmpeg + python3 ONCE on persistent disk
  if [[ ! -f "$SYS_MARKER" ]]; then
    echo "==> [Frost Blender ${BLENDER_VERSION}] First boot: installing headless EGL/Vulkan/OpenGL + ffmpeg..."
    export DEBIAN_FRONTEND=noninteractive
    apt-get update -qq
    apt-get install -y -qq --no-install-recommends \
      ca-certificates curl git xz-utils ffmpeg python3 python3-pip \
      libx11-6 libxrender1 libxxf86vm1 libxfixes3 libxi6 libxkbcommon0 \
      libsm6 libgl1 libgl1-mesa-dri libglu1-mesa libegl1 libvulkan1 libgomp1 >/dev/null
    touch "$SYS_MARKER"
  else
    echo "==> [Frost Blender ${BLENDER_VERSION}] Cached system libs found — skipping apt!"
  fi

  # 2. Download official Blender ONCE onto persistent NVMe
  INSTALLED_VER=""
  if [[ -x "${BLENDER_DIR}/blender" ]]; then
    INSTALLED_VER=$("${BLENDER_DIR}/blender" --version 2>/dev/null | head -n 1 || true)
  fi

  if [[ "$INSTALLED_VER" != *"${BLENDER_VERSION}"* ]]; then
    echo "==> [Frost Blender ${BLENDER_VERSION}] Downloading official Blender ${BLENDER_VERSION}..."
    BLENDER_MAJOR="${BLENDER_VERSION%.*}"
    BLENDER_URL="https://download.blender.org/release/Blender${BLENDER_MAJOR}/blender-${BLENDER_VERSION}-linux-x64.tar.xz"
    rm -rf "$BLENDER_DIR"
    mkdir -p "$BLENDER_DIR"
    curl -fsSL "$BLENDER_URL" | tar -xJ --strip-components=1 -C "$BLENDER_DIR"
    "${BLENDER_DIR}/blender" --version | head -n 2
  else
    echo "==> [Frost Blender ${BLENDER_VERSION}] Cached Blender found (${INSTALLED_VER}) — skipping download!"
  fi

  # 4. Install lightweight Python server deps ONCE (PEP 668 safe on Ubuntu 24.04)
  if [[ ! -f "$PY_MARKER" ]]; then
    echo "==> [Frost Blender ${BLENDER_VERSION}] Installing FastAPI + Uvicorn + httpx..."
    pip3 install -q --break-system-packages fastapi "uvicorn[standard]" httpx pydantic 2>/dev/null || \
      pip3 install -q fastapi "uvicorn[standard]" httpx pydantic
    touch "$PY_MARKER"
  else
    echo "==> [Frost Blender ${BLENDER_VERSION}] Cached Python deps found — skipping pip!"
  fi
fi

# 3. Sync lightweight worker scripts (<1s on fast-resume), falling back to baked image scripts if offline
if [[ ! -d "$WORKER_DIR" ]]; then
  if ! git clone --depth 1 "$PYWORKER_REPO" "$WORKER_DIR"; then
    if [[ -d "$BAKED_WORKER_DIR" ]]; then
      echo "==> [Frost Blender ${BLENDER_VERSION}] Git clone failed; using baked worker scripts at ${BAKED_WORKER_DIR}"
      WORKER_DIR="$BAKED_WORKER_DIR"
    else
      exit 1
    fi
  fi
else
  (cd "$WORKER_DIR" && git pull --ff-only) || true
fi

# 5. Configure persistent NVIDIA/OpenGL/CUDA shader caches on NVMe so repeat
# renders skip shader compilation overhead (~20-30s saved per render!)
export __GL_SHADER_DISK_CACHE=1
export __GL_SHADER_DISK_CACHE_PATH="${WORKSPACE_DIR}/.gl_cache"
export __GL_SHADER_DISK_CACHE_SKIP_CLEANUP=1
export CUDA_CACHE_PATH="${WORKSPACE_DIR}/.cuda_cache"
export CUDA_CACHE_MAXSIZE=2147483648
export MESA_SHADER_CACHE_DIR="${WORKSPACE_DIR}/.mesa_cache"
mkdir -p "$__GL_SHADER_DISK_CACHE_PATH" "$CUDA_CACHE_PATH" "$MESA_SHADER_CACHE_DIR"

# 6. Launch Blender GPU worker on 0.0.0.0:8100
echo "==> [Frost Blender ${BLENDER_VERSION}] Starting serve_blender.py on 0.0.0.0:8100..."
pkill -f "serve_blender.py" || true
export BLENDER_BIN="${BLENDER_DIR}/blender"
export HOST="0.0.0.0"
export PORT="8100"

nohup python3 "${WORKER_DIR}/serve_blender.py" >> "$WORKER_LOG" 2>&1 &
echo "==> [Frost Blender ${BLENDER_VERSION}] Worker launched (PID=$!), logging to ${WORKER_LOG}"
