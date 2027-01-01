#!/usr/bin/env bash
set -euo pipefail

export WORKSPACE_DIR="${WORKSPACE_DIR:-/workspace}"
export WORKER_DIR="${WORKSPACE_DIR}/frost-tts-pyworker"
export BAKED_WORKER_DIR="/opt/frost-tts-pyworker"
export GODOT_VERSION="${GODOT_VERSION:-4.8-stable}"
export GODOT_TEMPLATE_DIR="${GODOT_TEMPLATE_DIR:-4.8.stable}"
export GODOT_DIR="${WORKSPACE_DIR}/godot"
export BAKED_GODOT_DIR="/opt/godot"
export PYWORKER_REPO="${PYWORKER_REPO:-https://github.com/SatyaRy/frost-tts-pyworker}"
export SYS_MARKER="${WORKSPACE_DIR}/.godot_sys_v1"
export PY_MARKER="${WORKSPACE_DIR}/.godot_py_v1"
export WORKER_LOG="${WORKSPACE_DIR}/godot_serve.log"

mkdir -p "$WORKSPACE_DIR"
exec > >(tee -a "${WORKSPACE_DIR}/godot_onstart.log") 2>&1
date -u

PREBUILT_IMAGE="false"
if [[ -f "/.frost_godot_image_ready" && -x "${BAKED_GODOT_DIR}/godot" ]]; then
  BAKED_VER=$("${BAKED_GODOT_DIR}/godot" --version 2>/dev/null | head -n 1 || true)
  if [[ "$BAKED_VER" == *"${GODOT_VERSION%%-*}"* ]]; then
    PREBUILT_IMAGE="true"
    export GODOT_DIR="$BAKED_GODOT_DIR"
    echo "==> [Frost Godot ${GODOT_VERSION}] Prebuilt Docker image detected (${BAKED_VER}) — skipping apt, Godot download, and pip!"
  fi
fi

if [[ "$PREBUILT_IMAGE" != "true" ]]; then
  if [[ ! -f "$SYS_MARKER" ]]; then
    echo "==> [Frost Godot ${GODOT_VERSION}] First boot: installing headless Vulkan/X11/Xvfb + ffmpeg..."
    export DEBIAN_FRONTEND=noninteractive
    apt-get update -qq
    apt-get install -y -qq --no-install-recommends \
      ca-certificates curl git unzip xz-utils ffmpeg xvfb xauth \
      python3 python3-pip \
      libvulkan1 vulkan-tools mesa-vulkan-drivers \
      libx11-6 libxcursor1 libxinerama1 libxrandr2 libxi6 libxext6 \
      libxfixes3 libxrender1 libxkbcommon0 libsm6 libfontconfig1 \
      libgl1 libgl1-mesa-dri libegl1 libdbus-1-3 >/dev/null
    (apt-get install -y -qq --no-install-recommends libasound2t64 || apt-get install -y -qq --no-install-recommends libasound2 || true) >/dev/null
    touch "$SYS_MARKER"
  else
    echo "==> [Frost Godot ${GODOT_VERSION}] Cached system libs found — skipping apt!"
  fi

  INSTALLED_VER=""
  if [[ -x "${GODOT_DIR}/godot" ]]; then
    INSTALLED_VER=$("${GODOT_DIR}/godot" --version 2>/dev/null | head -n 1 || true)
  fi

  if [[ "$INSTALLED_VER" != *"${GODOT_VERSION%%-*}"* ]]; then
    echo "==> [Frost Godot ${GODOT_VERSION}] Downloading official Godot ${GODOT_VERSION} Linux x86_64 (~55 MB)..."
    rm -rf "$GODOT_DIR"
    mkdir -p "$GODOT_DIR"
    curl -fsSL "https://github.com/godotengine/godot/releases/download/${GODOT_VERSION}/Godot_v${GODOT_VERSION}_linux.x86_64.zip" -o /tmp/godot.zip
    unzip -q /tmp/godot.zip -d "$GODOT_DIR"
    mv "${GODOT_DIR}"/Godot_v*_linux.x86_64 "${GODOT_DIR}/godot"
    chmod +x "${GODOT_DIR}/godot"
    rm -f /tmp/godot.zip
    "${GODOT_DIR}/godot" --version
  else
    echo "==> [Frost Godot ${GODOT_VERSION}] Cached Godot found (${INSTALLED_VER}) — skipping download!"
  fi

  if [[ ! -f "$PY_MARKER" ]]; then
    echo "==> [Frost Godot ${GODOT_VERSION}] Installing FastAPI + Uvicorn + httpx..."
    pip3 install -q --break-system-packages fastapi "uvicorn[standard]" httpx pydantic 2>/dev/null || \
      pip3 install -q fastapi "uvicorn[standard]" httpx pydantic
    touch "$PY_MARKER"
  fi
fi

# Sync worker scripts (<1s on fast-resume), falling back to baked scripts if offline
if [[ ! -d "$WORKER_DIR" ]]; then
  if ! git clone --depth 1 "$PYWORKER_REPO" "$WORKER_DIR"; then
    if [[ -d "$BAKED_WORKER_DIR" ]]; then
      echo "==> [Frost Godot ${GODOT_VERSION}] Git clone failed; using baked worker scripts at ${BAKED_WORKER_DIR}"
      WORKER_DIR="$BAKED_WORKER_DIR"
    else
      exit 1
    fi
  fi
else
  (cd "$WORKER_DIR" && git pull --ff-only) || true
fi

# Persistent NVIDIA Vulkan & OpenGL shader caches + Godot project import cache on NVMe
export __GL_SHADER_DISK_CACHE=1
export __GL_SHADER_DISK_CACHE_PATH="${WORKSPACE_DIR}/.gl_cache"
export __GL_SHADER_DISK_CACHE_SKIP_CLEANUP=1
export MESA_SHADER_CACHE_DIR="${WORKSPACE_DIR}/.mesa_cache"
export GODOT_CACHE_ROOT="${WORKSPACE_DIR}/.godot_import_cache"
mkdir -p "$__GL_SHADER_DISK_CACHE_PATH" "$MESA_SHADER_CACHE_DIR" "$GODOT_CACHE_ROOT"

# Ensure NVIDIA Vulkan ICD is discoverable inside Vast.ai container
export NVIDIA_VISIBLE_DEVICES=all
export NVIDIA_DRIVER_CAPABILITIES=all

echo "==> [Frost Godot ${GODOT_VERSION}] Starting serve_godot.py on 0.0.0.0:8200..."
pkill -f "serve_godot.py" || true
export GODOT_BIN="${GODOT_DIR}/godot"
export HOST="0.0.0.0"
export PORT="8200"

nohup python3 "${WORKER_DIR}/serve_godot.py" >> "$WORKER_LOG" 2>&1 &
echo "==> [Frost Godot ${GODOT_VERSION}] Worker launched (PID=$!), logging to ${WORKER_LOG}"
