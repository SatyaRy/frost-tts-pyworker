#!/usr/bin/env bash
set -euo pipefail

export WORKSPACE_DIR="${WORKSPACE_DIR:-/workspace}"
export WORKER_DIR="${WORKSPACE_DIR}/frost-tts-pyworker"
export BAKED_WORKER_DIR="/opt/frost-tts-pyworker"
export UNITY_VERSION="${UNITY_VERSION:-6000.0.47f1}"
export UNITY_MODULES="${UNITY_MODULES:-linux-il2cpp windows-mono}"
export UNITY_EDITOR_INSTALL_PATH="${UNITY_EDITOR_INSTALL_PATH:-${WORKSPACE_DIR}/unity_editors}"
export BAKED_UNITY_EDITORS="/opt/unity_editors"
export PYWORKER_REPO="${PYWORKER_REPO:-https://github.com/SatyaRy/frost-tts-pyworker}"

# Keep Unity config, licensing client, caches, and shader caches on persistent NVMe
export XDG_CONFIG_HOME="${WORKSPACE_DIR}/.unity_config"
export XDG_DATA_HOME="${WORKSPACE_DIR}/.unity_data"
export XDG_CACHE_HOME="${WORKSPACE_DIR}/.unity_cache"
export UNITY_INSECURE_STORAGE=1
export PATH="${WORKSPACE_DIR}/.local/bin:${HOME}/.local/bin:${PATH}"

export SYS_MARKER="${WORKSPACE_DIR}/.unity_sys_v1"
export PY_MARKER="${WORKSPACE_DIR}/.unity_py_v1"
export WORKER_LOG="${WORKSPACE_DIR}/unity_serve.log"

mkdir -p "$WORKSPACE_DIR" "$UNITY_EDITOR_INSTALL_PATH" "$XDG_CONFIG_HOME" "$XDG_DATA_HOME" "$XDG_CACHE_HOME"
exec > >(tee -a "${WORKSPACE_DIR}/unity_onstart.log") 2>&1
date -u

PREBUILT_IMAGE="false"
if [[ -f "/.frost_unity_image_ready" ]]; then
  PREBUILT_IMAGE="true"
  echo "==> [Frost Unity 6] Prebuilt Docker image detected — skipping apt and pip!"
fi

if [[ "$PREBUILT_IMAGE" != "true" ]]; then
  # 1. Install minimal headless GPU (Vulkan/GLX/Xvfb) + Unity 6 Linux deps + ffmpeg + git-lfs ONCE on NVMe
  if [[ ! -f "$SYS_MARKER" ]]; then
    echo "==> [Frost Unity 6] First boot: installing headless Vulkan/GLX/Xvfb + Unity 6 deps + ffmpeg + git-lfs..."
    export DEBIAN_FRONTEND=noninteractive
    apt-get update -qq
    apt-get install -y -qq --no-install-recommends \
      ca-certificates curl git git-lfs unzip zstd xz-utils ffmpeg python3 python3-pip \
      xvfb xauth libvulkan1 mesa-vulkan-drivers libgl1 libglu1-mesa libegl1 \
      libglib2.0-0 libgtk-3-0 libnss3 libgbm1 libdbus-1-3 libxi6 libx11-6 \
      libxcursor1 libxrandr2 libxinerama1 libxkbcommon0 libsm6 libgomp1 >/dev/null
    apt-get install -y -qq --no-install-recommends libasound2t64 >/dev/null 2>&1 || \
      apt-get install -y -qq --no-install-recommends libasound2 >/dev/null 2>&1 || true
    touch "$SYS_MARKER"
  else
    echo "==> [Frost Unity 6] Cached system libs found — skipping apt!"
  fi

  # 2. Install FastAPI + Uvicorn + httpx ONCE
  if [[ ! -f "$PY_MARKER" ]]; then
    echo "==> [Frost Unity 6] Installing FastAPI + Uvicorn + httpx..."
    pip3 install -q --break-system-packages fastapi "uvicorn[standard]" httpx pydantic 2>/dev/null || \
      pip3 install -q fastapi "uvicorn[standard]" httpx pydantic
    touch "$PY_MARKER"
  else
    echo "==> [Frost Unity 6] Cached Python deps found — skipping pip!"
  fi
fi

# 3. Install official Unity CLI ONCE (kept on persistent NVMe)
if ! command -v unity >/dev/null 2>&1; then
  echo "==> [Frost Unity 6] Installing official Unity CLI..."
  curl -fsSL https://unity.com/install.sh | bash
  export PATH="${HOME}/.local/bin:${PATH}"
fi
export UNITY_CLI_BIN="$(command -v unity)"
echo "==> [Frost Unity 6] Unity CLI: $("${UNITY_CLI_BIN}" --version 2>/dev/null || echo ok)"

# Stage Unity Licensing Client once (exit 4 = no license active yet, expected)
"${UNITY_CLI_BIN}" license status --non-interactive >/dev/null 2>&1 || {
  rc=$?
  if [[ "$rc" -ne 4 ]]; then
    echo "==> [Frost Unity 6] Warning: unity license status returned exit ${rc}"
  fi
}

# 4. Install default Unity 6 Editor + target modules ONCE onto persistent NVMe
EDITOR_READY="false"
if [[ -x "${UNITY_EDITOR_INSTALL_PATH}/${UNITY_VERSION}/Editor/Unity" ]] || \
   [[ -x "${BAKED_UNITY_EDITORS}/${UNITY_VERSION}/Editor/Unity" ]]; then
  EDITOR_READY="true"
  echo "==> [Frost Unity 6] Cached Unity ${UNITY_VERSION} found — skipping download!"
fi

if [[ "$EDITOR_READY" != "true" ]]; then
  echo "==> [Frost Unity 6] Installing Unity ${UNITY_VERSION} (modules: ${UNITY_MODULES}) to ${UNITY_EDITOR_INSTALL_PATH}..."
  MOD_FLAGS=()
  for mod in ${UNITY_MODULES}; do
    MOD_FLAGS+=(--module "$mod")
  done
  "${UNITY_CLI_BIN}" install "${UNITY_VERSION}" \
    -d "${UNITY_EDITOR_INSTALL_PATH}" \
    "${MOD_FLAGS[@]}" \
    --non-interactive --yes --accept-eula
fi

# Optional unattended terms acceptance when user explicitly opted in via UNITY_ACCEPT_EULA=true
if [[ "${UNITY_ACCEPT_EULA:-false}" == "true" ]]; then
  "${UNITY_CLI_BIN}" terms accept "${UNITY_VERSION}" --yes >/dev/null 2>&1 || true
fi

# 5. Auto-activate Unity license if credentials or persisted OAuth session exist
if [[ -n "${UNITY_LICENSE_SERIAL:-}" ]]; then
  echo "==> [Frost Unity 6] Activating serial license..."
  "${UNITY_CLI_BIN}" license activate --serial "${UNITY_LICENSE_SERIAL}" --non-interactive >/dev/null 2>&1 || true
elif [[ -n "${UNITY_LICENSE_ULF_BASE64:-}" ]]; then
  echo "==> [Frost Unity 6] Activating offline .ulf license..."
  printf '%s' "${UNITY_LICENSE_ULF_BASE64}" | base64 -d > "${WORKSPACE_DIR}/Unity_lic.ulf"
  "${UNITY_CLI_BIN}" license activate --file "${WORKSPACE_DIR}/Unity_lic.ulf" --non-interactive >/dev/null 2>&1 || true
elif [[ "${UNITY_LICENSE_FLOATING:-false}" == "true" ]]; then
  echo "==> [Frost Unity 6] Activating floating license..."
  "${UNITY_CLI_BIN}" license activate --floating --non-interactive >/dev/null 2>&1 || true
elif [[ "${UNITY_ACCEPT_EULA:-false}" == "true" ]]; then
  # If a persisted Personal OAuth sign-in exists on NVMe, ensure Personal license is active
  if "${UNITY_CLI_BIN}" auth status --non-interactive >/dev/null 2>&1; then
    echo "==> [Frost Unity 6] Persisted Unity sign-in detected — ensuring Unity Personal license..."
    "${UNITY_CLI_BIN}" license activate --personal --accept-eula --non-interactive >/dev/null 2>&1 || true
  fi
fi

# 6. Sync lightweight worker scripts (<1s on fast-resume)
if [[ ! -d "$WORKER_DIR" ]]; then
  if ! git clone --depth 1 "$PYWORKER_REPO" "$WORKER_DIR"; then
    if [[ -d "$BAKED_WORKER_DIR" ]]; then
      echo "==> [Frost Unity 6] Git clone failed; using baked worker scripts at ${BAKED_WORKER_DIR}"
      WORKER_DIR="$BAKED_WORKER_DIR"
    else
      exit 1
    fi
  fi
else
  (cd "$WORKER_DIR" && git pull --ff-only) || true
fi

# 7. Persistent NVIDIA/Vulkan/CUDA shader caches on NVMe
export __GL_SHADER_DISK_CACHE=1
export __GL_SHADER_DISK_CACHE_PATH="${WORKSPACE_DIR}/.gl_cache"
export __GL_SHADER_DISK_CACHE_SKIP_CLEANUP=1
export CUDA_CACHE_PATH="${WORKSPACE_DIR}/.cuda_cache"
export CUDA_CACHE_MAXSIZE=4294967296
export MESA_SHADER_CACHE_DIR="${WORKSPACE_DIR}/.mesa_cache"
mkdir -p "$__GL_SHADER_DISK_CACHE_PATH" "$CUDA_CACHE_PATH" "$MESA_SHADER_CACHE_DIR"

# 8. Start headless Xvfb virtual display for GPU 3D rendering & Progressive GPU lightmap baking
export DISPLAY=":99"
if [[ ! -f /tmp/.X99-lock ]]; then
  Xvfb :99 -screen 0 1920x1080x24 +extension GLX +render -noreset >/dev/null 2>&1 &
  sleep 1
fi

# 9. Launch Unity 6 GPU worker on 0.0.0.0:8200
echo "==> [Frost Unity 6] Starting serve_unity.py on 0.0.0.0:8200..."
pkill -f "serve_unity.py" || true
export HOST="0.0.0.0"
export PORT="8200"

nohup python3 "${WORKER_DIR}/serve_unity.py" >> "$WORKER_LOG" 2>&1 &
echo "==> [Frost Unity 6] Worker launched (PID=$!), logging to ${WORKER_LOG}"
