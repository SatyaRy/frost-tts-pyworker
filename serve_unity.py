#!/usr/bin/env python3
"""Frost Studio Unity 6 GPU Compile, Lightmap Bake & 3D Render Worker.

Runs on Vast.ai NVIDIA RTX GPUs (port 8200) and pairs with frost-tts-backend /unity:
- Persistent NVMe project workspaces (/workspace/unity_projects/<project_slug>)
  preserving Library/ cache across compiles, builds, bakes, and 3D renders.
- Supports Git URL + branch/ref (with masked token), archive URL, or constant-memory
  streaming .zip uploads (POST /v1/unity/upload).
- Full Unity 6 workflows:
  * compile        — Fast C# compilation + asset import diagnostics
  * build          — StandaloneWindows64 / StandaloneLinux64 / StandaloneOSX / WebGL / Android
                     or Unity 6 Build Profiles (--profile), packaged as downloadable .zip
  * bake-lightmaps — NVIDIA RTX Progressive GPU Lightmapper + OptiX denoiser, returns baked .zip
  * render         — GPU 3D camera/Timeline/orbit rendering on RTX Vulkan/EGL, encoded via
                     NVENC/x264 MP4, PNG, or 3x2 contact-sheet
  * test           — EditMode or GPU PlayMode NUnit tests with downloadable XML report
  * run            — Custom -executeMethod execution
- Flexible Unity 6 licensing endpoints (serial, offline .alf/.ulf, floating, return).
"""

from __future__ import annotations

import asyncio
import base64
import json
import logging
import os
import re
import shutil
import subprocess
import time
import uuid
import zipfile
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any
from urllib.parse import parse_qs, urlsplit, urlunsplit

import httpx
from fastapi import FastAPI, Header, HTTPException, Query, Request
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
logger = logging.getLogger("frost.unity")

SCRIPT_DIR = Path(__file__).resolve().parent
HOOK_SOURCE = SCRIPT_DIR / "unity_worker_hook.cs"

WORKSPACE_DIR = Path(os.getenv("WORKSPACE_DIR", "/workspace"))
PROJECTS_ROOT = Path(os.getenv("UNITY_PROJECTS_ROOT", str(WORKSPACE_DIR / "unity_projects")))
EDITORS_ROOT = Path(os.getenv("UNITY_EDITOR_INSTALL_PATH", str(WORKSPACE_DIR / "unity_editors")))
BAKED_EDITORS_ROOT = Path("/opt/unity_editors")
JOBS_ROOT = Path(os.getenv("UNITY_JOBS_ROOT", str(WORKSPACE_DIR / "unity_jobs")))
SHM_ROOT = Path("/dev/shm/frost_unity_frames")

PROJECTS_ROOT.mkdir(parents=True, exist_ok=True)
EDITORS_ROOT.mkdir(parents=True, exist_ok=True)
JOBS_ROOT.mkdir(parents=True, exist_ok=True)

API_KEY = os.getenv("UNITY_PROVIDER_API_KEY") or os.getenv("RENDER_PROVIDER_API_KEY", "")
DEFAULT_UNITY_VERSION = os.getenv("UNITY_VERSION", "6000.0.47f1")
UNITY_CLI_BIN = os.getenv("UNITY_CLI_BIN") or shutil.which("unity") or str(Path.home() / ".local/bin/unity")
DISPLAY_NUM = os.getenv("DISPLAY", ":99")
MAX_RETAINED_JOBS = 8

PROGRESS_RE = re.compile(r"FROST_UNITY_PROGRESS\s+frame=(\d+)\s+total=(\d+)")
PHASE_RE = re.compile(r"FROST_UNITY_PHASE\s+(\S+)")
CS_ERROR_RE = re.compile(
    r"^(?P<file>[^\s:(][^:(]*\.cs)\((?P<line>\d+),(?P<col>\d+)\):\s*error\s+(?P<code>CS\d+):\s*(?P<msg>.+)$"
)
SAFE_SLUG_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{1,79}$")


def detect_gpu_name() -> str:
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=name", "--format=csv,noheader"],
            timeout=5,
            text=True,
        ).strip()
        return out.splitlines()[0] if out else "NVIDIA GPU"
    except Exception:
        return "CPU"


def sample_vram_used_mb() -> int | None:
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
            timeout=3,
            text=True,
        ).strip()
        return int(float(out.splitlines()[0]))
    except Exception:
        return None


def has_nvenc() -> bool:
    try:
        out = subprocess.check_output(
            ["ffmpeg", "-hide_banner", "-encoders"],
            timeout=5,
            text=True,
            stderr=subprocess.DEVNULL,
        )
        return "h264_nvenc" in out
    except Exception:
        return False


def ensure_xvfb_running() -> str:
    """Ensure a virtual X11 display is alive so Unity 6 can initialize NVIDIA Vulkan/GLX."""
    display = DISPLAY_NUM or ":99"
    lock_file = Path(f"/tmp/.X{display.lstrip(':')}-lock")
    if not lock_file.exists() and shutil.which("Xvfb"):
        try:
            subprocess.Popen(
                ["Xvfb", display, "-screen", "0", "1920x1080x24", "+extension", "GLX", "+render", "-noreset"],
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
            )
            time.sleep(0.6)
        except Exception as exc:
            logger.warning("Failed to start Xvfb on %s: %s", display, exc)
    return display


def list_installed_unity_editors() -> dict[str, Path]:
    """Return {version: editor_binary_path} across NVMe and baked image install paths."""
    found: dict[str, Path] = {}
    for root in (EDITORS_ROOT, BAKED_EDITORS_ROOT, Path.home() / "Unity/Hub/Editor"):
        if not root.is_dir():
            continue
        for child in sorted(root.iterdir()):
            if not child.is_dir():
                continue
            cand = child / "Editor" / "Unity"
            if cand.is_file() and os.access(cand, os.X_OK):
                found[child.name] = cand

    if Path(UNITY_CLI_BIN).is_file() or shutil.which(UNITY_CLI_BIN):
        try:
            out = subprocess.check_output(
                [UNITY_CLI_BIN, "editors", "--installed", "--format", "json"],
                timeout=10,
                text=True,
                stderr=subprocess.DEVNULL,
            )
            payload = json.loads(out)
            rows = payload.get("data", []) if isinstance(payload, dict) else []
            if isinstance(rows, dict):
                rows = rows.get("editors", [])
            for row in rows:
                ver = str(row.get("version") or "").strip()
                p = str(row.get("path") or row.get("location") or "").strip()
                if not ver or not p:
                    continue
                bin_path = Path(p)
                if bin_path.is_dir():
                    bin_path = bin_path / "Editor" / "Unity"
                if bin_path.is_file():
                    found[ver] = bin_path
        except Exception:
            pass
    return found


def resolve_editor_binary(requested_version: str, allow_install: bool) -> tuple[str, Path]:
    editors = list_installed_unity_editors()
    if requested_version in editors:
        return requested_version, editors[requested_version]

    # Match prefix (e.g. "6000.0" matches "6000.0.47f1")
    for ver, path in sorted(editors.items(), reverse=True):
        if ver.startswith(requested_version):
            return ver, path

    if allow_install and (Path(UNITY_CLI_BIN).is_file() or shutil.which(UNITY_CLI_BIN)):
        logger.info("Auto-installing Unity %s into %s...", requested_version, EDITORS_ROOT)
        cmd = [
            UNITY_CLI_BIN,
            "install",
            requested_version,
            "-d",
            str(EDITORS_ROOT),
            "--non-interactive",
            "--yes",
            "--accept-eula",
        ]
        subprocess.run(cmd, check=True, timeout=1800)
        editors = list_installed_unity_editors()
        if requested_version in editors:
            return requested_version, editors[requested_version]
        for ver, path in sorted(editors.items(), reverse=True):
            if ver.startswith(requested_version):
                return ver, path

    if editors:
        # Fall back to newest installed Unity 6 editor if exact patch isn't present
        best_ver = sorted(editors.keys(), reverse=True)[0]
        logger.warning(
            "Requested Unity %s not installed; using installed Unity %s",
            requested_version,
            best_ver,
        )
        return best_ver, editors[best_ver]

    raise RuntimeError(
        f"Unity Editor {requested_version} is not installed on this GPU worker "
        f"(checked {EDITORS_ROOT} and {BAKED_EDITORS_ROOT})."
    )


def detect_project_unity_version(project_dir: Path) -> str | None:
    pv = project_dir / "ProjectSettings" / "ProjectVersion.txt"
    if not pv.is_file():
        return None
    try:
        for line in pv.read_text(encoding="utf-8", errors="ignore").splitlines():
            if line.startswith("m_EditorVersion:"):
                return line.split(":", 1)[1].strip()
    except Exception:
        return None
    return None


def check_license_status_sync() -> dict[str, Any]:
    if not (Path(UNITY_CLI_BIN).is_file() or shutil.which(UNITY_CLI_BIN)):
        return {
            "active": False,
            "mode": None,
            "detail": "unity CLI binary not found",
            "raw": None,
        }
    try:
        proc = subprocess.run(
            [UNITY_CLI_BIN, "license", "status", "--format", "json"],
            capture_output=True,
            text=True,
            timeout=25,
        )
        parsed = None
        try:
            parsed = json.loads(proc.stdout)
        except Exception:
            pass
        data = parsed.get("data", {}) if isinstance(parsed, dict) else {}
        active = bool(data.get("active")) or bool(data.get("floatingServerHealthy")) or proc.returncode == 0
        licenses = data.get("licenses") or []
        mode = None
        if licenses and isinstance(licenses, list):
            mode = str(licenses[0].get("type") or licenses[0].get("licenseType") or "active")
        elif data.get("floatingServerHealthy"):
            mode = "Floating"
        detail = "Active" if active else (proc.stderr.strip() or proc.stdout.strip() or "No active Unity license")
        return {"active": active, "mode": mode, "detail": detail[:400], "raw": data}
    except Exception as exc:
        return {"active": False, "mode": None, "detail": str(exc), "raw": None}


def validate_slug(slug: str) -> str:
    clean = slug.strip()
    if not SAFE_SLUG_RE.match(clean) or ".." in clean:
        raise HTTPException(status_code=400, detail="Invalid project_slug")
    return clean


def sanitize_log_text(text: str, secrets: list[str]) -> str:
    out = text
    for secret in secrets:
        if secret:
            out = out.replace(secret, "***")
    return out


def inject_git_token(git_url: str, token: str | None) -> str:
    if not token:
        return git_url
    parts = urlsplit(git_url)
    if parts.scheme not in ("http", "https"):
        return git_url
    netloc = parts.netloc
    if "@" in netloc:
        netloc = netloc.split("@", 1)[1]
    return urlunsplit((parts.scheme, f"x-access-token:{token}@{netloc}", parts.path, parts.query, parts.fragment))


def safe_extract_zip_preserving_library(zip_path: Path, project_dir: Path, clean_library: bool) -> None:
    """Extract uploaded project zip into project_dir while preserving NVMe Library/ cache."""
    if clean_library and (project_dir / "Library").exists():
        shutil.rmtree(project_dir / "Library", ignore_errors=True)
    project_dir.mkdir(parents=True, exist_ok=True)

    with zipfile.ZipFile(zip_path, "r") as zf:
        members = zf.infolist()
        # Detect common top-level wrapper folder (e.g. MyGame/Assets/...)
        top_dirs = set()
        for info in members:
            parts = Path(info.filename).parts
            if parts and parts[0] not in ("__MACOSX", "."):
                top_dirs.add(parts[0])
        strip_prefix = None
        if len(top_dirs) == 1:
            only = next(iter(top_dirs))
            if any(
                len(Path(i.filename).parts) > 1 and Path(i.filename).parts[1] in ("Assets", "Packages", "ProjectSettings")
                for i in members
            ):
                strip_prefix = only

        resolved_root = project_dir.resolve()
        for info in members:
            raw_parts = Path(info.filename).parts
            if not raw_parts or raw_parts[0] == "__MACOSX":
                continue
            if strip_prefix and raw_parts[0] == strip_prefix:
                raw_parts = raw_parts[1:]
            if not raw_parts:
                continue
            # Never overwrite cached Library/ or Temp/ from a client zip unless clean_library
            if raw_parts[0] in ("Library", "Temp", "Logs", "obj") and not clean_library:
                continue
            target = (resolved_root.joinpath(*raw_parts)).resolve()
            if not str(target).startswith(str(resolved_root)):
                raise ValueError(f"Unsafe zip entry: {info.filename}")
            if info.is_dir():
                target.mkdir(parents=True, exist_ok=True)
            else:
                target.parent.mkdir(parents=True, exist_ok=True)
                with zf.open(info, "r") as src, open(target, "wb") as dst:
                    shutil.copyfileobj(src, dst, length=1024 * 1024)


def zip_directory(src_dir: Path, out_zip: Path) -> int:
    with zipfile.ZipFile(out_zip, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=4) as zf:
        for path in sorted(src_dir.rglob("*")):
            if path.is_file():
                zf.write(path, path.relative_to(src_dir))
    return out_zip.stat().st_size


def parse_compiler_errors(log_lines: list[str]) -> list[dict[str, Any]]:
    errors: list[dict[str, Any]] = []
    seen: set[str] = set()
    for line in log_lines:
        m = CS_ERROR_RE.match(line.strip())
        if m:
            key = f"{m.group('file')}:{m.group('line')}:{m.group('code')}"
            if key in seen:
                continue
            seen.add(key)
            errors.append(
                {
                    "file": m.group("file"),
                    "line": int(m.group("line")),
                    "column": int(m.group("col")),
                    "code": m.group("code"),
                    "message": m.group("msg").strip(),
                }
            )
    return errors[:100]


def dir_size_bytes(path: Path) -> int:
    total = 0
    for root, _, files in os.walk(path):
        for fname in files:
            try:
                total += (Path(root) / fname).stat().st_size
            except OSError:
                pass
    return total


GPU_NAME = detect_gpu_name()
NVENC_AVAILABLE = has_nvenc()
app = FastAPI(title="Frost Unity 6 GPU Worker", version="1.0.0")


class UnityJobRequest(BaseModel):
    title: str = "Unity 6 3D Job"
    project_slug: str
    job_type: str = "compile"
    preset: str = "compile-fast"
    unity_version: str = DEFAULT_UNITY_VERSION
    allow_install: bool = False
    clean_library: bool = False
    use_gpu_graphics: bool = True
    git_url: str | None = None
    git_ref: str | None = None
    git_token: str | None = None
    project_url: str | None = None
    project_subdir: str | None = None
    build_target: str | None = None
    build_profile: str | None = None
    scripting_backend: str | None = None
    development_build: bool = False
    scenes: list[str] | None = None
    execute_method: str | None = None
    extra_args: list[str] | None = None
    scene_path: str | None = None
    camera_name: str | None = None
    output_format: str | None = None
    width: int | None = None
    height: int | None = None
    fps: int | None = None
    frame_start: int | None = None
    frame_end: int | None = None
    msaa: int | None = None
    crf: int | None = None
    orbit_degrees: float | None = None
    lightmap_size: int | None = None
    direct_samples: int | None = None
    indirect_samples: int | None = None
    light_bounces: int | None = None
    test_mode: str | None = None
    test_filter: str | None = None
    output_put_url: str | None = None
    timeout_sec: int = Field(default=1800, ge=30, le=7200)


class LicenseActivatePayload(BaseModel):
    serial: str | None = None
    ulf_base64: str | None = None
    floating: bool | None = None
    personal: bool | None = None
    accept_eula: bool = False


class OAuthCompletePayload(BaseModel):
    callback_url: str
    accept_eula: bool = True
    activate_personal: bool = True


@dataclass
class OAuthLoginSession:
    session_id: str
    process: asyncio.subprocess.Process
    auth_url: str
    callback_port: int | None
    started_at: float


OAUTH_SESSION: OAuthLoginSession | None = None
OAUTH_URL_RE = re.compile(r"(?:auth_url=)?(https://[^\s\"'<>]+)")


@dataclass
class JobState:
    job_id: str
    req: UnityJobRequest
    work_dir: Path
    log_path: Path
    status: str = "queued"
    phase: str = "queued"
    current_step: int = 0
    total_steps: int = 1
    percent: float = 0.0
    eta_seconds: float | None = None
    started_at: float | None = None
    duration_ms: int | None = None
    peak_vram_mb: int | None = None
    output_path: Path | None = None
    output_bytes: int | None = None
    content_type: str | None = None
    artifact_filename: str | None = None
    unity_version: str | None = None
    compiler_errors: list[dict[str, Any]] = field(default_factory=list)
    log_tail: str = ""
    error: str | None = None
    process: asyncio.subprocess.Process | None = None
    cancel_requested: bool = False
    uploaded_zip_path: Path | None = None


JOBS: dict[str, JobState] = {}
JOB_LOCK = asyncio.Lock()


def require_auth(authorization: str | None) -> None:
    if not API_KEY:
        return
    if authorization != f"Bearer {API_KEY}":
        raise HTTPException(status_code=401, detail="Unauthorized")


def prune_old_jobs() -> None:
    terminal = [
        j
        for j in JOBS.values()
        if j.status in ("completed", "failed", "cancelled")
    ]
    if len(terminal) <= MAX_RETAINED_JOBS:
        return
    terminal.sort(key=lambda j: j.started_at or 0.0)
    for old in terminal[:-MAX_RETAINED_JOBS]:
        JOBS.pop(old.job_id, None)
        shutil.rmtree(old.work_dir, ignore_errors=True)
        shutil.rmtree(SHM_ROOT / old.job_id, ignore_errors=True)


async def sync_project_workspace(job: JobState) -> Path:
    slug = validate_slug(job.req.project_slug)
    repo_dir = PROJECTS_ROOT / slug
    job.status = "syncing"
    job.phase = "syncing"
    secrets = [s for s in [job.req.git_token] if s]

    if job.uploaded_zip_path and job.uploaded_zip_path.is_file():
        await asyncio.to_thread(
            safe_extract_zip_preserving_library,
            job.uploaded_zip_path,
            repo_dir,
            job.req.clean_library,
        )
        job.uploaded_zip_path.unlink(missing_ok=True)
    elif job.req.project_url:
        archive_path = job.work_dir / "project_download.zip"
        async with httpx.AsyncClient(follow_redirects=True, timeout=300.0) as client:
            async with client.stream("GET", job.req.project_url) as resp:
                resp.raise_for_status()
                with open(archive_path, "wb") as f:
                    async for chunk in resp.aiter_bytes(1024 * 1024):
                        f.write(chunk)
        await asyncio.to_thread(
            safe_extract_zip_preserving_library,
            archive_path,
            repo_dir,
            job.req.clean_library,
        )
        archive_path.unlink(missing_ok=True)
    elif job.req.git_url:
        authed_url = inject_git_token(job.req.git_url, job.req.git_token)
        if not (repo_dir / ".git").exists():
            repo_dir.mkdir(parents=True, exist_ok=True)
            clone_cmd = ["git", "clone", "--depth", "1"]
            if job.req.git_ref:
                clone_cmd.extend(["--branch", job.req.git_ref])
            clone_cmd.extend([authed_url, str(repo_dir)])
            proc = await asyncio.create_subprocess_exec(
                *clone_cmd,
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.STDOUT,
            )
            out, _ = await proc.communicate()
            if proc.returncode != 0:
                msg = sanitize_log_text(out.decode("utf-8", errors="replace"), secrets)
                raise RuntimeError(f"git clone failed: {msg[-500:]}")
        else:
            if job.req.clean_library and (repo_dir / "Library").exists():
                shutil.rmtree(repo_dir / "Library", ignore_errors=True)
            cmds = [
                ["git", "-C", str(repo_dir), "remote", "set-url", "origin", authed_url],
                ["git", "-C", str(repo_dir), "fetch", "--depth", "1", "origin"]
                + ([job.req.git_ref] if job.req.git_ref else []),
                ["git", "-C", str(repo_dir), "checkout", "-f", "FETCH_HEAD"],
            ]
            for cmd in cmds:
                proc = await asyncio.create_subprocess_exec(
                    *cmd,
                    stdout=asyncio.subprocess.PIPE,
                    stderr=asyncio.subprocess.STDOUT,
                )
                out, _ = await proc.communicate()
                if proc.returncode != 0:
                    msg = sanitize_log_text(out.decode("utf-8", errors="replace"), secrets)
                    raise RuntimeError(f"git sync failed: {msg[-500:]}")

        # Pull Git LFS 3D assets if git-lfs is installed
        if shutil.which("git-lfs"):
            lfs = await asyncio.create_subprocess_exec(
                "git", "-C", str(repo_dir), "lfs", "pull",
                stdout=asyncio.subprocess.DEVNULL,
                stderr=asyncio.subprocess.DEVNULL,
            )
            await lfs.communicate()
    elif not repo_dir.exists():
        raise RuntimeError(
            f'Project "{slug}" is not cached on NVMe yet. Provide git_url, project_url, or upload a .zip.'
        )

    project_dir = repo_dir / job.req.project_subdir if job.req.project_subdir else repo_dir
    if not (project_dir / "Assets").is_dir():
        raise RuntimeError(
            f'Synced workspace "{project_dir}" does not contain an Assets/ folder. Set project_subdir if nested.'
        )
    return project_dir


def encode_frames_to_output(
    frames_dir: Path,
    work_dir: Path,
    output_format: str,
    fps: int,
    crf: int,
) -> tuple[Path, str, str]:
    pngs = sorted(frames_dir.glob("frame_*.png"))
    if not pngs:
        raise RuntimeError("Unity 3D render produced no output PNG frames")

    if output_format == "png":
        out = work_dir / "render.png"
        shutil.copy2(pngs[0], out)
        return out, "image/png", "unity_render.png"

    if output_format == "contact-sheet":
        out = work_dir / "contact_sheet.png"
        cols = min(3, len(pngs))
        rows = max(1, (len(pngs) + cols - 1) // cols)
        cmd = [
            "ffmpeg", "-y", "-hide_banner", "-loglevel", "error",
            "-framerate", "1",
            "-i", str(frames_dir / "frame_%06d.png"),
            "-vf", f"scale=640:-1,tile={cols}x{rows}",
            "-frames:v", "1",
            str(out),
        ]
        subprocess.run(cmd, check=True, timeout=120)
        return out, "image/png", "unity_contact_sheet.png"

    out = work_dir / "render.mp4"
    codec_args = (
        ["-c:v", "h264_nvenc", "-preset", "p5", "-cq", str(crf), "-pix_fmt", "yuv420p"]
        if NVENC_AVAILABLE
        else ["-c:v", "libx264", "-preset", "medium", "-crf", str(crf), "-pix_fmt", "yuv420p"]
    )
    cmd = [
        "ffmpeg", "-y", "-hide_banner", "-loglevel", "error",
        "-framerate", str(fps),
        "-i", str(frames_dir / "frame_%06d.png"),
        *codec_args,
        "-movflags", "+faststart",
        str(out),
    ]
    res = subprocess.run(cmd, capture_output=True, text=True, timeout=600)
    if res.returncode != 0 and NVENC_AVAILABLE:
        # Fallback to libx264 if NVENC session limit reached
        cmd = [
            "ffmpeg", "-y", "-hide_banner", "-loglevel", "error",
            "-framerate", str(fps),
            "-i", str(frames_dir / "frame_%06d.png"),
            "-c:v", "libx264", "-preset", "medium", "-crf", str(crf),
            "-pix_fmt", "yuv420p", "-movflags", "+faststart",
            str(out),
        ]
        subprocess.run(cmd, check=True, timeout=600)
    elif res.returncode != 0:
        raise RuntimeError(f"FFmpeg encode failed: {res.stderr[-400:]}")
    return out, "video/mp4", "unity_render.mp4"


async def upload_artifact_to_presigned_url(artifact: Path, content_type: str, put_url: str) -> None:
    async with httpx.AsyncClient(timeout=600.0) as client:
        with open(artifact, "rb") as f:
            resp = await client.put(
                put_url,
                content=f.read(),
                headers={"Content-Type": content_type},
            )
            resp.raise_for_status()


async def run_unity_job(job: JobState) -> None:
    async with JOB_LOCK:
        if job.cancel_requested:
            job.status = "cancelled"
            return

        job.started_at = time.time()
        injected_hook_dir: Path | None = None
        frames_dir: Path | None = None

        try:
            project_dir = await sync_project_workspace(job)
            detected_ver = detect_project_unity_version(project_dir)
            requested_ver = job.req.unity_version or detected_ver or DEFAULT_UNITY_VERSION
            resolved_ver, editor_bin = await asyncio.to_thread(
                resolve_editor_binary, requested_ver, job.req.allow_install
            )
            job.unity_version = resolved_ver

            job_type = job.req.job_type
            needs_hook = job_type in ("compile", "build", "render", "bake-lightmaps") and not (
                job_type == "build" and (job.req.build_profile or job.req.execute_method)
            )
            if needs_hook and HOOK_SOURCE.is_file():
                injected_hook_dir = project_dir / "Assets" / "Editor" / "FrostUnityWorker"
                injected_hook_dir.mkdir(parents=True, exist_ok=True)
                shutil.copy2(HOOK_SOURCE, injected_hook_dir / "FrostUnityAutomation.cs")

            env = os.environ.copy()
            env["NVIDIA_DRIVER_CAPABILITIES"] = "all"
            if job.req.use_gpu_graphics:
                env["DISPLAY"] = ensure_xvfb_running()

            cmd: list[str]
            artifact_dir = job.work_dir / "artifacts"
            artifact_dir.mkdir(parents=True, exist_ok=True)

            if job_type == "compile":
                job.status = "compiling"
                job.phase = "compiling"
                cmd = [
                    str(editor_bin),
                    "-batchmode",
                    "-nographics",
                    "-projectPath", str(project_dir),
                    "-executeMethod", "FrostUnityWorker.FrostUnityAutomation.CompileCheck",
                    "-logFile", str(job.log_path),
                ]
            elif job_type == "build":
                job.status = "building"
                job.phase = "building"
                target = job.req.build_target or "StandaloneLinux64"
                ext = ".exe" if target == "StandaloneWindows64" else (".apk" if target == "Android" else "")
                build_out_dir = artifact_dir / "build"
                build_out_dir.mkdir(parents=True, exist_ok=True)
                build_out_path = build_out_dir / f"{job.req.project_slug}{ext}"

                if job.req.build_profile and (Path(UNITY_CLI_BIN).is_file() or shutil.which(UNITY_CLI_BIN)):
                    cmd = [
                        UNITY_CLI_BIN, "build", str(project_dir),
                        "--profile", job.req.build_profile,
                        "--output", str(build_out_path),
                        "--editor-path", str(editor_bin),
                        "--log-file", str(job.log_path),
                        "--allow-dirty-build",
                        "--no-tail",
                    ]
                else:
                    exec_method = job.req.execute_method or "FrostUnityWorker.FrostUnityAutomation.PerformBuild"
                    cmd = [
                        str(editor_bin),
                        "-batchmode",
                        *([] if job.req.use_gpu_graphics else ["-nographics"]),
                        "-projectPath", str(project_dir),
                        "-buildTarget", target,
                        "-executeMethod", exec_method,
                        "-frostBuildTarget", target,
                        "-frostOutputPath", str(build_out_path),
                        "-buildOutput", str(build_out_path),
                        "-logFile", str(job.log_path),
                    ]
                    if job.req.scripting_backend:
                        cmd.extend(["-frostScriptingBackend", job.req.scripting_backend])
                    if job.req.development_build:
                        cmd.extend(["-frostDevBuild", "true"])
                    if job.req.scenes:
                        cmd.extend(["-frostScenes", ",".join(job.req.scenes)])
            elif job_type == "bake-lightmaps":
                job.status = "baking"
                job.phase = "baking"
                export_dir = artifact_dir / "lightmaps"
                export_dir.mkdir(parents=True, exist_ok=True)
                cmd = [
                    str(editor_bin),
                    "-batchmode",
                    "-projectPath", str(project_dir),
                    "-executeMethod", "FrostUnityWorker.FrostUnityAutomation.BakeLightmaps",
                    "-frostExportDir", str(export_dir),
                    "-frostLightmapSize", str(job.req.lightmap_size or 1024),
                    "-frostDirectSamples", str(job.req.direct_samples or 32),
                    "-frostIndirectSamples", str(job.req.indirect_samples or 128),
                    "-frostLightBounces", str(job.req.light_bounces or 2),
                    "-logFile", str(job.log_path),
                ]
                if job.req.scene_path:
                    cmd.extend(["-frostScene", job.req.scene_path])
            elif job_type == "render":
                job.status = "rendering"
                job.phase = "rendering"
                if Path("/dev/shm").is_dir() and shutil.disk_usage("/dev/shm").free > 2 * 1024**3:
                    frames_dir = SHM_ROOT / job.job_id
                else:
                    frames_dir = job.work_dir / "frames"
                frames_dir.mkdir(parents=True, exist_ok=True)
                f_start = job.req.frame_start if job.req.frame_start is not None else 1
                f_end = job.req.frame_end if job.req.frame_end is not None else f_start
                job.total_steps = max(1, f_end - f_start + 1)
                cmd = [
                    str(editor_bin),
                    "-batchmode",
                    "-projectPath", str(project_dir),
                    "-executeMethod", "FrostUnityWorker.FrostUnityAutomation.RenderScene",
                    "-frostFramesDir", str(frames_dir),
                    "-frostWidth", str(job.req.width or 1920),
                    "-frostHeight", str(job.req.height or 1080),
                    "-frostFps", str(job.req.fps or 30),
                    "-frostFrameStart", str(f_start),
                    "-frostFrameEnd", str(f_end),
                    "-frostMsaa", str(job.req.msaa or 4),
                    "-logFile", str(job.log_path),
                ]
                if job.req.scene_path:
                    cmd.extend(["-frostScene", job.req.scene_path])
                if job.req.camera_name:
                    cmd.extend(["-frostCamera", job.req.camera_name])
                if job.req.orbit_degrees:
                    cmd.extend(["-frostOrbitDegrees", str(job.req.orbit_degrees)])
            elif job_type == "test":
                job.status = "testing"
                job.phase = "testing"
                test_mode = job.req.test_mode or "EditMode"
                results_xml = artifact_dir / f"test-results-{test_mode.lower()}.xml"
                cmd = [
                    str(editor_bin),
                    "-batchmode",
                    *([] if job.req.use_gpu_graphics else ["-nographics"]),
                    "-projectPath", str(project_dir),
                    "-runTests",
                    "-testPlatform", test_mode,
                    "-testResults", str(results_xml),
                    "-logFile", str(job.log_path),
                ]
                if job.req.test_filter:
                    cmd.extend(["-testFilter", job.req.test_filter])
            elif job_type == "run":
                job.status = "building"
                job.phase = "running"
                if not job.req.execute_method:
                    raise RuntimeError("execute_method is required for job_type=run")
                cmd = [
                    str(editor_bin),
                    "-batchmode",
                    *([] if job.req.use_gpu_graphics else ["-nographics"]),
                    "-projectPath", str(project_dir),
                    "-executeMethod", job.req.execute_method,
                    "-frostOutputDir", str(artifact_dir),
                    "-logFile", str(job.log_path),
                    "-quit",
                ]
            else:
                raise RuntimeError(f"Unsupported job_type: {job_type}")

            if job.req.extra_args:
                cmd.extend(job.req.extra_args)

            logger.info("Starting Unity job %s (%s): %s", job.job_id, job_type, " ".join(cmd))
            job.log_path.touch(exist_ok=True)
            proc = await asyncio.create_subprocess_exec(
                *cmd,
                env=env,
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.STDOUT,
            )
            job.process = proc

            deadline = time.time() + job.req.timeout_sec
            last_log_pos = 0
            recent_lines: list[str] = []

            while proc.returncode is None:
                if job.cancel_requested:
                    proc.terminate()
                    break
                if time.time() > deadline:
                    proc.terminate()
                    raise TimeoutError(f"Unity job exceeded timeout ({job.req.timeout_sec}s)")

                vram = sample_vram_used_mb()
                if vram is not None:
                    job.peak_vram_mb = max(job.peak_vram_mb or 0, vram)

                if job.log_path.is_file():
                    with open(job.log_path, "r", encoding="utf-8", errors="replace") as lf:
                        lf.seek(last_log_pos)
                        chunk = lf.read()
                        last_log_pos = lf.tell()
                    if chunk:
                        for ln in chunk.splitlines():
                            recent_lines.append(ln)
                            pm = PROGRESS_RE.search(ln)
                            if pm:
                                cur, tot = int(pm.group(1)), max(1, int(pm.group(2)))
                                job.current_step = cur
                                job.total_steps = tot
                                job.percent = round(min(99.0, (cur / tot) * 100.0), 1)
                                elapsed = max(0.1, time.time() - (job.started_at or time.time()))
                                rate = cur / elapsed
                                if rate > 0:
                                    job.eta_seconds = round((tot - cur) / rate, 1)
                            ph = PHASE_RE.search(ln)
                            if ph:
                                job.phase = ph.group(1)
                        recent_lines = recent_lines[-200:]
                        job.log_tail = "\n".join(recent_lines[-60:])

                try:
                    await asyncio.wait_for(proc.wait(), timeout=1.5)
                except asyncio.TimeoutError:
                    pass

            stdout_tail, _ = await proc.communicate()
            if stdout_tail:
                with open(job.log_path, "a", encoding="utf-8") as lf:
                    lf.write("\n" + stdout_tail.decode("utf-8", errors="replace"))

            full_log_lines = (
                job.log_path.read_text(encoding="utf-8", errors="replace").splitlines()
                if job.log_path.is_file()
                else []
            )
            job.compiler_errors = parse_compiler_errors(full_log_lines)
            job.log_tail = "\n".join(full_log_lines[-80:])

            if job.cancel_requested:
                job.status = "cancelled"
                return

            if proc.returncode != 0:
                err_hint = (
                    f"{len(job.compiler_errors)} C# compile error(s)"
                    if job.compiler_errors
                    else f"Unity exited with code {proc.returncode}"
                )
                raise RuntimeError(err_hint)

            # Package downloadable artifact according to job_type
            job.status = "packaging"
            job.phase = "packaging"

            if job_type == "render" and frames_dir is not None:
                out_path, ctype, fname = await asyncio.to_thread(
                    encode_frames_to_output,
                    frames_dir,
                    job.work_dir,
                    job.req.output_format or "mp4",
                    job.req.fps or 30,
                    job.req.crf or 18,
                )
                job.output_path = out_path
                job.content_type = ctype
                job.artifact_filename = fname
                job.output_bytes = out_path.stat().st_size
            elif job_type == "build":
                out_zip = job.work_dir / f"{job.req.project_slug}-{job.req.build_target or 'build'}.zip"
                size = await asyncio.to_thread(zip_directory, artifact_dir / "build", out_zip)
                job.output_path = out_zip
                job.content_type = "application/zip"
                job.artifact_filename = out_zip.name
                job.output_bytes = size
            elif job_type == "bake-lightmaps":
                out_zip = job.work_dir / f"{job.req.project_slug}-lightmaps.zip"
                size = await asyncio.to_thread(zip_directory, artifact_dir / "lightmaps", out_zip)
                job.output_path = out_zip
                job.content_type = "application/zip"
                job.artifact_filename = out_zip.name
                job.output_bytes = size
            elif job_type == "test":
                xmls = list(artifact_dir.glob("*.xml"))
                if xmls:
                    job.output_path = xmls[0]
                    job.content_type = "application/xml"
                    job.artifact_filename = xmls[0].name
                    job.output_bytes = xmls[0].stat().st_size
            elif job_type == "run":
                if any(artifact_dir.iterdir()):
                    out_zip = job.work_dir / f"{job.req.project_slug}-run-output.zip"
                    size = await asyncio.to_thread(zip_directory, artifact_dir, out_zip)
                    job.output_path = out_zip
                    job.content_type = "application/zip"
                    job.artifact_filename = out_zip.name
                    job.output_bytes = size
            elif job_type == "compile":
                job.output_path = job.log_path
                job.content_type = "text/plain; charset=utf-8"
                job.artifact_filename = f"{job.req.project_slug}-compile.log"
                job.output_bytes = job.log_path.stat().st_size

            if job.req.output_put_url and job.output_path and job.output_path.is_file():
                await upload_artifact_to_presigned_url(
                    job.output_path,
                    job.content_type or "application/octet-stream",
                    job.req.output_put_url,
                )

            job.status = "completed"
            job.phase = "completed"
            job.current_step = job.total_steps
            job.percent = 100.0
            job.eta_seconds = 0.0
        except Exception as exc:
            logger.exception("Unity job %s failed", job.job_id)
            job.status = "failed"
            job.phase = "failed"
            job.error = str(exc)
        finally:
            job.process = None
            if job.started_at is not None:
                job.duration_ms = int((time.time() - job.started_at) * 1000)
            if injected_hook_dir and injected_hook_dir.exists():
                shutil.rmtree(injected_hook_dir, ignore_errors=True)
                meta_file = injected_hook_dir.with_suffix(".meta")
                meta_file.unlink(missing_ok=True)
            if frames_dir and frames_dir.exists():
                shutil.rmtree(frames_dir, ignore_errors=True)
            prune_old_jobs()


@app.get("/health")
def health() -> dict[str, Any]:
    editors = list_installed_unity_editors()
    lic = check_license_status_sync()
    active_jobs = sum(
        1 for j in JOBS.values() if j.status not in ("completed", "failed", "cancelled")
    )
    return {
        "status": "ok",
        "device": GPU_NAME,
        "nvenc": NVENC_AVAILABLE,
        "unity_versions": sorted(editors.keys(), reverse=True),
        "license_active": lic["active"],
        "license_mode": lic["mode"],
        "active_jobs": active_jobs,
    }


@app.post("/v1/unity/jobs")
async def submit_job(
    payload: UnityJobRequest,
    authorization: str | None = Header(default=None),
) -> dict[str, Any]:
    require_auth(authorization)
    validate_slug(payload.project_slug)
    job_id = uuid.uuid4().hex[:16]
    work_dir = JOBS_ROOT / job_id
    work_dir.mkdir(parents=True, exist_ok=True)
    job = JobState(
        job_id=job_id,
        req=payload,
        work_dir=work_dir,
        log_path=work_dir / "unity_editor.log",
    )
    JOBS[job_id] = job
    asyncio.create_task(run_unity_job(job))
    return {"job_id": job_id, "status": "queued", "gpu_name": GPU_NAME}


@app.post("/v1/unity/upload")
async def upload_and_submit_job(
    request: Request,
    project_slug: str = Query(...),
    filename: str = Query(default="project.zip"),
    title: str = Query(default="Unity 6 3D Job"),
    job_type: str = Query(default="compile"),
    preset: str = Query(default="compile-fast"),
    unity_version: str = Query(default=DEFAULT_UNITY_VERSION),
    allow_install: bool = Query(default=False),
    clean_library: bool = Query(default=False),
    use_gpu_graphics: bool = Query(default=True),
    build_target: str | None = Query(default=None),
    build_profile: str | None = Query(default=None),
    scripting_backend: str | None = Query(default=None),
    development_build: bool = Query(default=False),
    scenes: str | None = Query(default=None),
    execute_method: str | None = Query(default=None),
    extra_args: str | None = Query(default=None),
    scene_path: str | None = Query(default=None),
    camera_name: str | None = Query(default=None),
    output_format: str | None = Query(default=None),
    width: int | None = Query(default=None),
    height: int | None = Query(default=None),
    fps: int | None = Query(default=None),
    frame_start: int | None = Query(default=None),
    frame_end: int | None = Query(default=None),
    msaa: int | None = Query(default=None),
    crf: int | None = Query(default=None),
    orbit_degrees: float | None = Query(default=None),
    lightmap_size: int | None = Query(default=None),
    direct_samples: int | None = Query(default=None),
    indirect_samples: int | None = Query(default=None),
    light_bounces: int | None = Query(default=None),
    test_mode: str | None = Query(default=None),
    test_filter: str | None = Query(default=None),
    output_put_url: str | None = Query(default=None),
    timeout_sec: int = Query(default=1800),
    authorization: str | None = Header(default=None),
) -> dict[str, Any]:
    require_auth(authorization)
    validate_slug(project_slug)

    job_id = uuid.uuid4().hex[:16]
    work_dir = JOBS_ROOT / job_id
    work_dir.mkdir(parents=True, exist_ok=True)
    safe_name = Path(filename).name or "project.zip"
    upload_path = work_dir / safe_name

    # Constant-memory streaming upload directly to NVMe
    with open(upload_path, "wb") as f:
        async for chunk in request.stream():
            if chunk:
                f.write(chunk)

    parsed_extra_args = None
    if extra_args:
        try:
            parsed_extra_args = json.loads(extra_args)
        except Exception:
            parsed_extra_args = [s.strip() for s in extra_args.split(",") if s.strip()]

    payload = UnityJobRequest(
        title=title,
        project_slug=project_slug,
        job_type=job_type,
        preset=preset,
        unity_version=unity_version,
        allow_install=allow_install,
        clean_library=clean_library,
        use_gpu_graphics=use_gpu_graphics,
        build_target=build_target,
        build_profile=build_profile,
        scripting_backend=scripting_backend,
        development_build=development_build,
        scenes=[s.strip() for s in scenes.split(",") if s.strip()] if scenes else None,
        execute_method=execute_method,
        extra_args=parsed_extra_args,
        scene_path=scene_path,
        camera_name=camera_name,
        output_format=output_format,
        width=width,
        height=height,
        fps=fps,
        frame_start=frame_start,
        frame_end=frame_end,
        msaa=msaa,
        crf=crf,
        orbit_degrees=orbit_degrees,
        lightmap_size=lightmap_size,
        direct_samples=direct_samples,
        indirect_samples=indirect_samples,
        light_bounces=light_bounces,
        test_mode=test_mode,
        test_filter=test_filter,
        output_put_url=output_put_url,
        timeout_sec=timeout_sec,
    )
    job = JobState(
        job_id=job_id,
        req=payload,
        work_dir=work_dir,
        log_path=work_dir / "unity_editor.log",
        uploaded_zip_path=upload_path,
    )
    JOBS[job_id] = job
    asyncio.create_task(run_unity_job(job))
    return {"job_id": job_id, "status": "queued", "gpu_name": GPU_NAME}


@app.get("/v1/unity/jobs/{job_id}")
def get_job_status(
    job_id: str,
    authorization: str | None = Header(default=None),
) -> dict[str, Any]:
    require_auth(authorization)
    job = JOBS.get(job_id)
    if not job:
        raise HTTPException(status_code=404, detail="Job not found")
    return {
        "job_id": job.job_id,
        "status": job.status,
        "phase": job.phase,
        "current_step": job.current_step,
        "total_steps": job.total_steps,
        "percent": job.percent,
        "eta_seconds": job.eta_seconds,
        "duration_ms": job.duration_ms,
        "peak_vram_mb": job.peak_vram_mb,
        "output_bytes": job.output_bytes,
        "content_type": job.content_type,
        "artifact_filename": job.artifact_filename,
        "gpu_name": GPU_NAME,
        "unity_version": job.unity_version or job.req.unity_version,
        "compiler_errors": job.compiler_errors,
        "log_tail": job.log_tail,
        "error": job.error,
    }


@app.get("/v1/unity/jobs/{job_id}/logs")
def get_job_logs(
    job_id: str,
    tail: int = Query(default=400, ge=20, le=5000),
    authorization: str | None = Header(default=None),
) -> dict[str, Any]:
    require_auth(authorization)
    job = JOBS.get(job_id)
    if not job:
        raise HTTPException(status_code=404, detail="Job not found")
    logs = ""
    if job.log_path.is_file():
        lines = job.log_path.read_text(encoding="utf-8", errors="replace").splitlines()
        logs = "\n".join(lines[-tail:])
    return {"job_id": job.job_id, "status": job.status, "logs": logs}


@app.post("/v1/unity/jobs/{job_id}/cancel")
def cancel_job(
    job_id: str,
    authorization: str | None = Header(default=None),
) -> dict[str, Any]:
    require_auth(authorization)
    job = JOBS.get(job_id)
    if not job:
        raise HTTPException(status_code=404, detail="Job not found")
    if job.status in ("completed", "failed", "cancelled"):
        return {"cancelled": job.status == "cancelled", "status": job.status}
    job.cancel_requested = True
    if job.process is not None:
        try:
            job.process.terminate()
        except ProcessLookupError:
            pass
    job.status = "cancelled"
    return {"cancelled": True, "status": "cancelled"}


@app.get("/v1/unity/jobs/{job_id}/download")
def download_job_artifact(
    job_id: str,
    authorization: str | None = Header(default=None),
) -> FileResponse:
    require_auth(authorization)
    job = JOBS.get(job_id)
    if not job or not job.output_path or not job.output_path.is_file():
        raise HTTPException(status_code=404, detail="Artifact not available")
    return FileResponse(
        path=str(job.output_path),
        media_type=job.content_type or "application/octet-stream",
        filename=job.artifact_filename or job.output_path.name,
    )


@app.get("/v1/unity/projects")
def list_cached_projects(
    authorization: str | None = Header(default=None),
) -> dict[str, Any]:
    require_auth(authorization)
    items: list[dict[str, Any]] = []
    for child in sorted(PROJECTS_ROOT.iterdir()):
        if not child.is_dir():
            continue
        stat = child.stat()
        items.append(
            {
                "project_slug": child.name,
                "size_bytes": dir_size_bytes(child),
                "has_library_cache": (child / "Library").is_dir(),
                "unity_version": detect_project_unity_version(child),
                "updated_at": datetime.fromtimestamp(stat.st_mtime, tz=timezone.utc).isoformat(),
            }
        )
    return {"projects": items}


@app.delete("/v1/unity/projects/{project_slug}")
def delete_cached_project(
    project_slug: str,
    authorization: str | None = Header(default=None),
) -> dict[str, Any]:
    require_auth(authorization)
    slug = validate_slug(project_slug)
    target = PROJECTS_ROOT / slug
    if not target.exists():
        return {"deleted": False, "project_slug": slug}
    shutil.rmtree(target, ignore_errors=True)
    return {"deleted": True, "project_slug": slug}


@app.get("/v1/unity/license/status")
def license_status(authorization: str | None = Header(default=None)) -> dict[str, Any]:
    require_auth(authorization)
    return check_license_status_sync()


@app.post("/v1/unity/license/request")
def request_offline_license(
    authorization: str | None = Header(default=None),
) -> dict[str, Any]:
    require_auth(authorization)
    alf_path = WORKSPACE_DIR / "Unity_activation.alf"
    proc = subprocess.run(
        [UNITY_CLI_BIN, "license", "activate", "--generate-request", str(alf_path), "--non-interactive"],
        capture_output=True,
        text=True,
        timeout=60,
    )
    if proc.returncode != 0 or not alf_path.is_file():
        raise HTTPException(
            status_code=500,
            detail=f"Failed to generate .alf request: {(proc.stderr or proc.stdout)[-400:]}",
        )
    alf_b64 = base64.b64encode(alf_path.read_bytes()).decode("ascii")
    return {
        "filename": alf_path.name,
        "alf_base64": alf_b64,
        "instructions": (
            "Decode alf_base64 to Unity_activation.alf, upload it at https://license.unity3d.com/manual "
            "to obtain Unity_lic.ulf, then POST base64(Unity_lic.ulf) to /unity/provider/license/activate."
        ),
    }


@app.post("/v1/unity/license/oauth/start")
async def start_oauth_license_login(
    authorization: str | None = Header(default=None),
) -> dict[str, Any]:
    global OAUTH_SESSION
    require_auth(authorization)

    if OAUTH_SESSION and OAUTH_SESSION.process.returncode is None:
        try:
            OAUTH_SESSION.process.terminate()
        except ProcessLookupError:
            pass
    OAUTH_SESSION = None

    env = os.environ.copy()
    env["UNITY_INSECURE_STORAGE"] = "1"
    env["BROWSER"] = "true"
    env.setdefault("XDG_CONFIG_HOME", str(WORKSPACE_DIR / ".unity_config"))
    env.setdefault("XDG_DATA_HOME", str(WORKSPACE_DIR / ".unity_data"))
    env.setdefault("XDG_CACHE_HOME", str(WORKSPACE_DIR / ".unity_cache"))

    proc = await asyncio.create_subprocess_exec(
        UNITY_CLI_BIN,
        "auth",
        "login",
        "--insecure-storage",
        "--format",
        "json",
        env=env,
        stdout=asyncio.subprocess.PIPE,
        stderr=asyncio.subprocess.PIPE,
    )

    auth_url: str | None = None
    captured_lines: list[str] = []

    async def read_stream(stream: asyncio.StreamReader | None) -> None:
        nonlocal auth_url
        if stream is None:
            return
        while True:
            line_bytes = await stream.readline()
            if not line_bytes:
                break
            line = line_bytes.decode("utf-8", errors="replace").strip()
            if not line:
                continue
            captured_lines.append(line)
            m = OAUTH_URL_RE.search(line)
            if m and ("unity" in m.group(1).lower() or "oauth" in m.group(1).lower() or "authorize" in m.group(1).lower()):
                auth_url = m.group(1).rstrip(".,;)")
                return

    tasks = [
        asyncio.create_task(read_stream(proc.stderr)),
        asyncio.create_task(read_stream(proc.stdout)),
    ]
    try:
        deadline = time.time() + 25.0
        while auth_url is None and time.time() < deadline:
            if proc.returncode is not None:
                break
            await asyncio.sleep(0.15)
    finally:
        for t in tasks:
            if not t.done():
                t.cancel()

    if not auth_url:
        if proc.returncode is None:
            try:
                proc.terminate()
            except ProcessLookupError:
                pass
        detail = " | ".join(captured_lines[-6:]) if captured_lines else "Unity CLI did not emit an OAuth URL"
        raise HTTPException(status_code=502, detail=f"Failed to start Unity browser OAuth: {detail[:400]}")

    callback_port: int | None = None
    try:
        qs = parse_qs(urlsplit(auth_url).query)
        redir = (qs.get("redirect_uri") or [None])[0]
        if redir:
            callback_port = urlsplit(redir).port
    except Exception:
        callback_port = None

    session_id = uuid.uuid4().hex[:12]
    OAUTH_SESSION = OAuthLoginSession(
        session_id=session_id,
        process=proc,
        auth_url=auth_url,
        callback_port=callback_port,
        started_at=time.time(),
    )
    return {
        "session_id": session_id,
        "auth_url": auth_url,
        "callback_port": callback_port,
        "instructions": (
            "Open auth_url in your browser and sign in with your Unity ID. "
            "After signing in, the browser redirects to http://127.0.0.1:<port>/... "
            "(it will show connection refused locally — that is expected). "
            "Copy that full redirect URL from your browser address bar and POST it to "
            "/unity/provider/license/oauth/complete as { callbackUrl }."
        ),
    }


@app.post("/v1/unity/license/oauth/complete")
async def complete_oauth_license_login(
    payload: OAuthCompletePayload,
    authorization: str | None = Header(default=None),
) -> dict[str, Any]:
    global OAUTH_SESSION
    require_auth(authorization)

    sess = OAUTH_SESSION
    if sess is None or sess.process.returncode is not None:
        raise HTTPException(
            status_code=409,
            detail="No active Unity OAuth login session. Call /v1/unity/license/oauth/start first.",
        )

    parsed = urlsplit(payload.callback_url.strip())
    if parsed.scheme != "http" or parsed.hostname not in ("127.0.0.1", "localhost"):
        raise HTTPException(
            status_code=400,
            detail="callback_url must be a local Unity redirect URL (http://127.0.0.1:<port>/...)",
        )
    if sess.callback_port is not None and parsed.port != sess.callback_port:
        raise HTTPException(
            status_code=400,
            detail=f"callback_url port ({parsed.port}) does not match active OAuth session port ({sess.callback_port})",
        )
    port = parsed.port or sess.callback_port
    if not port:
        raise HTTPException(status_code=400, detail="callback_url is missing a port")

    local_target = urlunsplit(("http", f"127.0.0.1:{port}", parsed.path or "/", parsed.query, ""))
    try:
        async with httpx.AsyncClient(timeout=20.0) as client:
            await client.get(local_target)
    except Exception as exc:
        raise HTTPException(
            status_code=502,
            detail=f"Failed to deliver OAuth callback to local Unity CLI listener: {exc}",
        )

    try:
        out_b, err_b = await asyncio.wait_for(sess.process.communicate(), timeout=40.0)
    except asyncio.TimeoutError:
        try:
            sess.process.terminate()
        except ProcessLookupError:
            pass
        OAUTH_SESSION = None
        raise HTTPException(status_code=504, detail="Timed out waiting for Unity CLI OAuth sign-in to finish")

    rc = sess.process.returncode
    OAUTH_SESSION = None
    if rc != 0:
        msg = (err_b or out_b).decode("utf-8", errors="replace").strip()[-400:]
        raise HTTPException(status_code=502, detail=f"Unity OAuth sign-in failed (exit {rc}): {msg}")

    if payload.activate_personal:
        if not payload.accept_eula:
            raise HTTPException(
                status_code=400,
                detail="accept_eula=true is required to activate Unity Personal license",
            )
        env = os.environ.copy()
        env["UNITY_INSECURE_STORAGE"] = "1"
        env.setdefault("XDG_CONFIG_HOME", str(WORKSPACE_DIR / ".unity_config"))
        env.setdefault("XDG_DATA_HOME", str(WORKSPACE_DIR / ".unity_data"))
        env.setdefault("XDG_CACHE_HOME", str(WORKSPACE_DIR / ".unity_cache"))
        act = await asyncio.to_thread(
            subprocess.run,
            [
                UNITY_CLI_BIN,
                "license",
                "activate",
                "--personal",
                "--accept-eula",
                "--non-interactive",
                "--format",
                "json",
            ],
            env=env,
            capture_output=True,
            text=True,
            timeout=60,
        )
        if act.returncode != 0:
            raise HTTPException(
                status_code=502,
                detail=f"Signed in, but Unity Personal activation failed: {(act.stderr or act.stdout)[-400:]}",
            )

    return await asyncio.to_thread(check_license_status_sync)


@app.post("/v1/unity/license/activate")
def activate_license(
    payload: LicenseActivatePayload,
    authorization: str | None = Header(default=None),
) -> dict[str, Any]:
    require_auth(authorization)
    env = os.environ.copy()
    env["UNITY_INSECURE_STORAGE"] = "1"
    if payload.serial:
        env["UNITY_LICENSE_SERIAL"] = payload.serial
        cmd = [UNITY_CLI_BIN, "license", "activate", "--serial", payload.serial, "--non-interactive", "--format", "json"]
    elif payload.ulf_base64:
        ulf_path = WORKSPACE_DIR / "Unity_lic.ulf"
        ulf_path.write_bytes(base64.b64decode(payload.ulf_base64))
        cmd = [UNITY_CLI_BIN, "license", "activate", "--file", str(ulf_path), "--non-interactive", "--format", "json"]
    elif payload.floating:
        cmd = [UNITY_CLI_BIN, "license", "activate", "--floating", "--non-interactive", "--format", "json"]
    elif payload.personal:
        if not payload.accept_eula:
            raise HTTPException(status_code=400, detail="accept_eula=true is required for personal activation")
        cmd = [UNITY_CLI_BIN, "license", "activate", "--personal", "--accept-eula", "--non-interactive", "--format", "json"]
    else:
        raise HTTPException(status_code=400, detail="Provide serial, ulf_base64, floating=true, or personal=true")

    proc = subprocess.run(cmd, env=env, capture_output=True, text=True, timeout=60)
    if proc.returncode != 0:
        raise HTTPException(
            status_code=502,
            detail=f"Unity license activation failed: {(proc.stderr or proc.stdout)[-400:]}",
        )
    return check_license_status_sync()


@app.post("/v1/unity/license/return")
def return_license(authorization: str | None = Header(default=None)) -> dict[str, Any]:
    require_auth(authorization)
    proc = subprocess.run(
        [UNITY_CLI_BIN, "license", "return", "--yes", "--non-interactive"],
        capture_output=True,
        text=True,
        timeout=30,
    )
    return {
        "returned": proc.returncode == 0,
        "detail": (proc.stdout or proc.stderr).strip()[:400] or "License return completed",
    }


if __name__ == "__main__":
    import uvicorn

    ensure_xvfb_running()
    uvicorn.run(
        app,
        host=os.getenv("HOST", "0.0.0.0"),
        port=int(os.getenv("PORT", "8200")),
        log_level="info",
    )
