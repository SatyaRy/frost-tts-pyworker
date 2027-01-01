#!/usr/bin/env python3
"""Ultra-fast, low-memory FastAPI GPU Godot 4.8-stable Vulkan render & build worker.

Runs on Vast.ai RTX GPUs (port 8200) so local Apple M1 laptops never run heavy
3D renders, LightmapGI bakes, or cross-platform exports:
- Zero license activation or account login (MIT open-source Godot 4.8-stable).
- Persistent NVMe .godot import cache & NVIDIA Vulkan pipeline cache.
- Streaming .zip project uploads (~64 KB RAM) or direct git_url / project_url fetch.
- Vulkan Forward+ hardware rendering via Xvfb + NVIDIA Vulkan ICD + FFmpeg NVENC.
- Supports: validate, preview-png, contact-sheet (3x2), render-video (1080p/4K MP4),
  bake-lightmaps (.lmbake zip), and cross-platform export (.zip).
"""

from __future__ import annotations

import asyncio
import hashlib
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
from pathlib import Path
from typing import Literal

import httpx
from fastapi import FastAPI, Header, HTTPException, Query, Request
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
logger = logging.getLogger("frost.godot")

SCRIPT_DIR = Path(__file__).resolve().parent
HOOK_PATH = SCRIPT_DIR / "godot_render_hook.gd"
GODOT_BIN = os.getenv("GODOT_BIN", "/workspace/godot/godot")
WORK_ROOT = Path(os.getenv("GODOT_WORK_ROOT", "/tmp/frost_godot_jobs"))
CACHE_ROOT = Path(os.getenv("GODOT_CACHE_ROOT", "/workspace/.godot_import_cache"))
WORK_ROOT.mkdir(parents=True, exist_ok=True)
CACHE_ROOT.mkdir(parents=True, exist_ok=True)
API_KEY = os.getenv("GODOT_PROVIDER_API_KEY") or os.getenv("RENDER_PROVIDER_API_KEY", "")
MAX_RETAINED_JOBS = 6

PROGRESS_RE = re.compile(r"FROST_PROGRESS\s+frame=(\d+)\s+total=(\d+)")
VALIDATE_RE = re.compile(r"FROST_GODOT_VALIDATE\s+(\{.*\})")
BAKE_RE = re.compile(r"FROST_GODOT_BAKE\s+(\{.*\})")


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


def detect_gpu_vram_gb() -> int:
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=memory.total", "--format=csv,noheader,nounits"],
            timeout=5,
            text=True,
        ).strip()
        return max(1, int(float(out.splitlines()[0])) // 1024)
    except Exception:
        return 8


def detect_godot_version() -> str:
    try:
        out = subprocess.check_output([GODOT_BIN, "--version"], timeout=5, text=True)
        return out.splitlines()[0].strip()
    except Exception:
        return os.getenv("GODOT_VERSION", "4.8-stable")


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


def detect_nvidia_vulkan_icd() -> str | None:
    candidates = [
        "/usr/share/vulkan/icd.d/nvidia_icd.json",
        "/etc/vulkan/icd.d/nvidia_icd.json",
        "/usr/share/vulkan/icd.d/nvidia_icd.x86_64.json",
    ]
    for path in candidates:
        if Path(path).is_file():
            return path
    return None


GPU_NAME = detect_gpu_name()
GPU_VRAM_GB = detect_gpu_vram_gb()
GODOT_VERSION = detect_godot_version()
NVENC_AVAILABLE = has_nvenc()
NVIDIA_VK_ICD = detect_nvidia_vulkan_icd()

GodotJobType = Literal[
    "validate",
    "preview-png",
    "contact-sheet",
    "render-video",
    "bake-lightmaps",
    "export",
]


class GodotJobRequest(BaseModel):
    title: str = Field(default="Godot GPU Job", max_length=200)
    job_type: GodotJobType = "contact-sheet"
    git_url: str | None = None
    git_branch: str = "main"
    project_url: str | None = None
    project_subpath: str = ""
    scene_path: str = ""
    width: int = Field(default=1920, ge=320, le=3840)
    height: int = Field(default=1080, ge=240, le=2160)
    fps: int = Field(default=24, ge=1, le=60)
    frames: int = Field(default=6, ge=1, le=3600)
    camera_mode: Literal["scene", "orbit", "hero_angles"] = "hero_angles"
    rendering_driver: Literal["vulkan", "opengl3"] = "vulkan"
    export_preset: str = "Linux/X11"
    crf: int = Field(default=18, ge=10, le=35)
    output_put_url: str | None = None


@dataclass
class JobState:
    job_id: str
    title: str
    job_type: str
    work_dir: Path
    status: str = "queued"
    current_frame: int = 0
    total_frames: int = 1
    percent: float = 0.0
    gpu_name: str = GPU_NAME
    started_at: float = field(default_factory=time.monotonic)
    duration_ms: int | None = None
    output_path: Path | None = None
    output_bytes: int | None = None
    content_type: str | None = None
    validation_report: dict | None = None
    log_lines: list[str] = field(default_factory=list)
    error: str | None = None
    cancelled: bool = False
    process: asyncio.subprocess.Process | None = None


JOBS: dict[str, JobState] = {}
JOB_QUEUE: asyncio.Queue[tuple[JobState, GodotJobRequest, Path | None]] = asyncio.Queue()

app = FastAPI(title="Frost Godot 4.8 GPU Worker", version="1.0.0")


def verify_auth(authorization: str | None) -> None:
    if not API_KEY:
        return
    if not authorization or not authorization.startswith("Bearer "):
        raise HTTPException(status_code=401, detail="Missing Bearer token")
    token = authorization.removeprefix("Bearer ").strip()
    if token != API_KEY:
        raise HTTPException(status_code=403, detail="Invalid Bearer token")


def prune_old_jobs() -> None:
    done_ids = [
        jid
        for jid, st in JOBS.items()
        if st.status in ("completed", "failed", "cancelled")
    ]
    if len(done_ids) <= MAX_RETAINED_JOBS:
        return
    done_ids.sort(key=lambda jid: JOBS[jid].started_at)
    for old_id in done_ids[: len(done_ids) - MAX_RETAINED_JOBS]:
        st = JOBS.pop(old_id, None)
        if st and st.work_dir.exists():
            shutil.rmtree(st.work_dir, ignore_errors=True)


def locate_godot_project_root(base_dir: Path, subpath: str = "") -> Path:
    if subpath:
        candidate = (base_dir / subpath.strip("/")).resolve()
        if (candidate / "project.godot").is_file():
            return candidate
    if (base_dir / "project.godot").is_file():
        return base_dir
    for match in sorted(base_dir.rglob("project.godot")):
        if "__MACOSX" not in match.parts:
            return match.parent
    raise RuntimeError("No project.godot found in uploaded archive or repository")


def build_gpu_env(extra: dict[str, str] | None = None) -> dict[str, str]:
    env = os.environ.copy()
    env.setdefault("NVIDIA_VISIBLE_DEVICES", "all")
    env.setdefault("NVIDIA_DRIVER_CAPABILITIES", "all")
    env.setdefault("__NV_PRIME_RENDER_OFFLOAD", "1")
    if NVIDIA_VK_ICD and "VK_ICD_FILENAMES" not in env:
        env["VK_ICD_FILENAMES"] = NVIDIA_VK_ICD
    if extra:
        env.update(extra)
    return env


def append_log(job: JobState, line: str) -> None:
    clean = line.rstrip()
    if not clean:
        return
    job.log_lines.append(clean)
    if len(job.log_lines) > 120:
        job.log_lines = job.log_lines[-120:]


async def run_subprocess(
    job: JobState,
    cmd: list[str],
    cwd: Path | None = None,
    env: dict[str, str] | None = None,
    timeout_sec: int = 900,
) -> int:
    proc = await asyncio.create_subprocess_exec(
        *cmd,
        cwd=str(cwd) if cwd else None,
        env=env,
        stdout=asyncio.subprocess.PIPE,
        stderr=asyncio.subprocess.STDOUT,
    )
    job.process = proc

    async def _read_stream() -> None:
        assert proc.stdout is not None
        while True:
            raw = await proc.stdout.readline()
            if not raw:
                break
            line = raw.decode("utf-8", errors="replace")
            append_log(job, line)
            m = PROGRESS_RE.search(line)
            if m:
                job.current_frame = int(m.group(1))
                job.total_frames = max(1, int(m.group(2)))
                job.percent = round(min(95.0, 15.0 + 75.0 * (job.current_frame / job.total_frames)), 1)
            mv = VALIDATE_RE.search(line)
            if mv:
                try:
                    job.validation_report = json.loads(mv.group(1))
                except Exception:
                    pass
            mb = BAKE_RE.search(line)
            if mb:
                try:
                    job.validation_report = json.loads(mb.group(1))
                except Exception:
                    pass

    try:
        await asyncio.wait_for(_read_stream(), timeout=timeout_sec)
        rc = await asyncio.wait_for(proc.wait(), timeout=30)
        return rc
    except asyncio.TimeoutError:
        try:
            proc.kill()
        except Exception:
            pass
        raise RuntimeError(f"Subprocess timed out after {timeout_sec}s: {' '.join(cmd[:4])}")
    finally:
        job.process = None


async def prepare_project_dir(job: JobState, req: GodotJobRequest, uploaded_zip: Path | None) -> Path:
    src_dir = job.work_dir / "project_src"
    src_dir.mkdir(parents=True, exist_ok=True)

    if uploaded_zip and uploaded_zip.is_file():
        with zipfile.ZipFile(uploaded_zip, "r") as zf:
            zf.extractall(src_dir)
    elif req.project_url:
        archive_path = job.work_dir / "project.zip"
        async with httpx.AsyncClient(follow_redirects=True, timeout=180.0) as client:
            async with client.stream("GET", req.project_url) as resp:
                resp.raise_for_status()
                with archive_path.open("wb") as f:
                    async for chunk in resp.aiter_bytes(65536):
                        f.write(chunk)
        with zipfile.ZipFile(archive_path, "r") as zf:
            zf.extractall(src_dir)
    elif req.git_url:
        rc = await run_subprocess(
            job,
            ["git", "clone", "--depth", "1", "--branch", req.git_branch, req.git_url, str(src_dir)],
            timeout_sec=180,
        )
        if rc != 0:
            raise RuntimeError(f"git clone failed with exit code {rc}")
    else:
        raise RuntimeError("Provide uploaded .zip, project_url, or git_url")

    proj_root = locate_godot_project_root(src_dir, req.project_subpath)

    # Restore persistent NVMe .godot import cache when project key matches
    cache_key_src = (req.git_url or req.project_url or req.title) + ":" + req.project_subpath
    cache_hash = hashlib.sha1(cache_key_src.encode("utf-8")).hexdigest()[:16]
    cache_dir = CACHE_ROOT / cache_hash
    godot_meta = proj_root / ".godot"
    if cache_dir.is_dir() and not godot_meta.exists():
        shutil.copytree(cache_dir, godot_meta, dirs_exist_ok=True)

    return proj_root


def save_import_cache(req: GodotJobRequest, proj_root: Path) -> None:
    cache_key_src = (req.git_url or req.project_url or req.title) + ":" + req.project_subpath
    cache_hash = hashlib.sha1(cache_key_src.encode("utf-8")).hexdigest()[:16]
    cache_dir = CACHE_ROOT / cache_hash
    godot_meta = proj_root / ".godot"
    if godot_meta.is_dir():
        try:
            shutil.copytree(godot_meta, cache_dir, dirs_exist_ok=True)
        except Exception as exc:
            logger.warning("Failed persisting .godot import cache: %s", exc)


async def encode_video(job: JobState, frames_dir: Path, out_mp4: Path, fps: int, crf: int) -> None:
    pattern = str(frames_dir / "frame_%05d.png")
    encoder_args = (
        ["-c:v", "h264_nvenc", "-preset", "p4", "-cq", str(crf), "-pix_fmt", "yuv420p"]
        if NVENC_AVAILABLE
        else ["-c:v", "libx264", "-preset", "medium", "-crf", str(crf), "-pix_fmt", "yuv420p"]
    )
    cmd = [
        "ffmpeg",
        "-y",
        "-framerate",
        str(fps),
        "-i",
        pattern,
        *encoder_args,
        "-movflags",
        "+faststart",
        str(out_mp4),
    ]
    rc = await run_subprocess(job, cmd, timeout_sec=300)
    if rc != 0 and NVENC_AVAILABLE:
        logger.warning("NVENC failed for %s; falling back to libx264", job.job_id)
        fallback = [
            "ffmpeg",
            "-y",
            "-framerate",
            str(fps),
            "-i",
            pattern,
            "-c:v",
            "libx264",
            "-preset",
            "medium",
            "-crf",
            str(crf),
            "-pix_fmt",
            "yuv420p",
            "-movflags",
            "+faststart",
            str(out_mp4),
        ]
        rc = await run_subprocess(job, fallback, timeout_sec=300)
    if rc != 0 or not out_mp4.is_file():
        raise RuntimeError(f"FFmpeg video encoding failed (rc={rc})")


async def stitch_contact_sheet(job: JobState, frames_dir: Path, out_png: Path) -> None:
    pattern = str(frames_dir / "frame_%05d.png")
    cmd = [
        "ffmpeg",
        "-y",
        "-i",
        pattern,
        "-vf",
        "scale=640:360:force_original_aspect_ratio=decrease,pad=640:360:(ow-iw)/2:(oh-ih)/2,tile=3x2",
        "-frames:v",
        "1",
        str(out_png),
    ]
    rc = await run_subprocess(job, cmd, timeout_sec=120)
    if rc != 0 or not out_png.is_file():
        raise RuntimeError(f"FFmpeg contact-sheet stitch failed (rc={rc})")


async def execute_job(job: JobState, req: GodotJobRequest, uploaded_zip: Path | None) -> None:
    t0 = time.monotonic()
    try:
        job.status = "importing"
        job.percent = 5.0
        proj_root = await prepare_project_dir(job, req, uploaded_zip)
        if job.cancelled:
            job.status = "cancelled"
            return

        # Step 1: Headless resource import pass so shaders/meshes/textures compile cleanly
        import_cmd = [GODOT_BIN, "--headless", "--path", str(proj_root), "--import"]
        rc_imp = await run_subprocess(job, import_cmd, env=build_gpu_env(), timeout_sec=300)
        if rc_imp != 0:
            logger.warning("Godot --import returned %d (continuing to run step)", rc_imp)
        save_import_cache(req, proj_root)

        if job.cancelled:
            job.status = "cancelled"
            return

        job.status = "running"
        job.percent = 15.0

        frames_dir = job.work_dir / "frames"
        frames_dir.mkdir(parents=True, exist_ok=True)
        out_dir = job.work_dir / "output"
        out_dir.mkdir(parents=True, exist_ok=True)

        if req.job_type == "validate":
            env = build_gpu_env(
                {
                    "FROST_GODOT_MODE": "validate",
                    "FROST_GODOT_SCENE": req.scene_path,
                }
            )
            cmd = [
                GODOT_BIN,
                "--headless",
                "--path",
                str(proj_root),
                "--script",
                str(HOOK_PATH),
            ]
            rc = await run_subprocess(job, cmd, env=env, timeout_sec=180)
            if rc != 0:
                raise RuntimeError(f"Godot validation failed (exit code {rc})")
            report_path = out_dir / "validation_report.json"
            payload = {
                "ok": True,
                "engine": GODOT_VERSION,
                "gpu": GPU_NAME,
                "report": job.validation_report or {},
                "log_tail": job.log_lines[-30:],
            }
            report_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
            job.output_path = report_path
            job.content_type = "application/json"

        elif req.job_type in ("preview-png", "contact-sheet", "render-video"):
            target_frames = 1 if req.job_type == "preview-png" else (6 if req.job_type == "contact-sheet" else req.frames)
            job.total_frames = target_frames
            env = build_gpu_env(
                {
                    "FROST_GODOT_MODE": "capture",
                    "FROST_GODOT_SCENE": req.scene_path,
                    "FROST_GODOT_OUT_DIR": str(frames_dir),
                    "FROST_GODOT_FRAMES": str(target_frames),
                    "FROST_GODOT_FPS": str(req.fps),
                    "FROST_GODOT_WIDTH": str(req.width),
                    "FROST_GODOT_HEIGHT": str(req.height),
                    "FROST_GODOT_CAMERA_MODE": req.camera_mode,
                }
            )
            cmd = [
                "xvfb-run",
                "-a",
                "-s",
                f"-screen 0 {req.width}x{req.height}x24",
                GODOT_BIN,
                "--path",
                str(proj_root),
                "--rendering-driver",
                req.rendering_driver,
                "--resolution",
                f"{req.width}x{req.height}",
                "--fixed-fps",
                str(req.fps),
                "--script",
                str(HOOK_PATH),
            ]
            rc = await run_subprocess(job, cmd, env=env, timeout_sec=900)
            if rc != 0:
                raise RuntimeError(f"Godot GPU capture failed (exit code {rc})")

            job.status = "encoding"
            job.percent = 92.0
            if req.job_type == "preview-png":
                first_png = frames_dir / "frame_00001.png"
                if not first_png.is_file():
                    raise RuntimeError("No frame_00001.png produced by Godot GPU worker")
                out_png = out_dir / f"godot_preview_{job.job_id}.png"
                shutil.copy2(first_png, out_png)
                job.output_path = out_png
                job.content_type = "image/png"
            elif req.job_type == "contact-sheet":
                out_png = out_dir / f"godot_contact_{job.job_id}.png"
                await stitch_contact_sheet(job, frames_dir, out_png)
                job.output_path = out_png
                job.content_type = "image/png"
            else:
                out_mp4 = out_dir / f"godot_render_{job.job_id}.mp4"
                await encode_video(job, frames_dir, out_mp4, req.fps, req.crf)
                job.output_path = out_mp4
                job.content_type = "video/mp4"

        elif req.job_type == "bake-lightmaps":
            bake_dir = job.work_dir / "baked"
            bake_dir.mkdir(parents=True, exist_ok=True)
            env = build_gpu_env(
                {
                    "FROST_GODOT_MODE": "bake_lightmaps",
                    "FROST_GODOT_SCENE": req.scene_path,
                    "FROST_GODOT_OUT_DIR": str(bake_dir),
                }
            )
            cmd = [
                "xvfb-run",
                "-a",
                "-s",
                "-screen 0 1280x720x24",
                GODOT_BIN,
                "--path",
                str(proj_root),
                "--rendering-driver",
                "vulkan",
                "--script",
                str(HOOK_PATH),
            ]
            rc = await run_subprocess(job, cmd, env=env, timeout_sec=1200)
            if rc != 0:
                raise RuntimeError(f"Godot LightmapGI bake failed (exit code {rc})")
            out_zip = out_dir / f"godot_lightmaps_{job.job_id}.zip"
            with zipfile.ZipFile(out_zip, "w", compression=zipfile.ZIP_DEFLATED) as zf:
                for p in bake_dir.rglob("*"):
                    if p.is_file():
                        zf.write(p, p.relative_to(bake_dir))
                zf.writestr("bake_summary.json", json.dumps(job.validation_report or {}, indent=2))
            job.output_path = out_zip
            job.content_type = "application/zip"

        elif req.job_type == "export":
            # Ensure official Godot export templates exist (lazy download onto persistent NVMe cache once)
            ver_tag = os.getenv("GODOT_VERSION", "4.8-stable")
            tpl_dir_name = ver_tag.replace("-", ".")
            tpl_root = Path.home() / ".local/share/godot/export_templates" / tpl_dir_name
            nvme_tpl = Path("/workspace/.godot_export_templates") / tpl_dir_name
            if not tpl_root.is_dir() or not any(tpl_root.iterdir()):
                if nvme_tpl.is_dir() and any(nvme_tpl.iterdir()):
                    tpl_root.parent.mkdir(parents=True, exist_ok=True)
                    if not tpl_root.exists():
                        tpl_root.symlink_to(nvme_tpl)
                else:
                    nvme_tpl.mkdir(parents=True, exist_ok=True)
                    tpz_path = Path("/tmp/godot_export_templates.tpz")
                    unpack_dir = Path("/tmp/godot_templates_unpack")
                    tpl_url = f"https://github.com/godotengine/godot/releases/download/{ver_tag}/Godot_v{ver_tag}_export_templates.tpz"
                    append_log(job, f"Downloading official Godot {ver_tag} export templates to NVMe cache...")
                    rc_dl = await run_subprocess(job, ["curl", "-fsSL", tpl_url, "-o", str(tpz_path)], timeout_sec=300)
                    if rc_dl != 0:
                        raise RuntimeError(f"Failed downloading Godot export templates ({rc_dl})")
                    shutil.rmtree(unpack_dir, ignore_errors=True)
                    with zipfile.ZipFile(tpz_path, "r") as zf:
                        zf.extractall(unpack_dir)
                    src_tpl = unpack_dir / "templates"
                    for item in src_tpl.iterdir():
                        shutil.move(str(item), str(nvme_tpl / item.name))
                    tpz_path.unlink(missing_ok=True)
                    shutil.rmtree(unpack_dir, ignore_errors=True)
                    tpl_root.parent.mkdir(parents=True, exist_ok=True)
                    if tpl_root.exists() or tpl_root.is_symlink():
                        shutil.rmtree(tpl_root, ignore_errors=True)
                    tpl_root.symlink_to(nvme_tpl)

            export_dir = job.work_dir / "export_build"
            export_dir.mkdir(parents=True, exist_ok=True)
            is_macos = "mac" in req.export_preset.lower()
            ext = ".exe" if "win" in req.export_preset.lower() else (".zip" if is_macos else ".x86_64")
            target_bin = export_dir / f"FrostFarm{ext}"
            cmd = [
                GODOT_BIN,
                "--headless",
                "--path",
                str(proj_root),
                "--export-release",
                req.export_preset,
                str(target_bin),
            ]
            rc = await run_subprocess(job, cmd, env=build_gpu_env(), timeout_sec=900)
            if rc != 0 or not target_bin.is_file():
                raise RuntimeError(f"Godot export '{req.export_preset}' failed (exit code {rc})")
            out_zip = out_dir / f"godot_export_{job.job_id}.zip"
            if is_macos and target_bin.suffix == ".zip":
                shutil.copy2(target_bin, out_zip)
            else:
                with zipfile.ZipFile(out_zip, "w", compression=zipfile.ZIP_DEFLATED) as zf:
                    for p in export_dir.rglob("*"):
                        if p.is_file():
                            zf.write(p, p.relative_to(export_dir))
            job.output_path = out_zip
            job.content_type = "application/zip"

        if job.output_path and job.output_path.is_file():
            job.output_bytes = job.output_path.stat().st_size
            if req.output_put_url:
                async with httpx.AsyncClient(timeout=300.0) as client:
                    with job.output_path.open("rb") as f:
                        put_res = await client.put(
                            req.output_put_url,
                            content=f.read(),
                            headers={"Content-Type": job.content_type or "application/octet-stream"},
                        )
                        put_res.raise_for_status()

        job.status = "completed"
        job.percent = 100.0
        job.duration_ms = int((time.monotonic() - t0) * 1000)
    except Exception as exc:
        logger.exception("Godot job %s failed", job.job_id)
        job.status = "cancelled" if job.cancelled else "failed"
        job.error = str(exc)
        job.duration_ms = int((time.monotonic() - t0) * 1000)
    finally:
        prune_old_jobs()


async def worker_loop() -> None:
    while True:
        job, req, uploaded_zip = await JOB_QUEUE.get()
        try:
            if not job.cancelled:
                await execute_job(job, req, uploaded_zip)
        finally:
            JOB_QUEUE.task_done()


@app.on_event("startup")
async def on_startup() -> None:
    asyncio.create_task(worker_loop())


@app.get("/health")
async def health() -> dict:
    active = sum(1 for j in JOBS.values() if j.status in ("queued", "importing", "running", "encoding"))
    return {
        "status": "ok",
        "engine": f"Godot {GODOT_VERSION} (Vulkan Forward+ GPU)",
        "gpu_name": GPU_NAME,
        "gpu_vram_gb": GPU_VRAM_GB,
        "nvenc": NVENC_AVAILABLE,
        "vulkan_icd": NVIDIA_VK_ICD,
        "active_jobs": active,
    }


@app.post("/v1/godot/jobs")
async def submit_job(
    req: GodotJobRequest,
    authorization: str | None = Header(default=None),
) -> dict:
    verify_auth(authorization)
    job_id = uuid.uuid4().hex[:12]
    work_dir = WORK_ROOT / job_id
    work_dir.mkdir(parents=True, exist_ok=True)
    job = JobState(
        job_id=job_id,
        title=req.title,
        job_type=req.job_type,
        work_dir=work_dir,
        total_frames=req.frames if req.job_type == "render-video" else (6 if req.job_type == "contact-sheet" else 1),
    )
    JOBS[job_id] = job
    await JOB_QUEUE.put((job, req, None))
    return {"job_id": job_id, "status": job.status, "gpu_name": GPU_NAME}


@app.post("/v1/godot/upload")
async def upload_and_submit_job(
    request: Request,
    title: str = Query(default="Godot Uploaded Project"),
    job_type: GodotJobType = Query(default="contact-sheet"),
    project_subpath: str = Query(default=""),
    scene_path: str = Query(default=""),
    width: int = Query(default=1920, ge=320, le=3840),
    height: int = Query(default=1080, ge=240, le=2160),
    fps: int = Query(default=24, ge=1, le=60),
    frames: int = Query(default=6, ge=1, le=3600),
    camera_mode: Literal["scene", "orbit", "hero_angles"] = Query(default="hero_angles"),
    rendering_driver: Literal["vulkan", "opengl3"] = Query(default="vulkan"),
    export_preset: str = Query(default="Linux/X11"),
    crf: int = Query(default=18, ge=10, le=35),
    output_put_url: str | None = Query(default=None),
    authorization: str | None = Header(default=None),
) -> dict:
    verify_auth(authorization)
    job_id = uuid.uuid4().hex[:12]
    work_dir = WORK_ROOT / job_id
    work_dir.mkdir(parents=True, exist_ok=True)
    upload_zip = work_dir / "upload.zip"

    with upload_zip.open("wb") as f:
        async for chunk in request.stream():
            f.write(chunk)

    req = GodotJobRequest(
        title=title,
        job_type=job_type,
        project_subpath=project_subpath,
        scene_path=scene_path,
        width=width,
        height=height,
        fps=fps,
        frames=frames,
        camera_mode=camera_mode,
        rendering_driver=rendering_driver,
        export_preset=export_preset,
        crf=crf,
        output_put_url=output_put_url,
    )
    job = JobState(
        job_id=job_id,
        title=req.title,
        job_type=req.job_type,
        work_dir=work_dir,
        total_frames=req.frames if req.job_type == "render-video" else (6 if req.job_type == "contact-sheet" else 1),
    )
    JOBS[job_id] = job
    await JOB_QUEUE.put((job, req, upload_zip))
    return {"job_id": job_id, "status": job.status, "gpu_name": GPU_NAME}


@app.get("/v1/godot/jobs/{job_id}")
async def get_job_status(
    job_id: str,
    authorization: str | None = Header(default=None),
) -> dict:
    verify_auth(authorization)
    job = JOBS.get(job_id)
    if not job:
        raise HTTPException(status_code=404, detail=f"Job {job_id} not found")
    return {
        "job_id": job.job_id,
        "status": job.status,
        "job_type": job.job_type,
        "current_frame": job.current_frame,
        "total_frames": job.total_frames,
        "percent": job.percent,
        "gpu_name": job.gpu_name,
        "duration_ms": job.duration_ms,
        "output_bytes": job.output_bytes,
        "content_type": job.content_type,
        "validation_report": job.validation_report,
        "log_tail": job.log_lines[-20:],
        "error": job.error,
    }


@app.post("/v1/godot/jobs/{job_id}/cancel")
async def cancel_job(
    job_id: str,
    authorization: str | None = Header(default=None),
) -> dict:
    verify_auth(authorization)
    job = JOBS.get(job_id)
    if not job:
        raise HTTPException(status_code=404, detail=f"Job {job_id} not found")
    job.cancelled = True
    if job.process and job.process.returncode is None:
        try:
            job.process.terminate()
        except Exception:
            pass
    if job.status in ("queued", "importing", "running", "encoding"):
        job.status = "cancelled"
    return {"cancelled": True, "status": job.status}


@app.get("/v1/godot/jobs/{job_id}/download")
async def download_job(
    job_id: str,
    authorization: str | None = Header(default=None),
) -> FileResponse:
    verify_auth(authorization)
    job = JOBS.get(job_id)
    if not job or not job.output_path or not job.output_path.is_file():
        raise HTTPException(status_code=404, detail=f"Output artifact not ready for job {job_id}")
    return FileResponse(
        path=str(job.output_path),
        media_type=job.content_type or "application/octet-stream",
        filename=job.output_path.name,
    )


if __name__ == "__main__":
    import uvicorn

    host = os.getenv("HOST", "0.0.0.0")
    port = int(os.getenv("PORT", "8200"))
    uvicorn.run(app, host=host, port=port, log_level="info")
