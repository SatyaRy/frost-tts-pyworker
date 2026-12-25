#!/usr/bin/env python3
"""Ultra-fast, low-memory FastAPI GPU Blender 5.3.1 render worker.

- Constant <2 MB RAM for uploads and downloads (chunked disk streaming).
- Runs Blender 5.3.1 EEVEE (GPU EGL for blazing 2D/RickClip3000 animations) or
  Cycles OptiX/CUDA + GPU OIDN + Persistent BVH via blender_render_hook.py.
- Encodes MP4 via ffmpeg (NVENC when available, else fast libx264 -movflags +faststart)
  and immediately deletes raw JPEG frames so disk stays tiny.
- Serializes GPU renders with asyncio.Semaphore(1) to prevent VRAM OOM.
"""

from __future__ import annotations

import asyncio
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

import httpx
from fastapi import FastAPI, Header, HTTPException, Query, Request
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
logger = logging.getLogger("frost.blender")

SCRIPT_DIR = Path(__file__).resolve().parent
HOOK_PATH = SCRIPT_DIR / "blender_render_hook.py"
BLENDER_BIN = os.getenv("BLENDER_BIN", "/workspace/blender/blender")
WORK_ROOT = Path(os.getenv("BLENDER_WORK_ROOT", "/tmp/frost_blender_jobs"))
WORK_ROOT.mkdir(parents=True, exist_ok=True)
API_KEY = os.getenv("RENDER_PROVIDER_API_KEY", "")
MAX_RETAINED_JOBS = 4
PROGRESS_RE = re.compile(r"FROST_PROGRESS\s+frame=(\d+)\s+total=(\d+)")
BACKEND_RE = re.compile(r"FROST_GPU_BACKEND\s+(.+)")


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


def detect_blender_version() -> str:
    try:
        out = subprocess.check_output([BLENDER_BIN, "--version"], timeout=5, text=True)
        return out.splitlines()[0].strip()
    except Exception:
        return "Blender 5.3.1"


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


def detect_gpu_vram_gb() -> int:
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=memory.total", "--format=csv,noheader,nounits"],
            timeout=5,
            text=True,
        ).strip()
        mb = int(float(out.splitlines()[0]))
        return max(1, mb // 1024)
    except Exception:
        return 8


GPU_NAME = detect_gpu_name()
GPU_VRAM_GB = detect_gpu_vram_gb()
CPU_COUNT = os.cpu_count() or 4
BLENDER_VERSION = detect_blender_version()
NVENC_AVAILABLE = has_nvenc()


def choose_parallel_workers(engine: str, output_format: str, total_frames: int) -> int:
    if output_format == "png" or total_frames < 24:
        return 1
    override = os.getenv("BLENDER_PARALLEL_WORKERS", "").strip()
    if override.isdigit() and int(override) >= 1:
        return min(int(override), total_frames)

    eng = engine.strip().upper()
    if eng in ("BLENDER_EEVEE", "BLENDER_EEVEE_NEXT", "EEVEE"):
        # EEVEE 2D/stylized uses ~1.5-2 GB VRAM per process; 4 workers on 1 GPU
        # gives ~3.5-4x speedup with zero extra GPU cost!
        by_vram = max(1, GPU_VRAM_GB // 2)
        by_cpu = max(1, CPU_COUNT // 2)
        by_frames = max(1, total_frames // 20)
        return min(4, by_vram, by_cpu, by_frames)

    # Cycles OptiX: 2 workers only when GPU has >=16 GB VRAM and >=30 frames
    if GPU_VRAM_GB >= 16 and total_frames >= 30:
        return 2
    return 1


def split_frame_ranges(frame_start: int, frame_end: int, chunks: int) -> list[tuple[int, int]]:
    total = max(1, frame_end - frame_start + 1)
    n = max(1, min(chunks, total))
    base, rem = divmod(total, n)
    ranges: list[tuple[int, int]] = []
    cur = frame_start
    for i in range(n):
        length = base + (1 if i < rem else 0)
        ranges.append((cur, cur + length - 1))
        cur += length
    return ranges


@dataclass
class JobState:
    job_id: str
    title: str
    output_format: str
    total_frames: int
    status: str = "queued"
    current_frame: int = 0
    percent: int = 0
    eta_seconds: int | None = None
    started_at: float | None = None
    finished_at: float | None = None
    duration_ms: int | None = None
    output_path: Path | None = None
    output_bytes: int | None = None
    content_type: str = "video/mp4"
    gpu_name: str = field(default_factory=lambda: GPU_NAME)
    error: str | None = None
    work_dir: Path | None = None


jobs: dict[str, JobState] = {}
render_semaphore = asyncio.Semaphore(1)

app = FastAPI(title="Frost Blender 5.3.1 GPU Render Worker")


def _check_auth(authorization: str | None) -> None:
    if API_KEY and authorization != f"Bearer {API_KEY}":
        raise HTTPException(status_code=401, detail="Invalid API key")


def _cleanup_old_jobs() -> None:
    finished = [
        j
        for j in jobs.values()
        if j.status in ("completed", "failed") and j.finished_at is not None
    ]
    finished.sort(key=lambda j: j.finished_at or 0.0, reverse=True)
    for stale in finished[MAX_RETAINED_JOBS:]:
        if stale.work_dir and stale.work_dir.exists():
            shutil.rmtree(stale.work_dir, ignore_errors=True)
        jobs.pop(stale.job_id, None)


class RenderJobPayload(BaseModel):
    title: str = "Untitled Animation"
    script: str | None = None
    script_url: str | None = None
    blend_url: str | None = None
    engine: str = "BLENDER_EEVEE"
    preset: str = "2d"
    output_format: str = "mp4"
    width: int = Field(default=1920, ge=128, le=4096)
    height: int = Field(default=1080, ge=128, le=4096)
    fps: int = Field(default=24, ge=1, le=120)
    frame_start: int = Field(default=1, ge=0)
    frame_end: int = Field(default=120, ge=0)
    samples: int = Field(default=16, ge=1, le=2048)
    adaptive_threshold: float = Field(default=0.025, ge=0.001, le=0.5)
    max_bounces: int = Field(default=6, ge=1, le=32)
    tile_size: int = Field(default=512, ge=64, le=2048)
    texture_limit: str = "2048"
    low_memory: bool = True
    crf: int = Field(default=19, ge=10, le=35)
    audio_url: str | None = None
    blend_entry_file: str | None = None


async def _download_url_to_file(url: str, dest: Path) -> None:
    async with httpx.AsyncClient(timeout=180.0, follow_redirects=True) as client:
        async with client.stream("GET", url) as resp:
            resp.raise_for_status()
            with dest.open("wb") as fh:
                async for chunk in resp.aiter_bytes(chunk_size=262144):
                    fh.write(chunk)


def _find_blend_file(directory: Path, preferred: str | None = None) -> Path | None:
    if preferred:
        candidate = (directory / preferred).resolve()
        if candidate.is_file() and str(candidate).startswith(str(directory.resolve())):
            return candidate
    blends = sorted(directory.rglob("*.blend"))
    return blends[0] if blends else None


async def _encode_mp4(
    frames_dir: Path,
    frame_start: int,
    fps: int,
    crf: int,
    output_mp4: Path,
    audio_path: Path | None,
) -> None:
    ext = "jpg" if any(frames_dir.glob("*.jpg")) else "png"
    input_pattern = str(frames_dir / f"frame_%06d.{ext}")
    cmd = [
        "ffmpeg",
        "-y",
        "-v",
        "error",
        "-framerate",
        str(fps),
        "-start_number",
        str(frame_start),
        "-i",
        input_pattern,
    ]
    if audio_path and audio_path.is_file():
        cmd += ["-i", str(audio_path)]

    if NVENC_AVAILABLE:
        cmd += ["-c:v", "h264_nvenc", "-preset", "p1", "-cq", str(crf), "-pix_fmt", "yuv420p"]
    else:
        cmd += ["-c:v", "libx264", "-preset", "veryfast", "-crf", str(crf), "-pix_fmt", "yuv420p"]

    if audio_path and audio_path.is_file():
        cmd += ["-c:a", "aac", "-b:a", "192k", "-shortest"]

    cmd += ["-movflags", "+faststart", str(output_mp4)]

    proc = await asyncio.create_subprocess_exec(
        *cmd,
        stdout=asyncio.subprocess.PIPE,
        stderr=asyncio.subprocess.PIPE,
    )
    _, stderr = await proc.communicate()
    if proc.returncode != 0:
        # Fallback to libx264 if NVENC driver rejects codec params
        if NVENC_AVAILABLE:
            fallback_cmd = [
                "ffmpeg",
                "-y",
                "-v",
                "error",
                "-framerate",
                str(fps),
                "-start_number",
                str(frame_start),
                "-i",
                input_pattern,
            ]
            if audio_path and audio_path.is_file():
                fallback_cmd += ["-i", str(audio_path), "-c:a", "aac", "-b:a", "192k", "-shortest"]
            fallback_cmd += [
                "-c:v",
                "libx264",
                "-preset",
                "fast",
                "-crf",
                str(crf),
                "-pix_fmt",
                "yuv420p",
                "-movflags",
                "+faststart",
                str(output_mp4),
            ]
            fb = await asyncio.create_subprocess_exec(
                *fallback_cmd,
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.PIPE,
            )
            _, fb_err = await fb.communicate()
            if fb.returncode == 0:
                return
            raise RuntimeError(f"ffmpeg encode failed: {fb_err.decode('utf-8', 'ignore')[:400]}")
        raise RuntimeError(f"ffmpeg encode failed: {stderr.decode('utf-8', 'ignore')[:400]}")


async def _execute_render(
    job: JobState,
    cfg: dict[str, object],
    work_dir: Path,
    blend_file: Path | None,
    script_file: Path | None,
    audio_url: str | None,
) -> None:
    async with render_semaphore:
        job.status = "rendering"
        job.started_at = time.monotonic()
        frames_dir = work_dir / "frames"
        output_format = str(cfg["output_format"])
        output_file = work_dir / (
            f"output.png" if output_format == "png" else f"output.mp4"
        )
        job.content_type = "image/png" if output_format == "png" else "video/mp4"

        frame_start = int(cfg["frame_start"])
        frame_end = int(cfg["frame_end"])
        total_frames = 1 if output_format == "png" else max(1, frame_end - frame_start + 1)
        num_workers = choose_parallel_workers(str(cfg["engine"]), output_format, total_frames)
        ranges = (
            [(frame_start, frame_start)]
            if output_format == "png"
            else split_frame_ranges(frame_start, frame_end, num_workers)
        )
        frames_dir.mkdir(parents=True, exist_ok=True)
        logger.info(
            "Render job %s starting: engine=%s frames=%d..%d (%d total) parallel_workers=%d (GPU=%s %dGB, CPUs=%d)",
            job.job_id,
            cfg["engine"],
            frame_start,
            frame_end,
            total_frames,
            len(ranges),
            GPU_NAME,
            GPU_VRAM_GB,
            CPU_COUNT,
        )

        worker_progress = [0] * len(ranges)
        active_procs: list[asyncio.subprocess.Process] = []
        tail_lines: list[str] = []

        async def _run_chunk(idx: int, chunk_start: int, chunk_end: int) -> None:
            hook_cfg = {
                **cfg,
                "frame_start": chunk_start,
                "frame_end": chunk_end,
                "frames_dir": str(frames_dir),
                "output_file": str(output_file),
            }
            cmd = [BLENDER_BIN, "-b"]
            if blend_file:
                cmd.append(str(blend_file))
            else:
                cmd.append("--factory-startup")
            cmd += ["--python-exit-code", "1"]
            if script_file:
                cmd += ["-P", str(script_file)]
            cmd += ["-P", str(HOOK_PATH)]

            env = os.environ.copy()
            env["FROST_RENDER_CONFIG_JSON"] = json.dumps(hook_cfg)

            proc = await asyncio.create_subprocess_exec(
                *cmd,
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.STDOUT,
                env=env,
            )
            active_procs.append(proc)
            assert proc.stdout is not None
            while True:
                line_bytes = await proc.stdout.readline()
                if not line_bytes:
                    break
                line = line_bytes.decode("utf-8", errors="ignore").rstrip()
                if line:
                    tail_lines.append(f"[w{idx}] {line}")
                    if len(tail_lines) > 60:
                        tail_lines.pop(0)

                m_backend = BACKEND_RE.search(line)
                if m_backend:
                    suffix = f" x{len(ranges)}" if len(ranges) > 1 else ""
                    job.gpu_name = f"{m_backend.group(1).strip()}{suffix}"

                m_prog = PROGRESS_RE.search(line)
                if m_prog:
                    worker_progress[idx] = int(m_prog.group(1))
                    done = sum(worker_progress)
                    job.current_frame = min(total_frames, done)
                    job.total_frames = total_frames
                    max_pct = 100 if output_format == "png" else 95
                    job.percent = min(max_pct, int((done / total_frames) * max_pct))
                    elapsed = time.monotonic() - (job.started_at or time.monotonic())
                    if done > 0 and done < total_frames:
                        job.eta_seconds = max(1, int((elapsed / done) * (total_frames - done)))
                    else:
                        job.eta_seconds = 0

            rc = await proc.wait()
            if rc != 0:
                excerpt = "\n".join(tail_lines[-14:])
                raise RuntimeError(f"Blender worker {idx} exited with code {rc}: {excerpt}")

        try:
            await asyncio.gather(
                *[_run_chunk(i, s, e) for i, (s, e) in enumerate(ranges)]
            )

            if output_format == "mp4":
                job.status = "encoding"
                job.percent = 96
                audio_path: Path | None = None
                if audio_url:
                    audio_path = work_dir / "audio_input.bin"
                    await _download_url_to_file(audio_url, audio_path)

                await _encode_mp4(
                    frames_dir=frames_dir,
                    frame_start=int(cfg["frame_start"]),
                    fps=int(cfg["fps"]),
                    crf=int(cfg["crf"]),
                    output_mp4=output_file,
                    audio_path=audio_path,
                )
                # Immediately delete raw PNG frames + audio to keep disk/memory tiny
                shutil.rmtree(frames_dir, ignore_errors=True)
                if audio_path and audio_path.exists():
                    audio_path.unlink(missing_ok=True)

            if not output_file.is_file():
                raise RuntimeError("Render completed but output file was not created")

            job.output_path = output_file
            job.output_bytes = output_file.stat().st_size
            job.status = "completed"
            job.percent = 100
            job.eta_seconds = 0
            job.finished_at = time.monotonic()
            job.duration_ms = int((job.finished_at - job.started_at) * 1000)
            logger.info(
                "Render job %s COMPLETED in %.2fs (%d bytes, %s)",
                job.job_id,
                job.duration_ms / 1000.0,
                job.output_bytes,
                job.gpu_name,
            )
        except Exception as exc:
            for p in active_procs:
                if p.returncode is None:
                    try:
                        p.kill()
                    except Exception:
                        pass
            job.status = "failed"
            job.error = str(exc)[:800]
            job.finished_at = time.monotonic()
            if job.started_at:
                job.duration_ms = int((job.finished_at - job.started_at) * 1000)
            shutil.rmtree(frames_dir, ignore_errors=True)
            logger.error("Render job %s FAILED: %s", job.job_id, job.error)
        finally:
            _cleanup_old_jobs()


@app.get("/health")
async def health():
    active = sum(1 for j in jobs.values() if j.status in ("queued", "rendering", "encoding"))
    return {
        "status": "ok" if Path(BLENDER_BIN).is_file() else "loading",
        "blender_version": BLENDER_VERSION,
        "device": GPU_NAME,
        "nvenc": NVENC_AVAILABLE,
        "active_jobs": active,
    }


@app.post("/v1/render/jobs")
async def create_job(
    payload: RenderJobPayload,
    authorization: str | None = Header(default=None),
):
    _check_auth(authorization)
    if not (payload.script or payload.script_url or payload.blend_url):
        raise HTTPException(
            status_code=400, detail="Provide script, script_url, or blend_url"
        )

    job_id = uuid.uuid4().hex[:12]
    work_dir = WORK_ROOT / job_id
    work_dir.mkdir(parents=True, exist_ok=True)

    blend_file: Path | None = None
    script_file: Path | None = None

    try:
        if payload.blend_url:
            is_zip = payload.blend_url.lower().split("?")[0].endswith(".zip")
            dl_path = work_dir / ("bundle.zip" if is_zip else "scene.blend")
            await _download_url_to_file(payload.blend_url, dl_path)
            if is_zip:
                extract_dir = work_dir / "bundle"
                with zipfile.ZipFile(dl_path, "r") as zf:
                    zf.extractall(extract_dir)
                dl_path.unlink(missing_ok=True)
                blend_file = _find_blend_file(extract_dir, payload.blend_entry_file)
                if not blend_file:
                    raise HTTPException(status_code=400, detail="No .blend found in zip")
            else:
                blend_file = dl_path

        if payload.script_url:
            script_file = work_dir / "scene.py"
            await _download_url_to_file(payload.script_url, script_file)
        elif payload.script:
            script_file = work_dir / "scene.py"
            script_file.write_text(payload.script, encoding="utf-8")
    except HTTPException:
        shutil.rmtree(work_dir, ignore_errors=True)
        raise
    except Exception as exc:
        shutil.rmtree(work_dir, ignore_errors=True)
        raise HTTPException(status_code=400, detail=f"Input fetch failed: {exc}") from exc

    total_frames = (
        1
        if payload.output_format == "png"
        else max(1, payload.frame_end - payload.frame_start + 1)
    )
    job = JobState(
        job_id=job_id,
        title=payload.title,
        output_format=payload.output_format,
        total_frames=total_frames,
        work_dir=work_dir,
    )
    jobs[job_id] = job

    cfg = payload.model_dump(exclude={"script", "script_url", "blend_url", "audio_url"})
    asyncio.create_task(
        _execute_render(job, cfg, work_dir, blend_file, script_file, payload.audio_url)
    )
    return {"job_id": job_id, "status": job.status, "gpu_name": GPU_NAME}


@app.post("/v1/render/upload")
async def upload_and_render(
    request: Request,
    filename: str = Query(default="scene.blend"),
    title: str = Query(default="Untitled Animation"),
    engine: str = Query(default="BLENDER_EEVEE"),
    preset: str = Query(default="2d"),
    output_format: str = Query(default="mp4"),
    width: int = Query(default=1920),
    height: int = Query(default=1080),
    fps: int = Query(default=24),
    frame_start: int = Query(default=1),
    frame_end: int = Query(default=120),
    samples: int = Query(default=16),
    adaptive_threshold: float = Query(default=0.025),
    max_bounces: int = Query(default=6),
    tile_size: int = Query(default=512),
    texture_limit: str = Query(default="2048"),
    low_memory: bool = Query(default=True),
    crf: int = Query(default=19),
    audio_url: str | None = Query(default=None),
    blend_entry_file: str | None = Query(default=None),
    authorization: str | None = Header(default=None),
):
    _check_auth(authorization)
    job_id = uuid.uuid4().hex[:12]
    work_dir = WORK_ROOT / job_id
    work_dir.mkdir(parents=True, exist_ok=True)

    safe_name = Path(filename).name or "scene.blend"
    upload_path = work_dir / safe_name

    try:
        # Constant-memory streaming upload directly to NVMe disk
        with upload_path.open("wb") as fh:
            async for chunk in request.stream():
                if chunk:
                    fh.write(chunk)

        blend_file: Path | None = None
        script_file: Path | None = None
        lower = safe_name.lower()
        if lower.endswith(".zip"):
            extract_dir = work_dir / "bundle"
            with zipfile.ZipFile(upload_path, "r") as zf:
                zf.extractall(extract_dir)
            upload_path.unlink(missing_ok=True)
            blend_file = _find_blend_file(extract_dir, blend_entry_file)
            if not blend_file:
                raise HTTPException(status_code=400, detail="No .blend found in uploaded zip")
        elif lower.endswith(".py"):
            script_file = upload_path
        else:
            blend_file = upload_path
    except HTTPException:
        shutil.rmtree(work_dir, ignore_errors=True)
        raise
    except Exception as exc:
        shutil.rmtree(work_dir, ignore_errors=True)
        raise HTTPException(status_code=400, detail=f"Upload handling failed: {exc}") from exc

    total_frames = 1 if output_format == "png" else max(1, frame_end - frame_start + 1)
    job = JobState(
        job_id=job_id,
        title=title,
        output_format=output_format,
        total_frames=total_frames,
        work_dir=work_dir,
    )
    jobs[job_id] = job

    cfg = {
        "title": title,
        "engine": engine,
        "preset": preset,
        "output_format": output_format,
        "width": width,
        "height": height,
        "fps": fps,
        "frame_start": frame_start,
        "frame_end": frame_end,
        "samples": samples,
        "adaptive_threshold": adaptive_threshold,
        "max_bounces": max_bounces,
        "tile_size": tile_size,
        "texture_limit": texture_limit,
        "low_memory": low_memory,
        "crf": crf,
    }
    asyncio.create_task(
        _execute_render(job, cfg, work_dir, blend_file, script_file, audio_url)
    )
    return {"job_id": job_id, "status": job.status, "gpu_name": GPU_NAME}


@app.get("/v1/render/jobs/{job_id}")
async def get_job(job_id: str, authorization: str | None = Header(default=None)):
    _check_auth(authorization)
    job = jobs.get(job_id)
    if not job:
        raise HTTPException(status_code=404, detail=f"Job {job_id} not found")
    return {
        "job_id": job.job_id,
        "status": job.status,
        "current_frame": job.current_frame,
        "total_frames": job.total_frames,
        "percent": job.percent,
        "eta_seconds": job.eta_seconds,
        "duration_ms": job.duration_ms,
        "output_bytes": job.output_bytes,
        "content_type": job.content_type,
        "gpu_name": job.gpu_name,
        "error": job.error,
    }


@app.get("/v1/render/jobs/{job_id}/download")
async def download_job(job_id: str, authorization: str | None = Header(default=None)):
    _check_auth(authorization)
    job = jobs.get(job_id)
    if not job or not job.output_path or not job.output_path.is_file():
        raise HTTPException(status_code=404, detail=f"Output for job {job_id} not ready")
    ext = "png" if job.output_format == "png" else "mp4"
    return FileResponse(
        path=str(job.output_path),
        media_type=job.content_type,
        filename=f"frost_render_{job_id}.{ext}",
    )


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(
        app,
        host=os.getenv("HOST", "0.0.0.0"),
        port=int(os.getenv("PORT", "8100")),
    )
