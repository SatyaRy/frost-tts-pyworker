#!/usr/bin/env python3
"""Ultra-fast, low-memory FastAPI GPU Blender 5.3.1 render worker.

Platform features for ANY custom user .py / .blend scene:
- Constant <2 MB RAM for streaming uploads and zero-copy FileResponse downloads.
- Persistent NVIDIA/OpenGL/CUDA shader disk cache (/workspace/.gl_cache).
- Adaptive multi-process parallel GPU rendering (1 / 2 / 4 workers based on frame count,
  engine, VRAM, and CPU cores) with automatic 1-worker OOM fallback retry.
- Sparse multi-frame Contact-Sheet PNG preview (`output_format == "contact-sheet"`).
- Instant job cancellation (`POST /v1/render/jobs/{id}/cancel`).
- Structured telemetry (`avg_fps`, `peak_vram_mb`, `workers_used`, `python_traceback`).
"""

from __future__ import annotations

import asyncio
import json
import logging
import math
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
MAX_RETAINED_JOBS = 6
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


def detect_gpu_count() -> int:
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=name", "--format=csv,noheader"],
            timeout=5,
            text=True,
        ).strip()
        lines = [ln for ln in out.splitlines() if ln.strip()]
        return max(1, len(lines))
    except Exception:
        return 1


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


def detect_sys_ram_gb() -> int:
    """Detect effective container/host system RAM in GB (respecting cgroup v2/v1 limits)."""
    candidates: list[int] = []
    for p in ("/sys/fs/cgroup/memory.max", "/sys/fs/cgroup/memory/memory.limit_in_bytes"):
        try:
            raw = Path(p).read_text(encoding="utf-8").strip()
            if raw.isdigit():
                val = int(raw)
                # Ignore "unlimited" sentinel values (> 16 TB)
                if 0 < val < 16 * 1024 * 1024 * 1024 * 1024:
                    candidates.append(max(1, val // (1024 * 1024 * 1024)))
        except Exception:
            pass
    try:
        for ln in Path("/proc/meminfo").read_text(encoding="utf-8").splitlines():
            if ln.startswith("MemTotal:"):
                kb = int(ln.split()[1])
                candidates.append(max(1, kb // (1024 * 1024)))
                break
    except Exception:
        pass
    return min(candidates) if candidates else 16


GPU_NAME = detect_gpu_name()
GPU_COUNT = detect_gpu_count()
GPU_VRAM_GB = detect_gpu_vram_gb()
SYS_RAM_GB = detect_sys_ram_gb()
CPU_COUNT = os.cpu_count() or 4
BLENDER_VERSION = detect_blender_version()
NVENC_AVAILABLE = has_nvenc()
SHM_ROOT = Path("/dev/shm/frost_blender_frames")
MIN_SHM_FREE_BYTES = 4 * 1024 * 1024 * 1024  # 4 GB minimum free RAM disk


def choose_frames_dir(work_dir: Path, job_id: str) -> Path:
    """Use /dev/shm RAM disk for intermediate frames when >=4 GB is free to avoid
    NVMe/overlayfs I/O contention across parallel Blender workers + FFmpeg."""
    if os.getenv("BLENDER_DISABLE_RAMDISK", "").lower() not in ("1", "true", "yes"):
        try:
            shm = Path("/dev/shm")
            if shm.is_dir() and os.access(shm, os.W_OK):
                free_bytes = shutil.disk_usage(shm).free
                if free_bytes >= MIN_SHM_FREE_BYTES:
                    d = SHM_ROOT / job_id
                    d.mkdir(parents=True, exist_ok=True)
                    return d
        except Exception:
            pass
    d = work_dir / "frames"
    d.mkdir(parents=True, exist_ok=True)
    return d


def has_ramdisk() -> bool:
    try:
        shm = Path("/dev/shm")
        return shm.is_dir() and os.access(shm, os.W_OK) and shutil.disk_usage(shm).free >= MIN_SHM_FREE_BYTES
    except Exception:
        return False


def choose_parallel_workers(engine: str, output_format: str, total_frames: int, preset: str = "2d") -> int:
    """Adaptive worker scaling tuned for 2.5–4+ FPS with zero VRAM thrashing:
    - 16 GB GPU (RTX 5080 / 5070 Ti): 3 EEVEE workers for >=180f chunks (2 for shorter clips), with automatic 3->2->1 OOM step-down!
    - 24 GB GPU (RTX 4090 / 3090): 3 EEVEE workers (2 for short clips <150f).
    - >=32 GB GPU (RTX 5090): 4 EEVEE workers for both 2.5D raytraced and flat 2D.
    - Scales linearly across multi-GPU hosts. Override anytime via BLENDER_PARALLEL_WORKERS."""
    if output_format in ("png", "contact-sheet") or total_frames < 60:
        if output_format == "mp4" and GPU_COUNT > 1 and total_frames >= GPU_COUNT * 4:
            return min(GPU_COUNT, total_frames)
        return 1
    override = os.getenv("BLENDER_PARALLEL_WORKERS", "").strip()
    if override.isdigit() and int(override) >= 1:
        return min(int(override), total_frames)

    eng = engine.strip().upper()
    by_cpu = max(1, CPU_COUNT // 2)
    if eng in ("BLENDER_EEVEE", "BLENDER_EEVEE_NEXT", "EEVEE"):
        is_25d = preset.strip().lower() in ("2.5d", "2.5d-shorts")
        if GPU_VRAM_GB >= 32:
            per_gpu = 4
        elif GPU_VRAM_GB >= 22:
            per_gpu = 3 if total_frames >= 150 else 2
        elif GPU_VRAM_GB >= 14:
            per_gpu = 3 if total_frames >= 180 else 2
        else:
            per_gpu = 1
        if total_frames < 150:
            per_gpu = min(per_gpu, 2)
        # Guard against container system RAM OOM (each 2.5D BlenderKit worker needs ~6.5-7 GB RAM)
        ram_per_worker_gb = 7 if is_25d else 4
        by_ram = max(1, SYS_RAM_GB // ram_per_worker_gb)
        cap = per_gpu * GPU_COUNT
        return min(cap, by_cpu, by_ram, total_frames)

    if GPU_COUNT > 1:
        per_gpu = 2 if (GPU_VRAM_GB >= 16 and total_frames >= 40 * GPU_COUNT) else 1
        return min(GPU_COUNT * per_gpu, by_cpu, total_frames)

    if GPU_VRAM_GB >= 16 and total_frames >= 40:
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


def extract_python_traceback(lines: list[str]) -> str | None:
    joined = "\n".join(lines)
    m = re.search(r"FROST_TRACEBACK_START\n(.*?)\nFROST_TRACEBACK_END", joined, re.DOTALL)
    if m:
        return m.group(1).strip()[:2000]
    tb_idx = None
    for i, line in enumerate(lines):
        if "Traceback (most recent call last):" in line:
            tb_idx = i
    if tb_idx is not None:
        return "\n".join(lines[tb_idx:])[-2000:]
    return None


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
    avg_fps: float | None = None
    peak_vram_mb: int | None = None
    workers_used: int = 1
    output_path: Path | None = None
    output_bytes: int | None = None
    content_type: str = "video/mp4"
    gpu_name: str = field(default_factory=lambda: GPU_NAME)
    error: str | None = None
    python_traceback: str | None = None
    work_dir: Path | None = None
    bundle_dir: Path | None = None
    fps: int = 24
    cancelled: bool = False
    active_procs: list[asyncio.subprocess.Process] = field(default_factory=list)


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
        if j.status in ("completed", "failed", "cancelled") and j.finished_at is not None
    ]
    finished.sort(key=lambda j: j.finished_at or 0.0, reverse=True)
    for stale in finished[MAX_RETAINED_JOBS:]:
        if stale.work_dir and stale.work_dir.exists():
            shutil.rmtree(stale.work_dir, ignore_errors=True)
        jobs.pop(stale.job_id, None)


def _kill_procs(procs: list[asyncio.subprocess.Process]) -> None:
    for p in procs:
        if p.returncode is None:
            try:
                p.kill()
            except Exception:
                pass


class AudioTrackSpec(BaseModel):
    url: str | None = None
    bundle_path: str | None = None
    role: str = "sfx"  # "voice" | "sfx" | "bgm"
    start_sec: float | None = Field(default=None, ge=0.0)
    start_frame: int | None = Field(default=None, ge=0)
    trim_start_sec: float | None = Field(default=None, ge=0.0)
    trim_end_sec: float | None = Field(default=None, gt=0.0)
    volume: float = Field(default=1.0, ge=0.0, le=4.0)
    fade_in_sec: float = Field(default=0.0, ge=0.0)
    fade_out_sec: float = Field(default=0.0, ge=0.0)
    loop: bool = False


class AudioMixOptions(BaseModel):
    duck_bgm: bool = False
    duck_threshold: float = Field(default=0.03, gt=0.0, le=1.0)
    duck_ratio: float = Field(default=6.0, ge=1.0, le=20.0)
    duck_attack_ms: float = Field(default=40.0, ge=1.0, le=2000.0)
    duck_release_ms: float = Field(default=350.0, ge=10.0, le=9000.0)
    normalize: bool = False
    audio_bitrate: str = "192k"
    duration_mode: str = "video"  # "video" | "shortest" | "longest"


class MixAudioPayload(BaseModel):
    audio_tracks: list[AudioTrackSpec] = Field(default_factory=list)
    audio_mix: AudioMixOptions = Field(default_factory=AudioMixOptions)
    subtitle_url: str | None = None
    subtitle_bundle_path: str | None = None
    burn_subtitles: bool = False
    output_put_url: str | None = None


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
    frames: list[int] | None = None
    samples: int = Field(default=8, ge=1, le=2048)
    adaptive_threshold: float = Field(default=0.025, ge=0.001, le=0.5)
    max_bounces: int = Field(default=6, ge=1, le=32)
    tile_size: int = Field(default=512, ge=64, le=2048)
    texture_limit: str = "2048"
    low_memory: bool = True
    crf: int = Field(default=19, ge=10, le=35)
    audio_url: str | None = None
    audio_tracks: list[AudioTrackSpec] | None = None
    audio_mix: AudioMixOptions | None = None
    subtitle_url: str | None = None
    subtitle_bundle_path: str | None = None
    burn_subtitles: bool = False
    blend_entry_file: str | None = None
    output_put_url: str | None = None


async def _download_url_to_file(url: str, dest: Path) -> None:
    async with httpx.AsyncClient(timeout=180.0, follow_redirects=True) as client:
        async with client.stream("GET", url) as resp:
            resp.raise_for_status()
            with dest.open("wb") as fh:
                async for chunk in resp.aiter_bytes(chunk_size=262144):
                    fh.write(chunk)


async def _upload_file_to_url(src: Path, url: str, content_type: str) -> None:
    async def _file_chunks():
        with src.open("rb") as fh:
            while True:
                chunk = fh.read(262144)
                if not chunk:
                    break
                yield chunk

    headers = {
        "Content-Type": content_type,
        "Content-Length": str(src.stat().st_size),
    }
    async with httpx.AsyncClient(timeout=300.0, follow_redirects=True) as client:
        resp = await client.put(url, content=_file_chunks(), headers=headers)
        resp.raise_for_status()


def _find_entry_file(
    directory: Path, preferred: str | None = None
) -> tuple[Path | None, Path | None]:
    """Returns (blend_file, script_file) from an extracted zip directory."""
    if preferred:
        candidate = (directory / preferred).resolve()
        if candidate.is_file() and str(candidate).startswith(str(directory.resolve())):
            if candidate.suffix.lower() == ".py":
                return None, candidate
            return candidate, None
    blends = sorted(directory.rglob("*.blend"))
    if blends:
        return blends[0], None
    scripts = sorted(directory.rglob("*.py"))
    if scripts:
        return None, scripts[0]
    return None, None


def _resolve_bundle_file(bundle_dir: Path | None, rel_path: str) -> Path:
    if not bundle_dir or not bundle_dir.is_dir():
        raise RuntimeError(f"bundle_path '{rel_path}' requires an uploaded .zip bundle")
    root = bundle_dir.resolve()
    candidate = (root / rel_path).resolve()
    if not str(candidate).startswith(str(root) + os.sep) and candidate != root:
        raise RuntimeError(f"Invalid bundle_path outside bundle root: '{rel_path}'")
    if not candidate.is_file():
        raise RuntimeError(f"Audio file not found in bundle: '{rel_path}'")
    return candidate


async def _probe_media_duration(path: Path) -> float | None:
    try:
        proc = await asyncio.create_subprocess_exec(
            "ffprobe",
            "-v",
            "error",
            "-show_entries",
            "format=duration",
            "-of",
            "default=noprint_wrappers=1:nokey=1",
            str(path),
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
        )
        stdout, _ = await proc.communicate()
        if proc.returncode == 0:
            val = float(stdout.decode("utf-8", "ignore").strip())
            if val > 0:
                return val
    except Exception:
        pass
    return None


async def _prepare_audio_tracks(
    tracks: list[AudioTrackSpec],
    work_dir: Path,
    bundle_dir: Path | None,
) -> tuple[list[tuple[Path, AudioTrackSpec]], list[Path]]:
    """Downloads URL tracks and resolves bundle_path tracks. Returns (resolved, temp_files)."""
    resolved: list[tuple[Path, AudioTrackSpec]] = []
    temp_files: list[Path] = []
    audio_dir = work_dir / f"audio_mix_{uuid.uuid4().hex[:8]}"
    audio_dir.mkdir(parents=True, exist_ok=True)
    temp_files.append(audio_dir)

    for idx, track in enumerate(tracks):
        if track.bundle_path:
            src_path = _resolve_bundle_file(bundle_dir, track.bundle_path)
            resolved.append((src_path, track))
        elif track.url:
            ext = Path(track.url.split("?")[0]).suffix or ".bin"
            dest = audio_dir / f"track_{idx:03d}{ext}"
            await _download_url_to_file(track.url, dest)
            resolved.append((dest, track))
        else:
            raise RuntimeError(f"Audio track #{idx} must specify either url or bundle_path")

    return resolved, temp_files


def _build_audio_filtergraph(
    resolved_tracks: list[tuple[Path, AudioTrackSpec]],
    mix: AudioMixOptions,
    fps: int,
    video_duration: float,
    input_start_index: int,
) -> tuple[list[str], str, str]:
    """Builds FFmpeg input args and filter_complex graph for multi-track mixing.
    Returns (input_args, filter_complex, output_label)."""
    input_args: list[str] = []
    filter_parts: list[str] = []
    voice_labels: list[str] = []
    bgm_labels: list[str] = []
    sfx_labels: list[str] = []

    for idx, (path, track) in enumerate(resolved_tracks):
        if track.loop:
            input_args += ["-stream_loop", "-1"]
        input_args += ["-i", str(path)]

        in_idx = input_start_index + idx
        chain: list[str] = ["aformat=sample_rates=48000:channel_layouts=stereo"]

        if track.trim_start_sec is not None or track.trim_end_sec is not None:
            trim_opts: list[str] = []
            if track.trim_start_sec is not None:
                trim_opts.append(f"start={track.trim_start_sec:.3f}")
            if track.trim_end_sec is not None:
                trim_opts.append(f"end={track.trim_end_sec:.3f}")
            chain.append(f"atrim={':'.join(trim_opts)}")
            chain.append("asetpts=PTS-STARTPTS")
        elif track.loop and video_duration > 0:
            chain.append(f"atrim=0:{video_duration:.3f}")
            chain.append("asetpts=PTS-STARTPTS")

        if abs(track.volume - 1.0) > 1e-4:
            chain.append(f"volume={track.volume:.4f}")

        if track.fade_in_sec > 0:
            chain.append(f"afade=t=in:st=0:d={track.fade_in_sec:.3f}")
        if track.fade_out_sec > 0:
            chain.append(f"areverse,afade=t=in:st=0:d={track.fade_out_sec:.3f},areverse")

        start_sec = (
            track.start_sec
            if track.start_sec is not None
            else (track.start_frame / max(1, fps) if track.start_frame is not None else 0.0)
        )
        delay_ms = int(round(max(0.0, start_sec) * 1000))
        if delay_ms > 0:
            chain.append(f"adelay={delay_ms}|{delay_ms}")

        lbl = f"t{idx}"
        filter_parts.append(f"[{in_idx}:a]{','.join(chain)}[{lbl}]")

        role = (track.role or "sfx").lower()
        if role == "voice":
            voice_labels.append(lbl)
        elif role == "bgm":
            bgm_labels.append(lbl)
        else:
            sfx_labels.append(lbl)

    def _sum_bus(labels: list[str], out_lbl: str) -> str:
        if len(labels) == 1:
            filter_parts.append(f"[{labels[0]}]anull[{out_lbl}]")
        else:
            joined = "".join(f"[{l}]" for l in labels)
            filter_parts.append(
                f"{joined}amix=inputs={len(labels)}:duration=longest:dropout_transition=0:normalize=0[{out_lbl}]"
            )
        return out_lbl

    if mix.duck_bgm and voice_labels and bgm_labels:
        _sum_bus(voice_labels, "voice_bus")
        filter_parts.append("[voice_bus]asplit=2[voice_out][voice_sc]")
        _sum_bus(bgm_labels, "bgm_bus")
        filter_parts.append(
            f"[bgm_bus][voice_sc]sidechaincompress="
            f"threshold={mix.duck_threshold:.4f}:ratio={mix.duck_ratio:.2f}:"
            f"attack={mix.duck_attack_ms:.1f}:release={mix.duck_release_ms:.1f}[bgm_ducked]"
        )
        final_inputs = ["voice_out", "bgm_ducked", *sfx_labels]
        _sum_bus(final_inputs, "mixed_raw")
    else:
        all_labels = [*voice_labels, *bgm_labels, *sfx_labels]
        _sum_bus(all_labels, "mixed_raw")

    master_chain: list[str] = []
    if mix.normalize:
        master_chain.append("loudnorm=I=-16:TP=-1.5:LRA=11")
    master_chain.append("alimiter=limit=0.98")
    if mix.duration_mode == "video" and video_duration > 0:
        master_chain.append(f"apad=whole_dur={video_duration:.3f}")
        master_chain.append(f"atrim=0:{video_duration:.3f}")

    filter_parts.append(f"[mixed_raw]{','.join(master_chain)}[aout]")
    return input_args, ";".join(filter_parts), "[aout]"


def _escape_ffmpeg_subtitle_path(path: Path) -> str:
    s = str(path.resolve())
    return s.replace("\\", "\\\\").replace(":", "\\:").replace("'", "\\'")


async def _prepare_subtitle_file(
    subtitle_url: str | None,
    subtitle_bundle_path: str | None,
    work_dir: Path,
    bundle_dir: Path | None,
) -> tuple[Path | None, Path | None]:
    if subtitle_bundle_path:
        return _resolve_bundle_file(bundle_dir, subtitle_bundle_path), None
    if subtitle_url:
        ext = Path(subtitle_url.split("?")[0]).suffix or ".srt"
        dest = work_dir / f"subtitles_{uuid.uuid4().hex[:8]}{ext}"
        await _download_url_to_file(subtitle_url, dest)
        return dest, dest
    return None, None


async def _mix_audio_onto_mp4(
    input_mp4: Path,
    output_mp4: Path,
    resolved_tracks: list[tuple[Path, AudioTrackSpec]],
    mix: AudioMixOptions,
    fps: int,
    fallback_duration: float,
    subtitle_path: Path | None = None,
    burn_subtitles: bool = False,
    crf: int = 19,
) -> None:
    video_duration = await _probe_media_duration(input_mp4) or fallback_duration
    has_audio_mix = len(resolved_tracks) > 0
    has_soft_sub = bool(subtitle_path and subtitle_path.is_file() and not burn_subtitles)
    has_burn_sub = bool(subtitle_path and subtitle_path.is_file() and burn_subtitles)

    def _build_cmd(use_nvenc: bool) -> list[str]:
        cmd = ["ffmpeg", "-y", "-v", "error", "-i", str(input_mp4)]
        next_idx = 1
        filter_complex: str | None = None
        audio_out_label: str | None = None

        if has_audio_mix:
            audio_inputs, filter_complex, audio_out_label = _build_audio_filtergraph(
                resolved_tracks=resolved_tracks,
                mix=mix,
                fps=fps,
                video_duration=video_duration,
                input_start_index=next_idx,
            )
            cmd += audio_inputs
            next_idx += len(resolved_tracks)

        sub_idx: int | None = None
        if has_soft_sub and subtitle_path:
            cmd += ["-i", str(subtitle_path)]
            sub_idx = next_idx
            next_idx += 1

        if filter_complex:
            cmd += ["-filter_complex", filter_complex]

        if has_burn_sub and subtitle_path:
            cmd += ["-vf", f"subtitles='{_escape_ffmpeg_subtitle_path(subtitle_path)}'"]

        cmd += ["-map", "0:v:0"]
        if audio_out_label:
            cmd += ["-map", audio_out_label]
        else:
            cmd += ["-map", "0:a?"]
        if sub_idx is not None:
            cmd += ["-map", f"{sub_idx}:0"]

        if has_burn_sub:
            if use_nvenc:
                cmd += [
                    "-c:v", "h264_nvenc", "-preset", "p4", "-rc", "vbr",
                    "-cq", str(crf), "-b:v", "0", "-spatial-aq", "1", "-pix_fmt", "yuv420p",
                ]
            else:
                cmd += ["-c:v", "libx264", "-preset", "veryfast", "-crf", str(crf), "-pix_fmt", "yuv420p"]
        else:
            cmd += ["-c:v", "copy"]

        if has_audio_mix:
            cmd += ["-c:a", "aac", "-b:a", mix.audio_bitrate]
            if mix.duration_mode == "shortest":
                cmd += ["-shortest"]
        else:
            cmd += ["-c:a", "copy"]

        if sub_idx is not None:
            cmd += ["-c:s", "mov_text"]

        cmd += ["-movflags", "+faststart", str(output_mp4)]
        return cmd

    cmd = _build_cmd(NVENC_AVAILABLE)
    proc = await asyncio.create_subprocess_exec(
        *cmd,
        stdout=asyncio.subprocess.PIPE,
        stderr=asyncio.subprocess.PIPE,
    )
    _, stderr = await proc.communicate()
    if proc.returncode != 0:
        if has_burn_sub and NVENC_AVAILABLE:
            fb_cmd = _build_cmd(False)
            fb = await asyncio.create_subprocess_exec(
                *fb_cmd,
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.PIPE,
            )
            _, fb_err = await fb.communicate()
            if fb.returncode == 0:
                return
            raise RuntimeError(f"ffmpeg audio/subtitle mix failed: {fb_err.decode('utf-8', 'ignore')[:500]}")
        raise RuntimeError(f"ffmpeg audio/subtitle mix failed: {stderr.decode('utf-8', 'ignore')[:500]}")


async def _stitch_contact_sheet(frames_dir: Path, count: int, output_png: Path) -> None:
    cols = min(3, max(1, count))
    rows = max(1, math.ceil(count / cols))
    input_pattern = str(frames_dir / "sheet_%04d.jpg")
    vf = f"scale=640:-2,tile={cols}x{rows}:padding=8:margin=8:color=0x111520"
    cmd = [
        "ffmpeg",
        "-y",
        "-v",
        "error",
        "-i",
        input_pattern,
        "-vf",
        vf,
        "-frames:v",
        "1",
        str(output_png),
    ]
    proc = await asyncio.create_subprocess_exec(
        *cmd,
        stdout=asyncio.subprocess.PIPE,
        stderr=asyncio.subprocess.PIPE,
    )
    _, stderr = await proc.communicate()
    if proc.returncode != 0:
        raise RuntimeError(f"Contact sheet stitch failed: {stderr.decode('utf-8', 'ignore')[:400]}")


async def _encode_mp4(
    frames_dir: Path,
    frame_start: int,
    fps: int,
    crf: int,
    output_mp4: Path,
    audio_path: Path | None = None,
    resolved_tracks: list[tuple[Path, AudioTrackSpec]] | None = None,
    audio_mix: AudioMixOptions | None = None,
    total_frames: int = 1,
    subtitle_path: Path | None = None,
    burn_subtitles: bool = False,
) -> None:
    ext = "jpg" if any(frames_dir.glob("*.jpg")) else "png"
    input_pattern = str(frames_dir / f"frame_%06d.{ext}")
    mix = audio_mix or AudioMixOptions()
    video_duration = total_frames / max(1, fps)
    has_soft_sub = bool(subtitle_path and subtitle_path.is_file() and not burn_subtitles)
    has_burn_sub = bool(subtitle_path and subtitle_path.is_file() and burn_subtitles)

    def _build_cmd(use_nvenc: bool) -> list[str]:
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
        next_idx = 1
        filter_complex: str | None = None
        audio_map: str | None = None

        if resolved_tracks:
            audio_inputs, filter_complex, audio_out_label = _build_audio_filtergraph(
                resolved_tracks=resolved_tracks,
                mix=mix,
                fps=fps,
                video_duration=video_duration,
                input_start_index=next_idx,
            )
            cmd += audio_inputs
            next_idx += len(resolved_tracks)
            audio_map = audio_out_label
        elif audio_path and audio_path.is_file():
            cmd += ["-i", str(audio_path)]
            audio_map = f"{next_idx}:a:0"
            next_idx += 1

        sub_idx: int | None = None
        if has_soft_sub and subtitle_path:
            cmd += ["-i", str(subtitle_path)]
            sub_idx = next_idx
            next_idx += 1

        if filter_complex:
            cmd += ["-filter_complex", filter_complex]

        if has_burn_sub and subtitle_path:
            cmd += ["-vf", f"subtitles='{_escape_ffmpeg_subtitle_path(subtitle_path)}'"]

        cmd += ["-map", "0:v:0"]
        if audio_map:
            cmd += ["-map", audio_map]
        if sub_idx is not None:
            cmd += ["-map", f"{sub_idx}:0"]

        if use_nvenc:
            cmd += [
                "-c:v", "h264_nvenc", "-preset", "p4", "-rc", "vbr",
                "-cq", str(crf), "-b:v", "0", "-spatial-aq", "1", "-pix_fmt", "yuv420p",
            ]
        else:
            cmd += ["-c:v", "libx264", "-preset", "veryfast", "-crf", str(crf), "-pix_fmt", "yuv420p"]

        if resolved_tracks:
            cmd += ["-c:a", "aac", "-b:a", mix.audio_bitrate]
            if mix.duration_mode == "shortest":
                cmd += ["-shortest"]
        elif audio_path and audio_path.is_file():
            cmd += ["-c:a", "aac", "-b:a", mix.audio_bitrate, "-shortest"]

        if sub_idx is not None:
            cmd += ["-c:s", "mov_text"]

        cmd += ["-movflags", "+faststart", str(output_mp4)]
        return cmd

    cmd = _build_cmd(NVENC_AVAILABLE)
    proc = await asyncio.create_subprocess_exec(
        *cmd,
        stdout=asyncio.subprocess.PIPE,
        stderr=asyncio.subprocess.PIPE,
    )
    _, stderr = await proc.communicate()
    if proc.returncode != 0:
        if NVENC_AVAILABLE:
            fallback_cmd = _build_cmd(False)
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


async def _prepare_scene_blend(
    job: JobState,
    cfg: dict[str, object],
    work_dir: Path,
    frames_dir: Path,
    blend_file: Path | None,
    script_file: Path,
    bundle_dir: Path | None,
) -> tuple[Path, list[str], float]:
    """Execute user `scene.py` ONCE in a single Blender process and save an uncompressed
    `.blend` on fast NVMe (`work_dir`, NOT `/dev/shm` so we never pin GBs of container RAM!),
    eliminating N× redundant scene construction and parallel BlenderKit cache races."""
    t0 = time.monotonic()
    prepared_path = work_dir / "_prepared_scene.blend"
    hook_cfg = {
        **cfg,
        "frames_dir": str(frames_dir),
        "save_prepared_blend": str(prepared_path),
        "bundle_dir": str(bundle_dir) if bundle_dir else None,
    }
    cmd = [BLENDER_BIN, "-b"]
    if blend_file:
        cmd.append(str(blend_file))
    else:
        cmd.append("--factory-startup")
    cmd += ["--python-exit-code", "1", "-P", str(script_file), "-P", str(HOOK_PATH)]

    env = os.environ.copy()
    env["FROST_RENDER_CONFIG_JSON"] = json.dumps(hook_cfg)
    if GPU_COUNT > 1:
        env["CUDA_VISIBLE_DEVICES"] = "0"
        env["__EGL_DEVICE_ID"] = "0"

    tail_lines: list[str] = []
    proc = await asyncio.create_subprocess_exec(
        *cmd,
        stdout=asyncio.subprocess.PIPE,
        stderr=asyncio.subprocess.STDOUT,
        env=env,
    )
    job.active_procs = [proc]
    assert proc.stdout is not None
    while True:
        line_bytes = await proc.stdout.readline()
        if not line_bytes:
            break
        line = line_bytes.decode("utf-8", errors="ignore").rstrip()
        if line:
            tail_lines.append(line)
            if len(tail_lines) > 120:
                tail_lines.pop(0)
        m_backend = BACKEND_RE.search(line)
        if m_backend:
            job.gpu_name = m_backend.group(1).strip()

    rc = await proc.wait()
    job.active_procs = []
    if rc != 0 and not job.cancelled:
        raise RuntimeError(f"Blender scene build exited with code {rc}")
    if not prepared_path.is_file():
        raise RuntimeError("Build-once scene pass finished without creating prepared .blend")
    build_s = time.monotonic() - t0
    logger.info(
        "Render job %s built scene ONCE -> %s (%.1f MB) in %.2fs",
        job.job_id,
        prepared_path.name,
        prepared_path.stat().st_size / (1024 * 1024),
        build_s,
    )
    return prepared_path, tail_lines, build_s


async def _run_blender_pass(
    job: JobState,
    cfg: dict[str, object],
    ranges: list[tuple[int, int]],
    frames_dir: Path,
    output_file: Path,
    blend_file: Path | None,
    script_file: Path | None,
    total_frames: int,
    output_format: str,
    bundle_dir: Path | None = None,
    rebind_subtitles: bool = False,
    shared_tail: list[str] | None = None,
) -> tuple[list[str], int | None]:
    worker_progress = [0] * len(ranges)
    tail_lines: list[str] = shared_tail if shared_tail is not None else []
    tail_lines.clear()
    job.active_procs = []
    job.workers_used = len(ranges)
    first_error_code: int | None = None
    render_start = time.monotonic()

    async def _run_chunk(idx: int, chunk_start: int, chunk_end: int) -> None:
        nonlocal first_error_code
        hook_cfg = {
            **cfg,
            "frame_start": chunk_start,
            "frame_end": chunk_end,
            "frames_dir": str(frames_dir),
            "output_file": str(output_file),
            "bundle_dir": str(bundle_dir) if bundle_dir else None,
            "rebind_subtitles": rebind_subtitles,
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
        if GPU_COUNT > 1:
            gpu_idx = str(idx % GPU_COUNT)
            env["CUDA_VISIBLE_DEVICES"] = gpu_idx
            env["__EGL_DEVICE_ID"] = gpu_idx

        proc = await asyncio.create_subprocess_exec(
            *cmd,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.STDOUT,
            env=env,
        )
        job.active_procs.append(proc)
        assert proc.stdout is not None
        while True:
            line_bytes = await proc.stdout.readline()
            if not line_bytes:
                break
            line = line_bytes.decode("utf-8", errors="ignore").rstrip()
            if line:
                tail_lines.append(line)
                if len(tail_lines) > 120:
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
                elapsed = time.monotonic() - render_start
                if done > 0 and elapsed > 0:
                    job.avg_fps = round(done / elapsed, 2)
                if done > 0 and done < total_frames:
                    job.eta_seconds = max(1, int((elapsed / done) * (total_frames - done)))
                else:
                    job.eta_seconds = 0

        rc = await proc.wait()
        if rc != 0 and not job.cancelled:
            if first_error_code is None:
                first_error_code = rc
            _kill_procs(job.active_procs)
            raise RuntimeError(f"Blender worker {idx} exited with code {rc}")

    # Background VRAM telemetry sampler (1s cadence)
    stop_vram = asyncio.Event()

    async def _sample_vram() -> None:
        while not stop_vram.is_set():
            used = await asyncio.to_thread(sample_vram_used_mb)
            if used is not None:
                job.peak_vram_mb = max(job.peak_vram_mb or 0, used)
            try:
                await asyncio.wait_for(stop_vram.wait(), timeout=1.5)
            except asyncio.TimeoutError:
                pass

    vram_task = asyncio.create_task(_sample_vram())
    try:
        await asyncio.gather(*[_run_chunk(i, s, e) for i, (s, e) in enumerate(ranges)])
    finally:
        stop_vram.set()
        await vram_task
        job.active_procs = []

    return tail_lines, first_error_code


async def _execute_render(
    job: JobState,
    cfg: dict[str, object],
    work_dir: Path,
    blend_file: Path | None,
    script_file: Path | None,
    audio_url: str | None,
    output_put_url: str | None = None,
    audio_tracks: list[AudioTrackSpec] | None = None,
    audio_mix: AudioMixOptions | None = None,
    bundle_dir: Path | None = None,
    subtitle_url: str | None = None,
    subtitle_bundle_path: str | None = None,
    burn_subtitles: bool = False,
) -> None:
    async with render_semaphore:
        if job.cancelled:
            job.status = "cancelled"
            job.finished_at = time.monotonic()
            return

        job.status = "rendering"
        job.started_at = time.monotonic()
        frames_dir = choose_frames_dir(work_dir, job.job_id)
        output_format = str(cfg["output_format"]).lower()
        is_png_out = output_format in ("png", "contact-sheet")
        output_file = work_dir / ("output.png" if is_png_out else "output.mp4")
        job.content_type = "image/png" if is_png_out else "video/mp4"

        frame_start = int(cfg["frame_start"])
        frame_end = int(cfg["frame_end"])
        sparse_frames = cfg.get("frames")
        if output_format == "contact-sheet" and isinstance(sparse_frames, list) and len(sparse_frames) > 0:
            total_frames = len(sparse_frames)
            ranges = [(int(sparse_frames[0]), int(sparse_frames[-1]))]
        elif output_format == "png":
            total_frames = 1
            ranges = [(frame_start, frame_start)]
        else:
            total_frames = max(1, frame_end - frame_start + 1)
            num_workers = choose_parallel_workers(
                str(cfg["engine"]), output_format, total_frames, str(cfg.get("preset", "2d"))
            )
            ranges = split_frame_ranges(frame_start, frame_end, num_workers)

        job.total_frames = total_frames
        logger.info(
            "Render job %s starting: format=%s engine=%s preset=%s total_frames=%d workers=%d (GPU=%s %dGB VRAM, %dGB RAM)",
            job.job_id,
            output_format,
            cfg["engine"],
            cfg.get("preset", "2d"),
            total_frames,
            len(ranges),
            GPU_NAME,
            GPU_VRAM_GB,
            SYS_RAM_GB,
        )

        tail_lines: list[str] = []
        build_s = 0.0
        prepared_blend: Path | None = None
        try:
            # Build-Once-Then-Fork: when rendering a Python scene.py across multiple parallel workers,
            # execute scene.py ONCE and fork all workers directly from the NVMe `.blend`!
            active_blend = blend_file
            active_script = script_file
            rebind_subs = False
            if script_file is not None and len(ranges) > 1 and os.getenv("BLENDER_DISABLE_BUILD_ONCE", "") != "1":
                prepared_blend, tail_lines, build_s = await _prepare_scene_blend(
                    job, cfg, work_dir, frames_dir, blend_file, script_file, bundle_dir
                )
                active_blend = prepared_blend
                active_script = None
                rebind_subs = True

            t_render0 = time.monotonic()
            # Graceful OOM worker step-down (e.g. 4->2->1 or 3->2->1) reusing NVMe prepared_blend!
            attempt_counts: list[int] = [len(ranges)]
            if len(ranges) > 2:
                attempt_counts.append(2)
            if len(ranges) > 1:
                attempt_counts.append(1)

            for attempt_idx, w_count in enumerate(attempt_counts):
                cur_ranges = ranges if attempt_idx == 0 else split_frame_ranges(frame_start, frame_end, w_count)
                if attempt_idx > 0:
                    for p_img in frames_dir.glob("frame_*"):
                        p_img.unlink(missing_ok=True)
                    # If stepping all the way down to 1 worker after OOM, move frames off /dev/shm too
                    if w_count == 1 and str(frames_dir).startswith(str(SHM_ROOT)):
                        shutil.rmtree(frames_dir, ignore_errors=True)
                        frames_dir = work_dir / "frames"
                        frames_dir.mkdir(parents=True, exist_ok=True)
                    job.current_frame = 0
                    job.percent = 0
                try:
                    tail_lines, _ = await _run_blender_pass(
                        job,
                        cfg,
                        cur_ranges,
                        frames_dir,
                        output_file,
                        active_blend,
                        active_script,
                        total_frames,
                        output_format,
                        bundle_dir=bundle_dir,
                        rebind_subtitles=rebind_subs,
                        shared_tail=tail_lines,
                    )
                    ranges = cur_ranges
                    break
                except Exception as pass_exc:
                    if job.cancelled:
                        raise
                    joined_tail = "\n".join(tail_lines).lower()
                    is_oom = (
                        attempt_idx + 1 < len(attempt_counts)
                        and (
                            "out of memory" in joined_tail
                            or "code -9" in str(pass_exc)
                            or "killed" in joined_tail
                        )
                    )
                    if is_oom:
                        next_w = attempt_counts[attempt_idx + 1]
                        logger.warning(
                            "Render job %s hit OOM with %d workers; stepping down cleanly to %d worker(s)...",
                            job.job_id,
                            w_count,
                            next_w,
                        )
                        continue
                    raise
            render_s = time.monotonic() - t_render0
            if prepared_blend and prepared_blend.exists():
                prepared_blend.unlink(missing_ok=True)

            if job.cancelled:
                job.status = "cancelled"
                job.finished_at = time.monotonic()
                shutil.rmtree(frames_dir, ignore_errors=True)
                return

            if output_format == "contact-sheet":
                job.status = "encoding"
                job.percent = 96
                await _stitch_contact_sheet(frames_dir, total_frames, output_file)
                shutil.rmtree(frames_dir, ignore_errors=True)
            elif output_format == "mp4":
                job.status = "encoding"
                job.percent = 96
                audio_path: Path | None = None
                resolved_tracks: list[tuple[Path, AudioTrackSpec]] | None = None
                temp_audio_dirs: list[Path] = []
                subtitle_path: Path | None = None
                temp_sub_file: Path | None = None
                try:
                    if audio_tracks:
                        resolved_tracks, temp_audio_dirs = await _prepare_audio_tracks(
                            tracks=audio_tracks,
                            work_dir=work_dir,
                            bundle_dir=bundle_dir,
                        )
                    elif audio_url:
                        audio_path = work_dir / "audio_input.bin"
                        await _download_url_to_file(audio_url, audio_path)

                    subtitle_path, temp_sub_file = await _prepare_subtitle_file(
                        subtitle_url=subtitle_url,
                        subtitle_bundle_path=subtitle_bundle_path,
                        work_dir=work_dir,
                        bundle_dir=bundle_dir,
                    )

                    await _encode_mp4(
                        frames_dir=frames_dir,
                        frame_start=frame_start,
                        fps=int(cfg["fps"]),
                        crf=int(cfg["crf"]),
                        output_mp4=output_file,
                        audio_path=audio_path,
                        resolved_tracks=resolved_tracks,
                        audio_mix=audio_mix,
                        total_frames=total_frames,
                        subtitle_path=subtitle_path,
                        burn_subtitles=burn_subtitles,
                    )
                finally:
                    shutil.rmtree(frames_dir, ignore_errors=True)
                    if audio_path and audio_path.exists():
                        audio_path.unlink(missing_ok=True)
                    if temp_sub_file and temp_sub_file.exists():
                        temp_sub_file.unlink(missing_ok=True)
                    for tmp_dir in temp_audio_dirs:
                        shutil.rmtree(tmp_dir, ignore_errors=True)

            if not output_file.is_file():
                raise RuntimeError("Render completed but output file was not created")

            if output_put_url:
                logger.info(
                    "Render job %s uploading output (%d bytes) directly to presigned URL...",
                    job.job_id,
                    output_file.stat().st_size,
                )
                await _upload_file_to_url(output_file, output_put_url, job.content_type)

            job.output_path = output_file
            job.output_bytes = output_file.stat().st_size
            job.status = "completed"
            job.percent = 100
            job.eta_seconds = 0
            job.finished_at = time.monotonic()
            job.duration_ms = int((job.finished_at - job.started_at) * 1000)
            elapsed_s = max(0.01, job.finished_at - job.started_at)
            encode_s = max(0.0, elapsed_s - build_s - render_s)
            pure_render_fps = round(total_frames / max(0.01, render_s), 2)
            job.avg_fps = round(total_frames / elapsed_s, 2)
            logger.info(
                "Render job %s COMPLETED in %.2fs [build=%.1fs render=%.1fs(%.1ffps) encode=%.1fs] (overall=%.2f fps, peak_vram=%sMB, %d bytes, %s)",
                job.job_id,
                elapsed_s,
                build_s,
                render_s,
                pure_render_fps,
                encode_s,
                job.avg_fps,
                job.peak_vram_mb,
                job.output_bytes,
                job.gpu_name,
            )
        except Exception as exc:
            _kill_procs(job.active_procs)
            if job.cancelled:
                job.status = "cancelled"
                job.error = "Cancelled by user"
            else:
                job.status = "failed"
                job.python_traceback = extract_python_traceback(tail_lines)
                excerpt = "\n".join(tail_lines[-10:])
                job.error = f"{exc}: {excerpt}"[:1000]
            job.finished_at = time.monotonic()
            if job.started_at:
                job.duration_ms = int((job.finished_at - job.started_at) * 1000)
            shutil.rmtree(frames_dir, ignore_errors=True)
            logger.error("Render job %s ended (%s): %s", job.job_id, job.status, job.error)
        finally:
            shutil.rmtree(frames_dir, ignore_errors=True)
            _cleanup_old_jobs()


@app.get("/health")
async def health():
    active = sum(1 for j in jobs.values() if j.status in ("queued", "rendering", "encoding"))
    return {
        "status": "ok" if Path(BLENDER_BIN).is_file() else "loading",
        "blender_version": BLENDER_VERSION,
        "device": GPU_NAME,
        "gpu_count": GPU_COUNT,
        "vram_gb": GPU_VRAM_GB,
        "cpu_count": CPU_COUNT,
        "ramdisk_frames": has_ramdisk(),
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
    bundle_dir: Path | None = None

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
                bundle_dir = extract_dir
                blend_file, script_file = _find_entry_file(extract_dir, payload.blend_entry_file)
                if not blend_file and not script_file:
                    raise HTTPException(status_code=400, detail="No .blend or .py found in zip")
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

    if payload.output_format == "contact-sheet" and payload.frames:
        total_frames = len(payload.frames)
    elif payload.output_format == "png":
        total_frames = 1
    else:
        total_frames = max(1, payload.frame_end - payload.frame_start + 1)

    job = JobState(
        job_id=job_id,
        title=payload.title,
        output_format=payload.output_format,
        total_frames=total_frames,
        work_dir=work_dir,
        bundle_dir=bundle_dir,
        fps=payload.fps,
    )
    jobs[job_id] = job

    cfg = payload.model_dump(
        exclude={
            "script",
            "script_url",
            "blend_url",
            "audio_url",
            "audio_tracks",
            "audio_mix",
            "subtitle_url",
            "subtitle_bundle_path",
            "burn_subtitles",
            "output_put_url",
        }
    )
    asyncio.create_task(
        _execute_render(
            job,
            cfg,
            work_dir,
            blend_file,
            script_file,
            payload.audio_url,
            payload.output_put_url,
            payload.audio_tracks,
            payload.audio_mix,
            bundle_dir,
            payload.subtitle_url,
            payload.subtitle_bundle_path,
            payload.burn_subtitles,
        )
    )
    return {"job_id": job_id, "status": job.status, "gpu_name": GPU_NAME}


def _parse_audio_query_params(
    audio_tracks_json: str | None,
    audio_mix_json: str | None,
) -> tuple[list[AudioTrackSpec] | None, AudioMixOptions | None]:
    parsed_tracks: list[AudioTrackSpec] | None = None
    parsed_mix: AudioMixOptions | None = None
    if audio_tracks_json:
        try:
            raw = json.loads(audio_tracks_json)
            if not isinstance(raw, list):
                raise ValueError("audio_tracks must be a JSON array")
            parsed_tracks = [AudioTrackSpec.model_validate(item) for item in raw]
        except Exception as exc:
            raise HTTPException(status_code=400, detail=f"Invalid audio_tracks JSON: {exc}") from exc
    if audio_mix_json:
        try:
            raw_mix = json.loads(audio_mix_json)
            parsed_mix = AudioMixOptions.model_validate(raw_mix)
        except Exception as exc:
            raise HTTPException(status_code=400, detail=f"Invalid audio_mix JSON: {exc}") from exc
    return parsed_tracks, parsed_mix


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
    frames: str | None = Query(default=None),
    samples: int = Query(default=8),
    adaptive_threshold: float = Query(default=0.025),
    max_bounces: int = Query(default=6),
    tile_size: int = Query(default=512),
    texture_limit: str = Query(default="2048"),
    low_memory: bool = Query(default=True),
    crf: int = Query(default=19),
    audio_url: str | None = Query(default=None),
    audio_tracks: str | None = Query(default=None),
    audio_mix: str | None = Query(default=None),
    subtitle_url: str | None = Query(default=None),
    subtitle_bundle_path: str | None = Query(default=None),
    burn_subtitles: bool = Query(default=False),
    blend_entry_file: str | None = Query(default=None),
    output_put_url: str | None = Query(default=None),
    authorization: str | None = Header(default=None),
):
    _check_auth(authorization)
    parsed_tracks, parsed_mix = _parse_audio_query_params(audio_tracks, audio_mix)

    job_id = uuid.uuid4().hex[:12]
    work_dir = WORK_ROOT / job_id
    work_dir.mkdir(parents=True, exist_ok=True)

    safe_name = Path(filename).name or "scene.blend"
    upload_path = work_dir / safe_name

    try:
        with upload_path.open("wb") as fh:
            async for chunk in request.stream():
                if chunk:
                    fh.write(chunk)

        blend_file: Path | None = None
        script_file: Path | None = None
        bundle_dir: Path | None = None
        lower = safe_name.lower()
        if lower.endswith(".zip"):
            extract_dir = work_dir / "bundle"
            with zipfile.ZipFile(upload_path, "r") as zf:
                zf.extractall(extract_dir)
            upload_path.unlink(missing_ok=True)
            bundle_dir = extract_dir
            blend_file, script_file = _find_entry_file(extract_dir, blend_entry_file)
            if not blend_file and not script_file:
                raise HTTPException(
                    status_code=400, detail="No .blend or .py found in uploaded zip"
                )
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

    parsed_frames: list[int] | None = None
    if frames:
        parsed_frames = [int(x.strip()) for x in frames.split(",") if x.strip().isdigit()]

    if output_format == "contact-sheet" and parsed_frames:
        total_frames = len(parsed_frames)
    elif output_format == "png":
        total_frames = 1
    else:
        total_frames = max(1, frame_end - frame_start + 1)

    job = JobState(
        job_id=job_id,
        title=title,
        output_format=output_format,
        total_frames=total_frames,
        work_dir=work_dir,
        bundle_dir=bundle_dir,
        fps=fps,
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
        "frames": parsed_frames,
        "samples": samples,
        "adaptive_threshold": adaptive_threshold,
        "max_bounces": max_bounces,
        "tile_size": tile_size,
        "texture_limit": texture_limit,
        "low_memory": low_memory,
        "crf": crf,
    }
    asyncio.create_task(
        _execute_render(
            job,
            cfg,
            work_dir,
            blend_file,
            script_file,
            audio_url,
            output_put_url,
            parsed_tracks,
            parsed_mix,
            bundle_dir,
            subtitle_url,
            subtitle_bundle_path,
            burn_subtitles,
        )
    )
    return {"job_id": job_id, "status": job.status, "gpu_name": GPU_NAME}


async def _run_post_mix(
    job: JobState,
    tracks: list[AudioTrackSpec],
    mix: AudioMixOptions,
    bundle_dir: Path | None,
    output_put_url: str | None,
    subtitle_url: str | None = None,
    subtitle_bundle_path: str | None = None,
    burn_subtitles: bool = False,
) -> dict[str, object]:
    if not tracks and not subtitle_url and not subtitle_bundle_path:
        raise HTTPException(
            status_code=400,
            detail="Provide at least one audio track or subtitle file to mix",
        )
    if job.status != "completed" or not job.output_path or not job.output_path.is_file():
        raise HTTPException(
            status_code=409,
            detail=f"Job {job.job_id} must be completed with an MP4 output before mixing (status={job.status})",
        )
    if job.output_format != "mp4":
        raise HTTPException(
            status_code=400,
            detail=f"Audio mixing is only supported on mp4 render jobs (got {job.output_format})",
        )
    if not job.work_dir:
        raise HTTPException(status_code=500, detail="Job working directory unavailable")

    started = time.monotonic()
    temp_dirs: list[Path] = []
    temp_sub_file: Path | None = None
    mixed_tmp = job.work_dir / f"output_mixed_{uuid.uuid4().hex[:8]}.mp4"
    try:
        resolved_tracks: list[tuple[Path, AudioTrackSpec]] = []
        if tracks:
            resolved_tracks, temp_dirs = await _prepare_audio_tracks(
                tracks=tracks,
                work_dir=job.work_dir,
                bundle_dir=bundle_dir or job.bundle_dir,
            )
        subtitle_path, temp_sub_file = await _prepare_subtitle_file(
            subtitle_url=subtitle_url,
            subtitle_bundle_path=subtitle_bundle_path,
            work_dir=job.work_dir,
            bundle_dir=bundle_dir or job.bundle_dir,
        )
        fallback_dur = job.total_frames / max(1, job.fps)
        await _mix_audio_onto_mp4(
            input_mp4=job.output_path,
            output_mp4=mixed_tmp,
            resolved_tracks=resolved_tracks,
            mix=mix,
            fps=job.fps,
            fallback_duration=fallback_dur,
            subtitle_path=subtitle_path,
            burn_subtitles=burn_subtitles,
        )
        mixed_tmp.replace(job.output_path)
        job.output_bytes = job.output_path.stat().st_size
        if output_put_url:
            await _upload_file_to_url(job.output_path, output_put_url, job.content_type)
        mix_ms = int((time.monotonic() - started) * 1000)
        logger.info(
            "Post-render audio/subtitle mix for job %s completed in %dms (%d tracks, sub=%s, %d bytes)",
            job.job_id,
            mix_ms,
            len(tracks),
            bool(subtitle_path),
            job.output_bytes,
        )
        return {
            "job_id": job.job_id,
            "status": job.status,
            "tracks_mixed": len(tracks),
            "output_bytes": job.output_bytes,
            "mix_duration_ms": mix_ms,
        }
    except HTTPException:
        raise
    except Exception as exc:
        if mixed_tmp.exists():
            mixed_tmp.unlink(missing_ok=True)
        raise HTTPException(status_code=500, detail=f"Audio mix failed: {exc}") from exc
    finally:
        if temp_sub_file and temp_sub_file.exists():
            temp_sub_file.unlink(missing_ok=True)
        for tmp_dir in temp_dirs:
            shutil.rmtree(tmp_dir, ignore_errors=True)


@app.post("/v1/render/jobs/{job_id}/mix")
async def mix_job_audio(
    job_id: str,
    payload: MixAudioPayload,
    authorization: str | None = Header(default=None),
):
    _check_auth(authorization)
    job = jobs.get(job_id)
    if not job:
        raise HTTPException(status_code=404, detail=f"Job {job_id} not found")
    return await _run_post_mix(
        job=job,
        tracks=payload.audio_tracks,
        mix=payload.audio_mix,
        bundle_dir=job.bundle_dir,
        output_put_url=payload.output_put_url,
        subtitle_url=payload.subtitle_url,
        subtitle_bundle_path=payload.subtitle_bundle_path,
        burn_subtitles=payload.burn_subtitles,
    )


@app.post("/v1/render/jobs/{job_id}/mix/upload")
async def mix_job_audio_upload(
    job_id: str,
    request: Request,
    audio_tracks: str | None = Query(default=None),
    audio_mix: str | None = Query(default=None),
    subtitle_url: str | None = Query(default=None),
    subtitle_bundle_path: str | None = Query(default=None),
    burn_subtitles: bool = Query(default=False),
    output_put_url: str | None = Query(default=None),
    authorization: str | None = Header(default=None),
):
    _check_auth(authorization)
    job = jobs.get(job_id)
    if not job:
        raise HTTPException(status_code=404, detail=f"Job {job_id} not found")
    if not job.work_dir:
        raise HTTPException(status_code=500, detail="Job working directory unavailable")

    parsed_tracks, parsed_mix = _parse_audio_query_params(audio_tracks, audio_mix)
    if not parsed_tracks and not subtitle_url and not subtitle_bundle_path:
        raise HTTPException(status_code=400, detail="Provide at least one audio track or subtitle file")

    upload_dir = job.work_dir / f"mix_bundle_{uuid.uuid4().hex[:8]}"
    upload_dir.mkdir(parents=True, exist_ok=True)
    zip_path = upload_dir / "audio_bundle.zip"
    extract_dir = upload_dir / "extracted"
    try:
        with zip_path.open("wb") as fh:
            async for chunk in request.stream():
                if chunk:
                    fh.write(chunk)
        with zipfile.ZipFile(zip_path, "r") as zf:
            zf.extractall(extract_dir)
        zip_path.unlink(missing_ok=True)
        return await _run_post_mix(
            job=job,
            tracks=parsed_tracks or [],
            mix=parsed_mix or AudioMixOptions(),
            bundle_dir=extract_dir,
            output_put_url=output_put_url,
            subtitle_url=subtitle_url,
            subtitle_bundle_path=subtitle_bundle_path,
            burn_subtitles=burn_subtitles,
        )
    except zipfile.BadZipFile as exc:
        raise HTTPException(status_code=400, detail="Uploaded body must be a valid .zip archive") from exc
    finally:
        shutil.rmtree(upload_dir, ignore_errors=True)


@app.post("/v1/render/jobs/{job_id}/cancel")
async def cancel_job(job_id: str, authorization: str | None = Header(default=None)):
    _check_auth(authorization)
    job = jobs.get(job_id)
    if not job:
        raise HTTPException(status_code=404, detail=f"Job {job_id} not found")
    if job.status in ("completed", "failed", "cancelled"):
        return {"cancelled": job.status == "cancelled", "status": job.status}

    job.cancelled = True
    job.status = "cancelled"
    job.error = "Cancelled by user"
    _kill_procs(job.active_procs)
    logger.info("Render job %s CANCELLED by user request", job_id)
    return {"cancelled": True, "status": "cancelled"}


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
        "avg_fps": job.avg_fps,
        "peak_vram_mb": job.peak_vram_mb,
        "workers_used": job.workers_used,
        "output_bytes": job.output_bytes,
        "content_type": job.content_type,
        "gpu_name": job.gpu_name,
        "error": job.error,
        "python_traceback": job.python_traceback,
    }


@app.get("/v1/render/jobs/{job_id}/download")
async def download_job(job_id: str, authorization: str | None = Header(default=None)):
    _check_auth(authorization)
    job = jobs.get(job_id)
    if not job or not job.output_path or not job.output_path.is_file():
        raise HTTPException(status_code=404, detail=f"Output for job {job_id} not ready")
    ext = "png" if job.output_format in ("png", "contact-sheet") else "mp4"
    prefix = "frost_contact_sheet" if job.output_format == "contact-sheet" else "frost_render"
    return FileResponse(
        path=str(job.output_path),
        media_type=job.content_type,
        filename=f"{prefix}_{job_id}.{ext}",
    )


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(
        app,
        host=os.getenv("HOST", "0.0.0.0"),
        port=int(os.getenv("PORT", "8100")),
    )
