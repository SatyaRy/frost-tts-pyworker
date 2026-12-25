#!/usr/bin/env python3
"""Injected inside Blender (`-P blender_render_hook.py`) to guarantee
insanely fast, low-memory Cycles OptiX/CUDA GPU rendering with persistent BVH
and GPU OpenImageDenoise.
"""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import bpy


def configure_gpu(scene: bpy.types.Scene, engine: str) -> str:
    scene.render.engine = engine
    if engine != "CYCLES":
        # Headless EEVEE Next fallback
        return "EEVEE_NEXT"

    prefs = bpy.context.preferences.addons["cycles"].preferences
    chosen_backend = "CPU"

    for backend in ("OPTIX", "CUDA"):
        try:
            prefs.compute_device_type = backend
            prefs.get_devices()
            gpu_devices = [d for d in prefs.devices if d.type == backend]
            if gpu_devices:
                for dev in prefs.devices:
                    # Disable CPU when a fast RTX/CUDA GPU is present so CPU
                    # never stalls the final tile.
                    dev.use = dev.type == backend
                chosen_backend = f"{backend} ({gpu_devices[0].name})"
                break
        except Exception:
            continue

    scene.cycles.device = "GPU" if chosen_backend != "CPU" else "CPU"
    return chosen_backend


def main() -> None:
    raw = os.environ.get("FROST_RENDER_CONFIG_JSON")
    if not raw:
        raise RuntimeError("Missing FROST_RENDER_CONFIG_JSON")

    cfg = json.loads(raw)
    scene = bpy.context.scene

    engine = cfg.get("engine", "CYCLES")
    backend_info = configure_gpu(scene, engine)
    print(f"FROST_GPU_BACKEND {backend_info}", flush=True)

    # Resolution & frame range
    scene.render.resolution_x = int(cfg.get("width", 1920))
    scene.render.resolution_y = int(cfg.get("height", 1080))
    scene.render.resolution_percentage = 100
    scene.render.fps = int(cfg.get("fps", 24))
    scene.render.fps_base = 1.0

    frame_start = int(cfg.get("frame_start", 1))
    frame_end = int(cfg.get("frame_end", frame_start))
    scene.frame_start = frame_start
    scene.frame_end = frame_end

    # Speed + low-memory Cycles optimizations
    if engine == "CYCLES":
        cycles = scene.cycles
        cycles.samples = int(cfg.get("samples", 32))
        cycles.use_adaptive_sampling = True
        cycles.adaptive_threshold = float(cfg.get("adaptive_threshold", 0.025))
        cycles.adaptive_min_samples = max(4, min(16, cycles.samples // 2))

        cycles.use_denoising = True
        cycles.denoiser = "OPENIMAGEDENOISE"
        if hasattr(cycles, "denoising_input_passes"):
            cycles.denoising_input_passes = "RGB_ALBEDO_NORMAL"
        if hasattr(cycles, "denoising_use_gpu"):
            cycles.denoising_use_gpu = True

        # Keep BVH, meshes & shaders resident in VRAM across animation frames
        scene.render.use_persistent_data = True

        # Low-memory VRAM safety (tiling + texture cap + bounded ray bounces)
        low_memory = bool(cfg.get("low_memory", True))
        if hasattr(cycles, "use_auto_tile"):
            cycles.use_auto_tile = True
            cycles.tile_size = int(cfg.get("tile_size", 512))

        max_bounces = int(cfg.get("max_bounces", 6))
        cycles.max_bounces = max_bounces
        cycles.diffuse_bounces = min(3, max_bounces)
        cycles.glossy_bounces = min(3, max_bounces)
        cycles.transmission_bounces = min(4, max_bounces)
        cycles.volume_bounces = 0 if low_memory else min(2, max_bounces)
        cycles.transparent_max_bounces = max_bounces
        cycles.caustics_reflective = False
        cycles.caustics_refractive = False

        texture_limit = str(cfg.get("texture_limit", "2048"))
        if hasattr(scene.render, "use_simplify"):
            if low_memory and texture_limit != "OFF":
                scene.render.use_simplify = True
                if hasattr(cycles, "texture_limit_render"):
                    cycles.texture_limit_render = texture_limit
            else:
                scene.render.use_simplify = False

    # Output image settings (fast low-CPU RGB PNG; encoded to MP4 via ffmpeg)
    scene.render.image_settings.file_format = "PNG"
    scene.render.image_settings.color_mode = "RGB"
    scene.render.image_settings.color_depth = "8"
    scene.render.image_settings.compression = 15

    # Ensure a camera exists (auto-create fallback camera if script forgot one)
    if scene.camera is None:
        cam = next((o for o in scene.objects if o.type == "CAMERA"), None)
        if cam is None:
            cam_data = bpy.data.cameras.new("FrostAutoCamera")
            cam = bpy.data.objects.new("FrostAutoCamera", cam_data)
            scene.collection.objects.link(cam)
            cam.location = (0.0, -8.0, 3.0)
            cam.rotation_euler = (1.25, 0.0, 0.0)
        scene.camera = cam

    output_format = cfg.get("output_format", "mp4")
    if output_format == "png":
        output_file = Path(cfg["output_file"])
        output_file.parent.mkdir(parents=True, exist_ok=True)
        scene.frame_set(frame_start)
        scene.render.filepath = str(output_file)
        bpy.ops.render.render(write_still=True)
        print(f"FROST_PROGRESS frame=1 total=1", flush=True)
        return

    frames_dir = Path(cfg["frames_dir"])
    frames_dir.mkdir(parents=True, exist_ok=True)
    total_frames = max(1, frame_end - frame_start + 1)

    for idx, frame_num in enumerate(range(frame_start, frame_end + 1), start=1):
        scene.frame_set(frame_num)
        scene.render.filepath = str(frames_dir / f"frame_{frame_num:06d}.png")
        bpy.ops.render.render(write_still=True)
        print(f"FROST_PROGRESS frame={idx} total={total_frames}", flush=True)


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        print(f"FROST_RENDER_ERROR {exc}", file=sys.stderr, flush=True)
        raise
