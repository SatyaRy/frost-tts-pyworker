#!/usr/bin/env python3
"""Injected inside Blender 5.3.1 (`-P blender_render_hook.py`) for insanely fast,
low-memory 2D/stylized (EEVEE GPU EGL) and 3D (Cycles OptiX) rendering.

Supports:
- Single still (`output_format == "png"`)
- Sparse multi-frame contact sheet (`output_format == "contact-sheet"` with `frames: [...]`)
- Contiguous animation (`output_format == "mp4"`) using native `render(animation=True)`
- Structured traceback markers (`FROST_TRACEBACK_START` / `FROST_TRACEBACK_END`)
"""

from __future__ import annotations

import json
import os
import sys
import traceback
from pathlib import Path

import bpy


def resolve_engine_id(requested: str) -> str:
    valid = {
        item.identifier
        for item in bpy.types.RenderSettings.bl_rna.properties["engine"].enum_items
    }
    req = requested.strip().upper()
    if req in valid:
        return req
    if req in ("BLENDER_EEVEE", "BLENDER_EEVEE_NEXT", "EEVEE"):
        for cand in ("BLENDER_EEVEE", "BLENDER_EEVEE_NEXT"):
            if cand in valid:
                return cand
    return "CYCLES" if "CYCLES" in valid else next(iter(valid))


def configure_engine(scene: bpy.types.Scene, engine_req: str, cfg: dict) -> str:
    engine = resolve_engine_id(engine_req)
    scene.render.engine = engine
    preset = str(cfg.get("preset", "2d")).lower()
    samples = int(cfg.get("samples", 8))
    low_memory = bool(cfg.get("low_memory", True))

    if engine in ("BLENDER_EEVEE", "BLENDER_EEVEE_NEXT"):
        eevee = scene.eevee
        if hasattr(eevee, "taa_render_samples"):
            eevee.taa_render_samples = samples
        is_fast_2d = preset in ("2d", "2d-shorts", "preview")
        is_25d = preset in ("2.5d", "2.5d-shorts")
        if hasattr(eevee, "use_raytracing"):
            eevee.use_raytracing = not is_fast_2d
        if hasattr(eevee, "use_volumetric_shadows") and (is_fast_2d or is_25d):
            eevee.use_volumetric_shadows = False

        if is_25d:
            # High-speed realistic 2.5D lighting: 1:2 resolution denoised raytracing,
            # crisp 0.75x soft shadows, fast volumetric slicing, and AgX tone mapping.
            if hasattr(eevee, "ray_tracing_method"):
                try:
                    eevee.ray_tracing_method = "SCREEN"
                except Exception:
                    pass
            rt_opts = getattr(eevee, "ray_tracing_options", None)
            if rt_opts is not None:
                for attr, val in (
                    ("resolution_scale", "2"),
                    ("use_denoise", True),
                    ("denoise_spatial", True),
                    ("denoise_temporal", True),
                    ("denoise_bilateral", True),
                ):
                    if hasattr(rt_opts, attr):
                        try:
                            setattr(rt_opts, attr, val)
                        except Exception:
                            pass
            if hasattr(eevee, "shadow_resolution_scale"):
                try:
                    eevee.shadow_resolution_scale = 0.75
                except Exception:
                    pass
            if hasattr(eevee, "volumetric_tile_size"):
                try:
                    eevee.volumetric_tile_size = "8"
                except Exception:
                    pass
            if hasattr(eevee, "volumetric_samples"):
                try:
                    eevee.volumetric_samples = min(int(eevee.volumetric_samples), 32)
                except Exception:
                    pass
            try:
                if scene.view_settings.view_transform in ("Standard", "Filmic"):
                    scene.view_settings.view_transform = "AgX"
                if scene.view_settings.view_transform == "AgX" and scene.view_settings.look in (
                    "",
                    "None",
                ):
                    scene.view_settings.look = "AgX - Medium High Contrast"
            except Exception:
                pass

        if hasattr(scene.render, "use_persistent_data"):
            scene.render.use_persistent_data = True
        mode_tag = "GPU EGL 2.5D-RT" if is_25d else "GPU EGL"
        return f"{engine} ({mode_tag})"

    prefs = bpy.context.preferences.addons["cycles"].preferences
    chosen_backend = "CPU"
    for backend in ("OPTIX", "CUDA"):
        try:
            prefs.compute_device_type = backend
            prefs.get_devices()
            gpu_devices = [d for d in prefs.devices if d.type == backend]
            if gpu_devices:
                for dev in prefs.devices:
                    dev.use = dev.type == backend
                chosen_backend = (
                    f"OPTIX ({gpu_devices[0].name})"
                    if backend == "OPTIX"
                    else f"CUDA ({gpu_devices[0].name})"
                )
                break
        except Exception:
            continue

    scene.cycles.device = "GPU" if chosen_backend != "CPU" else "CPU"
    cycles = scene.cycles
    cycles.samples = samples
    cycles.use_adaptive_sampling = True
    cycles.adaptive_threshold = float(cfg.get("adaptive_threshold", 0.025))
    cycles.adaptive_min_samples = max(4, min(16, samples // 2))
    if hasattr(cycles, "use_light_tree"):
        cycles.use_light_tree = True
    if hasattr(cycles, "sample_clamp_indirect") and float(cycles.sample_clamp_indirect) == 0.0:
        cycles.sample_clamp_indirect = 10.0

    cycles.use_denoising = True
    cycles.denoiser = "OPENIMAGEDENOISE"
    if hasattr(cycles, "denoising_input_passes"):
        cycles.denoising_input_passes = "RGB_ALBEDO_NORMAL"
    if hasattr(cycles, "denoising_use_gpu"):
        cycles.denoising_use_gpu = True

    scene.render.use_persistent_data = True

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

    return chosen_backend


def main() -> None:
    raw = os.environ.get("FROST_RENDER_CONFIG_JSON")
    if not raw:
        raise RuntimeError("Missing FROST_RENDER_CONFIG_JSON")

    cfg = json.loads(raw)
    scene = bpy.context.scene

    backend_info = configure_engine(scene, str(cfg.get("engine", "BLENDER_EEVEE")), cfg)
    print(f"FROST_GPU_BACKEND {backend_info}", flush=True)

    output_format = str(cfg.get("output_format", "mp4")).lower()
    width = int(cfg.get("width", 1920))
    height = int(cfg.get("height", 1080))
    # Cap contact-sheet tile resolution to 720p max so 6-9 frames render in ~8-12s!
    if output_format == "contact-sheet" and max(width, height) > 960:
        scale = 960.0 / float(max(width, height))
        width = max(128, int(round(width * scale / 2.0) * 2))
        height = max(128, int(round(height * scale / 2.0) * 2))

    scene.render.resolution_x = width
    scene.render.resolution_y = height
    scene.render.resolution_percentage = 100
    scene.render.fps = int(cfg.get("fps", 24))
    scene.render.fps_base = 1.0
    scene.render.use_file_extension = True

    frame_start = int(cfg.get("frame_start", 1))
    frame_end = int(cfg.get("frame_end", frame_start))
    scene.frame_start = frame_start
    scene.frame_end = frame_end
    scene.frame_step = 1

    if scene.camera is None:
        cam = next((o for o in scene.objects if o.type == "CAMERA"), None)
        if cam is None:
            cam_data = bpy.data.cameras.new("FrostAutoCamera")
            cam = bpy.data.objects.new("FrostAutoCamera", cam_data)
            scene.collection.objects.link(cam)
            cam.location = (0.0, -8.0, 3.0)
            cam.rotation_euler = (1.25, 0.0, 0.0)
        scene.camera = cam

    if output_format == "png":
        scene.render.image_settings.file_format = "PNG"
        scene.render.image_settings.color_mode = "RGB"
        scene.render.image_settings.color_depth = "8"
        scene.render.image_settings.compression = 15

        output_file = Path(cfg["output_file"])
        output_file.parent.mkdir(parents=True, exist_ok=True)
        scene.frame_set(frame_start)
        scene.render.filepath = str(output_file)
        bpy.ops.render.render(write_still=True)
        print("FROST_PROGRESS frame=1 total=1", flush=True)
        return

    frames_dir = Path(cfg["frames_dir"])
    frames_dir.mkdir(parents=True, exist_ok=True)

    # Sparse multi-frame contact-sheet rendering (any user scene!)
    sparse_frames = cfg.get("frames")
    if output_format == "contact-sheet" or (isinstance(sparse_frames, list) and len(sparse_frames) > 0):
        frame_list = (
            [int(f) for f in sparse_frames]
            if isinstance(sparse_frames, list) and len(sparse_frames) > 0
            else [frame_start]
        )
        scene.render.image_settings.file_format = "JPEG"
        scene.render.image_settings.color_mode = "RGB"
        scene.render.image_settings.quality = 94
        total = len(frame_list)
        for idx, fnum in enumerate(frame_list, start=1):
            scene.frame_set(fnum)
            scene.render.filepath = str(frames_dir / f"sheet_{idx:04d}")
            bpy.ops.render.render(write_still=True)
            print(f"FROST_PROGRESS frame={idx} total={total}", flush=True)
        return

    # Contiguous MP4 sequence: fast JPEG + native render(animation=True)
    total_frames = max(1, frame_end - frame_start + 1)
    scene.render.image_settings.file_format = "JPEG"
    scene.render.image_settings.color_mode = "RGB"
    scene.render.image_settings.quality = 96
    scene.render.filepath = str(frames_dir / "frame_######")

    rendered_count = 0

    def _on_frame_written(_scene, _depsgraph=None):
        nonlocal rendered_count
        rendered_count += 1
        print(f"FROST_PROGRESS frame={rendered_count} total={total_frames}", flush=True)

    bpy.app.handlers.render_write.append(_on_frame_written)
    try:
        bpy.ops.render.render(animation=True)
    finally:
        if _on_frame_written in bpy.app.handlers.render_write:
            bpy.app.handlers.render_write.remove(_on_frame_written)


if __name__ == "__main__":
    try:
        main()
    except Exception:
        print("FROST_TRACEBACK_START", file=sys.stderr, flush=True)
        traceback.print_exc(file=sys.stderr)
        print("FROST_TRACEBACK_END", file=sys.stderr, flush=True)
        raise
