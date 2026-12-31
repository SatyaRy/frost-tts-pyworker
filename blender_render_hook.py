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


def _detect_eevee_gpu_renderer() -> str:
    """Query Blender's actual OpenGL/Vulkan GPU renderer so software Mesa fallback is immediately visible."""
    try:
        import gpu
        renderer = gpu.platform.renderer_get() or "unknown"
        backend = gpu.platform.backend_type_get() or "EGL"
        return f"{backend}: {renderer}"
    except Exception:
        return "GPU EGL"


def _scene_has_world_volume(scene: bpy.types.Scene) -> bool:
    """Check whether the scene's world shader actually uses a Volume output."""
    world = getattr(scene, "world", None)
    if not world or not getattr(world, "use_nodes", False) or not world.node_tree:
        return False
    for node in world.node_tree.nodes:
        if node.type == "OUTPUT_WORLD":
            vol_in = node.inputs.get("Volume")
            if vol_in is not None and vol_in.is_linked:
                return True
    return False


def _is_material_transparent(mat: bpy.types.Material) -> bool:
    """Return True iff material actually uses alpha/transmission/glass transparency."""
    if not mat:
        return False
    if getattr(mat, "surface_render_method", "") == "BLENDED":
        return True
    if not getattr(mat, "use_nodes", False) or not mat.node_tree:
        return False
    for nd in mat.node_tree.nodes:
        if nd.type in ("BSDF_TRANSPARENT", "BSDF_GLASS", "BSDF_REFRACTION"):
            return True
        if nd.type == "BSDF_PRINCIPLED":
            a = nd.inputs.get("Alpha")
            if a is not None and (a.is_linked or float(a.default_value) < 0.99):
                return True
            tw = nd.inputs.get("Transmission Weight") or nd.inputs.get("Transmission")
            if tw is not None and (tw.is_linked or float(tw.default_value) > 0.05):
                return True
    return False


def _optimize_opaque_transparent_shadows() -> int:
    """Disable `use_transparent_shadow` on solid opaque materials so EEVEE uses fast
    depth-only shadow maps instead of evaluating full shader graphs (100% lossless)."""
    changed = 0
    for mat in bpy.data.materials:
        if getattr(mat, "use_transparent_shadow", False) and not _is_material_transparent(mat):
            try:
                mat.use_transparent_shadow = False
                changed += 1
            except Exception:
                pass
    return changed


def _enable_gpu_compositor(scene: bpy.types.Scene) -> None:
    """Force Blender 5.3.1 Compositor onto the GPU instead of slow CPU readback."""
    try:
        if hasattr(scene.render, "compositor_device"):
            scene.render.compositor_device = "GPU"
    except Exception:
        pass
    try:
        if hasattr(scene.render, "compositor_precision"):
            scene.render.compositor_precision = "AUTO"
    except Exception:
        pass


def _rebind_gpu_handdrawn_subtitles(scene: bpy.types.Scene, bundle_dir: str | None) -> None:
    """Re-bind cached frame_change_pre handler for bundled `subs/manifest.json` stickers.
    Critical for Build-Once `.blend` parallel workers because Python bpy.app.handlers are not
    serialized inside `.blend` files, while compositor nodes and loaded images ARE preserved."""
    if not bundle_dir:
        return
    subs_dir = Path(bundle_dir) / "subs"
    manifest_path = subs_dir / "manifest.json"
    if not manifest_path.is_file():
        return
    try:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        items = manifest.get("items") or []
        if not items:
            return
        y_offset = float(manifest.get("yOffset", 1470))

        nt = getattr(scene, "compositing_node_group", None) or getattr(scene, "node_tree", None)
        if nt is None:
            return

        # Find existing nodes created by scene.py's attach_gpu_handdrawn_subtitles()
        img_node = nt.nodes.get("FrostSub_Image")
        scale_node = nt.nodes.get("FrostSub_Scale")
        trans_node = nt.nodes.get("FrostSub_Translate")
        ao_node = nt.nodes.get("FrostSub_AlphaOver")
        if not (img_node and scale_node and trans_node and ao_node):
            # Fallback lookup by node types if scene.py used unnamed nodes
            img_nodes = [n for n in nt.nodes if n.type == "IMAGE"]
            ao_nodes = [n for n in nt.nodes if n.type == "ALPHAOVER"]
            sc_nodes = [n for n in nt.nodes if n.type == "SCALE"]
            tr_nodes = [n for n in nt.nodes if n.type == "TRANSLATE"]
            if img_nodes and ao_nodes and sc_nodes and tr_nodes:
                img_node, ao_node, scale_node, trans_node = img_nodes[-1], ao_nodes[-1], sc_nodes[-1], tr_nodes[-1]
            else:
                return

        fac_sock = next((s for s in ao_node.inputs if s.name in ("Factor", "Fac")), ao_node.inputs[0])

        loaded_imgs = []
        for it in items:
            bn = os.path.basename(it.get("file", ""))
            fp = subs_dir / bn
            if not fp.is_file():
                continue
            im = bpy.data.images.load(str(fp), check_existing=True)
            try:
                im.colorspace_settings.name = "sRGB"
                im.alpha_mode = "STRAIGHT"
            except Exception:
                pass
            loaded_imgs.append((float(it["startSec"]), float(it["endSec"]), im))
        if not loaded_imgs:
            return

        state = {"res": None, "img": None, "fac": None}

        def _update_sub_for_frame(scn, _depsgraph=None):
            fps_val = max(1.0, float(scn.render.fps))
            t_sec = max(0.0, (scn.frame_current - 1) / fps_val)
            res_x = float(scn.render.resolution_x)
            res_y = float(scn.render.resolution_y)
            if state["res"] != (res_x, res_y):
                sx = res_x / 1080.0
                sy = res_y / 1920.0
                if "X" in scale_node.inputs:
                    scale_node.inputs["X"].default_value = sx
                if "Y" in scale_node.inputs:
                    scale_node.inputs["Y"].default_value = sy
                trans_node.inputs["X"].default_value = 0.0
                trans_node.inputs["Y"].default_value = (res_y * 0.5) - ((y_offset + 130.0) * sy)
                state["res"] = (res_x, res_y)
            matched = None
            for s0, s1, im in loaded_imgs:
                if s0 <= t_sec <= s1:
                    matched = im
                    break
            if matched is not None:
                if state["img"] is not matched:
                    img_node.image = matched
                    state["img"] = matched
                if state["fac"] != 1.0:
                    fac_sock.default_value = 1.0
                    state["fac"] = 1.0
            else:
                if state["fac"] != 0.0:
                    fac_sock.default_value = 0.0
                    state["fac"] = 0.0

        # Replace any stale handler and register once on frame_change_pre (not twice per frame!)
        for hlist in (bpy.app.handlers.frame_change_pre, bpy.app.handlers.render_pre):
            for h in list(hlist):
                if getattr(h, "_frost_sub_handler", False):
                    hlist.remove(h)
        _update_sub_for_frame._frost_sub_handler = True
        bpy.app.handlers.frame_change_pre.append(_update_sub_for_frame)
        _update_sub_for_frame(scene)
        print(f"FROST_SUBS_REBOUND count={len(loaded_imgs)}", flush=True)
    except Exception as exc:
        print(f"FROST_SUBS_REBIND_WARN {exc}", flush=True)


def configure_engine(scene: bpy.types.Scene, engine_req: str, cfg: dict) -> str:
    engine = resolve_engine_id(engine_req)
    scene.render.engine = engine
    preset = str(cfg.get("preset", "2d")).lower()
    samples = int(cfg.get("samples", 8))
    low_memory = bool(cfg.get("low_memory", True))

    # Always run Blender 5.3.1 Compositor (Fog Glow + GPU subtitles) on GPU!
    _enable_gpu_compositor(scene)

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
            # High-speed realistic 2.5D lighting: respect tighter scene-configured values
            # instead of clobbering them back up to heavier defaults!
            if hasattr(eevee, "ray_tracing_method"):
                try:
                    eevee.ray_tracing_method = "SCREEN"
                except Exception:
                    pass
            if hasattr(eevee, "use_fast_gi"):
                try:
                    eevee.use_fast_gi = True
                except Exception:
                    pass
            for attr, val in (
                ("fast_gi_ray_count", 1),
                ("gi_diffuse_bounces", 1),
                ("shadow_ray_count", 1),
                ("shadow_step_count", 3),
                ("shadow_pool_size", "256"),
            ):
                if hasattr(eevee, attr):
                    try:
                        setattr(eevee, attr, val)
                    except Exception:
                        pass
            # 1:4 denoised Fast GI + 4 steps (~1.4x faster on foliage/exteriors, identical smooth GI)
            if hasattr(eevee, "fast_gi_resolution"):
                try:
                    cur_gi = str(getattr(eevee, "fast_gi_resolution", "2"))
                    if cur_gi not in ("4", "8", "16"):
                        eevee.fast_gi_resolution = "4"
                except Exception:
                    pass
            if hasattr(eevee, "fast_gi_step_count"):
                try:
                    cur_steps = int(getattr(eevee, "fast_gi_step_count", 6))
                    if cur_steps > 4 or cur_steps <= 0:
                        eevee.fast_gi_step_count = 4
                except Exception:
                    pass
            rt_opts = getattr(eevee, "ray_tracing_options", None)
            if rt_opts is not None:
                # Keep coarser preview scale ("4" / "8") if scene already requested it; default to "2"
                cur_res = str(getattr(rt_opts, "resolution_scale", "1"))
                if cur_res not in ("2", "4", "8", "16"):
                    try:
                        rt_opts.resolution_scale = "2"
                    except Exception:
                        pass
                for attr, val in (
                    ("screen_trace_quality", 0.25),
                    ("trace_max_roughness", 0.35),
                    ("use_denoise", True),
                    ("denoise_spatial", True),
                    ("denoise_bilateral", False),
                ):
                    if hasattr(rt_opts, attr):
                        try:
                            setattr(rt_opts, attr, val)
                        except Exception:
                            pass
                if hasattr(rt_opts, "denoise_temporal") and cur_res == "2":
                    try:
                        rt_opts.denoise_temporal = True
                    except Exception:
                        pass
            if hasattr(eevee, "shadow_resolution_scale"):
                try:
                    # Never loosen a tighter scene shadow scale (e.g. 0.50 in preview or 0.65 in prod)
                    cur_s = float(eevee.shadow_resolution_scale)
                    if cur_s > 0.70 or cur_s <= 0.0:
                        eevee.shadow_resolution_scale = 0.65
                except Exception:
                    pass
            has_vol = _scene_has_world_volume(scene)
            if hasattr(eevee, "volumetric_tile_size"):
                try:
                    eevee.volumetric_tile_size = "8" if has_vol else "16"
                except Exception:
                    pass
            if hasattr(eevee, "volumetric_samples"):
                try:
                    eevee.volumetric_samples = min(int(eevee.volumetric_samples), 32 if has_vol else 8)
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

        if hasattr(scene.render, "use_simplify"):
            try:
                scene.render.use_simplify = True
                if hasattr(scene.render, "simplify_subdivision_render"):
                    scene.render.simplify_subdivision_render = 0
            except Exception:
                pass

        if hasattr(scene.render, "use_persistent_data"):
            scene.render.use_persistent_data = True
        opt_sh = _optimize_opaque_transparent_shadows()
        if opt_sh > 0:
            print(f"FROST_EEVEE_OPAQUE_SHADOWS optimized={opt_sh}", flush=True)
        hw_info = _detect_eevee_gpu_renderer()
        mode_tag = "2.5D-RT" if is_25d else "2D"
        return f"{engine} ({mode_tag}, {hw_info})"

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

    # Build-Once `.blend` preparation mode: execute user script ONCE, save uncompressed
    # `.blend` to RAM disk (/dev/shm), and exit so N parallel workers skip scene.py completely!
    save_prepared_blend = cfg.get("save_prepared_blend")
    if save_prepared_blend:
        out_blend = Path(str(save_prepared_blend))
        out_blend.parent.mkdir(parents=True, exist_ok=True)
        bpy.ops.wm.save_as_mainfile(filepath=str(out_blend), compress=False)
        print(f"FROST_PREPARED_BLEND {out_blend}", flush=True)
        return

    # Re-bind GPU hand-drawn subtitle handler if bundle_dir contains subs/manifest.json
    # (essential when loading from a Build-Once prepared.blend where Python handlers aren't saved!)
    if cfg.get("rebind_subtitles") and cfg.get("bundle_dir"):
        _rebind_gpu_handdrawn_subtitles(scene, str(cfg["bundle_dir"]))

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
    reported_live_gpu = False

    def _on_frame_written(_scene, _depsgraph=None):
        nonlocal rendered_count, reported_live_gpu
        rendered_count += 1
        if not reported_live_gpu and "GPU EGL)" in backend_info:
            reported_live_gpu = True
            live_hw = _detect_eevee_gpu_renderer()
            if live_hw and live_hw != "GPU EGL":
                updated = backend_info.replace("GPU EGL)", f"{live_hw})")
                print(f"FROST_GPU_BACKEND {updated}", flush=True)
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
