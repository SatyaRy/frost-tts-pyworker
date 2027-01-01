extends SceneTree
## Frost Studio — Remote Vast.ai RTX GPU Godot 4.8 Hook
##
## Driven via environment variables by serve_godot.py:
##   FROST_GODOT_MODE        = validate | capture | bake_lightmaps
##   FROST_GODOT_SCENE       = res://scenes/main.tscn (or empty -> project main_scene)
##   FROST_GODOT_OUT_DIR     = /tmp/frost_godot_jobs/<id>/frames
##   FROST_GODOT_FRAMES      = 6 (number of frames to capture)
##   FROST_GODOT_FPS         = 24
##   FROST_GODOT_WIDTH       = 1920
##   FROST_GODOT_HEIGHT      = 1080
##   FROST_GODOT_CAMERA_MODE = scene | orbit | hero_angles

var _mode: String = "validate"
var _scene_path: String = ""
var _out_dir: String = ""
var _total_frames: int = 6
var _fps: float = 24.0
var _camera_mode: String = "scene"
var _scene_instance: Node = null
var _active_cam: Camera3D = null
var _orbit_center: Vector3 = Vector3.ZERO
var _orbit_radius: float = 18.0
var _orbit_height: float = 8.5
var _warmup_ticks: int = 0
var _captured_frames: int = 0
var _phase: String = "init"


func _initialize() -> void:
	_mode = OS.get_environment("FROST_GODOT_MODE").strip_edges().to_lower()
	if _mode.is_empty():
		_mode = "validate"
	_scene_path = OS.get_environment("FROST_GODOT_SCENE").strip_edges()
	if _scene_path.is_empty():
		_scene_path = str(ProjectSettings.get_setting("application/run/main_scene", ""))
	_out_dir = OS.get_environment("FROST_GODOT_OUT_DIR").strip_edges()
	_total_frames = maxi(1, int(OS.get_environment("FROST_GODOT_FRAMES").to_int()))
	var env_fps := OS.get_environment("FROST_GODOT_FPS").to_float()
	if env_fps > 0.0:
		_fps = env_fps
	_camera_mode = OS.get_environment("FROST_GODOT_CAMERA_MODE").strip_edges().to_lower()
	if _camera_mode.is_empty():
		_camera_mode = "scene"

	if _scene_path.is_empty() or not ResourceLoader.exists(_scene_path):
		printerr("FROST_GODOT_ERROR Scene not found: ", _scene_path)
		quit(2)
		return

	var packed: Resource = ResourceLoader.load(_scene_path)
	if not (packed is PackedScene):
		printerr("FROST_GODOT_ERROR Resource is not a PackedScene: ", _scene_path)
		quit(2)
		return

	_scene_instance = (packed as PackedScene).instantiate()
	root.add_child(_scene_instance)

	var w := int(OS.get_environment("FROST_GODOT_WIDTH").to_int())
	var h := int(OS.get_environment("FROST_GODOT_HEIGHT").to_int())
	if w > 0 and h > 0:
		root.size = Vector2i(w, h)

	_active_cam = _find_camera(_scene_instance)
	if _active_cam != null:
		_active_cam.make_current()
		var offset := _active_cam.global_position
		_orbit_radius = clampf(Vector2(offset.x, offset.z).length(), 10.0, 42.0)
		_orbit_height = clampf(offset.y, 4.0, 22.0)
	elif _mode == "capture":
		_active_cam = Camera3D.new()
		_active_cam.name = "FrostAutoCamera"
		_active_cam.fov = 52.0
		_active_cam.far = 500.0
		_scene_instance.add_child(_active_cam)
		_active_cam.global_position = Vector3(14.0, 8.5, 16.0)
		_active_cam.look_at(Vector3(0.0, 1.5, 0.0), Vector3.UP)
		_active_cam.make_current()

	if _mode == "validate":
		_run_validation()
		return

	if _mode == "bake_lightmaps":
		_run_lightmap_bake()
		return

	if _out_dir.is_empty():
		printerr("FROST_GODOT_ERROR FROST_GODOT_OUT_DIR is required for capture mode")
		quit(2)
		return
	DirAccess.make_dir_recursive_absolute(_out_dir)
	_phase = "warmup"


func _process(_delta: float) -> bool:
	if _phase == "init" or _phase == "done":
		return false

	if _phase == "warmup":
		_warmup_ticks += 1
		# Wait a few rendered frames for shaders, GI, sky, and MultiMeshes to settle
		if _warmup_ticks >= 6:
			_phase = "capture"
		return false

	if _phase == "capture":
		_position_camera_for_frame(_captured_frames, _total_frames)
		var tex := root.get_texture()
		if tex == null:
			printerr("FROST_GODOT_ERROR Root viewport has no texture (is display/Vulkan available?)")
			quit(3)
			return true
		var img := tex.get_image()
		if img == null or img.is_empty():
			printerr("FROST_GODOT_ERROR Captured empty viewport image on frame ", _captured_frames)
			quit(3)
			return true
		var frame_path := _out_dir.path_join("frame_%05d.png" % (_captured_frames + 1))
		var err := img.save_png(frame_path)
		if err != OK:
			printerr("FROST_GODOT_ERROR Failed saving PNG ", frame_path, " err=", err)
			quit(3)
			return true
		_captured_frames += 1
		print("FROST_PROGRESS frame=%d total=%d" % [_captured_frames, _total_frames])
		if _captured_frames >= _total_frames:
			_phase = "done"
			print("FROST_GODOT_DONE frames=%d" % _captured_frames)
			quit(0)
			return true
	return false


func _position_camera_for_frame(idx: int, total: int) -> void:
	if _active_cam == null:
		return
	var t := float(idx) / float(maxi(1, total - 1)) if total > 1 else 0.0
	if _camera_mode == "orbit":
		var angle := t * TAU + 0.65
		var pos := Vector3(
			_orbit_center.x + cos(angle) * _orbit_radius,
			_orbit_height,
			_orbit_center.z + sin(angle) * _orbit_radius
		)
		_active_cam.global_position = pos
		_active_cam.look_at(_orbit_center + Vector3(0.0, 1.5, 0.0), Vector3.UP)
	elif _camera_mode == "hero_angles":
		var presets: Array[Dictionary] = [
			{"pos": Vector3(16.0, 8.0, 18.0), "target": Vector3(0.0, 1.5, 0.0)},
			{"pos": Vector3(-14.0, 6.5, 14.0), "target": Vector3(0.0, 1.8, -2.0)},
			{"pos": Vector3(0.0, 14.0, 22.0), "target": Vector3(0.0, 0.5, 0.0)},
			{"pos": Vector3(10.0, 3.2, 7.5), "target": Vector3(-2.0, 1.4, -3.0)},
			{"pos": Vector3(-18.0, 10.0, -12.0), "target": Vector3(2.0, 1.5, 2.0)},
			{"pos": Vector3(22.0, 11.0, -14.0), "target": Vector3(0.0, 1.0, 0.0)},
		]
		var chosen: Dictionary = presets[idx % presets.size()]
		_active_cam.global_position = chosen["pos"]
		_active_cam.look_at(chosen["target"], Vector3.UP)


func _run_validation() -> void:
	var stats := {
		"scene": _scene_path,
		"engine_version": Engine.get_version_info().get("string", "4.8"),
		"has_camera": _active_cam != null,
		"directional_lights": 0,
		"omni_lights": 0,
		"world_environments": 0,
		"mesh_instances": 0,
		"multimesh_instances": 0,
		"rigid_bodies": 0,
		"character_bodies": 0,
		"lightmap_gi_nodes": 0,
		"total_nodes": 0,
	}
	_walk_stats(_scene_instance, stats)
	print("FROST_GODOT_VALIDATE " + JSON.stringify(stats))
	var ok: bool = stats["has_camera"] and (stats["directional_lights"] + stats["omni_lights"] > 0)
	if not ok:
		printerr("FROST_GODOT_WARN Validation detected missing camera or lights")
	quit(0)


func _run_lightmap_bake() -> void:
	var lightmaps: Array[LightmapGI] = []
	_find_lightmaps(_scene_instance, lightmaps)
	if lightmaps.is_empty():
		print("FROST_GODOT_BAKE {\"baked\":0,\"note\":\"No LightmapGI nodes found in scene\"}")
		quit(0)
		return
	var baked_count := 0
	for lm: LightmapGI in lightmaps:
		var bake_file: String = _out_dir.path_join("%s.lmbake" % lm.name)
		var res: int = int(lm.call("bake", _scene_instance, bake_file))
		print("FROST_GODOT_BAKE_NODE name=%s result=%d file=%s" % [lm.name, res, bake_file])
		if res == 0:
			baked_count += 1
	print("FROST_GODOT_BAKE " + JSON.stringify({"baked": baked_count, "total": lightmaps.size()}))
	quit(0)


func _walk_stats(node: Node, stats: Dictionary) -> void:
	stats["total_nodes"] = int(stats["total_nodes"]) + 1
	if node is DirectionalLight3D:
		stats["directional_lights"] = int(stats["directional_lights"]) + 1
	elif node is OmniLight3D:
		stats["omni_lights"] = int(stats["omni_lights"]) + 1
	elif node is WorldEnvironment:
		stats["world_environments"] = int(stats["world_environments"]) + 1
	elif node is MultiMeshInstance3D:
		stats["multimesh_instances"] = int(stats["multimesh_instances"]) + 1
	elif node is MeshInstance3D:
		stats["mesh_instances"] = int(stats["mesh_instances"]) + 1
	elif node is RigidBody3D:
		stats["rigid_bodies"] = int(stats["rigid_bodies"]) + 1
	elif node is CharacterBody3D:
		stats["character_bodies"] = int(stats["character_bodies"]) + 1
	elif node is LightmapGI:
		stats["lightmap_gi_nodes"] = int(stats["lightmap_gi_nodes"]) + 1
	for child in node.get_children():
		_walk_stats(child, stats)


func _find_camera(node: Node) -> Camera3D:
	if node is Camera3D and (node as Camera3D).current:
		return node as Camera3D
	for child in node.get_children():
		var found := _find_camera(child)
		if found != null:
			return found
	if node is Camera3D:
		return node as Camera3D
	return null


func _find_lightmaps(node: Node, out: Array[LightmapGI]) -> void:
	if node is LightmapGI:
		out.append(node as LightmapGI)
	for child in node.get_children():
		_find_lightmaps(child, out)
