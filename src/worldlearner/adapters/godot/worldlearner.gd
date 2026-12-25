## Runs a Godot game in step with WorldLearner. The game itself needs no changes.
##
## WorldLearner starts it as `godot --path GAME --script worldlearner.gd -- PORT WORLDS CONNECTION`.
## CONNECTION is a script in the game, and there is one of it for every world:
##
##     extends RefCounted
##     func about() -> Dictionary          what agents see, can do and earn, as shown below
##     func start(seed: int) -> Node       a new level, which must not be in the tree yet
##     func act(actions: Dictionary)       group -> part -> one entry for each agent
##     func see() -> Dictionary            group -> name -> one PackedFloat32Array for each agent
##     func reward() -> Dictionary         group -> term -> one number for each agent, since last asked
##     func over() -> bool                 something was decided, and the episode ends
##     func numbers() -> Array             optional: what about().numbers names, such as a score
##
##     about() = {
##         "name": "Rover", "max_ticks": 200, "frames_per_tick": 6, "follow": "Body",
##         "numbers": [["distance", 0, 10]],
##         "groups": {"rover": {
##             "slots": 1,
##             "observation": {
##                 "eye": {"cameras": ["Rover/Eye"], "width": 40, "height": 30},   one for each agent
##                 "motion": {"size": 2, "low": -1, "high": 1, "meaning": "speed and turning"}},
##             "action": {"drive": {"options": ["ahead", "left"]}, "arm": {"size": 2}},
##             "reward_terms": ["found"], "rivals": ""}}}
##     With rivals, "sides": [0, 0, 1, 1] says which side each slot is on.
##
## Every world is a world of its own, with its own physics, so they cannot touch each other.
extends SceneTree

const PROTOCOL := 1
const HELLO := 0
const FAILED := 1
const STATE := 2
const RESET := 10
const STEP := 11
const COLORS := {
	"gray": Color(0.5, 0.5, 0.5), "white": Color(0.95, 0.95, 0.95), "red": Color(0.8, 0.1, 0.15),
	"blue": Color(0.2, 0.4, 0.85), "gold": Color(0.95, 0.75, 0.2), "green": Color(0.25, 0.65, 0.3),
	"orange": Color(0.95, 0.5, 0.15), "purple": Color(0.55, 0.3, 0.75), "dark": Color(0.12, 0.12, 0.14),
}

var _tcp := StreamPeerTCP.new()
var _about: Dictionary
var _connections: Array = []
var _hosts: Array[SubViewport] = []
var _levels: Array[Node] = []
var _seeds: PackedInt64Array
var _episodes: PackedInt64Array
var _ticks: PackedInt32Array
var _every := 1
var _frame := 0
var _started := false
var _running := false
var _stopping := false
var _watched: PackedInt32Array
## Observation "group/name" -> {atlas, shape, views, cameras, paths}
var _eyes: Dictionary = {}
var _kinds: Dictionary = {}
var _entities: Array[Dictionary] = []


## In the first frame, because before it nothing can be put into the tree.
func _connect_to_learner() -> void:
	DisplayServer.window_set_flag(DisplayServer.WINDOW_FLAG_NO_FOCUS, true)
	root.disable_3d = true
	var given := OS.get_cmdline_user_args()
	_tcp.connect_to_host("127.0.0.1", int(given[0]))
	while _tcp.get_status() == StreamPeerTCP.STATUS_CONNECTING:
		_tcp.poll()
		OS.delay_msec(1)
	if _tcp.get_status() != StreamPeerTCP.STATUS_CONNECTED:
		push_error("cannot reach WorldLearner")
		_stopping = true
		return
	_tcp.set_no_delay(true)
	var script: GDScript = load(given[2])
	if script == null or not script.can_instantiate():
		_fail("cannot load %s. What is wrong with it is said above" % given[2])
		return
	for world in int(given[1]):
		_connections.append(script.new())
		var host := SubViewport.new()
		host.own_world_3d = true
		host.size = Vector2i(2, 2)
		host.render_target_update_mode = SubViewport.UPDATE_DISABLED
		root.add_child(host)
		_hosts.append(host)
		_levels.append(null)
		_entities.append({})
	_seeds.resize(len(_hosts))
	_episodes.resize(len(_hosts))
	_ticks.resize(len(_hosts))
	_about = _connections[0].about()
	_every = _about.get("frames_per_tick", 1)
	_make_eyes()
	if _stopping:
		return
	_begin(0)
	var scene := _describe(_levels[0])
	var hello := {
		"protocol": PROTOCOL, "token": OS.get_environment("WORLDLEARNER_TOKEN"), "about": _about,
		"frames_per_second": Engine.physics_ticks_per_second, "scene": scene,
		"renderer": RenderingServer.get_video_adapter_name(),
		"renderer_is_cpu": RenderingServer.get_video_adapter_type() == RenderingDevice.DEVICE_TYPE_CPU,
	}
	_send(HELLO, JSON.stringify(hello).to_utf8_buffer())
	_obey()


## Called before the nodes of the game, when physics has finished the frame before.
func _physics_process(_delta: float) -> bool:
	if not _started:
		_started = true
		_connect_to_learner()
	elif _running and not _stopping:
		_frame += 1
		if _frame == _every:
			_frame = 0
			_report()
			_obey()
	return _stopping


func _obey() -> void:
	var size := _receive(4)
	if _stopping:
		return
	var message := _receive(size.decode_u32(0))
	if _stopping:
		return
	var at := 1
	var count := message.decode_u32(at)
	at += 4
	_watched = message.slice(at, at + 4 * count).to_int32_array()
	at += 4 * count
	if message[0] == RESET:
		_seeds = message.slice(at).to_int64_array()
		_episodes.fill(0)
		for world in len(_hosts):
			_begin(world)
		_report_start()
		_obey()
	else:
		_act(message, at)
		_running = true


func _begin(world: int) -> void:
	if _levels[world] != null:
		_levels[world].free()
	_entities[world] = {}
	_ticks[world] = 0
	var level: Node = _connections[world].start(hash([_seeds[world], _episodes[world]]))
	_levels[world] = level
	_hosts[world].add_child(level)
	# Or everything would be drawn in the middle of the world until the next frame.
	for node in level.find_children("*", "Node3D", true, false):
		node.force_update_transform()
	for eye: Dictionary in _eyes.values():
		for slot: int in len(eye.paths):
			eye.sources[world * len(eye.paths) + slot] = level.get_node(eye.paths[slot])


func _act(message: PackedByteArray, at: int) -> void:
	var worlds := len(_hosts)
	var actions: Array[Dictionary] = []
	for world in worlds:
		actions.append({})
	for group: String in _about.groups:
		var slots: int = _about.groups[group].slots
		for world in worlds:
			actions[world][group] = {}
		var parts: Dictionary = _about.groups[group].action
		for part: String in parts:
			if parts[part].has("options"):
				var chosen := message.slice(at, at + 4 * worlds * slots).to_int32_array()
				at += 4 * worlds * slots
				for world in worlds:
					actions[world][group][part] = chosen.slice(world * slots, (world + 1) * slots)
			else:
				var size: int = parts[part].size
				var all := message.slice(at, at + 4 * worlds * slots * size).to_float32_array()
				at += 4 * worlds * slots * size
				for world in worlds:
					var each: Array[PackedFloat32Array] = []
					for slot in slots:
						var first := (world * slots + slot) * size
						each.append(all.slice(first, first + size))
					actions[world][group][part] = each
	for world in worlds:
		_connections[world].act(actions[world])


func _report() -> void:
	var worlds := len(_hosts)
	var over := PackedByteArray()
	var late := PackedByteArray()
	var ended: Array[int] = []
	for world in worlds:
		_ticks[world] += 1
		over.append(int(_connections[world].over()))
		late.append(int(_ticks[world] >= int(_about.max_ticks) and not over[world]))
		if over[world] or late[world]:
			ended.append(world)
	var out := over + late + _rewards() + _observe(range(worlds))
	var frames := _frames(range(worlds), ended)
	for world in ended:
		_episodes[world] += 1
		_begin(world)
	if ended:
		out += _observe(ended)
		frames.append_array(_frames(ended, []))
	_send(STATE, out + _joined(frames))


func _report_start() -> void:
	_send(STATE, _observe(range(len(_hosts))) + _joined(_frames(range(len(_hosts)), [])))


func _rewards() -> PackedByteArray:
	var given: Array[Dictionary] = []
	for connection: Variant in _connections:
		given.append(connection.reward())
	var out := PackedFloat32Array()
	for group: String in _about.groups:
		var about: Dictionary = _about.groups[group]
		for world in len(_hosts):
			for slot: int in about.slots:
				for term: String in about.reward_terms:
					out.append(given[world][group][term][slot])
	return out.to_byte_array()


## What all worlds see. Only the pictures of `changed` are drawn again.
func _observe(changed: Array) -> PackedByteArray:
	if _eyes:
		_draw_eyes(changed)
	var seen: Array[Dictionary] = []
	for connection: Variant in _connections:
		seen.append(connection.see())
	var out := PackedByteArray()
	for group: String in _about.groups:
		var about: Dictionary = _about.groups[group]
		for name: String in about.observation:
			if about.observation[name].has("cameras"):
				var picture: Image = _eyes[group + "/" + name].atlas.get_texture().get_image()
				picture.convert(Image.FORMAT_RGB8)
				out += picture.get_data()
				continue
			var numbers := PackedFloat32Array()
			for world in len(_hosts):
				for slot: int in about.slots:
					var one := PackedFloat32Array(seen[world][group][name][slot])
					if len(one) != int(about.observation[name].size):
						_fail("see(): %s of %s has %d numbers" % [name, group, len(one)])
						return out
					numbers.append_array(one)
			out += numbers.to_byte_array()
	return out


# --- Cameras ---------------------------------------------------------------------------------------


## Each camera draws into a small picture. All of them are put together in one large picture, the
## atlas, because fetching one from the graphics card takes about as long as fetching a small one.
func _make_eyes() -> void:
	for group: String in _about.groups:
		var about: Dictionary = _about.groups[group]
		for name: String in about.observation:
			var wanted: Dictionary = about.observation[name]
			if not wanted.has("cameras"):
				continue
			if DisplayServer.get_name() == "headless":
				_fail("%s sees with a camera, which does not work with headless=True" % group)
				return
			if len(wanted.cameras) != int(about.slots):
				_fail("%s of %s needs one camera for each of its %d agents" % [name, group, about.slots])
				return
			var cells: int = len(_hosts) * len(wanted.cameras)
			var columns := ceili(sqrt(cells))
			var small := Vector2i(wanted.width, wanted.height)
			var atlas := SubViewport.new()
			atlas.size = small * Vector2i(columns, ceili(float(cells) / columns))
			atlas.disable_3d = true
			atlas.render_target_update_mode = SubViewport.UPDATE_DISABLED
			root.add_child(atlas)
			var paper := RenderingServer.canvas_item_create()
			RenderingServer.canvas_item_set_parent(paper, atlas.world_2d.canvas)
			var eye := {"atlas": atlas, "paths": wanted.cameras, "views": [], "cameras": [], "sources": []}
			for cell in cells:
				var view := SubViewport.new()
				view.size = small
				view.world_3d = _hosts[cell / len(wanted.cameras)].find_world_3d()
				view.render_target_update_mode = SubViewport.UPDATE_DISABLED
				atlas.add_child(view)  # so it is drawn before the atlas
				var camera := Camera3D.new()
				view.add_child(camera)
				camera.make_current()
				# Directly, because a node would only draw itself after the first frame.
				var place := Vector2(small * Vector2i(cell % columns, cell / columns))
				RenderingServer.canvas_item_add_texture_rect(
					paper, Rect2(place, small), view.get_texture().get_rid()
				)
				eye.views.append(view)
				eye.cameras.append(camera)
				eye.sources.append(null)
			_eyes[group + "/" + name] = eye


func _draw_eyes(changed: Array) -> void:
	for eye: Dictionary in _eyes.values():
		var slots := len(eye.paths)
		for world: int in changed:
			for slot in slots:
				var cell := world * slots + slot
				var source: Camera3D = eye.sources[cell]
				var camera: Camera3D = eye.cameras[cell]
				if camera.fov != source.fov or camera.far != source.far or camera.near != source.near:
					camera.set_perspective(source.fov, source.near, source.far)
				# Directly, because moving the node would only take effect after this frame.
				RenderingServer.camera_set_transform(camera.get_camera_rid(), source.global_transform)
				eye.views[cell].render_target_update_mode = SubViewport.UPDATE_ONCE
		eye.atlas.render_target_update_mode = SubViewport.UPDATE_ONCE
	RenderingServer.force_draw(false)


# --- What viewers see ------------------------------------------------------------------------------


## The simple solids of a level. Any other mesh is shown as a box of its size.
func _describe(level: Node) -> Dictionary:
	var low := Vector3.INF
	var high := -Vector3.INF
	var kinds: Array[Dictionary] = []
	for mesh in _meshes(level):
		var box: AABB = mesh.global_transform * mesh.get_aabb()
		low = low.min(box.position)
		high = high.max(box.end)
		var key := _key(mesh)
		if key in _kinds:
			continue
		_kinds[key] = len(kinds)
		var name := str(mesh.name)
		while kinds.any(func(kind: Dictionary) -> bool: return kind.name == name):
			name += "_"
		kinds.append({"name": name, "shapes": [key[0]], "values": [], "color": key[1]})
	if not kinds:
		return {}
	return {
		"dimensions": 3, "seconds_per_tick": float(_every) / Engine.physics_ticks_per_second,
		"low": [low.x, -high.z, low.y], "high": [high.x, -low.z, high.y], "kinds": kinds,
		"numbers": _about.get("numbers", []), "follow": _about.get("follow", ""),
	}


func _meshes(level: Node) -> Array[MeshInstance3D]:
	var found: Array[MeshInstance3D] = []
	for node in level.find_children("*", "MeshInstance3D", true, false):
		var mesh := node as MeshInstance3D
		if mesh.mesh != null and mesh.is_visible_in_tree():
			found.append(mesh)
	return found


## The shape and the color, which together are a kind. Up is y in Godot, and z for viewers.
func _key(node: MeshInstance3D) -> Array:
	var mesh := node.mesh
	var by := node.global_transform.basis.get_scale()
	var form := "box"
	var size: Array
	var middle := Vector3.ZERO
	if mesh is SphereMesh:
		form = "sphere"
		size = [2 * mesh.radius * by.x]
	elif mesh is CapsuleMesh:
		form = "capsule"
		size = [2 * mesh.radius * by.x, mesh.height * by.y]
	elif mesh is CylinderMesh:
		form = "cylinder"
		size = [2 * maxf(mesh.top_radius, mesh.bottom_radius) * by.x, mesh.height * by.y]
	else:
		var box := node.get_aabb()
		var full := box.size * by
		middle = box.get_center() * by
		size = [maxf(full.x, 0.01), maxf(full.z, 0.01), maxf(full.y, 0.01)]
	size = size.map(func(one: float) -> float: return snappedf(one, 0.001))
	return [[form, size, [middle.x, -middle.z, middle.y]], _color(node)]


func _color(node: MeshInstance3D) -> String:
	var material := node.get_active_material(0) as BaseMaterial3D
	if material == null:
		return "gray"
	var here := material.albedo_color
	var nearest := "gray"
	var least := INF
	for name: String in COLORS:
		var there: Color = COLORS[name]
		var away := Vector3(here.r - there.r, here.g - there.g, here.b - there.b).length()
		if away < least:
			least = away
			nearest = name
	return nearest


func _frames(worlds: Array, ended: Array[int]) -> Array[PackedByteArray]:
	var frames: Array[PackedByteArray] = []
	for world in _watched:
		if not world in worlds:
			continue
		var who := PackedInt32Array()
		var kinds := PackedInt32Array()
		var places := PackedFloat32Array()
		var turns := PackedFloat32Array()
		for mesh in _meshes(_levels[world]):
			var key := _key(mesh)
			if not key in _kinds:
				continue  # viewers were told about all kinds at the beginning
			var known: Dictionary = _entities[world]
			var id: int = known.get_or_add(mesh.get_instance_id(), len(known))
			who.append(id)
			kinds.append(_kinds[key])
			var at := mesh.global_position
			places.append_array([at.x, -at.z, at.y])
			var turn := mesh.global_transform.basis.get_rotation_quaternion()
			turns.append_array([turn.w, turn.x, -turn.z, turn.y])
		var numbers := PackedFloat32Array()
		if _about.get("numbers"):
			numbers = PackedFloat32Array(_connections[world].numbers())
		var head := PackedInt32Array([world, _episodes[world], _ticks[world], int(world in ended), len(who)])
		frames.append(
			head.to_byte_array() + who.to_byte_array() + kinds.to_byte_array()
			+ places.to_byte_array() + turns.to_byte_array() + numbers.to_byte_array()
		)
	return frames


func _joined(frames: Array[PackedByteArray]) -> PackedByteArray:
	var out := PackedInt32Array([len(frames)]).to_byte_array()
	for frame in frames:
		out += frame
	return out


# --- Messages: the length without these 4 bytes, one byte that says what it is, and the rest --------


func _send(kind: int, payload: PackedByteArray) -> void:
	if _stopping:
		return
	var head := PackedByteArray()
	head.resize(5)
	head.encode_u32(0, len(payload) + 1)
	head[4] = kind
	if _tcp.put_data(head + payload) != OK:
		_stopping = true


func _fail(why: String) -> void:
	_send(FAILED, why.to_utf8_buffer())
	_stopping = true


## Waits as long as it takes, for example while the learner learns.
func _receive(count: int) -> PackedByteArray:
	var since := Time.get_ticks_usec()
	var alive := since
	while _tcp.get_available_bytes() < count:
		_tcp.poll()
		if _tcp.get_status() != StreamPeerTCP.STATUS_CONNECTED:
			_stopping = true
			return PackedByteArray()
		var now := Time.get_ticks_usec()
		if now - since > 2000:
			OS.delay_usec(200)
		if now - alive > 100_000:
			alive = now
			DisplayServer.process_events()  # or Windows says that the game does not respond
	return _tcp.get_data(count)[1]
