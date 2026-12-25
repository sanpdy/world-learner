## What an agent sees, can do and earns in the yard. This is all that WorldLearner needs to know.
extends RefCounted

const WAYS := {  # throttle and steer
	"ahead": [1, 0], "ahead_left": [1, 0.6], "ahead_right": [1, -0.6],
	"left": [0, 1], "right": [0, -1], "back": [-1, 0],
}

var _yard: Node3D
var _rover: Node
var _distance := 0.0
var _found := false


func about() -> Dictionary:
	return {
		"name": "Rover", "max_ticks": 200, "frames_per_tick": 6, "follow": "Body",
		"numbers": [["distance", 0, 12]],
		"groups": {"rover": {
			"slots": 1,
			"observation": {
				"eye": {"cameras": ["Rover/Eye"], "width": 40, "height": 30},
				"motion": {"size": 3, "low": -1, "high": 1, "meaning": "speed, turning, bumped"},
			},
			"action": {"drive": {"options": WAYS.keys()}},
			"reward_terms": ["found", "closer", "bump"],
		}},
	}


func start(seed: int) -> Node:
	_yard = preload("res://yard.tscn").instantiate()
	_yard.set_up(seed)
	_yard.found.connect(func() -> void: _found = true)
	_rover = _yard.get_node("Rover")
	_distance = _yard.distance()
	_found = false
	return _yard


func act(actions: Dictionary) -> void:
	var way: Array = WAYS.values()[actions.rover.drive[0]]
	_rover.throttle = way[0]
	_rover.steer = way[1]


func see() -> Dictionary:
	var motion := [_rover.speed / _rover.FASTEST, _rover.turning / _rover.TURNING, float(_rover.bumped)]
	return {"rover": {"motion": [motion]}}


func reward() -> Dictionary:
	var before := _distance
	_distance = _yard.distance()
	return {"rover": {
		"found": [2.0 if _found else 0.0],
		"closer": [0.2 * (before - _distance)],
		"bump": [-0.01 if _rover.bumped else 0.0],
	}}


func over() -> bool:
	return _found


func numbers() -> Array:
	return [_yard.distance()]
