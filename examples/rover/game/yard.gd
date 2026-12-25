## A walled yard with pillars. Somewhere between them is a lamp, and the rover has to find it.
extends Node3D

signal found

const HALF := 5.0
const PILLARS := 7
const REACH := 0.9

var _done := false


## Put everything in its place. The same seed always gives the same yard.
func set_up(seed: int) -> void:
	var dice := RandomNumberGenerator.new()
	dice.seed = seed
	var taken: Array[Vector2] = []
	var things: Array[Node3D] = [$Rover, $Lamp]
	for pillar in PILLARS:
		things.append(get_node("Pillar%d" % (pillar + 1)))
	for thing in things:
		var place := Vector2.ZERO
		for attempt in 100:
			place = Vector2(dice.randf_range(-1, 1), dice.randf_range(-1, 1)) * (HALF - 0.8)
			var room := 3.5 if thing == $Lamp else 1.5
			if taken.all(func(other: Vector2) -> bool: return other.distance_to(place) > room):
				break
		taken.append(place)
		thing.position = Vector3(place.x, thing.position.y, place.y)
	$Rover.rotation.y = dice.randf_range(-PI, PI)


func distance() -> float:
	var away: Vector3 = $Lamp.position - $Rover.position
	return Vector2(away.x, away.z).length()


func _physics_process(_delta: float) -> void:
	if not _done and distance() < REACH:
		_done = true
		found.emit()
