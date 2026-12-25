## Drives over the yard. Whoever controls it sets `throttle` and `steer`, both from -1 to 1.
extends CharacterBody3D

const FASTEST := 3.0  # metres a second
const TURNING := 2.4  # radians a second

var throttle := 0.0
var steer := 0.0
var speed := 0.0
var turning := 0.0
var bumped := false


func _physics_process(delta: float) -> void:
	speed = move_toward(speed, throttle * (FASTEST if throttle > 0 else FASTEST / 2), 9 * delta)
	turning = move_toward(turning, steer * TURNING, 14 * delta)
	rotate_y(turning * delta)
	velocity = -global_basis.z * speed
	move_and_slide()
	bumped = false
	for hit in get_slide_collision_count():
		if get_slide_collision(hit).get_normal().y < 0.5:
			bumped = true
	if bumped:
		speed = move_toward(speed, 0, 20 * delta)
