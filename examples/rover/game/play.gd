## The game for a person: arrow keys to drive, and a new yard after each lamp.
extends Node3D

var _yard: Node3D


func _ready() -> void:
	_next()


func _next() -> void:
	if _yard:
		_yard.queue_free()
	_yard = preload("res://yard.tscn").instantiate()
	_yard.set_up(randi())
	_yard.found.connect(_next, CONNECT_DEFERRED)
	add_child(_yard)
	_yard.get_node("Rover/Eye").make_current()


func _physics_process(_delta: float) -> void:
	_yard.get_node("Rover").throttle = Input.get_axis("ui_down", "ui_up")
	_yard.get_node("Rover").steer = Input.get_axis("ui_right", "ui_left")
