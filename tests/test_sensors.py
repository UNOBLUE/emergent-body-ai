# Tests for sensory primitives.

from __future__ import annotations
import math

from emergent_body_ai.sensors import ChemicalSensor, TemperatureSensor, TouchSensor


def test_chemical_sensor() -> None:
    sensor = ChemicalSensor()
    foods = [(5.0, 5.0)]
    signal_far = sensor.sense(0.0, 0.0, foods)
    signal_near = sensor.sense(4.9, 5.0, foods)
    assert signal_near > signal_far


def test_chemical_sensor_pair() -> None:
    sensor = ChemicalSensor(sensor_offset=0.2)
    foods = [(5.0, 6.0)]  # Food positioned to the left when heading east (angle 0.0)
    left_sig, right_sig = sensor.sense_pair(5.0, 5.0, heading_angle=0.0, food_positions=foods)
    assert left_sig > right_sig


def test_temperature_and_touch_sensors() -> None:
    t_sensor = TemperatureSensor()
    assert abs(t_sensor.sense(0.75) - 0.75) < 1e-6

    touch = TouchSensor()
    assert touch.sense(True) == 1.0
    assert touch.contact_active
