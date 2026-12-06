# Tests for sensory primitives.

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from emergent_body_ai.sensors import ChemicalSensor, TemperatureSensor, TouchSensor


def test_chemical_sensor() -> None:
    sensor = ChemicalSensor()
    foods = [(5.0, 5.0)]
    signal_far = sensor.sense(0.0, 0.0, foods)
    signal_near = sensor.sense(4.9, 5.0, foods)
    assert signal_near > signal_far


def test_temperature_and_touch_sensors() -> None:
    t_sensor = TemperatureSensor()
    assert abs(t_sensor.sense(0.75) - 0.75) < 1e-6

    touch = TouchSensor()
    assert touch.sense(True) == 1.0
    assert touch.contact_active
