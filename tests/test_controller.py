# Tests for the simple neural/heuristic controller.

from __future__ import annotations

from emergent_body_ai.controller import SimpleNeuralController


def test_controller_action() -> None:
    controller = SimpleNeuralController(weight_chem=1.0, weight_touch=0.5)
    thrust, steering = controller.compute_action(chem_signal=0.8, temp_signal=0.5, touch_signal=0.0)
    assert thrust > 0.0
    assert abs(steering - 0.0) < 1e-6

    thrust_touch, steering_touch = controller.compute_action(chem_signal=0.8, temp_signal=0.5, touch_signal=1.0)
    assert steering_touch < steering


def test_controller_with_chem_steering() -> None:
    controller = SimpleNeuralController(weight_chem=1.0)
    _, steering = controller.compute_action(chem_signal=0.5, temp_signal=0.5, touch_signal=0.0, chem_steering=0.3)
    assert abs(steering - 0.3) < 1e-6
