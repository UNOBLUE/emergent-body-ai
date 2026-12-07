# Tests for the simple neural/heuristic controller.

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from emergent_body_ai.controller import SimpleNeuralController


def test_controller_action() -> None:
    controller = SimpleNeuralController(weight_chem=1.0, weight_touch=0.5)
    thrust, steering = controller.compute_action(chem_signal=0.8, temp_signal=0.5, touch_signal=0.0)
    assert thrust > 0.0
    assert abs(steering - 0.8) < 1e-6

    thrust_touch, steering_touch = controller.compute_action(chem_signal=0.8, temp_signal=0.5, touch_signal=1.0)
    assert steering_touch < steering
