# Tests for multi-segment body and muscle primitives.

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from emergent_body_ai.body import WormBody, AntagonistMuscle


def test_worm_body_initialization() -> None:
    body = WormBody(num_segments=3)
    assert len(body.segments) == 3
    assert len(body.muscles) == 2


def test_antagonist_muscle_torque() -> None:
    muscle = AntagonistMuscle(activation_left=0.2, activation_right=0.8)
    assert abs(muscle.net_torque() - 0.6) < 1e-6


def test_worm_kinematics_update() -> None:
    body = WormBody(num_segments=3)
    initial_x = body.segments[0].x
    body.update_kinematics(forward_thrust=1.0, steering=0.1)
    assert body.segments[0].x != initial_x
    assert len(body.segments) == 3
