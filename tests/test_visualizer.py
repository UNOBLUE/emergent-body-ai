# Tests for SVG visualization utility.

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from emergent_body_ai.visualizer import render_trajectory_svg


def test_render_trajectory_svg() -> None:
    traj = [
        {"x": 0.0, "y": 0.0},
        {"x": 5.0, "y": 5.0},
        {"x": 10.0, "y": 10.0},
    ]
    foods = [(2.0, 2.0), (8.0, 8.0)]
    svg = render_trajectory_svg(traj, world_width=10.0, world_height=10.0, food_positions=foods)

    assert "<svg" in svg
    assert "</svg>" in svg
    assert "polyline" in svg
    assert "#007bff" in svg
    assert "#28a745" in svg
