"""Test for Phase 0 experiment script."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "experiments"))

from run_phase0 import run_simulation


def test_run_phase0_simulation() -> None:
    metrics = run_simulation(steps=50)
    assert metrics["final_step"] > 0
    assert "final_energy" in metrics
