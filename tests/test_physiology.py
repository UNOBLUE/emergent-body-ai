"""Smoke tests for homeostatic physiology primitives."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from emergent_body_ai.physiology import HomeostaticState, PhysiologyConfig


def test_metabolism_depletes_energy_and_advances_age() -> None:
    cfg = PhysiologyConfig(basal_metabolism=0.01, max_age=100)
    state = HomeostaticState(energy=0.5)
    state.step_metabolism(movement_cost=0.02, config=cfg)
    assert state.age == 1
    assert abs(state.energy - 0.47) < 1e-9


def test_reproduction_requires_surplus_energy() -> None:
    cfg = PhysiologyConfig(reproduction_energy_threshold=0.85, reproduction_cost=0.40)
    state = HomeostaticState(energy=0.60)
    assert not state.can_reproduce(cfg)
    assert not state.reproduce(cfg)

    state.energy = 0.90
    assert state.can_reproduce(cfg)
    assert state.reproduce(cfg)
    assert state.offspring_count == 1
    assert abs(state.energy - 0.50) < 1e-9
