"""Tests for 2D environment and Phase 0 foraging/reproduction baseline."""

import random
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT))

from emergent_body_ai.environment import Environment2D, EnvironmentConfig, NutrientSource
from experiments.run_phase0 import run_simulation


def test_environment_gradient_and_forage() -> None:
    env = Environment2D(config=EnvironmentConfig(width=10.0, height=10.0))
    env.nutrients = [NutrientSource(x=5.0, y=5.0, amount=0.35, radius=1.0)]
    dx, dy, intensity = env.chemical_gradient_at(2.0, 5.0)
    assert abs(dx - 1.0) < 1e-9
    assert abs(dy) < 1e-9
    assert intensity > 0.0

    assert env.forage(2.0, 5.0, reach=1.0) == 0.0
    gained = env.forage(4.5, 5.0, reach=1.0)
    assert abs(gained - 0.35) < 1e-9
    assert len(env.nutrients) == 0


def test_environment_spawn_and_temperature() -> None:
    env = Environment2D(config=EnvironmentConfig(width=20.0, height=20.0, max_nutrients=5))
    env.spawn_nutrients(random.Random(123))
    assert len(env.nutrients) == 5
    assert env.temperature_at(0.0, 0.0) < env.temperature_at(20.0, 0.0)


def test_phase0_simulation_achieves_reproduction() -> None:
    metrics = run_simulation(seed=42, steps=400)
    assert metrics["total_births"] > 0
    assert metrics["max_generation"] >= 1
    assert metrics["final_population"] > 0
