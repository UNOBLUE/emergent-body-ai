"""Tests for 2D environment and Phase 0 foraging/reproduction baseline."""

import random
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT))

from emergent_body_ai.environment import Environment2D, EnvironmentConfig, NutrientSource
from emergent_body_ai.selection import select_survivors
from emergent_body_ai.visualization import render_simulation_svg
from experiments.run_phase0 import run_simulation, run_simulation_with_history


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


def test_environment_sense_at_provides_chemical_and_thermal_inputs() -> None:
    env = Environment2D(config=EnvironmentConfig(width=20.0, height=20.0, temp_gradient_x=0.02))
    env.nutrients = [NutrientSource(x=12.0, y=10.0, amount=0.35, radius=1.0)]
    reading = env.sense_at(10.0, 10.0)
    assert abs(reading.chemical_dx - 1.0) < 1e-9
    assert reading.chemical_intensity > 0.0
    assert abs(reading.ambient_temperature - 0.5) < 1e-9
    assert abs(reading.temp_gradient_x - 0.02) < 1e-9


def test_select_survivors_is_fitness_biased_and_order_independent() -> None:
    rng = random.Random(7)
    # Place low-fitness candidates at the front and high-fitness candidates at the back
    candidates = [("low", 0.05)] * 20 + [("high", 5.0)] * 5
    selected = select_survivors(candidates, max_population=5, fitness_fn=lambda x: x[1], rng=rng)
    assert len(selected) == 5
    high_count = sum(1 for label, _ in selected if label == "high")
    assert high_count >= 4


def test_phase0_history_and_svg_visualization() -> None:
    result = run_simulation_with_history(seed=42, steps=80)
    snapshots = result["snapshots"]
    traces = result["traces"]
    nutrients = result["nutrients"]
    assert len(snapshots) > 0
    assert len(traces) > 0
    svg = render_simulation_svg(snapshots=snapshots, traces=traces, nutrients=nutrients)
    assert svg.startswith("<svg ")
    assert "</svg>" in svg
    assert "<polyline" in svg
