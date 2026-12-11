"""Tests for Phase 3 sensory adaptation, neuromodulation, and dynamic environment shifts."""

import random
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT))

from emergent_body_ai.environment import Environment2D, EnvironmentConfig
from emergent_body_ai.genome import Genome
from emergent_body_ai.nervous_system import CTRNN
from emergent_body_ai.sensors import SensoryAdapter
from experiments.run_phase3 import run_phase3_comparison


def test_sensory_adapter_habituation_and_surprise() -> None:
    adapter = SensoryAdapter(num_channels=7)
    steady = [1.0, 0.0, 0.5, 0.0, 0.0, 0.0, 0.2]

    _, mag_first = adapter.adapt(steady, adaptation_rate=0.5)
    for _ in range(10):
        _, mag_later = adapter.adapt(steady, adaptation_rate=0.5)

    assert mag_first > mag_later
    assert mag_later < 0.02

    # Sudden stimulus jump triggers strong change signal
    _, mag_jump = adapter.adapt([2.5, 0.8, 0.5, 0.0, 0.0, 0.0, 0.2], adaptation_rate=0.5)
    assert mag_jump > 0.4

    adapter.reset()
    assert all(b == 0.0 for b in adapter.baseline)


def test_ctrnn_neuromodulation_switches_dynamics() -> None:
    genome = Genome.random(random.Random(7), plasticity_enabled=True)
    genome.neuromod_gain = 1.5
    inp = [0.6, -0.4, 0.2, 0.1, 0.0, 0.0, 0.3]

    b_dwell = CTRNN(genome=genome)
    b_roam = CTRNN(genome=genome)
    rates_dwell = b_dwell.step(inp, dt=0.1, neuromod_state=-1.0)
    rates_roam = b_roam.step(inp, dt=0.1, neuromod_state=1.0)

    assert rates_dwell != rates_roam


def test_environment_shift_changes_gradient_and_nutrients() -> None:
    rng = random.Random(9)
    env = Environment2D(config=EnvironmentConfig(temp_gradient_x=0.015, max_nutrients=8))
    env.spawn_nutrients(rng)
    before = [(n.x, n.y) for n in env.nutrients]
    env.shift_environment(rng, new_temp_gradient_x=-0.015, relocate_fraction=0.5)
    after = [(n.x, n.y) for n in env.nutrients]

    assert env.config.temp_gradient_x == -0.015
    assert before != after


def test_phase3_comparison_runs_all_conditions() -> None:
    results = run_phase3_comparison(seed=42, steps=450)
    assert set(results.keys()) == {
        "1_baseline_fixed",
        "2_plasticity_only",
        "3_neuromod_adaptation",
        "4_neuromod_ablated",
    }
    m3 = results["3_neuromod_adaptation"]["metrics"]
    assert m3["final_population"] > 0
    assert m3["total_births"] > 0
    assert m3["spatial_coverage"] > 0.2
