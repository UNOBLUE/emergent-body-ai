"""Tests for Phase 1 genome, segmented body, sensors, CTRNN, and evolution loop."""

import math
import random
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT))

from emergent_body_ai.body import SegmentedBody
from emergent_body_ai.environment import Environment2D, EnvironmentConfig, NutrientSource
from emergent_body_ai.genome import Genome, LineageTracker, genetic_diversity
from emergent_body_ai.nervous_system import CTRNN
from emergent_body_ai.physiology import HomeostaticState
from emergent_body_ai.sensors import BodySensors
from experiments.run_phase1 import run_phase1_simulation


def test_genome_mutation_and_diversity() -> None:
    rng = random.Random(10)
    g1 = Genome.random(rng, num_segments=4, num_neurons=6, num_inputs=7)
    g2 = g1.mutate(rng, mutation_rate=0.8, mutation_std=0.3)

    assert g1 is not g2
    assert g1.to_vector() != g2.to_vector()
    assert 3 <= g2.num_segments <= 5
    assert len(g2.output_weights) == (g2.num_segments - 1) * 2
    assert genetic_diversity([g1, g2]) > 0.0


def test_lineage_tracker() -> None:
    tracker = LineageTracker()
    tracker.register_birth(1, parent_id=None, generation=0, step=0)
    tracker.register_birth(2, parent_id=1, generation=1, step=5)
    tracker.register_birth(3, parent_id=None, generation=0, step=0)
    assert tracker.active_lineages([2, 3]) == 2
    tracker.register_death(3, step=10)
    assert tracker.active_lineages([2]) == 1


def test_segmented_body_undulation_propulsion() -> None:
    body = SegmentedBody(x=10.0, y=10.0, heading=0.0, num_segments=4, segment_length=0.4)
    assert len(body.segment_positions()) == 4

    # Alternating left/right muscle activation generates undulatory propulsion
    for tick in range(20):
        phase = math.sin(tick * 0.6)
        left = [0.8 if phase > 0 else 0.2] * 3
        right = [0.2 if phase > 0 else 0.8] * 3
        _, _, cost = body.step_physics(left, right, muscle_strength=1.2, dt=0.1)
        assert cost > 0.0

    assert body.total_distance > 0.5


def test_body_sensors_egocentric_projection_and_wall_contact() -> None:
    env = Environment2D(config=EnvironmentConfig(width=20.0, height=20.0))
    env.nutrients = [NutrientSource(x=10.0, y=12.0, amount=0.35)]
    genome = Genome.random(random.Random(3))
    state = HomeostaticState(energy=0.5, temperature=0.6)

    # Facing +x (heading=0), nutrient at (10, 12) is to the left (+y)
    body_center = SegmentedBody(x=10.0, y=10.0, heading=0.0)
    vec = BodySensors.sense(body_center, env, state, genome)
    assert len(vec) == 7
    assert vec[1] > 0.0  # chem_lateral > 0 on left
    assert vec[5] == 0.0  # wall_contact == 0 in center

    body_wall = SegmentedBody(x=0.2, y=10.0, heading=0.0)
    vec_wall = BodySensors.sense(body_wall, env, state, genome)
    assert vec_wall[5] > 0.5  # wall_contact activates near boundary


def test_ctrnn_dynamics_and_motor_outputs() -> None:
    genome = Genome.random(random.Random(5), num_segments=4, num_neurons=6, num_inputs=7)
    ctrnn = CTRNN(genome=genome)
    rates = ctrnn.step([0.5, -0.3, 0.2, 0.1, 0.0, 0.0, 0.2], dt=0.1)
    assert len(rates) == 6
    assert all(0.0 < r < 1.0 for r in rates)

    left, right = ctrnn.motor_outputs(num_segments=4)
    assert len(left) == 3 and len(right) == 3
    assert all(0.0 < v < 1.0 for v in left + right)


def test_phase1_simulation_runs_and_evolves() -> None:
    result = run_phase1_simulation(seed=42, steps=500, initial_population=30, max_population=40)
    metrics = result["metrics"]
    assert metrics["final_population"] > 0
    assert metrics["total_births"] > 0
    assert metrics["max_generation"] >= 1
    assert metrics["mean_distance_traveled"] > 0.0
    assert not math.isnan(metrics["mean_homeostatic_drive"])
