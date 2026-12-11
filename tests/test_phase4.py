"""Tests for Phase 4 morphology-brain co-evolution, MAP-Elites, predation, and biome scaffolding."""

import math
import random
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT))

from emergent_body_ai.body import SegmentedBody
from emergent_body_ai.diversity import MAPElitesArchive, resolve_predation
from emergent_body_ai.environment import Environment2D, EnvironmentConfig
from emergent_body_ai.genome import Genome
from emergent_body_ai.physiology import HomeostaticState
from emergent_body_ai.sensors import BodySensors
from experiments.run_phase4 import run_phase4_simulation


def test_morphology_mutation_and_appendage_physics() -> None:
    rng = random.Random(15)
    g = Genome.random(rng, num_segments=4, num_neurons=6, num_inputs=9)
    mutated = g.mutate(rng, mutation_rate=1.0, mutate_morphology=True, max_segments=7)
    assert 3 <= mutated.num_segments <= 7
    assert mutated.morphological_complexity() > 0.0

    # Fin excels in water (low friction), limb excels on land (high friction)
    fin_water = SegmentedBody(x=0.0, y=0.0, appendage_type="fin")
    limb_water = SegmentedBody(x=0.0, y=0.0, appendage_type="limb")
    fin_land = SegmentedBody(x=0.0, y=0.0, appendage_type="fin")
    limb_land = SegmentedBody(x=0.0, y=0.0, appendage_type="limb")

    for tick in range(10):
        phase = math.sin(tick * 0.6)
        l = [0.8 if phase > 0 else 0.2] * 3
        r = [0.2 if phase > 0 else 0.8] * 3
        fin_water.step_physics(l, r, viscosity=0.85, ground_friction=0.0)
        limb_water.step_physics(l, r, viscosity=0.85, ground_friction=0.0)
        fin_land.step_physics(l, r, viscosity=0.25, ground_friction=0.75, gravity=0.7)
        limb_land.step_physics(l, r, viscosity=0.25, ground_friction=0.75, gravity=0.7)

    assert fin_water.total_distance > limb_water.total_distance
    assert limb_land.total_distance > fin_land.total_distance


def test_map_elites_archive_coverage_and_replacement() -> None:
    rng = random.Random(22)
    archive = MAPElitesArchive(bins_x=5, bins_y=5)
    g1 = Genome.random(rng)
    g2 = Genome.random(rng)

    assert archive.update(g1, fitness=0.5, desc_x=0.1, desc_y=0.1)
    assert not archive.update(g2, fitness=0.3, desc_x=0.1, desc_y=0.1)
    assert archive.update(g2, fitness=0.9, desc_x=0.1, desc_y=0.1)
    assert archive.update(g1, fitness=0.7, desc_x=0.8, desc_y=0.8)
    assert abs(archive.coverage() - (2.0 / 25.0)) < 1e-9
    assert abs(archive.qd_score() - 1.6) < 1e-9
    assert archive.sample_genome(rng) is not None


def test_predation_and_biome_transitions() -> None:
    pred_state = HomeostaticState(energy=0.5)
    prey_state = HomeostaticState(energy=0.6, integrity=1.0)
    gained = resolve_predation(
        predator_size=2.4,
        predator_trait=0.8,
        predator_state=pred_state,
        prey_size=1.0,
        prey_armor=0.1,
        prey_state=prey_state,
    )
    assert gained > 0.0
    assert pred_state.energy > 0.5
    assert prey_state.integrity < 1.0

    env = Environment2D(config=EnvironmentConfig())
    env.set_biome("land")
    assert env.config.biome == "land"
    assert env.config.ground_friction > 0.5
    assert env.config.desiccation_hazard > 0.0


def test_social_sensors_return_9_dims() -> None:
    env = Environment2D(config=EnvironmentConfig())
    g = Genome.random(random.Random(4), num_inputs=9)
    body = SegmentedBody(x=10.0, y=10.0, heading=0.0, num_segments=4, body_width=0.25)
    state = HomeostaticState()
    vec = BodySensors.sense_with_social(
        body=body,
        env=env,
        state=state,
        genome=g,
        neighbors=[(10.0, 12.0, 2.0)],
    )
    assert len(vec) == 9
    assert vec[7] > 0.0  # neighbor on the left
    assert vec[8] > 0.0  # neighbor larger than self


def test_phase4_simulation_completes_scaffolding() -> None:
    result = run_phase4_simulation(seed=42, steps=600, initial_population=30, max_population=40)
    metrics = result["metrics"]
    assert metrics["final_biome"] == "land"
    assert metrics["final_population"] > 0
    assert metrics["total_births"] > 0
    assert metrics["map_elites_coverage"] > 0.04
