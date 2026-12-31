"""Tests for Good Food Ratio and Occluded Memory Advantage metrics."""

from __future__ import annotations

import random

from emergent_body_ai.cognitive_eval import evaluate_occluded_memory
from emergent_body_ai.environment import Environment2D, EnvironmentConfig, NutrientSource
from emergent_body_ai.genome import Genome


def test_good_food_ratio_tracks_reversible_cues() -> None:
    env = Environment2D(config=EnvironmentConfig(width=40.0, height=40.0, max_nutrients=0, reversible_food_cues=True))
    assert env.good_food_ratio() == 0.5

    # Polarity +1: cue 0 good, cue 1 bad
    env.nutrients = [NutrientSource(x=10.0, y=10.0, amount=0.5, cue_type=0)]
    env.forage(10.0, 10.0)
    env.nutrients = [NutrientSource(x=10.0, y=10.0, amount=0.5, cue_type=0)]
    env.forage(10.0, 10.0)
    env.nutrients = [NutrientSource(x=10.0, y=10.0, amount=0.5, cue_type=1)]
    env.forage(10.0, 10.0)
    assert env.good_food_ratio() == round(2 / 3, 4)

    # Polarity -1: cue 1 good
    env.flip_food_value_polarity()
    env.nutrients = [NutrientSource(x=10.0, y=10.0, amount=0.5, cue_type=1)]
    env.forage(10.0, 10.0)
    assert env.good_food_ratio() == round(3 / 4, 4)


def test_evaluate_occluded_memory_returns_finite_advantage() -> None:
    rng = random.Random(21)
    genomes = [Genome.random(rng, num_segments=4, num_neurons=10, num_inputs=17) for _ in range(4)]
    res = evaluate_occluded_memory(genomes, seed=42, sample_limit=4)
    assert "occluded_memory_advantage" in res
    assert -2.0 <= res["occluded_memory_advantage"] <= 2.0


def test_apply_to_config_preserves_reversible_food_cues() -> None:
    from emergent_body_ai.controller import EnvironmentParameters

    base = EnvironmentConfig(width=80.0, height=50.0, spatial_biomes=True, reversible_food_cues=True)
    out = EnvironmentParameters().apply_to_config(base)
    assert out.reversible_food_cues is True
