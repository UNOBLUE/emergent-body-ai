"""Tests for separate Type A / Type B odor discrimination channels."""

from __future__ import annotations

import random

from emergent_body_ai.body import SegmentedBody
from emergent_body_ai.environment import Environment2D, EnvironmentConfig, NutrientSource
from emergent_body_ai.genome import Genome
from emergent_body_ai.physiology import HomeostaticState, PhysiologyConfig
from emergent_body_ai.sensors import BodySensors


def test_dual_odor_separates_type_a_and_type_b_directions() -> None:
    cfg = EnvironmentConfig(width=80.0, height=50.0, max_nutrients=0, reversible_food_cues=True)
    env = Environment2D(config=cfg)
    # Heading = 0 (+x): Type A on left (+y), Type B on right (-y)
    env.nutrients = [
        NutrientSource(x=40.0, y=30.0, amount=0.5, cue_type=0),
        NutrientSource(x=40.0, y=20.0, amount=0.5, cue_type=1),
    ]
    body = SegmentedBody(x=40.0, y=25.0, heading=0.0, num_segments=4)
    state = HomeostaticState(energy=0.6, temperature=0.5, integrity=1.0)
    g = Genome.random(random.Random(9), num_segments=4, num_neurons=8, num_inputs=20)

    vec = BodySensors.sense_with_remote(body, env, state, g, [], PhysiologyConfig())
    assert len(vec) == 25
    # Type A (ch 0-2): positive intensity, positive lateral (+left)
    assert vec[0] > 0.0
    assert vec[1] > 0.0
    # Type B (ch 17-19): positive intensity, negative lateral (-right)
    assert vec[17] > 0.0
    assert vec[18] < 0.0
