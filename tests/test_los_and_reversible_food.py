"""Tests for visual line-of-sight occlusion and reversible two-type food cues."""

from __future__ import annotations

import random

from emergent_body_ai.body import SegmentedBody
from emergent_body_ai.environment import Environment2D, EnvironmentConfig, NutrientSource, Obstacle
from emergent_body_ai.genome import Genome
from emergent_body_ai.physiology import HomeostaticState, PhysiologyConfig
from emergent_body_ai.sensors import BodySensors


def test_line_of_sight_occludes_remote_nutrient() -> None:
    cfg = EnvironmentConfig(width=80.0, height=50.0, max_nutrients=0, obstacle_count=0)
    env = Environment2D(config=cfg)
    env.nutrients.append(NutrientSource(x=30.0, y=25.0, amount=0.5, cue_type=0))
    body = SegmentedBody(x=20.0, y=25.0, heading=0.0, num_segments=4)
    state = HomeostaticState(energy=0.6, temperature=0.5, integrity=1.0)
    g = Genome.random(random.Random(1), num_segments=4, num_neurons=8, num_inputs=17)

    # Clear line of sight sees nutrient and its cue type (+1.0)
    v_clear = BodySensors.sense_with_remote(body, env, state, g, [], PhysiologyConfig())
    assert len(v_clear) == 17
    assert v_clear[9] > 0.0
    assert v_clear[16] == 1.0

    # Obstacle directly between body and nutrient occludes vision
    env.obstacles.append(Obstacle(x=25.0, y=25.0, radius=1.2))
    assert not env.has_line_of_sight(20.0, 25.0, 30.0, 25.0)
    v_blocked = BodySensors.sense_with_remote(body, env, state, g, [], PhysiologyConfig())
    assert v_blocked[9] == 0.0
    assert v_blocked[16] == 0.0


def test_reversible_food_cues_flip_reward_polarity() -> None:
    cfg = EnvironmentConfig(width=40.0, height=40.0, max_nutrients=0, reversible_food_cues=True)
    env = Environment2D(config=cfg)

    env.nutrients = [NutrientSource(x=10.0, y=10.0, amount=0.5, cue_type=0)]
    gain_a_pos = env.forage(10.0, 10.0)
    env.nutrients = [NutrientSource(x=10.0, y=10.0, amount=0.5, cue_type=1)]
    gain_b_pos = env.forage(10.0, 10.0)
    assert gain_a_pos > 0.4
    assert gain_b_pos < 0.0

    env.flip_food_value_polarity()
    env.nutrients = [NutrientSource(x=10.0, y=10.0, amount=0.5, cue_type=0)]
    gain_a_neg = env.forage(10.0, 10.0)
    env.nutrients = [NutrientSource(x=10.0, y=10.0, amount=0.5, cue_type=1)]
    gain_b_neg = env.forage(10.0, 10.0)
    assert gain_a_neg < 0.0
    assert gain_b_neg > 0.4
