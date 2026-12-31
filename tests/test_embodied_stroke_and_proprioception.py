"""Tests for appendage stroke/recovery physics and minimal proprioception."""

from __future__ import annotations

import random

from emergent_body_ai.body import SegmentedBody
from emergent_body_ai.environment import Environment2D, EnvironmentConfig
from emergent_body_ai.genome import Genome
from emergent_body_ai.physiology import HomeostaticState, PhysiologyConfig
from emergent_body_ai.sensors import BodySensors


def test_alternating_appendage_stroke_beats_static_hold() -> None:
    body_hold = SegmentedBody(
        x=10.0,
        y=10.0,
        heading=0.0,
        num_segments=4,
        appendage_type="limb",
        appendage_development=1.0,
    )
    body_alt = SegmentedBody(
        x=10.0,
        y=10.0,
        heading=0.0,
        num_segments=4,
        appendage_type="limb",
        appendage_development=1.0,
    )

    neutral = [0.5, 0.5, 0.5]
    for t in range(30):
        body_hold.step_physics(neutral, neutral, viscosity=0.45, ground_friction=0.8, gravity=0.4, appendage_drive=(1.0, 1.0))
        alt_drive = (1.0, 0.0) if (t % 2 == 0) else (0.0, 1.0)
        body_alt.step_physics(neutral, neutral, viscosity=0.45, ground_friction=0.8, gravity=0.4, appendage_drive=alt_drive)

    assert body_hold.app_fatigue > body_alt.app_fatigue
    assert body_alt.total_distance > body_hold.total_distance


def test_sense_with_remote_appends_proprioception_channels() -> None:
    cfg = EnvironmentConfig(width=80.0, height=50.0, max_nutrients=0, obstacle_count=0)
    env = Environment2D(config=cfg)
    body = SegmentedBody(
        x=20.0,
        y=25.0,
        heading=0.0,
        num_segments=4,
        appendage_type="limb",
        appendage_development=1.0,
    )
    state = HomeostaticState(energy=0.6, temperature=0.5, integrity=1.0)
    phys = PhysiologyConfig()
    g = Genome.random(random.Random(3), num_segments=4, num_neurons=8, num_inputs=16)

    for _ in range(10):
        body.step_physics([0.9, 0.9, 0.9], [0.1, 0.1, 0.1], appendage_drive=(1.0, 1.0))

    vec = BodySensors.sense_with_remote(body, env, state, g, [], phys)
    assert len(vec) == 17
    mean_bend_norm, speed_norm, app_fatigue = vec[13], vec[14], vec[15]
    assert -1.0 <= mean_bend_norm <= 1.0 and mean_bend_norm > 0.0
    assert 0.0 <= speed_norm <= 1.0 and speed_norm > 0.0
    assert 0.0 <= app_fatigue <= 1.0 and app_fatigue > 0.0
