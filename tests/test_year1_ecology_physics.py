"""Tests for Year-1 non-arbitrary ecological/physics updates (stealth, rest, dilution)."""

from __future__ import annotations

import random

from emergent_body_ai.body import SegmentedBody
from emergent_body_ai.environment import Environment2D, EnvironmentConfig, Obstacle
from emergent_body_ai.genome import Genome
from emergent_body_ai.physiology import HomeostaticState, PhysiologyConfig
from emergent_body_ai.sensors import BodySensors


def test_motion_coupled_remote_detection_and_3tuple_compat() -> None:
    cfg = EnvironmentConfig(width=80.0, height=50.0, max_nutrients=0, obstacle_count=0)
    env = Environment2D(config=cfg)
    body = SegmentedBody(x=20.0, y=25.0, heading=0.0, num_segments=4)
    state = HomeostaticState(energy=0.6, temperature=0.5, integrity=1.0)
    g = Genome.random(random.Random(5), num_segments=4, num_neurons=8, num_inputs=20)
    g.head_specialization = 0.2  # eff_vision_range = 18.0

    # Target at distance ~13.6, slightly left (+y):
    # stationary (speed=0.0) has ag_vr = 18.0 * 0.55 = 9.9 -> invisible (0.0)
    # moving (speed=1.0) has ag_vr = 18.0 -> visible (!= 0.0)
    v_still = BodySensors.sense_with_remote(
        body, env, state, g, [(33.0, 29.0, 2.5, 0.0)], PhysiologyConfig(), vision_range=18.0
    )
    v_move = BodySensors.sense_with_remote(
        body, env, state, g, [(33.0, 29.0, 2.5, 1.0)], PhysiologyConfig(), vision_range=18.0
    )
    v_3tup = BodySensors.sense_with_remote(
        body, env, state, g, [(33.0, 29.0, 2.5)], PhysiologyConfig(), vision_range=18.0
    )
    assert v_still[11] == 0.0
    assert v_move[11] != 0.0
    assert v_3tup[11] == v_move[11]


def test_resting_appendages_recover_fatigue_faster() -> None:
    b_rest = SegmentedBody(x=10.0, y=10.0, heading=0.0, num_segments=4, appendage_type="limb", appendage_development=1.0)
    b_mild = SegmentedBody(x=10.0, y=10.0, heading=0.0, num_segments=4, appendage_type="limb", appendage_development=1.0)
    b_rest.app_fatigue = 0.8
    b_mild.app_fatigue = 0.8
    neutral = [0.5, 0.5, 0.5]
    b_rest.step_physics(neutral, neutral, appendage_drive=(0.0, 0.0))
    b_mild.step_physics(neutral, neutral, appendage_drive=(0.25, 0.25))
    assert b_rest.app_fatigue < b_mild.app_fatigue


def test_group_dilution_reduces_predation_damage() -> None:
    from emergent_body_ai.diversity import resolve_predation

    pred_solo = HomeostaticState(energy=0.8, integrity=1.0)
    prey_solo = HomeostaticState(energy=0.8, integrity=1.0)
    gain_solo = resolve_predation(2.5, 0.8, pred_solo, 1.5, 0.2, prey_solo, prey_nearby_allies=0)

    pred_grp = HomeostaticState(energy=0.8, integrity=1.0)
    prey_grp = HomeostaticState(energy=0.8, integrity=1.0)
    gain_grp = resolve_predation(2.5, 0.8, pred_grp, 1.5, 0.2, prey_grp, prey_nearby_allies=4)

    assert gain_solo > 0.0
    assert prey_grp.integrity > prey_solo.integrity
    assert gain_grp <= gain_solo


def test_social_physics_closing_speed_crowd_and_similarity() -> None:
    cfg = EnvironmentConfig(width=80.0, height=50.0, max_nutrients=0, obstacle_count=0)
    env = Environment2D(config=cfg)
    body = SegmentedBody(x=20.0, y=25.0, heading=0.0, num_segments=4, appendage_type="limb", appendage_development=0.8)
    state = HomeostaticState(energy=0.6, temperature=0.5, integrity=1.0)
    g = Genome.random(random.Random(7), num_segments=4, num_neurons=8, num_inputs=23)
    same_sig = body.observable_signature()
    diff_sig = (7.0 / 7.0, 1.0, 1.0, 0.0, 0.0)

    # Neighbor directly ahead (+x) approaching (-vx) vs receding (+vx)
    v_approach = BodySensors.sense_with_remote(
        body, env, state, g, [(28.0, 25.0, 1.5, 1.0, -1.0, 0.0, same_sig)], PhysiologyConfig(), vision_range=18.0
    )
    v_recede = BodySensors.sense_with_remote(
        body, env, state, g, [(28.0, 25.0, 1.5, 1.0, 1.0, 0.0, diff_sig)], PhysiologyConfig(), vision_range=18.0
    )
    assert len(v_approach) == 23
    assert v_approach[20] > 0.0
    assert v_recede[20] < 0.0
    assert v_approach[22] > 0.0
    assert v_recede[22] < 0.0

    # Multiple visible neighbors increase crowd density (ch 21); occluded ones are ignored
    neighbors_crowd = [
        (24.0, 25.0, 1.0, 0.8, 0.0, 0.0, same_sig),
        (23.0, 27.0, 1.0, 0.8, 0.0, 0.0, same_sig),
        (17.0, 25.0, 1.0, 0.8, 0.0, 0.0, same_sig),  # behind within 6.0
    ]
    v_one = BodySensors.sense_with_remote(
        body, env, state, g, [neighbors_crowd[0]], PhysiologyConfig(), vision_range=18.0
    )
    v_many = BodySensors.sense_with_remote(
        body, env, state, g, neighbors_crowd, PhysiologyConfig(), vision_range=18.0
    )
    assert v_many[21] > v_one[21] > 0.0

    env.obstacles.append(Obstacle(x=24.0, y=25.0, radius=1.2))
    v_occ = BodySensors.sense_with_remote(
        body, env, state, g, [(28.0, 25.0, 1.5, 1.0, -1.0, 0.0, same_sig)], PhysiologyConfig(), vision_range=18.0
    )
    assert v_occ[20] == 0.0
    assert v_occ[21] == 0.0
    assert v_occ[22] == 0.0


def test_continuous_motion_weighted_interference_in_predation() -> None:
    from emergent_body_ai.diversity import resolve_predation

    pred_stat = HomeostaticState(energy=0.8, integrity=1.0)
    prey_stat = HomeostaticState(energy=0.8, integrity=1.0)
    resolve_predation(2.5, 0.8, pred_stat, 1.5, 0.2, prey_stat, prey_nearby_allies=3 * 0.35)

    pred_move = HomeostaticState(energy=0.8, integrity=1.0)
    prey_move = HomeostaticState(energy=0.8, integrity=1.0)
    resolve_predation(2.5, 0.8, pred_move, 1.5, 0.2, prey_move, prey_nearby_allies=3 * 1.0)

    assert prey_move.integrity > prey_stat.integrity
