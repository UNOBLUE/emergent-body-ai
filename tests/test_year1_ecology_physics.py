"""Tests for Year-1 non-arbitrary ecological/physics updates (stealth, rest, dilution)."""

from __future__ import annotations

import math
import random
import sys
from pathlib import Path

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
    assert len(v_approach) == 28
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


def test_evaluate_swarming_step_distinguishes_parallel_flock_milling_and_dispersed() -> None:
    from emergent_body_ai.diversity import evaluate_swarming_step

    sig_a = (4.0 / 7.0, 0.5, 0.2, 0.5, 1.0)
    sig_b = (7.0 / 7.0, 1.0, 0.9, 0.0, 0.0)

    # Parallel nearby kin morphs
    hits, total, exp_p, cos_sum, cos_cnt = evaluate_swarming_step(
        [(10.0, 10.0, 1.0, 0.0, sig_a), (12.0, 10.0, 1.0, 0.0, sig_a), (11.0, 11.5, 0.9, 0.1, sig_a)],
        arena_width=80.0,
        arena_height=50.0,
    )
    assert hits / total == 1.0
    assert (hits - exp_p) / total > 0.5
    assert cos_sum / cos_cnt > 0.95

    # Anti-parallel nearby kin morphs
    hits, total, exp_p, cos_sum, cos_cnt = evaluate_swarming_step(
        [(10.0, 10.0, 1.0, 0.0, sig_a), (12.0, 10.0, -1.0, 0.0, sig_a)],
        arena_width=80.0,
        arena_height=50.0,
    )
    assert hits / total == 1.0
    assert (hits - exp_p) / total > 0.5
    assert cos_sum / cos_cnt < -0.95

    # Nearby morphologically dissimilar agents (diff > 0.15)
    hits, total, _, _, cos_cnt = evaluate_swarming_step(
        [(10.0, 10.0, 1.0, 0.0, sig_a), (11.0, 10.0, 1.0, 0.0, sig_b)],
        arena_width=80.0,
        arena_height=50.0,
    )
    assert hits / total == 0.0
    assert cos_cnt == 0


def test_daily_cycle_exposes_swarming_metrics_and_continuous_polarity(tmp_path: Path) -> None:
    root = Path(__file__).resolve().parent.parent
    sys.path.insert(0, str(root / "scripts"))
    from run_daily_evolution import run_daily_cycle

    cp_path = tmp_path / "evolution_checkpoint.json"
    res1 = run_daily_cycle(cp_path, epochs=2, epoch_steps=30, seed_base=42)
    res2 = run_daily_cycle(cp_path, epochs=2, epoch_steps=30, seed_base=42)
    for res in (res1, res2):
        s = res["summary"]
        for key in ("kin_proximity_rate", "kin_clustering_excess", "parallel_alignment"):
            assert key in s
            assert math.isfinite(float(s[key]))


def test_continuous_spatial_food_cues_coexist_across_space_and_glide_smoothly() -> None:
    from emergent_body_ai.controller import EnvironmentParameters
    from emergent_body_ai.environment import NutrientSource

    cfg = EnvironmentConfig(
        width=80.0,
        height=50.0,
        max_nutrients=0,
        nutrient_energy=0.5,
        reversible_food_cues=True,
        continuous_spatial_food_cues=True,
    )
    env = Environment2D(config=cfg)
    env.food_season_phase = 0.0

    pos_a_point = None
    pos_b_point = None
    ecotone_point = None
    for ix in range(1, 20):
        x = ix * 4.0
        for iy in range(1, 12):
            y = iy * 4.0
            aff = env.food_cue_affinity_at(x, y)
            if aff > 0.5 and pos_a_point is None:
                pos_a_point = (x, y)
            if aff < -0.5 and pos_b_point is None:
                pos_b_point = (x, y)
            if abs(aff) < 0.15 and ecotone_point is None:
                ecotone_point = (x, y)

    assert pos_a_point is not None and pos_b_point is not None and ecotone_point is not None

    # Type A ripe region favors cue_type=0 and off-season cue_type=1 carries mild cost
    ax, ay = pos_a_point
    env.nutrients = [NutrientSource(x=ax, y=ay, amount=0.5, cue_type=0)]
    ga0 = env.forage(ax, ay)
    env.nutrients = [NutrientSource(x=ax, y=ay, amount=0.5, cue_type=1)]
    ga1 = env.forage(ax, ay)
    assert ga0 > 0.25 and ga0 > ga1 and ga1 < 0.0

    # Type B ripe region favors cue_type=1 and off-season cue_type=0 carries mild cost
    bx, by = pos_b_point
    env.nutrients = [NutrientSource(x=bx, y=by, amount=0.5, cue_type=0)]
    gb0 = env.forage(bx, by)
    env.nutrients = [NutrientSource(x=bx, y=by, amount=0.5, cue_type=1)]
    gb1 = env.forage(bx, by)
    assert gb1 > 0.25 and gb1 > gb0 and gb0 < 0.0

    # Ecotone region yields near-zero benign payoff for both types
    ex, ey = ecotone_point
    env.nutrients = [NutrientSource(x=ex, y=ey, amount=0.5, cue_type=0)]
    ge0 = env.forage(ex, ey)
    env.nutrients = [NutrientSource(x=ex, y=ey, amount=0.5, cue_type=1)]
    ge1 = env.forage(ex, ey)
    assert abs(ge0) < 0.20 and abs(ge1) < 0.20

    # Smooth temporal glide with no discontinuous jump
    before = env.food_cue_affinity_at(20.0, 25.0)
    env.advance_food_season(0.05)
    after = env.food_cue_affinity_at(20.0, 25.0)
    assert abs(after - before) <= 0.051

    assert EnvironmentParameters().apply_to_config(cfg).continuous_spatial_food_cues is True


def test_distinct_guild_patches_and_bipolar_aversive_plasticity() -> None:
    from emergent_body_ai.nervous_system import CTRNN

    rng = random.Random(42)
    env = Environment2D(
        config=EnvironmentConfig(
            width=80.0,
            height=50.0,
            max_nutrients=120,
            spatial_biomes=True,
            patchy_nutrients=True,
            reversible_food_cues=True,
            continuous_spatial_food_cues=True,
        )
    )
    env.spawn_nutrients(rng, max_spawn=120)
    dots: list[float] = []
    for _ in range(300):
        x, y = rng.uniform(2.0, 78.0), rng.uniform(2.0, 48.0)
        ax, ay, ai = env.chemical_gradient_at(x, y, cue_type=0)
        bx, by, bi = env.chemical_gradient_at(x, y, cue_type=1)
        if ai > 0.05 and bi > 0.05:
            dots.append(ax * bx + ay * by)
    assert len(dots) > 50
    assert (sum(dots) / len(dots)) < 0.65

    g = Genome.random(random.Random(12), num_segments=4, num_neurons=6, num_inputs=23, plasticity_enabled=True)
    g.learning_rate = 0.2
    g.homeostatic_mod_gain = 1.5
    g.hebbian_coeff = 1.0
    g.oja_decay = 0.0

    b_pos = CTRNN(genome=g.copy())
    b_mild = CTRNN(genome=g.copy())
    b_neg = CTRNN(genome=g.copy())
    inp = [1.0 if k % 2 == 0 else -1.0 for k in range(23)]
    b_pos.step(inp, dt=0.1)
    b_mild.step(inp, dt=0.1)
    b_neg.step(inp, dt=0.1)
    b_pos.apply_plasticity(modulator=0.8, dt=0.1)
    b_mild.apply_plasticity(modulator=-0.03, dt=0.1)
    b_neg.apply_plasticity(modulator=-0.8, dt=0.1)

    d_pos_in = b_pos.plastic_input_weights[0][0] - b_pos.genome.input_weights[0][0]
    d_mild_in = b_mild.plastic_input_weights[0][0] - b_mild.genome.input_weights[0][0]
    d_neg_in = b_neg.plastic_input_weights[0][0] - b_neg.genome.input_weights[0][0]
    assert d_pos_in != 0.0 and d_mild_in != 0.0 and d_neg_in != 0.0
    assert d_mild_in * d_pos_in > 0.0
    assert d_neg_in * d_pos_in < 0.0
    assert abs(d_neg_in) < abs(d_pos_in)


def test_symmetric_trophic_shift_allows_both_emergence_and_reversion() -> None:
    rng_up = random.Random(77)
    herb = Genome.random(rng_up, num_segments=4, num_neurons=8, num_inputs=23)
    herb.predation_trait = 0.05
    saw_pred = False
    curr = herb
    for _ in range(80):
        curr = curr.mutate(rng_up, mutation_rate=0.4, mutate_morphology=True)
        if curr.predation_trait >= 0.35:
            saw_pred = True
            break
    assert saw_pred

    rng_dn = random.Random(101)
    carn = Genome.random(rng_dn, num_segments=4, num_neurons=8, num_inputs=23)
    carn.predation_trait = 0.85
    saw_herb = False
    curr = carn
    for _ in range(80):
        curr = curr.mutate(rng_dn, mutation_rate=0.4, mutate_morphology=True)
        if curr.predation_trait < 0.35:
            saw_herb = True
            break
    assert saw_herb


def test_archive_sample_predator_genome_prefers_evolved_brain_size() -> None:
    from emergent_body_ai.diversity import MAPElitesArchive

    rng = random.Random(19)
    archive = MAPElitesArchive()
    herb = Genome.random(rng, num_segments=4, num_neurons=10, num_inputs=23)
    herb.predation_trait = 0.1
    archive.update(herb, fitness=1.0, desc_x=0.3, desc_y=0.1)
    assert archive.sample_predator_genome(rng, min_neurons=18) is None

    small_pred = Genome.random(rng, num_segments=4, num_neurons=5, num_inputs=13)
    small_pred.predation_trait = 0.55
    big_pred = Genome.random(rng, num_segments=5, num_neurons=24, num_inputs=23)
    big_pred.predation_trait = 0.65
    archive.update(small_pred, fitness=1.0, desc_x=0.2, desc_y=0.55)
    archive.update(big_pred, fitness=1.0, desc_x=0.8, desc_y=0.65)

    for _ in range(10):
        picked = archive.sample_predator_genome(rng, min_neurons=18)
        assert picked is not None
        assert picked.num_neurons == 24
        assert picked.predation_trait >= 0.35


def test_prey_digestibility_favors_herbivores_while_allowing_apex_predators() -> None:
    from emergent_body_ai.diversity import resolve_predation

    p_herb = HomeostaticState(energy=0.45, integrity=1.0)
    prey_h = HomeostaticState(energy=0.70, integrity=1.0)
    gain_from_herb = resolve_predation(2.8, 0.55, p_herb, 1.2, 0.1, prey_h, prey_trait=0.0)

    p_carn = HomeostaticState(energy=0.45, integrity=1.0)
    prey_c = HomeostaticState(energy=0.70, integrity=1.0)
    gain_from_carn = resolve_predation(2.8, 0.55, p_carn, 1.2, 0.1, prey_c, prey_trait=0.9)
    assert gain_from_herb > gain_from_carn > 0.0

    # Apex specialist digests carnivorous prey better than an omnivore
    p_apex = HomeostaticState(energy=0.45, integrity=1.0)
    prey_c2 = HomeostaticState(energy=0.70, integrity=1.0)
    gain_apex = resolve_predation(2.8, 0.95, p_apex, 1.2, 0.1, prey_c2, prey_trait=0.9)
    assert gain_apex > gain_from_carn


def test_null_benchmark_reports_net_energy_and_good_food_delta() -> None:
    from emergent_body_ai.cognitive_eval import evaluate_cognitive_suite, evaluate_vs_random_brain

    rng = random.Random(31)
    genomes = [Genome.random(rng, num_segments=4, num_neurons=10, num_inputs=25) for _ in range(4)]
    res = evaluate_vs_random_brain(genomes, seed=42, sample_limit=4, steps=40)
    assert "null_delta_net_energy" in res
    assert "null_delta_good_food" in res
    assert math.isfinite(res["null_delta_net_energy"])
    assert -1.0 <= res["null_delta_good_food"] <= 1.0

    suite = evaluate_cognitive_suite(genomes, seed=42)
    assert "null_delta_net_energy" in suite
    assert "null_delta_good_food" in suite


def test_ambient_signal_perception_and_drifting_current() -> None:
    from emergent_body_ai.controller import EnvironmentParameters

    cfg = EnvironmentConfig(
        width=80.0,
        height=50.0,
        max_nutrients=0,
        obstacle_count=0,
        spatial_biomes=True,
        current_strength=0.20,
    )
    env = Environment2D(config=cfg)
    assert EnvironmentParameters().apply_to_config(cfg).current_strength == 0.20
    # Non-zero current in marine, zero on dry land
    fx_m, fy_m = env.flow_at(10.0, 20.0, step=0)
    assert math.hypot(fx_m, fy_m) > 0.0
    assert env.flow_at(70.0, 20.0, step=0) == (0.0, 0.0)

    body = SegmentedBody(x=20.0, y=25.0, heading=0.0, num_segments=4)
    state = HomeostaticState(energy=0.6, temperature=0.5, integrity=1.0)
    g = Genome.random(random.Random(17), num_segments=4, num_neurons=8, num_inputs=25)
    sig = body.observable_signature()

    # Emitter directly behind-left (-x, +y) with signal=0.9 should be heard omnidirectionally
    v_hear = BodySensors.sense_with_remote(
        body, env, state, g, [(15.0, 30.0, 1.5, 0.5, 0.0, 0.0, sig, 0.9)], PhysiologyConfig()
    )
    assert v_hear[23] > 0.0
    assert v_hear[24] > 0.0

    # Obstacle occludes the signal
    env.obstacles.append(Obstacle(x=17.5, y=27.5, radius=1.2))
    v_block = BodySensors.sense_with_remote(
        body, env, state, g, [(15.0, 30.0, 1.5, 0.5, 0.0, 0.0, sig, 0.9)], PhysiologyConfig()
    )
    assert v_block[23] == 0.0
    assert v_block[24] == 0.0


def test_signal_quality_cover_stealth_and_multitimescale_rhythms() -> None:
    cfg = EnvironmentConfig(width=80.0, height=50.0, max_nutrients=0, obstacle_count=0)
    env = Environment2D(config=cfg)
    body = SegmentedBody(x=20.0, y=25.0, heading=0.0, num_segments=4)
    state = HomeostaticState(energy=0.6, temperature=0.5, integrity=1.0)
    g = Genome.random(random.Random(29), num_segments=4, num_neurons=8, num_inputs=28)
    g.head_specialization = 0.2  # eff_vision_range = 18.0
    sig = body.observable_signature()

    # Loud emitter at distance 11.5 with quality=-0.75 is detectable and reports quality in ch 25
    v_loud = BodySensors.sense_with_remote(
        body, env, state, g, [(31.5, 25.0, 1.5, 0.0, 0.0, 0.0, sig, 0.9, -0.75)], PhysiologyConfig(), sim_step=180
    )
    assert len(v_loud) == 28
    assert v_loud[23] > 0.0
    assert abs(v_loud[25] - (-0.75)) < 1e-6
    assert abs(v_loud[26] - 1.0) < 1e-6  # sin(2*pi*180/720) = 1.0
    assert abs(v_loud[27]) < 1e-6        # sin(2*pi*180/180) = 0.0

    # Silent emitter at same distance 11.5 is outside vision range (18 * 0.50 = 9.0)
    v_silent = BodySensors.sense_with_remote(
        body, env, state, g, [(31.5, 25.0, 1.5, 0.0, 0.0, 0.0, sig, 0.0, -0.75)], PhysiologyConfig(), sim_step=0
    )
    assert v_silent[11] == 0.0
    assert v_silent[23] == 0.0
    assert v_silent[25] == 0.0
