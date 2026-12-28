"""Tests for checkpoint persistence, gradual neural evolution, macro-events, and email directives."""

import random
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from emergent_body_ai.checkpoint import EvolutionCheckpoint, load_checkpoint, save_checkpoint
from emergent_body_ai.controller import (
    MAX_NUTRIENTS_CAP,
    MAX_POPULATION_CAP,
    EnvironmentController,
    EnvironmentParameters,
    apply_macro_event,
    compute_dynamic_carrying_capacity,
    recommend_macro_event,
)
from emergent_body_ai.genome import Genome
from emergent_body_ai.mail_directive import apply_directive_to_params, parse_directive_text
from emergent_body_ai.nervous_system import CTRNN
from emergent_body_ai.state_estimator import EvolutionState, EvolutionStateEstimator
from emergent_body_ai.visualization import render_evolution_gif, render_history_trend_png
from run_daily_evolution import run_daily_cycle


def test_gradual_neural_structure_mutation() -> None:
    rng = random.Random(101)
    base = Genome.random(rng, num_segments=4, num_neurons=6, num_inputs=9, plasticity_enabled=True)
    for _ in range(30):
        child = base.mutate(rng, mutation_rate=0.9, mutate_neural_structure=True, min_neurons=4, max_neurons=10)
        assert abs(child.num_neurons - base.num_neurons) <= 1
        brain = CTRNN(genome=child)
        rates = brain.step([0.1] * 9, dt=0.1)
        assert len(rates) == child.num_neurons


def test_macro_events_and_safety_guard() -> None:
    base = EnvironmentParameters()
    cambrian = apply_macro_event(base, "cambrian_explosion")
    assert cambrian.active_event == "cambrian_explosion"
    assert cambrian.max_nutrients > base.max_nutrients
    assert cambrian.mutation_rate_boost > 1.0

    snowball = apply_macro_event(base, "snowball_earth")
    assert snowball.base_temp < base.base_temp

    meteor = apply_macro_event(base, "meteor_impact")
    assert meteor.max_nutrients < base.max_nutrients

    endangered = EvolutionState(
        epoch=5,
        population=6,
        births_in_epoch=1,
        mean_fitness=0.2,
        mean_drive=0.4,
        genetic_diversity=0.2,
        morphological_diversity=0.2,
        mean_complexity=1.0,
        map_elites_coverage=0.1,
        spatial_coverage=0.5,
        mean_plasticity=0.0,
    )
    analysis = EvolutionStateEstimator.analyze(endangered)
    ctrl = EnvironmentController(strategy="adaptive")
    validated = ctrl.validate(meteor, endangered, analysis)
    assert validated.active_event == "none"
    assert validated.max_nutrients >= 16

    # Stagnation must NOT auto-trigger macro-events; only recommend for approval
    stagnant_state = EvolutionState(
        epoch=5,
        population=35,
        births_in_epoch=30,
        mean_fitness=0.8,
        mean_drive=0.1,
        genetic_diversity=0.15,
        morphological_diversity=0.15,
        mean_complexity=1.2,
        map_elites_coverage=0.1,
        spatial_coverage=0.8,
        mean_plasticity=0.01,
    )
    stag_analysis = EvolutionStateEstimator.analyze(stagnant_state, stagnant_state)
    proposed = ctrl.propose(base, stagnant_state, stag_analysis, random.Random(3), stagnation_streak=4)
    assert proposed.active_event == "none"
    assert recommend_macro_event(4, base, random.Random(3)) in (
        "cambrian_explosion",
        "snowball_earth",
        "meteor_impact",
    )


def test_mail_directive_parser_strips_quotes_and_parses_events() -> None:
    reply_email = (
        "次はカンブリア爆発を起こして、栄養減でお願いします。\n"
        "\n"
        "On 2026-12-11, emergent-body-ai wrote:\n"
        "> 生物史イベント: スノーボールアース / 隕石衝突\n"
    )
    directive = parse_directive_text(reply_email, source="email", message_id="<msg-1@example.com>")
    assert directive.event == "cambrian_explosion"
    assert directive.nutrients_delta == -3
    assert directive.message_id == "<msg-1@example.com>"

    updated = apply_directive_to_params(EnvironmentParameters(), directive)
    assert updated.active_event == "cambrian_explosion"
    assert updated.max_nutrients == 19  # 22 - 3

    # Natural Japanese phrasing variants
    d_less = parse_directive_text("餌を減らして様子を見たいです", source="email")
    assert d_less.nutrients_delta == -3
    d_more = parse_directive_text("エサを増やして乾燥を強めてください", source="email")
    assert d_more.nutrients_delta == 4
    assert d_more.desiccation_delta > 0.0


def test_checkpoint_save_and_resume_across_days(tmp_path: Path) -> None:
    cp_path = tmp_path / "evolution_checkpoint.json"
    res_day1 = run_daily_cycle(cp_path, epochs=2, epoch_steps=30, seed_base=42)
    assert res_day1["summary"]["day"] == 1
    assert res_day1["summary"]["total_epochs"] == 2
    assert cp_path.exists()

    loaded = load_checkpoint(cp_path)
    assert isinstance(loaded, EvolutionCheckpoint)
    assert len(loaded.organisms) > 0

    directive = parse_directive_text("スノーボールアース", source="manual")
    res_day2 = run_daily_cycle(cp_path, epochs=2, epoch_steps=30, directive=directive, seed_base=42)
    assert res_day2["summary"]["day"] == 2
    assert res_day2["summary"]["total_epochs"] == 4
    assert res_day2["summary"]["total_steps"] == 120
    assert res_day2["prev_summary"] is not None
    assert "dominant_lineage" in res_day2["summary"]
    assert "evolution_news" in res_day2["summary"]
    assert isinstance(res_day2["summary"]["evolution_news"], list)
    assert "predator_count" in res_day2["summary"]
    assert "predation_events" in res_day2["summary"]

    gif_path = tmp_path / "evolution.gif"
    render_evolution_gif(res_day2["frames"], gif_path)  # type: ignore[arg-type]
    assert gif_path.exists()
    assert gif_path.read_bytes()[:6] in (b"GIF87a", b"GIF89a")

    trend_path = tmp_path / "trend.png"
    render_history_trend_png(res_day2["history"], trend_path)  # type: ignore[arg-type]
    assert trend_path.exists()
    assert trend_path.read_bytes()[:8] == b"\x89PNG\r\n\x1a\n"


def test_metabolic_cost_tradeoff_and_marine_era_preservation() -> None:
    rng = random.Random(55)
    small = Genome.random(rng, num_segments=4, num_neurons=6, num_inputs=9)
    small.appendage_type = "none"
    small.predation_trait = 0.0
    small.basal_metabolism_scale = 1.0

    large = small.copy()
    large.num_segments = 6
    large.num_neurons = 10
    large.appendage_type = "limb"
    large.predation_trait = 0.6
    assert large.metabolic_cost_multiplier() > small.metabolic_cost_multiplier()

    # Early thriving epochs must preserve marine era (no premature terrestrial shift)
    ctrl = EnvironmentController(strategy="adaptive")
    ocean_params = EnvironmentParameters()
    early_state = EvolutionState(
        epoch=5,
        population=40,
        births_in_epoch=30,
        mean_fitness=0.9,
        mean_drive=0.1,
        genetic_diversity=0.5,
        morphological_diversity=0.5,
        mean_complexity=1.4,
        map_elites_coverage=0.3,
        spatial_coverage=0.9,
        mean_plasticity=0.01,
    )
    analysis = EvolutionStateEstimator.analyze(early_state)
    next_params = ctrl.propose(ocean_params, early_state, analysis, rng)
    assert next_params.ground_friction == 0.0
    assert next_params.gravity == 0.0

    d_ocean = parse_directive_text("海洋時代に戻して観察したい", source="email")
    assert d_ocean.reset_to_ocean is True
    reset_params = apply_directive_to_params(
        EnvironmentParameters(viscosity=0.3, ground_friction=0.7, gravity=0.6, desiccation_hazard=0.004),
        d_ocean,
    )
    assert reset_params.ground_friction == 0.0
    assert reset_params.gravity == 0.0
    assert reset_params.desiccation_hazard == 0.0


def test_extended_macro_events_and_directives() -> None:
    base = EnvironmentParameters()
    oxy = apply_macro_event(base, "oxygen_surge")
    assert oxy.metabolic_efficiency_scale < 1.0
    assert oxy.nutrient_energy > base.nutrient_energy

    clim = apply_macro_event(base, "climate_oscillation")
    assert clim.environment_volatility > 0.0

    tidal = apply_macro_event(base, "tidal_shallows")
    assert 0.2 < tidal.ground_friction < 0.6

    bloom = apply_macro_event(base, "terrestrial_bloom")
    assert bloom.max_nutrients >= 20
    assert bloom.ground_friction >= 0.6

    assert parse_directive_text("大酸化を起こして").event == "oxygen_surge"
    assert parse_directive_text("気候変動サイクルにして").event == "climate_oscillation"
    assert parse_directive_text("干潟を作ってください").event == "tidal_shallows"
    assert parse_directive_text("植物上陸イベント").event == "terrestrial_bloom"


def test_obstacles_collision_sensing_and_auto_adjustment() -> None:
    from emergent_body_ai.body import SegmentedBody
    from emergent_body_ai.environment import Environment2D, EnvironmentConfig, Obstacle
    from emergent_body_ai.physiology import HomeostaticState
    from emergent_body_ai.sensors import BodySensors

    rng = random.Random(77)
    env = Environment2D(config=EnvironmentConfig(width=20.0, height=20.0, obstacle_count=3))
    env.spawn_obstacles(rng)
    assert len(env.obstacles) == 3

    env.obstacles = [Obstacle(x=10.0, y=10.0, radius=1.0)]
    nx, ny, impact = env.resolve_obstacle_collision(10.5, 10.0, body_radius=0.25)
    assert nx >= 11.24
    assert impact > 0.0

    # BodySensors detects obstacle proximity in contact channel (index 5)
    g = Genome.random(rng, num_inputs=9)
    body = SegmentedBody(x=11.5, y=10.0)
    vec = BodySensors.sense(body, env, HomeostaticState(), g)
    assert vec[5] > 0.0

    # Controller automatically adjusts obstacle_count based on regime
    ctrl = EnvironmentController(strategy="adaptive")
    stagnant = EvolutionState(
        epoch=5, population=35, births_in_epoch=30, mean_fitness=0.8, mean_drive=0.1,
        genetic_diversity=0.15, morphological_diversity=0.15, mean_complexity=1.2,
        map_elites_coverage=0.1, spatial_coverage=0.8, mean_plasticity=0.01,
    )
    stag_a = EvolutionStateEstimator.analyze(stagnant, stagnant)
    p1 = ctrl.propose(EnvironmentParameters(obstacle_count=0), stagnant, stag_a, rng)
    assert p1.obstacle_count > 0

    endangered = EvolutionState(
        epoch=5, population=6, births_in_epoch=1, mean_fitness=0.2, mean_drive=0.4,
        genetic_diversity=0.2, morphological_diversity=0.2, mean_complexity=1.0,
        map_elites_coverage=0.1, spatial_coverage=0.5, mean_plasticity=0.0,
    )
    end_a = EvolutionStateEstimator.analyze(endangered)
    p2 = ctrl.validate(ctrl.propose(p1, endangered, end_a, rng), endangered, end_a)
    assert p2.obstacle_count == 0


def test_dynamic_max_population_adjustment() -> None:
    rng = random.Random(88)
    base = EnvironmentParameters(max_population=40, max_nutrients=22, nutrient_energy=0.50)
    assert apply_macro_event(base, "cambrian_explosion").max_population == 65
    assert apply_macro_event(base, "meteor_impact").max_population == 20

    ctrl = EnvironmentController(strategy="adaptive")
    thriving = EvolutionState(
        epoch=10, population=38, births_in_epoch=30, mean_fitness=0.9, mean_drive=0.08,
        genetic_diversity=0.5, morphological_diversity=0.5, mean_complexity=1.4,
        map_elites_coverage=0.4, spatial_coverage=0.8, mean_plasticity=0.01,
    )
    analysis = EvolutionStateEstimator.analyze(thriving)
    next_p = ctrl.propose(base, thriving, analysis, rng)
    assert next_p.max_population > 40

    d_inc = parse_directive_text("個体数を増やして下さい", source="email")
    assert d_inc.max_pop_delta == 10
    assert apply_directive_to_params(EnvironmentParameters(max_population=40), d_inc).max_population == 50


def test_ecosystem_and_niche_driven_dynamic_carrying_capacity() -> None:
    rng = random.Random(109)
    ctrl = EnvironmentController(strategy="adaptive")

    # 1. Backward compatibility with legacy checkpoints missing new EvolutionState fields
    legacy = EvolutionState(
        epoch=80,
        population=95,
        births_in_epoch=120,
        mean_fitness=0.9,
        mean_drive=0.06,
        genetic_diversity=1.15,
        morphological_diversity=0.6,
        mean_complexity=1.8,
        map_elites_coverage=0.56,
        spatial_coverage=0.80,
        mean_plasticity=0.025,
    )
    assert legacy.occupied_zones == 1
    assert legacy.trophic_guild_count == 1

    # 2. Niche colonization & trophic depth expand carrying capacity past the old 95/100 ceiling
    rich_params = EnvironmentParameters(
        max_population=95,
        max_nutrients=70,
        nutrient_energy=0.60,
        active_event="oxygen_surge",
        metabolic_efficiency_scale=0.80,
    )
    cap_1z = compute_dynamic_carrying_capacity(rich_params, legacy)
    assert cap_1z > 95
    assert cap_1z <= MAX_POPULATION_CAP

    state_2z = EvolutionState(
        epoch=80,
        population=95,
        births_in_epoch=120,
        mean_fitness=0.9,
        mean_drive=0.06,
        genetic_diversity=1.15,
        morphological_diversity=0.6,
        mean_complexity=1.8,
        map_elites_coverage=0.56,
        spatial_coverage=0.80,
        mean_plasticity=0.025,
        occupied_zones=2,
        trophic_guild_count=1,
    )
    cap_2z = compute_dynamic_carrying_capacity(rich_params, state_2z)
    assert cap_2z > cap_1z

    state_3z_3g = EvolutionState(
        epoch=80,
        population=95,
        births_in_epoch=120,
        mean_fitness=0.9,
        mean_drive=0.06,
        genetic_diversity=1.15,
        morphological_diversity=0.6,
        mean_complexity=1.8,
        map_elites_coverage=0.56,
        spatial_coverage=0.80,
        mean_plasticity=0.025,
        occupied_zones=3,
        trophic_guild_count=3,
    )
    cap_3z_3g = compute_dynamic_carrying_capacity(rich_params, state_3z_3g)
    assert cap_3z_3g > cap_2z

    # Saturation + multi-zone niche expansion raises both max_population (+6) and max_nutrients (+2)
    analysis = EvolutionStateEstimator.analyze(state_2z, legacy)
    proposed = ctrl.propose(rich_params, state_2z, analysis, rng)
    assert proposed.max_population == 101
    assert proposed.max_nutrients == 72

    # 3. Stress & harsh macro-events contract carrying capacity smoothly
    snowball_params = EnvironmentParameters(
        max_population=180,
        max_nutrients=80,
        nutrient_energy=0.50,
        active_event="snowball_earth",
    )
    stressed_state = EvolutionState(
        epoch=90,
        population=160,
        births_in_epoch=30,
        mean_fitness=0.6,
        mean_drive=0.45,
        genetic_diversity=0.6,
        morphological_diversity=0.5,
        mean_complexity=1.5,
        map_elites_coverage=0.5,
        spatial_coverage=0.6,
        mean_plasticity=0.02,
        occupied_zones=2,
        trophic_guild_count=2,
    )
    stress_analysis = EvolutionStateEstimator.analyze(stressed_state, state_2z)
    contracted = ctrl.propose(snowball_params, stressed_state, stress_analysis, rng)
    assert contracted.max_population < 180

    # 4. Expansionary macro-events preserve/expand already high capacity instead of resetting to 65
    high_base = EnvironmentParameters(max_population=120, max_nutrients=80)
    assert apply_macro_event(high_base, "cambrian_explosion").max_population == 135
    assert apply_macro_event(high_base, "oxygen_surge").max_population == 135
    assert apply_macro_event(high_base, "snowball_earth").max_population < 120

    # 5. Mail directives can adjust population & nutrients above 100 up to safe caps
    d_pop = parse_directive_text("個体数増", source="email")
    d_food = parse_directive_text("栄養増", source="email")
    p_after_pop = apply_directive_to_params(EnvironmentParameters(max_population=110), d_pop)
    p_after_food = apply_directive_to_params(EnvironmentParameters(max_nutrients=105), d_food)
    assert p_after_pop.max_population == 120
    assert p_after_food.max_nutrients == 109
    p_capped = apply_directive_to_params(EnvironmentParameters(max_population=MAX_POPULATION_CAP), d_pop)
    assert p_capped.max_population == MAX_POPULATION_CAP
    p_food_capped = apply_directive_to_params(EnvironmentParameters(max_nutrients=MAX_NUTRIENTS_CAP), d_food)
    assert p_food_capped.max_nutrients == MAX_NUTRIENTS_CAP


def test_obstacle_collision_deflects_heading() -> None:
    import math
    from emergent_body_ai.environment import Environment2D, EnvironmentConfig, Obstacle

    env = Environment2D(config=EnvironmentConfig(width=20.0, height=20.0))
    env.obstacles = [Obstacle(x=10.0, y=10.0, radius=1.0)]

    # Moving toward obstacle center from the left (heading=0) should deflect away (around pi)
    nx, ny, nh, impact = env.resolve_obstacle_collision_with_heading(9.2, 10.0, heading=0.0, body_radius=0.25)
    assert nx <= 8.76
    assert impact > 0.0
    assert abs(math.cos(nh) - (-1.0)) < 1e-6

    # Glancing hit from bottom-left moving right-up should deflect outward
    _, _, nh_glance, impact_glance = env.resolve_obstacle_collision_with_heading(
        9.4, 9.2, heading=0.4, body_radius=0.25
    )
    assert impact_glance > 0.0
    assert nh_glance != 0.4

    # Already moving away from obstacle center keeps heading unchanged
    _, _, nh_away, impact_away = env.resolve_obstacle_collision_with_heading(
        8.9, 10.0, heading=math.pi, body_radius=0.25
    )
    assert impact_away > 0.0
    assert abs(nh_away - math.pi) < 1e-9


def test_nonlinear_speed_movement_cost() -> None:
    from emergent_body_ai.body import SegmentedBody

    slow = SegmentedBody(x=0.0, y=0.0, appendage_type="limb")
    fast = SegmentedBody(x=0.0, y=0.0, appendage_type="limb")

    # With identical neural effort, higher speed incurs super-linear drag cost per unit distance
    _, _, cost_zero = SegmentedBody(x=0.0, y=0.0, appendage_type="limb").step_physics(
        [0.8, 0.8, 0.8], [0.8, 0.8, 0.8], muscle_strength=0.0, viscosity=0.45, dt=0.1
    )
    dx_slow, dy_slow, cost_slow = slow.step_physics(
        [0.8, 0.8, 0.8], [0.8, 0.8, 0.8], muscle_strength=0.6, viscosity=0.45, dt=0.1
    )
    dx_fast, dy_fast, cost_fast = fast.step_physics(
        [0.8, 0.8, 0.8], [0.8, 0.8, 0.8], muscle_strength=1.6, viscosity=0.45, dt=0.1
    )
    dist_slow = (dx_slow**2 + dy_slow**2) ** 0.5
    dist_fast = (dx_fast**2 + dy_fast**2) ** 0.5
    assert dist_fast > 2.0 * dist_slow
    assert ((cost_fast - cost_zero) / dist_fast) > ((cost_slow - cost_zero) / dist_slow)


def test_advise_macro_event_ecological_and_foraging_triggers() -> None:
    from emergent_body_ai.controller import EnvironmentParameters, advise_macro_event

    # 1. Under terrestrial_bloom, collapsing predator_count or diversity recommends tidal_shallows
    rec_land = advise_macro_event(
        stagnation_streak=0,
        env_params=EnvironmentParameters(active_event="terrestrial_bloom", event_stage=1, max_nutrients=105),
        population=210,
        genetic_diversity=0.65,
        map_elites_coverage=0.84,
        unseen_survival_rate=1.0,
        reversal_learning_advantage=0.001,
        goal_conflict_score=0.78,
        predator_count=0,
        isolation_blocks=5,
        foraging_alignment=0.02,
    )
    assert rec_land.command == "干潟"

    # 2. Negative foraging_alignment with high population & nutrients recommends 栄養減
    rec_forage = advise_macro_event(
        stagnation_streak=0,
        env_params=EnvironmentParameters(active_event="tidal_shallows", event_stage=1, max_nutrients=100),
        population=220,
        genetic_diversity=0.85,
        map_elites_coverage=0.84,
        unseen_survival_rate=1.0,
        reversal_learning_advantage=0.001,
        goal_conflict_score=0.78,
        predator_count=5,
        isolation_blocks=10,
        foraging_alignment=-0.015,
    )
    assert rec_forage.command == "栄養減"


def test_bvp_recovery_adaptation_and_compat() -> None:
    import random
    from emergent_body_ai.genome import Genome
    from emergent_body_ai.nervous_system import CTRNN

    rng = random.Random(303)
    g_base = Genome.random(rng, num_inputs=7, num_neurons=6)
    g_base.adaptation_current_gain = 0.0
    g_bvp = g_base.copy()
    g_bvp.adaptation_current_gain = 0.8

    b_base = CTRNN(genome=g_base)
    b_bvp = CTRNN(genome=g_bvp)

    constant_in = [1.0, 0.5, 0.5, 0.0, 0.0, 0.0, 0.5]
    for _ in range(30):
        b_base.step(constant_in, dt=0.1)
        b_bvp.step(constant_in, dt=0.1)

    assert all(w == 0.0 for w in b_base.recovery_states)
    assert any(abs(w) > 0.0 for w in b_bvp.recovery_states)
    assert b_bvp.states != b_base.states

    b_bvp.reset_memory()
    assert all(w == 0.0 for w in b_bvp.recovery_states)

    # Backward compatibility: Genome.from_dict without adaptation_current_gain defaults to 0.0
    d = g_bvp.to_dict()
    assert d["adaptation_current_gain"] == 0.8
    del d["adaptation_current_gain"]
    restored = Genome.from_dict(d)
    assert restored.adaptation_current_gain == 0.0


def test_bilateral_tactile_signs_left_and_right() -> None:
    import random
    from emergent_body_ai.body import SegmentedBody
    from emergent_body_ai.environment import Environment2D, EnvironmentConfig, Obstacle
    from emergent_body_ai.genome import Genome
    from emergent_body_ai.physiology import HomeostaticState
    from emergent_body_ai.sensors import BodySensors

    rng = random.Random(404)
    g = Genome.random(rng, num_inputs=13, num_neurons=6)
    g.contact_sensitivity = 1.0
    env = Environment2D(config=EnvironmentConfig(width=40.0, height=40.0))
    env.obstacles = [Obstacle(x=20.0, y=22.0, radius=1.0)]

    # Facing right (heading=0), obstacle at y=22 is to the LEFT (+)
    b_left = SegmentedBody(x=18.8, y=20.8, heading=0.0)
    vec_left = BodySensors.sense_with_remote(b_left, env, HomeostaticState(), g, [])
    assert vec_left[5] > 0.0
    assert vec_left[12] > 0.0

    # Obstacle at y=18 is to the RIGHT (-)
    env.obstacles = [Obstacle(x=20.0, y=18.0, radius=1.0)]
    b_right = SegmentedBody(x=18.8, y=19.2, heading=0.0)
    vec_right = BodySensors.sense_with_remote(b_right, env, HomeostaticState(), g, [])
    assert vec_right[5] < 0.0
    assert vec_right[12] < 0.0


def test_evaluate_cognitive_niches() -> None:
    import random
    from emergent_body_ai.diversity import evaluate_cognitive_niches
    from emergent_body_ai.genome import Genome

    rng = random.Random(505)
    assert evaluate_cognitive_niches([]) == (0.0, 0.0)

    g1 = Genome.random(rng, num_inputs=7, num_neurons=6)
    g1.adaptation_current_gain = 0.0
    g1.learning_rate = 0.01

    g2 = g1.copy()
    g2.adaptation_current_gain = 2.4
    g2.learning_rate = 0.28

    # Two distinct niches in a 5x5 grid => coverage = 2/25 = 0.08
    cov, qd = evaluate_cognitive_niches([(g1, 0.8), (g2, 1.2)])
    assert abs(cov - 0.08) < 1e-6
    assert abs(qd - 2.0) < 1e-6


def test_format_daily_report_adjust_action() -> None:
    from run_daily_evolution import _format_daily_report

    result = {
        "summary": {
            "day": 158,
            "mean_neurons": 23.97,
            "mean_segments": 4.33,
            "map_elites_coverage": 0.84,
            "genetic_diversity": 0.754,
            "unseen_survival_rate": 1.0,
            "unseen_mean_drive": 0.0597,
            "mean_plasticity": 0.1257,
            "reversal_learning_advantage": 0.00099,
            "goal_conflict_score": 0.7994,
            "motion_straightness": 0.8439,
            "foraging_alignment": -0.0006,
            "steering_gain": 0.163,
            "steering_toward": 0.1092,
            "total_epochs": 1264,
            "total_steps": 113760,
            "population": 207,
            "total_births": 574151,
            "max_generation": 4137,
            "regime": "thriving",
            "stagnation_streak": 0,
            "strategy": "adaptive",
            "active_event": "climate_oscillation",
            "appendage_distribution": {"bristle": 122},
            "applied_directive": "なし",
            "event_advice": {
                "action": "adjust",
                "event": None,
                "command": "栄養減",
                "reason": "採餌淘汰圧を強める「栄養減」を推奨します。",
            },
        },
        "prev_summary": None,
        "env_params": {
            "base_temp": 0.5,
            "temp_gradient_x": 0.0152,
            "max_nutrients": 94,
            "obstacle_count": 7,
            "max_population": 207,
            "arena_width": 107.8,
            "arena_height": 67.4,
            "viscosity": 0.45,
            "ground_friction": 0.5,
            "gravity": 0.45,
            "desiccation_hazard": 0.0025,
            "event_stage": 3,
        },
        "recommended_event": None,
    }
    md = _format_daily_report(result, "2026-12-24")
    assert "【推奨アクション：環境パラメータ調整】 `栄養減`" in md
    assert "そのまま放置（現行維持）" not in md
    assert "このメールに `栄養減` と返信してください" in md


def test_dynamic_brain_energy_cost_favors_sparse_quiet_brains() -> None:
    import random
    from emergent_body_ai.genome import Genome
    from emergent_body_ai.nervous_system import CTRNN

    rng = random.Random(606)
    g_small = Genome.random(rng, num_inputs=7, num_neurons=10)
    assert CTRNN(genome=g_small).dynamic_energy_cost() == 0.0

    g_sparse = Genome.random(rng, num_inputs=7, num_neurons=32)
    g_sparse.weights = [[0.0] * 32 for _ in range(32)]
    g_sparse.biases = [-3.0] * 32

    g_dense = g_sparse.copy()
    g_dense.weights = [[2.0] * 32 for _ in range(32)]
    g_dense.biases = [3.0] * 32

    b_sparse = CTRNN(genome=g_sparse)
    b_dense = CTRNN(genome=g_dense)
    b_sparse.step([0.0] * 7, dt=0.1)
    b_dense.step([0.0] * 7, dt=0.1)

    cost_sparse = b_sparse.dynamic_energy_cost()
    cost_dense = b_dense.dynamic_energy_cost()
    assert cost_sparse > 0.0
    assert cost_dense > 2.5 * cost_sparse


def test_evaluate_steering_breakdown_separates_modalities() -> None:
    import random
    from emergent_body_ai.body import SegmentedBody
    from emergent_body_ai.genome import Genome
    from emergent_body_ai.nervous_system import CTRNN
    from emergent_body_ai.physiology import HomeostaticState
    from emergent_body_ai.sensors import SensoryAdapter
    from run_daily_evolution import DailyOrganism, _evaluate_steering_breakdown

    rng = random.Random(707)
    g = Genome.random(rng, num_inputs=13, num_neurons=4)
    g.weights = [[0.0] * 4 for _ in range(4)]
    g.biases = [0.0] * 4
    g.input_weights = [[0.0] * 13 for _ in range(4)]
    g.output_weights = [[0.0] * 4 for _ in range(len(g.output_weights))]
    # Positive coupling for chem (ch1 -> neuron 0 -> left motor), negative for vision (ch10 -> neuron 1 -> right motor)
    g.input_weights[0][1] = 2.0
    g.input_weights[1][10] = 2.0
    g.output_weights[0][0] = 2.0
    g.output_weights[1][1] = 2.0
    org = DailyOrganism(
        agent_id=1,
        root_id=1,
        body=SegmentedBody(x=0.0, y=0.0),
        genome=g,
        state=HomeostaticState(),
        brain=CTRNN(genome=g),
        adapter=SensoryAdapter(num_channels=13),
    )
    res = _evaluate_steering_breakdown([org])
    assert res["steering_toward_chem"] > 0.0
    assert res["steering_toward_vision"] < 0.0
    assert res["steering_gain"] >= 0.0


def test_null_model_benchmark_and_brain_sparsity() -> None:
    import random
    from emergent_body_ai.cognitive_eval import compute_brain_sparsity, evaluate_vs_random_brain
    from emergent_body_ai.genome import Genome

    rng = random.Random(808)
    assert compute_brain_sparsity([]) == 0.0
    assert evaluate_vs_random_brain([]) == {"null_delta_forage": 0.0, "null_delta_survival": 0.0}

    g = Genome.random(rng, num_inputs=13, num_neurons=6)
    g.weights = [[0.0] * 6 for _ in range(6)]
    g.weights[0][0] = 2.0
    # 35/36 near-zero
    sp = compute_brain_sparsity([g], threshold=0.25)
    assert abs(sp - round(35 / 36, 4)) < 1e-6

    res = evaluate_vs_random_brain([g], seed=42, sample_limit=4, steps=20)
    assert "null_delta_forage" in res
    assert "null_delta_survival" in res







