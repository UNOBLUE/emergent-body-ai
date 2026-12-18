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


def test_predictive_coding_reduces_error_and_spikes_on_surprise() -> None:
    import random
    from emergent_body_ai.genome import Genome
    from emergent_body_ai.nervous_system import CTRNN

    rng = random.Random(101)
    g = Genome.random(rng, num_inputs=7, num_neurons=8)
    g.curiosity_gain = 0.8
    brain = CTRNN(genome=g)

    steady_input = [0.8, -0.4, 0.5, 0.1, -0.2, 0.0, 0.3]
    brain.step(steady_input, dt=0.1)
    brain.step(steady_input, dt=0.1)
    initial_err = brain.last_prediction_error

    for _ in range(60):
        brain.step(steady_input, dt=0.1)
    settled_err = brain.last_prediction_error
    settled_surprise = brain.last_surprise
    assert settled_err < initial_err
    assert settled_surprise < 0.05

    # Sudden sensory reversal spikes surprise
    reversed_input = [-0.8, 0.9, -0.7, -0.6, 0.8, 0.9, -0.5]
    brain.step(reversed_input, dt=0.1)
    assert brain.last_surprise > 0.2


def test_curiosity_surprise_amplifies_plasticity_and_genome_compat() -> None:
    import random
    from emergent_body_ai.genome import Genome
    from emergent_body_ai.nervous_system import CTRNN

    rng = random.Random(202)
    g_base = Genome.random(rng, num_inputs=7, num_neurons=8)
    g_base.plasticity_enabled = True
    g_base.learning_rate = 0.2
    g_base.homeostatic_mod_gain = 1.5

    g_flat = g_base.copy()
    g_flat.curiosity_gain = 0.0
    g_curious = g_base.copy()
    g_curious.curiosity_gain = 1.2

    b_flat = CTRNN(genome=g_flat)
    b_curious = CTRNN(genome=g_curious)

    steady = [0.5, 0.2, 0.4, 0.0, 0.0, 0.0, 0.2]
    for _ in range(25):
        b_flat.step(steady, dt=0.1)
        b_curious.step(steady, dt=0.1)

    novel = [-0.9, -0.8, 0.9, 0.7, -0.7, 0.8, 0.9]
    b_flat.step(novel, dt=0.1)
    b_curious.step(novel, dt=0.1)

    shift_flat = b_flat.apply_plasticity(modulator=0.0, dt=0.1)
    shift_curious = b_curious.apply_plasticity(modulator=0.0, dt=0.1)
    assert shift_curious > shift_flat

    # Backward compatibility: Genome.from_dict without curiosity_gain defaults to 0.4
    d = g_curious.to_dict()
    assert d["curiosity_gain"] == 1.2
    del d["curiosity_gain"]
    restored = Genome.from_dict(d)
    assert restored.curiosity_gain == 0.4


