"""Tests for realistic predation, somatic growth, appendage physics, remote sensors, and spatial biomes."""

from __future__ import annotations

import math
import random
import sys
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT_DIR / "scripts"))

from emergent_body_ai.body import SegmentedBody
from emergent_body_ai.diversity import plant_forage_efficiency, resolve_predation, trophic_guild
from emergent_body_ai.environment import Environment2D, EnvironmentConfig, NutrientSource, Obstacle
from emergent_body_ai.genome import Genome
from emergent_body_ai.physiology import HomeostaticState, PhysiologyConfig
from emergent_body_ai.sensors import BodySensors
from run_daily_evolution import run_daily_cycle


def test_predation_has_attack_cost_and_scales_with_prey_energy() -> None:
    cfg = PhysiologyConfig()
    # Failed attack against much larger prey still costs energy
    pred_state = HomeostaticState(energy=0.7)
    big_prey = HomeostaticState(energy=0.8)
    gained_fail = resolve_predation(1.0, 0.8, pred_state, 5.0, 0.5, big_prey, cfg)
    assert gained_fail == 0.0
    assert pred_state.energy < 0.7

    # Successful attack yields more when prey holds more energy
    p1 = HomeostaticState(energy=0.3)
    prey_poor = HomeostaticState(energy=0.1)
    gain_poor = resolve_predation(2.0, 0.8, p1, 1.0, 0.0, prey_poor, cfg)

    p2 = HomeostaticState(energy=0.3)
    prey_rich = HomeostaticState(energy=0.9)
    gain_rich = resolve_predation(2.0, 0.8, p2, 1.0, 0.0, prey_rich, cfg)

    assert gain_rich > gain_poor > 0.0


def test_somatic_growth_and_biome_appendage_physics() -> None:
    phys_cfg = PhysiologyConfig(maturation_age=100)
    young = HomeostaticState(age=0)
    adult = HomeostaticState(age=100)
    assert math.isclose(young.maturity(phys_cfg), 0.45, abs_tol=1e-6)
    assert math.isclose(adult.maturity(phys_cfg), 1.0, abs_tol=1e-6)

    body = SegmentedBody(x=5.0, y=5.0, num_segments=4, body_width=0.25)
    body.apply_growth(young.maturity(phys_cfg))
    young_size = body.effective_size
    body.apply_growth(adult.maturity(phys_cfg))
    assert body.effective_size > young_size

    # Fins with tail propulsion excel in marine water; articulated limbs excel on land
    fin_body = SegmentedBody(x=0.0, y=0.0, appendage_type="fin", tail_propulsion_ratio=0.9)
    limb_body = SegmentedBody(x=0.0, y=0.0, appendage_type="limb", limb_articulation=0.9)

    dx_fin_water, _, _ = fin_body.step_physics(
        [0.9, 0.2, 0.9], [0.1, 0.8, 0.1], viscosity=0.85, ground_friction=0.02, gravity=0.05, appendage_drive=(0.8, 0.8)
    )
    dx_limb_water, _, _ = limb_body.step_physics(
        [0.9, 0.2, 0.9], [0.1, 0.8, 0.1], viscosity=0.85, ground_friction=0.02, gravity=0.05, appendage_drive=(0.8, 0.8)
    )
    assert abs(dx_fin_water) > abs(dx_limb_water)

    fin_land = SegmentedBody(x=0.0, y=0.0, appendage_type="fin", tail_propulsion_ratio=0.9)
    none_land = SegmentedBody(x=0.0, y=0.0, appendage_type="none")
    limb_land = SegmentedBody(x=0.0, y=0.0, appendage_type="limb", limb_articulation=0.9)
    dx_fin_land, _, cost_fin_land = fin_land.step_physics(
        [0.9, 0.2, 0.9], [0.1, 0.8, 0.1], viscosity=0.20, ground_friction=0.72, gravity=0.80, appendage_drive=(0.8, 0.8)
    )
    dx_none_land, _, cost_none_land = none_land.step_physics(
        [0.9, 0.2, 0.9], [0.1, 0.8, 0.1], viscosity=0.20, ground_friction=0.72, gravity=0.80
    )
    dx_limb_land, _, _ = limb_land.step_physics(
        [0.9, 0.2, 0.9], [0.1, 0.8, 0.1], viscosity=0.20, ground_friction=0.72, gravity=0.80, appendage_drive=(0.8, 0.8)
    )
    assert abs(dx_limb_land) > abs(dx_fin_land) * 3.0
    assert abs(dx_limb_land) > abs(dx_none_land) * 5.0
    assert cost_none_land > 0.0 and cost_fin_land > 0.0

    # Limbless body should be much slower on land than in water
    none_water = SegmentedBody(x=0.0, y=0.0, appendage_type="none")
    dx_none_water, _, _ = none_water.step_physics(
        [0.9, 0.2, 0.9], [0.1, 0.8, 0.1], viscosity=0.85, ground_friction=0.02, gravity=0.05
    )
    assert abs(dx_none_water) > abs(dx_none_land) * 4.0

    # Limb must be weaker than fin and limbless in open marine water, and stronger in shallows
    dx_limb_marine, _, _ = SegmentedBody(
        x=0.0, y=0.0, appendage_type="limb", appendage_development=0.9, limb_articulation=0.9
    ).step_physics([0.9, 0.2, 0.9], [0.1, 0.8, 0.1], viscosity=0.85, ground_friction=0.02, gravity=0.05)
    assert abs(dx_fin_water) > abs(dx_limb_marine) * 1.5
    assert abs(dx_none_water) > abs(dx_limb_marine) * 1.2

    dx_limb_shallows, _, _ = SegmentedBody(
        x=0.0, y=0.0, appendage_type="limb", appendage_development=0.9, limb_articulation=0.9
    ).step_physics([0.9, 0.2, 0.9], [0.1, 0.8, 0.1], viscosity=0.50, ground_friction=0.38, gravity=0.35, appendage_drive=(0.8, 0.8))
    dx_none_shallows, _, _ = SegmentedBody(x=0.0, y=0.0, appendage_type="none").step_physics(
        [0.9, 0.2, 0.9], [0.1, 0.8, 0.1], viscosity=0.50, ground_friction=0.38, gravity=0.35
    )
    assert abs(dx_limb_shallows) > abs(dx_none_shallows) * 2.0


def test_gradual_appendage_transition_and_tagmosis() -> None:
    rng = random.Random(21)
    base = Genome.random(rng, num_segments=5, num_neurons=6, num_inputs=13)
    base.appendage_type = "none"
    base.appendage_development = 0.0

    # Over mutations, none never jumps directly to limb in a single mutation step
    for _ in range(50):
        child = base.mutate(rng, mutation_rate=0.5, mutate_morphology=True)
        assert child.appendage_type in ("none", "bristle", "fin")
        if child.appendage_type != "none":
            assert child.appendage_development <= 0.35

    # Tagmosis differentiates head, trunk, and tail widths and lengths
    tagged = SegmentedBody(
        x=10.0,
        y=10.0,
        num_segments=5,
        segment_length=0.4,
        body_width=0.3,
        head_specialization=0.8,
        trunk_specialization=0.9,
        tail_propulsion_ratio=0.8,
    )
    widths = tagged.segment_widths()
    assert len(widths) == 5
    assert widths[1] > widths[0] > widths[-1]  # trunk widest, tail tapered

    pts = tagged.segment_positions()
    head_len = math.hypot(pts[1][0] - pts[0][0], pts[1][1] - pts[0][1])
    tail_len = math.hypot(pts[-1][0] - pts[-2][0], pts[-1][1] - pts[-2][1])
    assert tail_len > head_len


def test_zone_nutrient_cycling_prevents_marine_starvation() -> None:
    rng = random.Random(77)
    cfg = EnvironmentConfig(width=80.0, height=50.0, max_nutrients=40, spatial_biomes=True)
    env = Environment2D(config=cfg)
    # Pre-fill terrestrial zone with uneaten nutrients
    for _ in range(15):
        env.nutrients.append(NutrientSource(x=rng.uniform(60.0, 78.0), y=rng.uniform(2.0, 48.0), amount=0.45))

    env.spawn_nutrients(rng)
    marine_cnt = sum(1 for n in env.nutrients if env.zone_at(n.x, n.y) == "marine")
    shallows_cnt = sum(1 for n in env.nutrients if env.zone_at(n.x, n.y) == "shallows")
    assert marine_cnt >= 16
    assert shallows_cnt >= 7
    assert len(env.nutrients) <= 40


def test_allometric_metabolic_and_genetic_lifespan_scaling() -> None:
    cfg = PhysiologyConfig(max_age=450)
    # Larger body size -> longer lifespan
    assert cfg.effective_max_age(body_size=2.0, metabolic_multiplier=1.0, lifespan_scale=1.0) > cfg.effective_max_age(
        body_size=0.8, metabolic_multiplier=1.0, lifespan_scale=1.0
    )
    # Higher metabolic rate -> shorter lifespan (rate-of-living)
    assert cfg.effective_max_age(body_size=1.0, metabolic_multiplier=0.7, lifespan_scale=1.0) > cfg.effective_max_age(
        body_size=1.0, metabolic_multiplier=1.6, lifespan_scale=1.0
    )
    # Genetic lifespan_scale inherits, mutates, and trades off with basal metabolism
    rng = random.Random(31)
    g = Genome.random(rng, num_segments=4, num_neurons=6, num_inputs=13)
    g.lifespan_scale = 1.0
    low_cost = g.metabolic_cost_multiplier()
    g.lifespan_scale = 1.6
    high_cost = g.metabolic_cost_multiplier()
    assert high_cost > low_cost

    restored = Genome.from_dict(g.to_dict())
    assert math.isclose(restored.lifespan_scale, 1.6, abs_tol=1e-6)
    assert math.isclose(restored.reproductive_investment, g.reproductive_investment, abs_tol=1e-6)
    assert math.isclose(restored.mutation_rate_modifier, g.mutation_rate_modifier, abs_tol=1e-6)


def test_trophic_tradeoff_between_predation_and_foraging() -> None:
    herbivore_eff = plant_forage_efficiency(0.0)
    omnivore_eff = plant_forage_efficiency(0.45)
    carnivore_eff = plant_forage_efficiency(0.85)
    assert math.isclose(herbivore_eff, 1.0, abs_tol=1e-6)
    assert 0.20 <= omnivore_eff < 0.60
    assert carnivore_eff == 0.0
    assert trophic_guild(0.1) == "herbivore"
    assert trophic_guild(0.5) == "omnivore"
    assert trophic_guild(0.85) == "carnivore"


def test_predation_energy_threshold_and_power_ratio_damage() -> None:
    cfg = PhysiologyConfig()
    # Above energy threshold (>= 0.45), combat power does not depend on extra energy
    prey_a = HomeostaticState(energy=0.50, integrity=1.0)
    prey_b = HomeostaticState(energy=0.95, integrity=1.0)
    pred_a = HomeostaticState(energy=0.60)
    pred_b = HomeostaticState(energy=0.95)
    resolve_predation(1.5, 0.7, pred_a, 1.0, 0.2, prey_a, cfg)
    resolve_predation(1.5, 0.7, pred_b, 1.0, 0.2, prey_b, cfg)
    assert math.isclose(prey_a.integrity, prey_b.integrity, abs_tol=1e-6)

    # Low energy (< 0.45) reduces predator attack power so an otherwise winnable fight fails
    exhausted_pred = HomeostaticState(energy=0.12)
    strong_prey = HomeostaticState(energy=0.80, integrity=1.0)
    assert resolve_predation(1.3, 0.6, exhausted_pred, 1.2, 0.2, strong_prey, cfg) == 0.0
    assert strong_prey.integrity == 1.0

    # Large predator completely consumes much smaller prey in a single strike
    giant_pred = HomeostaticState(energy=0.80)
    tiny_prey = HomeostaticState(energy=0.60, integrity=1.0)
    gained = resolve_predation(3.5, 0.9, giant_pred, 0.8, 0.1, tiny_prey, cfg)
    assert gained > 0.0
    assert tiny_prey.integrity == 0.0
    assert tiny_prey.energy == 0.0


def test_non_lethal_biting_has_net_negative_energy_and_carnivore_reversion() -> None:
    cfg = PhysiologyConfig()
    # Mutual/non-lethal biting must lose total system energy (no phantom energy)
    a = HomeostaticState(energy=0.60, integrity=1.0)
    b = HomeostaticState(energy=0.60, integrity=1.0)
    total_before = a.energy + b.energy
    gained = resolve_predation(1.3, 0.55, a, 1.0, 0.2, b, cfg)
    assert gained > 0.0
    assert b.integrity > 0.0
    assert (a.energy + b.energy) < total_before

    # Carnivore lineage can revert back to herbivory over mutations
    rng = random.Random(101)
    carn = Genome.random(rng, num_segments=4, num_neurons=6, num_inputs=13)
    carn.predation_trait = 0.85
    saw_herbivore = False
    curr = carn
    for _ in range(40):
        curr = curr.mutate(rng, mutation_rate=0.4, mutate_morphology=True)
        if curr.predation_trait < 0.35:
            saw_herbivore = True
            break
    assert saw_herbivore


def test_remote_sensors_and_spatial_biomes() -> None:
    cfg = EnvironmentConfig(width=40.0, height=30.0, spatial_biomes=True)
    env = Environment2D(config=cfg)
    assert env.zone_at(5.0, 15.0) == "marine"
    assert env.zone_at(22.0, 15.0) == "shallows"
    assert env.zone_at(35.0, 15.0) == "terrestrial"

    v_m, f_m, g_m, d_m = env.local_physics_at(5.0, 15.0)
    v_t, f_t, g_t, d_t = env.local_physics_at(35.0, 15.0)
    assert v_m > v_t
    assert f_t > f_m and g_t > g_m and d_t > d_m

    env.nutrients.append(NutrientSource(x=10.0, y=3.0, amount=0.4))
    env.obstacles.append(Obstacle(x=9.0, y=5.0, radius=1.0))
    rng = random.Random(10)
    genome = Genome.random(rng, num_segments=4, num_neurons=6, num_inputs=13)
    body = SegmentedBody(x=5.0, y=5.0, heading=0.0)
    state = HomeostaticState()

    vec = BodySensors.sense_with_remote(body, env, state, genome, neighbors=[(11.0, 5.0, 2.0)])
    assert len(vec) == 28
    assert all(math.isfinite(x) for x in vec)
    # Nutrient and obstacle directly ahead should activate remote forward channels
    assert vec[9] > 0.0
    assert vec[12] > 0.0


def test_patchy_nutrients_finite_regen_and_signed_remote_threat() -> None:
    rng = random.Random(202)
    # 1. Finite regeneration budget per step & spatial clustering in patchy mode
    patch_cfg = EnvironmentConfig(
        width=80.0,
        height=50.0,
        max_nutrients=50,
        spatial_biomes=True,
        patchy_nutrients=True,
        patch_radius=4.0,
        nutrient_regen_rate=0.06,
    )
    patch_env = Environment2D(config=patch_cfg)
    patch_env.spawn_nutrients(rng)
    assert 1 <= len(patch_env.nutrients) <= 4  # 6% of 50 = 3

    patch_env.spawn_nutrients(rng, max_spawn=50)
    assert len(patch_env.nutrients) == 50

    uniform_env = Environment2D(
        config=EnvironmentConfig(width=80.0, height=50.0, max_nutrients=50, spatial_biomes=True, patchy_nutrients=False)
    )
    uniform_env.spawn_nutrients(random.Random(202))

    def mean_nn_dist(pts: list[NutrientSource]) -> float:
        dists = []
        for i, a in enumerate(pts):
            best = min(math.hypot(a.x - b.x, a.y - b.y) for j, b in enumerate(pts) if i != j)
            dists.append(best)
        return sum(dists) / len(dists)

    assert mean_nn_dist(patch_env.nutrients) < mean_nn_dist(uniform_env.nutrients)

    centers_before = {k: list(v) for k, v in patch_env.patch_centers.items()}
    patch_env.relocate_nutrient_patches(rng, fraction=1.0)
    assert any(patch_env.patch_centers[k] != centers_before[k] for k in centers_before)

    # 2. Signed lateral remote cue differentiates left vs right prey/predator
    body = SegmentedBody(x=10.0, y=10.0, heading=0.0, num_segments=4, body_width=0.25)
    state = HomeostaticState()
    pred_genome = Genome.random(rng, num_segments=4, num_neurons=6, num_inputs=13)
    pred_genome.predation_trait = 0.80
    vec_prey_left = BodySensors.sense_with_remote(body, patch_env, state, pred_genome, neighbors=[(14.0, 12.0, 0.8)])
    vec_prey_right = BodySensors.sense_with_remote(body, patch_env, state, pred_genome, neighbors=[(14.0, 8.0, 0.8)])
    assert vec_prey_left[11] < 0.0
    assert vec_prey_right[11] > 0.0
    assert math.isclose(vec_prey_left[11], -vec_prey_right[11], abs_tol=1e-6)

    herb_genome = Genome.random(rng, num_segments=4, num_neurons=6, num_inputs=13)
    herb_genome.predation_trait = 0.0
    vec_pred_left = BodySensors.sense_with_remote(body, patch_env, state, herb_genome, neighbors=[(14.0, 12.0, 2.5)])
    vec_pred_right = BodySensors.sense_with_remote(body, patch_env, state, herb_genome, neighbors=[(14.0, 8.0, 2.5)])
    assert vec_pred_left[11] > 0.0
    assert vec_pred_right[11] < 0.0


def test_physics_discourages_rigid_circling_and_reports_purposeful_metrics(tmp_path: Path) -> None:
    from run_daily_evolution import _format_daily_report

    # Undulating swimmer travels farther and spends less cost per distance than rigidly curved swimmer
    undul = SegmentedBody(x=0.0, y=0.0, heading=0.0, num_segments=4)
    rigid = SegmentedBody(x=0.0, y=0.0, heading=0.0, num_segments=4)
    cost_undul = 0.0
    cost_rigid = 0.0
    for tick in range(30):
        phase = math.sin(tick * 0.6)
        _, _, cu = undul.step_physics(
            [0.85 if phase > 0 else 0.15] * 3,
            [0.15 if phase > 0 else 0.85] * 3,
            viscosity=0.45,
        )
        _, _, cr = rigid.step_physics([0.95] * 3, [0.05] * 3, viscosity=0.45)
        cost_undul += cu
        cost_rigid += cr

    net_undul = math.hypot(undul.x, undul.y)
    net_rigid = math.hypot(rigid.x, rigid.y)
    assert net_undul > net_rigid * 1.5
    assert (cost_undul / max(1e-6, net_undul)) < (cost_rigid / max(1e-6, net_rigid))

    # Daily cycle produces purposeful motion metrics and formats them into report
    cp_path = tmp_path / "cp_purpose.json"
    res = run_daily_cycle(checkpoint_path=cp_path, epochs=2, epoch_steps=20, seed_base=61)
    summary = res["summary"]
    assert 0.0 <= float(summary["motion_straightness"]) <= 1.0  # type: ignore[arg-type]
    assert -1.0 <= float(summary["foraging_alignment"]) <= 1.0  # type: ignore[arg-type]
    assert float(summary["steering_gain"]) >= 0.0  # type: ignore[arg-type]

    report = _format_daily_report(res, "2026-12-14")
    assert "移動 直進度" in report
    assert "目標追跡度" in report
    assert "操舵応答度" in report


def test_wall_collision_reflection_prevents_pinning() -> None:
    env = Environment2D(config=EnvironmentConfig(width=40.0, height=30.0))

    # Interior position passes through untouched
    nx, ny, nh, impact = env.resolve_wall_collision(10.0, 10.0, 0.5, margin=0.25)
    assert (nx, ny, nh, impact) == (10.0, 10.0, 0.5, 0.0)

    # Left wall hit reflects x inside and flips horizontal velocity eastward
    nx, ny, nh, impact = env.resolve_wall_collision(-0.3, 10.0, math.pi, margin=0.25)
    assert nx > 0.25
    assert math.cos(nh) > 0.9
    assert impact > 0.0

    # Top-right corner hit reflects both x and y inward
    nx, ny, nh, impact = env.resolve_wall_collision(40.4, 30.4, math.pi / 4.0, margin=0.25)
    assert nx < 39.75 and ny < 29.75
    assert math.cos(nh) < 0.0 and math.sin(nh) < 0.0
    assert impact > 0.0

    # Straight swimmer heading into the left wall bounces back into the interior
    body = SegmentedBody(x=1.0, y=15.0, heading=math.pi, num_segments=4)
    for _ in range(20):
        body.step_physics([0.6] * 3, [0.6] * 3, viscosity=0.85, dt=0.1)
        body.x, body.y, body.heading, _ = env.resolve_wall_collision(
            body.x, body.y, body.heading, margin=body.effective_body_width
        )
    assert body.x > 3.0
    assert math.cos(body.heading) > 0.5


def test_zone_nutrient_payoff_crossover_and_navigator_advice(tmp_path: Path) -> None:
    from emergent_body_ai.controller import EnvironmentParameters, advise_macro_event

    rng = random.Random(303)
    # 1. Shallows & terrestrial nutrients carry higher energy payoff than marine
    cfg = EnvironmentConfig(width=80.0, height=50.0, max_nutrients=40, nutrient_energy=0.50, spatial_biomes=True)
    env = Environment2D(config=cfg)
    env.spawn_nutrients(rng)
    marine_amts = [n.amount for n in env.nutrients if env.zone_at(n.x, n.y) == "marine"]
    shallows_amts = [n.amount for n in env.nutrients if env.zone_at(n.x, n.y) == "shallows"]
    terr_amts = [n.amount for n in env.nutrients if env.zone_at(n.x, n.y) == "terrestrial"]
    assert marine_amts and shallows_amts and terr_amts
    assert max(marine_amts) < min(shallows_amts) < min(terr_amts)

    # 2. Genome.crossover recombines compatible traits and preserves valid shapes
    g1 = Genome.random(rng, num_segments=4, num_neurons=6, num_inputs=13, plasticity_enabled=True)
    g2 = Genome.random(rng, num_segments=5, num_neurons=8, num_inputs=13, plasticity_enabled=True)
    g1.desiccation_resistance = 0.90
    g2.desiccation_resistance = 0.10
    child = g1.crossover(g2, rng)
    assert 0.10 <= child.desiccation_resistance <= 0.90
    assert len(child.weights) == child.num_neurons
    assert len(child.output_weights) == (child.num_segments - 1) * 2

    # 3. Navigator recommends climate_oscillation when high-pop steady state stalls on reversal learning
    advice = advise_macro_event(
        stagnation_streak=0,
        env_params=EnvironmentParameters(active_event="none", max_nutrients=126),
        population=260,
        genetic_diversity=1.15,
        map_elites_coverage=0.80,
        unseen_survival_rate=1.0,
        reversal_learning_advantage=0.00002,
        goal_conflict_score=0.77,
    )
    assert advice.action == "trigger"
    assert advice.event == "climate_oscillation"
    assert "栄養減" in advice.reason

    # 4. Daily cycle records crossover_events
    cp_path = tmp_path / "cp_xover.json"
    res = run_daily_cycle(checkpoint_path=cp_path, epochs=1, epoch_steps=15, seed_base=99)
    assert "crossover_events" in res["summary"]  # type: ignore[operator]


def test_neutral_neuron_expansion_crossover_inheritance_and_temporal_hazards() -> None:
    from emergent_body_ai.nervous_system import CTRNN

    rng = random.Random(404)
    # 1. Neutral neuron addition keeps output disturbance minimal & cost relaxed up to 10 neurons
    base = Genome.random(rng, num_segments=4, num_neurons=6, num_inputs=13, plasticity_enabled=True)
    grown = base.copy()
    # Force a +1 neuron growth by sampling until num_neurons increases
    for _ in range(200):
        cand = base.mutate(rng, mutation_rate=0.45, mutate_neural_structure=True, min_neurons=4, max_neurons=16)
        if cand.num_neurons == 7:
            grown = cand
            break
    assert grown.num_neurons == 7
    assert all(abs(row[-1]) < 0.08 for row in grown.output_weights)

    g_6 = base.copy()
    g_10 = base.copy()
    g_10.num_neurons = 10
    assert math.isclose(g_6.metabolic_cost_multiplier(), g_10.metabolic_cost_multiplier(), abs_tol=1e-9)

    # 2. Crossover with larger-brain partner can inherit larger neuron capacity
    small = Genome.random(rng, num_segments=4, num_neurons=4, num_inputs=13)
    large = Genome.random(rng, num_segments=4, num_neurons=8, num_inputs=13)
    inherited_large = any(small.crossover(large, rng).num_neurons == 8 for _ in range(25))
    assert inherited_large
    child_large = small.crossover(large, random.Random(7))
    brain = CTRNN(genome=child_large)
    assert len(brain.step([0.1] * 13, dt=0.1)) == child_large.num_neurons

    # 3. Temporal hazard varies across space and time when dynamic_hazards=True
    static_env = Environment2D(config=EnvironmentConfig(width=80.0, height=50.0, spatial_biomes=True, dynamic_hazards=False))
    assert static_env.temporal_hazard_at(40.0, 25.0, step=15) == 0.0

    dyn_env = Environment2D(config=EnvironmentConfig(width=80.0, height=50.0, spatial_biomes=True, dynamic_hazards=True))
    h_t0 = dyn_env.temporal_hazard_at(40.0, 40.0, step=0)
    h_t15 = dyn_env.temporal_hazard_at(40.0, 40.0, step=15)
    h_t45 = dyn_env.temporal_hazard_at(40.0, 40.0, step=45)
    assert any(abs(a - b) > 1e-4 for a, b in ((h_t0, h_t15), (h_t15, h_t45)))


def test_io_plasticity_and_stronger_hazard_competition() -> None:
    from emergent_body_ai.controller import EnvironmentController, EnvironmentParameters
    from emergent_body_ai.nervous_system import CTRNN
    from emergent_body_ai.state_estimator import EvolutionState, EvolutionStateEstimator

    rng = random.Random(505)
    g = Genome.random(rng, num_segments=4, num_neurons=8, num_inputs=13, plasticity_enabled=True)
    g.learning_rate = 0.20
    brain = CTRNN(genome=g)
    in_before = [list(r) for r in brain.plastic_input_weights]
    out_before = [list(r) for r in brain.plastic_output_weights]

    for _ in range(10):
        brain.step([0.8, 0.9, 0.2, 0.0, 0.0, 0.0, 0.5, 0.0, 0.0, 0.7, 0.8, 0.0, 0.0], dt=0.1)
        brain.apply_plasticity(modulator=2.0, dt=0.1)

    assert brain.plastic_input_weights != in_before
    assert brain.plastic_output_weights != out_before
    assert brain.plasticity_magnitude() > 0.0

    brain.reset_memory()
    assert brain.plastic_input_weights == in_before
    assert brain.plastic_output_weights == out_before
    assert brain.plasticity_magnitude() == 0.0

    # Saturated thriving state gently tightens excessive nutrients to preserve selection pressure
    ctrl = EnvironmentController(strategy="adaptive")
    p = EnvironmentParameters(max_population=260, max_nutrients=141, active_event="climate_oscillation")
    s = EvolutionState(
        epoch=440,
        population=260,
        births_in_epoch=180,
        mean_fitness=0.92,
        mean_drive=0.06,
        genetic_diversity=1.2,
        morphological_diversity=0.6,
        mean_complexity=2.0,
        map_elites_coverage=0.84,
        spatial_coverage=0.9,
        mean_plasticity=0.1,
        occupied_zones=3,
        trophic_guild_count=3,
    )
    next_p = ctrl.propose(p, s, EvolutionStateEstimator.analyze(s, s), rng)
    assert next_p.max_nutrients == 139


def test_reproductive_isolation_and_dynamic_arena_size(tmp_path: Path) -> None:
    from emergent_body_ai.controller import (
        EnvironmentController,
        EnvironmentParameters,
        compute_dynamic_arena_size,
    )
    from emergent_body_ai.state_estimator import EvolutionState, EvolutionStateEstimator

    rng = random.Random(606)
    # 1. Similar genomes can crossover; diverged species (herbivore-fin vs carnivore-limb) are isolated
    base = Genome.random(rng, num_segments=4, num_neurons=6, num_inputs=13)
    base.appendage_type = "fin"
    base.predation_trait = 0.05
    base.desiccation_resistance = 0.15

    kin = base.copy()
    kin.predation_trait = 0.10
    assert base.can_crossover(kin)

    diverged = Genome.random(rng, num_segments=7, num_neurons=12, num_inputs=13)
    diverged.appendage_type = "limb"
    diverged.predation_trait = 0.90
    diverged.desiccation_resistance = 0.90
    assert base.genetic_distance(diverged) > 0.38
    assert not base.can_crossover(diverged)

    # 2. High density + mobility expands arena_width / arena_height smoothly
    ctrl = EnvironmentController(strategy="adaptive")
    p = EnvironmentParameters(max_population=260, arena_width=80.0, arena_height=50.0)
    dense_mobile = EvolutionState(
        epoch=440,
        population=260,
        births_in_epoch=180,
        mean_fitness=0.9,
        mean_drive=0.06,
        genetic_diversity=1.2,
        morphological_diversity=0.6,
        mean_complexity=2.0,
        map_elites_coverage=0.84,
        spatial_coverage=0.95,
        mean_plasticity=0.1,
        occupied_zones=3,
        trophic_guild_count=3,
        mean_mobility=0.85,
    )
    tw, th = compute_dynamic_arena_size(p, dense_mobile)
    assert tw > 80.0 and th > 50.0
    next_p = ctrl.propose(p, dense_mobile, EvolutionStateEstimator.analyze(dense_mobile, dense_mobile), rng)
    assert next_p.arena_width > 80.0
    assert next_p.arena_height > 50.0
    assert next_p.apply_to_config(EnvironmentConfig(spatial_biomes=True)).width == next_p.arena_width

    # 3. Daily cycle reports reproductive_isolation_blocks & arena size
    cp_path = tmp_path / "cp_iso.json"
    res = run_daily_cycle(checkpoint_path=cp_path, epochs=1, epoch_steps=15, seed_base=77)
    assert "reproductive_isolation_blocks" in res["summary"]  # type: ignore[operator]
    assert "arena_width" in res["env_params"]  # type: ignore[operator]


def test_summed_chemotaxis_field_and_nutrient_floor_recovery() -> None:
    from emergent_body_ai.controller import EnvironmentController, EnvironmentParameters
    from emergent_body_ai.state_estimator import EvolutionState, EvolutionStateEstimator

    # 1. Dense nutrient cluster on the right (+x) outweighs a single stray nutrient on the left (-x)
    env = Environment2D(config=EnvironmentConfig(width=40.0, height=20.0))
    env.nutrients = [
        NutrientSource(x=17.0, y=10.0, amount=0.45),  # 3u west (stray)
        NutrientSource(x=24.0, y=10.0, amount=0.45),  # 4u east (cluster)
        NutrientSource(x=24.5, y=10.3, amount=0.45),
        NutrientSource(x=24.5, y=9.7, amount=0.45),
    ]
    dx, dy, intensity = env.chemical_gradient_at(20.0, 10.0)
    assert dx > 0.85
    assert abs(dy) < 0.2
    assert intensity > 0.3

    # 2. Thriving state recovers depleted nutrients (< nut_floor) and tightens comfortable nutrients (> nut_floor)
    ctrl = EnvironmentController(strategy="adaptive")
    p_low = EnvironmentParameters(max_population=163, max_nutrients=38, active_event="climate_oscillation")
    p_high = EnvironmentParameters(max_population=163, max_nutrients=80, active_event="climate_oscillation")
    s = EvolutionState(
        epoch=632,
        population=163,
        births_in_epoch=120,
        mean_fitness=0.88,
        mean_drive=0.10,
        genetic_diversity=1.05,
        morphological_diversity=0.5,
        mean_complexity=2.1,
        map_elites_coverage=0.84,
        spatial_coverage=0.90,
        mean_plasticity=0.02,
        occupied_zones=3,
        trophic_guild_count=1,
        mean_mobility=0.6,
    )
    next_low = ctrl.propose(p_low, s, EvolutionStateEstimator.analyze(s, s), random.Random(11))
    next_high = ctrl.propose(p_high, s, EvolutionStateEstimator.analyze(s, s), random.Random(11))
    assert next_low.max_nutrients == 40
    assert next_high.max_nutrients == 78


def test_daily_cycle_supports_spatial_biomes_and_growth(tmp_path: Path) -> None:
    cp_path = tmp_path / "cp_eco.json"
    res = run_daily_cycle(checkpoint_path=cp_path, epochs=1, epoch_steps=15, seed_base=55)
    summary = res["summary"]
    assert isinstance(summary, dict)
    assert "zone_distribution" in summary
    assert "mean_growth_scale" in summary
    assert 0.35 <= float(summary["mean_growth_scale"]) <= 1.0  # type: ignore[arg-type]
