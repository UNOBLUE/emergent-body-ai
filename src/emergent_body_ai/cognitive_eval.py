"""Cognitive emergence benchmarks: reversal learning ablation and goal-conflict resolution."""

from __future__ import annotations

import math
import random
from typing import Sequence

from emergent_body_ai.body import SegmentedBody
from emergent_body_ai.diversity import plant_forage_efficiency
from emergent_body_ai.environment import Environment2D, EnvironmentConfig, NutrientSource, Obstacle
from emergent_body_ai.genome import Genome
from emergent_body_ai.nervous_system import CTRNN
from emergent_body_ai.physiology import HomeostaticState, PhysiologyConfig
from emergent_body_ai.sensors import BodySensors, SensoryAdapter


def _step_agent(
    genome: Genome,
    body: SegmentedBody,
    brain: CTRNN,
    adapter: SensoryAdapter,
    state: HomeostaticState,
    env: Environment2D,
    phys_cfg: PhysiologyConfig,
    recent_forage: float,
    apply_plasticity: bool,
) -> float:
    """Advance one organism for one tick and return updated recent_forage."""
    raw = BodySensors.sense_with_social(body, env, state, genome, [], phys_cfg)
    vec, _ = adapter.adapt(raw, genome.adaptation_rate)
    deficit = max(0.0, phys_cfg.optimal_energy - state.energy)
    nm = min(1.0, max(-1.0, deficit * 2.0 + genome.exploration_drive_bias - recent_forage * 2.5))

    brain.step(vec, dt=0.1, neuromod_state=nm)
    lm, rm = brain.motor_outputs(body.num_segments)
    _, _, cost = body.step_physics(
        lm,
        rm,
        muscle_strength=genome.muscle_strength,
        viscosity=env.config.viscosity,
        ground_friction=env.config.ground_friction,
        gravity=env.config.gravity,
        dt=0.1,
    )
    body.x, body.y = env.clamp_position(body.x, body.y)
    state.step_metabolism(movement_cost=cost, config=phys_cfg)
    ambient = env.temperature_at(body.x, body.y)
    hazard = env.config.desiccation_hazard * (1.0 - 0.85 * genome.desiccation_resistance)
    state.apply_environmental_effects(ambient_temp=ambient, hazard=hazard, config=phys_cfg)

    foraged = env.forage(body.x, body.y, reach=1.3)
    foraged *= plant_forage_efficiency(genome.predation_trait)
    if foraged > 0.0:
        state.consume_nutrient(foraged, config=phys_cfg)
    new_recent_forage = 0.85 * recent_forage + (0.15 if foraged > 0.0 else 0.0)

    if apply_plasticity:
        drive = state.homeostatic_drive(phys_cfg)
        modulator = (1.0 if foraged > 0.0 else 0.0) - drive
        brain.apply_plasticity(modulator=modulator, dt=0.1)

    return new_recent_forage


def _run_reversal_trial(
    genomes: Sequence[Genome],
    seed: int,
    phase_steps: int,
    enable_plasticity: bool,
) -> tuple[float, float]:
    """Run reversal-learning trial; returns (post_reversal_mean_drive, survival_rate)."""
    rng = random.Random(seed)
    cfg = EnvironmentConfig(
        max_nutrients=10,
        nutrient_energy=0.38,
        temp_gradient_x=-0.03,
        viscosity=0.50,
        ground_friction=0.35,
        gravity=0.25,
        desiccation_hazard=0.002,
    )
    phys_cfg = PhysiologyConfig(max_age=400, basal_metabolism=0.0020)
    env = Environment2D(config=cfg)
    env.spawn_nutrients(rng)

    agents: list[tuple[Genome, SegmentedBody, CTRNN, SensoryAdapter, HomeostaticState, float]] = []
    for g in genomes:
        g_copy = g.copy()
        if not enable_plasticity:
            g_copy.plasticity_enabled = False
        body = SegmentedBody(
            x=rng.uniform(3.0, cfg.width - 3.0),
            y=rng.uniform(3.0, cfg.height - 3.0),
            heading=rng.uniform(0.0, 2.0 * math.pi),
            num_segments=g_copy.num_segments,
            segment_length=g_copy.segment_length,
            body_width=g_copy.body_width,
            appendage_type=g_copy.appendage_type,
        )
        agents.append(
            (
                g_copy,
                body,
                CTRNN(genome=g_copy),
                SensoryAdapter(num_channels=g_copy.num_inputs),
                HomeostaticState(),
                0.0,
            )
        )

    post_drives: list[float] = []
    total_steps = phase_steps * 2
    for step_idx in range(total_steps):
        if step_idx == phase_steps:
            env.shift_environment(
                rng,
                new_temp_gradient_x=0.03,
                relocate_fraction=1.0,
            )
        env.spawn_nutrients(rng)
        for idx, (g, body, brain, adapter, state, rf) in enumerate(agents):
            if not state.is_alive(phys_cfg):
                continue
            new_rf = _step_agent(
                g, body, brain, adapter, state, env, phys_cfg, rf, apply_plasticity=enable_plasticity
            )
            agents[idx] = (g, body, brain, adapter, state, new_rf)
            if step_idx >= phase_steps and state.is_alive(phys_cfg):
                post_drives.append(state.homeostatic_drive(phys_cfg))

    alive = sum(1 for _, _, _, _, s, _ in agents if s.is_alive(phys_cfg))
    survival = alive / max(1, len(agents))
    mean_post_drive = sum(post_drives) / len(post_drives) if post_drives else 1.0
    return mean_post_drive, survival


def evaluate_reversal_learning(
    genomes: Sequence[Genome],
    seed: int = 42,
    phase_steps: int = 40,
) -> dict[str, float]:
    """Compare post-reversal adaptation between plastic and plasticity-ablated clones."""
    sample = list(genomes[:10])
    if not sample:
        return {
            "reversal_post_drive_plastic": 1.0,
            "reversal_post_drive_ablated": 1.0,
            "reversal_learning_advantage": 0.0,
            "reversal_survival_rate": 0.0,
        }

    drive_plastic, surv_plastic = _run_reversal_trial(
        sample, seed=seed + 101, phase_steps=phase_steps, enable_plasticity=True
    )
    drive_ablated, _ = _run_reversal_trial(
        sample, seed=seed + 101, phase_steps=phase_steps, enable_plasticity=False
    )
    return {
        "reversal_post_drive_plastic": round(drive_plastic, 6),
        "reversal_post_drive_ablated": round(drive_ablated, 6),
        "reversal_learning_advantage": round(drive_ablated - drive_plastic, 6),
        "reversal_survival_rate": round(surv_plastic, 4),
    }


def evaluate_goal_conflict(
    genomes: Sequence[Genome],
    seed: int = 42,
    steps: int = 50,
) -> dict[str, float]:
    """Evaluate decision-making under competing hunger and thermal-stress goals."""
    sample = list(genomes[:10])
    if not sample:
        return {
            "goal_conflict_score": 0.0,
            "goal_conflict_survival_rate": 0.0,
        }

    rng = random.Random(seed + 202)
    cfg = EnvironmentConfig(
        max_nutrients=8,
        nutrient_energy=0.40,
        base_temp=0.68,
        temp_gradient_x=0.04,
        viscosity=0.50,
        ground_friction=0.35,
        gravity=0.25,
        desiccation_hazard=0.002,
    )
    phys_cfg = PhysiologyConfig(max_age=400, basal_metabolism=0.0020)
    env = Environment2D(config=cfg)
    env.spawn_nutrients(rng)

    agents: list[tuple[Genome, SegmentedBody, CTRNN, SensoryAdapter, HomeostaticState, float]] = []
    for g in sample:
        g_copy = g.copy()
        body = SegmentedBody(
            x=cfg.width * 0.65,
            y=rng.uniform(3.0, cfg.height - 3.0),
            heading=rng.uniform(0.0, 2.0 * math.pi),
            num_segments=g_copy.num_segments,
            segment_length=g_copy.segment_length,
            body_width=g_copy.body_width,
            appendage_type=g_copy.appendage_type,
        )
        # Start hungry and mildly overheated so foraging and thermoregulation compete
        state = HomeostaticState(energy=0.42, temperature=0.74, integrity=1.0)
        agents.append(
            (
                g_copy,
                body,
                CTRNN(genome=g_copy),
                SensoryAdapter(num_channels=g_copy.num_inputs),
                state,
                0.0,
            )
        )

    drives: list[float] = []
    for _ in range(steps):
        env.spawn_nutrients(rng)
        for idx, (g, body, brain, adapter, state, rf) in enumerate(agents):
            if not state.is_alive(phys_cfg):
                continue
            new_rf = _step_agent(
                g, body, brain, adapter, state, env, phys_cfg, rf, apply_plasticity=True
            )
            agents[idx] = (g, body, brain, adapter, state, new_rf)
            if state.is_alive(phys_cfg):
                drives.append(state.homeostatic_drive(phys_cfg))

    alive = sum(1 for _, _, _, _, s, _ in agents if s.is_alive(phys_cfg))
    survival = alive / max(1, len(agents))
    mean_drive = sum(drives) / len(drives) if drives else 1.0
    score = max(0.0, min(1.0, 1.0 - mean_drive)) * survival
    return {
        "goal_conflict_score": round(score, 6),
        "goal_conflict_survival_rate": round(survival, 4),
    }


def compute_brain_sparsity(genomes: Sequence[Genome], threshold: float = 0.25) -> float:
    """Return fraction of recurrent weights with |w_ij| < threshold across genomes."""
    if not genomes:
        return 0.0
    ratios: list[float] = []
    for g in genomes:
        total = 0
        near_zero = 0
        for row in g.weights:
            for w in row:
                total += 1
                if abs(w) < threshold:
                    near_zero += 1
        if total > 0:
            ratios.append(near_zero / total)
    return round(sum(ratios) / len(ratios), 4) if ratios else 0.0


def compute_brain_mean_abs_weight(genomes: Sequence[Genome]) -> float:
    """Return mean absolute recurrent synaptic weight across a sample of genomes."""
    means: list[float] = []
    for g in genomes:
        total = 0.0
        count = 0
        for row in g.weights:
            for w in row:
                total += abs(w)
                count += 1
        if count > 0:
            means.append(total / count)
    return round(sum(means) / len(means), 4) if means else 0.0


def evaluate_vs_random_brain(
    genomes: Sequence[Genome],
    seed: int = 42,
    sample_limit: int = 16,
    steps: int = 120,
) -> dict[str, float]:
    """Compare evolved brains against matched-morphology random brains in a patchy arena."""
    if not genomes:
        return {"null_delta_forage": 0.0, "null_delta_survival": 0.0}
    stride = max(1, len(genomes) // sample_limit)
    sample = list(genomes[::stride][:sample_limit])

    def _run_group(is_random: bool) -> tuple[float, float, float, float]:
        env_rng = random.Random(seed + 505)
        cfg = EnvironmentConfig(
            width=80.0,
            height=50.0,
            max_nutrients=55,
            nutrient_energy=0.45,
            obstacle_count=8,
            spatial_biomes=True,
            patchy_nutrients=True,
            patch_radius=5.5,
            nutrient_regen_rate=0.05,
            viscosity=0.45,
            ground_friction=0.5,
            gravity=0.45,
            desiccation_hazard=0.0025,
            reversible_food_cues=True,
            continuous_spatial_food_cues=True,
            current_strength=0.18,
        )
        phys_cfg = PhysiologyConfig(max_age=450, basal_metabolism=0.0020)
        env = Environment2D(config=cfg)
        env.spawn_nutrients(env_rng, max_spawn=cfg.max_nutrients)
        env.spawn_obstacles(env_rng)

        total_gained = 0.0
        total_cost = 0.0
        alive = 0
        for idx, orig_g in enumerate(sample):
            arng = random.Random((seed + 909) * 100 + idx)
            if is_random:
                g = orig_g.copy()
                rnd_brain = Genome.random(
                    arng,
                    num_segments=orig_g.num_segments,
                    num_neurons=orig_g.num_neurons,
                    num_inputs=orig_g.num_inputs,
                )
                g.weights = rnd_brain.weights
                g.input_weights = rnd_brain.input_weights
                g.output_weights = rnd_brain.output_weights
                g.biases = rnd_brain.biases
                g.taus = rnd_brain.taus
            else:
                g = orig_g.copy()

            body = SegmentedBody(
                x=arng.uniform(5.0, cfg.width - 5.0),
                y=arng.uniform(5.0, cfg.height - 5.0),
                heading=arng.uniform(0.0, 2.0 * math.pi),
                num_segments=g.num_segments,
                segment_length=g.segment_length,
                body_width=g.body_width,
                appendage_type=g.appendage_type,
                appendage_development=g.appendage_development,
                tail_propulsion_ratio=g.tail_propulsion_ratio,
                limb_articulation=g.limb_articulation,
                head_specialization=g.head_specialization,
                trunk_specialization=g.trunk_specialization,
            )
            state = HomeostaticState(energy=0.60, temperature=0.50, integrity=1.0)
            brain = CTRNN(genome=g)
            adapter = SensoryAdapter(num_channels=g.num_inputs)
            env.food_season_phase = (idx * 0.7) % (2.0 * math.pi)
            rf = 0.0
            for step_idx in range(steps):
                env.advance_food_season(2.0 * math.pi / 2160.0)
                if not state.is_alive(phys_cfg):
                    break
                prev_drive = state.homeostatic_drive(phys_cfg)
                raw = BodySensors.sense_with_remote(body, env, state, g, [], phys_cfg, sim_step=step_idx)
                vec, cm = adapter.adapt(raw, g.adaptation_rate)
                deficit = max(0.0, phys_cfg.optimal_energy - state.energy)
                nm = min(1.0, max(-1.0, deficit * 2.0 + g.exploration_drive_bias - rf * 2.5))
                brain.step(vec, dt=0.1, neuromod_state=nm)
                lm, rm = brain.motor_outputs(body.num_segments)
                app_drive = brain.appendage_outputs()
                visc, fric, grav, local_des = env.local_physics_at(body.x, body.y)
                _, _, mc = body.step_physics(
                    lm,
                    rm,
                    muscle_strength=g.muscle_strength,
                    viscosity=visc,
                    ground_friction=fric,
                    gravity=grav,
                    dt=0.1,
                    appendage_drive=app_drive,
                )
                fx, fy = env.flow_at(body.x, body.y, step_idx)
                body.x += fx * 0.1
                body.y += fy * 0.1
                body.x, body.y, body.heading, wi = env.resolve_wall_collision(
                    body.x, body.y, body.heading, margin=body.effective_body_width
                )
                body.x, body.y, body.heading, oi = env.resolve_obstacle_collision_with_heading(
                    body.x, body.y, body.heading, body_radius=body.effective_body_width
                )
                sig_out = brain.signal_output()
                step_sig_cost = 0.00015 * sig_out * sig_out
                step_move_cost = mc + 0.006 * oi + 0.003 * wi + brain.dynamic_energy_cost() + step_sig_cost
                total_cost += step_move_cost + phys_cfg.basal_metabolism * g.metabolic_cost_multiplier()
                state.step_metabolism(
                    movement_cost=step_move_cost,
                    config=phys_cfg,
                )
                amb = env.temperature_at(body.x, body.y)
                hz = local_des * (1.0 - 0.85 * g.desiccation_resistance) + 0.045 * oi + 0.025 * wi
                state.apply_environmental_effects(ambient_temp=amb, hazard=hz, config=phys_cfg)
                gained = env.forage(body.x, body.y, reach=1.3)
                total_gained += gained
                if gained > 0.0:
                    state.consume_nutrient(gained, config=phys_cfg)
                elif gained < 0.0:
                    state.energy = max(0.0, state.energy + gained)
                rf = 0.85 * rf + gained
                drive = state.homeostatic_drive(phys_cfg)
                brain.apply_plasticity(
                    modulator=(prev_drive - drive) * 5.0 + gained * 2.0 + 0.5 * cm,
                    dt=0.1,
                    return_magnitude=False,
                )
                env.spawn_nutrients(env_rng, max_spawn=cfg.max_nutrients)
            if state.is_alive(phys_cfg):
                alive += 1
        n = max(1, len(sample))
        return total_gained / n, alive / n, (total_gained - total_cost) / n, env.good_food_ratio()

    evo_forage, evo_surv, evo_net_e, evo_good = _run_group(is_random=False)
    rnd_forage, rnd_surv, rnd_net_e, rnd_good = _run_group(is_random=True)
    return {
        "null_delta_forage": round(evo_forage - rnd_forage, 4),
        "null_delta_survival": round(evo_surv - rnd_surv, 4),
        "null_delta_net_energy": round(evo_net_e - rnd_net_e, 4),
        "null_delta_good_food": round(evo_good - rnd_good, 4),
    }


def evaluate_occluded_memory(
    genomes: Sequence[Genome],
    seed: int = 42,
    sample_limit: int = 20,
) -> dict[str, float]:
    """Measure working-memory steering toward a nutrient after an obstacle occludes sight.

    Compares evolved brains against matched-body random brains to control for inertial drift.
    """
    if not genomes:
        return {"occluded_memory_advantage": 0.0}
    stride = max(1, len(genomes) // sample_limit)
    sample = list(genomes[::stride][:sample_limit])

    def _run_group(is_random: bool) -> float:
        total_align = 0.0
        count = 0
        for idx, orig_g in enumerate(sample):
            arng = random.Random((seed + 131) * 100 + idx)
            g = orig_g.copy()
            if is_random:
                rnd = Genome.random(
                    arng,
                    num_segments=orig_g.num_segments,
                    num_neurons=orig_g.num_neurons,
                    num_inputs=orig_g.num_inputs,
                )
                g.weights = rnd.weights
                g.input_weights = rnd.input_weights
                g.output_weights = rnd.output_weights
                g.biases = rnd.biases
                g.taus = rnd.taus

            side = 1.0 if (idx % 2 == 0) else -1.0
            tx, ty = 40.0 + 10.0, 25.0 + side * 4.5
            env = Environment2D(
                config=EnvironmentConfig(
                    width=80.0,
                    height=50.0,
                    max_nutrients=0,
                    obstacle_count=0,
                    reversible_food_cues=True,
            continuous_spatial_food_cues=True,
                )
            )
            env.nutrients = [NutrientSource(x=tx, y=ty, amount=0.5, cue_type=0)]
            body = SegmentedBody(
                x=40.0,
                y=25.0,
                heading=0.0,
                num_segments=g.num_segments,
                segment_length=g.segment_length,
                body_width=g.body_width,
                appendage_type=g.appendage_type,
                appendage_development=g.appendage_development,
                tail_propulsion_ratio=g.tail_propulsion_ratio,
                limb_articulation=g.limb_articulation,
                head_specialization=g.head_specialization,
                trunk_specialization=g.trunk_specialization,
            )
            state = HomeostaticState(energy=0.60, temperature=0.50, integrity=1.0)
            brain = CTRNN(genome=g)
            adapter = SensoryAdapter(num_channels=g.num_inputs)
            phys_cfg = PhysiologyConfig()

            # Phase A (10 ticks): clear line of sight to acquire target
            for t_idx in range(10):
                raw = BodySensors.sense_with_remote(body, env, state, g, [], phys_cfg, sim_step=t_idx)
                vec, _ = adapter.adapt(raw, g.adaptation_rate)
                brain.step(vec, dt=0.1)
                lm, rm = brain.motor_outputs(body.num_segments)
                body.step_physics(lm, rm, muscle_strength=g.muscle_strength, dt=0.1, appendage_drive=brain.appendage_outputs())

            # Phase B (10 ticks): occlude target with an obstacle halfway along the sightline
            mx, my = 0.5 * (body.x + tx), 0.5 * (body.y + ty)
            env.obstacles = [Obstacle(x=mx, y=my, radius=1.5)]
            # Clear chemical cue during occlusion probe so only memory/heading persists
            env.nutrients = []
            for t_idx in range(10):
                raw = BodySensors.sense_with_remote(body, env, state, g, [], phys_cfg, sim_step=10 + t_idx)
                vec, _ = adapter.adapt(raw, g.adaptation_rate)
                brain.step(vec, dt=0.1)
                lm, rm = brain.motor_outputs(body.num_segments)
                dx, dy, _ = body.step_physics(lm, rm, muscle_strength=g.muscle_strength, dt=0.1, appendage_drive=brain.appendage_outputs())
                dist = math.hypot(dx, dy)
                if dist > 1e-6:
                    to_x, to_y = tx - body.x, ty - body.y
                    to_len = math.hypot(to_x, to_y)
                    if to_len > 1e-6:
                        total_align += (dx * to_x + dy * to_y) / (dist * to_len)
                        count += 1
        return total_align / max(1, count)

    return {"occluded_memory_advantage": round(_run_group(False) - _run_group(True), 4)}


def evaluate_cognitive_suite(genomes: Sequence[Genome], seed: int = 42) -> dict[str, float]:
    """Run all cognitive benchmarks and merge metrics."""
    rev = evaluate_reversal_learning(genomes, seed=seed)
    conf = evaluate_goal_conflict(genomes, seed=seed)
    occ = evaluate_occluded_memory(genomes, seed=seed)
    null_seeds = (seed, seed + 59, seed + 160)
    null_runs = [evaluate_vs_random_brain(genomes, seed=s) for s in null_seeds]
    null_cmp = {
        "null_delta_forage": round(sum(r["null_delta_forage"] for r in null_runs) / len(null_runs), 4),
        "null_delta_survival": round(sum(r["null_delta_survival"] for r in null_runs) / len(null_runs), 4),
        "null_delta_net_energy": round(sum(r["null_delta_net_energy"] for r in null_runs) / len(null_runs), 4),
        "null_delta_good_food": round(sum(r["null_delta_good_food"] for r in null_runs) / len(null_runs), 4),
    }
    brain_stats = {
        "brain_sparsity": compute_brain_sparsity(genomes),
        "brain_mean_abs_w": compute_brain_mean_abs_weight(genomes),
    }
    return {**rev, **conf, **occ, **null_cmp, **brain_stats}
