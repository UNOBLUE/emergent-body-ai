"""Daily continuous biological evolution runner with checkpointing and email directives."""

from __future__ import annotations

import argparse
import datetime as dt
import math
import os
import random
import sys
from collections import Counter
from dataclasses import dataclass, replace
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT_DIR / "src"))
sys.path.insert(0, str(ROOT_DIR / "scripts"))

from emergent_body_ai.body import SegmentedBody
from emergent_body_ai.checkpoint import (
    EvolutionCheckpoint,
    SavedOrganism,
    load_checkpoint,
    rollback_to_day,
    save_checkpoint,
)
from emergent_body_ai.cognitive_eval import evaluate_cognitive_suite
from emergent_body_ai.controller import (
    EnvironmentController,
    EnvironmentParameters,
    advise_macro_event,
    compute_control_reward,
)
from emergent_body_ai.diversity import (
    MAPElitesArchive,
    evaluate_cognitive_niches,
    evaluate_swarming_step,
    plant_forage_efficiency,
    resolve_predation,
    trophic_guild,
)
from emergent_body_ai.environment import Environment2D, EnvironmentConfig
from emergent_body_ai.genome import Genome, genetic_diversity
from emergent_body_ai.mail_directive import (
    EvolutionDirective,
    apply_directive_to_params,
    fetch_latest_reply_directive,
    parse_directive_text,
)
from emergent_body_ai.nervous_system import CTRNN
from emergent_body_ai.physiology import HomeostaticState, PhysiologyConfig
from emergent_body_ai.selection import select_survivors
from emergent_body_ai.sensors import BodySensors, SensoryAdapter
from emergent_body_ai.state_estimator import EvolutionState, EvolutionStateEstimator
from emergent_body_ai.visualization import (
    AgentTracePoint,
    FrameOrganism,
    FrameSnapshot,
    StepSnapshot,
    render_evolution_gif,
    render_history_trend_png,
    render_simulation_svg,
)

JST = dt.timezone(dt.timedelta(hours=9))


@dataclass
class DailyOrganism:
    agent_id: int
    root_id: int
    genome: Genome
    body: SegmentedBody
    brain: CTRNN
    adapter: SensoryAdapter
    state: HomeostaticState
    recent_forage: float = 0.0
    predation_cooldown: int = 0


def _build_organism(
    agent_id: int,
    root_id: int,
    genome: Genome,
    x: float,
    y: float,
    heading: float,
    state: HomeostaticState,
    neural_states: list[float] | None = None,
    plastic_weights: list[list[float]] | None = None,
    eligibility_traces: list[list[float]] | None = None,
    sensory_baseline: list[float] | None = None,
) -> DailyOrganism:
    return DailyOrganism(
        agent_id=agent_id,
        root_id=root_id,
        genome=genome,
        body=SegmentedBody(
            x=x,
            y=y,
            heading=heading,
            num_segments=genome.num_segments,
            segment_length=genome.segment_length,
            body_width=genome.body_width,
            appendage_type=genome.appendage_type,
            appendage_development=genome.appendage_development,
            tail_propulsion_ratio=genome.tail_propulsion_ratio,
            limb_articulation=genome.limb_articulation,
            head_specialization=genome.head_specialization,
            trunk_specialization=genome.trunk_specialization,
            growth_scale=state.maturity(PhysiologyConfig()),
        ),
        brain=CTRNN(
            genome=genome,
            states=list(neural_states) if neural_states is not None else [],
            plastic_weights=[list(r) for r in plastic_weights] if plastic_weights is not None else [],
            eligibility_traces=[list(r) for r in eligibility_traces] if eligibility_traces is not None else [],
        ),
        adapter=SensoryAdapter(
            num_channels=genome.num_inputs,
            baseline=list(sensory_baseline) if sensory_baseline is not None else [],
        ),
        state=state,
    )


def _probe_signed_steering(sample: list[DailyOrganism], mode: str, steps: int = 15) -> tuple[float, float]:
    """Probe (mean |L-R|, mean signed L-R) for 'both', 'chem', or 'vision' lateral food cues."""
    abs_gains: list[float] = []
    signed_gains: list[float] = []
    for org in sample:
        g = org.genome
        responses: list[float] = []
        for lat_sign in (1.0, -1.0):
            brain = CTRNN(genome=g)
            vec = [0.0] * g.num_inputs
            if mode in ("both", "chem") and g.num_inputs >= 2:
                vec[0] = 0.5
                vec[1] = 0.5 * lat_sign
            if mode in ("both", "vision") and g.num_inputs >= 11:
                vec[9] = 0.5
                vec[10] = 0.8 * lat_sign
            for _ in range(steps):
                brain.step(vec, dt=0.1)
            lm, rm = brain.motor_outputs(g.num_segments)
            responses.append(sum(l - r for l, r in zip(lm, rm)) / max(1, len(lm)))
        diff = responses[0] - responses[1]
        abs_gains.append(abs(diff))
        signed_gains.append(diff)
    return round(sum(abs_gains) / len(abs_gains), 4), round(sum(signed_gains) / len(signed_gains), 4)


def _evaluate_steering_metrics(organisms: list[DailyOrganism], sample_limit: int = 30) -> tuple[float, float]:
    """Measure (mean |steer(L)-steer(R)|, mean signed steer(L)-steer(R) toward food)."""
    if not organisms:
        return 0.0, 0.0
    stride = max(1, len(organisms) // sample_limit)
    sample = organisms[::stride][:sample_limit]
    return _probe_signed_steering(sample, mode="both", steps=15)


def _evaluate_steering_breakdown(organisms: list[DailyOrganism], sample_limit: int = 30) -> dict[str, float]:
    """Measure combined and modality-separated (chem vs vision) steering metrics."""
    if not organisms:
        return {
            "steering_gain": 0.0,
            "steering_toward": 0.0,
            "steering_toward_chem": 0.0,
            "steering_toward_vision": 0.0,
        }
    stride = max(1, len(organisms) // sample_limit)
    sample = organisms[::stride][:sample_limit]
    abs_both, signed_both = _probe_signed_steering(sample, mode="both", steps=15)
    _, signed_chem = _probe_signed_steering(sample, mode="chem", steps=15)
    _, signed_vision = _probe_signed_steering(sample, mode="vision", steps=15)
    return {
        "steering_gain": abs_both,
        "steering_toward": signed_both,
        "steering_toward_chem": signed_chem,
        "steering_toward_vision": signed_vision,
    }


def _evaluate_steering_gain(organisms: list[DailyOrganism], sample_limit: int = 30) -> float:
    """Measure mean left-vs-right motor steering responsiveness to lateral food cues."""
    abs_gain, _ = _evaluate_steering_metrics(organisms, sample_limit=sample_limit)
    return abs_gain


def _morph_diversity(organisms: list[DailyOrganism]) -> float:
    if not organisms:
        return 0.0
    unique_morphs = {
        (o.genome.num_segments, o.genome.appendage_type, o.genome.num_neurons)
        for o in organisms
    }
    return min(1.0, len(unique_morphs) / 10.0)


def _evaluate_unseen(organisms: list[DailyOrganism], seed: int, steps: int = 60) -> dict[str, float]:
    if not organisms:
        return {"unseen_survival_rate": 0.0, "unseen_mean_drive": 1.0}
    rng = random.Random(seed + 777)
    cfg = EnvironmentConfig(
        max_nutrients=10,
        nutrient_energy=0.40,
        temp_gradient_x=-0.025,
        viscosity=0.45,
        ground_friction=0.45,
        gravity=0.40,
        desiccation_hazard=0.003,
    )
    phys_cfg = PhysiologyConfig(max_age=450, basal_metabolism=0.0020)
    env = Environment2D(config=cfg)
    env.spawn_nutrients(rng)
    clones = [
        _build_organism(
            idx + 1,
            o.root_id,
            o.genome.copy(),
            rng.uniform(3.0, cfg.width - 3.0),
            rng.uniform(3.0, cfg.height - 3.0),
            rng.uniform(0.0, 6.283185307),
            HomeostaticState(),
        )
        for idx, o in enumerate(organisms[:15])
    ]
    drives: list[float] = []
    for _ in range(steps):
        env.spawn_nutrients(rng)
        for org in clones:
            if not org.state.is_alive(phys_cfg):
                continue
            raw = BodySensors.sense_with_social(org.body, env, org.state, org.genome, [], phys_cfg)
            vec, cm = org.adapter.adapt(raw, org.genome.adaptation_rate)
            deficit = max(0.0, phys_cfg.optimal_energy - org.state.energy)
            nm = min(1.0, max(-1.0, deficit * 2.0 + org.genome.exploration_drive_bias - org.recent_forage * 2.5))
            org.brain.step(vec, dt=0.1, neuromod_state=nm)
            lm, rm = org.brain.motor_outputs(org.body.num_segments)
            _, _, cost = org.body.step_physics(
                lm, rm,
                muscle_strength=org.genome.muscle_strength,
                viscosity=env.config.viscosity,
                ground_friction=env.config.ground_friction,
                gravity=env.config.gravity,
                dt=0.1,
            )
            org.body.x, org.body.y, org.body.heading, _ = env.resolve_wall_collision(
                org.body.x, org.body.y, org.body.heading, margin=org.body.effective_body_width
            )
            org.state.step_metabolism(movement_cost=cost, config=phys_cfg)
            ambient = env.temperature_at(org.body.x, org.body.y)
            hazard = env.config.desiccation_hazard * (1.0 - 0.85 * org.genome.desiccation_resistance)
            org.state.apply_environmental_effects(ambient_temp=ambient, hazard=hazard, config=phys_cfg)
            gained = env.forage(org.body.x, org.body.y, reach=1.3)
            gained *= plant_forage_efficiency(org.genome.predation_trait)
            org.recent_forage = 0.85 * org.recent_forage + gained
            if gained > 0.0:
                org.state.consume_nutrient(gained, config=phys_cfg)
            drives.append(org.state.homeostatic_drive(phys_cfg))
            org.brain.apply_plasticity(modulator=gained * 2.0 + 0.5 * cm, dt=0.1)
    survivors = sum(1 for c in clones if c.state.is_alive(phys_cfg))
    return {
        "unseen_survival_rate": round(survivors / max(1, len(clones)), 4),
        "unseen_mean_drive": round(sum(drives) / len(drives), 6) if drives else 1.0,
    }


SEASON_POLARITY_STEPS = 1440  # Two full 720-step days per seasonal food-polarity phase
FOOD_SEASON_PERIOD_STEPS = 2160  # Smooth 3-day traveling bloom cycle


def run_daily_cycle(
    checkpoint_path: Path,
    epochs: int = 8,
    epoch_steps: int = 90,
    directive: EvolutionDirective | None = None,
    seed_base: int = 42,
) -> dict[str, object]:
    """Load checkpoint (or initialize), run slow evolution, adjust environment, and save."""
    cp = load_checkpoint(checkpoint_path)
    if cp is None:
        cp = EvolutionCheckpoint()
    if cp.day_count == 0 and not cp.organisms:
        cp.env_params = replace(cp.env_params, max_nutrients=max(cp.env_params.max_nutrients, 60))

    rng = random.Random(seed_base + cp.day_count)
    env_cfg = cp.env_params.apply_to_config(
        EnvironmentConfig(
            width=80.0,
            height=50.0,
            max_nutrients=60,
            nutrient_energy=0.45,
            spatial_biomes=True,
            patchy_nutrients=True,
            patch_radius=5.5,
            nutrient_regen_rate=0.06,
            dynamic_hazards=True,
            reversible_food_cues=True,
            continuous_spatial_food_cues=True,
            current_strength=0.18,
        )
    )
    phys_cfg = PhysiologyConfig(
        max_age=450,
        basal_metabolism=0.0020,
        reproduction_energy_threshold=0.80,
        reproduction_cost=0.38,
        maturation_age=60,
        min_reproduction_age=36,
    )

    applied_directive_summary = "なし"
    if directive is not None and not directive.is_empty():
        if directive.strategy is not None:
            cp.strategy = directive.strategy
        if directive.auto_events_enabled is not None:
            cp.auto_events_enabled = directive.auto_events_enabled
        cp.env_params = apply_directive_to_params(cp.env_params, directive)
        env_cfg = cp.env_params.apply_to_config(env_cfg)
        if directive.steps_override is not None:
            epoch_steps = max(20, directive.steps_override // max(1, epochs))
        if directive.message_id and directive.message_id not in cp.processed_message_ids:
            cp.processed_message_ids.append(directive.message_id)
        applied_directive_summary = (
            f"source={directive.source}, event={directive.event}, strategy={directive.strategy}, "
            f"auto_events={cp.auto_events_enabled}, nutrients_delta={directive.nutrients_delta}, "
            f"raw='{directive.raw_text[:80]}'"
        )
    elif cp.auto_events_enabled and cp.history:
        prev_advice = cp.history[-1].get("event_advice")
        if isinstance(prev_advice, dict):
            prev_action = str(prev_advice.get("action", "hold"))
            prev_cmd = str(prev_advice.get("command", "")).strip()
            if prev_action in ("trigger", "intensify", "clear", "adjust") and prev_cmd:
                auto_dir = parse_directive_text(prev_cmd, source="auto_advice")
                if not auto_dir.is_empty():
                    # Guard against shrinking max_nutrients too far or intensifying during population crashes
                    nut_floor = max(70, int(cp.env_params.max_population * 0.42))
                    low_pop_floor = max(30, int(cp.env_params.max_population * 0.30))
                    if prev_action == "intensify" and len(cp.organisms) < low_pop_floor:
                        applied_directive_summary = (
                            f"auto_skipped(low_pop={len(cp.organisms)}<{low_pop_floor}): '{prev_cmd}'"
                        )
                    elif auto_dir.nutrients_delta < 0 and (
                        cp.env_params.max_nutrients <= nut_floor or len(cp.organisms) < low_pop_floor
                    ):
                        applied_directive_summary = (
                            f"auto_skipped(nut_floor={nut_floor}, pop={len(cp.organisms)}): '{prev_cmd}'"
                        )
                    else:
                        cp.env_params = apply_directive_to_params(cp.env_params, auto_dir)
                        env_cfg = cp.env_params.apply_to_config(env_cfg)
                        applied_directive_summary = (
                            f"source=auto_advice, action={prev_action}, event={auto_dir.event}, "
                            f"nutrients_delta={auto_dir.nutrients_delta}, raw='{prev_cmd}'"
                        )

    env = Environment2D(config=env_cfg)
    if env.config.continuous_spatial_food_cues:
        env.food_season_phase = (2.0 * math.pi * (cp.total_steps % FOOD_SEASON_PERIOD_STEPS)) / FOOD_SEASON_PERIOD_STEPS
    else:
        env.food_value_polarity = 1 if ((cp.total_steps // SEASON_POLARITY_STEPS) % 2 == 0) else -1
    env.spawn_nutrients(rng, max_spawn=env.config.max_nutrients)
    env.spawn_obstacles(rng)

    if cp.organisms:
        organisms = []
        for s in cp.organisms:
            g = s.genome
            baseline = list(s.sensory_baseline) if s.sensory_baseline else []
            if g.num_inputs < 28:
                add_n = 28 - g.num_inputs
                g.input_weights = [
                    list(row) + [rng.gauss(0.0, 0.1) for _ in range(add_n)]
                    for row in g.input_weights
                ]
                g.num_inputs = 28
                if baseline:
                    baseline = baseline + [0.0] * add_n
            organisms.append(
                _build_organism(
                    s.agent_id,
                    s.root_id,
                    g,
                    s.x,
                    s.y,
                    s.heading,
                    s.state,
                    neural_states=s.neural_states,
                    plastic_weights=s.plastic_weights,
                    eligibility_traces=s.eligibility_traces,
                    sensory_baseline=baseline,
                )
            )
    else:
        organisms = []
        for _ in range(30):
            g = Genome.random(rng, num_segments=4, num_neurons=6, num_inputs=28, plasticity_enabled=True)
            organisms.append(
                _build_organism(
                    cp.next_agent_id,
                    cp.next_agent_id,
                    g,
                    rng.uniform(3.0, env_cfg.width * 0.36),
                    rng.uniform(3.0, env_cfg.height - 3.0),
                    rng.uniform(0.0, 6.283185307),
                    HomeostaticState(),
                )
            )
            cp.next_agent_id += 1

    archive = cp.archive
    controller = EnvironmentController(strategy=cp.strategy)
    prev_evo_state = (
        EvolutionState(**cp.last_evo_state)  # type: ignore[arg-type]
        if cp.last_evo_state is not None
        else None
    )

    snapshots: list[StepSnapshot] = []
    traces: list[AgentTracePoint] = []
    frames: list[FrameSnapshot] = []
    regimes_seen: list[str] = []
    last_analysis = None
    last_reward = 0.0
    local_step = 0
    predation_events_in_cycle = 0
    predator_immigrations_in_cycle = 0
    zero_pred_high_pop_streak = 0
    crossover_events_in_cycle = 0
    isolation_blocks_in_cycle = 0
    mut_rate = 0.15 * cp.env_params.mutation_rate_boost
    frame_stride = max(2, (epochs * epoch_steps) // 120)
    trace_stride = max(10, (epochs * epoch_steps) // 36)

    track_start: dict[int, tuple[float, float]] = {}
    track_last: dict[int, tuple[float, float]] = {}
    track_path: dict[int, float] = {}
    track_steps: dict[int, int] = {}
    align_sum = 0.0
    align_count = 0
    swarm_hits = 0
    swarm_total = 0
    swarm_expected = 0.0
    swarm_cos_sum = 0.0
    swarm_cos_cnt = 0

    for epoch_idx in range(epochs):
        if epoch_idx > 0:
            env.relocate_nutrient_patches(rng, fraction=0.5)
        is_final_epoch = epoch_idx == epochs - 1
        births_in_epoch = 0
        epoch_drives: list[float] = []
        epoch_step_dists: list[float] = []
        visited_cells: set[tuple[int, int]] = set()

        for _ in range(epoch_steps):
            if cp.env_params.environment_volatility > 0.0 and local_step > 0 and local_step % 25 == 0:
                env.shift_environment(
                    rng,
                    new_temp_gradient_x=-env.config.temp_gradient_x,
                    relocate_fraction=0.5,
                )
            if local_step > 0 and local_step % 30 == 0:
                env.relocate_nutrient_patches(rng, fraction=0.35)
            if env.config.continuous_spatial_food_cues:
                env.food_season_phase = (2.0 * math.pi * (cp.total_steps % FOOD_SEASON_PERIOD_STEPS)) / FOOD_SEASON_PERIOD_STEPS
            else:
                target_polarity = 1 if ((cp.total_steps // SEASON_POLARITY_STEPS) % 2 == 0) else -1
                if env.food_value_polarity != target_polarity:
                    env.flip_food_value_polarity()
            env.spawn_nutrients(rng)
            env.spawn_obstacles(rng)
            next_orgs: list[DailyOrganism] = []
            step_drives: list[float] = []
            positions = [
                (
                    o.agent_id,
                    o.root_id,
                    o.body.x,
                    o.body.y,
                    o.body.effective_size,
                    o.body.last_speed,
                    o.body.last_vx,
                    o.body.last_vy,
                    o.body.observable_signature(),
                    o.brain.signal_output(),
                    o.brain.signal_quality(),
                )
                for o in organisms
            ]
            seasonal_offset = 0.08 * math.sin(2.0 * math.pi * cp.total_steps / 240.0)

            for org in organisms:
                if not org.state.is_alive(phys_cfg):
                    continue
                gx = min(4, max(0, int((org.body.x / env.config.width) * 5)))
                gy = min(4, max(0, int((org.body.y / env.config.height) * 5)))
                visited_cells.add((gx, gy))

                ox, oy = org.body.x, org.body.y
                neighbors = [
                    (nx, ny, nsize, nspeed, nvx, nvy, nsig, nsignal, nsigq)
                    for nid, _, nx, ny, nsize, nspeed, nvx, nvy, nsig, nsignal, nsigq in positions
                    if nid != org.agent_id and abs(nx - ox) <= 18.0 and abs(ny - oy) <= 18.0
                ]
                kin_nearby = any(
                    rid == org.root_id
                    and abs(nx - ox) <= 2.0
                    and abs(ny - oy) <= 2.0
                    and math.hypot(nx - ox, ny - oy) <= 2.0
                    for nid, rid, nx, ny, _, _, _, _, _, _, _ in positions
                    if nid != org.agent_id
                )
                org.body.apply_growth(org.state.maturity(phys_cfg))
                prev_drive = org.state.homeostatic_drive(phys_cfg)
                raw = BodySensors.sense_with_remote(
                    org.body, env, org.state, org.genome, neighbors, phys_cfg, sim_step=cp.total_steps
                )
                vec, cm = org.adapter.adapt(raw, org.genome.adaptation_rate)

                deficit = max(0.0, phys_cfg.optimal_energy - org.state.energy)
                nm = min(1.0, max(-1.0, deficit * 2.0 + org.genome.exploration_drive_bias - org.recent_forage * 2.5))
                org.brain.step(vec, dt=0.1, neuromod_state=nm)
                lm, rm = org.brain.motor_outputs(org.body.num_segments)
                app_drive = org.brain.appendage_outputs()
                visc, fric, grav, local_des = env.local_physics_at(org.body.x, org.body.y)
                prev_x, prev_y = org.body.x, org.body.y
                _, _, movement_cost = org.body.step_physics(
                    lm, rm,
                    muscle_strength=org.genome.muscle_strength,
                    viscosity=visc,
                    ground_friction=fric,
                    gravity=grav,
                    dt=0.1,
                    appendage_drive=app_drive,
                )
                fx, fy = env.flow_at(org.body.x, org.body.y, cp.total_steps)
                org.body.x += fx * 0.1
                org.body.y += fy * 0.1
                org.body.x, org.body.y, org.body.heading, wall_impact = env.resolve_wall_collision(
                    org.body.x,
                    org.body.y,
                    org.body.heading,
                    margin=org.body.effective_body_width,
                )
                org.body.x, org.body.y, org.body.heading, obs_impact = env.resolve_obstacle_collision_with_heading(
                    org.body.x,
                    org.body.y,
                    org.body.heading,
                    body_radius=org.body.effective_body_width,
                )
                step_d = math.hypot(org.body.x - prev_x, org.body.y - prev_y)
                epoch_step_dists.append(step_d)
                if is_final_epoch:
                    new_x, new_y = org.body.x, org.body.y
                    if org.agent_id not in track_start:
                        track_start[org.agent_id] = (prev_x, prev_y)
                        track_path[org.agent_id] = 0.0
                        track_steps[org.agent_id] = 0
                    track_last[org.agent_id] = (new_x, new_y)
                    track_path[org.agent_id] += step_d
                    track_steps[org.agent_id] += 1
                    if step_d > 1e-6:
                        target_pos: tuple[float, float] | None = None
                        if org.genome.predation_trait >= 0.70 and neighbors:
                            nn_ag = min(neighbors, key=lambda nb: (nb[0] - prev_x) ** 2 + (nb[1] - prev_y) ** 2)
                            target_pos = (nn_ag[0], nn_ag[1])
                        elif env.nutrients:
                            nn_nut = min(env.nutrients, key=lambda n: (n.x - prev_x) ** 2 + (n.y - prev_y) ** 2)
                            target_pos = (nn_nut.x, nn_nut.y)
                        if target_pos is not None:
                            td = math.hypot(target_pos[0] - prev_x, target_pos[1] - prev_y)
                            if td > 1e-6:
                                align_sum += (
                                    (new_x - prev_x) * (target_pos[0] - prev_x)
                                    + (new_y - prev_y) * (target_pos[1] - prev_y)
                                ) / (step_d * td)
                                align_count += 1

                morph_mult = org.genome.metabolic_cost_multiplier() * cp.env_params.metabolic_efficiency_scale
                ind_max_age = phys_cfg.effective_max_age(
                    body_size=org.body.effective_size,
                    metabolic_multiplier=morph_mult,
                    lifespan_scale=org.genome.lifespan_scale,
                )
                ind_repro_thresh = min(
                    0.95,
                    max(0.65, phys_cfg.reproduction_energy_threshold / max(0.75, org.genome.reproductive_investment)),
                )
                ind_repro_cost = min(
                    0.55,
                    max(0.25, phys_cfg.reproduction_cost * org.genome.reproductive_investment),
                )
                step_cfg = PhysiologyConfig(
                    optimal_energy=phys_cfg.optimal_energy,
                    optimal_temp=phys_cfg.optimal_temp,
                    optimal_integrity=phys_cfg.optimal_integrity,
                    max_energy=phys_cfg.max_energy + 0.25 * org.genome.trunk_specialization,
                    basal_metabolism=phys_cfg.basal_metabolism * morph_mult,
                    max_age=ind_max_age,
                    reproduction_energy_threshold=ind_repro_thresh,
                    reproduction_cost=ind_repro_cost,
                    thermal_transfer_rate=phys_cfg.thermal_transfer_rate,
                    integrity_recovery_rate=phys_cfg.integrity_recovery_rate,
                    maturation_age=phys_cfg.maturation_age,
                    min_reproduction_age=phys_cfg.min_reproduction_age,
                )
                collision_energy_cost = 0.006 * obs_impact + 0.003 * wall_impact
                brain_energy_cost = org.brain.dynamic_energy_cost()
                sig_out = org.brain.signal_output()
                signal_emission_cost = 0.00015 * sig_out * sig_out
                org.state.step_metabolism(
                    movement_cost=movement_cost + collision_energy_cost + brain_energy_cost + signal_emission_cost,
                    config=step_cfg,
                )
                ambient = env.temperature_at(org.body.x, org.body.y, seasonal_offset=seasonal_offset)
                maturity_val = org.state.maturity(step_cfg)
                eff_desiccation = min(
                    1.0,
                    max(0.0, org.genome.desiccation_resistance + org.genome.metamorphosis_shift * (maturity_val - 0.5)),
                )
                hazard = local_des * (1.0 - 0.85 * eff_desiccation)
                if kin_nearby:
                    hazard *= 0.80
                hazard += (
                    0.045 * obs_impact
                    + 0.025 * wall_impact
                    + env.temporal_hazard_at(org.body.x, org.body.y, cp.total_steps)
                )
                org.state.apply_environmental_effects(ambient_temp=ambient, hazard=hazard, config=step_cfg)

                gained = env.forage(org.body.x, org.body.y, reach=1.3)
                gained *= plant_forage_efficiency(org.genome.predation_trait)
                org.recent_forage = 0.85 * org.recent_forage + gained
                if gained > 0.0:
                    org.state.consume_nutrient(gained, config=step_cfg)
                elif gained < 0.0:
                    org.state.energy = max(0.0, org.state.energy + gained)

                drive = org.state.homeostatic_drive(step_cfg)
                step_drives.append(drive)
                epoch_drives.append(drive)

                org.brain.apply_plasticity(
                    modulator=(prev_drive - drive) * 5.0 + gained * 2.0 + 0.5 * cm,
                    dt=0.1,
                    return_magnitude=False,
                )
                if org.state.is_alive(step_cfg):
                    archive.update(
                        genome=org.genome,
                        fitness=org.state.fitness_score(step_cfg),
                        desc_x=min(1.0, org.genome.morphological_complexity() / 4.0),
                        desc_y=org.genome.predation_trait,
                    )

                offspring_state = org.state.spawn_offspring(step_cfg)
                if offspring_state is not None:
                    cp.total_births += 1
                    births_in_epoch += 1
                    cp.max_generation = max(cp.max_generation, offspring_state.generation)
                    base_genome = org.genome
                    if rng.random() < 0.35:
                        nearby_candidates = [
                            cand
                            for cand in organisms
                            if cand.agent_id != org.agent_id
                            and cand.state.energy > 0.0
                            and cand.state.integrity > 0.0
                            and abs(cand.body.x - ox) <= 3.0
                            and abs(cand.body.y - oy) <= 3.0
                            and (cand.body.x - ox) ** 2 + (cand.body.y - oy) ** 2 <= 9.0
                        ]
                        compatible_mates = [
                            cand for cand in nearby_candidates if org.genome.can_crossover(cand.genome)
                        ]
                        if compatible_mates:
                            mate = rng.choice(compatible_mates)
                            base_genome = org.genome.crossover(mate.genome, rng)
                            crossover_events_in_cycle += 1
                        elif nearby_candidates:
                            isolation_blocks_in_cycle += 1
                    child_genome = base_genome.mutate(
                        rng,
                        mutation_rate=min(0.45, mut_rate * base_genome.mutation_rate_modifier),
                        mutate_plasticity=True,
                        mutate_morphology=True,
                        mutate_neural_structure=True,
                        max_segments=7,
                        max_neurons=32,
                    )
                    ox, oy = env.clamp_position(
                        org.body.x + rng.uniform(-0.6, 0.6),
                        org.body.y + rng.uniform(-0.6, 0.6),
                    )
                    next_orgs.append(
                        _build_organism(
                            cp.next_agent_id,
                            org.root_id,
                            child_genome,
                            ox,
                            oy,
                            rng.uniform(0.0, 6.283185307),
                            offspring_state,
                        )
                    )
                    cp.next_agent_id += 1

                if org.state.is_alive(step_cfg):
                    next_orgs.append(org)

            for i in range(len(next_orgs)):
                pred = next_orgs[i]
                if pred.predation_cooldown > 0:
                    pred.predation_cooldown -= 1
                    continue
                if pred.genome.predation_trait < 0.35 or pred.state.energy <= 0.0 or pred.state.integrity <= 0.0:
                    continue
                pred_max_energy = phys_cfg.max_energy + 0.25 * pred.genome.trunk_specialization
                if pred.state.energy >= 0.88 * pred_max_energy:
                    continue
                for j in range(len(next_orgs)):
                    if i == j:
                        continue
                    prey = next_orgs[j]
                    if prey.state.energy <= 0.0 or prey.state.integrity <= 0.0:
                        continue
                    dx = pred.body.x - prey.body.x
                    dy = pred.body.y - prey.body.y
                    if abs(dx) <= 1.1 and abs(dy) <= 1.1 and dx * dx + dy * dy <= 1.21:
                        px, py = prey.body.x, prey.body.y
                        nearby_interference = sum(
                            0.35 + 0.65 * min(1.0, max(0.0, o.body.last_speed) / 0.8)
                            for o in next_orgs
                            if o is not prey
                            and o is not pred
                            and o.state.energy > 0.0
                            and o.state.integrity > 0.0
                            and abs(o.body.x - px) <= 4.0
                            and abs(o.body.y - py) <= 4.0
                            and (o.body.x - px) ** 2 + (o.body.y - py) ** 2 <= 16.0
                            and env.has_line_of_sight(pred.body.x, pred.body.y, o.body.x, o.body.y)
                        )
                        if resolve_predation(
                            pred.body.effective_size * (1.0 + 0.20 * pred.genome.head_specialization),
                            pred.genome.predation_trait,
                            pred.state,
                            prey.body.effective_size,
                            min(1.0, prey.genome.desiccation_resistance + 0.20 * prey.genome.trunk_specialization),
                            prey.state,
                            phys_cfg,
                            prey_nearby_allies=nearby_interference,
                            prey_trait=prey.genome.predation_trait,
                        ) > 0.0:
                            predation_events_in_cycle += 1
                            pred.predation_cooldown = 18
                            break

            next_orgs = [o for o in next_orgs if o.state.energy > 0.0 and o.state.integrity > 0.0]
            organisms = select_survivors(
                next_orgs,
                max_population=cp.env_params.max_population,
                fitness_fn=lambda o: o.state.fitness_score(phys_cfg),
                rng=rng,
                lineage_fn=lambda o: o.root_id,
                niche_fn=lambda o: (
                    o.genome.appendage_type,
                    o.genome.predation_trait >= 0.35,
                    o.genome.num_segments,
                ),
            )
            if len(organisms) < 12:
                if organisms:
                    # Preserve the evolved lineage during bottlenecks by mutating the fittest living survivor
                    # rather than overwriting it with an older small-brain elite from the archive.
                    # Prevent 100%-predator cannibal locks by preferring living herbivores once predators >= 25%.
                    pred_share = sum(1 for o in organisms if o.genome.predation_trait >= 0.35) / len(organisms)
                    herb_survivors = [o for o in organisms if o.genome.predation_trait < 0.35]
                    best_survivor = max(organisms, key=lambda o: o.state.fitness_score(phys_cfg))
                    if pred_share >= 0.25 and herb_survivors:
                        best_survivor = max(herb_survivors, key=lambda o: o.state.fitness_score(phys_cfg))
                    child_genome = best_survivor.genome.mutate(
                        rng,
                        mutate_plasticity=True,
                        mutate_morphology=True,
                        mutate_neural_structure=True,
                        max_segments=7,
                    )
                    organisms.append(
                        _build_organism(
                            cp.next_agent_id,
                            best_survivor.root_id,
                            child_genome,
                            rng.uniform(2.0, env_cfg.width - 2.0),
                            rng.uniform(2.0, env_cfg.height - 2.0),
                            rng.uniform(0.0, 6.283185307),
                            HomeostaticState(),
                        )
                    )
                    cp.next_agent_id += 1
                else:
                    # Only fall back to the MAP-Elites archive on true total extinction.
                    elite = archive.sample_genome(rng)
                    if elite is not None:
                        organisms.append(
                            _build_organism(
                                cp.next_agent_id,
                                cp.next_agent_id,
                                elite.mutate(
                                    rng,
                                    mutate_plasticity=True,
                                    mutate_morphology=True,
                                    mutate_neural_structure=True,
                                    max_segments=7,
                                ),
                                rng.uniform(2.0, env_cfg.width - 2.0),
                                rng.uniform(2.0, env_cfg.height - 2.0),
                                rng.uniform(0.0, 6.283185307),
                                HomeostaticState(),
                            )
                        )
                        cp.next_agent_id += 1

            # Ecological meta-population recolonization: when prey are abundant (>=120)
            # and predators have been locally extinct for 60 consecutive steps, allow 1
            # evolved predator migrant to enter from the arena boundary (no survival guarantee).
            if len(organisms) >= 120 and not any(o.genome.predation_trait >= 0.35 for o in organisms):
                zero_pred_high_pop_streak += 1
                if zero_pred_high_pop_streak >= 60:
                    zero_pred_high_pop_streak = 0
                    mean_n = sum(o.genome.num_neurons for o in organisms) / len(organisms)
                    migrant = archive.sample_predator_genome(rng, min_neurons=int(mean_n * 0.6))
                    if migrant is not None:
                        if migrant.num_inputs < 28:
                            add_n = 28 - migrant.num_inputs
                            migrant.input_weights = [
                                list(row) + [rng.gauss(0.0, 0.1) for _ in range(add_n)]
                                for row in migrant.input_weights
                            ]
                            migrant.num_inputs = 28
                        migrant = migrant.mutate(
                            rng,
                            mutation_rate=0.12,
                            mutate_plasticity=True,
                            mutate_morphology=True,
                            mutate_neural_structure=True,
                            max_segments=7,
                            max_neurons=32,
                        )
                        migrant.predation_trait = max(0.38, migrant.predation_trait)
                        edge = rng.choice(("left", "right", "top", "bottom"))
                        if edge == "left":
                            mx, my, mhd = 2.0, rng.uniform(2.0, env_cfg.height - 2.0), 0.0
                        elif edge == "right":
                            mx, my, mhd = env_cfg.width - 2.0, rng.uniform(2.0, env_cfg.height - 2.0), math.pi
                        elif edge == "top":
                            mx, my, mhd = rng.uniform(2.0, env_cfg.width - 2.0), env_cfg.height - 2.0, 1.5 * math.pi
                        else:
                            mx, my, mhd = rng.uniform(2.0, env_cfg.width - 2.0), 2.0, 0.5 * math.pi
                        organisms.append(
                            _build_organism(
                                cp.next_agent_id,
                                cp.next_agent_id,
                                migrant,
                                mx,
                                my,
                                mhd,
                                HomeostaticState(energy=0.65, age=40),
                            )
                        )
                        cp.next_agent_id += 1
                        predator_immigrations_in_cycle += 1
            else:
                zero_pred_high_pop_streak = 0

            mean_energy = sum(o.state.energy for o in organisms) / len(organisms) if organisms else 0.0
            mean_temp = sum(o.state.temperature for o in organisms) / len(organisms) if organisms else 0.0
            mean_step_drive = sum(step_drives) / len(step_drives) if step_drives else 0.0
            snapshots.append(
                StepSnapshot(
                    step=local_step,
                    population=len(organisms),
                    total_births=cp.total_births,
                    max_generation=cp.max_generation,
                    mean_energy=round(mean_energy, 6),
                    mean_temperature=round(mean_temp, 6),
                    mean_drive=round(mean_step_drive, 6),
                    nutrient_count=len(env.nutrients),
                )
            )
            if local_step % frame_stride == 0:
                frames.append(
                    FrameSnapshot(
                        step=local_step,
                        population=len(organisms),
                        total_births=cp.total_births,
                        max_generation=cp.max_generation,
                        mean_energy=round(mean_energy, 4),
                        nutrients=[(round(n.x, 3), round(n.y, 3)) for n in env.nutrients],
                        organisms=[
                            FrameOrganism(
                                segments=[(round(sx, 3), round(sy, 3)) for sx, sy in o.body.segment_positions()],
                                generation=o.state.generation,
                                appendage_type=o.genome.appendage_type,
                                predation_trait=o.genome.predation_trait,
                                energy=o.state.energy,
                                desiccation_resistance=o.genome.desiccation_resistance,
                                plasticity_enabled=o.genome.plasticity_enabled,
                                growth_scale=o.body.growth_scale,
                            )
                            for o in organisms
                        ],
                        predation_events=predation_events_in_cycle,
                        obstacles=[(round(obs.x, 3), round(obs.y, 3), round(obs.radius, 3)) for obs in env.obstacles],
                        ambient_temp=round(mean_temp, 4),
                        temp_gradient_x=env.config.temp_gradient_x,
                        seasonal_offset=round(seasonal_offset, 4),
                        desiccation_hazard=env.config.desiccation_hazard,
                    )
                )
            if local_step % trace_stride == 0:
                for o in organisms:
                    traces.append(
                        AgentTracePoint(
                            step=local_step,
                            agent_id=o.agent_id,
                            generation=o.state.generation,
                            x=round(o.body.x, 4),
                            y=round(o.body.y, 4),
                            energy=round(o.state.energy, 4),
                            temperature=round(o.state.temperature, 4),
                        )
                    )
            if is_final_epoch and organisms:
                sh, st, sexp, scos, scnt = evaluate_swarming_step(
                    [
                        (o.body.x, o.body.y, o.body.last_vx, o.body.last_vy, o.body.observable_signature())
                        for o in organisms
                    ],
                    arena_width=env.config.width,
                    arena_height=env.config.height,
                )
                swarm_hits += sh
                swarm_total += st
                swarm_expected += sexp
                swarm_cos_sum += scos
                swarm_cos_cnt += scnt
            local_step += 1
            cp.total_steps += 1

        evo_state = EvolutionState(
            epoch=cp.total_epochs,
            population=len(organisms),
            births_in_epoch=births_in_epoch,
            mean_fitness=round(
                sum(o.state.fitness_score(phys_cfg) for o in organisms) / len(organisms), 6
            ) if organisms else 0.0,
            mean_drive=round(sum(epoch_drives) / len(epoch_drives), 6) if epoch_drives else 1.0,
            genetic_diversity=round(genetic_diversity([o.genome for o in organisms]), 6),
            morphological_diversity=round(_morph_diversity(organisms), 4),
            mean_complexity=round(
                sum(o.genome.morphological_complexity() for o in organisms) / len(organisms), 4
            ) if organisms else 0.0,
            map_elites_coverage=round(archive.coverage(), 4),
            spatial_coverage=round(len(visited_cells) / 25.0, 4),
            mean_plasticity=round(
                sum(o.brain.plasticity_magnitude() for o in organisms) / len(organisms), 6
            ) if organisms else 0.0,
            occupied_zones=len({env.zone_at(o.body.x, o.body.y) for o in organisms}) if organisms else 0,
            trophic_guild_count=len({trophic_guild(o.genome.predation_trait) for o in organisms}) if organisms else 0,
            mean_mobility=round(
                (sum(epoch_step_dists) / len(epoch_step_dists) if epoch_step_dists else 0.0)
                + _evaluate_steering_gain(organisms, sample_limit=15),
                4,
            ),
        )
        analysis = EvolutionStateEstimator.analyze(evo_state, prev_evo_state)
        regimes_seen.append(analysis.regime)
        if analysis.regime in ("stagnant", "converged"):
            cp.stagnation_streak += 1
        else:
            cp.stagnation_streak = 0

        if prev_evo_state is not None:
            last_reward = compute_control_reward(prev_evo_state, evo_state)

        proposed = controller.propose(cp.env_params, evo_state, analysis, rng, stagnation_streak=cp.stagnation_streak)
        cp.env_params = controller.validate(proposed, evo_state, analysis)
        env.config = cp.env_params.apply_to_config(env.config)
        prev_evo_state = evo_state
        cp.total_epochs += 1

    unseen = _evaluate_unseen(organisms, seed=seed_base + cp.day_count)
    cognitive = evaluate_cognitive_suite([o.genome for o in organisms], seed=seed_base + cp.day_count)
    mean_plasticity = (
        round(sum(o.brain.plasticity_magnitude() for o in organisms) / len(organisms), 6)
        if organisms
        else 0.0
    )
    straightness_vals = [
        math.hypot(track_last[aid][0] - track_start[aid][0], track_last[aid][1] - track_start[aid][1]) / track_path[aid]
        for aid in track_start
        if track_steps[aid] >= 5 and track_path[aid] > 1e-6
    ]
    motion_straightness = round(sum(straightness_vals) / len(straightness_vals), 4) if straightness_vals else 0.0
    foraging_alignment = round(align_sum / align_count, 4) if align_count > 0 else 0.0
    kin_proximity_rate = round(swarm_hits / swarm_total, 4) if swarm_total > 0 else 0.0
    kin_clustering_excess = round((swarm_hits - swarm_expected) / swarm_total, 4) if swarm_total > 0 else 0.0
    parallel_alignment = round(swarm_cos_sum / swarm_cos_cnt, 4) if swarm_cos_cnt > 0 else 0.0
    steering = _evaluate_steering_breakdown(organisms)
    steering_gain = steering["steering_gain"]
    steering_toward = steering["steering_toward"]
    steering_toward_chem = steering["steering_toward_chem"]
    steering_toward_vision = steering["steering_toward_vision"]
    cp.day_count += 1
    cp.organisms = [
        SavedOrganism(
            o.agent_id,
            o.body.x,
            o.body.y,
            o.body.heading,
            o.genome,
            o.state,
            root_id=o.root_id,
            neural_states=list(o.brain.states),
            plastic_weights=[list(r) for r in o.brain.plastic_weights],
            eligibility_traces=[list(r) for r in o.brain.eligibility_traces],
            sensory_baseline=list(o.adapter.baseline),
        )
        for o in organisms
    ]
    cp.archive = archive
    cp.last_evo_state = prev_evo_state.to_dict() if prev_evo_state is not None else None

    mean_neurons = round(sum(o.genome.num_neurons for o in organisms) / len(organisms), 2) if organisms else 0.0
    mean_segments = round(sum(o.genome.num_segments for o in organisms) / len(organisms), 2) if organisms else 0.0
    app_dist = dict(Counter(o.genome.appendage_type for o in organisms))
    trophic_dist = dict(Counter(trophic_guild(o.genome.predation_trait) for o in organisms))
    zone_dist = dict(Counter(env.zone_at(o.body.x, o.body.y) for o in organisms))
    mean_growth_scale = round(sum(o.body.growth_scale for o in organisms) / len(organisms), 3) if organisms else 0.0
    mean_lifespan_limit = (
        round(
            sum(
                phys_cfg.effective_max_age(
                    body_size=o.body.effective_size,
                    metabolic_multiplier=o.genome.metabolic_cost_multiplier() * cp.env_params.metabolic_efficiency_scale,
                    lifespan_scale=o.genome.lifespan_scale,
                )
                for o in organisms
            )
            / len(organisms),
            1,
        )
        if organisms
        else float(phys_cfg.max_age)
    )
    predator_count = sum(1 for o in organisms if o.genome.predation_trait >= 0.35)

    # Dominant lineage & mutation highlights
    dominant_lineage_desc = "該当なし"
    news_items: list[str] = []
    if organisms:
        root_counts = Counter(o.root_id for o in organisms)
        dom_root, dom_cnt = root_counts.most_common(1)[0]
        dom_orgs = [o for o in organisms if o.root_id == dom_root]
        dom_segs = round(sum(o.genome.num_segments for o in dom_orgs) / len(dom_orgs), 1)
        dom_neus = round(sum(o.genome.num_neurons for o in dom_orgs) / len(dom_orgs), 1)
        dom_app = Counter(o.genome.appendage_type for o in dom_orgs).most_common(1)[0][0]
        dom_pred = round(sum(o.genome.predation_trait for o in dom_orgs) / len(dom_orgs), 2)
        dom_lr = round(sum(o.genome.learning_rate for o in dom_orgs) / len(dom_orgs), 3)
        share_pct = round(100.0 * dom_cnt / len(organisms), 1)

        shifts: list[str] = []
        if abs(dom_segs - 4.0) >= 0.2:
            shifts.append(f"体節 4→{dom_segs}")
        if dom_app != "none":
            shifts.append(f"付属肢 none→{dom_app}")
        if abs(dom_neus - 6.0) >= 0.2:
            shifts.append(f"ニューロン 6→{dom_neus}")
        if dom_pred >= 0.35:
            shifts.append(f"捕食化 (trait={dom_pred})")
        shift_text = ", ".join(shifts) if shifts else "初期線虫型を維持しつつ結合重みを最適化"
        dominant_lineage_desc = (
            f"系統 #{dom_root}（集団の {share_pct}% / {dom_cnt}体）: {shift_text}（学習率={dom_lr}）"
        )

        # Milestone detection (reported once when first achieved)
        def check_milestone(key: str, cond: bool, msg: str) -> None:
            if cond and key not in cp.milestones_reached:
                cp.milestones_reached.append(key)
                news_items.append(f"【初出現】{msg}")

        check_milestone("first_predator", predator_count > 0, f"他個体を食べる捕食形質（predation_trait>=0.35）の個体が初出現（{predator_count}体）")
        check_milestone("first_predation_event", predation_events_in_cycle > 0, f"シミュレーション上で初の捕食行動が発生（{predation_events_in_cycle}回）")
        check_milestone("first_segment_5plus", any(o.genome.num_segments >= 5 for o in organisms), "5体節以上の多節個体が初出現")
        check_milestone("first_neuron_8plus", any(o.genome.num_neurons >= 8 for o in organisms), "8ニューロン以上の複雑な神経回路が初出現")
        for app_t, jp_name in (("bristle", "剛毛 (bristle)"), ("fin", "ヒレ (fin)"), ("limb", "肢芽 (limb)")):
            check_milestone(f"first_app_{app_t}", any(o.genome.appendage_type == app_t for o in organisms), f"付属肢「{jp_name}」が初出現")

    prev_summary = cp.history[-1] if cp.history else None
    prev_preds = int(prev_summary.get("predator_count", 0)) if prev_summary else 0  # type: ignore[arg-type]
    if predator_count > prev_preds and "【初出現】" not in "".join(news_items):
        news_items.append(f"捕食形質個体が前回 {prev_preds}体 → 今回 {predator_count}体 に増加")
    if predation_events_in_cycle > 0 and not any("初の捕食行動" in n for n in news_items):
        news_items.append(f"今回のサイクルで {predation_events_in_cycle}回 の捕食が発生")
    if not news_items:
        news_items.append("特筆すべき新イベントなし（既存系統の微調整が進行中）")

    summary = {
        "day": cp.day_count,
        "total_epochs": cp.total_epochs,
        "total_steps": cp.total_steps,
        "population": len(organisms),
        "total_births": cp.total_births,
        "max_generation": cp.max_generation,
        "regime": regimes_seen[-1] if regimes_seen else "unknown",
        "stagnation_streak": cp.stagnation_streak,
        "active_event": cp.env_params.active_event,
        "strategy": cp.strategy,
        "mean_neurons": mean_neurons,
        "mean_segments": mean_segments,
        "appendage_distribution": app_dist,
        "trophic_distribution": trophic_dist,
        "zone_distribution": zone_dist,
        "mean_growth_scale": mean_growth_scale,
        "mean_lifespan_limit": mean_lifespan_limit,
        "predator_count": predator_count,
        "predation_events": predation_events_in_cycle,
        "predator_immigrations": predator_immigrations_in_cycle,
        "crossover_events": crossover_events_in_cycle,
        "reproductive_isolation_blocks": isolation_blocks_in_cycle,
        "dominant_lineage": dominant_lineage_desc,
        "evolution_news": news_items,
        "map_elites_coverage": round(archive.coverage(), 4),
        "live_cognitive_coverage": evaluate_cognitive_niches(
            [(o.genome, o.state.fitness_score(phys_cfg)) for o in organisms]
        )[0],
        "cognitive_qd_score": evaluate_cognitive_niches(
            [(o.genome, o.state.fitness_score(phys_cfg)) for o in organisms]
        )[1],
        "genetic_diversity": round(genetic_diversity([o.genome for o in organisms]), 6),
        "unseen_survival_rate": unseen["unseen_survival_rate"],
        "unseen_mean_drive": unseen["unseen_mean_drive"],
        "mean_plasticity": mean_plasticity,
        "motion_straightness": motion_straightness,
        "foraging_alignment": foraging_alignment,
        "steering_gain": steering_gain,
        "steering_toward": steering_toward,
        "steering_toward_chem": steering_toward_chem,
        "steering_toward_vision": steering_toward_vision,
        "good_food_ratio": env.good_food_ratio(),
        "kin_proximity_rate": kin_proximity_rate,
        "kin_clustering_excess": kin_clustering_excess,
        "parallel_alignment": parallel_alignment,
        **cognitive,
        "control_reward": last_reward,
        "applied_directive": applied_directive_summary,
    }
    event_advice = advise_macro_event(
        stagnation_streak=cp.stagnation_streak,
        env_params=cp.env_params,
        population=len(organisms),
        genetic_diversity=float(summary["genetic_diversity"]),  # type: ignore[arg-type]
        map_elites_coverage=float(summary["map_elites_coverage"]),  # type: ignore[arg-type]
        unseen_survival_rate=float(unseen["unseen_survival_rate"]),
        reversal_learning_advantage=float(cognitive["reversal_learning_advantage"]),
        goal_conflict_score=float(cognitive["goal_conflict_score"]),
        predator_count=int(summary["predator_count"]),  # type: ignore[arg-type]
        isolation_blocks=int(summary["reproductive_isolation_blocks"]),  # type: ignore[arg-type]
        foraging_alignment=float(summary["foraging_alignment"]),  # type: ignore[arg-type]
    )
    recommended_event = event_advice.event
    summary["recommended_event"] = recommended_event
    summary["event_advice"] = event_advice.to_dict()
    summary["auto_events_enabled"] = cp.auto_events_enabled
    cp.history.append(summary)
    save_checkpoint(checkpoint_path, cp)

    svg = render_simulation_svg(
        snapshots=snapshots,
        traces=traces,
        nutrients=[(round(n.x, 4), round(n.y, 4)) for n in env.nutrients],
        width=env.config.width,
        height=env.config.height,
        base_temp=env.config.base_temp,
        temp_gradient_x=env.config.temp_gradient_x,
        spatial_biomes=env.config.spatial_biomes,
    )
    return {
        "summary": summary,
        "prev_summary": prev_summary,
        "recommended_event": recommended_event,
        "event_advice": event_advice.to_dict(),
        "history": list(cp.history),
        "env_params": cp.env_params.to_dict(),
        "svg": svg,
        "frames": frames,
        "env_config": env.config,
        "analysis": analysis,
    }


def _delta_str(curr: dict[str, object], prev: dict[str, object] | None, key: str, digits: int = 3) -> str:
    val = float(curr.get(key, 0.0))  # type: ignore[arg-type]
    if prev is None or key not in prev:
        return f"`{val}` (初回)"
    pval = float(prev[key])  # type: ignore[arg-type]
    diff = round(val - pval, digits)
    if abs(diff) < 10 ** (-digits):
        return f"`{val}` (変化なし)"
    sign = "+" if diff > 0 else ""
    return f"`{val}` ({sign}{diff})"


def _format_daily_report(result: dict[str, object], date_str: str) -> str:
    s: dict[str, object] = result["summary"]  # type: ignore[assignment]
    prev: dict[str, object] | None = result.get("prev_summary")  # type: ignore[assignment]
    ep: dict[str, object] = result["env_params"]  # type: ignore[assignment]
    rec_event: str | None = result.get("recommended_event")  # type: ignore[assignment]

    advice: dict[str, object] = result.get("event_advice") or s.get("event_advice") or {}  # type: ignore[assignment]
    action = str(advice.get("action", "hold"))
    command = str(advice.get("command", "そのまま放置（返信不要）"))
    reason = str(advice.get("reason", ""))

    event_labels = {
        "cambrian_explosion": "カンブリア爆発 (`cambrian_explosion`)",
        "snowball_earth": "スノーボールアース (`snowball_earth`)",
        "meteor_impact": "隕石衝突 (`meteor_impact`)",
        "oxygen_surge": "大酸化イベント (`oxygen_surge`)",
        "climate_oscillation": "気候変動サイクル (`climate_oscillation`)",
        "tidal_shallows": "潮汐・干潟の形成 (`tidal_shallows`)",
        "terrestrial_bloom": "植物の上陸・陸上繁栄 (`terrestrial_bloom`)",
    }
    auto_on = bool(s.get("auto_events_enabled", True))
    auto_note = (
        "次回の自動実行で適用予定です（止めたい場合は `自動停止` または `イベント解除` と返信してください）。"
        if auto_on
        else "現在 `自動停止` 中です（再開するには `自動再開` と返信してください）。"
    )
    if action == "trigger":
        label = event_labels.get(str(rec_event), str(rec_event))
        approval_block = (
            f"\n> **【{'次回自動発動予定' if auto_on else '停止中・提案のみ'}：生物史イベント】 {label}**\n"
            f"> **判断理由**: {reason}\n"
            f"> **実行方法**: {auto_note}\n\n"
        )
    elif action == "intensify":
        label = event_labels.get(str(rec_event), str(rec_event))
        approval_block = (
            f"\n> **【{'次回自動強化予定' if auto_on else '停止中・提案のみ'}：現イベントをさらに変化】 {label}**\n"
            f"> **判断理由**: {reason}\n"
            f"> **実行方法**: {auto_note}\n\n"
        )
    elif action == "clear":
        approval_block = (
            f"\n> **【{'次回自動解除予定' if auto_on else '停止中・提案のみ'}：現行イベント解除】 `{command}`**\n"
            f"> **判断理由**: {reason}\n"
            f"> **実行方法**: {auto_note}\n\n"
        )
    elif action == "adjust":
        approval_block = (
            f"\n> **【{'次回自動調整予定' if auto_on else '停止中・提案のみ'}：環境パラメータ調整】 `{command}`**\n"
            f"> **判断理由**: {reason}\n"
            f"> **実行方法**: {auto_note}\n\n"
        )
    else:
        approval_block = (
            f"\n> **【推奨アクション：そのまま放置（現行維持）】**\n"
            f"> **判断理由**: {reason}\n\n"
        )

    return (
        f"# 生物進化 日次観察レポート (Day {s['day']} / {date_str})\n\n"
        f"{approval_block}"
        f"## 1. 前回比ハイライト（変化の有無）\n"
        f"| 指標 | 今回値 (前回比 Δ) |\n"
        f"| :--- | :--- |\n"
        f"| **平均ニューロン数** | {_delta_str(s, prev, 'mean_neurons', 2)} |\n"
        f"| **平均体節数** | {_delta_str(s, prev, 'mean_segments', 2)} |\n"
        f"| **MAP-Elites カバレッジ** | {_delta_str(s, prev, 'map_elites_coverage', 4)} |\n"
        f"| **認知ニッチ生体占有率 (BVP×学習率)** | {_delta_str(s, prev, 'live_cognitive_coverage', 4)} |\n"
        f"| **認知ニッチ品質合計 (QD Score)** | {_delta_str(s, prev, 'cognitive_qd_score', 3)} |\n"
        f"| **遺伝的多様性** | {_delta_str(s, prev, 'genetic_diversity', 4)} |\n"
        f"| **未知環境 生存率** | {_delta_str(s, prev, 'unseen_survival_rate', 3)} |\n"
        f"| **未知環境 ホメオスタシス偏差** | {_delta_str(s, prev, 'unseen_mean_drive', 4)} |\n"
        f"| **平均シナプス可塑性変化** | {_delta_str(s, prev, 'mean_plasticity', 4)} |\n"
        f"| **逆転学習 学習優位性 (ΔDrive)** | {_delta_str(s, prev, 'reversal_learning_advantage', 4)} |\n"
        f"| **目標競合 解決スコア** | {_delta_str(s, prev, 'goal_conflict_score', 4)} |\n"
        f"| **移動 直進度 (Straightness)** | {_delta_str(s, prev, 'motion_straightness', 3)} |\n"
        f"| **目標追跡度 (Foraging Alignment)** | {_delta_str(s, prev, 'foraging_alignment', 3)} |\n"
        f"| **操舵応答度 (Steering Gain)** | {_delta_str(s, prev, 'steering_gain', 4)} |\n"
        f"| **餌方向操舵 (Steering Toward)** | {_delta_str(s, prev, 'steering_toward', 4)} |\n"
        f"| **化学勾配操舵 (Steering Chem)** | {_delta_str(s, prev, 'steering_toward_chem', 4)} |\n"
        f"| **遠距離視覚操舵 (Steering Vision)** | {_delta_str(s, prev, 'steering_toward_vision', 4)} |\n"
        f"| **vs ランダム脳 採餌差 (ΔForage)** | {_delta_str(s, prev, 'null_delta_forage', 4)} |\n"
        f"| **vs ランダム脳 純エネルギー収支差 (ΔNetEnergy)** | {_delta_str(s, prev, 'null_delta_net_energy', 4)} |\n"
        f"| **vs ランダム脳 当たり餌選別差 (ΔGoodFood)** | {_delta_str(s, prev, 'null_delta_good_food', 4)} |\n"
        f"| **vs ランダム脳 生存率差 (ΔSurvival)** | {_delta_str(s, prev, 'null_delta_survival', 4)} |\n"
        f"| **ゼロ近傍結合率 (Sparsity)** | {_delta_str(s, prev, 'brain_sparsity', 4)} |\n"
        f"| **平均結合強度 (|w_ij|)** | {_delta_str(s, prev, 'brain_mean_abs_w', 4)} |\n"
        f"| **当たり餌選別率 (Good Food Ratio)** | {_delta_str(s, prev, 'good_food_ratio', 4)} |\n"
        f"| **遮蔽後保持優位性 (Occluded Memory)** | {_delta_str(s, prev, 'occluded_memory_advantage', 4)} |\n"
        f"| **同種近接率 (Kin Proximity)** | {_delta_str(s, prev, 'kin_proximity_rate', 4)} |\n"
        f"| **群れ超過率 (Kin Clustering Excess)** | {_delta_str(s, prev, 'kin_clustering_excess', 4)} |\n"
        f"| **並走度 (Parallel Alignment)** | {_delta_str(s, prev, 'parallel_alignment', 4)} |\n\n"
        f"## 2. 進化ハイライト（主流系統・捕食・新記録）\n"
        f"- **主流になった系統**: {s.get('dominant_lineage', '該当なし')}\n"
        f"- **捕食生態**: 捕食形質個体 `{s.get('predator_count', 0)}` 体 / 今回捕食発生 `{s.get('predation_events', 0)}` 回 / 食性分布 `{s.get('trophic_distribution', {})}`\n"
        + "".join(f"- **速報**: {item}\n" for item in s.get("evolution_news", []))  # type: ignore[union-attr]
        + "\n"
        f"## 3. 進化サマリー\n"
        f"- **累計エポック / ステップ**: `{s['total_epochs']}` epochs / `{s['total_steps']}` steps\n"
        f"- **生存個体数 / 個体数上限 / 累計出生数 / 最大世代**: `{s['population']}` / `{ep.get('max_population', 40)}` / `{s['total_births']}` / `{s['max_generation']}`\n"
        f"- **遺伝子交叉発生数 / 生殖的隔離ブロック**: `{s.get('crossover_events', 0)}` 回 / `{s.get('reproductive_isolation_blocks', 0)}` 回\n"
        f"- **推定レジーム / 停滞連続数**: `{s['regime']}` (stagnation_streak=`{s['stagnation_streak']}`)\n"
        f"- **制御戦略 / 生物史イベント**: `{s['strategy']}` / `{s['active_event']}` (Stage `{ep.get('event_stage', 1)}`)\n"
        f"- **付属肢分布**: `{s['appendage_distribution']}`\n"
        f"- **生息域分布 (海/浅瀬/陸)**: `{s.get('zone_distribution', {})}` (平均成長度: `{s.get('mean_growth_scale', 1.0)}`, 平均寿命上限: `{s.get('mean_lifespan_limit', 450)}`)\n"
        f"- **反映された指示**: {s['applied_directive']}\n\n"
        f"## 4. 次回に向けた環境パラメータ\n"
        f"- `base_temp={ep['base_temp']}`, `temp_gradient_x={ep['temp_gradient_x']}`, `max_nutrients={ep['max_nutrients']}`, `obstacle_count={ep.get('obstacle_count', 0)}`, `max_population={ep.get('max_population', 40)}`, `arena={ep.get('arena_width', 80.0)}x{ep.get('arena_height', 50.0)}`\n"
        f"- `viscosity={ep['viscosity']}`, `ground_friction={ep['ground_friction']}`, `gravity={ep['gravity']}`, `desiccation_hazard={ep['desiccation_hazard']}`\n\n"
        f"---\n\n"
        f"### メール返信による指示方法\n"
        f"このメールにそのまま返信すると、次回の自動実行で指示が反映されます：\n"
        f"- 生物史イベント: `カンブリア爆発` / `スノーボールアース` / `隕石衝突` / `大酸化` / `気候変動` / `干潟` / `植物上陸` / `さらに変化` / `イベント解除`\n"
        f"- 環境調整: `栄養増` / `栄養減` / `乾燥強` / `乾燥弱` / `寒冷` / `温暖` / `個体数増` / `個体数減` / `海洋時代`\n"
        f"- 制御モード: `適応` / `固定` / `ランダム` / `自動停止` / `自動再開`\n"
    )


def main() -> int:
    parser = argparse.ArgumentParser(description="Run daily continuous biological evolution cycle.")
    parser.add_argument("--checkpoint", default=str(ROOT_DIR / "state" / "evolution_checkpoint.json"))
    parser.add_argument("--epochs", type=int, default=8)
    parser.add_argument("--epoch-steps", type=int, default=90)
    parser.add_argument("--directive", default="", help="Optional manual directive text.")
    parser.add_argument("--reset", action="store_true", help="Reset checkpoint to fresh Day 0 before running.")
    parser.add_argument("--rollback-day", type=int, default=None, help="Rollback checkpoint to specified Day before running.")
    parser.add_argument("--no-email", action="store_true")
    args = parser.parse_args()

    sender = os.environ.get("GMAIL_ADDRESS", "").strip()
    password = os.environ.get("GMAIL_APP_PASSWORD", "").strip()
    recipient = os.environ.get("GMAIL_TO", "").strip() or sender

    cp_path = Path(args.checkpoint)
    if args.reset:
        save_checkpoint(cp_path, EvolutionCheckpoint(), save_snapshot=False)
    elif args.rollback_day is not None:
        rollback_to_day(cp_path, args.rollback_day)

    existing_cp = load_checkpoint(cp_path)
    seen_ids = existing_cp.processed_message_ids if existing_cp is not None else []

    directive: EvolutionDirective | None = None
    if args.directive.strip():
        directive = parse_directive_text(args.directive, source="manual")
    elif not args.no_email and sender and password:
        directive = fetch_latest_reply_directive(
            gmail_address=sender,
            app_password=password,
            allowed_senders=[recipient, sender],
            processed_message_ids=seen_ids,
        )

    result = run_daily_cycle(
        checkpoint_path=cp_path,
        epochs=args.epochs,
        epoch_steps=args.epoch_steps,
        directive=directive,
    )
    today = dt.datetime.now(JST).date().isoformat()
    report_md = _format_daily_report(result, today)

    report_path = ROOT_DIR / "reports" / "daily" / f"{today}_evolution.md"
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(report_md, encoding="utf-8")

    svg_path = ROOT_DIR / "experiments" / "daily_trajectory.svg"
    svg_path.parent.mkdir(parents=True, exist_ok=True)
    svg_path.write_text(str(result["svg"]), encoding="utf-8")

    env_cfg: EnvironmentConfig = result["env_config"]  # type: ignore[assignment]
    gif_path = ROOT_DIR / "experiments" / "daily_evolution.gif"
    render_evolution_gif(
        frames=result["frames"],  # type: ignore[arg-type]
        out_path=gif_path,
        width=env_cfg.width,
        height=env_cfg.height,
        base_temp=env_cfg.base_temp,
        temp_gradient_x=env_cfg.temp_gradient_x,
        active_event=str(result["summary"]["active_event"]),  # type: ignore[index]
        spatial_biomes=env_cfg.spatial_biomes,
    )

    trend_path = ROOT_DIR / "experiments" / "daily_trend.png"
    render_history_trend_png(
        history=result["history"],  # type: ignore[arg-type]
        out_path=trend_path,
    )

    print(report_md)

    if not args.no_email and sender and password and recipient:
        from notify_gmail import send_email

        day_num = result["summary"]["day"]  # type: ignore[index]
        rec_tag = "【次回自動適用予定】" if result.get("recommended_event") else ""
        subject = f"[emergent-body-ai] {rec_tag}Day {day_num} 進化観察レポート ({today})"
        send_email(
            subject,
            report_md,
            sender,
            password,
            recipient,
            inline_images={
                "evolution_gif": gif_path,
                "trend_png": trend_path,
            },
        )
        print(f"Sent daily evolution email with GIF & trend PNG to {recipient}.")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
