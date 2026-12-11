"""Phase 5 experiment: epoch-level EnvironmentController and 3-group comparison with unseen evaluation."""

from __future__ import annotations

import json
import math
import random
import sys
from dataclasses import dataclass
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from emergent_body_ai.body import SegmentedBody
from emergent_body_ai.controller import (
    EnvironmentController,
    EnvironmentParameters,
    compute_control_reward,
)
from emergent_body_ai.diversity import MAPElitesArchive, resolve_predation
from emergent_body_ai.environment import Environment2D, EnvironmentConfig
from emergent_body_ai.genome import Genome, LineageTracker, genetic_diversity
from emergent_body_ai.nervous_system import CTRNN
from emergent_body_ai.physiology import HomeostaticState, PhysiologyConfig
from emergent_body_ai.selection import select_survivors
from emergent_body_ai.sensors import BodySensors, SensoryAdapter
from emergent_body_ai.state_estimator import EvolutionState, EvolutionStateEstimator
from emergent_body_ai.visualization import (
    AgentTracePoint,
    StepSnapshot,
    render_simulation_svg,
)


@dataclass
class Phase5Organism:
    """Organism participating in Phase 5 closed-loop evolutionary control."""

    agent_id: int
    genome: Genome
    body: SegmentedBody
    brain: CTRNN
    adapter: SensoryAdapter
    state: HomeostaticState
    recent_forage: float = 0.0


def _spawn_organism(
    agent_id: int,
    genome: Genome,
    x: float,
    y: float,
    heading: float,
    state: HomeostaticState,
) -> Phase5Organism:
    return Phase5Organism(
        agent_id=agent_id,
        genome=genome,
        body=SegmentedBody(
            x=x,
            y=y,
            heading=heading,
            num_segments=genome.num_segments,
            segment_length=genome.segment_length,
            body_width=genome.body_width,
            appendage_type=genome.appendage_type,
        ),
        brain=CTRNN(genome=genome),
        adapter=SensoryAdapter(num_channels=genome.num_inputs),
        state=state,
    )


def _morph_diversity(organisms: list[Phase5Organism]) -> float:
    if not organisms:
        return 0.0
    unique_morphs = {(o.genome.num_segments, o.genome.appendage_type) for o in organisms}
    return min(1.0, len(unique_morphs) / 8.0)


def _evaluate_unseen_environment(
    organisms: list[Phase5Organism],
    seed: int,
    eval_steps: int = 80,
) -> dict[str, float]:
    """Evaluate evolved population in an unseen novel environment without evolution."""
    if not organisms:
        return {"unseen_survival_rate": 0.0, "unseen_mean_drive": 1.0}

    rng = random.Random(seed + 999)
    unseen_cfg = EnvironmentConfig(
        max_nutrients=10,
        nutrient_energy=0.40,
        temp_gradient_x=-0.025,
        viscosity=0.45,
        ground_friction=0.45,
        gravity=0.40,
        desiccation_hazard=0.003,
    )
    phys_cfg = PhysiologyConfig(max_age=450, basal_metabolism=0.0020)
    env = Environment2D(config=unseen_cfg)
    env.spawn_nutrients(rng)

    clones = [
        _spawn_organism(
            agent_id=idx + 1,
            genome=o.genome.copy(),
            x=rng.uniform(3.0, unseen_cfg.width - 3.0),
            y=rng.uniform(3.0, unseen_cfg.height - 3.0),
            heading=rng.uniform(0.0, 6.283185307),
            state=HomeostaticState(),
        )
        for idx, o in enumerate(organisms[:20])
    ]
    initial_n = len(clones)
    drives: list[float] = []

    for _ in range(eval_steps):
        env.spawn_nutrients(rng)
        for org in clones:
            if not org.state.is_alive(phys_cfg):
                continue
            raw = BodySensors.sense_with_social(org.body, env, org.state, org.genome, [], phys_cfg)
            sensory_vec, change_mag = org.adapter.adapt(raw, org.genome.adaptation_rate)
            deficit = max(0.0, phys_cfg.optimal_energy - org.state.energy)
            neuromod = min(1.0, max(-1.0, deficit * 2.0 + org.genome.exploration_drive_bias - org.recent_forage * 2.5))
            org.brain.step(sensory_vec, dt=0.1, neuromod_state=neuromod)
            left_m, right_m = org.brain.motor_outputs(org.body.num_segments)
            _, _, cost = org.body.step_physics(
                left_m,
                right_m,
                muscle_strength=org.genome.muscle_strength,
                viscosity=env.config.viscosity,
                ground_friction=env.config.ground_friction,
                gravity=env.config.gravity,
                dt=0.1,
            )
            org.body.x, org.body.y = env.clamp_position(org.body.x, org.body.y)
            org.state.step_metabolism(movement_cost=cost, config=phys_cfg)
            ambient = env.temperature_at(org.body.x, org.body.y)
            hazard = env.config.desiccation_hazard * (1.0 - 0.85 * org.genome.desiccation_resistance)
            org.state.apply_environmental_effects(ambient_temp=ambient, hazard=hazard, config=phys_cfg)
            gained = env.forage(org.body.x, org.body.y, reach=1.3)
            org.recent_forage = 0.85 * org.recent_forage + gained
            if gained > 0.0:
                org.state.consume_nutrient(gained, config=phys_cfg)
            drives.append(org.state.homeostatic_drive(phys_cfg))
            org.brain.apply_plasticity(modulator=gained * 2.0 + 0.5 * change_mag, dt=0.1)

    survivors = sum(1 for c in clones if c.state.is_alive(phys_cfg))
    return {
        "unseen_survival_rate": round(survivors / max(1, initial_n), 4),
        "unseen_mean_drive": round(sum(drives) / len(drives), 6) if drives else 1.0,
    }


def run_phase5_strategy(
    strategy: str,
    seed: int = 42,
    epochs: int = 10,
    epoch_steps: int = 50,
    initial_population: int = 30,
    max_population: int = 40,
) -> dict[str, object]:
    """Run one environmental control strategy across evolutionary epochs."""
    rng = random.Random(seed)
    env_cfg = EnvironmentConfig(max_nutrients=16, nutrient_energy=0.45)
    phys_cfg = PhysiologyConfig(
        max_age=450,
        basal_metabolism=0.0020,
        reproduction_energy_threshold=0.80,
        reproduction_cost=0.38,
    )
    env = Environment2D(config=env_cfg)
    env.spawn_nutrients(rng)

    params = EnvironmentParameters.from_env_config(env.config)
    controller = EnvironmentController(strategy=strategy)
    archive = MAPElitesArchive(bins_x=5, bins_y=5)
    lineage = LineageTracker()

    organisms: list[Phase5Organism] = []
    next_id = 1
    for _ in range(initial_population):
        g = Genome.random(
            rng,
            num_segments=4,
            num_neurons=6,
            num_inputs=9,
            plasticity_enabled=True,
        )
        org = _spawn_organism(
            agent_id=next_id,
            genome=g,
            x=rng.uniform(3.0, env_cfg.width - 3.0),
            y=rng.uniform(3.0, env_cfg.height - 3.0),
            heading=rng.uniform(0.0, 6.283185307),
            state=HomeostaticState(),
        )
        lineage.register_birth(next_id, parent_id=None, generation=0, step=0)
        organisms.append(org)
        next_id += 1

    total_births = 0
    max_generation = 0
    snapshots: list[StepSnapshot] = []
    traces: list[AgentTracePoint] = []
    epoch_rewards: list[float] = []
    prev_evo_state: EvolutionState | None = None
    regimes_seen: list[str] = []

    global_step = 0
    for epoch in range(epochs):
        births_in_epoch = 0
        epoch_drives: list[float] = []
        visited_cells: set[tuple[int, int]] = set()

        for _ in range(epoch_steps):
            env.spawn_nutrients(rng)
            next_orgs: list[Phase5Organism] = []
            step_drives: list[float] = []

            positions = [
                (o.agent_id, o.body.x, o.body.y, o.body.body_width * o.body.num_segments)
                for o in organisms
            ]

            for org in organisms:
                if not org.state.is_alive(phys_cfg):
                    lineage.register_death(org.agent_id, global_step)
                    continue

                gx = min(4, max(0, int((org.body.x / env.config.width) * 5)))
                gy = min(4, max(0, int((org.body.y / env.config.height) * 5)))
                visited_cells.add((gx, gy))

                neighbors = [
                    (nx, ny, nsize)
                    for nid, nx, ny, nsize in positions
                    if nid != org.agent_id
                ]
                prev_drive = org.state.homeostatic_drive(phys_cfg)
                raw = BodySensors.sense_with_social(org.body, env, org.state, org.genome, neighbors, phys_cfg)
                sensory_vec, change_mag = org.adapter.adapt(raw, org.genome.adaptation_rate)

                deficit = max(0.0, phys_cfg.optimal_energy - org.state.energy)
                neuromod = min(
                    1.0,
                    max(-1.0, deficit * 2.0 + org.genome.exploration_drive_bias - org.recent_forage * 2.5),
                )
                org.brain.step(sensory_vec, dt=0.1, neuromod_state=neuromod)
                left_m, right_m = org.brain.motor_outputs(org.body.num_segments)
                _, _, movement_cost = org.body.step_physics(
                    left_m,
                    right_m,
                    muscle_strength=org.genome.muscle_strength,
                    viscosity=env.config.viscosity,
                    ground_friction=env.config.ground_friction,
                    gravity=env.config.gravity,
                    dt=0.1,
                )
                org.body.x, org.body.y = env.clamp_position(org.body.x, org.body.y)

                morph_mult = org.genome.basal_metabolism_scale * (
                    1.0 + 0.12 * org.genome.predation_trait + 0.08 * org.genome.desiccation_resistance
                )
                step_cfg = PhysiologyConfig(
                    optimal_energy=phys_cfg.optimal_energy,
                    optimal_temp=phys_cfg.optimal_temp,
                    optimal_integrity=phys_cfg.optimal_integrity,
                    max_energy=phys_cfg.max_energy,
                    basal_metabolism=phys_cfg.basal_metabolism * morph_mult,
                    max_age=phys_cfg.max_age,
                    reproduction_energy_threshold=phys_cfg.reproduction_energy_threshold,
                    reproduction_cost=phys_cfg.reproduction_cost,
                    thermal_transfer_rate=phys_cfg.thermal_transfer_rate,
                    integrity_recovery_rate=phys_cfg.integrity_recovery_rate,
                )
                org.state.step_metabolism(movement_cost=movement_cost, config=step_cfg)
                ambient = env.temperature_at(org.body.x, org.body.y)
                hazard = env.config.desiccation_hazard * (1.0 - 0.85 * org.genome.desiccation_resistance)
                org.state.apply_environmental_effects(ambient_temp=ambient, hazard=hazard, config=step_cfg)

                gained = env.forage(org.body.x, org.body.y, reach=1.3)
                org.recent_forage = 0.85 * org.recent_forage + gained
                if gained > 0.0:
                    org.state.consume_nutrient(gained, config=step_cfg)

                drive = org.state.homeostatic_drive(step_cfg)
                step_drives.append(drive)
                epoch_drives.append(drive)

                modulator = (prev_drive - drive) * 5.0 + gained * 2.0 + 0.5 * change_mag
                org.brain.apply_plasticity(modulator=modulator, dt=0.1)

                fitness = org.state.fitness_score(step_cfg)
                if org.state.is_alive(step_cfg):
                    archive.update(
                        genome=org.genome,
                        fitness=fitness,
                        desc_x=min(1.0, org.genome.morphological_complexity() / 4.0),
                        desc_y=org.genome.predation_trait,
                    )

                offspring_state = org.state.spawn_offspring(step_cfg)
                if offspring_state is not None:
                    total_births += 1
                    births_in_epoch += 1
                    max_generation = max(max_generation, offspring_state.generation)
                    child_genome = org.genome.mutate(
                        rng,
                        mutate_plasticity=True,
                        mutate_morphology=True,
                        max_segments=7,
                    )
                    ox, oy = env.clamp_position(
                        org.body.x + rng.uniform(-0.6, 0.6),
                        org.body.y + rng.uniform(-0.6, 0.6),
                    )
                    child_org = _spawn_organism(
                        agent_id=next_id,
                        genome=child_genome,
                        x=ox,
                        y=oy,
                        heading=rng.uniform(0.0, 6.283185307),
                        state=offspring_state,
                    )
                    lineage.register_birth(
                        next_id,
                        parent_id=org.agent_id,
                        generation=offspring_state.generation,
                        step=global_step,
                    )
                    next_orgs.append(child_org)
                    next_id += 1

                if org.state.is_alive(step_cfg):
                    next_orgs.append(org)
                else:
                    lineage.register_death(org.agent_id, global_step)

            for i in range(len(next_orgs)):
                pred = next_orgs[i]
                if pred.genome.predation_trait < 0.35 or not pred.state.is_alive(phys_cfg):
                    continue
                for j in range(len(next_orgs)):
                    if i == j:
                        continue
                    prey = next_orgs[j]
                    if not prey.state.is_alive(phys_cfg):
                        continue
                    if math.hypot(pred.body.x - prey.body.x, pred.body.y - prey.body.y) <= 1.1:
                        stolen = resolve_predation(
                            predator_size=pred.body.body_width * pred.body.num_segments,
                            predator_trait=pred.genome.predation_trait,
                            predator_state=pred.state,
                            prey_size=prey.body.body_width * prey.body.num_segments,
                            prey_armor=prey.genome.desiccation_resistance,
                            prey_state=prey.state,
                            phys_cfg=phys_cfg,
                        )
                        if stolen > 0.0:
                            break

            next_orgs = [o for o in next_orgs if o.state.is_alive(phys_cfg)]
            organisms = select_survivors(
                next_orgs,
                max_population=max_population,
                fitness_fn=lambda o: o.state.fitness_score(phys_cfg),
                rng=rng,
            )

            mean_energy = sum(o.state.energy for o in organisms) / len(organisms) if organisms else 0.0
            mean_temp = sum(o.state.temperature for o in organisms) / len(organisms) if organisms else 0.0
            mean_step_drive = sum(step_drives) / len(step_drives) if step_drives else 0.0
            snapshots.append(
                StepSnapshot(
                    step=global_step,
                    population=len(organisms),
                    total_births=total_births,
                    max_generation=max_generation,
                    mean_energy=round(mean_energy, 6),
                    mean_temperature=round(mean_temp, 6),
                    mean_drive=round(mean_step_drive, 6),
                    nutrient_count=len(env.nutrients),
                )
            )
            if global_step % 10 == 0:
                for o in organisms:
                    traces.append(
                        AgentTracePoint(
                            step=global_step,
                            agent_id=o.agent_id,
                            generation=o.state.generation,
                            x=round(o.body.x, 4),
                            y=round(o.body.y, 4),
                            energy=round(o.state.energy, 4),
                            temperature=round(o.state.temperature, 4),
                        )
                    )
            global_step += 1

        # Epoch boundary: observe state -> estimate regime -> propose & validate environment
        mean_fit = (
            sum(o.state.fitness_score(phys_cfg) for o in organisms) / len(organisms)
            if organisms
            else 0.0
        )
        mean_ep_drive = sum(epoch_drives) / len(epoch_drives) if epoch_drives else 1.0
        evo_state = EvolutionState(
            epoch=epoch,
            population=len(organisms),
            births_in_epoch=births_in_epoch,
            mean_fitness=round(mean_fit, 6),
            mean_drive=round(mean_ep_drive, 6),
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
        )
        analysis = EvolutionStateEstimator.analyze(evo_state, prev_evo_state)
        regimes_seen.append(analysis.regime)

        if prev_evo_state is not None:
            epoch_rewards.append(compute_control_reward(prev_evo_state, evo_state))

        proposed = controller.propose(params, evo_state, analysis, rng)
        params = controller.validate(proposed, evo_state, analysis)
        env.config = params.apply_to_config(env.config)
        prev_evo_state = evo_state

    unseen_eval = _evaluate_unseen_environment(organisms, seed=seed)
    metrics = {
        "strategy": strategy,
        "epochs": epochs,
        "total_steps": epochs * epoch_steps,
        "final_population": len(organisms),
        "total_births": total_births,
        "max_generation": max_generation,
        "map_elites_coverage": round(archive.coverage(), 4),
        "map_elites_qd_score": round(archive.qd_score(), 4),
        "final_genetic_diversity": round(genetic_diversity([o.genome for o in organisms]), 6),
        "final_morphological_diversity": round(_morph_diversity(organisms), 4),
        "mean_control_reward": round(sum(epoch_rewards) / len(epoch_rewards), 6) if epoch_rewards else 0.0,
        "regimes_seen": regimes_seen,
        "unseen_survival_rate": unseen_eval["unseen_survival_rate"],
        "unseen_mean_drive": unseen_eval["unseen_mean_drive"],
    }
    return {
        "metrics": metrics,
        "snapshots": snapshots,
        "traces": traces,
        "nutrients": [(round(n.x, 4), round(n.y, 4)) for n in env.nutrients],
        "env_config": env.config,
    }


def run_phase5_comparison(seed: int = 42, epochs: int = 10, epoch_steps: int = 50) -> dict[str, dict[str, object]]:
    """Run fixed, adaptive, and random environmental control groups."""
    return {
        "A_fixed_environment": run_phase5_strategy("fixed", seed=seed, epochs=epochs, epoch_steps=epoch_steps),
        "B_adaptive_controller": run_phase5_strategy("adaptive", seed=seed, epochs=epochs, epoch_steps=epoch_steps),
        "C_random_controller": run_phase5_strategy("random", seed=seed, epochs=epochs, epoch_steps=epoch_steps),
    }


def main() -> int:
    results = run_phase5_comparison()
    summary = {k: v["metrics"] for k, v in results.items()}

    out_dir = Path(__file__).resolve().parent
    (out_dir / "phase5_metrics.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    res_b = results["B_adaptive_controller"]
    env_cfg: EnvironmentConfig = res_b["env_config"]  # type: ignore[assignment]
    svg = render_simulation_svg(
        snapshots=res_b["snapshots"],  # type: ignore[arg-type]
        traces=res_b["traces"],  # type: ignore[arg-type]
        nutrients=res_b["nutrients"],  # type: ignore[arg-type]
        width=env_cfg.width,
        height=env_cfg.height,
        base_temp=env_cfg.base_temp,
        temp_gradient_x=env_cfg.temp_gradient_x,
    )
    (out_dir / "phase5_trajectory.svg").write_text(svg, encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
