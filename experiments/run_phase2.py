"""Phase 2 experiment: evolving synaptic plasticity and comparing fixed vs plastic vs meta-learning circuits."""

from __future__ import annotations

import json
import random
import sys
from dataclasses import dataclass
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from emergent_body_ai.body import SegmentedBody
from emergent_body_ai.environment import Environment2D, EnvironmentConfig
from emergent_body_ai.genome import Genome, LineageTracker, genetic_diversity
from emergent_body_ai.nervous_system import CTRNN
from emergent_body_ai.physiology import HomeostaticState, PhysiologyConfig
from emergent_body_ai.selection import select_survivors
from emergent_body_ai.sensors import BodySensors
from emergent_body_ai.visualization import (
    AgentTracePoint,
    StepSnapshot,
    render_simulation_svg,
)


@dataclass
class Phase2Organism:
    """Organism with lifetime-plastic CTRNN separated from evolutionary genome."""

    agent_id: int
    genome: Genome
    body: SegmentedBody
    brain: CTRNN
    state: HomeostaticState


def _spawn_organism(
    agent_id: int,
    genome: Genome,
    x: float,
    y: float,
    heading: float,
    state: HomeostaticState,
) -> Phase2Organism:
    return Phase2Organism(
        agent_id=agent_id,
        genome=genome,
        body=SegmentedBody(
            x=x,
            y=y,
            heading=heading,
            num_segments=genome.num_segments,
            segment_length=genome.segment_length,
        ),
        brain=CTRNN(genome=genome),
        state=state,
    )


def run_phase2_condition(
    condition_name: str,
    plasticity_enabled: bool,
    mutate_plasticity: bool,
    seed: int = 42,
    steps: int = 500,
    initial_population: int = 30,
    max_population: int = 40,
) -> dict[str, object]:
    """Run one experimental condition for Phase 2."""
    rng = random.Random(seed)
    env_cfg = EnvironmentConfig(max_nutrients=18, nutrient_energy=0.45)
    phys_cfg = PhysiologyConfig(
        max_age=450,
        basal_metabolism=0.0022,
        reproduction_energy_threshold=0.80,
        reproduction_cost=0.38,
    )
    env = Environment2D(config=env_cfg)
    env.spawn_nutrients(rng)

    lineage = LineageTracker()
    organisms: list[Phase2Organism] = []
    next_id = 1
    for _ in range(initial_population):
        g = Genome.random(
            rng,
            num_segments=4,
            num_neurons=6,
            num_inputs=7,
            plasticity_enabled=plasticity_enabled,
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
    drive_samples: list[float] = []
    snapshots: list[StepSnapshot] = []
    traces: list[AgentTracePoint] = []

    for step in range(steps):
        env.spawn_nutrients(rng)
        next_orgs: list[Phase2Organism] = []
        step_drives: list[float] = []

        for org in organisms:
            if not org.state.is_alive(phys_cfg):
                lineage.register_death(org.agent_id, step)
                continue

            prev_drive = org.state.homeostatic_drive(phys_cfg)
            sensory_vec = BodySensors.sense(org.body, env, org.state, org.genome, phys_cfg)
            org.brain.step(sensory_vec, dt=0.1)
            left_m, right_m = org.brain.motor_outputs(org.body.num_segments)
            _, _, movement_cost = org.body.step_physics(
                left_muscles=left_m,
                right_muscles=right_m,
                muscle_strength=org.genome.muscle_strength,
                dt=0.1,
            )
            org.body.x, org.body.y = env.clamp_position(org.body.x, org.body.y)

            step_phys_cfg = PhysiologyConfig(
                optimal_energy=phys_cfg.optimal_energy,
                optimal_temp=phys_cfg.optimal_temp,
                optimal_integrity=phys_cfg.optimal_integrity,
                max_energy=phys_cfg.max_energy,
                basal_metabolism=phys_cfg.basal_metabolism * org.genome.basal_metabolism_scale,
                max_age=phys_cfg.max_age,
                reproduction_energy_threshold=phys_cfg.reproduction_energy_threshold,
                reproduction_cost=phys_cfg.reproduction_cost,
                thermal_transfer_rate=phys_cfg.thermal_transfer_rate,
                integrity_recovery_rate=phys_cfg.integrity_recovery_rate,
            )
            org.state.step_metabolism(movement_cost=movement_cost, config=step_phys_cfg)
            ambient = env.temperature_at(org.body.x, org.body.y)
            org.state.apply_environmental_effects(ambient_temp=ambient, config=step_phys_cfg)

            gained = env.forage(org.body.x, org.body.y, reach=1.3)
            if gained > 0.0:
                org.state.consume_nutrient(gained, config=step_phys_cfg)

            drive = org.state.homeostatic_drive(step_phys_cfg)
            drive_samples.append(drive)
            step_drives.append(drive)

            # Neuromodulator combines homeostatic improvement and foraging reward
            modulator = (prev_drive - drive) * 5.0 + gained * 2.0
            org.brain.apply_plasticity(modulator=modulator, dt=0.1)

            offspring_state = org.state.spawn_offspring(step_phys_cfg)
            if offspring_state is not None:
                total_births += 1
                max_generation = max(max_generation, offspring_state.generation)
                # Inherit and mutate genome only (lifetime learned weights are NOT inherited)
                child_genome = org.genome.mutate(rng, mutate_plasticity=mutate_plasticity)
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
                    step=step,
                )
                next_orgs.append(child_org)
                next_id += 1

            if org.state.is_alive(step_phys_cfg):
                next_orgs.append(org)
            else:
                lineage.register_death(org.agent_id, step)

        organisms = select_survivors(
            next_orgs,
            max_population=max_population,
            fitness_fn=lambda o: o.state.fitness_score(phys_cfg),
            rng=rng,
        )

        if not organisms:
            snapshots.append(
                StepSnapshot(
                    step=step,
                    population=0,
                    total_births=total_births,
                    max_generation=max_generation,
                    mean_energy=0.0,
                    mean_temperature=0.0,
                    mean_drive=0.0,
                    nutrient_count=len(env.nutrients),
                )
            )
            break

        mean_energy = sum(o.state.energy for o in organisms) / len(organisms)
        mean_temp = sum(o.state.temperature for o in organisms) / len(organisms)
        mean_step_drive = sum(step_drives) / len(step_drives) if step_drives else 0.0
        snapshots.append(
            StepSnapshot(
                step=step,
                population=len(organisms),
                total_births=total_births,
                max_generation=max_generation,
                mean_energy=round(mean_energy, 6),
                mean_temperature=round(mean_temp, 6),
                mean_drive=round(mean_step_drive, 6),
                nutrient_count=len(env.nutrients),
            )
        )

        if step % 10 == 0 or step == steps - 1:
            for o in organisms:
                traces.append(
                    AgentTracePoint(
                        step=step,
                        agent_id=o.agent_id,
                        generation=o.state.generation,
                        x=round(o.body.x, 4),
                        y=round(o.body.y, 4),
                        energy=round(o.state.energy, 4),
                        temperature=round(o.state.temperature, 4),
                    )
                )

    mean_drive = sum(drive_samples) / len(drive_samples) if drive_samples else 0.0
    mean_plasticity = (
        sum(o.brain.plasticity_magnitude() for o in organisms) / len(organisms)
        if organisms
        else 0.0
    )
    mean_lr = (
        sum(o.genome.learning_rate for o in organisms) / len(organisms)
        if organisms
        else 0.0
    )
    mean_mem = (
        sum(o.genome.memory_decay for o in organisms) / len(organisms)
        if organisms
        else 0.0
    )

    metrics = {
        "condition": condition_name,
        "steps": steps,
        "final_population": len(organisms),
        "total_births": total_births,
        "max_generation": max_generation,
        "mean_homeostatic_drive": round(mean_drive, 6),
        "mean_plasticity_magnitude": round(mean_plasticity, 6),
        "mean_learning_rate": round(mean_lr, 6),
        "mean_memory_decay": round(mean_mem, 6),
        "final_genetic_diversity": round(genetic_diversity([o.genome for o in organisms]), 6),
        "active_lineages": lineage.active_lineages([o.agent_id for o in organisms]),
    }
    return {
        "metrics": metrics,
        "snapshots": snapshots,
        "traces": traces,
        "nutrients": [(round(n.x, 4), round(n.y, 4)) for n in env.nutrients],
        "env_config": env_cfg,
    }


def run_phase2_comparison(seed: int = 42, steps: int = 500) -> dict[str, dict[str, object]]:
    """Run A (fixed), B (lifetime learning), and C (evolving learning) comparison."""
    res_a = run_phase2_condition("A_fixed_circuit", plasticity_enabled=False, mutate_plasticity=False, seed=seed, steps=steps)
    res_b = run_phase2_condition("B_fixed_plasticity_rule", plasticity_enabled=True, mutate_plasticity=False, seed=seed, steps=steps)
    res_c = run_phase2_condition("C_evolving_plasticity", plasticity_enabled=True, mutate_plasticity=True, seed=seed, steps=steps)
    return {
        "A_fixed_circuit": res_a,
        "B_fixed_plasticity_rule": res_b,
        "C_evolving_plasticity": res_c,
    }


def main() -> int:
    results = run_phase2_comparison()
    summary = {k: v["metrics"] for k, v in results.items()}

    out_dir = Path(__file__).resolve().parent
    (out_dir / "phase2_metrics.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    res_c = results["C_evolving_plasticity"]
    env_cfg: EnvironmentConfig = res_c["env_config"]  # type: ignore[assignment]
    svg = render_simulation_svg(
        snapshots=res_c["snapshots"],  # type: ignore[arg-type]
        traces=res_c["traces"],  # type: ignore[arg-type]
        nutrients=res_c["nutrients"],  # type: ignore[arg-type]
        width=env_cfg.width,
        height=env_cfg.height,
        base_temp=env_cfg.base_temp,
        temp_gradient_x=env_cfg.temp_gradient_x,
    )
    (out_dir / "phase2_trajectory.svg").write_text(svg, encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
