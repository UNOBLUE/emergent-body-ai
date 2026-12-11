"""Phase 4 experiment: body-brain co-evolution, MAP-Elites, predation, and ocean-to-land scaffolding."""

from __future__ import annotations

import json
import math
import random
import sys
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from emergent_body_ai.body import SegmentedBody
from emergent_body_ai.diversity import MAPElitesArchive, resolve_predation
from emergent_body_ai.environment import Environment2D, EnvironmentConfig
from emergent_body_ai.genome import Genome, LineageTracker, genetic_diversity
from emergent_body_ai.nervous_system import CTRNN
from emergent_body_ai.physiology import HomeostaticState, PhysiologyConfig
from emergent_body_ai.selection import select_survivors
from emergent_body_ai.sensors import BodySensors, SensoryAdapter
from emergent_body_ai.visualization import (
    AgentTracePoint,
    StepSnapshot,
    render_simulation_svg,
)


@dataclass
class Phase4Organism:
    """Co-evolving organism with morphology, social sensors, and plastic CTRNN."""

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
) -> Phase4Organism:
    return Phase4Organism(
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


def run_phase4_simulation(
    seed: int = 42,
    steps: int = 600,
    initial_population: int = 30,
    max_population: int = 40,
) -> dict[str, object]:
    """Run Phase 4 co-evolution across ocean -> shallow -> land environmental scaffolding."""
    rng = random.Random(seed)
    env_cfg = EnvironmentConfig(max_nutrients=18, nutrient_energy=0.45)
    phys_cfg = PhysiologyConfig(
        max_age=450,
        basal_metabolism=0.0020,
        reproduction_energy_threshold=0.80,
        reproduction_cost=0.38,
    )
    env = Environment2D(config=env_cfg)
    env.set_biome("ocean")
    env.spawn_nutrients(rng)

    archive = MAPElitesArchive(bins_x=5, bins_y=5)
    lineage = LineageTracker()
    organisms: list[Phase4Organism] = []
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
    predation_events = 0
    drive_samples: list[float] = []
    snapshots: list[StepSnapshot] = []
    traces: list[AgentTracePoint] = []
    biome_populations: dict[str, int] = {}

    for step in range(steps):
        if step == 200:
            biome_populations["ocean"] = len(organisms)
            env.set_biome("shallow")
        elif step == 400:
            biome_populations["shallow"] = len(organisms)
            env.set_biome("land")

        env.spawn_nutrients(rng)
        next_orgs: list[Phase4Organism] = []
        step_drives: list[float] = []

        # Precompute neighbor summaries for social/predation sensing
        positions = [
            (o.agent_id, o.body.x, o.body.y, o.body.body_width * o.body.num_segments)
            for o in organisms
        ]

        for org in organisms:
            if not org.state.is_alive(phys_cfg):
                lineage.register_death(org.agent_id, step)
                continue

            neighbors = [
                (nx, ny, nsize)
                for nid, nx, ny, nsize in positions
                if nid != org.agent_id
            ]
            prev_drive = org.state.homeostatic_drive(phys_cfg)
            raw_sensory = BodySensors.sense_with_social(
                org.body, env, org.state, org.genome, neighbors, phys_cfg
            )
            sensory_vec, change_mag = org.adapter.adapt(raw_sensory, org.genome.adaptation_rate)

            deficit = max(0.0, phys_cfg.optimal_energy - org.state.energy)
            neuromod = min(
                1.0,
                max(-1.0, deficit * 2.0 + org.genome.exploration_drive_bias - org.recent_forage * 2.5),
            )
            org.brain.step(sensory_vec, dt=0.1, neuromod_state=neuromod)
            left_m, right_m = org.brain.motor_outputs(org.body.num_segments)
            _, _, movement_cost = org.body.step_physics(
                left_muscles=left_m,
                right_muscles=right_m,
                muscle_strength=org.genome.muscle_strength,
                viscosity=env.config.viscosity,
                ground_friction=env.config.ground_friction,
                gravity=env.config.gravity,
                dt=0.1,
            )
            org.body.x, org.body.y = env.clamp_position(org.body.x, org.body.y)

            morph_cost_mult = (
                org.genome.basal_metabolism_scale
                * (1.0 + 0.12 * org.genome.predation_trait + 0.08 * org.genome.desiccation_resistance)
            )
            step_phys_cfg = PhysiologyConfig(
                optimal_energy=phys_cfg.optimal_energy,
                optimal_temp=phys_cfg.optimal_temp,
                optimal_integrity=phys_cfg.optimal_integrity,
                max_energy=phys_cfg.max_energy,
                basal_metabolism=phys_cfg.basal_metabolism * morph_cost_mult,
                max_age=phys_cfg.max_age,
                reproduction_energy_threshold=phys_cfg.reproduction_energy_threshold,
                reproduction_cost=phys_cfg.reproduction_cost,
                thermal_transfer_rate=phys_cfg.thermal_transfer_rate,
                integrity_recovery_rate=phys_cfg.integrity_recovery_rate,
            )
            org.state.step_metabolism(movement_cost=movement_cost, config=step_phys_cfg)
            ambient = env.temperature_at(org.body.x, org.body.y)
            desiccation = env.config.desiccation_hazard * (1.0 - 0.85 * org.genome.desiccation_resistance)
            org.state.apply_environmental_effects(
                ambient_temp=ambient,
                hazard=desiccation,
                config=step_phys_cfg,
            )

            gained = env.forage(org.body.x, org.body.y, reach=1.3)
            org.recent_forage = 0.85 * org.recent_forage + gained
            if gained > 0.0:
                org.state.consume_nutrient(gained, config=step_phys_cfg)

            drive = org.state.homeostatic_drive(step_phys_cfg)
            drive_samples.append(drive)
            step_drives.append(drive)

            modulator = (prev_drive - drive) * 5.0 + gained * 2.0 + 0.5 * change_mag
            org.brain.apply_plasticity(modulator=modulator, dt=0.1)

            fitness = org.state.fitness_score(step_phys_cfg)
            if org.state.is_alive(step_phys_cfg):
                archive.update(
                    genome=org.genome,
                    fitness=fitness,
                    desc_x=min(1.0, org.genome.morphological_complexity() / 4.0),
                    desc_y=org.genome.predation_trait,
                )

            offspring_state = org.state.spawn_offspring(step_phys_cfg)
            if offspring_state is not None:
                total_births += 1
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
                    step=step,
                )
                next_orgs.append(child_org)
                next_id += 1

            if org.state.is_alive(step_phys_cfg):
                next_orgs.append(org)
            else:
                lineage.register_death(org.agent_id, step)

        # Resolve predator-prey contact interactions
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
                        predation_events += 1
                        break

        next_orgs = [o for o in next_orgs if o.state.is_alive(phys_cfg)]
        organisms = select_survivors(
            next_orgs,
            max_population=max_population,
            fitness_fn=lambda o: o.state.fitness_score(phys_cfg),
            rng=rng,
        )

        # Ecological rescue from MAP-Elites archive if population drops critically low
        if 0 < len(organisms) < 5:
            elite = archive.sample_genome(rng)
            if elite is not None:
                mut_elite = elite.mutate(
                    rng,
                    mutate_plasticity=True,
                    mutate_morphology=True,
                    max_segments=7,
                )
                organisms.append(
                    _spawn_organism(
                        agent_id=next_id,
                        genome=mut_elite,
                        x=rng.uniform(2.0, env_cfg.width - 2.0),
                        y=rng.uniform(2.0, env_cfg.height - 2.0),
                        heading=rng.uniform(0.0, 6.283185307),
                        state=HomeostaticState(),
                    )
                )
                lineage.register_birth(next_id, parent_id=None, generation=0, step=step)
                next_id += 1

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

    biome_populations[env.config.biome] = len(organisms)
    app_counts = dict(Counter(o.genome.appendage_type for o in organisms))
    mean_complexity = (
        sum(o.genome.morphological_complexity() for o in organisms) / len(organisms)
        if organisms
        else 0.0
    )
    mean_drive = sum(drive_samples) / len(drive_samples) if drive_samples else 0.0

    metrics = {
        "steps": steps,
        "final_biome": env.config.biome,
        "final_population": len(organisms),
        "total_births": total_births,
        "max_generation": max_generation,
        "predation_events": predation_events,
        "map_elites_coverage": round(archive.coverage(), 4),
        "map_elites_qd_score": round(archive.qd_score(), 4),
        "mean_morphological_complexity": round(mean_complexity, 4),
        "appendage_distribution": app_counts,
        "biome_populations": biome_populations,
        "mean_homeostatic_drive": round(mean_drive, 6),
        "final_genetic_diversity": round(genetic_diversity([o.genome for o in organisms]), 6),
    }
    return {
        "metrics": metrics,
        "snapshots": snapshots,
        "traces": traces,
        "nutrients": [(round(n.x, 4), round(n.y, 4)) for n in env.nutrients],
        "env_config": env.config,
    }


def main() -> int:
    result = run_phase4_simulation()
    metrics = result["metrics"]
    snapshots: list[StepSnapshot] = result["snapshots"]  # type: ignore[assignment]
    traces: list[AgentTracePoint] = result["traces"]  # type: ignore[assignment]
    nutrients: list[tuple[float, float]] = result["nutrients"]  # type: ignore[assignment]
    env_cfg: EnvironmentConfig = result["env_config"]  # type: ignore[assignment]

    out_dir = Path(__file__).resolve().parent
    (out_dir / "phase4_metrics.json").write_text(
        json.dumps(metrics, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    svg = render_simulation_svg(
        snapshots=snapshots,
        traces=traces,
        nutrients=nutrients,
        width=env_cfg.width,
        height=env_cfg.height,
        base_temp=env_cfg.base_temp,
        temp_gradient_x=env_cfg.temp_gradient_x,
    )
    (out_dir / "phase4_trajectory.svg").write_text(svg, encoding="utf-8")
    print(json.dumps(metrics, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
