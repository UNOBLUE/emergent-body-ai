"""Phase 0 baseline experiment: homeostatic foraging, thermotaxis, and reproduction."""

from __future__ import annotations

import json
import math
import random
import sys
from dataclasses import dataclass
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from emergent_body_ai.environment import Environment2D, EnvironmentConfig, SensoryReading
from emergent_body_ai.physiology import HomeostaticState, PhysiologyConfig
from emergent_body_ai.selection import select_survivors
from emergent_body_ai.visualization import (
    AgentTracePoint,
    StepSnapshot,
    render_simulation_svg,
)


@dataclass
class Agent:
    """Minimal Phase 0 organism combining ID, position, and homeostatic state."""

    agent_id: int
    x: float
    y: float
    state: HomeostaticState


def phase0_reactive_policy(
    sensory: SensoryReading,
    state: HomeostaticState,
    phys_cfg: PhysiologyConfig,
    rng: random.Random,
) -> tuple[float, float]:
    """Baseline reactive movement policy using chemical and thermal sensory inputs.

    Note: This fixed policy is a Phase 0 physiological/environmental validation stub
    and will be replaced by CTRNN-driven body control in Phase 1.
    """
    chem_gain = 1.0
    therm_gain = 1.0
    if state.genome is not None:
        chem_gain = state.genome.get("chemotaxis_gain", 1.0)
        therm_gain = state.genome.get("thermotaxis_gain", 1.0)

    # Scale foraging speed by energy need and perceived chemical intensity
    hunger_drive = 0.65 if state.energy < phys_cfg.reproduction_energy_threshold else 0.25
    chem_speed = hunger_drive * (0.4 + 0.6 * sensory.chemical_intensity) * chem_gain

    # Thermotaxis: steer opposite to thermal gradient when body temp deviates from optimal
    temp_error = state.temperature - phys_cfg.optimal_temp
    grad_norm = abs(sensory.temp_gradient_x) + abs(sensory.temp_gradient_y)
    therm_vx = 0.0
    therm_vy = 0.0
    if grad_norm > 1e-9:
        therm_vx = -math.copysign(1.0, temp_error * sensory.temp_gradient_x) * min(0.25, abs(temp_error) * 2.0) * therm_gain

    vx = sensory.chemical_dx * chem_speed + therm_vx + rng.uniform(-0.1, 0.1)
    vy = sensory.chemical_dy * chem_speed + therm_vy + rng.uniform(-0.1, 0.1)
    return vx, vy


def _mutate_phase0_genome(genome: dict[str, float], rng: random.Random) -> dict[str, float]:
    """Apply small bounded perturbations to Phase 0 sensory-gain genome."""
    mutated: dict[str, float] = {}
    for key, val in genome.items():
        delta = rng.gauss(0.0, 0.05)
        mutated[key] = min(2.0, max(0.2, val + delta))
    return mutated


def run_simulation_with_history(
    seed: int = 42,
    steps: int = 400,
    max_population: int = 40,
) -> dict[str, object]:
    """Run deterministic Phase 0 simulation and collect snapshots and spatial traces."""
    rng = random.Random(seed)
    env_cfg = EnvironmentConfig()
    phys_cfg = PhysiologyConfig(max_age=350)
    env = Environment2D(config=env_cfg)
    env.spawn_nutrients(rng)

    next_id = 1
    initial_state = HomeostaticState(
        genome={"chemotaxis_gain": 1.0, "thermotaxis_gain": 1.0},
    )
    agents = [
        Agent(agent_id=next_id, x=env_cfg.width / 2.0, y=env_cfg.height / 2.0, state=initial_state)
    ]
    next_id += 1

    total_births = 0
    max_generation = 0
    drive_samples: list[float] = []
    snapshots: list[StepSnapshot] = []
    traces: list[AgentTracePoint] = []

    for step in range(steps):
        env.spawn_nutrients(rng)
        next_agents: list[Agent] = []
        step_drives: list[float] = []

        for agent in agents:
            if not agent.state.is_alive(phys_cfg):
                continue

            sensory = env.sense_at(agent.x, agent.y)
            vx, vy = phase0_reactive_policy(sensory, agent.state, phys_cfg, rng)
            agent.x, agent.y = env.clamp_position(agent.x + vx, agent.y + vy)

            movement_cost = 0.004 * math.hypot(vx, vy)
            agent.state.step_metabolism(movement_cost=movement_cost, config=phys_cfg)
            ambient = env.temperature_at(agent.x, agent.y)
            agent.state.apply_environmental_effects(ambient_temp=ambient, config=phys_cfg)

            gained = env.forage(agent.x, agent.y)
            if gained > 0.0:
                agent.state.consume_nutrient(gained, config=phys_cfg)

            drive = agent.state.homeostatic_drive(phys_cfg)
            drive_samples.append(drive)
            step_drives.append(drive)

            offspring_state = agent.state.spawn_offspring(
                phys_cfg,
                mutate_fn=lambda g: _mutate_phase0_genome(g, rng),
            )
            if offspring_state is not None:
                total_births += 1
                max_generation = max(max_generation, offspring_state.generation)
                ox, oy = env.clamp_position(
                    agent.x + rng.uniform(-0.5, 0.5),
                    agent.y + rng.uniform(-0.5, 0.5),
                )
                next_agents.append(Agent(agent_id=next_id, x=ox, y=oy, state=offspring_state))
                next_id += 1

            if agent.state.is_alive(phys_cfg):
                next_agents.append(agent)

        agents = select_survivors(
            next_agents,
            max_population=max_population,
            fitness_fn=lambda a: a.state.fitness_score(phys_cfg),
            rng=rng,
        )

        if not agents:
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

        mean_energy = sum(a.state.energy for a in agents) / len(agents)
        mean_temp = sum(a.state.temperature for a in agents) / len(agents)
        mean_step_drive = sum(step_drives) / len(step_drives) if step_drives else 0.0
        snapshots.append(
            StepSnapshot(
                step=step,
                population=len(agents),
                total_births=total_births,
                max_generation=max_generation,
                mean_energy=round(mean_energy, 6),
                mean_temperature=round(mean_temp, 6),
                mean_drive=round(mean_step_drive, 6),
                nutrient_count=len(env.nutrients),
            )
        )

        if step % 5 == 0 or step == steps - 1:
            for a in agents:
                traces.append(
                    AgentTracePoint(
                        step=step,
                        agent_id=a.agent_id,
                        generation=a.state.generation,
                        x=round(a.x, 4),
                        y=round(a.y, 4),
                        energy=round(a.state.energy, 4),
                        temperature=round(a.state.temperature, 4),
                    )
                )

    mean_drive = sum(drive_samples) / len(drive_samples) if drive_samples else 0.0
    metrics = {
        "steps": steps,
        "final_population": len(agents),
        "total_births": total_births,
        "max_generation": max_generation,
        "mean_homeostatic_drive": round(mean_drive, 6),
    }
    return {
        "metrics": metrics,
        "snapshots": snapshots,
        "traces": traces,
        "nutrients": [(round(n.x, 4), round(n.y, 4)) for n in env.nutrients],
        "env_config": env_cfg,
    }


def run_simulation(seed: int = 42, steps: int = 400) -> dict[str, float | int]:
    """Run a deterministic Phase 0 foraging and reproduction simulation."""
    result = run_simulation_with_history(seed=seed, steps=steps)
    return result["metrics"]  # type: ignore[return-value]


def main() -> int:
    result = run_simulation_with_history()
    metrics = result["metrics"]
    snapshots: list[StepSnapshot] = result["snapshots"]  # type: ignore[assignment]
    traces: list[AgentTracePoint] = result["traces"]  # type: ignore[assignment]
    nutrients: list[tuple[float, float]] = result["nutrients"]  # type: ignore[assignment]
    env_cfg: EnvironmentConfig = result["env_config"]  # type: ignore[assignment]

    out_dir = Path(__file__).resolve().parent
    (out_dir / "latest_metrics.json").write_text(
        json.dumps(metrics, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    (out_dir / "trajectory.json").write_text(
        json.dumps(
            {
                "metrics": metrics,
                "snapshots": [s.to_dict() for s in snapshots],
                "traces": [t.to_dict() for t in traces],
                "nutrients": nutrients,
            },
            ensure_ascii=False,
            indent=2,
        ),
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
    (out_dir / "trajectory.svg").write_text(svg, encoding="utf-8")
    print(json.dumps(metrics, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
