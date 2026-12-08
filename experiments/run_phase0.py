"""Phase 0 baseline experiment: homeostatic foraging and reproduction in 2D space."""

from __future__ import annotations

import json
import math
import random
import sys
from dataclasses import dataclass
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from emergent_body_ai.environment import Environment2D, EnvironmentConfig
from emergent_body_ai.physiology import HomeostaticState, PhysiologyConfig


@dataclass
class Agent:
    """Minimal Phase 0 organism combining position and homeostatic state."""

    x: float
    y: float
    state: HomeostaticState


def run_simulation(seed: int = 42, steps: int = 400) -> dict[str, float | int]:
    """Run a deterministic Phase 0 foraging and reproduction simulation."""
    rng = random.Random(seed)
    env_cfg = EnvironmentConfig()
    phys_cfg = PhysiologyConfig(max_age=350)
    env = Environment2D(config=env_cfg)
    env.spawn_nutrients(rng)

    agents = [
        Agent(x=env_cfg.width / 2.0, y=env_cfg.height / 2.0, state=HomeostaticState())
    ]

    total_births = 0
    max_generation = 0
    drive_samples: list[float] = []

    for _ in range(steps):
        env.spawn_nutrients(rng)
        next_agents: list[Agent] = []
        for agent in agents:
            if not agent.state.is_alive(phys_cfg):
                continue

            dx, dy, _ = env.chemical_gradient_at(agent.x, agent.y)
            # Move toward chemical gradient when energy is below optimal or reproductive threshold
            speed = 0.65 if agent.state.energy < phys_cfg.reproduction_energy_threshold else 0.25
            nx = agent.x + dx * speed + rng.uniform(-0.1, 0.1)
            ny = agent.y + dy * speed + rng.uniform(-0.1, 0.1)
            agent.x, agent.y = env.clamp_position(nx, ny)

            movement_cost = 0.004 * math.hypot(dx * speed, dy * speed)
            agent.state.step_metabolism(movement_cost=movement_cost, config=phys_cfg)
            ambient = env.temperature_at(agent.x, agent.y)
            agent.state.apply_environmental_effects(ambient_temp=ambient, config=phys_cfg)

            gained = env.forage(agent.x, agent.y)
            if gained > 0.0:
                agent.state.consume_nutrient(gained, config=phys_cfg)

            drive_samples.append(agent.state.homeostatic_drive(phys_cfg))

            offspring_state = agent.state.spawn_offspring(phys_cfg)
            if offspring_state is not None:
                total_births += 1
                max_generation = max(max_generation, offspring_state.generation)
                ox, oy = env.clamp_position(
                    agent.x + rng.uniform(-0.5, 0.5),
                    agent.y + rng.uniform(-0.5, 0.5),
                )
                next_agents.append(Agent(x=ox, y=oy, state=offspring_state))

            if agent.state.is_alive(phys_cfg):
                next_agents.append(agent)

        agents = next_agents[:40]  # Cap population for lightweight baseline
        if not agents:
            break

    mean_drive = sum(drive_samples) / len(drive_samples) if drive_samples else 0.0
    return {
        "steps": steps,
        "final_population": len(agents),
        "total_births": total_births,
        "max_generation": max_generation,
        "mean_homeostatic_drive": round(mean_drive, 6),
    }


def main() -> int:
    metrics = run_simulation()
    out_path = Path(__file__).resolve().parent / "latest_metrics.json"
    out_path.write_text(json.dumps(metrics, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(metrics, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
