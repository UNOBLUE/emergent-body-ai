# Phase 0: 2D continuous space simulation experiment with spatial foraging, environment state, and SVG export.

from __future__ import annotations
import json
from pathlib import Path

from emergent_body_ai.environment import Environment2D
from emergent_body_ai.physiology import HomeostaticState, PhysiologyConfig
from emergent_body_ai.visualizer import render_trajectory_svg


def run_simulation(steps: int = 100) -> dict:
    config = PhysiologyConfig(basal_metabolism=0.005, max_age=steps + 10)
    state = HomeostaticState(energy=0.7, temperature=0.5, integrity=1.0)
    env = Environment2D(width=10.0, height=10.0)

    initial_foods = [(float(i), float(i)) for i in range(1, 10)]
    for fx, fy in initial_foods:
        env.spawn_food(fx, fy, amount=0.25)

    pos_x, pos_y = 0.0, 0.0
    history = []

    for _ in range(steps):
        pos_x += 0.1
        pos_y += 0.1
        pos_x, pos_y = env.clamp_position(pos_x, pos_y)

        state.temperature = env.get_temperature(pos_x, pos_y)

        eaten = env.consume_food(pos_x, pos_y, eat_radius=0.6)
        if eaten > 0:
            state.energy = min(1.0, state.energy + eaten)

        movement_cost = 0.005
        state.step_metabolism(movement_cost=movement_cost, config=config)

        if state.can_reproduce(config):
            state.reproduce(config)

        history.append({
            "step": state.age,
            "x": round(pos_x, 3),
            "y": round(pos_y, 3),
            "energy": round(state.energy, 4),
            "temp": round(state.temperature, 4),
            "offspring_count": state.offspring_count,
            "drive": round(state.homeostatic_drive(config), 4),
        })

        if not state.is_alive(config):
            break

    exp_dir = Path(__file__).resolve().parent
    svg_str = render_trajectory_svg(
        history,
        world_width=env.width,
        world_height=env.height,
        food_positions=initial_foods,
    )
    svg_path = exp_dir / "trajectory.svg"
    svg_path.write_text(svg_str, encoding="utf-8")

    metrics = {
        "final_step": state.age,
        "final_energy": state.energy,
        "total_offspring": state.offspring_count,
        "survived": state.is_alive(config),
        "trajectory_length": len(history),
        "svg_generated": svg_path.exists(),
    }

    out_path = exp_dir / "latest_metrics.json"
    out_path.write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    return metrics


if __name__ == "__main__":
    res = run_simulation()
    print(f"Phase 0 experiment completed: {res}")
