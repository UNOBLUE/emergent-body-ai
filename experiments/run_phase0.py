# Phase 0: Integrated 2D continuous space simulation experiment with spatial foraging, sensory control, and SVG export.

from __future__ import annotations
import json
from pathlib import Path
import sys

SRC_DIR = Path(__file__).resolve().parent.parent / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from emergent_body_ai.body import WormBody
from emergent_body_ai.controller import SimpleNeuralController
from emergent_body_ai.environment import Environment2D
from emergent_body_ai.physiology import HomeostaticState, PhysiologyConfig
from emergent_body_ai.sensors import ChemicalSensor, TemperatureSensor, TouchSensor
from emergent_body_ai.visualizer import render_trajectory_svg


def run_simulation(steps: int = 100) -> dict:
    config = PhysiologyConfig(basal_metabolism=0.005, max_age=steps + 10)
    state = HomeostaticState(energy=0.7, temperature=0.5, integrity=1.0)
    env = Environment2D(width=10.0, height=10.0)

    body = WormBody(num_segments=3)
    body.segments[0].x = 5.0
    body.segments[0].y = 5.0
    for i, seg in enumerate(body.segments):
        seg.x = 5.0 - i * seg.length
        seg.y = 5.0

    controller = SimpleNeuralController(weight_chem=1.0, weight_temp=0.5, weight_touch=1.0)
    chem_sensor = ChemicalSensor(sensitivity=1.0, sensor_offset=0.2)
    temp_sensor = TemperatureSensor()
    touch_sensor = TouchSensor()

    initial_foods = [(2.0, 2.0), (8.0, 2.0), (2.0, 8.0), (8.0, 8.0), (5.0, 8.0)]
    for fx, fy in initial_foods:
        env.spawn_food(fx, fy, amount=0.3)

    history = []

    for _ in range(steps):
        head = body.segments[0]
        # Ensure environmental food supply for long-term homeostatic evaluation
        env.replenish_food(min_count=4, amount=0.3)
        food_positions = [(f.x, f.y) for f in env.food_sources]

        left_sig, right_sig = chem_sensor.sense_pair(head.x, head.y, head.angle, food_positions)
        chem_sig = (left_sig + right_sig) / 2.0 if food_positions else 0.0
        # Correct tropotaxis sign: left > right means turn left (+angle), left < right means turn right (-angle)
        chem_steering = (left_sig - right_sig) * 5.0

        env_temp = env.get_temperature(head.x, head.y)
        temp_sig = temp_sensor.sense(env_temp)

        is_near_boundary = (
            head.x <= 0.5 or head.x >= env.width - 0.5 or
            head.y <= 0.5 or head.y >= env.height - 0.5
        )
        touch_sig = touch_sensor.sense(is_near_boundary)

        thrust, steering = controller.compute_action(chem_sig, temp_sig, touch_sig, chem_steering=chem_steering)
        body.update_kinematics(thrust * 0.2, steering * 0.3)

        head.x, head.y = env.clamp_position(head.x, head.y)
        state.temperature = env_temp

        eaten = env.consume_food(head.x, head.y, eat_radius=0.6)
        if eaten > 0:
            state.energy = min(1.0, state.energy + eaten)

        movement_cost = 0.002 * (thrust + abs(steering))
        state.step_metabolism(movement_cost=movement_cost, config=config)

        if state.can_reproduce(config):
            state.reproduce(config)

        history.append({
            "step": state.age,
            "x": round(head.x, 3),
            "y": round(head.y, 3),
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
        "final_energy": round(state.energy, 4),
        "total_offspring": state.offspring_count,
        "survived": state.is_alive(config),
        "trajectory_length": len(history),
        "svg_generated": svg_path.exists(),
    }

    out_path = exp_dir / "latest_metrics.json"
    out_path.write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    return metrics


if __name__ == "__main__":
    run_simulation()
