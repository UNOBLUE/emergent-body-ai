"""Phase 0: 2D continuous space simulation experiment with energy foraging and metabolism."""

from __future__ import annotations
import json
from pathlib import Path
from emergent_body_ai.physiology import HomeostaticState, PhysiologyConfig


def run_simulation(steps: int = 100) -> dict:
    config = PhysiologyConfig(basal_metabolism=0.005, max_age=steps)
    state = HomeostaticState(energy=0.7, temperature=0.5, integrity=1.0)
    
    history = []
    for t in range(steps):
        # Simulate finding food every 10 steps (foraging mechanics placeholder)
        if t % 10 == 0:
            state.energy = min(1.0, state.energy + 0.2)
        
        movement_cost = 0.01
        state.step_metabolism(movement_cost=movement_cost, config=config)
        
        if state.can_reproduce(config):
            state.reproduce(config)
            
        history.append({
            "step": state.age,
            "energy": state.energy,
            "integrity": state.integrity,
            "offspring_count": state.offspring_count,
            "drive": state.homeostatic_drive(config)
        })
        
        if not state.is_alive(config):
            break

    metrics = {
        "final_step": state.age,
        "final_energy": state.energy,
        "total_offspring": state.offspring_count,
        "survived": state.is_alive(config)
    }
    
    out_path = Path(__file__).resolve().parent / "latest_metrics.json"
    out_path.write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    return metrics


if __name__ == "__main__":
    res = run_simulation()
    print(f"Phase 0 experiment completed: {res}")
