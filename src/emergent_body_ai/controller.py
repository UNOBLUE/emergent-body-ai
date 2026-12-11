# Lightweight neural/heuristic controller for Phase 1 agent behavior.

from __future__ import annotations

from dataclasses import dataclass


@dataclass
class SimpleNeuralController:
    """Computes motor outputs (thrust, steering) from sensory inputs."""
    weight_chem: float = 1.0
    weight_temp: float = 0.5
    weight_touch: float = 1.0

    def compute_action(
        self, chem_signal: float, temp_signal: float, touch_signal: float, chem_steering: float = 0.0
    ) -> tuple[float, float]:
        """Compute forward thrust and steering angle based on sensor inputs."""
        thrust = 0.1 + 0.2 * chem_signal - 0.05 * touch_signal
        thrust = max(0.0, min(1.0, thrust))
        
        # Steering towards chemical gradient (tropotaxis), avoiding touch/obstacles
        steering = self.weight_chem * chem_steering - self.weight_touch * touch_signal
        steering = max(-1.0, min(1.0, steering))
        return float(thrust), float(steering)
