"""Organism-centric sensory transducers for chemical, thermal, contact, and internal cues."""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Sequence

from emergent_body_ai.body import SegmentedBody
from emergent_body_ai.environment import Environment2D
from emergent_body_ai.genome import Genome
from emergent_body_ai.physiology import HomeostaticState, PhysiologyConfig


@dataclass
class BodySensors:
    """Computes egocentric sensory vector from environment and internal physiology."""

    @staticmethod
    def sense(
        body: SegmentedBody,
        env: Environment2D,
        state: HomeostaticState,
        genome: Genome,
        phys_cfg: PhysiologyConfig = PhysiologyConfig(),
    ) -> list[float]:
        """Return 7-dimensional egocentric sensory vector:
        [chem_intensity, chem_lateral, chem_forward, temp_error, temp_lateral, wall_contact, energy_deficit]
        """
        reading = env.sense_at(body.x, body.y)

        cos_h = math.cos(body.heading)
        sin_h = math.sin(body.heading)

        # Project global chemical gradient into egocentric head frame
        chem_forward = (reading.chemical_dx * cos_h + reading.chemical_dy * sin_h) * reading.chemical_intensity * genome.chemotaxis_sensitivity
        chem_lateral = (-reading.chemical_dx * sin_h + reading.chemical_dy * cos_h) * reading.chemical_intensity * genome.chemotaxis_sensitivity
        chem_intensity = reading.chemical_intensity * genome.chemotaxis_sensitivity

        # Thermal error and egocentric lateral thermal gradient
        temp_error = (state.temperature - phys_cfg.optimal_temp) * genome.thermo_sensitivity
        temp_lateral = (-reading.temp_gradient_x * sin_h + reading.temp_gradient_y * cos_h) * 20.0 * genome.thermo_sensitivity

        # Wall/boundary proximity sensor (peaks at 1.0 when touching arena bounds)
        margin = 1.5
        dx_wall = min(body.x, max(0.0, env.config.width - body.x))
        dy_wall = min(body.y, max(0.0, env.config.height - body.y))
        nearest_wall = min(dx_wall, dy_wall)
        wall_contact = max(0.0, (margin - nearest_wall) / margin) * genome.contact_sensitivity

        # Internal energy deficit cue
        energy_deficit = max(0.0, phys_cfg.optimal_energy - state.energy)

        return [
            chem_intensity,
            chem_lateral,
            chem_forward,
            temp_error,
            temp_lateral,
            wall_contact,
            energy_deficit,
        ]


@dataclass
class SensoryAdapter:
    """Nematode-like sensory adaptation (habituation) tracking running baseline.

    Computes temporal difference (raw - baseline) so neural circuits respond to
    unexpected environmental changes rather than static background levels alone.
    """

    num_channels: int = 7
    baseline: list[float] = field(default_factory=list)

    def __post_init__(self) -> None:
        if len(self.baseline) != self.num_channels:
            self.baseline = [0.0] * self.num_channels

    def adapt(
        self,
        raw_sensory: Sequence[float],
        adaptation_rate: float = 0.25,
    ) -> tuple[list[float], float]:
        """Update running sensory baseline and return (adapted_inputs, change_magnitude)."""
        alpha = min(1.0, max(0.01, adaptation_rate))
        adapted: list[float] = []
        sq_diff = 0.0
        for idx in range(min(self.num_channels, len(raw_sensory))):
            val = float(raw_sensory[idx])
            diff = val - self.baseline[idx]
            sq_diff += diff * diff
            self.baseline[idx] = (1.0 - alpha) * self.baseline[idx] + alpha * val
            # Combine sustained input with temporal contrast (habituation)
            adapted.append(val + 0.5 * diff)
        change_mag = math.sqrt(sq_diff / max(1, len(adapted)))
        return adapted, change_mag

    def reset(self) -> None:
        """Reset sensory adaptation baseline (for ablation tests)."""
        self.baseline = [0.0] * self.num_channels
