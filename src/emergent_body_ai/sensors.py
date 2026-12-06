# Sensory primitives (chemical, temperature, and touch sensors) for Phase 1.

from __future__ import annotations

from dataclasses import dataclass
import math


@dataclass
class ChemicalSensor:
    """Detects proximity or concentration of localized chemical/food sources."""
    sensitivity: float = 1.0

    def sense(self, agent_x: float, agent_y: float, food_positions: list[tuple[float, float]]) -> float:
        """Compute gradient signal based on nearest food source distance."""
        if not food_positions:
            return 0.0
        min_dist = min(math.hypot(fx - agent_x, fy - agent_y) for fx, fy in food_positions)
        # Higher signal when closer
        signal = 1.0 / (1.0 + min_dist)
        return float(self.sensitivity * signal)


@dataclass
class TemperatureSensor:
    """Senses environmental temperature at agent's position."""
    def sense(self, temperature: float) -> float:
        return float(temperature)


@dataclass
class TouchSensor:
    """Detects physical contact or boundary collision."""
    contact_active: bool = False

    def sense(self, is_touching: bool) -> float:
        self.contact_active = is_touching
        return 1.0 if is_touching else 0.0
