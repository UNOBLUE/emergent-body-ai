# Core 2D spatial environment with continuous physics and resource distribution.

from __future__ import annotations

from dataclasses import dataclass, field
import math


@dataclass
class FoodSource:
    """Represents a localized food item in 2D space."""

    x: float
    y: float
    amount: float = 0.2
    radius: float = 0.5


@dataclass
class Environment2D:
    """2D continuous environment with food resources and thermal gradients."""

    width: float = 10.0
    height: float = 10.0
    food_sources: list[FoodSource] = field(default_factory=list)

    def spawn_food(self, x: float, y: float, amount: float = 0.2) -> None:
        """Spawn a new food source at the given coordinates."""
        self.food_sources.append(FoodSource(x=x, y=y, amount=amount))

    def replenish_food(self, min_count: int = 5, amount: float = 0.3) -> None:
        """Ensure at least min_count food sources exist using deterministic placement."""
        idx = 0
        while len(self.food_sources) < min_count:
            fx = ((idx * 3 + 1) * 2.3) % (self.width - 2.0) + 1.0
            fy = ((idx * 5 + 2) * 1.7) % (self.height - 2.0) + 1.0
            # Avoid spawning duplicate overlapping foods
            if not any(math.hypot(f.x - fx, f.y - fy) < 0.5 for f in self.food_sources):
                self.spawn_food(fx, fy, amount=amount)
            idx += 1

    def get_temperature(self, x: float, y: float) -> float:
        """Compute localized temperature gradient (0.0 at bottom to 1.0 at top)."""
        clamped_y = max(0.0, min(self.height, y))
        return clamped_y / self.height if self.height > 0 else 0.5

    def consume_food(self, x: float, y: float, eat_radius: float = 0.5) -> float:
        """Consume food within eat_radius of (x, y) and remove depleted sources."""
        gained = 0.0
        remaining = []
        for food in self.food_sources:
            dist = math.hypot(food.x - x, food.y - y)
            if dist <= eat_radius + food.radius:
                gained += food.amount
            else:
                remaining.append(food)
        self.food_sources = remaining
        return gained

    def clamp_position(self, x: float, y: float) -> tuple[float, float]:
        """Keep coordinates within environment bounds."""
        cx = max(0.0, min(self.width, x))
        cy = max(0.0, min(self.height, y))
        return cx, cy
