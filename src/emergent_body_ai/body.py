# Multi-segment body and antagonist muscle primitives for Phase 1.

from __future__ import annotations

from dataclasses import dataclass, field
import math


@dataclass
class Segment:
    """Represents a single body segment of the organism."""
    x: float
    y: float
    length: float = 0.5
    angle: float = 0.0


@dataclass
class AntagonistMuscle:
    """Antagonist muscle pair acting on a segment or joint."""
    activation_left: float = 0.0
    activation_right: float = 0.0

    def net_torque(self) -> float:
        return self.activation_right - self.activation_left


@dataclass
class WormBody:
    """Worm-like multi-segment body structure with sensory organs."""
    num_segments: int = 4
    segments: list[Segment] = field(default_factory=list)
    muscles: list[AntagonistMuscle] = field(default_factory=list)

    def __post_init__(self) -> None:
        if not self.segments:
            for i in range(self.num_segments):
                self.segments.append(Segment(x=float(i) * 0.5, y=0.0))
        if not self.muscles:
            for _ in range(max(1, self.num_segments - 1)):
                self.muscles.append(AntagonistMuscle())

    def update_kinematics(self, forward_thrust: float, steering: float) -> None:
        """Update head position and propagate segment kinematics."""
        if not self.segments:
            return
        head = self.segments[0]
        head.angle += steering
        head.x += forward_thrust * math.cos(head.angle)
        head.y += forward_thrust * math.sin(head.angle)

        # Follow-the-leader chain kinematics
        for i in range(1, len(self.segments)):
            prev = self.segments[i - 1]
            curr = self.segments[i]
            dx = prev.x - curr.x
            dy = prev.y - curr.y
            dist = math.hypot(dx, dy)
            if dist > 1e-6:
                curr.angle = math.atan2(dy, dx)
                curr.x = prev.x - curr.length * math.cos(curr.angle)
                curr.y = prev.y - curr.length * math.sin(curr.angle)
