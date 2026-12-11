"""Nematode-inspired segmented body with antagonistic muscles and viscous propulsion."""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Sequence


@dataclass
class SegmentedBody:
    """3-to-5 segment flexible body propelled by antagonistic muscle undulation."""

    x: float
    y: float
    heading: float = 0.0
    num_segments: int = 4
    segment_length: float = 0.35
    body_width: float = 0.25
    appendage_type: str = "none"
    joint_angles: list[float] = field(default_factory=list)
    total_distance: float = 0.0

    def __post_init__(self) -> None:
        self.num_segments = min(7, max(3, self.num_segments))
        num_joints = self.num_segments - 1
        if len(self.joint_angles) != num_joints:
            self.joint_angles = [0.0] * num_joints

    def step_physics(
        self,
        left_muscles: Sequence[float],
        right_muscles: Sequence[float],
        muscle_strength: float = 1.0,
        viscosity: float = 0.85,
        ground_friction: float = 0.0,
        gravity: float = 0.0,
        dt: float = 0.1,
    ) -> tuple[float, float, float]:
        """Update joint angles from antagonistic muscles and integrate viscous motion.

        Returns (dx, dy, movement_cost).
        """
        num_joints = self.num_segments - 1
        max_angle = math.pi / 3.0
        undulation_sum = 0.0
        angle_sum = 0.0
        effort = 0.0

        for i in range(num_joints):
            left = min(1.0, max(0.0, left_muscles[i] if i < len(left_muscles) else 0.0))
            right = min(1.0, max(0.0, right_muscles[i] if i < len(right_muscles) else 0.0))
            effort += left + right

            target_angle = (left - right) * max_angle
            prev_angle = self.joint_angles[i]
            # Viscous damping toward target flexion
            new_angle = prev_angle + (target_angle - prev_angle) * min(1.0, dt * 4.0)
            new_angle = min(max_angle, max(-max_angle, new_angle))
            self.joint_angles[i] = new_angle

            undulation_sum += abs(new_angle - prev_angle)
            angle_sum += new_angle

        # Anisotropic drag propulsion + biome-dependent appendage physics
        safe_visc = max(0.1, viscosity)
        active_effort = effort / max(1, num_joints)
        undulation_rate = undulation_sum / max(1, num_joints)

        appendage_mult = 1.0
        if self.appendage_type == "fin":
            # Fins excel in viscous water, drag on land
            appendage_mult = 1.35 * (1.0 - 0.5 * ground_friction)
        elif self.appendage_type == "limb":
            # Limbs excel under gravity/ground friction, less efficient in deep water
            appendage_mult = 0.80 + 0.70 * ground_friction
        elif self.appendage_type == "bristle":
            appendage_mult = 1.0 + 0.30 * ground_friction

        gravity_drag = 1.0 / (1.0 + 0.35 * gravity)
        forward_speed = (
            (undulation_rate * 2.8 + active_effort * 0.25)
            * muscle_strength
            * appendage_mult
            * gravity_drag
            / safe_visc
        )
        mean_angle = angle_sum / max(1, num_joints)
        turn_rate = mean_angle * 1.4 / safe_visc

        self.heading = (self.heading + turn_rate * dt) % (2.0 * math.pi)
        dx = math.cos(self.heading) * forward_speed * dt * 10.0
        dy = math.sin(self.heading) * forward_speed * dt * 10.0
        self.x += dx
        self.y += dy
        step_dist = math.hypot(dx, dy)
        self.total_distance += step_dist

        movement_cost = 0.0012 * (effort / max(1, num_joints)) + 0.002 * step_dist
        return dx, dy, movement_cost

    def segment_positions(self) -> list[tuple[float, float]]:
        """Compute 2D coordinates from head (index 0) to tail."""
        positions: list[tuple[float, float]] = [(self.x, self.y)]
        curr_x, curr_y = self.x, self.y
        curr_angle = self.heading + math.pi
        for joint_angle in self.joint_angles:
            curr_angle += joint_angle
            curr_x += math.cos(curr_angle) * self.segment_length
            curr_y += math.sin(curr_angle) * self.segment_length
            positions.append((curr_x, curr_y))
        return positions
