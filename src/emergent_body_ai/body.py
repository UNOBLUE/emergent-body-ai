"""Nematode-inspired segmented body with antagonistic muscles and viscous propulsion."""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Sequence


@dataclass
class SegmentedBody:
    """3-to-7 segment flexible body propelled by antagonistic muscles and appendages."""

    x: float
    y: float
    heading: float = 0.0
    num_segments: int = 4
    segment_length: float = 0.35
    body_width: float = 0.25
    appendage_type: str = "none"
    tail_propulsion_ratio: float = 0.2
    limb_articulation: float = 0.2
    growth_scale: float = 1.0
    joint_angles: list[float] = field(default_factory=list)
    total_distance: float = 0.0

    def __post_init__(self) -> None:
        self.num_segments = min(7, max(3, self.num_segments))
        num_joints = self.num_segments - 1
        if len(self.joint_angles) != num_joints:
            self.joint_angles = [0.0] * num_joints

    @property
    def effective_segment_length(self) -> float:
        return self.segment_length * self.growth_scale

    @property
    def effective_body_width(self) -> float:
        return self.body_width * self.growth_scale

    @property
    def effective_size(self) -> float:
        return self.effective_body_width * self.num_segments

    def apply_growth(self, maturity: float) -> None:
        """Update somatic scale from age-dependent maturity in [0.35, 1.0]."""
        self.growth_scale = min(1.0, max(0.35, maturity))

    def step_physics(
        self,
        left_muscles: Sequence[float],
        right_muscles: Sequence[float],
        muscle_strength: float = 1.0,
        viscosity: float = 0.85,
        ground_friction: float = 0.0,
        gravity: float = 0.0,
        dt: float = 0.1,
        appendage_drive: tuple[float, float] = (0.0, 0.0),
    ) -> tuple[float, float, float]:
        """Update joint angles from antagonistic muscles and integrate biome-dependent motion.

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

        # Realistic fluid vs terrestrial propulsion physics
        safe_visc = max(0.1, viscosity)
        active_effort = effort / max(1, num_joints)
        undulation_rate = undulation_sum / max(1, num_joints)
        app_l = min(1.0, max(0.0, appendage_drive[0]))
        app_r = min(1.0, max(0.0, appendage_drive[1]))
        app_thrust = 0.5 * (app_l + app_r)
        app_turn = app_l - app_r

        # Fluid propulsion (undulation / fins) requires viscous medium; air (low viscosity) gives poor fluid push
        fluid_traction = min(1.15, (safe_visc / 0.70) ** 0.7)
        viscous_drag = 1.0 / (0.65 + 0.45 * safe_visc)
        fluid_efficiency = fluid_traction * viscous_drag

        # Terrestrial contact requires limbs or bristles; limbless/fin bodies bog down under friction & gravity
        appendage_turn_bonus = 0.0
        if self.appendage_type == "limb":
            limb_bonus = 1.0 + 0.60 * self.limb_articulation
            ground_traction = (0.70 + 1.20 * ground_friction) * limb_bonus
            # Limbs use ground contact directly rather than fluid viscosity
            propulsion_mult = max(fluid_efficiency * 0.75, ground_traction) + 0.40 * app_thrust * max(0.2, ground_friction)
            gravity_drag = 1.0 / (1.0 + 0.35 * gravity * (1.0 - 0.50 * self.limb_articulation))
            appendage_turn_bonus = 0.50 * app_turn * (0.4 + 0.6 * ground_friction)
        elif self.appendage_type == "fin":
            tail_bonus = 1.0 + 0.45 * self.tail_propulsion_ratio
            land_penalty = 1.0 / (1.0 + 3.5 * ground_friction + 2.5 * gravity)
            propulsion_mult = fluid_efficiency * (1.35 * tail_bonus + 0.25 * app_thrust) * land_penalty
            gravity_drag = 1.0
            appendage_turn_bonus = 0.35 * app_turn * land_penalty
        elif self.appendage_type == "bristle":
            land_penalty = 1.0 / (1.0 + 1.6 * ground_friction + 1.4 * gravity)
            propulsion_mult = (fluid_efficiency * 0.85 + 0.35 * ground_friction) * land_penalty + 0.12 * app_thrust
            gravity_drag = 1.0
        else:
            # Limbless (nematode-like): swims well in water, struggles heavily on dry land under gravity & friction
            land_penalty = 1.0 / (1.0 + 4.5 * ground_friction + 3.5 * gravity)
            propulsion_mult = fluid_efficiency * land_penalty
            gravity_drag = 1.0

        scale_power = 0.75 + 0.25 * self.growth_scale
        forward_speed = (
            (undulation_rate * 2.8 + active_effort * 0.25 + app_thrust * 0.20)
            * muscle_strength
            * scale_power
            * propulsion_mult
            * gravity_drag
        )
        mean_angle = angle_sum / max(1, num_joints)
        turn_rate = (mean_angle * 1.4 + appendage_turn_bonus) / max(0.35, safe_visc)

        self.heading = (self.heading + turn_rate * dt) % (2.0 * math.pi)
        dx = math.cos(self.heading) * forward_speed * dt * 10.0
        dy = math.sin(self.heading) * forward_speed * dt * 10.0
        self.x += dx
        self.y += dy
        step_dist = math.hypot(dx, dy)
        self.total_distance += step_dist

        # Dragging a limbless or finned body on land consumes extra metabolic effort
        drag_effort_mult = 1.0 + (1.2 * ground_friction if self.appendage_type in ("none", "fin") else 0.2 * ground_friction)
        movement_cost = (0.0012 * (effort / max(1, num_joints)) * drag_effort_mult + 0.002 * step_dist) * (0.7 + 0.3 * self.growth_scale)
        return dx, dy, movement_cost

    def segment_positions(self) -> list[tuple[float, float]]:
        """Compute 2D coordinates from head (index 0) to tail."""
        positions: list[tuple[float, float]] = [(self.x, self.y)]
        curr_x, curr_y = self.x, self.y
        curr_angle = self.heading + math.pi
        seg_len = self.effective_segment_length
        for joint_angle in self.joint_angles:
            curr_angle += joint_angle
            curr_x += math.cos(curr_angle) * seg_len
            curr_y += math.sin(curr_angle) * seg_len
            positions.append((curr_x, curr_y))
        return positions
