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
    appendage_development: float = 0.6
    tail_propulsion_ratio: float = 0.2
    limb_articulation: float = 0.2
    head_specialization: float = 0.2
    trunk_specialization: float = 0.2
    growth_scale: float = 1.0
    joint_angles: list[float] = field(default_factory=list)
    total_distance: float = 0.0
    prev_app_l: float = 0.0
    prev_app_r: float = 0.0
    app_fatigue: float = 0.0
    last_speed: float = 0.0
    last_vx: float = 0.0
    last_vy: float = 0.0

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

        # Joint flexion with tagmosis stiffness: trunk stabilizes core, tail flexes for propulsion
        for i in range(num_joints):
            left = min(1.0, max(0.0, left_muscles[i] if i < len(left_muscles) else 0.0))
            right = min(1.0, max(0.0, right_muscles[i] if i < len(right_muscles) else 0.0))
            effort += left + right

            is_tail_joint = i == num_joints - 1
            flex_gain = (1.0 + 0.20 * self.tail_propulsion_ratio) if is_tail_joint else max(0.65, 1.0 - 0.25 * self.trunk_specialization)
            target_angle = (left - right) * max_angle * flex_gain
            prev_angle = self.joint_angles[i]
            # Viscous damping toward target flexion
            new_angle = prev_angle + (target_angle - prev_angle) * min(1.0, dt * 4.0)
            new_angle = min(max_angle, max(-max_angle, new_angle))
            self.joint_angles[i] = new_angle

            undulation_sum += abs(new_angle - prev_angle) * (1.25 if is_tail_joint else 1.0)
            angle_sum += new_angle

        # Realistic fluid vs terrestrial propulsion physics
        safe_visc = max(0.1, viscosity)
        active_effort = effort / max(1, num_joints)
        undulation_rate = undulation_sum / max(1, num_joints)
        app_l = min(1.0, max(0.0, appendage_drive[0]))
        app_r = min(1.0, max(0.0, appendage_drive[1]))
        # Stroke/recovery mechanics: holding appendages statically builds fatigue and
        # loses thrust, whereas cyclic or alternating strokes yield strong propulsion.
        hold = 0.5 * (app_l + app_r)
        stroke_l = abs(app_l - self.prev_app_l)
        stroke_r = abs(app_r - self.prev_app_r)
        alt_bonus = abs((app_l - app_r) - (self.prev_app_l - self.prev_app_r))
        rec_rate = 0.24 if hold < 0.20 else 0.18
        fatigue_delta = 0.12 * max(0.0, hold - 0.15) - rec_rate * (1.0 - hold)
        self.app_fatigue = min(1.0, max(0.0, self.app_fatigue + fatigue_delta))
        static_eff = max(0.20, 1.0 - 0.80 * self.app_fatigue)
        app_thrust = 0.35 * hold * static_eff + 1.15 * 0.5 * (stroke_l + stroke_r) + 0.55 * alt_bonus
        app_turn = (app_l - app_r) * (0.55 + 0.45 * static_eff) + 0.35 * (
            (app_l - self.prev_app_l) - (app_r - self.prev_app_r)
        )
        self.prev_app_l = app_l
        self.prev_app_r = app_r
        dev = 0.0 if self.appendage_type == "none" else min(1.0, max(0.15, self.appendage_development))

        # Fluid propulsion (undulation / fins) requires viscous medium; air (low viscosity) gives poor fluid push
        fluid_traction = min(1.15, (safe_visc / 0.70) ** 0.7)
        viscous_drag = 1.0 / (0.65 + 0.45 * safe_visc)
        fluid_efficiency = fluid_traction * viscous_drag

        # Terrestrial contact requires limbs or bristles; limbless/fin bodies bog down under friction & gravity
        appendage_turn_bonus = 0.0
        if self.appendage_type == "limb":
            limb_bonus = 1.0 + 0.60 * self.limb_articulation * dev
            # In open water (low ground_friction), limbs create drag and swim poorly compared to fins/limbless
            water_drag_penalty = 1.0 - dev * 0.58 * (1.0 - min(1.0, ground_friction / 0.25))
            ground_traction = (0.65 + 1.25 * ground_friction * dev) * limb_bonus * water_drag_penalty
            propulsion_mult = ground_traction + 0.40 * dev * app_thrust * max(0.15, ground_friction)
            gravity_drag = 1.0 / (1.0 + 0.35 * gravity * (1.0 - 0.50 * self.limb_articulation * dev))
            appendage_turn_bonus = 0.50 * dev * app_turn * (0.4 + 0.6 * ground_friction)
        elif self.appendage_type == "fin":
            tail_bonus = 1.0 + 0.45 * self.tail_propulsion_ratio
            land_penalty = 1.0 / (1.0 + (1.5 + 2.2 * dev) * ground_friction + 2.5 * gravity)
            propulsion_mult = fluid_efficiency * (1.0 + 0.40 * dev * tail_bonus + 0.25 * dev * app_thrust) * land_penalty
            gravity_drag = 1.0
            appendage_turn_bonus = 0.35 * dev * app_turn * land_penalty
        elif self.appendage_type == "bristle":
            land_penalty = 1.0 / (1.0 + 1.6 * ground_friction + 1.4 * gravity)
            propulsion_mult = (fluid_efficiency * 0.85 + 0.35 * dev * ground_friction) * land_penalty + 0.12 * dev * app_thrust
            gravity_drag = 1.0
        else:
            # Limbless (nematode-like): swims well in water, struggles heavily on dry land under gravity & friction
            land_penalty = 1.0 / (1.0 + 4.5 * ground_friction + 3.5 * gravity)
            propulsion_mult = fluid_efficiency * land_penalty
            gravity_drag = 1.0

        mean_angle = angle_sum / max(1, num_joints)
        bend_ratio = min(1.0, abs(mean_angle) / max_angle)
        streamline_factor = 1.0 - 0.35 * bend_ratio
        scale_power = 0.75 + 0.25 * self.growth_scale
        forward_speed = (
            (undulation_rate * 2.9 + active_effort * 0.25 * streamline_factor + app_thrust * 0.20)
            * muscle_strength
            * scale_power
            * propulsion_mult
            * gravity_drag
        )
        turn_rate = (mean_angle * 0.85 + appendage_turn_bonus) / (0.65 + 0.45 * safe_visc)

        self.heading = (self.heading + turn_rate * dt) % (2.0 * math.pi)
        dx = math.cos(self.heading) * forward_speed * dt * 10.0
        dy = math.sin(self.heading) * forward_speed * dt * 10.0
        self.x += dx
        self.y += dy
        step_dist = math.hypot(dx, dy)
        self.total_distance += step_dist
        self.last_speed = forward_speed
        self.last_vx = math.cos(self.heading) * forward_speed
        self.last_vy = math.sin(self.heading) * forward_speed

        # Dragging a limbless or finned body on land consumes extra metabolic effort;
        # holding a rigid C-bend posture also costs mild isometric tension, and
        # high-speed sprinting incurs quadratic fluid/inertial drag cost.
        drag_effort_mult = 1.0 + (1.2 * ground_friction if self.appendage_type in ("none", "fin") else 0.2 * ground_friction)
        bend_cost = 0.0003 * bend_ratio * bend_ratio
        movement_cost = (
            0.0018 * (effort / max(1, num_joints)) * drag_effort_mult
            + 0.002 * step_dist
            + 0.010 * step_dist * step_dist
            + bend_cost
        ) * (0.7 + 0.3 * self.growth_scale)
        return dx, dy, movement_cost

    def observable_signature(self) -> tuple[float, float, float, float, float]:
        """Return externally observable morphological traits (no genotype-only labels)."""
        app_code = {"none": 0.0, "bristle": 0.33, "fin": 0.67, "limb": 1.0}.get(self.appendage_type, 0.0)
        return (
            self.num_segments / 7.0,
            self.head_specialization,
            self.trunk_specialization,
            self.appendage_development,
            app_code,
        )

    def segment_widths(self) -> list[float]:
        """Return differentiated segment widths (head, trunk, tail) reflecting tagmosis."""
        base = self.effective_body_width
        widths: list[float] = []
        for idx in range(self.num_segments):
            if idx == 0:
                widths.append(base * (1.0 + 0.35 * self.head_specialization))
            elif idx == self.num_segments - 1:
                widths.append(base * max(0.45, 1.0 - 0.45 * self.tail_propulsion_ratio))
            else:
                widths.append(base * (1.0 + 0.45 * self.trunk_specialization))
        return widths

    def segment_positions(self) -> list[tuple[float, float]]:
        """Compute 2D coordinates from head (index 0) to tail with tagmosis proportions."""
        positions: list[tuple[float, float]] = [(self.x, self.y)]
        curr_x, curr_y = self.x, self.y
        curr_angle = self.heading + math.pi
        seg_len = self.effective_segment_length
        num_joints = len(self.joint_angles)
        for idx, joint_angle in enumerate(self.joint_angles):
            curr_angle += joint_angle
            if idx == 0:
                part_len = seg_len * max(0.75, 1.0 - 0.15 * self.head_specialization)
            elif idx == num_joints - 1:
                part_len = seg_len * (1.0 + 0.35 * self.tail_propulsion_ratio)
            else:
                part_len = seg_len * (1.0 + 0.15 * self.trunk_specialization)
            curr_x += math.cos(curr_angle) * part_len
            curr_y += math.sin(curr_angle) * part_len
            positions.append((curr_x, curr_y))
        return positions
