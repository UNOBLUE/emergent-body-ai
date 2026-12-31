"""Organism-centric sensory transducers for chemical, thermal, contact, and internal cues."""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Sequence

from emergent_body_ai.body import SegmentedBody
from emergent_body_ai.environment import Environment2D
from emergent_body_ai.genome import Genome
from emergent_body_ai.physiology import HomeostaticState, PhysiologyConfig


def _signed_lateral_factor(lat: float) -> float:
    """Return signed lateral factor (+left, -right) preserving full magnitude on midline contact."""
    if abs(lat) <= 0.05:
        return 1.0 if lat >= 0.0 else -1.0
    return math.copysign(max(0.5, min(1.0, abs(lat))), lat)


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
        # Head specialization (anchored at 1.0 for default 0.2) scales sensory acuity.
        head_spec = min(1.0, max(0.0, genome.head_specialization))
        head_chem_scale = 0.90 + 0.50 * head_spec
        chem_forward = (reading.chemical_dx * cos_h + reading.chemical_dy * sin_h) * reading.chemical_intensity * genome.chemotaxis_sensitivity * head_chem_scale
        chem_lateral = (-reading.chemical_dx * sin_h + reading.chemical_dy * cos_h) * reading.chemical_intensity * genome.chemotaxis_sensitivity * head_chem_scale
        chem_intensity = reading.chemical_intensity * genome.chemotaxis_sensitivity * head_chem_scale

        # Thermal error and egocentric lateral thermal gradient
        temp_error = (state.temperature - phys_cfg.optimal_temp) * genome.thermo_sensitivity
        temp_lateral = (-reading.temp_gradient_x * sin_h + reading.temp_gradient_y * cos_h) * 20.0 * genome.thermo_sensitivity

        # Wall/boundary + obstacle proximity sensor (peaks at 1.0 when touching)
        margin = 1.5
        dx_wall = min(body.x, max(0.0, env.config.width - body.x))
        dy_wall = min(body.y, max(0.0, env.config.height - body.y))
        nearest_wall = min(dx_wall, dy_wall)
        wall_prox = max(0.0, (margin - nearest_wall) / margin)
        _, _, obs_prox = env.nearest_obstacle_at(body.x, body.y)
        wall_contact = max(wall_prox, obs_prox) * genome.contact_sensitivity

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

    @staticmethod
    def sense_with_social(
        body: SegmentedBody,
        env: Environment2D,
        state: HomeostaticState,
        genome: Genome,
        neighbors: Sequence[tuple[float, float, float]],
        phys_cfg: PhysiologyConfig = PhysiologyConfig(),
    ) -> list[float]:
        """Return 9-dimensional sensory vector including nearest-neighbor social/predation cues.

        neighbors: sequence of (other_x, other_y, other_body_size) excluding self.
        """
        base = BodySensors.sense(body, env, state, genome, phys_cfg)
        self_size = body.body_width * body.num_segments
        nearest_lat = 0.0
        nearest_size_diff = 0.0
        best_dist2 = 1e9

        cos_h = math.cos(body.heading)
        sin_h = math.sin(body.heading)
        for nb in neighbors:
            ox, oy, osize = nb[0], nb[1], nb[2]
            dx = ox - body.x
            dy = oy - body.y
            d2 = dx * dx + dy * dy
            if 1e-9 < d2 < best_dist2 and d2 <= 25.0:
                best_dist2 = d2
                dist = math.sqrt(d2)
                ux, uy = dx / dist, dy / dist
                proximity = 1.0 / (1.0 + dist)
                nearest_lat = (-ux * sin_h + uy * cos_h) * proximity * genome.contact_sensitivity
                nearest_size_diff = max(-1.0, min(1.0, (osize - self_size) * 0.5))

        return base + [nearest_lat, nearest_size_diff]

    @staticmethod
    def sense_with_remote(
        body: SegmentedBody,
        env: Environment2D,
        state: HomeostaticState,
        genome: Genome,
        neighbors: Sequence[tuple[float, ...]],
        phys_cfg: PhysiologyConfig = PhysiologyConfig(),
        vision_range: float = 18.0,
        sim_step: int = 0,
    ) -> list[float]:
        """Return 28-dimensional sensory vector adding occluded remote vision, proprioception, cue type, dual odor, social physics, signal quality, and multi-timescale rhythms.

        When env.config.reversible_food_cues is True, channels 0-2 encode Type A odor
        [intensity, lateral, forward] and channels 17-19 encode Type B odor
        [intensity, lateral, forward].

        Adds 4 remote channels:
        [remote_nutrient_forward, remote_nutrient_lateral, remote_agent_lateral_threat, remote_obstacle_ahead]
        3 proprioceptive channels:
        [mean_bend_norm, speed_norm, appendage_fatigue]
        1 nutrient cue-type channel:
        [remote_nutrient_cue_type] (+1 for Type A, -1 for Type B, 0 if none visible)
        3 Type B odor channels:
        [chem_b_intensity, chem_b_lateral, chem_b_forward]
        3 physical social channels (ch 20-22):
        [remote_agent_closing_speed, local_crowd_density, remote_agent_morph_similarity]
        3 meaning-agnostic ambient physical signal channels (ch 23-25):
        [remote_signal_intensity, remote_signal_lateral, remote_signal_quality]
        and 2 multi-timescale rhythmic context channels (ch 26-27):
        [diurnal_phase, tidal_phase]
        """
        base = BodySensors.sense_with_social(body, env, state, genome, neighbors, phys_cfg)
        cos_h = math.cos(body.heading)
        sin_h = math.sin(body.heading)
        # Head specialization (anchored at 1.0 for default 0.2) expands vision range and FOV.
        head_spec = min(1.0, max(0.0, genome.head_specialization))
        eff_vision_range = vision_range * (0.90 + 0.50 * head_spec)
        nut_fwd_min = -0.25 - 0.15 * (head_spec - 0.2)
        agent_fwd_min = -0.20 - 0.15 * (head_spec - 0.2)
        vr2 = eff_vision_range * eff_vision_range

        # Apply signed bilateral left/right direction to near-field contact channel (index 5)
        margin = 1.5
        d_left = body.x
        d_right = max(0.0, env.config.width - body.x)
        d_bot = body.y
        d_top = max(0.0, env.config.height - body.y)
        nearest_wall = min(d_left, d_right, d_bot, d_top)
        wall_prox = max(0.0, (margin - nearest_wall) / margin)
        if nearest_wall == d_left:
            wx, wy = -1.0, 0.0
        elif nearest_wall == d_right:
            wx, wy = 1.0, 0.0
        elif nearest_wall == d_bot:
            wx, wy = 0.0, -1.0
        else:
            wx, wy = 0.0, 1.0
        odx, ody, obs_prox = env.nearest_obstacle_at(body.x, body.y)
        if obs_prox >= wall_prox and obs_prox > 0.0:
            base[5] = obs_prox * _signed_lateral_factor(-odx * sin_h + ody * cos_h) * genome.contact_sensitivity
        elif wall_prox > 0.0:
            base[5] = wall_prox * _signed_lateral_factor(-wx * sin_h + wy * cos_h) * genome.contact_sensitivity

        # 1-2: Nearest unoccluded visible nutrient in forward/lateral egocentric frame
        rem_nut_fwd = 0.0
        rem_nut_lat = 0.0
        rem_nut_cue = 0.0
        best_nut_d2 = vr2
        for n in env.nutrients:
            dx = n.x - body.x
            dy = n.y - body.y
            d2 = dx * dx + dy * dy
            if 1e-9 < d2 < best_nut_d2:
                dist = math.sqrt(d2)
                ux, uy = dx / dist, dy / dist
                fwd = ux * cos_h + uy * sin_h
                if fwd > nut_fwd_min and env.has_line_of_sight(body.x, body.y, n.x, n.y):
                    best_nut_d2 = d2
                    prox = max(0.0, 1.0 - dist / eff_vision_range)
                    rem_nut_fwd = fwd * prox * genome.chemotaxis_sensitivity
                    rem_nut_lat = (-ux * sin_h + uy * cos_h) * prox * genome.chemotaxis_sensitivity
                    rem_nut_cue = 1.0 if n.cue_type == 0 else -1.0

        # 3: Remote agent signed lateral threat/prey steering cue & physical social cues in extended range
        self_size = body.effective_size
        self_vx, self_vy = body.last_vx, body.last_vy
        self_sig = body.observable_signature()
        rem_threat = 0.0
        rem_closing = 0.0
        rem_sim = 0.0
        rem_sig_int = 0.0
        rem_sig_lat = 0.0
        rem_sig_q = 0.0
        best_sig_att = 0.0
        nearby_visible_count = 0
        best_ag_d2 = vr2
        pred_bias = -0.35 if genome.predation_trait >= 0.35 else 0.15
        for nb in neighbors:
            ox, oy, osize = nb[0], nb[1], nb[2]
            ospeed = nb[3] if len(nb) >= 4 else 1.0
            ovx = nb[4] if len(nb) >= 6 else 0.0
            ovy = nb[5] if len(nb) >= 6 else 0.0
            osig = nb[6] if len(nb) >= 7 else None
            osignal = nb[7] if len(nb) >= 8 else 0.0
            osig_q = nb[8] if len(nb) >= 9 else 0.0
            dx = ox - body.x
            dy = oy - body.y
            d2 = dx * dx + dy * dy
            # Omnidirectional meaning-agnostic physical signal perception (occluded by obstacles)
            if osignal > 0.05 and 1e-9 < d2 <= vr2:
                sig_dist = math.sqrt(d2)
                att = osignal / (1.0 + 0.15 * sig_dist)
                if att > best_sig_att and env.has_line_of_sight(body.x, body.y, ox, oy):
                    best_sig_att = att
                    rem_sig_int = min(1.0, att)
                    sux, suy = dx / sig_dist, dy / sig_dist
                    rem_sig_lat = -sux * sin_h + suy * cos_h
                    rem_sig_q = max(-1.0, min(1.0, osig_q))
            # Motion-, signal-, and cover-coupled detectability:
            # moving or loudly signaling targets stand out; obstacle cover hides them.
            cover_scale = 1.0
            if env.obstacles:
                _, _, nb_obs_prox = env.nearest_obstacle_at(ox, oy)
                cover_scale = 1.0 - 0.35 * min(1.0, nb_obs_prox)
            vis_scale = (
                0.50
                + 0.35 * min(1.0, max(0.0, ospeed) / 0.8)
                + 0.25 * min(1.0, max(0.0, osignal))
            ) * cover_scale
            ag_vr = eff_vision_range * vis_scale
            if 1e-9 < d2 <= ag_vr * ag_vr:
                dist = math.sqrt(d2)
                ux, uy = dx / dist, dy / dist
                fwd = ux * cos_h + uy * sin_h
                in_crowd_or_fov = d2 <= 36.0 or fwd > agent_fwd_min
                if in_crowd_or_fov and env.has_line_of_sight(body.x, body.y, ox, oy):
                    nearby_visible_count += 1
                    if d2 < best_ag_d2 and fwd > agent_fwd_min:
                        best_ag_d2 = d2
                        prox = max(0.0, 1.0 - dist / ag_vr)
                        lat = -ux * sin_h + uy * cos_h  # +1 left, -1 right
                        valence = max(-1.0, min(1.0, (osize - self_size) * 0.6 + pred_bias))
                        # Threat (>0) on left (+lat) -> +val (steer right/away)
                        # Prey (<0) on left (+lat) -> -val (steer left/toward)
                        rem_threat = prox * lat * valence
                        # Relative closing speed (+ approaching self, - receding)
                        closing = -((ovx - self_vx) * ux + (ovy - self_vy) * uy)
                        rem_closing = max(-1.0, min(1.0, closing / 1.5)) * prox
                        # External morphological similarity (observable body traits only)
                        if osig is not None and len(osig) == len(self_sig):
                            mean_diff = sum(abs(a - b) for a, b in zip(self_sig, osig)) / len(self_sig)
                            sim = max(-1.0, min(1.0, 1.0 - 2.0 * (mean_diff / 0.5)))
                            rem_sim = sim * prox
                        else:
                            rem_sim = 0.0
        local_crowd_density = min(1.0, nearby_visible_count / 6.0)

        # 4: Remote obstacle ahead with signed left/right lateral direction
        rem_obs = 0.0
        best_obs_mag = 0.0
        for obs in env.obstacles:
            dx = obs.x - body.x
            dy = obs.y - body.y
            d2 = dx * dx + dy * dy
            if 1e-9 < d2 < vr2:
                dist = math.sqrt(d2)
                ux, uy = dx / dist, dy / dist
                fwd = ux * cos_h + uy * sin_h
                if fwd > 0.40:
                    prox = max(0.0, 1.0 - (dist - obs.radius) / eff_vision_range)
                    mag = fwd * prox * genome.contact_sensitivity
                    if mag > best_obs_mag:
                        best_obs_mag = mag
                        obs_lat = -ux * sin_h + uy * cos_h
                        rem_obs = mag * _signed_lateral_factor(obs_lat)

        # 5-7: Minimal proprioception (joint flexion, effective locomotion speed/traction, appendage fatigue)
        max_angle = math.pi / 3.0
        mean_angle = (sum(body.joint_angles) / max(1, len(body.joint_angles))) if body.joint_angles else 0.0
        mean_bend_norm = max(-1.0, min(1.0, mean_angle / max_angle))
        speed_norm = max(0.0, min(1.0, body.last_speed / 2.5))
        app_fatigue = max(0.0, min(1.0, body.app_fatigue))

        # 8-10 (append as ch 17-19): Separate Type A / Type B odor channels when reversible cues are active
        chem_b_intensity = 0.0
        chem_b_lateral = 0.0
        chem_b_forward = 0.0
        if env.config.reversible_food_cues:
            head_chem_scale = 0.90 + 0.50 * head_spec
            chem_scale = genome.chemotaxis_sensitivity * head_chem_scale
            adx, ady, aint = env.chemical_gradient_at(body.x, body.y, cue_type=0)
            base[0] = aint * chem_scale
            base[1] = (-adx * sin_h + ady * cos_h) * aint * chem_scale
            base[2] = (adx * cos_h + ady * sin_h) * aint * chem_scale
            bdx, bdy, bint = env.chemical_gradient_at(body.x, body.y, cue_type=1)
            chem_b_intensity = bint * chem_scale
            chem_b_lateral = (-bdx * sin_h + bdy * cos_h) * bint * chem_scale
            chem_b_forward = (bdx * cos_h + bdy * sin_h) * bint * chem_scale

        return base + [
            rem_nut_fwd,
            rem_nut_lat,
            rem_threat,
            rem_obs,
            mean_bend_norm,
            speed_norm,
            app_fatigue,
            rem_nut_cue,
            chem_b_intensity,
            chem_b_lateral,
            chem_b_forward,
            rem_closing,
            local_crowd_density,
            rem_sim,
            rem_sig_int,
            rem_sig_lat,
            rem_sig_q,
            math.sin(2.0 * math.pi * sim_step / 720.0),
            math.sin(2.0 * math.pi * sim_step / 180.0),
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
