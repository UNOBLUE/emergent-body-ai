"""Lightweight 2D continuous environment with nutrients and thermal gradients."""

from __future__ import annotations

import math
import random
from dataclasses import dataclass, field, replace


@dataclass
class NutrientSource:
    """A localized nutrient patch in 2D space."""

    x: float
    y: float
    amount: float = 0.35
    radius: float = 1.2
    cue_type: int = 0  # 0 = Type A, 1 = Type B (used when reversible_food_cues is enabled)


@dataclass
class Obstacle:
    """A physical obstacle (rock/reef/barrier) in 2D space."""

    x: float
    y: float
    radius: float = 1.1


@dataclass(frozen=True)
class SensoryReading:
    """Local environmental sensory inputs perceived at an organism's position."""

    chemical_dx: float
    chemical_dy: float
    chemical_intensity: float
    ambient_temperature: float
    temp_gradient_x: float
    temp_gradient_y: float


@dataclass(frozen=True)
class EnvironmentConfig:
    """Configuration for the 2D continuous simulation arena."""

    width: float = 20.0
    height: float = 20.0
    base_temp: float = 0.5
    temp_gradient_x: float = 0.015
    max_nutrients: int = 8
    nutrient_energy: float = 0.35
    biome: str = "ocean"
    viscosity: float = 0.85
    ground_friction: float = 0.0
    gravity: float = 0.0
    desiccation_hazard: float = 0.0
    obstacle_count: int = 0
    spatial_biomes: bool = False
    patchy_nutrients: bool = False
    patch_radius: float = 5.5
    nutrient_regen_rate: float = 1.0  # Fraction of max_nutrients spawned per call (1.0 = full refill)
    dynamic_hazards: bool = False
    reversible_food_cues: bool = False
    continuous_spatial_food_cues: bool = False
    current_strength: float = 0.0


@dataclass
class Environment2D:
    """2D continuous space with nutrient patches, obstacles, and spatial temperature gradient."""

    config: EnvironmentConfig = field(default_factory=EnvironmentConfig)
    nutrients: list[NutrientSource] = field(default_factory=list)
    obstacles: list[Obstacle] = field(default_factory=list)
    patch_centers: dict[str, list[tuple[float, float]]] = field(default_factory=dict)
    food_value_polarity: int = 1  # +1: cue 0 rewarding, -1: cue 1 rewarding
    food_season_phase: float = 0.0  # Continuous traveling bloom wave phase in [0, 2*pi)
    good_foraged_count: int = 0
    bad_foraged_count: int = 0

    def _zone_bounds(self, target: int) -> dict[str, tuple[float, float, int]]:
        w = self.config.width
        if not self.config.spatial_biomes:
            return {"global": (1.0, max(1.5, w - 1.0), target)}
        marine_cap = max(1, int(round(target * 0.45)))
        shallows_cap = max(1, int(round(target * 0.25)))
        terrestrial_cap = max(1, target - marine_cap - shallows_cap)
        return {
            "marine": (1.0, max(1.5, 0.42 * w - 0.2), marine_cap),
            "shallows": (0.42 * w + 0.2, max(0.42 * w + 0.5, 0.68 * w - 0.2), shallows_cap),
            "terrestrial": (0.68 * w + 0.2, max(0.68 * w + 0.5, w - 1.0), terrestrial_cap),
        }

    def _patch_keys_for_zone(self, z_name: str) -> list[str]:
        if self.config.reversible_food_cues:
            return [f"{z_name}_0", f"{z_name}_1"]
        return [z_name]

    def _sample_separated_center(
        self,
        rng: random.Random,
        band_low: float,
        band_high: float,
        y_low: float,
        y_high: float,
        avoid_centers: list[tuple[float, float]],
        min_dist: float = 6.5,
    ) -> tuple[float, float]:
        best_pt = (rng.uniform(band_low, band_high), rng.uniform(y_low, y_high))
        if not avoid_centers:
            return best_pt
        min_d2 = min_dist * min_dist
        best_d2 = -1.0
        for _ in range(8):
            cand = (rng.uniform(band_low, band_high), rng.uniform(y_low, y_high))
            nearest_d2 = min((cand[0] - ax) ** 2 + (cand[1] - ay) ** 2 for ax, ay in avoid_centers)
            if nearest_d2 >= min_d2:
                return cand
            if nearest_d2 > best_d2:
                best_d2 = nearest_d2
                best_pt = cand
        return best_pt

    def _ensure_patch_centers(
        self,
        rng: random.Random,
        zone_bounds: dict[str, tuple[float, float, int]],
    ) -> None:
        h = self.config.height
        y_low = min(2.0, h * 0.25)
        y_high = max(y_low + 0.5, h - 2.0)
        for z_name, (x_low, x_high, _) in zone_bounds.items():
            for pkey in self._patch_keys_for_zone(z_name):
                if pkey in self.patch_centers and self.patch_centers[pkey]:
                    continue
                avoid: list[tuple[float, float]] = []
                if self.config.reversible_food_cues and pkey.endswith("_1"):
                    avoid = list(self.patch_centers.get(f"{z_name}_0", []))
                num_centers = 3 if z_name == "global" else 2
                centers: list[tuple[float, float]] = []
                span_x = max(0.5, x_high - x_low)
                for idx in range(num_centers):
                    # Spread initial centers across the zone and separate Type A / B stands
                    band_low = x_low + span_x * (idx / num_centers)
                    band_high = x_low + span_x * ((idx + 1) / num_centers)
                    centers.append(
                        self._sample_separated_center(rng, band_low, band_high, y_low, y_high, avoid)
                    )
                self.patch_centers[pkey] = centers

    def relocate_nutrient_patches(self, rng: random.Random, fraction: float = 0.5) -> None:
        """Shift a fraction of nutrient patch centers within their respective zone bounds."""
        zone_bounds = self._zone_bounds(self.config.max_nutrients)
        self._ensure_patch_centers(rng, zone_bounds)
        h = self.config.height
        y_low = min(2.0, h * 0.25)
        y_high = max(y_low + 0.5, h - 2.0)
        frac = min(1.0, max(0.0, fraction))
        if frac <= 0.0:
            return
        for z_name, (x_low, x_high, _) in zone_bounds.items():
            for pkey in self._patch_keys_for_zone(z_name):
                centers = self.patch_centers.get(pkey, [])
                if not centers:
                    continue
                avoid: list[tuple[float, float]] = []
                if self.config.reversible_food_cues:
                    cue = 1 if pkey.endswith("_1") else 0
                    avoid = list(self.patch_centers.get(f"{z_name}_{1 - cue}", []))
                num_move = max(1, int(round(len(centers) * frac)))
                for idx in rng.sample(range(len(centers)), min(num_move, len(centers))):
                    centers[idx] = self._sample_separated_center(rng, x_low, x_high, y_low, y_high, avoid)

    def _sample_nutrient_pos(
        self,
        rng: random.Random,
        z_name: str,
        x_low: float,
        x_high: float,
        cue_type: int = 0,
    ) -> tuple[float, float]:
        h = self.config.height
        y_min = 1.0
        y_max = max(1.5, h - 1.0)
        if not self.config.patchy_nutrients:
            return rng.uniform(x_low, x_high), rng.uniform(y_min, y_max)
        pkey = f"{z_name}_{cue_type}" if self.config.reversible_food_cues else z_name
        centers = self.patch_centers.get(pkey)
        if not centers or rng.random() >= 0.90:
            return rng.uniform(x_low, x_high), rng.uniform(y_min, y_max)
        cx, cy = rng.choice(centers)
        sigma = max(0.5, self.config.patch_radius * 0.5)
        nx = min(x_high, max(x_low, cx + rng.gauss(0.0, sigma)))
        ny = min(y_max, max(y_min, cy + rng.gauss(0.0, sigma)))
        return nx, ny

    def _zone_nutrient_amount(self, z_name: str) -> float:
        """Return zone-scaled nutrient energy (higher payoff in riskier shallows/terrestrial zones)."""
        base = self.config.nutrient_energy
        if not self.config.spatial_biomes:
            return base
        if z_name == "shallows":
            return round(base * 1.15, 4)
        if z_name == "terrestrial":
            return round(base * 1.35, 4)
        return base

    def spawn_nutrients(
        self,
        rng: random.Random,
        count: int | None = None,
        max_spawn: int | None = None,
    ) -> None:
        """Populate nutrient patches up to max_nutrients with optional patchy clustering and finite regen."""
        target = self.config.max_nutrients if count is None else count
        if max_spawn is not None:
            budget = max(0, max_spawn)
        elif self.config.nutrient_regen_rate < 1.0:
            budget = max(1, int(round(target * max(0.0, self.config.nutrient_regen_rate))))
        else:
            budget = target

        if budget == 0 or len(self.nutrients) >= target:
            return

        zone_bounds = self._zone_bounds(target)
        if self.config.patchy_nutrients:
            self._ensure_patch_centers(rng, zone_bounds)

        spawned = 0
        if not self.config.spatial_biomes:
            x_low, x_high, _ = zone_bounds["global"]
            while len(self.nutrients) < target and spawned < budget:
                ct = rng.randint(0, 1) if self.config.reversible_food_cues else 0
                nx, ny = self._sample_nutrient_pos(rng, "global", x_low, x_high, cue_type=ct)
                self.nutrients.append(
                    NutrientSource(
                        x=nx,
                        y=ny,
                        amount=self.config.nutrient_energy,
                        cue_type=ct,
                    )
                )
                spawned += 1
            return

        counts = {"marine": 0, "shallows": 0, "terrestrial": 0}
        for n in self.nutrients:
            z = self.zone_at(n.x, n.y)
            if z in counts:
                counts[z] += 1

        zone_order = ("marine", "shallows", "terrestrial")
        if budget >= target:
            # Full-refill mode: fill each zone up to its carrying quota in zone order
            for z_name in zone_order:
                x_low, x_high, z_cap = zone_bounds[z_name]
                z_amount = self._zone_nutrient_amount(z_name)
                while counts[z_name] < z_cap and len(self.nutrients) < target and spawned < budget:
                    ct = rng.randint(0, 1) if self.config.reversible_food_cues else 0
                    nx, ny = self._sample_nutrient_pos(rng, z_name, x_low, x_high, cue_type=ct)
                    self.nutrients.append(
                        NutrientSource(
                            x=nx,
                            y=ny,
                            amount=z_amount,
                            cue_type=ct,
                        )
                    )
                    counts[z_name] += 1
                    spawned += 1
            return

        while len(self.nutrients) < target and spawned < budget:
            progressed = False
            for z_name in zone_order:
                if len(self.nutrients) >= target or spawned >= budget:
                    break
                x_low, x_high, z_cap = zone_bounds[z_name]
                if counts[z_name] < z_cap:
                    ct = rng.randint(0, 1) if self.config.reversible_food_cues else 0
                    nx, ny = self._sample_nutrient_pos(rng, z_name, x_low, x_high, cue_type=ct)
                    self.nutrients.append(
                        NutrientSource(
                            x=nx,
                            y=ny,
                            amount=self._zone_nutrient_amount(z_name),
                            cue_type=ct,
                        )
                    )
                    counts[z_name] += 1
                    spawned += 1
                    progressed = True
            if not progressed:
                break

    def clamp_position(self, x: float, y: float) -> tuple[float, float]:
        """Keep coordinates inside arena bounds."""
        cx = min(max(0.0, x), self.config.width)
        cy = min(max(0.0, y), self.config.height)
        return cx, cy

    def resolve_wall_collision(
        self,
        x: float,
        y: float,
        heading: float,
        margin: float = 0.0,
    ) -> tuple[float, float, float, float]:
        """Reflect position and heading cleanly when hitting arena walls.

        Returns (new_x, new_y, new_heading, wall_impact).
        """
        m = max(0.0, min(margin, self.config.width * 0.25, self.config.height * 0.25))
        low_x, high_x = m, self.config.width - m
        low_y, high_y = m, self.config.height - m

        nx, ny = x, y
        vx = math.cos(heading)
        vy = math.sin(heading)
        hit = False
        overshoot = 0.0

        if nx < low_x:
            overshoot = max(overshoot, low_x - nx)
            nx = min(high_x, 2.0 * low_x - nx)
            if vx < 0.0:
                vx = -vx
            hit = True
        elif nx > high_x:
            overshoot = max(overshoot, nx - high_x)
            nx = max(low_x, 2.0 * high_x - nx)
            if vx > 0.0:
                vx = -vx
            hit = True

        if ny < low_y:
            overshoot = max(overshoot, low_y - ny)
            ny = min(high_y, 2.0 * low_y - ny)
            if vy < 0.0:
                vy = -vy
            hit = True
        elif ny > high_y:
            overshoot = max(overshoot, ny - high_y)
            ny = max(low_y, 2.0 * high_y - ny)
            if vy > 0.0:
                vy = -vy
            hit = True

        if not hit:
            return nx, ny, heading, 0.0

        new_heading = math.atan2(vy, vx) % (2.0 * math.pi)
        wall_impact = min(1.0, max(0.1, overshoot))
        return nx, ny, new_heading, wall_impact

    def zone_at(self, x: float, y: float) -> str:
        """Return ecological zone ('marine', 'shallows', 'terrestrial') at (x, y)."""
        if not self.config.spatial_biomes:
            return self.config.biome
        ratio = x / max(1e-6, self.config.width)
        if ratio < 0.42:
            return "marine"
        if ratio < 0.68:
            return "shallows"
        return "terrestrial"

    def local_physics_at(self, x: float, y: float) -> tuple[float, float, float, float]:
        """Return (viscosity, ground_friction, gravity, desiccation_hazard) at (x, y)."""
        if not self.config.spatial_biomes:
            return (
                self.config.viscosity,
                self.config.ground_friction,
                self.config.gravity,
                self.config.desiccation_hazard,
            )
        zone = self.zone_at(x, y)
        if zone == "marine":
            return (max(0.70, self.config.viscosity), 0.02, 0.05, 0.0)
        if zone == "shallows":
            return (0.50, 0.38, 0.35, max(0.0012, self.config.desiccation_hazard * 0.6))
        # terrestrial
        return (0.20, 0.72, 0.80, max(0.0035, self.config.desiccation_hazard * 1.5))

    def temperature_at(self, x: float, y: float, seasonal_offset: float = 0.0) -> float:
        """Return ambient temperature at (x, y) centered around base_temp plus seasonal shift."""
        mid_x = self.config.width / 2.0
        temp = self.config.base_temp + seasonal_offset + (x - mid_x) * self.config.temp_gradient_x
        return min(1.0, max(0.0, temp))

    def flow_at(self, x: float, y: float, step: int) -> tuple[float, float]:
        """Return smooth drifting fluid current (fx, fy) varying across space and time."""
        strength = self.config.current_strength
        if strength <= 0.0:
            return 0.0, 0.0
        zone = self.zone_at(x, y)
        if zone == "terrestrial":
            return 0.0, 0.0
        zone_scale = 0.4 if zone == "shallows" else 1.0
        w = max(1.0, self.config.width)
        h = max(1.0, self.config.height)
        phase = 2.0 * math.pi * step / 360.0
        fx = strength * zone_scale * math.sin(2.0 * math.pi * (y / h) + phase)
        fy = strength * zone_scale * math.cos(2.0 * math.pi * (x / w) - phase * 0.7)
        return fx, fy

    def temporal_hazard_at(self, x: float, y: float, step: int) -> float:
        """Return time-varying spatial hazard (moving stress plume + tidal rhythm) when enabled."""
        if not self.config.dynamic_hazards:
            return 0.0
        w = max(1.0, self.config.width)
        h = max(1.0, self.config.height)
        # Slowly migrating thermal/desiccation anomaly across the arena
        cx = w * (0.50 + 0.30 * math.sin(2.0 * math.pi * step / 150.0))
        cy = h * (0.50 + 0.30 * math.cos(2.0 * math.pi * step / 110.0))
        dist = math.hypot(x - cx, y - cy)
        plume_radius = 7.5
        plume_hazard = 0.012 * max(0.0, 1.0 - dist / plume_radius)

        # Tidal rhythm modulates shallows/terrestrial exposure over a 60-step cycle
        tide_phase = 0.5 * (1.0 + math.sin(2.0 * math.pi * step / 60.0))
        zone = self.zone_at(x, y)
        tidal_hazard = 0.0
        if zone == "shallows":
            tidal_hazard = 0.0028 * tide_phase
        elif zone == "terrestrial":
            tidal_hazard = 0.0040 * tide_phase
        return plume_hazard + tidal_hazard

    def sense_at(self, x: float, y: float) -> SensoryReading:
        """Sample chemical and thermal sensory inputs at (x, y)."""
        chem_dx, chem_dy, chem_intensity = self.chemical_gradient_at(x, y)
        ambient = self.temperature_at(x, y)
        return SensoryReading(
            chemical_dx=chem_dx,
            chemical_dy=chem_dy,
            chemical_intensity=chem_intensity,
            ambient_temperature=ambient,
            temp_gradient_x=self.config.temp_gradient_x,
            temp_gradient_y=0.0,
        )

    def chemical_gradient_at(
        self,
        x: float,
        y: float,
        cue_type: int | None = None,
    ) -> tuple[float, float, float]:
        """Return unit direction (dx, dy) along summed multi-source chemotaxis field and signal intensity.

        If cue_type is provided (0 or 1), only nutrients matching that cue type contribute.
        """
        if not self.nutrients:
            return 0.0, 0.0, 0.0
        gx = 0.0
        gy = 0.0
        on_source = False
        for n in self.nutrients:
            if cue_type is not None and n.cue_type != cue_type:
                continue
            dx = n.x - x
            dy = n.y - y
            d2 = dx * dx + dy * dy
            if d2 < 1e-12:
                on_source = True
                continue
            dist = math.sqrt(d2)
            weight = (max(0.1, n.amount) / 0.45) / (1.0 + d2 * 0.04)
            gx += weight * (dx / dist)
            gy += weight * (dy / dist)

        mag = math.hypot(gx, gy)
        if mag < 1e-9:
            return (0.0, 0.0, 1.0) if on_source else (0.0, 0.0, 0.0)
        intensity = 1.0 if on_source else min(1.0, mag / (0.8 + mag))
        return gx / mag, gy / mag, intensity

    def flip_food_value_polarity(self) -> int:
        """Invert which nutrient cue type is rewarding (for within-lifetime associative learning)."""
        self.food_value_polarity = -1 if self.food_value_polarity >= 0 else 1
        return self.food_value_polarity

    def advance_food_season(self, delta_phase: float) -> float:
        """Advance continuous seasonal bloom wave phase in [0, 2*pi)."""
        self.food_season_phase = (self.food_season_phase + delta_phase) % (2.0 * math.pi)
        return self.food_season_phase

    def food_cue_affinity_at(self, x: float, y: float) -> float:
        """Return local seasonal preference in [-1, 1] (+1: Type A ripe, -1: Type B ripe)."""
        if not self.config.continuous_spatial_food_cues:
            return 1.0 if self.food_value_polarity >= 0 else -1.0
        w = max(1.0, self.config.width)
        h = max(1.0, self.config.height)
        spatial_phase = 2.0 * math.pi * (0.85 * (x / w) + 0.35 * (y / h))
        return math.sin(self.food_season_phase - spatial_phase)

    def has_line_of_sight(self, x1: float, y1: float, x2: float, y2: float) -> bool:
        """Return True when no physical obstacle occludes the segment from (x1, y1) to (x2, y2)."""
        if not self.obstacles:
            return True
        vx = x2 - x1
        vy = y2 - y1
        seg_len2 = vx * vx + vy * vy
        if seg_len2 < 1e-12:
            return True
        for obs in self.obstacles:
            wx = obs.x - x1
            wy = obs.y - y1
            t = (wx * vx + wy * vy) / seg_len2
            if t <= 0.0 or t >= 1.0:
                continue
            px = x1 + t * vx
            py = y1 + t * vy
            dx = obs.x - px
            dy = obs.y - py
            if dx * dx + dy * dy < obs.radius * obs.radius:
                return False
        return True

    def good_food_ratio(self) -> float:
        """Return fraction of foraged nutrients matching the active rewarding cue (0.5 if none)."""
        total = self.good_foraged_count + self.bad_foraged_count
        if total == 0:
            return 0.5
        return round(self.good_foraged_count / total, 4)

    def forage(self, x: float, y: float, reach: float = 1.2) -> float:
        """Consume any nutrient within reach and return total energy gained."""
        gained = 0.0
        remaining: list[NutrientSource] = []
        rewarding_cue = 0 if self.food_value_polarity >= 0 else 1
        for n in self.nutrients:
            if math.hypot(n.x - x, n.y - y) <= max(reach, n.radius):
                if self.config.reversible_food_cues and self.config.continuous_spatial_food_cues:
                    affinity_a = self.food_cue_affinity_at(n.x, n.y)
                    cue_match = affinity_a if n.cue_type == 0 else -affinity_a
                    if cue_match > 0.05:
                        self.good_foraged_count += 1
                    elif cue_match < -0.05:
                        self.bad_foraged_count += 1
                    if cue_match >= 0.0:
                        gained += n.amount * (0.06 + 1.14 * (cue_match ** 0.75))
                    else:
                        gained += 0.06 * n.amount + (0.06 * n.amount + 0.08) * cue_match
                elif self.config.reversible_food_cues:
                    if n.cue_type != rewarding_cue:
                        self.bad_foraged_count += 1
                        # Non-rewarding cue delivers minimal calories minus mild toxin cost
                        gained += n.amount * 0.10 - 0.12
                    else:
                        self.good_foraged_count += 1
                        gained += n.amount
                else:
                    gained += n.amount
            else:
                remaining.append(n)
        self.nutrients = remaining
        return gained

    def spawn_obstacles(self, rng: random.Random, count: int | None = None) -> None:
        """Adjust physical obstacles to match target count."""
        target = max(0, self.config.obstacle_count if count is None else count)
        if len(self.obstacles) > target:
            self.obstacles = self.obstacles[:target]
            return
        while len(self.obstacles) < target:
            self.obstacles.append(
                Obstacle(
                    x=rng.uniform(2.0, self.config.width - 2.0),
                    y=rng.uniform(2.0, self.config.height - 2.0),
                    radius=rng.uniform(0.85, 1.35),
                )
            )

    def nearest_obstacle_at(self, x: float, y: float) -> tuple[float, float, float]:
        """Return unit direction (dx, dy) toward nearest obstacle and proximity signal."""
        if not self.obstacles:
            return 0.0, 0.0, 0.0
        nearest = min(
            self.obstacles,
            key=lambda o: (o.x - x) * (o.x - x) + (o.y - y) * (o.y - y),
        )
        dx = nearest.x - x
        dy = nearest.y - y
        dist = math.hypot(dx, dy)
        surface_dist = max(0.0, dist - nearest.radius)
        proximity = max(0.0, (2.0 - surface_dist) / 2.0) if surface_dist < 2.0 else 0.0
        if dist < 1e-9:
            return 0.0, 0.0, 1.0
        return dx / dist, dy / dist, proximity

    def _resolve_obstacle_overlap(
        self,
        x: float,
        y: float,
        heading: float | None = None,
        body_radius: float = 0.25,
    ) -> tuple[float, float, float, float]:
        """Push coordinates out of overlapping obstacles and optionally deflect heading."""
        nx, ny = x, y
        impact = 0.0
        vx = math.cos(heading) if heading is not None else 0.0
        vy = math.sin(heading) if heading is not None else 0.0
        deflected = False

        for obs in self.obstacles:
            dx = nx - obs.x
            dy = ny - obs.y
            dist = math.hypot(dx, dy)
            min_dist = obs.radius + body_radius
            if dist < min_dist:
                if dist < 1e-9:
                    unx, uny = 1.0, 0.0
                else:
                    unx, uny = dx / dist, dy / dist
                nx = obs.x + unx * min_dist
                ny = obs.y + uny * min_dist
                impact = max(impact, min(1.0, (min_dist - dist) / max(0.1, min_dist)))
                if heading is not None:
                    dot = vx * unx + vy * uny
                    if dot < 0.0:
                        vx -= 1.6 * dot * unx
                        vy -= 1.6 * dot * uny
                        deflected = True

        cx, cy = self.clamp_position(nx, ny)
        if heading is None:
            return cx, cy, 0.0, impact
        new_heading = math.atan2(vy, vx) % (2.0 * math.pi) if (deflected and math.hypot(vx, vy) > 1e-9) else heading
        return cx, cy, new_heading, impact

    def resolve_obstacle_collision(
        self,
        x: float,
        y: float,
        body_radius: float = 0.25,
    ) -> tuple[float, float, float]:
        """Push coordinates out of any overlapping obstacle and return (nx, ny, impact)."""
        cx, cy, _, impact = self._resolve_obstacle_overlap(x, y, heading=None, body_radius=body_radius)
        return cx, cy, impact

    def resolve_obstacle_collision_with_heading(
        self,
        x: float,
        y: float,
        heading: float,
        body_radius: float = 0.25,
    ) -> tuple[float, float, float, float]:
        """Push out of overlapping obstacles, deflect heading away, and return (nx, ny, new_heading, impact)."""
        return self._resolve_obstacle_overlap(x, y, heading=heading, body_radius=body_radius)

    def shift_environment(
        self,
        rng: random.Random,
        new_temp_gradient_x: float | None = None,
        relocate_fraction: float = 0.6,
    ) -> None:
        """Dynamically shift nutrient patches and optional thermal gradient."""
        if new_temp_gradient_x is not None:
            self.config = replace(self.config, temp_gradient_x=new_temp_gradient_x)
        if self.config.patchy_nutrients:
            self.relocate_nutrient_patches(rng, fraction=relocate_fraction)
        if not self.nutrients:
            return
        num_shift = max(1, int(len(self.nutrients) * min(1.0, max(0.0, relocate_fraction))))
        for idx in range(num_shift):
            self.nutrients[idx] = NutrientSource(
                x=rng.uniform(1.0, self.config.width - 1.0),
                y=rng.uniform(1.0, self.config.height - 1.0),
                amount=self.config.nutrient_energy,
                radius=self.nutrients[idx].radius,
            )

    def set_biome(self, biome: str) -> None:
        """Transition environment physics and desiccation stress (ocean -> shallow -> land)."""
        presets = {
            "ocean": (0.85, 0.0, 0.0, 0.0),
            "shallow": (0.55, 0.35, 0.3, 0.0025),
            "land": (0.25, 0.75, 0.7, 0.006),
        }
        visc, friction, grav, hazard = presets.get(biome, presets["ocean"])
        self.config = replace(
            self.config,
            biome=biome,
            viscosity=visc,
            ground_friction=friction,
            gravity=grav,
            desiccation_hazard=hazard,
        )
