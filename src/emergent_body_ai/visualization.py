"""Lightweight SVG and JSON visualization for 2D evolutionary simulations."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Sequence


@dataclass(frozen=True)
class StepSnapshot:
    """Per-step population and physiological summary."""

    step: int
    population: int
    total_births: int
    max_generation: int
    mean_energy: float
    mean_temperature: float
    mean_drive: float
    nutrient_count: int

    def to_dict(self) -> dict[str, float | int]:
        return asdict(self)


@dataclass(frozen=True)
class AgentTracePoint:
    """Single agent state sample in 2D space at a given step."""

    step: int
    agent_id: int
    generation: int
    x: float
    y: float
    energy: float
    temperature: float

    def to_dict(self) -> dict[str, float | int]:
        return asdict(self)


def _temp_to_hex(temp: float) -> str:
    """Map normalized temperature [0, 1] to a subtle blue-neutral-red tint."""
    t = min(1.0, max(0.0, temp))
    if t < 0.5:
        ratio = t / 0.5
        r = int(220 + 35 * ratio)
        g = int(235 + 20 * ratio)
        b = 255
    else:
        ratio = (t - 0.5) / 0.5
        r = 255
        g = int(255 - 25 * ratio)
        b = int(255 - 40 * ratio)
    return f"#{r:02x}{g:02x}{b:02x}"


def _polyline_points(
    xs: Sequence[float],
    ys: Sequence[float],
    x0: float,
    y0: float,
    w: float,
    h: float,
    max_y: float,
) -> str:
    if not xs:
        return ""
    n = max(1, len(xs) - 1)
    safe_max_y = max(1e-9, max_y)
    pts: list[str] = []
    for idx, val in enumerate(ys):
        px = x0 + (idx / n) * w
        py = y0 + h - (min(max(0.0, val), safe_max_y) / safe_max_y) * h
        pts.append(f"{px:.1f},{py:.1f}")
    return " ".join(pts)


def render_simulation_svg(
    snapshots: Sequence[StepSnapshot],
    traces: Sequence[AgentTracePoint],
    nutrients: Sequence[tuple[float, float]],
    width: float = 20.0,
    height: float = 20.0,
    base_temp: float = 0.5,
    temp_gradient_x: float = 0.015,
) -> str:
    """Render 2D spatial trajectories and time-series metrics as a standalone SVG."""
    svg_w, svg_h = 960, 460
    arena_x, arena_y, arena_size = 24.0, 56.0, 380.0
    chart_x, chart_w = 440.0, 496.0
    chart1_y, chart_h = 56.0, 170.0
    chart2_y = 266.0

    lines: list[str] = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{svg_w}" height="{svg_h}" viewBox="0 0 {svg_w} {svg_h}">',
        '<rect width="100%" height="100%" fill="#ffffff"/>',
    ]

    last = snapshots[-1] if snapshots else None
    summary = (
        f"Phase 0 Simulation | steps={len(snapshots)} "
        f"pop={last.population if last else 0} "
        f"births={last.total_births if last else 0} "
        f"max_gen={last.max_generation if last else 0} "
        f"mean_drive={last.mean_drive if last else 0.0:.4f}"
    )
    lines.append(
        f'<text x="24" y="32" font-family="monospace" font-size="14" font-weight="bold" fill="#1e293b">{summary}</text>'
    )

    # Thermal gradient backdrop in 2D arena
    bands = 20
    band_w = arena_size / bands
    for i in range(bands):
        wx = (i + 0.5) * (width / bands)
        temp = base_temp + (wx - width / 2.0) * temp_gradient_x
        color = _temp_to_hex(temp)
        bx = arena_x + i * band_w
        lines.append(
            f'<rect x="{bx:.1f}" y="{arena_y:.1f}" width="{band_w + 0.5:.1f}" height="{arena_size:.1f}" fill="{color}"/>'
        )
    lines.append(
        f'<rect x="{arena_x:.1f}" y="{arena_y:.1f}" width="{arena_size:.1f}" height="{arena_size:.1f}" fill="none" stroke="#64748b" stroke-width="1.5"/>'
    )

    # Group traces by agent_id
    by_agent: dict[int, list[AgentTracePoint]] = {}
    for pt in traces:
        by_agent.setdefault(pt.agent_id, []).append(pt)

    palette = ["#2563eb", "#7c3aed", "#db2777", "#ea580c", "#0891b2"]
    for agent_id, pts in by_agent.items():
        if len(pts) < 2:
            continue
        col = palette[pts[-1].generation % len(palette)]
        poly = " ".join(
            f"{arena_x + (p.x / max(1e-9, width)) * arena_size:.1f},{arena_y + arena_size - (p.y / max(1e-9, height)) * arena_size:.1f}"
            for p in pts
        )
        lines.append(
            f'<polyline fill="none" stroke="{col}" stroke-opacity="0.35" stroke-width="1.2" points="{poly}"/>'
        )

    # Nutrient patches
    for nx, ny in nutrients:
        px = arena_x + (nx / max(1e-9, width)) * arena_size
        py = arena_y + arena_size - (ny / max(1e-9, height)) * arena_size
        lines.append(
            f'<circle cx="{px:.1f}" cy="{py:.1f}" r="5.5" fill="#16a34a" fill-opacity="0.75" stroke="#14532d" stroke-width="1"/>'
        )

    # Final step agents
    if traces:
        max_step = max(p.step for p in traces)
        for p in traces:
            if p.step != max_step:
                continue
            px = arena_x + (p.x / max(1e-9, width)) * arena_size
            py = arena_y + arena_size - (p.y / max(1e-9, height)) * arena_size
            col = palette[p.generation % len(palette)]
            lines.append(
                f'<circle cx="{px:.1f}" cy="{py:.1f}" r="3.5" fill="{col}" stroke="#ffffff" stroke-width="0.8"/>'
            )

    # Time-series Chart 1: Population & Max Generation
    lines.append(
        f'<rect x="{chart_x:.1f}" y="{chart1_y:.1f}" width="{chart_w:.1f}" height="{chart_h:.1f}" fill="#f8fafc" stroke="#cbd5e1"/>'
    )
    lines.append(
        f'<text x="{chart_x + 8:.1f}" y="{chart1_y + 16:.1f}" font-family="monospace" font-size="11" fill="#334155">Population (blue) &amp; Max Generation (purple)</text>'
    )
    if snapshots:
        steps_seq = [float(s.step) for s in snapshots]
        pop_seq = [float(s.population) for s in snapshots]
        gen_seq = [float(s.max_generation) for s in snapshots]
        max_pop = max(1.0, max(pop_seq))
        max_gen = max(1.0, max(gen_seq))
        lines.append(
            f'<polyline fill="none" stroke="#2563eb" stroke-width="2" points="{_polyline_points(steps_seq, pop_seq, chart_x, chart1_y, chart_w, chart_h, max_pop)}"/>'
        )
        lines.append(
            f'<polyline fill="none" stroke="#7c3aed" stroke-width="2" points="{_polyline_points(steps_seq, gen_seq, chart_x, chart1_y, chart_w, chart_h, max_gen)}"/>'
        )

    # Time-series Chart 2: Mean Energy & Mean Homeostatic Drive
    lines.append(
        f'<rect x="{chart_x:.1f}" y="{chart2_y:.1f}" width="{chart_w:.1f}" height="{chart_h:.1f}" fill="#f8fafc" stroke="#cbd5e1"/>'
    )
    lines.append(
        f'<text x="{chart_x + 8:.1f}" y="{chart2_y + 16:.1f}" font-family="monospace" font-size="11" fill="#334155">Mean Energy (green) &amp; Homeostatic Drive (red)</text>'
    )
    if snapshots:
        steps_seq = [float(s.step) for s in snapshots]
        energy_seq = [float(s.mean_energy) for s in snapshots]
        drive_seq = [float(s.mean_drive) for s in snapshots]
        lines.append(
            f'<polyline fill="none" stroke="#16a34a" stroke-width="2" points="{_polyline_points(steps_seq, energy_seq, chart_x, chart2_y, chart_w, chart_h, 1.0)}"/>'
        )
        max_drive = max(0.5, max(drive_seq))
        lines.append(
            f'<polyline fill="none" stroke="#dc2626" stroke-width="2" points="{_polyline_points(steps_seq, drive_seq, chart_x, chart2_y, chart_w, chart_h, max_drive)}"/>'
        )

    lines.append("</svg>")
    return "\n".join(lines)
