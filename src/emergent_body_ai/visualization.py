"""Lightweight SVG and JSON visualization for 2D evolutionary simulations."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from pathlib import Path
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


@dataclass(frozen=True)
class FrameOrganism:
    """Per-frame organism body segments and traits for animated GIF rendering."""

    segments: list[tuple[float, float]]
    generation: int
    appendage_type: str
    predation_trait: float
    energy: float


@dataclass(frozen=True)
class FrameSnapshot:
    """Complete spatial frame at one simulation step for animation rendering."""

    step: int
    population: int
    total_births: int
    max_generation: int
    mean_energy: float
    nutrients: list[tuple[float, float]]
    organisms: list[FrameOrganism]
    predation_events: int = 0
    obstacles: list[tuple[float, float, float]] = field(default_factory=list)


def _temp_to_rgb(temp: float) -> tuple[int, int, int]:
    t = min(1.0, max(0.0, temp))
    if t < 0.5:
        ratio = t / 0.5
        return (int(220 + 35 * ratio), int(235 + 20 * ratio), 255)
    ratio = (t - 0.5) / 0.5
    return (255, int(255 - 25 * ratio), int(255 - 40 * ratio))


def render_evolution_gif(
    frames: Sequence[FrameSnapshot],
    out_path: Path,
    width: float = 20.0,
    height: float = 20.0,
    base_temp: float = 0.5,
    temp_gradient_x: float = 0.015,
    active_event: str = "none",
    duration_ms: int = 90,
) -> Path:
    """Render segmented organisms moving and foraging in 2D space as an animated GIF."""
    from PIL import Image, ImageDraw

    img_w, img_h = 480, 544
    pad_x, pad_top, arena_px = 20, 52, 440
    out_path.parent.mkdir(parents=True, exist_ok=True)

    if not frames:
        img = Image.new("RGB", (img_w, img_h), (255, 255, 255))
        img.save(out_path, format="GIF")
        return out_path

    # Pre-render static thermal gradient background
    bg = Image.new("RGB", (img_w, img_h), (255, 255, 255))
    bg_draw = ImageDraw.Draw(bg)
    bands = 22
    band_w = arena_px / bands
    for i in range(bands):
        wx = (i + 0.5) * (width / bands)
        temp = base_temp + (wx - width / 2.0) * temp_gradient_x
        col = _temp_to_rgb(temp)
        x0 = int(pad_x + i * band_w)
        x1 = int(pad_x + (i + 1) * band_w) + 1
        bg_draw.rectangle([x0, pad_top, x1, pad_top + arena_px], fill=col)
    bg_draw.rectangle([pad_x, pad_top, pad_x + arena_px, pad_top + arena_px], outline=(100, 116, 139), width=2)

    palette = [
        (37, 99, 235),
        (124, 58, 237),
        (219, 39, 119),
        (8, 145, 178),
        (234, 88, 12),
    ]

    rendered_frames: list[Image.Image] = []
    for frame in frames:
        im = bg.copy()
        draw = ImageDraw.Draw(im)

        header = (
            f"Step {frame.step} | Pop {frame.population} | Births {frame.total_births} "
            f"| Gen {frame.max_generation} | Pred {frame.predation_events} | {active_event}"
        )
        draw.text((20, 18), header, fill=(30, 41, 59))
        draw.text(
            (20, pad_top + arena_px + 12),
            "Blue/Purple: Forager | Red: Predator | Green: Nutrient | Gray: Obstacle",
            fill=(71, 85, 105),
        )

        for ox, oy, orad in frame.obstacles:
            px = pad_x + (ox / max(1e-9, width)) * arena_px
            py = pad_top + arena_px - (oy / max(1e-9, height)) * arena_px
            rpx = max(4.0, (orad / max(1e-9, width)) * arena_px)
            draw.ellipse([px - rpx, py - rpx, px + rpx, py + rpx], fill=(148, 163, 184), outline=(71, 85, 105), width=2)

        for nx, ny in frame.nutrients:
            px = pad_x + (nx / max(1e-9, width)) * arena_px
            py = pad_top + arena_px - (ny / max(1e-9, height)) * arena_px
            draw.ellipse([px - 5, py - 5, px + 5, py + 5], fill=(22, 163, 74), outline=(20, 83, 45))

        for org in frame.organisms:
            if not org.segments:
                continue
            pts = [
                (
                    pad_x + (sx / max(1e-9, width)) * arena_px,
                    pad_top + arena_px - (sy / max(1e-9, height)) * arena_px,
                )
                for sx, sy in org.segments
            ]
            col = (220, 38, 38) if org.predation_trait >= 0.35 else palette[org.generation % len(palette)]
            if len(pts) >= 2:
                draw.line(pts, fill=col, width=3)
            hx, hy = pts[0]
            r = 4 if org.appendage_type != "none" else 3
            draw.ellipse([hx - r, hy - r, hx + r, hy + r], fill=col, outline=(255, 255, 255))

        rendered_frames.append(im.convert("P", palette=Image.ADAPTIVE))

    rendered_frames[0].save(
        out_path,
        format="GIF",
        save_all=True,
        append_images=rendered_frames[1:],
        duration=duration_ms,
        loop=0,
        optimize=True,
    )
    return out_path


def render_history_trend_png(
    history: Sequence[dict[str, object]],
    out_path: Path,
) -> Path:
    """Render multi-day evolutionary trends (neurons, segments, diversity, unseen survival) as PNG."""
    from PIL import Image, ImageDraw

    w, h = 680, 320
    out_path.parent.mkdir(parents=True, exist_ok=True)
    im = Image.new("RGB", (w, h), (255, 255, 255))
    draw = ImageDraw.Draw(im)

    draw.text((20, 12), "Long-Term Evolution Trend (Day 1 -> Latest)", fill=(30, 41, 59))

    panels = [
        (20, 40, 310, 250, "Morphology & Brain: Neurons (blue) / Segments (green)"),
        (350, 40, 310, 250, "Adaptation: MAP-Elites (purple) / Unseen Surv (orange)"),
    ]
    for px, py, pw, ph, title in panels:
        draw.rectangle([px, py, px + pw, py + ph], fill=(248, 250, 252), outline=(203, 213, 225))
        draw.text((px + 8, py + 8), title, fill=(51, 65, 85))

    if history:
        n = len(history)
        neurons = [float(item.get("mean_neurons", 6.0)) for item in history]  # type: ignore[arg-type]
        segments = [float(item.get("mean_segments", 4.0)) for item in history]  # type: ignore[arg-type]
        covs = [float(item.get("map_elites_coverage", 0.0)) for item in history]  # type: ignore[arg-type]
        unseens = [float(item.get("unseen_survival_rate", 0.0)) for item in history]  # type: ignore[arg-type]

        def draw_series(vals: list[float], x0: int, y0: int, pw: int, ph: int, vmax: float, col: tuple[int, int, int]) -> None:
            pts: list[tuple[float, float]] = []
            for idx, v in enumerate(vals):
                rx = x0 + 16 + (idx / max(1, n - 1)) * (pw - 32) if n > 1 else x0 + pw / 2
                ry = y0 + ph - 16 - (min(max(0.0, v), vmax) / max(1e-9, vmax)) * (ph - 44)
                pts.append((rx, ry))
            if len(pts) >= 2:
                draw.line(pts, fill=col, width=3)
            for rx, ry in pts:
                draw.ellipse([rx - 4, ry - 4, rx + 4, ry + 4], fill=col)

        draw_series(neurons, 20, 40, 310, 250, max(12.0, max(neurons) + 1.0), (37, 99, 235))
        draw_series(segments, 20, 40, 310, 250, 8.0, (22, 163, 74))
        draw_series(covs, 350, 40, 310, 250, 1.0, (124, 58, 237))
        draw_series(unseens, 350, 40, 310, 250, 1.0, (234, 88, 12))

        last = history[-1]
        footer = (
            f"Latest Day {last.get('day', 1)}: neurons={last.get('mean_neurons', 0)} | "
            f"segments={last.get('mean_segments', 0)} | "
            f"coverage={last.get('map_elites_coverage', 0)} | "
            f"unseen_surv={last.get('unseen_survival_rate', 0)}"
        )
        draw.text((20, 298), footer, fill=(51, 65, 85))

    im.save(out_path, format="PNG")
    return out_path
