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


def _zone_color_hex(zone: str, temp: float) -> str:
    """Return distinct zone backdrop hex color modulated subtly by temperature."""
    t = min(1.0, max(0.0, temp))
    if zone == "marine":
        r = int(170 + 25 * t)
        g = int(212 + 18 * t)
        b = 250
        return f"#{r:02x}{g:02x}{b:02x}"
    if zone == "shallows":
        r = int(210 + 25 * t)
        g = int(242 - 10 * t)
        b = int(236 - 15 * t)
        return f"#{r:02x}{g:02x}{b:02x}"
    r = int(236 + 15 * t)
    g = int(242 - 18 * t)
    b = int(196 - 25 * t)
    return f"#{r:02x}{g:02x}{b:02x}"


def _zone_color_rgb(zone: str, temp: float) -> tuple[int, int, int]:
    t = min(1.0, max(0.0, temp))
    if zone == "marine":
        return (int(170 + 25 * t), int(212 + 18 * t), 250)
    if zone == "shallows":
        return (int(210 + 25 * t), int(242 - 10 * t), int(236 - 15 * t))
    return (int(236 + 15 * t), int(242 - 18 * t), int(196 - 25 * t))


def _organism_color_rgb(org: "FrameOrganism") -> tuple[int, int, int]:
    """Color-code organism by ecological role and morphology."""
    if org.predation_trait >= 0.70:
        return (220, 38, 38)  # Red: Obligate Carnivore
    if org.predation_trait >= 0.35:
        return (234, 88, 12)  # Orange: Omnivore / Facultative Predator
    if org.appendage_type == "limb" or org.desiccation_resistance >= 0.45:
        return (22, 163, 74)  # Green: Terrestrial / Limb / Drought-tolerant
    if org.appendage_type == "fin":
        return (37, 99, 235)  # Blue: Marine / Fin swimmer
    if org.appendage_type == "bristle":
        return (124, 58, 237)  # Purple: Benthic / Bristle
    return (8, 145, 178)  # Cyan: Primitive / Nematode-like


def render_simulation_svg(
    snapshots: Sequence[StepSnapshot],
    traces: Sequence[AgentTracePoint],
    nutrients: Sequence[tuple[float, float]],
    width: float = 20.0,
    height: float = 20.0,
    base_temp: float = 0.5,
    temp_gradient_x: float = 0.015,
    spatial_biomes: bool = False,
) -> str:
    """Render 2D spatial trajectories and time-series metrics as a standalone SVG."""
    svg_w, svg_h = 980, 480
    arena_x, arena_y, arena_w = 24.0, 56.0, 420.0
    arena_h = min(380.0, max(280.0, arena_w * (height / max(1e-9, width))))
    chart_x, chart_w = 472.0, 484.0
    chart1_y, chart_h = 56.0, 165.0
    chart2_y = 252.0

    lines: list[str] = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{svg_w}" height="{svg_h}" viewBox="0 0 {svg_w} {svg_h}">',
        '<rect width="100%" height="100%" fill="#ffffff"/>',
    ]

    last = snapshots[-1] if snapshots else None
    summary = (
        f"Evolution Simulation | steps={len(snapshots)} "
        f"pop={last.population if last else 0} "
        f"births={last.total_births if last else 0} "
        f"max_gen={last.max_generation if last else 0} "
        f"mean_temp={last.mean_temperature if last else base_temp:.3f} "
        f"mean_drive={last.mean_drive if last else 0.0:.4f}"
    )
    lines.append(
        f'<text x="24" y="32" font-family="monospace" font-size="13" font-weight="bold" fill="#1e293b">{summary}</text>'
    )

    # Spatial biome + thermal gradient backdrop in 2D arena
    bands = 24
    band_w = arena_w / bands
    for i in range(bands):
        wx = (i + 0.5) * (width / bands)
        temp = base_temp + (wx - width / 2.0) * temp_gradient_x
        if spatial_biomes:
            ratio = wx / max(1e-6, width)
            zone = "marine" if ratio < 0.42 else ("shallows" if ratio < 0.68 else "terrestrial")
            color = _zone_color_hex(zone, temp)
        else:
            color = _temp_to_hex(temp)
        bx = arena_x + i * band_w
        lines.append(
            f'<rect x="{bx:.1f}" y="{arena_y:.1f}" width="{band_w + 0.8:.1f}" height="{arena_h:.1f}" fill="{color}"/>'
        )
    if spatial_biomes:
        x_sh = arena_x + 0.42 * arena_w
        x_tr = arena_x + 0.68 * arena_w
        lines.append(f'<line x1="{x_sh:.1f}" y1="{arena_y:.1f}" x2="{x_sh:.1f}" y2="{arena_y + arena_h:.1f}" stroke="#0284c7" stroke-width="1.5" stroke-dasharray="4,4"/>')
        lines.append(f'<line x1="{x_tr:.1f}" y1="{arena_y:.1f}" x2="{x_tr:.1f}" y2="{arena_y + arena_h:.1f}" stroke="#65a30d" stroke-width="1.5" stroke-dasharray="4,4"/>')
        lines.append(f'<text x="{arena_x + 8:.1f}" y="{arena_y + 18:.1f}" font-family="monospace" font-size="11" font-weight="bold" fill="#0369a1">MARINE</text>')
        lines.append(f'<text x="{x_sh + 8:.1f}" y="{arena_y + 18:.1f}" font-family="monospace" font-size="11" font-weight="bold" fill="#0f766e">SHALLOWS</text>')
        lines.append(f'<text x="{x_tr + 8:.1f}" y="{arena_y + 18:.1f}" font-family="monospace" font-size="11" font-weight="bold" fill="#4d7c0f">TERRESTRIAL</text>')

    lines.append(
        f'<rect x="{arena_x:.1f}" y="{arena_y:.1f}" width="{arena_w:.1f}" height="{arena_h:.1f}" fill="none" stroke="#64748b" stroke-width="1.5"/>'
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
            f"{arena_x + (p.x / max(1e-9, width)) * arena_w:.1f},{arena_y + arena_h - (p.y / max(1e-9, height)) * arena_h:.1f}"
            for p in pts
        )
        lines.append(
            f'<polyline fill="none" stroke="{col}" stroke-opacity="0.35" stroke-width="1.2" points="{poly}"/>'
        )

    # Nutrient patches
    for nx, ny in nutrients:
        px = arena_x + (nx / max(1e-9, width)) * arena_w
        py = arena_y + arena_h - (ny / max(1e-9, height)) * arena_h
        lines.append(
            f'<circle cx="{px:.1f}" cy="{py:.1f}" r="5.5" fill="#16a34a" fill-opacity="0.75" stroke="#14532d" stroke-width="1"/>'
        )

    # Final step agents
    if traces:
        max_step = max(p.step for p in traces)
        for p in traces:
            if p.step != max_step:
                continue
            px = arena_x + (p.x / max(1e-9, width)) * arena_w
            py = arena_y + arena_h - (p.y / max(1e-9, height)) * arena_h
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

    # Time-series Chart 2: Mean Energy, Homeostatic Drive & Mean Temperature
    lines.append(
        f'<rect x="{chart_x:.1f}" y="{chart2_y:.1f}" width="{chart_w:.1f}" height="{chart_h:.1f}" fill="#f8fafc" stroke="#cbd5e1"/>'
    )
    lines.append(
        f'<text x="{chart_x + 8:.1f}" y="{chart2_y + 16:.1f}" font-family="monospace" font-size="11" fill="#334155">Energy (green), Drive (red) &amp; Climate Temp (orange)</text>'
    )
    if snapshots:
        steps_seq = [float(s.step) for s in snapshots]
        energy_seq = [float(s.mean_energy) for s in snapshots]
        drive_seq = [float(s.mean_drive) for s in snapshots]
        temp_seq = [float(s.mean_temperature) for s in snapshots]
        lines.append(
            f'<polyline fill="none" stroke="#16a34a" stroke-width="2" points="{_polyline_points(steps_seq, energy_seq, chart_x, chart2_y, chart_w, chart_h, 1.0)}"/>'
        )
        lines.append(
            f'<polyline fill="none" stroke="#f59e0b" stroke-width="2" points="{_polyline_points(steps_seq, temp_seq, chart_x, chart2_y, chart_w, chart_h, 1.0)}"/>'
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
    desiccation_resistance: float = 0.2
    plasticity_enabled: bool = True
    growth_scale: float = 1.0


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
    ambient_temp: float = 0.5
    temp_gradient_x: float = 0.015
    seasonal_offset: float = 0.0
    desiccation_hazard: float = 0.0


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
    spatial_biomes: bool = False,
) -> Path:
    """Render segmented organisms, biome zones, and live climate chart as an animated GIF."""
    from PIL import Image, ImageDraw

    img_w, img_h = 560, 580
    pad_x, pad_top, arena_w = 20, 48, 520
    arena_h = int(round(arena_w * (height / max(1e-9, width))))
    arena_h = min(390, max(280, arena_h))
    climate_y = pad_top + arena_h + 14
    climate_h = 92
    out_path.parent.mkdir(parents=True, exist_ok=True)

    if not frames:
        img = Image.new("RGB", (img_w, img_h), (255, 255, 255))
        img.save(out_path, format="GIF")
        return out_path

    # Pre-render static spatial biome & thermal gradient background
    bg = Image.new("RGB", (img_w, img_h), (255, 255, 255))
    bg_draw = ImageDraw.Draw(bg)
    bands = 28
    band_w = arena_w / bands
    for i in range(bands):
        wx = (i + 0.5) * (width / bands)
        temp = base_temp + (wx - width / 2.0) * temp_gradient_x
        if spatial_biomes:
            ratio = wx / max(1e-6, width)
            zone = "marine" if ratio < 0.42 else ("shallows" if ratio < 0.68 else "terrestrial")
            col = _zone_color_rgb(zone, temp)
        else:
            col = _temp_to_rgb(temp)
        x0 = int(pad_x + i * band_w)
        x1 = int(pad_x + (i + 1) * band_w) + 1
        bg_draw.rectangle([x0, pad_top, x1, pad_top + arena_h], fill=col)

    if spatial_biomes:
        x_sh = int(pad_x + 0.42 * arena_w)
        x_tr = int(pad_x + 0.68 * arena_w)
        bg_draw.line([(x_sh, pad_top), (x_sh, pad_top + arena_h)], fill=(2, 132, 199), width=2)
        bg_draw.line([(x_tr, pad_top), (x_tr, pad_top + arena_h)], fill=(101, 163, 13), width=2)
        bg_draw.text((pad_x + 6, pad_top + 6), "MARINE", fill=(3, 105, 161))
        bg_draw.text((x_sh + 6, pad_top + 6), "SHALLOWS", fill=(15, 118, 110))
        bg_draw.text((x_tr + 6, pad_top + 6), "TERRESTRIAL", fill=(77, 124, 15))

    bg_draw.rectangle([pad_x, pad_top, pad_x + arena_w, pad_top + arena_h], outline=(100, 116, 139), width=2)
    bg_draw.rectangle([pad_x, climate_y, pad_x + arena_w, climate_y + climate_h], fill=(248, 250, 252), outline=(203, 213, 225), width=1)

    total_frames = len(frames)
    temp_history: list[float] = []
    season_history: list[float] = []

    rendered_frames: list[Image.Image] = []
    for frame in frames:
        im = bg.copy()
        draw = ImageDraw.Draw(im)

        temp_history.append(frame.ambient_temp)
        season_history.append(0.5 + frame.seasonal_offset * 2.5)

        header = (
            f"Step {frame.step} | Pop {frame.population} | Births {frame.total_births} "
            f"| Gen {frame.max_generation} | Pred {frame.predation_events} | {active_event}"
        )
        draw.text((20, 16), header, fill=(30, 41, 59))

        for ox, oy, orad in frame.obstacles:
            px = pad_x + (ox / max(1e-9, width)) * arena_w
            py = pad_top + arena_h - (oy / max(1e-9, height)) * arena_h
            rpx = max(4.0, (orad / max(1e-9, width)) * arena_w)
            draw.ellipse([px - rpx, py - rpx, px + rpx, py + rpx], fill=(148, 163, 184), outline=(71, 85, 105), width=2)

        for nx, ny in frame.nutrients:
            px = pad_x + (nx / max(1e-9, width)) * arena_w
            py = pad_top + arena_h - (ny / max(1e-9, height)) * arena_h
            draw.ellipse([px - 4, py - 4, px + 4, py + 4], fill=(22, 163, 74), outline=(20, 83, 45))

        for org in frame.organisms:
            if not org.segments:
                continue
            pts = [
                (
                    pad_x + (sx / max(1e-9, width)) * arena_w,
                    pad_top + arena_h - (sy / max(1e-9, height)) * arena_h,
                )
                for sx, sy in org.segments
            ]
            col = _organism_color_rgb(org)
            seg_w = max(2, int(round(2 + 2 * org.growth_scale)))
            if len(pts) >= 2:
                draw.line(pts, fill=col, width=seg_w)
            hx, hy = pts[0]
            r = max(3, int(round((4 if org.appendage_type != "none" else 3) * (0.7 + 0.3 * org.growth_scale))))
            draw.ellipse([hx - r, hy - r, hx + r, hy + r], fill=col, outline=(255, 255, 255))
            if org.plasticity_enabled:
                draw.ellipse([hx - 1, hy - 1, hx + 1, hy + 1], fill=(255, 255, 255))

        climate_title = (
            f"Climate | Temp:{frame.ambient_temp:.3f} (Season:{frame.seasonal_offset:+.3f}) "
            f"| GradX:{frame.temp_gradient_x:+.3f} | Dry:{frame.desiccation_hazard:.4f}"
        )
        draw.text((pad_x + 8, climate_y + 6), climate_title, fill=(51, 65, 85))

        gx0, gy0 = pad_x + 12, climate_y + 24
        gw, gh = arena_w - 24, climate_h - 32
        mid_y = gy0 + gh * 0.5
        draw.line([(gx0, mid_y), (gx0 + gw, mid_y)], fill=(226, 232, 240), width=1)

        if len(temp_history) >= 2:
            t_pts = [
                (
                    gx0 + (i / max(1, total_frames - 1)) * gw,
                    gy0 + gh - min(1.0, max(0.0, tv)) * gh,
                )
                for i, tv in enumerate(temp_history)
            ]
            s_pts = [
                (
                    gx0 + (i / max(1, total_frames - 1)) * gw,
                    gy0 + gh - min(1.0, max(0.0, sv)) * gh,
                )
                for i, sv in enumerate(season_history)
            ]
            draw.line(s_pts, fill=(14, 165, 233), width=2)
            draw.line(t_pts, fill=(239, 68, 68), width=2)

        legend_y = climate_y + climate_h + 8
        draw.text(
            (pad_x, legend_y),
            "Red:Carnivore | Orange:Omnivore | Blue:Fin | Green:Limb | Purple:Bristle | Cyan:Primitive",
            fill=(71, 85, 105),
        )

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
