# SVG visualization for 2D spatial trajectories and environmental resources.

from __future__ import annotations


def render_trajectory_svg(
    trajectory: list[dict],
    world_width: float = 10.0,
    world_height: float = 10.0,
    canvas_size: int = 400,
    food_positions: list[tuple[float, float]] | None = None,
) -> str:
    # Map 2D world coords to SVG canvas (invert Y so (0,0) is bottom-left)
    def scale_x(x: float) -> float:
        return (x / world_width) * canvas_size

    def scale_y(y: float) -> float:
        return canvas_size - (y / world_height) * canvas_size

    svg_lines = [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {canvas_size} {canvas_size}" width="{canvas_size}" height="{canvas_size}">',
        f'  <rect width="{canvas_size}" height="{canvas_size}" fill="#f8f9fa" stroke="#ccc" />',
    ]

    # Render food positions if provided
    if food_positions:
        for fx, fy in food_positions:
            cx = scale_x(fx)
            cy = scale_y(fy)
            svg_lines.append(f'  <circle cx="{cx:.1f}" cy="{cy:.1f}" r="4" fill="#28a745" opacity="0.7" />')

    # Render agent trajectory path
    if trajectory:
        points = " ".join(f"{scale_x(p['x']):.1f},{scale_y(p['y']):.1f}" for p in trajectory)
        svg_lines.append(f'  <polyline fill="none" stroke="#007bff" stroke-width="2" points="{points}" />')

        start_x = scale_x(trajectory[0]["x"])
        start_y = scale_y(trajectory[0]["y"])
        end_x = scale_x(trajectory[-1]["x"])
        end_y = scale_y(trajectory[-1]["y"])

        svg_lines.append(f'  <circle cx="{start_x:.1f}" cy="{start_y:.1f}" r="5" fill="#6c757d" />')
        svg_lines.append(f'  <circle cx="{end_x:.1f}" cy="{end_y:.1f}" r="6" fill="#dc3545" />')

    svg_lines.append('</svg>')
    return "\n".join(svg_lines)
