"""Tests for biome/climate visualization, trait color-coding, and day-level rollback."""

from __future__ import annotations

import sys
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT_DIR / "scripts"))

from emergent_body_ai.checkpoint import (
    EvolutionCheckpoint,
    load_checkpoint,
    rollback_to_day,
    save_checkpoint,
    snapshot_path_for_day,
)
from emergent_body_ai.visualization import (
    AgentTracePoint,
    FrameOrganism,
    FrameSnapshot,
    StepSnapshot,
    render_evolution_gif,
    render_simulation_svg,
)
from run_daily_evolution import run_daily_cycle


def test_svg_and_gif_render_spatial_biomes_and_climate(tmp_path: Path) -> None:
    snaps = [
        StepSnapshot(step=0, population=5, total_births=0, max_generation=0, mean_energy=0.6, mean_temperature=0.48, mean_drive=0.05, nutrient_count=10),
        StepSnapshot(step=1, population=5, total_births=1, max_generation=1, mean_energy=0.62, mean_temperature=0.52, mean_drive=0.04, nutrient_count=9),
    ]
    traces = [
        AgentTracePoint(step=0, agent_id=1, generation=0, x=5.0, y=10.0, energy=0.6, temperature=0.5),
        AgentTracePoint(step=1, agent_id=1, generation=0, x=6.0, y=11.0, energy=0.62, temperature=0.52),
    ]
    svg = render_simulation_svg(
        snaps, traces, nutrients=[(10.0, 10.0)], width=40.0, height=30.0, spatial_biomes=True
    )
    assert "MARINE" in svg
    assert "SHALLOWS" in svg
    assert "TERRESTRIAL" in svg
    assert "Climate Temp" in svg

    frames = [
        FrameSnapshot(
            step=0,
            population=3,
            total_births=0,
            max_generation=0,
            mean_energy=0.6,
            nutrients=[(8.0, 10.0)],
            organisms=[
                FrameOrganism(segments=[(5.0, 5.0), (4.6, 5.0)], generation=0, appendage_type="fin", predation_trait=0.0, energy=0.6, growth_scale=0.6),
                FrameOrganism(segments=[(30.0, 15.0), (29.5, 15.0)], generation=1, appendage_type="limb", predation_trait=0.0, energy=0.7, desiccation_resistance=0.6, growth_scale=1.0),
                FrameOrganism(segments=[(20.0, 12.0), (19.5, 12.0)], generation=1, appendage_type="none", predation_trait=0.7, energy=0.8, plasticity_enabled=False),
            ],
            ambient_temp=0.49,
            temp_gradient_x=0.02,
            seasonal_offset=-0.03,
            desiccation_hazard=0.002,
        ),
        FrameSnapshot(
            step=2,
            population=3,
            total_births=1,
            max_generation=1,
            mean_energy=0.64,
            nutrients=[(8.0, 10.0)],
            organisms=[
                FrameOrganism(segments=[(5.4, 5.2), (5.0, 5.2)], generation=0, appendage_type="fin", predation_trait=0.0, energy=0.62),
            ],
            ambient_temp=0.53,
            temp_gradient_x=0.02,
            seasonal_offset=0.04,
            desiccation_hazard=0.002,
        ),
    ]
    gif_path = tmp_path / "test_evo.gif"
    out = render_evolution_gif(frames, gif_path, width=40.0, height=30.0, spatial_biomes=True)
    assert out.exists() and out.stat().st_size > 0


def test_day_snapshot_and_rollback(tmp_path: Path) -> None:
    cp_path = tmp_path / "evolution_checkpoint.json"
    run_daily_cycle(checkpoint_path=cp_path, epochs=1, epoch_steps=10, seed_base=11)
    run_daily_cycle(checkpoint_path=cp_path, epochs=1, epoch_steps=10, seed_base=11)

    assert snapshot_path_for_day(cp_path, 1).exists()
    assert snapshot_path_for_day(cp_path, 2).exists()
    cp2 = load_checkpoint(cp_path)
    assert cp2 is not None and cp2.day_count == 2

    # Rollback to Day 1
    rolled1 = rollback_to_day(cp_path, 1)
    assert rolled1.day_count == 1
    assert load_checkpoint(cp_path).day_count == 1  # type: ignore[union-attr]

    # Rollback to Day 0 (fresh state)
    rolled0 = rollback_to_day(cp_path, 0)
    assert rolled0.day_count == 0
    assert len(rolled0.organisms) == 0

    # Reset via save_checkpoint
    save_checkpoint(cp_path, EvolutionCheckpoint(), save_snapshot=False)
    assert load_checkpoint(cp_path).day_count == 0  # type: ignore[union-attr]
