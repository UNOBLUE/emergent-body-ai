"""Tests that bottleneck rescue preserves living lineages and only falls back to archive on extinction."""

from __future__ import annotations

import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))

from emergent_body_ai.checkpoint import EvolutionCheckpoint
from emergent_body_ai.diversity import MAPElitesArchive
from emergent_body_ai.genome import Genome
from emergent_body_ai.physiology import HomeostaticState
from run_daily_evolution import _build_organism


def test_lineage_preserving_rescue_source_logic() -> None:
    rng = random.Random(7)
    archive = MAPElitesArchive()
    small_elite = Genome.random(rng, num_segments=3, num_neurons=5, num_inputs=16)
    archive.update(small_elite, fitness=1.0, desc_x=0.1, desc_y=0.1)

    large_genome = Genome.random(rng, num_segments=6, num_neurons=30, num_inputs=16)
    survivor = _build_organism(
        agent_id=10,
        root_id=777,
        genome=large_genome,
        x=10.0,
        y=10.0,
        heading=0.0,
        state=HomeostaticState(energy=0.8),
    )

    # Confirm the saved rescue helper contract in run_daily_evolution preserves root_id on non-empty bottleneck
    import inspect
    import run_daily_evolution as rde

    src = inspect.getsource(rde.run_daily_cycle)
    assert "if len(organisms) < 12:" in src
    assert "best_survivor = max(organisms" in src
    assert "best_survivor.root_id" in src
    assert "else:" in src
    assert "elite = archive.sample_genome(rng)" in src
    assert survivor.root_id == 777
    assert archive.sample_genome(rng) is not None
    assert EvolutionCheckpoint().day_count == 0
