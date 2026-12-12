"""Tests for lifetime learning checkpoint persistence, niche selection, and cognitive eval."""

from __future__ import annotations

import math
import random
import sys
from dataclasses import dataclass
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT_DIR / "scripts"))

from emergent_body_ai.checkpoint import (
    EvolutionCheckpoint,
    SavedOrganism,
    load_checkpoint,
    save_checkpoint,
)
from emergent_body_ai.cognitive_eval import (
    evaluate_cognitive_suite,
    evaluate_goal_conflict,
    evaluate_reversal_learning,
)
from emergent_body_ai.controller import EnvironmentParameters, advise_macro_event, apply_macro_event
from emergent_body_ai.mail_directive import apply_directive_to_params, parse_directive_text
from emergent_body_ai.genome import Genome
from emergent_body_ai.nervous_system import CTRNN
from emergent_body_ai.physiology import HomeostaticState
from emergent_body_ai.selection import select_survivors
from emergent_body_ai.sensors import SensoryAdapter
from run_daily_evolution import run_daily_cycle


def test_checkpoint_persists_lifetime_learning_state(tmp_path: Path) -> None:
    rng = random.Random(123)
    genome = Genome.random(rng, num_segments=4, num_neurons=6, num_inputs=9, plasticity_enabled=True)
    brain = CTRNN(genome=genome)
    adapter = SensoryAdapter(num_channels=genome.num_inputs)

    for _ in range(10):
        vec, _ = adapter.adapt([0.5] * genome.num_inputs, genome.adaptation_rate)
        brain.step(vec, dt=0.1, neuromod_state=0.4)
        brain.apply_plasticity(modulator=0.6, dt=0.1)

    saved = SavedOrganism(
        agent_id=1,
        root_id=1,
        x=10.0,
        y=12.0,
        heading=1.23,
        genome=genome,
        state=HomeostaticState(),
        neural_states=list(brain.states),
        plastic_weights=[list(r) for r in brain.plastic_weights],
        eligibility_traces=[list(r) for r in brain.eligibility_traces],
        sensory_baseline=list(adapter.baseline),
    )
    cp = EvolutionCheckpoint(organisms=[saved])
    cp_path = tmp_path / "cp.json"
    save_checkpoint(cp_path, cp)

    loaded = load_checkpoint(cp_path)
    assert loaded is not None
    assert len(loaded.organisms) == 1
    org = loaded.organisms[0]
    assert org.neural_states is not None
    assert org.plastic_weights is not None
    assert org.eligibility_traces is not None
    assert org.sensory_baseline is not None
    assert len(org.neural_states) == genome.num_neurons
    assert math.isclose(org.neural_states[0], brain.states[0], abs_tol=1e-5)
    assert math.isclose(org.plastic_weights[0][0], brain.plastic_weights[0][0], abs_tol=1e-5)
    assert math.isclose(org.eligibility_traces[0][0], brain.eligibility_traces[0][0], abs_tol=1e-5)
    assert math.isclose(org.sensory_baseline[0], adapter.baseline[0], abs_tol=1e-5)


def test_saved_organism_backward_compatibility() -> None:
    rng = random.Random(7)
    genome = Genome.random(rng, num_segments=4, num_neurons=5, num_inputs=9)
    legacy_dict: dict[str, object] = {
        "agent_id": 5,
        "root_id": 2,
        "x": 4.0,
        "y": 6.0,
        "heading": 0.5,
        "genome": genome.to_dict(),
        "state": HomeostaticState().to_dict(),
    }
    org = SavedOrganism.from_dict(legacy_dict)
    assert org.agent_id == 5
    assert org.root_id == 2
    assert org.neural_states is None
    assert org.plastic_weights is None


@dataclass
class _MockCandidate:
    root_id: int
    niche: str
    fitness: float


def test_select_survivors_preserves_minority_niches() -> None:
    rng = random.Random(42)
    candidates = [_MockCandidate(root_id=1, niche="dominant", fitness=2.0) for _ in range(30)]
    candidates.extend([
        _MockCandidate(root_id=2, niche="minority_a", fitness=0.8),
        _MockCandidate(root_id=3, niche="minority_b", fitness=0.6),
    ])

    survivors = select_survivors(
        candidates,
        max_population=10,
        fitness_fn=lambda c: c.fitness,
        rng=rng,
        lineage_fn=lambda c: c.root_id,
        niche_fn=lambda c: c.niche,
    )
    assert len(survivors) == 10
    niches = {c.niche for c in survivors}
    assert "minority_a" in niches
    assert "minority_b" in niches


def test_cognitive_benchmarks_return_valid_metrics() -> None:
    rng = random.Random(99)
    genomes = [
        Genome.random(rng, num_segments=4, num_neurons=6, num_inputs=9, plasticity_enabled=True)
        for _ in range(4)
    ]
    rev = evaluate_reversal_learning(genomes, seed=11, phase_steps=15)
    conf = evaluate_goal_conflict(genomes, seed=11, steps=20)
    suite = evaluate_cognitive_suite(genomes, seed=11)

    for metrics in (rev, conf, suite):
        for val in metrics.values():
            assert math.isfinite(val)

    assert "reversal_learning_advantage" in suite
    assert "goal_conflict_score" in suite


def test_daily_cycle_persists_plasticity_and_logs_cognitive_metrics(tmp_path: Path) -> None:
    cp_path = tmp_path / "daily_cp.json"
    res1 = run_daily_cycle(checkpoint_path=cp_path, epochs=1, epoch_steps=12, seed_base=100)
    res2 = run_daily_cycle(checkpoint_path=cp_path, epochs=1, epoch_steps=12, seed_base=100)

    s2 = res2["summary"]
    assert isinstance(s2, dict)
    assert "mean_plasticity" in s2
    assert "reversal_learning_advantage" in s2
    assert "goal_conflict_score" in s2
    assert res1["summary"]["day"] == 1  # type: ignore[index]
    assert s2["day"] == 2
    assert "event_advice" in s2


def test_advise_macro_event_recommends_appropriately() -> None:
    # 1. Healthy state -> hold
    hold = advise_macro_event(
        stagnation_streak=0,
        env_params=EnvironmentParameters(active_event="none"),
        population=45,
        genetic_diversity=0.65,
        map_elites_coverage=0.80,
        unseen_survival_rate=1.0,
        reversal_learning_advantage=0.02,
        goal_conflict_score=0.75,
    )
    assert hold.action == "hold"
    assert hold.event is None

    # 2. Low reversal learning advantage -> climate_oscillation
    climate = advise_macro_event(
        stagnation_streak=1,
        env_params=EnvironmentParameters(active_event="cambrian_explosion"),
        population=45,
        genetic_diversity=0.30,
        map_elites_coverage=0.80,
        unseen_survival_rate=1.0,
        reversal_learning_advantage=0.0007,
        goal_conflict_score=0.75,
    )
    assert climate.action == "trigger"
    assert climate.event == "climate_oscillation"
    assert climate.command == "気候変動"

    # 3. Low population -> oxygen_surge
    rescue = advise_macro_event(
        stagnation_streak=0,
        env_params=EnvironmentParameters(active_event="none"),
        population=8,
        genetic_diversity=0.50,
        map_elites_coverage=0.60,
        unseen_survival_rate=0.5,
        reversal_learning_advantage=0.01,
        goal_conflict_score=0.40,
    )
    assert rescue.action == "trigger"
    assert rescue.event == "oxygen_surge"

    # 4. Marine maturity -> tidal_shallows
    tidal = advise_macro_event(
        stagnation_streak=2,
        env_params=EnvironmentParameters(active_event="none", gravity=0.08),
        population=45,
        genetic_diversity=0.55,
        map_elites_coverage=0.75,
        unseen_survival_rate=0.95,
        reversal_learning_advantage=0.02,
        goal_conflict_score=0.75,
    )
    assert tidal.action == "trigger"
    assert tidal.event == "tidal_shallows"


def test_event_stages_intensify_and_higher_nutrient_cap() -> None:
    # Stage 1 -> 2 -> 3 progression via apply_macro_event and mail_directive
    p1 = apply_macro_event(EnvironmentParameters(max_nutrients=44), "oxygen_surge", stage=1)
    assert p1.event_stage == 1
    assert p1.metabolic_efficiency_scale == 0.80

    d_more = parse_directive_text("さらに変化")
    assert d_more.intensify_event
    p2 = apply_directive_to_params(p1, d_more)
    assert p2.active_event == "oxygen_surge"
    assert p2.event_stage == 2
    assert p2.metabolic_efficiency_scale == 0.70

    # Sending same event name also advances stage up to 3
    d_same = parse_directive_text("大酸化")
    p3 = apply_directive_to_params(p2, d_same)
    assert p3.event_stage == 3
    assert p3.metabolic_efficiency_scale == 0.60

    # advise_macro_event recommends "intensify" when active event is below stage 3
    advice = advise_macro_event(
        stagnation_streak=0,
        env_params=p1,
        population=7,
        genetic_diversity=0.80,
        map_elites_coverage=0.20,
        unseen_survival_rate=1.0,
        reversal_learning_advantage=0.0,
        goal_conflict_score=0.76,
    )
    assert advice.action == "intensify"
    assert advice.command == "さらに変化"

    # Nutrient cap allows up to 100 (no longer clamped at 24)
    d_food = parse_directive_text("栄養増")
    p_rich = apply_directive_to_params(EnvironmentParameters(max_nutrients=60), d_food)
    assert p_rich.max_nutrients == 64
