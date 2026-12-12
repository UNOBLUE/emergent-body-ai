"""Tests for Phase 5 evolutionary state estimator, environment controller, and 3-group comparison."""

import random
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT))

from emergent_body_ai.controller import (
    EnvironmentController,
    EnvironmentParameters,
    compute_control_reward,
)
from emergent_body_ai.state_estimator import EvolutionState, EvolutionStateEstimator
from experiments.run_phase5 import run_phase5_comparison


def _make_state(
    epoch: int = 0,
    population: int = 35,
    births: int = 30,
    gen_div: float = 0.4,
    morph_div: float = 0.5,
    cov: float = 0.25,
) -> EvolutionState:
    return EvolutionState(
        epoch=epoch,
        population=population,
        births_in_epoch=births,
        mean_fitness=0.8,
        mean_drive=0.1,
        genetic_diversity=gen_div,
        morphological_diversity=morph_div,
        mean_complexity=1.4,
        map_elites_coverage=cov,
        spatial_coverage=0.8,
        mean_plasticity=0.01,
    )


def test_state_estimator_detects_endangered_stagnant_and_thriving() -> None:
    endangered = _make_state(population=6, births=1)
    assert EvolutionStateEstimator.analyze(endangered).regime == "endangered"

    prev = _make_state(epoch=1, cov=0.20, gen_div=0.15, morph_div=0.18)
    stagnant = _make_state(epoch=2, cov=0.20, gen_div=0.15, morph_div=0.18)
    assert EvolutionStateEstimator.analyze(stagnant, prev).regime == "stagnant"

    thriving_prev = _make_state(epoch=1, cov=0.20)
    thriving_curr = _make_state(epoch=2, cov=0.32)
    assert EvolutionStateEstimator.analyze(thriving_curr, thriving_prev).regime == "thriving"


def test_environment_controller_propose_and_safety_validation() -> None:
    rng = random.Random(5)
    params = EnvironmentParameters(max_nutrients=14, desiccation_hazard=0.005)
    endangered_state = _make_state(population=8, births=2)
    analysis = EvolutionStateEstimator.analyze(endangered_state)

    fixed_ctrl = EnvironmentController(strategy="fixed")
    assert fixed_ctrl.propose(params, endangered_state, analysis, rng) == params

    adapt_ctrl = EnvironmentController(strategy="adaptive")
    proposed = adapt_ctrl.propose(params, endangered_state, analysis, rng)
    validated = adapt_ctrl.validate(proposed, endangered_state, analysis)
    assert validated.max_nutrients >= 16
    assert validated.desiccation_hazard <= 0.002

    s1 = _make_state(epoch=0, cov=0.10)
    s2 = _make_state(epoch=1, cov=0.25)
    assert compute_control_reward(s1, s2) > 0.0


def test_phase5_three_group_comparison_and_unseen_eval() -> None:
    results = run_phase5_comparison(seed=42, epochs=6, epoch_steps=40)
    assert set(results.keys()) == {
        "A_fixed_environment",
        "B_adaptive_controller",
        "C_random_controller",
    }
    m_b = results["B_adaptive_controller"]["metrics"]
    assert m_b["final_population"] > 0
    assert m_b["total_births"] > 0
    assert 0.0 <= m_b["unseen_survival_rate"] <= 1.0
    assert len(m_b["regimes_seen"]) == 6


def test_controller_preserves_recovery_event_under_endangered() -> None:
    rng = random.Random(3)
    ctrl = EnvironmentController(strategy="adaptive")
    oxygen_params = EnvironmentParameters(
        active_event="oxygen_surge",
        max_nutrients=40,
        metabolic_efficiency_scale=0.80,
    )
    endangered_state = _make_state(epoch=2, population=5, cov=0.05)
    analysis = EvolutionStateEstimator.analyze(endangered_state)

    proposed = ctrl.propose(oxygen_params, endangered_state, analysis, rng)
    validated = ctrl.validate(proposed, endangered_state, analysis)
    assert validated.active_event == "oxygen_surge"
    assert validated.max_nutrients >= 36
    assert validated.metabolic_efficiency_scale == 0.80
