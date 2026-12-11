"""Unit tests for homeostatic physiology, foraging, environmental effects, and reproduction."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from emergent_body_ai.physiology import HomeostaticState, PhysiologyConfig


def test_metabolism_depletes_energy_and_advances_age() -> None:
    cfg = PhysiologyConfig(basal_metabolism=0.01, max_age=100)
    state = HomeostaticState(energy=0.5)
    state.step_metabolism(movement_cost=0.02, config=cfg)
    assert state.age == 1
    assert abs(state.energy - 0.47) < 1e-9


def test_reproduction_requires_surplus_energy() -> None:
    cfg = PhysiologyConfig(reproduction_energy_threshold=0.85, reproduction_cost=0.40)
    state = HomeostaticState(energy=0.60)
    assert not state.can_reproduce(cfg)
    assert not state.reproduce(cfg)

    state.energy = 0.90
    assert state.can_reproduce(cfg)
    assert state.reproduce(cfg)
    assert state.offspring_count == 1
    assert abs(state.energy - 0.50) < 1e-9


def test_spawn_offspring_creates_next_generation() -> None:
    cfg = PhysiologyConfig(reproduction_energy_threshold=0.85, reproduction_cost=0.40)
    parent = HomeostaticState(energy=0.90, temperature=0.48, generation=2)
    child = parent.spawn_offspring(cfg)
    assert child is not None
    assert parent.offspring_count == 1
    assert abs(parent.energy - 0.50) < 1e-9
    assert child.generation == 3
    assert child.age == 0
    assert child.offspring_count == 0
    assert abs(child.energy - 0.40) < 1e-9
    assert abs(child.temperature - 0.48) < 1e-9


def test_consume_nutrient_recovers_energy_up_to_cap() -> None:
    cfg = PhysiologyConfig(max_energy=1.0)
    state = HomeostaticState(energy=0.6)
    gained = state.consume_nutrient(0.3, cfg)
    assert abs(gained - 0.3) < 1e-9
    assert abs(state.energy - 0.9) < 1e-9

    gained_capped = state.consume_nutrient(0.5, cfg)
    assert abs(gained_capped - 0.1) < 1e-9
    assert abs(state.energy - 1.0) < 1e-9


def test_environmental_effects_and_mortality() -> None:
    cfg = PhysiologyConfig(max_age=10, thermal_transfer_rate=0.5, integrity_recovery_rate=0.05)
    state = HomeostaticState(energy=0.5, temperature=0.5, integrity=1.0)
    state.apply_environmental_effects(ambient_temp=0.9, hazard=0.2, config=cfg)
    assert abs(state.temperature - 0.7) < 1e-9
    assert abs(state.integrity - 0.8) < 1e-9

    state.apply_environmental_effects(ambient_temp=0.7, hazard=0.0, config=cfg)
    assert abs(state.integrity - 0.85) < 1e-9

    state.age = 10
    assert not state.is_alive(cfg)


def test_homeostatic_drive_calculation() -> None:
    cfg = PhysiologyConfig(optimal_energy=0.7, optimal_temp=0.5, optimal_integrity=1.0)
    optimal = HomeostaticState(energy=0.7, temperature=0.5, integrity=1.0)
    assert abs(optimal.homeostatic_drive(cfg)) < 1e-12

    deviated = HomeostaticState(energy=0.5, temperature=0.4, integrity=0.8)
    expected = (0.5 - 0.7) ** 2 + (0.4 - 0.5) ** 2 + (0.8 - 1.0) ** 2
    assert abs(deviated.homeostatic_drive(cfg) - expected) < 1e-12


def test_genome_inheritance_and_mutation_hook() -> None:
    cfg = PhysiologyConfig(reproduction_energy_threshold=0.85, reproduction_cost=0.40)
    parent = HomeostaticState(energy=0.9, genome={"chemotaxis_gain": 1.0})
    child = parent.spawn_offspring(cfg, mutate_fn=lambda g: {**g, "chemotaxis_gain": g["chemotaxis_gain"] + 0.2})
    assert child is not None
    assert parent.genome == {"chemotaxis_gain": 1.0}
    assert child.genome == {"chemotaxis_gain": 1.2}


def test_fitness_score_reflects_homeostasis_and_survival() -> None:
    cfg = PhysiologyConfig()
    healthy = HomeostaticState(energy=0.7, temperature=0.5, integrity=1.0)
    stressed = HomeostaticState(energy=0.2, temperature=0.9, integrity=0.4)
    dead = HomeostaticState(energy=0.0, temperature=0.5, integrity=1.0)
    assert healthy.fitness_score(cfg) > stressed.fitness_score(cfg) > 0.0
    assert dead.fitness_score(cfg) == 0.0
