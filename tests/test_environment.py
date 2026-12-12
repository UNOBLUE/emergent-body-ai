# Tests for 2D spatial environment.

from __future__ import annotations

from emergent_body_ai.environment import Environment2D


def test_environment_temperature_gradient() -> None:
    env = Environment2D(width=10.0, height=10.0)
    assert abs(env.get_temperature(5.0, 0.0) - 0.0) < 1e-6
    assert abs(env.get_temperature(5.0, 5.0) - 0.5) < 1e-6
    assert abs(env.get_temperature(5.0, 10.0) - 1.0) < 1e-6


def test_food_consumption() -> None:
    env = Environment2D(width=10.0, height=10.0)
    env.spawn_food(2.0, 2.0, amount=0.3)
    env.spawn_food(8.0, 8.0, amount=0.4)

    consumed = env.consume_food(2.1, 2.0, eat_radius=0.5)
    assert abs(consumed - 0.3) < 1e-6
    assert len(env.food_sources) == 1


def test_replenish_food() -> None:
    env = Environment2D(width=10.0, height=10.0)
    assert len(env.food_sources) == 0
    env.replenish_food(min_count=3, amount=0.25)
    assert len(env.food_sources) == 3
