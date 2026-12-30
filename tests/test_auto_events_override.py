"""Tests for automatic event/nutrient application and manual stop/resume overrides."""

from __future__ import annotations

from emergent_body_ai.checkpoint import EvolutionCheckpoint
from emergent_body_ai.mail_directive import parse_directive_text


def test_parse_auto_events_stop_and_resume() -> None:
    d_stop = parse_directive_text("自動停止")
    assert d_stop.auto_events_enabled is False
    assert d_stop.strategy is None
    assert not d_stop.is_empty()

    d_resume = parse_directive_text("自動再開")
    assert d_resume.auto_events_enabled is True
    assert not d_resume.is_empty()


def test_checkpoint_auto_events_default_and_roundtrip() -> None:
    cp = EvolutionCheckpoint()
    assert cp.auto_events_enabled is True

    raw = cp.to_dict()
    assert raw["auto_events_enabled"] is True

    # Legacy checkpoint without key defaults to True
    raw.pop("auto_events_enabled")
    assert EvolutionCheckpoint.from_dict(raw).auto_events_enabled is True

    cp.auto_events_enabled = False
    assert EvolutionCheckpoint.from_dict(cp.to_dict()).auto_events_enabled is False
