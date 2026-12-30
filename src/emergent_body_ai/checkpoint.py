"""Persistent checkpoint serialization for continuous day-to-day evolution."""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

from emergent_body_ai.controller import EnvironmentParameters
from emergent_body_ai.diversity import MAPElitesArchive
from emergent_body_ai.genome import Genome
from emergent_body_ai.physiology import HomeostaticState


@dataclass
class SavedOrganism:
    """Serializable snapshot of a living organism in the population."""

    agent_id: int
    x: float
    y: float
    heading: float
    genome: Genome
    state: HomeostaticState
    root_id: int = 1
    neural_states: list[float] | None = None
    plastic_weights: list[list[float]] | None = None
    eligibility_traces: list[list[float]] | None = None
    sensory_baseline: list[float] | None = None

    def to_dict(self) -> dict[str, object]:
        payload: dict[str, object] = {
            "agent_id": self.agent_id,
            "root_id": self.root_id,
            "x": round(self.x, 4),
            "y": round(self.y, 4),
            "heading": round(self.heading, 6),
            "genome": self.genome.to_dict(),
            "state": self.state.to_dict(),
        }
        if self.neural_states is not None:
            payload["neural_states"] = [round(float(v), 6) for v in self.neural_states]
        if self.plastic_weights is not None:
            payload["plastic_weights"] = [
                [round(float(w), 6) for w in row] for row in self.plastic_weights
            ]
        if self.eligibility_traces is not None:
            payload["eligibility_traces"] = [
                [round(float(t), 6) for t in row] for row in self.eligibility_traces
            ]
        if self.sensory_baseline is not None:
            payload["sensory_baseline"] = [round(float(b), 6) for b in self.sensory_baseline]
        return payload

    @classmethod
    def from_dict(cls, data: dict[str, object]) -> SavedOrganism:
        aid = int(data["agent_id"])  # type: ignore[arg-type]
        raw_ns = data.get("neural_states")
        raw_pw = data.get("plastic_weights")
        raw_et = data.get("eligibility_traces")
        raw_sb = data.get("sensory_baseline")
        return cls(
            agent_id=aid,
            root_id=int(data.get("root_id", aid)),  # type: ignore[arg-type]
            x=float(data["x"]),  # type: ignore[arg-type]
            y=float(data["y"]),  # type: ignore[arg-type]
            heading=float(data["heading"]),  # type: ignore[arg-type]
            genome=Genome.from_dict(data["genome"]),  # type: ignore[arg-type]
            state=HomeostaticState.from_dict(data["state"]),  # type: ignore[arg-type]
            neural_states=[float(v) for v in raw_ns] if isinstance(raw_ns, list) else None,
            plastic_weights=(
                [[float(w) for w in row] for row in raw_pw]
                if isinstance(raw_pw, list)
                else None
            ),
            eligibility_traces=(
                [[float(t) for t in row] for row in raw_et]
                if isinstance(raw_et, list)
                else None
            ),
            sensory_baseline=[float(b) for b in raw_sb] if isinstance(raw_sb, list) else None,
        )


@dataclass
class EvolutionCheckpoint:
    """Full state of the continuous evolutionary simulation across runs."""

    day_count: int = 0
    total_epochs: int = 0
    total_steps: int = 0
    total_births: int = 0
    max_generation: int = 0
    next_agent_id: int = 1
    stagnation_streak: int = 0
    strategy: str = "adaptive"
    auto_events_enabled: bool = True
    env_params: EnvironmentParameters = field(default_factory=EnvironmentParameters)
    organisms: list[SavedOrganism] = field(default_factory=list)
    archive: MAPElitesArchive = field(default_factory=MAPElitesArchive)
    last_evo_state: dict[str, object] | None = None
    processed_message_ids: list[str] = field(default_factory=list)
    milestones_reached: list[str] = field(default_factory=list)
    history: list[dict[str, object]] = field(default_factory=list)

    def to_dict(self) -> dict[str, object]:
        return {
            "day_count": self.day_count,
            "total_epochs": self.total_epochs,
            "total_steps": self.total_steps,
            "total_births": self.total_births,
            "max_generation": self.max_generation,
            "next_agent_id": self.next_agent_id,
            "stagnation_streak": self.stagnation_streak,
            "strategy": self.strategy,
            "auto_events_enabled": self.auto_events_enabled,
            "env_params": self.env_params.to_dict(),
            "organisms": [o.to_dict() for o in self.organisms],
            "archive": self.archive.to_dict(),
            "last_evo_state": self.last_evo_state,
            "processed_message_ids": list(self.processed_message_ids[-50:]),
            "milestones_reached": list(self.milestones_reached),
            "history": list(self.history[-60:]),
        }

    @classmethod
    def from_dict(cls, data: dict[str, object]) -> EvolutionCheckpoint:
        raw_orgs = data.get("organisms", [])
        orgs = [SavedOrganism.from_dict(item) for item in raw_orgs] if isinstance(raw_orgs, list) else []
        raw_archive = data.get("archive")
        archive = (
            MAPElitesArchive.from_dict(raw_archive)
            if isinstance(raw_archive, dict)
            else MAPElitesArchive()
        )
        raw_env = data.get("env_params")
        env_params = (
            EnvironmentParameters.from_dict(raw_env)
            if isinstance(raw_env, dict)
            else EnvironmentParameters()
        )
        return cls(
            day_count=int(data.get("day_count", 0)),  # type: ignore[arg-type]
            total_epochs=int(data.get("total_epochs", 0)),  # type: ignore[arg-type]
            total_steps=int(data.get("total_steps", 0)),  # type: ignore[arg-type]
            total_births=int(data.get("total_births", 0)),  # type: ignore[arg-type]
            max_generation=int(data.get("max_generation", 0)),  # type: ignore[arg-type]
            next_agent_id=int(data.get("next_agent_id", 1)),  # type: ignore[arg-type]
            stagnation_streak=int(data.get("stagnation_streak", 0)),  # type: ignore[arg-type]
            strategy=str(data.get("strategy", "adaptive")),
            auto_events_enabled=bool(data.get("auto_events_enabled", True)),
            env_params=env_params,
            organisms=orgs,
            archive=archive,
            last_evo_state=data.get("last_evo_state") if isinstance(data.get("last_evo_state"), dict) else None,
            processed_message_ids=[str(m) for m in data.get("processed_message_ids", [])],  # type: ignore[union-attr]
            milestones_reached=[str(m) for m in data.get("milestones_reached", [])],  # type: ignore[union-attr]
            history=list(data.get("history", [])),  # type: ignore[arg-type]
        )


def snapshot_path_for_day(checkpoint_path: Path, day: int) -> Path:
    """Return path to the per-day snapshot JSON for rollback."""
    return checkpoint_path.parent / "snapshots" / f"day_{day:04d}.json"


def save_day_snapshot(checkpoint_path: Path, checkpoint: EvolutionCheckpoint, keep_last: int = 60) -> Path:
    """Save a per-day snapshot alongside the main checkpoint and prune old snapshots."""
    snap_path = snapshot_path_for_day(checkpoint_path, checkpoint.day_count)
    snap_path.parent.mkdir(parents=True, exist_ok=True)
    snap_path.write_text(
        json.dumps(checkpoint.to_dict(), ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    existing = sorted(snap_path.parent.glob("day_*.json"))
    if len(existing) > keep_last:
        for old_path in existing[: len(existing) - keep_last]:
            old_path.unlink(missing_ok=True)
    return snap_path


def load_day_snapshot(checkpoint_path: Path, day: int) -> EvolutionCheckpoint | None:
    """Load snapshot for a specific day (day=0 returns a fresh initial checkpoint)."""
    if day == 0:
        return EvolutionCheckpoint()
    snap_path = snapshot_path_for_day(checkpoint_path, day)
    return load_checkpoint(snap_path)


def rollback_to_day(checkpoint_path: Path, day: int) -> EvolutionCheckpoint:
    """Restore main checkpoint to the state recorded at the end of `day`."""
    target = load_day_snapshot(checkpoint_path, day)
    if target is None:
        raise FileNotFoundError(f"Snapshot for day {day} not found at {snapshot_path_for_day(checkpoint_path, day)}")
    save_checkpoint(checkpoint_path, target)
    return target


def save_checkpoint(path: Path, checkpoint: EvolutionCheckpoint, save_snapshot: bool = True) -> None:
    """Persist checkpoint atomically to JSON (and optionally save per-day snapshot)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(checkpoint.to_dict(), ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    if save_snapshot and checkpoint.day_count > 0:
        save_day_snapshot(path, checkpoint)


def load_checkpoint(path: Path) -> EvolutionCheckpoint | None:
    """Load checkpoint from JSON if it exists."""
    if not path.exists():
        return None
    data = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        return None
    return EvolutionCheckpoint.from_dict(data)
