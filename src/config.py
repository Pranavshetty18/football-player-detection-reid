"""Validated tracker configuration.

One dataclass holds every tunable so experiments are reproducible from a
single JSON file (see ``examples/tracker_config.json``) instead of scattered
magic numbers. Validation runs in ``__post_init__``: a bad threshold fails
loudly at construction, not silently mid-match.
"""
from __future__ import annotations

import json
from dataclasses import asdict, dataclass, fields
from pathlib import Path
from typing import Any


@dataclass(frozen=True)
class TrackerConfig:
    """All tracker hyperparameters, with the defaults used in the README."""

    high_thresh: float = 0.5        # >= this: may spawn / match in stage 1
    low_thresh: float = 0.15        # [low, high): may only rescue a track
    max_age: int = 15               # frames a track survives unseen
    gate_px: float = 90.0           # max predicted-centre distance to match
    appearance_weight: float = 60.0  # px-equivalent cost of a full kit change
    stitch_window: int = 45         # frames a dead track stays stitchable
    stitch_gate_px: float = 140.0   # max extrapolated distance to stitch
    stitch_max_hist: float = 0.35   # max histogram distance to stitch

    def __post_init__(self) -> None:
        if not 0.0 <= self.low_thresh <= self.high_thresh <= 1.0:
            raise ValueError(
                "need 0 <= low_thresh <= high_thresh <= 1, got "
                f"low={self.low_thresh}, high={self.high_thresh}")
        if self.max_age < 0:
            raise ValueError(f"max_age must be >= 0, got {self.max_age}")
        if self.gate_px <= 0:
            raise ValueError(f"gate_px must be > 0, got {self.gate_px}")
        if self.appearance_weight < 0:
            raise ValueError(
                f"appearance_weight must be >= 0, got {self.appearance_weight}")
        if self.stitch_window < 0:
            raise ValueError(
                f"stitch_window must be >= 0, got {self.stitch_window}")
        if self.stitch_gate_px <= 0:
            raise ValueError(
                f"stitch_gate_px must be > 0, got {self.stitch_gate_px}")
        if not 0.0 <= self.stitch_max_hist <= 1.0:
            raise ValueError(
                f"stitch_max_hist must be in [0, 1], got {self.stitch_max_hist}")

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "TrackerConfig":
        """Build from a dict, rejecting unknown keys (typos must not pass)."""
        known = {f.name for f in fields(cls)}
        unknown = sorted(set(data) - known)
        if unknown:
            raise ValueError(f"unknown config keys: {', '.join(unknown)}")
        return cls(**data)

    @classmethod
    def from_json_file(cls, path: str | Path) -> "TrackerConfig":
        with open(path, encoding="utf-8") as fh:
            return cls.from_dict(json.load(fh))

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)
