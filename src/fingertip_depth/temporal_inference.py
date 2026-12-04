"""オフラインと逐次推論で共有する観測の連続性と窓生成。"""

from __future__ import annotations

import math
from collections import deque
from dataclasses import asdict, dataclass
from typing import Any

import torch

from .temporal_model import TemporalDepthTransformer, last_valid


@dataclass(frozen=True)
class ContinuityConfig:
    max_time_gap_ms: int = 150
    max_landmark_shift: float = 0.35

    def __post_init__(self) -> None:
        if self.max_time_gap_ms <= 0 or not 0 < self.max_landmark_shift <= 2:
            raise ValueError("invalid continuity thresholds")

    def as_dict(self) -> dict:
        return asdict(self)


def observation_reason(row: dict) -> str | None:
    xy = row.get("landmark_xy")
    depth = row.get("student_depth_m")
    if row.get("hand_count", 1) != 1:
        return "ambiguous_hand" if row.get("hand_count", 0) > 1 else "no_hand"
    if (
        xy is None
        or len(xy) != 4
        or any(
            len(p) != 2 or any(not math.isfinite(float(v)) or not 0 <= float(v) <= 1 for v in p)
            for p in xy
        )
    ):
        return "invalid_landmark"
    if depth is None or not math.isfinite(float(depth)) or float(depth) <= 0:
        return "invalid_student_depth"
    return None


def boundary_reason(previous: dict | None, current: dict, config: ContinuityConfig) -> str | None:
    if previous is None:
        return "start"
    for field in ("session_id", "sequence_id", "split", "augmentation_variant", "fold_id"):
        if current.get(field) != previous.get(field):
            return f"{field}_change"
    frame_gap = int(current["frame_index"]) - int(previous["frame_index"])
    time_gap = int(current["timestamp_ms"]) - int(previous["timestamp_ms"])
    if frame_gap <= 0 or time_gap <= 0:
        raise ValueError("frame index and timestamp must increase")
    if frame_gap != 1:
        return "frame_gap"
    if time_gap > config.max_time_gap_ms:
        return "time_gap"
    if current.get("handedness") != previous.get("handedness"):
        return "handedness_change"
    shift = max(
        math.dist(a, b)
        for a, b in zip(previous["landmark_xy"], current["landmark_xy"], strict=True)
    )
    if shift > config.max_landmark_shift:
        return "landmark_jump"
    return None


def make_window(
    rows: list[dict], context_length: int, mean: float, std: float
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    if not rows or context_length < 1 or std <= 0:
        raise ValueError("window, context length and std must be valid")
    rows = rows[-context_length:]
    keys = {
        (
            r["split"],
            r["session_id"],
            r["sequence_id"],
            r["segment_id"],
            r["augmentation_variant"],
            r["fold_id"],
        )
        for r in rows
    }
    if len(keys) != 1 or any(not r["observation_valid"] for r in rows):
        raise ValueError("window crosses a boundary or contains invalid observation")
    features = torch.zeros((1, context_length, 10), dtype=torch.float32)
    base = torch.zeros((1, context_length), dtype=torch.float32)
    for i, row in enumerate(rows):
        xy = [2 * float(v) - 1 for pair in row["landmark_xy"] for v in pair]
        depth = float(row["student_depth_m"])
        features[0, i] = torch.tensor([*xy, (depth - mean) / std, float(row["delta_time_seconds"])])
        base[0, i] = depth
    return features, base, torch.tensor([len(rows)], dtype=torch.long)


class TemporalDepthPredictor:
    def __init__(
        self,
        model: TemporalDepthTransformer,
        *,
        mean: float,
        std: float,
        continuity: ContinuityConfig | None = None,
        device: str = "cpu",
    ) -> None:
        self.model = model.to(device).eval()
        self.mean, self.std, self.continuity, self.device = (
            mean,
            std,
            continuity or ContinuityConfig(),
            device,
        )
        self.buffer: deque[dict] = deque(maxlen=model.config.context_length)
        self.previous: dict | None = None
        self.segment_id = -1

    def reset(self) -> None:
        self.buffer.clear()
        self.previous = None

    def predict(self, row: dict) -> dict[str, Any]:
        reason = observation_reason(row)
        if reason:
            self.reset()
            return {"depth_m": None, "raw_depth_m": None, "fallback": False, "reason": reason}
        current = dict(row)
        for field in ("session_id", "sequence_id", "split", "augmentation_variant", "fold_id"):
            current.setdefault(field, "online")
        boundary = boundary_reason(self.previous, current, self.continuity)
        if boundary:
            self.buffer.clear()
            self.segment_id += 1
        current.update(
            observation_valid=True,
            segment_id=self.segment_id,
            reset_reason=boundary,
            delta_time_seconds=0.0
            if boundary
            else (int(row["timestamp_ms"]) - int(self.previous["timestamp_ms"])) / 1000,
        )
        self.buffer.append(current)
        self.previous = current
        features, base, lengths = make_window(
            list(self.buffer), self.model.config.context_length, self.mean, self.std
        )
        with torch.inference_mode():
            raw = float(
                last_valid(
                    self.model(
                        features.to(self.device), base.to(self.device), lengths.to(self.device)
                    ),
                    lengths.to(self.device),
                ).item()
            )
        fallback = not math.isfinite(raw) or raw <= 0
        return {
            "depth_m": float(row["student_depth_m"]) if fallback else raw,
            "raw_depth_m": raw if math.isfinite(raw) else None,
            "fallback": fallback,
            "reason": boundary,
            "segment_id": self.segment_id,
            "delta_time_seconds": current["delta_time_seconds"],
        }
