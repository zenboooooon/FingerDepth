"""教師maskと窓境界を確認する。"""

import pytest

from fingertip_depth.temporal_dataset import (
    TemporalWindowDataset,
    _mark_teacher_filter,
    normalization,
)
from fingertip_depth.temporal_inference import make_window


def row(frame, *, target=True, segment="s"):
    return {
        "split": "train",
        "session_id": "a",
        "sequence_id": "a",
        "segment_id": segment,
        "augmentation_variant": "identity",
        "fold_id": "f",
        "frame_index": frame,
        "timestamp_ms": frame * 17,
        "landmark_xy": [[0.5, 0.5]] * 4,
        "student_depth_m": 0.2 + frame * 0.01,
        "delta_time_seconds": 0 if frame == 0 else 0.017,
        "observation_valid": True,
        "target_depth_m": 0.2 if target else None,
        "target_valid": target,
        "target_rejection_reason": None,
    }


def test_unlabeled_observation_stays_in_history():
    rows = [row(0), row(1, target=False), row(2)]
    data = TemporalWindowDataset(rows, split="train", context_length=4, mean=0.2, std=0.1)
    assert len(data) == 2
    assert int(data[1]["valid_length"]) == 3
    assert data[1]["features"][1, 8] != 0
    assert normalization(rows)[0] == pytest.approx(0.21)
    rows[-1]["segment_id"] = "other"
    with pytest.raises(ValueError, match="boundary"):
        make_window(rows, 4, 0.2, 0.1)


def test_teacher_filter_does_not_change_observation():
    rows = [row(i) for i in range(7)]
    rows[3]["target_depth_m"] = 1.0
    _mark_teacher_filter(rows, {"max_depth_m": 0.8})
    assert not rows[3]["target_valid"]
    assert rows[3]["observation_valid"]
    assert (
        len(
            TemporalWindowDataset(rows, split="train", context_length=8, mean=0.2, std=0.1)[4][
                "features"
            ]
        )
        == 8
    )


def test_teacher_limit_and_missing_label_gap():
    rows = [row(i) for i in (0, 1, 2, 4, 5, 6)]
    rows[2]["target_depth_m"] = 0.8
    rows[3]["target_depth_m"] = 0.7
    _mark_teacher_filter(rows, {"max_depth_m": 0.8, "min_neighbors": 3})
    assert rows[2]["target_rejection_reason"] == "depth_limit"
    # 3番frameに教師がなく、4番frameの近傍は別の教師連続区間です。
    assert rows[3]["target_valid"]
