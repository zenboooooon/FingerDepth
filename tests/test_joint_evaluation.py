"""再学習後の動画順比較で履歴と共通フレーム集合を確認する。"""

import pytest

from fingertip_depth.joint_evaluation import _replay_sequence, _summarize
from fingertip_depth.temporal_inference import ContinuityConfig
from fingertip_depth.temporal_model import TemporalDepthTransformer, TemporalModelConfig


def test_replay_keeps_teacher_invalid_history_and_uses_shared_frames():
    rows = []
    for frame in range(6):
        rows.append(
            {
                "sequence_id": "v",
                "session_id": "v",
                "split": "validation",
                "augmentation_variant": "identity",
                "fold_id": "f",
                "frame_index": frame,
                "timestamp_ms": 20 * frame,
                "hand_count": 1,
                "handedness": "Right",
                "landmark_xy": [[0.5, 0.5]] * 4,
                "student_depth_m": 0.2 + 0.02 * frame,
                "observation_valid": True,
                "reset_reason": "start" if frame == 0 else None,
                "segment_id": "v:0",
                "target_depth_m": 0.21 + 0.02 * frame,
                "target_valid": frame != 1,
                "target_rejection_reason": "teacher_spike" if frame == 1 else None,
            }
        )
    model = TemporalDepthTransformer(
        TemporalModelConfig(
            context_length=4, d_model=16, num_layers=1, num_heads=4, feedforward_dim=32, dropout=0
        )
    ).eval()
    predictions, timings = _replay_sequence(
        rows,
        {frame: 0.21 + 0.02 * frame for frame in range(6) if frame != 3},
        model,
        mean=0.25,
        std=0.1,
        continuity=ContinuityConfig(),
        device="cpu",
    )
    assert len(timings) == 5
    assert predictions[2]["joint_history_length"] == 3
    assert predictions[2]["fine_tuned_ema_depth_m"] == pytest.approx(0.2308)
    assert predictions[2]["joint_temporal_depth_m"] == pytest.approx(0.25)
    assert predictions[3]["joint_observation_valid"] is False
    assert predictions[4]["joint_reset_reason"] == "start"
    assert predictions[4]["joint_history_length"] == 1
    assert predictions[3]["comparison_valid"] is False
    metrics = _summarize(predictions, model.config.context_length)
    assert metrics["filtered"]["shared_frame_count"] == 4
    assert metrics["all_finite_teacher"]["shared_frame_count"] == 5
    assert {value["count"] for value in metrics["filtered"]["micro"].values()} == {4}
    assert {value["count"] for value in metrics["movement"].values()} == {1}
