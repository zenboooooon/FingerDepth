"""逐次と窓処理の同一性、境界のリセットを確認する。"""

import pytest
import torch

from fingertip_depth.temporal_inference import ContinuityConfig, TemporalDepthPredictor, make_window
from fingertip_depth.temporal_model import TemporalDepthTransformer, TemporalModelConfig, last_valid


def row(frame, depth=0.2):
    return {
        "split": "test",
        "session_id": "a",
        "sequence_id": "a",
        "augmentation_variant": "identity",
        "fold_id": "f",
        "frame_index": frame,
        "timestamp_ms": frame * 20,
        "handedness": "Right",
        "hand_count": 1,
        "landmark_xy": [[0.5, 0.5]] * 4,
        "student_depth_m": depth,
    }


def test_stream_matches_window_and_resets():
    model = TemporalDepthTransformer(
        TemporalModelConfig(
            context_length=4, d_model=16, num_heads=4, feedforward_dim=32, dropout=0
        )
    ).eval()
    with torch.no_grad():
        model.head[-1].weight.fill_(0.01)
    predictor = TemporalDepthPredictor(model, mean=0.2, std=0.1, continuity=ContinuityConfig())
    history = []
    for i in range(3):
        source = row(i)
        result = predictor.predict(source)
        history.append(
            {
                **source,
                "observation_valid": True,
                "segment_id": result["segment_id"],
                "delta_time_seconds": result["delta_time_seconds"],
            }
        )
        features, base, lengths = make_window(history, 4, 0.2, 0.1)
        expected = last_valid(model(features, base, lengths), lengths).item()
        assert result["raw_depth_m"] == pytest.approx(expected)
    assert predictor.predict(row(3, depth=None))["depth_m"] is None
    assert predictor.predict(row(4))["reason"] == "start"
