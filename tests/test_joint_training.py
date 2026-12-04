"""共同学習でStudent深度への勾配経路を確認する。"""

import torch

from fingertip_depth.joint_training import _input_windows
from fingertip_depth.temporal_model import TemporalDepthTransformer, TemporalModelConfig, last_valid


def test_live_student_depth_reaches_temporal_loss():
    depth = torch.tensor([0.2, 0.3, 0.4], requires_grad=True)
    xy = torch.zeros((3, 4, 2))
    delta = torch.tensor([0.0, 0.02, 0.02])
    positions = torch.tensor([1, 2])
    features, base, lengths = _input_windows(
        depth, xy, delta, positions, context_length=3, mean=0.2, std=0.1
    )
    model = TemporalDepthTransformer(
        TemporalModelConfig(context_length=3, d_model=16, num_heads=4, feedforward_dim=32)
    )
    prediction = last_valid(model(features, base, lengths), lengths)
    prediction.sum().backward()
    assert depth.grad is not None
    assert depth.grad[1] != 0
    assert depth.grad[2] != 0
    assert features.shape == (2, 3, 10)
    assert lengths.tolist() == [2, 3]
