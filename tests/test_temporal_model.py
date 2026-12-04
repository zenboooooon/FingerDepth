"""因果maskとpaddingの境界を確認する。"""

import torch

from fingertip_depth.temporal_model import TemporalDepthTransformer, TemporalModelConfig


def test_initial_depth_and_causality_and_padding():
    torch.manual_seed(1)
    model = TemporalDepthTransformer(
        TemporalModelConfig(
            context_length=4, d_model=16, num_heads=4, feedforward_dim=32, dropout=0
        )
    ).eval()
    features = torch.randn(1, 4, 10)
    base = torch.rand(1, 4) + 0.1
    lengths = torch.tensor([4])
    assert torch.equal(model(features, base, lengths), base)
    with torch.no_grad():
        model.head[-1].weight.fill_(0.05)
    before = model(features, base, lengths)
    changed = features.clone()
    changed[:, 2:] += 9
    assert torch.allclose(before[:, :2], model(changed, base, lengths)[:, :2], atol=1e-6)
    one = torch.tensor([1])
    padded = features.clone()
    padded[:, 1:] += 100
    assert torch.allclose(
        model(features, base, one)[:, 0], model(padded, base, one)[:, 0], atol=1e-6
    )
    assert torch.isfinite(model(padded, base, one)).all()
