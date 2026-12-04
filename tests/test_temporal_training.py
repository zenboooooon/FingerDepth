"""checkpointの構成・正規化・重みの復元を確認する。"""

import torch

from fingertip_depth.temporal_inference import ContinuityConfig
from fingertip_depth.temporal_model import TemporalDepthTransformer, TemporalModelConfig
from fingertip_depth.temporal_training import (
    TemporalTrainingConfig,
    _save,
    load_temporal_checkpoint,
)


def test_checkpoint_round_trip(tmp_path):
    config = TemporalModelConfig(
        context_length=2, d_model=16, num_heads=4, feedforward_dim=32, dropout=0
    )
    model = TemporalDepthTransformer(config).eval()
    optimizer = torch.optim.AdamW(model.parameters())
    cache = tmp_path / "dataset_manifest.json"
    cache.write_text("{}")
    checkpoint = tmp_path / "checkpoint.pt"
    _save(
        checkpoint,
        model=model,
        optimizer=optimizer,
        model_config=config,
        training_config=TemporalTrainingConfig(),
        mean=0.2,
        std=0.1,
        continuity=ContinuityConfig(),
        cache_manifest=cache,
        epoch=1,
        validation={"macro_mae_m": 0.1},
    )
    restored, state = load_temporal_checkpoint(checkpoint)
    features = torch.randn(1, 2, 10)
    base = torch.ones(1, 2) * 0.2
    lengths = torch.tensor([2])
    assert torch.equal(model(features, base, lengths), restored(features, base, lengths))
    assert state["normalization"]["student_depth_mean_m"] == 0.2
    assert state["continuity"] == ContinuityConfig().as_dict()


def test_train_and_evaluate_small_cache(tmp_path):
    import json

    from fingertip_depth.temporal_dataset import FORMAT, VERSION
    from fingertip_depth.temporal_evaluation import evaluate
    from fingertip_depth.temporal_training import train
    from fingertip_depth.video_cache import sha256_file

    cache = tmp_path / "cache"
    cache.mkdir()
    rows = []
    for split, sequence in (("train", "t"), ("validation", "v")):
        for frame in range(6):
            rows.append(
                {
                    "split": split,
                    "session_id": sequence,
                    "sequence_id": sequence,
                    "segment_id": f"{sequence}:0",
                    "augmentation_variant": "identity",
                    "fold_id": "f",
                    "frame_index": frame,
                    "timestamp_ms": frame * 20,
                    "handedness": "Right",
                    "hand_count": 1,
                    "landmark_xy": [[0.5, 0.5]] * 4,
                    "student_depth_m": 0.2 + 0.01 * frame,
                    "delta_time_seconds": 0 if frame == 0 else 0.02,
                    "observation_valid": True,
                    "target_depth_m": 0.21 + 0.01 * frame,
                    "target_valid": True,
                    "target_rejection_reason": None,
                    "student_checkpoint_sha256": "0" * 64,
                }
            )
    data = cache / "observations.jsonl"
    data.write_text("".join(json.dumps(row) + "\n" for row in rows))
    manifest = cache / "dataset_manifest.json"
    manifest.write_text(
        json.dumps(
            {
                "format": FORMAT,
                "format_version": VERSION,
                "observations_path": str(data),
                "observations_sha256": sha256_file(data),
                "audit": {"evaluation_scope": "synthetic test"},
            }
        )
    )
    config = tmp_path / "config.toml"
    config.write_text(f'''[[sequences]]
sequence_id = "t"
[output]
cache_dir = "{cache}"
runs_dir = "{tmp_path / "runs"}"
[model]
context_length = 3
d_model = 16
num_layers = 1
num_heads = 4
feedforward_dim = 32
dropout = 0.0
[training]
epochs = 2
batch_size = 4
''')
    run_path = train(config)
    report_path = evaluate(run_path)
    report = json.loads(report_path.read_text())
    assert report["target_valid_count"] == 6
    assert report["metrics"]["filtered"]["micro"]["student"]["count"] == 6
    assert (report_path.parent / "predictions.csv").is_file()
