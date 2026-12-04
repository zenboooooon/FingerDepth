"""時系列補正モデルの学習とcheckpoint保存。"""

from __future__ import annotations

import hashlib
import json
import math
import platform
import random
from dataclasses import asdict, dataclass, replace
from pathlib import Path

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

from .temporal_dataset import (
    TemporalWindowDataset,
    build_cache,
    load_cache,
    normalization,
    read_config,
    resolve_path,
)
from .temporal_inference import ContinuityConfig
from .temporal_model import TemporalDepthTransformer, TemporalModelConfig, last_valid
from .video_cache import sha256_file


@dataclass(frozen=True)
class TemporalTrainingConfig:
    epochs: int = 50
    batch_size: int = 128
    learning_rate: float = 3e-4
    weight_decay: float = 1e-2
    huber_delta_m: float = 0.01
    patience: int = 8
    gradient_clip: float = 1.0
    seed: int = 20261013
    num_workers: int = 0

    def __post_init__(self) -> None:
        if (
            self.epochs < 1
            or self.batch_size < 1
            or self.patience < 0
            or min(self.learning_rate, self.huber_delta_m, self.gradient_clip) <= 0
        ):
            raise ValueError("invalid temporal training settings")


def _evaluate(model: TemporalDepthTransformer, loader: DataLoader, device: str) -> dict:
    errors: dict[str, list[float]] = {}
    model.eval()
    with torch.inference_mode():
        for batch in loader:
            features, base, lengths = (
                batch[key].to(device) for key in ("features", "base_depth_m", "valid_length")
            )
            prediction = last_valid(model(features, base, lengths), lengths).cpu().tolist()
            for sequence, pred, target in zip(
                batch["sequence_id"], prediction, batch["target_depth_m"].tolist(), strict=True
            ):
                errors.setdefault(sequence, []).append(abs(pred - target))
    if not errors:
        raise ValueError("validation has no labeled windows")
    per_sequence = {key: sum(values) / len(values) for key, values in errors.items()}
    return {
        "macro_mae_m": sum(per_sequence.values()) / len(per_sequence),
        "micro_mae_m": sum(map(sum, errors.values())) / sum(map(len, errors.values())),
        "per_sequence_mae_m": per_sequence,
    }


def _save(
    path: Path,
    *,
    model: TemporalDepthTransformer,
    optimizer: torch.optim.Optimizer,
    model_config: TemporalModelConfig,
    training_config: TemporalTrainingConfig,
    mean: float,
    std: float,
    continuity: ContinuityConfig,
    cache_manifest: Path,
    epoch: int,
    validation: dict,
    student_checkpoints: list[str] | None = None,
    split_sha256: str | None = None,
) -> None:
    torch.save(
        {
            "format": "fingertip-depth-temporal-checkpoint",
            "format_version": 1,
            "model_config": model_config.as_dict(),
            "training_config": asdict(training_config),
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "normalization": {"student_depth_mean_m": mean, "student_depth_std_m": std},
            "continuity": continuity.as_dict(),
            "cache_manifest_sha256": sha256_file(cache_manifest),
            "cache_manifest_path": str(cache_manifest),
            "student_checkpoint_sha256": student_checkpoints or [],
            "split_sha256": split_sha256,
            "epoch": epoch,
            "validation": validation,
        },
        path,
    )


def load_temporal_checkpoint(
    path: Path, *, device: str = "cpu"
) -> tuple[TemporalDepthTransformer, dict]:
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    if (
        checkpoint.get("format") != "fingertip-depth-temporal-checkpoint"
        or checkpoint.get("format_version") != 1
    ):
        raise ValueError("unsupported temporal checkpoint")
    model = TemporalDepthTransformer(TemporalModelConfig(**checkpoint["model_config"]))
    model.load_state_dict(checkpoint["model_state_dict"], strict=True)
    model.to(device).eval()
    return model, checkpoint


def train(
    config_path: Path,
    *,
    device: str = "cpu",
    seed: int | None = None,
    context_length: int | None = None,
    num_workers: int | None = None,
) -> Path:
    config_path = config_path.resolve()
    config = read_config(config_path)
    cache_manifest = resolve_path(config["output"]["cache_dir"]) / "dataset_manifest.json"
    if not cache_manifest.is_file():
        raise FileNotFoundError("build the temporal cache first")
    manifest, rows = load_cache(cache_manifest)
    if manifest.get("fingerprint"):
        build_cache(config_path, device=device)
    model_config = TemporalModelConfig(**config.get("model", {}))
    train_config = TemporalTrainingConfig(**config.get("training", {}))
    if seed is not None:
        train_config = replace(train_config, seed=seed)
    if num_workers is not None:
        train_config = replace(train_config, num_workers=num_workers)
    if context_length is not None:
        model_config = replace(model_config, context_length=context_length)
    continuity = ContinuityConfig(**config.get("continuity", {}))
    mean, std = normalization(rows)
    student_checkpoints = sorted({row["student_checkpoint_sha256"] for row in rows})
    assignments = sorted(
        (item["session_id"], item["sequence_id"], item["split"])
        for item in manifest["audit"].get("sequences", [])
    )
    split_sha256 = hashlib.sha256(json.dumps(assignments).encode()).hexdigest()
    train_data = TemporalWindowDataset(
        rows, split="train", context_length=model_config.context_length, mean=mean, std=std
    )
    val_data = TemporalWindowDataset(
        rows, split="validation", context_length=model_config.context_length, mean=mean, std=std
    )
    if not train_data or not val_data:
        raise ValueError("train and validation both require valid labeled windows")
    random.seed(train_config.seed)
    torch.manual_seed(train_config.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(train_config.seed)
    model = TemporalDepthTransformer(model_config).to(device)
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=train_config.learning_rate, weight_decay=train_config.weight_decay
    )
    train_loader = DataLoader(
        train_data,
        batch_size=train_config.batch_size,
        shuffle=True,
        generator=torch.Generator().manual_seed(train_config.seed),
        num_workers=train_config.num_workers,
        persistent_workers=train_config.num_workers > 0,
        pin_memory=device.startswith("cuda"),
    )
    val_loader = DataLoader(
        val_data,
        batch_size=train_config.batch_size,
        num_workers=train_config.num_workers,
        persistent_workers=train_config.num_workers > 0,
        pin_memory=device.startswith("cuda"),
    )
    run_id = hashlib.sha256(
        json.dumps(
            {
                "cache": sha256_file(cache_manifest),
                "config": sha256_file(config_path),
                "model": model_config.as_dict(),
                "training": asdict(train_config),
            },
            sort_keys=True,
        ).encode()
    ).hexdigest()[:16]
    output = resolve_path(config["output"]["runs_dir"]) / run_id
    if output.exists():
        raise FileExistsError(f"run already exists: {output}")
    output.mkdir(parents=True)
    history = []
    best, best_epoch, stale = math.inf, 0, 0
    for epoch in range(1, train_config.epochs + 1):
        model.train()
        losses = []
        for batch in train_loader:
            features, base, lengths, target = (
                batch[key].to(device)
                for key in ("features", "base_depth_m", "valid_length", "target_depth_m")
            )
            optimizer.zero_grad(set_to_none=True)
            prediction = last_valid(model(features, base, lengths), lengths)
            loss = F.huber_loss(prediction, target, delta=train_config.huber_delta_m)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), train_config.gradient_clip)
            optimizer.step()
            losses.append(float(loss.item()))
        validation = _evaluate(model, val_loader, device)
        history.append(
            {
                "epoch": epoch,
                "train_huber_loss": sum(losses) / len(losses),
                "validation": validation,
            }
        )
        _save(
            output / "last_checkpoint.pt",
            model=model,
            optimizer=optimizer,
            model_config=model_config,
            training_config=train_config,
            mean=mean,
            std=std,
            continuity=continuity,
            cache_manifest=cache_manifest,
            epoch=epoch,
            validation=validation,
            student_checkpoints=student_checkpoints,
            split_sha256=split_sha256,
        )
        if validation["macro_mae_m"] < best:
            best, best_epoch, stale = validation["macro_mae_m"], epoch, 0
            _save(
                output / "best_checkpoint.pt",
                model=model,
                optimizer=optimizer,
                model_config=model_config,
                training_config=train_config,
                mean=mean,
                std=std,
                continuity=continuity,
                cache_manifest=cache_manifest,
                epoch=epoch,
                validation=validation,
                student_checkpoints=student_checkpoints,
                split_sha256=split_sha256,
            )
        else:
            stale += 1
        if stale >= train_config.patience:
            break
    (output / "history.json").write_text(json.dumps(history, indent=2) + "\n")
    run = {
        "format": "fingertip-depth-temporal-training",
        "format_version": 1,
        "config_path": str(config_path),
        "config_sha256": sha256_file(config_path),
        "dataset_manifest_path": str(cache_manifest),
        "dataset_manifest_sha256": sha256_file(cache_manifest),
        "best_checkpoint": str(output / "best_checkpoint.pt"),
        "best_checkpoint_sha256": sha256_file(output / "best_checkpoint.pt"),
        "last_checkpoint": str(output / "last_checkpoint.pt"),
        "last_checkpoint_sha256": sha256_file(output / "last_checkpoint.pt"),
        "model": model_config.as_dict(),
        "training": asdict(train_config),
        "normalization": {"student_depth_mean_m": mean, "student_depth_std_m": std},
        "continuity": continuity.as_dict(),
        "student_checkpoint_sha256": student_checkpoints,
        "split_sha256": split_sha256,
        "implementation_sha256": {
            name: sha256_file(Path(__file__).parent / name)
            for name in (
                "temporal_training.py",
                "temporal_evaluation.py",
                "temporal_model.py",
                "temporal_inference.py",
            )
        },
        "best_epoch": best_epoch,
        "best_validation_macro_mae_m": best,
        "data_audit": manifest["audit"],
        "environment": {
            "python": platform.python_version(),
            "torch": torch.__version__,
            "device": device,
        },
        "evaluation_scope": manifest["audit"]["evaluation_scope"],
    }
    path = output / "run_manifest.json"
    path.write_text(json.dumps(run, indent=2) + "\n")
    return path
