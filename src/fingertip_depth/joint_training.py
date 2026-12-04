"""Studentと時系列Transformerを画像から同時に微調整する。"""

from __future__ import annotations

import hashlib
import json
import math
import platform
import random
import tomllib
from dataclasses import asdict, dataclass, replace
from pathlib import Path

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

from .joint_dataset import JointChunkDataset
from .joint_image_cache import build_joint_image_cache
from .student_inference import load_student_checkpoint
from .student_model import FingertipDepthStudent, StudentModelConfig
from .student_training import StudentTrainingConfig, _build_optimizer, _state_dict_sha256
from .temporal_dataset import build_cache, load_cache, read_config, resolve_path
from .temporal_inference import ContinuityConfig
from .temporal_model import TemporalDepthTransformer, TemporalModelConfig, last_valid
from .temporal_training import load_temporal_checkpoint
from .video_cache import sha256_file

FORMAT = "fingertip-depth-temporal-joint-checkpoint"
VERSION = 1


@dataclass(frozen=True)
class JointTrainingConfig:
    epochs: int = 5
    block_size: int = 8
    num_workers: int = 4
    encoder_learning_rate: float = 3e-6
    student_learning_rate: float = 3e-5
    temporal_learning_rate: float = 1e-4
    weight_decay: float = 0.01
    huber_delta_m: float = 0.01
    student_loss: str = "huber"
    student_loss_weight: float = 0.25
    gradient_clip: float = 1.0
    patience: int = 2
    seed: int = 20261014

    def __post_init__(self) -> None:
        if min(self.epochs, self.block_size) < 1 or self.num_workers < 0 or self.patience < 0:
            raise ValueError("invalid joint epoch, block, worker or patience count")
        if self.student_loss not in {"huber", "mse"}:
            raise ValueError("student_loss must be huber or mse")
        if (
            min(
                self.encoder_learning_rate,
                self.student_learning_rate,
                self.temporal_learning_rate,
                self.huber_delta_m,
                self.gradient_clip,
            )
            <= 0
            or self.weight_decay < 0
            or self.student_loss_weight < 0
        ):
            raise ValueError("invalid joint optimization settings")


def _input_windows(
    depths: torch.Tensor,
    xy: torch.Tensor,
    delta_seconds: torch.Tensor,
    positions: torch.Tensor,
    *,
    context_length: int,
    mean: float,
    std: float,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """ライブStudent出力から因果窓を作り、勾配を切らずに渡す。"""
    features = []
    bases = []
    lengths = []
    for position in positions.tolist():
        start = max(0, position - context_length + 1)
        length = position - start + 1
        token = torch.cat(
            (
                xy[start : position + 1].reshape(length, 8),
                ((depths[start : position + 1] - mean) / std).unsqueeze(1),
                delta_seconds[start : position + 1].unsqueeze(1),
            ),
            dim=1,
        )
        features.append(F.pad(token, (0, 0, 0, context_length - length)))
        bases.append(F.pad(depths[start : position + 1], (0, context_length - length)))
        lengths.append(length)
    return (
        torch.stack(features),
        torch.stack(bases),
        torch.tensor(lengths, dtype=torch.long, device=depths.device),
    )


def _forward(
    student: FingertipDepthStudent,
    student_config: StudentTrainingConfig,
    temporal: TemporalDepthTransformer,
    batch: dict,
    *,
    mean: float,
    std: float,
    device: str,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    image = batch["images_uint8"].to(device, non_blocking=True).float().div_(255)
    image.sub_(torch.tensor(student_config.image_mean, device=device)[None, :, None, None])
    image.div_(torch.tensor(student_config.image_std, device=device)[None, :, None, None])
    xy = batch["landmark_xy"].to(device, non_blocking=True)
    delta = batch["delta_time_seconds"].to(device, non_blocking=True)
    positions = batch["target_positions"].to(device, non_blocking=True)
    target = batch["target_depth_m"].to(device, non_blocking=True)
    with torch.autocast(
        device_type=torch.device(device).type,
        dtype=torch.bfloat16,
        enabled=student_config.precision == "bfloat16" and device.startswith("cuda"),
    ):
        depth = student(image, xy).float()
    features, base, lengths = _input_windows(
        depth,
        xy,
        delta,
        positions,
        context_length=temporal.config.context_length,
        mean=mean,
        std=std,
    )
    corrected = last_valid(temporal(features, base, lengths), lengths)
    return corrected, depth[positions], target


def _validate(
    student: FingertipDepthStudent,
    student_config: StudentTrainingConfig,
    temporal: TemporalDepthTransformer,
    loader: DataLoader,
    *,
    mean: float,
    std: float,
    device: str,
) -> dict:
    student.eval()
    temporal.eval()
    errors: dict[str, dict[str, list[float]]] = {}
    with torch.inference_mode():
        for batch in loader:
            corrected, depth, target = _forward(
                student, student_config, temporal, batch, mean=mean, std=std, device=device
            )
            sequence = batch["sequence_id"]
            record = errors.setdefault(sequence, {"joint": [], "student": []})
            record["joint"].extend((corrected - target).abs().cpu().tolist())
            record["student"].extend((depth - target).abs().cpu().tolist())
    if not errors:
        raise ValueError("validation has no labeled chunks")
    per_sequence = {
        sequence: {method: sum(values) / len(values) for method, values in methods.items()}
        for sequence, methods in errors.items()
    }
    return {
        "macro_mae_m": sum(item["joint"] for item in per_sequence.values()) / len(per_sequence),
        "student_macro_mae_m": sum(item["student"] for item in per_sequence.values())
        / len(per_sequence),
        "per_sequence_mae_m": per_sequence,
        "target_count": sum(len(item["joint"]) for item in errors.values()),
    }


def _save(
    path: Path,
    *,
    student: FingertipDepthStudent,
    student_config: StudentTrainingConfig,
    temporal: TemporalDepthTransformer,
    optimizer: torch.optim.Optimizer,
    training: JointTrainingConfig,
    mean: float,
    std: float,
    continuity: ContinuityConfig,
    cache_manifest: Path,
    initial_student_path: Path | None,
    initial_student_sha256: str | None,
    initial_temporal_sha256: str | None,
    cache_student_sha256: str,
    initialization: dict[str, str],
    epoch: int,
    validation: dict,
) -> None:
    torch.save(
        {
            "format": FORMAT,
            "format_version": VERSION,
            "student_state_dict": student.state_dict(),
            "student_model_config": student.config.as_dict(),
            "student_training_config": student_config.as_dict(),
            "temporal_model_config": temporal.config.as_dict(),
            "temporal_state_dict": temporal.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "joint_training_config": asdict(training),
            "normalization": {"student_depth_mean_m": mean, "student_depth_std_m": std},
            "continuity": continuity.as_dict(),
            "cache_manifest_path": str(cache_manifest),
            "cache_manifest_sha256": sha256_file(cache_manifest),
            "initial_student_checkpoint_path": str(initial_student_path)
            if initial_student_path is not None
            else None,
            "initial_student_checkpoint_sha256": initial_student_sha256,
            "initial_temporal_checkpoint_sha256": initial_temporal_sha256,
            "cache_student_checkpoint_sha256": cache_student_sha256,
            "initialization": initialization,
            "epoch": epoch,
            "validation": validation,
        },
        path,
    )


def load_joint_checkpoint(
    path: Path, *, device: str = "cpu"
) -> tuple[FingertipDepthStudent, StudentTrainingConfig, TemporalDepthTransformer, dict]:
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    if checkpoint.get("format") != FORMAT or checkpoint.get("format_version") != VERSION:
        raise ValueError("unsupported joint checkpoint")
    if "student_model_config" in checkpoint:
        model_raw = dict(checkpoint["student_model_config"])
        model_raw.pop("landmark_names", None)
        model_raw["pretrained_image_encoder"] = False
        student = FingertipDepthStudent(StudentModelConfig(**model_raw), initial_depth_bias_m=0).to(
            device
        )
        student_config = StudentTrainingConfig(**checkpoint["student_training_config"])
    else:
        student, student_config, _, _ = load_student_checkpoint(
            Path(checkpoint["initial_student_checkpoint_path"]),
            device=device,
            expected_sha256=checkpoint["initial_student_checkpoint_sha256"],
        )
    student.load_state_dict(checkpoint["student_state_dict"], strict=True)
    temporal = TemporalDepthTransformer(TemporalModelConfig(**checkpoint["temporal_model_config"]))
    temporal.load_state_dict(checkpoint["temporal_state_dict"], strict=True)
    return student.eval(), student_config, temporal.to(device).eval(), checkpoint


def train_joint(config_path: Path, *, device: str = "cpu") -> Path:
    config_path = config_path.resolve()
    with config_path.open("rb") as source:
        config = tomllib.load(source)
    training = JointTrainingConfig(**config.get("training", {}))
    base_config_path = resolve_path(config["source"]["temporal_config"])
    base_config = read_config(base_config_path)
    cache_manifest = resolve_path(base_config["output"]["cache_dir"]) / "dataset_manifest.json"
    if not cache_manifest.is_file():
        raise FileNotFoundError("build the temporal observation cache first")
    build_cache(base_config_path, device=device)
    manifest, rows = load_cache(cache_manifest)
    cache_sha = sha256_file(cache_manifest)
    initialization = {
        "student": config.get("initialization", {}).get("student", "checkpoint"),
        "temporal": config.get("initialization", {}).get("temporal", "checkpoint"),
    }
    if any(value not in {"checkpoint", "random"} for value in initialization.values()):
        raise ValueError("initialization must be checkpoint or random")
    cache_student_hashes = {row["student_checkpoint_sha256"] for row in rows}
    if len(cache_student_hashes) != 1:
        raise ValueError("joint cache must have one reference Student checkpoint")
    cache_student_sha = next(iter(cache_student_hashes))
    random.seed(training.seed)
    torch.manual_seed(training.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(training.seed)

    architecture_config_path = None
    initial_student_path = None
    initial_student_sha = None
    if initialization["student"] == "random":
        architecture_config_path = resolve_path(config["source"]["student_architecture_config"])
        with architecture_config_path.open("rb") as source:
            student_source = tomllib.load(source)["training"]
        model_raw = dict(student_source["model"])
        model_raw["pretrained_image_encoder"] = False
        student_config = StudentTrainingConfig(**student_source["optimizer"])
        train_targets = [
            float(row["target_depth_m"])
            for row in rows
            if row["split"] == "train" and row["target_valid"]
        ]
        if not train_targets:
            raise ValueError("random initialization requires train targets")
        mean = math.fsum(train_targets) / len(train_targets)
        std = math.sqrt(
            math.fsum((value - mean) ** 2 for value in train_targets) / len(train_targets)
        )
        if not math.isfinite(std) or std <= 0:
            raise ValueError("random initialization requires nonzero train target variance")
        student = FingertipDepthStudent(
            StudentModelConfig(**model_raw), initial_depth_bias_m=mean
        ).to(device)
    else:
        initial_student_path = resolve_path(config["source"]["student_checkpoint"])
        student, student_config, initial_student_sha, _ = load_student_checkpoint(
            initial_student_path, device=device
        )
        if initial_student_sha != cache_student_sha:
            raise ValueError("joint Student differs from cached observation provenance")

    initial_temporal_path = None
    initial_temporal_sha = None
    continuity = ContinuityConfig(**base_config.get("continuity", {}))
    if initialization["temporal"] == "random":
        temporal = TemporalDepthTransformer(TemporalModelConfig(**base_config["model"])).to(device)
        if initialization["student"] != "random":
            raise ValueError("random Temporal currently requires random Student")
    else:
        initial_temporal_path = resolve_path(config["source"]["temporal_checkpoint"])
        initial_temporal_sha = sha256_file(initial_temporal_path)
        temporal, temporal_state = load_temporal_checkpoint(initial_temporal_path, device=device)
        if temporal_state["cache_manifest_sha256"] != cache_sha:
            raise ValueError("initial Temporal checkpoint differs from the observation cache")
        if initialization["student"] == "random":
            raise ValueError("random Student currently requires random Temporal")
        mean = temporal_state["normalization"]["student_depth_mean_m"]
        std = temporal_state["normalization"]["student_depth_std_m"]
        if continuity.as_dict() != ContinuityConfig(**temporal_state["continuity"]).as_dict():
            raise ValueError("initial Temporal continuity differs from cache configuration")
    student.image_encoder.requires_grad_(True)
    if not all(parameter.requires_grad for parameter in student.image_encoder.parameters()):
        raise ValueError("Student image encoder is still frozen")
    image_cache_path = build_joint_image_cache(
        rows,
        observations_sha256=manifest["observations_sha256"],
        image_size=student_config.image_size,
        output_dir=resolve_path(config["output"]["image_cache_dir"]),
    )
    print(json.dumps({"image_cache": str(image_cache_path)}), flush=True)
    train_data = JointChunkDataset(
        rows,
        split="train",
        context_length=temporal.config.context_length,
        block_size=training.block_size,
        image_size=student_config.image_size,
        image_cache_path=image_cache_path,
    )
    validation_data = JointChunkDataset(
        rows,
        split="validation",
        context_length=temporal.config.context_length,
        block_size=training.block_size,
        image_size=student_config.image_size,
        image_cache_path=image_cache_path,
    )
    if not train_data or not validation_data:
        raise ValueError("joint train and validation require labeled chunks")
    train_loader = DataLoader(
        train_data,
        batch_size=None,
        shuffle=True,
        generator=torch.Generator().manual_seed(training.seed),
        num_workers=training.num_workers,
        persistent_workers=training.num_workers > 0,
        pin_memory=device.startswith("cuda"),
    )
    validation_loader = DataLoader(
        validation_data,
        batch_size=None,
        num_workers=training.num_workers,
        persistent_workers=training.num_workers > 0,
        pin_memory=device.startswith("cuda"),
    )
    optimizer = _build_optimizer(
        student,
        replace(
            student_config,
            encoder_learning_rate=training.encoder_learning_rate,
            head_learning_rate=training.student_learning_rate,
            weight_decay=training.weight_decay,
            freeze_image_encoder=False,
        ),
    )
    temporal_groups: dict[float, list[torch.nn.Parameter]] = {0.0: [], training.weight_decay: []}
    for name, parameter in temporal.named_parameters():
        if parameter.requires_grad:
            decay = 0.0 if parameter.ndim <= 1 or name.endswith(".bias") else training.weight_decay
            temporal_groups[decay].append(parameter)
    for decay, parameters in temporal_groups.items():
        if parameters:
            optimizer.add_param_group(
                {
                    "params": parameters,
                    "lr": training.temporal_learning_rate,
                    "weight_decay": decay,
                }
            )
    implementation = {
        name: sha256_file(Path(__file__).parent / name)
        for name in (
            "joint_training.py",
            "joint_dataset.py",
            "joint_image_cache.py",
            "temporal_model.py",
            "student_inference.py",
        )
    }
    run_id = hashlib.sha256(
        json.dumps(
            {
                "joint_config_sha256": sha256_file(config_path),
                "base_config_sha256": sha256_file(base_config_path),
                "cache_sha256": cache_sha,
                "initial_student_sha256": initial_student_sha,
                "initial_temporal_sha256": initial_temporal_sha,
                "architecture_config_sha256": sha256_file(architecture_config_path)
                if architecture_config_path is not None
                else None,
                "initialization": initialization,
                "implementation_sha256": implementation,
            },
            sort_keys=True,
        ).encode()
    ).hexdigest()[:16]
    output = resolve_path(config["output"]["runs_dir"]) / run_id
    if output.exists():
        raise FileExistsError(f"joint run already exists: {output}")
    output.mkdir(parents=True)
    initial_encoder_sha = _state_dict_sha256(student.image_encoder)
    baseline = _validate(
        student,
        student_config,
        temporal,
        validation_loader,
        mean=mean,
        std=std,
        device=device,
    )
    print(json.dumps({"epoch": 0, "validation": baseline}), flush=True)
    history = []
    best, best_epoch, best_encoder_sha, stale = math.inf, 0, None, 0
    for epoch in range(1, training.epochs + 1):
        student.train()
        temporal.train()
        total_loss, total_targets, first_encoder_grad = 0.0, 0, None
        for batch in train_loader:
            optimizer.zero_grad(set_to_none=True)
            corrected, depth, target = _forward(
                student, student_config, temporal, batch, mean=mean, std=std, device=device
            )
            joint_loss = F.huber_loss(corrected, target, delta=training.huber_delta_m)
            student_loss = (
                F.mse_loss(depth, target)
                if training.student_loss == "mse"
                else F.huber_loss(depth, target, delta=training.huber_delta_m)
            )
            loss = joint_loss + training.student_loss_weight * student_loss
            if not torch.isfinite(loss):
                raise ValueError("non-finite joint loss")
            loss.backward()
            if first_encoder_grad is None:
                grad_norm = next(
                    (
                        float(parameter.grad.norm().item())
                        for parameter in student.image_encoder.parameters()
                        if parameter.grad is not None and parameter.grad.norm().item() > 0
                    ),
                    0.0,
                )
                if grad_norm > 0:
                    first_encoder_grad = grad_norm
            torch.nn.utils.clip_grad_norm_(
                [
                    parameter
                    for parameter in (*student.parameters(), *temporal.parameters())
                    if parameter.requires_grad
                ],
                training.gradient_clip,
            )
            optimizer.step()
            count = int(target.numel())
            total_loss += float(loss.item()) * count
            total_targets += count
        if first_encoder_grad is None:
            raise ValueError("Student image encoder received no gradient")
        validation = _validate(
            student,
            student_config,
            temporal,
            validation_loader,
            mean=mean,
            std=std,
            device=device,
        )
        record = {
            "epoch": epoch,
            "train_loss": total_loss / total_targets,
            "train_target_count": total_targets,
            "first_encoder_grad_norm": first_encoder_grad,
            "validation": validation,
        }
        history.append(record)
        print(json.dumps(record), flush=True)
        _save(
            output / "last_checkpoint.pt",
            student=student,
            student_config=student_config,
            temporal=temporal,
            optimizer=optimizer,
            training=training,
            mean=mean,
            std=std,
            continuity=continuity,
            cache_manifest=cache_manifest,
            initial_student_path=initial_student_path,
            initial_student_sha256=initial_student_sha,
            initial_temporal_sha256=initial_temporal_sha,
            cache_student_sha256=cache_student_sha,
            initialization=initialization,
            epoch=epoch,
            validation=validation,
        )
        if validation["macro_mae_m"] < best:
            best, best_epoch, stale = validation["macro_mae_m"], epoch, 0
            best_encoder_sha = _state_dict_sha256(student.image_encoder)
            _save(
                output / "best_checkpoint.pt",
                student=student,
                student_config=student_config,
                temporal=temporal,
                optimizer=optimizer,
                training=training,
                mean=mean,
                std=std,
                continuity=continuity,
                cache_manifest=cache_manifest,
                initial_student_path=initial_student_path,
                initial_student_sha256=initial_student_sha,
                initial_temporal_sha256=initial_temporal_sha,
                cache_student_sha256=cache_student_sha,
                initialization=initialization,
                epoch=epoch,
                validation=validation,
            )
        else:
            stale += 1
        if stale >= training.patience:
            break
    (output / "history.json").write_text(
        json.dumps({"baseline": baseline, "epochs": history}, indent=2) + "\n"
    )
    run = {
        "format": "fingertip-depth-temporal-joint-training",
        "format_version": 1,
        "config_path": str(config_path),
        "config_sha256": sha256_file(config_path),
        "base_config_path": str(base_config_path),
        "base_config_sha256": sha256_file(base_config_path),
        "dataset_manifest_path": str(cache_manifest),
        "dataset_manifest_sha256": cache_sha,
        "initial_student_checkpoint_path": str(initial_student_path)
        if initial_student_path is not None
        else None,
        "initial_student_checkpoint_sha256": initial_student_sha,
        "initial_temporal_checkpoint_path": str(initial_temporal_path)
        if initial_temporal_path is not None
        else None,
        "initial_temporal_checkpoint_sha256": initial_temporal_sha,
        "cache_student_checkpoint_sha256": cache_student_sha,
        "student_architecture_config_path": str(architecture_config_path)
        if architecture_config_path is not None
        else None,
        "student_architecture_config_sha256": sha256_file(architecture_config_path)
        if architecture_config_path is not None
        else None,
        "initialization": initialization,
        "best_checkpoint": str(output / "best_checkpoint.pt"),
        "best_checkpoint_sha256": sha256_file(output / "best_checkpoint.pt"),
        "last_checkpoint": str(output / "last_checkpoint.pt"),
        "last_checkpoint_sha256": sha256_file(output / "last_checkpoint.pt"),
        "best_epoch": best_epoch,
        "best_validation_macro_mae_m": best,
        "baseline_validation": baseline,
        "train_chunk_count": len(train_data),
        "image_cache_path": str(image_cache_path),
        "validation_chunk_count": len(validation_data),
        "training": asdict(training),
        "normalization": {"student_depth_mean_m": mean, "student_depth_std_m": std},
        "continuity": continuity.as_dict(),
        "initial_encoder_sha256": initial_encoder_sha,
        "best_encoder_sha256": best_encoder_sha,
        "student_encoder_updated": best_encoder_sha != initial_encoder_sha,
        "implementation_sha256": implementation,
        "evaluation_scope": (
            "exploratory; random Student and Temporal trained on six sessions, checkpoint "
            "selected on one validation session; observation cache retains original Student "
            "provenance and no independent test is available"
            if initialization["student"] == "random"
            else manifest["audit"]["evaluation_scope"]
        ),
        "environment": {
            "python": platform.python_version(),
            "torch": torch.__version__,
            "device": device,
            "gpu_name": torch.cuda.get_device_name(torch.device(device))
            if device.startswith("cuda")
            else None,
        },
    }
    path = output / "run_manifest.json"
    path.write_text(json.dumps(run, indent=2) + "\n")
    return path
