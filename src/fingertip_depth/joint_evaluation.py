"""Studentと時系列モデルを同時再学習したcheckpointの動画順評価。"""

from __future__ import annotations

import csv
import json
import math
import statistics
import time
from collections import Counter, defaultdict
from itertools import pairwise
from pathlib import Path

import torch

from .joint_training import load_joint_checkpoint
from .pseudo_label_inputs import iter_prepared_records
from .student_inference import predict_student_frames
from .temporal_dataset import load_cache
from .temporal_inference import ContinuityConfig, TemporalDepthPredictor, observation_reason
from .video_cache import sha256_file

METHODS = {
    "original_student": "original_student_depth_m",
    "original_ema": "original_ema_depth_m",
    "fine_tuned_student": "fine_tuned_student_depth_m",
    "fine_tuned_ema": "fine_tuned_ema_depth_m",
    "joint_temporal": "joint_temporal_depth_m",
}
EMA_ALPHA = 0.4


def _initialization_metadata(run: dict) -> tuple[dict[str, str], dict[str, str], str]:
    """旧runのキーを維持しながら、実際の初期化と表示名を返す。"""
    initialization = run.get("initialization", {})
    if not isinstance(initialization, dict):
        raise TypeError("joint initialization must be an object")
    modes = {name: initialization.get(name, "checkpoint") for name in ("student", "temporal")}
    if any(mode not in {"checkpoint", "random"} for mode in modes.values()):
        raise ValueError("unsupported joint initialization mode")
    student_name = "Scratch Student" if modes["student"] == "random" else "Fine-tuned Student"
    temporal_name = (
        "randomly initialized Temporal"
        if modes["temporal"] == "random"
        else "checkpoint-initialized Temporal"
    )
    labels = {
        "original_student": "Original Student",
        "original_ema": "Original Student + EMA",
        "fine_tuned_student": student_name,
        "fine_tuned_ema": f"{student_name} + EMA",
        "joint_temporal": f"{student_name} + jointly trained {temporal_name}",
    }
    if modes == {"student": "checkpoint", "temporal": "checkpoint"}:
        scope = (
            "exploratory; initial Student training/selection overlaps validation, "
            "the joint checkpoint is selected on validation pseudo-labels, "
            "and there is no independent test"
        )
    else:
        scope = (
            "exploratory; original Student reference training/selection overlaps validation, "
            "the jointly trained checkpoint is selected on validation pseudo-labels, "
            "and there is no independent test"
        )
    return modes, labels, scope


def _positive_depth(value: object) -> float | None:
    if value is None:
        return None
    depth = float(value)
    return depth if math.isfinite(depth) and depth > 0 else None


def _metrics(rows: list[dict], key: str) -> dict | None:
    if not rows:
        return None
    errors = [float(row[key]) - float(row["target_depth_m"]) for row in rows]
    absolute = sorted(abs(error) for error in errors)
    return {
        "count": len(errors),
        "mae_m": sum(absolute) / len(errors),
        "rmse_m": math.sqrt(sum(error * error for error in errors) / len(errors)),
        "p95_abs_error_m": absolute[math.ceil(0.95 * len(absolute)) - 1],
        "bias_m": sum(errors) / len(errors),
    }


def _shared_rows(rows: list[dict], *, filtered: bool) -> list[dict]:
    return [
        row
        for row in rows
        if row["comparison_valid"]
        and row["target_depth_m"] is not None
        and (row["target_valid"] or not filtered)
    ]


def _movement_error(rows: list[dict], key: str) -> dict:
    errors = []
    for previous, current in pairwise(rows):
        if (
            previous["sequence_id"] != current["sequence_id"]
            or current["frame_index"] != previous["frame_index"] + 1
            or not previous["target_valid"]
            or not current["target_valid"]
            or not previous["comparison_valid"]
            or not current["comparison_valid"]
            or previous["original_segment_id"] != current["original_segment_id"]
            or previous["joint_segment_id"] != current["joint_segment_id"]
        ):
            continue
        errors.append(
            abs(
                (current[key] - previous[key])
                - (current["target_depth_m"] - previous["target_depth_m"])
            )
        )
    return {"count": len(errors), "delta_mae_m": sum(errors) / len(errors) if errors else None}


def _summarize(rows: list[dict], context_length: int) -> dict:
    summary = {}
    sequence_ids = sorted({row["sequence_id"] for row in rows})
    for filtered in (True, False):
        selected = _shared_rows(rows, filtered=filtered)
        per_video = {
            sequence: {
                method: _metrics([row for row in selected if row["sequence_id"] == sequence], key)
                for method, key in METHODS.items()
            }
            for sequence in sequence_ids
        }
        macro = {}
        for method in METHODS:
            values = [
                result[method]["mae_m"]
                for result in per_video.values()
                if result[method] is not None
            ]
            macro[method] = statistics.mean(values) if values else None
        bands = {}
        for name, lower, upper in (
            ("under_0.2m", 0, 0.2),
            ("0.2_to_0.4m", 0.2, 0.4),
            ("0.4_to_0.8m", 0.4, 0.8),
            ("at_least_0.8m", 0.8, math.inf),
        ):
            subset = [row for row in selected if lower <= row["target_depth_m"] < upper]
            bands[name] = {method: _metrics(subset, key) for method, key in METHODS.items()}
        short = [row for row in selected if 0 < row["joint_history_length"] < context_length]
        summary["filtered" if filtered else "all_finite_teacher"] = {
            "shared_frame_count": len(selected),
            "micro": {method: _metrics(selected, key) for method, key in METHODS.items()},
            "macro_mae_m": macro,
            "per_video": per_video,
            "distance_bands": bands,
            "short_history": {method: _metrics(short, key) for method, key in METHODS.items()},
        }
    summary["movement"] = {method: _movement_error(rows, key) for method, key in METHODS.items()}
    return summary


def _student_requests(source: list[dict]) -> list[tuple[int, Path, list[list[float]], str]]:
    prepared_paths = {Path(row["prepared_manifest"]).resolve() for row in source}
    if len(prepared_paths) != 1:
        raise ValueError("one sequence must have one prepared manifest")
    prepared_path = prepared_paths.pop()
    frames = {int(row["frame_index"]): row for row in iter_prepared_records(prepared_path)}
    requests = []
    for row in source:
        if observation_reason({**row, "student_depth_m": 1.0}) is not None:
            continue
        index = int(row["frame_index"])
        frame = frames[index]
        image_path = (prepared_path.parent / frame["image_path"]).resolve()
        if image_path != Path(row["image_path"]).resolve():
            raise ValueError(f"cache and prepared image paths differ: {index}")
        requests.append((index, image_path, row["landmark_xy"], frame["png_sha256"]))
    return requests


def _replay_sequence(
    source: list[dict],
    fine_tuned_depths: dict[int, float],
    temporal_model,
    *,
    mean: float,
    std: float,
    continuity: ContinuityConfig,
    device: str,
) -> tuple[list[dict], list[float]]:
    predictor = TemporalDepthPredictor(
        temporal_model, mean=mean, std=std, continuity=continuity, device=device
    )
    original_ema = None
    fine_tuned_ema = None
    history_length = 0
    predictions = []
    timings = []
    for row in source:
        original = _positive_depth(row["student_depth_m"]) if row["observation_valid"] else None
        original_reason = row.get("reset_reason")
        if original is None:
            original_ema = None
        elif original_ema is None or original_reason:
            original_ema = original
        else:
            original_ema = EMA_ALPHA * original + (1 - EMA_ALPHA) * original_ema

        fine_tuned = _positive_depth(fine_tuned_depths.get(int(row["frame_index"])))
        current = {**row, "student_depth_m": fine_tuned}
        if device.startswith("cuda"):
            torch.cuda.synchronize()
        start = time.perf_counter()
        temporal = predictor.predict(current)
        if device.startswith("cuda"):
            torch.cuda.synchronize()
        joint_valid = observation_reason(current) is None
        if joint_valid:
            timings.append((time.perf_counter() - start) * 1000)
            history_length = 1 if temporal["reason"] else history_length + 1
            if fine_tuned_ema is None or temporal["reason"]:
                fine_tuned_ema = fine_tuned
            else:
                fine_tuned_ema = EMA_ALPHA * fine_tuned + (1 - EMA_ALPHA) * fine_tuned_ema
        else:
            history_length = 0
            fine_tuned_ema = None
        corrected = _positive_depth(temporal["depth_m"])
        methods = (original, original_ema, fine_tuned, fine_tuned_ema, corrected)
        predictions.append(
            {
                "sequence_id": row["sequence_id"],
                "session_id": row["session_id"],
                "frame_index": row["frame_index"],
                "timestamp_ms": row["timestamp_ms"],
                "target_depth_m": row["target_depth_m"],
                "target_valid": row["target_valid"],
                "target_rejection_reason": row["target_rejection_reason"],
                "original_observation_valid": row["observation_valid"],
                "joint_observation_valid": joint_valid,
                "original_student_depth_m": original,
                "original_ema_depth_m": original_ema,
                "fine_tuned_student_depth_m": fine_tuned if joint_valid else None,
                "fine_tuned_ema_depth_m": fine_tuned_ema,
                "joint_temporal_raw_depth_m": temporal["raw_depth_m"],
                "joint_temporal_depth_m": corrected,
                "joint_fallback": temporal["fallback"],
                "original_reset_reason": original_reason,
                "joint_reset_reason": temporal["reason"],
                "original_segment_id": row["segment_id"] if row["observation_valid"] else None,
                "joint_segment_id": (
                    f"{row['sequence_id']}:{temporal['segment_id']}" if joint_valid else None
                ),
                "joint_history_length": history_length,
                "comparison_valid": row["observation_valid"]
                and joint_valid
                and all(value is not None for value in methods),
            }
        )
    return predictions, timings


def _percentiles(values: list[float]) -> dict | None:
    if not values:
        return None
    ordered = sorted(values)
    return {
        "count": len(ordered),
        "p50": ordered[len(ordered) // 2],
        "p95": ordered[math.ceil(0.95 * len(ordered)) - 1],
    }


def evaluate_joint(
    run_manifest_path: Path,
    *,
    split: str = "validation",
    device: str = "cpu",
    batch_size: int = 32,
) -> Path:
    """同じteacher有効フレームで5方式を比べ、全フレームを履歴へ流す。"""
    if batch_size < 1:
        raise ValueError("batch_size must be positive")
    run_manifest_path = run_manifest_path.resolve()
    run = json.loads(run_manifest_path.read_text())
    if (
        run.get("format") != "fingertip-depth-temporal-joint-training"
        or run.get("format_version") != 1
    ):
        raise ValueError("unsupported joint training run manifest")
    initialization, method_labels, evaluation_scope = _initialization_metadata(run)
    config_path = Path(run["config_path"])
    if sha256_file(config_path) != run["config_sha256"]:
        raise ValueError("joint run and config SHA-256 mismatch")
    cache_path = Path(run["dataset_manifest_path"])
    if sha256_file(cache_path) != run["dataset_manifest_sha256"]:
        raise ValueError("joint run and cache SHA-256 mismatch")
    cache, observations = load_cache(cache_path)
    checkpoint_path = Path(run["best_checkpoint"])
    if sha256_file(checkpoint_path) != run["best_checkpoint_sha256"]:
        raise ValueError("joint checkpoint SHA-256 mismatch")
    student_model, student_config, temporal_model, checkpoint = load_joint_checkpoint(
        checkpoint_path, device=device
    )
    checkpoint_initialization, _, _ = _initialization_metadata(checkpoint)
    if checkpoint_initialization != initialization:
        raise ValueError("joint run and checkpoint initialization differ")
    if checkpoint["cache_manifest_sha256"] != run["dataset_manifest_sha256"]:
        raise ValueError("joint checkpoint and cache differ")
    original_hashes = {row["student_checkpoint_sha256"] for row in observations}
    cache_student_hash = checkpoint.get("cache_student_checkpoint_sha256") or checkpoint.get(
        "initial_student_checkpoint_sha256"
    )
    if original_hashes != {cache_student_hash}:
        raise ValueError("joint checkpoint and original Student differ")
    if run.get("cache_student_checkpoint_sha256", cache_student_hash) != cache_student_hash:
        raise ValueError("joint run and cache Student differ")
    mean = float(checkpoint["normalization"]["student_depth_mean_m"])
    std = float(checkpoint["normalization"]["student_depth_std_m"])
    continuity = ContinuityConfig(**checkpoint["continuity"])
    by_sequence: dict[str, list[dict]] = defaultdict(list)
    for row in observations:
        if row["split"] == split and row["augmentation_variant"] == "identity":
            by_sequence[row["sequence_id"]].append(row)
    if not by_sequence:
        raise ValueError(f"no identity observations for split {split}")

    audit_by_sequence = {item["sequence_id"]: item for item in cache["audit"]["sequences"]}
    all_predictions = []
    timings = []
    student_frames = 0
    student_seconds = 0.0
    for sequence, source in by_sequence.items():
        prepared_path = Path(source[0]["prepared_manifest"])
        if sha256_file(prepared_path) != audit_by_sequence[sequence]["prepared_sha256"]:
            raise ValueError(f"prepared manifest changed after caching: {sequence}")
        source.sort(key=lambda row: row["frame_index"])
        requests = _student_requests(source)
        start = time.perf_counter()
        fine_tuned = predict_student_frames(
            student_model, student_config, requests, device=device, batch_size=batch_size
        )
        if device.startswith("cuda"):
            torch.cuda.synchronize()
        student_seconds += time.perf_counter() - start
        student_frames += len(requests)
        predictions, sequence_times = _replay_sequence(
            source,
            {index: value[0] for index, value in fine_tuned.items()},
            temporal_model,
            mean=mean,
            std=std,
            continuity=continuity,
            device=device,
        )
        all_predictions.extend(predictions)
        timings.extend(sequence_times)

    output = run_manifest_path.parent / f"joint_evaluation_{split}"
    output.mkdir(exist_ok=True)
    with (output / "predictions.csv").open("w", newline="") as target:
        writer = csv.DictWriter(target, fieldnames=list(all_predictions[0]))
        writer.writeheader()
        writer.writerows(all_predictions)
    report = {
        "format": "fingertip-depth-temporal-joint-evaluation",
        "format_version": 1,
        "split": split,
        "label_type": "Depth Pro pseudo-label; not measured ground truth",
        "evaluation_scope": evaluation_scope,
        "initialization": initialization,
        "method_display_names": method_labels,
        "method_prediction_columns": METHODS,
        "cache_evaluation_scope": cache["audit"]["evaluation_scope"],
        "run_manifest_path": str(run_manifest_path),
        "run_manifest_sha256": sha256_file(run_manifest_path),
        "checkpoint_sha256": run["best_checkpoint_sha256"],
        "cache_manifest_sha256": run["dataset_manifest_sha256"],
        "ema_alpha": EMA_ALPHA,
        "frame_count": len(all_predictions),
        "teacher_valid_count": sum(row["target_valid"] for row in all_predictions),
        "teacher_filter_excluded_count": sum(
            row["target_depth_m"] is not None and not row["target_valid"] for row in all_predictions
        ),
        "teacher_invalid_but_joint_observation_valid_count": sum(
            not row["target_valid"] and row["joint_observation_valid"] for row in all_predictions
        ),
        "original_observation_valid_count": sum(
            row["original_observation_valid"] for row in all_predictions
        ),
        "joint_observation_valid_count": sum(
            row["joint_observation_valid"] for row in all_predictions
        ),
        "joint_invalid_on_original_valid_count": sum(
            row["original_observation_valid"] and not row["joint_observation_valid"]
            for row in all_predictions
        ),
        "joint_fallback_count": sum(row["joint_fallback"] for row in all_predictions),
        "joint_reset_counts": dict(
            Counter(
                row["joint_reset_reason"] for row in all_predictions if row["joint_reset_reason"]
            )
        ),
        "metrics": _summarize(all_predictions, temporal_model.config.context_length),
        "latency": {
            "joint_temporal_only_ms": _percentiles(timings),
            "student_batched_image_decode_preprocess_inference": {
                "frame_count": student_frames,
                "total_seconds": student_seconds,
                "throughput_ms_per_frame": 1000 * student_seconds / student_frames
                if student_frames
                else None,
                "batch_size": batch_size,
            },
            "device": device,
            "gpu_name": torch.cuda.get_device_name(torch.device(device))
            if device.startswith("cuda")
            else None,
            "hand_detection_included": False,
        },
    }
    path = output / "evaluation.json"
    path.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    return path
