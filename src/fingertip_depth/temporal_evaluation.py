"""動画順再生によるStudent・EMA・時系列モデルの比較。"""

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

from .student_inference import load_student_checkpoint, predict_student
from .temporal_dataset import load_cache, read_config, resolve_path
from .temporal_inference import ContinuityConfig, TemporalDepthPredictor
from .temporal_training import load_temporal_checkpoint
from .video_cache import sha256_file


def _metrics(rows: list[dict], key: str, *, filtered: bool) -> dict | None:
    pairs = [
        (float(row[key]), float(row["target_depth_m"]))
        for row in rows
        if row["target_depth_m"] is not None
        and (row["target_valid"] or not filtered)
        and row[key] is not None
        and math.isfinite(float(row[key]))
    ]
    if not pairs:
        return None
    errors = [prediction - target for prediction, target in pairs]
    absolute = sorted(map(abs, errors))
    return {
        "count": len(errors),
        "mae_m": sum(absolute) / len(errors),
        "rmse_m": math.sqrt(sum(x * x for x in errors) / len(errors)),
        "p95_abs_error_m": absolute[math.ceil(0.95 * len(absolute)) - 1],
        "bias_m": sum(errors) / len(errors),
    }


def _movement_error(rows: list[dict], key: str) -> dict:
    errors = []
    for previous, current in pairwise(rows):
        if not (previous["target_valid"] and current["target_valid"]):
            continue
        if (
            previous["segment_id"] != current["segment_id"]
            or previous[key] is None
            or current[key] is None
        ):
            continue
        errors.append(
            abs(
                (current[key] - previous[key])
                - (current["target_depth_m"] - previous["target_depth_m"])
            )
        )
    return {"count": len(errors), "delta_mae_m": sum(errors) / len(errors) if errors else None}


def _svg(rows: list[dict], path: Path) -> None:
    valid = [row for row in rows if row["observation_valid"]]
    if not valid:
        return
    values = [
        float(row[key])
        for row in valid
        for key in ("student_depth_m", "ema_depth_m", "temporal_depth_m", "target_depth_m")
        if row[key] is not None
    ]
    if not values:
        return
    minimum, maximum = min(values), max(values)
    span = max(maximum - minimum, 1e-4)
    width, height = 1000, 360
    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}"><rect width="100%" height="100%" fill="white"/>'
    ]
    for key, color in (
        ("target_depth_m", "#222"),
        ("student_depth_m", "#c96b1a"),
        ("ema_depth_m", "#159d85"),
        ("temporal_depth_m", "#365fd7"),
    ):
        points = []
        for i, row in enumerate(rows):
            value = row[key]
            if value is None:
                if len(points) > 1:
                    parts.append(
                        f'<polyline fill="none" stroke="{color}" stroke-width="1.4" points="{" ".join(points)}"/>'
                    )
                points = []
                continue
            x = 35 + 930 * i / max(len(rows) - 1, 1)
            y = 320 - 280 * (float(value) - minimum) / span
            points.append(f"{x:.1f},{y:.1f}")
        if len(points) > 1:
            parts.append(
                f'<polyline fill="none" stroke="{color}" stroke-width="1.4" points="{" ".join(points)}"/>'
            )
    parts.append("</svg>")
    path.write_text("".join(parts))


def _select_ema_alpha(by_sequence: dict[str, list[dict]]) -> tuple[float, dict[str, float]]:
    candidates = (0.1, 0.2, 0.4, 0.6, 0.8, 1.0)
    scores = {}
    for alpha in candidates:
        video_mae = []
        for source in by_sequence.values():
            ema = None
            errors = []
            for row in sorted(source, key=lambda item: item["frame_index"]):
                student = row["student_depth_m"]
                if student is None:
                    ema = None
                    continue
                ema = (
                    student
                    if ema is None or row.get("reset_reason")
                    else alpha * student + (1 - alpha) * ema
                )
                if row["target_valid"]:
                    errors.append(abs(ema - row["target_depth_m"]))
            if errors:
                video_mae.append(sum(errors) / len(errors))
        if not video_mae:
            raise ValueError("no labeled validation frames for EMA selection")
        scores[str(alpha)] = statistics.mean(video_mae)
    selected = min(candidates, key=lambda alpha: scores[str(alpha)])
    return selected, scores


def _benchmark_full_pipeline(
    run: dict,
    by_sequence: dict[str, list[dict]],
    model,
    mean: float,
    std: float,
    continuity: ContinuityConfig,
    device: str,
    *,
    frame_limit: int = 100,
) -> dict:
    config_path = Path(run["config_path"])
    if sha256_file(config_path) != run["config_sha256"]:
        raise ValueError("run and current config SHA-256 mismatch")
    config = read_config(config_path)
    sequence, source = next(iter(by_sequence.items()))
    item = next(item for item in config["sequences"] if item["sequence_id"] == sequence)
    student, student_config, student_sha, _ = load_student_checkpoint(
        resolve_path(item["student_checkpoint"]), device=device
    )
    if student_sha not in run["student_checkpoint_sha256"]:
        raise ValueError("benchmark Student checkpoint differs from training")
    first = next(row for row in source if row["observation_valid"])
    for _ in range(8):
        predict_student(
            student, student_config, Path(first["image_path"]), first["landmark_xy"], device=device
        )
    if device.startswith("cuda"):
        torch.cuda.synchronize()
    predictor = TemporalDepthPredictor(
        model, mean=mean, std=std, continuity=continuity, device=device
    )
    student_times = []
    total_times = []
    discrepancies = []
    for row in source:
        if not row["observation_valid"]:
            predictor.predict(row)
            continue
        if device.startswith("cuda"):
            torch.cuda.synchronize()
        start = time.perf_counter()
        depth = predict_student(
            student, student_config, Path(row["image_path"]), row["landmark_xy"], device=device
        )
        if device.startswith("cuda"):
            torch.cuda.synchronize()
        after_student = time.perf_counter()
        predictor.predict({**row, "student_depth_m": depth})
        if device.startswith("cuda"):
            torch.cuda.synchronize()
        end = time.perf_counter()
        student_times.append((after_student - start) * 1000)
        total_times.append((end - start) * 1000)
        discrepancies.append(abs(depth - row["student_depth_m"]))
        if len(total_times) >= frame_limit:
            break

    def percentiles(values: list[float]) -> dict:
        values.sort()
        return {"p50": values[len(values) // 2], "p95": values[math.ceil(0.95 * len(values)) - 1]}

    return {
        "frame_count": len(total_times),
        "sequence_id": sequence,
        "device": device,
        "gpu_name": torch.cuda.get_device_name(torch.device(device))
        if device.startswith("cuda")
        else None,
        "student_ms": percentiles(student_times),
        "student_plus_temporal_ms": percentiles(total_times),
        "includes_image_decode_and_preprocessing": True,
        "includes_hand_detection": False,
        "max_student_cache_difference_m": max(discrepancies),
    }


def evaluate(
    run_manifest_path: Path,
    *,
    split: str = "validation",
    device: str = "cpu",
    ema_alpha: float | None = None,
    benchmark_full_pipeline: bool = False,
) -> Path:
    if ema_alpha is not None and not 0 < ema_alpha <= 1:
        raise ValueError("ema_alpha must be in (0,1]")
    run_manifest_path = run_manifest_path.resolve()
    run = json.loads(run_manifest_path.read_text())
    cache_path = Path(run["dataset_manifest_path"])
    if sha256_file(cache_path) != run["dataset_manifest_sha256"]:
        raise ValueError("run and cache manifest mismatch")
    cache, observations = load_cache(cache_path)
    checkpoint_path = Path(run["best_checkpoint"])
    if sha256_file(checkpoint_path) != run["best_checkpoint_sha256"]:
        raise ValueError("temporal checkpoint SHA-256 mismatch")
    model, checkpoint = load_temporal_checkpoint(checkpoint_path, device=device)
    if checkpoint["cache_manifest_sha256"] != run["dataset_manifest_sha256"]:
        raise ValueError("checkpoint and cache mismatch")
    mean = checkpoint["normalization"]["student_depth_mean_m"]
    std = checkpoint["normalization"]["student_depth_std_m"]
    continuity = ContinuityConfig(**checkpoint["continuity"])
    by_sequence: dict[str, list[dict]] = defaultdict(list)
    for row in observations:
        if row["split"] == split and row["augmentation_variant"] == "identity":
            by_sequence[row["sequence_id"]].append(row)
    if not by_sequence:
        raise ValueError(f"no identity observations for split {split}")
    ema_selection = None
    if ema_alpha is None:
        if split != "validation":
            raise ValueError("pass validation-selected --ema-alpha for non-validation evaluation")
        ema_alpha, ema_selection = _select_ema_alpha(by_sequence)
    output = run_manifest_path.parent / f"evaluation_{split}"
    output.mkdir(exist_ok=True)
    # CUDAの初回初期化を速度集計から除きます。
    if device.startswith("cuda"):
        features = torch.zeros((1, model.config.context_length, 10), device=device)
        base = torch.ones((1, model.config.context_length), device=device)
        lengths = torch.tensor([model.config.context_length], device=device)
        with torch.inference_mode():
            for _ in range(16):
                model(features, base, lengths)
        torch.cuda.synchronize()
    all_predictions = []
    timings = []
    fallback_count = 0
    reset_counts = Counter()
    for sequence, source in by_sequence.items():
        source.sort(key=lambda row: row["frame_index"])
        predictor = TemporalDepthPredictor(
            model, mean=mean, std=std, continuity=continuity, device=device
        )
        ema = None
        history_length = 0
        predictions = []
        for row in source:
            if device.startswith("cuda"):
                torch.cuda.synchronize()
            start = time.perf_counter()
            prediction = predictor.predict(row)
            if device.startswith("cuda"):
                torch.cuda.synchronize()
            if row["observation_valid"]:
                timings.append((time.perf_counter() - start) * 1000)
                history_length = 1 if prediction["reason"] else history_length + 1
            else:
                history_length = 0
            fallback_count += int(prediction["fallback"])
            if prediction["reason"]:
                reset_counts[prediction["reason"]] += 1
            student = row["student_depth_m"]
            ema = (
                (ema_alpha * student + (1 - ema_alpha) * ema)
                if student is not None and ema is not None and prediction["reason"] is None
                else student
            )
            predictions.append(
                {
                    "sequence_id": sequence,
                    "session_id": row["session_id"],
                    "frame_index": row["frame_index"],
                    "timestamp_ms": row["timestamp_ms"],
                    "segment_id": row["segment_id"],
                    "observation_valid": row["observation_valid"],
                    "target_depth_m": row["target_depth_m"],
                    "target_valid": row["target_valid"],
                    "target_rejection_reason": row["target_rejection_reason"],
                    "student_depth_m": student,
                    "ema_depth_m": ema,
                    "temporal_raw_depth_m": prediction["raw_depth_m"],
                    "temporal_depth_m": prediction["depth_m"],
                    "fallback": prediction["fallback"],
                    "reset_reason": prediction["reason"],
                    "history_length": history_length,
                }
            )
        _svg(predictions, output / f"{sequence}.svg")
        all_predictions.extend(predictions)
    with (output / "predictions.csv").open("w", newline="") as target:
        writer = csv.DictWriter(target, fieldnames=list(all_predictions[0]))
        writer.writeheader()
        writer.writerows(all_predictions)
    metrics = {}
    for filtered in (True, False):
        label = "filtered" if filtered else "all_finite_teacher"
        per_video = {
            sequence: {
                method: _metrics(
                    [r for r in all_predictions if r["sequence_id"] == sequence],
                    key,
                    filtered=filtered,
                )
                for method, key in (
                    ("student", "student_depth_m"),
                    ("ema", "ema_depth_m"),
                    ("temporal_raw", "temporal_raw_depth_m"),
                    ("temporal", "temporal_depth_m"),
                )
            }
            for sequence in by_sequence
        }
        micro = {
            method: _metrics(all_predictions, key, filtered=filtered)
            for method, key in (
                ("student", "student_depth_m"),
                ("ema", "ema_depth_m"),
                ("temporal_raw", "temporal_raw_depth_m"),
                ("temporal", "temporal_depth_m"),
            )
        }
        macro = {
            method: statistics.mean(
                video[method]["mae_m"] for video in per_video.values() if video[method]
            )
            for method in micro
            if any(video[method] for video in per_video.values())
        }
        bands = {}
        for name, lower, upper in (
            ("under_0.2m", 0, 0.2),
            ("0.2_to_0.4m", 0.2, 0.4),
            ("0.4_to_0.8m", 0.4, 0.8),
            ("at_least_0.8m", 0.8, math.inf),
        ):
            subset = [
                row
                for row in all_predictions
                if row["target_depth_m"] is not None and lower <= row["target_depth_m"] < upper
            ]
            bands[name] = {
                method: _metrics(subset, key, filtered=filtered)
                for method, key in (
                    ("student", "student_depth_m"),
                    ("ema", "ema_depth_m"),
                    ("temporal", "temporal_depth_m"),
                )
            }
        short = [
            row
            for row in all_predictions
            if 0 < row["history_length"] < model.config.context_length
        ]
        metrics[label] = {
            "micro": micro,
            "macro_mae_m": macro,
            "per_video": per_video,
            "distance_bands": bands,
            "short_history": {
                method: _metrics(short, key, filtered=filtered)
                for method, key in (
                    ("student", "student_depth_m"),
                    ("ema", "ema_depth_m"),
                    ("temporal", "temporal_depth_m"),
                )
            },
        }
    metrics["movement"] = {
        method: _movement_error(all_predictions, key)
        for method, key in (
            ("student", "student_depth_m"),
            ("ema", "ema_depth_m"),
            ("temporal", "temporal_depth_m"),
        )
    }
    timings.sort()
    report = {
        "split": split,
        "label_type": "Depth Pro pseudo-label; not measured ground truth",
        "evaluation_scope": cache["audit"]["evaluation_scope"],
        "ema_alpha": ema_alpha,
        "ema_alpha_validation_grid_mae_m": ema_selection,
        "frame_count": len(all_predictions),
        "target_valid_count": sum(r["target_valid"] for r in all_predictions),
        "teacher_filter_excluded_count": sum(
            r["target_depth_m"] is not None and not r["target_valid"] for r in all_predictions
        ),
        "fallback_count": fallback_count,
        "reset_counts": dict(reset_counts),
        "temporal_latency_ms": {
            "p50": timings[len(timings) // 2],
            "p95": timings[math.ceil(0.95 * len(timings)) - 1],
            "device": device,
            "gpu_name": torch.cuda.get_device_name(torch.device(device))
            if device.startswith("cuda")
            else None,
            "student_included": False,
        },
        "metrics": metrics,
        "unmeasured": [
            "Student plus Temporal end-to-end latency",
            "static intervals",
            "motion reversal lag",
            "independent test",
        ],
    }
    if benchmark_full_pipeline:
        report["full_pipeline_latency_ms"] = _benchmark_full_pipeline(
            run, by_sequence, model, mean, std, continuity, device
        )
        report["unmeasured"].remove("Student plus Temporal end-to-end latency")
    path = output / "evaluation.json"
    path.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    return path
