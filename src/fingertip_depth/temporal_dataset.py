"""prepared全フレームから作る時系列観測キャッシュと窓Dataset。"""

from __future__ import annotations

import hashlib
import json
import math
import statistics
import tomllib
from collections import Counter, defaultdict
from itertools import pairwise
from pathlib import Path
from typing import Any

import torch
from torch.utils.data import Dataset

from .pseudo_label_inputs import iter_prepared_records
from .student_inference import load_student_checkpoint, predict_student_frames
from .temporal_inference import ContinuityConfig, boundary_reason, make_window, observation_reason
from .video_cache import sha256_file

FORMAT = "fingertip-depth-temporal-observations"
VERSION = 1
ROOT = Path(__file__).resolve().parents[2]


def resolve_path(value: str) -> Path:
    path = Path(value)
    return (path if path.is_absolute() else ROOT / path).resolve()


def read_config(path: Path) -> dict:
    with path.open("rb") as source:
        config = tomllib.load(source)
    if not config.get("sequences"):
        raise ValueError("at least one sequence is required")
    return config


def read_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text().splitlines() if line]


def _teacher_rows(path: Path, prepared_hash: str) -> tuple[dict, str, str]:
    manifest = json.loads(path.read_text())
    if (
        manifest.get("format") != "fingertip-depth-depth-pro-pseudo-label-dataset"
        or manifest.get("format_version") != 1
    ):
        raise ValueError("unsupported teacher manifest")
    if manifest["prepared_inputs"]["manifest_sha256"] != prepared_hash:
        raise ValueError("teacher and prepared inputs differ")
    desc = manifest["artifacts"]["samples_jsonl"]
    samples_path = (path.parent / desc["relative_path"]).resolve()
    if sha256_file(samples_path) != desc["sha256"]:
        raise ValueError("teacher samples SHA-256 mismatch")
    return manifest, samples_path, desc["sha256"]


def _frame_hand_xy(frame: dict) -> tuple[dict | None, list[list[float]] | None]:
    hands = frame["hands"]
    hand = hands[0] if len(hands) == 1 else None
    landmarks = {int(point["landmark_index"]): point for point in hand["landmarks"]} if hand else {}
    if not all(i in landmarks and landmarks[i]["in_frame"] for i in (5, 6, 7, 8)):
        return hand, None
    xy = [
        [float(landmarks[i]["x_normalized"]), float(landmarks[i]["y_normalized"])]
        for i in (5, 6, 7, 8)
    ]
    if any(not math.isfinite(value) or not 0 <= value <= 1 for pair in xy for value in pair):
        return hand, None
    return hand, xy


def audit(config: dict) -> dict:
    seen_sessions: dict[str, str] = {}
    seen_videos: dict[str, str] = {}
    student_sources: dict[str, set[str] | None] = {}
    continuity = ContinuityConfig(**config.get("continuity", {}))
    result = {
        "sequences": [],
        "splits": Counter(),
        "independent_test": False,
        "student_independence_verified": False,
    }
    for item in config["sequences"]:
        sequence, session, split = item["sequence_id"], item["session_id"], item["split"]
        if split not in {"train", "validation", "test"}:
            raise ValueError(f"invalid split: {split}")
        if session in seen_sessions and seen_sessions[session] != split:
            raise ValueError(f"session crosses split: {session}")
        seen_sessions[session] = split
        prepared_path, teacher_path = (
            resolve_path(item["prepared_manifest"]),
            resolve_path(item["teacher_manifest"]),
        )
        prepared_hash = sha256_file(prepared_path)
        prepared = json.loads(prepared_path.read_text())
        teacher, samples_path, _ = _teacher_rows(teacher_path, prepared_hash)
        if teacher["sequence"]["id"] != sequence:
            raise ValueError("teacher sequence ID mismatch")
        video_hash = prepared["source"]["video_sha256"]
        if video_hash in seen_videos and seen_videos[video_hash] != split:
            raise ValueError("same source video crosses split")
        seen_videos[video_hash] = split
        checkpoint_path = resolve_path(item["student_checkpoint"])
        if not checkpoint_path.is_file():
            raise FileNotFoundError(checkpoint_path)
        if str(checkpoint_path) not in student_sources:
            run_path = checkpoint_path.parent / "run_manifest.json"
            sources = None
            if run_path.is_file():
                student_run = json.loads(run_path.read_text())
                student_dataset_path = Path(student_run.get("dataset", {}).get("manifest_path", ""))
                if student_dataset_path.is_file():
                    student_dataset = json.loads(student_dataset_path.read_text())
                    sources = {
                        source["source_video_sha256"]
                        for source in student_dataset.get("sources", [])
                    }
            student_sources[str(checkpoint_path)] = sources
        known_sources = student_sources[str(checkpoint_path)]
        training_overlap = video_hash in known_sources if known_sources is not None else None
        rows = list(iter_prepared_records(prepared_path))
        times = [int(row["timestamp_ms"]) for row in rows]
        if any(b <= a for a, b in pairwise(times)):
            raise ValueError(f"non-increasing timestamps: {sequence}")
        teacher_keys = {
            (sample["sequence_id"], sample["frame_index"], sample["hand"]["hand_index"])
            for sample in read_jsonl(samples_path)
        }
        candidate_counts = {"context_8": 0, "context_16": 0, "short_8": 0, "short_16": 0}
        previous = None
        length = 0
        resets = Counter()
        for frame in rows:
            hands = frame["hands"]
            hand, xy = _frame_hand_xy(frame)
            current = {
                "frame_index": frame["frame_index"],
                "timestamp_ms": frame["timestamp_ms"],
                "handedness": hand["handedness"] if hand else None,
                "hand_count": len(hands),
                "landmark_xy": xy,
                "student_depth_m": 1.0,
            }
            reason = observation_reason(current)
            if reason:
                previous = None
                length = 0
                resets[reason] += 1
                continue
            boundary = boundary_reason(previous, current, continuity)
            if boundary:
                length = 0
                resets[boundary] += 1
            length += 1
            previous = current
            if (sequence, frame["frame_index"], hand["hand_index"]) in teacher_keys:
                for context in (8, 16):
                    candidate_counts[f"context_{context}"] += 1
                    if length < context:
                        candidate_counts[f"short_{context}"] += 1
        result["sequences"].append(
            {
                "sequence_id": sequence,
                "session_id": session,
                "split": split,
                "frames": len(rows),
                "prepared_sha256": prepared_hash,
                "teacher_sha256": sha256_file(teacher_path),
                "student_sha256": sha256_file(checkpoint_path),
                "student_training_or_selection_overlap": training_overlap,
                "video_sha256": video_hash,
                "fps": prepared.get("fps"),
                "hand_detector_max_hands": prepared.get("hand_landmarker", {}).get("num_hands"),
                "candidate_windows_before_student": candidate_counts,
                "reset_counts_before_student": dict(resets),
            }
        )
        result["splits"][split] += 1
    if not result["splits"]["train"] or not result["splits"]["validation"]:
        raise ValueError("train and validation sessions are required")
    result["independent_test"] = result["splits"]["test"] > 0
    result["splits"] = dict(result["splits"])
    result["evaluation_scope"] = (
        "exploratory; Student training/selection overlaps temporal sessions and OOF predictions are absent"
        if any(row["student_training_or_selection_overlap"] for row in result["sequences"])
        else "Student checkpoint independence and OOF provenance are not verified"
    )
    return result


def _mark_teacher_filter(rows: list[dict], options: dict) -> None:
    radius = int(options.get("frame_radius", 3))
    max_gap = int(options.get("max_frame_gap", 1))
    floor = float(options.get("absolute_floor_m", 0.15))
    relative = float(options.get("relative_floor_fraction", 0.5))
    multiplier = float(options.get("mad_multiplier", 6)) * float(options.get("mad_scale", 1.4826))
    min_neighbors = int(options.get("min_neighbors", 3))
    maximum = float(options.get("max_depth_m", 0.8))
    if radius < 1 or max_gap < 1 or not 1 <= min_neighbors <= 2 * radius:
        raise ValueError("invalid teacher filter neighborhood")
    groups: dict[tuple, list[dict]] = defaultdict(list)
    for row in rows:
        if row["target_depth_m"] is not None:
            groups[(row["split"], row["sequence_id"], row["segment_id"])].append(row)
    for group in groups.values():
        pieces: list[list[dict]] = []
        current: list[dict] = []
        for row in group:
            if current and row["frame_index"] - current[-1]["frame_index"] > max_gap:
                pieces.append(current)
                current = []
            current.append(row)
        if current:
            pieces.append(current)
        for piece in pieces:
            by_frame = {row["frame_index"]: row["target_depth_m"] for row in piece}
            for row in piece:
                value = row["target_depth_m"]
                neighbors = [
                    by_frame[index]
                    for index in range(row["frame_index"] - radius, row["frame_index"] + radius + 1)
                    if index != row["frame_index"] and index in by_frame
                ]
                spike = False
                if len(neighbors) >= min_neighbors:
                    median = statistics.median(neighbors)
                    mad = statistics.median(abs(x - median) for x in neighbors)
                    spike = abs(value - median) > max(floor, relative * median, multiplier * mad)
                if value >= maximum:
                    row["target_valid"] = False
                    row["target_rejection_reason"] = "depth_limit"
                elif spike:
                    row["target_valid"] = False
                    row["target_rejection_reason"] = "teacher_spike"


def _source_fingerprint(config_path: Path, audit_report: dict, config: dict) -> dict:
    code = [
        "temporal_dataset.py",
        "temporal_inference.py",
        "temporal_model.py",
        "student_inference.py",
        "student_model.py",
        "student_training.py",
        "pseudo_label_inputs.py",
    ]
    return {
        "config_sha256": sha256_file(config_path),
        "inputs": audit_report["sequences"],
        "code_sha256": {name: sha256_file(Path(__file__).parent / name) for name in code},
        "continuity": config.get("continuity", {}),
        "teacher_filter": config.get("teacher_filter", {}),
    }


def build_cache(config_path: Path, *, device: str = "cpu") -> Path:
    config_path = config_path.resolve()
    config = read_config(config_path)
    report = audit(config)
    fingerprint = _source_fingerprint(config_path, report, config)
    digest = hashlib.sha256(json.dumps(fingerprint, sort_keys=True).encode()).hexdigest()
    output = resolve_path(config["output"]["cache_dir"])
    manifest_path = output / "dataset_manifest.json"
    if manifest_path.exists():
        old = json.loads(manifest_path.read_text())
        if old.get("fingerprint_sha256") != digest or sha256_file(
            output / "observations.jsonl"
        ) != old.get("observations_sha256"):
            raise ValueError("existing temporal cache is stale; choose a new cache_dir")
        return manifest_path
    output.mkdir(parents=True, exist_ok=True)
    continuity = ContinuityConfig(**config.get("continuity", {}))
    rows: list[dict] = []
    models: dict[str, tuple] = {}
    for item in config["sequences"]:
        checkpoint_path = resolve_path(item["student_checkpoint"])
        checkpoint_key = str(checkpoint_path)
        if checkpoint_key not in models:
            models[checkpoint_key] = load_student_checkpoint(checkpoint_path, device=device)
        model, training_config, checkpoint_hash, _checkpoint = models[checkpoint_key]
        if tuple(model.config.landmark_indices) != (5, 6, 7, 8):
            raise ValueError("Student landmark order must be 5/6/7/8")
        prepared_path = resolve_path(item["prepared_manifest"])
        teacher_path = resolve_path(item["teacher_manifest"])
        _, samples_path, _ = _teacher_rows(teacher_path, sha256_file(prepared_path))
        teachers = {}
        for sample in read_jsonl(samples_path):
            key = (
                sample["sequence_id"],
                int(sample["frame_index"]),
                int(sample["hand"]["hand_index"]),
            )
            if key in teachers:
                raise ValueError("duplicate teacher key")
            teachers[key] = sample
        source_frames = list(iter_prepared_records(prepared_path))
        requests = []
        for frame in source_frames:
            _, xy = _frame_hand_xy(frame)
            if xy is not None:
                requests.append(
                    (
                        frame["frame_index"],
                        prepared_path.parent / frame["image_path"],
                        xy,
                        frame["png_sha256"],
                    )
                )
        include_hflip = (
            config.get("augmentation", {}).get("hflip", False) and item["split"] == "train"
        )
        predictions = predict_student_frames(
            model, training_config, requests, device=device, include_hflip=include_hflip
        )
        previous = None
        segment = -1
        source_rows = []
        for frame in source_frames:
            hands = frame["hands"]
            hand, xy = _frame_hand_xy(frame)
            row = {
                "session_id": item["session_id"],
                "sequence_id": item["sequence_id"],
                "split": item["split"],
                "frame_index": frame["frame_index"],
                "timestamp_ms": frame["timestamp_ms"],
                "hand_index": hand["hand_index"] if hand else None,
                "hand_count": len(hands),
                "handedness": hand["handedness"] if hand else None,
                "landmark_xy": xy,
                "student_depth_m": None,
                "augmentation_variant": "identity",
                "fold_id": item.get("fold_id", "in_sample"),
                "student_checkpoint_sha256": checkpoint_hash,
                "image_path": str((prepared_path.parent / frame["image_path"]).resolve()),
                "prepared_manifest": str(prepared_path),
                "teacher_manifest": str(teacher_path),
            }
            if xy is not None and len(hands) == 1:
                depth = predictions[frame["frame_index"]][0]
                row["student_depth_m"] = depth if math.isfinite(depth) and depth > 0 else None
            reason = observation_reason(row)
            row["observation_valid"] = reason is None
            if reason:
                previous = None
                row["reset_reason"] = reason
                row["segment_id"] = None
                row["delta_time_seconds"] = 0.0
            else:
                boundary = boundary_reason(previous, row, continuity)
                if boundary:
                    segment += 1
                row["reset_reason"] = boundary
                row["segment_id"] = f"{item['sequence_id']}:{segment}"
                row["delta_time_seconds"] = (
                    0.0 if boundary else (row["timestamp_ms"] - previous["timestamp_ms"]) / 1000
                )
                previous = row
            key = (item["sequence_id"], row["frame_index"], row["hand_index"])
            target = teachers.pop(key, None)
            if target is not None and target["timestamp_ms"] != row["timestamp_ms"]:
                raise ValueError("teacher timestamp mismatch")
            value = float(target["target"]["z_teacher_m"]) if target else None
            row["target_depth_m"] = (
                value if value is not None and math.isfinite(value) and value > 0 else None
            )
            row["target_valid"] = row["observation_valid"] and row["target_depth_m"] is not None
            row["target_rejection_reason"] = (
                None
                if row["target_valid"]
                else ("teacher_missing" if target is None else "invalid_observation_or_teacher")
            )
            source_rows.append(row)
        if teachers:
            raise ValueError(f"unmatched teacher samples: {len(teachers)}")
        _mark_teacher_filter(source_rows, config.get("teacher_filter", {}))
        rows.extend(source_rows)
        if config.get("augmentation", {}).get("hflip", False) and item["split"] == "train":
            for row in source_rows:
                flipped = dict(row)
                flipped["augmentation_variant"] = "hflip"
                if row["observation_valid"]:
                    flipped["landmark_xy"] = [[1 - p[0], p[1]] for p in row["landmark_xy"]]
                    flipped["student_depth_m"] = predictions[row["frame_index"]][1]
                    if (
                        not math.isfinite(flipped["student_depth_m"])
                        or flipped["student_depth_m"] <= 0
                    ):
                        flipped["student_depth_m"] = None
                        flipped["observation_valid"] = False
                        flipped["target_valid"] = False
                rows.append(flipped)
    observations_path = output / "observations.jsonl"
    with observations_path.open("w") as target:
        for row in rows:
            target.write(json.dumps(row, allow_nan=False) + "\n")
    manifest = {
        "format": FORMAT,
        "format_version": VERSION,
        "fingerprint_sha256": digest,
        "fingerprint": fingerprint,
        "observations_sha256": sha256_file(observations_path),
        "observations_path": str(observations_path),
        "counts": {
            "rows": len(rows),
            "target_valid": sum(r["target_valid"] for r in rows),
            "observation_valid": sum(r["observation_valid"] for r in rows),
        },
        "audit": report,
    }
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n")
    return manifest_path


def load_cache(manifest_path: Path) -> tuple[dict, list[dict]]:
    manifest = json.loads(manifest_path.read_text())
    if manifest.get("format") != FORMAT or manifest.get("format_version") != VERSION:
        raise ValueError("unsupported temporal cache")
    path = Path(manifest["observations_path"])
    if sha256_file(path) != manifest["observations_sha256"]:
        raise ValueError("temporal observations SHA-256 mismatch")
    return manifest, read_jsonl(path)


def normalization(rows: list[dict]) -> tuple[float, float]:
    depths = [
        float(row["student_depth_m"])
        for row in rows
        if row["split"] == "train"
        and row["augmentation_variant"] == "identity"
        and row["observation_valid"]
    ]
    if not depths:
        raise ValueError("no valid identity train observations")
    return statistics.mean(depths), max(statistics.pstdev(depths), 1e-4)


class TemporalWindowDataset(Dataset):
    def __init__(
        self, rows: list[dict], *, split: str, context_length: int, mean: float, std: float
    ) -> None:
        self.rows = rows
        self.context_length, self.mean, self.std = context_length, mean, std
        self.windows: list[list[dict]] = []
        histories: dict[tuple, list[dict]] = defaultdict(list)
        for row in rows:
            if row["split"] != split:
                continue
            key = (
                row["split"],
                row["session_id"],
                row["sequence_id"],
                row["segment_id"],
                row["augmentation_variant"],
                row["fold_id"],
            )
            if not row["observation_valid"]:
                histories.pop(key, None)
                continue
            history = histories[key]
            history.append(row)
            if len(history) > context_length:
                del history[0]
            if row["target_valid"]:
                self.windows.append(list(history))

    def __len__(self) -> int:
        return len(self.windows)

    def __getitem__(self, index: int) -> dict[str, Any]:
        window = self.windows[index]
        features, base, lengths = make_window(window, self.context_length, self.mean, self.std)
        return {
            "features": features[0],
            "base_depth_m": base[0],
            "valid_length": lengths[0],
            "target_depth_m": torch.tensor(window[-1]["target_depth_m"], dtype=torch.float32),
            "sequence_id": window[-1]["sequence_id"],
        }
