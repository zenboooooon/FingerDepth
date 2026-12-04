"""固定Studentのcheckpoint復元と共通前処理。"""

from __future__ import annotations

from dataclasses import fields
from pathlib import Path

import cv2
import numpy as np
import torch

from .student_model import FingertipDepthStudent, StudentModelConfig
from .student_training import StudentTrainingConfig
from .video_cache import sha256_file


def resize_student_image_uint8(
    bgr: np.ndarray, image_size: int, *, flip: bool = False
) -> np.ndarray:
    if flip:
        bgr = cv2.flip(bgr, 1)
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    resized = cv2.resize(rgb, (image_size, image_size), interpolation=cv2.INTER_CUBIC)
    return np.ascontiguousarray(resized.transpose(2, 0, 1))


def preprocess_student_image(
    bgr: np.ndarray, config: StudentTrainingConfig, *, flip: bool = False
) -> torch.Tensor:
    image = (
        torch.from_numpy(resize_student_image_uint8(bgr, config.image_size, flip=flip)).float()
        / 255
    )
    mean = torch.tensor(config.image_mean).view(3, 1, 1)
    std = torch.tensor(config.image_std).view(3, 1, 1)
    return (image - mean) / std


def load_student_checkpoint(
    path: Path, *, device: str = "cpu", expected_sha256: str | None = None
) -> tuple[FingertipDepthStudent, StudentTrainingConfig, str, dict]:
    path = path.resolve()
    digest = sha256_file(path)
    if expected_sha256 and expected_sha256 != digest:
        raise ValueError("student checkpoint SHA-256 mismatch")
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    if (
        checkpoint.get("format") != "fingertip-depth-student-checkpoint"
        or checkpoint.get("format_version") != 2
    ):
        raise ValueError("unsupported student checkpoint")
    model_raw = checkpoint["model_config"]
    model_values = {
        field.name: model_raw[field.name]
        for field in fields(StudentModelConfig)
        if field.name in model_raw
    }
    model_values["pretrained_image_encoder"] = False
    model_values["landmark_indices"] = tuple(model_values["landmark_indices"])
    training_raw = checkpoint["training_config"]
    training_values = {
        field.name: training_raw[field.name]
        for field in fields(StudentTrainingConfig)
        if field.name in training_raw
    }
    for key in ("image_mean", "image_std"):
        if key in training_values:
            training_values[key] = tuple(training_values[key])
    config = StudentTrainingConfig(**training_values)
    model = FingertipDepthStudent(StudentModelConfig(**model_values), initial_depth_bias_m=0)
    model.load_state_dict(checkpoint["model_state_dict"], strict=True)
    model.to(device).eval()
    return model, config, digest, checkpoint


def predict_student(
    model: FingertipDepthStudent,
    config: StudentTrainingConfig,
    image_path: Path,
    landmark_xy: list[list[float]],
    *,
    device: str = "cpu",
    flip: bool = False,
    expected_png_sha256: str | None = None,
) -> float:
    if expected_png_sha256 and sha256_file(image_path) != expected_png_sha256:
        raise ValueError(f"image SHA-256 mismatch: {image_path}")
    bgr = cv2.imread(str(image_path), cv2.IMREAD_COLOR)
    if bgr is None:
        raise ValueError(f"unreadable image: {image_path}")
    image = preprocess_student_image(bgr, config, flip=flip).unsqueeze(0).to(device)
    xy = torch.tensor(landmark_xy, dtype=torch.float32)
    if flip:
        xy[:, 0] = 1 - xy[:, 0]
    xy = (xy * 2 - 1).unsqueeze(0).to(device)
    with (
        torch.inference_mode(),
        torch.autocast(
            device_type=torch.device(device).type,
            dtype=torch.bfloat16,
            enabled=config.precision == "bfloat16" and torch.device(device).type == "cuda",
        ),
    ):
        return float(model(image, xy).float().item())


def predict_student_frames(
    model: FingertipDepthStudent,
    config: StudentTrainingConfig,
    requests: list[tuple[int, Path, list[list[float]], str]],
    *,
    device: str = "cpu",
    include_hflip: bool = False,
    batch_size: int = 32,
) -> dict[int, tuple[float, float | None]]:
    """画像を一度だけ読み、identityと必要なhflipをまとめて推論する。"""
    if batch_size < 1:
        raise ValueError("batch_size must be positive")
    results: dict[int, tuple[float, float | None]] = {}
    images: list[torch.Tensor] = []
    coordinates: list[torch.Tensor] = []
    metadata: list[tuple[int, bool]] = []

    def flush() -> None:
        if not images:
            return
        with (
            torch.inference_mode(),
            torch.autocast(
                device_type=torch.device(device).type,
                dtype=torch.bfloat16,
                enabled=config.precision == "bfloat16" and torch.device(device).type == "cuda",
            ),
        ):
            values = model(torch.stack(images).to(device), torch.stack(coordinates).to(device))
        for (frame, flipped), value in zip(metadata, values.float().cpu().tolist(), strict=True):
            old = results.get(frame, (float("nan"), None))
            results[frame] = (old[0], value) if flipped else (value, old[1])
        images.clear()
        coordinates.clear()
        metadata.clear()

    for frame, path, xy, digest in requests:
        if sha256_file(path) != digest:
            raise ValueError(f"image SHA-256 mismatch: {path}")
        bgr = cv2.imread(str(path), cv2.IMREAD_COLOR)
        if bgr is None:
            raise ValueError(f"unreadable image: {path}")
        for flipped in (False, True) if include_hflip else (False,):
            images.append(preprocess_student_image(bgr, config, flip=flipped))
            points = torch.tensor(xy, dtype=torch.float32)
            if flipped:
                points[:, 0] = 1 - points[:, 0]
            coordinates.append(points * 2 - 1)
            metadata.append((frame, flipped))
            if len(images) >= batch_size:
                flush()
    flush()
    return results
