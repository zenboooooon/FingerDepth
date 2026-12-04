"""Studentと時系列モデルを共同学習するための画像チャンクDataset。"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import torch
from torch.utils.data import Dataset

from .student_inference import resize_student_image_uint8


class JointChunkDataset(Dataset):
    def __init__(
        self,
        rows: list[dict],
        *,
        split: str,
        context_length: int,
        block_size: int,
        image_size: int,
        image_cache_path: Path | None = None,
    ) -> None:
        if min(context_length, block_size, image_size) < 1:
            raise ValueError("context_length, block_size and image_size must be positive")
        self.image_size = image_size
        self.image_cache_path = Path(image_cache_path) if image_cache_path is not None else None
        self._image_cache: np.memmap | None = None
        self._image_cache_pid: int | None = None
        self._row_count = len(rows)
        self.chunks: list[tuple[list[dict], list[int]]] = []
        self._chunk_row_indices: list[list[int]] = []
        groups: list[list[tuple[int, dict]]] = []
        current: list[tuple[int, dict]] = []
        previous_key: tuple | None = None
        previous_frame: int | None = None
        for row_index, row in enumerate(rows):
            if row["split"] != split or not row["observation_valid"]:
                if current:
                    groups.append(current)
                    current = []
                previous_key = None
                previous_frame = None
                continue
            key = tuple(
                row[field]
                for field in (
                    "split",
                    "session_id",
                    "sequence_id",
                    "segment_id",
                    "augmentation_variant",
                    "fold_id",
                )
            )
            frame = int(row["frame_index"])
            if current and (key != previous_key or frame != previous_frame + 1):
                groups.append(current)
                current = []
            current.append((row_index, row))
            previous_key = key
            previous_frame = frame
        if current:
            groups.append(current)

        for group in groups:
            for start in range(0, len(group), block_size):
                stop = min(start + block_size, len(group))
                targets = [index for index in range(start, stop) if group[index][1]["target_valid"]]
                if not targets:
                    continue
                history_start = max(0, start - context_length + 1)
                source = group[history_start:stop]
                self.chunks.append(
                    ([row for _, row in source], [index - history_start for index in targets])
                )
                self._chunk_row_indices.append([index for index, _ in source])

    def __len__(self) -> int:
        return len(self.chunks)

    def _cached_images(self, index: int) -> torch.Tensor:
        pid = os.getpid()
        if self._image_cache is None or self._image_cache_pid != pid:
            images = np.load(self.image_cache_path, mmap_mode="r")
            expected_shape = (self._row_count, 3, self.image_size, self.image_size)
            if images.shape != expected_shape or images.dtype != np.uint8:
                raise ValueError("joint image cache shape or dtype differs from observations")
            self._image_cache = images
            self._image_cache_pid = pid
        # 高速な行選択結果を独立した書き込み可能な配列として返す。
        selected = np.array(self._image_cache[self._chunk_row_indices[index]], copy=True)
        return torch.from_numpy(selected)

    def __getstate__(self) -> dict:
        state = self.__dict__.copy()
        state["_image_cache"] = None
        state["_image_cache_pid"] = None
        return state

    def __getitem__(self, index: int) -> dict[str, Any]:
        rows, target_positions = self.chunks[index]
        if self.image_cache_path is not None:
            images_uint8 = self._cached_images(index)
        else:
            images = []
            for row in rows:
                path = row["image_path"]
                bgr = cv2.imread(str(path), cv2.IMREAD_COLOR)
                if bgr is None:
                    raise ValueError(f"unreadable image: {path}")
                images.append(
                    resize_student_image_uint8(
                        bgr, self.image_size, flip=row["augmentation_variant"] == "hflip"
                    )
                )
            images_uint8 = torch.from_numpy(np.stack(images))
        xy = torch.tensor([row["landmark_xy"] for row in rows], dtype=torch.float32)
        return {
            "images_uint8": images_uint8,
            "landmark_xy": xy.mul_(2).sub_(1),
            "delta_time_seconds": torch.tensor(
                [row["delta_time_seconds"] for row in rows], dtype=torch.float32
            ),
            "target_positions": torch.tensor(target_positions, dtype=torch.int64),
            "target_depth_m": torch.tensor(
                [rows[position]["target_depth_m"] for position in target_positions],
                dtype=torch.float32,
            ),
            "sequence_id": rows[0]["sequence_id"],
        }
