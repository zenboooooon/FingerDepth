"""共同学習向けに画像を観測行順のuint8配列へ変換する。"""

from __future__ import annotations

import hashlib
import inspect
import json
import os
import sys
import uuid
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np

from .student_inference import resize_student_image_uint8
from .video_cache import sha256_file


def build_joint_image_cache(
    rows: list[dict],
    *,
    observations_sha256: str,
    image_size: int,
    output_dir: Path,
    workers: int = 8,
) -> Path:
    if image_size < 1 or workers < 1:
        raise ValueError("image_size and workers must be positive")
    output_dir = Path(output_dir).resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    shape = (len(rows), 3, image_size, image_size)
    resize_code = inspect.getsource(resize_student_image_uint8).encode()
    fingerprint = {
        "observations_sha256": observations_sha256,
        "image_size": image_size,
        "row_count": len(rows),
        "resize_code_sha256": hashlib.sha256(resize_code).hexdigest(),
        "opencv_version": cv2.__version__,
    }
    digest = hashlib.sha256(json.dumps(fingerprint, sort_keys=True).encode()).hexdigest()
    cache_path = output_dir / f"joint_images_{digest[:16]}.npy"
    manifest_path = output_dir / f"joint_images_{digest[:16]}.json"
    if cache_path.is_file() and manifest_path.is_file():
        manifest = json.loads(manifest_path.read_text())
        if (
            manifest.get("fingerprint") == fingerprint
            and manifest.get("shape") == list(shape)
            and manifest.get("dtype") == "uint8"
            and cache_path.stat().st_size == manifest.get("file_size_bytes")
            and sha256_file(cache_path) == manifest.get("file_sha256")
        ):
            cached = np.load(cache_path, mmap_mode="r")
            if cached.shape == shape and cached.dtype == np.uint8:
                return cache_path

    by_path: dict[str, list[tuple[int, str]]] = defaultdict(list)
    for index, row in enumerate(rows):
        if not row["observation_valid"]:
            continue
        variant = row["augmentation_variant"]
        if variant not in {"identity", "hflip"}:
            raise ValueError(f"unsupported augmentation variant: {variant}")
        by_path[str(row["image_path"])].append((index, variant))

    temporary_path = output_dir / f".{cache_path.stem}.{uuid.uuid4().hex}.npy"
    try:
        images = np.lib.format.open_memmap(temporary_path, mode="w+", dtype=np.uint8, shape=shape)

        def write_path(item: tuple[str, list[tuple[int, str]]]) -> None:
            path, entries = item
            bgr = cv2.imread(path, cv2.IMREAD_COLOR)
            if bgr is None:
                raise ValueError(f"unreadable image: {path}")
            variants = {variant for _, variant in entries}
            resized = {
                variant: resize_student_image_uint8(bgr, image_size, flip=variant == "hflip")
                for variant in variants
            }
            for index, variant in entries:
                images[index] = resized[variant]

        with ThreadPoolExecutor(max_workers=workers) as pool:
            for completed, _ in enumerate(pool.map(write_path, by_path.items()), start=1):
                if completed % 2000 == 0 or completed == len(by_path):
                    print(
                        f"joint image cache: {completed}/{len(by_path)} unique PNGs",
                        file=sys.stderr,
                        flush=True,
                    )
        images.flush()
        os.replace(temporary_path, cache_path)
        manifest = {
            "format": "fingertip-depth-joint-image-cache",
            "format_version": 1,
            "fingerprint": fingerprint,
            "fingerprint_sha256": digest,
            "shape": list(shape),
            "dtype": "uint8",
            "file_size_bytes": cache_path.stat().st_size,
            "file_sha256": sha256_file(cache_path),
            "unique_image_paths": len(by_path),
            "valid_observations": sum(len(entries) for entries in by_path.values()),
        }
        temporary_manifest = manifest_path.with_suffix(".json.tmp")
        temporary_manifest.write_text(json.dumps(manifest, indent=2) + "\n")
        os.replace(temporary_manifest, manifest_path)
    finally:
        temporary_path.unlink(missing_ok=True)
    return cache_path
