"""共同学習チャンクの境界、教師mask、左右反転を確認する。"""

import cv2
import numpy as np
import torch

from fingertip_depth.joint_dataset import JointChunkDataset


def _row(path, frame, *, target=True, variant="identity", session="a", observed=True):
    x = 0.25 if variant == "identity" else 0.75
    return {
        "split": "train",
        "session_id": session,
        "sequence_id": session,
        "segment_id": "segment",
        "augmentation_variant": variant,
        "fold_id": "in_sample",
        "frame_index": frame,
        "observation_valid": observed,
        "target_valid": target,
        "target_depth_m": 0.2 + frame * 0.01,
        "image_path": str(path),
        "landmark_xy": [[x, 0.5]] * 4,
        "delta_time_seconds": 0.0 if frame == 0 else 0.017,
    }


def _image(path):
    bgr = np.zeros((2, 4, 3), dtype=np.uint8)
    bgr[:, :2] = (0, 0, 255)
    bgr[:, 2:] = (255, 0, 0)
    assert cv2.imwrite(str(path), bgr)


def test_hflip_changes_image_once_and_preserves_cached_xy(tmp_path):
    path = tmp_path / "frame.png"
    _image(path)
    rows = [_row(path, 0), _row(path, 0, variant="hflip")]
    data = JointChunkDataset(rows, split="train", context_length=8, block_size=8, image_size=4)

    identity, flipped = data[0], data[1]
    assert identity["images_uint8"].shape == (1, 3, 4, 4)
    assert identity["images_uint8"].dtype == torch.uint8
    assert identity["images_uint8"][0, :, 0, 0].tolist() == [255, 0, 0]
    assert flipped["images_uint8"][0, :, 0, 0].tolist() == [0, 0, 255]
    assert identity["landmark_xy"][0, 0].tolist() == [-0.5, 0.0]
    assert flipped["landmark_xy"][0, 0].tolist() == [0.5, 0.0]


def test_each_valid_target_once_with_teacher_mask_and_boundary(tmp_path):
    path = tmp_path / "frame.png"
    _image(path)
    rows = [
        _row(path, 0),
        _row(path, 1, target=False),
        _row(path, 2),
        _row(path, 3),
        _row(path, 4, target=False, observed=False),
        _row(path, 5),
        _row(path, 6, session="b"),
    ]
    data = JointChunkDataset(rows, split="train", context_length=3, block_size=2, image_size=4)

    assert len(data) == 4
    assert data[0]["target_positions"].tolist() == [0]
    assert data[1]["target_positions"].tolist() == [2, 3]
    assert data[1]["delta_time_seconds"].shape == (4,)
    assert data[1]["landmark_xy"].shape == (4, 4, 2)
    assert data[2]["images_uint8"].shape[0] == 1
    assert data[3]["sequence_id"] == "b"
    targets = torch.cat([data[i]["target_depth_m"] for i in range(len(data))])
    assert torch.allclose(targets, torch.tensor([0.2, 0.22, 0.23, 0.25, 0.26]))


def test_image_cache_matches_decode_and_reuses_verified_file(tmp_path, monkeypatch):
    from fingertip_depth.joint_image_cache import build_joint_image_cache

    path = tmp_path / "frame.png"
    _image(path)
    rows = [
        _row(path, 0),
        _row(path, 0, variant="hflip"),
        _row(path, 1, target=False, observed=False),
    ]
    direct = JointChunkDataset(rows, split="train", context_length=8, block_size=8, image_size=4)
    expected = [direct[i]["images_uint8"] for i in range(len(direct))]
    original_imread = cv2.imread
    reads = 0

    def counted_imread(*args, **kwargs):
        nonlocal reads
        reads += 1
        return original_imread(*args, **kwargs)

    monkeypatch.setattr(cv2, "imread", counted_imread)
    options = {
        "observations_sha256": "observations-digest",
        "image_size": 4,
        "output_dir": tmp_path / "cache",
        "workers": 2,
    }
    cache_path = build_joint_image_cache(rows, **options)
    assert reads == 1
    cached = np.load(cache_path, mmap_mode="r")
    assert cached.shape == (3, 3, 4, 4)
    assert not cached[2].any()
    dataset = JointChunkDataset(
        rows,
        split="train",
        context_length=8,
        block_size=8,
        image_size=4,
        image_cache_path=cache_path,
    )
    for index, image in enumerate(expected):
        assert torch.equal(dataset[index]["images_uint8"], image)
    assert build_joint_image_cache(rows, **options) == cache_path
    assert reads == 1

    with cache_path.open("r+b") as target:
        target.seek(-1, 2)
        target.write(b"\xff")
    assert build_joint_image_cache(rows, **options) == cache_path
    assert reads == 2
