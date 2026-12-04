"""Studentと時系列モデルの同時再学習runを動画順で評価する。"""

import argparse
from pathlib import Path

from fingertip_depth.joint_evaluation import evaluate_joint


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-manifest", type=Path, required=True)
    parser.add_argument("--split", choices=("train", "validation", "test"), default="validation")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--batch-size", type=int, default=32)
    args = parser.parse_args()
    print(
        evaluate_joint(
            args.run_manifest, split=args.split, device=args.device, batch_size=args.batch_size
        )
    )


if __name__ == "__main__":
    main()
