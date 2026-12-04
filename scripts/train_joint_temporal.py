"""Studentと時系列Transformerを凍結せずに同時微調整する。"""

import argparse
from pathlib import Path

from fingertip_depth.joint_training import train_joint


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()
    print(train_joint(args.config, device=args.device))


if __name__ == "__main__":
    main()
