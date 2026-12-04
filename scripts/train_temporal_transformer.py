"""キャッシュ済み時系列データでTransformerを学習する。"""

import argparse
from pathlib import Path

from fingertip_depth.temporal_training import train


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--seed", type=int)
    parser.add_argument("--context-length", type=int)
    parser.add_argument("--num-workers", type=int)
    args = parser.parse_args()
    print(
        train(
            args.config,
            device=args.device,
            seed=args.seed,
            context_length=args.context_length,
            num_workers=args.num_workers,
        )
    )


if __name__ == "__main__":
    main()
