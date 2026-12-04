"""固定Student・EMA・時系列モデルを同じ動画フレームで評価する。"""

import argparse
from pathlib import Path

from fingertip_depth.temporal_evaluation import evaluate


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-manifest", type=Path, required=True)
    parser.add_argument("--split", choices=("train", "validation", "test"), default="validation")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--ema-alpha", default="auto", help="validationではautoまたは数値")
    parser.add_argument("--benchmark-full-pipeline", action="store_true")
    args = parser.parse_args()
    print(
        evaluate(
            args.run_manifest,
            split=args.split,
            device=args.device,
            ema_alpha=None if args.ema_alpha == "auto" else float(args.ema_alpha),
            benchmark_full_pipeline=args.benchmark_full_pipeline,
        )
    )


if __name__ == "__main__":
    main()
