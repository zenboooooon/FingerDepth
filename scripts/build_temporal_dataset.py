"""prepared動画とDepth Pro教師から時系列観測を生成する。"""

import argparse
import json
from pathlib import Path

from fingertip_depth.temporal_dataset import audit, build_cache, read_config


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--audit-only", action="store_true")
    args = parser.parse_args()
    if args.audit_only:
        print(json.dumps(audit(read_config(args.config)), indent=2))
    else:
        print(build_cache(args.config, device=args.device))


if __name__ == "__main__":
    main()
