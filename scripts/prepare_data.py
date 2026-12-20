"""Build manifest CSVs from the original dataset releases.

    uv run python scripts/prepare_data.py ferplus --fer2013 raw/fer2013.csv \
        --ferplus raw/fer2013new.csv --out data/processed/ferplus
    uv run python scripts/prepare_data.py rafdb --root raw/RAF-DB/basic --out data/processed/rafdb
    uv run python scripts/prepare_data.py affectnet --root raw/AffectNet --classes 8 \
        --out data/processed/affectnet8
"""

from __future__ import annotations

import argparse
import logging
from pathlib import Path

from prosopo.data.manifests import prepare_affectnet, prepare_ferplus, prepare_rafdb


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    sub = ap.add_subparsers(dest="dataset", required=True)

    f = sub.add_parser("ferplus")
    f.add_argument("--fer2013", type=Path, required=True)
    f.add_argument("--ferplus", type=Path, required=True)
    f.add_argument("--out", type=Path, required=True)
    f.add_argument(
        "--protocol",
        choices=["majority", "plurality"],
        default="majority",
        help="FER+ label protocol (default: the official majority protocol)",
    )

    r = sub.add_parser("rafdb")
    r.add_argument("--root", type=Path, required=True)
    r.add_argument("--out", type=Path, required=True)
    r.add_argument("--val-fraction", type=float, default=0.1)
    r.add_argument("--seed", type=int, default=0)

    a = sub.add_parser("affectnet")
    a.add_argument("--root", type=Path, required=True)
    a.add_argument("--out", type=Path, required=True)
    a.add_argument("--classes", type=int, choices=[7, 8], default=8)
    a.add_argument("--val-fraction", type=float, default=0.05)
    a.add_argument("--seed", type=int, default=0)
    a.add_argument("--no-crop", action="store_true")

    args = ap.parse_args()
    if args.dataset == "ferplus":
        prepare_ferplus(args.fer2013, args.ferplus, args.out, protocol=args.protocol)
    elif args.dataset == "rafdb":
        prepare_rafdb(args.root, args.out, args.val_fraction, args.seed)
    else:
        prepare_affectnet(
            args.root, args.out, args.classes, args.val_fraction, args.seed, crop=not args.no_crop
        )


if __name__ == "__main__":
    main()
