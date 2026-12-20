"""Add RAF-DB's manual gender / race / age-group annotations to a RAF-DB manifest.

    uv run python scripts/merge_rafdb_attributes.py \
        --manifest data/processed/rafdb/manifest.csv \
        --annotations raw/RAF-DB/basic/Annotation/manual

Writes manifest_attributes.csv next to the manifest (relative image paths keep working),
ready for scripts/bias_check.py --manifest .../manifest_attributes.csv.
File format: see prosopo.fairness.parse_rafdb_manual_attributes.
"""

from __future__ import annotations

import argparse
import logging
from pathlib import Path

from prosopo.fairness import merge_rafdb_attributes


def main(argv: list[str] | None = None) -> Path:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--manifest", type=Path, required=True)
    ap.add_argument("--annotations", type=Path, required=True, help="RAF-DB Annotation/manual")
    ap.add_argument("--out", type=Path, default=None)
    args = ap.parse_args(argv)
    if not args.annotations.is_dir():
        raise SystemExit(f"{args.annotations} is not a directory")
    out = merge_rafdb_attributes(args.manifest, args.annotations, args.out)
    print(out)
    return out


if __name__ == "__main__":
    main()
