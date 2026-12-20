"""Slice accuracy / macro-F1 by lighting, head angle and any manifest attribute column.

    uv run python scripts/bias_check.py --ckpt best.ckpt \
        --manifest data/processed/rafdb/manifest.csv --split test --out reports/bias_rafdb

Writes bias_metrics.json, bias_report.md, bias_slices.png and attributes.csv (per image).
Extra manifest columns with few distinct values (e.g. glasses, gender, race, age_group) are
sliced automatically; restrict with --slice-cols. For RAF-DB's gender/race/age annotations run
scripts/merge_rafdb_attributes.py first and pass the manifest it writes.
See src/prosopo/fairness.py for the attribute definitions and thresholds.
"""

from __future__ import annotations

import argparse
import json
import logging

from prosopo.fairness import MIN_RELIABLE_N, run_bias_check


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--split", default="test", choices=["train", "val", "test"])
    ap.add_argument("--out", required=True, help="output directory")
    ap.add_argument("--batch-size", type=int, default=128)
    ap.add_argument("--num-workers", type=int, default=4)
    ap.add_argument("--device", default=None)
    ap.add_argument(
        "--slice-cols",
        nargs="*",
        default=None,
        help="manifest columns to slice on (default: auto-detect categorical extra columns)",
    )
    ap.add_argument(
        "--no-landmarks", action="store_true", help="skip face detection (head angle = unknown)"
    )
    ap.add_argument("--detector", default="auto", choices=["auto", "yunet", "haar"])
    ap.add_argument(
        "--glasses-heuristic",
        action="store_true",
        help="add the UNVALIDATED edge-based glasses heuristic as a slice",
    )
    ap.add_argument("--n-bootstrap", type=int, default=1000)
    ap.add_argument("--min-n", type=int, default=MIN_RELIABLE_N)
    ap.add_argument("--seed", type=int, default=0)
    return ap


def main(argv: list[str] | None = None) -> dict:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    args = build_parser().parse_args(argv)
    report = run_bias_check(
        args.ckpt,
        args.manifest,
        args.split,
        args.out,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        device=args.device,
        detect=not args.no_landmarks,
        detector_backend=args.detector,
        glasses_heuristic=args.glasses_heuristic,
        slice_columns=args.slice_cols,
        n_bootstrap=args.n_bootstrap,
        min_n=args.min_n,
        seed=args.seed,
    )
    summary = {
        attr: {k: res.get(k) for k in ("acc_gap", "macro_f1_gap")}
        for attr, res in report["attributes"].items()
    }
    print(json.dumps({"n": report["n"], "overall": report["overall"], "gaps": summary}, indent=2))
    return report


if __name__ == "__main__":
    main()
