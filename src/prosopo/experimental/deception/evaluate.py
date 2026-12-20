"""Speaker-grouped evaluation of deception classification from facial-expression features.

The point of this script is to *measure* whether expression features carry any signal, with
controls that make a null result visible: grouped folds, a majority baseline, bootstrap CIs and
a permutation test. See README.md before interpreting anything it prints.
"""

from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path

import numpy as np
import pandas as pd

from prosopo.experimental.deception import WARNING

log = logging.getLogger(__name__)


def grouped_cv_evaluation(
    X: np.ndarray,
    y: np.ndarray,
    groups: np.ndarray,
    n_splits: int = 5,
    n_permutations: int = 1000,
    n_bootstrap: int = 2000,
    seed: int = 0,
    C: float = 0.1,
) -> dict:
    """Strongly L2-regularised logistic regression (fixed ``C``: tuning it on ~100 clips adds
    more variance than it removes) evaluated with speaker-grouped K-fold."""
    from sklearn.impute import SimpleImputer
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import accuracy_score, roc_auc_score
    from sklearn.model_selection import GroupKFold, cross_val_predict, permutation_test_score
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    n_splits = min(n_splits, len(np.unique(groups)))
    cv = GroupKFold(n_splits=n_splits)
    model = make_pipeline(
        SimpleImputer(strategy="median"),
        StandardScaler(),
        LogisticRegression(C=C, max_iter=5000, class_weight="balanced"),
    )
    proba = cross_val_predict(model, X, y, groups=groups, cv=cv, method="predict_proba")[:, 1]
    pred = (proba >= 0.5).astype(int)
    acc = accuracy_score(y, pred)
    auc = roc_auc_score(y, proba) if len(np.unique(y)) == 2 else float("nan")

    rng = np.random.default_rng(seed)
    boot = []
    for _ in range(n_bootstrap):
        idx = rng.integers(0, len(y), len(y))
        boot.append(accuracy_score(y[idx], pred[idx]))

    _, perm_scores, p_value = permutation_test_score(
        model,
        X,
        y,
        groups=groups,
        cv=cv,
        n_permutations=n_permutations,
        random_state=seed,
        scoring="accuracy",
    )
    majority = max(np.mean(y), 1 - np.mean(y))
    return {
        "n_clips": len(y),
        "n_subjects": len(np.unique(groups)),
        "n_folds": n_splits,
        "accuracy": float(acc),
        "accuracy_ci95": [float(np.percentile(boot, 2.5)), float(np.percentile(boot, 97.5))],
        "roc_auc": float(auc),
        "majority_baseline": float(majority),
        "permutation_mean_accuracy": float(np.mean(perm_scores)),
        "permutation_p_value": float(p_value),
        "significant_at_0.05": bool(p_value < 0.05),
        "warning": WARNING,
    }


def main() -> None:
    logging.basicConfig(level=logging.INFO)
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--clips", required=True, help="CSV with columns path,label,subject")
    ap.add_argument("--out", required=True)
    ap.add_argument("--sample-fps", type=float, default=5.0)
    ap.add_argument(
        "--acknowledge-limitations",
        action="store_true",
        help="Required. Confirms you have read deception/README.md.",
    )
    args = ap.parse_args()
    if not args.acknowledge_limitations:
        raise SystemExit(f"{WARNING}\nRe-run with --acknowledge-limitations to continue.")
    log.warning(WARNING)

    from prosopo.experimental.deception.features import frame_predictions, summarize
    from prosopo.inference import Predictor

    clips = pd.read_csv(args.clips)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    cache = out / "features.npz"
    if cache.exists():
        X = np.load(cache)["X"]
    else:
        predictor = Predictor(args.ckpt)
        X = np.stack(
            [summarize(frame_predictions(predictor, p, args.sample_fps)) for p in clips["path"]]
        )
        np.savez(cache, X=X)
    report = grouped_cv_evaluation(X, clips["label"].to_numpy(), clips["subject"].to_numpy())
    (out / "deception_report.json").write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
