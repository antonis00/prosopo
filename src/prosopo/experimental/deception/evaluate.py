"""Speaker-grouped evaluation of deception classification from facial-expression features.

The point of this script is to *measure* whether expression features carry any signal, with
controls that make a null result visible: grouped folds, a majority baseline, bootstrap CIs and
a subject-level permutation test. See README.md before interpreting anything it prints.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
from pathlib import Path

import numpy as np
import pandas as pd

from prosopo.experimental.deception import WARNING

log = logging.getLogger(__name__)


POSITIVE_LABELS = frozenset({"1", "deceptive", "deception", "lie", "lying"})
NEGATIVE_LABELS = frozenset({"0", "truthful", "truth", "honest"})


def encode_labels(y: np.ndarray | pd.Series) -> np.ndarray:
    """Map clip labels to 0/1 with **1 = deceptive (the positive class)** and 0 = truthful.

    Accepts 0/1 (int, float or bool: True = deceptive) or strings such as ``deceptive`` /
    ``truthful`` and ``lie`` / ``truth`` (case-insensitive). Ambiguous strings such as
    ``"true"`` / ``"false"`` and anything else raise, so a typo cannot silently become a
    class."""
    arr = np.asarray(y)
    if arr.dtype.kind in "biuf":
        vals = set(np.unique(arr).tolist())
        if not vals <= {0, 1}:
            raise ValueError(f"numeric labels must be 0/1 (1 = deceptive), got {sorted(vals)}")
        return arr.astype(int)
    out = np.empty(len(arr), dtype=int)
    for i, v in enumerate(arr):
        key = str(v).strip().lower()
        if key in POSITIVE_LABELS:
            out[i] = 1
        elif key in NEGATIVE_LABELS:
            out[i] = 0
        else:
            raise ValueError(f"unknown label {v!r}; use 1/deceptive/lie or 0/truthful/truth")
    return out


def permute_labels(y: np.ndarray, groups: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """One draw from the subject-level null distribution of labels.

    If every subject has a single label (the usual confound: each speaker is only truthful or
    only deceptive), subject labels are shuffled *between subjects*, so each subject keeps all
    its clips together under one label. This keeps the dependence between clips of the same
    person, which is what makes clip-level shuffles too optimistic. Otherwise (subjects with
    both labels) labels are permuted globally across clips.
    """
    _, first_idx, inverse = np.unique(groups, return_index=True, return_inverse=True)
    first = y[first_idx]  # one label per subject
    if _single_label_subjects(y, groups):
        return rng.permutation(first)[inverse]
    return rng.permutation(y)


def _single_label_subjects(y: np.ndarray, groups: np.ndarray) -> bool:
    _, first_idx, inverse = np.unique(groups, return_index=True, return_inverse=True)
    return bool(np.all(y == y[first_idx][inverse]))


def cluster_bootstrap(
    y: np.ndarray,
    pred: np.ndarray,
    groups: np.ndarray,
    n_bootstrap: int,
    rng: np.random.Generator,
) -> list[float]:
    """Accuracies over bootstrap resamples of *subjects* (with replacement), each contributing
    all of its clips: the unit of independence is the person, not the clip."""
    subjects = np.unique(groups)
    members = [np.flatnonzero(groups == s) for s in subjects]
    accs = []
    for _ in range(n_bootstrap):
        pick = rng.integers(0, len(subjects), len(subjects))
        idx = np.concatenate([members[k] for k in pick])
        accs.append(float(np.mean(y[idx] == pred[idx])))
    return accs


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
    more variance than it removes) evaluated with speaker-grouped K-fold.

    * Labels are encoded with :func:`encode_labels` (1 = deceptive is the positive class).
    * The 95% interval is a cluster bootstrap over subjects (:func:`cluster_bootstrap`).
    * The p-value comes from a subject-level permutation test (:func:`permute_labels`): the
      whole grouped cross-validation is re-run on each permuted label vector, with the same
      folds. (scikit-learn's ``permutation_test_score(groups=...)`` only permutes *within*
      groups, which is not a null for subject-confounded labels.)
    """
    from sklearn.impute import SimpleImputer
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import accuracy_score, roc_auc_score
    from sklearn.model_selection import GroupKFold, cross_val_predict
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    y = encode_labels(y)
    groups = np.asarray(groups)
    n_splits = min(n_splits, len(np.unique(groups)))
    cv = GroupKFold(n_splits=n_splits)
    folds = list(cv.split(X, y, groups))
    model = make_pipeline(
        SimpleImputer(strategy="median", keep_empty_features=True),
        StandardScaler(),
        LogisticRegression(C=C, max_iter=5000, class_weight="balanced"),
    )

    def cv_proba(labels: np.ndarray) -> np.ndarray:
        return cross_val_predict(model, X, labels, cv=folds, method="predict_proba")[:, 1]

    proba = cv_proba(y)
    pred = (proba >= 0.5).astype(int)
    acc = accuracy_score(y, pred)
    auc = roc_auc_score(y, proba) if len(np.unique(y)) == 2 else float("nan")

    rng = np.random.default_rng(seed)
    boot = cluster_bootstrap(y, pred, groups, n_bootstrap, rng)

    perm_scores = []
    for _ in range(n_permutations):
        y_perm = permute_labels(y, groups, rng)
        if len(np.unique(y_perm)) < 2:
            continue
        perm_scores.append(accuracy_score(y_perm, (cv_proba(y_perm) >= 0.5).astype(int)))
    perm = np.asarray(perm_scores)
    p_value = (1 + np.sum(perm >= acc)) / (1 + len(perm))
    majority = max(np.mean(y), 1 - np.mean(y))
    return {
        "n_clips": len(y),
        "n_subjects": len(np.unique(groups)),
        "n_folds": n_splits,
        "positive_class": "deceptive (label 1)",
        "accuracy": float(acc),
        "accuracy_ci95": [float(np.percentile(boot, 2.5)), float(np.percentile(boot, 97.5))],
        "ci_method": "cluster bootstrap over subjects",
        "roc_auc": float(auc),
        "majority_baseline": float(majority),
        "permutation_scheme": "subject-level" if _single_label_subjects(y, groups) else "global",
        "n_permutations": len(perm),
        "permutation_mean_accuracy": float(perm.mean()) if len(perm) else float("nan"),
        "permutation_p_value": float(p_value),
        "significant_at_0.05": bool(p_value < 0.05),
        "warning": WARNING,
    }


def features_cache_key(ckpt: str | Path, clip_paths: list[str], sample_fps: float) -> str:
    """Hash of the checkpoint (path and modification time), the clip list and the frame rate,
    so a cache is never reused for a different model or set of clips."""
    ck = Path(ckpt)
    h = hashlib.sha256()
    h.update(str(ck.resolve()).encode())
    h.update(str(ck.stat().st_mtime_ns).encode())
    h.update(repr(float(sample_fps)).encode())
    for p in clip_paths:
        h.update(b"\0" + str(p).encode())
    return h.hexdigest()[:16]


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

    from prosopo.experimental.deception.features import (
        feature_dim,
        frame_predictions,
        summarize,
    )
    from prosopo.inference import Predictor

    clips = pd.read_csv(args.clips)
    y = encode_labels(clips["label"])  # fail on bad labels before the slow feature pass
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    paths = [str(p) for p in clips["path"]]
    cache = out / f"features_{features_cache_key(args.ckpt, paths, args.sample_fps)}.npz"
    if cache.exists():
        log.info("Using cached features %s", cache)
        X = np.load(cache)["X"]
    else:
        predictor = Predictor(args.ckpt)
        d = feature_dim(predictor)
        X = np.stack(
            [summarize(frame_predictions(predictor, p, args.sample_fps), d) for p in paths]
        )
        np.savez(cache, X=X)
    report = grouped_cv_evaluation(X, y, clips["subject"].to_numpy())
    (out / "deception_report.json").write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
