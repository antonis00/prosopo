#!/usr/bin/env bash
# One-command training run on a RunPod GPU pod.
#
#   bash scripts/runpod/train.sh rafdb_clip
#   SEEDS="1 2 3" bash scripts/runpod/train.sh affectnet8_clip data.batch_size=128
#   STOP_POD=1 bash scripts/runpod/train.sh rafdb_clip logger=wandb
#   bash scripts/runpod/train.sh none data=ferplus model=dinov2_vit_b14
#
# The first argument is an experiment in src/prosopo/configs/experiment (or "none"); the rest
# are Hydra overrides. For each seed it trains, evaluates the best checkpoint on the test
# split (train.py does this; re-run here if missing), runs the slice bias check, and finally
# writes summary.json / summary.md over the seeds to
#   /workspace/outputs/<experiment>/<UTC timestamp>/
#
# Environment:
#   SEEDS="42"        space-separated seeds, one run each (do not pass seed=... yourself)
#   BIAS_CHECK=1      run scripts/bias_check.py on the test split (0 to skip)
#   STOP_POD=0        1: stop this pod when the script exits, success or failure
#   DATA_ROOT         processed datasets (default /workspace/data/processed)
#   OUT_ROOT          outputs (default /workspace/outputs)
set -euo pipefail

here="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck source=scripts/runpod/env.sh
source "$here/env.sh"

usage() { sed -n '2,24p' "${BASH_SOURCE[0]}"; exit "${1:-0}"; }
[[ $# -ge 1 ]] || usage 1
[[ "$1" == "-h" || "$1" == "--help" ]] && usage 0

EXPERIMENT="$1"
shift
OVERRIDES=("$@")
SEEDS="${SEEDS:-42}"
BIAS_CHECK="${BIAS_CHECK:-1}"
STOP_POD="${STOP_POD:-0}"

# ------------------------------------------------------------------- stop pod ----
stop_pod() {
    local status=$?
    if [[ "$STOP_POD" == "1" ]]; then
        log "STOP_POD=1: stopping pod ${RUNPOD_POD_ID:-<unknown>} (exit status $status)"
        sync
        if [[ -z "${RUNPOD_POD_ID:-}" ]]; then
            log "RUNPOD_POD_ID is not set (not on RunPod?); not stopping anything"
        elif command -v runpodctl >/dev/null 2>&1; then
            # Current CLI syntax is `runpodctl pod stop`; older releases use `runpodctl stop pod`.
            runpodctl pod stop "$RUNPOD_POD_ID" || runpodctl stop pod "$RUNPOD_POD_ID" \
                || log "runpodctl failed; STOP THE POD FROM THE CONSOLE"
        elif [[ -n "${RUNPOD_API_KEY:-}" ]]; then
            # REST fallback (documented in RunPod's "Manage Pods" guide).
            curl -fsS --request POST \
                --url "https://api.runpod.io/v2/pods/$RUNPOD_POD_ID/action" \
                --header "Authorization: Bearer $RUNPOD_API_KEY" \
                --header 'Content-Type: application/json' \
                --data '{"action":"stop"}' || log "REST stop failed; STOP THE POD FROM THE CONSOLE"
        else
            log "neither runpodctl nor RUNPOD_API_KEY available; STOP THE POD FROM THE CONSOLE"
        fi
    fi
}
trap stop_pod EXIT

for o in "${OVERRIDES[@]}"; do
    case "$o" in
        seed=* | +seed=*) die "use SEEDS=\"1 2 3\" instead of a seed= override" ;;
        --multirun | -m) die "--multirun is not supported here; use SEEDS" ;;
    esac
done

exp_args=()
[[ "$EXPERIMENT" != "none" ]] && exp_args=("+experiment=$EXPERIMENT")

# -------------------------------------------------------------- resolve data ----
# Compose the config (experiment + overrides) to find the dataset name and manifest.
resolved="$(prosopo_run python - "${exp_args[@]}" "${OVERRIDES[@]}" <<'PY'
import sys
from pathlib import Path

from hydra import compose, initialize_config_module

overrides = [o for o in sys.argv[1:] if not o.startswith(("hydra.", "hydra/"))]
with initialize_config_module("prosopo.configs", version_base="1.3"):
    cfg = compose("config", overrides=overrides)
manifest = Path(cfg.data.manifest)
user_set = any(o.split("=", 1)[0].lstrip("+~") == "data.manifest" for o in overrides)
print(cfg.data.name, manifest.parent.name, "1" if user_set else "0", manifest, sep="\t")
PY
)" || die "could not compose the Hydra config for '$EXPERIMENT' with: ${OVERRIDES[*]:-}"
IFS=$'\t' read -r data_name data_dir user_manifest manifest <<<"$resolved"

if [[ "$user_manifest" == "0" ]]; then
    manifest="$DATA_ROOT/$data_dir/manifest.csv"
    OVERRIDES+=("data.manifest=$manifest")
fi
[[ -f "$manifest" ]] || die "manifest not found: $manifest
Prepare it on the pod with: bash $here/prepare_data.sh $data_dir"

# The RAF-DB and uncropped AffectNet manifests store absolute image paths; make sure they
# point at this volume (a manifest built on another machine will not).
prosopo_run python - "$manifest" <<'PY' || die "images listed in $manifest are missing"
import sys
from pathlib import Path

import pandas as pd

m = Path(sys.argv[1])
paths = pd.read_csv(m, usecols=["path"])["path"]
sample = paths.sample(min(20, len(paths)), random_state=0)
missing = [p for p in sample if not (Path(p) if Path(p).is_absolute() else m.parent / p).exists()]
if missing:
    sys.exit(f"{len(missing)}/{len(sample)} sampled images missing, e.g. {missing[0]}")
print(f"{m}: {len(paths)} rows, sampled images present", file=sys.stderr)
PY

# Manifest with extra attribute columns (from merge_rafdb_attributes.py), for the bias check.
bias_manifest="$manifest"
attr_manifest="$(dirname "$manifest")/manifest_attributes.csv"
[[ -f "$attr_manifest" ]] && bias_manifest="$attr_manifest"

# ---------------------------------------------------------------------- train ----
stamp="$(date -u +%Y-%m-%d_%H-%M-%S)"
run_root="$OUT_ROOT/$EXPERIMENT/$stamp"
mkdir -p "$run_root"
{
    echo "experiment: $EXPERIMENT"
    echo "data: $data_name ($manifest)"
    echo "seeds: $SEEDS"
    printf 'overrides:'; printf ' %q' "${OVERRIDES[@]}"; echo
    echo "git: $(git -C "$REPO_DIR" rev-parse HEAD 2>/dev/null || echo unknown)"
    echo "pod: ${RUNPOD_POD_ID:-unknown} gpu: $(nvidia-smi --query-gpu=name --format=csv,noheader 2>/dev/null | head -1 || echo unknown)"
} | tee "$run_root/run_info.txt"

failed=()
for seed in $SEEDS; do
    run_dir="$run_root/seed$seed"
    mkdir -p "$run_dir"
    log "=== seed $seed -> $run_dir"
    if ! prosopo_run prosopo-train "${exp_args[@]}" "seed=$seed" "hydra.run.dir=$run_dir" \
        "${OVERRIDES[@]}" 2>&1 | tee "$run_dir/train.log"; then
        log "training failed for seed $seed (see $run_dir/train.log)"
        failed+=("$seed")
        continue
    fi

    ckpt="$run_dir/checkpoints/best.ckpt"
    if [[ ! -f "$ckpt" ]]; then
        log "no best.ckpt for seed $seed"
        failed+=("$seed")
        continue
    fi
    if [[ ! -f "$run_dir/eval_test/metrics.json" ]]; then
        log "evaluating $ckpt on the test split"
        prosopo_run prosopo-eval --ckpt "$ckpt" --manifest "$manifest" --split test \
            --out "$run_dir/eval_test" 2>&1 | tee "$run_dir/eval.log" || failed+=("$seed")
    fi
    if [[ "$BIAS_CHECK" == "1" ]]; then
        log "bias check on the test split"
        prosopo_run python "$REPO_DIR/scripts/bias_check.py" --ckpt "$ckpt" \
            --manifest "$bias_manifest" --split test --out "$run_dir/bias_test" \
            2>&1 | tee "$run_dir/bias.log" || log "bias check failed for seed $seed (non-fatal)"
    fi
done

# -------------------------------------------------------------------- summary ----
prosopo_run python - "$run_root" <<'PY'
import json
import statistics as st
import sys
from pathlib import Path

root = Path(sys.argv[1])
rows = []
for d in sorted(root.glob("seed*")):
    m = d / "eval_test" / "metrics.json"
    if not m.exists():
        rows.append({"seed": d.name[4:], "status": "failed"})
        continue
    r = json.loads(m.read_text())
    res = json.loads((d / "result.json").read_text()) if (d / "result.json").exists() else {}
    row = {"seed": d.name[4:], "status": "ok", "best_val": res.get("best_val"),
           "checkpoint": str(d / "checkpoints" / "best.ckpt")}
    row.update({k: r.get(k) for k in ("n", "acc", "balanced_acc", "macro_f1", "ece")})
    bias = d / "bias_test" / "bias_metrics.json"
    if bias.exists():
        b = json.loads(bias.read_text())
        row["max_acc_gap"] = max(
            ((a, g["acc_gap"]["gap"]) for a, g in b["attributes"].items() if g.get("acc_gap")),
            key=lambda t: t[1], default=None,
        )
    rows.append(row)

ok = [r for r in rows if r["status"] == "ok"]
agg = {}
for k in ("acc", "balanced_acc", "macro_f1", "ece"):
    vals = [r[k] for r in ok if r.get(k) is not None]
    if vals:
        agg[k] = {"mean": st.mean(vals), "std": st.stdev(vals) if len(vals) > 1 else 0.0}
summary = {"runs": rows, "test_mean_std_over_seeds": agg}
(root / "summary.json").write_text(json.dumps(summary, indent=2))

lines = [f"# {root.parent.name} / {root.name}", "",
         "| seed | status | test acc | balanced acc | macro-F1 | ECE | largest slice acc gap |",
         "|---|---|---:|---:|---:|---:|---|"]
fmt = lambda v: "" if v is None else f"{v:.4f}"  # noqa: E731
for r in rows:
    gap = r.get("max_acc_gap")
    gap_s = f"{gap[0]}: {gap[1]:.3f}" if gap else ""
    lines.append(f"| {r['seed']} | {r['status']} | {fmt(r.get('acc'))} | "
                 f"{fmt(r.get('balanced_acc'))} | {fmt(r.get('macro_f1'))} | "
                 f"{fmt(r.get('ece'))} | {gap_s} |")
if agg:
    lines += ["", "Mean ± std over seeds: " + ", ".join(
        f"{k} {v['mean']:.4f} ± {v['std']:.4f}" for k, v in agg.items())]
lines += ["", "Per-run 95% bootstrap CIs: seed*/eval_test/metrics.json; "
          "slice report: seed*/bias_test/bias_report.md (see its CIs before reading gaps)."]
(root / "summary.md").write_text("\n".join(lines) + "\n")
print("\n".join(lines))
PY

log "outputs: $run_root"
if [[ ${#failed[@]} -gt 0 ]]; then
    die "failed seeds: ${failed[*]}"
fi
