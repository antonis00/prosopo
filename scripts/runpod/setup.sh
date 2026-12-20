#!/usr/bin/env bash
# One-time (and idempotent) pod setup for the RunPod PyTorch template route.
#
#   REPO_URL=https://github.com/<org>/prosopo.git bash setup.sh
#   # later pods, or to update the code:
#   bash /workspace/prosopo/scripts/runpod/setup.sh
#
# Installs uv onto the volume, clones or fast-forwards the repo into /workspace/prosopo
# (or uses a copy you uploaded there), runs `uv sync` from uv.lock, then checks the GPU.
#
# Environment:
#   REPO_URL   git URL to clone when /workspace/prosopo does not exist yet
#   REPO_REF   branch or tag to check out (default: the remote's default branch)
#   EXTRAS     optional extras to install (default: "tracking" = wandb)
#   SKIP_GPU_CHECK=1  skip the nvidia-smi / torch.cuda check (CPU pods)
set -euo pipefail

here="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck source=scripts/runpod/env.sh
source "$here/env.sh"

REPO_URL="${REPO_URL:-}"
REPO_REF="${REPO_REF:-}"
EXTRAS="${EXTRAS:-tracking}"

mkdir -p "$WORKSPACE/.local/bin" "$UV_CACHE_DIR" "$HF_HOME" "$TORCH_HOME" "$PROSOPO_CACHE" \
    "$DATA_ROOT" "$RAW_ROOT" "$OUT_ROOT"

# ------------------------------------------------------------------------- uv ----
if ! command -v uv >/dev/null 2>&1; then
    log "Installing uv into $WORKSPACE/.local/bin"
    curl -LsSf https://astral.sh/uv/install.sh \
        | env UV_INSTALL_DIR="$WORKSPACE/.local/bin" UV_NO_MODIFY_PATH=1 sh
fi
log "uv: $(uv --version)"

# ----------------------------------------------------------------------- repo ----
if [[ -d "$REPO_DIR/.git" ]]; then
    if [[ -n "$(git -C "$REPO_DIR" status --porcelain --untracked-files=no)" ]]; then
        log "WARNING: $REPO_DIR has local changes; not updating it"
    else
        log "Updating $REPO_DIR"
        git -C "$REPO_DIR" fetch --tags --prune origin
        if [[ -n "$REPO_REF" ]]; then
            git -C "$REPO_DIR" checkout "$REPO_REF"
        fi
        if git -C "$REPO_DIR" symbolic-ref -q HEAD >/dev/null; then
            git -C "$REPO_DIR" pull --ff-only
        fi
    fi
elif [[ -f "$REPO_DIR/pyproject.toml" ]]; then
    log "Using the uploaded copy in $REPO_DIR (no .git; it will not be updated)"
elif [[ -n "$REPO_URL" ]]; then
    log "Cloning $REPO_URL into $REPO_DIR"
    git clone ${REPO_REF:+--branch "$REPO_REF"} "$REPO_URL" "$REPO_DIR"
else
    die "$REPO_DIR does not exist. Set REPO_URL=<git url> or upload the repo there."
fi

# ------------------------------------------------------------------- packages ----
extra_args=()
for e in $EXTRAS; do extra_args+=(--extra "$e"); done
log "uv sync (locked) ${extra_args[*]}"
(cd "$REPO_DIR" && uv sync --frozen "${extra_args[@]}")

# ------------------------------------------------------------------------ GPU ----
if [[ "${SKIP_GPU_CHECK:-0}" != "1" ]]; then
    command -v nvidia-smi >/dev/null 2>&1 || die "nvidia-smi not found: is this a GPU pod?"
    nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader
    (cd "$REPO_DIR" && uv run --frozen --no-sync python - <<'PY'
import sys

import torch

print(f"torch {torch.__version__}, built for CUDA {torch.version.cuda}")
if not torch.cuda.is_available():
    sys.exit(
        "torch.cuda.is_available() is False. The host driver may be too old for this CUDA "
        "build: pick a pod with a newer CUDA version filter (see docs/RUNPOD.md)."
    )
for i in range(torch.cuda.device_count()):
    p = torch.cuda.get_device_properties(i)
    print(f"cuda:{i} {p.name} {p.total_memory / 2**30:.0f} GiB, bf16={torch.cuda.is_bf16_supported()}")
x = torch.randn(1024, 1024, device="cuda")
torch.cuda.synchronize()
print("GPU matmul ok:", float((x @ x).abs().mean()) > 0)
PY
    )
fi
log "Setup complete. Next: bash $REPO_DIR/scripts/runpod/train.sh rafdb_clip"
