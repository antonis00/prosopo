# shellcheck shell=bash
# Shared settings for the RunPod scripts. Sourced, not executed.
# Everything that must survive a pod stop lives on the network volume at /workspace.

export WORKSPACE="${WORKSPACE:-/workspace}"
export REPO_DIR="${PROSOPO_REPO_DIR:-$WORKSPACE/prosopo}"
export DATA_ROOT="${DATA_ROOT:-$WORKSPACE/data/processed}"
export RAW_ROOT="${RAW_ROOT:-$WORKSPACE/raw}"
export OUT_ROOT="${OUT_ROOT:-$WORKSPACE/outputs}"

# Caches on the volume, so pretrained weights (timm / Hugging Face) and the YuNet face
# detector are downloaded once per volume, not once per pod.
export HF_HOME="${HF_HOME:-$WORKSPACE/.cache/huggingface}"
export TORCH_HOME="${TORCH_HOME:-$WORKSPACE/.cache/torch}"
export PROSOPO_CACHE="${PROSOPO_CACHE:-$WORKSPACE/.cache/prosopo}"
export UV_CACHE_DIR="${UV_CACHE_DIR:-$WORKSPACE/.cache/uv}"
export UV_PYTHON_INSTALL_DIR="${UV_PYTHON_INSTALL_DIR:-$WORKSPACE/.local/share/uv/python}"
# The uv cache and the venv are on different filesystems on RunPod; hardlinks cannot work.
export UV_LINK_MODE="${UV_LINK_MODE:-copy}"
export PATH="$WORKSPACE/.local/bin:$PATH"
export PYTHONUNBUFFERED=1

# Run a Python entry point: the image's preinstalled environment (PROSOPO_NO_UV=1, set by
# docker/Dockerfile.train) or the repo's uv-managed .venv (setup.sh).
prosopo_run() {
    if [[ "${PROSOPO_NO_UV:-0}" == "1" ]]; then
        "$@"
    else
        uv run --project "$REPO_DIR" --frozen --no-sync "$@"
    fi
}

log() { printf '[%s] %s\n' "$(date -u +%H:%M:%S)" "$*" >&2; }
die() { log "ERROR: $*"; exit 1; }
