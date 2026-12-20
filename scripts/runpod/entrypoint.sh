#!/usr/bin/env bash
# Container entrypoint for docker/Dockerfile.train.
#   <image> rafdb_clip [hydra overrides]   -> scripts/runpod/train.sh
#   <image> prepare [datasets]             -> scripts/runpod/prepare_data.sh
#   <image> bash | <any command>           -> runs it
set -euo pipefail
here="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

case "${1:---help}" in
    -h | --help)
        sed -n '2,5p' "${BASH_SOURCE[0]}"
        ;;
    prepare)
        shift
        exec bash "$here/prepare_data.sh" "$@"
        ;;
    bash | sh | python | prosopo-* | nvidia-smi)
        exec "$@"
        ;;
    *)
        exec bash "$here/train.sh" "$@"
        ;;
esac
