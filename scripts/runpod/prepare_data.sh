#!/usr/bin/env bash
# Build manifests on the volume from the original dataset releases.
#
#   bash scripts/runpod/prepare_data.sh                 # every dataset found under /workspace/raw
#   bash scripts/runpod/prepare_data.sh rafdb affectnet8
#   FORCE=1 bash scripts/runpod/prepare_data.sh ferplus # rebuild an existing manifest
#
# Expected raw layout (upload these to the network volume; never to a public bucket):
#   /workspace/raw/ferplus/fer2013.csv, /workspace/raw/ferplus/fer2013new.csv
#   /workspace/raw/RAF-DB/basic/{EmoLabel,Image/aligned,Annotation/manual}
#   /workspace/raw/AffectNet/{training.csv,validation.csv,Manually_Annotated_Images}
# Output: /workspace/data/processed/<ferplus|rafdb|affectnet7|affectnet8>/manifest.csv
# Run it on the pod: RAF-DB manifests reference raw images by path relative to the manifest.
set -euo pipefail

here="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck source=scripts/runpod/env.sh
source "$here/env.sh"
FORCE="${FORCE:-0}"
prep=(python "$REPO_DIR/scripts/prepare_data.py")

[[ "${1:-}" == "-h" || "${1:-}" == "--help" ]] && { sed -n '2,14p' "${BASH_SOURCE[0]}"; exit 0; }

available() {
    case "$1" in
        ferplus) [[ -f "$RAW_ROOT/ferplus/fer2013.csv" && -f "$RAW_ROOT/ferplus/fer2013new.csv" ]] ;;
        rafdb) [[ -f "$RAW_ROOT/RAF-DB/basic/EmoLabel/list_patition_label.txt" ]] ;;
        affectnet7 | affectnet8) [[ -f "$RAW_ROOT/AffectNet/training.csv" ]] ;;
        *) die "unknown dataset '$1' (ferplus, rafdb, affectnet7, affectnet8)" ;;
    esac
}

if [[ $# -gt 0 ]]; then
    datasets=("$@")
else
    datasets=()
    for d in ferplus rafdb affectnet8 affectnet7; do
        if available "$d"; then datasets+=("$d"); fi
    done
    [[ ${#datasets[@]} -gt 0 ]] || die "no raw datasets found under $RAW_ROOT (see --help)"
fi

for d in "${datasets[@]}"; do
    out="$DATA_ROOT/$d"
    available "$d" || die "raw files for $d not found under $RAW_ROOT (see --help)"
    if [[ -f "$out/manifest.csv" && "$FORCE" != "1" ]]; then
        log "$d: $out/manifest.csv exists; skipping (FORCE=1 to rebuild)"
        continue
    fi
    log "$d -> $out"
    case "$d" in
        ferplus)
            prosopo_run "${prep[@]}" ferplus --fer2013 "$RAW_ROOT/ferplus/fer2013.csv" \
                --ferplus "$RAW_ROOT/ferplus/fer2013new.csv" --out "$out"
            ;;
        rafdb)
            prosopo_run "${prep[@]}" rafdb --root "$RAW_ROOT/RAF-DB/basic" --out "$out"
            ;;
        affectnet8 | affectnet7)
            prosopo_run "${prep[@]}" affectnet --root "$RAW_ROOT/AffectNet" \
                --classes "${d#affectnet}" --out "$out"
            ;;
    esac
done

# RAF-DB gender / race / age annotations for the bias check, when present.
manual="$RAW_ROOT/RAF-DB/basic/Annotation/manual"
if [[ -f "$DATA_ROOT/rafdb/manifest.csv" && -d "$manual" ]]; then
    if [[ ! -f "$DATA_ROOT/rafdb/manifest_attributes.csv" || "$FORCE" == "1" ]]; then
        log "rafdb: merging manual attribute annotations"
        prosopo_run python "$REPO_DIR/scripts/merge_rafdb_attributes.py" \
            --manifest "$DATA_ROOT/rafdb/manifest.csv" --annotations "$manual"
    fi
fi
log "Done. Manifests under $DATA_ROOT"
