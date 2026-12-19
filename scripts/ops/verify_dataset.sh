#!/usr/bin/env bash
# Ingest a LeRobot v3 dataset into a verification store and verify it against
# the three branch specs in my_specs/ (image_augmentation, object_pose,
# object_property). Reads the dataset only; never modifies it.
#
# Usage:
#   scripts/ops/verify_dataset.sh <dataset_dir> [options]
#
# Options:
#   --stores DIR      Store parent directory (default: <repo>/stores)
#   --name NAME       Store name (default: basename of dataset dir)
#   --spec-dir DIR    Directory holding the three .ttl specs (default: <repo>/my_specs)
#   --task TASK_ID    Optional cp:task value passed to ingest
#   --no-figures      Skip writing coverage heatmaps (passed to verify)
#   -h, --help        Show this help
#
# Set REPO_ROOT to point at a repo checkout when copying this script elsewhere
# (for example to /tmp during testing).
#
# Note: keep verify on text display and do NOT pass --json; --json with
# image_augmentation currently crashes. All three specs are passed to one
# verify call so the store keeps every spec and its figures.
set -euo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="${REPO_ROOT:-$(cd -- "$SCRIPT_DIR/../.." && pwd)}"
ORIG_PWD="$PWD"

DATASET=""
STORES_DIR=""
STORE_NAME=""
SPEC_DIR=""
TASK_ID=""
NO_FIGURES=0

usage() {
    awk 'NR > 1 && /^#/ { sub(/^# ?/, ""); print; next } NR > 1 { exit }' "$0"
}

while [[ $# -gt 0 ]]; do
    case "$1" in
        -h|--help)
            usage
            exit 0
            ;;
        --stores)
            [[ $# -ge 2 ]] || { echo "ERROR: --stores needs a value" >&2; exit 2; }
            STORES_DIR="$2"
            shift 2
            ;;
        --name)
            [[ $# -ge 2 ]] || { echo "ERROR: --name needs a value" >&2; exit 2; }
            STORE_NAME="$2"
            shift 2
            ;;
        --spec-dir)
            [[ $# -ge 2 ]] || { echo "ERROR: --spec-dir needs a value" >&2; exit 2; }
            SPEC_DIR="$2"
            shift 2
            ;;
        --task)
            [[ $# -ge 2 ]] || { echo "ERROR: --task needs a value" >&2; exit 2; }
            TASK_ID="$2"
            shift 2
            ;;
        --no-figures)
            NO_FIGURES=1
            shift
            ;;
        -*)
            echo "ERROR: unknown option: $1" >&2
            usage >&2
            exit 2
            ;;
        *)
            if [[ -n "$DATASET" ]]; then
                echo "ERROR: unexpected extra argument: $1" >&2
                usage >&2
                exit 2
            fi
            DATASET="$1"
            shift
            ;;
    esac
done

if [[ -z "$DATASET" ]]; then
    echo "ERROR: dataset directory is required" >&2
    usage >&2
    exit 2
fi

resolve_path() {
    # Resolve relative to the caller's original working directory.
    (cd -- "$ORIG_PWD" && realpath -m -- "$1")
}

DATASET_ABS="$(resolve_path "$DATASET")"
if [[ ! -d "$DATASET_ABS" ]]; then
    echo "ERROR: dataset directory not found: $DATASET_ABS" >&2
    exit 2
fi

if [[ -z "$STORES_DIR" ]]; then
    STORES_ABS="$REPO_ROOT/stores"
else
    STORES_ABS="$(resolve_path "$STORES_DIR")"
fi
if [[ -z "$SPEC_DIR" ]]; then
    SPEC_ABS="$REPO_ROOT/my_specs"
else
    SPEC_ABS="$(resolve_path "$SPEC_DIR")"
fi
if [[ -z "$STORE_NAME" ]]; then
    STORE_NAME="$(basename -- "$DATASET_ABS")"
fi

SPECS=(
    "$SPEC_ABS/image_augmentation.ttl"
    "$SPEC_ABS/object_pose.ttl"
    "$SPEC_ABS/object_property.ttl"
)
for spec in "${SPECS[@]}"; do
    if [[ ! -f "$spec" ]]; then
        echo "ERROR: spec file not found: $spec" >&2
        exit 2
    fi
done

cd -- "$REPO_ROOT"

INGEST_ARGS=(
    scripts/store.py ingest
    --dataset "$DATASET_ABS"
    --stores "$STORES_ABS"
    --name "$STORE_NAME"
)
if [[ -n "$TASK_ID" ]]; then
    INGEST_ARGS+=(--task "$TASK_ID")
fi

echo "== ingest: $DATASET_ABS -> $STORES_ABS/$STORE_NAME"
uv run python "${INGEST_ARGS[@]}"

VERIFY_ARGS=(
    scripts/store.py verify
    --store "$STORES_ABS/$STORE_NAME"
    --spec "${SPECS[@]}"
    --format text
)
if [[ "$NO_FIGURES" -eq 1 ]]; then
    VERIFY_ARGS+=(--no-figures)
fi

echo "== verify: ${SPECS[*]}"
uv run python "${VERIFY_ARGS[@]}"
