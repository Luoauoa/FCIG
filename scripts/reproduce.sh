#!/usr/bin/env bash
set -eu
cd "$(dirname "$0")/.."

dataset=$(printf '%s' "${1:-all}" | tr '[:upper:]' '[:lower:]')
case "$dataset" in
    all) datasets=(etth1 etth2 ettm1 ettm2 weather electricity traffic) ;;
    etth1|etth2|ettm1|ettm2|weather|electricity|traffic) datasets=("$dataset") ;;
    *) echo "Usage: bash scripts/reproduce.sh [all|etth1|etth2|ettm1|ettm2|weather|electricity|traffic]" >&2; exit 2 ;;
esac

export DATA_ROOT="${DATA_ROOT:-../dataset}"
python3 analysis/table1.py prepare "$dataset" "$DATA_ROOT"
mkdir -p outputs/paper
export OUTPUT_ROOT
OUTPUT_ROOT=$(mktemp -d "outputs/paper/$dataset-XXXXXX")
for name in "${datasets[@]}"; do
    bash "scripts/$name.sh" eval
done
python3 analysis/table1.py summarize "$dataset" "$OUTPUT_ROOT"
