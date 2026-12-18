#!/usr/bin/env bash
# KAR-weight sensitivity in the appendix; other settings match the main ablations.
set -e
cd "$(dirname "$0")/.."
dataset=${1:-etth1}
if [ "$dataset" = all ]; then datasets="etth1 weather lorenz63"; else datasets=$dataset; fi
data_root=${DATA_ROOT:-../dataset}
output=${OUTPUT_ROOT:-outputs/kar_sweep}
for dataset in $datasets; do
    case "$dataset" in etth1|weather|lorenz63) ;; *) echo "Unknown sweep dataset: $dataset" >&2; exit 1;; esac
    if [ "$dataset" = lorenz63 ]; then
        python3 scripts/generate_synthetic.py --data-root "$data_root"
    fi
    for weight in ${WEIGHTS:-0 0.005 0.01 0.025 0.05 0.1}; do
        for pred_len in ${HORIZONS:-96 192 336 720}; do
            for seed in ${SEEDS:-2020 2021 2022}; do
                python3 -u run.py --config "configs/$dataset.json" --horizon "$pred_len" \
                    --seed "$seed" --data-root "$data_root" --geometry \
                    --koopman_loss_weight "$weight" --output-dir "$output/$dataset/$weight/$seed/$pred_len"
            done
        done
    done
done
