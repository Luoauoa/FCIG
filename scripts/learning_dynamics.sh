#!/usr/bin/env bash
# Traffic training snapshots and the two fixed KAR gradient modes.
set -e
cd "$(dirname "$0")/.."
data_root=${DATA_ROOT:-../dataset}
output=${OUTPUT_ROOT:-outputs/learning_dynamics}

for mode in alternating koopman representation; do
    if [ "$mode" = alternating ]; then
        phase=(--alter 1 --snapshot-epochs 0 1 5 10)
    else
        phase=(--alter 0 --fixed-optimization-phase "$mode" --snapshot-epochs 10)
    fi
    python3 -u run.py --config configs/traffic.json --horizon 96 --seed 2021 \
        --data-root "$data_root" --output-dir "$output/$mode" \
        --stop-after-epoch 10 "${phase[@]}"
done
python3 analysis/compare_coordinates.py --config configs/traffic.json --data-root "$data_root" \
    --variate mean --reference 'Epoch 5' \
    --checkpoints "Initialization=$output/alternating/checkpoint_epoch_000.pth" \
                  "Epoch 1=$output/alternating/checkpoint_epoch_001.pth" \
                  "Epoch 5=$output/alternating/checkpoint_epoch_005.pth" \
    --output "$output/training_figures"
python3 analysis/compare_coordinates.py --config configs/traffic.json --data-root "$data_root" \
    --variate mean --reference Alternating \
    --checkpoints "Alternating=$output/alternating/checkpoint_epoch_010.pth" \
                  "Operator updates=$output/koopman/checkpoint_epoch_010.pth" \
                  "Coordinate updates=$output/representation/checkpoint_epoch_010.pth" \
    --output "$output/alternating_figures"
