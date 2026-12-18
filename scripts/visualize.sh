#!/usr/bin/env bash
# Generate the paper's coordinate, spectral, and closed-loop panels.
set -e
cd "$(dirname "$0")/.."

selection=${1:-all}
data_root=${DATA_ROOT:-../dataset}
paper_checkpoints=${PAPER_CHECKPOINT_ROOT:-checkpoints/paper}
analysis_checkpoints=${ANALYSIS_CHECKPOINT_ROOT:-checkpoints/analysis}
output=${OUTPUT_ROOT:-outputs/coordinates}

coordinates() {
    local dataset=$1 horizon=$2 variate=$3 smooth=$4 traces=$5 checkpoint=$6
    python3 analysis/coordinates.py \
        --config "configs/$dataset.json" --horizon "$horizon" \
        --variate "$variate" --smooth "$smooth" --traces "$traces" \
        --checkpoint "$checkpoint" --data-root "$data_root" \
        --output "$output/$dataset" --cpu
}

main_plots() {
    python3 scripts/generate_synthetic.py --data-root "$data_root"
    coordinates etth1 96 MUFL 5 8 "$paper_checkpoints/etth1/96.pth"
    coordinates weather 96 -2 5 8 "$paper_checkpoints/weather/96.pth"
    python3 analysis/rollout.py --checkpoint "$analysis_checkpoints/lorenz63/96.pth" \
        --data-root "$data_root" --output "$output/lorenz_rollout" --cpu
}

more_coordinates() {
    coordinates etth2 96 OT 5 8 "$paper_checkpoints/etth2/96.pth"
    coordinates ettm1 96 MUFL 5 8 "$paper_checkpoints/ettm1/96.pth"
    coordinates ettm2 96 OT 5 8 "$paper_checkpoints/ettm2/96.pth"
    coordinates electricity 96 mean 5 8 "$paper_checkpoints/electricity/96.pth"
    coordinates traffic 96 mean 5 8 "$paper_checkpoints/traffic/96.pth"
    coordinates lorenz63 96 z 1 64 "$analysis_checkpoints/lorenz63/96.pth"
    coordinates vanderpol 336 x 1 64 "$analysis_checkpoints/vanderpol/336.pth"
}

learning_dynamics() {
    python3 analysis/compare_coordinates.py --config configs/traffic.json --horizon 96 \
        --data-root "$data_root" --variate mean --reference 'Epoch 5' \
        --checkpoints "Initialization=$analysis_checkpoints/traffic/epoch0.pth" \
                      "Epoch 1=$analysis_checkpoints/traffic/epoch1.pth" \
                      "Epoch 5=$analysis_checkpoints/traffic/epoch5.pth" \
        --output "$output/traffic_training"
    python3 analysis/compare_coordinates.py --config configs/weather.json --horizon 96 \
        --data-root "$data_root" --variate -3 --reference full --align \
        --checkpoints "full=$analysis_checkpoints/weather/full.pth" \
                      "no_kar=$analysis_checkpoints/weather/no_kar.pth" \
                      "no_dyn=$analysis_checkpoints/weather/no_dyn.pth" \
        --output "$output/weather_factors"
    python3 analysis/compare_coordinates.py --config configs/traffic.json --horizon 96 \
        --data-root "$data_root" --variate mean --reference Alternating \
        --checkpoints "Alternating=$analysis_checkpoints/traffic/alternating_epoch10.pth" \
                      "Operator updates=$analysis_checkpoints/traffic/koopman_epoch10.pth" \
                      "Coordinate updates=$analysis_checkpoints/traffic/representation_epoch10.pth" \
        --output "$output/traffic_alternating"
}

case "$selection" in
    main) main_plots ;;
    appendix) main_plots; more_coordinates; learning_dynamics ;;
    evolution) learning_dynamics ;;
    all) main_plots; more_coordinates; learning_dynamics ;;
    *) echo 'Usage: bash scripts/visualize.sh [main|appendix|evolution|all]' >&2; exit 1 ;;
esac
