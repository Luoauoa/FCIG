#!/usr/bin/env bash
# Main dynamical ablation: FCIG, w/o KAR, and w/o Dyn.
set -e
cd "$(dirname "$0")/.."

dataset=${1:-etth1}
mode=${2:-train}
if [ "$dataset" = all ]; then
    datasets="etth1 etth2 ettm1 ettm2 weather electricity traffic lorenz63"
else
    datasets=$dataset
fi
if [ "$mode" != train ] && [ "$mode" != eval ]; then
    echo "Usage: bash scripts/ablation.sh [dataset|all] [train|eval]" >&2
    exit 1
fi
data_root=${DATA_ROOT:-../dataset}
output_root=${OUTPUT_ROOT:-outputs/ablation}

for dataset in $datasets; do
    if [ ! -f "configs/$dataset.json" ] || [ "$dataset" = vanderpol ]; then
        echo "Unknown ablation dataset: $dataset" >&2
        exit 1
    fi
    if [ "$dataset" = lorenz63 ]; then
        python3 scripts/generate_synthetic.py --data-root "$data_root"
    fi
    for pred_len in ${HORIZONS:-96 192 336 720}; do
        for seed in ${SEEDS:-2020 2021 2022}; do
            for variant in ${VARIANTS:-full no_kar no_dyn}; do
                case "$variant" in
                    full)   ablation=(--koopman_loss_weight 0.05) ;;
                    no_kar) ablation=(--koopman_loss_weight 0) ;;
                    no_dyn) ablation=(--koopman_loss_weight 0 --kernel_conv 1 1 --dial_conv 1 1) ;;
                    *) echo "Unknown variant: $variant" >&2; exit 1 ;;
                esac
                eval_args=()
                if [ "$mode" = eval ]; then
                    eval_args=(--num-workers 0)
                    if [ -n "${ABLATION_CHECKPOINT_ROOT:-}" ]; then
                        eval_args+=(--checkpoint "$ABLATION_CHECKPOINT_ROOT/$dataset/$variant/$seed/$pred_len.pth")
                    fi
                fi
                python3 -u run.py \
                    --config "configs/$dataset.json" \
                    --mode "$mode" --data-root "$data_root" \
                    --output-dir "$output_root/$dataset/$variant/$seed/$pred_len" \
                    --pred_len "$pred_len" --random_seed "$seed" \
                    --geometry "${ablation[@]}" "${eval_args[@]}"
            done
        done
    done
done
