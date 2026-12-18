#!/usr/bin/env bash
set -e
cd "$(dirname "$0")/.."

dataset=etth2
mode=${1:-train}
if [ "$#" -gt 0 ]; then shift; fi
data_root=${DATA_ROOT:-../dataset}
output_root=${OUTPUT_ROOT:-outputs/$mode}

for pred_len in 96 192 336 720
do
    case "$pred_len" in
        96)
            kernel_conv=(3 7)
            dropout=0.7
            learning_rate=0.0006
            ;;
        192)
            kernel_conv=(3 15)
            dropout=0.5
            learning_rate=0.0006
            ;;
        336)
            kernel_conv=(3 24)
            dropout=0.7
            learning_rate=0.001
            ;;
        720)
            kernel_conv=(3 24)
            dropout=0.7
            learning_rate=0.0006
            ;;
    esac

    eval_args=()
    if [ "$mode" = eval ]; then
        eval_args=(--checkpoint "checkpoints/paper/$dataset/$pred_len.pth" --num-workers 0)
    fi

    python3 -u run.py \
        --config "configs/$dataset.json" \
        --mode "$mode" \
        --data-root "$data_root" \
        --output-dir "$output_root/$dataset/$pred_len" \
        --random_seed 2021 \
        --pred_len "$pred_len" \
        --seq_len 512 \
        --d_layers 2 \
        --d_ff 512 \
        --dim_conv 64 64 \
        --kernel_conv "${kernel_conv[@]}" \
        --dial_conv 2 1 \
        --layer_conv 4 \
        --revin 1 \
        --exv_use 1 \
        --pe 1 \
        --compress 0 \
        --alter 0 \
        --r_ema 0.998 \
        --alpha_freq 0.0 \
        --beta_jacob 0.5 \
        --koopman_loss_weight 0.05 \
        --curr_epoch 0 \
        --dropout "$dropout" \
        --train_epochs 10 \
        --patience 2 \
        --gamma 0.9 \
        --batch_size 32 \
        --learning_rate "$learning_rate" \
        "${eval_args[@]}" "$@"
done
