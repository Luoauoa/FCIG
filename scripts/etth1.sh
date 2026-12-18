#!/usr/bin/env bash
set -e
cd "$(dirname "$0")/.."

dataset=etth1
mode=${1:-train}
if [ "$#" -gt 0 ]; then shift; fi
data_root=${DATA_ROOT:-../dataset}
output_root=${OUTPUT_ROOT:-outputs/$mode}

for pred_len in 96 192 336 720
do
    case "$pred_len" in
        96)
            seq_len=512
            d_ff=128
            kernel_conv=(3 32)
            beta_jacob=0.7
            dropout=0.0
            learning_rate=0.001
            ;;
        192)
            seq_len=512
            d_ff=128
            kernel_conv=(3 5)
            beta_jacob=0.8
            dropout=0.1
            learning_rate=0.002
            ;;
        336)
            seq_len=512
            d_ff=256
            kernel_conv=(3 1)
            beta_jacob=0.8
            dropout=0.1
            learning_rate=0.002
            ;;
        720)
            seq_len=336
            d_ff=256
            kernel_conv=(3 1)
            beta_jacob=0.7
            dropout=0.0
            learning_rate=0.001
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
        --seq_len "$seq_len" \
        --d_layers 2 \
        --d_ff "$d_ff" \
        --dim_conv 64 64 \
        --kernel_conv "${kernel_conv[@]}" \
        --dial_conv 2 1 \
        --layer_conv 4 \
        --revin 1 \
        --exv_use 1 \
        --pe 1 \
        --compress 0 \
        --alter 0 \
        --r_ema 0.996 \
        --alpha_freq 0.0 \
        --beta_jacob "$beta_jacob" \
        --koopman_loss_weight 0.05 \
        --curr_epoch 0 \
        --dropout "$dropout" \
        --train_epochs 20 \
        --patience 3 \
        --gamma 0.9 \
        --batch_size 128 \
        --learning_rate "$learning_rate" \
        "${eval_args[@]}" "$@"
done
