#!/usr/bin/env bash
set -e
cd "$(dirname "$0")/.."

dataset=ettm2
mode=${1:-train}
if [ "$#" -gt 0 ]; then shift; fi
data_root=${DATA_ROOT:-../dataset}
output_root=${OUTPUT_ROOT:-outputs/$mode}

for pred_len in 96 192 336 720
do
    case "$pred_len" in
        96)
            d_ff=64
            kernel_conv=(3 7)
            pe=1
            r_ema=0.998
            alpha_freq=0.0
            dropout=0.0
            gamma=0.9
            ;;
        192)
            d_ff=256
            kernel_conv=(7 12)
            pe=1
            r_ema=0.998
            alpha_freq=0.0
            dropout=0.5
            gamma=0.3
            ;;
        336)
            d_ff=256
            kernel_conv=(7 15)
            pe=0
            r_ema=0.999
            alpha_freq=0.2
            dropout=0.5
            gamma=0.9
            ;;
        720)
            d_ff=256
            kernel_conv=(3 15)
            pe=0
            r_ema=0.999
            alpha_freq=0.8
            dropout=0.5
            gamma=0.9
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
        --d_ff "$d_ff" \
        --dim_conv 16 16 \
        --kernel_conv "${kernel_conv[@]}" \
        --dial_conv 2 1 \
        --layer_conv 4 \
        --revin 1 \
        --exv_use 1 \
        --pe "$pe" \
        --compress 0 \
        --alter 0 \
        --r_ema "$r_ema" \
        --alpha_freq "$alpha_freq" \
        --beta_jacob 0.9 \
        --koopman_loss_weight 0.05 \
        --curr_epoch 0 \
        --dropout "$dropout" \
        --train_epochs 10 \
        --patience 2 \
        --gamma "$gamma" \
        --batch_size 128 \
        --learning_rate 0.002 \
        "${eval_args[@]}" "$@"
done
