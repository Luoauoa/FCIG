#!/usr/bin/env bash
set -e
cd "$(dirname "$0")/.."

dataset=traffic
mode=${1:-train}
if [ "$#" -gt 0 ]; then shift; fi
data_root=${DATA_ROOT:-../dataset}
output_root=${OUTPUT_ROOT:-outputs/$mode}

for pred_len in 96 192 336 720
do
    case "$pred_len" in
        96)
            layer_conv=2
            r_ema=0.998
            alpha_freq=0.2
            beta_jacob=0.1
            curr_epoch=20
            dropout=0.1
            train_epochs=60
            ;;
        192)
            layer_conv=4
            r_ema=0.998
            alpha_freq=0.2
            beta_jacob=0.1
            curr_epoch=20
            dropout=0.1
            train_epochs=60
            ;;
        336)
            layer_conv=4
            r_ema=0.998
            alpha_freq=0.2
            beta_jacob=0.1
            curr_epoch=20
            dropout=0.3
            train_epochs=60
            ;;
        720)
            layer_conv=4
            r_ema=0.999
            alpha_freq=0.1
            beta_jacob=0.3
            curr_epoch=30
            dropout=0.3
            train_epochs=50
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
        --d_ff 1024 \
        --dim_conv 8 8 \
        --kernel_conv 3 24 \
        --dial_conv 2 1 \
        --layer_conv "$layer_conv" \
        --revin 1 \
        --exv_use 0 \
        --pe 0 \
        --compress 1 \
        --alter 1 \
        --r_ema "$r_ema" \
        --alpha_freq "$alpha_freq" \
        --beta_jacob "$beta_jacob" \
        --koopman_loss_weight 0.05 \
        --curr_epoch "$curr_epoch" \
        --dropout "$dropout" \
        --train_epochs "$train_epochs" \
        --patience 15 \
        --gamma 0.9 \
        --batch_size 16 \
        --learning_rate 0.001 \
        "${eval_args[@]}" "$@"
done
