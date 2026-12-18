#!/usr/bin/env bash
set -e
cd "$(dirname "$0")/.."

dataset=electricity
mode=${1:-train}
if [ "$#" -gt 0 ]; then shift; fi
data_root=${DATA_ROOT:-../dataset}
output_root=${OUTPUT_ROOT:-outputs/$mode}

for pred_len in 96 192 336 720
do
    case "$pred_len" in
        96)
            revin=0
            curr_epoch=10
            train_epochs=10
            ;;
        192)
            revin=1
            curr_epoch=10
            train_epochs=10
            ;;
        336)
            revin=1
            curr_epoch=5
            train_epochs=10
            ;;
        720)
            revin=1
            curr_epoch=5
            train_epochs=20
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
        --dim_conv 12 12 \
        --kernel_conv 1 5 \
        --dial_conv 1 1 \
        --layer_conv 2 \
        --revin "$revin" \
        --exv_use 1 \
        --pe 1 \
        --compress 0 \
        --alter 1 \
        --r_ema 0.999 \
        --alpha_freq 0.7 \
        --beta_jacob 0.9 \
        --koopman_loss_weight 0.05 \
        --curr_epoch "$curr_epoch" \
        --dropout 0.1 \
        --train_epochs "$train_epochs" \
        --patience 3 \
        --gamma 0.9 \
        --batch_size 16 \
        --learning_rate 0.001 \
        "${eval_args[@]}" "$@"
done
