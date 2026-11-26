#!/usr/bin/env bash
# Roda as SFT v1 (6.233) e v2 (7.233) a partir do checkpoint do pré-treino.
set -euo pipefail
root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$root"
if [[ -n ${VENV:-} ]]; then source "$VENV/bin/activate"; elif [[ -f /venv/main/bin/activate ]]; then source /venv/main/bin/activate; fi
export PYTORCH_CUDA_ALLOC_CONF=${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}
common=(--model checkpoints/pretreino_integral/final_model_sft.bin --layers 37 --seq_len 1024
        --val_data "dialogo=dados/sft_valid/valid.jsonl" --val_data "prosa=dados/livros_valid/valid.jsonl"
        --epochs 1 --batch_size 8 --grad_accum 4 --lr 3e-5 --fp32_weights --crop_padding
        --workers 2 --save_every 200 --save_keep 3 --resume auto --tokenizer tokenizer.bin
        --device cuda --dtype bfloat16)
python3 -u scripts/finetune.py "${common[@]}" --data dados/sft_train/train.jsonl --out_dir checkpoints/sft_integral 2>&1 | tee checkpoints/sft_v1.log
python3 -u scripts/finetune.py "${common[@]}" --data dados/sft_v2/train.jsonl --out_dir checkpoints/sft_v2 2>&1 | tee checkpoints/sft_v2.log
echo "SFT_V1_V2_FIM $(date -Is)"
