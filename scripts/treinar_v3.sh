#!/usr/bin/env bash
# Treina a v3: v2 como base + 6.233 originais + 10.000 novos, 2 épocas, LR baixo.
set -euo pipefail
root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$root"
if [[ -n ${VENV:-} ]]; then source "$VENV/bin/activate"; elif [[ -f /venv/main/bin/activate ]]; then source /venv/main/bin/activate; fi
export PYTORCH_CUDA_ALLOC_CONF=${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}

mkdir -p dados/sft_v3
cat dados/sft_train/train.jsonl dados/athena_contexto/v3/*.jsonl > dados/sft_v3/train.jsonl
wc -l dados/sft_v3/train.jsonl

python3 -u scripts/pretok.py dados/sft_v3/train.jsonl 8 --seq_len 1024 --tokenizer tokenizer.bin

python3 -u scripts/finetune.py \
  --model checkpoints/sft_v2/final_model_sft.bin \
  --layers 37 --seq_len 1024 \
  --data dados/sft_v3/train.jsonl \
  --val_data "dialogo=dados/sft_valid/valid.jsonl" \
  --val_data "prosa=dados/livros_valid/valid.jsonl" \
  --out_dir checkpoints/sft_v3 \
  --epochs 2 --batch_size 8 --grad_accum 4 --lr 1e-5 \
  --fp32_weights --crop_padding --workers 2 \
  --save_every 200 --save_keep 3 --resume auto \
  --tokenizer tokenizer.bin --device cuda --dtype bfloat16

python3 -u scripts/export_q80.py \
  checkpoints/sft_v3/final_model_sft.bin \
  checkpoints/sft_v3/athena-500m-1024-v3-q80.bin
echo "V3_FIM $(date -Is)"
