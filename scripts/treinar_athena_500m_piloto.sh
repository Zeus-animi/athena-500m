#!/usr/bin/env bash
# Piloto: pré-treino continuado com livros, seguido de SFT de conversa.
set -euo pipefail

root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
model=${1:?Uso: treinar_athena_500m.sh MODELO_FP32 PASTA_CORPUS_LIVROS}
books=${2:?Informe a pasta com train.jsonl e valid.jsonl}
out=${OUT_DIR:-"$root/checkpoints/athena-500m-1024"}
sft="$root/dados/athena_contexto"
python=${PYTHON:-python3}
tokenizer="$root/tokenizer.bin"
minutes=${MAX_MINUTES:-120}
case "$minutes" in
  ''|0|*[!0-9]*) printf 'MAX_MINUTES precisa ser um inteiro positivo.\n' >&2; exit 2 ;;
esac

for file in "$model" "$books/train.jsonl" "$books/valid.jsonl" "$sft/train.jsonl" "$sft/valid.jsonl"; do
    if [[ ! -s "$file" ]]; then
        printf 'Arquivo ausente ou vazio: %s\n' "$file" >&2
        exit 2
    fi
done
"$python" -c 'import numpy, torch; assert torch.cuda.is_available() and torch.cuda.is_bf16_supported(), "A instância precisa de CUDA e BF16"; print(torch.cuda.get_device_name(0))'
mkdir -p -- "$(dirname -- "$out")"
if ! mkdir -- "$out"; then
    printf 'Escolha um diretório novo com OUT_DIR.\n' >&2
    exit 2
fi

timeout --kill-after=30s "${minutes}m" bash -euo pipefail -c '
    python=$1; root=$2; model=$3; books=$4; sft=$5; out=$6; tokenizer=$7
    threads=${PRETOK_WORKERS:-4}
    batch=${BATCH:-2}
    accum=${GRAD_ACCUM:-4}
    pilot="$out/piloto"
    common=(--tokenizer "$tokenizer" --seq_len 1024 --epochs 1 --batch_size "$batch"
            --grad_accum "$accum" --device cuda --dtype bfloat16 --fp32_weights
            --crop_padding --workers "${WORKERS:-2}" --save_every "${SAVE_EVERY:-100}")
    "$python" -u "$root/scripts/amostrar_livros_athena.py" "$books" "$sft/train.jsonl" "$pilot" \
        --train "${BOOK_ROWS:-2500}" --valid "${VAL_BOOK_ROWS:-64}" --replay "${REPLAY_ROWS:-250}"
    for split in train valid; do
        "$python" -u "$root/scripts/pretok.py" "$pilot/$split/dados.jsonl" "$threads" \
            --seq_len 1024 --tokenizer "$tokenizer"
    done
    "$python" -u "$root/scripts/finetune.py" "${common[@]}" --layers 37 \
        --model "$model" --data "$pilot/train/dados.jsonl" --val_data "$pilot/valid/dados.jsonl" \
        --out_dir "$out/pretreino" --max_steps "${PRETRAIN_STEPS:-300}" --lr "${PRETRAIN_LR:-7e-5}"

    mkdir -- "$out/sft-dados"
    ln -s -- "$sft/train.jsonl" "$out/sft-dados/train.jsonl"
    "$python" -u "$root/scripts/pretok.py" "$out/sft-dados/train.jsonl" "$threads" \
        --seq_len 1024 --tokenizer "$tokenizer"
    "$python" -u "$root/scripts/finetune.py" "${common[@]}" --layers 37 \
        --model "$out/pretreino/final_model_sft.bin" --data "$out/sft-dados/train.jsonl" \
        --val_data "$sft/valid.jsonl" --out_dir "$out/sft" --max_steps "${SFT_STEPS:-250}" --lr "${SFT_LR:-3e-5}"
    "$python" -u "$root/scripts/export_q80.py" "$out/sft/final_model_sft.bin" "$out/athena-500m-1024-q80.bin.partial"
    mv -- "$out/athena-500m-1024-q80.bin.partial" "$out/athena-500m-1024-q80.bin"
' _ "$python" "$root" "$model" "$books" "$sft" "$out" "$tokenizer" 2>&1 | tee "$out/treino.log"
