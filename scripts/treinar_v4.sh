#!/usr/bin/env bash
# Treina a v4: base = v3 época 1 (fp32) + replay (6.233 + 10.000 da v3)
# + 10.000 correções on-policy. 1 época, LR baixo.
#
# Variáveis (para o sweep):
#   CORR   pasta ou arquivo de correções  (padrão: dados/athena_contexto/v4_correcoes)
#   CORR_REPEAT quantas vezes repetir as correções (padrão: 1)
#   OUT    pasta de saída                 (padrão: checkpoints/sft_v4)
#   LR     learning rate                  (padrão: 1e-5)
#   EPOCHS épocas                        (padrão: 1)
set -euo pipefail
root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$root"
if [[ -n ${VENV:-} ]]; then source "$VENV/bin/activate"; elif [[ -f /venv/main/bin/activate ]]; then source /venv/main/bin/activate; fi
export PYTORCH_CUDA_ALLOC_CONF=${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}

CORR=${CORR:-dados/athena_contexto/v4_correcoes}
CORR_REPEAT=${CORR_REPEAT:-1}
OUT=${OUT:-checkpoints/sft_v4}
LR=${LR:-1e-5}
EPOCHS=${EPOCHS:-1}
BASE=${BASE:-modelos-v3/athena-500m-1024-v3-fp32.bin}

mkdir -p "$OUT" dados/sft_v4 dados/sft_valid dados/livros_valid

# --- validação (diálogo e prosa) -------------------------------------------
if [[ ! -s dados/sft_valid/valid.jsonl ]]; then
  cp dados/athena_contexto/valid.jsonl dados/sft_valid/valid.jsonl
fi
if [[ ! -s dados/livros_valid/valid.jsonl ]]; then
  cp dados/athena_livros/valid.jsonl dados/livros_valid/valid.jsonl
  python3 -u scripts/pretok.py dados/livros_valid/valid.jsonl 8 --seq_len 1024 --tokenizer tokenizer.bin
fi

# --- dados de treino --------------------------------------------------------
replay=dados/sft_v4/replay.jsonl
corr=dados/sft_v4/correcoes.jsonl
train=dados/sft_v4/train.jsonl

cat dados/athena_contexto/train.jsonl dados/athena_contexto/v3_combined.jsonl > "$replay"

if [[ -d "$CORR" ]]; then
  python3 -u scripts/preparar_correcoes_v4.py --repeat "$CORR_REPEAT" --out dados/sft_v4/correcoes.jsonl
else
  cp "$CORR" "$corr"
fi

rm -f dados/sft_v4/correcoes_rep.jsonl

cat "$replay" "$corr" > "$train"
echo "replay=$(wc -l < "$replay") correcoes=$(wc -l < "$corr") total=$(wc -l < "$train")"

python3 -u scripts/pretok.py "$train" 8 --seq_len 1024 --tokenizer tokenizer.bin

# --- treino -----------------------------------------------------------------
python3 -u scripts/finetune.py \
  --model "$BASE" \
  --layers 37 --seq_len 1024 \
  --data "$train" \
  --val_data "dialogo=dados/sft_valid/valid.jsonl" \
  --val_data "prosa=dados/livros_valid/valid.jsonl" \
  --out_dir "$OUT" \
  --epochs "$EPOCHS" --batch_size 8 --grad_accum 4 --lr "$LR" \
  --fp32_weights --crop_padding --workers 2 \
  --save_every 200 --save_keep 3 --resume auto \
  --tokenizer tokenizer.bin --device cuda --dtype bfloat16

# --- export -----------------------------------------------------------------
python3 -u scripts/export_q80.py "$OUT/final_model_sft.bin" "$OUT/athena-v4-q80.bin"
echo "V4_FIM $(date -Is) OUT=$OUT LR=$LR"
