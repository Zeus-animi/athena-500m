#!/usr/bin/env bash
# Execução integral da Athena 500M: livros + suplemento, depois SFT, com retomada.
# Roda na instância GPU, dentro da raiz do projeto.
set -euo pipefail

root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$root"
if [[ -n ${VENV:-} ]]; then source "$VENV/bin/activate"; elif [[ -f /venv/main/bin/activate ]]; then source /venv/main/bin/activate; fi
export PYTORCH_CUDA_ALLOC_CONF=${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}
python=${PYTHON:-python3}
tok="$root/tokenizer.bin"
up="$root/upload"
books="$root/dados/livros_train"
books_val="$root/dados/livros_valid"
sft="$root/dados/sft_train"
sft_val="$root/dados/sft_valid"
aux="$root/dados/athena_livros"
model="$root/modelos-235m/athena-235m-fp32.bin"
out="$root/checkpoints"
pretok_workers=${PRETOK_WORKERS:-20}
batch=${BATCH:-8}
accum=${GRAD_ACCUM:-8}
sft_batch=${SFT_BATCH:-32}
pretrain_lr=${PRETRAIN_LR:-7e-5}
sft_lr=${SFT_LR:-3e-5}
save_every=${SAVE_EVERY:-1000}

mkdir -p "$books" "$books_val" "$sft" "$sft_val" "$aux" "$out" "$root/modelos-novos"

echo "== ambiente =="
"$python" -c 'import torch; assert torch.cuda.is_available(), "sem CUDA"; assert torch.cuda.is_bf16_supported(), "sem BF16"; print("torch", torch.__version__, torch.cuda.get_device_name(0), "cap", torch.cuda.get_device_capability(), "bf16 OK")'
nvidia-smi --query-gpu=name,memory.total,power.limit,driver_version --format=csv
df -h "$root" | tail -1

echo "== descompressão =="
if [[ ! -s "$books/train.jsonl" ]]; then
    if compgen -G "$up/train.chunk*" > /dev/null; then
        cat "$up"/train.chunk* > "$up/train.jsonl.zst"
    else
        cat "$up"/train.jsonl.zst.part* > "$up/train.jsonl.zst"
    fi
    zstd -d -f "$up/train.jsonl.zst" -o "$books/train.jsonl"
fi
[[ -s "$books_val/valid.jsonl" ]] || zstd -d -f "$up/valid.jsonl.zst" -o "$books_val/valid.jsonl"
[[ -s "$sft/train.jsonl" ]] || zstd -d -f "$up/sft_train.jsonl.zst" -o "$sft/train.jsonl"
[[ -s "$sft_val/valid.jsonl" ]] || zstd -d -f "$up/sft_valid.jsonl.zst" -o "$sft_val/valid.jsonl"
if [[ ! -s "$model" ]]; then
    if compgen -G "$up/model.chunk*" > /dev/null; then
        cat "$up"/model.chunk* > "$up/final_model_sft.bin.zst"
    fi
    zstd -d -f "$up/final_model_sft.bin.zst" -o "$model"
fi

echo "== auxiliares (tokenizer, suplemento, manifesto) =="
if [[ ! -s "$tok" || ! -s "$aux/suplemento_djvu.jsonl" || ! -s "$aux/SHA256SUMS" ]]; then
    rm -rf "$root/aux_tar"
    mkdir -p "$root/aux_tar"
    zstd -dc "$up/scripts.tar.zst" | tar -xf - -C "$root/aux_tar"
    cp -f "$root/aux_tar/tokenizer.bin" "$tok"
    cp -f "$root/aux_tar/dados/athena_livros/suplemento_djvu.jsonl" "$aux/suplemento_djvu.jsonl"
    cp -f "$root/aux_tar/dados/athena_livros/relatorio.json" "$aux/relatorio.json"
    cp -f "$root/aux_tar/dados/athena_livros/SHA256SUMS" "$aux/SHA256SUMS"
fi

echo "== hashes =="
[[ -s "$aux/SHA256SUMS" ]] || { echo "manifesto ausente" >&2; exit 2; }
( cd "$books" && sha256sum -c <(grep ' train.jsonl$' "$aux/SHA256SUMS") )
( cd "$books_val" && sha256sum -c <(grep ' valid.jsonl$' "$aux/SHA256SUMS") )
if [[ -s "$root/model.sha256" ]]; then
    ( cd "$root" && sha256sum -c model.sha256 )
fi

echo "== corpus integral =="
if [[ ! -s "$books/integral_relatorio.json" || ! -s "$books/train_integral.jsonl" ]]; then
    "$python" -u scripts/preparar_corpus_integral.py \
        --train "$books/train.jsonl" \
        --valid "$books_val/valid.jsonl" \
        --suplemento "$aux/suplemento_djvu.jsonl" \
        --out "$books/train_integral.jsonl" \
        --report "$books/integral_relatorio.json"
fi
"$python" -c 'import json;d=json.load(open("dados/livros_train/integral_relatorio.json"));print("integral:",d["total"],"trechos | suplemento escrito:",d["suplemento_escrito"],"| descartes:",d["motivos_descarte"])'

pretok_ok() {
    local data="$1" dir="$2"
    local meta="$dir/tokens.meta.json"
    [[ -s "$dir/x.dat" && -s "$dir/y.dat" && -s "$meta" ]] || return 1
    local atual salvo
    atual=$(sha256sum "$data" | cut -d' ' -f1)
    salvo=$("$python" -c "import json,sys;print(json.load(open('$meta'))['data_sha256'])")
    [[ "$atual" == "$salvo" ]]
}

pretok() {
    local data="$1" workers="$2"
    echo "== pretok: $data ($workers workers) =="
    "$python" -u scripts/pretok.py "$data" "$workers" --seq_len 1024 --tokenizer "$tok"
}

echo "== tokenização =="
pretok_ok "$books/train_integral.jsonl" "$books" || pretok "$books/train_integral.jsonl" "$pretok_workers"
pretok_ok "$books_val/valid.jsonl" "$books_val" || pretok "$books_val/valid.jsonl" 8
pretok_ok "$sft/train.jsonl" "$sft" || pretok "$sft/train.jsonl" 8
# validação SFT fica crua: o finetune tokeniza lazy e separa geral/memória

echo "== cobertura esperada =="
"$python" - <<'PY'
import json
for p in ("dados/livros_train/tokens.meta.json", "dados/livros_valid/tokens.meta.json", "dados/sft_train/tokens.meta.json"):
    d = json.load(open(p))
    print(p, "| janelas", d["examples"], "| documentos", d.get("documents"),
          "| uteis", d.get("supervised_tokens"), "| posicoes", d.get("positions"))
PY

if [[ "${PREPARAR_SOMENTE:-0}" == "1" ]]; then
    echo "PREPARAR_SOMENTE=1: preparação e tokenização concluídas; parando antes do treino."
    exit 0
fi

echo "== PRE-TREINO INTEGRAL =="
"$python" -u scripts/finetune.py \
    --model "$model" --layers 37 --seq_len 1024 \
    --data "$books/train_integral.jsonl" \
    --val_data "prosa=$books_val/valid.jsonl" \
    --val_data "dialogo=$sft_val/valid.jsonl" \
    --out_dir "$out/pretreino_integral" \
    --epochs 1 --batch_size "$batch" --grad_accum "$accum" --lr "$pretrain_lr" \
    --fp32_weights --crop_padding --workers 2 --save_every "$save_every" --save_keep 3 \
    --resume auto --tokenizer "$tok" --device cuda --dtype bfloat16

echo "== SFT INTEGRAL =="
"$python" -u scripts/finetune.py \
    --model "$out/pretreino_integral/final_model_sft.bin" --layers 37 --seq_len 1024 \
    --data "$sft/train.jsonl" \
    --val_data "dialogo=$sft_val/valid.jsonl" \
    --val_data "prosa=$books_val/valid.jsonl" \
    --out_dir "$out/sft_integral" \
    --epochs 1 --batch_size "$sft_batch" --grad_accum 1 --lr "$sft_lr" \
    --fp32_weights --crop_padding --workers 2 --save_every 200 --save_keep 3 \
    --resume auto --tokenizer "$tok" --device cuda --dtype bfloat16

echo "== EXPORTAÇÃO =="
cp -f "$out/sft_integral/final_model_sft.bin" "$root/modelos-novos/athena-500m-1024-fp32.bin"
"$python" -u scripts/export_q80.py "$root/modelos-novos/athena-500m-1024-fp32.bin" \
    "$root/modelos-novos/athena-500m-1024-q80.bin.partial"
mv -f "$root/modelos-novos/athena-500m-1024-q80.bin.partial" "$root/modelos-novos/athena-500m-1024-q80.bin"
"$python" - <<'PY'
import struct
p = "modelos-novos/athena-500m-1024-fp32.bin"
with open(p, "rb") as f:
    dim, hidden, nlayers, nheads, nkv, vocab, seqlen = struct.unpack("7i", f.read(28))
print(f"header fp32: dim={dim} hidden={hidden} blocos={nlayers} heads={nheads} kv={nkv} vocab={vocab} janela={seqlen}")
assert nlayers == 37 and seqlen == 1024
PY
sha256sum "$root/modelos-novos/athena-500m-1024-fp32.bin" "$root/modelos-novos/athena-500m-1024-q80.bin" | tee "$out/hashes_finais.txt"
echo "== FIM $(date -Is) =="
