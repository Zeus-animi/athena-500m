#!/usr/bin/env bash
# Sobe script, base e dados para uma instância GPU.
#
# Uso:
#   SSH_ARGS="-i ~/.ssh/sua-chave -p 2222" HOST=root@seu-host bash scripts/subir_v4.sh
#
# Envia: base fp32 da v3, dados SFT, validação de prosa, tokenizer e scripts.
# ~2 GB no total (o modelo domina).
set -euo pipefail
ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
HOST=${HOST:?defina HOST=root@host}
SSH_ARGS=${SSH_ARGS:?defina SSH_ARGS="-i chave -p porta"}
DEST=${DEST:-/workspace/athena}

r() { rsync -az --partial --info=progress2 -e "ssh $SSH_ARGS" "$@"; }

ssh $SSH_ARGS "$HOST" "mkdir -p $DEST/{scripts,dados/athena_contexto,dados/athena_livros,modelos-v3,checkpoints}"

r "$ROOT/scripts/" "$HOST:$DEST/scripts/"
r "$ROOT/tokenizer.bin" "$ROOT/run.c" "$ROOT/Makefile" "$HOST:$DEST/"
r "$ROOT/modelos-v3/athena-500m-1024-v3-fp32.bin" "$HOST:$DEST/modelos-v3/"

r "$ROOT/dados/athena_contexto/train.jsonl" \
  "$ROOT/dados/athena_contexto/valid.jsonl" \
  "$ROOT/dados/athena_contexto/v3_combined.jsonl" \
  "$HOST:$DEST/dados/athena_contexto/"

r "$ROOT/dados/athena_contexto/v4_correcoes/"*.jsonl "$HOST:$DEST/dados/athena_contexto/v4_correcoes/"
r "$ROOT/dados/athena_contexto/v4_correcoes/revisao/" "$HOST:$DEST/dados/athena_contexto/v4_correcoes/revisao/"
r "$ROOT/dados/athena_livros/valid.jsonl" "$HOST:$DEST/dados/athena_livros/"

ssh $SSH_ARGS "$HOST" "cd $DEST && ls -lh modelos-v3/*.bin && wc -l dados/athena_contexto/v4_correcoes/*_corr_*.jsonl | tail -1"
echo "UPLOAD_OK $(date -Is)"
