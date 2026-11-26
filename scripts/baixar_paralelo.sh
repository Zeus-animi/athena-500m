#!/usr/bin/env bash
# Baixa um arquivo remoto em blocos paralelos por DOIS caminhos
# (por exemplo, IP direto + proxy), que podem ter limites de banda independentes.
#
# Uso:
#   KEY=~/.ssh/sua-chave \
#   DIRECT="2222 root@host-direto" \
#   PROXY="2223 root@host-proxy" \
#   bash baixar_paralelo.sh <arquivo-remoto> <destino-local> <tamanho-em-bytes> [blocos-por-caminho]
set -euo pipefail

SRC=${1:?arquivo remoto}
DST=${2:?destino local}
SIZE=${3:?tamanho em bytes}
PER_PATH=${4:-4}
KEY=${KEY:?defina KEY=~/.ssh/sua-chave}
DIRECT=${DIRECT:?defina DIRECT="porta root@host"}
PROXY=${PROXY:?defina PROXY="porta root@host"}
MB=$((1024 * 1024))

TOTAL=$((PER_PATH * 2))
CHUNK_MB=$(( (SIZE + TOTAL * MB - 1) / (TOTAL * MB) ))
CHUNK=$((CHUNK_MB * MB))
PARTS="$(dirname "$DST")/.parts_$(basename "$DST")"
mkdir -p "$PARTS"

fetch() {
  local idx=$1 port=$2 host=$3
  local off=$((idx * CHUNK))
  local cnt=$CHUNK
  if (( off + cnt > SIZE )); then cnt=$((SIZE - off)); fi
  if (( cnt <= 0 )); then return 0; fi
  local blocks=$(( (cnt + MB - 1) / MB ))
  local out="$PARTS/$(printf %03d "$idx").bin"
  if [[ -s "$out" && "$(stat -c %s "$out")" -eq "$cnt" ]]; then return 0; fi
  local tries
  for tries in 1 2 3 4 5; do
    ssh -i "$KEY" -p "$port" -o BatchMode=yes -o StrictHostKeyChecking=no \
        -o ServerAliveInterval=20 -o ServerAliveCountMax=6 "$host" \
        "dd if='$SRC' bs=$MB skip=$((off / MB)) count=$blocks status=none" \
        > "$out.tmp" 2>/dev/null || true
    local got
    got=$(stat -c %s "$out.tmp" 2>/dev/null || echo 0)
    if [[ "$got" -eq "$cnt" ]]; then mv -f "$out.tmp" "$out"; return 0; fi
    rm -f "$out.tmp"
  done
  echo "FALHOU bloco $idx" >&2
  return 1
}

start=$(date +%s)
pids=()
for ((i = 0; i < TOTAL; i++)); do
  if (( i % 2 == 0 )); then
    fetch "$i" $DIRECT &
  else
    fetch "$i" $PROXY &
  fi
  pids+=($!)
  while (( $(jobs -rp | wc -l) >= TOTAL )); do wait -n; done
done
wait

for ((i = 0; i < TOTAL; i++)); do
  f="$PARTS/$(printf %03d "$i").bin"
  if [[ ! -s "$f" ]]; then echo "bloco ausente: $i" >&2; exit 1; fi
done
cat "$PARTS"/*.bin > "$DST"
got=$(stat -c %s "$DST")
end=$(date +%s)
echo "tamanho=$got esperado=$SIZE segundos=$((end - start)) MB/s=$(python3 -c "print(round($got/1048576/$((end - start)),2))")"
[[ "$got" -eq "$SIZE" ]] || { echo "TAMANHO ERRADO" >&2; exit 1; }
rm -rf "$PARTS"
echo OK
