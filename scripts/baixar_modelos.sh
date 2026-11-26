#!/usr/bin/env bash
# Baixa os pesos publicados nos Releases e confere o SHA-256.
#
# Uso:
#   ./scripts/baixar_modelos.sh              # mostra o status
#   ./scripts/baixar_modelos.sh v4b-q80
#   ./scripts/baixar_modelos.sh v3-fp32
#   ./scripts/baixar_modelos.sh base-235m
#   ./scripts/baixar_modelos.sh all          # Q80 v4-B + Q80 v3 + base
#   ./scripts/baixar_modelos.sh completo     # tudo, inclusive FP32
#
# Variáveis:
#   REPO=Zeus-animi/athena-500m
#   TAG=v1.0
set -euo pipefail

ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
REPO=${REPO:-Zeus-animi/athena-500m}
TAG=${TAG:-v1.0}
URL="https://github.com/$REPO/releases/download/$TAG"

# chave|destino local|nome do asset|sha256
ASSETS=(
  "v4b-q80|modelos-v4/athena-500m-1024-v4b-q80.bin|athena-500m-1024-v4b-q80.bin|c209bfbec7062c1ac92149fadfbce0e3d942bfb3e06036f71efae5bb65ac8b6f"
  "v4b-fp32|modelos-v4/athena-500m-1024-v4b-fp32.bin|athena-500m-1024-v4b-fp32.bin|062f6824f88be2b8fd71524e54fa708a8575d3228e9da7f59ddf8dc461c80d07"
  "v3-q80|modelos-v3/athena-500m-1024-v3-q80.bin|athena-500m-1024-v3-q80.bin|22a74d8ce729d9e5a478fb3d3539916596528fb3459a1f8dfece48ccf2ddccdb"
  "v3-fp32|modelos-v3/athena-500m-1024-v3-fp32.bin|athena-500m-1024-v3-fp32.bin|73d759e5ecf31709b4fa12fd32926b8132f2808250018099380079c124dbefeb"
  "v2-q80|modelos-v2/athena-500m-1024--v2-q80.bin|athena-500m-1024-v2-q80.bin|29e8d8cf75a3e8962edda85cfc3d58853329010517168e7b5d79681a23f70343"
  "v2-fp32|modelos-v2/athena-500m-1024-v2-fp32.bin|athena-500m-1024-v2-fp32.bin|e1a6ab0b7a6dbe55584bf3845fc6fdca83bedcbc58db14bf171e279cf6212980"
  "base-235m|modelos-235m/athena-235m-fp32.bin|athena-235m-base-fp32.bin.zst|d46a1057b14bca1e89037c9fc0815cfc5b50f914b3f062bd8e5cf594c0387bf8"
)

find_asset() {
  local key=$1 entry
  for entry in "${ASSETS[@]}"; do
    [[ ${entry%%|*} == "$key" ]] && { printf '%s\n' "$entry"; return 0; }
  done
  printf 'Modelo desconhecido: %s\n' "$key" >&2
  return 1
}

status() {
  local entry key dest asset sha local
  printf '%-12s %-8s %s\n' "MODELO" "STATUS" "DESTINO"
  for entry in "${ASSETS[@]}"; do
    IFS='|' read -r key dest asset sha <<<"$entry"
    local="$ROOT/$dest"
    if [[ $key == base-235m ]]; then
      [[ -s ${local%.bin}.bin.zst ]] && local=${local%.bin}.bin.zst
    fi
    if [[ -s $local ]]; then
      printf '%-12s %-8s %s\n' "$key" "OK" "${local#$ROOT/}"
    else
      printf '%-12s %-8s %s\n' "$key" "FALTA" "$dest"
    fi
  done
}

baixar() {
  local key=$1 entry dest asset sha local tmp
  entry=$(find_asset "$key")
  IFS='|' read -r _ dest asset sha <<<"$entry"
  local="$ROOT/$dest"
  mkdir -p "$(dirname -- "$local")"

  if [[ $key == base-235m ]]; then
    local="${local%.bin}.bin.zst"
    if [[ -s ${local%.zst} ]]; then
      printf '%s já existe: %s\n' "$key" "${local%.zst#$ROOT/}"
      return
    fi
  elif [[ -s $local ]]; then
    printf '%s já existe: %s\n' "$key" "${local#$ROOT/}"
    return
  fi

  tmp="$local.part"
  printf 'Baixando %s -> %s\n' "$key" "${local#$ROOT/}"
  curl -fL --retry 3 --retry-delay 2 -o "$tmp" "$URL/$asset"
  printf '%s  %s\n' "$sha" "$tmp" | sha256sum -c -
  mv -f "$tmp" "$local"

  if [[ $key == base-235m ]]; then
    if ! command -v zstd >/dev/null 2>&1; then
      printf 'zstd não encontrado; descomprima manualmente: zstd -d %s\n' "$local" >&2
      return
    fi
    printf 'Descomprimindo %s\n' "${local#$ROOT/}"
    zstd -d -f "$local" -o "${local%.zst}"
    rm -f "$local"
  fi
  printf 'OK: %s\n' "${local#$ROOT/}"
}

if (( $# == 0 )); then
  status
  printf '\nUse: %s <modelo|all|completo>\n' "$0"
  exit 0
fi

case "$1" in
  -h|--help) sed -n '1,20p' "$0"; exit 0 ;;
  all) for key in v4b-q80 v3-q80 base-235m; do baixar "$key"; done ;;
  completo) for key in v4b-q80 v4b-fp32 v3-q80 v3-fp32 v2-q80 v2-fp32 base-235m; do baixar "$key"; done ;;
  *) baixar "$1" ;;
esac
