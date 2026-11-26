#!/usr/bin/env bash
set -euo pipefail
source "$(dirname -- "${BASH_SOURCE[0]}")/scripts/inferencia.sh"
athena_options "$@"
shift "$ATHENA_OPT_COUNT"

if [[ ${1:-} == --help || ${1:-} == -h ]]; then
    printf '%s\n' 'Uso: ./pergunta.sh [--model MODELO] "Sua pergunta"' \
        'Liste as versões com --list-models. MODEL também aceita um caminho.' \
        'THREADS=2  MAX_TOKENS=128  CONTEXT=0  SEED=0' \
        'MODE=sft (padrão) ou MODE=generate (continuação de texto).'
    exit
fi
if (( $# == 0 )) || [[ -z "${*//[[:space:]]/}" ]]; then
    athena_error 'Uso: ./pergunta.sh [--model MODELO] "Sua pergunta"'
    exit 2
fi
model=$(athena_model "${MODEL:-q80}")
[[ -r "$model" ]] || athena_error "Modelo indisponível: $model"
engine=$(athena_engine "$model")
athena_build "$engine"
mode=${MODE:-sft}
[[ $mode == sft || $mode == generate ]] || athena_error 'MODE deve ser sft ou generate.'
threads=${THREADS:-2}
[[ $threads =~ ^[1-9][0-9]*$ ]] || athena_error 'THREADS deve ser um inteiro positivo.'

export OMP_NUM_THREADS="$threads" OMP_DYNAMIC=FALSE
exec "$ATHENA_ROOT/$engine" "$model" -z "$ATHENA_TOKENIZER" \
    -t "${TEMP:-0.7}" -p "${TOPP:-0.9}" -k "${TOPK:-40}" -a "${MINP:-0.05}" \
    -g "${NG:-3}" -r "${REP:-1.15}" -l "${REPN:-64}" -Q "${QP:-0}" \
    -n "${CONTEXT:-0}" -N "${MAX_TOKENS:-${NT:-128}}" -s "${SEED:-0}" -e "${SHORT:-0}" -m "$mode" -i "$*"
