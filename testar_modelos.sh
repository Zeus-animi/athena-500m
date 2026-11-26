#!/usr/bin/env bash
set -euo pipefail
source "$(dirname -- "${BASH_SOURCE[0]}")/scripts/inferencia.sh"
athena_options "$@"
shift "$ATHENA_OPT_COUNT"

if (( $# > 1 )) || [[ ${1:-} == --help || ${1:-} == -h ]]; then
    printf '%s\n' 'Uso: ./testar_modelos.sh [--model MODELO] ["Sua pergunta"]' \
        'Sem seleção, testa todas as versões e formatos instalados. THREADS=2 e MAX_TOKENS=24 são os padrões do teste.'
    (( $# <= 1 ))
    exit
fi
threads=${THREADS:-2}
prompt=${1:-Quem é você?}
status=0
if [[ -n ${MODEL:-} ]]; then
    kinds=("$MODEL")
else
    mapfile -t kinds < <(athena_model | cut -f1)
fi
(( ${#kinds[@]} )) || athena_error 'Nenhum modelo disponível.'
for kind in "${kinds[@]}"; do
    printf '\nAthena %s · %s threads\n' "$kind" "$threads"
    if answer=$(MODEL="$kind" THREADS="$threads" SEED="${SEED:-1337}" \
        MAX_TOKENS="${MAX_TOKENS:-24}" "$ATHENA_ROOT/pergunta.sh" "$prompt") &&
        [[ -n "${answer//[[:space:]]/}" ]]; then
        printf '%s\n' "$answer"
    else
        printf 'Falha no teste de %s.\n' "${kind^^}" >&2
        status=1
    fi
done
exit "$status"
