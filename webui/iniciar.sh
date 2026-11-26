#!/usr/bin/env bash
set -euo pipefail
source "$(dirname -- "${BASH_SOURCE[0]}")/../scripts/inferencia.sh"
athena_options "$@"
shift "$ATHENA_OPT_COUNT"

if [[ ${1:-} == --help || ${1:-} == -h ]]; then
    printf '%s\n' 'Uso: ./webui/iniciar.sh [--model MODELO] [porta]' \
        'LLM_HOST=127.0.0.1 e porta 8080 são os padrões. Use LLM_HOST=0.0.0.0 para acesso na rede.'
    exit
fi
if (( $# > 1 )); then
    athena_error 'Uso: ./webui/iniciar.sh [--model MODELO] [porta]'
    exit 2
fi
athena_build run runq
cd -- "$ATHENA_ROOT"
exec "$ATHENA_PYTHON" -u webui/server.py "${1:-${LLM_PORT:-8080}}"
