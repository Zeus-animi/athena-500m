#!/usr/bin/env bash
# Configuração compartilhada dos lançadores locais.
ATHENA_ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd -P)"
ATHENA_TOKENIZER="$ATHENA_ROOT/tokenizer.bin"
ATHENA_PYTHON=${PYTHON:-python3}

athena_model() {
    "$ATHENA_PYTHON" "$ATHENA_ROOT/scripts/modelos.py" "$@"
}

athena_engine() {
    local magic
    magic=$(LC_ALL=C od -An -N4 -tx1 -- "$1") || return
    if [[ "${magic// /}" == 32346b61 ]]; then printf '%s\n' runq
    else printf '%s\n' run; fi
}

athena_build() {
    make -s -C "$ATHENA_ROOT" "$@" >&2
}

athena_error() {
    printf '%s\n' "$*" >&2
    return 1
}

# Todos os lançadores aceitam as mesmas opções iniciais.
athena_options() {
    ATHENA_OPT_COUNT=0
    case "${1:-}" in
        --list-models) athena_model; exit ;;
        --model)
            [[ -n ${2:-} ]] || { athena_error 'Informe o modelo após --model.'; return 2; }
            export MODEL="$2"
            ATHENA_OPT_COUNT=2 ;;
    esac
}
