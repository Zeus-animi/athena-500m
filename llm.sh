#!/usr/bin/env bash
set -euo pipefail
source "$(dirname -- "${BASH_SOURCE[0]}")/scripts/inferencia.sh"
athena_options "$@"
shift "$ATHENA_OPT_COUNT"

MODEL=${MODEL:-}
THREADS=${THREADS:-2}
MAX_TOKENS=${MAX_TOKENS:-${NT:-128}}
PROMPT='O que é fotossíntese?'
TEMP=${TEMP:-0.7}
SEED=${SEED:-0}
TOPP=${TOPP:-0.9}
TOPK=${TOPK:-40}
MINP=${MINP:-0.05}
NG=${NG:-3}
REP=${REP:-1.15}
REPN=${REPN:-64}
QP=${QP:-0}
SHORT=${SHORT:-0}
CONTEXT=${CONTEXT:-0}
export MODEL THREADS MAX_TOKENS TEMP SEED TOPP TOPK MINP NG REP REPN QP SHORT CONTEXT

chat() {
    local model engine
    model=$(athena_model "${MODEL:-q80}") || return
    [[ -r "$model" ]] || { athena_error "Modelo indisponível: $model"; return 1; }
    engine=$(athena_engine "$model") || return
    athena_build "$engine" || return
    (cd -- "$ATHENA_ROOT" && "$ATHENA_PYTHON" -m scripts.chat_cli --model "$model" \
        --threads "$THREADS" --max-new-tokens "$MAX_TOKENS" --tokens "$CONTEXT" "$@" -- \
        -t "$TEMP" -p "$TOPP" -k "$TOPK" -a "$MINP" \
        -g "$NG" -r "$REP" -l "$REPN" -Q "$QP" -s "$SEED" -e "$SHORT")
}

case "${1:-}" in
    --chat|--chat-simple)
        action=$1
        shift
        athena_options "$@"
        shift "$ATHENA_OPT_COUNT"
        (( $# == 0 )) || athena_error "Opção de chat inválida: $1"
        if [[ $action == --chat-simple ]]; then chat --no-memory; else chat; fi
        exit ;;
    --web) shift; exec "$ATHENA_ROOT/webui/iniciar.sh" "$@" ;;
    --ask) shift; exec "$ATHENA_ROOT/pergunta.sh" "$@" ;;
    -h|--help)
        printf '%s\n' 'Uso: ./llm.sh [--model MODELO] [--chat | --chat-simple | --ask "pergunta" | --web [porta]]' \
            'Use ./llm.sh --list-models para ver os atalhos. MODEL também é aceito.'
        exit ;;
    '') ;;
    *) athena_error "Opção inválida: $1"; exit 2 ;;
esac

while :; do
    printf '\nAthena · CPU · %s · %s threads · até %s tokens novos\n' \
        "${MODEL:-q80 (v4-B)}" "$THREADS" "$MAX_TOKENS"
    printf '%s\n' '1 v4-B Q80 · 2 v4-B FP32 · 3 Pergunta · 4 Threads · 5 Tokens · 6 Temperatura · 7 Seed' \
        'm Escolher modelo (versão e formato) · a Amostragem avançada' \
        'g Perguntar · c Chat com memória · x Chat simples · w WebUI · s Sair'
    read -r -p '> ' option || break
    case "$option" in
        1) MODEL=q80 ;;
        2) MODEL=fp32 ;;
        3) read -r -p 'Pergunta: ' PROMPT || break ;;
        4) read -r -p 'Threads: ' value || break; [[ -z $value ]] || THREADS=$value ;;
        5) read -r -p 'Tokens novos: ' value || break; [[ -z $value ]] || MAX_TOKENS=$value ;;
        6) read -r -p 'Temperatura: ' value || break; [[ -z $value ]] || TEMP=$value ;;
        7) read -r -p 'Seed: ' value || break; [[ -z $value ]] || SEED=$value ;;
        m|M)
            keys=()
            while IFS=$'\t' read -r key label; do
                keys+=("$key")
                printf '%s) %s  [%s]\n' "${#keys[@]}" "$label" "$key"
            done < <(athena_model)
            read -r -p 'Número, atalho ou caminho (Enter para voltar): ' value || break
            [[ -n $value ]] || continue
            if [[ $value =~ ^[0-9]+$ ]]; then
                if [[ $value =~ ^[1-9][0-9]?$ ]] && (( value <= ${#keys[@]} )); then
                    value=${keys[value-1]}
                else
                    printf 'Número inválido.\n' >&2
                    continue
                fi
            fi
            if athena_model "$value" >/dev/null; then MODEL=$value; fi ;;
        a|A)
            for key in TOPP TOPK MINP NG REP REPN QP SHORT CONTEXT; do
                read -r -p "$key [${!key}]: " value || break
                [[ -z $value ]] || printf -v "$key" '%s' "$value"
            done ;;
        x|X) chat --no-memory || true ;;
        g|G|'') "$ATHENA_ROOT/pergunta.sh" "$PROMPT" || true ;;
        c|C) chat || true ;;
        w|W) exec "$ATHENA_ROOT/webui/iniciar.sh" ;;
        s|S|q|Q) break ;;
        *) printf 'Opção inválida.\n' >&2 ;;
    esac
done
