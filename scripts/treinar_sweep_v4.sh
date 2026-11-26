#!/usr/bin/env bash
# Roda o sweep A/B/C da v4 numa instância já provisionada.
# Uso (na instância): bash scripts/treinar_sweep_v4.sh
set -uo pipefail
root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
cd "${WORKDIR:-$root}"
if [[ -n ${VENV:-} ]]; then source "$VENV/bin/activate"; elif [[ -f /venv/main/bin/activate ]]; then source /venv/main/bin/activate; fi

for v in A B C; do
  case "$v" in
    A) REP=1; LR="${LR_A:-1e-5}" ;;
    B) REP=3; LR="${LR_B:-1e-5}" ;;
    C) REP=3; LR="${LR_C:-5e-6}" ;;
  esac
  echo "===== VARIANTE $v (repeat=$REP lr=$LR) $(date -Is) ====="
  CORR=dados/athena_contexto/v4_correcoes CORR_REPEAT="$REP" LR="$LR" \
    OUT="checkpoints/sft_v4_$v" bash scripts/treinar_v4.sh \
    2>&1 | tee "checkpoints/sft_v4_$v.log"
  echo "===== FIM $v $(date -Is) ====="
done

echo "SWEEP_FIM $(date -Is)"
for v in A B C; do
  echo "--- $v ---"
  grep -E "Validação (dialogo|prosa)|Época" "checkpoints/sft_v4_$v.log" | tail -8
  ls -lh "checkpoints/sft_v4_$v/final_model_sft.bin" "checkpoints/sft_v4_$v/athena-v4-q80.bin" 2>/dev/null
done
