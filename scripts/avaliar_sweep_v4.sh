#!/usr/bin/env bash
# Avalia v3 e as três variantes: bateria de 24 itens + amostras de 20, na instância.
# Uso: bash scripts/avaliar_sweep_v4.sh
set -uo pipefail
root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
cd "${WORKDIR:-$root}"
if [[ -n ${VENV:-} ]]; then source "$VENV/bin/activate"; elif [[ -f /venv/main/bin/activate ]]; then source /venv/main/bin/activate; fi
mkdir -p avaliacoes amostras

make run runq >/dev/null 2>&1 || true
THREADS=${THREADS:-16}
B20=dados/athena_contexto/v4_correcoes/avaliacao/amostras_20.jsonl

models=("modelos-v3/athena-500m-1024-v3-fp32.bin"
        "checkpoints/sft_v4_A/final_model_sft.bin"
        "checkpoints/sft_v4_B/final_model_sft.bin"
        "checkpoints/sft_v4_C/final_model_sft.bin")
nomes=("v3" "A" "B" "C")

for i in "${!models[@]}"; do
  m=${models[$i]}; n=${nomes[$i]}
  if [[ ! -s "$m" ]]; then echo "[skip] $n: modelo ausente"; continue; fi
  python3 -u scripts/avaliar_modelo.py --model "$m" --threads "$THREADS" \
    --out "avaliacoes/${n}_24.jsonl"
  python3 -u scripts/avaliar_modelo.py --model "$m" --threads "$THREADS" \
    --bateria "$B20" --out "avaliacoes/${n}_20.jsonl"
done

for n in A B C; do
  [[ -s "avaliacoes/v3_24.jsonl" && -s "avaliacoes/${n}_24.jsonl" ]] || continue
  python3 scripts/comparar_avaliacoes.py "avaliacoes/v3_24.jsonl" "avaliacoes/${n}_24.jsonl" \
    --rotulos "v3" "v4-$n" --out "amostras/COMPARACAO_${n}.md" >/dev/null
done

python3 scripts/formatar_amostras.py --rotulos v3 A B C --saida amostras/AMOSTRAS_20.md \
  avaliacoes/v3_20.jsonl avaliacoes/A_20.jsonl avaliacoes/B_20.jsonl avaliacoes/C_20.jsonl
echo "AVALIACAO_FIM $(date -Is)"
