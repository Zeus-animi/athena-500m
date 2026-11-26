#!/usr/bin/env python3
"""Monta o corpus de correções da v4 para o treino.

- lê todos os `*_corr_*.jsonl`;
- exclui os itens ainda na fila de reprovados;
- repete as categorias de comportamento (identidade, conversa, tarefas,
  opinião) N vezes, e memória só 1 vez (o template de memória não deve ser
  amplificado);
- grava `dados/sft_v4/correcoes.jsonl` e um relatório.

Uso:
  python3 scripts/preparar_correcoes_v4.py --repeat 3 --out dados/sft_v4/correcoes.jsonl
"""

import argparse
import json
import sys
from collections import Counter
from pathlib import Path

WD = Path(__file__).resolve().parent
sys.path.insert(0, str(WD))
from v4_pipeline import read_jsonl, write_jsonl  # noqa: E402

ROOT = WD.parent
CORR = ROOT / "dados/athena_contexto/v4_correcoes"


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--repeat", type=int, default=1)
    ap.add_argument("--sem-repetir-memoria", action="store_true", default=True)
    ap.add_argument("--out", default="dados/sft_v4/correcoes.jsonl")
    args = ap.parse_args()

    reprovadas = {r["pergunta"] for r in read_jsonl(CORR / "revisao/reprovados.jsonl")} \
        if (CORR / "revisao/reprovados.jsonl").exists() else set()

    itens, excluidos = [], 0
    for f in sorted(CORR.glob("*_corr_*.jsonl")):
        cat = f.name.split("_corr_")[0].rstrip("0123456789_")
        for obj in read_jsonl(f):
            if obj["messages"][0]["content"] in reprovadas:
                excluidos += 1
                continue
            itens.append((cat, obj))

    por_cat = Counter(cat for cat, _ in itens)
    saida = []
    for cat, obj in itens:
        vezes = 1 if (args.sem_repetir_memoria and cat.startswith("memoria")) else args.repeat
        saida.extend([obj] * vezes)

    out = ROOT / args.out
    write_jsonl(out, saida)
    rel = {"unicos": len(itens), "excluidos_reprovados": excluidos,
           "por_categoria": dict(por_cat), "repeat": args.repeat,
           "total_gravado": len(saida)}
    (CORR / "revisao/preparo_correcoes.json").write_text(
        json.dumps(rel, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(rel, ensure_ascii=False))
    print(f"-> {out}")


if __name__ == "__main__":
    main()
