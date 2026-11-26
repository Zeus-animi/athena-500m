#!/usr/bin/env python3
"""Compara duas avaliações (mesma bateria) em uma tabela markdown.

Uso:
  python3 scripts/comparar_avaliacoes.py avaliacoes/v3-fp32.jsonl avaliacoes/v4-fp32.jsonl \
      --rotulos "v3 época 1" "v4" --out avaliacoes/COMPARACAO.md
"""

import argparse
import json
from pathlib import Path


def load(path):
    rows = {}
    with open(path, encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if line:
                row = json.loads(line)
                rows[row["id"]] = row
    return rows


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("a")
    ap.add_argument("b")
    ap.add_argument("--rotulos", nargs=2, default=["A", "B"])
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    a, b = load(args.a), load(args.b)
    ids = [i for i in a if i in b]
    lines = [f"# Comparação: {args.rotulos[0]} × {args.rotulos[1]}", ""]
    lines.append(f"| Item | Categoria | Pergunta | {args.rotulos[0]} | {args.rotulos[1]} |")
    lines.append("|---|---|---|---|---|")
    for i in ids:
        ra, rb = a[i], b[i]
        pergunta = " / ".join(ra["turns"])
        aa = ra["answers"][-1].replace("|", "\\|").replace("\n", " ")
        bb = rb["answers"][-1].replace("|", "\\|").replace("\n", " ")
        lines.append(f"| {i} | {ra['category']} | {pergunta} | {aa} | {bb} |")
    texto = "\n".join(lines) + "\n"
    if args.out:
        Path(args.out).write_text(texto, encoding="utf-8")
        print(f"ok -> {args.out}")
    else:
        print(texto)


if __name__ == "__main__":
    main()
