#!/usr/bin/env python3
"""Formata amostras de várias versões, lado a lado, em markdown.

Uso:
  python3 scripts/formatar_amostras.py \
    --rotulos "v3" "A" "B" "C" \
    --saida amostras/AMOSTRAS_20.md \
    avaliacoes/v3_20.jsonl avaliacoes/v4_A_20.jsonl avaliacoes/v4_B_20.jsonl avaliacoes/v4_C_20.jsonl
"""

import argparse
import json
import statistics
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
    ap.add_argument("arquivos", nargs="+")
    ap.add_argument("--rotulos", nargs="+", required=True)
    ap.add_argument("--saida", default=None)
    args = ap.parse_args()
    if len(args.arquivos) != len(args.rotulos):
        raise SystemExit("número de arquivos e rótulos diferente")

    bases = [load(p) for p in args.arquivos]
    ids = [i for i in bases[0] if all(i in b for b in bases[1:])]
    linhas = ["# Amostras — mesma bateria, quatro versões", ""]
    resumo = []
    for rot, base in zip(args.rotulos, bases):
        tamanhos = [len(base[i]["answers"][-1]) for i in ids]
        resumo.append(f"| {rot} | {statistics.median(tamanhos):.0f} | {max(tamanhos)} |")
    linhas += ["| Versão | mediana chars | máx |", "|---|---|---|"] + resumo + [""]

    for i in ids:
        cat = bases[0][i]["category"]
        turnos = bases[0][i]["turns"]
        linhas.append(f"## {i} — {cat}")
        for turno in turnos:
            linhas.append(f"**P:** {turno}")
        linhas.append("")
        for rot, base in zip(args.rotulos, bases):
            r = base[i]["answers"][-1] or "(vazio)"
            linhas.append(f"- **{rot}:** {r}")
        linhas.append("")

    texto = "\n".join(linhas) + "\n"
    if args.saida:
        Path(args.saida).parent.mkdir(parents=True, exist_ok=True)
        Path(args.saida).write_text(texto, encoding="utf-8")
        print(f"ok -> {args.saida}")
    else:
        print(texto)


if __name__ == "__main__":
    main()
