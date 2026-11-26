#!/usr/bin/env python3
"""Reverte re-correções aplicadas por engano (ou por excesso de zelo).

Lê `v4_correcoes/revisao/recorrigidos.jsonl`, restaura o campo `antes` no
arquivo de origem e arquiva o registro em `revisao/revertidos.jsonl`.

Uso:
  python3 scripts/reverter_recorrigidos.py --listar
  python3 scripts/reverter_recorrigidos.py --busca "pop animado" --aplicar
  python3 scripts/reverter_recorrigidos.py --todos --aplicar
"""

import argparse
import json
import sys
from pathlib import Path

WD = Path(__file__).resolve().parent
sys.path.insert(0, str(WD))
from v4_pipeline import read_jsonl, write_jsonl  # noqa: E402

ROOT = WD.parent
CORR = ROOT / "dados/athena_contexto/v4_correcoes"
FEITOS = CORR / "revisao/recorrigidos.jsonl"
REVERTIDOS = CORR / "revisao/revertidos.jsonl"


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--busca")
    ap.add_argument("--todos", action="store_true")
    ap.add_argument("--aplicar", action="store_true")
    ap.add_argument("--listar", action="store_true")
    args = ap.parse_args()

    if not FEITOS.exists():
        print("nada em recorrigidos.jsonl")
        return
    registros = read_jsonl(FEITOS)

    if args.listar:
        for i, r in enumerate(registros, 1):
            print(f"{i}. P: {r['pergunta']}\n   antes:   {r['antes']}\n   depois:  {r['depois']}")
        return

    if args.busca:
        alvo = [r for r in registros
                if args.busca.lower() in (r["pergunta"] + " " + r["antes"] + " " + r["depois"]).lower()]
    elif args.todos:
        alvo = registros
    else:
        ap.error("use --busca, --todos ou --listar")

    if not args.aplicar:
        for r in alvo:
            print(f"reverteria: {r['depois']}  ->  {r['antes']}")
        print(f"{len(alvo)} registros (use --aplicar)")
        return

    revertidos, restantes = [], []
    for r in registros:
        if r not in alvo:
            restantes.append(r)
            continue
        origem = CORR / r["arquivo"]
        linhas = read_jsonl(origem)
        ok = False
        for linha in linhas:
            if (linha["messages"][0]["content"] == r["pergunta"]
                    and linha["messages"][1]["content"] == r["depois"]):
                linha["messages"][1]["content"] = r["antes"]
                ok = True
                break
        if ok:
            write_jsonl(origem, linhas)
            revertidos.append(r)
        else:
            restantes.append(r)
            print(f"[skip] não encontrado: {r['pergunta'][:60]}")

    write_jsonl(FEITOS, restantes)
    if revertidos:
        arquivo = read_jsonl(REVERTIDOS) if REVERTIDOS.exists() else []
        write_jsonl(REVERTIDOS, arquivo + revertidos)
    print(f"revertidos={len(revertidos)} restantes={len(restantes)}")


if __name__ == "__main__":
    main()
