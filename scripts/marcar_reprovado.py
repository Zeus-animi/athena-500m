#!/usr/bin/env python3
"""Marca correções reprovadas pelo revisor humano.

As reprovadas ficam em `v4_correcoes/reprovados.jsonl` e são **excluídas** do
corpus de treino (o filtro roda no `treinar_v4.sh`).

Uso:
  # marcar (busca por trecho da resposta corrigida)
  python3 scripts/marcar_reprovado.py --busca "tá a fim de algo mais pesado" \
      --motivo "tom de atendente; devolve opções ao usuário"

  # listar
  python3 scripts/marcar_reprovado.py --listar

  # conferir quantas seriam filtradas do corpus atual
  python3 scripts/marcar_reprovado.py --conferir
"""

import argparse
import glob
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CORR = ROOT / "dados/athena_contexto/v4_correcoes"
REPROVADOS = CORR / "revisao/reprovados.jsonl"


def load_reprovados():
    if not REPROVADOS.exists():
        return []
    return [json.loads(l) for l in REPROVADOS.read_text(encoding="utf-8").splitlines() if l.strip()]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--busca", help="trecho da resposta corrigida")
    ap.add_argument("--motivo", default="reprovado pelo revisor humano")
    ap.add_argument("--listar", action="store_true")
    ap.add_argument("--conferir", action="store_true")
    args = ap.parse_args()

    if args.listar:
        for i, r in enumerate(load_reprovados(), 1):
            print(f"{i}. [{r.get('motivo')}]\n   P: {r['pergunta']}\n   R: {r['corrigida']}")
        return

    if args.conferir:
        perguntas = {r["pergunta"] for r in load_reprovados()}
        total = filtrados = 0
        for f in glob.glob(str(CORR / "*_corr_*.jsonl")):
            for linha in open(f, encoding="utf-8"):
                total += 1
                obj = json.loads(linha)
                if obj["messages"][0]["content"] in perguntas:
                    filtrados += 1
        print(f"corpus atual={total} reprovados={len(perguntas)} linhas a excluir={filtrados}")
        return

    if not args.busca:
        ap.error("use --busca, --listar ou --conferir")

    achados = []
    for f in sorted(glob.glob(str(CORR / "*_corr_*.jsonl"))):
        for linha in open(f, encoding="utf-8"):
            obj = json.loads(linha)
            q = obj["messages"][0]["content"]
            a = obj["messages"][1]["content"]
            if args.busca.lower() in a.lower():
                achados.append({"arquivo": Path(f).name, "pergunta": q,
                                 "corrigida": a, "motivo": args.motivo})
    if not achados:
        raise SystemExit("nenhuma correção encontrada com esse trecho")

    existentes = {(r["pergunta"], r["corrigida"]) for r in load_reprovados()}
    novos = [a for a in achados if (a["pergunta"], a["corrigida"]) not in existentes]
    with open(REPROVADOS, "a", encoding="utf-8") as fh:
        for a in novos:
            fh.write(json.dumps(a, ensure_ascii=False) + "\n")
    print(f"marcados {len(novos)} (de {len(achados)} encontrados); arquivo: {REPROVADOS}")
    for a in achados:
        print(f"- P: {a['pergunta']}\n  R: {a['corrigida']}")


if __name__ == "__main__":
    main()
