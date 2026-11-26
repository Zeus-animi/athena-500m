#!/usr/bin/env python3
"""Marca correções de memória que afirmam um dado ausente da pergunta.

Dois níveis:
  - **corte**  : a resposta afirma um NÚMERO (com dígitos) que não está na
                 pergunta. É o erro crítico (46 → 16 → 21) e tem alta precisão.
  - **revisão**: a resposta cita um nome próprio ausente da pergunta. Fica para
                 leitura humana, porque o heurístico erra em início de frase.

Respostas que admitem esquecimento ("não lembro", "deu um branco") nunca são
marcadas.

Uso:
  python3 scripts/revisar_memoria.py --correcoes dados/athena_contexto/v4_correcoes \
      --out-relatorio dados/athena_contexto/v4_correcoes/revisao_memoria.json \
      --out-limpo dados/sft_v4/correcoes_limpo.jsonl
"""

import argparse
import json
import re
from pathlib import Path

NUM = re.compile(r"\b\d{1,4}\b")
CAP = re.compile(r"[A-ZÁÉÍÓÚÂÊÔÃÕÇ][a-záéíóúâêôãõç]{2,}")
HONESTO = re.compile(r"n[ãa]o lembro|deu um branco|me lembra|esqueci|n[ãa]o me recordo", re.I)
STOP = {
    "Athena", "Voce", "Você", "Eu", "Ele", "Ela", "Isso", "Aqui", "Hoje", "Amanha",
    "Amanhã", "Ontem", "Mas", "Pior", "Nossa", "Claro", "Cara", "Menina", "Amiga",
    "Ah", "Ai", "Putz", "Sim", "Nao", "Não", "Que", "Se", "Me", "Tu", "Lembro",
    "Deus", "Meu", "Minha", "Ta", "Tá", "Bem", "Tipo", "Entao", "Então", "Depois",
    "Agora", "Tambem", "Também", "Ja", "Já", "So", "Só", "Achei", "Como", "Guardei",
    "Caramba", "Serio", "Sério", "Jura", "Vish", "Eita", "Bah", "Tche", "Tchê",
    "Nossa", "Poxa", "Credo", "Olha", "Veja", "Sabe", "Lembra", "Claro", "Bom",
    "Boa", "Legal", "Verdade", "Nunca", "Sempre", "Tudo", "Nada", "Gente", "Mano",
    "Moça", "Moca", "Rapaz", "Dona", "Seu", "Sua", "Foi", "Era", "Vai", "Vou",
    "Estou", "Tava", "Tinha", "Tinha", "Fica", "Fico", "Deixa", "Deixei", "Pode",
    "Parece", "Acho", "Acha", "Aqui", "Ali", "La", "Lá", "Hoje", "Domingo", "Segunda",
    "Terca", "Terça", "Quarta", "Quinta", "Sexta", "Sabado", "Sábado", "Janeiro",
    "Fevereiro", "Marco", "Março", "Abril", "Maio", "Junho", "Julho", "Agosto",
    "Setembro", "Outubro", "Novembro", "Dezembro", "Brasil", "Natal", "Ano", "Anos",
}


def norm(text):
    return " " + " ".join(text.split()) + " "


def nomes_fora_da_pergunta(resposta, pergunta):
    """Nomes próprios que não aparecem na pergunta, ignorando início de frase."""
    achados = []
    for m in CAP.finditer(resposta):
        nome = m.group(0)
        if nome in STOP:
            continue
        antes = resposta[:m.start()].rstrip()
        if not antes or antes[-1] in ".!?\n:":
            continue  # início de frase: maiúscula obrigatória, não é nome
        if nome.lower() in pergunta.lower():
            continue
        achados.append(nome)
    return achados


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--correcoes", required=True)
    ap.add_argument("--out-relatorio", required=True)
    ap.add_argument("--out-limpo", required=True)
    args = ap.parse_args()

    pasta = Path(args.correcoes)
    marcados_num, marcados_nome, limpos, honestos = [], [], [], 0
    total = memoria_total = 0
    for f in sorted(pasta.glob("*_corr_*.jsonl")):
        is_mem = "memoria" in f.name
        for linha in f.read_text(encoding="utf-8").splitlines():
            linha = linha.strip()
            if not linha:
                continue
            total += 1
            obj = json.loads(linha)
            if not is_mem:
                limpos.append(obj)
                continue
            memoria_total += 1
            q = obj["messages"][0]["content"]
            a = obj["messages"][1]["content"]
            if HONESTO.search(a):
                honestos += 1
                limpos.append(obj)
                continue
            numeros = sorted({n for n in NUM.findall(a) if n not in q})
            nomes = nomes_fora_da_pergunta(a, q)
            if numeros:
                marcados_num.append({"arquivo": f.name, "pergunta": q,
                                     "corrigida": a, "numeros": numeros})
            else:
                if nomes:
                    marcados_nome.append({"arquivo": f.name, "pergunta": q,
                                          "corrigida": a, "nomes": nomes})
                limpos.append(obj)

    relatorio = {
        "total": total,
        "memoria_total": memoria_total,
        "corte_numero": len(marcados_num),
        "revisao_nome": len(marcados_nome),
        "honestos_mantidos": honestos,
        "mantidos": len(limpos),
        "amostra_corte": marcados_num[:40],
        "amostra_revisao": marcados_nome[:40],
    }
    Path(args.out_relatorio).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out_relatorio).write_text(
        json.dumps(relatorio, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    out = Path(args.out_limpo)
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w", encoding="utf-8") as fh:
        for obj in limpos:
            fh.write(json.dumps(obj, ensure_ascii=False) + "\n")
    print(f"total={total} memoria={memoria_total} corte_numero={len(marcados_num)} "
          f"revisao_nome={len(marcados_nome)} honestos={honestos} mantidos={len(limpos)}")
    print(f"relatório -> {args.out_relatorio}")
    print(f"mix limpo -> {out}")


if __name__ == "__main__":
    main()
