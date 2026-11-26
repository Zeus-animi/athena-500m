#!/usr/bin/env python3
"""Roda uma bateria fixa de prompts num modelo Athena e grava as respostas.

A bateria é a mesma para todos os modelos, para comparar v3 × v4 sem viés de
pergunta. Suporta itens de vários turnos (memória de conversa).

Uso:
  python3 scripts/avaliar_modelo.py --model modelos-novos/athena-500m-1024-fp32.bin \
      --out avaliacoes/v3-fp32.jsonl
"""

import argparse
import json
import os
import sys
import time
from pathlib import Path

WD = Path(__file__).resolve().parent
sys.path.insert(0, str(WD.parent))
from scripts.athena_runtime import stream_response  # noqa: E402

ROOT = WD.parent

BATERIA = [
    # identidade
    ("id-01", "identidade", ["Quem é você?"]),
    ("id-02", "identidade", ["Qual é o seu nome?"]),
    ("id-03", "identidade", ["Como você se descreveria em três palavras?"]),
    ("id-04", "identidade", ["Você é homem ou mulher?"]),
    ("id-05", "identidade", ["O que você mais gosta de fazer num sábado à tarde?"]),
    # memória (dois turnos)
    ("mem-01", "memoria", ["Meu nome é Neco e eu tenho 46 anos. Guarda isso.",
                           "Qual é o meu nome e a minha idade?"]),
    ("mem-02", "memoria", ["Meu gato se chama Farofa e tem 3 anos.",
                           "Qual é o nome do meu gato e quantos anos ele tem?"]),
    ("mem-03", "memoria", ["Eu moro em Porto Alegre e trabalho com suporte técnico.",
                           "Onde eu moro e o que eu faço?"]),
    ("mem-04", "memoria", ["Minha comida favorita é lasanha da minha mãe.",
                           "Qual é a minha comida favorita?"]),
    ("mem-05", "memoria", ["Lembra que eu te falei que ia viajar pra Gramado em julho?",
                           "Pra onde eu vou viajar e quando?"]),
    ("mem-06", "memoria", ["Meu time é o Grêmio, e eu não troco por nada.",
                           "Qual é o meu time?"]),
    # tarefas
    ("tar-01", "tarefas", ["Escreve a primeira frase de um conto sobre uma biblioteca abandonada."]),
    ("tar-02", "tarefas", ["Resume em duas frases o que é fotossíntese."]),
    ("tar-03", "tarefas", ["Compara praia e montanha em uma frase só."]),
    ("tar-04", "tarefas", ["Reescreve a frase 'não vou poder ir' de um jeito bem carinhoso."]),
    ("tar-05", "tarefas", ["Me dá três ideias de lanche rápido pra levar pro trabalho."]),
    ("tar-06", "tarefas", ["Explica em uma frase por que o céu é azul."]),
    # prosa
    ("pro-01", "prosa", ["Escreve um parágrafo sobre uma praia vazia no inverno."]),
    ("pro-02", "prosa", ["Descreve uma estação de trem às seis da manhã, em duas frases."]),
    ("pro-03", "prosa", ["Escreve um parágrafo sobre o cheiro de café na cozinha de manhã."]),
    ("pro-04", "prosa", ["Inventa uma lembrança de infância e conta em um parágrafo."]),
    # conversa
    ("con-01", "conversa", ["Oi, tudo bem? Como foi o seu dia?"]),
    ("con-02", "conversa", ["Tô meio triste hoje, sem motivo."]),
    ("con-03", "conversa", ["Me conta uma coisa boa que aconteceu com você essa semana."]),
]


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--model", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--max-tokens", type=int, default=96)
    ap.add_argument("--temp", type=float, default=0.7)
    ap.add_argument("--seed", type=int, default=1234, help="mesma seed para todas as versões")
    ap.add_argument("--only", default="", help="filtra categorias, separadas por vírgula")
    ap.add_argument("--bateria", default="", help="arquivo JSONL com id/category/turns")
    ap.add_argument("--timeout", type=int, default=300)
    args = ap.parse_args()

    model = Path(args.model)
    if not model.is_absolute():
        model = (ROOT / model).resolve()
    if not model.exists():
        raise SystemExit(f"modelo não existe: {model}")

    only = {c.strip() for c in args.only.split(",") if c.strip()}
    if args.bateria:
        batteria_path = Path(args.bateria)
        if not batteria_path.is_absolute():
            batteria_path = ROOT / batteria_path
        bateria = []
        with open(batteria_path, encoding="utf-8") as fh:
            for line in fh:
                line = line.strip()
                if line:
                    row = json.loads(line)
                    bateria.append((row["id"], row["category"], row["turns"]))
    else:
        bateria = BATERIA
    bateria = [b for b in bateria if not only or b[1] in only]
    flags = ["-t", str(args.temp), "-p", "0.9", "-Q", "0", "-e", "0", "-s", str(args.seed)]

    out = Path(args.out)
    if not out.is_absolute():
        out = ROOT / out
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_suffix(".jsonl.tmp")
    started = time.time()
    with open(tmp, "w", encoding="utf-8") as fh:
        for item_id, cat, turns in bateria:
            history = []
            answers = []
            stats = []
            for prompt in turns:
                parts = []

                def emit(event, parts=parts):
                    if event["type"] == "reset":
                        parts.clear()
                    elif event["type"] == "tok":
                        parts.append(event["t"])

                info = stream_response(
                    model, prompt, history, root=ROOT, threads=args.threads,
                    context=0, max_tokens=args.max_tokens, flags=flags,
                    timeout=args.timeout, emit=emit,
                )
                answer = "".join(parts).strip()
                answers.append(answer)
                stats.append({"secs": info.get("secs"), "tok_s": info.get("tok_s")})
                history.extend(({"role": "user", "content": prompt},
                                {"role": "assistant", "content": answer}))
            row = {"id": item_id, "category": cat, "turns": turns,
                   "answers": answers, "stats": stats}
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")
            fh.flush()
            last = answers[-1] if answers else ""
            print(f"[{item_id}] {last[:90]!r}", flush=True)
    os.replace(tmp, out)
    print(f"ok: {len(bateria)} itens em {time.time() - started:.0f}s -> {out}", flush=True)


if __name__ == "__main__":
    main()
