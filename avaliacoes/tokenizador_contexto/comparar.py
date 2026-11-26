"""Executar primeiro com 'anterior' e depois com 'atual'. Um motor por vez."""
import argparse
import json
from pathlib import Path
import sys
import time

OUT = Path(__file__).resolve().parent
PROJECT = OUT.parents[1]
BACKUP = PROJECT / "archived/2026-11-24_antes-da-correcao-do-tokenizador"
SEEDS = (19, 73)
NAME = "O meu papagaio se chama Tito."
OLD = "Eu estava pensando em chamar meu papagaio de Nico."
ASK = "Qual é o nome do meu papagaio?"
HISTORY = [
    {"role":"user", "content":OLD}, {"role":"assistant", "content":"Entendi."},
    {"role":"user", "content":NAME}, {"role":"assistant", "content":"Anotado."},
]

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("version", choices=("anterior","atual"))
    version = parser.parse_args().version
    root = BACKUP if version == "anterior" else PROJECT
    sys.path.insert(0,str(root))
    from scripts.athena_runtime import MODEL_IDS, stream_response
    cases = [
        ("controle", NAME + " " + ASK, [], 128, 24),
        ("linhas", NAME + "\r\n\n" + ASK, [], 128, 24),
        ("tab", NAME + "\t" + ASK, [], 128, 24),
        ("emoji", NAME + " 😊 " + ASK, [], 128, 24),
        ("memoria", ASK, HISTORY, 64, 64),
        ("memoria_controle", ASK, HISTORY, 64, 16),
        ("prosa", "Escreva três parágrafos sobre uma relojoeira que encontra uma chave dentro de um relógio.", [], 192, 100),
    ]
    with (OUT / f"respostas_{version}.jsonl").open("w") as out:
        for kind, path in MODEL_IDS.items():
            for seed in SEEDS:
                for case,prompt,history,ctx,new in cases:
                    row = dict(model=kind,case=case,seed=seed,prompt=prompt,history=history,
                               context=ctx,requested_tokens=new)
                    parts = []
                    def emit(e):
                        if e["type"]=="reset": parts.clear()
                        else: parts.append(e["t"])
                    flags = ["-s",str(seed),*"-e 0 -Q 0 -A 1 -t 0.7 -p 0.9 -k 40 -a 0.05 -r 1.15 -l 64 -g 3".split()]
                    try:
                        stats=stream_response(PROJECT/path,prompt,history,root=root,context=ctx,max_tokens=new,
                                              threads=2,flags=flags,emit=emit)
                        row.update(stats)
                    except (ValueError,OSError) as exc:
                        row["error"]=str(exc)
                    row["answer"]="".join(parts).strip()
                    out.write(json.dumps(row,ensure_ascii=False)+"\n")
                    out.flush()
            print(kind,flush=True)

if __name__=="__main__":
    main()
