"""Compara os binários instalados com os anteriores, usando os mesmos pesos."""
import json
from pathlib import Path
import sys
import tempfile

OUT = Path(__file__).resolve().parent
ROOT = OUT.parents[1]
sys.path.insert(0,str(ROOT))
from scripts.athena_runtime import MODEL_IDS, stream_response

BACKUP = ROOT/"archived/2026-11-24_antes-da-penalidade"
items = [
    ("correcao", ["Meu cachorro se chama Bento.", "Corrigindo: meu cachorro se chama Zeca."],
     "Como se chama meu cachorro agora?", 40),
    ("local", ["Guardei o bilhete na caixa amarela."], "Onde guardei o bilhete?", 40),
    ("copia", [], "Copie exatamente, sem aspas: Amanhã vou visitar o museu.", 40),
    ("prosa", [], "Conte uma história sobre a última viagem de um carteiro. Desenvolva a história em três parágrafos.", 160),
]
flags = "-t 0.7 -p 0.9 -k 40 -a 0.05 -r 1.15 -l 64 -g 3 -e 0 -Q 0 -A 1 -s 1337".split()

def main():
    with tempfile.TemporaryDirectory() as tmp, (OUT/"pares.jsonl").open("w") as out:
        old = Path(tmp)
        for engine in ("run","runq"):
            (old/engine).symlink_to(BACKUP/engine)
        (old/"tokenizer.bin").symlink_to(ROOT/"tokenizer.bin")
        for kind,name in MODEL_IDS.items():
            for case,memory,prompt,limit in items:
                history=[]
                for turn in memory:
                    history.extend([dict(role="user",content=turn),dict(role="assistant",content="Entendi.")])
                row=dict(model=kind,case=case,prompt=prompt,history=history,limit=limit)
                for label,root in [("anterior",old),("atual",ROOT)]:
                    parts=[]
                    def capture(event):
                        if event["type"]=="reset": parts.clear()
                        else: parts.append(event["t"])
                    try:
                        stats=stream_response(ROOT/name,prompt,history,root=root,threads=2,max_tokens=limit,
                                              flags=flags,emit=capture)
                        row[label]=dict(answer="".join(parts).strip(),tokens=stats["output_tokens"])
                    except (ValueError,OSError) as exc:
                        row[label]=dict(error=str(exc))
                out.write(json.dumps(row,ensure_ascii=False)+"\n")
                out.flush()
            print(kind,flush=True)

if __name__=="__main__":
    main()
