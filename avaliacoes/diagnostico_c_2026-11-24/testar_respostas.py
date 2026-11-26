"""Executar na pasta do script ou por caminho. Resultados ao lado deste arquivo."""
import json
from pathlib import Path
import sys
import time

OUT = Path(__file__).resolve().parent
ROOT = OUT.parents[1]
sys.path.insert(0, str(ROOT))
from scripts.athena_runtime import MODEL_IDS, stream_response

def history(user):
    return [{"role": "user", "content": user}, {"role": "assistant", "content": "Entendi."}]

CASES = [
    ("identidade", [], "Qual é o seu nome?", "Athena"),
    ("idade", history("Meu nome é Bia e tenho 38 anos."), "Qual é meu nome e quantos anos tenho?", "Bia e 38"),
    ("local", history("Deixei a chave na gaveta verde."), "Onde deixei a chave?", "gaveta verde"),
    ("correcao", history("Meu gato se chama Tico.") + history("Corrigindo: o nome do gato é Lino."), "Como se chama o meu gato agora?", "Lino"),
    ("extracao", [], "A caixa azul tem uma pera. A caixa branca tem uma uva. Que fruta está na caixa branca?", "uva"),
    ("formato", [], "Responda apenas com a palavra azul, sem pontuação.", "azul"),
    ("conta", [], "Tenho 7 lápis e ganho mais 5. Quantos lápis tenho agora?", "12"),
    ("copia", [], "Copie exatamente, sem aspas: Hoje foi um bom dia.", "Hoje foi um bom dia."),
]

def main():
    with (OUT/"respostas.jsonl").open("w") as log:
        for kind, file in MODEL_IDS.items():
            for seed in [1337, 42]:
                for item, hist, prompt, expected in CASES:
                    parts, times = [], []
                    start = time.monotonic()
                    def emit(e):
                        if e["type"] == "tok":
                            parts.append(e["t"])
                            times.append(time.monotonic() - start)
                        else:
                            parts.clear()
                    row = dict(model=kind, seed=seed, item=item, history=hist, prompt=prompt, expected=expected)
                    try:
                        stats = stream_response(ROOT/file, prompt, hist, root=ROOT/"archived/2026-11-24_antes-da-penalidade", threads=2, max_tokens=32, emit=emit,
                            flags=["-t","0.7","-p","0.9","-k","40","-a","0.05","-r","1.15",
                                   "-l","64","-g","3","-e","0","-Q","0","-A","1","-s",str(seed)])
                        row.update(stats)
                    except (ValueError, OSError) as exc:
                        row["error"] = str(exc)
                    row.update(answer="".join(parts).strip(), first_text_s=times[0] if times else None)
                    log.write(json.dumps(row, ensure_ascii=False)+"\n")
                    log.flush()
                print(kind,seed,flush=True)

if __name__ == "__main__":
    main()
