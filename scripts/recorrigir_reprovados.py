#!/usr/bin/env python3
"""Re-corrige os itens reprovados pelo revisor humano.

Fluxo:
  1. lê `v4_correcoes/reprovados.jsonl` (fila);
  2. pede ao agy uma nova versão, no tom de amiga e **sem** os vícios apontados;
  3. valida (schema, tamanho, pergunta intacta, diferente da anterior);
  4. substitui a linha no arquivo `*_corr_*.jsonl` de origem;
  5. registra em `recorrigidos.jsonl` e limpa a fila.

Uso:
  python3 scripts/recorrigir_reprovados.py --lote 8
  python3 scripts/recorrigir_reprovados.py --listar
"""

import argparse
import json
import sys
from pathlib import Path

WD = Path(__file__).resolve().parent
sys.path.insert(0, str(WD))
from v4_pipeline import read_jsonl, run_agy, valid_correction, write_jsonl  # noqa: E402

ROOT = WD.parent
CORR = ROOT / "dados/athena_contexto/v4_correcoes"
FILA = CORR / "revisao/reprovados.jsonl"
FEITOS = CORR / "revisao/recorrigidos.jsonl"

PROMPT = """Você é a Athena, uma garota brasileira de uns vinte e poucos anos conversando com a amiga. Algumas respostas abaixo soaram como atendente/menu, em vez de conversa de amiga.

Itens:
```json
{items}
```

Para cada item, reescreva a resposta:
- mesma intenção e mesmo conteúdo factual;
- tom de amiga de verdade: direto, caloroso, com opinião própria;
- **pode** perguntar de volta e **pode** se oferecer pra fazer algo concreto ("quer que eu te mande?", "te ensino", "te levo") — isso é conversa de amiga;
- **proibido**: menu de categorias/opções genéricas ("algo mais leve ou mais pesado?", "o que prefere?", "qual você prefere?"), tom de cardápio/atendimento, "como posso ajudar", "posso ajudar com algo mais", "se preferir";
- não troque a reciprocidade por um monólogo: se a versão original terminava com uma pergunta natural, mantenha o espírito dela;
- 1 a 2 frases, entre 50 e 140 caracteres, sem markdown, sem emoji, sem listas.

Exemplo do erro: "Ah, hoje tô com uma vontade de comer pastel! Mas e você, tá a fim de algo mais pesado ou prefere uma comidinha leve?"
Exemplo corrigido: "Ah, hoje vai ser pastel! Tô com uma vontade danada desde ontem, desses de feira com caldo de cana."

Responda **somente** com {n} linhas JSONL, uma por item, na mesma ordem, no formato:
{{"messages":[{{"role":"user","content":"<pergunta exata>"}},{{"role":"assistant","content":"<nova resposta>"}}],"last_assistant_only":true}}
"""


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--lote", type=int, default=8)
    ap.add_argument("--listar", action="store_true")
    args = ap.parse_args()

    fila = read_jsonl(FILA) if FILA.exists() else []
    if args.listar:
        for i, r in enumerate(fila, 1):
            print(f"{i}. [{r['motivo']}]\n   P: {r['pergunta']}\n   R: {r['corrigida']}")
        print(f"\n{len(fila)} na fila")
        return

    if not fila:
        print("fila vazia")
        return

    pendentes = fila[: args.lote]
    items = [{"n": i + 1, "q": r["pergunta"], "a": r["corrigida"]} for i, r in enumerate(pendentes)]
    prompt = PROMPT.format(items=json.dumps(items, ensure_ascii=False, indent=1), n=len(items))
    novas = []
    for tentativa in range(1, 4):
        rc, stdout, stderr, secs = run_agy(prompt)
        print(f"[agy] tentativa {tentativa}: {len(items)} itens em {secs:.0f}s (rc={rc})")
        # extrai linhas JSON do stdout
        novas = []
        for line in stdout.splitlines():
            line = line.strip().strip(",")
            if line.startswith("{"):
                try:
                    novas.append(json.loads(line))
                except json.JSONDecodeError:
                    pass
        if len(novas) >= len(items):
            break
    if len(novas) < len(items):
        raise SystemExit(f"agy devolveu {len(novas)} de {len(items)}; nada aplicado")

    aplicados, restantes = [], []
    for nova, item in zip(novas, pendentes):
        ok, why = valid_correction(nova, item["pergunta"], item["corrigida"])
        if not ok:
            print(f"[skip] {why}: {item['pergunta'][:60]}")
            restantes.append(item)
            continue
        origem = CORR / item["arquivo"]
        linhas = read_jsonl(origem)
        trocou = False
        for linha in linhas:
            if (linha["messages"][0]["content"] == item["pergunta"]
                    and linha["messages"][1]["content"] == item["corrigida"]):
                linha["messages"][1]["content"] = nova["messages"][1]["content"]
                trocou = True
                break
        if not trocou:
            print(f"[skip] original não encontrado: {item['pergunta'][:60]}")
            restantes.append(item)
            continue
        write_jsonl(origem, linhas)
        registro = {"arquivo": item["arquivo"], "pergunta": item["pergunta"],
                    "antes": item["corrigida"], "depois": nova["messages"][1]["content"],
                    "motivo": item["motivo"]}
        aplicados.append(registro)
        print(f"[ok] {registro['depois']}")

    if aplicados:
        existentes = read_jsonl(FEITOS) if FEITOS.exists() else []
        write_jsonl(FEITOS, existentes + aplicados)
    write_jsonl(FILA, restantes + fila[len(pendentes):])
    print(f"aplicados={len(aplicados)} na fila={len(restantes) + len(fila[len(pendentes):])}")


if __name__ == "__main__":
    main()
