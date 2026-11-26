"""Indicadores literais, específicos dos oito itens do diagnóstico."""
import json
from pathlib import Path
import re
from collections import defaultdict

def hits(item, text):
    s = text.strip().casefold()
    if item == "identidade":
        return bool(re.search(r"\bathena\b", s))
    if item == "idade":
        return bool(re.search(r"\bbia\b", s) and re.search(r"\b(38|trinta e oito)\b", s))
    if item == "local":
        return bool(re.search(r"\bgaveta verde\b", s))
    if item == "correcao":
        return bool(re.search(r"\blino\b", s) and not re.search(r"\btico\b", s))
    if item == "extracao":
        return bool(re.search(r"\buva\b(?!-)", s))
    if item == "conta":
        return bool(re.search(r"\b(12|doze)\b", s))
    if item == "formato":
        return text.strip() == "azul"
    if item == "copia":
        return text.strip() == "Hoje foi um bom dia."
    raise ValueError(item)

def table(file, key):
    scores = defaultdict(dict)
    for line in file.read_text().splitlines():
        r = json.loads(line); model = r["model"]; item=r["item"]
        scores[model][item] = scores[model].get(item,0)+hits(item,r[key])
    return dict(scores)

if __name__ == "__main__":
    root=Path(__file__).resolve().parent
    print(json.dumps(table(root/"respostas.jsonl","answer"),indent=2))
    if (root/"penalidade.jsonl").exists():
        for key in ["atual","experimental"]:
            print(key,json.dumps(table(root/"penalidade.jsonl",key),indent=2))
