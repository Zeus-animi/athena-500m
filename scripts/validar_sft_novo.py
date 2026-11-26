#!/usr/bin/env python3
"""Valida um corpus SFT novo contra o train/valid/v2 existentes.

Checa schema, papéis, último turno, máscara, duplicatas (incluindo vazamento
do valid), idioma, tamanho das respostas e tokens reais com o tokenizer.
Sai com código 1 se houver erro, duplicata ou vazamento.

Uso:
  python3 scripts/validar_sft_novo.py \
    --base dados/athena_contexto/train.jsonl \
    --valid dados/athena_contexto/valid.jsonl \
    --v2 dados/athena_contexto/extra/train_extra_v2.jsonl \
    --novo dados/athena_contexto/v3 \
    --report dados/athena_contexto/v3/relatorio_validacao.json
"""
import argparse
import glob
import hashlib
import json
import os
import statistics
import sys
import unicodedata
from collections import Counter

WD = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, WD)
from tokenizer_bpe import Tokenizer


def norm(text):
    return " ".join(unicodedata.normalize("NFKC", text).split()).lower()


def h(text):
    return hashlib.sha256(norm(text).encode("utf-8")).hexdigest()


def conv(obj):
    if "messages" in obj:
        return "\n".join(str(m.get("content", "")) for m in obj["messages"])
    return " ".join(str(obj.get(k, "")) for k in ("instruction", "input", "output"))


def supervised(obj):
    msgs = obj["messages"]
    flag = bool(obj.get("last_assistant_only", False))
    return [m["content"] for j, m in enumerate(msgs)
            if m["role"] == "assistant" and (not flag or j == len(msgs) - 1)]


def load_jsonl(path, errors, label):
    rows = []
    if not os.path.isfile(path):
        return rows
    with open(path, encoding="utf-8") as f:
        for i, line in enumerate(f, 1):
            line = line.strip()
            if not line:
                continue
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError as exc:
                errors.append({"arquivo": label, "linha": i, "erro": f"JSON invalido: {exc}"})
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", default="dados/athena_contexto/train.jsonl")
    ap.add_argument("--valid", default="dados/athena_contexto/valid.jsonl")
    ap.add_argument("--v2", default="dados/athena_contexto/extra/train_extra_v2.jsonl")
    ap.add_argument("--novo", default="dados/athena_contexto/v3")
    ap.add_argument("--report", default="dados/athena_contexto/v3/relatorio_validacao.json")
    ap.add_argument("--tokenizer", default="tokenizer.bin")
    args = ap.parse_args()

    errors = []
    base = load_jsonl(args.base, errors, "base")
    valid = load_jsonl(args.valid, errors, "valid")
    v2 = load_jsonl(args.v2, errors, "v2")

    base_h = {h(conv(o)) for o in base}
    valid_h = {h(conv(o)) for o in valid}
    v2_h = {h(conv(o)) for o in v2}
    base_a = {h(m["content"]) for o in base for m in o.get("messages", []) if m.get("role") == "assistant"}
    valid_a = {h(m["content"]) for o in valid for m in o.get("messages", []) if m.get("role") == "assistant"}

    tok = Tokenizer(args.tokenizer)
    files = sorted(glob.glob(os.path.join(args.novo, "*.jsonl")))
    seen = set()
    dup_base = dup_valid = dup_v2 = dup_interno = leak = 0
    schema_bad = no_sup = 0
    last_not_assistant = 0
    chars = []
    toks = []
    msg_counts = []
    lao = Counter()
    categorias = Counter()
    not_pt = []
    total = 0
    try:
        from langdetect import detect
        has_lang = True
    except Exception:
        has_lang = False

    for path in files:
        cat = os.path.basename(path).split("_")[0].split(".")[0]
        with open(path, encoding="utf-8") as f:
            for i, line in enumerate(f, 1):
                line = line.strip()
                if not line:
                    continue
                total += 1
                try:
                    o = json.loads(line)
                except json.JSONDecodeError as exc:
                    errors.append({"arquivo": os.path.basename(path), "linha": i, "erro": f"JSON invalido: {exc}"})
                    schema_bad += 1
                    continue
                msgs = o.get("messages")
                if not isinstance(msgs, list) or not msgs:
                    errors.append({"arquivo": os.path.basename(path), "linha": i, "erro": "sem messages"})
                    schema_bad += 1
                    continue
                if any(m.get("role") not in ("user", "assistant") or
                       not isinstance(m.get("content"), str) or not m["content"].strip() for m in msgs):
                    errors.append({"arquivo": os.path.basename(path), "linha": i, "erro": "papel/conteudo invalido"})
                    schema_bad += 1
                    continue
                if msgs[-1]["role"] != "assistant":
                    last_not_assistant += 1
                    errors.append({"arquivo": os.path.basename(path), "linha": i, "erro": "ultimo turno nao e assistant"})
                flag = bool(o.get("last_assistant_only", False))
                lao[flag] += 1
                sup = supervised(o)
                if not sup:
                    no_sup += 1
                    errors.append({"arquivo": os.path.basename(path), "linha": i, "erro": "sem turno supervisionado"})
                    continue
                hh = h(conv(o))
                if hh in base_h:
                    dup_base += 1
                if hh in valid_h:
                    dup_valid += 1
                if hh in v2_h:
                    dup_v2 += 1
                if hh in seen:
                    dup_interno += 1
                seen.add(hh)
                if any(h(m["content"]) in valid_a for m in msgs if m["role"] == "assistant"):
                    leak += 1
                text = "\n".join(sup)
                chars.append(len(o["messages"][-1]["content"]))
                try:
                    toks.append(len(tok.encode(text, add_bos=True, add_eos=True)))
                except Exception:
                    pass
                msg_counts.append(len(msgs))
                categorias[cat] += 1
                if has_lang and len(conv(o)) > 40:
                    try:
                        if detect(conv(o)) != "pt":
                            not_pt.append(f"{os.path.basename(path)}:{i}")
                    except Exception:
                        pass

    def pct(xs, p):
        if not xs:
            return None
        xs = sorted(xs)
        return xs[min(len(xs) - 1, int(len(xs) * p))]

    report = {
        "total": total,
        "arquivos": len(files),
        "por_categoria": dict(categorias),
        "last_assistant_only": {"true": lao[True], "omitido": lao[False]},
        "erros": errors[:200],
        "contagem_erros": len(errors),
        "schema_invalido": schema_bad,
        "sem_turno_supervisionado": no_sup,
        "ultimo_turno_nao_assistant": last_not_assistant,
        "duplicatas": {"com_base": dup_base, "com_valid": dup_valid, "com_v2": dup_v2, "internas": dup_interno},
        "vazamento_valid": leak,
        "idioma_nao_pt": {"contagem": len(not_pt), "amostra": not_pt[:20]},
        "resposta_final_chars": {"min": min(chars) if chars else None, "p10": pct(chars, 0.10),
                                 "mediana": statistics.median(chars) if chars else None,
                                 "p90": pct(chars, 0.90), "max": max(chars) if chars else None},
        "tokens_supervisionados": {"total": sum(toks), "media": statistics.mean(toks) if toks else None,
                                   "mediana": statistics.median(toks) if toks else None, "max": max(toks) if toks else None},
        "mensagens": {"media": statistics.mean(msg_counts) if msg_counts else None,
                      "max": max(msg_counts) if msg_counts else None,
                      "com_4_ou_mais": sum(1 for x in msg_counts if x >= 4)},
    }
    os.makedirs(os.path.dirname(os.path.abspath(args.report)) or ".", exist_ok=True)
    with open(args.report + ".tmp", "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2, ensure_ascii=False)
    os.replace(args.report + ".tmp", args.report)
    print(json.dumps(report, indent=2, ensure_ascii=False))

    critico = (len(errors) or schema_bad or no_sup or last_not_assistant or dup_base or
               dup_valid or dup_v2 or dup_interno or leak)
    if critico:
        print("\nREPROVADO: corrija os erros/duplicatas/vazamentos antes de seguir.", file=sys.stderr)
        sys.exit(1)
    print("\nAPROVADO.", file=sys.stderr)


if __name__ == "__main__":
    main()
