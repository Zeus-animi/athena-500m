#!/usr/bin/env python3
"""Monta train_integral.jsonl = train.jsonl + suplemento DjVu elegível.

Regras do plano:
- inclui o suplemento cujo livro não está na validação;
- deduplica sobreposição com o treino e com a validação (texto normalizado);
- não remove nenhuma linha do train.jsonl original.
"""
import argparse
import hashlib
import json
import os
import time


def norm(text):
    return " ".join(text.split()).lower()


def text_hash(text):
    return hashlib.sha256(norm(text).encode("utf-8")).hexdigest()


def file_digest(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--train", required=True)
    ap.add_argument("--valid", required=True)
    ap.add_argument("--suplemento", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--report", required=True)
    args = ap.parse_args()

    t0 = time.time()
    valid_books = set()
    valid_hashes = set()
    n_valid = 0
    with open(args.valid, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            d = json.loads(line)
            n_valid += 1
            valid_books.add(d.get("book_id"))
            if d.get("text"):
                valid_hashes.add(text_hash(d["text"]))

    sup = []
    with open(args.suplemento, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                sup.append((line, json.loads(line)))
    sup_hashes = {text_hash(d.get("text", "")) for _, d in sup if d.get("text", "").strip()}

    n_train = 0
    dup_train = set()
    with open(args.out, "w", encoding="utf-8") as w, open(args.train, encoding="utf-8") as f:
        for line in f:
            w.write(line)
            n_train += 1
            d = json.loads(line)
            hh = text_hash(d.get("text", ""))
            if hh in sup_hashes:
                dup_train.add(hh)

    reasons = {"sem_texto": 0, "idioma": 0, "livro_na_validacao": 0,
               "texto_na_validacao": 0, "duplicado_no_treino": 0}
    written = 0
    with open(args.out, "a", encoding="utf-8") as w:
        for line, d in sup:
            text = d.get("text", "")
            hh = text_hash(text)
            if not text.strip():
                reasons["sem_texto"] += 1
            elif d.get("language") not in (None, "pt"):
                reasons["idioma"] += 1
            elif d.get("book_id") in valid_books:
                reasons["livro_na_validacao"] += 1
            elif hh in valid_hashes:
                reasons["texto_na_validacao"] += 1
            elif hh in dup_train:
                reasons["duplicado_no_treino"] += 1
            else:
                w.write(line + "\n")
                written += 1

    report = {
        "train_original": n_train,
        "valid": n_valid,
        "suplemento": len(sup),
        "suplemento_escrito": written,
        "motivos_descarte": reasons,
        "total": n_train + written,
        "out": os.path.abspath(args.out),
        "out_bytes": os.path.getsize(args.out),
        "out_sha256": file_digest(args.out),
        "segundos": round(time.time() - t0, 1),
    }
    with open(args.report + ".tmp", "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2, ensure_ascii=False)
    os.replace(args.report + ".tmp", args.report)
    print(json.dumps(report, indent=2, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
