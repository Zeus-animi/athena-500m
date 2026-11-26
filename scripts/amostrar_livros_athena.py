#!/usr/bin/env python3
"""Seleciona trechos diversos do corpus de livros para o piloto na GPU."""
import argparse
from collections import Counter
import json
from pathlib import Path
import random


def choose(path, count, limit_per_book, rng):
    if not count:
        return []
    found = {}
    by_book = Counter()
    with path.open("rb") as file:
        size = path.stat().st_size
        if size == 0:
            return []
        for trial in range(max(500, count * 25)):
            if len(found) >= count:
                break
            offset = rng.randrange(size)
            file.seek(offset)
            if offset:
                file.readline()
            pos = file.tell()
            if pos in found:
                continue
            line = file.readline()
            if not line:
                continue
            row = json.loads(line)
            book = row["book_id"]
            if by_book[book] >= limit_per_book or not row.get("text"):
                continue
            found[pos] = row
            by_book[book] += 1

        if len(found) < count:
            file.seek(0)
            while len(found) < count:
                pos = file.tell()
                line = file.readline()
                if not line:
                    break
                if pos in found:
                    continue
                row = json.loads(line)
                book = row["book_id"]
                if by_book[book] < limit_per_book and row.get("text"):
                    found[pos] = row
                    by_book[book] += 1
    rows = list(found.values())
    rng.shuffle(rows)
    print(f"{path.name}: {len(rows):,} trechos de {len(by_book):,} livros", flush=True)
    return rows


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("books", type=Path)
    ap.add_argument("sft", type=Path)
    ap.add_argument("out", type=Path)
    ap.add_argument("--train", type=int, default=10000)
    ap.add_argument("--valid", type=int, default=128)
    ap.add_argument("--replay", type=int, default=500)
    ap.add_argument("--max-per-book", type=int, default=24)
    args = ap.parse_args()
    if min(args.train, args.valid, args.max_per_book) < 1 or args.replay < 0:
        ap.error("contagens positivas e replay >= 0")
    rng = random.Random(1337)
    if args.out.exists():
        ap.error("Use um diretório de saída novo")
    train = choose(args.books / "train.jsonl", args.train, args.max_per_book, rng)
    valid = choose(args.books / "valid.jsonl", args.valid, args.max_per_book, rng)
    if not train or not valid:
        ap.error("É preciso ter livros de treino e validação")
    if {item["book_id"] for item in train} & {item["book_id"] for item in valid}:
        ap.error("O mesmo livro aparece nas duas partições")
    if args.replay:
        with args.sft.open(encoding="utf-8") as file:
            replay = [json.loads(line) for line in file]
        train.extend(rng.sample(replay, min(args.replay, len(replay))))
        rng.shuffle(train)
    for split, rows in (("train", train), ("valid", valid)):
        folder = args.out / split
        folder.mkdir(parents=True, exist_ok=False)
        with (folder / "dados.jsonl").open("w", encoding="utf-8") as file:
            for row in rows:
                file.write(json.dumps(row, ensure_ascii=False) + "\n")


if __name__ == "__main__":
    main()
