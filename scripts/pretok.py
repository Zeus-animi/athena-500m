#!/usr/bin/env python3
"""Pre-tokeniza treino.jsonl em memmaps (x.dat, y.dat) com multiprocessamento."""
import argparse
import os
import json
import time
import hashlib
import math
import numpy as np
from multiprocessing import Pool
from tokenizer_bpe import Tokenizer

L = 256
TOK = "tokenizer.bin"

_tok = None


def _init(tokenizer, seq_len):
    global _tok, L
    _tok = Tokenizer(tokenizer)
    L = seq_len


def encode_text(item, tok, max_len):
    """Aprende previsão causal em toda a prosa, com contexto entre janelas."""
    text = item["text"].strip()
    if not text:
        return
    tokens = tok.encode(text, add_bos=True, add_eos=True)
    overlap = min(128, max_len // 8)
    targets_per_window = max_len - overlap
    windows = math.ceil((len(tokens) - 1) / targets_per_window)
    stride = math.ceil((len(tokens) - 1) / windows)
    for offset in range(0, len(tokens) - 1, stride):
        start = max(0, offset - overlap)
        stop = min(len(tokens) - 1, offset + stride)
        x = tokens[start:stop]
        y = [-1] * (offset - start) + tokens[offset + 1:stop + 1]
        padding = max_len - len(x)
        yield x + [0] * padding, y + [-1] * padding


def encode_sft(item, tok, max_len):
    msgs = item.get("messages")
    if not msgs:
        instr = item["instruction"] + (("\n" + item["input"]) if item.get("input") else "") + "\n"
        msgs = [{"role": "user", "content": instr}, {"role": "assistant", "content": item["output"]}]
    turns = [(m["role"], (m.get("content") or "").strip()) for m in msgs]
    turns = [(role, content) for role, content in turns if content]
    ids, labels = [], []
    for i, (role, content) in enumerate(turns):
        bos = not ids
        tokens = tok.encode(content, add_bos=bos, add_eos=True)
        ids.extend(tokens)
        supervise = role == "assistant" and (not item.get("last_assistant_only") or i == len(turns) - 1)
        labels.extend(([-1] + tokens[1:] if bos else tokens) if supervise else [-1] * len(tokens))
    x = ids[:-1][:max_len]
    y = labels[1:][:max_len]
    if not any(label != -1 for label in y):
        return None
    x += [0] * (max_len - len(x))
    y += [-1] * (max_len - len(y))
    return x, y


def _enc(item):
    pair = encode_sft(item, _tok, L)
    if pair is None:
        return None
    x, y = pair
    return np.asarray(x, dtype=np.int16), np.asarray(y, dtype=np.int16)


def work(line):
    d = json.loads(line)
    if "text" in d and not d.get("messages") and "instruction" not in d:
        return [(np.asarray(x, dtype=np.int16), np.asarray(y, dtype=np.int16))
                for x, y in encode_text(d, _tok, L)]
    pair = _enc(d)
    return [pair] if pair is not None else []


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data", nargs="?", default="treino.jsonl")
    parser.add_argument("workers", nargs="?", type=int, default=24)
    parser.add_argument("--seq_len", type=int, default=L)
    parser.add_argument("--tokenizer", default=TOK)
    args = parser.parse_args()
    data, nw = args.data, args.workers
    if nw <= 0 or args.seq_len <= 0:
        parser.error("workers e seq_len devem ser positivos")
    out_dir = os.path.dirname(os.path.abspath(data))
    meta_path = os.path.join(out_dir, "tokens.meta.json")
    if os.path.exists(meta_path):
        os.unlink(meta_path)  # Invalidate cache before writing either file.
    def digest(path):
        h = hashlib.sha256()
        with open(path, "rb") as f:
            for chunk in iter(lambda: f.read(1024 * 1024), b""):
                h.update(chunk)
        return h.hexdigest()
    data_hash, tok_hash = digest(data), digest(args.tokenizer)
    t0 = time.time()
    n = skipped = documents = labels = 0
    with open(data, "rb") as lines, open(os.path.join(out_dir, "x.dat.tmp"), "wb") as xf, open(os.path.join(out_dir, "y.dat.tmp"), "wb") as yf:
        def write_rows(results):
            nonlocal n, skipped, documents, labels
            for pairs in results:
                documents += 1
                if not pairs:
                    skipped += 1
                    continue
                for x, y in pairs:
                    xf.write(x.tobytes())
                    yf.write(y.tobytes())
                    n += 1
                    labels += int(np.count_nonzero(y != -1))

        if nw == 1:
            _init(args.tokenizer, args.seq_len)
            write_rows(map(work, lines))
        else:
            with Pool(nw, initializer=_init, initargs=(args.tokenizer, args.seq_len)) as pool:
                write_rows(pool.imap(work, lines, chunksize=16))
    if n == 0:
        raise ValueError("Nenhum exemplo com alvo supervisionado")
    for name in ("x.dat", "y.dat"):
        os.replace(os.path.join(out_dir, name + ".tmp"), os.path.join(out_dir, name))
    meta = dict(format_version=3, seq_len=args.seq_len, examples=n, skipped=skipped,
                documents=documents, positions=n * args.seq_len, supervised_tokens=labels,
                data_sha256=data_hash, tokenizer_sha256=tok_hash)
    with open(meta_path + ".tmp", "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2)
    os.replace(meta_path + ".tmp", meta_path)
    print(f"ok: {n} exemplos; {documents} documentos; {skipped} sem alvos descartados; "
          f"{labels} tokens uteis; {time.time()-t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
