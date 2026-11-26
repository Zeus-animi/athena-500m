#!/usr/bin/env python3
"""Gera amostras de um checkpoint fp32 (llama2c) para inspeção qualitativa."""
import argparse
import os
import sys

import torch

WD = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, WD)

from model import ModelArgs, Transformer
from llama2c_io import load_pretrained, model_config
from tokenizer_bpe import Tokenizer

PROMPTS = [
    "Quem é você?",
    "Você: Oi, Athena! Tudo bem?\nAthena:",
    "Era uma vez, numa cidade pequena do interior, uma menina que",
    "Explique em poucas palavras o que é fotossíntese.",
    "Escreva a primeira frase de um conto sobre uma biblioteca abandonada.",
]


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--model", required=True)
    ap.add_argument("--tokenizer", default=os.path.join(WD, "..", "tokenizer.bin"))
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--threads", type=int, default=20)
    ap.add_argument("--tokens", type=int, default=60)
    ap.add_argument("--temperature", type=float, default=0.8)
    ap.add_argument("--top_k", type=int, default=40)
    ap.add_argument("--seed", type=int, default=1337)
    args = ap.parse_args()

    torch.set_num_threads(args.threads)
    torch.manual_seed(args.seed)
    cfg = model_config(args.model)
    print("cfg:", cfg, flush=True)
    margs = ModelArgs(dim=cfg["dim"], n_layers=cfg["n_layers"], n_heads=cfg["n_heads"],
                      n_kv_heads=cfg["n_kv_heads"], vocab_size=cfg["vocab_size"],
                      hidden_dim=cfg["hidden_dim"], multiple_of=32,
                      max_seq_len=cfg["seq_len"], dropout=0.0)
    model = Transformer(margs)
    print("carregando", args.model, flush=True)
    load_pretrained(model, args.model)
    model.to(args.device).eval()
    tok = Tokenizer(args.tokenizer, cfg["vocab_size"])

    for i, prompt in enumerate(PROMPTS, 1):
        ids = torch.tensor([tok.encode(prompt, add_bos=True, add_eos=False)],
                           dtype=torch.long, device=args.device)
        out = model.generate(ids, args.tokens, temperature=args.temperature, top_k=args.top_k)
        text = tok.decode(out[0].tolist())
        print(f"\n=== {i} ===\nPROMPT: {prompt}\nSAIDA: {text}\n", flush=True)


if __name__ == "__main__":
    main()
