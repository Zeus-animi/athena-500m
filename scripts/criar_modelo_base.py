#!/usr/bin/env python3
"""Cria um modelo base aleatório no formato llama2.c.

Serve para testar o pipeline de treino de ponta a ponta sem depender de um
checkpoint externo. O modelo resultante não fala nada: é só uma inicialização.

Exemplo pequeno (smoke test em CPU):
  python3 scripts/criar_modelo_base.py \
    --dim 128 --hidden-dim 352 --layers 2 --heads 4 --kv-heads 4 \
    --vocab-size 32000 --seq-len 64 --out /tmp/base-smoke.bin
"""

import argparse
import sys
from pathlib import Path

import torch

WD = Path(__file__).resolve().parent
sys.path.insert(0, str(WD))

from llama2c_io import export_model  # noqa: E402
from model import ModelArgs, Transformer  # noqa: E402


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--dim", type=int, default=1024)
    ap.add_argument("--hidden-dim", type=int, default=2752)
    ap.add_argument("--layers", type=int, default=16)
    ap.add_argument("--heads", type=int, default=16)
    ap.add_argument("--kv-heads", type=int, default=16)
    ap.add_argument("--vocab-size", type=int, default=32000)
    ap.add_argument("--seq-len", type=int, default=256)
    ap.add_argument("--seed", type=int, default=1337)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    if min(args.dim, args.hidden_dim, args.layers, args.heads, args.kv_heads,
           args.vocab_size, args.seq_len) <= 0:
        ap.error("todos os tamanhos devem ser positivos")
    if args.dim % args.heads or args.heads % args.kv_heads:
        ap.error("dim deve ser divisível por heads e heads por kv-heads")
    if (args.dim // args.heads) % 2:
        ap.error("head_size deve ser par (RoPE)")

    torch.manual_seed(args.seed)
    margs = ModelArgs(
        dim=args.dim, hidden_dim=args.hidden_dim, n_layers=args.layers,
        n_heads=args.heads, n_kv_heads=args.kv_heads,
        vocab_size=args.vocab_size, multiple_of=32,
        max_seq_len=args.seq_len, dropout=0.0,
    )
    model = Transformer(margs)
    cfg = dict(
        dim=args.dim, hidden_dim=args.hidden_dim, n_layers=args.layers,
        n_heads=args.heads, n_kv_heads=args.kv_heads,
        vocab_size=args.vocab_size, seq_len=args.seq_len,
    )
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    export_model(model, out, cfg)
    total = sum(p.numel() for p in model.parameters())
    print(f"Modelo base criado: {out} | {total:,} parâmetros | "
          f"{args.layers} blocos | janela {args.seq_len}")


if __name__ == "__main__":
    main()
