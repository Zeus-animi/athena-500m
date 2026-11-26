#!/usr/bin/env python3
"""Exporta um checkpoint .pt (modelo + otimizador) para o formato llama2c fp32."""
import argparse
import os
import sys

import torch

WD = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, WD)

from model import ModelArgs, Transformer
from llama2c_io import export_model


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    ck = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    cfg = ck["cfg"]
    margs = ModelArgs(dim=cfg["dim"], n_layers=cfg["n_layers"], n_heads=cfg["n_heads"],
                      n_kv_heads=cfg["n_kv_heads"], vocab_size=cfg["vocab_size"],
                      hidden_dim=cfg["hidden_dim"], multiple_of=32,
                      max_seq_len=cfg["seq_len"], dropout=0.0)
    model = Transformer(margs)
    model.load_state_dict(ck["model"])
    model.eval()
    os.makedirs(os.path.dirname(os.path.abspath(args.out)) or ".", exist_ok=True)
    export_model(model, args.out + ".tmp", cfg)
    os.replace(args.out + ".tmp", args.out)
    print("ok", args.out, cfg, "step", ck.get("step"), flush=True)


if __name__ == "__main__":
    main()
