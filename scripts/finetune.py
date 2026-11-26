#!/usr/bin/env python3
"""
Fine-tuning SFT do modelo PT-BR 250M (formato llama2.c).

Carrega o modelo PRE-TREINADO (final_model.bin), treina em dataset de
instrucoes, salva checkpoint completo e exporta para formato llama2.c.

Uso:
    python finetune.py --data dataset/dataset_combinado.jsonl --epochs 2
"""
import os
import sys
import json
import time
import math
import glob
import random
import hashlib
from contextlib import nullcontext
from copy import deepcopy
import numpy as np
import torch
from torch.nn import ModuleList
from torch.utils.data import Dataset, DataLoader, Subset, default_collate
from torch.utils.data.sampler import Sampler

WD = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, WD)

from model import ModelArgs, Transformer
from tokenizer_bpe import Tokenizer
from pretok import encode_sft
from llama2c_io import load_pretrained, export_model, model_config

CFG = dict(dim=1024, hidden_dim=2752, n_layers=16, n_heads=16,
           n_kv_heads=16, vocab_size=32000, seq_len=256)


def expand_depth(model, depth):
    """Insere cópias de blocos com os dois ramos residuais inicialmente nulos."""
    original = model.layers
    if depth < len(original):
        raise ValueError("A profundidade alvo não pode ser menor que a original")
    if depth == len(original):
        return
    layers = ModuleList()
    extra = depth - len(original)
    for index, layer in enumerate(original):
        layers.append(layer)
        copies = (index + 1) * extra // len(original) - index * extra // len(original)
        for _ in range(copies):
            clone = deepcopy(layer)
            with torch.no_grad():
                clone.attention.wo.weight.zero_()
                clone.feed_forward.w2.weight.zero_()
            layers.append(clone)
    for index, layer in enumerate(layers):
        layer.layer_id = index
    model.layers = layers
    model.n_layers = model.params.n_layers = depth


def crop_batch(batch):
    ids, targets = default_collate(batch)
    positions = torch.where(targets.ne(-1).any(dim=0))[0]
    if len(positions) == 0:
        raise ValueError("Batch sem tokens supervisionados")
    width = min(ids.shape[1], ((int(positions[-1]) + 8) // 8) * 8)
    return ids[:, :width].contiguous(), targets[:, :width].contiguous()


def evaluate(model, loader, device, amp_dtype):
    was_training = model.training
    model.eval()
    total_loss = 0.0
    tokens = 0
    with torch.no_grad():
        for ids, lab in loader:
            count = int(lab.ne(-1).sum())
            if not count:
                continue
            ctx = torch.autocast(torch.device(device).type, dtype=amp_dtype) if amp_dtype != torch.float32 else nullcontext()
            with ctx:
                model(ids.to(device), targets=lab.to(device), loss_only=True)
            total_loss += float(model.last_loss) * count
            tokens += count
    model.train(was_training)
    if not tokens:
        raise ValueError("Validação sem tokens supervisionados")
    return total_loss / tokens


class SFTDataset(Dataset):
    def __init__(self, path, tok, max_len=256, max_examples=None):
        self.path = path
        self.tok = tok
        self.max_len = max_len
        self.offsets = []
        with open(path, "rb") as f:
            off = 0
            for i in range(max_examples or 10**9):
                line = f.readline()
                if not line:
                    break
                self.offsets.append(off)
                off += len(line)
        print(f"Dataset: {len(self.offsets)} exemplos (lazy)", flush=True)

    def __len__(self):
        return len(self.offsets)

    def __getitem__(self, idx):
        with open(self.path, "rb") as f:
            f.seek(self.offsets[idx])
            line = f.readline().decode("utf-8")
        pair = encode_sft(json.loads(line), self.tok, self.max_len)
        if pair is None:
            pair = [0] * self.max_len, [-1] * self.max_len
        x, y = pair
        return torch.tensor(x, dtype=torch.long), torch.tensor(y, dtype=torch.long)


class MemmapDataset(Dataset):
    """Le x.dat/y.dat (int16) pre-tokenizados — sem tokenizar no treino."""
    def __init__(self, xpath, ypath, seq_len=256, max_examples=None):
        size = os.path.getsize(xpath)
        if size == 0 or size % (2 * seq_len) or os.path.getsize(ypath) != size:
            raise ValueError("Memmaps vazios, incompletos ou com tamanhos diferentes")
        n = size // (2 * seq_len)
        if max_examples is not None:
            n = min(n, max_examples)
        self.x = np.memmap(xpath, dtype=np.int16, mode="r", shape=(n, seq_len))
        self.y = np.memmap(ypath, dtype=np.int16, mode="r", shape=(n, seq_len))
        print(f"Dataset pre-tokenizado: {n} exemplos", flush=True)

    def __len__(self):
        return self.x.shape[0]

    def __getitem__(self, i):
        return (torch.from_numpy(self.x[i].astype(np.int64)),
                torch.from_numpy(self.y[i].astype(np.int64)))


class PermSampler(Sampler):
    """Ordem determinística e retomável: permutação fixa por época."""
    def __init__(self, perm, start=0):
        self.perm = perm
        self.start = start

    def __iter__(self):
        return iter(self.perm[self.start:])

    def __len__(self):
        return len(self.perm) - self.start


def file_digest(path):
    h = hashlib.sha256()
    with open(path, "rb") as file:
        for chunk in iter(lambda: file.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def load_dataset(data, tokenizer, cfg, max_examples=None, data_hash=None, tok_hash=None):
    parent = os.path.dirname(os.path.abspath(data))
    xpath, ypath, manifest = (os.path.join(parent, name) for name in ("x.dat", "y.dat", "tokens.meta.json"))
    data_hash = data_hash or file_digest(data)
    tok_hash = tok_hash or file_digest(tokenizer)
    if all(os.path.isfile(path) for path in (xpath, ypath, manifest)):
        with open(manifest, encoding="utf-8") as file:
            meta = json.load(file)
        if (meta.get("format_version") in (2, 3) and meta.get("seq_len") == cfg["seq_len"]
                and meta.get("data_sha256") == data_hash
                and meta.get("tokenizer_sha256") == tok_hash):
            return MemmapDataset(xpath, ypath, cfg["seq_len"], max_examples)
    with open(data, encoding="utf-8") as file:
        first = next((json.loads(line) for line in file if line.strip()), {})
    if "text" in first and not first.get("messages") and "instruction" not in first:
        raise ValueError("Dados de pré-treino precisam passar por pretok.py antes do treino")
    return SFTDataset(data, Tokenizer(tokenizer, cfg["vocab_size"]), cfg["seq_len"], max_examples)


def save_checkpoint(model, opt, path, state, cfg, args, data_hash, tok_hash, keep=3):
    """Salva pesos, AdamW, agenda, passo, RNG e posição do próximo lote."""
    temp = path + ".tmp"
    numpy_rng = np.random.get_state()
    # Store primitive types so the checkpoint can also be read with weights_only.
    portable_numpy_rng = (numpy_rng[0], numpy_rng[1].tolist(), *numpy_rng[2:])
    payload = {
        "format_version": 2,
        "model": model.state_dict(),
        "optimizer": opt.state_dict(),
        "step": int(state["gstep"]),
        "epoch": int(state["epoch"]),
        "next_i": int(state["next_i"]),
        "windows_seen": int(state["windows_seen"]),
        "positions_seen": int(state["positions_seen"]),
        "supervised_seen": int(state["supervised_seen"]),
        "total_steps": int(state["total_steps"]),
        "cfg": cfg,
        "hparams": {k: getattr(args, k) for k in
                    ("lr", "weight_decay", "batch_size", "grad_accum", "epochs",
                     "seq_len", "layers", "max_steps", "seed")},
        "data_sha256": data_hash,
        "tokenizer_sha256": tok_hash,
        "rng": {
            "torch": torch.get_rng_state(),
            "cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else [],
            "numpy": portable_numpy_rng,
            "python": random.getstate(),
        },
    }
    torch.save(payload, temp)
    os.replace(temp, path)
    pointer = os.path.join(os.path.dirname(path), "latest.json")
    tmp = pointer + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump({"path": os.path.basename(path), "step": int(state["gstep"])}, f)
    os.replace(tmp, pointer)
    files = sorted(glob.glob(os.path.join(os.path.dirname(path), "ckpt_step*.pt")),
                   key=lambda p: os.path.getmtime(p))
    for old in files[:-max(1, keep)]:
        try:
            os.unlink(old)
        except OSError:
            pass


def latest_checkpoint(out_dir):
    pointer = os.path.join(out_dir, "latest.json")
    if os.path.isfile(pointer):
        try:
            with open(pointer, encoding="utf-8") as f:
                name = json.load(f)["path"]
            path = os.path.join(out_dir, name)
            if os.path.isfile(path):
                return path
        except (ValueError, KeyError, OSError):
            pass
    files = glob.glob(os.path.join(out_dir, "ckpt_step*.pt")) + glob.glob(os.path.join(out_dir, "ckpt_epoch*.pt"))
    if not files:
        return None
    return max(files, key=os.path.getmtime)


def main():
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=os.path.join(WD, "final_model_sft.bin"),
                    help="modelo de partida (SFT atual p/ adicao; base em backup/ p/ do zero)")
    ap.add_argument("--data", default=os.path.join(os.path.dirname(WD), "dados", "sft", "train.jsonl"))
    ap.add_argument("--tokenizer", default=os.path.join(WD, "tokenizer.bin"))
    ap.add_argument("--out_dir", default=os.path.join(WD, "out_sft"))
    ap.add_argument("--epochs", type=int, default=2)
    ap.add_argument("--batch_size", type=int, default=128)
    ap.add_argument("--grad_accum", type=int, default=1)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--weight_decay", type=float, default=0.01)
    ap.add_argument("--max_examples", type=int, default=None)
    ap.add_argument("--device", default="auto")
    ap.add_argument("--dtype", default="bfloat16", choices=["float32", "bfloat16"])
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--save_every", type=int, default=2000, help="salvar a cada N steps")
    ap.add_argument("--save_keep", type=int, default=3, help="quantos checkpoints ckpt_step manter")
    ap.add_argument("--seq_len", type=int, help="janela alvo; padrão: janela do modelo de partida")
    ap.add_argument("--layers", type=int, help="profundidade alvo; padrão: blocos do modelo de partida")
    ap.add_argument("--val_data", action="append", default=[],
                    help="[chave=]JSONL reservado para avaliação; repetível")
    ap.add_argument("--max_steps", type=int, help="limite de atualizações (parada explícita)")
    ap.add_argument("--resume", nargs="?", const="auto",
                    help="caminho do checkpoint ou 'auto' para o mais recente do out_dir")
    ap.add_argument("--seed", type=int, default=1337, help="semente da permutação por época")
    ap.add_argument("--log_every", type=int, default=20)
    ap.add_argument("--fp32_weights", action="store_true", help="mantém pesos e AdamW em FP32 com autocast BF16")
    ap.add_argument("--crop_padding", action="store_true", help="remove padding à direita em cada minibatch")
    args = ap.parse_args()
    if min(args.epochs, args.batch_size, args.grad_accum) <= 0 or args.workers < 0:
        ap.error("epochs, batch_size e grad_accum devem ser positivos; workers >= 0")
    if args.max_examples is not None and args.max_examples <= 0:
        ap.error("max_examples deve ser positivo")
    if args.save_every is not None and args.save_every < 0:
        ap.error("save_every deve ser >= 0")
    if args.save_keep < 1:
        ap.error("save_keep deve ser >= 1")

    if args.seq_len is not None and args.seq_len < 8:
        ap.error("seq_len deve ser >= 8")
    if args.max_steps is not None and args.max_steps < 1:
        ap.error("max_steps deve ser positivo")
    cfg = model_config(args.model)
    source_layers = cfg["n_layers"]
    depth = source_layers if args.layers is None else args.layers
    if depth < source_layers:
        ap.error("layers deve ser maior ou igual ao número de blocos do checkpoint")
    if args.seq_len is not None:
        cfg["seq_len"] = args.seq_len

    device = torch.device(("cuda" if torch.cuda.is_available() else "cpu") if args.device == "auto" else args.device)
    device_type = device.type
    ptdtype = torch.bfloat16 if args.dtype == "bfloat16" and device_type == "cuda" else torch.float32
    if device_type == "cuda" and not torch.cuda.is_available():
        ap.error("CUDA indisponível")
    if device_type == "cuda":
        torch.cuda.set_device(device.index if device.index is not None else 0)
        if ptdtype == torch.bfloat16 and not torch.cuda.is_bf16_supported():
            ap.error("A GPU não suporta BF16")
    print(f"Device: {device} | dtype efetivo: {ptdtype}", flush=True)
    if device_type == "cuda":
        print(f"GPU: {torch.cuda.get_device_name(device)} | VRAM: {torch.cuda.get_device_properties(device).total_memory/1e9:.1f} GB", flush=True)
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        torch.backends.cudnn.benchmark = True

    torch.manual_seed(args.seed)

    # Modelo + pesos pre-treinados
    margs = ModelArgs(dim=cfg["dim"], n_layers=source_layers, n_heads=cfg["n_heads"],
                      n_kv_heads=cfg["n_kv_heads"], vocab_size=cfg["vocab_size"],
                      hidden_dim=cfg["hidden_dim"], multiple_of=32, max_seq_len=cfg["seq_len"], dropout=0.0)
    model = Transformer(margs)
    print(f"Carregando pre-treinado: {args.model}", flush=True)
    load_pretrained(model, args.model)
    expand_depth(model, depth)
    cfg["n_layers"] = depth
    model.to(device=device, dtype=torch.float32 if args.fp32_weights else ptdtype)

    # Sanity check: pesos carregados de verdade?
    sample_w = model.layers[0].attention.wq.weight.detach().float()
    print(f"  wq[0] std={sample_w.std().item():.6f} (pre-treinado, nao aleatorio)", flush=True)

    total = sum(p.numel() for p in model.parameters())
    print(f"Parâmetros treináveis: {total:,} | {depth} blocos | janela de {cfg['seq_len']} tokens", flush=True)

    data_hash = file_digest(args.data)
    tok_hash = file_digest(args.tokenizer)
    ds = load_dataset(args.data, args.tokenizer, cfg, args.max_examples, data_hash, tok_hash)
    if len(ds) == 0:
        raise ValueError("Dataset vazio")
    nw = args.workers if device_type == "cuda" else 0
    val_loaders = {}
    for spec in args.val_data:
        if "=" in spec:
            key, path = spec.split("=", 1)
        else:
            key, path = "val", spec
        val = load_dataset(path, args.tokenizer, cfg, None, file_digest(path), tok_hash)
        if not len(val):
            ap.error(f"val_data vazio: {path}")
        if isinstance(val, SFTDataset):
            groups = {"geral": [], "memória": []}
            with open(path, encoding="utf-8") as rows:
                for idx, line in enumerate(rows):
                    group = "memória" if json.loads(line).get("last_assistant_only") else "geral"
                    groups[group].append(idx)
            for gkey, ids in groups.items():
                if ids:
                    val_loaders[f"{key}:{gkey}"] = DataLoader(
                        Subset(val, ids), batch_size=args.batch_size,
                        collate_fn=crop_batch if args.crop_padding else None)
        else:
            val_loaders[key] = DataLoader(
                val, batch_size=args.batch_size,
                collate_fn=crop_batch if args.crop_padding else None)

    # Otimizador (fused = mais rapido na GPU)
    try:
        opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay,
                                betas=(0.9, 0.95), fused=(device_type == "cuda"))
    except TypeError:
        opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay,
                                betas=(0.9, 0.95))
    # Cosine schedule
    steps_per_epoch = max(1, math.ceil(len(ds) / args.batch_size / args.grad_accum))
    n_batches = max(1, math.ceil(len(ds) / args.batch_size))
    total_steps = steps_per_epoch * args.epochs
    warmup = min(100, max(1, total_steps // 20))

    def lr_at(step):
        if step < warmup:
            return args.lr * (step + 1) / warmup
        prog = (step - warmup) / max(1, total_steps - warmup)
        return args.lr * 0.5 * (1 + math.cos(math.pi * min(1.0, prog)))

    os.makedirs(args.out_dir, exist_ok=True)
    model.train()

    gstep = 0
    start_epoch = 0
    next_i = 0
    windows_seen = positions_seen = supervised_seen = 0
    resume_path = None
    if args.resume:
        resume_path = latest_checkpoint(args.out_dir) if args.resume == "auto" else args.resume
    if resume_path:
        print(f"Retomando de {resume_path}", flush=True)
        ck = torch.load(resume_path, map_location=device, weights_only=False)
        if ck.get("data_sha256") != data_hash or ck.get("tokenizer_sha256") != tok_hash:
            raise RuntimeError("Checkpoint não corresponde ao corpus/tokenizer atuais")
        if int(ck.get("total_steps", total_steps)) != total_steps:
            print(f"AVISO: total_steps do checkpoint={ck.get('total_steps')} != atual={total_steps}; usando o do checkpoint", flush=True)
            total_steps = int(ck["total_steps"])
        model.load_state_dict(ck["model"])
        opt.load_state_dict(ck["optimizer"])
        gstep = int(ck["step"])
        start_epoch = int(ck["epoch"])
        next_i = int(ck["next_i"])
        windows_seen = int(ck.get("windows_seen", 0))
        positions_seen = int(ck.get("positions_seen", 0))
        supervised_seen = int(ck.get("supervised_seen", 0))
        rng = ck.get("rng") or {}
        if rng.get("torch") is not None:
            torch.set_rng_state(rng["torch"])
        if rng.get("cuda"):
            torch.cuda.set_rng_state_all(rng["cuda"])
        if rng.get("numpy") is not None:
            algorithm, keys, *state = rng["numpy"]
            np.random.set_state((algorithm, np.asarray(keys, dtype=np.uint32), *state))
        if rng.get("python") is not None:
            random.setstate(rng["python"])
        print(f"  step {gstep}/{total_steps} | época {start_epoch+1} | lote {next_i} | janelas {windows_seen}", flush=True)
    elif val_loaders:
        for key, loader in val_loaders.items():
            print(f"Validação inicial {key} (loss por token): {evaluate(model, loader, device, ptdtype):.4f}", flush=True)

    state = dict(gstep=gstep, epoch=start_epoch, next_i=next_i,
                 windows_seen=windows_seen, positions_seen=positions_seen,
                 supervised_seen=supervised_seen, total_steps=total_steps)
    t0 = time.time()
    run_loss = 0.0
    nb = 0
    opt.zero_grad(set_to_none=True)

    for epoch in range(start_epoch, args.epochs):
        if next_i >= n_batches:
            next_i = 0
            state["next_i"] = 0
            state["epoch"] = epoch + 1
            continue
        perm = np.random.default_rng(args.seed + epoch).permutation(len(ds))
        start_i = next_i
        dl = DataLoader(ds, batch_size=args.batch_size, sampler=PermSampler(perm, start_i * args.batch_size),
                        num_workers=nw, persistent_workers=(nw > 0),
                        prefetch_factor=2 if nw > 0 else None,
                        pin_memory=(device_type == "cuda"), drop_last=False,
                        collate_fn=crop_batch if args.crop_padding else None)
        run_loss = 0.0
        nb = 0
        stop = False
        for local_i, (ids, lab) in enumerate(dl):
            i = start_i + local_i
            windows_seen += ids.size(0)
            positions_seen += ids.numel()
            supervised_seen += int(lab.ne(-1).sum())
            ids = ids.to(device, non_blocking=(device_type == "cuda"))
            lab = lab.to(device, non_blocking=(device_type == "cuda"))
            ctx = torch.autocast(device_type, dtype=ptdtype) if ptdtype != torch.float32 else nullcontext()
            with ctx:
                model(ids, targets=lab, loss_only=True)
                loss = model.last_loss
            if not torch.isfinite(loss):
                raise RuntimeError("Loss nao finita; treino interrompido antes de atualizar pesos")
            group_start = (local_i // args.grad_accum) * args.grad_accum
            group_size = min(args.grad_accum, len(dl) - group_start)
            (loss / group_size).backward()
            run_loss += loss.item()
            nb += 1

            if (local_i + 1) % args.grad_accum == 0 or (local_i + 1) == len(dl):
                for g in opt.param_groups:
                    g["lr"] = lr_at(gstep)
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step()
                opt.zero_grad(set_to_none=True)
                gstep += 1
                next_i = i + 1
                state.update(gstep=gstep, epoch=epoch, next_i=next_i,
                             windows_seen=windows_seen, positions_seen=positions_seen,
                             supervised_seen=supervised_seen, total_steps=total_steps)

                if gstep in (1, 10, total_steps) or gstep % args.log_every == 0:
                    el = time.time() - t0
                    print(f"  ep{epoch+1} step {gstep}/{total_steps} | loss {run_loss/max(1,nb):.4f} | "
                          f"{el:.0f}s | {positions_seen/max(el,1):.0f} pos/s | "
                          f"{supervised_seen/max(el,1):.0f} uteis/s | janelas {windows_seen}/{len(ds)*args.epochs}",
                          flush=True)
                    run_loss = 0.0
                    nb = 0

                if args.save_every and gstep % args.save_every == 0:
                    ck = os.path.join(args.out_dir, f"ckpt_step{gstep}.pt")
                    save_checkpoint(model, opt, ck, state, cfg, args, data_hash, tok_hash, args.save_keep)
                    print(f"  checkpoint: {ck}", flush=True)

                if args.max_steps is not None and gstep >= args.max_steps:
                    ck = os.path.join(args.out_dir, f"ckpt_step{gstep}.pt")
                    save_checkpoint(model, opt, ck, state, cfg, args, data_hash, tok_hash, args.save_keep)
                    print(f"  parada em max_steps={args.max_steps}: {ck}", flush=True)
                    stop = True
                    break

        if stop:
            break
        print(f"Época {epoch+1}: {local_i+1}/{len(dl)} lotes ({time.time()-t0:.0f}s)", flush=True)
        ck = os.path.join(args.out_dir, f"ckpt_epoch{epoch+1}.pt")
        state.update(epoch=epoch + 1, next_i=0)
        save_checkpoint(model, opt, ck, state, cfg, args, data_hash, tok_hash, args.save_keep)
        print(f"  checkpoint: {ck}", flush=True)
        for key, loader in val_loaders.items():
            print(f"Validação {key} (loss por token): {evaluate(model, loader, device, ptdtype):.4f}", flush=True)
        next_i = 0
        windows_seen = windows_seen  # cobertura acumulada

    esperado = len(ds) * args.epochs
    print(f"Cobertura: {windows_seen}/{esperado} janelas | {supervised_seen:,} tokens uteis | "
          f"{positions_seen:,} posicoes", flush=True)
    if windows_seen < esperado:
        print("AVISO: cobertura incompleta (max_steps ou interrupcao).", flush=True)

    # Exportar para formato llama2.c
    model.cpu().float()
    out_bin = os.path.join(args.out_dir, "final_model_sft.bin")
    export_model(model, out_bin + ".tmp", cfg)
    os.replace(out_bin + ".tmp", out_bin)
    print(f"Modelo exportado: {out_bin}", flush=True)
    print("Concluido!", flush=True)


if __name__ == "__main__":
    main()
