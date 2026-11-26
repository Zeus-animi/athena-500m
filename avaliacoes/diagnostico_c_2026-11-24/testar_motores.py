"""Mede os motores em sequência. Os vetores grandes ficam em uma pasta temporária."""
import hashlib
import json
import os
from pathlib import Path
import random
import struct
import subprocess
import sys
import tempfile

import numpy as np

OUT = Path(__file__).resolve().parent
ROOT = OUT.parents[1]
sys.path.insert(0, str(ROOT))
from scripts.modelos import MODEL_IDS
from scripts.conversation import get_tokenizer

PROMPT = "Na vila perto do Porto, uma criança guardou três mapas e uma bússola dentro da caixa de madeira. O que a criança guardou na caixa?"
TAIL = "A criança guardou três mapas e uma bússola."
CFLAGS = ["-Ofast","-march=native","-mtune=native","-fopenmp","-funroll-loops","-flto"]

def compare(a, b):
    diff = a.astype('float64') - b
    return dict(posicoes=len(a), mesmos_top1=int(np.sum(a.argmax(1) == b.argmax(1))),
                rmse=float(np.sqrt(np.mean(diff**2))), erro_max=float(np.abs(diff).max()))

def pytorch_logits(path, ids, n):
    import torch
    from scripts.llama2c_io import model_config
    from scripts.model import ModelArgs, Transformer, precompute_freqs_cis
    cfg = model_config(path)
    window = cfg.pop("seq_len")
    args = ModelArgs(**cfg, max_seq_len=window)
    with torch.device("meta"):
        model = Transformer(args)
    # Os pesos FP32 são vistas sobre o arquivo mapeado. Evita cópias de gigabytes.
    data = torch.from_file(str(path), size=path.stat().st_size//4)
    offset = 7
    state = model.state_dict()
    def bind(name):
        nonlocal offset
        tensor = state[name]
        state[name] = data[offset:offset+tensor.numel()].view(tensor.shape)
        offset += tensor.numel()
    bind("tok_embeddings.weight")
    state["output.weight"] = state["tok_embeddings.weight"]
    for field in ("attention_norm", "attention.wq", "attention.wk", "attention.wv",
                  "attention.wo", "ffn_norm", "feed_forward.w1", "feed_forward.w2", "feed_forward.w3"):
        for layer in range(args.n_layers):
            bind(f"layers.{layer}.{field}.weight")
    bind("norm.weight")
    assert offset + window*(args.dim//args.n_heads) == data.numel()
    model.load_state_dict(state, assign=True)
    model.freqs_cos, model.freqs_sin = precompute_freqs_cis(args.dim//args.n_heads, window)
    model.eval()
    torch.set_num_threads(2)
    with torch.inference_mode():
        x = torch.tensor([ids])
        # Com alvos, o forward do projeto devolve logits em todas as posições.
        return model(x, targets=x)[0,n-1:].numpy().copy()

def main():
    tok = get_tokenizer(str(ROOT/"tokenizer.bin"))
    prompt = tok.encode(PROMPT, add_bos=True, add_eos=True)
    tail = tok.encode(TAIL, add_bos=False, add_eos=False)
    ids = prompt + tail
    checks = {}
    base = {}
    configs = [(kind, threads, batch) for kind in ("q80","fp32")
               for threads, batch in [(1,1),(2,1),(4,1),(2,0)]]
    rng = random.Random(1337)
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        for engine in ("run", "runq"):
            subprocess.run(["gcc",*CFLAGS,f'-DENGINE_SOURCE="{ROOT/(engine+".c")}"',
                            str(OUT/"sonda.c"),"-lm","-o",str(tmp/engine)], check=True)
        input_path = tmp/"ids"
        input_path.write_bytes(struct.pack(f"<{len(ids)}i",*ids))
        with (OUT/"motores.jsonl").open("w") as log:
            def run(kind, threads, batch, repeat):
                path = ROOT/MODEL_IDS[kind]
                engine = "runq" if kind.endswith("q80") else "run"
                result = subprocess.run([str(tmp/engine),str(path),str(input_path),str(len(prompt)),str(tmp/"out")],
                    env=dict(os.environ, OMP_NUM_THREADS=str(threads),OMP_DYNAMIC="FALSE",LLM_PREFILL=str(batch)),
                    capture_output=True, check=True, timeout=180)
                metrics = json.loads(result.stdout)
                buf = (tmp/"out").read_bytes()
                log.write(json.dumps(dict(model=kind, threads=threads, batch=batch, repeat=repeat,
                    prompt_tokens=len(prompt), decode_tokens=len(tail), hash=hashlib.sha256(buf).hexdigest(),
                    **metrics))+"\n")
                log.flush()
                return np.frombuffer(buf,np.float32).reshape(len(tail)+1,-1)
            for kind in MODEL_IDS:
                base[kind] = run(kind,2,1,0)
            for repeat in range(1,4):
                rng.shuffle(configs)
                for kind,threads,batch in configs:
                    result = run(kind,threads,batch,repeat)
                    assert np.isfinite(result).all()
        for fp,q in [("fp32","q80"),("v3-fp32","v3-q80"),("v2-fp32","v2-q80")]:
            ref = pytorch_logits(ROOT/MODEL_IDS[fp], ids, len(prompt))
            checks[fp] = dict(pytorch_vs_c=compare(ref,base[fp]), fp32_vs_q80=compare(base[fp],base[q]))
        (OUT/"logits.json").write_text(json.dumps(checks,indent=2)+"\n")
        print(checks)

if __name__ == "__main__":
    main()
