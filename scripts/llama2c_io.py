"""
Leitura/escrita do formato binario do llama2.c (run.c / runq.c).

Layout dos pesos (ordem no arquivo):
  Config: 7 ints (dim, hidden_dim, n_layers, n_heads, n_kv_heads, vocab_size, seq_len)
  token_embedding_table: vocab_size * dim
  rms_att_weight:        n_layers * dim
  wq:                    n_layers * dim * dim
  wk:                    n_layers * dim * kv_dim
  wv:                    n_layers * dim * kv_dim
  wo:                    n_layers * dim * dim
  rms_ffn_weight:        n_layers * dim
  w1:                    n_layers * dim * hidden_dim
  w2:                    n_layers * hidden_dim * dim
  w3:                    n_layers * dim * hidden_dim
  rms_final_weight:      dim
  freq_cis_real:         seq_len * head_size / 2  (ignorado no PyTorch)
  freq_cis_imag:         seq_len * head_size / 2  (ignorado no PyTorch)
  wcls:                  = token_embedding_table (weights atados)
"""
import struct
import torch


def model_config(path):
    """Le e valida o cabecalho de um checkpoint FP32 com embeddings atados."""
    keys = ("dim", "hidden_dim", "n_layers", "n_heads", "n_kv_heads", "vocab_size", "seq_len")
    with open(path, "rb") as f:
        header = f.read(28)
        f.seek(0, 2)
        size = f.tell()
    if len(header) != 28:
        raise ValueError(f"Cabecalho FP32 incompleto: {path}")
    dim, hidden, layers, heads, kv_heads, vocab, seq_len = struct.unpack("<7i", header)
    if min(dim, hidden, layers, heads, kv_heads, vocab, seq_len) <= 0 or dim % heads or heads % kv_heads or (dim // heads) % 2:
        raise ValueError(f"Configuracao FP32 invalida ou incompatível: {path}")
    kv_dim = dim * kv_heads // heads
    params = vocab * dim + layers * (2 * dim * dim + 2 * dim * kv_dim + 3 * dim * hidden + 2 * dim) + dim
    if size != 28 + 4 * (params + seq_len * (dim // heads)):
        raise ValueError(f"Tamanho do checkpoint FP32 incompatível com o cabecalho: {path}")
    return dict(zip(keys, (dim, hidden, layers, heads, kv_heads, vocab, seq_len)))


def load_pretrained(model, path):
    """Carrega pesos de final_model.bin (formato llama2.c) no modelo PyTorch."""
    with open(path, "rb") as f:
        dim, hidden_dim, n_layers, n_heads, n_kv_heads, vocab_size, seq_len = struct.unpack("7i", f.read(28))
        head_size = dim // n_heads
        kv_dim = dim * n_kv_heads // n_heads

        def read_floats(n):
            data = f.read(n * 4)
            assert len(data) == n * 4, f"EOF: esperado {n*4} bytes, lido {len(data)}"
            return torch.frombuffer(bytearray(data), dtype=torch.float32).clone()

        # 1. token embedding (atado a output.weight)
        model.tok_embeddings.weight.data.copy_(read_floats(vocab_size * dim).view(vocab_size, dim))

        # 2. rms_att_weight (todos os layers)
        buf = read_floats(n_layers * dim)
        for l in range(n_layers):
            model.layers[l].attention_norm.weight.data.copy_(buf[l * dim:(l + 1) * dim])

        # 3. wq
        buf = read_floats(n_layers * dim * dim)
        for l in range(n_layers):
            model.layers[l].attention.wq.weight.data.copy_(buf[l * dim * dim:(l + 1) * dim * dim].view(dim, dim))

        # 4. wk
        buf = read_floats(n_layers * kv_dim * dim)
        for l in range(n_layers):
            model.layers[l].attention.wk.weight.data.copy_(buf[l * kv_dim * dim:(l + 1) * kv_dim * dim].view(kv_dim, dim))

        # 5. wv
        buf = read_floats(n_layers * kv_dim * dim)
        for l in range(n_layers):
            model.layers[l].attention.wv.weight.data.copy_(buf[l * kv_dim * dim:(l + 1) * kv_dim * dim].view(kv_dim, dim))

        # 6. wo
        buf = read_floats(n_layers * dim * dim)
        for l in range(n_layers):
            model.layers[l].attention.wo.weight.data.copy_(buf[l * dim * dim:(l + 1) * dim * dim].view(dim, dim))

        # 7. rms_ffn_weight
        buf = read_floats(n_layers * dim)
        for l in range(n_layers):
            model.layers[l].ffn_norm.weight.data.copy_(buf[l * dim:(l + 1) * dim])

        # 8. w1
        buf = read_floats(n_layers * hidden_dim * dim)
        for l in range(n_layers):
            model.layers[l].feed_forward.w1.weight.data.copy_(
                buf[l * hidden_dim * dim:(l + 1) * hidden_dim * dim].view(hidden_dim, dim))

        # 9. w2
        buf = read_floats(n_layers * dim * hidden_dim)
        for l in range(n_layers):
            model.layers[l].feed_forward.w2.weight.data.copy_(
                buf[l * dim * hidden_dim:(l + 1) * dim * hidden_dim].view(dim, hidden_dim))

        # 10. w3
        buf = read_floats(n_layers * hidden_dim * dim)
        for l in range(n_layers):
            model.layers[l].feed_forward.w3.weight.data.copy_(
                buf[l * hidden_dim * dim:(l + 1) * hidden_dim * dim].view(hidden_dim, dim))

        # 11. rms_final_weight
        model.norm.weight.data.copy_(read_floats(dim))

        # 12. pular freq_cis_real e freq_cis_imag
        read_floats(seq_len * head_size // 2)
        read_floats(seq_len * head_size // 2)

    return dict(dim=dim, hidden_dim=hidden_dim, n_layers=n_layers, n_heads=n_heads,
                n_kv_heads=n_kv_heads, vocab_size=vocab_size, seq_len=seq_len)


def export_model(model, path, cfg):
    """Exporta o modelo PyTorch para formato llama2.c."""
    dim = cfg["dim"]
    hidden_dim = cfg["hidden_dim"]
    n_layers = cfg["n_layers"]
    n_heads = cfg["n_heads"]
    n_kv_heads = cfg["n_kv_heads"]
    vocab_size = cfg["vocab_size"]
    seq_len = cfg["seq_len"]
    head_size = dim // n_heads

    def f32(t):
        return t.detach().cpu().contiguous().float().numpy().tobytes()

    with open(path, "wb") as f:
        f.write(struct.pack("7i", dim, hidden_dim, n_layers, n_heads, n_kv_heads, vocab_size, seq_len))

        # token embedding
        f.write(f32(model.tok_embeddings.weight.data))

        # rms_att (todos)
        for l in range(n_layers):
            f.write(f32(model.layers[l].attention_norm.weight.data))
        # wq
        for l in range(n_layers):
            f.write(f32(model.layers[l].attention.wq.weight.data))
        # wk
        for l in range(n_layers):
            f.write(f32(model.layers[l].attention.wk.weight.data))
        # wv
        for l in range(n_layers):
            f.write(f32(model.layers[l].attention.wv.weight.data))
        # wo
        for l in range(n_layers):
            f.write(f32(model.layers[l].attention.wo.weight.data))
        # rms_ffn
        for l in range(n_layers):
            f.write(f32(model.layers[l].ffn_norm.weight.data))
        # w1
        for l in range(n_layers):
            f.write(f32(model.layers[l].feed_forward.w1.weight.data))
        # w2
        for l in range(n_layers):
            f.write(f32(model.layers[l].feed_forward.w2.weight.data))
        # w3
        for l in range(n_layers):
            f.write(f32(model.layers[l].feed_forward.w3.weight.data))
        # rms_final
        f.write(f32(model.norm.weight.data))
        # freq_cis_real / imag (zeros, nao usados pelo PyTorch; run.c recomputa? nao, usa do arquivo)
        import numpy as np
        half = seq_len * head_size // 2
        # gerar freq_cis compativel com model.py (theta=10000)
        freqs = 1.0 / (10000.0 ** (torch.arange(0, head_size, 2)[: (head_size // 2)].float() / head_size))
        t = torch.arange(seq_len)
        angles = torch.outer(t, freqs)  # (seq_len, head_size/2)
        f.write(f32(torch.cos(angles).reshape(-1)))
        f.write(f32(torch.sin(angles).reshape(-1)))

    print(f"Exportado: {path}")
