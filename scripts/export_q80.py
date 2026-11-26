#!/usr/bin/env python3
"""Converte o fp32 (formato llama2.c custom do export_model) para q80 (int8, GS=64)
NO FORMATO QUE O runq.c ESPERA (magic/version 2/shared_classifier/group_size + header 256B).

Layout fp32 de entrada (export_model do llama2c_io.py):
  Config(7 ints), tok_emb, rms_att(n_layers*dim), wq, wk, wv, wo,
  rms_ffn(n_layers*dim), w1, w2, w3, rms_final(dim), freq_cis_real, freq_cis_imag

Layout q80 de saida (runq.c memory_map_weights):
  header 256B, rms_att, rms_ffn, rms_final (fp32),
  q80(tok), q80(wq,por camada), q80(wk), q80(wv), q80(wo), q80(w1), q80(w2), q80(w3)
  shared_classifier=1 -> wcls = q_tokens.

Uso: python export_q80.py input_fp32.bin output_q80.bin
"""
import struct
import sys
import numpy as np

MAGIC = 0x616b3432
VERSION = 2
GS = 64


def quant_q80(t):
    """t: np.float32 1D -> (bytes int8, bytes scales fp32)."""
    n = t.size
    assert n % GS == 0, f"numel {n} nao e multiplo de {GS}"
    w = t.reshape(-1, GS)
    scales = (np.abs(w).max(axis=1) / 127.0).astype(np.float32)
    scales[scales == 0.0] = 1.0
    q = np.clip(np.round(w / scales[:, None]), -127, 127).astype(np.int8)
    return q.tobytes(), scales.tobytes()


def export(inp, outp):
    with open(inp, "rb") as f:
        dim, hidden, nlayers, nheads, nkv, vocab, seqlen = struct.unpack("7i", f.read(28))
        kv = dim * nkv // nheads
        hs = dim // nheads

        def rd(n):
            d = f.read(n * 4)
            assert len(d) == n * 4, f"EOF: esperado {n*4}, lido {len(d)}"
            return np.frombuffer(d, dtype=np.float32)

        tok = rd(vocab * dim)
        att = rd(nlayers * dim)
        wq = rd(nlayers * dim * dim)
        wk = rd(nlayers * dim * kv)
        wv = rd(nlayers * dim * kv)
        wo = rd(nlayers * dim * dim)
        ffn = rd(nlayers * dim)
        w1 = rd(nlayers * dim * hidden)
        w2 = rd(nlayers * hidden * dim)
        w3 = rd(nlayers * dim * hidden)
        fnorm = rd(dim)
        rd(seqlen * hs // 2)   # freq_cis_real (ignorado)
        rd(seqlen * hs // 2)   # freq_cis_imag (ignorado)

    print(f"dim={dim} hidden={hidden} layers={nlayers} heads={nheads} kv={nkv} vocab={vocab} seq={seqlen}")

    with open(outp, "wb") as f:
        header = (struct.pack("<Ii", MAGIC, VERSION)
                  + struct.pack("<7i", dim, hidden, nlayers, nheads, nkv, vocab, seqlen)
                  + struct.pack("<B", 1)          # shared_classifier
                  + struct.pack("<i", GS))
        assert len(header) <= 256
        f.write(header + b"\x00" * (256 - len(header)))

        f.write(att.tobytes())
        f.write(ffn.tobytes())
        f.write(fnorm.tobytes())

        def put(arr):
            q, s = quant_q80(arr)
            f.write(q)
            f.write(s)

        put(tok)
        for l in range(nlayers): put(wq[l * dim * dim:(l + 1) * dim * dim])
        for l in range(nlayers): put(wk[l * dim * kv:(l + 1) * dim * kv])
        for l in range(nlayers): put(wv[l * dim * kv:(l + 1) * dim * kv])
        for l in range(nlayers): put(wo[l * dim * dim:(l + 1) * dim * dim])
        for l in range(nlayers): put(w1[l * dim * hidden:(l + 1) * dim * hidden])
        for l in range(nlayers): put(w2[l * hidden * dim:(l + 1) * hidden * dim])
        for l in range(nlayers): put(w3[l * dim * hidden:(l + 1) * dim * hidden])

    print(f"Exportado q80: {outp}")


if __name__ == "__main__":
    if len(sys.argv) != 3:
        print("Uso: python export_q80.py input_fp32.bin output_q80.bin")
        sys.exit(1)
    export(sys.argv[1], sys.argv[2])
