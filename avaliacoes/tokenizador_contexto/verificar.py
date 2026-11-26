"""Audita os IDs nos dois motores, compara as gerações e mede apenas a tokenização."""
from collections import Counter
import ctypes as ct
import importlib.util
import json
from pathlib import Path
import re
import statistics
import struct
import subprocess
import sys
import tempfile
import time

OUT = Path(__file__).resolve().parent
PROJECT = OUT.parents[1]
ARCHIVE = PROJECT / "archived/2026-11-24_antes-da-correcao-do-tokenizador"
sys.path.insert(0, str(PROJECT))
from scripts.tokenizer_bpe import Tokenizer
from comparar import SEEDS
from scripts.modelos import MODEL_IDS


class Probe:
    def __init__(self, source, engine, binary):
        subprocess.run(["gcc", "-O2", "-shared", "-fPIC", "-I", str(source),
                        f'-DENGINE_SOURCE="{engine}.c"', str(OUT/"sonda_tokens.c"),
                        "-lm", "-o", str(binary)], check=True)
        self.lib = ct.CDLL(str(binary))
        self.lib.open_vocab.argtypes = [ct.c_char_p, ct.c_int]
        self.lib.open_vocab.restype = self.lib.close_vocab.restype = None
        self.lib.encode_line.argtypes = [ct.c_char_p, ct.c_int, ct.c_int, ct.POINTER(ct.c_int)]

    def open(self, path, size):
        self.lib.open_vocab(bytes(path), size)

    def close(self):
        self.lib.close_vocab()

    def encode(self, text, bos=True, eos=True):
        raw = text.encode("utf-8")
        if b"\0" in raw:
            raise ValueError("A interface nativa recebe strings terminadas em NUL.")
        out = (ct.c_int * (len(raw) + 3))()
        n = self.lib.encode_line(raw, bos, eos, out)
        return out[:n]


def check_fixtures(probes, tmp):
    # The byte tokens deliberately have different IDs from byte + 3.
    pieces = ["<unk>", "<s>", "</s>", " ", "a", "b", "ab", "ba", ".",
              *[f"<0x{byte:02X}>" for byte in reversed(range(256))]]
    path = tmp/"fixture.bin"
    with path.open("wb") as file:
        file.write(struct.pack("<I", 6))
        for piece in pieces:
            raw = piece.encode()
            file.write(struct.pack("<fi", 1.0, len(raw)) + raw)
    tok = Tokenizer(path, len(pieces))
    for probe in probes: probe.open(path, len(pieces))
    try:
        for text in ("", "aba", "ababa", "🦑\n\t…", "á\u0301", "abc", "👩‍🔬"):
            for bos in (False, True):
                for eos in (False, True):
                    expected = tok.encode(text, bos, eos)
                    assert all(p.encode(text, bos, eos) == expected for p in probes)
                    assert tok.decode(expected) == (" " + text if text else "")
        assert tok.encode("aba", False, False) == [3, 6, 4]
        assert tok.encode("😊", False, False) == [3, *[pieces.index(f"<0x{b:02X}>") for b in "😊".encode()]]
    finally:
        for probe in probes: probe.close()


def audit(tmp):
    oldspec = importlib.util.spec_from_file_location("old_bpe", ARCHIVE/"scripts/tokenizer_bpe.py")
    old_module = importlib.util.module_from_spec(oldspec)
    oldspec.loader.exec_module(old_module)
    vocab = PROJECT/"tokenizer.bin"
    old, new = old_module.Tokenizer(vocab), Tokenizer(vocab)
    baseline = Probe(ARCHIVE, "run", tmp/"old.so")
    actual = [Probe(PROJECT, name, tmp/(name+".so")) for name in ("run", "runq")]
    check_fixtures(actual, tmp)
    for probe in [baseline, *actual]: probe.open(vocab, len(new.vocab))
    counts = Counter()
    missing = Counter()
    timings = []
    try:
        with (PROJECT/"dados/athena_contexto/train.jsonl").open(encoding="utf-8") as file:
            for line in file:
                has_missing = False
                for msg in json.loads(line)["messages"]:
                    text = msg["content"]
                    unsupported = [c for c in text if c not in new.token_to_id]
                    has_missing |= bool(unsupported)
                    missing.update(unsupported)
                    expected = new.encode(text)
                    if any(probe.encode(text) != expected for probe in actual):
                        raise AssertionError(f"IDs diferentes entre C e Python, mensagem {counts['mensagens']}")
                    old_ids = old.encode(text)
                    if not unsupported and old_ids != expected:
                        raise AssertionError("Mudança inesperada em texto representável.")
                    counts["mensagens"] += 1
                    counts["mensagens_inteiramente_representaveis"] += not unsupported
                    counts["mensagens_com_ids_alterados"] += old_ids != expected
                counts["exemplos"] += 1
                counts["exemplos_com_caractere_ausente"] += has_missing
        for times in (4,16,40):
            text = "O relógio ficou sobre a mesa de madeira e a carta ficou dentro do livro. " * times
            durations = {k: [] for k in ("anterior","atual")}
            a, b = [("anterior",baseline),("atual",actual[0])]
            expected = new.encode(text)
            for repeat in range(5):
                for key,probe in ([a,b] if repeat % 2 == 0 else [b,a]):
                    start = time.perf_counter()
                    ids = probe.encode(text)
                    durations[key].append((time.perf_counter()-start)*1000)
                    assert ids == expected
            timings.append(dict(bytes=len(text.encode()),tokens=len(expected),
                                mediana_ms={k:round(statistics.median(v),3) for k,v in durations.items()},
                                medicoes_ms=durations))
    finally:
        for probe in [baseline, *actual]: probe.close()
    return dict(corpus=dict(counts), ausentes_comuns=missing.most_common(12), tempos=timings)


def read_runs(version):
    rows = {}
    for line in (OUT/f"respostas_{version}.jsonl").read_text().splitlines():
        row=json.loads(line)
        key = (row["model"],row["seed"],row["case"])
        assert key not in rows
        rows[key] = row
    return rows


def compare():
    old, new = read_runs("anterior"), read_runs("atual")
    cases = ("controle","linhas","tab","emoji","memoria","memoria_controle","prosa")
    assert set(old) == set(new) == {(m,s,c) for m in MODEL_IDS for s in SEEDS for c in cases}
    for key in old:
        assert all(old[key][f] == new[key][f] for f in ("prompt","history","context","requested_tokens"))
    scores = {}
    for case in cases:
        scores[case] = {}
        for label, rows in (("anterior",old),("atual",new)):
            items = [r for (m,s,c),r in rows.items() if c == case]
            ok = [r for r in items if not r.get("error") and r["answer"].strip()]
            entry = dict(geracoes=len(items), respostas=len(ok))
            if case == "prosa":
                entry["tres_paragrafos"] = sum(len(re.split(r"\n\s*\n",r["answer"])) == 3 for r in ok)
            else:
                entry["menciona_Tito"] = sum(bool(re.search(r"\btito\b",r["answer"],re.I)) for r in ok)
                entry["Tito_sem_Nico"] = sum(bool(re.search(r"\btito\b",r["answer"],re.I)) and
                                             not re.search(r"\bnico\b",r["answer"],re.I) for r in ok)
            if case in ("linhas","tab"):
                entry["igual_ao_controle"] = sum(r["answer"]==rows[r["model"],r["seed"],"controle"]["answer"] for r in ok)
            scores[case][label] = entry
    return scores


if __name__ == "__main__":
    with tempfile.TemporaryDirectory() as tmp:
        report = audit(Path(tmp))
    report["geracoes"] = compare()
    (OUT/"medidas.json").write_text(json.dumps(report,indent=2,ensure_ascii=False)+"\n")
    print(json.dumps(report["corpus"]),flush=True)
