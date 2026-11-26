#!/usr/bin/env python3
"""Benchmark the Athena CPU engines, optionally comparing exact logits with a baseline.

Example: python3 scripts/benchmark_engine.py --engine runq --repeats 3
Weights are read-only. Compilation and logits live in a temporary directory.
"""
import argparse
import filecmp
import json
import os
from pathlib import Path
import shlex
import statistics
import struct
import subprocess
import tarfile
import tempfile

if __package__:
    from .modelos import MODEL_IDS, ROOT
    from .tokenizer_bpe import Tokenizer
else:
    from modelos import MODEL_IDS, ROOT
    from tokenizer_bpe import Tokenizer


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--engine', choices=['run', 'runq'], default='runq')
    ap.add_argument('--model', type=Path)
    ap.add_argument('--baseline', type=Path, help='diretório de fontes ou arquivo tar para comparação opcional')
    ap.add_argument('--threads', type=int, default=2)
    ap.add_argument('--repeats', type=int, default=3)
    ap.add_argument('--steps', type=int, default=64)
    ap.add_argument('--prompt', default='Ana tem três caixas com quatro lápis cada. Depois ganha mais cinco lápis. Quantos lápis ela tem no total?\n')
    ap.add_argument('--output', type=Path)
    args = ap.parse_args()
    if min(args.threads, args.repeats, args.steps) <= 0:
        ap.error('threads, repeats e steps devem ser positivos')
    kind = 'q80' if args.engine == 'runq' else 'fp32'
    model = args.model or ROOT / MODEL_IDS[kind]
    if not model.is_file():
        ap.error(f'Modelo indisponível: {model}')
    versions = ['baseline', 'updated'] if args.baseline else ['updated']
    filename = args.engine + '.c'
    env = dict(os.environ, OMP_NUM_THREADS=str(args.threads), OMP_DYNAMIC='FALSE')
    flags = shlex.split(os.environ.get('CFLAGS', '-Ofast -march=native -mtune=native -fopenmp -funroll-loops -flto'))
    rows = []
    with tempfile.TemporaryDirectory(prefix='llm-benchmark-') as tmp:
        tmp = Path(tmp)
        input_args = []
        if args.baseline:
            # Compare transformer arithmetic on identical IDs, even when a
            # previous tokenizer assigned different IDs to the same text.
            with model.open('rb') as source:
                config_start = 8 if source.read(4) == b'24ka' else 0
                source.seek(config_start + 5 * 4)
                vocab_size, = struct.unpack('<i', source.read(4))
            vocab_size = abs(vocab_size)
            tokenizer = Tokenizer(ROOT / 'tokenizer.bin', vocab_size)
            ids = tokenizer.encode(args.prompt, add_bos=True, add_eos=False)
            if len(ids) > args.steps:
                ap.error(f'O prompt tem {len(ids)} tokens. Aumente --steps para pelo menos {len(ids)}.')
            token_file = tmp / 'prompt.tokens'
            token_file.write_bytes(struct.pack(f'<{len(ids)}i', *ids))
            input_args = [str(token_file)]
        baseline_dir = args.baseline
        if args.baseline is not None and not args.baseline.is_dir():
            baseline_dir = tmp
            with tarfile.open(args.baseline) as archive:
                # Extract only the source and optional headers of the selected engine.
                for name in (filename, 'engine_tokenizer.h', 'engine_checks.h', 'engine_generate.h', 'engine_chat.h', 'engine_cli.h'):
                    try:
                        entry = archive.extractfile(name)
                    except KeyError:
                        if name == filename:
                            raise ValueError(f'{filename} ausente no arquivo do benchmark')
                        continue
                    if entry is not None:
                        with entry:
                            (tmp / name).write_bytes(entry.read())
        for version in versions:
            directory = ROOT if version == 'updated' else baseline_dir
            source = (directory / filename).resolve()
            # Use the same prefill path for archived engines that implement it.
            code = source.read_text()
            batched = all(symbol in code for symbol in ("prefill_prompt(", "prefill_enabled(", "forward_ex("))
            subprocess.run([os.environ.get('CC','gcc'), *flags,
                f'-DENGINE_SOURCE="{source}"', *(['-DOPTIMIZED'] if batched else []),
                str(ROOT/'tests/engine_probe.c'), '-o', str(tmp/version), '-lm'], check=True)
        for repeat in range(args.repeats):
            for version in (versions if repeat % 2 == 0 else reversed(versions)):
                proc = subprocess.run([str(tmp/version), str(model.resolve()), str(ROOT/'tokenizer.bin'),
                    args.prompt, str(tmp/(version+'.logits')), str(args.steps), *input_args],
                    env=env, text=True, capture_output=True, check=True, timeout=600)
                row = dict(engine=args.engine, version=version, repeat=repeat, **json.loads(proc.stdout))
                rows.append(row)
                print(json.dumps(row), flush=True)
            if args.baseline:
                before, after = tmp / 'baseline.logits', tmp / 'updated.logits'
                expected_bytes = (args.steps - len(ids) + 1) * vocab_size * 4
                if before.stat().st_size != expected_bytes or after.stat().st_size != expected_bytes:
                    raise RuntimeError('Quantidade inesperada de logits no resultado do benchmark.')
                filecmp.clear_cache()
                if not filecmp.cmp(before, after, shallow=False):
                    raise RuntimeError('Os logits dos dois motores diferem para os mesmos IDs.')
    summary = {}
    for version in versions:
        selected = [row for row in rows if row['version']==version]
        summary[version] = {key: statistics.median(row[key] for row in selected)
                           for key in ['load_s','prefill_s','decode_s','rss_kib']}
    result = dict(exact_logits=True if args.baseline else None, threads=args.threads, model=str(model),
                  prompt=args.prompt, steps=args.steps, rows=rows, medians=summary)
    if args.baseline:
        result['prompt_ids'] = ids
        result['logit_vectors'] = args.steps - len(ids) + 1
    print(json.dumps(summary, indent=2))
    if args.output:
        args.output.write_text(json.dumps(result, indent=2)+'\n')


if __name__ == '__main__':
    main()
