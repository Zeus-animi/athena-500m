# Athena 500M

[Português](README.md) · **English**

**A 500-million-parameter Brazilian Portuguese LLM that runs on CPU**, with a
pure-C inference engine (FP32 and int8), a PyTorch training pipeline, a CLI, a
local WebUI, and an evaluation harness.

**No pretrained shortcut:** the 235M base model was also trained from scratch
by me (16 blocks, dim 1024, vocab 32k, 256-token window). On top of it, I ran
continued pretraining on ~8 GB of book text, three SFT generations, and one
round of on-policy corrections (v4). The engine is derived from
[llama2.c](https://github.com/karpathy/llama2.c) and does not need a GPU to
chat.

> **Weights, corpus and SFT/COT data are not in this repository.** Weights are
> distributed in [Releases](https://github.com/Zeus-animi/athena-500m/releases);
> the corpora are not published for copyright/privacy reasons. See
> [`docs/DADOS.md`](docs/DADOS.md) for the format and how to use your own data.

## Why I built this

I did not want another chatbot. I wanted to prove that you can **train,
fine-tune, and run a Portuguese LLM** on consumer hardware with code a single
person can read.

Athena started from a small base model I trained myself, a pile of books, a
rented GPU for a few hours, and the stubbornness to understand every step. There is no magic: there
is a tokenizer, a loss mask, checkpoints, quantization, and a lot of
evaluation. If I could do it with this kit, so can you.

That is why the engine, scripts, and docs are here. The data is not, because of
copyright. The idea is simple: **swap the corpus for yours and build your own
LLM**. It does not have to be Athena, it does not have to be Portuguese, and it
does not have to be 500M. It has to be yours.

## Base

This project did not start from zero. The C engine, the weight format, and the
training inspiration come from **babyllama.c** — Andrej Karpathy's
[`llama2.c`](https://github.com/karpathy/llama2.c), which trains a "baby Llama 2"
in PyTorch and runs it in a single C file. [`EN10/BabyLlama`](https://github.com/EN10/BabyLlama)
was also a reference for small-model training.

What is mine: the 235M base model training, the Portuguese corpus, the 16-to-37
block expansion, turn-based SFT, the on-policy corrections, Q80, the WebUI, the
tests, and the docs.

![Athena WebUI in chat mode](docs/screenshots/webui-chat.jpeg)

> **Best takes:** I tested all six models with the same seed and picked the
> best answers for identity, creative writing, prose, empathy, and memory. See
> [`docs/MELHORES_TAKES.md`](docs/MELHORES_TAKES.md).

## Current state

| Item | Value |
|---|---|
| Parameters | 500,837,376 |
| Architecture | Llama 2 style: 37 blocks, dim 1024, 16 heads, SwiGLU, RoPE, RMSNorm, weight tying |
| Vocabulary | 32,000 BPE tokens |
| Context | 1,024 tokens |
| Weights | FP32 (1.9 GB) and Q80 int8 group 64 (508 MB) |
| Inference | CPU, C99 + OpenMP, `run` (FP32) and `runq` (Q80) |
| Observed speed | ~12–17 tok/s in Q80 with 2 threads (desktop CPU) |
| Current model | **v4-B** (chosen for naturalness) |
| Fallback | **v3 epoch 1** (best two-turn memory in the qualitative test) |

![v3 vs v4-B comparison in the WebUI](docs/screenshots/webui-compare.jpeg)

## Best takes

Full six-model test in [`docs/MELHORES_TAKES.md`](docs/MELHORES_TAKES.md).
Two-turn memory and the empathy comparison:

![Two-turn memory in v4-B Q80](docs/screenshots/webui-memoria.jpeg)

![v3 FP32 vs v4-B FP32 on an empathetic reply](docs/screenshots/webui-empatia.jpeg)

## Quick start

### 1. Build the engine

Requirements: Linux, `gcc`, `make`, `python3` (3.10+).

```bash
git clone https://github.com/Zeus-animi/athena-500m.git
cd athena-500m
make
```

This produces `run` (FP32) and `runq` (Q80). The engine uses `mmap`, so the
weights are not copied entirely into RAM.

### 2. Download the weights

```bash
./scripts/baixar_modelos.sh v4b-q80      # 508 MB, fastest
./scripts/baixar_modelos.sh v3-q80       # 508 MB, memory fallback
./scripts/baixar_modelos.sh v4b-fp32     # 1.9 GB, precision
./scripts/baixar_modelos.sh base-235m    # 420 MB compressed, for retraining
```

Without an argument, the script lists what is installed.

### 3. Chat

```bash
./llm.sh                     # interactive menu
./llm.sh --ask "Quem é você?"
./llm.sh --chat              # terminal chat with memory
./llm.sh --web               # http://127.0.0.1:8080
```

Or directly:

```bash
./pergunta.sh "O que é fotossíntese?"
MODEL=v3-q80 ./pergunta.sh "Meu nome é Neco e tenho 46 anos. Qual é o meu nome e a minha idade?"
python3 -m scripts.chat_cli --model q80
```

The WebUI has two tabs: **Conversa** (context memory) and **Comparar** (same
prompt and seed on two models, no history). The settings expose temperature,
top-p, top-k, min-p, repetition penalty, seed, threads, and token limit.

## How it works

```mermaid
graph LR
    A[EPUB/MOBI/PDF/TXT books] --> B[Extraction, cleaning, dedup]
    B --> C[Pre-tokenization<br/>1.955B tokens]
    C --> D[Pretraining<br/>500M, 37 blocks]
    D --> E[SFT v1<br/>6,233 examples]
    E --> F[SFT v2<br/>+1,000 corrections]
    F --> G[SFT v3<br/>+10,000 new]
    G --> H[Questions + v3 answers]
    H --> I[On-policy correction<br/>+10,000 examples]
    I --> J[v4-B<br/>40,233 examples]
    J --> K[FP32 export]
    K --> L[Q80 int8 quantization]
    L --> M[run / runq in C]
    M --> N[CLI + WebUI]
```

### Inference engine

- `run.c` reads the llama2.c FP32 format (7 config ints + tensors).
- `runq.c` reads Q80: a 256-byte header, FP32 scales per group of 64 weights,
  int8 values, and a shared classifier.
- Sampling: temperature, top-p, top-k, min-p, repetition penalty, n-gram
  blocking, and a deterministic seed.
- Chat: turns use the same format as SFT (BOS + content + EOS per turn), with
  no role-name strings. When the context fills, whole old pairs are dropped.
- The WebUI streams over SSE and runs one generation at a time (semaphore),
  with a configurable `LLM_TIMEOUT`.

### Training

The pipeline is pure PyTorch, with no third-party training framework:

1. `scripts/pretok.py` tokenizes JSONL into `x.dat`/`y.dat` int16 memmaps,
   using `-1` as the unsupervised mask.
2. `scripts/finetune.py` loads a llama2.c checkpoint, optionally expands depth
   (`--layers 37`) by cloning blocks with zeroed residual projections, and
   trains with AdamW, cosine schedule, BF16 + FP32 weights, and exact resume
   (step, epoch, batch, RNG, position in the corpus).
3. `scripts/export_q80.py` quantizes FP32 to Q80.
4. `scripts/avaliar_modelo.py` runs a fixed 23-prompt battery, including
   two-turn memory; `scripts/comparar_avaliacoes.py` builds the side-by-side
   table.

The full step-by-step guide is in [`docs/REPRODUZINDO.md`](docs/REPRODUZINDO.md).

## Results

Validation loss per token (lower is better):

| Version | General dialogue | Memory dialogue | Prose |
|---|---:|---:|---:|
| 235M base | 2.8178 | 5.8171 | 5.4435 |
| 500M pre-SFT | 4.0073 | 3.9960 | 2.9770 |
| SFT v1 (6,233) | 2.7946 | 0.8714 | 3.2484 |
| SFT v2 (7,233) | 2.7995 | 0.8375 | 3.2573 |
| **v3 epoch 1** (16,233) | **2.7744** | **0.6740** | 3.3165 |
| v3 epoch 2 | 2.8690 | 0.7181 | 3.3997 |
| v4-A | 2.8546 | 0.6548 | 3.4182 |
| **v4-B** (current) | 2.9018 | 0.7419 | 3.4538 |
| v4-C | 2.8792 | 0.7242 | 3.4172 |

v4-B did **not** win on loss. It was chosen for naturalness (short chat,
follows tasks, less runaway text). The cost is documented: it is worse at
two-turn factual memory. For memory, use `MODEL=v3-fp32`.

Full samples: [`amostras/AMOSTRAS_20.md`](amostras/AMOSTRAS_20.md) and
[`entregas/sft_v4/DECISAO.md`](entregas/sft_v4/DECISAO.md).

## What is and is not here

| Included | Not included |
|---|---|
| C engine, headers, Makefile, `tokenizer.bin` | Book corpus (~8 GB of text) |
| Training, export, evaluation, correction scripts | SFT/COT JSONL and corrections |
| WebUI, CLI, tests | `.pt` checkpoints and `x.dat`/`y.dat` memmaps |
| Docs, metrics, training logs, samples | `.bin` weights (in Releases) |

The original data includes 17,917 training books and 195 validation books,
1,714,031 excerpts, 8.06 billion characters, and 1.345 billion words. None of
it is redistributed here. To train, use your own legally obtained corpus — the
format is in [`docs/DADOS.md`](docs/DADOS.md).

## Structure

```
.
├── run.c / runq.c          FP32 and Q80 engines
├── engine_*.h              tokenizer, sampling, chat, CLI
├── tokenizer.bin           32k BPE vocabulary
├── llm.sh / pergunta.sh    launchers
├── scripts/                training, export, evaluation, corrections
├── webui/                  HTTP server + frontend
├── tests/                  C and Python tests
├── docs/                   architecture, reproduction, data, evaluation
├── avaliacoes/             batteries and results
├── amostras/               qualitative samples
├── entregas/               logs and decisions per version
└── exemplos/               synthetic JSONL to test the pipeline
```

## Documentation

- [`docs/ARQUITETURA.md`](docs/ARQUITETURA.md) — model, engine, weight format,
  tokenizer, sampling, and WebUI.
- [`docs/COMO_FOI_FEITO.md`](docs/COMO_FOI_FEITO.md) — the project story with
  numbers, decisions, mistakes, and lessons.
- [`docs/REPRODUZINDO.md`](docs/REPRODUZINDO.md) — how to run and how to train
  with your own corpus.
- [`docs/DADOS.md`](docs/DADOS.md) — JSONL schema, sizes, cleaning, and
  licensing notes.
- [`docs/AVALIACAO.md`](docs/AVALIACAO.md) — battery, metrics, and a critical
  reading of the results.
- [`docs/MODEL_CARD.md`](docs/MODEL_CARD.md) — model card, intended use, and
  limitations.
- [`docs/MELHORES_TAKES.md`](docs/MELHORES_TAKES.md) — six-model test, best
  answers, and failures.
- [`docs/INFRAESTRUTURA.md`](docs/INFRAESTRUTURA.md) — GPU, timings, memory,
  and reproduction tips.

## Tests

```bash
make test
```

Runs the C engine unit tests and 35 Python tests (tokenizer, SFT mask,
checkpoint resume, HTTP, WebUI, streaming). Tests that need weights are
skipped automatically when the files are absent.

## Limitations

- Small model (500M): gets facts wrong, invents details, and is not reliable
  for long-term memory.
- Q80 quantization degrades factual memory more than FP32.
- The SFT corpus is synthetic/short; the bottleneck for chat quality is the
  corpus, not the architecture.
- v4-B was chosen for style, not loss.
- The engine is optimized for x86-64 with `-march=native`; for portability, use
  `make portable`.

## License and credits

Code in this repository: MIT (see [`LICENSE`](LICENSE)).
The engine is derived from Andrej Karpathy's **llama2.c**; the original license
is in [`THIRD_PARTY_NOTICES.md`](THIRD_PARTY_NOTICES.md).

Built by [Zeus-animi](https://github.com/Zeus-animi).
