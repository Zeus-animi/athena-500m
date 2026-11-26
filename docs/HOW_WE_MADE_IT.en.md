# How we made it

This is the technical story of Athena 500M: where the model came from, how the
corpus was assembled, what each version changed, which decisions were made,
and what went wrong. The numbers come from the logs in `entregas/` and the
reports in `avaliacoes/`.

## Why

I did not want another chatbot. I wanted to prove that you can train,
fine-tune, and run a Portuguese LLM on consumer hardware with code a single
person can read. Athena started from a small base model I trained myself, a
pile of books, a rented GPU for a few hours, and the stubbornness to understand
every step. There is no magic: there is a tokenizer, a loss mask, checkpoints,
quantization, and a lot of evaluation. If I could do it with this kit, so can
you.

That is why the engine, scripts, and docs are here. The data is not, because of
copyright. The idea is simple: **swap the corpus for yours and build your own
LLM**.

## One-page summary

1. I had already trained a **235M** base model from scratch (16 blocks,
   dim 1024, vocab 32k).
2. The book corpus came from ~18k files (EPUB, MOBI, PDF, TXT), cleaned,
   deduplicated, and split by book: **1,714,031 training excerpts** and
   **19,677 validation excerpts**, **8.06 billion characters**.
3. The model was expanded to **37 blocks** and continued pretraining on
   **1.955 billion useful tokens** for **52,985 steps** (~20 h on an RTX 5090).
4. Four SFT generations: **v1** (6,233 examples), **v2** (7,233), **v3**
   (16,233, 2 epochs), and **v4** (40,233, with 10,000 on-policy corrections).
5. **v3 epoch 1** had the best loss. **v4-B** was chosen for naturalness, with
   a documented memory cost.
6. FP32 was exported to the llama2.c format and quantized to **Q80 int8**; the
   C engine runs on CPU at ~12–17 tok/s with 2 threads.
7. CLI, WebUI, tests, and the evaluation harness were built around it.

## 1. The starting point: 235M

The base model — trained from scratch by me — was a 16-block transformer,
dim 1024, hidden 2752, 16 heads, 32k vocabulary, and a 256-token window. It
already spoke Portuguese and served as a starting point, but it was shallow
and had a short context.

Instead of training 500M from scratch, the choice was to **expand depth**:

- keep the 16 original blocks;
- insert cloned blocks between them;
- zero the `wo` (attention) and `w2` (MLP) projections of the clones.

Because both residual branches of a new block start at zero, the model's output
is identical to the 16-block model at step zero. Continued pretraining then
learns to use the extra depth. This reuses what the base already knew and
avoids paying for a from-scratch pretraining run.

The window was extended from 256 to **1,024** tokens and the depth to **37
blocks**, resulting in **500,837,376 parameters**.

## 2. The book corpus

Extraction accepted EPUB, MOBI, PDF, PRC, and TXT. The final report records:

| Item | Training | Validation |
|---|---:|---:|
| Books | 17,917 | 195 |
| Excerpts | 1,714,031 | 19,677 |
| Characters | 8,056,239,994 | 93,427,135 |
| Words | 1,345,159,819 | 15,461,846 |

The process:

1. **Extraction**: 19,865 candidates; 18,367 finished OK. 1,392 were rejected
   for language or missing text; 94 for short text; 12 for file errors.
2. **Cleaning**: whitespace normalization, removal of conversion junk, splitting
   into excerpts.
3. **Deduplication**: 255 duplicate books and 66,016 duplicate excerpts removed.
4. **Split by book**: the same book never appears in training and validation.
5. **DjVu supplement**: 219 additional excerpts passed the language, duplicate,
   and leakage filters; the total became **1,714,250 training excerpts**.

The corpus is **not published** in this repository for copyright reasons. What
is published is the format and the pipeline so you can build your own.

## 3. Continued pretraining

Pretraining used:

| Hyperparameter | Value |
|---|---|
| Starting model | 235M FP32 base |
| Target depth | 37 blocks |
| Context | 1,024 |
| Epochs | 1 |
| Batch | 8 |
| Gradient accumulation | 8 |
| LR | 7e-5 |
| Precision | BF16 compute, FP32 weights |
| Optimizer | AdamW, weight decay 0.01 |
| Steps | 52,985 |
| Windows | 3,390,993 |
| Useful tokens | 1,955,034,788 |
| Time | 72,710 s (~20.2 h) |
| GPU | RTX 5090 32 GB |

Tokenization produced **3,390,993 windows** of 1,024 tokens, with a 128-token
overlap so the causal prediction is not cut in the middle. The corpus was
tokenized in **757 s** with 20 workers.

Final validation:

| Validation | Loss per token |
|---|---:|
| Prose | **2.9770** |
| General dialogue | 4.0073 |
| Memory dialogue | 3.9960 |

Prose improved a lot; dialogue was still raw, as expected before SFT.

## 4. SFT v1 and v2

The initial SFT corpus had **6,233 examples**:

| Category | Examples |
|---|---:|
| Conversation | 4,200 |
| Tasks | 900 |
| Memory | 640 |
| Factual | 400 |
| Identity | 93 |

The format is `messages` (a list of `user`/`assistant` turns) with a mask on
user turns. In memory examples, `last_assistant_only=true` supervises only the
last answer, so the model learns to answer the current question without
repeating the fact from the previous prompt.

v1 trained for 1 epoch: 78 s, 195 steps. Validation: **2.7946 / 0.8714 /
3.2484**.

v2 added **1,000 corrected examples** (memory, preference correction, identity,
conversation, and uncertainty), totaling **7,233**. It trained in 88 s.
Validation: **2.7995 / 0.8375 / 3.2573**.

v2 was chosen over v1 because, despite the technical tie, it introduced itself
as “Athena” instead of “Maria, mother of Jesus”. Aggregate loss does not capture
everything.

## 5. SFT v3: more data and overfitting

v3 added **10,000 new examples** to the original 6,233:

| Category | Examples |
|---|---:|
| Memory | 3,000 |
| Conversation | 2,000 |
| Correction | 2,000 |
| Tasks | 1,000 |
| Identity | 1,000 |
| Uncertainty | 500 |
| Short reasoning | 500 |

It trained for **2 epochs** at LR 1e-5, batch 8 × accum 4.

| Epoch | General | Memory | Prose |
|---|---:|---:|---:|
| 1 | **2.7744** | **0.6740** | **3.3165** |
| 2 | 2.8690 | 0.7181 | 3.3997 |

Epoch 2 overfit on all three metrics. Epoch 1 became the **memory fallback**:
in the two-turn test, it was the only one that answered “Neco, 46 anos”
correctly in FP32.

## 6. v4: on-policy corrections

v4 started from v3 epoch 1. The idea was to generate data from the model's own
errors instead of writing everything by hand:

1. **Questions**: 10,000 synthetic questions in five categories
   (identity/persona 3,000, memory 3,000, conversation 2,000, tasks 1,000,
   opinion/prose 1,000), generated by a larger model via the `agy` CLI
   (Gemini 3.8 Flash High).
2. **Raw answers**: local Athena v3 ran on each question in Q80/FP32 with a
   fixed seed.
3. **Correction**: the larger model received the question and the raw answer
   and wrote the answer Athena *should* have given, keeping the persona, the
   length (1–3 sentences, median ~100–130 characters), and the original
   question.
4. **Validation**: every line passed schema, role, mask, duplicate, validation
   leakage, language, length, and real-token checks with the tokenizer.
5. **Preparation**: behavior categories (identity, conversation, tasks,
   opinion) were repeated 3×; memory stayed 1× so the memory template was not
   amplified.
6. **Replay**: 16,233 examples from previous versions were kept to avoid
   catastrophic forgetting.
7. **Training**: 40,233 examples, 1 epoch, LR 1e-5, batch 8 × accum 4, 721 s.

The sweep tested three variants:

| | Replay | Corrections | LR | Examples | Time |
|---|---|---:|---:|---:|---:|
| A | 16,233 | 1× (10,000) | 1e-5 | 26,233 | 466 s |
| **B** | 16,233 | 3× behavior, 1× memory | 1e-5 | 40,233 | 721 s |
| C | 16,233 | 3× behavior, 1× memory | 5e-6 | 40,233 | 698 s |

Validation:

| | v3 | A | **B** | C |
|---|---:|---:|---:|---:|
| General | **2.7744** | 2.8546 | 2.9018 | 2.8792 |
| Memory | 0.6740 | **0.6548** | 0.7419 | 0.7242 |
| Prose | **3.3165** | 3.4182 | 3.4538 | 3.4172 |

B won on qualitative samples: shorter answers, more human conversation,
following tasks (“first sentence of a story…”). The choice was for
naturalness, **not loss**. The cost: v4-B is worse at two-turn factual memory.
In `mem-01`, v3 answered “Neco, 46 anos”; v4-B answered “Neco! Só chamando de
Nego…” and Q80 got the age wrong.

That contradiction was recorded: v4-A's memory loss was better than v3's, but
free generation said otherwise. The sample is small (n=4) and loss is
teacher-forced, not generation. The next step would be a two-turn memory
corpus, not another epoch.

## 7. Export and quantization

The PyTorch checkpoint is exported to the llama2.c format with
`scripts/llama2c_io.py`:

- FP32: 1.9 GB.
- Q80: int8 quantization with group 64, FP32 scales, 256-byte header, shared
  classifier, ~508 MB.

Quantization is done by `scripts/export_q80.py`. Q80 was validated against FP32
with fixed logits and C unit tests. The quality drop is small in prose but
noticeable in factual memory.

## 8. Engine, chat, and WebUI

The engine comes from llama2.c and was extended:

- repetition penalty and n-gram blocking on the current turn;
- `sft` (turns) and native `chat` modes;
- token-file prompt (`-I`) so Python and C use exactly the same sequence;
- streaming with reset (`0x1e`) when an attempt fails;
- automatic FP32/Q80 detection by magic;
- header and size validation to avoid reading garbage;
- Q80 with group 64 and `shared_classifier`.

The Python chat builds context the same way as training: BOS + content + EOS
per turn, with no role strings. When the window fills, whole old pairs are
dropped. The WebUI exposes this with SSE streaming and a comparison tab that
uses the same seed for both models.

## 9. Mistakes, fixes, and lessons

- **v3 epoch 2 overfit**: one more epoch made general, memory, and prose worse.
  Epoch 1 stayed.
- **Q80 degrades memory**: v3 Q80 answered “Neco, 16 aninhos” where FP32 got
  “Neco, 46 anos”. For facts, use FP32.
- **Loss is not everything**: v2 beat v1 on identity, not loss; v4-B beat v3 on
  naturalness, not loss.
- **The corpus is the bottleneck**: the 500M architecture is not the limit; the
  short, synthetic SFT corpus is.
- **Tokenizer**: newlines, tabs, `…`, and emoji had to be handled the same way
  in C and Python. There is a test comparing both.
- **Resume**: the checkpoint saves step, epoch, batch, RNG, corpus hash, and
  tokenizer hash. Without that, resuming a long run is a lottery.
- **Two-turn memory**: the v3/v4 memory corpus put the fact in the question
  itself, which teaches “repeat the fact from the sentence” more than “recall
  across turns”. That is the main technical debt.

## 10. What I would do differently

1. Have a two-turn memory corpus from v3 onward.
2. Evaluate free generation with more samples instead of choosing on n=4.
3. Separate the behavior corpus from the factual corpus from the start.
4. Measure perplexity per category, not just aggregate loss.
5. Publish the tokenizer and format from the first version so reproducibility
   does not depend on opaque binaries.

## Base project

The C engine, weight format, and training inspiration come from **babyllama.c**
— Andrej Karpathy's [`llama2.c`](https://github.com/karpathy/llama2.c), which
trains a “baby Llama 2” in PyTorch and runs it in a single C file.
[`EN10/BabyLlama`](https://github.com/EN10/BabyLlama) was also a reference for
small-model training.

The Portuguese corpus, the 16-to-37 block expansion, turn-based SFT, on-policy
corrections, Q80, the WebUI, tests, and docs are this project's contribution.
