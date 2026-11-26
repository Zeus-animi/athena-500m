# Athena 500M — v1.0

> **Status:** Q80 (v4-B, v3, v2) e o base 235M já estão disponíveis. Os três
> arquivos FP32 entram em seguida.
>
> **Status:** Q80 (v4-B, v3, v2) and the 235M base are available. The three
> FP32 files will follow.

**Português** · [English below](#english)

## O que é

A Athena 500M é uma LLM de 500.837.376 parâmetros em português brasileiro que
roda em CPU. Esta release reúne **todos os pesos** das versões v2, v3 e v4-B,
nos formatos FP32 e Q80 int8, além do modelo base de 235M — **também treinado
do zero por mim** — para quem quiser re-treinar do zero.

## Por que eu fiz isso

Eu não queria só mais um chatbot. Queria provar que dá para **treinar, ajustar
e rodar uma LLM em português** com hardware de consumidor e com código que uma
pessoa consegue ler. A Athena nasceu de um modelo base pequeno que eu mesmo
treinei, um monte de livros, uma GPU alugada por algumas horas e a teimosia de
entender cada etapa.

Se eu consegui com esse kit, outras pessoas também conseguem. Por isso a
engine, os scripts e a documentação estão no repositório. Os dados não estão,
por direitos autorais. A ideia é simples: **troque o corpus pelo seu e faça a
sua própria LLM**.

## Base

A engine em C, o formato dos pesos e a inspiração do treino vêm do
**babyllama.c** — o [`llama2.c`](https://github.com/karpathy/llama2.c) de
Andrej Karpathy. O [`EN10/BabyLlama`](https://github.com/EN10/BabyLlama) também
foi uma referência de treino pequeno.

## Arquivos

| Arquivo | Versão | Formato | Tamanho |
|---|---|---|---:|
| `athena-500m-1024-v4b-q80.bin` | v4-B (atual) | Q80 int8 | 508 MB |
| `athena-500m-1024-v4b-fp32.bin` | v4-B (atual) | FP32 | 1,9 GB |
| `athena-500m-1024-v3-q80.bin` | v3 época 1 | Q80 int8 | 508 MB |
| `athena-500m-1024-v3-fp32.bin` | v3 época 1 | FP32 | 1,9 GB |
| `athena-500m-1024-v2-q80.bin` | v2 | Q80 int8 | 508 MB |
| `athena-500m-1024-v2-fp32.bin` | v2 | FP32 | 1,9 GB |
| `athena-235m-base-fp32.bin.zst` | base 235M | FP32 comprimido | 420 MB |

Hashes SHA-256 e instruções de download: veja `MODELOS.md` no repositório.

## Como usar

```bash
git clone https://github.com/Zeus-animi/athena-500m.git
cd athena-500m
make
./scripts/baixar_modelos.sh v4b-q80
./llm.sh --ask "Quem é você?"
./llm.sh --web
```

## O que não está aqui

O corpus de livros, os JSONL de SFT/COT e os checkpoints `.pt` não são
publicados por direitos autorais/privacidade. O repositório traz o formato, o
pipeline e os números agregados para você montar o seu próprio corpus.

## Licença

Código: MIT. Engine derivada do llama2.c (MIT). Verifique a procedência do
modelo base antes de uso comercial dos pesos.

---

## English

### What this is

Athena 500M is a 500,837,376-parameter Brazilian Portuguese LLM that runs on
CPU. This release contains **all weights** for v2, v3, and v4-B in FP32 and
Q80 int8, plus the 235M base model — **also trained from scratch by me** — for
retraining.

### Why I built this

I did not want another chatbot. I wanted to prove that you can **train,
fine-tune, and run a Portuguese LLM** on consumer hardware with code a single
person can read. Athena started from a small base model I trained myself, a
pile of books, a rented GPU for a few hours, and the stubbornness to understand
every step.

If I could do it with this kit, so can you. That is why the engine, scripts, and
docs are in the repository. The data is not, because of copyright. The idea is
simple: **swap the corpus for yours and build your own LLM**.

### Base

The C engine, weight format, and training inspiration come from **babyllama.c**
— Andrej Karpathy's [`llama2.c`](https://github.com/karpathy/llama2.c).
[`EN10/BabyLlama`](https://github.com/EN10/BabyLlama) was also a reference for
small-model training.

### Files

Same table above: v4-B/v3/v2 in Q80 and FP32, plus the compressed 235M base.

### What is not here

The book corpus, SFT/COT JSONL, and `.pt` checkpoints are not published for
copyright/privacy reasons. The repository provides the format, pipeline, and
aggregate numbers so you can build your own corpus.

### License

Code: MIT. Engine derived from llama2.c (MIT). Check the base model provenance
before commercial use of the weights.
