# Athena 500M

**Português** · [English](README.en.md)

**Um LLM de 500 milhões de parâmetros em português brasileiro que roda em CPU**,
com engine de inferência em C (FP32 e int8), pipeline de treino em PyTorch,
CLI, WebUI local e harness de avaliação.

**Nada de modelo pronto:** o modelo base de 235M também foi treinado do zero
por mim (16 blocos, dim 1024, vocab 32k, janela 256). Em cima dele, fiz
pré-treino continuado em ~8 GB de texto de livros, três gerações de SFT e uma
rodada de correções *on-policy* (v4). A engine é derivada do
[llama2.c](https://github.com/karpathy/llama2.c) e não precisa de GPU para
conversar.

> **Pesos, corpus e dados de SFT/COT não ficam neste repositório.** Os pesos
> são distribuídos em [Releases](https://github.com/Zeus-animi/athena-500m/releases)
> e os corpora não são publicados por direitos autorais/privacidade. Veja
> [`docs/DADOS.md`](docs/DADOS.md) para o formato e como usar o seu próprio
> corpus.

## Por que eu fiz isso

Eu não queria só mais um chatbot. Queria provar que dá para **treinar,
ajustar e rodar uma LLM em português** com hardware de consumidor e com código
que cabe na cabeça de uma pessoa.

A Athena nasceu de um modelo base pequeno que eu mesmo treinei, um monte de
livros, uma GPU alugada por algumas horas e a teimosia de entender cada etapa. Não tem mágica: tem
tokenizer, máscara de loss, checkpoint, quantização e muita avaliação. Se eu
consegui com esse kit, outras pessoas também conseguem.

Por isso a engine, os scripts e a documentação estão aqui. Os dados não estão,
por direitos autorais. A ideia é simples: **troque o corpus pelo seu e faça a
sua própria LLM**. Não precisa ser a Athena, não precisa ser em português e não
precisa ser 500M. Precisa ser sua.

## Base

Este projeto não começou do zero. A engine em C, o formato dos pesos e a
inspiração do treino vêm do **babyllama.c** — o [`llama2.c`](https://github.com/karpathy/llama2.c)
de Andrej Karpathy, que mostra como treinar um "baby Llama 2" em PyTorch e
rodá-lo em um único arquivo C. O [`EN10/BabyLlama`](https://github.com/EN10/BabyLlama)
também foi uma referência de treino pequeno.

O que é meu: o treino do modelo base de 235M, o corpus em português, a
expansão de 16 para 37 blocos, o SFT em turnos, as correções on-policy, o Q80,
a WebUI, os testes e a documentação.

![WebUI da Athena em modo conversa](docs/screenshots/webui-chat.jpeg)

> **Bons takes:** testei os seis modelos com a mesma seed e escolhi as melhores
> respostas de identidade, tarefa criativa, prosa, empatia e memória. Veja
> [`docs/MELHORES_TAKES.md`](docs/MELHORES_TAKES.md).

## Estado atual

| Item | Valor |
|---|---|
| Parâmetros | 500.837.376 |
| Arquitetura | Llama 2 style: 37 blocos, dim 1024, 16 heads, SwiGLU, RoPE, RMSNorm, weight tying |
| Vocabulário | 32.000 tokens (BPE) |
| Janela | 1.024 tokens |
| Pesos | FP32 (1,9 GB) e Q80 int8 grupo 64 (508 MB) |
| Inferência | CPU, C99 + OpenMP, `run` (FP32) e `runq` (Q80) |
| Velocidade observada | ~12–17 tok/s em Q80 com 2 threads (CPU desktop) |
| Modelo atual | **v4-B** (escolhido por naturalidade) |
| Fallback | **v3 época 1** (melhor memória de dois turnos no teste qualitativo) |

![Comparação v3 × v4-B na WebUI](docs/screenshots/webui-compare.jpeg)

## Melhores takes

Teste completo dos seis modelos em [`docs/MELHORES_TAKES.md`](docs/MELHORES_TAKES.md).
A memória de dois turnos e a comparação de empatia ficaram assim:

![Memória de dois turnos no v4-B Q80](docs/screenshots/webui-memoria.jpeg)

![v3 FP32 × v4-B FP32 em conversa empática](docs/screenshots/webui-empatia.jpeg)

## Início rápido

### 1. Compilar a engine

Requisitos: Linux, `gcc`, `make`, `python3` (3.10+).

```bash
git clone https://github.com/Zeus-animi/athena-500m.git
cd athena-500m
make
```

Isso gera `run` (FP32) e `runq` (Q80). A engine usa `mmap`, então os pesos não
são copiados inteiros para a RAM.

### 2. Baixar os pesos

Os pesos ficam nos Releases. O script baixa, confere o SHA-256 e coloca no
caminho que os lançadores esperam:

```bash
./scripts/baixar_modelos.sh v4b-q80      # 508 MB, o mais rápido
./scripts/baixar_modelos.sh v3-q80       # 508 MB, fallback de memória
./scripts/baixar_modelos.sh v4b-fp32     # 1,9 GB, precisão
./scripts/baixar_modelos.sh base-235m    # 420 MB comprimido, para re-treinar
```

Sem argumento, o script lista o que está instalado. Também é possível baixar
manualmente e colocar em `modelos-v4/`, `modelos-v3/`, etc.

### 3. Conversar

```bash
./llm.sh                     # menu interativo
./llm.sh --ask "Quem é você?"
./llm.sh --chat              # chat com memória no terminal
./llm.sh --web               # http://127.0.0.1:8080
```

Ou direto:

```bash
./pergunta.sh "O que é fotossíntese?"
MODEL=v3-q80 ./pergunta.sh "Meu nome é Neco e tenho 46 anos. Qual é o meu nome e a minha idade?"
python3 -m scripts.chat_cli --model q80
```

A WebUI tem duas abas: **Conversa** (memória de contexto) e **Comparar**
(mesmo prompt e mesma seed em dois modelos, sem histórico). A aba de
configurações expõe temperatura, top-p, top-k, min-p, repetição, seed, threads
e limite de tokens.

## Como o projeto funciona

```mermaid
graph LR
    A[Livros EPUB/MOBI/PDF/TXT] --> B[Extração, limpeza e dedup]
    B --> C[Pré-tokenização<br/>1,955B tokens]
    C --> D[Pré-treino<br/>500M, 37 blocos]
    D --> E[SFT v1<br/>6.233 exemplos]
    E --> F[SFT v2<br/>+1.000 correções]
    F --> G[SFT v3<br/>+10.000 novos]
    G --> H[Perguntas + respostas da v3]
    H --> I[Correção on-policy<br/>+10.000 exemplos]
    I --> J[v4-B<br/>40.233 exemplos]
    J --> K[Export FP32]
    K --> L[Quantização Q80 int8]
    L --> M[run / runq em C]
    M --> N[CLI + WebUI]
```

### Engine de inferência

- `run.c` lê o formato FP32 do llama2.c (7 ints de configuração + tensores).
- `runq.c` lê o formato Q80: header de 256 bytes, scales FP32 por grupo de 64
  pesos e int8; `shared_classifier` reaproveita o embedding na saída.
- Sampling: temperatura, top-p, top-k, min-p, penalidade de repetição,
  bloqueio de n-gramas e seed determinística.
- Chat: os turnos são montados no mesmo formato do SFT (BOS + conteúdo + EOS
  por turno), sem injetar texto de papel. O contexto descarta pares antigos
  inteiros quando a janela enche.
- A WebUI usa SSE para streaming e roda uma geração por vez (semáforo), com
  timeout configurável por `LLM_TIMEOUT`.

### Treino

O pipeline é PyTorch puro, sem framework de terceiros:

1. `scripts/pretok.py` tokeniza JSONL em memmaps `x.dat`/`y.dat` (int16),
   com máscara `-1` nos tokens não supervisionados.
2. `scripts/finetune.py` carrega um checkpoint llama2.c, opcionalmente expande
   a profundidade (`--layers 37`) clonando blocos com as projeções residuais
   zeradas, e treina com AdamW, cosine schedule, BF16 + pesos FP32 e retomada
   exata por checkpoint (passo, época, lote, RNG, posição no corpus).
3. `scripts/export_q80.py` quantiza o FP32 para Q80.
4. `scripts/avaliar_modelo.py` roda uma bateria fixa de 23 prompts, incluindo
   memória de dois turnos, e `scripts/comparar_avaliacoes.py` gera a tabela.

O passo a passo completo, com comandos, está em
[`docs/REPRODUZINDO.md`](docs/REPRODUZINDO.md).

## Resultados

Loss de validação por token (quanto menor, melhor):

| Versão | Diálogo geral | Diálogo memória | Prosa |
|---|---:|---:|---:|
| Base 235M | 2,8178 | 5,8171 | 5,4435 |
| Pré-SFT 500M | 4,0073 | 3,9960 | 2,9770 |
| SFT v1 (6.233) | 2,7946 | 0,8714 | 3,2484 |
| SFT v2 (7.233) | 2,7995 | 0,8375 | 3,2573 |
| **v3 época 1** (16.233) | **2,7744** | **0,6740** | 3,3165 |
| v3 época 2 | 2,8690 | 0,7181 | 3,3997 |
| v4-A | 2,8546 | 0,6548 | 3,4182 |
| **v4-B** (atual) | 2,9018 | 0,7419 | 3,4538 |
| v4-C | 2,8792 | 0,7242 | 3,4172 |

A v4-B **não** ganhou no loss. Ela foi escolhida pela naturalidade das respostas
(conversa curta, obedece a tarefas, texto menos descontrolado). O custo está
documentado: ela piora memória de fatos em dois turnos. Para memória, use
`MODEL=v3-fp32`.

Amostras completas: [`amostras/AMOSTRAS_20.md`](amostras/AMOSTRAS_20.md) e
[`entregas/sft_v4/DECISAO.md`](entregas/sft_v4/DECISAO.md).

## O que está e o que não está no repositório

| Incluído | Não incluído |
|---|---|
| Engine C, headers, Makefile, `tokenizer.bin` | Corpus de livros (~8 GB de texto) |
| Scripts de treino, exportação, avaliação e correção | JSONL de SFT/COT e correções |
| WebUI, CLI, testes | Checkpoints `.pt` e memmaps `x.dat`/`y.dat` |
| Documentação, métricas, logs de treino e amostras | Pesos `.bin` (ficam em Releases) |

Os dados originais incluem 17.917 livros de treino e 195 de validação,
1.714.031 trechos, 8,06 bilhões de caracteres e 1,345 bilhão de palavras.
Nada disso é redistribuído aqui. Para treinar, use um corpus próprio e
legalmente obtido — o formato está em [`docs/DADOS.md`](docs/DADOS.md).

## Estrutura

```
.
├── run.c / runq.c          engine FP32 e Q80
├── engine_*.h              tokenizer, sampling, chat, CLI
├── tokenizer.bin           vocabulário BPE de 32k
├── llm.sh / pergunta.sh    lançadores
├── scripts/                treino, exportação, avaliação, correções
├── webui/                  servidor HTTP + frontend
├── tests/                  testes C e Python
├── docs/                   arquitetura, reprodução, dados, avaliação
├── avaliacoes/             baterias e resultados
├── amostras/               amostras qualitativas
├── entregas/               logs e decisões por versão
└── exemplos/               JSONL sintético para testar o pipeline
```

## Documentação

- [`docs/ARQUITETURA.md`](docs/ARQUITETURA.md) — modelo, engine, formato dos
  pesos, tokenizer, sampling e WebUI.
- [`docs/COMO_FOI_FEITO.md`](docs/COMO_FOI_FEITO.md) — a história do projeto,
  com números, decisões, erros e lições.
- [`docs/HOW_WE_MADE_IT.en.md`](docs/HOW_WE_MADE_IT.en.md) — English version of
  the project story.
- [`docs/REPRODUZINDO.md`](docs/REPRODUZINDO.md) — como rodar e como treinar
  com o seu corpus.
- [`docs/DADOS.md`](docs/DADOS.md) — schema JSONL, tamanhos, limpeza e
  considerações de licença.
- [`docs/AVALIACAO.md`](docs/AVALIACAO.md) — bateria, métricas e leitura
  crítica dos resultados.
- [`docs/MODEL_CARD.md`](docs/MODEL_CARD.md) — ficha do modelo, uso pretendido
  e limitações.
- [`docs/MELHORES_TAKES.md`](docs/MELHORES_TAKES.md) — teste dos seis modelos,
  melhores respostas e falhas.
- [`docs/INFRAESTRUTURA.md`](docs/INFRAESTRUTURA.md) — GPU usada, tempos,
  memória e dicas de reprodução.

## Testes

```bash
make test
```

Roda os testes unitários da engine em C e 35 testes Python (tokenizer, máscara
de SFT, retomada de checkpoint, HTTP, WebUI e streaming). Testes que precisam
de pesos são pulados automaticamente se os arquivos não estiverem presentes.

## Limitações

- Modelo pequeno (500M): erra fatos, inventa detalhes e não é confiável para
  memória de longo prazo.
- A quantização Q80 degrada mais a memória factual do que o FP32.
- O corpus de SFT é sintético/curto; o gargalo da qualidade de conversa é o
  corpus, não a arquitetura.
- A v4-B foi escolhida por estilo, não por loss.
- A engine foi otimizada para x86-64 com `-march=native`; para portabilidade,
  use `make portable`.

## Licença e créditos

Código deste repositório: MIT (veja [`LICENSE`](LICENSE)).
A engine deriva do **llama2.c** de Andrej Karpathy; a licença original está em
[`THIRD_PARTY_NOTICES.md`](THIRD_PARTY_NOTICES.md).

Feito por [Zeus-animi](https://github.com/Zeus-animi).
