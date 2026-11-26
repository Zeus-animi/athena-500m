# Infraestrutura

## Hardware usado

| Item | Valor |
|---|---|
| GPU | NVIDIA GeForce RTX 5090, 32 GB |
| Driver | 615.71.09 |
| CUDA | 13.2 |
| PyTorch | 2.14.1+cu132 |
| Disco | 100 GB overlay (24 GB usados no pico) |
| CPU (inferência) | x86-64, 2 threads por padrão |
| Sistema | Linux |

O treino foi feito em uma instância GPU alugada. Os scripts não dependem de
nenhum provedor específico; qualquer máquina com CUDA e BF16 serve. Ajuste
`HOST`, `SSH_ARGS` e `DEST` nos scripts de envio.

## Tempos observados

| Etapa | Tempo |
|---|---:|
| Extração dos livros | ~9.003 s |
| Tokenização do corpus (20 workers) | 757 s |
| Pré-treino 500M (52.985 passos) | 72.710 s (~20,2 h) |
| SFT v1 (195 passos) | 78 s |
| SFT v2 (227 passos) | 88 s |
| SFT v3 época 1 | 148 s |
| SFT v3 época 2 | 564 s |
| v4-A | 466 s |
| v4-B | 721 s |
| v4-C | 698 s |
| Inferência Q80 (CPU, 2 threads) | ~12–17 tok/s |

Os tempos de SFT são curtos porque o corpus é pequeno (milhares de exemplos).
O gargalo é o pré-treino e a qualidade do corpus, não o tempo de SFT.

## Memória

- O pré-treino usou `--fp32_weights` com autocast BF16: pesos e AdamW em FP32,
  compute em BF16. Isso cabe em 32 GB com batch 8 e grad accumulation 8.
- Se faltar VRAM, reduza `--batch_size` e aumente `--grad_accum`; o batch
  efetivo é `batch_size × grad_accum`.
- O `--crop_padding` corta o padding à direita por minibatch, economizando
  compute quando as respostas são curtas.
- A inferência usa `mmap`; o Q80 de 508 MB não é copiado inteiro para a RAM.

## Disco

- Corpus bruto + extraído: vários GB.
- Memmaps `x.dat`/`y.dat`: ~2 bytes por token por arquivo (x e y), então o
  corpus de 1,955B tokens gera dezenas de GB. O projeto usou ~100 GB de disco
  no pico.
- Checkpoints `.pt`: ~5,6 GB cada (modelo + AdamW + RNG). O script mantém os
  últimos `--save_keep` (padrão 3) e apaga os antigos.
- Pesos finais: 1,9 GB FP32 e 508 MB Q80.

## Rede e envio para a GPU

Os scripts `scripts/subir_v4.sh` e `scripts/treinar_*.sh` são exemplos. Use
variáveis de ambiente, não valores fixos:

```bash
export HOST=root@seu-host
export SSH_ARGS="-i ~/.ssh/sua-chave -p 2222"
export DEST=/workspace/athena
bash scripts/subir_v4.sh
```

O envio típico leva scripts, tokenizer, base FP32, dados de SFT e validação.
O modelo domina o tamanho (~2 GB). Para baixar checkpoints grandes, use
`rsync --partial` ou o `scripts/baixar_paralelo.sh` (ajuste as variáveis de
host/chave).

## Compilação

```bash
make            # -Ofast -march=native -mtune=native -fopenmp -funroll-loops -flto
make portable   # -O3 -fopenmp, sem -march=native
make test       # C + Python
make sanitize   # ASan/UBSan nos testes de engine
```

`-march=native` gera binário otimizado para a máquina que compila. Para
distribuir um binário, compile com `make portable` ou distribua o código e
deixe o usuário compilar.

## WebUI

A WebUI é single-threaded por geração (semáforo 1) para não disputar CPU. Em
uma máquina com muitos núcleos, aumente `threads` nas configurações; o padrão
é 2. O timeout padrão é 300 s (`LLM_TIMEOUT`). Para expor na rede local:

```bash
LLM_HOST=0.0.0.0 ./llm.sh --web 8080
```

Não exponha a WebUI na internet sem autenticação; o log administrativo só é
habilitado com `LLM_ADMIN_PASSWORD`, mas a geração em si não tem login.

## Limitações de escala

- Não há tensor/pipeline parallelism, FSDP ou DeepSpeed. O código foi feito
  para um modelo de 500M em uma GPU.
- Para modelos maiores, o caminho é adaptar o `finetune.py` para
  `torch.distributed` ou usar outro framework; a engine C também precisaria de
  suporte a mais camadas/memória.
- O `-march=native` e o `-flto` priorizam velocidade, não portabilidade.
