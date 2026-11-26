# Arquitetura

## 1. Modelo

A Athena é um transformer decoder-only no estilo Llama 2, com 500.837.376
parâmetros.

| Campo | Valor |
|---|---|
| `dim` | 1024 |
| `hidden_dim` | 2752 |
| `n_layers` | 37 |
| `n_heads` | 16 |
| `n_kv_heads` | 16 |
| `head_size` | 64 |
| `vocab_size` | 32000 |
| `seq_len` | 1024 |
| Normalização | RMSNorm (`eps=1e-5`) |
| Ativação | SwiGLU (`w2(silu(w1(x)) * w3(x))`) |
| Posição | RoPE, theta 10000 |
| Saída | embedding atado (`tok_embeddings.weight = output.weight`) |

O modelo base — treinado do zero pelo autor — tinha 16 blocos. Para chegar a
37, o `scripts/finetune.py` usa `expand_depth`: cada bloco original é mantido e
blocos clonados são inseridos com `wo` e `w2` zerados. Como as duas conexões
residuais do bloco clonado começam em zero, a função do modelo não muda no
passo zero; o pré-treino seguinte aprende a usar a profundidade extra.

Conta aproximada de parâmetros:

- embedding: `32000 × 1024` = 32,8M
- por bloco: atenção `4 × 1024²` = 4,19M; MLP `3 × 1024 × 2752` = 8,45M;
  normas = 2K → ~12,65M
- 37 blocos: ~468M
- norma final: 1K
- total: ~500,8M

## 2. Formato dos pesos

### FP32 (`run`)

Layout do llama2.c:

```
Config: 7 int32 (dim, hidden_dim, n_layers, n_heads, n_kv_heads, vocab_size, seq_len)
token_embedding_table: vocab_size × dim
rms_att_weight:        n_layers × dim
wq:                    n_layers × dim × dim
wk:                    n_layers × dim × kv_dim
wv:                    n_layers × dim × kv_dim
wo:                    n_layers × dim × dim
rms_ffn_weight:        n_layers × dim
w1:                    n_layers × dim × hidden_dim
w2:                    n_layers × hidden_dim × dim
w3:                    n_layers × dim × hidden_dim
rms_final_weight:      dim
freq_cis_real:         seq_len × head_size / 2
freq_cis_imag:         seq_len × head_size / 2
wcls:                  = token_embedding_table (atado)
```

`scripts/llama2c_io.py` lê e escreve esse formato. O arquivo FP32 da Athena tem
1,9 GB.

### Q80 (`runq`)

O Q80 é uma quantização int8 com grupo de 64 pesos:

- header de 256 bytes:
  - magic `0x616b3432` (`"24ka"` em little-endian)
  - versão 2
  - 7 int32 de configuração
  - `shared_classifier = 1`
  - `group_size = 64`
- tensores de norma em FP32
- pesos lineares em int8 + uma escala FP32 por grupo de 64
- `wcls` reaproveita o embedding quantizado

O arquivo Q80 tem ~508 MB. A engine detecta o formato pelos 4 primeiros bytes
(`24ka` → `runq`; caso contrário → `run`).

## 3. Tokenizer

`tokenizer.bin` é um BPE de 32.000 tokens no formato do llama2.c:

```
uint32 max_token_length
para cada token:
  float score
  uint32 length
  bytes  texto
```

Detalhes importantes do vocabulário da Athena:

- `bos_id = 1`, `eos_id = 2`, `unk_id = 0`.
- Alguns tokens de byte (`<0xNN>`) existem em IDs 3..258; o tokenizer Python
  monta o mapa `byte -> id` e o decode intercala esses bytes com os pedaços
  normais.
- O prefixo "dummy" (espaço) é adicionado antes do texto, como no llama2.c.
- Quebras de linha e tabs consecutivas viram um espaço; `…` vira três pontos;
  emoji ausente vira `unk`.
- O mesmo encode é usado no C e no Python; há teste comparando os dois.

O chat não injeta strings como `"User:"` ou `"Athena:"`. Cada turno é
codificado como `BOS + conteúdo + EOS`, e só os turnos do assistente recebem
label no treino (ou só o último, quando `last_assistant_only=true`).

## 4. Sampling

Flags da engine:

| Flag | Função |
|---|---|
| `-t` | temperatura |
| `-p` | top-p (nucleus) |
| `-k` | top-k |
| `-a` | min-p |
| `-g` | tamanho do bloqueio de n-gramas |
| `-r` | penalidade de repetição |
| `-l` | janela da penalidade de repetição |
| `-Q` | modo de quantização do prompt (0 = padrão) |
| `-s` | seed |
| `-e` | resposta curta |
| `-n` | janela total |
| `-N` | máximo de tokens novos |
| `-m` | modo: `sft`, `chat` ou `generate` |
| `-i` | prompt em texto |
| `-I` | prompt em arquivo de tokens int32 |
| `-z` | caminho do tokenizer |
| `-S` | streaming (`1` = emite tokens) |
| `-A` | modo comparação (uma tentativa) |

A penalidade de repetição e o bloqueio de n-gramas valem para os tokens
gerados no turno atual. O prompt e o histórico continuam disponíveis para a
atenção, o que permite reutilizar nomes e expressões do usuário.

## 5. Chat e contexto

`scripts/conversation.py` implementa o empacotamento:

1. A mensagem atual é codificada com BOS/EOS.
2. O orçamento é `janela - reserva`, com reserva de até 64 tokens para a
   resposta.
3. Pares antigos (usuário + assistente) são incluídos de trás para frente
   enquanto couberem; pares inteiros são descartados juntos.
4. O primeiro token da resposta vem do logit da última posição da entrada.

`scripts/athena_runtime.py` executa a engine via `subprocess`, lê o stdout em
streaming, separa eventos com o byte `0x1e` (reset quando uma tentativa falha)
e devolve estatísticas: tokens de saída, tok/s, segundos, pares incluídos e
omitidos.

## 6. WebUI

`webui/server.py` é um `ThreadingHTTPServer` da biblioteca padrão, sem Flask
ou Node:

- `GET /` e `/app.js`: frontend estático.
- `GET /api/models`: catálogo de modelos instalados e opções de sampling.
- `POST /api/chat`: streaming por SSE.
- `POST /api/compare`: dois modelos, mesmo prompt e mesma seed, uma tentativa
  cada, sem histórico.
- `GET /api/admin/log`: histórico de gerações, somente se
  `LLM_ADMIN_PASSWORD` estiver definido.

Variáveis de ambiente:

| Variável | Padrão | Uso |
|---|---|---|
| `LLM_HOST` | `127.0.0.1` | interface de escuta |
| `LLM_PORT` | `8080` | porta |
| `LLM_TIMEOUT` | `300` | timeout por geração (s) |
| `LLM_ADMIN_PASSWORD` | vazio | habilita o log administrativo |

A WebUI usa um semáforo de 1 para evitar duas gerações simultâneas na CPU.

## 7. Estrutura de código

| Arquivo | Papel |
|---|---|
| `run.c` | forward FP32, sampling, CLI, chat nativo |
| `runq.c` | forward Q80, quantização, sampling |
| `engine_tokenizer.h` | BPE compartilhado |
| `engine_checks.h` | validação de header/tamanho |
| `engine_generate.h` | loop de geração e penalidades |
| `engine_chat.h` | turnos e memória do chat nativo |
| `engine_cli.h` | parsing de argumentos |
| `scripts/model.py` | transformer PyTorch |
| `scripts/finetune.py` | treino/retomada/exportação |
| `scripts/pretok.py` | tokenização em memmap |
| `scripts/llama2c_io.py` | leitura/escrita do formato |
| `scripts/export_q80.py` | quantização |
| `scripts/conversation.py` | empacotamento de contexto |
| `scripts/athena_runtime.py` | ponte Python ↔ engine |
| `webui/server.py` | HTTP/SSE |
