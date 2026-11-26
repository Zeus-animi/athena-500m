# Reproduzindo

Há três níveis de reprodução:

1. **Rodar** os modelos publicados (só engine + pesos).
2. **Re-treinar** a partir do checkpoint base de 235M (treinado do zero pelo
   autor) e do corpus original (o corpus não é público; você precisa do seu).
3. **Treinar do zero** com um modelo base aleatório e o seu corpus.

## 0. Ambiente

```bash
sudo apt install build-essential python3 python3-venv zstd
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

Para treinar em GPU, instale o PyTorch com CUDA conforme a sua placa. O código
foi testado com PyTorch 2.14 e CUDA 13.2 em uma RTX 5090.

```bash
make                 # compila run (FP32) e runq (Q80)
make test            # testes C + Python (pula testes que exigem pesos)
```

## 1. Rodar os modelos publicados

```bash
./scripts/baixar_modelos.sh          # lista o que falta/está instalado
./scripts/baixar_modelos.sh v4b-q80  # baixa e confere SHA-256

./pergunta.sh "Quem é você?"
./llm.sh --chat
./llm.sh --web                       # http://127.0.0.1:8080
```

Para escolher outro modelo:

```bash
MODEL=v3-fp32 ./pergunta.sh "Meu nome é Neco e tenho 46 anos. Qual é o meu nome e a minha idade?"
./testar_modelos.sh "Quem é você?"
./llm.sh --list-models
```

## 2. Re-treinar a partir do base 235M

### 2.1. Preparar o corpus

O pipeline espera JSONL com um objeto por linha. Para prosa:

```json
{"text": "Um parágrafo do seu corpus..."}
```

Para SFT:

```json
{"messages": [
  {"role": "user", "content": "Pergunta"},
  {"role": "assistant", "content": "Resposta"}
], "last_assistant_only": true}
```

`last_assistant_only` é opcional; quando `true`, só a última resposta do
assistente recebe label. Veja [`DADOS.md`](DADOS.md) e os arquivos em
`exemplos/`.

Separe por livro/documento, nunca misture o mesmo documento em treino e
validação. O split do projeto original foi por `book_id`.

### 2.2. Tokenizar

```bash
# prosa de treino (gera x.dat/y.dat/tokens.meta.json ao lado do JSONL)
python3 scripts/pretok.py dados/meu_corpus/train.jsonl 8 \
  --seq_len 1024 --tokenizer tokenizer.bin

# validação de prosa
python3 scripts/pretok.py dados/meu_corpus/valid.jsonl 4 \
  --seq_len 1024 --tokenizer tokenizer.bin
```

O `pretok.py`:
- escreve `x.dat`/`y.dat` em int16;
- usa `-1` como “não supervisionado”;
- guarda `data_sha256` e `tokenizer_sha256` no `tokens.meta.json`;
- é retomável: se o hash e o `seq_len` baterem, o treino lê o memmap direto.

### 2.3. Pré-treino continuado

```bash
python3 scripts/finetune.py \
  --model modelos-235m/athena-235m-fp32.bin \
  --layers 37 --seq_len 1024 \
  --data dados/meu_corpus/train.jsonl \
  --val_data "prosa=dados/meu_corpus/valid.jsonl" \
  --val_data "dialogo=dados/sft/valid.jsonl" \
  --out_dir checkpoints/pretreino \
  --epochs 1 --batch_size 8 --grad_accum 8 --lr 7e-5 \
  --fp32_weights --crop_padding --workers 2 --save_every 1000 \
  --resume auto --tokenizer tokenizer.bin \
  --device cuda --dtype bfloat16
```

O `--layers 37` faz a expansão de profundidade. O `--resume auto` retoma do
último checkpoint em `--out_dir`; para começar de novo, use outro diretório ou
apague o `latest.json`.

Se a GPU não tiver memória suficiente, reduza `--batch_size` e aumente
`--grad_accum` para manter o batch efetivo. O script não usa FSDP/DeepSpeed.

### 2.4. SFT

```bash
python3 scripts/pretok.py dados/sft/train.jsonl 8 \
  --seq_len 1024 --tokenizer tokenizer.bin

python3 scripts/finetune.py \
  --model checkpoints/pretreino/final_model_sft.bin \
  --layers 37 --seq_len 1024 \
  --data dados/sft/train.jsonl \
  --val_data "dialogo=dados/sft/valid.jsonl" \
  --val_data "prosa=dados/meu_corpus/valid.jsonl" \
  --out_dir checkpoints/sft \
  --epochs 1 --batch_size 32 --grad_accum 1 --lr 3e-5 \
  --fp32_weights --crop_padding --workers 2 --save_every 200 \
  --resume auto --tokenizer tokenizer.bin \
  --device cuda --dtype bfloat16
```

A validação de diálogo separa automaticamente `geral` e `memória` quando o
JSONL tem `last_assistant_only`. A validação de prosa é um JSONL `{"text": ...}`
já tokenizado (ou o script tokeniza lazy, mas fica mais lento).

### 2.5. Exportar e quantizar

```bash
mkdir -p modelos-v4
cp checkpoints/sft/final_model_sft.bin modelos-v4/meu-modelo-fp32.bin
python3 scripts/export_q80.py \
  modelos-v4/meu-modelo-fp32.bin \
  modelos-v4/meu-modelo-q80.bin
```

Para usar os lançadores, registre o modelo em `scripts/modelos.py` (dicionário
`MODEL_IDS`) ou passe o caminho direto:

```bash
./runq modelos-v4/meu-modelo-q80.bin -z tokenizer.bin -t 0.7 -p 0.9 -k 40 \
  -n 128 -i "Quem é você?"
```

## 3. Treinar do zero (smoke test)

Para validar o pipeline sem o base de 235M e sem corpus grande, crie um modelo
base aleatório pequeno e use os exemplos sintéticos:

```bash
mkdir -p /tmp/athena-smoke
cp exemplos/prosa_exemplo.jsonl exemplos/sft_exemplo.jsonl /tmp/athena-smoke/

python3 scripts/criar_modelo_base.py \
  --dim 128 --hidden-dim 352 --layers 2 --heads 4 --kv-heads 4 \
  --vocab-size 32000 --seq-len 64 --out /tmp/athena-smoke/base.bin

python3 scripts/pretok.py /tmp/athena-smoke/prosa_exemplo.jsonl 1 \
  --seq_len 64 --tokenizer tokenizer.bin

python3 scripts/finetune.py \
  --model /tmp/athena-smoke/base.bin \
  --layers 4 --seq_len 64 \
  --data /tmp/athena-smoke/prosa_exemplo.jsonl \
  --out_dir /tmp/athena-smoke/pre \
  --epochs 1 --batch_size 1 --grad_accum 1 --lr 1e-3 \
  --workers 0 --max_steps 2 --device cpu --dtype float32 \
  --tokenizer tokenizer.bin

python3 scripts/finetune.py \
  --model /tmp/athena-smoke/pre/final_model_sft.bin \
  --layers 4 --seq_len 64 \
  --data /tmp/athena-smoke/sft_exemplo.jsonl \
  --out_dir /tmp/athena-smoke/sft \
  --epochs 1 --batch_size 1 --grad_accum 1 --lr 1e-3 \
  --workers 0 --max_steps 2 --device cpu --dtype float32 \
  --tokenizer tokenizer.bin

python3 scripts/export_q80.py \
  /tmp/athena-smoke/sft/final_model_sft.bin /tmp/athena-smoke/smoke-q80.bin
```

O `pretok.py` grava `x.dat`/`y.dat` ao lado do JSONL de entrada; por isso o
exemplo copia os arquivos para `/tmp` antes de tokenizar.

O modelo aleatório não vai conversar bem — o objetivo é provar que dados,
máscara, treino, checkpoint, exportação e quantização funcionam de ponta a
ponta. Para um modelo real, use um base compatível e um corpus grande.

## 4. Avaliar

```bash
python3 scripts/avaliar_modelo.py \
  --model modelos-v4/athena-500m-1024-v4b-fp32.bin \
  --out avaliacoes/meu-modelo.jsonl \
  --threads 4 --max-tokens 96 --seed 1234

python3 scripts/comparar_avaliacoes.py \
  avaliacoes/v3_20.jsonl avaliacoes/meu-modelo.jsonl \
  --rotulos "v3" "meu modelo" \
  --out avaliacoes/COMPARACAO.md
```

A bateria fixa tem 23 prompts em cinco categorias (identidade, memória,
tarefas, prosa e conversa). A memória usa dois turnos. A mesma seed é usada
para todos os modelos.

## 5. Correções on-policy (opcional)

O pipeline da v4 está em `scripts/v4_pipeline.py`. Ele depende de uma CLI
externa `agy` (usada com Gemini 3.8 Flash High) para gerar perguntas e corrigir
respostas. Sem essa CLI, você pode:

- gerar as perguntas com qualquer modelo;
- rodar a Athena local para obter as respostas cruas;
- corrigir manualmente ou com outro modelo;
- validar com `scripts/validar_sft_novo.py`;
- montar o corpus com `scripts/preparar_correcoes_v4.py`.

Fluxo:

```bash
python3 scripts/v4_pipeline.py questions --category conversa --count 250
python3 scripts/v4_pipeline.py answers
python3 scripts/v4_pipeline.py correct --chunk 25
python3 scripts/v4_pipeline.py validate
python3 scripts/preparar_correcoes_v4.py --repeat 3 \
  --out dados/sft_v4/correcoes.jsonl
```

O `treinar_v4.sh` concatena replay + correções, tokeniza e treina. Ajuste os
caminhos e o `BASE` para o seu checkpoint.

## 6. Dicas de reprodutibilidade

- Fixe `--seed` no treino e no sampling.
- Guarde o SHA-256 do corpus e do tokenizer; o checkpoint já grava os dois.
- Não misture o mesmo livro/documento entre treino e validação.
- Use `--resume auto` e não sobrescreva o diretório de saída.
- Exporte o FP32 antes de quantizar; o Q80 é derivado, não é fonte de verdade.
- Compare logits do FP32 e do Q80 com `scripts/benchmark_engine.py` antes de
  publicar um modelo.
