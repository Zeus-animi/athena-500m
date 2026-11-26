# Athena 500M — v4-B (modelo atual)

> Os pesos não ficam no git. Baixe com `./scripts/baixar_modelos.sh v4b-q80`
> (ou `v4b-fp32`) antes de rodar os comandos abaixo.

Modelo de **500.837.376 parâmetros, 37 blocos, janela 1.024**, tokenizer original.
Treinado a partir da **v3 época 1** com o corpus de correções on-policy.

## Como foi treinada

| Item | Valor |
|---|---|
| Base | v3 época 1 (fp32) |
| Replay | 16.233 (6.233 originais + 10.000 da v3) |
| Correções on-policy | 10.000 únicas, com comportamento repetido 3× (memória 1×) |
| Total de exemplos | 40.233 |
| Época | 1 |
| LR | 1e-5 |
| Batch | 8 × grad_accum 4 |
| Tempo | 721 s (RTX 5090) |

## Validação (loss por token)

| | v3 (anterior) | **v4-B** |
|---|---|---|
| Diálogo geral | **2,7744** | 2,9018 |
| Diálogo memória | **0,6740** | 0,7419 |
| Prosa | **3,3165** | 3,4538 |

A v4-B é **pior nas três métricas de loss**. Foi escolhida pela naturalidade nas
amostras (conversa e prosa), não pelo loss.

## O que melhorou

- **Tarefas**: obedece (“primeira frase de um conto…”), com texto de verdade.
- **Tamanho**: mediana ~104 caracteres, máx 183 (v3 ia a 334).
- **Conversa**: mais curta e humana, sem menu de opções.

## O que piorou — confirmado no teste local

Diálogo de dois turnos, `chat_cli`, fp32:

```
Você: Meu nome é Neco e eu tenho 46 anos. Guarda isso.
Você: Qual é o meu nome e a minha idade?

v3 fp32:   Neco, 46 anos.                         ✅
v4-B fp32: Neco! Só chamando de Nego…             ❌ (sem idade)
v4-B q80:  Neco, 56 anos!                         ❌ (idade errada)
```

**A v4-B não é confiável para memória de fatos.** Se precisão importar, use a
v3 (`MODEL=v3-fp32`) ou aguarde uma v5 com memória em dois turnos.

## Arquivos

| Arquivo | Uso |
|---|---|
| `athena-500m-1024-v4b-fp32.bin` (1,9 GB) | precisão |
| `athena-500m-1024-v4b-q80.bin` (508 MB) | velocidade |

Hashes:

```
062f6824f88be2b8fd71524e54fa708a8575d3228e9da7f59ddf8dc461c80d07  athena-500m-1024-v4b-fp32.bin
c209bfbec7062c1ac92149fadfbce0e3d942bfb3e06036f71efae5bb65ac8b6f  athena-500m-1024-v4b-q80.bin
```

## Como usar

```bash
cd athena-500m

# v4-B (padrão)
python3 -m scripts.chat_cli                       # q80
python3 -m scripts.chat_cli --model fp32
./pergunta.sh "Quem é você?"
./runq modelos-v4/athena-500m-1024-v4b-q80.bin -t 0.7 -p 0.9 -k 40 -n 60 -i "Era uma vez"

# v3 (anterior, melhor em memória)
MODEL=v3-fp32 ./pergunta.sh "Qual é o meu nome e a minha idade?"
python3 -m scripts.chat_cli --model v3-fp32
```

Amostras comparativas: `amostras/AMOSTRAS_20.md`.
Decisão e ressalvas: `entregas/sft_v4/DECISAO.md`.
