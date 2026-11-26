# Athena 500M — SFT v2 (escolhida)

> Os pesos não ficam no git. Baixe com `./scripts/baixar_modelos.sh v2-q80`
> (ou `v2-fp32`) antes de rodar os comandos abaixo.

Modelo de **500.837.376 parâmetros, 37 blocos, janela 1.024**, mesmo tokenizer
e formato `runq`/`chat_cli`. SFT com **7.233 exemplos**: os 6.233 originais
mais os 1.000 corrigidos (memória, correção, identidade e conversa geral).

## Validação

| Métrica | 235M (referência) | Pré-SFT | **V2** |
|---|---|---|---|
| Diálogo geral | 2,8178 | 4,0073 | **2,7995** |
| Diálogo memória | 5,8171 | 3,9960 | **0,8375** |
| Prosa | 5,4435 | 2,9770 | **3,2573** |

## Arquivos

| Arquivo | Uso |
|---|---|
| `athena-500m-1024--v2-q80.bin` | conversar (`runq`/`chat_cli`) |
| `athena-500m-1024-v2-fp32.bin` | reexportar/retreinar |

## Por que a v2

Empate técnico com a v1 (geral 2,7995 × 2,7946; prosa 3,2573 × 3,2484; memória
0,8375 × 0,8714), mas **qualitativamente melhor na identidade**: ela se
apresenta como Athena, enquanto a v1 disse “Maria, mãe de Jesus”. Ainda falha
memória e instruções; a conversa está no nível da 235M, não acima. O gargalo é
o corpus de SFT, não a arquitetura.

## Como usar

```bash
cd athena-500m
python3 -m scripts.chat_cli --model modelos-v2/athena-500m-1024--v2-q80.bin
./runq modelos-v2/athena-500m-1024--v2-q80.bin -t 0.8 -p 0.9 -k 40 -n 60 -i "Era uma vez"
```
