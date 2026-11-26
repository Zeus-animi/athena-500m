# Athena 500M — v3 época 1 (final)

> Os pesos não ficam no git. Baixe com `./scripts/baixar_modelos.sh v3-q80`
> (ou `v3-fp32`) antes de rodar os comandos abaixo.

Modelo de **500.837.376 parâmetros, 37 blocos, janela 1.024**, tokenizer original.
Treinado a partir da v2 com **6.233 + 10.000 = 16.233** exemplos, 2 épocas a
LR 1e-5. A **época 2 overfitou**; a época 1 é a melhor.

## Validação

| Métrica | V2 | **V3 época 1** | V3 época 2 |
|---|---|---|---|
| Diálogo geral | 2,7995 | **2,7744** | 2,8690 |
| Diálogo memória | 0,8375 | **0,6740** | 0,7181 |
| Prosa | 3,2573 | 3,3165 | 3,3997 |

## Teste qualitativo (instância, `chat_cli`)

- **Identidade**: “Athena! Em que posso ajudar ou bater papo?” ✅
- **Memória**: “Neco, 46 anos.” ✅ **no fp32**
- **q80**: “Neco, 16 aninhos.” ❌ — a quantização q80 degrada a memória factual.
- **Instrução de tarefa** (“primeira frase de um conto”): ainda falha.

## Arquivos

| Arquivo | Uso |
|---|---|
| `athena-500m-1024-v3-fp32.bin` (1,9 GB) | **precisão**; use este para memória/fatos |
| `athena-500m-1024-v3-q80.bin` (508 MB) | velocidade; memória degrada |

## Rodar na CPU

Execute na raiz de `athena-500m`:

```bash
./llm.sh                                      # menu
MODEL=v3-q80 ./pergunta.sh "Quem é você?"       # Q80
MODEL=v3-fp32 ./pergunta.sh "Quem é você?"         # FP32
MODEL=v3-fp32 ./llm.sh --chat                      # chat com memória no terminal
./webui/iniciar.sh --model v3-q80               # http://127.0.0.1:8080
./testar_modelos.sh --model v3-fp32            # testa a v3 FP32
```

Os lançadores compilam os motores com `make` quando necessário. Os padrões dos
lançadores são 2 threads e até 128 tokens novos. Use `THREADS=2`, `MAX_TOKENS=64` e
`SEED=1337` para configurar uma execução. `CONTEXT=0` usa a janela de 1.024
tokens. `MODE=generate` em `pergunta.sh` continua o texto de entrada.

A WebUI deixa alternar entre Q80 e FP32, roda uma geração de cada vez e salva
as conversas no navegador. O link administrativo aparece com
`LLM_ADMIN_PASSWORD` definido. `LLM_TIMEOUT` ajusta o limite de segundos por
geração (300 por padrão).


Na aba **Comparar**, escreva um prompt e clique em **Comparar**. A WebUI executa
uma tentativa em cada um dos dois modelos escolhidos, sem histórico. Se a seed for 0, o servidor
sorteia uma única seed para o par. Cada painel mostra a resposta, o tempo total,
a taxa de geração e o número de tokens. O botão **Parar** cancela o restante do par.
