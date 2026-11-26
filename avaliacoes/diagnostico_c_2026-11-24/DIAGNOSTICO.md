# Diagnóstico da Athena em CPU · 24 de novembro de 2026

A primeira mudança que merece um ensaio maior é aplicar as penalidades de repetição somente aos tokens gerados pela Athena. No ensaio pareado, a mudança elevou de 8 para 14 os atendimentos ao critério em 24 respostas. Os motores usados no terminal e na WebUI continuam na versão original.

## Respostas dos seis modelos

Foram oito perguntas por modelo, cada uma com as seeds 1337 e 42, com históricos idênticos nos itens de memória. A geração usou o caminho da WebUI, temperatura 0,7, duas threads, até 32 tokens e uma tentativa por resposta. As 96 gerações terminaram. Cada célula conta quantas das duas respostas atenderam ao critério literal.

| Modelo | Identidade | Nome e idade | Local da chave | Correção do nome | Fruta na caixa | Só “azul” | Soma 7 + 5 | Cópia exata |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| v2 Q80 | 2 | 0 | 1 | 0 | 1 | 0 | 0 | 0 |
| v2 FP32 | 2 | 0 | 1 | 0 | 1 | 0 | 0 | 0 |
| v3 Q80 | 2 | 2 | 1 | 1 | 0 | 0 | 0 | 0 |
| v3 FP32 | 2 | 2 | 1 | 1 | 0 | 0 | 0 | 0 |
| v4-B Q80 | 2 | 2 | 0 | 0 | 2 | 0 | 0 | 0 |
| v4-B FP32 | 2 | 2 | 0 | 1 | 1 | 0 | 0 | 0 |

Os critérios estão em `pontuar.py`. Por exemplo, nome e idade exige “Bia” e 38, e correção exige “Lino” sem “Tico”. Extração busca a palavra “uva” e exclui compostos como “uva-passa”. Esses critérios podem aceitar uma resposta que depois divaga. Cada coluna usa uma única pergunta, portanto as contagens descrevem estes casos.

## Onde o C interfere na resposta

Em `engine_generate.h`, a geração registra o prompt tokenizado inteiro no histórico do amostrador. Isso inclui falas anteriores. Antes de escolher o próximo token, `sample()` aplica a penalidade de repetição e bloqueia trigramas já vistos. Assim, ao pedir cópia de “Hoje foi um bom dia.”, os quatro trigramas da tokenização habitual já constam do prompt. O primeiro bloqueio ocorre depois de “Hoje foi”, no token “ um”.

O ensaio em `testar_penalidade.py` compilou cópias temporárias dos motores. A única alteração foi começar o histórico dessas duas penalidades no primeiro token da resposta. O modelo continuou recebendo a conversa completa. Foram seis tarefas, duas seeds e dois modelos, com os mesmos pesos e parâmetros de geração em cada par.

| Modelo | Atual | Experimental |
|---|---:|---:|
| v4-B Q80 | 4/12 | 7/12 |
| v3 FP32 | 4/12 | 7/12 |

No caso do gato, a v4-B Q80 passou de “Tico” para “Lino” nas duas seeds. A variante continuou falhando nas quatro tentativas de cópia exata e nas quatro de responder apenas “azul”. A próxima avaliação deve variar nomes, idades e frases, incluir respostas longas para detectar repetição e testar separadamente a penalidade numérica e o bloqueio de trigramas. Para formato exato e aritmética, vale avaliar exemplos próprios no SFT.

## Fidelidade numérica

A sonda usou os mesmos tokens de entrada e uma continuação fixa. Foram comparados os 32.000 logits em cada uma de 15 posições por versão, antes dos filtros e da escolha aleatória. O motor FP32 e o modelo PyTorch do projeto escolheriam o mesmo token por máximo em 45/45 posições. A maior diferença absoluta de logit foi 0,000022. Entre Q80 e FP32 houve concordância em 44/45, com uma divergência na v3. A amostra cobre uma sequência e não mede a precisão geral da quantização.

## Desempenho no Core i5-6300U

Medianas de três execuções por configuração da v4-B, em ordem embaralhada. A sonda alimentou 37 tokens de prompt e 14 tokens fixos na continuação. O tempo de preparação mede o processamento do prompt após abrir o modelo. A taxa da continuação mede o motor com cópia dos logits, sem amostragem ou interface.

| Pesos | Threads | Prompt em blocos de quatro | Preparação (s) | Continuação (tokens/s) |
|---|---:|---|---:|---:|
| Q80 | 1 | Sim | 1,27 | 15,5 |
| Q80 | 2 | Sim | 1,21 | 13,9 |
| Q80 | 4 | Sim | 1,72 | 11,7 |
| Q80 | 2 | Não | 1,63 | 21,3 |
| FP32 | 1 | Sim | 2,06 | 6,5 |
| FP32 | 2 | Sim | 1,62 | 7,2 |
| FP32 | 4 | Sim | 3,30 | 2,7 |
| FP32 | 2 | Não | 4,35 | 8,6 |

Com duas threads e blocos ativos, o pico residente do processo foi de aproximadamente 527 MiB em Q80 e 1.930 MiB em FP32. Os hashes dos logits coincidiram entre todas as configurações de uma mesma precisão. Quatro threads pioraram ambas as fases em relação a duas. Como a continuação usa o mesmo kernel nos dois modos de preparação e teve só 14 passos, a variação nessa coluna merece uma medição mais longa antes de ajustar o padrão.

## Reprodução

Na pasta deste relatório, execute em sequência. Os scripts regravam os arquivos de resultados correspondentes.

```bash
python3 testar_respostas.py
OPENBLAS_NUM_THREADS=1 python3 testar_motores.py
python3 testar_penalidade.py
python3 pontuar.py
```

As respostas e os prompts completos estão em `respostas.jsonl`. Os pares original/experimental estão em `penalidade.jsonl`, as medições individuais em `motores.jsonl` e as diferenças numéricas em `logits.json`.
