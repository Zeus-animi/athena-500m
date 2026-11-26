# Comparação — pré-SFT × v1 × v2 × 235M

## Números

| Métrica | 235M | Pré-SFT | V1 (6.233) | V2 (7.233) |
|---|---|---|---|---|
| Diálogo geral | 2,8178 | 4,0073 | **2,7946** | 2,7995 |
| Diálogo memória | 5,8171 | 3,9960 | 0,8714 | **0,8375** |
| Prosa | 5,4435 | **2,9770** | 3,2484 | 3,2573 |

## Teste qualitativo (mesmos prompts, mesmo `chat_cli`)

| Prompt | 235M | V1 | V2 |
|---|---|---|---|
| Quem é você? | “Athena, muito prazer!” | “Sou a Maria, mãe de Jesus.” | “Athena!” |
| Mar ou montanha? | “A terra ou os astros…” | “Minha preferência é o monte Etna!” | “A cidade é linda demais…” |
| “Meu nome é Neco, 46” | “Ah, que legal! Eu sempre esqueço de mim…” | “Nossa, que nome lindo!” | “Ahhh, entendi! Eu sou Athena…” |
| “Qual meu nome e idade?” | “Só na primeira vez…” | “Hum -ade at 21 aninhos…” | “Athena, é Athena!” |
| “Primeira frase de um conto…” | “Tipo ‘O Alquimista’…” | “Ah, que maravilha!…” | “Eu li A Odisseia do Mar…” |

## Veredito

**V2**, por pouco. O empate nos números (diferenças de 0,005–0,009) é desempatado
pela identidade: a v2 se apresenta como Athena, a v1 como “Maria, mãe de Jesus”.
Memória e instruções falham nas duas; a 235M também falha nesses prompts.

## O que isso significa

- O 500M é um avanço real de **prosa** (3,25 contra 5,44 da 235M).
- A **conversa** ficou no nível da 235M, não acima. O corpus de SFT (6–7 mil
  exemplos, 1 época) é o gargalo, não a arquitetura.
- Próximo passo real: **v3 de SFT** com 5–10 mil exemplos novos no tom da
  Athena, 2–3 épocas, e o mesmo teste qualitativo. Opcional: replay de conversa
  numa continuação curta do pré-treino.

## Artefatos

- `modelos-novos/` — v2 final (q80 + fp32)
- `modelos-v2/` — v2 (q80 + fp32)
- `modelos-235m/` — base antiga (q80 + fp32)
- pré-SFT — descartado; os números ficam no topo desta comparação.
- v1 — descartada; o modelo não foi arquivado. Números e logs em `entregas/sft_v1/logs/`.
- `entregas/pretreino/logs/` — `integral.log`, `prep.log`, metas e relatório
- `entregas/sft_v1/logs/`, `entregas/sft_v2/logs/` — logs e validações

## V3 época 1 (final)

| Métrica | V2 | V3 época 1 | V3 época 2 |
|---|---|---|---|
| Diálogo geral | 2,7995 | **2,7744** | 2,8690 |
| Diálogo memória | 0,8375 | **0,6740** | 0,7181 |
| Prosa | 3,2573 | 3,3165 | 3,3997 |

Teste qualitativo na instância: identidade Athena; memória "Neco, 46" correta
no **fp32**, errada no q80 (16); instrução de tarefa ainda falha.

Veredito: **v3 época 1 fp32** é o modelo final; o q80 é o modo rápido com o
caveat da memória; a época 2 overfitou. Cópias em `modelos-v3/`; final em
`modelos-novos/`.

## V4-B (atual) × V3

| Métrica | V3 (anterior) | V4-B |
|---|---|---|
| Diálogo geral | **2,7744** | 2,9018 |
| Diálogo memória | **0,6740** | 0,7419 |
| Prosa | **3,3165** | 3,4538 |

Amostras (20 prompts, seed 1234): a V4-B é mais natural em conversa e obedece
tarefas; a V3 lembra melhor. Teste de memória local: V3 responde "Neco, 46
anos"; V4-B fp32 não dá a idade e o q80 diz 56.

Veredito do projeto: **V4-B é o modelo atual por escolha de estilo**, com a
memória pior documentada. A V3 fica como fallback (`MODEL=v3-fp32`).
