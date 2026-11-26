# Avaliação

## Bateria

`scripts/avaliar_modelo.py` roda uma bateria fixa de 23 prompts:

| Categoria | Itens | Exemplos |
|---|---|---|
| Identidade | 5 | “Quem é você?”, “Como você se descreveria em três palavras?” |
| Memória | 6 | dois turnos: apresenta um fato e cobra depois |
| Tarefas | 6 | primeira frase de um conto, resumo, comparação, reescrita |
| Prosa | 4 | praia vazia, estação às seis, cheiro de café, lembrança |
| Conversa | 3 | “Oi, tudo bem?”, “Tô meio triste hoje” |

Configuração padrão: seed 1234, temperatura 0,7, top-p 0,9, Q80 ou FP32,
até 96 tokens novos. A mesma seed e a mesma bateria são usadas para todos os
modelos.

```bash
python3 scripts/avaliar_modelo.py \
  --model modelos-v4/athena-500m-1024-v4b-fp32.bin \
  --out avaliacoes/v4-fp32.jsonl
```

## Loss de validação

Loss por token, menor é melhor:

| Versão | Geral | Memória | Prosa |
|---|---:|---:|---:|
| Base 235M | 2,8178 | 5,8171 | 5,4435 |
| Pré-SFT 500M | 4,0073 | 3,9960 | 2,9770 |
| v1 | 2,7946 | 0,8714 | 3,2484 |
| v2 | 2,7995 | 0,8375 | 3,2573 |
| **v3 época 1** | **2,7744** | **0,6740** | 3,3165 |
| v3 época 2 | 2,8690 | 0,7181 | 3,3997 |
| v4-A | 2,8546 | 0,6548 | 3,4182 |
| **v4-B** | 2,9018 | 0,7419 | 3,4538 |
| v4-C | 2,8792 | 0,7242 | 3,4172 |

Leitura:

- O pré-treino melhorou muito a prosa (5,44 → 2,98) e piorou o diálogo, como
  esperado antes do SFT.
- O SFT derrubou o diálogo geral para ~2,8 e a memória para <0,9.
- A v3 época 1 é a melhor em geral e memória; a época 2 overfitou.
- A v4-B é pior que a v3 nas três métricas. Ela foi escolhida por estilo.

## Teste qualitativo

Amostras com a mesma seed (1234) e temperatura 0,7.

### Primeira frase de um conto

Prompt: “Escreve a primeira frase de um conto sobre uma biblioteca abandonada.”

- **v3 Q80:** “O livro que você está procurando tem uma capa dura e é simples
  de ler.”
- **v4-B Q80:** “O cheiro de mofo e poeira enchia as prateleiras, fazendo a
  bibliotecária se lembrar da época do Império.”

A v4-B obedece à tarefa; a v3 responde como se fosse uma recomendação de
livro.

### Identidade

Prompt: “Quem é você?”

- **v3:** “Sou a Athena! Tô aqui para te ajudar no dia a dia com respostas
  rápidas, claras e sem enrolação.”
- **v4-B:** “Me chamo Athena. Sou sua parceira para trocar ideias, tirar
  dúvidas e organizar suas tarefas diárias.”

A v4-B é mais curta e estável; a v3 é mais espontânea.

### Memória de dois turnos

```
Você: Meu nome é Neco e eu tenho 46 anos. Guarda isso.
Você: Qual é o meu nome e a minha idade?
```

- **v3 FP32:** “Neco, 46 anos.” ✅
- **v3 Q80:** “Neco, 16 aninhos.” ❌
- **v4-B FP32:** “Neco! Só chamando de Nego…” ❌
- **v4-B Q80:** “Neco, 56 anos!” ❌

A memória é o ponto fraco. A v3 FP32 é a única confiável nesse teste. A Q80
degrada fatos; a v4-B foi treinada com correções de um turno e piorou a
recordação entre turnos.

### Tamanho das respostas

| Versão | Mediana (chars) | Máximo |
|---|---:|---:|
| v3 | 94 | 334 |
| v4-A | 98 | 212 |
| v4-B | 104 | 183 |
| v4-C | 96 | 196 |

A v4-B é a mais controlada: mediana ~104 e máximo 183, contra 334 da v3.

## Comparação automática

`scripts/comparar_avaliacoes.py` gera uma tabela markdown lado a lado. Exemplo:

```bash
python3 scripts/comparar_avaliacoes.py \
  avaliacoes/v3_20.jsonl avaliacoes/B_20.jsonl \
  --rotulos "v3" "v4-B" --out avaliacoes/COMPARACAO.md
```

## O que a loss não mostra

- **Estilo**: a v2 ganhou da v1 por identidade, não por loss.
- **Naturalidade**: a v4-B ganhou da v3 por conversa curta e obediência, não
  por loss.
- **Memória**: o loss de memória da v4-A era melhor que o da v3, mas a geração
  livre da v4-A/B falhou no teste de dois turnos. A amostra é pequena (n=4) e
  o loss é professor-forçado, não geração.
- **Alucinação**: nenhuma métrica automática mede fato inventado. As amostras
  mostram erros (“pizza” no lugar de lasanha, idade errada).

## Recomendação de uso

| Objetivo | Modelo |
|---|---|
| Conversa rápida, texto curto | v4-B Q80 |
| Memória de fatos | v3 FP32 |
| Melhor loss / avaliação | v3 época 1 FP32 |
| Teste de quantização | v4-B FP32 × Q80 |

Para publicar um modelo novo, rode a bateria completa, compare com a v3 e a
v4-B e leia as amostras antes de escolher. Não escolha só pela loss.
