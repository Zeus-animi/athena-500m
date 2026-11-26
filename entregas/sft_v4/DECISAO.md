# Decisão da v4 — o que foi testado e o que ficou

## O sweep

Três variantes treinadas a partir da v3 época 1 (fp32), 1 época, na mesma
instância (RTX 5090), com o corpus de 10.000 correções + replay de 16.233.

| | Replay | Correções | LR | Exemplos | Época |
|---|---|---|---|---|---|
| **A** | 16.233 | 1× (10.000) | 1e-5 | 26.233 | 466 s |
| **B** | 16.233 | 3× comportamento, 1× memória | 1e-5 | 40.233 | 721 s |
| **C** | 16.233 | 3× comportamento, 1× memória | 5e-6 | 40.233 | 698 s |

## Validação (loss por token)

| | v3 (base) | A | **B** | C |
|---|---|---|---|---|
| Diálogo geral | **2,7744** | 2,8546 | 2,9018 | 2,8792 |
| Diálogo memória | 0,6740 | **0,6548** | 0,7419 | 0,7242 |
| Prosa | **3,3165** | 3,4182 | 3,4538 | 3,4172 |

## Amostras (20 prompts, mesma seed 1234, temp 0,7)

Arquivo completo: `amostras/AMOSTRAS_20.md`.

- **Tarefas**: as três variantes obedecem (“primeira frase de um conto”),
  contra a v3 que devolvia frase de efeito. Ganho real.
- **Tamanho**: mediana 98–104 chars e máx 183–212, contra 94/334 da v3.
  Menos descontrole.
- **Naturalidade**: a **B** foi a mais humana nas amostras (conversa curta,
  prosa da estação e do café, pastel sem menu).
- **Memória**: nas 4 amostras de dois turnos, a v3 acertou “Neco, 46” e as três
  v4 erraram. O loss de memória, porém, aponta o contrário para a A
  (0,6548 contra 0,6740). **Contradição não resolvida** — a amostra é pequena
  (n=4) e o loss mede professor-forçado, não geração livre.
- **Falhas**: “Sou mulher, sim! Sou mais de homem mesmo” (A), “pensando em me
  matar” (C, conversa), “pizza” no lugar de lasanha (A/B/C).

## Decisão

**A v4-B é o modelo atual**, escolhida pelo autor do projeto por naturalidade
(ganhou nas amostras de conversa e prosa). Fica em `modelos-v4/`:

- `athena-500m-1024-v4b-fp32.bin`
- `athena-500m-1024-v4b-q80.bin`

A v3 época 1 continua em `modelos-novos/` como **anterior/fallback** — é a que
melhor respondeu memória no teste de dois turnos.

## Ressalvas registradas

1. A B teve o **pior loss** nas três validações e a pior memória nas amostras.
   A escolha foi por estilo, e o custo está documentado.
2. O corpus de memória é de **um turno** (fato na própria pergunta), o que pode
   ter ensinado “repetir o fato da frase” em vez de “recordar entre turnos”.
   Próximo passo, se houver v5: memória em dois turnos.
3. A e C foram descartadas; podem ser reproduzidas em ~15 min de GPU, porque
   corpus, base e scripts estão todos locais.
