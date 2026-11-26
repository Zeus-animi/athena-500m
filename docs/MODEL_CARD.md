# Model Card — Athena 500M

## Resumo

- **Nome:** Athena 500M
- **Versão publicada:** v4-B (atual) e v3 época 1 (fallback)
- **Parâmetros:** 500.837.376
- **Idioma:** português brasileiro
- **Arquitetura:** Llama 2 style (37 blocos, dim 1024, 16 heads, vocab 32k, janela 1024)
- **Treino:** pré-treino continuado em livros + SFT + correções on-policy
- **Licença do código:** MIT
- **Licença dos pesos:** verifique a procedência do base antes de uso comercial

## Uso pretendido

- conversa curta em português;
- geração de texto e prosa;
- experimentos de inferência em CPU;
- pesquisa sobre modelos pequenos e SFT.

## Uso não recomendado

- decisões médicas, jurídicas ou financeiras;
- memória de fatos de longo prazo (a v4-B erra idade e nome em dois turnos);
- substituição de um modelo maior em tarefas que exigem conhecimento factual;
- produção sem avaliação do seu domínio.

## Dados de treino

- Corpus de livros: 17.917 livros de treino, 1.714.031 trechos, 8,06B
  caracteres. **Não publicado** por direitos autorais.
- SFT: 6.233 exemplos iniciais + 1.000 (v2) + 10.000 (v3) + 10.000 correções
  on-policy (v4). **Não publicado.**
- Validação: 195 livros e 210 exemplos de diálogo.

## Avaliação

Loss de validação por token:

| Versão | Geral | Memória | Prosa |
|---|---:|---:|---:|
| v3 época 1 | **2,7744** | **0,6740** | **3,3165** |
| v4-B | 2,9018 | 0,7419 | 3,4538 |

A v4-B foi escolhida por naturalidade, não por loss. Veja
[`AVALIACAO.md`](AVALIACAO.md).

## Limitações

- Modelo pequeno: alucina, erra fatos e perde contexto.
- Q80 degrada memória factual; use FP32 para fatos.
- O corpus de SFT é sintético/curto; o estilo é melhor que o conhecimento.
- A janela é de 1.024 tokens; conversas longas descartam pares antigos.
- Não há filtro de segurança ou moderação embutido.

## Viés e segurança

O corpus e o SFT podem conter vieses de estilo, gênero e cultura. O modelo não
foi alinhado com RLHF nem avaliado por red teaming. Não use para conteúdo
sensível sem revisão humana.

## Proveniência

Base de 235M treinada pelo autor; expansão para 37 blocos; pré-treino em
livros; SFT e correções descritos em [`COMO_FOI_FEITO.md`](COMO_FOI_FEITO.md).
A engine deriva do llama2.c (MIT).
