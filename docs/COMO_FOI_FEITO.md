# Como o projeto foi feito

[English version](HOW_WE_MADE_IT.en.md)

Este documento conta a história técnica da Athena 500M: de onde veio o modelo,
como o corpus foi montado, o que cada versão mudou, quais decisões foram
tomadas e o que deu errado. Os números vêm dos logs em `entregas/` e dos
relatórios em `avaliacoes/`.

## Por que

Eu não queria só mais um chatbot. Queria provar que dá para treinar, ajustar e
rodar uma LLM em português com hardware de consumidor e com código que uma
pessoa consegue ler. A Athena nasceu de um modelo base pequeno que eu mesmo
treinei, um monte de livros, uma GPU alugada por algumas horas e a teimosia de
entender cada etapa.
Não tem mágica: tem tokenizer, máscara de loss, checkpoint, quantização e muita
avaliação. Se eu consegui com esse kit, outras pessoas também conseguem.

Por isso a engine, os scripts e a documentação estão aqui. Os dados não estão,
por direitos autorais. A ideia é simples: **troque o corpus pelo seu e faça a
sua própria LLM**.

## Resumo em uma página

1. Um modelo base de **235M** (16 blocos, dim 1024, vocab 32k) foi treinado do
   zero por mim.
2. O corpus de livros foi extraído de ~18 mil arquivos (EPUB, MOBI, PDF, TXT),
   limpo, deduplicado e dividido por livro: **1.714.031 trechos** de treino e
   **19.677** de validação, **8,06 bilhões de caracteres**.
3. O modelo foi expandido para **37 blocos** e passou por pré-treino
   continuado em **1,955 bilhão de tokens úteis**, por **52.985 passos**
   (~20 h em uma RTX 5090).
4. Quatro gerações de SFT: **v1** (6.233 exemplos), **v2** (7.233), **v3**
   (16.233, 2 épocas) e **v4** (40.233, com 10.000 correções on-policy).
5. A **v3 época 1** foi a melhor em loss. A **v4-B** foi escolhida por
   naturalidade, com custo documentado em memória.
6. O FP32 foi exportado para o formato llama2.c e quantizado para **Q80
   int8**; a engine em C roda em CPU a ~12–17 tok/s com 2 threads.
7. CLI, WebUI, testes e harness de avaliação foram construídos em volta.

## 1. O ponto de partida: 235M

O modelo base — treinado do zero por mim — era um transformer de 16 blocos,
dim 1024, hidden 2752, 16 cabeças, vocabulário de 32.000 tokens e janela de
256. Ele já falava português e servia como ponto de partida, mas tinha pouca
profundidade e uma janela curta.

Em vez de treinar 500M do zero, a opção foi **expandir a profundidade**:

- os 16 blocos originais são mantidos;
- blocos clonados são inseridos entre eles;
- as projeções `wo` (atenção) e `w2` (MLP) dos clones são zeradas.

Como as duas conexões residuais do bloco novo começam em zero, a saída do
modelo é idêntica à do modelo de 16 blocos no passo zero. O pré-treino
continuado então aprende a usar os blocos extras. Isso aproveita o que o base
já sabia e evita pagar o custo de um pré-treino do zero.

A janela foi estendida de 256 para **1.024** tokens e a profundidade para
**37 blocos**, resultando em **500.837.376 parâmetros**.

## 2. O corpus de livros

A extração aceitou EPUB, MOBI, PDF, PRC e TXT. O relatório final registra:

| Item | Treino | Validação |
|---|---:|---:|
| Livros | 17.917 | 195 |
| Trechos | 1.714.031 | 19.677 |
| Caracteres | 8.056.239.994 | 93.427.135 |
| Palavras | 1.345.159.819 | 15.461.846 |

O processo:

1. **Extração**: 19.865 candidatos; 18.367 terminaram OK. 1.392 foram
   descartados por idioma ou ausência de texto; 94 por texto curto; 12 por
   erros de arquivo.
2. **Limpeza**: normalização de espaços, remoção de lixo de conversão,
   separação em trechos.
3. **Deduplicação**: 255 livros duplicados e 66.016 trechos duplicados foram
   removidos.
4. **Split por livro**: o mesmo livro nunca aparece em treino e validação.
5. **Suplemento DjVu**: 219 trechos adicionais passaram pelos filtros de
   idioma, duplicata e vazamento; o total ficou em **1.714.250 trechos**.

O corpus **não é publicado** neste repositório por direitos autorais. O que
está publicado é o formato e o pipeline para você montar o seu.

## 3. Pré-treino continuado

O pré-treino usou:

| Hiperparâmetro | Valor |
|---|---|
| Modelo inicial | base 235M FP32 |
| Profundidade alvo | 37 blocos |
| Janela | 1.024 |
| Épocas | 1 |
| Batch | 8 |
| Grad accumulation | 8 |
| LR | 7e-5 |
| Precisão | BF16 com pesos FP32 |
| Otimizador | AdamW, weight decay 0,01 |
| Passos | 52.985 |
| Janelas | 3.390.993 |
| Tokens úteis | 1.955.034.788 |
| Tempo | 72.710 s (~20,2 h) |
| GPU | RTX 5090 32 GB |

A tokenização gerou **3.390.993 janelas** de 1.024 tokens, com sobreposição de
128 tokens entre janelas para não cortar a previsão causal no meio. O corpus
foi tokenizado em **757 s** com 20 workers.

Resultado no fim:

| Validação | Loss por token |
|---|---:|
| Prosa | **2,9770** |
| Diálogo geral | 4,0073 |
| Diálogo memória | 3,9960 |

A prosa melhorou muito; o diálogo ainda estava cru, como esperado antes do
SFT.

## 4. SFT v1 e v2

O corpus de SFT inicial tinha **6.233 exemplos**:

| Categoria | Exemplos |
|---|---:|
| Conversa | 4.200 |
| Tarefas | 900 |
| Memória | 640 |
| Factual | 400 |
| Identidade | 93 |

O formato é `messages` (lista de `user`/`assistant`) com máscara nos turnos do
usuário. Em exemplos de memória, `last_assistant_only=true` supervisiona
apenas a última resposta, para o modelo aprender a responder à pergunta atual
sem repetir o fato da pergunta anterior.

A v1 treinou 1 época: 78 s, 195 passos. Validação: **2,7946 / 0,8714 /
3,2484**.

A v2 adicionou **1.000 exemplos** corrigidos (memória, correção de
preferência, identidade, conversa e incerteza), total **7.233**. Treinou em
88 s. Validação: **2,7995 / 0,8375 / 3,2573**.

A v2 foi escolhida sobre a v1 porque, apesar do empate técnico, ela se
apresentava como “Athena” em vez de “Maria, mãe de Jesus”. Isso mostra que
loss agregado não captura tudo.

## 5. SFT v3: mais dados e overfitting

A v3 somou **10.000 exemplos novos** aos 6.233 originais:

| Categoria | Exemplos |
|---|---:|
| Memória | 3.000 |
| Conversa | 2.000 |
| Correção | 2.000 |
| Tarefas | 1.000 |
| Identidade | 1.000 |
| Incerteza | 500 |
| Raciocínio curto | 500 |

Treinou **2 épocas** a LR 1e-5, batch 8 × accum 4.

| Época | Geral | Memória | Prosa |
|---|---:|---:|---:|
| 1 | **2,7744** | **0,6740** | **3,3165** |
| 2 | 2,8690 | 0,7181 | 3,3997 |

A época 2 overfitou nas três métricas. A época 1 virou o **fallback de
memória**: no teste de dois turnos, foi a única que respondeu “Neco, 46 anos”
corretamente no FP32.

## 6. v4: correções on-policy

A v4 partiu da v3 época 1. A ideia foi gerar dados a partir dos erros do
próprio modelo, em vez de escrever tudo à mão:

1. **Perguntas**: 10.000 perguntas sintéticas em cinco categorias
   (identidade/persona 3.000, memória 3.000, conversa 2.000, tarefas 1.000,
   opinião/prosa 1.000), geradas por um modelo maior via CLI `agy`
   (Gemini 3.8 Flash High).
2. **Respostas cruas**: a Athena v3 rodou localmente em cada pergunta, em
   Q80/FP32, com seed fixa.
3. **Correção**: o modelo maior recebeu a pergunta e a resposta crua e
   escreveu a resposta que a Athena *deveria* ter dado, mantendo a persona,
   o tamanho (1–3 frases, mediana ~100–130 caracteres) e a pergunta original.
4. **Validação**: cada linha passou por checagem de schema, papéis, máscara,
   duplicata, vazamento do conjunto de validação, idioma, tamanho e tokens
   reais com o tokenizer.
5. **Preparação**: as categorias de comportamento (identidade, conversa,
   tarefas, opinião) foram repetidas 3×; memória ficou 1×, para não
   amplificar o template de memória.
6. **Replay**: 16.233 exemplos das versões anteriores foram mantidos para
   evitar esquecimento catastrófico.
7. **Treino**: 40.233 exemplos, 1 época, LR 1e-5, batch 8 × accum 4, 721 s.

O sweep testou três variantes:

| | Replay | Correções | LR | Exemplos | Tempo |
|---|---|---:|---:|---:|---:|
| A | 16.233 | 1× (10.000) | 1e-5 | 26.233 | 466 s |
| **B** | 16.233 | 3× comportamento, 1× memória | 1e-5 | 40.233 | 721 s |
| C | 16.233 | 3× comportamento, 1× memória | 5e-6 | 40.233 | 698 s |

Validação:

| | v3 | A | **B** | C |
|---|---:|---:|---:|---:|
| Geral | **2,7744** | 2,8546 | 2,9018 | 2,8792 |
| Memória | 0,6740 | **0,6548** | 0,7419 | 0,7242 |
| Prosa | **3,3165** | 3,4182 | 3,4538 | 3,4172 |

A B ganhou nas amostras qualitativas: respostas mais curtas, conversa mais
humana, obediência a tarefas (“primeira frase de um conto…”). A escolha foi
por naturalidade, **não por loss**. O custo: a v4-B piora memória de fatos em
dois turnos. Em `mem-01`, a v3 respondeu “Neco, 46 anos”; a v4-B respondeu
“Neco! Só chamando de Nego…” e a Q80 errou a idade.

Essa contradição ficou registrada: o loss de memória da A era melhor que o da
v3, mas a amostra de geração livre dizia o contrário. A amostra é pequena
(n=4) e o loss é professor-forçado, não geração. O próximo passo seria um
corpus de memória em dois turnos, não mais uma época.

## 7. Exportação e quantização

O checkpoint PyTorch é exportado para o formato llama2.c com
`scripts/llama2c_io.py`:

- FP32: 1,9 GB.
- Q80: quantização int8 com grupo de 64, scales FP32, header de 256 bytes,
  classificador compartilhado, ~508 MB.

A quantização é feita por `scripts/export_q80.py`. O Q80 foi validado contra o
FP32 com logits fixos e testes unitários em C. A queda de qualidade é pequena
em prosa, mas perceptível em memória factual.

## 8. Engine, chat e WebUI

A engine vem do llama2.c e foi extendida:

- penalidade de repetição e bloqueio de n-gramas no turno atual;
- modo `sft` (turnos) e `chat` nativo;
- prompt por arquivo de tokens (`-I`) para o Python e o C usarem exatamente a
  mesma sequência;
- streaming com reset (`0x1e`) quando uma tentativa falha;
- detecção automática de FP32/Q80 pelo magic;
- validação de header e tamanho para não ler lixo;
- Q80 com grupo 64 e `shared_classifier`.

O chat em Python monta o contexto do mesmo jeito que o treino: BOS + conteúdo
+ EOS por turno, sem strings de papel. Quando a janela enche, pares antigos
saem inteiros. A WebUI expõe isso com streaming SSE e uma aba de comparação
com a mesma seed para os dois modelos.

## 9. Erros, correções e lições

- **Overfitting na v3 época 2**: mais uma época piorou geral, memória e prosa.
  A época 1 ficou.
- **Q80 degrada memória**: a v3 Q80 respondeu “Neco, 16 aninhos” onde o FP32
  acertou “Neco, 46 anos”. Para fatos, use FP32.
- **Loss não é tudo**: a v2 ganhou da v1 por identidade, não por loss; a v4-B
  ganhou da v3 por naturalidade, não por loss.
- **Corpus é o gargalo**: a arquitetura de 500M não é o limite; o corpus de
  SFT curto e sintético é.
- **Tokenizer**: quebras de linha, tabs, `…` e emoji precisaram ser tratados
  igual no C e no Python. Há um teste que compara os dois.
- **Retomada**: o checkpoint salva passo, época, lote, RNG, hash do corpus e
  hash do tokenizer. Sem isso, retomar um treino longo vira loteria.
- **Memória de dois turnos**: o corpus de memória da v3/v4 coloca o fato na
  própria pergunta, o que ensina “repetir o fato da frase” em vez de
  “recordar entre turnos”. É a principal dívida técnica.

## 10. O que eu faria diferente

1. Ter um corpus de memória em dois turnos desde a v3.
2. Avaliar geração livre com mais amostras e não escolher por n=4.
3. Separar o corpus de comportamento do corpus factual desde o início.
4. Medir perplexidade por categoria, não só a loss agregada.
5. Publicar o tokenizer e o formato desde a primeira versão, para a
   reprodutibilidade não depender de binários opacos.

## Projeto base

A engine em C, o formato dos pesos e a inspiração do treino vêm do
**babyllama.c** — o [`llama2.c`](https://github.com/karpathy/llama2.c) de Andrej
Karpathy, que treina um “baby Llama 2” em PyTorch e roda em um único arquivo C.
O [`EN10/BabyLlama`](https://github.com/EN10/BabyLlama) também foi uma
referência de treino pequeno.

O corpus em português, a expansão de 16 para 37 blocos, o SFT em turnos, as
correções on-policy, o Q80, a WebUI, os testes e a documentação são a
contribuição deste projeto.
