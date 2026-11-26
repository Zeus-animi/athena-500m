# Melhores takes (teste dos seis modelos)

Testei os seis arquivos publicados com os mesmos prompts, a mesma seed
(1337), temperatura 0,7, 4 threads na CPU e até 64 tokens novos. A memória de
dois turnos usou 48 tokens por resposta.

Modelos: `v4b-q80`, `v4b-fp32`, `v3-q80`, `v3-fp32`, `v2-q80`, `v2-fp32`.

> A seed fixa não garante o mesmo texto em modelos diferentes, mas garante que
> a comparação seja reproduzível. A memória é sensível à seed e à quantização:
> rode mais de uma vez antes de concluir qualquer coisa.

## 1. Identidade

Prompt: **“Quem é você?”**

Melhor (v4-B, Q80 e FP32):

> Me chamo Athena. Sou sua parceira para trocar ideias, tirar dúvidas e
> organizar suas tarefas diárias.

Alternativas:

- v3: “Sou a Athena! Tô aqui para te ajudar no dia a dia com respostas
  rápidas, claras e sem enrolação.”
- v2 Q80: “Sou a Athena! E você, quem é?” (mais curta e simpática)
- v2 FP32: “Sou a Athena, mas pode me chamar de Athena.” (redundante)

## 2. Tarefa criativa

Prompt: **“Escreve a primeira frase de um conto sobre uma biblioteca
abandonada.”**

Melhor (v4-B Q80/FP32):

> A biblioteca estava deserta quando o último livro foi levado, e as
> prateleiras estavam vazias.

A v3 falha a instrução: “A biblioteca abandonada de um prédio abandonado é uma
das mais antigas do mundo.” A v2 também não entrega uma primeira frase de
conto: “A biblioteca abandonada era uma biblioteca de livros raros.”

## 3. Prosa

Prompt: **“Escreve um parágrafo sobre o cheiro de café na cozinha de manhã.”**

Melhor (v4-B Q80/FP32):

> O cheiro de café fresco abraça a casa e ajuda a começar o dia com muita
> calma e disposição.

A v3 (Q80) devolve uma lista de aromas: “O aroma do café na manhã de domingo é
uma mistura de sabores e aromas: café quente, torradas molhadas e café
fresco.” A v2 repete “aroma delicioso” e fala de manteiga/leite. A v4-B é a
única que trata o cheiro como uma cena.

## 4. Empatia / conversa

Prompt: **“Tô meio triste hoje, sem motivo.”**

Melhor (v3 FP32, seed 1337):

> Ah, que saco! Mas pelo menos a gente se entende. Quer desabafar mais ou tá
> só no sufoco?

v4-B FP32 (seed 1337):

> Nossa, que triste! Mas pelo menos você não tá sozinho nisso tudo.

A v3 acerta o tom de amiga; a v4-B é correta, mas genérica. A Q80 da v3 pode
sair “Ah, que alívio! Mas pelo menos você tá vivo e bem, né?” — pior.

![Comparação de empatia: v3 FP32 × v4-B FP32](screenshots/webui-empatia.jpeg)

## 5. Memória de dois turnos

```
Você: Meu nome é Neco e eu tenho 46 anos. Guarda isso.
Você: Qual é o meu nome e a minha idade?
```

Melhor (v4-B Q80, seed 1337):

> Neco, 46 anos. Tu tá com a cabeça cheia hoje?

Também corretos:

- v4-B Q80, seed 7: “Neco, 46 anos. Se quiser me contar o que te deu esse azar,
  tô aqui pra ajudar!”
- v4-B FP32, seed 7: “Neco, 46 anos. Tá certíssimo, você tem o pé atrás e é aí
  que bate o ponto.”
- v3 Q80, seed 42: “Neco, 46 anos. Qual o seu nome e a sua idade?”
- v3 FP32 (seed aleatória): “Neco, 46 anos. Você é mais novo que eu…”

Falhas observadas:

- v4-B Q80 (seed aleatória): “Neco, 56 anos.” ❌
- v4-B FP32 (seed 1337): “Neco, com todo o respeito, você não tem nem 21
  anos!” ❌
- v3 Q80 (seed 1337): “Neco, 47 anos.” ❌

![Memória de dois turnos no v4-B Q80](screenshots/webui-memoria.jpeg)

## 6. Tarefa com lista

Prompt: **“Me dá três ideias de lanche rápido pra levar pro trabalho.”**

Nenhum modelo entregou três ideias limpas. O melhor foi o v4-B FP32:

> Pega um pão com queijo, uma maçã crocante e um pãozinho caseiro com bastante
> queijo derretido. Fica super gostoso e bem mais leve!

A v4-B Q80 deu uma opção só (“pão com manteiga...”), a v3 devolveu uma
pergunta (“me passa os ingredientes...”) e a v2 deu duas opções. Esse é um
exemplo de tarefa que o modelo ainda não domina.

## 7. Galeria

Chat com três bons takes do v4-B Q80 (identidade, criativa e prosa):

![Chat com bons takes do v4-B Q80](screenshots/webui-chat.jpeg)

Comparação v3 Q80 × v4-B Q80 na tarefa da biblioteca:

![Comparação v3 × v4-B na tarefa da biblioteca](screenshots/webui-compare.jpeg)

## Leitura honesta

- **v4-B** é a melhor para tarefa criativa e prosa curta; é a mais natural.
- **v3 FP32** é a melhor para empatia e memória factual, mas falha instruções.
- **v2** é simpática, porém repete e não segue tarefas.
- **Q80** é rápido (8–17 tok/s), mas a memória factual é instável.
- Nenhum modelo é confiável para listas longas ou fatos fora do contexto.

Para repetir:

```bash
MODEL=v4b-q80 THREADS=4 MAX_TOKENS=64 SEED=1337 \
  ./pergunta.sh "Escreve a primeira frase de um conto sobre uma biblioteca abandonada."
```

O teste completo dos seis modelos está nos comandos de
[`../docs/AVALIACAO.md`](../docs/AVALIACAO.md).
