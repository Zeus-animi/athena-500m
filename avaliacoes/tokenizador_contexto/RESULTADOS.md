# Tokenização e memória nas seis Athena

Em 24 de novembro de 2026, os três modelos v2, v3 e v4-B foram testados em Q80 e FP32, com os pesos originais, em CPU. As seis exportações usam os dois executáveis da raiz. `runq` carrega Q80 e `run` carrega FP32. O mesmo vocabulário de 32.000 peças atende às três versões. [Escolha do modelo no terminal e na WebUI](../../MODELOS.md)

## Memória com uma janela curta

Em dois turnos, o usuário primeiro cogitou o nome **Nico** para o papagaio e depois informou que ele se chama **Tito**. No terceiro turno, perguntou o nome. Com uma janela de 64 tokens e um pedido de até 64 tokens de resposta, o programa anterior enviava apenas os 12 tokens da pergunta. A versão atual inclui os dois pares anteriores, totaliza 43 tokens de entrada e permite gerar até 22. O primeiro token é previsto na última posição da entrada.

| Versão | Q80 antes | Q80 depois | FP32 antes | FP32 depois |
|---|---:|---:|---:|---:|
| v4-B | 0/2 | 2/2 | 0/2 | 2/2 |
| v3 | 0/2 | 2/2 | 0/2 | 2/2 |
| v2 | 0/2 | 1/2 | 0/2 | 1/2 |

O critério exige que a resposta mencione Tito e omita Nico. Na seed 19, a v4-B Q80 respondeu “É Tito, sim.” e a v2 respondeu “Ele é Nico.” nos dois formatos. Com a seed 73, as seis exportações recuperaram Tito. Com um pedido menor, de até 16 tokens, ambas as versões do programa já incluíam todo o histórico e acertavam 10/12. Esses números descrevem a recuperação de um fato em uma conversa.

O chat agora reserva para a resposta até um quarto da janela, com teto de 64 tokens ou o máximo solicitado, o que for menor. Depois de encaixar a pergunta atual e os pares completos mais recentes, usa o espaço disponível até o máximo solicitado. Uma pergunta que cabe sozinha pode ocupar toda a janela. Se o histórico recebido precisar ser encurtado, o terminal e a WebUI informam a quantidade de pares incluídos.

## Por que um emoji virava palavras

O tokenizador antigo convertia cada byte UTF-8 desconhecido no ID igual ao valor do byte mais três. O arquivo `tokenizer.bin` contém zero peças especiais do tipo `<0xXX>`. Neste vocabulário, esses IDs já pertencem a pedaços de palavras. Para 😊, os IDs 243, 162, 155 e 141 significam `ez`, `idade`, `ação` e ` G`. O modelo recebia `ezidadeação G` na posição do emoji. Outro exemplo é a entrada `A\n\nB`, que voltava como `AesesB` ao ser decodificada.

Os dois motores passaram a compartilhar a mesma implementação em C. A entrada usa as peças que realmente existem no vocabulário. Uma sequência de quebras ou tabulações ausentes vira um espaço, o caractere `…` vira três pontos e cada outro caractere ausente vira um único `<unk>`. Isso perde a identidade dos emojis desconhecidos. Os pesos ainda podem gerar a sequência antiga na saída. Somente os tokens especiais de início e fim contêm uma quebra de linha neste arquivo. As peças comuns disponíveis para gerar texto não representam parágrafos com linhas em branco.

No arquivo `dados/athena_contexto/train.jsonl`, os dois motores C e o Python produziram IDs idênticos para as **51.080 mensagens** dos 6.233 exemplos. Das mensagens, 50.192 usavam apenas caracteres representáveis e conservaram todos os IDs anteriores. As outras 888 tiveram mudança de IDs e pertenciam a 746 exemplos. A leitura do corpus incluiu 372 quebras de linha, 266 sinais de reticências e 40 ocorrências de 😊 ausentes do vocabulário. A verificação também cobre um vocabulário artificial com peças de byte em ordem invertida e empates de pontuação nas fusões.

## As 168 respostas

Cada versão do programa terminou as 84 gerações e devolveu texto em todas elas. Foram sete situações, seis arquivos de pesos, seeds 19 e 73, duas threads e uma tentativa por combinação. Todos os pares usaram os mesmos pesos, prompts, históricos e parâmetros de amostragem. O teste de prosa permitiu até 100 tokens de saída.

| Situação e critério | Antes | Depois |
|---|---:|---:|
| Nome no próprio prompt com espaço, menciona Tito e omite Nico | 12/12 | 12/12 |
| Quebras de linha, resposta idêntica à do controle com espaço | 0/12 | 12/12 |
| Tabulação, resposta idêntica à do controle com espaço | 0/12 | 12/12 |
| Emoji no prompt, menciona Tito e omite Nico | 11/12 | 10/12 |
| Nome no histórico, pedido de até 64 tokens, menciona Tito e omite Nico | 0/12 | 10/12 |
| Nome no histórico, pedido de até 16 tokens, menciona Tito e omite Nico | 10/12 | 10/12 |
| Prosa, entrega exatamente três parágrafos separados por linhas em branco | 0/12 | 0/12 |

No caso do emoji, a v3 FP32 caiu de dois acertos para um. Nos testes de prosa e no controle com espaço, cada resposta foi idêntica à do mesmo modelo e seed antes da mudança. Os registros preservam também os textos que erraram. [Respostas anteriores](respostas_anterior.jsonl) · [Respostas atuais](respostas_atual.jsonl)

## Tempo para transformar texto em tokens no C

O motor anterior procurava a melhor fusão percorrendo a sequência inteira a cada passo. A versão atual mantém os pares candidatos em uma fila de prioridade e atualiza os vizinhos da peça fundida. Em empates, preserva a fusão mais à esquerda.

| Entrada UTF-8 | Tokens obtidos | Mediana antes | Mediana depois |
|---:|---:|---:|---:|
| 296 bytes | 67 | 14,623 ms | 0,385 ms |
| 1.184 bytes | 259 | 171,864 ms | 0,885 ms |
| 2.960 bytes | 643 | 1.187,593 ms | 2,882 ms |

As medições foram feitas no Core i5-6300U, com o vocabulário já carregado e cinco chamadas por versão, alternando a ordem. Os IDs gerados foram idênticos. Os tempos cobrem apenas a codificação da entrada em C. A geração dos tokens de saída usa outra rotina. O chat lançado pelo terminal e a WebUI já entregam a entrada tokenizada em Python. [Medições individuais e contagens](medidas.json)

## Comparação numérica dos motores

Para verificar o cálculo do modelo, o benchmark com `--baseline` entrega os mesmos IDs à versão anterior e à atual. O texto de prova continha CRLF e 😊. Com os 18 tokens de entrada fixados e 40 passos, o teste comparou os 32.000 logits em cada uma de 23 posições. Com os pesos v4-B, as versões anterior e atual produziram arquivos idênticos byte a byte em Q80. O resultado se repetiu em FP32. Cada comparação usou o mesmo formato nos dois lados. [IDs e resultados numéricos](logits_fixos.json)

## Verificação local e reprodução

Os dois executáveis passaram nos testes unitários em C. Os 29 testes Python de inferência passaram, incluindo a execução dos seis arquivos de pesos pela API da WebUI. No menu do terminal, a seleção da v3 Q80 abriu o modelo escolhido e permitiu conversar em dois turnos. A WebUI iniciada por `./llm.sh --model v3-q80 --web` anunciou esse modelo como seleção inicial e serviu os três seletores de conversa e comparação.

Por HTTP local, a v4-B Q80 e a v2 Q80 receberam os mesmos 43 tokens de contexto no caso do papagaio. Com a janela reduzida para 20, a API informou que os dois pares anteriores tinham ficado de fora. A tokenização nos dois motores também foi executada com AddressSanitizer e UndefinedBehaviorSanitizer em entradas de tamanho crescente.

Na raiz de `New-Athena`, os comandos abaixo verificam a inferência e reproduzem a comparação. Os scripts de avaliação regravam os dois JSONL de respostas e o JSON de medidas. As execuções usam CPU e os pesos existentes.

```bash
make -j2 test-inference
python3 avaliacoes/tokenizador_contexto/comparar.py anterior
python3 avaliacoes/tokenizador_contexto/comparar.py atual
python3 avaliacoes/tokenizador_contexto/verificar.py
```

Para repetir a comparação numérica em Bash, use os dois formatos com o mesmo texto.

```bash
for motor in runq run; do
    python3 scripts/benchmark_engine.py --engine "$motor" --repeats 1 --steps 40 \
        --baseline archived/2026-11-24_antes-da-correcao-do-tokenizador \
        --prompt $'O meu papagaio se chama Tito.\r\nQual é o nome dele? 😊'
done
```

O código e os executáveis anteriores não são publicados neste repositório; o
benchmark aceita qualquer diretório de fontes antigas em `--baseline`.
