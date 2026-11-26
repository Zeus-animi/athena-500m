# Escolher uma Athena

As versões v2, v3 e v4-B usam os mesmos dois motores C. O formato dos pesos
determina o executável: `runq` lê Q80 e `run` lê FP32. Os modelos exportados
têm 37 camadas, dimensão 1.024, 16 cabeças de atenção, vocabulário de 32.000
tokens e janela de 1.024 tokens. Todos usam o `tokenizer.bin` da raiz.

> **Os pesos não ficam no git.** Baixe com `./scripts/baixar_modelos.sh` ou
> pelos [Releases](https://github.com/Zeus-animi/athena-500m/releases).

| Versão | Q80 · `runq` | FP32 · `run` |
|---|---|---|
| v4-B (atual) | `q80` ou `v4b-q80` | `fp32` ou `v4b-fp32` |
| v3 | `v3-q80` | `v3-fp32` |
| v2 | `v2-q80` | `v2-fp32` |

## Download

```bash
./scripts/baixar_modelos.sh            # status
./scripts/baixar_modelos.sh v4b-q80    # 508 MB
./scripts/baixar_modelos.sh v3-q80     # 508 MB
./scripts/baixar_modelos.sh v4b-fp32   # 1,9 GB
./scripts/baixar_modelos.sh base-235m  # 420 MB comprimido
```

## Terminal ou SSH

Na pasta do projeto, execute `./llm.sh`, pressione **m** e escolha o número da
versão e do formato. Depois use **g** para perguntar, **c** para conversar com
memória ou **w** para abrir a WebUI com essa escolha.

```bash
./llm.sh --list-models
./llm.sh --model v3-fp32 --chat
./pergunta.sh --model v2-q80 "Quem é você?"
MODEL=v4b-fp32 ./llm.sh --ask "O que é fotossíntese?"
./testar_modelos.sh "Quem é você?"
```

O último comando testa todos os modelos instalados em sequência. Use
`--model` antes da pergunta para testar um só. O chat e a pergunta usam v4-B
Q80 por padrão e também aceitam o caminho de um arquivo de pesos compatível.

## WebUI

Execute `./llm.sh --web` e abra `http://127.0.0.1:8080`. Na aba **Conversa**,
o seletor no topo mostra a versão e o formato. Na aba **Comparar**, escolha um
modelo por painel. Os dois recebem o mesmo prompt, com a mesma seed, uma vez
cada e sem histórico.

Para iniciar com uma versão específica, use
`./llm.sh --model v3-fp32 --web`. Ao iniciar sem indicar um modelo, o
navegador recupera a última seleção disponível. O catálogo de arquivos usados
pelos lançadores e pela WebUI fica em `scripts/modelos.py`.

## Repetição e contexto

Os motores aplicam a penalidade de repetição e o bloqueio de n-gramas aos
tokens gerados no turno atual. A pergunta e as mensagens anteriores continuam
disponíveis para atenção, o que permite usar nomes, locais e expressões
fornecidos pelo usuário. O ajuste vale para Q80 e FP32 de todas as versões.

Para conversar, use `./llm.sh --chat`. O modo nativo `-m chat` também usa o
formato de turnos da Athena e aceita `-N` como limite de tokens por resposta.
O parâmetro `-n` limita a janela total da sessão nativa.

A comparação dos binários está em `avaliacoes/penalidade_em_producao/`.

No chat do terminal e na WebUI, o limite de saída indica o máximo que a Athena
pode responder. Ao montar a entrada, o programa preserva a pergunta inteira e
inclui os pares mais recentes de pergunta e resposta que couberem. Se algum par
recebido ficar de fora, as duas interfaces mostram quantos entraram na janela.

## Caracteres de entrada

Os dois motores compartilham o tokenizador de `engine_tokenizer.h`. O chat do
terminal e a WebUI preparam os IDs com a implementação equivalente em Python.
Neste vocabulário, quebras de linha e tabulações consecutivas viram um espaço,
o sinal de reticências vira três pontos e emojis ausentes recebem o token de
desconhecido. Os pesos recebem a mesma sequência para uma pergunta separada
por um espaço, uma tabulação ou duas quebras de linha.

Para testar os executáveis, o terminal e a API da WebUI em CPU, execute
`make test-inference` na raiz.

## Hashes

```
c209bfbec7062c1ac92149fadfbce0e3d942bfb3e06036f71efae5bb65ac8b6f  v4b-q80
062f6824f88be2b8fd71524e54fa708a8575d3228e9da7f59ddf8dc461c80d07  v4b-fp32
22a74d8ce729d9e5a478fb3d3539916596528fb3459a1f8dfece48ccf2ddccdb  v3-q80
73d759e5ecf31709b4fa12fd32926b8132f2808250018099380079c124dbefeb  v3-fp32
29e8d8cf75a3e8962edda85cfc3d58853329010517168e7b5d79681a23f70343  v2-q80
e1a6ab0b7a6dbe55584bf3845fc6fdca83bedcbc58db14bf171e279cf6212980  v2-fp32
```

A v4-B é a atual, escolhida por naturalidade. A v3 época 1 é o fallback de
memória: no teste de dois turnos, foi a que respondeu “Neco, 46 anos”
corretamente no FP32. Veja `docs/AVALIACAO.md`.
