# Dados

## O que não está aqui

Este repositório **não redistribui**:

- o corpus de livros usado no pré-treino;
- os JSONL de SFT;
- os dados de correção on-policy;
- os COTs do projeto anterior;
- checkpoints `.pt` e memmaps `x.dat`/`y.dat`.

Motivo: direitos autorais dos livros e privacidade/escopo dos dados de
instrução. O que está publicado é o **formato**, o pipeline e os números
agregados.

## Estatísticas do corpus original

### Livros (pré-treino)

| Item | Treino | Validação |
|---|---:|---:|
| Livros | 17.917 | 195 |
| Trechos | 1.714.031 | 19.677 |
| Caracteres | 8.056.239.994 | 93.427.135 |
| Palavras | 1.345.159.819 | 15.461.846 |

Candidatos: 19.865. Aceitos: 18.367. Descartados por idioma/sem texto: 1.392;
texto curto: 94; erros de arquivo: 12. Duplicatas removidas: 255 livros e
66.016 trechos. O split é por livro: o mesmo `book_id` nunca aparece nas duas
partições.

O suplemento DjVu acrescentou 219 trechos elegíveis, resultando em 1.714.250
trechos de treino.

### SFT

| Versão | Exemplos | Composição |
|---|---:|---|
| v1 | 6.233 | conversa 4.200; tarefas 900; memória 640; factual 400; identidade 93 |
| v2 | 7.233 | v1 + 1.000 correções |
| v3 | 16.233 | v2 + 10.000 novos |
| v4 | 40.233 | replay 16.233 + 10.000 correções (comportamento 3×, memória 1×) |

A validação de SFT tem 210 exemplos, separados em `geral` e `memória`.

## Formatos JSONL

### Prosa / pré-treino

Um objeto por linha:

```json
{"text": "Texto contínuo do documento. Pode ter vários parágrafos."}
```

O `text` é tokenizado com BOS/EOS. Janelas de 1.024 tokens se sobrepõem em 128
tokens para preservar o contexto entre cortes. O alvo é o próximo token; não
há máscara nesse modo.

### SFT

```json
{
  "messages": [
    {"role": "user", "content": "Meu nome é Neco e eu tenho 46 anos. Guarda isso."},
    {"role": "assistant", "content": "Anotado: Neco, 46 anos."},
    {"role": "user", "content": "Qual é o meu nome e a minha idade?"},
    {"role": "assistant", "content": "Neco, 46 anos."}
  ],
  "last_assistant_only": true
}
```

Regras:

- `role` é `user` ou `assistant`.
- `content` não pode ser vazio.
- O último turno deve ser do assistente.
- `last_assistant_only: true` supervisiona só a última resposta; útil para
  memória, para o modelo não aprender a repetir o fato da pergunta anterior.
- Sem `last_assistant_only`, todas as respostas do assistente são
  supervisionadas.
- O formato alternativo `instruction`/`input`/`output` também é aceito pelo
  `pretok.py`, mas `messages` é o formato principal.

Cada turno é codificado como `BOS + conteúdo + EOS`. O label do primeiro token
é `-1` (o BOS não é previsto); o restante recebe os IDs. Turnos do usuário
ficam com label `-1`.

### SFT de memória em dois turnos

O corpus da v3/v4 usa o fato na própria pergunta na maioria dos casos. Isso
tem uma consequência: o modelo aprende a “repetir o fato da frase” mais do que
a “recordar entre turnos”. Para uma v5, o ideal é um corpus com o fato no
primeiro turno e a cobrança no segundo, como no exemplo acima.

## Limpeza e deduplicação

O pipeline original:

1. extraiu texto de EPUB/MOBI/PDF/PRC/TXT;
2. descartou arquivos sem texto ou fora de português;
3. normalizou espaços e removeu lixo de conversão;
4. deduplicou por hash do texto normalizado (NFKC, casefold, espaços
   colapsados);
5. separou treino/validação por `book_id`;
6. no SFT, comparou hashes contra treino, validação e corpus anterior para
   evitar vazamento;
7. validou schema, papéis, máscara, idioma, tamanho e tokens reais.

O `scripts/validar_sft_novo.py` implementa as checagens 6 e 7. O
`scripts/preparar_corpus_integral.py` implementa a deduplicação do suplemento.

## Como montar o seu corpus

1. Reúna documentos que você tem direito de usar.
2. Extraia o texto (a ferramenta de extração não está incluída; use
   `ebooklib`, `pdftotext`, `calibre` etc.).
3. Gere um JSONL `{"text": ...}` por trecho/documento.
4. Separe validação por documento, não por linha.
5. Tokenize com `scripts/pretok.py`.
6. Treine com `scripts/finetune.py`.

Para SFT, escreva ou gere pares `user`/`assistant` no formato acima. Mantenha
respostas curtas (1–3 frases) se o objetivo for conversa; respostas longas
dominam o loss e pioram o estilo.

## Tokenizer

`tokenizer.bin` é o vocabulário BPE de 32.000 tokens usado por todas as
versões. Ele é necessário para treinar e para rodar. Não é um corpus; é o
vocabulário (com scores de merge) no formato do llama2.c.

Se você treinar um vocabulário novo, terá que re-treinar o modelo do zero (o
embedding depende do vocabulário) e ajustar `scripts/tokenizer_bpe.py`.

## Licença dos dados

Você é responsável pelos dados que usar. Livros, conversas e COTs podem ter
licenças próprias. O projeto não concede licença sobre o corpus original e não
o distribui.
