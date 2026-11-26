# Créditos e licenças de terceiros

## llama2.c / babyllama.c

Os motores em C (`run.c`, `runq.c`), os headers `engine_*.h`, o formato binário
de pesos e partes de `scripts/model.py`, `scripts/tokenizer_bpe.py` e
`scripts/llama2c_io.py` derivam do projeto **babyllama.c** — o
[**llama2.c**](https://github.com/karpathy/llama2.c) de Andrej Karpathy, que
mostra como treinar um “baby Llama 2” em PyTorch e rodá-lo em um único arquivo
C. O [`EN10/BabyLlama`](https://github.com/EN10/BabyLlama) também foi uma
referência de treino pequeno.

Licença original:

```
MIT License

Copyright (c) 2023 Andrej

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
```

As modificações da Athena (SFT em formato de turnos, chat, penalidade de
repetição, bloqueio de n-gramas, Q80 com grupo 64, WebUI, ferramentas de
treino e avaliação) estão sob a licença MIT deste repositório.

## Modelo base

Os pesos publicados são derivados de um modelo base de 235M treinado pelo
autor deste projeto. Antes de reutilizar os pesos comercialmente, verifique a
licença e a procedência dos dados usados no treinamento original.
