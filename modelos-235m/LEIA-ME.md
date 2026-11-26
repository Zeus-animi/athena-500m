# Base 235M

Modelo de partida **treinado do zero pelo autor**: 16 blocos, dim 1024, hidden
2752, 16 heads, vocab 32k, janela 256. O `finetune.py --layers 37` expande para
37 blocos com `wo`/`w2` zerados e preserva a função no passo zero.

Os pesos não ficam no git. Baixe e descompacte com:

```bash
./scripts/baixar_modelos.sh base-235m
```

O arquivo final fica em `modelos-235m/athena-235m-fp32.bin` (~897 MB).
