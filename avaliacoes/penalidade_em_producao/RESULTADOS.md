# Verificação dos motores instalados

Comparação dos seis arquivos de pesos, usando quatro prompts novos por arquivo, a seed 1337, duas threads e uma tentativa em cada motor. O teste de prosa permitiu até 160 tokens. A tabela conta quantos dos seis arquivos atenderam ao critério. Os textos integrais ficam em `pares.jsonl`.

| Critério | Antes | Depois |
|---|---:|---:|
| Zeca sem repetir Bento | 3/6 | 6/6 |
| Menciona a caixa amarela | 2/6 | 5/6 |
| Copia a frase exatamente | 0/6 | 2/6 |
| Entrega três parágrafos | 0/6 | 0/6 |

A presença do nome ou local mede recuperação literal. Algumas respostas ainda acrescentaram detalhes inventados. Cada critério usou um prompt e uma seed.

Os dois motores passaram nos testes unitários em C e os 25 testes Python de inferência e WebUI passaram. A comparação numérica com os motores arquivados produziu logits idênticos no prompt de verificação em FP32 e Q80.

Para repetir as 24 comparações, execute `python3 avaliacoes/penalidade_em_producao/comparar.py` na raiz do projeto.
