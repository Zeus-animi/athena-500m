# Entregas — Athena 500M

Esta pasta guarda o histórico de cada execução: logs, hashes e decisões. Os
checkpoints `.pt` e os pesos `.bin` não são versionados; os pesos atuais ficam
nos Releases e os checkpoints podem ser regenerados com os scripts.

## Estrutura

```
entregas/
  pretreino/logs/   integral.log, prep.log (tokenização e cobertura)
  sft_v1/logs/      sft_v1.log e validações prosa/diálogo
  sft_v2/logs/      sft_v2.log e validações
  sft_v3/logs/      sft_v3.log (época 1 e época 2)
  sft_v4/           DECISAO.md do sweep A/B/C
  comparacao/       losses v1 × v2
  final/            hashes das versões
```

## Status

- [x] Corpus integral (1.714.250 trechos, 1,955 B tokens úteis)
- [x] Pré-treino 500M (52.985 steps, prosa 2,9770)
- [x] SFT v1 (6.233 exemplos: geral 2,7946 / memória 0,8714 / prosa 3,2484)
- [x] SFT v2 (7.233 exemplos: geral 2,7995 / memória 0,8375 / prosa 3,2573)
- [x] v3 (16.233 exemplos; época 1 2,7744/0,6740/3,3165; época 2 overfitou)
- [x] Sweep A/B/C da v4 e escolha da v4-B por naturalidade
- [x] v4-B publicada como modelo atual; v3 época 1 como fallback de memória

## Leitura honesta

A prosa melhorou muito; a conversa ficou no nível da 235M. O gargalo é o
corpus de SFT, não a arquitetura. A v4-B foi escolhida por estilo, não por
loss, e piora memória de fatos em dois turnos. O próximo passo real é um
corpus de memória em dois turnos e mais avaliação de geração livre.

## Onde estão os artefatos grandes

| Artefato | Onde |
|---|---|
| Pesos atuais | Releases (`./scripts/baixar_modelos.sh`) |
| Checkpoints `.pt` | gerados em `checkpoints/` (não versionados) |
| Corpus/SFT | não publicados (direitos/privacidade) |
| Logs e hashes | esta pasta |
