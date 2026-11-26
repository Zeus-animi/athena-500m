# Exemplos sintéticos

Estes arquivos existem para testar o pipeline sem usar o corpus original.
Eles foram escritos para este repositório e são livres.

- `prosa_exemplo.jsonl`: formato de pré-treino (`{"text": ...}`).
- `sft_exemplo.jsonl`: formato de SFT (`messages`, com um exemplo de
  `last_assistant_only`).

Eles são pequenos de propósito: servem para um smoke test em CPU, não para
treinar um modelo útil. Veja `docs/REPRODUZINDO.md` para os comandos.
