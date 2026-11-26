# Scripts

## Inferência e avaliação

| Script | Para que serve |
|---|---|
| `chat_cli.py` | chat no terminal com memória (`python3 -m scripts.chat_cli`) |
| `modelos.py` | catálogo de atalhos (`q80`, `v3-fp32`, ...) |
| `conversation.py` | empacotamento de contexto/treino |
| `athena_runtime.py` | ponte Python ↔ engine C (streaming e estatísticas) |
| `avaliar_modelo.py` | bateria fixa de 23 prompts |
| `comparar_avaliacoes.py` | tabela lado a lado de duas avaliações |
| `formatar_amostras.py` | gera `amostras/AMOSTRAS_20.md` |
| `benchmark_engine.py` | benchmark/verificação de logits da engine |
| `gerar_amostras.py` | amostras de um checkpoint FP32 via PyTorch |

## Dados e treino

| Script | Para que serve |
|---|---|
| `pretok.py` | tokeniza JSONL em `x.dat`/`y.dat` (int16) |
| `finetune.py` | pré-treino/SFT, retomada e exportação FP32 |
| `export_q80.py` | quantiza FP32 → Q80 |
| `exportar_checkpoint.py` | exporta um `.pt` para llama2c FP32 |
| `criar_modelo_base.py` | cria um base aleatório para smoke test |
| `amostrar_livros_athena.py` | amostra trechos de um corpus de livros |
| `preparar_corpus_integral.py` | junta treino + suplemento com dedup |
| `validar_sft_novo.py` | valida schema, máscara, duplicata e vazamento |
| `preparar_correcoes_v4.py` | repete comportamento 3× e memória 1× |
| `treinar_athena_500m_integral.sh` | pipeline completo de pré-treino + SFT |
| `treinar_athena_500m_piloto.sh` | piloto curto em GPU |
| `treinar_v3.sh` / `treinar_v4.sh` | receitas de SFT das versões |
| `treinar_sweep_v4.sh` | roda as variantes A/B/C |
| `avaliar_sweep_v4.sh` | avalia v3 e A/B/C |
| `subir_v4.sh` | envia base/dados/scripts para uma GPU |
| `baixar_paralelo.sh` | baixa um arquivo grande por dois caminhos |
| `baixar_modelos.sh` | baixa os pesos dos Releases |

## Pipeline de correções on-policy

`v4_pipeline.py` orquestra perguntas, respostas, correções e validação. Ele
depende de uma CLI externa **`agy`** (usada com Gemini 3.8 Flash High) para
gerar perguntas e corrigir respostas. Sem ela, você pode usar outro modelo ou
corrigir manualmente; o formato de saída é JSONL de SFT.

Os scripts `marcar_reprovado.py`, `revisar_memoria.py`,
`recorrigir_reprovados.py` e `reverter_recorrigidos.py` são ferramentas de
revisão humana do corpus de correções. Eles esperam a pasta
`dados/athena_contexto/v4_correcoes/` com a estrutura descrita no topo de cada
arquivo.

## Legado

Os caminhos de dados (`dados/athena_contexto`, `dados/sft_v4`, etc.) vêm do
projeto original. Ajuste-os para o seu corpus. O que importa é o formato
JSONL, não o nome da pasta.
