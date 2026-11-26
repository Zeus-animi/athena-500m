"""Chat interativo com a Athena no formato SFT."""

import argparse
import math
import os
import sys

from .athena_runtime import stream_response
from .modelos import MODEL_IDS, resolve_model
from .conversation import context_length


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default="q80", help=", ".join(MODEL_IDS) + " ou caminho para o modelo")
    parser.add_argument("--no-memory", action="store_true", help="responde a cada turno de forma independente")
    parser.add_argument("--threads", type=int, default=2)
    parser.add_argument("--tokens", type=int, default=0, help="janela total; 0 usa o contexto do modelo")
    parser.add_argument("--max-new-tokens", type=int, default=128)
    parser.add_argument("engine_args", nargs=argparse.REMAINDER)
    args = parser.parse_args()
    if args.threads < 1 or args.max_new_tokens < 1 or (args.tokens and args.tokens < 4):
        parser.error("Use pelo menos 1 thread, 1 token novo e uma janela de 0 ou pelo menos 4.")
    model = resolve_model(args.model)
    try:
        context = context_length(model)
        window = min(context, args.tokens or context)
        timeout = float(os.environ.get("LLM_TIMEOUT", "300"))
        if not math.isfinite(timeout) or timeout <= 0:
            raise ValueError("LLM_TIMEOUT deve ser um número positivo de segundos.")
    except (OSError, ValueError) as exc:
        parser.error(str(exc))
    extra = args.engine_args
    if extra[:1] == ["--"]:
        extra = extra[1:]
    flags = ["-t", "0.7", "-p", "0.9", "-Q", "0", "-e", "0", *extra]
    history = []
    print(f"Athena · {model.name} · janela de {window} tokens. Digite 'limpar' ou 'sair'.")
    terminal = sys.stdout.isatty()

    while True:
        try:
            prompt = input("\nVocê: ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            break
        if prompt.lower() == "sair":
            break
        if prompt.lower() == "limpar":
            history.clear()
            print("Contexto limpo.")
            continue
        if not prompt:
            continue
        parts = []
        if terminal:
            print("Athena: ", end="", flush=True)

        def emit(event):
            if event["type"] == "reset":
                parts.clear()
                if terminal:
                    print("\nAthena: ", end="", flush=True)
            elif event["type"] == "tok":
                parts.append(event["t"])
                if terminal:
                    print(event["t"], end="", flush=True)

        try:
            stats = stream_response(model, prompt, history, threads=args.threads, context=window,
                                    max_tokens=args.max_new_tokens, flags=flags, timeout=timeout, emit=emit)
        except KeyboardInterrupt:
            print("\nGeração interrompida.")
            continue
        except (OSError, ValueError, TimeoutError) as exc:
            print(f"\nErro: {exc}", file=sys.stderr)
            continue
        answer = "".join(parts).strip()
        if not terminal:
            print("Athena: " + answer)
        if stats["omitted_pairs"]:
            total = stats["included_pairs"] + stats["omitted_pairs"]
            print(f"Histórico na janela: {stats['included_pairs']}/{total} pares.", file=sys.stderr)
        if answer and not args.no_memory:
            history.extend(({"role": "user", "content": prompt},
                            {"role": "assistant", "content": answer}))
            history = history[-64:]


if __name__ == "__main__":
    main()
