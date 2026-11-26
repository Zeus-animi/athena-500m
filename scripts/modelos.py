"""Catálogo dos modelos exportados para os motores C da Athena."""

import argparse
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
MODEL_IDS = {
    "q80": "modelos-v4/athena-500m-1024-v4b-q80.bin",
    "fp32": "modelos-v4/athena-500m-1024-v4b-fp32.bin",
    "v3-q80": "modelos-v3/athena-500m-1024-v3-q80.bin",
    "v3-fp32": "modelos-v3/athena-500m-1024-v3-fp32.bin",
    "v2-q80": "modelos-v2/athena-500m-1024--v2-q80.bin",
    "v2-fp32": "modelos-v2/athena-500m-1024-v2-fp32.bin",
}


def model_label(kind):
    version, _, precision = kind.rpartition("-")
    return f"Athena {version or 'v4-B'} · {precision.upper()}"


def resolve_model(value):
    if value in ("v4b-q80", "v4b-fp32"):
        value = value.removeprefix("v4b-")
    if value in MODEL_IDS:
        return ROOT / MODEL_IDS[value]
    path = Path(value)
    return path.resolve() if path.is_file() else ROOT / path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", nargs="?", help="atalho ou caminho para um arquivo")
    args = parser.parse_args()
    if args.model is not None:
        path = resolve_model(args.model)
        if not path.is_file():
            parser.exit(2, f"Modelo indisponível: {path}\n")
        print(path)
    else:
        for kind, name in MODEL_IDS.items():
            if (ROOT / name).is_file():
                print(f"{kind}\t{model_label(kind)}")


if __name__ == "__main__":
    main()
