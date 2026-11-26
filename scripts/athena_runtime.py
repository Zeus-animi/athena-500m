"""Local checkpoint selection and streaming for Athena's CPU engines."""

import codecs
from pathlib import Path
import os
import re
import selectors
import struct
import subprocess
import tempfile
import time

from .conversation import context_length, conversation_budget, get_tokenizer, pack_conversation
from .modelos import MODEL_IDS, ROOT, model_label

RESET_BYTE = b"\x1e"
SAMPLING_FLAGS = {
    "temp": "-t", "topp": "-p", "topk": "-k", "minp": "-a", "ngram": "-g",
    "rep": "-r", "repn": "-l", "qp": "-Q", "seed": "-s", "short": "-e",
}


def discover_models(root=ROOT):
    models = []
    for kind, model_id in MODEL_IDS.items():
        path = Path(root) / model_id
        try:
            window = context_length(path)
            size = path.stat().st_size
        except (OSError, ValueError):
            continue
        models.append({
            "id": model_id, "name": path.name, "kind": kind, "context": window,
            "bytes": size, "label": model_label(kind),
        })
    return models


def engine_name(path):
    with open(path, "rb") as model:
        if model.read(4) == b"24ka":
            return "runq"
    return "run"


def _prepare_response(model, tokenizer, history, prompt, context, max_tokens):
    window = context_length(model)
    limit = min(context or window, window)
    if limit < 4 or max_tokens < 1:
        raise ValueError("Use uma janela de pelo menos 4 tokens e uma resposta de pelo menos 1 token.")
    tok = get_tokenizer(str(tokenizer))
    _, default_floor = conversation_budget(limit)
    packed = pack_conversation(tok, history, prompt, limit, min(max_tokens, default_floor))
    return packed, min(max_tokens, limit - len(packed.tokens) + 1)


def response_prompt(model, tokenizer, history, prompt, context, max_tokens):
    packed, reserve = _prepare_response(model, tokenizer, history, prompt, context, max_tokens)
    return packed.tokens, reserve


def stream_response(model, prompt, history, *, root=ROOT, threads=2, context=0,
                    max_tokens=128, flags=(), timeout=300, emit, disconnected=None):
    """Run one inference, draining stdout and reaping the child on every exit."""
    root = Path(root)
    engine = root / engine_name(model)
    tokenizer = root / "tokenizer.bin"
    if not os.access(engine, os.X_OK):
        raise ValueError(f"Execute make para compilar {engine.name}.")
    packed, reserve = _prepare_response(model, tokenizer, history, prompt, context, max_tokens)
    ids = packed.tokens
    started = time.monotonic()
    env = dict(os.environ, OMP_NUM_THREADS=str(threads), OMP_DYNAMIC="FALSE")
    dec = codecs.getincrementaldecoder("utf-8")(errors="replace")
    with tempfile.TemporaryDirectory(prefix="athena-") as tmp, tempfile.TemporaryFile() as errors:
        token_file = Path(tmp) / "prompt.tokens"
        token_file.write_bytes(struct.pack(f"<{len(ids)}i", *ids))
        cmd = [str(engine), str(model), *flags, "-z", str(tokenizer),
               "-n", str(len(ids) + reserve - 1), "-N", str(reserve),
               "-S", "1", "-m", "generate", "-I", str(token_file)]
        with subprocess.Popen(cmd, cwd=root, env=env, stdout=subprocess.PIPE,
                              stderr=errors, bufsize=0) as proc:
            try:
                with selectors.DefaultSelector() as selector:
                    selector.register(proc.stdout, selectors.EVENT_READ)
                    while True:
                        if disconnected is not None and disconnected():
                            raise ConnectionResetError("Cliente desconectado")
                        remaining = timeout - (time.monotonic() - started)
                        if remaining <= 0:
                            raise TimeoutError("Tempo limite de geração excedido.")
                        if not selector.select(min(0.2, remaining)):
                            continue
                        chunk = os.read(proc.stdout.fileno(), 4096)
                        if not chunk:
                            break
                        for index, part in enumerate(chunk.split(RESET_BYTE)):
                            if index:
                                dec.reset()
                                emit({"type": "reset"})
                            text = dec.decode(part)
                            if text:
                                emit({"type": "tok", "t": text})
                    tail = dec.decode(b"", final=True)
                    if tail:
                        emit({"type": "tok", "t": tail})
                try:
                    proc.wait(timeout=max(0, timeout - (time.monotonic() - started)))
                except subprocess.TimeoutExpired as exc:
                    raise TimeoutError("Tempo limite de geração excedido.") from exc
            finally:
                if proc.poll() is None:
                    proc.kill()
                    proc.wait()
        errors.seek(0)
        stderr = errors.read(16384).decode("utf-8", "replace")
    if proc.returncode:
        raise ValueError(stderr.strip() or f"O motor encerrou com código {proc.returncode}.")
    match = re.search(r"achieved tok/s:\s*([\d.]+)", stderr)
    count = re.search(r"^output tokens: (\d+)$", stderr, re.MULTILINE)
    return {
        "output_tokens": int(count[1]) if count else None,
        "type": "done", "tok_s": float(match[1]) if match else None,
        "secs": round(time.monotonic() - started, 2),
        "prompt_tokens": len(ids), "max_new_tokens": reserve,
        "included_pairs": packed.included_pairs, "omitted_pairs": packed.omitted_pairs,
    }
