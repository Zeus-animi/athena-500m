#!/usr/bin/env python3
"""WebUI local da Athena, com geração na CPU e eventos SSE."""

import argparse
from collections import deque
import hmac
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import math
import os
from pathlib import Path
import select
import socket
import sys
import threading
import time
from urllib.parse import quote, urlsplit

WD = Path(__file__).resolve().parent
ROOT = WD.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.athena_runtime import MODEL_IDS, SAMPLING_FLAGS, discover_models, stream_response
from scripts.modelos import resolve_model

LOG = WD / "geracoes.jsonl"
ADMIN_PASS = os.environ.get("LLM_ADMIN_PASSWORD", "")
ENGINE_TIMEOUT = float(os.environ.get("LLM_TIMEOUT", "300"))
MAX_THREADS = os.cpu_count() or 1
DEFAULT_THREADS = min(2, MAX_THREADS)
_engine_slot = threading.BoundedSemaphore(1)
_log_lock = threading.Lock()

OPTION_SPECS = {
    "temp": (0.7, 0, 5, float), "topp": (0.9, 0, 1, float),
    "topk": (40, 0, 32000, int), "minp": (0.05, 0, 1, float),
    "ngram": (3, 0, 32, int), "rep": (1.15, 1, 10, float),
    "repn": (64, 0, 4096, int), "qp": (0, 0, 1, float),
    "nt": (0, 0, 4096, int), "max_tokens": (128, 1, 4096, int),
    "seed": (0, 0, 2147483647, int),
    "threads": (DEFAULT_THREADS, 1, MAX_THREADS, int), "short": (0, 0, 1, int),
    "memory": (1, 0, 1, int),
}


def log_event(obj):
    obj["when"] = time.strftime("%Y-%m-%d %H:%M:%S")
    with _log_lock, open(LOG, "a", encoding="utf-8") as f:
        f.write(json.dumps(obj, ensure_ascii=False) + "\n")


def read_log(limit=800):
    rows = deque(maxlen=limit)
    try:
        with _log_lock, open(LOG, encoding="utf-8") as f:
            for line in f:
                try:
                    row = json.loads(line)
                except ValueError:
                    continue
                if isinstance(row, dict):
                    rows.append(row)
    except FileNotFoundError:
        pass
    return list(reversed(rows))


def list_models():
    return discover_models(ROOT)


def validate_options(data):
    result = {}
    for key, (default, low, high, kind) in OPTION_SPECS.items():
        raw = data.get(key, default)
        value = kind(raw)
        if not math.isfinite(value) or not low <= value <= high or (kind is int and float(raw) != value):
            raise ValueError(f"{key} deve estar entre {low} e {high}.")
        result[key] = value
    if 0 < result["nt"] < 4:
        raise ValueError("A janela de contexto deve ser automática ou ter pelo menos 4 tokens.")
    if not result["seed"]:
        result["seed"] = int.from_bytes(os.urandom(4), "little") % 2147483647 + 1
    return result


def stream_engine(model_id, prompt, opts, emit, meta=None, disconnected=None):
    if model_id not in {model["id"] for model in list_models()}:
        emit({"type": "error", "msg": "Modelo inválido."})
        return
    path = Path(ROOT) / model_id
    meta = meta or {}
    history = meta.get("history", []) if opts["memory"] else []
    flags = [part for key, flag in SAMPLING_FLAGS.items() for part in (flag, str(opts[key]))]
    if meta.get("comparison"):
        flags.extend(["-A", "1"])
    parts = []

    def capture(event):
        if event["type"] == "reset":
            parts.clear()
        else:
            parts.append(event["t"])
        emit(event)

    try:
        stats = stream_response(path, prompt, history, root=ROOT, threads=opts["threads"],
                                context=opts["nt"], max_tokens=opts["max_tokens"], flags=flags,
                                timeout=ENGINE_TIMEOUT, emit=capture, disconnected=disconnected)
    except (BrokenPipeError, ConnectionResetError):
        raise
    except (OSError, ValueError) as exc:
        emit({"type": "error", "msg": str(exc)})
        return

    stats["seed"] = opts["seed"]
    if ADMIN_PASS:
        try:
            log_event({**opts, **stats, "client_ip": meta.get("ip", "?"),
                       "chat_id": meta.get("chat_id"), "chat_title": meta.get("chat_title"),
                       "history": history, "prompt": prompt, "resposta": "".join(parts).strip(),
                       "model": model_id})
        except OSError as exc:
            print(f"Falha ao gravar histórico: {exc}", file=sys.stderr)
    emit(stats)


class Handler(BaseHTTPRequestHandler):
    timeout = 15
    initial_model = None

    def log_message(self, *args):
        pass

    def _respond(self, content, mime, status=200):
        self.send_response(status)
        self.send_header("Content-Type", mime)
        self.send_header("Content-Length", str(len(content)))
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.end_headers()
        self.wfile.write(content)

    def _json(self, obj, status=200):
        self._respond(json.dumps(obj, ensure_ascii=False).encode(), "application/json; charset=utf-8", status)

    def do_GET(self):
        path = urlsplit(self.path).path
        static = {"/": "index.html", "/index.html": "index.html", "/admin": "admin.html",
                  "/app.js": "app.js"}
        if path in static:
            mime = "text/javascript" if path == "/app.js" else "text/html"
            self._respond((WD / "static" / static[path]).read_bytes(), f"{mime}; charset=utf-8")
        elif path == "/api/models":
            self._json({"models": list_models(), "initial_model": self.initial_model, "admin": bool(ADMIN_PASS),
                        "options": {key: {"default": default, "min": low, "max": high}
                                    for key, (default, low, high, _) in OPTION_SPECS.items()}})
        elif path == "/api/admin/log":
            auth = self.headers.get("Authorization", "")
            encoded_password = quote(ADMIN_PASS, safe="!~*'()")
            expected = f"Bearer {encoded_password}".encode()
            if not ADMIN_PASS or not hmac.compare_digest(auth.encode("latin-1"), expected):
                self._json({"error": "Acesso administrativo indisponível ou senha incorreta."}, 401)
            else:
                self._json({"log": read_log()})
        else:
            self.send_error(404)

    def _disconnected(self):
        readable, _, _ = select.select([self.connection], [], [], 0)
        if not readable:
            return False
        try:
            return not self.connection.recv(1, socket.MSG_PEEK)
        except (BlockingIOError, TimeoutError):
            return False

    def do_POST(self):
        comparison = self.path == "/api/compare"
        if not comparison and self.path != "/api/chat":
            self.send_error(404)
            return
        try:
            size = int(self.headers.get("Content-Length", 0))
            if not 0 < size <= 131072:
                raise ValueError("O pedido deve ter até 128 KiB.")
            data = json.loads(self.rfile.read(size))
            if not isinstance(data, dict):
                raise ValueError("O pedido deve ser um objeto JSON.")
            prompt = data.get("prompt")
            if not isinstance(prompt, str) or not prompt.strip() or len(prompt.encode()) > 16384:
                raise ValueError("Mensagem vazia ou maior que 16 KiB.")
            model_id = data.get("model")
            available = {m["id"] for m in list_models()}
            if comparison:
                pair = data.get("models", [MODEL_IDS["q80"], MODEL_IDS["fp32"]])
                if (not isinstance(pair, list) or len(pair) != 2 or
                        not all(isinstance(item, str) for item in pair) or pair[0] == pair[1]):
                    raise ValueError("Escolha dois modelos diferentes.")
                if not all(item in available for item in pair):
                    self._json({"error": "Um dos modelos selecionados está indisponível."}, 409)
                    return
            elif not isinstance(model_id, str) or model_id not in available:
                raise ValueError("Modelo inválido.")
            history = data.get("history", [])
            if not isinstance(history, list) or len(history) > 64 or any(
                not isinstance(m, dict) or m.get("role") not in ("user", "assistant", "bot") or
                not isinstance(m.get("content"), str) or len(m["content"].encode()) > 16384
                for m in history
            ):
                raise ValueError("Histórico inválido.")
            chat_id = data.get("chat_id")
            chat_title = data.get("chat_title")
            if chat_id is not None and (not isinstance(chat_id, (int, str)) or len(str(chat_id)) > 100):
                raise ValueError("Identificador da conversa inválido.")
            if chat_title is not None and (not isinstance(chat_title, str) or len(chat_title) > 200):
                raise ValueError("Título da conversa inválido.")
            opts = validate_options(data)
        except (ValueError, TypeError, OverflowError) as exc:
            self._json({"error": str(exc)}, 400)
            return
        if not _engine_slot.acquire(blocking=False):
            self._json({"error": "A CPU está ocupada com outra geração. Tente novamente em instantes."}, 429)
            return
        try:
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream; charset=utf-8")
            self.send_header("Cache-Control", "no-store")
            self.send_header("X-Accel-Buffering", "no")
            self.end_headers()

            def emit(event):
                self.wfile.write(f"data: {json.dumps(event, ensure_ascii=False)}\n\n".encode())
                self.wfile.flush()

            emit({"type": "started", "seed": opts["seed"]})
            meta = {"ip": self.client_address[0] if self.client_address else "local",
                    "chat_id": chat_id, "chat_title": chat_title, "history": history}
            if comparison:
                opts["memory"] = 0
                meta["comparison"] = True
                kinds = {path: kind for kind, path in MODEL_IDS.items()}
                for checkpoint in pair:
                    kind = kinds[checkpoint]
                    if self._disconnected():
                        break
                    emit({"type": "model_start", "kind": kind})
                    def emit_model(event, kind=kind):
                        emit({**event, "kind": kind})
                    stream_engine(checkpoint, prompt.strip(), opts, emit_model, meta, self._disconnected)
                else:
                    emit({"type": "comparison_done"})
            else:
                stream_engine(model_id, prompt.strip(), opts, emit, meta, self._disconnected)
        except (BrokenPipeError, ConnectionResetError, TimeoutError):
            pass
        finally:
            _engine_slot.release()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("port", nargs="?", type=int, default=8080)
    args = parser.parse_args()
    if not 0 <= args.port <= 65535:
        parser.error("A porta deve estar entre 0 e 65535.")
    if not math.isfinite(ENGINE_TIMEOUT) or ENGINE_TIMEOUT <= 0:
        parser.error("LLM_TIMEOUT deve ser um número positivo de segundos.")
    if requested := os.environ.get("MODEL"):
        path = resolve_model(requested).resolve()
        Handler.initial_model = next((m["id"] for m in list_models() if ROOT / m["id"] == path), None)
        if Handler.initial_model is None:
            parser.error(f"Modelo fora do catálogo da WebUI: {requested}")
    host = os.environ.get("LLM_HOST", "127.0.0.1")
    try:
        with ThreadingHTTPServer((host, args.port), Handler) as server:
            visible_host = "127.0.0.1" if host == "0.0.0.0" else host
            print(f"Athena · http://{visible_host}:{server.server_port}")
            for model in list_models():
                print(f"  {model['kind'].upper()} · {model['context']} tokens · {model['name']}")
            server.serve_forever()
    except KeyboardInterrupt:
        print("\nServidor encerrado.")
    except OSError as exc:
        parser.exit(1, f"Falha ao iniciar em {host}:{args.port}. {exc}\n")


if __name__ == "__main__":
    main()
