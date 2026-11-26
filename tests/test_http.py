import http.client
import io
import json
import threading
import time
import unittest
from unittest.mock import patch

from test_webui import server
from scripts.athena_runtime import MODEL_IDS, ROOT


class MemoryConnection:
    """Exercise the HTTP handler where the test sandbox cannot bind a socket."""
    def request(self, method, path, body=None, headers=None):
        body = b"" if body is None else body.encode()
        headers = {**(headers or {}), "Content-Length": str(len(body))}
        raw = f"{method} {path} HTTP/1.0\r\n" + "".join(f"{key}: {value}\r\n" for key, value in headers.items())
        req = raw.encode("ascii") + b"\r\n" + body

        class Handler(server.Handler):
            def __init__(self):
                self.rfile = io.BytesIO(req)
                self.wfile = io.BytesIO()
                self.client_address = ("127.0.0.1", 0)
                self.handle_one_request()
                self.wfile.seek(0)

            def _disconnected(self):
                return False

            def makefile(self, *args, **kwargs):
                return self.wfile

        self.response = http.client.HTTPResponse(Handler())
        self.response.begin()

    def getresponse(self):
        return self.response

    def close(self):
        pass


class HttpTests(unittest.TestCase):
    def setUp(self):
        try:
            self.httpd = server.ThreadingHTTPServer(("127.0.0.1", 0), server.Handler)
        except PermissionError:
            self.httpd = None
            self.client = MemoryConnection()
        else:
            self.client = http.client.HTTPConnection("127.0.0.1", self.httpd.server_port, timeout=60)
            self.thread = threading.Thread(target=self.httpd.serve_forever, daemon=True)
            self.thread.start()

    def tearDown(self):
        self.client.close()
        if self.httpd:
            self.httpd.shutdown()
            self.httpd.server_close()
            self.thread.join()

    def post(self, payload):
        self.client.request("POST", "/api/chat", json.dumps(payload), {"Content-Type": "application/json"})
        return self.client.getresponse()

    def test_models_and_page(self):
        self.client.request("GET", "/api/models")
        response = self.client.getresponse()
        self.assertEqual(response.status, 200)
        payload = json.load(response)
        self.assertEqual([m["id"] for m in payload["models"]], [
            model_id for model_id in MODEL_IDS.values() if (ROOT / model_id).is_file()
        ])
        self.assertEqual(payload["options"]["max_tokens"]["default"], 128)
        self.client.request("GET", "/")
        response = self.client.getresponse()
        self.assertEqual(response.status, 200)
        self.assertIn(b"/app.js", response.read())

    def test_validation_and_busy_response(self):
        response = self.post({"prompt": "Oi!", "model": "../invalid.bin"})
        self.assertEqual(response.status, 400)
        response.read()
        with patch.object(server, "list_models", return_value=[{"id": "valid.bin"}]):
            server._engine_slot.acquire()
            try:
                response = self.post({"prompt": "Oi!", "model": "valid.bin"})
                self.assertEqual(response.status, 429)
                response.read()
            finally:
                server._engine_slot.release()

    def test_admin_password_in_header(self):
        with patch.object(server, "ADMIN_PASS", "olá"), patch.object(server, "read_log", return_value=[]):
            self.client.request("GET", "/api/admin/log?pass=ol%C3%A1")
            response = self.client.getresponse()
            self.assertEqual(response.status, 401)
            response.read()
            self.client.request("GET", "/api/admin/log", headers={"Authorization": "Bearer ol%C3%A1"})
            response = self.client.getresponse()
            self.assertEqual(response.status, 200)
            self.assertEqual(json.load(response), {"log": []})

    @unittest.skipUnless(all((ROOT / path).is_file() for path in MODEL_IDS.values()), "requer os seis modelos locais")
    def test_generation_with_installed_checkpoints(self):
        for model_id in MODEL_IDS.values():
            with self.subTest(model=model_id), patch.object(server, "ADMIN_PASS", ""):
                response = self.post({
                    "prompt": "Quem é você?", "model": model_id,
                    "history": [{"role": "user", "content": "Gosto de filmes."},
                                {"role": "assistant", "content": "Que legal!"}],
                    "seed": 1337, "max_tokens": 16, "qp": 0,
                })
                self.assertEqual(response.status, 200)
                events = [json.loads(line[6:]) for line in response.read().decode().splitlines()
                          if line.startswith("data: ")]
                self.assertEqual(events[0]["type"], "started", events)
                self.assertEqual(events[-1]["type"], "done", events)
                self.assertEqual(events[-1]["max_new_tokens"], 16)
                self.assertEqual((events[-1]["included_pairs"], events[-1]["omitted_pairs"]), (1, 0))
                self.assertFalse(any(e["type"] == "error" for e in events))
                text = "".join(e.get("t", "") for e in events)
                self.assertTrue(text.strip())
                self.assertNotIn("\b", text)
                self.assertNotIn("\x1b", text)

    def test_compare_runs_each_engine_once_with_shared_settings(self):
        pair = [MODEL_IDS["v2-fp32"], MODEL_IDS["v3-q80"]]
        calls = []
        def record(path, prompt, history, **kwargs):
            calls.append((path, prompt, history, kwargs["flags"], kwargs["threads"], kwargs["max_tokens"]))
            if len(calls) == 1:
                raise ValueError("Falha na primeira resposta")
            kwargs["emit"]({"type": "tok", "t": "Olá"})
            return {"type": "done"}

        with patch.object(server, "stream_response", side_effect=record), patch.object(
            server, "list_models", return_value=[{"id": path} for path in pair]
        ), patch.object(server, "ADMIN_PASS", ""):
            self.client.request("POST", "/api/compare", json.dumps({
                "prompt": "Teste", "seed": 0, "max_tokens": 12, "models": pair,
                "history": [{"role": "user", "content": "outra conversa"}],
            }))
            response = self.client.getresponse()
            self.assertEqual(response.status, 200)
            events = [json.loads(line[6:]) for line in response.read().decode().splitlines()
                      if line.startswith("data: ")]
        self.assertEqual([call[0] for call in calls], [ROOT / path for path in pair])
        self.assertEqual(calls[0][1:], calls[1][1:])
        self.assertEqual(calls[0][1:3], ("Teste", []))
        flags = calls[0][3]
        self.assertEqual(flags[flags.index("-A") + 1], "1")
        self.assertEqual(int(flags[flags.index("-s") + 1]), events[0]["seed"])
        self.assertGreater(events[0]["seed"], 0)
        self.assertEqual([(e["type"], e.get("kind")) for e in events], [
            ("started", None), ("model_start", "v2-fp32"), ("error", "v2-fp32"),
            ("model_start", "v3-q80"), ("tok", "v3-q80"), ("done", "v3-q80"), ("comparison_done", None),
        ])

    def test_compare_default_and_invalid_pairs(self):
        pair = [MODEL_IDS["q80"], MODEL_IDS["fp32"]]
        with patch.object(server, "list_models", return_value=[{"id": p} for p in pair]), \
             patch.object(server, "stream_engine") as engine:
            self.client.request("POST", "/api/compare", json.dumps({"prompt": "Oi"}))
            response = self.client.getresponse()
            self.assertEqual(response.status, 200)
            response.read()
            self.assertEqual([call.args[0] for call in engine.call_args_list], pair)
            for invalid, status in [([pair[0], pair[0]], 400), (pair[:1], 400),
                                    ([pair[0], "ausente.bin"], 409)]:
                self.client.request("POST", "/api/compare", json.dumps({"prompt": "Oi", "models": invalid}))
                response = self.client.getresponse()
                self.assertEqual(response.status, status)
                response.read()
            self.assertEqual(engine.call_count, 2)

    def test_disconnect_releases_engine_slot(self):
        model_ids = [{"id": "test.bin"}]
        entered = threading.Event()

        def wait_for_close(model_id, prompt, opts, emit, meta, disconnected):
            entered.set()
            for _ in range(100):
                if disconnected():
                    raise ConnectionResetError
                time.sleep(0.02)

        if not self.httpd:
            with patch.object(server, "list_models", return_value=model_ids), patch.object(
                server, "stream_engine", side_effect=ConnectionResetError
            ):
                response = self.post({"prompt": "Oi!", "model": "test.bin"})
                response.read()
                self.assertTrue(server._engine_slot.acquire(blocking=False))
                server._engine_slot.release()
            return

        with patch.object(server, "list_models", return_value=model_ids), \
             patch.object(server, "stream_engine", side_effect=wait_for_close):
            response = self.post({"prompt": "Oi!", "model": "test.bin"})
            self.assertEqual(response.status, 200)
            self.assertTrue(entered.wait(2))
            response.close()
            self.client.close()
            self.assertTrue(server._engine_slot.acquire(timeout=1))
            server._engine_slot.release()


if __name__ == "__main__":
    unittest.main()
