import http.server
import json
import os
import socket
from pathlib import Path
import sys
import tempfile
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "benchmark_v4_cpu"))
from model_transport import post, start_server


STUB = """#!/usr/bin/env python3
import http.server, json, socketserver, sys
from pathlib import Path
def option(name):
    return sys.argv[sys.argv.index(name) + 1]
token = Path(option('--api-key-file')).read_text().strip()
class Handler(http.server.BaseHTTPRequestHandler):
    def log_message(self, *args):
        pass
    def answer(self):
        if self.headers.get('Authorization') != 'Bearer ' + token:
            self.send_error(401)
            return
        self.send_response(200)
        self.end_headers()
        self.wfile.write(json.dumps({'status': 'ok', 'model': option('--alias')}).encode())
    do_GET = do_POST = answer
address = option('--host')
if '--port' in sys.argv:
    server = http.server.HTTPServer((address, int(option('--port'))), Handler)
else:
    server = socketserver.UnixStreamServer(address, Handler)
    server.server_name, server.server_port = 'localhost', 0
with server:
    server.serve_forever()
"""


@unittest.skipUnless(sys.platform.startswith("linux"), "CPU benchmark runs on Linux")
class ModelTransportTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        executable = self.root / "llama-server"
        executable.write_text(STUB)
        executable.chmod(0o700)
        for model in ("first", "second"):
            (self.root / (model + "-Q4_K_M.gguf")).touch()

    def test_isolated_simultaneous_runs(self):
        try:
            socket.socket(socket.AF_UNIX).close()
        except PermissionError:
            self.skipTest("Unix sockets disabled in this test environment")
        with start_server(self.root, self.root / "logs", "first") as first:
            with start_server(self.root, self.root / "logs", "second") as second:
                self.assertNotEqual(first.address, second.address)
                self.assertEqual(Path(first.address).parent.stat().st_mode & 0o777, 0o700)
                self.assertEqual(post(second, "/v1/chat/completions", {})["model"], "second")
            self.assertFalse(os.path.exists(second.address))
            self.assertEqual(post(first, "/v1/chat/completions", {})["model"], "first")

    def test_explicit_port_serves_its_own_child(self):
        with socket.socket() as reserved:
            reserved.bind(("127.0.0.1", 0))
            port = reserved.getsockname()[1]
        with start_server(self.root, self.root / "logs", "first", port) as endpoint:
            self.assertEqual(post(endpoint, "/v1/chat/completions", {})["model"], "first")

    def test_occupied_port_is_never_contacted(self):
        requests = []
        class ForeignHandler(http.server.BaseHTTPRequestHandler):
            def do_GET(self):
                requests.append(self.path)
                self.send_response(200)
                self.end_headers()
                self.wfile.write(json.dumps({"status": "ok"}).encode())

        import threading
        with http.server.HTTPServer(("127.0.0.1", 0), ForeignHandler) as occupied:
            thread = threading.Thread(target=occupied.serve_forever, daemon=True)
            thread.start()
            try:
                with self.assertRaises(RuntimeError):
                    with start_server(self.root, self.root / "logs", "first", occupied.server_port):
                        self.fail("foreign listener reported ready")
            finally:
                occupied.shutdown()
                thread.join()
        self.assertEqual(requests, [])
