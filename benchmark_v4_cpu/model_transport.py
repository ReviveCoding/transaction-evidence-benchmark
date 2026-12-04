"""Process-owned HTTP connections to the CPU inference server."""
import hashlib
import http.client
import json
import os
from pathlib import Path
import secrets
import socket
import subprocess
import tempfile
import time
from contextlib import contextmanager
from dataclasses import dataclass


class UnixHTTPConnection(http.client.HTTPConnection):
    def __init__(self, address):
        super().__init__("localhost", timeout=180)
        self.address = address

    def connect(self):
        self.sock = socket.socket(socket.AF_UNIX)
        self.sock.settimeout(self.timeout)
        self.sock.connect(self.address)


@dataclass(frozen=True)
class Endpoint:
    address: str
    port: int | None
    token: str


def post(endpoint, path, body=None):
    conn = (UnixHTTPConnection(endpoint.address) if endpoint.port is None
            else http.client.HTTPConnection(endpoint.address, endpoint.port, timeout=180))
    try:
        headers = {"Authorization": "Bearer " + endpoint.token, "Content-Type": "application/json"}
        conn.request("GET" if body is None else "POST", path, headers=headers,
                     body=None if body is None else json.dumps(body).encode())
        response = conn.getresponse()
        if not 200 <= response.status < 300:
            raise OSError(f"model server returned HTTP {response.status}")
        return json.load(response)
    finally:
        conn.close()


def _owns_listener(pid, port):
    proc_dir = Path("/proc") / str(pid)
    listeners = set()
    for row in (proc_dir / "net/tcp").read_text().splitlines()[1:]:
        fields = row.split()
        if fields[1] == f"0100007F:{port:04X}" and fields[3] == "0A":
            listeners.add("socket:[" + fields[9] + "]")
    for fd in (proc_dir / "fd").iterdir():
        try:
            if os.readlink(fd) in listeners:
                return True
        except FileNotFoundError:
            continue
    return False


def transport_hash():
    return hashlib.sha256(Path(__file__).read_bytes()).hexdigest()


@contextmanager
def start_server(runtime, log_dir, model, port=None):
    binary = next(runtime.rglob("llama-server"))
    weights = runtime / (model + "-Q4_K_M.gguf")
    if not weights.is_file():
        raise FileNotFoundError(weights)
    if port is not None and (not 1 <= port <= 65535 or not Path("/proc/self/net/tcp").is_file()):
        raise ValueError("Explicit ports require Linux procfs and a port between 1 and 65535")
    log_dir.mkdir(parents=True, exist_ok=True)
    env = {**os.environ, "LD_LIBRARY_PATH": str(binary.parent), "OMP_NUM_THREADS": "2", "CUDA_VISIBLE_DEVICES": ""}
    with tempfile.TemporaryDirectory(prefix="teb-", dir="/tmp") as scratch:
        endpoint = Endpoint(str(Path(scratch) / "s.sock") if port is None else "127.0.0.1",
                            port, secrets.token_hex(32))
        key_file = Path(scratch) / "key"
        key_file.write_text(endpoint.token + "\n")
        command = [str(binary), "-m", str(weights), "--alias", model, "-ngl", "0", "-t", "3", "-tb", "3",
                   "-np", "6", "-c", "6144", "-b", "768", "-ub", "256", "--host", endpoint.address,
                   "--api-key-file", str(key_file), "--no-webui", "--poll", "0"]
        if port is not None:
            command.extend(("--port", str(port)))
        with (log_dir / (model + ".log")).open("ab") as log:
            proc = subprocess.Popen(command, stdout=log, stderr=log, env=env)
            try:
                for _ in range(180):
                    if proc.poll() is not None:
                        raise RuntimeError(f"server stopped {model}: {proc.returncode}")
                    owned = port is None or _owns_listener(proc.pid, port)
                    if owned:
                        try:
                            if post(endpoint, "/health").get("status") == "ok":
                                break
                        except (OSError, http.client.HTTPException):
                            pass
                    time.sleep(.25)
                else:
                    raise RuntimeError("model load timeout")
                yield endpoint
            finally:
                if proc.poll() is None:
                    proc.terminate()
                try:
                    proc.wait(timeout=10)
                except subprocess.TimeoutExpired:
                    proc.kill()
                    proc.wait()
