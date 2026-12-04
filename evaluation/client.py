"""Streaming HTTP measurements and a private application worker for restart scenarios."""
import json
import os
import socket
import subprocess
import sys
import time
from contextlib import contextmanager
from urllib.parse import quote

import httpx


class Client:
    def __init__(self, base, namespace, config):
        self.base = base.rstrip("/")
        self.namespace = namespace
        self.config = config
        self.tokens = json.loads(os.environ["NIMBUS_TOKENS"])
        self.http = httpx.Client(timeout=httpx.Timeout(150, connect=10), trust_env=False)

    def close(self):
        self.http.close()

    def headers(self, user, fault=None):
        headers = {"Authorization": "Bearer " + self.tokens[user],
                   "X-Nimbus-Namespace": self.namespace,
                   "X-Eval-Key": os.environ["NIMBUS_EVAL_KEY"]}
        if self.config:
            headers["X-Nimbus-Config"] = self.config
        if fault:
            headers["X-Nimbus-Fault"] = fault
        return headers

    def request(self, method, path, user, body=None, fault=None):
        start = time.perf_counter()
        response = self.http.request(method, self.base + path, headers=self.headers(user, fault), json=body)
        result = response.json() if response.content else {}
        return {"status": response.status_code, "result": result,
                "total_ms": (time.perf_counter()-start)*1000}

    def chat(self, user, session, text, key, fault=None):
        start = time.perf_counter()
        record = {"status": None, "events": [], "answer": "", "ttft_ms": None, "result": {}}
        try:
            with self.http.stream("POST", self.base + "/chat", headers=self.headers(user, fault),
                                  json={"session":session, "text":text, "idempotency_key":key}) as response:
                record["status"] = response.status_code
                if response.status_code != 200:
                    record["result"] = {"error":response.read().decode("utf-8", errors="replace")[:2000]}
                else:
                    for name, payload in sse(response.iter_lines()):
                        elapsed = (time.perf_counter()-start)*1000
                        record["events"].append({"event":name, "ms":elapsed, "data":payload})
                        if name == "start":
                            record["request_id"] = payload.get("request_id")
                        if name == "text":
                            chunk = payload["text"]
                            record["answer"] += chunk
                            if chunk.strip() and record["ttft_ms"] is None:
                                record["ttft_ms"] = elapsed
                        if name == "done":
                            record["result"] = payload
                            record["request_id"] = payload.get("request_id", record.get("request_id"))
        except (httpx.HTTPError, ValueError, KeyError) as error:
            record["transport_error"] = type(error).__name__ + ": " + str(error)
        record["total_ms"] = (time.perf_counter()-start)*1000
        return record

    def trace(self, user, request_id):
        if not request_id:
            return {}
        response = self.request("GET", "/trace/"+quote(request_id, safe=""), user)
        if response["status"] != 200:
            return {"trace_error":response["status"]}
        return response["result"]


def sse(lines):
    name, data = "message", []
    for line in lines:
        if not line:
            if data:
                yield name, json.loads("\n".join(data))
            name, data = "message", []
        elif line.startswith("event:"):
            name = line[6:].strip()
        elif line.startswith("data:"):
            data.append(line[5:].lstrip(" "))
    if data:
        raise ValueError("SSE frame truncated before blank line")


@contextmanager
def private_worker(config=None):
    # Keep the listening socket bound throughout restart so another process cannot claim the port.
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        sock.listen(16)
        url = "http://127.0.0.1:" + str(sock.getsockname()[1])
        process = None

        def stop():
            if process and process.poll() is None:
                process.terminate()
                try:
                    process.wait(15)
                except subprocess.TimeoutExpired:
                    process.kill()
                    process.wait(5)

        def start(selected=None):
            nonlocal process
            stop()
            env = dict(os.environ)
            if selected or config:
                env["NIMBUS_CONFIG"] = selected or config
            process = subprocess.Popen([sys.executable, "-m", "uvicorn", "nimbus.agent:app",
                                        "--fd", str(sock.fileno()), "--log-level", "warning"],
                                       pass_fds=(sock.fileno(),), stdout=subprocess.DEVNULL, env=env)
            deadline = time.monotonic() + 40
            while time.monotonic() < deadline:
                if process.poll() is not None:
                    raise RuntimeError("private worker exited with code " + str(process.returncode))
                try:
                    if httpx.get(url + "/openapi.json", timeout=.8, trust_env=False).status_code == 200:
                        return process.pid
                except httpx.HTTPError:
                    pass
                time.sleep(.1)
            raise RuntimeError("private worker startup timeout")

        try:
            pid = start()
            yield url, pid, start
        finally:
            stop()
