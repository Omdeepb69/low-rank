#!/usr/bin/env python3
"""Run Bench code on your own computer (for example one with a GPU) instead of the phone.

    pip install torch numpy
    python tools/lowrank_server.py            # prints an address and a token to type into the app

Anyone who has the token can run Python on this machine, so use it on a network you trust and stop it
with Ctrl+C when you are done. Each job runs in its own process.
"""
import argparse
import hmac
import json
import os
import secrets
import socket
import subprocess
import sys
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

HERE = os.path.dirname(os.path.abspath(__file__))
ENGINE = os.path.join(HERE, "..", "app", "src", "main", "python")

WORKER = """
import json, os, sys
sys.path.insert(0, sys.argv[1])
real = os.fdopen(os.dup(1), "w", buffering=1)
class Sink:
    def emit(self, s): real.write(s + "\\n")
from lowrank import runner
j = json.load(sys.stdin); s = Sink()
if j["kind"] == "run": runner.run(s, json.dumps(j["files"]), j["entry"])
elif j["kind"] == "test": runner.test(s, j["code"], j["tests"], j["solution"])
elif j["kind"] == "trace": runner.trace(s, j["code"])
"""


def handler(token):
    class H(BaseHTTPRequestHandler):
        def do_POST(self):
            given = self.headers.get("Authorization", "").replace("Bearer ", "", 1)
            if not hmac.compare_digest(given.encode(), token.encode()):
                self.send_error(401)
                return
            n = int(self.headers.get("Content-Length", 0))
            if self.path != "/job" or not 0 < n < 4_000_000:
                self.send_error(400)
                return
            body = self.rfile.read(n)
            self.send_response(200)
            self.send_header("Content-Type", "application/x-ndjson")
            self.end_headers()
            p = subprocess.Popen([sys.executable, "-c", WORKER, ENGINE], stdin=subprocess.PIPE, stdout=subprocess.PIPE)
            try:
                p.stdin.write(body)
                p.stdin.close()
                for line in p.stdout:
                    self.wfile.write(line)
                    self.wfile.flush()
            except (BrokenPipeError, ConnectionResetError):
                pass  # the app stopped the job
            finally:
                p.kill()
                p.wait()

        def log_message(self, fmt, *a):
            print("job:", self.client_address[0], fmt % a)
    return H


def main():
    a = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    a.add_argument("--host", default="0.0.0.0")
    a.add_argument("--port", type=int, default=8765)
    a.add_argument("--token", default=secrets.token_urlsafe(9))
    o = a.parse_args()
    try:
        s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        s.connect(("192.0.2.1", 9))  # no packet is sent; this only finds the local address
        ip = s.getsockname()[0]
        s.close()
    except OSError:
        ip = "127.0.0.1"
    print("Address  %s:%d\nToken    %s" % (ip, o.port, o.token), flush=True)
    ThreadingHTTPServer((o.host, o.port), handler(o.token)).serve_forever()


if __name__ == "__main__":
    main()
