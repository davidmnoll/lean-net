#!/usr/bin/env python3
"""
Zero-dependency HTTP bridge for the live Lean 4 Quotient & 3D-Hilbert Trie Demo.

Spawns `.lake/build/bin/demo_worker` once, serves `Demo/index.html` at http://localhost:8765,
serves real FSDD `.wav` spoken-digit audio at `/wav/<file>`, and forwards `/api/*` requests
directly to the compiled Lean 4 worker with millisecond latency.
"""

import http.server
import json
import os
import subprocess
import sys
import threading
import urllib.parse
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DEMO_DIR = Path(__file__).resolve().parent
FSDD_DIR = ROOT / "data" / "fsdd" / "free-spoken-digit-dataset-master" / "recordings"
WORKER_BIN = ROOT / ".lake" / "build" / "bin" / "demo_worker"


class LeanWorker:
    def __init__(self) -> None:
        if not WORKER_BIN.exists():
            raise FileNotFoundError(
                f"{WORKER_BIN} not found. Run `lake build demo_worker` first."
            )
        print(f"[demo] Launching compiled Lean 4 worker: {WORKER_BIN}", flush=True)
        self.proc = subprocess.Popen(
            [str(WORKER_BIN)],
            cwd=str(ROOT),
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=sys.stderr,
            text=True,
            bufsize=1,
        )
        self.lock = threading.Lock()
        ready = self.proc.stdout.readline().strip()
        if not ready.startswith("READY"):
            raise RuntimeError(f"Worker failed to start: {ready!r}")
        print(f"[demo] Lean 4 worker ready: {ready}", flush=True)

    def send(self, line: str) -> str:
        with self.lock:
            assert self.proc.stdin and self.proc.stdout
            self.proc.stdin.write(line + "\n")
            self.proc.stdin.flush()
            resp = self.proc.stdout.readline()
            if not resp:
                raise RuntimeError("Lean worker exited unexpectedly")
            return resp.strip()

    def close(self) -> None:
        try:
            if self.proc.stdin:
                self.proc.stdin.write("QUIT\n")
                self.proc.stdin.flush()
            self.proc.terminate()
        except Exception:
            pass


WORKER: LeanWorker = None  # type: ignore


class DemoHandler(http.server.BaseHTTPRequestHandler):
    def log_message(self, fmt: str, *args) -> None:
        pass

    def _send_bytes(self, code: int, ctype: str, data: bytes) -> None:
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(data)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self) -> None:
        parsed = urllib.parse.urlparse(self.path)
        if parsed.path in ("/", "/index.html"):
            html = (DEMO_DIR / "index.html").read_bytes()
            self._send_bytes(200, "text/html; charset=utf-8", html)
            return
        if parsed.path.startswith("/wav/"):
            fname = os.path.basename(parsed.path[5:])
            wav_path = FSDD_DIR / fname
            if wav_path.exists() and wav_path.suffix == ".wav":
                self._send_bytes(200, "audio/wav", wav_path.read_bytes())
                return
            self._send_bytes(404, "text/plain", b"WAV not found")
            return
        if parsed.path == "/api/sample":
            qs = urllib.parse.parse_qs(parsed.query)
            dig = int(qs.get("digit", ["0"])[0]) % 10
            raw = WORKER.send(f"SAMPLE {dig}")
            self._send_bytes(200, "application/json", raw.encode("utf-8"))
            return
        self._send_bytes(404, "text/plain", b"Not found")

    def do_POST(self) -> None:
        parsed = urllib.parse.urlparse(self.path)
        length = int(self.headers.get("Content-Length", "0"))
        body = json.loads(self.rfile.read(length).decode("utf-8"))

        if parsed.path == "/api/infer":
            aud_idx = body.get("audIdx", -1)
            spk_id = int(body.get("speakerId", 0)) % 6
            ablate_vis = 1 if body.get("ablateVis", False) else 0
            ablate_aud = 1 if body.get("ablateAud", False) else 0
            erased = 1 if body.get("erased", False) else 0
            calibrated = 1 if body.get("calibrated", True) else 0
            px = ",".join(str(max(0, min(255, int(v)))) for v in body["pixels"][:784])
            raw = WORKER.send(
                f"INFER {aud_idx} {spk_id} {ablate_vis} {ablate_aud} {erased} {calibrated} {px}"
            )
            self._send_bytes(200, "application/json", raw.encode("utf-8"))
            return

        if parsed.path == "/api/counterfactual":
            target = int(body.get("target", 0)) % 10
            px = ",".join(str(max(0, min(255, int(v)))) for v in body["pixels"][:784])
            raw = WORKER.send(f"CF {target} {px}")
            self._send_bytes(200, "application/json", raw.encode("utf-8"))
            return

        self._send_bytes(404, "text/plain", b"Not found")


def main() -> None:
    global WORKER
    port = int(sys.argv[1]) if len(sys.argv) > 1 else 8765
    WORKER = LeanWorker()
    server = http.server.ThreadingHTTPServer(("127.0.0.1", port), DemoHandler)
    print(f"[demo] Open http://localhost:{port} in your browser (Ctrl+C to stop).", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\n[demo] Shutting down...", flush=True)
    finally:
        WORKER.close()
        server.server_close()


if __name__ == "__main__":
    main()
