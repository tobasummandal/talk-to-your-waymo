"""Railway's start command: put the GPT-2 weights from the volume in place, then start the live server.

The fine-tuned GPT-2 weights (~500 MB each) are too large for `railway up` (Railway refuses uploads of
about 1 GB), so on Railway they are copied once onto the service's volume (docs/RAILWAY.md):

    <volume>/weights/gpt2_plain/model.safetensors   the system's emotion classifier (required)
    <volume>/weights/gpt2/model.safetensors         Kate's original (optional; the live server does not load it)

On every start this links them to their places under emotion_classifier/saved_models/. Until the
required file is on the volume and matches its pin (saved_models/gpt2_plain/weights.sha256), a small
placeholder server answers /healthz, so the deployment stays up and the copy can be made, and tells
every other request what is missing. Once the copy is complete it starts the real server
(integration.live_server, with this script's arguments). Everything else is unchanged from a local run.

    python -m integration.railway_start --host 0.0.0.0 --port 8080 --no-browser ...
"""

from __future__ import annotations

import hashlib
import os
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SAVED_MODELS = ROOT / "emotion_classifier" / "saved_models"
VOLUME = Path(os.environ.get("TTYW_VOLUME") or ROOT / "conversation_memory" / "cache")
WEIGHTS = VOLUME / "weights"
WEIGHT_NAME = "model.safetensors"
REQUIRED = "gpt2_plain"   # the system's classifier (integration/emotion_server.py TEXT_MODEL)
OPTIONAL = ("gpt2",)      # Kate's original: linked when present, never waited for
POLL_S = 10


def say(msg: str) -> None:
    print(f"[railway_start] {msg}", flush=True)


def pinned_sha(model: str) -> str | None:
    """The SHA-256 that saved_models/<model>/weights.sha256 pins for model.safetensors (None if no pin)."""
    pin = SAVED_MODELS / model / "weights.sha256"
    if not pin.is_file():
        return None
    for line in pin.read_text(encoding="utf-8").splitlines():
        parts = line.split()
        if len(parts) == 2 and parts[1].lstrip("*") == WEIGHT_NAME:
            return parts[0].lower()
    return None


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 22), b""):
            digest.update(chunk)
    return digest.hexdigest()


def link(model: str) -> bool:
    """Link <volume>/weights/<model>/model.safetensors into saved_models/<model>/ (False if not on the volume)."""
    src, target = WEIGHTS / model / WEIGHT_NAME, SAVED_MODELS / model / WEIGHT_NAME
    if target.is_file() and not target.is_symlink():
        return True  # already in the image (not the case on Railway, but harmless)
    if not src.is_file():
        return False
    if target.is_symlink() or target.exists():
        target.unlink()
    target.symlink_to(src)
    return True


def ready(model: str) -> bool:
    """The weights are usable: baked into the image, or on the volume and as pinned (a copy cut short by a
    restart is caught here, not by the live server stopping on it)."""
    src, target = WEIGHTS / model / WEIGHT_NAME, SAVED_MODELS / model / WEIGHT_NAME
    if target.is_file() and not target.is_symlink():
        return True
    if not src.is_file():
        return False
    want = pinned_sha(model)
    if want is None or sha256(src) == want:
        return True
    say(f"{src}: not the pinned weights (incomplete or the wrong file)")
    return False


class Placeholder(BaseHTTPRequestHandler):
    """Up while the weights are missing: /healthz says ok, everything else says what to copy where."""

    message = b""

    def do_GET(self):
        if self.path.split("?")[0] == "/healthz":
            body, code = b"ok\n", 200
        else:
            body, code = self.message, 503
        self.send_response(code)
        self.send_header("Content-Type", "text/plain; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Retry-After", str(POLL_S))
        self.end_headers()
        self.wfile.write(body)

    do_HEAD = do_GET

    def log_message(self, *_):
        pass


def wait_for_required(port: int) -> None:
    """Serve the placeholder until the required weights are on the volume, complete and as pinned."""
    src, want = WEIGHTS / REQUIRED / WEIGHT_NAME, pinned_sha(REQUIRED)
    msg = (f"Starting up: the emotion classifier's weights are not on the volume yet.\n"
           f"Copy emotion_classifier/saved_models/{REQUIRED}/{WEIGHT_NAME} to {src}\n"
           f"(docs/RAILWAY.md, 'Copy the GPT-2 weights'). The server starts by itself once the copy is complete.\n")
    say(msg.strip())
    handler = type("P", (Placeholder,), {"message": msg.encode()})
    httpd = ThreadingHTTPServer(("0.0.0.0", port), handler)
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    last_size, rejected_size = None, None
    try:
        while True:
            time.sleep(POLL_S)
            if not src.is_file():
                continue
            size = src.stat().st_size
            # still growing means still copying; a size already found wrong is not hashed again
            if size != last_size or size == rejected_size:
                last_size = size
                continue
            got = sha256(src)
            if want is None or got == want:
                say(f"{src}: complete ({size / 1e6:,.1f} MB)")
                return
            say(f"{src}: SHA-256 {got[:12]}... is not the pinned {want[:12]}...: incomplete or the wrong file; "
                "copy it again")
            rejected_size = size
    finally:
        httpd.shutdown()
        httpd.server_close()


def main(argv: list[str] | None = None) -> None:
    argv = sys.argv[1:] if argv is None else argv
    for model in (REQUIRED, *OPTIONAL):
        (WEIGHTS / model).mkdir(parents=True, exist_ok=True)  # so scp/upload can write straight into it
    if not ready(REQUIRED):
        wait_for_required(int(os.environ.get("PORT") or 8765))
    link(REQUIRED)
    for model in OPTIONAL:
        say(f"{model}: {'linked from the volume' if link(model) else 'not on the volume (optional)'}")
    say("weights in place; starting the live server")
    os.chdir(ROOT)
    os.execv(sys.executable, [sys.executable, "-m", "integration.live_server", *argv])


if __name__ == "__main__":
    main()
