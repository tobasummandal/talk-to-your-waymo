"""The whole system behind mock D: real drives, real emotion, real answers.

Everything `emotion_server.py` serves (the page, the emotion routes), plus:

- **the drives**: conversation_memory's nuPlan drives (nu_01 ... nu_04, from the data zip of
  SETUP.md or built by setup_drives.py), read through X-CPS and sent to the page in its drive shape
  with the events found in them and their recorded traffic lights (drives.py, traffic_lights.py). The page plays one drive at a time; the drive picker reloads it with another.
- **the answers**: every question goes to `integration.session.Session` (conversation memory +
  X-CPS's reading, grounding, attribution and evidence + our own last stage), with the emotion the
  page already estimated. One Session per page session and drive, so memory runs across the ride.
- **the language model**: OpenAI (`--model`, default gpt-4o) when a key is set in
  conversation_memory/.env or OPENAI_API_KEY; otherwise a free model on this computer
  (`integration/local_llm.py`, Qwen2.5-1.5B-Instruct) writes the answers and xtalk's rules read the
  questions. The page says which.

    python start.py                                   # the usual way (top-level start script)
    python -m integration.live_server --model local   # force the free local model

Routes added to the emotion server's:

    GET  /api/live/info            -> state of the models, which LLM answers, the drives
    GET  /api/drives               -> the drives and whether each is built
    GET  /api/drive.js?drive=nu_01 -> window.MOCKD_DATA.drive (+ .live), for the page's <script>
    POST /api/ask      {session, drive, text, at_s, emotion}  -> NDJSON stream:
                       {"type": "status", ...} {"type": "token", "text"} ... {"type": "reply", "reply"}
    POST /api/restyle  {session, drive, turn, emotion}         -> the same stream, one turn re-written
    POST /api/reset    {session}                               -> forget that page session's memory

Listens on 127.0.0.1 only, unless `--host` says otherwise (a server such as Railway: docs/RAILWAY.md);
then it needs a password, from the environment variable TTYW_PASSWORD (integration/web_auth.py).
"""

from __future__ import annotations

import argparse
import json
import os
import threading
import time
import traceback
import webbrowser
from collections import OrderedDict
from http.server import ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, unquote, urlsplit

import integration.session  # noqa: F401  (puts the project folders on sys.path)
from integration import emotion_server as es
from integration.web_auth import LOOPBACK, PasswordGate

ROOT = es.ROOT
DEFAULT_DRIVES = ("nu_01", "nu_02", "nu_03", "nu_04")
MAX_SESSIONS = 6


def _json_default(o):
    try:
        import numpy as np

        if isinstance(o, np.ndarray):
            return o.tolist()
        if isinstance(o, np.generic):
            return o.item()
    except ImportError:
        pass
    if isinstance(o, (set, tuple)):
        return list(o)
    if isinstance(o, Path):
        return str(o)
    return str(o)


def dumps(payload) -> str:
    return json.dumps(es.finite(json.loads(json.dumps(payload, default=_json_default))), allow_nan=False)


def openai_key_available() -> bool:
    from xtalk import config

    return config.api_key() is not None


class Backend:
    """The X-CPS models, the language model and the Sessions, loaded once in the background."""

    def __init__(self, model: str, drives, threads: int, snap_s: float):
        self.requested = model
        self.drives = list(drives)
        self.threads = threads
        self.snap_s = snap_s
        self.state, self.error = "loading", None
        self.models = self.llm = self.reader = None
        self.answer_model = self.reading = None
        self.sessions: OrderedDict = OrderedDict()  # (page session, drive) -> Session
        self.lock = threading.Lock()  # one answer at a time: X-CPS and the models are not thread-safe
        self.load_s = None

    # ---------------------------------------------------------------- loading
    def load(self):
        t = time.perf_counter()
        try:
            import torch

            torch.set_num_threads(self.threads)
            from integration.session import _default_llm, _default_models
            from xtalk.offline import OfflineLLM

            model = self.requested
            if model == "auto":
                model = "gpt-4o" if openai_key_available() else "local"
            if model.startswith("local"):
                self.llm, self.reader = _default_llm(model), OfflineLLM()
                self.answer_model = f"{self.llm.model_id} (free, on this computer)"
                self.reading = "xtalk's rule reader (no key)"
            elif model == "offline":
                self.llm, self.reader = OfflineLLM(), None
                self.answer_model = "xtalk OfflineLLM (placeholder answers, for testing)"
                self.reading = "xtalk's rule reader"
            else:
                self.llm = _default_llm(model)
                self.reader = _default_llm("gpt-4o") if model != "gpt-4o" else None
                self.answer_model = f"{model} ({self.llm.spec.api_id}, OpenAI)"
                self.reading = "gpt-4o (OpenAI)"
            self.model = model
            print(f"Answers: {self.answer_model}; questions read by {self.reading}", flush=True)
            print("Loading X-CPS's models ...", flush=True)
            self.models = _default_models(False)
            self.state = "ready"
            self.load_s = round(time.perf_counter() - t, 1)
            print(f"Backend ready ({self.load_s} s).", flush=True)
        except Exception as e:  # noqa: BLE001 - shown in the page
            traceback.print_exc()
            self.state, self.error = "error", f"{type(e).__name__}: {e}"

    def info(self):
        from integration import setup_drives

        return {"state": self.state, "error": self.error, "answer_model": self.answer_model,
                "reading": self.reading, "requested_model": self.requested, "load_s": self.load_s,
                "openai_key": openai_key_available(),
                "drives": [{"id": d, "built": setup_drives.built(d)} for d in self.drives]}

    # ---------------------------------------------------------------- sessions
    def session(self, page_session: str, drive: str):
        from integration.session import Session

        key = (page_session, drive)
        if key in self.sessions:
            self.sessions.move_to_end(key)
            return self.sessions[key]
        s = Session(drive, self.model, emotion=False, llm=self.llm, reader=self.reader,
                    models=self.models, snap_s=self.snap_s, explain_failures=True)
        self.sessions[key] = s
        while len(self.sessions) > MAX_SESSIONS:
            self.sessions.popitem(last=False)
        return s

    def forget(self, page_session: str):
        for key in [k for k in self.sessions if k[0] == page_session]:
            del self.sessions[key]


def _emotion(raw) -> dict | None:
    if not isinstance(raw, dict):
        return None
    out = {k: raw.get(k) for k in ("state", "confidence", "style", "directive", "reason")}
    if out["style"] not in es.style_mod.EMOTIONS:
        out["style"] = out["state"] if out["state"] in es.style_mod.EMOTIONS else None
    if not out["directive"] and out["style"]:
        out["directive"] = es.style_mod.STYLE_DIRECTIVES.get(out["style"])
    return out


class LiveHandler(PasswordGate, es.EmotionHandler):
    backend: Backend = None
    server_version = "LiveServer/1"

    # ---------------- GET
    def do_GET(self):
        url = urlsplit(self.path)
        path = unquote(url.path)
        if path == "/api/live/info":
            self._json(200, self.backend.info())
        elif path == "/api/drives":
            self._json(200, self.backend.info()["drives"])
        elif path == "/api/drive.js":
            self._drive_js(parse_qs(url.query).get("drive", [None])[0])
        else:
            super().do_GET()

    do_HEAD = do_GET

    def _drive_js(self, wanted):
        from integration import drives, setup_drives

        b = self.backend
        built = [d for d in b.drives if setup_drives.built(d)]
        if not built:
            body = ("window.MOCKD_DATA=window.MOCKD_DATA||{};window.MOCKD_DATA.liveError="
                    + json.dumps("No drive is built yet: run python start.py (or python -m "
                                 "integration.setup_drives).") + ";")
            self._send(200, body, "application/javascript; charset=utf-8")
            return
        name = wanted if wanted in built else built[0]
        try:
            scene = drives.page_drive(name)
        except Exception as e:  # noqa: BLE001
            traceback.print_exc()
            body = "window.MOCKD_DATA=window.MOCKD_DATA||{};window.MOCKD_DATA.liveError=" + json.dumps(
                f"Could not read drive {name}: {type(e).__name__}: {e}") + ";"
            self._send(200, body, "application/javascript; charset=utf-8")
            return
        drive = {"pin": "conversation_memory/scenes/" + name, "playlist": [name], "scenes": {name: scene}}
        live = {"drive": name, "drives": [{"id": d, "built": d in built} for d in b.drives],
                "info": b.info()}
        body = ("window.MOCKD_DATA=window.MOCKD_DATA||{};window.MOCKD_DATA.drive=" + dumps(drive)
                + ";window.MOCKD_DATA.live=" + dumps(live) + ";")
        self._send(200, body, "application/javascript; charset=utf-8")

    # ---------------- POST
    def do_POST(self):
        path = urlsplit(self.path).path
        if path not in ("/api/ask", "/api/restyle", "/api/reset"):
            super().do_POST()
            return
        try:
            length = int(self.headers.get("Content-Length") or 0)
            body = json.loads(self.rfile.read(length) or b"{}")
            if not isinstance(body, dict):
                raise es.BadRequest("The body must be a JSON object.")
        except (ValueError, es.BadRequest) as e:
            self._json(400, {"error": str(e)})
            return
        if path == "/api/reset":
            self.backend.forget(str(body.get("session") or ""))
            self._json(200, {"ok": True})
            return
        b = self.backend
        if b.state != "ready":
            self._json(503, {"error": b.error or "The answer models are still loading; try again in a moment.",
                             "state": b.state})
            return
        self._stream(path, body)

    def _stream(self, path, body):
        """Answer as NDJSON lines, written as they happen (the connection closes at the end)."""
        self.send_response(200)
        self.send_header("Content-Type", "application/x-ndjson; charset=utf-8")
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Accel-Buffering", "no")
        self.end_headers()
        write_lock = threading.Lock()

        def emit(obj):
            line = (dumps(obj) + "\n").encode("utf-8")
            with write_lock:
                try:
                    self.wfile.write(line)
                    self.wfile.flush()
                except OSError:
                    pass  # the page went away; the answer still finishes and is remembered

        def status(ev):
            emit({"type": "status", **ev})

        def token(piece):
            emit({"type": "token", "text": piece})

        b = self.backend
        try:
            page_session = str(body.get("session") or "default")[:64]
            drive = str(body.get("drive") or "")
            if drive not in b.drives:
                raise es.BadRequest(f"Unknown drive {drive!r}.")
            emotion = _emotion(body.get("emotion"))
            emit({"type": "status", "stage": "queued", "busy": b.lock.locked()})
            with b.lock:
                session = b.session(page_session, drive)
                t = time.perf_counter()
                if path == "/api/ask":
                    text = es.parse_text(body.get("text"))
                    at_s = body.get("at_s")
                    if isinstance(at_s, bool) or not isinstance(at_s, (int, float)):
                        raise es.BadRequest("'at_s' must be the drive time in seconds.")
                    at_s = max(0.0, min(float(at_s), (session.ctx.num_frames - 1) * session.ctx.dt_s))
                    reply = session.ask_with_emotion(text, at_s, emotion, on_status=status, on_token=token)
                else:
                    turn = body.get("turn")
                    if isinstance(turn, bool) or not isinstance(turn, int):
                        raise es.BadRequest("'turn' must be the reply's turn number.")
                    reply = session.restyle(turn, emotion or {}, on_token=token)
                reply["source"] = "live: integration.session.Session (" + (b.answer_model or "") + ")"
                reply["server_s"] = round(time.perf_counter() - t, 2)
            emit({"type": "reply", "reply": reply})
        except es.BadRequest as e:
            emit({"type": "error", "error": str(e)})
        except Exception as e:  # noqa: BLE001 - the page shows it
            traceback.print_exc()
            emit({"type": "error", "error": f"{type(e).__name__}: {e}"})


def main(argv=None):
    ap = argparse.ArgumentParser(description="Mock D with the whole system behind it.")
    ap.add_argument("--host", default="127.0.0.1",
                    help="address to listen on; anything but this computer (e.g. 0.0.0.0) needs TTYW_PASSWORD")
    ap.add_argument("--port", type=int, default=int(os.environ.get("PORT") or es.DEFAULT_PORT))
    ap.add_argument("--model", default="auto",
                    help="answer model: auto (gpt-4o with an OpenAI key, else local), gpt-4o, sol, "
                         "local, local:<hugging face id>, or offline (placeholders, for testing)")
    ap.add_argument("--drives", nargs="+", default=list(DEFAULT_DRIVES))
    ap.add_argument("--threads", type=int, default=max(1, (os.cpu_count() or 2) // 2),
                    help="PyTorch threads (attribution of a moment not seen before)")
    ap.add_argument("--snap-s", type=float, default=0.3,
                    help="reuse attribution already scored within this many seconds of the moment asked")
    ap.add_argument("--text-model", default=es.TEXT_MODEL)
    ap.add_argument("--no-speech", action="store_true")
    ap.add_argument("--asr-model", default="small.en")
    ap.add_argument("--asr-device", default="cpu", help="cpu, cuda or mps")
    ap.add_argument("--override-log", type=Path)
    ap.add_argument("--no-browser", action="store_true")
    args = ap.parse_args(argv)
    password = os.environ.get("TTYW_PASSWORD") or None
    if args.host not in LOOPBACK and not password:
        ap.error(f"--host {args.host} lets other machines in, and every question costs OpenAI credit: "
                 "set the environment variable TTYW_PASSWORD first")

    speech = None if args.no_speech else es.SpeechService(args.asr_model, args.asr_device, None, None)
    handler = es.build(args.text_model, speech, args.override_log, None, None)

    Handler = LiveHandler  # a subclass of `handler`: the emotion server's loaded models, our routes
    Handler.backend = Backend(args.model, args.drives, args.threads, args.snap_s)
    Handler.password = password
    threading.Thread(target=Handler.backend.load, daemon=True).start()
    if speech:
        threading.Thread(target=speech.load, args=(handler.model_lock,), daemon=True).start()
    server = ThreadingHTTPServer((args.host, args.port), Handler)
    url = f"http://{'127.0.0.1' if args.host in ('0.0.0.0', '::') else args.host}:{args.port}/"
    print(f"Emotion text model: {handler.estimator.text_model_name}", flush=True)
    print(f"Mock D, live: {url}  (Ctrl+C to stop)" + ("  [password required]" if password else ""), flush=True)
    if not args.no_browser and args.host in LOOPBACK:
        threading.Timer(1.0, lambda: webbrowser.open(url)).start()
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nStopped.")
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
