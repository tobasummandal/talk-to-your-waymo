"""Deploying (docs/RAILWAY.md): the password gate, the health check, and the Dockerfile's X-CPS commit."""

import base64
import re
import subprocess
import threading
import urllib.error
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import pytest

from integration.web_auth import PasswordGate, authorized

ROOT = Path(__file__).resolve().parents[1]


def basic(user, password):
    return "Basic " + base64.b64encode(f"{user}:{password}".encode()).decode()


def test_authorized_takes_the_password_and_any_user_name():
    assert authorized(basic("anyone", "s3cret:x"), "s3cret:x")
    assert authorized(basic("", "s3cret:x"), "s3cret:x")
    for header in (None, "", basic("a", "wrong"), "Bearer s3cret", "Basic !!notbase64",
                   "Basic " + base64.b64encode(b"no-colon").decode()):
        assert not authorized(header, "s3cret:x")


class Page(PasswordGate, BaseHTTPRequestHandler):
    def do_GET(self):
        self._plain(200, b"the page")

    def do_POST(self):
        self._plain(200, b"answered")

    def log_message(self, *_):
        pass


@pytest.fixture
def server():
    def start(password):
        handler = type("H", (Page,), {"password": password})
        httpd = ThreadingHTTPServer(("127.0.0.1", 0), handler)
        threading.Thread(target=httpd.serve_forever, daemon=True).start()
        started.append(httpd)
        return f"http://127.0.0.1:{httpd.server_port}"

    started = []
    yield start
    for httpd in started:
        httpd.shutdown()


def get(url, auth=None, method="GET"):
    req = urllib.request.Request(url, method=method, data=b"{}" if method == "POST" else None,
                                 headers={"Authorization": auth} if auth else {})
    try:
        with urllib.request.urlopen(req) as r:
            return r.status, r.read(), dict(r.headers)
    except urllib.error.HTTPError as e:
        return e.code, e.read(), dict(e.headers)


def test_with_a_password_every_route_needs_it_but_the_health_check(server):
    url = server("pw")
    status, _, headers = get(url + "/")
    assert status == 401 and headers["WWW-Authenticate"].startswith("Basic ")
    assert get(url + "/api/ask", method="POST")[0] == 401  # questions cost money
    assert get(url + "/", basic("x", "nope"))[0] == 401
    assert get(url + "/", basic("x", "pw"))[:2] == (200, b"the page")
    assert get(url + "/api/ask", basic("x", "pw"), method="POST")[:2] == (200, b"answered")
    assert get(url + "/healthz")[:2] == (200, b"ok")


def test_without_a_password_nothing_changes(server):
    assert get(server(None) + "/")[:2] == (200, b"the page")


def test_the_server_refuses_other_machines_without_a_password(monkeypatch, capsys):
    from integration import live_server

    monkeypatch.delenv("TTYW_PASSWORD", raising=False)
    with pytest.raises(SystemExit):
        live_server.main(["--host", "0.0.0.0", "--no-browser"])
    assert "TTYW_PASSWORD" in capsys.readouterr().err


def test_dockerfile_builds_the_xcps_commit_the_submodule_pins():
    pinned = re.search(r"ARG XCPS_COMMIT=([0-9a-f]{40})", (ROOT / "Dockerfile").read_text()).group(1)
    try:
        status = subprocess.run(["git", "submodule", "status", "external/xcps-shared"], cwd=ROOT,
                                capture_output=True, text=True, check=True).stdout
    except (OSError, subprocess.CalledProcessError):
        pytest.skip("not a git checkout")
    assert status.strip().lstrip("-+U ").split()[0] == pinned, "update XCPS_COMMIT in the Dockerfile"


def test_secrets_and_results_stay_out_of_the_image():
    ignored = (ROOT / ".dockerignore").read_text().splitlines()
    for pattern in ("**/.env", ".git", "conversation_memory/cache", "conversation_memory/runs"):
        assert pattern in ignored
