"""A password in front of the live server, for when it is reachable from other machines (Railway).

Each question costs OpenAI credit, so a public URL must not answer strangers. `PasswordGate` is a
mixin for `BaseHTTPRequestHandler`: with `password` set, every request needs HTTP Basic auth with
that password (any user name). The browser asks once and then sends it with every request,
including the page's own fetches, so the page needs no changes. `/healthz` stays open for the
host's health check and says only "ok". Without a password nothing changes (the local default).
"""

from __future__ import annotations

import base64
import binascii
import hmac
from urllib.parse import urlsplit

HEALTH_PATH = "/healthz"
LOOPBACK = ("127.0.0.1", "localhost", "::1")


def authorized(header: str | None, password: str) -> bool:
    """True if an `Authorization: Basic ...` header carries `password` (the user name is ignored)."""
    if not header or not header.startswith("Basic "):
        return False
    try:
        decoded = base64.b64decode(header[6:].strip(), validate=True).decode("utf-8")
    except (binascii.Error, UnicodeDecodeError):
        return False
    _, sep, given = decoded.partition(":")
    return bool(sep) and hmac.compare_digest(given.encode("utf-8"), password.encode("utf-8"))


class PasswordGate:
    password: str | None = None
    realm = "talk-to-your-waymo"

    def parse_request(self):  # runs before every do_GET / do_POST / do_HEAD / do_OPTIONS
        if not super().parse_request():
            return False
        if urlsplit(self.path).path == HEALTH_PATH:
            self._plain(200, b"ok")
            return False
        if not self.password or authorized(self.headers.get("Authorization"), self.password):
            return True
        self._plain(401, b"Password needed.", {"WWW-Authenticate": f'Basic realm="{self.realm}", charset="UTF-8"'})
        return False

    def _plain(self, status, body, headers=None):
        self.send_response(status)
        for k, v in (headers or {}).items():
            self.send_header(k, v)
        self.send_header("Content-Type", "text/plain; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        if self.command != "HEAD":
            self.wfile.write(body)
