"""Railway's start (integration/railway_start.py): GPT-2 weights from the volume, the placeholder while
they are missing, and install.py leaving them out of the image (docs/RAILWAY.md)."""

import hashlib
import socket
import threading
import time
import urllib.error
import urllib.request

import pytest

import install
from integration import railway_start as rs

WEIGHTS = b"pretend safetensors" * 1000


@pytest.fixture
def fake(tmp_path, monkeypatch):
    """saved_models/ with gpt2_plain pinned to WEIGHTS, and an empty volume."""
    saved, volume = tmp_path / "saved_models", tmp_path / "volume" / "weights"
    for model in ("gpt2_plain", "gpt2"):
        (saved / model).mkdir(parents=True)
    (saved / "gpt2_plain" / "weights.sha256").write_text(
        f"{hashlib.sha256(WEIGHTS).hexdigest()}  model.safetensors\n")
    monkeypatch.setattr(rs, "SAVED_MODELS", saved)
    monkeypatch.setattr(rs, "WEIGHTS", volume)
    monkeypatch.setattr(rs, "POLL_S", 0.05)
    return saved, volume


def put(volume, data, model="gpt2_plain"):
    (volume / model).mkdir(parents=True, exist_ok=True)
    (volume / model / "model.safetensors").write_bytes(data)


def test_install_leaves_the_weights_to_the_volume(monkeypatch):
    monkeypatch.delenv("TTYW_WEIGHTS_ON_VOLUME", raising=False)
    assert install.data_files() == install.DATA_FILES
    monkeypatch.setenv("TTYW_WEIGHTS_ON_VOLUME", "1")
    wanted = install.data_files()
    assert set(install.DATA_FILES) - set(wanted) == set(install.WEIGHT_FILES)
    assert {f.split("/")[-2] for f in install.WEIGHT_FILES} == {"gpt2_plain", "gpt2"}


def test_ready_only_with_the_pinned_weights(fake):
    saved, volume = fake
    assert not rs.ready("gpt2_plain")
    put(volume, WEIGHTS[:-5])  # a copy cut short
    assert not rs.ready("gpt2_plain")
    put(volume, WEIGHTS)
    assert rs.ready("gpt2_plain")
    assert rs.link("gpt2_plain")
    target = saved / "gpt2_plain" / "model.safetensors"
    assert target.is_symlink() and target.read_bytes() == WEIGHTS
    assert rs.link("gpt2_plain")  # a second start replaces the link
    assert not rs.link("gpt2")    # optional, not on the volume


def free_port():
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def status(url):
    try:
        with urllib.request.urlopen(url, timeout=2) as r:
            return r.status
    except urllib.error.HTTPError as e:
        return e.code


def test_placeholder_stays_up_until_the_copy_is_complete(fake):
    _, volume = fake
    port = free_port()
    done = threading.Event()
    threading.Thread(target=lambda: (rs.wait_for_required(port), done.set()), daemon=True).start()
    base = f"http://127.0.0.1:{port}"
    for _ in range(50):
        try:
            if status(base + "/healthz") == 200:
                break
        except OSError:
            time.sleep(0.05)
    assert status(base + "/healthz") == 200
    assert status(base + "/") == 503
    put(volume, b"wrong file of some size")
    time.sleep(0.3)
    assert not done.is_set()  # wrong SHA-256: still waiting
    put(volume, WEIGHTS)
    assert done.wait(3)
