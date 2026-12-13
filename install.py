"""Set up talk-to-your-waymo in the Python environment you run this with (SETUP.md).

    python install.py                  # packages + data, into the active conda env or venv
    python install.py --prefetch       # also download the speech and local answer models now
    python install.py --openai-key sk-...   # answers by gpt-4o instead of the free local model

Needs Python 3.11, 3.12 or 3.13, run inside the environment made for this project (SETUP.md, step 2),
and an internet connection. It

1. installs requirements.txt into this Python, PyTorch first (the CPU build on Linux unless --gpu;
   about 2-3 GB in all);
2. puts the data bundle in place: ttyw-data.zip from Box (the four nuPlan drives with X-CPS's model
   outputs and traffic lights, the Las Vegas road map, the weights of the two GPT-2 emotion
   classifiers: the system's, retrained without helper cues, and Kate's original). It
   looks for the zip in this folder, the folder above and Downloads, else downloads it from DATA_URL
   below; every file is checked against the bundle's SHA-256 list;
3. with --prefetch, downloads the models the system otherwise fetches from Hugging Face on first use
   (speech recognition ~0.5 GB, voice arousal ~0.6 GB, the free local answer model ~3 GB when there
   is no OpenAI key), so a demo needs no internet;
4. writes this Python's path to .ttyw-python, so start.py, start.bat and start.command use it
   without the environment being activated.

Run it again at any time: what is already in place is kept.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import shutil
import subprocess
import sys
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent
PYTHON_FILE = ROOT / ".ttyw-python"
DATA_ZIP = "ttyw-data.zip"
MANIFEST = "ttyw-data-manifest.json"
# The team's Box folder with ttyw-data.zip (downloaded in the browser; SETUP.md)
BOX_FOLDER = "https://vanderbilt.box.com/s/f4xx3hg5xt6ab4rghu6wb8w5ki2k3qhj"
# Optional: the zip file's own direct-download link (its Share -> link settings -> Direct link, ending
# in .zip, open to people with the link), for install.py to download it itself. A folder link cannot
# be downloaded by a script; left as the placeholder, install.py looks for the zip on this computer.
DATA_URL = "<BOX DIRECT LINK TO ttyw-data.zip>"
DRIVES = ("nu_01", "nu_02", "nu_03", "nu_04")
# What the data bundle holds, at these paths under this folder (integration/make_bundles.py writes it)
DATA_FILES = [
    *(f"conversation_memory/scenes/{d}/scene.json" for d in DRIVES),
    *(f"conversation_memory/outputs/{d}/{f}" for d in DRIVES
      for f in ("planner.json", "predictor.json", "traffic_lights.json")),
    "mocks/mock-d-data/maps/nuplan_las_vegas.js",
    "emotion_classifier/saved_models/gpt2_plain/model.safetensors",  # the system's emotion classifier
    "emotion_classifier/saved_models/gpt2/model.safetensors",        # Kate's original, for the dashboard
]
# The GPT-2 weights (~1 GB together): too large for Railway's upload, so on Railway they live on the
# service's volume instead (integration/railway_start.py, docs/RAILWAY.md). With the environment
# variable TTYW_WEIGHTS_ON_VOLUME=1 (the Dockerfile sets it), place_data does not ask for them.
WEIGHT_FILES = [f for f in DATA_FILES if f.endswith("model.safetensors")]
TORCH_CPU_INDEX = "https://download.pytorch.org/whl/cpu"


def say(msg: str) -> None:
    print(msg, flush=True)


def run(cmd: list) -> None:
    say("  $ " + " ".join(str(c) for c in cmd))
    if subprocess.call([str(c) for c in cmd], cwd=ROOT):
        sys.exit(f"Failed: {' '.join(str(c) for c in cmd)}")


# ------------------------------------------------------------------------------------- 1. packages
def check_python(force: bool) -> None:
    v = sys.version_info
    if v < (3, 11):
        sys.exit(f"Python {v.major}.{v.minor} is too old: make the environment with Python 3.12 (SETUP.md).")
    if v >= (3, 14):
        say(f"Note: Python {v.major}.{v.minor} is newer than what this was tested with (3.11-3.13); "
            "if a package fails to install, make the environment with Python 3.12.")
    if sys.platform == "darwin" and platform.machine() == "x86_64" and v >= (3, 13):
        sys.exit("On an Intel Mac, PyTorch needs Python 3.11 or 3.12: make the environment with 3.12.")
    in_venv = sys.prefix != getattr(sys, "base_prefix", sys.prefix)
    conda_env = os.environ.get("CONDA_DEFAULT_ENV")
    if not in_venv and conda_env in (None, "", "base") and not force:
        sys.exit("This Python is not in an environment made for the project, so the packages would go into "
                 f"{sys.prefix}. Make and activate one first (SETUP.md, step 2), or run with --force.")


def install_packages(gpu: bool) -> None:
    py = sys.executable
    say(f"Installing the packages into {sys.prefix} (several minutes the first time) ...")
    run([py, "-m", "pip", "install", "--upgrade", "pip"])
    torch = [py, "-m", "pip", "install", "torch>=2.2", "torchvision"]  # together: a matching pair
    if sys.platform.startswith("linux") and not gpu:
        torch += ["--index-url", TORCH_CPU_INDEX]  # Linux's default build carries CUDA (several GB)
    run(torch)
    run([py, "-m", "pip", "install", "-r", "requirements.txt"])


# ------------------------------------------------------------------------------------- 2. data
def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 22), b""):
            h.update(block)
    return h.hexdigest()


def find_zip(given: str | None) -> Path | None:
    if given and not given.startswith(("http://", "https://")):
        p = Path(given).expanduser()
        return p if p.is_file() else sys.exit(f"{p} does not exist")
    places = [ROOT / DATA_ZIP, ROOT.parent / DATA_ZIP]
    downloads = Path.home() / "Downloads"
    if downloads.is_dir():  # a browser may have named it ttyw-data (1).zip
        places += sorted(downloads.glob("ttyw-data*.zip"), key=lambda p: p.stat().st_mtime, reverse=True)
    return next((p for p in places if p.is_file()), None)


def direct_link(url: str) -> str:
    """Box's shared link (…/s/<token>) as its direct download (…/shared/static/<token>.zip)."""
    if "box.com/s/" in url:
        host, token = url.split("/s/", 1)
        return f"{host}/shared/static/{token.split('?')[0]}.zip"
    return url


def download(url: str, to: Path) -> None:
    import ssl
    import urllib.request

    try:
        import certifi  # installed with the packages: python.org's macOS Python has no certificates of its own

        context = ssl.create_default_context(cafile=certifi.where())
    except ImportError:
        context = ssl.create_default_context()
    url = direct_link(url)
    say(f"Downloading {url} ...")
    part = to.with_suffix(".part")
    req = urllib.request.Request(url, headers={"User-Agent": "ttyw-install"})
    with urllib.request.urlopen(req, context=context) as r, open(part, "wb") as f:
        total, done = int(r.headers.get("Content-Length") or 0), 0
        while block := r.read(1 << 20):
            f.write(block)
            done += len(block)
            if total:
                print(f"\r  {done / 1e6:,.0f} / {total / 1e6:,.0f} MB", end="", flush=True)
    print()
    if not zipfile.is_zipfile(part):
        part.unlink(missing_ok=True)
        sys.exit("The link did not give a zip file (Box may need you to sign in). Download ttyw-data.zip "
                 f"in the browser from {BOX_FOLDER}, put it in {ROOT} and run install.py again.")
    part.replace(to)


def data_files() -> list:
    """The bundle's files this install needs: all of them, or all but the GPT-2 weights on Railway."""
    if os.environ.get("TTYW_WEIGHTS_ON_VOLUME") == "1":
        return [f for f in DATA_FILES if f not in WEIGHT_FILES]
    return list(DATA_FILES)


def place_data(given: str | None) -> None:
    wanted = data_files()
    missing = [f for f in wanted if not (ROOT / f).is_file()]
    zpath = find_zip(given)
    if zpath is None:
        url = given if given and given.startswith(("http://", "https://")) else DATA_URL
        if not missing and given is None:
            say("Data: all in place (no ttyw-data.zip needed)")
            return
        if url.startswith("<"):
            sys.exit(f"Download ttyw-data.zip from the team's Box folder,\n  {BOX_FOLDER}\nput it in {ROOT} "
                     "(do not unzip it) and run install.py again (add --skip-packages to skip the packages).")
        zpath = ROOT / DATA_ZIP
        download(url, zpath)
    say(f"Data: {zpath}")
    with zipfile.ZipFile(zpath) as z:
        try:
            manifest = json.loads(z.read(MANIFEST))
        except KeyError:
            sys.exit(f"{zpath} has no {MANIFEST}: not a talk-to-your-waymo data bundle")
        files = manifest["files"]
        for name in wanted:
            if name not in files:
                sys.exit(f"{zpath} lacks {name}: make it again with integration/make_bundles.py")
            want, target = files[name], ROOT / name
            if target.is_file() and target.stat().st_size == want["size"] and sha256(target) == want["sha256"]:
                say(f"  {name}: in place")
                continue
            target.parent.mkdir(parents=True, exist_ok=True)
            tmp = target.with_name(target.name + ".part")
            with z.open(name) as src, open(tmp, "wb") as dst:
                shutil.copyfileobj(src, dst, 1 << 22)
            if sha256(tmp) != want["sha256"]:
                tmp.unlink()
                sys.exit(f"{name} in {zpath} is damaged (SHA-256 differs): download the zip again")
            tmp.replace(target)
            say(f"  {name}: {want['size'] / 1e6:,.1f} MB")
    say(f"Data in place (bundle {manifest.get('made', '?')}). {zpath.name} can be deleted now.")


# ------------------------------------------------------------------------------------- 3. models
def prefetch(local_model: bool) -> None:
    sys.path.insert(0, str(ROOT))
    import integration.session  # noqa: F401  (the project folders on sys.path)

    from faster_whisper import download_model
    from huggingface_hub import snapshot_download
    from speech.arousal_models import AUDEERING, AUDEERING_REVISION

    say("Speech recognition (faster-whisper small.en) ...")
    download_model("small.en")
    say("Voice arousal (audeering wav2vec2) ...")
    snapshot_download(AUDEERING, revision=AUDEERING_REVISION)
    if local_model:
        from integration.local_llm import DEFAULT_LOCAL_MODEL

        say(f"Free local answer model ({DEFAULT_LOCAL_MODEL}, ~3 GB) ...")
        snapshot_download(DEFAULT_LOCAL_MODEL, allow_patterns=["*.json", "*.safetensors", "*.txt", "*.model"])
    say("Models downloaded.")


def has_key() -> bool:
    env = ROOT / "conversation_memory" / ".env"
    return bool(os.environ.get("OPENAI_API_KEY")) or (env.is_file() and "OPENAI_API_KEY=" in env.read_text(encoding="utf-8"))


def save_key(key: str) -> None:
    env = ROOT / "conversation_memory" / ".env"
    lines = [ln for ln in (env.read_text(encoding="utf-8").splitlines() if env.is_file() else [])
             if not ln.startswith("OPENAI_API_KEY=")]
    env.write_text("\n".join(lines + [f"OPENAI_API_KEY={key.strip()}"]) + "\n", encoding="utf-8")
    say(f"OpenAI key saved in {env} (git-ignored; never share or commit this file).")


# ------------------------------------------------------------------------------------- main
def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--data", help="the data bundle: a path to ttyw-data.zip or a download link")
    ap.add_argument("--gpu", action="store_true", help="Linux: PyTorch with CUDA instead of the CPU build")
    ap.add_argument("--prefetch", action="store_true", help="download the Hugging Face models now")
    ap.add_argument("--no-local-model", action="store_true", help="with --prefetch: skip the 3 GB local answer model")
    ap.add_argument("--openai-key", help="save this OpenAI key in conversation_memory/.env (answers by gpt-4o)")
    ap.add_argument("--skip-packages", action="store_true", help="do not (re)install the packages")
    ap.add_argument("--force", action="store_true", help="install even outside a conda env or venv")
    args = ap.parse_args(argv)
    os.chdir(ROOT)

    check_python(args.force or args.skip_packages)
    say(f"talk-to-your-waymo in {ROOT}\nPython {platform.python_version()} ({sys.executable}) on "
        f"{platform.system()} {platform.machine()}")
    if not (ROOT / "external" / "xcps-shared" / "pyproject.toml").is_file():
        sys.exit("external/xcps-shared is empty: run  git submodule update --init  (or clone with --recursive).")
    if not args.skip_packages:
        install_packages(args.gpu)
    if args.openai_key:
        save_key(args.openai_key)
    place_data(args.data)
    if args.prefetch:
        prefetch(not args.no_local_model and not has_key())
    sys.path.insert(0, str(ROOT))
    import start

    if not start.has_everything(sys.executable):
        sys.exit("Some packages do not import in this environment; run install.py again and read the first error.")
    PYTHON_FILE.write_text(sys.executable + "\n", encoding="utf-8")
    starter = "start.bat (double-click) or python start.py" if os.name == "nt" else \
        "./start.command (macOS: double-click it) or python start.py"
    say("\nReady. Start it with: " + starter)
    if not has_key():
        say("Answers come from a free model on this computer (downloaded on first start, ~3 GB). For gpt-4o: "
            "python install.py --skip-packages --openai-key sk-...")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
