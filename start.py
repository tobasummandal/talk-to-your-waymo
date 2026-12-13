"""Start the whole system: mock D with real drives, real emotion and real answers.

    python start.py                      # then the browser opens http://127.0.0.1:8765/
    python start.py --model local        # the free local answer model even if a key is set
    python start.py --no-speech          # typed questions only (faster start)
    python start.py --nuplan D:/nuplan/mini --port 8800

What it does:
1. finds a Python with everything installed: this one if it has it, else $TTYW_PYTHON, else the one
   install.py recorded in .ttyw-python, else ./.venv, else a conda environment "cpai" (re-runs itself
   there); set up a new computer with install.py first (SETUP.md);
2. builds any of the four nuPlan drives that are missing (not needed after install.py: the data
   bundle has them built; integration/setup_drives.py; a few minutes
   each, once per machine; needs the nuPlan-mini .db files, by default in
   ~/Downloads/nuplan-v1.1_mini/data/cache/mini), and the real road map under them from nuPlan's
   Las Vegas HD map when it is there (integration/setup_map.py; --nuplan-maps, by default
   ~/Downloads/nuplan-maps-v1.0; without it the road is drawn illustrative), and each drive's
   recorded traffic lights from its log and that map (integration/traffic_lights.py);
3. runs integration/live_server.py, which serves mock D and answers every question with conversation
   memory + X-CPS + the answer model: gpt-4o when an OpenAI key is in conversation_memory/.env (or
   OPENAI_API_KEY), otherwise a free model on this computer.

Every option it does not know is passed on to integration/live_server.py (see --help there).
"""

from __future__ import annotations

import argparse
import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
NEEDED = ("xcps", "xtalk", "torch", "openai", "transformers", "faster_whisper", "joblib", "nltk")


def has_everything(python: str | None = None) -> bool:
    code = "import importlib.util,sys; sys.exit(0 if all(importlib.util.find_spec(m) for m in %r) else 1)" % (NEEDED,)
    if python is None:
        return subprocess.call([sys.executable, "-c", code], cwd=ROOT) == 0
    try:
        return subprocess.call([python, "-c", code], cwd=ROOT, stdout=subprocess.DEVNULL,
                               stderr=subprocess.DEVNULL) == 0
    except OSError:
        return False


def candidate_pythons() -> list[str]:
    out = []
    if os.environ.get("TTYW_PYTHON"):
        out.append(os.environ["TTYW_PYTHON"])
    recorded = ROOT / ".ttyw-python"  # the environment install.py set up
    if recorded.is_file():
        out.append(recorded.read_text(encoding="utf-8").strip())
    for exe in ("Scripts/python.exe", "bin/python"):  # a venv made in this folder (SETUP.md)
        if (ROOT / ".venv" / exe).is_file():
            out.append(str(ROOT / ".venv" / exe))
    home = Path.home()
    for base in (home / "AppData/Local/anaconda3", home / "anaconda3", home / "miniconda3",
                 home / "AppData/Local/miniconda3", Path("C:/ProgramData/anaconda3"),
                 Path("/opt/anaconda3"), Path("/opt/miniconda3")):
        for exe in ("python.exe", "bin/python"):
            p = base / "envs" / "cpai" / exe
            if p.is_file():
                out.append(str(p))
    return out


def ensure_python(argv: list[str]) -> None:
    """Re-run this script with a Python that has the whole system installed."""
    if os.environ.get("TTYW_STARTED") or has_everything():
        return
    for python in candidate_pythons():
        if Path(python).resolve() == Path(sys.executable).resolve():
            continue
        if has_everything(python):
            print(f"Using {python}", flush=True)
            env = dict(os.environ, TTYW_STARTED="1")
            raise SystemExit(subprocess.call([python, str(ROOT / "start.py"), *argv], cwd=ROOT, env=env))
    sys.exit("No Python with the whole system installed was found. Set it up first (see SETUP.md):\n"
             "  make and activate a conda env or venv, then: python install.py\n"
             "or point TTYW_PYTHON at a python that has it.")


def main(argv=None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0], add_help=False)
    parser.add_argument("-h", "--help", action="store_true")
    parser.add_argument("--nuplan", help="folder with the nuPlan-mini .db files")
    parser.add_argument("--nuplan-maps", help="the nuplan-maps-v1.0 folder (default ~/Downloads/nuplan-maps-v1.0)")
    parser.add_argument("--skip-build", action="store_true", help="do not build missing drives")
    parser.add_argument("--drives", nargs="+", default=None)
    args, rest = parser.parse_known_args(argv)
    if args.help:
        print(__doc__)
        return 0
    ensure_python(argv)
    os.chdir(ROOT)
    sys.path.insert(0, str(ROOT))
    os.environ.setdefault("PYTHONIOENCODING", "utf-8")
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")

    from integration import live_server, setup_drives

    drives = args.drives or list(live_server.DEFAULT_DRIVES)
    missing = setup_drives.missing([d for d in drives if d in setup_drives.DRIVES])
    if missing and not args.skip_build:
        folder = setup_drives.nuplan_dir(args.nuplan)
        print(f"Building the drives not on this machine yet: {', '.join(missing)} (from {folder})", flush=True)
        import torch

        torch.set_num_threads(max(1, (os.cpu_count() or 2) // 2))
        for name in missing:
            try:
                setup_drives.build(name, folder)
            except FileNotFoundError as e:
                print(f"  {name} skipped: {e}\n  (no nuPlan logs here? Put the built drives in place "
                      "instead: python install.py with the data bundle, see SETUP.md)", flush=True)
    from integration import setup_map

    if not setup_map.MAP_FILE.is_file() and not args.skip_build:
        # the real road map under the drives (nuPlan's HD map), if the maps are on this computer
        setup_map.build(drives, setup_map.maps_dir(args.nuplan_maps))
    if not args.skip_build:
        # each drive's recorded traffic lights (needs its log and the HD map; cached with the outputs)
        from integration import traffic_lights

        gpkg = setup_map.find_gpkg(setup_map.maps_dir(args.nuplan_maps))
        folder = setup_drives.nuplan_dir(args.nuplan)
        for name in drives:
            if (gpkg and name in setup_drives.DRIVES and setup_drives.built(name) and traffic_lights.load(name) is None
                    and setup_drives.find_db(folder, setup_drives.DRIVES[name][0])):
                traffic_lights.build(name, folder, setup_map.maps_dir(args.nuplan_maps))
    passthrough = ["--drives", *drives, *rest]
    live_server.main(passthrough)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
