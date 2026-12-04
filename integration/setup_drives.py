"""Build the four nuPlan drives that mock D plays (conversation_memory's nu_01 ... nu_04).

The drives are git-ignored (`conversation_memory/scenes/`, `conversation_memory/outputs/`). A new
computer gets them built, in the data zip (SETUP.md, `install.py`). This script builds them from
nuPlan-mini's log databases instead (and `make_bundles.py` packs them for that zip): it converts
the stretch to an X-CPS scene (`xtalk.nuplan.convert`, the same call as `xtalk nuplan convert`),
then runs X-CPS's predictor and planner over it (1-2 minutes per drive on a laptop CPU with half
its cores, `--threads`). Drives already built are skipped.

    python -m integration.setup_drives --nuplan ~/Downloads/nuplan-v1.1_mini/data/cache/mini
    python -m integration.setup_drives --only nu_01

The table below is conversation_memory/README.md's "The four drives used".
"""

from __future__ import annotations

import argparse
import os
import time
from pathlib import Path

import integration.session  # noqa: F401  (puts the project folders on sys.path)

# name: (log, start in seconds from the log's start); 120 s each, Las Vegas
DRIVES = {
    "nu_01": ("2021.06.09.17.23.18_veh-38_02526_03027", 242),
    "nu_02": ("2021.07.16.18.06.21_veh-38_03231_03712", 182),
    "nu_03": ("2021.06.09.11.54.15_veh-12_04366_04810", 2),
    "nu_04": ("2021.06.09.12.39.51_veh-26_05620_06003", 242),
}
DURATION_S = 120.0
DEFAULT_NUPLAN = Path.home() / "Downloads" / "nuplan-v1.1_mini" / "data" / "cache" / "mini"


def nuplan_dir(given: str | None = None) -> Path:
    """Where the nuPlan-mini .db files are: --nuplan, else $NUPLAN_DB_DIR, else ~/Downloads/..."""
    return Path(given or os.environ.get("NUPLAN_DB_DIR") or DEFAULT_NUPLAN).expanduser()


def built(name: str) -> bool:
    """The scene and the planner output it needs both exist."""
    from xtalk.runner import scene_dirs

    scene_dir, outputs_dir = scene_dirs(name)
    return (scene_dir / "scene.json").is_file() and (outputs_dir / "planner.json").is_file() \
        and (outputs_dir / "predictor.json").is_file()


def missing(names=None) -> list[str]:
    return [n for n in (names or DRIVES) if not built(n)]


def find_db(folder: Path, log: str) -> Path | None:
    direct = folder / f"{log}.db"
    if direct.is_file():
        return direct
    found = next(folder.rglob(f"{log}.db"), None) if folder.is_dir() else None
    return found


def build(name: str, folder: Path, log=print) -> None:
    from xcps.explain.pipeline import ensure_model_outputs

    from xtalk import config, nuplan
    from xtalk.runner import scene_dirs

    log_name, start = DRIVES[name]
    db_path = find_db(folder, log_name)
    if db_path is None:
        raise FileNotFoundError(f"{log_name}.db not found under {folder} (pass --nuplan <folder of nuPlan-mini .db files>)")
    scene_file = config.ROOT / "scenes" / name / "scene.json"
    if not scene_file.is_file():
        t = time.time()
        with nuplan.connect(db_path) as db:
            scene = nuplan.convert(db, start, DURATION_S, name)
        nuplan.save(scene, config.ROOT / "scenes" / name)
        log(f"{name}: converted {log_name} from {start} s ({scene['num_frames']} frames, "
            f"{len(scene['agents'])} road users, {time.time() - t:.0f} s)")
    scene_dir, outputs_dir = scene_dirs(name)
    t = time.time()
    log(f"{name}: running X-CPS's predictor and planner (a few minutes) ...")
    ensure_model_outputs(scene_dir, outputs_dir, log)
    log(f"{name}: ready ({time.time() - t:.0f} s)")


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--nuplan", help=f"folder with the nuPlan-mini .db files (default {DEFAULT_NUPLAN})")
    parser.add_argument("--only", nargs="+", choices=sorted(DRIVES), help="build only these drives")
    parser.add_argument("--threads", type=int, default=max(1, (os.cpu_count() or 2) // 2),
                        help="PyTorch threads for the models")
    args = parser.parse_args(argv)
    import torch

    torch.set_num_threads(args.threads)
    todo = missing(args.only)
    if not todo:
        print("All drives are built.")
        return 0
    folder = nuplan_dir(args.nuplan)
    for name in todo:
        build(name, folder)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
