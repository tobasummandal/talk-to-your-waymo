"""Make ttyw-data.zip, the one file SETUP.md tells people to download from Box (the code is on git).

    python -m integration.make_bundles          # writes bundles/ttyw-data.zip

It holds what git does not and the system needs (install.DATA_FILES): the four built nuPlan drives
with X-CPS's model outputs and traffic lights, the road map, and the weights of the GPT-2 emotion
classifiers (saved_models/gpt2_plain, the system's; saved_models/gpt2, Kate's original), at their paths under the repository, plus ttyw-data-manifest.json with each file's SHA-256
(install.py checks them). Not the nuPlan logs or maps: everything derived from them is in here.
Make it again only when a drive, its lights, the map or a classifier's weights change.

The data is derived from nuPlan (non-commercial dataset terms): share the Box folder with the team only.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
STORE = (".safetensors",)  # already as small as it gets: stored, not compressed


def data_zip(to: Path) -> Path:
    sys.path.insert(0, str(ROOT))
    import install

    missing = [f for f in install.DATA_FILES if not (ROOT / f).is_file()]
    if missing:
        raise SystemExit("Not on this computer yet (python start.py builds them from the nuPlan logs):\n  "
                         + "\n  ".join(missing))
    manifest = {"made": time.strftime("%Y-%m-%d"), "files": {
        f: {"size": (ROOT / f).stat().st_size, "sha256": install.sha256(ROOT / f)} for f in install.DATA_FILES}}
    out = to / install.DATA_ZIP
    with zipfile.ZipFile(out, "w", compresslevel=9) as z:
        z.writestr(install.MANIFEST, json.dumps(manifest, indent=1))
        for f in install.DATA_FILES:
            z.write(ROOT / f, f, zipfile.ZIP_STORED if f.endswith(STORE) else zipfile.ZIP_DEFLATED)
    print(f"{out}: {len(install.DATA_FILES)} files, {out.stat().st_size / 1e6:,.1f} MB")
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--out", default=str(ROOT / "bundles"))
    args = ap.parse_args(argv)
    to = Path(args.out)
    to.mkdir(parents=True, exist_ok=True)
    data_zip(to)
    import install

    print(f"Upload it to the team's Box folder ({install.BOX_FOLDER}), replacing the old one.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
