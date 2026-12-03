"""Copies the front-camera image for every frame of our four nuPlan drives out of nuPlan's sensor
blobs, renamed by frame (0000.jpg = 0.0 s, 0072.jpg = 7.2 s), so a UI can play them in sync with the
scene clock. Standard-library Python; shrinks images only if Pillow is installed and --width is given.

    python collect.py --blobs /path/to/nuplan-v1.1/sensor_blobs --out nuplan_front [--width 960]

Then zip `nuplan_front/` and send it back. It needs only the CAM_F0 folders of these four logs:
    2021.06.09.17.23.18_veh-38_02526_03027   (nu_01)
    2021.07.16.18.06.21_veh-38_03231_03712   (nu_02)
    2021.06.09.11.54.15_veh-12_04366_04810   (nu_03)
    2021.06.09.12.39.51_veh-26_05620_06003   (nu_04)
"""

import argparse
import csv
import shutil
from pathlib import Path

HERE = Path(__file__).resolve().parent


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--blobs", required=True, type=Path, help="folder that holds the <log>/CAM_F0/ folders")
    parser.add_argument("--out", default=Path("nuplan_front"), type=Path)
    parser.add_argument("--width", type=int, help="shrink to this width (needs Pillow)")
    args = parser.parse_args()
    missing = 0
    for listing in sorted(HERE.glob("nu_*.csv")):
        scene = listing.stem
        (args.out / scene).mkdir(parents=True, exist_ok=True)
        rows = list(csv.DictReader(listing.open()))
        for row in rows:
            source = next((p for p in (args.blobs / row["filename_jpg"],
                                        *args.blobs.glob(f"*/{row['filename_jpg']}")) if p.is_file()), None)
            if source is None:
                missing += 1
                continue
            target = args.out / scene / f"{int(row['frame']):04d}.jpg"
            if args.width:
                from PIL import Image

                image = Image.open(source)
                image.thumbnail((args.width, args.width))
                image.save(target, quality=85)
            else:
                shutil.copyfile(source, target)
        print(f"{scene}: {len(rows)} frames")
    print("missing images:", missing, "(0 expected)")
    return 1 if missing else 0


if __name__ == "__main__":
    raise SystemExit(main())
