"""Run from emotion_classifier/:  python -m pytest tests

Kate's modules are top-level files in emotion_classifier/, imported the way the notebooks do."""

import sys
from pathlib import Path

EC_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(EC_DIR))
