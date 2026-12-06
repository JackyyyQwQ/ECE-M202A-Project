"""Separate V1 policy implementation; the legacy inference stack stays unchanged."""
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
for directory in (ROOT, ROOT / 'scripts', ROOT / 'receiver'):
    if str(directory) not in sys.path:
        sys.path.insert(0, str(directory))

