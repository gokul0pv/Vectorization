"""Puts the repository root, tools/ and experiments/ on sys.path, so the
scripts in this folder run from the repository root (python experiments/NAME.py)
and import gsimg and each other by plain name."""
import sys
from pathlib import Path

_ROOT = Path(__file__).resolve().parents[1]
for _p in (_ROOT, _ROOT / "tools", _ROOT / "experiments"):
    if str(_p) not in sys.path:
        sys.path.insert(1, str(_p))
