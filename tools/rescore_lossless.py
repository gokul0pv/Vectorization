"""Rescores saved GSH-vs-GSH results (near_gsh*.json, bsym_*.json) with the
BD-rate over lossy points only and the lossless size change apart, from the
curves stored in each file (no re-encoding).
usage: python tools/rescore_lossless.py results/near_gsh.json results/bsym_pick.json ..."""
import json
import sys
from pathlib import Path

import _root  # noqa: F401  (repo root, tools/, experiments/ on sys.path)
from exp_hybrid import bd_rate_lossy, lossless_change


def main():
    for f in map(Path, sys.argv[1:]):
        d = json.loads(f.read_text())
        for r in d.values():
            key = next(k for k in r if k.endswith("_vs_none"))
            b1 = r[key.split("_")[0]]
            r[key] = bd_rate_lossy(r["none"], b1)
            r["lossless"] = lossless_change(r["none"], b1)
            va = r.get("vs_avif_old")
            r["vs_avif_new"] = None if va is None or r[key] is None else 100 * ((1 + va / 100) * (1 + r[key] / 100) - 1)
        f.write_text(json.dumps(d, indent=1) + "\n")
        print(f"{f.name}: rescored {len(d)}")


if __name__ == "__main__":
    main()
