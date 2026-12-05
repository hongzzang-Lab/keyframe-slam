#!/usr/bin/env python3
"""Fill the keypoint / MASt3R caches used by scripts/ablate.py (one GPU process).

  python scripts/precache.py --what feat   --seqs fr1_desk fr1_room
  python scripts/precache.py --what mast3r --seqs fr1_desk fr1_room
"""
from __future__ import annotations

import argparse
import os
import sys
import time

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import yaml  # noqa: E402

from kfslam.cache import CachedExtractor, CachedMASt3RDepth  # noqa: E402
from kfslam.datasets.tum import TUMSequence  # noqa: E402
from kfslam.depth.backends import make_depth  # noqa: E402
from kfslam.features.backends import make_extractor  # noqa: E402

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--what", choices=["feat", "mast3r"], required=True)
    ap.add_argument("--seqs", nargs="+", required=True)
    ap.add_argument("--cache", default=os.path.join(ROOT, "out", "cache"))
    a = ap.parse_args()
    cfg = yaml.safe_load(open(os.path.join(ROOT, "configs", "default.yaml")))
    fkw, dkw = cfg["features"]["aliked"], cfg["depth"]["mast3r"]
    shared = {}
    for s in a.seqs:
        seq = TUMSequence(os.path.join(ROOT, "data", "tum", s), load_depth=False)
        t0 = time.time()
        if a.what == "feat":
            if "ex" not in shared:
                shared["ex"] = make_extractor("aliked", **fkw)
            c = CachedExtractor(lambda: shared["ex"], os.path.join(a.cache, f"{s}_aliked{fkw['max_keypoints']}"), 128)
            for f in seq:
                c(f)
        else:
            if "d" not in shared:
                shared["d"] = make_depth("mast3r", **dkw)
            c = CachedMASt3RDepth(lambda: shared["d"], os.path.join(a.cache, f"{s}_mast3r{dkw['size']}"))
            import numpy as np
            for f in seq:
                c(f, np.zeros((1, 2)))
        print(f"{s}: {len(seq)} frames {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
