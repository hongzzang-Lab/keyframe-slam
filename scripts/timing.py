#!/usr/bin/env python3
"""Clean timing of novelty (1): learned depth only at keyframes vs at every frame.

Single process, no caches, ALIKED + MASt3R on the GPU, 4 CPU threads. For each
setting it reports the per-frame tracking cost (features + query + matching + P3P),
the cost of one keyframe (MASt3R + back-projection + scale fit), how many frames
became keyframes, and the resulting throughput

  sequential FPS = frames / total time            (this implementation, one thread)
  tracking FPS   = 1000 / mean non-keyframe ms    (upper bound if keyframes ran in a
                                                   parallel thread, as in SLAM-MER)

  python scripts/timing.py --seq fr1_desk --frames 400
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys

import numpy as np

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
SETTINGS = {"paper (depth at keyframes)": [], "depth at every frame": ["kf_min_inliers=100000"]}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seq", default="fr1_desk")
    ap.add_argument("--frames", type=int, default=400)
    ap.add_argument("--out", default=os.path.join(ROOT, "out", "timing"))
    a = ap.parse_args()
    a.out = os.path.abspath(a.out)
    m3 = os.path.join(os.path.dirname(ROOT), "mast3r")
    env = {**os.environ, "OMP_NUM_THREADS": "4", "MKL_NUM_THREADS": "4", "OPENBLAS_NUM_THREADS": "4",
           "PYTHONPATH": os.pathsep.join([m3, os.path.join(m3, "dust3r"), os.environ.get("PYTHONPATH", "")])}
    rows = []
    for name, sets in SETTINGS.items():
        out = os.path.join(a.out, f"{a.seq}_{name.split()[0]}_{len(sets)}")
        subprocess.call([sys.executable, "scripts/run.py", "--seq", f"data/tum/{a.seq}", "--features", "aliked",
                         "--depth", "mast3r", "--max-frames", str(a.frames), "--out", out,
                         "--set", "min_depth_conf=1.5", *sets], cwd=ROOT, env=env,
                        stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        s = json.load(open(os.path.join(out, "summary.json")))
        L = [json.loads(x) for x in open(os.path.join(out, "frames.jsonl"))][5:]   # skip warm-up
        trk = [x for x in L if not x.get("kf") and "ms_frame" in x]
        kfs = [x for x in L if x.get("kf") and "ms_kf" in x]
        mean = lambda xs, k: float(np.mean([x[k] for x in xs])) if xs else float("nan")  # noqa: E731
        r = {"setting": name, "frames": s["frames"], "keyframes": s["keyframes"],
             "ms_feat": mean(trk or kfs, "ms_feat"), "ms_query": mean(trk or kfs, "ms_query"),
             "ms_match": mean(trk or kfs, "ms_match"), "ms_pnp": mean(trk or kfs, "ms_pnp"),
             "ms_track_frame": mean(trk, "ms_frame"), "ms_keyframe": mean(kfs, "ms_kf"),
             "fps_sequential": s["fps_total"], "ate_all": s["ate_all"]["rmse"]}
        r["fps_tracking"] = 1000 / r["ms_track_frame"] if trk else float("nan")
        rows.append(r)
        print(json.dumps(r), flush=True)
    json.dump(rows, open(os.path.join(a.out, f"{a.seq}.json"), "w"), indent=2)


if __name__ == "__main__":
    main()
