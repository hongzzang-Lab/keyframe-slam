#!/usr/bin/env python3
"""Round 2 of the greedy tuning, with a tracking-coverage constraint.

Round 1 (autotune.py) scored only ATE, which is computed on TRACKED frames, so it
rewarded settings that lose most of the sequence (e.g. 98% lost on fr1_360).
Here a run is valid only if, for every sequence, lost% <= baseline lost% + MAX_LOST_PTS.
Among valid runs the lowest mean ATE wins (must beat the current best by MIN_GAIN).

  setsid nohup python scripts/autotune2.py > out/autotune2.log 2>&1 &
"""
from __future__ import annotations

import json
import math
import os
import subprocess
import sys
import time

sys.path.insert(0, os.path.dirname(__file__))
import autotune as A  # noqa: E402

ROOT = A.ROOT
HARD, ALL = A.HARD, A.ALL
MIN_GAIN = 0.02
MAX_LOST_PTS = 3.0
A.BASE = {"init_min_points": 300, "reinit_lost": 10}   # same tags as round 1 -> finished runs are reused
START = {**A.BASE, "scale_mode": "clamp", "scale_clamp": 1.25}   # best VALID run of round 1
STAGES = [
    ("scale", [("sglobal", {"scale_mode": "global"}),
               ("sclamp14", {"scale_mode": "clamp", "scale_clamp": 1.4}),
               ("sdamp7", {"scale_mode": "damp", "scale_damp": 0.7})]),
    ("min_sim", [("sim065", {"min_sim": 0.65}), ("sim07", {"min_sim": 0.7})]),
    ("kf_min_inliers", [("kf80", {"kf_min_inliers": 80}), ("kf120", {"kf_min_inliers": 120})]),
    ("reproj_px", [("px25", {"reproj_px": 2.5}), ("px35", {"reproj_px": 3.5})]),
    ("min_depth_conf", [("conf20", {"min_depth_conf": 2.0}), ("conf12", {"min_depth_conf": 1.2})]),
    ("fuse", [("fuse", {"fuse": True})]),
    ("validity", [("valid30", {"min_inliers_valid": 30}), ("ratio15", {"min_ratio_valid": 0.15})]),
]

BASE_LOST = {}


def lost_pct(tag, s):
    j = json.load(open(os.path.join(ROOT, "out", tag if tag.startswith("bench_") else f"bench_{tag}", s, "summary.json")))
    return 100.0 * j["lost"] / j["frames"]


def evaluate(r):
    r["score"] = A.score(r)
    r["lost"] = {s: lost_pct(r["tag"], s) for s in HARD}
    bad = [s for s in HARD if r["lost"][s] > BASE_LOST[s] + MAX_LOST_PTS]
    r["valid"] = not bad
    r["why"] = "" if not bad else "lost↑ " + ",".join(f"{s}:{r['lost'][s]:.0f}%" for s in bad)
    return r


def report(hist, best, final):
    L = ["# autotune round 2 (coverage-constrained)", "",
         f"score = mean ATE(all tracked frames) over {', '.join(HARD)}; a run is **invalid** if any sequence "
         f"loses more than {MAX_LOST_PTS:.0f} %p more frames than the baseline.", "",
         "baseline lost %: " + ", ".join(f"{s} {BASE_LOST[s]:.0f}%" for s in HARD), "",
         "| stage | candidate | score | " + " | ".join(f"{s} ATE / lost%" for s in HARD) + " | valid | kept |",
         "|---" * (len(HARD) + 5) + "|"]
    for stage, name, r, kept in hist:
        cells = " | ".join(f"{A.fmt((r['res'].get(s) or {}).get('ate_all'))} / {r['lost'][s]:.0f}" for s in HARD)
        L.append(f"| {stage} | {name} | {r['score']:.4f} | {cells} | {'✔' if r['valid'] else '✘ ' + r['why']} | {'✔' if kept else ''} |")
    L += ["", f"best setting: `{json.dumps(best['cfg'])}` (score {best['score']:.4f})", ""]
    if final:
        L += ["## best setting on all 9 sequences vs baseline", "",
              "| seq | base ATE | best ATE | base lost | best lost | base KF | best KF | base fps | best fps |",
              "|---|---|---|---|---|---|---|---|---|"]
        for s in ALL:
            b = json.load(open(os.path.join(ROOT, "out", "bench_base", s, "summary.json")))
            r = final["res"].get(s) or {}
            L.append(f"| {s} | {A.fmt(b['ate_all'].get('rmse'))} | {A.fmt(r.get('ate_all'))} | {b['lost']}/{b['frames']} | "
                     f"{r.get('lost')}/{r.get('frames')} | {b['keyframes']} | {r.get('kf')} | {b['fps_total']:.1f} | {r.get('fps', float('nan')):.1f} |")
    open(os.path.join(ROOT, "out", "autotune", "report_round2.md"), "w").write("\n".join(L) + "\n")


def main():
    while subprocess.call(["pgrep", "-f", "^[^ ]*python[^ ]* scripts/bench.py"], stdout=subprocess.DEVNULL) == 0:
        time.sleep(30)
    for s in HARD:
        BASE_LOST[s] = lost_pct("bench_base", s)
    hist = []
    best = evaluate(A.run(dict(START), HARD))
    hist.append(("start", "clamp1.25", best, True))
    A.log(f"start score {best['score']:.4f} valid={best['valid']}")
    for stage, cands in STAGES:
        stage_best = best
        for name, over in cands:
            r = evaluate(A.run({**best["cfg"], **over}, HARD))
            better = r["valid"] and r["score"] < stage_best["score"] * (1 - MIN_GAIN)
            A.log(f"[{stage}] {name}: {r['score']:.4f} valid={r['valid']} {r['why']} (best {stage_best['score']:.4f})"
                  f"{' <- new best' if better else ''}")
            hist.append((stage, name, r, better))
            if better:
                stage_best = r
        best = stage_best
        report(hist, best, None)
    final_cfg = {**best["cfg"], "init_min_points": 200}   # 300 skipped desk2's first frames (252 pts); rpy had 100
    final = A.run(final_cfg, ALL, tag="at2_final")
    best["cfg"] = final_cfg
    report(hist, best, final)
    A.log("done")


if __name__ == "__main__":
    main()
