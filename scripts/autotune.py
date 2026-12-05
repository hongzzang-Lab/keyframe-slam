#!/usr/bin/env python3
"""Unattended greedy tuning: run a stage of candidate settings, keep the best, move on.

  nohup python scripts/autotune.py > out/autotune.log 2>&1 &

Score = mean ATE(all frames) over the HARD sequences; a failed/NaN run counts as 1.0 m.
A candidate replaces the current best only if it lowers the score by more than MIN_GAIN
(RANSAC makes runs slightly noisy). Finished runs are reused (bench.py skips them), so the
script can be restarted after a crash and continues where it stopped.
At the end the best setting is run on all 9 sequences and out/autotune/report.md is written.
"""
from __future__ import annotations

import json
import math
import os
import subprocess
import sys
import time

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
HARD = ["fr1_room", "fr1_360", "fr1_plant", "fr1_teddy", "fr1_desk"]
ALL = ["fr1_360", "fr1_desk", "fr1_desk2", "fr1_floor", "fr1_plant", "fr1_room", "fr1_rpy", "fr1_teddy", "fr1_xyz"]
MIN_GAIN = 0.02
BASE = {"init_min_points": 300, "reinit_lost": 10}

# each stage: list of (name, overrides added on top of the current best)
STAGES = [
    ("scale", [("sfixed", {"scale_mode": "fixed"}),
               ("sdamp5", {"scale_mode": "damp", "scale_damp": 0.5}),
               ("sclamp11", {"scale_mode": "clamp", "scale_clamp": 1.1}),
               ("sclamp125", {"scale_mode": "clamp", "scale_clamp": 1.25})]),
    ("kf_min_inliers", [("kf60", {"kf_min_inliers": 60}), ("kf80", {"kf_min_inliers": 80})]),
    ("min_sim", [("sim05", {"min_sim": 0.5}), ("sim07", {"min_sim": 0.7})]),
    ("reproj_px", [("px2", {"reproj_px": 2.0}), ("px4", {"reproj_px": 4.0})]),
    ("min_depth_conf", [("conf12", {"min_depth_conf": 1.2}), ("conf20", {"min_depth_conf": 2.0})]),
    ("fuse", [("fuse", {"fuse": True})]),
]


def log(msg):
    print(time.strftime("%H:%M:%S"), msg, flush=True)


def tag_of(cfg: dict) -> str:
    keys = sorted(k for k in cfg if k not in BASE)
    return "at_" + ("_".join(f"{k}{cfg[k]}" for k in keys) or "base").replace(".", "p")


def run(cfg: dict, seqs, tag=None) -> dict:
    tag = tag or tag_of(cfg)
    sets = [f"{k}={str(v).lower() if isinstance(v, bool) else v}" for k, v in cfg.items()]
    log(f"run {tag}: {' '.join(sets)}")
    subprocess.call([sys.executable, "scripts/bench.py", "--tag", tag, "--seqs", *seqs, "--ref", "bench_base",
                     "--set", *sets], cwd=ROOT)
    res = json.load(open(os.path.join(ROOT, "out", f"bench_{tag}", "results.json")))
    return {"tag": tag, "cfg": dict(cfg), "res": res}


def score(r, seqs=HARD) -> float:
    v = []
    for s in seqs:
        x = (r["res"].get(s) or {}).get("ate_all", float("nan"))
        v.append(1.0 if x is None or math.isnan(x) else x)
    return sum(v) / len(v)


def fmt(x):
    return "nan" if x is None or (isinstance(x, float) and math.isnan(x)) else f"{x:.4f}"


def main():
    # wait for a bench that is already running (GPU fits one MASt3R run at a time)
    while subprocess.call(["pgrep", "-f", "^[^ ]*python[^ ]* scripts/bench.py"], stdout=subprocess.DEVNULL) == 0:
        time.sleep(30)
    os.makedirs(os.path.join(ROOT, "out", "autotune"), exist_ok=True)
    hist = []
    best = run(dict(BASE), HARD, tag="init1")   # same setting as the full init1 bench
    best["score"] = score(best)
    hist.append(("start", best, True))
    log(f"start score {best['score']:.4f}")
    for stage, cands in STAGES:
        stage_best = best
        for name, over in cands:
            r = run({**best["cfg"], **over}, HARD)
            r["score"] = score(r)
            better = r["score"] < stage_best["score"] * (1 - MIN_GAIN)
            log(f"[{stage}] {name}: {r['score']:.4f} (best {stage_best['score']:.4f}){' <- new best' if better else ''}")
            hist.append((stage, r, better))
            if better:
                stage_best = r
        best = stage_best
        write_report(hist, best, None)
    final = run(best["cfg"], ALL, tag="at_final")
    write_report(hist, best, final)
    log("done")


def write_report(hist, best, final):
    L = ["# autotune report", "", f"score = mean ATE all over {', '.join(HARD)} (NaN = 1.0 m)", "",
         "| stage | tag | score | " + " | ".join(HARD) + " | kept |", "|---" * (len(HARD) + 4) + "|"]
    for stage, r, kept in hist:
        cells = " | ".join(fmt((r["res"].get(s) or {}).get("ate_all")) for s in HARD)
        L.append(f"| {stage} | {r['tag']} | {r['score']:.4f} | {cells} | {'✔' if kept else ''} |")
    L += ["", f"best setting: `{json.dumps(best['cfg'])}` (score {best['score']:.4f})", ""]
    if final:
        base = {s: json.load(open(os.path.join(ROOT, "out", "bench_base", s, "summary.json"))) for s in ALL}
        L += ["## best setting on all 9 sequences vs baseline", "",
              "| seq | base ATE | best ATE | base lost | best lost | base KF | best KF |", "|---|---|---|---|---|---|---|"]
        for s in ALL:
            b, r = base[s], final["res"].get(s) or {}
            L.append(f"| {s} | {fmt(b['ate_all'].get('rmse'))} | {fmt(r.get('ate_all'))} | {b['lost']} | "
                     f"{r.get('lost')} | {b['keyframes']} | {r.get('kf')} |")
    open(os.path.join(ROOT, "out", "autotune", "report.md"), "w").write("\n".join(L) + "\n")


if __name__ == "__main__":
    main()
