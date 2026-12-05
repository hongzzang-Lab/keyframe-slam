#!/usr/bin/env python3
"""Front-end ablations of SLAM-MER ideas: one factor changed at a time, several seeds.

  python scripts/ablate.py --exp query kfrules --depth gt --workers 12
  python scripts/ablate.py --exp scale --depth mast3r

Every run uses the cached keypoints / MASt3R maps (scripts/precache.py), so runs are
CPU-only and run in parallel. Outputs:
  out/abl/<depth>/<exp>/<variant>/<seq>_s<seed>/   run.py outputs (+ frames.jsonl)
  out/abl/<depth>/<exp>/runs.csv                     one row per run
  out/abl/<depth>/<exp>/table.md                     mean ± std over seeds, per sequence and overall
Timings measured here are under parallel load and with cached networks: use them only
to compare variants within one table (see scripts/timing.py for clean timings).
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import os
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor

import numpy as np

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
SEQS = ["fr1_desk", "fr1_room", "fr1_plant", "fr1_teddy", "fr1_xyz"]
INF = ".inf"

# variant name -> --set overrides (on top of configs/default.yaml = paper defaults)
EXPS = {
    # (1) learned depth only at keyframes vs at every frame
    "kfdepth": {
        "paper (KF only)": [],
        "every frame": ["kf_min_inliers=100000"],
    },
    # (2) spatio-temporal query
    "query": {
        "T B=1": ["use_spatial=false", "buffer_size=1"],
        "T B=5": ["use_spatial=false", "buffer_size=5"],
        "T B=20": ["use_spatial=false", "buffer_size=20"],
        "T B=100": ["use_spatial=false", "buffer_size=100"],
        "T B=1000": ["use_spatial=false", "buffer_size=1000"],
        "S 16cm": ["use_temporal=false", "cell_size=0.16"],
        "S 32cm": ["use_temporal=false", "cell_size=0.32"],
        "S 64cm": ["use_temporal=false", "cell_size=0.64"],
        "T+S B=5 32cm": ["buffer_size=5"],
        "T+S B=100 32cm (paper)": [],
    },
    # (3) keyframe rules: 1 = inliers < 100, 2 = hull spread < 0.35, 3 = covisibility KL >= 1
    "kfrules": {
        "1": ["kf_min_spread=0", f"kf_max_kl={INF}"],
        "1+2": [f"kf_max_kl={INF}"],
        "1+3": ["kf_min_spread=0"],
        "2+3": ["kf_min_inliers=0"],
        "1+2+3 (paper)": [],
    },
    # (1b) scale alignment of keyframe depth to the existing map
    "scale": {
        "median (paper)": [],
        "none (s=1)": ["scale_mode=fixed"],
        "damp 0.5": ["scale_mode=damp", "scale_damp=0.5"],
        "clamp 1.25": ["scale_mode=clamp", "scale_clamp=1.25"],
    },
    # (1c) MASt3R confidence filter (mast3r only)
    "conf": {
        "conf>=1.0": ["min_depth_conf=1.0"],
        "conf>=1.5": ["min_depth_conf=1.5"],
        "conf>=3": ["min_depth_conf=3"],
        "conf>=6": ["min_depth_conf=6"],
    },
    # uncalibrated: focal length estimated (1-D search, median frozen after 30 frames)
    "focal": {
        "calibrated": [],
        "uncalibrated": ["calibrated=false"],
        "uncal f0=400": ["calibrated=false", "focal_init=400"],
        "uncal f0=525 (true)": ["calibrated=false", "focal_init=525"],
        "uncal f0=800": ["calibrated=false", "focal_init=800"],
    },
}


ABL = os.path.join(ROOT, "out", "abl")
CACHE = os.path.join(ROOT, "out", "cache")


def run_one(depth, exp, var, sets, seq, seed, base_sets):
    out = os.path.join(ABL, depth, exp, var.replace(" ", "_").replace("/", "-"), f"{seq}_s{seed}")
    if os.path.exists(os.path.join(out, "summary.json")):
        return out
    os.makedirs(out, exist_ok=True)
    env = {**os.environ, "OMP_NUM_THREADS": "2", "MKL_NUM_THREADS": "2", "OPENBLAS_NUM_THREADS": "2",
           "CUDA_VISIBLE_DEVICES": ""}
    cmd = [sys.executable, "scripts/run.py", "--seq", f"data/tum/{seq}", "--features", "aliked", "--depth", depth,
           "--cache", CACHE, "--seed", str(seed), "--out", out,
           "--set", *base_sets, *sets]
    with open(os.path.join(out, "run.log"), "w") as f:
        rc = subprocess.call(cmd, cwd=ROOT, stdout=f, stderr=subprocess.STDOUT, env=env)
    if rc:
        print(f"FAILED {exp}/{var}/{seq}/s{seed} rc={rc}", flush=True)
    return out


def metrics(out):
    p = os.path.join(out, "summary.json")
    if not os.path.exists(p):
        return None
    s = json.load(open(p))
    L = [json.loads(x) for x in open(os.path.join(out, "frames.jsonl"))]
    trk = [x for x in L if not x.get("lost") and not x.get("kf") and "n_cand" in x]
    m = lambda k: float(np.mean([x[k] for x in trk if k in x])) if trk else float("nan")  # noqa: E731
    return {
        "ate_all": s.get("ate_all", {}).get("rmse", float("nan")), "ate_kf": s.get("ate_kf", {}).get("rmse", float("nan")),
        "lost_pct": 100 * s["lost"] / s["frames"], "kf": s["keyframes"], "kf_per_100f": 100 * s["keyframes"] / s["frames"],
        "points": s["map_points"], "n_cand": m("n_cand"), "n_qt": m("n_qt"), "n_qs": m("n_qs"),
        "n_inl": m("n_inliers"), "old100": m("old100"), "old300": m("old300"),
        "ms_query": m("ms_query"), "ms_match": m("ms_match"), "ms_pnp": m("ms_pnp"),
        "ms_kf": s.get("ms_keyframe_mean", float("nan")),
    }


COLS = ["ate_all", "lost_pct", "kf", "kf_per_100f", "points", "n_cand", "n_qt", "n_qs", "n_inl", "old100",
        "old300", "ms_query", "ms_match", "ms_pnp"]


def fmt(v, k):
    if v is None or (isinstance(v, float) and math.isnan(v)):
        return "–"
    if k.startswith("ate"):
        return f"{v:.3f}"
    if k.startswith("old") :
        return f"{100 * v:.0f}%"
    if k.startswith("ms"):
        return f"{v:.1f}"
    if k in ("lost_pct", "kf_per_100f", "n_inl"):
        return f"{v:.1f}"
    return f"{v:.0f}"


def report(depth, exp, seqs, seeds):
    d = os.path.join(ABL, depth, exp)
    rows = []
    for var in EXPS[exp]:
        for seq in seqs:
            for sd in seeds:
                r = metrics(os.path.join(d, var.replace(" ", "_").replace("/", "-"), f"{seq}_s{sd}"))
                if r:
                    rows.append({"variant": var, "seq": seq, "seed": sd, **r})
    if not rows:
        return
    with open(os.path.join(d, "runs.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    L = [f"# {exp} ({depth} depth)", "", f"{len(seeds)} seeds × {len(seqs)} sequences; mean over seeds (± std for ATE).", ""]
    # overall: mean over sequences of the per-sequence seed means
    L += ["## overall (mean over sequences)", "", "| variant | " + " | ".join(COLS) + " |", "|---" * (len(COLS) + 1) + "|"]
    for var in EXPS[exp]:
        R = [r for r in rows if r["variant"] == var]
        if not R:
            continue
        cells = []
        for k in COLS:
            per_seq = [np.nanmean([r[k] for r in R if r["seq"] == s]) for s in seqs if any(r["seq"] == s for r in R)]
            cells.append(fmt(float(np.nanmean(per_seq)), k))
        L.append(f"| {var} | " + " | ".join(cells) + " |")
    L += ["", "## ATE all (m) per sequence, mean ± std over seeds", "",
          "| variant | " + " | ".join(seqs) + " |", "|---" * (len(seqs) + 1) + "|"]
    for var in EXPS[exp]:
        cells = []
        for s in seqs:
            v = [r["ate_all"] for r in rows if r["variant"] == var and r["seq"] == s]
            cells.append(f"{np.mean(v):.3f} ± {np.std(v):.3f}" if v else "–")
        L.append(f"| {var} | " + " | ".join(cells) + " |")
    L += ["", "## keyframes per sequence (mean over seeds)", "", "| variant | " + " | ".join(seqs) + " |",
          "|---" * (len(seqs) + 1) + "|"]
    for var in EXPS[exp]:
        cells = []
        for s in seqs:
            v = [r["kf"] for r in rows if r["variant"] == var and r["seq"] == s]
            cells.append(f"{np.mean(v):.0f}" if v else "–")
        L.append(f"| {var} | " + " | ".join(cells) + " |")
    open(os.path.join(d, "table.md"), "w").write("\n".join(L) + "\n")


def main():
    global ABL, CACHE
    ap = argparse.ArgumentParser()
    ap.add_argument("--exp", nargs="+", required=True, choices=list(EXPS))
    ap.add_argument("--depth", default="gt", choices=["gt", "mast3r"])
    ap.add_argument("--seqs", nargs="+", default=SEQS)
    ap.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2])
    ap.add_argument("--workers", type=int, default=12)
    ap.add_argument("--report-only", action="store_true")
    ap.add_argument("--out", default=ABL, help="results root (default out/abl)")
    ap.add_argument("--cache", default=CACHE, help="precache.py output (default out/cache)")
    a = ap.parse_args()
    ABL, CACHE = os.path.abspath(a.out), os.path.abspath(a.cache)
    base = ["min_depth_conf=0.5"] if a.depth == "gt" else ["min_depth_conf=1.5"]
    for exp in a.exp:
        if not a.report_only:
            jobs = [(a.depth, exp, var, sets, seq, sd, base) for var, sets in EXPS[exp].items()
                    for seq in a.seqs for sd in a.seeds]
            with ThreadPoolExecutor(a.workers) as ex:
                list(ex.map(lambda j: run_one(*j), jobs))
        report(a.depth, exp, a.seqs, a.seeds)
        print(f"{exp}: done", flush=True)


if __name__ == "__main__":
    main()
