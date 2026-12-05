#!/usr/bin/env python3
"""Run scripts/run.py over several TUM sequences and write a comparison table.

  python scripts/bench.py --tag exp1 --set init_min_points=300 reinit_lost=10
  python scripts/bench.py --tag exp1 --seqs fr1_rpy fr1_xyz --set ...

Outputs out/bench_<tag>/<seq>/ (run.py outputs), out/bench_<tag>_<seq>.log,
out/bench_<tag>/results.json and results.md (compared with --ref, default bench_base).
Already finished sequences are skipped unless --force.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import subprocess
import sys
import time

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
SEQS = ["fr1_360", "fr1_desk", "fr1_desk2", "fr1_floor", "fr1_plant", "fr1_room", "fr1_rpy", "fr1_teddy", "fr1_xyz"]


def load(d):
    p = os.path.join(d, "summary.json")
    return json.load(open(p)) if os.path.exists(p) else None


def row(s):
    if s is None:
        return None
    g = lambda k: s.get(k, {}).get("rmse", float("nan"))  # noqa: E731
    return {"frames": s["frames"], "tracked": s["tracked"], "lost": s["lost"], "kf": s["keyframes"],
            "ate_all": g("ate_all"), "ate_kf": g("ate_kf"), "scale": s.get("ate_all", {}).get("scale", float("nan")),
            "fps": s["fps_total"]}


def fmt(x, p=4):
    return "nan" if x is None or (isinstance(x, float) and math.isnan(x)) else f"{x:.{p}f}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", required=True)
    ap.add_argument("--seqs", nargs="*", default=SEQS)
    ap.add_argument("--set", nargs="*", default=[])
    ap.add_argument("--depth", default="mast3r")
    ap.add_argument("--ref", default="bench_base")
    ap.add_argument("--force", action="store_true")
    a = ap.parse_args()

    out = os.path.join(ROOT, "out", f"bench_{a.tag}")
    os.makedirs(out, exist_ok=True)
    sets = ["min_depth_conf=1.5", *a.set]
    json.dump({"set": sets, "seqs": a.seqs, "depth": a.depth}, open(os.path.join(out, "args.json"), "w"), indent=2)
    for s in a.seqs:
        d = os.path.join(out, s)
        if load(d) and not a.force:
            print(f"{s}: done, skip", flush=True)
            continue
        t0 = time.time()
        cmd = [sys.executable, "scripts/run.py", "--seq", f"data/tum/{s}", "--features", "aliked",
               "--depth", a.depth, "--set", *sets, "--out", d]
        m3 = os.path.join(os.path.dirname(ROOT), "mast3r")
        env = {**os.environ, "PYTHONPATH": os.pathsep.join(filter(None, [m3, os.path.join(m3, "dust3r"),
                                                                       os.environ.get("PYTHONPATH")]))}
        with open(os.path.join(ROOT, "out", f"bench_{a.tag}_{s}.log"), "w") as f:
            rc = subprocess.call(cmd, cwd=ROOT, stdout=f, stderr=subprocess.STDOUT, env=env)
        r = row(load(d))
        print(f"{s}: rc={rc} {time.time() - t0:.0f}s " + (f"lost={r['lost']} KF={r['kf']} ATE={fmt(r['ate_all'])}" if r else "FAILED"), flush=True)

    res, lines = {}, [f"# bench_{a.tag}", "", f"set: `{' '.join(sets)}`", "",
                      f"| seq | lost | KF | ATE all | ATE kf | scale | fps | ref ATE all ({a.ref}) | Δ |",
                      "|---|---|---|---|---|---|---|---|---|"]
    for s in a.seqs:
        r, ref = row(load(os.path.join(out, s))), row(load(os.path.join(ROOT, "out", a.ref, s)))
        res[s] = r
        if r is None:
            lines.append(f"| {s} | FAILED | | | | | | | |")
            continue
        ra = ref["ate_all"] if ref else float("nan")
        delta = r["ate_all"] - ra if not (math.isnan(r["ate_all"]) or math.isnan(ra)) else float("nan")
        lines.append(f"| {s} | {r['lost']}/{r['frames']} | {r['kf']} | {fmt(r['ate_all'])} | {fmt(r['ate_kf'])} | "
                     f"{fmt(r['scale'], 3)} | {fmt(r['fps'], 1)} | {fmt(ra)} | {fmt(delta)} |")
    json.dump(res, open(os.path.join(out, "results.json"), "w"), indent=2)
    open(os.path.join(out, "results.md"), "w").write("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
