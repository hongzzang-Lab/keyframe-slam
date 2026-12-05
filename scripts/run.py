#!/usr/bin/env python3
"""Run mini-kfslam on a TUM-format sequence (TUM RGB-D or our Habitat recordings).

Examples
--------
  # M1: sanity check with ground-truth depth (Habitat render / TUM Kinect depth)
  python scripts/run.py --seq data/habitat_castle --features aliked --depth gt --out out/castle_gt

  # M3: MASt3R depth only at keyframes (paper setting is monocular)
  python scripts/run.py --seq data/tum/fr1_desk --features aliked --depth mast3r --out out/desk_mast3r

  # Ablation: temporal only with a small buffer
  python scripts/run.py --seq data/tum/fr1_room --set buffer_size=5 use_spatial=false --out out/room_b5
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import yaml  # noqa: E402

from kfslam.datasets.tum import TUMSequence  # noqa: E402
from kfslam.depth.backends import make_depth  # noqa: E402
from kfslam.evaluation import ate, save_tum  # noqa: E402
from kfslam.features.backends import make_extractor  # noqa: E402
from kfslam.geometry import Intrinsics  # noqa: E402
from kfslam.tracker import Config, Tracker  # noqa: E402
from kfslam.viz import Viewer  # noqa: E402


def parse_set(items):
    out = {}
    for it in items or []:
        k, v = it.split("=", 1)
        out[k] = yaml.safe_load(v)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seq", required=True, help="folder with rgb.txt / depth.txt / groundtruth.txt")
    ap.add_argument("--config", default=os.path.join(os.path.dirname(__file__), "..", "configs", "default.yaml"))
    ap.add_argument("--features", default=None, choices=["aliked", "orb"])
    ap.add_argument("--depth", default=None, choices=["gt", "mast3r"])
    ap.add_argument("--set", nargs="*", help="override tracker config, e.g. buffer_size=5 use_spatial=false")
    ap.add_argument("--max-frames", type=int, default=None)
    ap.add_argument("--viz", action="store_true", help="stream to Rerun")
    ap.add_argument("--out", default="out/run")
    ap.add_argument("--cache", default=None, help="folder for cached keypoints / MASt3R maps (ablations)")
    ap.add_argument("--seed", type=int, default=None, help="RANSAC seed (cv2.setRNGSeed); default = OpenCV default")
    a = ap.parse_args()

    if a.seed is not None:
        import cv2
        import numpy as np
        cv2.setRNGSeed(a.seed)
        np.random.seed(a.seed)
        from kfslam.pose import set_seed
        set_seed(a.seed)
    cfg_all = yaml.safe_load(open(a.config))
    feat_name = a.features or cfg_all["features"]["name"]
    depth_name = a.depth or cfg_all["depth"]["name"]
    tcfg = Config(**{**cfg_all.get("tracker", {}), **parse_set(a.set)})
    cam = cfg_all["camera"]
    intr = Intrinsics(cam["fx"], cam["fy"], cam["cx"], cam["cy"], cam["width"], cam["height"])

    seq = TUMSequence(a.seq, depth_factor=cfg_all["dataset"]["depth_factor"],
                      load_depth=(depth_name == "gt"), max_frames=a.max_frames)
    fkw, dkw = cfg_all["features"].get(feat_name, {}), cfg_all["depth"].get(depth_name, {})
    if a.cache:
        from kfslam.cache import CachedExtractor, CachedMASt3RDepth
        seq_name = os.path.basename(os.path.normpath(a.seq))
        kp = fkw.get("max_keypoints", "")
        extractor = CachedExtractor(lambda: make_extractor(feat_name, **fkw),
                                    os.path.join(a.cache, f"{seq_name}_{feat_name}{kp}"),
                                    desc_dim=128 if feat_name == "aliked" else 256)
        depth = (CachedMASt3RDepth(lambda: make_depth(depth_name, **dkw),
                                   os.path.join(a.cache, f"{seq_name}_mast3r{dkw.get('size', '')}"))
                 if depth_name == "mast3r" else make_depth(depth_name, **dkw))
    else:
        extractor = make_extractor(feat_name, **fkw)
        depth = make_depth(depth_name, **dkw)
    tracker = Tracker(intr, extractor, depth, tcfg)
    viewer = Viewer(a.viz)

    os.makedirs(a.out, exist_ok=True)
    t0 = time.time()
    with open(os.path.join(a.out, "frames.jsonl"), "w") as flog:
        for frame in seq:
            info = tracker.step(frame)
            viewer.log(frame, tracker, info)
            flog.write(json.dumps(info) + "\n")
            if info.get("promoted") is not None:
                print(f"[{info['promoted']:5d}] keyframe (late_promote, before frame {frame.idx})")
            if info.get("kf"):
                print(f"[{frame.idx:5d}] keyframe #{len(tracker.map.keyframes):3d} ({info.get('reason')}) "
                      f"inliers={info.get('n_inliers')} fused={info.get('fused', 0)} points={tracker.map.n_points}")
    wall = time.time() - t0

    save_tum(os.path.join(a.out, "traj_all.txt"), tracker.trajectory)
    save_tum(os.path.join(a.out, "traj_kf.txt"), tracker.keyframe_trajectory())
    summary = {
        "sequence": a.seq, "seed": a.seed, "features": feat_name, "depth": depth_name, "config": vars(tcfg),
        "frames": len(seq), "tracked": len(tracker.trajectory), "lost": len(tracker.stats.lost),
        "keyframes": len(tracker.map.keyframes), "map_points": tracker.map.n_points,
        "fused_links": tracker.stats.n_fused,
        "loops": getattr(tracker.stats, "loops", []),
        "fps_total": len(seq) / wall,
        "ms_track_mean": 1000 * sum(tracker.stats.timings["track"]) / max(1, len(tracker.stats.timings["track"])),
        "ms_keyframe_mean": 1000 * sum(tracker.stats.timings["keyframe"]) / max(1, len(tracker.stats.timings["keyframe"])),
    }
    if seq.gt:
        summary["ate_all"] = ate(tracker.trajectory, seq.gt)
        summary["ate_kf"] = ate(tracker.keyframe_trajectory(), seq.gt)
    json.dump(summary, open(os.path.join(a.out, "summary.json"), "w"), indent=2)
    print(json.dumps({k: v for k, v in summary.items() if k != "config"}, indent=2))


if __name__ == "__main__":
    main()
