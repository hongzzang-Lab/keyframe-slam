#!/usr/bin/env python3
"""Render a tiny textured box room by ray casting and save it in TUM RGB-D format.

No simulator, no GPU: useful as a smoke test of the whole pipeline
(loader -> features -> GT depth -> tracking -> evaluation).

  python scripts/make_synthetic_tum.py --out data/synthetic_room --frames 150
  python scripts/run.py --seq data/synthetic_room --features orb --depth gt --out out/synthetic
"""
from __future__ import annotations

import argparse
import os
import sys

import cv2
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from kfslam.datasets.synthetic import look_at  # noqa: E402
from kfslam.evaluation import save_tum  # noqa: E402
from kfslam.geometry import Intrinsics  # noqa: E402


def make_texture(rng, size=1024):
    tex = np.zeros((size, size), np.float32)
    for octave in (8, 32, 128):
        n = cv2.resize(rng.random((octave, octave), dtype=np.float32), (size, size), interpolation=cv2.INTER_CUBIC)
        tex += n / (1 + octave / 32)
    img = cv2.normalize(tex, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
    img = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
    for _ in range(250):  # sharp shapes give corners for the detector
        c = tuple(int(x) for x in rng.integers(0, 256, 3))
        p = tuple(int(x) for x in rng.integers(0, size, 2))
        if rng.random() < 0.5:
            cv2.circle(img, p, int(rng.integers(5, 40)), c, -1)
        else:
            q = (p[0] + int(rng.integers(10, 80)), p[1] + int(rng.integers(10, 80)))
            cv2.rectangle(img, p, q, c, -1)
    return img


def render(T_wc, K, W, H, half, textures):
    u, v = np.meshgrid(np.arange(W), np.arange(H))
    d_c = np.stack([(u - K[0, 2]) / K[0, 0], (v - K[1, 2]) / K[1, 1], np.ones_like(u, float)], -1).reshape(-1, 3)
    d_w = d_c @ T_wc[:3, :3].T
    o = T_wc[:3, 3]
    best_t = np.full(len(d_w), np.inf)
    face = np.full(len(d_w), -1)
    for k in range(6):
        ax, sgn = k // 2, (1 if k % 2 else -1)
        with np.errstate(divide="ignore", invalid="ignore"):
            t = (sgn * half - o[ax]) / d_w[:, ax]
        ok = (t > 1e-6) & (t < best_t)
        best_t[ok], face[ok] = t[ok], k
    P = o + d_w * best_t[:, None]
    rgb = np.zeros((len(P), 3), np.uint8)
    for k in range(6):
        m = face == k
        a, b = [i for i in range(3) if i != k // 2]
        s = ((P[m, a] + half) / (2 * half) * (textures[k].shape[1] - 1)).astype(int)
        t = ((P[m, b] + half) / (2 * half) * (textures[k].shape[0] - 1)).astype(int)
        rgb[m] = textures[k][t, s]
    depth = best_t * d_c[:, 2]  # z-depth
    return rgb.reshape(H, W, 3), depth.reshape(H, W)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="data/synthetic_room")
    ap.add_argument("--frames", type=int, default=150)
    ap.add_argument("--laps", type=float, default=1.0)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    rng = np.random.default_rng(a.seed)
    intr = Intrinsics.tum_default()
    K, W, H, half = intr.K, intr.width, intr.height, 2.0
    textures = [make_texture(rng) for _ in range(6)]
    os.makedirs(os.path.join(a.out, "rgb"), exist_ok=True)
    os.makedirs(os.path.join(a.out, "depth"), exist_ok=True)
    gt, rgb_list, dep_list = [], [], []
    for i in range(a.frames):
        ang = 2 * np.pi * a.laps * i / a.frames
        eye = np.array([1.0 * np.cos(ang), 0.1 * np.sin(3 * ang), 1.0 * np.sin(ang)])
        b = ang + 0.6
        T = look_at(eye, eye + np.array([np.cos(b), 0.0, np.sin(b)]))
        img, depth = render(T, K, W, H, half, textures)
        ts = i / 30.0
        rn, dn = f"rgb/{ts:.6f}.png", f"depth/{ts:.6f}.png"
        cv2.imwrite(os.path.join(a.out, rn), img)
        cv2.imwrite(os.path.join(a.out, dn), np.clip(depth * 5000, 0, 65535).astype(np.uint16))
        rgb_list.append(f"{ts:.6f} {rn}")
        dep_list.append(f"{ts:.6f} {dn}")
        gt.append((ts, T))
    open(os.path.join(a.out, "rgb.txt"), "w").write("\n".join(rgb_list) + "\n")
    open(os.path.join(a.out, "depth.txt"), "w").write("\n".join(dep_list) + "\n")
    save_tum(os.path.join(a.out, "groundtruth.txt"), gt)
    print(f"wrote {a.frames} frames to {a.out}")


if __name__ == "__main__":
    main()
