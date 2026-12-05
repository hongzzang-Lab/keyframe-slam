"""ATE RMSE after Sim(3) Umeyama alignment (same protocol as SLAM-MER / evo).

We evaluate BOTH every tracked frame and keyframes only, because the paper does
not state which one it uses and the public SLAM-MER binary only writes
keyframes (see docs/design.md).
"""
from __future__ import annotations

import numpy as np
from scipy.spatial.transform import Rotation

from .geometry import umeyama


def associate(ts_a, ts_b, max_dt=0.02):
    ts_b = np.asarray(ts_b)
    pairs = []
    for i, t in enumerate(ts_a):
        j = int(np.argmin(np.abs(ts_b - t)))
        if abs(ts_b[j] - t) <= max_dt:
            pairs.append((i, j))
    return pairs


def ate(est: list, gt: list, max_dt=0.02, with_scale=True) -> dict:
    """est, gt: lists of (timestamp, T_wc). Returns rmse/mean/median/n and the alignment."""
    pairs = associate([t for t, _ in est], [t for t, _ in gt], max_dt)
    if len(pairs) < 3:
        return {"n": len(pairs), "rmse": float("nan")}
    P = np.array([est[i][1][:3, 3] for i, _ in pairs])
    Q = np.array([gt[j][1][:3, 3] for _, j in pairs])
    s, R, t = umeyama(P, Q, with_scale)
    err = np.linalg.norm((s * P @ R.T + t) - Q, axis=1)
    return {"n": len(pairs), "rmse": float(np.sqrt((err ** 2).mean())), "mean": float(err.mean()),
            "median": float(np.median(err)), "max": float(err.max()), "scale": float(s)}


def save_tum(path: str, traj: list):
    with open(path, "w") as f:
        for t, T in traj:
            q = Rotation.from_matrix(T[:3, :3]).as_quat()  # x y z w
            x, y, z = T[:3, 3]
            f.write(f"{t:.6f} {x:.6f} {y:.6f} {z:.6f} {q[0]:.6f} {q[1]:.6f} {q[2]:.6f} {q[3]:.6f}\n")


def load_tum(path: str) -> list:
    out = []
    for line in open(path):
        if line.startswith("#") or not line.strip():
            continue
        v = [float(x) for x in line.split()]
        T = np.eye(4)
        T[:3, :3] = Rotation.from_quat(v[4:8]).as_matrix()
        T[:3, 3] = v[1:4]
        out.append((v[0], T))
    return out
