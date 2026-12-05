"""Synthetic room for tests: random 3D landmarks with random descriptors, a camera
walking a loop around the room centre. Each frame stores the visible landmarks'
projections (with pixel noise) and descriptors (with small noise) in
``frame.extra`` so the full pipeline can be checked without images or a GPU."""
from __future__ import annotations

import numpy as np

from ..frame import Frame
from ..geometry import Intrinsics, inv_T, project


def look_at(eye, target, up=(0, -1, 0)) -> np.ndarray:
    z = target - eye
    z /= np.linalg.norm(z)
    x = np.cross(np.asarray(up, float), z)
    x /= np.linalg.norm(x)
    y = np.cross(z, x)
    T = np.eye(4)
    T[:3, :3] = np.stack([x, y, z], 1)
    T[:3, 3] = eye
    return T


class SyntheticRoom:
    def __init__(self, n_points=40000, n_frames=300, radius=1.2, room=4.0, desc_dim=64,
                 px_noise=0.5, desc_noise=0.03, max_kp=700, laps=1.0, seed=0):
        rng = np.random.default_rng(seed)
        self.intr = Intrinsics.tum_default()
        # landmarks on the walls / floor / ceiling of a box room
        P = rng.uniform(-room / 2, room / 2, (n_points, 3))
        face = rng.integers(0, 6, n_points)
        for k in range(6):
            P[face == k, k // 2] = (room / 2) * (1 if k % 2 else -1)
        self.P = P
        D = rng.standard_normal((n_points, desc_dim)).astype(np.float32)
        self.D = D / np.linalg.norm(D, axis=1, keepdims=True)
        self.n_frames, self.radius, self.laps = n_frames, radius, laps
        self.px_noise, self.desc_noise, self.max_kp = px_noise, desc_noise, max_kp
        self.rng = rng
        self.desc_dim = desc_dim

    def pose(self, i) -> np.ndarray:
        a = 2 * np.pi * self.laps * i / self.n_frames
        eye = np.array([self.radius * np.cos(a), 0.1 * np.sin(3 * a), self.radius * np.sin(a)])
        b = a + 0.6  # look outwards, slightly ahead of the walking direction
        target = eye + np.array([np.cos(b), 0.0, np.sin(b)])
        return look_at(eye, target)

    def __len__(self):
        return self.n_frames

    def __iter__(self):
        K, W, H = self.intr.K, self.intr.width, self.intr.height
        for i in range(self.n_frames):
            T_wc = self.pose(i)
            uv, z = project(K, inv_T(T_wc), self.P)
            vis = np.where((z > 0.1) & (uv[:, 0] >= 0) & (uv[:, 0] < W) & (uv[:, 1] >= 0) & (uv[:, 1] < H))[0]
            if len(vis) > self.max_kp:
                vis = self.rng.choice(vis, self.max_kp, replace=False)
            uv_n = uv[vis] + self.px_noise * self.rng.standard_normal((len(vis), 2))
            d = self.D[vis] + self.desc_noise * self.rng.standard_normal((len(vis), self.desc_dim)).astype(np.float32)
            f = Frame(i, i / 30.0, None, None, T_wc)
            f.extra = {"uv": uv_n, "desc": d, "depth_at_kp": z[vis], "ids": vis}
            yield f

    def gt_trajectory(self):
        return [(i / 30.0, self.pose(i)) for i in range(self.n_frames)]
