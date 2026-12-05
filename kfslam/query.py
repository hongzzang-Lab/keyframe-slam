"""Spatio-temporal map point query (SLAM-MER Sec. 3.4, simplified).

Temporal: the last B localized frames each have a reference keyframe (the one
sharing most map points with it). Q_T = map points of those keyframes.

Spatial: cells (voxels) of map points that are visible from the last pose.
The paper rasterizes occupied cells into the image; here we project cell
centres and keep those inside the image and in front of the camera, sorted by
distance (closest first), up to ``max_cells``.
"""
from __future__ import annotations

from collections import deque

import numpy as np

from .geometry import inv_T, project
from .map import Map


class TemporalBuffer:
    def __init__(self, size: int):
        self.buf = deque(maxlen=max(1, size))

    def push(self, ref_kf_id):
        if ref_kf_id is not None:
            self.buf.append(ref_kf_id)

    def query(self, m: Map) -> set:
        out = set()
        for kid in set(self.buf):
            out |= m.kf_points.get(kid, set())
        return out


def spatial_query(m: Map, T_wc: np.ndarray, K: np.ndarray, width: int, height: int,
                  max_cells: int = 200, max_depth: float = 8.0, margin: float = 0.1) -> set:
    keys, centers = m.cell_arrays()
    if len(keys) == 0:
        return set()
    uv, z = project(K, inv_T(T_wc), centers)
    mu, mv = margin * width, margin * height
    vis = (z > 0) & (z < max_depth) & (uv[:, 0] > -mu) & (uv[:, 0] < width + mu) \
        & (uv[:, 1] > -mv) & (uv[:, 1] < height + mv)
    idx = np.where(vis)[0]
    idx = idx[np.argsort(z[idx])][:max_cells]
    out = set()
    for i in idx:
        out.update(m.cells[keys[i]])
    return out
