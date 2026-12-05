"""Sparse map: keyframes, map points (3D position + descriptor) and a 3D cell grid.

Mirrors Sec. 3.1 of SLAM-MER at a toy scale:
  * keyframe  = pose + 2D keypoints + which map point each keypoint sees
  * map point = world xyz + descriptor of its most recent observation
  * cell      = voxel that groups map points (used by the spatial query)
"""
from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass, field

import numpy as np


@dataclass
class Keyframe:
    id: int
    frame_idx: int
    timestamp: float
    T_wc: np.ndarray
    uv: np.ndarray            # (N,2) keypoints
    point_ids: np.ndarray     # (N,) map point id per keypoint, -1 = none


@dataclass
class Map:
    desc_dim: int
    cell_size: float = 0.32
    xyz: np.ndarray = field(default=None)
    desc: np.ndarray = field(default=None)
    keyframes: dict = field(default_factory=dict)
    point_kfs: dict = field(default_factory=lambda: defaultdict(set))   # point id -> {kf ids}
    kf_points: dict = field(default_factory=lambda: defaultdict(set))   # kf id -> {point ids}
    cells: dict = field(default_factory=lambda: defaultdict(list))      # voxel key -> [point ids]
    _n: int = 0

    def __post_init__(self):
        self.xyz = np.zeros((1024, 3))
        self.desc = np.zeros((1024, self.desc_dim), dtype=np.float32)

    # ------------------------------------------------------------------ points
    @property
    def n_points(self) -> int:
        return self._n

    def _grow(self, extra: int):
        need = self._n + extra
        if need <= len(self.xyz):
            return
        cap = max(need, 2 * len(self.xyz))
        self.xyz = np.vstack([self.xyz, np.zeros((cap - len(self.xyz), 3))])
        self.desc = np.vstack([self.desc, np.zeros((cap - len(self.desc), self.desc_dim), dtype=np.float32)])

    def cell_key(self, p: np.ndarray):
        return tuple(np.floor(p / self.cell_size).astype(int))

    def add_points(self, xyz: np.ndarray, desc: np.ndarray) -> np.ndarray:
        k = len(xyz)
        self._grow(k)
        ids = np.arange(self._n, self._n + k)
        self.xyz[ids] = xyz
        self.desc[ids] = desc
        self._n += k
        for i, p in zip(ids, xyz):
            self.cells[self.cell_key(p)].append(int(i))
        return ids

    def update_descriptors(self, ids: np.ndarray, desc: np.ndarray):
        """Paper: a map point keeps the descriptor of its most recent 2D keypoint."""
        self.desc[ids] = desc

    # --------------------------------------------------------------- keyframes
    def add_keyframe(self, kf: Keyframe):
        self.keyframes[kf.id] = kf
        for pid in kf.point_ids[kf.point_ids >= 0]:
            self.point_kfs[int(pid)].add(kf.id)
            self.kf_points[kf.id].add(int(pid))

    def best_keyframe(self, point_ids: np.ndarray):
        """Keyframe sharing the most map points with a frame (its reference keyframe)."""
        counts = self.covis_histogram(point_ids)
        return max(counts, key=counts.get) if counts else None

    def covis_histogram(self, point_ids: np.ndarray) -> dict:
        """How many of the given map points each keyframe observes."""
        counts = defaultdict(int)
        for pid in point_ids:
            for kid in self.point_kfs.get(int(pid), ()):
                counts[kid] += 1
        return dict(counts)

    def rebuild_cells(self):
        """Recompute the voxel grid (after map points were moved, e.g. by a drift correction)."""
        self.cells = defaultdict(list)
        for i, p in enumerate(self.xyz[:self._n]):
            self.cells[self.cell_key(p)].append(i)

    # ------------------------------------------------------------------ cells
    def cell_arrays(self):
        keys = list(self.cells.keys())
        centers = (np.array(keys, dtype=np.float64) + 0.5) * self.cell_size if keys else np.zeros((0, 3))
        return keys, centers
