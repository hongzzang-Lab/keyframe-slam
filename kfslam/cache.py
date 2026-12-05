"""Disk caches for the two expensive, configuration-independent steps.

Keypoints/descriptors (ALIKED) and the MASt3R prediction of a frame do not depend on
any tracker setting, so ablation runs can share them: the first run computes and
stores them, later runs read them from disk (CPU only, many runs in parallel).

Timing caveat: with a cache, ``ms_feat`` / ``ms_kf`` measure disk reads, not the
networks. Measure speed without the cache.
"""
from __future__ import annotations

import os

import numpy as np


def _path(root, frame):
    # keyed by timestamp, not frame.idx: TUMSequence re-numbers frames when it drops
    # RGB frames without a depth match (GT-depth runs), so indices differ between modes
    return os.path.join(root, f"{frame.timestamp:.6f}.npz")


class CachedExtractor:
    def __init__(self, extractor_factory, root: str, desc_dim: int):
        self._factory, self._ex = extractor_factory, None
        self.root, self.desc_dim = root, desc_dim
        os.makedirs(root, exist_ok=True)

    def __call__(self, frame):
        p = _path(self.root, frame)
        if os.path.exists(p):
            d = np.load(p)
            return d["uv"].astype(np.float64), d["desc"].astype(np.float32)
        if self._ex is None:
            self._ex = self._factory()
        uv, desc = self._ex(frame)
        np.savez(p, uv=uv.astype(np.float32), desc=desc.astype(np.float16))
        # return exactly what later cached runs will see
        return uv.astype(np.float32).astype(np.float64), desc.astype(np.float16).astype(np.float32)


class CachedMASt3RDepth:
    """Caches MASt3R's dense z / confidence maps (model resolution, float16) per frame."""

    def __init__(self, depth_factory, root: str):
        self._factory, self._d = depth_factory, None
        self.root = root
        os.makedirs(root, exist_ok=True)

    @property
    def model(self):
        if self._d is None:
            self._d = self._factory()
        return self._d

    def __call__(self, frame, uv):
        from .depth.backends import _sample

        p = _path(self.root, frame)
        if os.path.exists(p):
            d = np.load(p)
            z, c, s = d["z"].astype(np.float32), d["conf"].astype(np.float32), d["s"]
        else:
            z, c, sx, sy = self.model.dense(frame)
            s = np.array([sx, sy])
            np.savez(p, z=z.astype(np.float16), conf=c.astype(np.float16), s=s)
            z, c = z.astype(np.float16).astype(np.float32), c.astype(np.float16).astype(np.float32)
        uv_s = uv * s
        return _sample(z, uv_s).astype(np.float64), _sample(c, uv_s).astype(np.float64)

    def relative_pose(self, *a, **kw):
        return self.model.relative_pose(*a, **kw)
