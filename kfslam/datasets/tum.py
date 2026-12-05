"""TUM RGB-D format loader (also used for our Habitat recordings, which are
exported to the same layout: rgb/, depth/, rgb.txt, depth.txt, groundtruth.txt,
depth PNG in uint16 with factor 5000)."""
from __future__ import annotations

import os

import cv2
import numpy as np

from ..evaluation import associate, load_tum
from ..frame import Frame


def _read_list(path):
    out = []
    for line in open(path):
        if line.startswith("#") or not line.strip():
            continue
        t, f = line.split()[:2]
        out.append((float(t), f))
    return out


class TUMSequence:
    def __init__(self, root: str, depth_factor: float = 5000.0, load_depth: bool = True,
                 stride: int = 1, max_frames: int | None = None):
        self.root = root
        self.rgb = _read_list(os.path.join(root, "rgb.txt"))[::stride]
        if max_frames:
            self.rgb = self.rgb[:max_frames]
        self.depth_factor = depth_factor
        self.depth = None
        if load_depth and os.path.exists(os.path.join(root, "depth.txt")):
            d = _read_list(os.path.join(root, "depth.txt"))
            pairs = dict(associate([t for t, _ in self.rgb], [t for t, _ in d], max_dt=0.03))
            n_all = len(self.rgb)
            self.rgb = [self.rgb[i] for i in sorted(pairs)]          # keep frames that have depth
            self.depth = {k: d[pairs[i]][1] for k, i in enumerate(sorted(pairs))}
            print(f"[TUM] {len(self.rgb)}/{n_all} rgb frames have a depth match")
        gt_path = os.path.join(root, "groundtruth.txt")
        self.gt = load_tum(gt_path) if os.path.exists(gt_path) else None
        if self.gt:
            gp = dict(associate([t for t, _ in self.rgb], [t for t, _ in self.gt]))
            self._gt_for = {i: self.gt[j][1] for i, j in gp.items()}
        else:
            self._gt_for = {}

    def __len__(self):
        return len(self.rgb)

    def __iter__(self):
        for i, (t, f) in enumerate(self.rgb):
            img = cv2.imread(os.path.join(self.root, f), cv2.IMREAD_COLOR)
            depth = None
            if self.depth is not None and i in self.depth:
                raw = cv2.imread(os.path.join(self.root, self.depth[i]), cv2.IMREAD_UNCHANGED)
                depth = raw.astype(np.float32) / self.depth_factor
            yield Frame(i, t, img, depth, self._gt_for.get(i))
