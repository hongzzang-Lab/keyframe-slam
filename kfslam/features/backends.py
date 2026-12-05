"""Feature extractors: image -> (keypoints uv (N,2), descriptors (N,D) float32).

* aliked : ALIKED via the LightGlue package (pretrained, inference only)
* orb    : OpenCV ORB, binary descriptors unpacked to +-1 floats so that cosine
           similarity behaves like (negative) Hamming distance
"""
from __future__ import annotations

import numpy as np


class ALIKEDExtractor:
    """``pip install git+https://github.com/cvg/LightGlue.git`` (weights download on first use)."""

    def __init__(self, max_keypoints: int = 700, device: str | None = None):
        import torch
        from lightglue import ALIKED  # type: ignore

        self.torch = torch
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.model = ALIKED(max_num_keypoints=max_keypoints).eval().to(self.device)
        self.desc_dim = 128

    def __call__(self, frame):
        img = frame.image[:, :, ::-1].copy()  # BGR -> RGB
        t = self.torch.from_numpy(img).permute(2, 0, 1).float().div(255.0).to(self.device)
        with self.torch.no_grad():
            out = self.model.extract(t)
        uv = out["keypoints"][0].cpu().numpy().astype(np.float64)
        desc = out["descriptors"][0].cpu().numpy().astype(np.float32)
        return uv, desc


class ORBExtractor:
    def __init__(self, max_keypoints: int = 1000):
        import cv2

        self.orb = cv2.ORB_create(nfeatures=max_keypoints)
        self.cv2 = cv2
        self.desc_dim = 256

    def __call__(self, frame):
        gray = self.cv2.cvtColor(frame.image, self.cv2.COLOR_BGR2GRAY)
        kps, d = self.orb.detectAndCompute(gray, None)
        if d is None:
            return np.zeros((0, 2)), np.zeros((0, self.desc_dim), np.float32)
        uv = np.array([k.pt for k in kps], dtype=np.float64)
        bits = np.unpackbits(d, axis=1).astype(np.float32) * 2 - 1
        return uv, bits


class SyntheticExtractor:
    """Reads ground-truth projections stored in frame.extra (tests only)."""

    def __init__(self, desc_dim: int):
        self.desc_dim = desc_dim

    def __call__(self, frame):
        return frame.extra["uv"], frame.extra["desc"]


def make_extractor(name: str, **kw):
    if name == "aliked":
        return ALIKEDExtractor(**kw)
    if name == "orb":
        return ORBExtractor(**kw)
    raise ValueError(f"unknown feature backend: {name}")
