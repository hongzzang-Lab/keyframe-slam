"""Keyframe decision (SLAM-MER Sec. 3.6, thresholds from Supp. B).

A frame becomes a keyframe if ANY of:
  1. too few pose inliers           (n_inliers < 100)
  2. inliers bunched in the image   (hull_area(inlier kps) / hull_area(all kps) < 0.35)
  3. covisibility change            (KL(current || previous) >= 1.0)

Rule 2's denominator and rule 3's exact histogram are not fully specified in
what we read of the paper; the choices here are documented in docs/design.md.
"""
from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np


@dataclass
class KeyframeDecision:
    is_kf: bool
    reason: str
    n_inliers: int
    spread: float
    kl: float


def hull_area(uv: np.ndarray) -> float:
    if len(uv) < 3:
        return 0.0
    hull = cv2.convexHull(uv.astype(np.float32))
    return float(cv2.contourArea(hull))


def kl_divergence(p: dict, q: dict, eps: float = 1e-3) -> float:
    keys = set(p) | set(q)
    if not keys:
        return 0.0
    a = np.array([p.get(k, 0) for k in keys], float) + eps
    b = np.array([q.get(k, 0) for k in keys], float) + eps
    a /= a.sum()
    b /= b.sum()
    return float(np.sum(a * np.log(a / b)))


def decide(uv_all: np.ndarray, uv_inliers: np.ndarray, hist_cur: dict, hist_prev: dict | None,
           min_inliers: int = 100, min_spread: float = 0.35, max_kl: float = 1.0) -> KeyframeDecision:
    n = len(uv_inliers)
    a_all = hull_area(uv_all)
    spread = hull_area(uv_inliers) / a_all if a_all > 0 else 0.0
    kl = kl_divergence(hist_cur, hist_prev) if hist_prev else 0.0
    if n < min_inliers:
        return KeyframeDecision(True, "few_inliers", n, spread, kl)
    if spread < min_spread:
        return KeyframeDecision(True, "low_spread", n, spread, kl)
    if kl >= max_kl:
        return KeyframeDecision(True, "covis_change", n, spread, kl)
    return KeyframeDecision(False, "", n, spread, kl)
