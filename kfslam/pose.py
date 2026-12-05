"""Camera pose from 3D-2D matches: RANSAC + P3P (+ LM refinement).

Calibrated mode : known intrinsics -> P3P inside RANSAC (paper: P3P after the
                  focal length is fixed).
Uncalibrated    : the paper uses P4Pf (pose + focal) for the first frames and
                  then fixes f to the median estimate. Here we keep it simple
                  and educational: a 1-D search over f, each candidate solved
                  with P3P-RANSAC, picking the f with the most inliers. The
                  per-frame estimates are medianed and frozen after
                  ``focal_frames`` frames (see FocalEstimator).
"""
from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

from .geometry import Intrinsics, inv_T


@dataclass
class PoseResult:
    ok: bool
    T_wc: np.ndarray
    inliers: np.ndarray       # indices into the match list
    n_matches: int

    @property
    def n_inliers(self) -> int:
        return len(self.inliers)

    @property
    def ratio(self) -> float:
        return self.n_inliers / max(1, self.n_matches)


_RNG: np.random.Generator | None = None


def set_seed(seed: int | None):
    """OpenCV's RANSAC uses a fixed internal seed, so repeated runs are identical. With a
    seed set here, the correspondences are shuffled before RANSAC, which changes the
    sampled minimal sets: runs with different seeds measure run-to-run variability."""
    global _RNG
    _RNG = None if seed is None else np.random.default_rng(seed)


def _rt_to_T_wc(rvec, tvec) -> np.ndarray:
    R, _ = cv2.Rodrigues(rvec)
    T_cw = np.eye(4)
    T_cw[:3, :3] = R
    T_cw[:3, 3] = tvec.ravel()
    return inv_T(T_cw)


def solve_pnp(P_w: np.ndarray, uv: np.ndarray, K: np.ndarray, reproj_px: float = 3.0,
              iters: int = 200, min_inliers: int = 40, min_ratio: float = 0.2) -> PoseResult:
    """P3P-RANSAC. Validity rule from SLAM-MER Supp. B: >=40 inliers and >=20% ratio."""
    n = len(P_w)
    fail = PoseResult(False, np.eye(4), np.zeros(0, int), n)
    if n < 4:
        return fail
    perm = _RNG.permutation(n) if _RNG is not None else None
    if perm is not None:
        P_w, uv = P_w[perm], uv[perm]
    ok, rvec, tvec, inl = cv2.solvePnPRansac(
        P_w.astype(np.float64), uv.astype(np.float64), K, None,
        iterationsCount=iters, reprojectionError=reproj_px, confidence=0.999,
        flags=cv2.SOLVEPNP_P3P)
    if not ok or inl is None:
        return fail
    inl = inl.ravel()
    if len(inl) >= 6:  # refine on inliers (non-linear least squares)
        rvec, tvec = cv2.solvePnPRefineLM(P_w[inl].astype(np.float64), uv[inl].astype(np.float64),
                                          K, None, rvec, tvec)
    res = PoseResult(True, _rt_to_T_wc(rvec, tvec), np.sort(perm[inl]) if perm is not None else inl, n)
    res.ok = res.n_inliers >= min_inliers and res.ratio >= min_ratio
    return res


class FocalEstimator:
    """Uncalibrated mode: estimate f per frame, freeze the median after N frames."""

    def __init__(self, intr: Intrinsics, f_min_ratio=0.5, f_max_ratio=2.0, n_grid=25, focal_frames=30,
                 f_init: float | None = None):
        base = max(intr.width, intr.height)
        self.grid = np.geomspace(f_min_ratio * base, f_max_ratio * base, n_grid)
        self.intr = intr
        self.estimates: list[float] = []
        self.focal_frames = focal_frames
        self.fixed: float | None = None
        self.f_init = f_init or float(base)

    @property
    def current(self) -> Intrinsics:
        f = self.fixed if self.fixed is not None else (np.median(self.estimates) if self.estimates
                                                        else self.f_init)
        return self.intr.with_focal(float(f))

    def solve(self, P_w, uv, **kw) -> PoseResult:
        if self.fixed is not None:
            return solve_pnp(P_w, uv, self.current.K, **kw)
        best, best_f = None, None
        for f in self.grid:
            r = solve_pnp(P_w, uv, self.intr.with_focal(f).K, **kw)
            if best is None or r.n_inliers > best.n_inliers:
                best, best_f = r, f
        # local refinement around the best grid value (golden-section style, 2 rounds)
        lo, hi = best_f / 1.15, best_f * 1.15
        for f in np.geomspace(lo, hi, 9):
            r = solve_pnp(P_w, uv, self.intr.with_focal(f).K, **kw)
            if r.n_inliers > best.n_inliers:
                best, best_f = r, f
        if best.ok:
            self.estimates.append(float(best_f))
            if len(self.estimates) >= self.focal_frames:
                self.fixed = float(np.median(self.estimates))
        return best
