"""Camera model and rigid / similarity transform helpers.

Conventions
-----------
* Poses are 4x4 matrices ``T_wc`` (camera -> world). A point in camera
  coordinates ``p_c`` maps to world as ``p_w = R_wc @ p_c + t_wc``.
* ``T_cw = inv(T_wc)`` is what PnP returns (world -> camera).
* Pixel coordinates are (u, v) with u to the right and v down (OpenCV).
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass
class Intrinsics:
    fx: float
    fy: float
    cx: float
    cy: float
    width: int
    height: int

    @property
    def K(self) -> np.ndarray:
        return np.array([[self.fx, 0, self.cx], [0, self.fy, self.cy], [0, 0, 1]], dtype=np.float64)

    @classmethod
    def tum_default(cls, width: int = 640, height: int = 480) -> "Intrinsics":
        """TUM RGB-D default intrinsics (also used for our Habitat renders, hfov=62.7266 deg)."""
        return cls(525.0, 525.0, 319.5, 239.5, width, height)

    def with_focal(self, f: float) -> "Intrinsics":
        """Uncalibrated assumption of the paper: fx = fy = f, principal point at the image centre."""
        return Intrinsics(f, f, (self.width - 1) / 2.0, (self.height - 1) / 2.0, self.width, self.height)


def inv_T(T: np.ndarray) -> np.ndarray:
    R, t = T[:3, :3], T[:3, 3]
    Ti = np.eye(4)
    Ti[:3, :3] = R.T
    Ti[:3, 3] = -R.T @ t
    return Ti


def transform(T: np.ndarray, P: np.ndarray) -> np.ndarray:
    """Apply 4x4 transform to (N,3) points."""
    return P @ T[:3, :3].T + T[:3, 3]


def project(K: np.ndarray, T_cw: np.ndarray, P_w: np.ndarray):
    """Project world points. Returns (uv (N,2), depth (N,))."""
    P_c = transform(T_cw, P_w)
    z = P_c[:, 2]
    with np.errstate(divide="ignore", invalid="ignore"):
        uv = (P_c[:, :2] / z[:, None]) * np.array([K[0, 0], K[1, 1]]) + np.array([K[0, 2], K[1, 2]])
    return uv, z


def backproject(K: np.ndarray, uv: np.ndarray, depth: np.ndarray) -> np.ndarray:
    """Pixels + depth -> camera-frame 3D points (N,3)."""
    x = (uv[:, 0] - K[0, 2]) / K[0, 0]
    y = (uv[:, 1] - K[1, 2]) / K[1, 1]
    return np.stack([x * depth, y * depth, depth], axis=1)


def umeyama(src: np.ndarray, dst: np.ndarray, with_scale: bool = True):
    """Least-squares similarity transform dst ~= s R src + t (Umeyama 1991).

    Derivation (see docs/design.md): centre both sets, SVD of the
    cross-covariance gives R, the variance ratio gives s, and t aligns the
    centroids.
    """
    assert src.shape == dst.shape and src.shape[1] == 3
    mu_s, mu_d = src.mean(0), dst.mean(0)
    xs, xd = src - mu_s, dst - mu_d
    cov = xd.T @ xs / len(src)
    U, D, Vt = np.linalg.svd(cov)
    S = np.eye(3)
    if np.linalg.det(U) * np.linalg.det(Vt) < 0:
        S[2, 2] = -1  # avoid reflection
    R = U @ S @ Vt
    var_s = (xs ** 2).sum() / len(src)
    s = (np.trace(np.diag(D) @ S) / var_s) if with_scale else 1.0
    t = mu_d - s * R @ mu_s
    return s, R, t
