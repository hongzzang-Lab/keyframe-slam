"""M5 (simplified): keyframe pose-graph optimisation for loop closure.

SLAM-MER (Sec. 3.2 / 3.7) keeps a full factor graph in iSAM2 (keyframe poses +
map points, projection factors) and adds loop-closure factors found with a VPR
model. This is the smallest version of that idea that still fixes drift:

  * nodes  : keyframe poses T_wc (SE(3))
  * edges  : consecutive keyframes, measured by the tracker (odometry), and one
             loop edge anchor -> current from re-localising against old map points
  * solve  : nonlinear least squares (scipy), keyframes up to the anchor fixed

Residual of an edge (i, j, Z): log(Z^-1 T_i^-1 T_j) = [rotation vector, translation],
divided by sigma_r / sigma_t. With one loop edge on a chain, the optimum spreads
the loop error along the chain, weighted by these sigmas.
"""
from __future__ import annotations

import numpy as np
from scipy.optimize import least_squares
from scipy.sparse import lil_matrix
from scipy.spatial.transform import Rotation as Rot

from .geometry import inv_T


def _to_vec(T):
    return np.concatenate([Rot.from_matrix(T[:3, :3]).as_rotvec(), T[:3, 3]])


def _to_T(v):
    T = np.eye(4)
    T[:3, :3] = Rot.from_rotvec(v[:3]).as_matrix()
    T[:3, 3] = v[3:]
    return T


def sim3(s, T):
    """4x4 similarity [sR t; 0 1] from a scale and an SE(3) pose."""
    S = T.copy()
    S[:3, :3] = s * T[:3, :3]
    return S


def sim3_split(S):
    """-> (s, R, t)."""
    s = float(np.cbrt(np.linalg.det(S[:3, :3])))
    return s, S[:3, :3] / s, S[:3, 3].copy()


def sim3_inv(S):
    s, R, t = sim3_split(S)
    Si = np.eye(4)
    Si[:3, :3] = R.T / s
    Si[:3, 3] = -R.T @ t / s
    return Si


def _to_vec7(S):
    s, R, t = sim3_split(S)
    return np.concatenate([Rot.from_matrix(R).as_rotvec(), t, [np.log(s)]])


def _to_S(v):
    S = np.eye(4)
    S[:3, :3] = np.exp(v[6]) * Rot.from_rotvec(v[:3]).as_matrix()
    S[:3, 3] = v[3:6]
    return S


def pose_graph(poses: dict, edges: list, fixed: set, sigma_r: float = 0.01, sigma_t: float = 0.01,
               max_nfev: int = 50, sim3_mode: bool = False, sigma_s: float = 0.02) -> dict:
    """poses: {node: T_wc} (SE(3), or Sim(3) 4x4 if sim3_mode); edges: [(i, j, Z_ij, weight)]
    with Z_ij ~ T_i^-1 T_j; fixed: nodes kept constant. Returns {node: optimised pose}.

    sim3_mode: every node also gets a scale (7 DoF); the residual has a log-scale term
    divided by sigma_s. Used for loop closure because monocular maps drift in scale too."""
    d = 7 if sim3_mode else 6
    to_vec, to_M, inv = (_to_vec7, _to_S, sim3_inv) if sim3_mode else (_to_vec, _to_T, inv_T)
    free = [n for n in poses if n not in fixed]
    col = {n: k for k, n in enumerate(free)}
    x0 = np.concatenate([to_vec(poses[n]) for n in free]) if free else np.zeros(0)
    Zinv = [inv(Z) for _, _, Z, _ in edges]
    scale = np.array([1 / sigma_r] * 3 + [1 / sigma_t] * 3 + ([1 / sigma_s] if sim3_mode else []))

    def get(x, n):
        return to_M(x[d * col[n]:d * col[n] + d]) if n in col else poses[n]

    def resid(x):
        out = np.empty(d * len(edges))
        for e, (i, j, _, w) in enumerate(edges):
            E = Zinv[e] @ inv(get(x, i)) @ get(x, j)
            out[d * e:d * e + d] = w * scale * to_vec(E)
        return out

    if not free:
        return dict(poses)
    S = lil_matrix((d * len(edges), d * len(free)), dtype=int)
    for e, (i, j, _, _) in enumerate(edges):
        for n in (i, j):
            if n in col:
                S[d * e:d * e + d, d * col[n]:d * col[n] + d] = 1
    sol = least_squares(resid, x0, jac_sparsity=S, method="trf", x_scale="jac", max_nfev=max_nfev)
    out = dict(poses)
    for n in free:
        out[n] = get(sol.x, n)
    return out
