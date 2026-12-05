"""Pose graph: a drifting chain closed by one loop edge is pulled back onto the truth."""
import numpy as np
from scipy.spatial.transform import Rotation as Rot

from kfslam.backend import pose_graph
from kfslam.geometry import inv_T


def T(rv, t):
    M = np.eye(4)
    M[:3, :3] = Rot.from_rotvec(rv).as_matrix()
    M[:3, 3] = t
    return M


def test_loop_edge_removes_drift():
    n = 20
    step = T([0, 2 * np.pi / n, 0], [0.1, 0, 0])            # walk a circle
    gt = [np.eye(4)]
    for _ in range(n):
        gt.append(gt[-1] @ step)
    drift = T([0, 0.01, 0], [0.005, 0, 0])                   # per-step odometry error
    est = [np.eye(4)]
    for _ in range(n):
        est.append(est[-1] @ step @ drift)
    edges = [(k, k + 1, inv_T(est[k]) @ est[k + 1], 1.0) for k in range(n)]
    edges.append((0, n, inv_T(gt[0]) @ gt[n], 1.0))          # loop: last pose == first pose
    out = pose_graph(dict(enumerate(est)), edges, fixed={0})
    err_before = np.linalg.norm(est[n][:3, 3] - gt[n][:3, 3])
    err_after = np.linalg.norm(out[n][:3, 3] - gt[n][:3, 3])
    assert err_after < 0.05 * err_before
    mid = n // 2
    assert np.linalg.norm(out[mid][:3, 3] - gt[mid][:3, 3]) < np.linalg.norm(est[mid][:3, 3] - gt[mid][:3, 3])


def test_sim3_loop_fixes_scale_drift():
    from kfslam.backend import sim3, sim3_split
    n = 20
    step = T([0, 2 * np.pi / n, 0], [0.1, 0, 0])
    gt = [np.eye(4)]
    for _ in range(n):
        gt.append(gt[-1] @ step)
    # odometry that shrinks 2% per step (monocular scale drift)
    est = [np.eye(4)]
    for k in range(n):
        st = step.copy()
        st[:3, 3] *= 0.98 ** k
        est.append(est[-1] @ st)
    edges = [(k, k + 1, inv_T(est[k]) @ est[k + 1], 1.0) for k in range(n)]
    k_loop = 1 / 0.98 ** (n - 1)                     # old-map scale / local scale at the end
    edges.append((0, n, sim3(k_loop, gt[n]), 1.0))
    se3 = pose_graph(dict(enumerate(est)), edges[:-1] + [(0, n, gt[n], 1.0)], fixed={0})
    s3 = pose_graph(dict(enumerate(est)), edges, fixed={0}, sim3_mode=True, sigma_s=0.02)
    mid = n // 2
    e_se3 = np.linalg.norm(se3[mid][:3, 3] - gt[mid][:3, 3])
    e_s3 = np.linalg.norm(sim3_split(s3[mid])[2] - gt[mid][:3, 3])
    assert e_s3 < e_se3
