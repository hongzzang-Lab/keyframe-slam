import numpy as np
from scipy.spatial.transform import Rotation

from kfslam.geometry import Intrinsics, backproject, inv_T, project, transform, umeyama
from kfslam.keyframe import decide, hull_area, kl_divergence
from kfslam.pose import solve_pnp


def rand_T(rng):
    T = np.eye(4)
    T[:3, :3] = Rotation.random(random_state=1).as_matrix()
    T[:3, 3] = rng.normal(size=3)
    return T


def test_umeyama_recovers_similarity():
    rng = np.random.default_rng(0)
    P = rng.normal(size=(50, 3))
    R = Rotation.random(random_state=2).as_matrix()
    s, t = 2.5, np.array([1.0, -2.0, 0.5])
    Q = s * P @ R.T + t
    s2, R2, t2 = umeyama(P, Q)
    assert abs(s2 - s) < 1e-9 and np.allclose(R2, R) and np.allclose(t2, t)


def test_project_backproject_roundtrip():
    K = Intrinsics.tum_default().K
    uv = np.array([[100.0, 50.0], [320.0, 240.0]])
    z = np.array([1.5, 3.0])
    P = backproject(K, uv, z)
    uv2, z2 = project(K, np.eye(4), P)
    assert np.allclose(uv, uv2) and np.allclose(z, z2)


def test_pnp_with_outliers():
    rng = np.random.default_rng(0)
    intr = Intrinsics.tum_default()
    T_wc = np.eye(4)
    T_wc[:3, 3] = [0.2, -0.1, 0.3]
    P_c = np.c_[rng.uniform(-1, 1, (300, 2)), rng.uniform(2, 5, 300)]
    P_w = transform(T_wc, P_c)
    uv, _ = project(intr.K, inv_T(T_wc), P_w)
    uv += rng.normal(scale=0.5, size=uv.shape)
    uv[:90] = rng.uniform(0, 640, (90, 2))          # 30% outliers
    res = solve_pnp(P_w, uv, intr.K)
    assert res.ok and res.n_inliers > 180
    assert np.linalg.norm(res.T_wc[:3, 3] - T_wc[:3, 3]) < 0.02


def test_keyframe_rules():
    rng = np.random.default_rng(0)
    full = rng.uniform(0, [640, 480], (500, 2))
    assert decide(full, full[:50], {}, None).reason == "few_inliers"
    corner = rng.uniform(0, [100, 100], (300, 2))
    assert decide(np.r_[full, corner], corner, {}, None).reason == "low_spread"
    assert decide(full, full[:300], {0: 100}, {1: 100}).reason == "covis_change"
    assert not decide(full, full[:300], {0: 100}, {0: 90}).is_kf
    assert hull_area(np.array([[0, 0], [10, 0], [0, 10.0]])) == 50
    assert kl_divergence({0: 1}, {0: 1}) < 1e-9
