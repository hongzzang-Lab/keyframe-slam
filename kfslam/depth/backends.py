"""Depth at keyframes: (frame, keypoints uv) -> (depth (N,), confidence (N,)).

* gt     : dataset depth image (Habitat render / TUM Kinect). Upper bound that
           isolates tracking/mapping errors from depth-prediction errors.
* mast3r : MASt3R pointmap z-values (pretrained, inference only). The image is
           fed as a pair with itself to obtain a single-view pointmap.
"""
from __future__ import annotations

import numpy as np


def _sample(depth: np.ndarray, uv: np.ndarray) -> np.ndarray:
    h, w = depth.shape[:2]
    u = np.clip(np.round(uv[:, 0]).astype(int), 0, w - 1)
    v = np.clip(np.round(uv[:, 1]).astype(int), 0, h - 1)
    return depth[v, u]


class GTDepth:
    def __call__(self, frame, uv):
        d = _sample(frame.depth, uv).astype(np.float64)
        conf = (d > 0).astype(np.float64)
        return d, conf


class MASt3RDepth:
    """Requires the MASt3R repo on PYTHONPATH (https://github.com/naver/mast3r).

    Weights are CC BY-NC-SA 4.0 (non-commercial) - do not commit them.

    Note: MASt3R confidences are >= 1 (DUSt3R-style), so ``min_conf`` is on that
    scale. The paper's "0.25" threshold is on its own normalisation, which we
    did not verify; tune min_conf on your data.
    """

    def __init__(self, ckpt: str = "naver/MASt3R_ViTLarge_BaseDecoder_512_catmlpdpt_metric",
                 size: int = 512, device: str | None = None):
        import torch
        from mast3r.model import AsymmetricMASt3R  # type: ignore
        from dust3r.inference import inference  # type: ignore

        self.torch, self.inference = torch, inference
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.model = AsymmetricMASt3R.from_pretrained(ckpt).to(self.device).eval()
        self.size = size

    def _prep(self, img_bgr):
        import cv2

        h, w = img_bgr.shape[:2]
        W = self.size
        H = int(round(h * W / w / 16)) * 16
        rgb = cv2.resize(img_bgr[:, :, ::-1], (W, H), interpolation=cv2.INTER_AREA)
        t = self.torch.from_numpy(rgb.copy()).permute(2, 0, 1).float().div(255.0)
        t = (t - 0.5) / 0.5  # same normalisation as dust3r.utils.image.ImgNorm
        views = []
        for i in range(2):
            views.append(dict(img=t[None], true_shape=np.int32([[H, W]]), idx=i, instance=str(i)))
        return views, W / w, H / h

    def dense(self, frame):
        """-> (z map, confidence map) at model resolution, and the (sx, sy) pixel scale."""
        views, sx, sy = self._prep(frame.image)
        with self.torch.no_grad():
            out = self.inference([tuple(views)], self.model, self.device, batch_size=1, verbose=False)
        pts = out["pred1"]["pts3d"][0].cpu().numpy()   # (H,W,3) in view-1 camera frame
        conf = out["pred1"]["conf"][0].cpu().numpy()   # (H,W)
        return pts[..., 2], conf, sx, sy

    def __call__(self, frame, uv):
        z, conf, sx, sy = self.dense(frame)
        uv_s = uv * np.array([sx, sy])
        return _sample(z, uv_s).astype(np.float64), _sample(conf, uv_s).astype(np.float64)


    def relative_pose(self, frame_a, frame_b, K=None, step=8, min_conf=1.5, min_inliers=100):
        """Pose of camera b in camera a's frame (T_ab, 4x4, MASt3R metric scale) or None.

        The pair is run in both orders: (a,b) gives view b's pointmap in camera a's
        frame, (b,a) gives view b's pointmap in its own frame. The two are pixel-aligned,
        so a rigid Umeyama fit between them is T_ab. No intrinsics are involved, which
        avoids the translation error a PnP with our K gets when MASt3R's implied focal
        differs. Needs no feature matches, so it can bridge views the tracker loses."""
        from ..geometry import umeyama

        va, _, _ = self._prep(frame_a.image)
        vb, _, _ = self._prep(frame_b.image)
        A0, B1 = va[0], dict(vb[1])
        B0, A1 = dict(vb[0]), dict(va[1])
        with self.torch.no_grad():
            out = self.inference([(A0, B1), (B0, A1)], self.model, self.device, batch_size=2, verbose=False)
        X_ba = out["pred2"]["pts3d_in_other_view"][0].cpu().numpy()   # b's pixels, cam a frame
        c_ba = out["pred2"]["conf"][0].cpu().numpy()
        X_bb = out["pred1"]["pts3d"][1].cpu().numpy()                 # b's pixels, cam b frame
        c_bb = out["pred1"]["conf"][1].cpu().numpy()
        H, W = c_ba.shape
        vs, us = np.mgrid[step // 2:H:step, step // 2:W:step]
        vs, us = vs.ravel(), us.ravel()
        ok = (np.minimum(c_ba[vs, us], c_bb[vs, us]) >= min_conf) & (X_bb[vs, us, 2] > 0)
        if ok.sum() < min_inliers:
            return None, int(ok.sum())
        P, Q = X_bb[vs[ok], us[ok]].astype(np.float64), X_ba[vs[ok], us[ok]].astype(np.float64)
        keep = np.ones(len(P), bool)
        for _ in range(3):   # trimmed rigid fit
            _, R, t = umeyama(P[keep], Q[keep], False)
            r = np.linalg.norm(P @ R.T + t - Q, axis=1)
            keep = r <= max(2.5 * np.median(r), 1e-3)
        if keep.sum() < min_inliers:
            return None, int(keep.sum())
        T = np.eye(4)
        T[:3, :3], T[:3, 3] = R, t
        return T, int(keep.sum())


class SyntheticDepth:
    """Tests only: true depth times an unknown per-keyframe scale (mimics monocular
    scale ambiguity of a learned depth network) plus relative noise."""

    def __init__(self, scale_range=(0.5, 2.0), rel_noise=0.01, seed=0):
        self.rng = np.random.default_rng(seed)
        self.scale_range = scale_range
        self.rel_noise = rel_noise

    def __call__(self, frame, uv):
        z = frame.extra["depth_at_kp"]
        s = self.rng.uniform(*self.scale_range)
        noise = 1 + self.rel_noise * self.rng.standard_normal(len(z))
        return z * s * noise, np.ones(len(z))


def make_depth(name: str, **kw):
    if name == "gt":
        return GTDepth()
    if name == "mast3r":
        return MASt3RDepth(**kw)
    raise ValueError(f"unknown depth backend: {name}")
