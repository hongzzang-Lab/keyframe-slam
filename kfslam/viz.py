"""Optional Rerun visualisation (pip install rerun-sdk). No-op if rerun is missing."""
from __future__ import annotations

import numpy as np


class Viewer:
    def __init__(self, enabled: bool = True, app: str = "mini-kfslam", spawn: bool = True):
        self.rr = None
        if not enabled:
            return
        try:
            import rerun as rr  # type: ignore
        except ImportError:
            print("[viz] rerun-sdk not installed -> visualisation disabled")
            return
        self.rr = rr
        rr.init(app, spawn=spawn)
        rr.log("world", rr.ViewCoordinates.RIGHT_HAND_Y_DOWN, static=True)

    def _time(self, i):
        rr = self.rr
        try:
            rr.set_time("frame", sequence=i)          # rerun >= 0.23
        except (AttributeError, TypeError):
            rr.set_time_sequence("frame", i)          # older rerun

    def log(self, frame, tracker, info):
        if self.rr is None:
            return
        rr = self.rr
        self._time(frame.idx)
        if tracker.trajectory:
            T = tracker.trajectory[-1][1]
            rr.log("world/camera", rr.Transform3D(translation=T[:3, 3], mat3x3=T[:3, :3]))
            K = tracker.K
            rr.log("world/camera/image", rr.Pinhole(image_from_camera=K,
                                                     width=tracker.intr.width, height=tracker.intr.height))
            if frame.image is not None:
                rr.log("world/camera/image", rr.Image(frame.image[:, :, ::-1]))
            path = np.array([t[:3, 3] for _, t in tracker.trajectory])
            rr.log("world/trajectory", rr.LineStrips3D([path], colors=[[0, 120, 255]]))
        if info.get("kf"):
            n = tracker.map.n_points
            rr.log("world/map_points", rr.Points3D(tracker.map.xyz[:n], radii=0.005, colors=[[200, 200, 200]]))
            kf_pos = np.array([kf.T_wc[:3, 3] for kf in tracker.map.keyframes.values()])
            rr.log("world/keyframes", rr.Points3D(kf_pos, radii=0.02, colors=[[255, 120, 0]]))
        rr.log("stats/inliers", rr.Scalars(info.get("n_inliers", 0)) if hasattr(rr, "Scalars")
               else rr.Scalar(info.get("n_inliers", 0)))
