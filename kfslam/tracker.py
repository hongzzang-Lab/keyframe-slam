"""Main loop: every frame -> pose; some frames -> keyframe + new map points.

Per frame (cheap path, no depth network):
  features -> candidates (temporal U spatial) -> mutual-NN matching
  -> P3P-RANSAC pose -> keyframe decision
Keyframe only (expensive path):
  depth network at keypoints -> scale fit to existing map -> new map points
"""
from __future__ import annotations

import logging
import time
from dataclasses import dataclass, field

import numpy as np

from scipy.spatial import cKDTree

from .geometry import Intrinsics, backproject, inv_T, project, transform
from .keyframe import decide
from .map import Keyframe, Map
from .matching import mutual_nn
from .backend import pose_graph, sim3, sim3_inv, sim3_split
from .pose import FocalEstimator, solve_pnp
from .query import TemporalBuffer, spatial_query

log = logging.getLogger("kfslam")


@dataclass
class Config:
    buffer_size: int = 100          # B (paper final: 100)
    use_temporal: bool = True
    use_spatial: bool = True
    cell_size: float = 0.32         # paper final: 32 cm
    max_cells: int = 200            # paper Supp. B
    max_depth: float = 8.0
    min_sim: float = 0.7            # descriptor cosine similarity for a match
    reproj_px: float = 3.0
    ransac_iters: int = 200
    min_inliers_valid: int = 40     # paper Supp. B
    min_ratio_valid: float = 0.2    # paper Supp. B
    kf_min_inliers: int = 100       # paper Supp. B
    kf_min_spread: float = 0.35     # paper Supp. B
    kf_max_kl: float = 1.0          # paper Supp. B
    min_depth_conf: float = 0.5
    min_scale_pts: int = 15
    fuse: bool = True               # link new keypoints to existing map points instead of duplicating
    fuse_px: float = 4.0            # search radius around the projected map point
    fuse_min_sim: float = 0.5       # descriptor similarity needed to fuse
    fuse_depth_rel: float = 0.15    # |z_map - z_pred| / z_pred must be below this
    calibrated: bool = True
    focal_frames: int = 30
    focal_init: float = 0.0         # uncalibrated: initial focal guess (0 = max(width, height))
    scale_mode: str = "median"      # median | fixed (trust metric depth, s=1) | damp | clamp | global
    scale_damp: float = 0.5         # damp: s = s_med ** scale_damp
    scale_clamp: float = 1.2        # clamp: s in [1/scale_clamp, scale_clamp]
    recover_pair: bool = False      # when lost: MASt3R pair (last tracked frame, current) -> relative pose
    recover_min_inliers: int = 100  # PnP inliers (on the MASt3R pointmap grid) needed to accept it
    loop_closure: bool = False      # re-localise against old map points + keyframe pose graph (backend.py)
    lc_every: int = 10              # try every N frames
    lc_min_gap: int = 150           # "old" = created by keyframes at least this many frames ago
    lc_min_inliers: int = 60
    lc_min_ratio: float = 0.3
    lc_min_t: float = 0.05          # skip corrections smaller than this (map units) ...
    lc_min_deg: float = 2.0         # ... and this rotation
    lc_max_t: float = 2.0           # reject absurd ones
    lc_sigma_r: float = 0.01        # pose-graph edge sigmas (rad, map units)
    lc_sigma_t: float = 0.01
    lc_sim3: bool = False           # also correct scale drift (Sim(3) pose graph)
    lc_sigma_s: float = 0.02        # log-scale sigma of an odometry edge
    init_min_points: int = 0        # init keyframe needs >= this many valid depth points (0 = off)
    reinit_lost: int = 0            # re-initialise after this many consecutive lost frames while
                                    # the map is still only the init keyframe (0 = off)


@dataclass
class Stats:
    timings: dict = field(default_factory=lambda: {"track": [], "keyframe": []})
    kf_reasons: list = field(default_factory=list)
    lost: list = field(default_factory=list)
    n_fused: int = 0
    raw_scales: list = field(default_factory=list)


class Tracker:
    def __init__(self, intr: Intrinsics, extractor, depth, cfg: Config | None = None):
        self.cfg = cfg or Config()
        self.intr = intr
        self.extract = extractor
        self.depth = depth
        self.map = Map(desc_dim=extractor.desc_dim, cell_size=self.cfg.cell_size)
        self.buffer = TemporalBuffer(self.cfg.buffer_size)
        self.focal = None if self.cfg.calibrated else FocalEstimator(intr, focal_frames=self.cfg.focal_frames,
                                                                     f_init=self.cfg.focal_init or None)
        self.last_T_wc: np.ndarray | None = None
        self.prev_hist: dict | None = None
        self.trajectory: list[tuple[float, np.ndarray]] = []   # every tracked frame
        self.stats = Stats()
        self._kf_id = 0
        self._last_good = None   # (frame, uv, desc, T_wc, kp_pid) of the last tracked non-keyframe
        self._lost_streak = 0
        self._last_ok = None     # (frame, T_wc) of the last frame with a pose
        self._map_scale = 1.0    # latest raw scale fit: map depth / predicted depth
        self._pt_kf = []         # keyframe id that created each map point
        self._traj_kf = []       # reference keyframe id of each trajectory entry (moves with it)
        self._last_lc = -10 ** 9
        self.stats.loops = []

    # ----------------------------------------------------------------- helpers
    @property
    def K(self) -> np.ndarray:
        return self.focal.current.K if self.focal else self.intr.K

    def _candidates(self) -> np.ndarray:
        t0 = time.perf_counter()
        qt, qs = set(), set()
        if self.cfg.use_temporal:
            qt = self.buffer.query(self.map)
        if self.cfg.use_spatial and self.last_T_wc is not None:
            qs = spatial_query(self.map, self.last_T_wc, self.K, self.intr.width, self.intr.height,
                               self.cfg.max_cells, self.cfg.max_depth)
        ids = qt | qs
        self._qstat = {"n_qt": len(qt), "n_qs": len(qs), "n_qboth": len(qt & qs),
                       "ms_query": round(1000 * (time.perf_counter() - t0), 2)}
        return np.fromiter(ids, dtype=int) if ids else np.zeros(0, int)

    def _age_stats(self, pids, frame_idx) -> dict:
        """How old are the map points a frame was localised with? (frames since the
        keyframe that created them). Shows whether old parts of the map are re-used."""
        if len(pids) == 0 or not self._pt_kf:
            return {}
        kf_frame = np.full(self._kf_id, -1)
        for k, kf in self.map.keyframes.items():
            kf_frame[k] = kf.frame_idx
        age = frame_idx - kf_frame[np.asarray(self._pt_kf)[pids]]
        return {"age_med": int(np.median(age)), "old100": round(float((age > 100).mean()), 3),
                "old300": round(float((age > 300).mean()), 3)}

    def _try_loop(self, frame, uv, desc, T_wc, inl_kp, inl_pid):
        """Loop closure. Re-localise the current frame against map points created by
        keyframes at least ``lc_min_gap`` frames ago. If that pose disagrees with the
        tracked one, the current frame becomes a keyframe, a loop edge (anchor keyframe ->
        current) is added to the keyframe chain and the pose graph is optimised
        (backend.pose_graph). Keyframes, their map points and every trajectory entry then
        move with the correction of their (reference) keyframe."""
        from scipy.spatial.transform import Rotation as Rot

        n = self.map.n_points
        if n == 0 or self._kf_id < 3:
            return None
        kf_frame = np.full(self._kf_id, np.inf)
        for k, kf in self.map.keyframes.items():
            kf_frame[k] = kf.frame_idx
        pkf = np.asarray(self._pt_kf[:n])
        old = np.where(kf_frame[pkf] < frame.idx - self.cfg.lc_min_gap)[0]
        if len(old) < self.cfg.lc_min_inliers:
            return None
        qi, di = mutual_nn(desc, self.map.desc[old], self.cfg.min_sim)
        if len(qi) < self.cfg.lc_min_inliers:
            return None
        r = solve_pnp(self.map.xyz[old[di]], uv[qi], self.K, reproj_px=self.cfg.reproj_px,
                      iters=self.cfg.ransac_iters, min_inliers=self.cfg.lc_min_inliers,
                      min_ratio=self.cfg.lc_min_ratio)
        if not r.ok:
            return None
        D = inv_T(T_wc) @ r.T_wc
        dt = float(np.linalg.norm(r.T_wc[:3, 3] - T_wc[:3, 3]))
        deg = float(np.degrees(Rot.from_matrix(D[:3, :3]).magnitude()))
        if (dt < self.cfg.lc_min_t and deg < self.cfg.lc_min_deg) or dt > self.cfg.lc_max_t:
            return None
        anchor = int(np.bincount(pkf[old[di[r.inliers]]]).argmax())
        if anchor not in self.map.keyframes:
            return None

        kp_pid = -np.ones(len(uv), int)
        kp_pid[inl_kp] = inl_pid
        kf, _ = self._make_keyframe(frame, uv, desc, T_wc, kp_pid)
        ids = sorted(k for k in self.map.keyframes if k >= anchor)
        poses = {k: self.map.keyframes[k].T_wc for k in ids}
        edges = [(a, b, inv_T(poses[a]) @ poses[b], 1.0) for a, b in zip(ids[:-1], ids[1:])]
        k_loop = 1.0
        if self.cfg.lc_sim3:
            # loop scale = old-map depth / local-map depth of the current keypoints, both
            # measured against the same predicted depth of this keyframe
            z, good = self._kf_depth
            inl_q = qi[r.inliers]
            P_old = transform(inv_T(r.T_wc), self.map.xyz[old[di[r.inliers]]])
            ok = good[inl_q] & (P_old[:, 2] > 0)
            P_loc = transform(inv_T(T_wc), self.map.xyz[inl_pid])
            ok2 = good[inl_kp] & (P_loc[:, 2] > 0)
            if ok.sum() >= 10 and ok2.sum() >= 10:
                k_loop = float(np.median(P_old[ok, 2] / z[inl_q][ok]) / np.median(P_loc[ok2, 2] / z[inl_kp][ok2]))
                k_loop = float(np.clip(k_loop, 0.5, 2.0))
            edges = [(a, b, Z, w) for a, b, Z, w in edges]          # odometry: scale 1
            edges.append((anchor, kf.id, inv_T(poses[anchor]) @ sim3(k_loop, r.T_wc), 1.0))
            new = pose_graph(poses, edges, fixed={anchor}, sigma_r=self.cfg.lc_sigma_r,
                             sigma_t=self.cfg.lc_sigma_t, sim3_mode=True, sigma_s=self.cfg.lc_sigma_s)
            delta = {k: new[k] @ inv_T(poses[k]) for k in ids}      # Sim(3) correction per keyframe
            for k in ids:
                _, R, t = sim3_split(new[k])
                T = np.eye(4)
                T[:3, :3], T[:3, 3] = R, t
                new[k] = T
        else:
            edges.append((anchor, kf.id, inv_T(poses[anchor]) @ r.T_wc, 1.0))
            new = pose_graph(poses, edges, fixed={anchor}, sigma_r=self.cfg.lc_sigma_r, sigma_t=self.cfg.lc_sigma_t)
            delta = {k: new[k] @ inv_T(poses[k]) for k in ids}

        for k in ids:
            self.map.keyframes[k].T_wc = new[k]
        pkf = np.asarray(self._pt_kf)
        order = np.argsort(pkf, kind="stable")
        bounds = np.searchsorted(pkf[order], [ids[0], ids[-1] + 1])
        sel_all = order[bounds[0]:bounds[1]]
        for k in ids:
            sel = sel_all[pkf[sel_all] == k]
            if len(sel):
                self.map.xyz[sel] = transform(delta[k], self.map.xyz[sel])
        for i, ref in enumerate(self._traj_kf):
            if ref in delta:
                t, T = self.trajectory[i]
                M = delta[ref] @ T
                sc, R, tt = sim3_split(M)
                T2 = np.eye(4)
                T2[:3, :3], T2[:3, 3] = R, tt
                self.trajectory[i] = (t, T2)
        self.map.rebuild_cells()

        T_new = new[kf.id]
        self.buffer.push(kf.id)
        self.prev_hist, self._last_good = None, None
        self.last_T_wc = T_new
        self._last_ok = (frame, T_new)
        self.trajectory.append((frame.timestamp, T_new))
        self._traj_kf.append(kf.id)
        self.stats.kf_reasons.append((frame.idx, "loop"))
        self.stats.loops.append((frame.idx, anchor, round(dt, 3), round(deg, 1), r.n_inliers, len(ids),
                                 round(k_loop, 3)))
        log.info("frame %d: loop to keyframe %d (%.3f, %.1f deg, %d inliers, %d keyframes optimised)",
                 frame.idx, anchor, dt, deg, r.n_inliers, len(ids))
        return {"kf": True, "reason": "loop", "loop_anchor": anchor, "loop_t": round(dt, 3),
                "loop_deg": round(deg, 1), "n_inliers": r.n_inliers}

    def _pose(self, P_w, uv):
        kw = dict(reproj_px=self.cfg.reproj_px, iters=self.cfg.ransac_iters,
                  min_inliers=self.cfg.min_inliers_valid, min_ratio=self.cfg.min_ratio_valid)
        return self.focal.solve(P_w, uv, **kw) if self.focal else solve_pnp(P_w, uv, self.K, **kw)

    def _track_against(self, cand, uv, desc):
        t0 = time.perf_counter()
        qi, di = mutual_nn(desc, self.map.desc[cand], self.cfg.min_sim)
        t1 = time.perf_counter()
        pids = cand[di]
        res = self._pose(self.map.xyz[pids], uv[qi])
        self._tstat = {"ms_match": round(1000 * (t1 - t0), 2), "ms_pnp": round(1000 * (time.perf_counter() - t1), 2)}
        return res, qi, pids

    # ---------------------------------------------------------------- keyframe
    def _make_keyframe(self, frame, uv, desc, T_wc, kp_pid, s_override=None):
        """kp_pid[i] = map point already matched (inlier) to keypoint i, else -1."""
        t0 = time.perf_counter()
        z, conf = self.depth(frame, uv)
        good = (z > 0) & (conf >= self.cfg.min_depth_conf)
        self._kf_depth = (z, good)
        P_c = backproject(self.K, uv, np.where(good, z, 1.0))

        # scale fit: predicted depth vs depth of already-mapped points seen from T_wc
        s = 1.0
        linked = (kp_pid >= 0) & good
        if s_override is not None:
            s = float(s_override)
        elif self.map.n_points and linked.sum() >= self.cfg.min_scale_pts:
            z_map = transform(inv_T(T_wc), self.map.xyz[kp_pid[linked]])[:, 2]
            s = float(np.median(z_map / z[linked]))
            self.stats.raw_scales.append(s)
            self._map_scale = s
            if self.cfg.scale_mode == "fixed":
                s = 1.0
            elif self.cfg.scale_mode == "damp":
                s = float(s ** self.cfg.scale_damp)
            elif self.cfg.scale_mode == "global":   # one map-wide scale: median of all fits so far
                s = float(np.median(self.stats.raw_scales))
            elif self.cfg.scale_mode == "clamp":
                s = float(np.clip(s, 1 / self.cfg.scale_clamp, self.cfg.scale_clamp))
        elif self.map.n_points:
            log.warning("frame %d: too few links for scale fit (%d), using s=1", frame.idx, linked.sum())

        point_ids = kp_pid.copy()
        n_fused = 0
        if self.cfg.fuse and self.map.n_points:
            n_fused = self._fuse(uv, desc, s * z, good, T_wc, point_ids)

        linked = point_ids >= 0                 # tracked inliers + fused keypoints
        if linked.any():                        # paper: keep the most recent descriptor
            self.map.update_descriptors(point_ids[linked], desc[linked])
        new = good & ~linked
        if new.any():
            P_w = transform(T_wc, s * P_c[new])
            point_ids[new] = self.map.add_points(P_w, desc[new])
            self._pt_kf.extend([self._kf_id] * int(new.sum()))
        self.stats.n_fused += n_fused

        kf = Keyframe(self._kf_id, frame.idx, frame.timestamp, T_wc.copy(), uv.copy(), point_ids)
        self.map.add_keyframe(kf)
        self._kf_id += 1
        self.stats.timings["keyframe"].append(time.perf_counter() - t0)
        self._last_fused = n_fused
        return kf, s

    def _fuse(self, uv, desc, z_pred, good, T_wc, point_ids) -> int:
        """Map-point fusion (not in the SLAM-MER paper text we read; standard in
        ORB-SLAM-style systems). Before creating new points at a keyframe, project
        existing map points into it; an unmatched keypoint that lies within
        ``fuse_px`` of a projected point, at a consistent depth and with a similar
        descriptor, is linked to that point instead of creating a duplicate."""
        n = self.map.n_points
        pr, zr = project(self.K, inv_T(T_wc), self.map.xyz[:n])
        W, H = self.intr.width, self.intr.height
        vis = np.where((zr > 0) & (pr[:, 0] >= 0) & (pr[:, 0] < W) & (pr[:, 1] >= 0) & (pr[:, 1] < H))[0]
        free = np.where(good & (point_ids < 0))[0]
        if len(vis) == 0 or len(free) == 0:
            return 0
        tree = cKDTree(pr[vis])
        used = set(int(p) for p in point_ids[point_ids >= 0])
        dn = desc / (np.linalg.norm(desc, axis=1, keepdims=True) + 1e-8)
        md = self.map.desc[vis]
        md = md / (np.linalg.norm(md, axis=1, keepdims=True) + 1e-8)
        fused = 0
        for i, cands in zip(free, tree.query_ball_point(uv[free], r=self.cfg.fuse_px)):
            if not cands:
                continue
            cands = np.asarray(cands)
            ok = np.abs(zr[vis[cands]] - z_pred[i]) / z_pred[i] < self.cfg.fuse_depth_rel
            if not ok.any():
                continue
            cands = cands[ok]
            sims = md[cands] @ dn[i]
            for j in np.argsort(-sims):
                pid = int(vis[cands[j]])
                if sims[j] < self.cfg.fuse_min_sim:
                    break
                if pid not in used:
                    point_ids[i] = pid
                    used.add(pid)
                    fused += 1
                    break
        return fused

    # -------------------------------------------------------------------- step
    def step(self, frame) -> dict:
        t0 = time.perf_counter()
        uv, desc = self.extract(frame)
        self._ms_feat = round(1000 * (time.perf_counter() - t0), 2)
        info = {"idx": frame.idx, "n_kp": len(uv), "kf": False}

        if (self.cfg.reinit_lost and self._lost_streak >= self.cfg.reinit_lost
                and len(self.map.keyframes) <= 1 and len(self.trajectory) <= 1):
            # the init keyframe was too weak to track from: drop it and start again here
            log.warning("frame %d: re-initialising after %d lost frames", frame.idx, self._lost_streak)
            self.map = Map(desc_dim=self.extract.desc_dim, cell_size=self.cfg.cell_size)
            self.buffer = TemporalBuffer(self.cfg.buffer_size)
            self.trajectory, self.prev_hist, self._last_good = [], None, None
            self._traj_kf, self._pt_kf = [], []
            self._lost_streak = 0
            info["reinit"] = True

        if self.map.n_points == 0:  # initialisation: first frame is a keyframe at the origin
            if self.cfg.init_min_points:
                z, conf = self.depth(frame, uv)
                n_good = int(((z > 0) & (conf >= self.cfg.min_depth_conf)).sum())
                if n_good < self.cfg.init_min_points:
                    self.stats.lost.append(frame.idx)
                    info.update(lost=True, init_skip=True, n_good_depth=n_good)
                    return info
            T = np.eye(4)
            kf, _ = self._make_keyframe(frame, uv, desc, T, -np.ones(len(uv), int))
            self.buffer.push(kf.id)
            self.last_T_wc = T
            self._last_ok = (frame, T)
            self.trajectory.append((frame.timestamp, T))
            self._traj_kf.append(self._kf_id - 1)
            self.stats.kf_reasons.append((frame.idx, "init"))
            info.update(kf=True, reason="init", n_inliers=len(uv))
            return info

        cand = self._candidates()
        res, qi, pids = self._track_against(cand, uv, desc)
        if not res.ok and self._last_good is not None:
            # Tracking dropped suddenly (e.g. turning a corner) before a keyframe was
            # triggered: promote the last well-tracked frame to a keyframe so the map
            # grows towards the new view, then retry.
            lf, luv, ldesc, lT, lpid = self._last_good
            kf, _ = self._make_keyframe(lf, luv, ldesc, lT, lpid)
            self.buffer.push(kf.id)
            self.stats.kf_reasons.append((lf.idx, "late_promote"))
            self._last_good = None
            cand = self._candidates()
            res, qi, pids = self._track_against(cand, uv, desc)
            info["promoted"] = lf.idx
        if not res.ok:  # crude relocalisation: match against the whole map
            res, qi, pids = self._track_against(np.arange(self.map.n_points), uv, desc)
            info["reloc"] = True
        if not res.ok and self.cfg.recover_pair and self._last_ok is not None \
                and hasattr(self.depth, "relative_pose"):
            fa, Ta = self._last_ok
            T_ab, n = self.depth.relative_pose(fa, frame, self.K, min_inliers=self.cfg.recover_min_inliers)
            info["pair_inliers"] = n
            if T_ab is not None:
                T_ab[:3, 3] *= self._map_scale          # MASt3R metric -> map scale
                T_wc = Ta @ T_ab
                kf, s = self._make_keyframe(frame, uv, desc, T_wc, -np.ones(len(uv), int), s_override=self._map_scale)
                self.buffer.push(kf.id)
                self.stats.kf_reasons.append((frame.idx, "pair_recover"))
                self.prev_hist, self._last_good = None, None
                self.last_T_wc = T_wc
                self._last_ok = (frame, T_wc)
                self._lost_streak = 0
                self.trajectory.append((frame.timestamp, T_wc))
                self._traj_kf.append(self._kf_id - 1)
                info.update(kf=True, reason="pair_recover", scale=s, n_inliers=0)
                return info
        if not res.ok:
            self.stats.lost.append(frame.idx)
            self._lost_streak += 1
            info.update(lost=True, n_inliers=res.n_inliers, n_match=res.n_matches)
            return info
        self._lost_streak = 0

        T_wc = res.T_wc
        inl_kp, inl_pid = qi[res.inliers], pids[res.inliers]
        if self.cfg.loop_closure and frame.idx - self._last_lc >= self.cfg.lc_every:
            self._last_lc = frame.idx
            out = self._try_loop(frame, uv, desc, T_wc, inl_kp, inl_pid)
            if out is not None:
                info.update(out)
                return info
        hist = self.map.covis_histogram(inl_pid)
        dec = decide(uv, uv[inl_kp], hist, self.prev_hist,
                     self.cfg.kf_min_inliers, self.cfg.kf_min_spread, self.cfg.kf_max_kl)
        self.stats.timings["track"].append(time.perf_counter() - t0)

        ref = self.map.best_keyframe(inl_pid)
        if dec.is_kf:
            kp_pid = -np.ones(len(uv), int)
            kp_pid[inl_kp] = inl_pid
            kf, s = self._make_keyframe(frame, uv, desc, T_wc, kp_pid)
            ref = kf.id
            self.stats.kf_reasons.append((frame.idx, dec.reason))
            info["scale"] = s
            if self.stats.raw_scales:
                info["scale_raw"] = round(self.stats.raw_scales[-1], 4)
            info["fused"] = getattr(self, "_last_fused", 0)
            hist = self.map.covis_histogram(kf.point_ids[kf.point_ids >= 0])
            self._last_good = None
        else:
            kp_pid = -np.ones(len(uv), int)
            kp_pid[inl_kp] = inl_pid
            self._last_good = (frame, uv, desc, T_wc, kp_pid)

        self.buffer.push(ref)
        self.prev_hist = hist
        self.last_T_wc = T_wc
        self._last_ok = (frame, T_wc)
        self.trajectory.append((frame.timestamp, T_wc))
        self._traj_kf.append(self._kf_id - 1)
        info.update(kf=dec.is_kf, reason=dec.reason, n_inliers=dec.n_inliers, n_match=res.n_matches,
                    spread=round(dec.spread, 3), kl=round(dec.kl, 3), n_cand=len(cand))
        info.update(getattr(self, "_qstat", {}))
        info.update(getattr(self, "_tstat", {}))
        info.update(self._age_stats(inl_pid, frame.idx))
        info["ms_feat"] = self._ms_feat
        info["ms_frame"] = round(1000 * (time.perf_counter() - t0), 2)
        if dec.is_kf:
            info["ms_kf"] = round(1000 * self.stats.timings["keyframe"][-1], 2)
        if self.focal:
            info["focal"] = round(self.focal.current.fx, 1)
        return info

    # ----------------------------------------------------------------- outputs
    def keyframe_trajectory(self):
        return [(kf.timestamp, kf.T_wc) for kf in sorted(self.map.keyframes.values(), key=lambda k: k.id)]
