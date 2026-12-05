"""End-to-end on the synthetic room (no images, no GPU)."""
from kfslam.datasets.synthetic import SyntheticRoom
from kfslam.depth.backends import SyntheticDepth
from kfslam.evaluation import ate
from kfslam.features.backends import SyntheticExtractor
from kfslam.tracker import Config, Tracker


def run(laps=1.0, **cfg):
    ds = SyntheticRoom(n_frames=int(200 * laps), laps=laps)
    tr = Tracker(ds.intr, SyntheticExtractor(ds.desc_dim), SyntheticDepth(), Config(**cfg))
    for f in ds:
        tr.step(f)
    return tr, ate(tr.trajectory, ds.gt_trajectory())


def test_tracks_whole_loop_with_unknown_depth_scale():
    tr, e = run()
    assert len(tr.stats.lost) == 0
    assert 3 < len(tr.map.keyframes) < 60
    assert e["rmse"] < 0.15  # metres, 4 m room


def test_spatial_query_reuses_map_on_revisit():
    t_only, _ = run(laps=2.0, use_spatial=False)
    both, _ = run(laps=2.0, use_spatial=True)
    # second lap: with spatial query old map points are found again -> fewer new keyframes
    assert len(both.map.keyframes) < 0.8 * len(t_only.map.keyframes)
