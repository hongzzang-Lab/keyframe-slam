# Implementation choices

[Pipeline](pipeline.svg) · [Detailed design in Korean](design.md) · [Measurements](../results)

The first keyframe initializes a 3D map. For subsequent images, the [tracker](../kfslam/tracker.py) retrieves descriptors and estimates the camera pose from 2D–3D correspondences.

| Stage | Implementation |
|---|---|
| [Map query](../kfslam/query.py) | Combine points referenced by recent frames with points in visible spatial cells. The ablations also test each source alone. |
| [Pose](../kfslam/pose.py) | P3P with RANSAC for calibrated tracking. The uncalibrated variant searches over focal length and freezes a median estimate. Backprojection couples the map to the initial intrinsics. |
| [Keyframes](../kfslam/keyframe.py) | Check inlier count, image coverage and changes in covisibility. |
| [Mapping](../kfslam/tracker.py) | Filter depth, align scale against existing points and insert observations. GT depth isolates tracking behavior. |
| Recovery | Search the full map when local tracking fails. |
| [Optional backend](../kfslam/backend.py) | A simplified SciPy pose graph supports loop correction. The front-end experiments leave this disabled. |

The implementation runs sequentially. Timing includes keyframe work. Cached ablation timings cannot estimate live throughput.
