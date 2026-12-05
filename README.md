<h1 align="center">Mini-KFSLAM</h1>

<p align="center">
  <strong>A Python reimplementation of the SLAM-MER front end.</strong><br>
  How often does a monocular SLAM tracker need a new depth map?
</p>

<p align="center">
  Kwangwoon University &nbsp;·&nbsp; Robot Navigation &nbsp;·&nbsp; 2026
</p>

<p align="center">
  <strong><a href="docs/quickstart.md">Run the demo</a> &nbsp;·&nbsp; <a href="results">Explore the results</a> &nbsp;·&nbsp; <a href="docs/method.md">Implementation</a> &nbsp;·&nbsp; <a href="docs/experiments.md">Detailed analysis (한국어)</a></strong>
</p>

<p align="center">
  <a href="docs/quickstart.md"><img alt="Python" src="https://img.shields.io/badge/Python-3.10-238636.svg"></a> <a href="results"><img alt="Dataset" src="https://img.shields.io/badge/TUM_RGB--D-5_sequences-0969da.svg"></a> <a href="results"><img alt="Runs" src="https://img.shields.io/badge/Ablation-840_runs-8250df.svg"></a> <a href="docs/method.md"><img alt="Scope" src="https://img.shields.io/badge/SLAM--MER-Front_end-6e7781.svg"></a>
</p>

---

## Overview

On TUM `fr1_xyz`, Mini-KFSLAM used depth on **9 of 400 frames**. Sequential throughput rose from **1.09 to 7.35 FPS**, while trajectory error stayed near **2 cm**. A smaller map also cut matching time from 142 to 12 ms per frame.

## How it works

This Python reimplementation isolates the front end of [SLAM-MER](https://github.com/slam-mer/slam-mer). Every frame contributes a pose estimate when tracking succeeds. Only selected keyframes add depth to the map.

<p align="center">
  <img src="docs/pipeline.svg" alt="Tracking and keyframe mapping" width="780">
</p>

Ground-truth (GT) depth provides a controlled reference. MASt3R supplies learned depth for the monocular experiments.

## What changed across 840 runs?

Each setting covers five TUM Freiburg 1 sequences and three seeds. The tables contain 390 GT runs and 450 MASt3R runs.

<p align="center">
  <img src="docs/findings.svg" alt="Experimental findings" width="780">
</p>

<p align="center">
  <a href="results/timing">Timing</a> · <a href="results/gt/query/table.md">Query</a> · <a href="results/gt/kfrules/table.md">Rules</a> · <a href="results/mast3r/scale/table.md">Scale</a> · <a href="results/gt/focal/table.md">Focal length</a> · <a href="results/mast3r/conf/table.md">Confidence</a>
</p>

<details><summary>Text version</summary>

- When should depth run? · Keyframe updates improved sequential throughput by **3.85–6.74×** in three separate timing tests. · [Timing](results/timing)
- Can the tracker reuse older points? · Spatial queries recovered older observations without searching a long frame history. · [Query](results/gt/query/table.md)
- Which frames become keyframes? · Low inlier count triggered most insertions. Accuracy differences between rules were small relative to seed variation. · [Rules](results/gt/kfrules/table.md)
- Does scale correction accumulate drift? · Bounding the correction reduced drift with learned depth. · [Scale](results/mast3r/scale/table.md)
- Can the tracker recover focal length? · Estimates stayed close to the initialization used to build the map. · [Focal length](results/gt/focal/table.md)
- Does stricter confidence filtering help? · Raising the threshold from 1 to 6 reduced measured error but increased lost frames from **3.1% to 74.2%**. · [Confidence](results/mast3r/conf/table.md)

</details>

### Spatial queries and matching cost

With GT depth, a 64 cm spatial grid and a 1,000-frame temporal buffer produced similar mean trajectory errors (8.9 and 8.8 cm). The grid roughly halved matching time, from 145 to 74 ms.

<p align="center">
  <img src="docs/figures/gt_query_tradeoff.png" alt="Spatial and temporal queries with GT depth" width="780">
</p>

### What changes with learned depth?

Compare trajectory error alongside tracking loss. A run can look accurate on the frames where the tracker still returns a pose.

<p align="center">
  <img src="docs/figures/all_gt_vs_mast3r.png" alt="Ground-truth and learned depth across experiments" width="780">
</p>

### End-to-end timing

Sequential execution on an RTX 4070 Laptop GPU, 400 frames per sequence. ATE is trajectory RMSE after Sim(3) alignment. Each pair goes from **every frame → keyframes only**.

<p align="center">
  <img src="docs/timing.svg" alt="Sequential timing" width="660">
</p>

<p align="center">
  <a href="results/timing/fr1_xyz.json">xyz</a> · <a href="results/timing/fr1_desk.json">desk</a> · <a href="results/timing/fr1_room.json">room</a>
</p>

<details><summary>Text version</summary>

- [xyz](results/timing/fr1_xyz.json) · FPS 1.09 → 7.35 · Speedup **6.74×** · ATE (cm) 2.18 → 2.06
- [desk](results/timing/fr1_desk.json) · FPS 1.05 → 4.19 · Speedup **4.00×** · ATE (cm) 5.81 → 6.25
- [room](results/timing/fr1_room.json) · FPS 1.08 → 4.16 · Speedup **3.85×** · ATE (cm) 7.70 → 7.73

</details>

## Try it on CPU

```bash
git clone https://github.com/hongzzang-Lab/keyframe-slam.git
cd keyframe-slam
python -m pip install -r requirements.txt
python -m pytest -q
python scripts/make_synthetic_tum.py --out data/synthetic_room --frames 300 --laps 2
python scripts/run.py --seq data/synthetic_room --features orb --depth gt --out out/synthetic
```

For learned depth and the five recommended experiments, follow the [English guide](docs/quickstart.md) or [한국어 설치 가이드](docs/SETUP.md).

## Repository guide

<p align="center">
  <img src="docs/repository.svg" alt="Repository guide" width="660">
</p>

<p align="center">
  <a href="kfslam">kfslam</a> · <a href="configs">configs</a> · <a href="scripts">scripts</a> · <a href="tests">tests</a> · <a href="results">results</a> · <a href="docs">docs</a> · <a href="docs/method.md">Design choices</a> · <a href="docs/figures">18 figures</a> · <a href="docs/experiments.md">full experiment notes</a>
</p>

<details><summary>Text version</summary>

- [kfslam](kfslam) · [configs](configs) · Tracking, mapping, evaluation and defaults
- [scripts](scripts) · [tests](tests) · Data preparation, experiments and CPU checks
- [results](results) · Per-run CSVs, aggregate tables and timing JSON
- [docs](docs) · [Design choices](docs/method.md), [18 figures](docs/figures) and [full experiment notes](docs/experiments.md)

</details>

## Reference and scope

V. Piedade, L. Manam, M. Yamazaki and P. Miraldo. *Revisiting Monocular SLAM with Spatio-Temporal Scene Modeling*. CVPR 2026. [Original implementation](https://github.com/slam-mer/slam-mer)

These measurements describe this independent, sequential implementation. Focal estimation and the optional pose graph are simplified. See the [implementation notes](docs/method.md) before comparing systems.

The project code uses the [MIT license](LICENSE). External datasets, [LightGlue](https://github.com/cvg/LightGlue) and [MASt3R](https://github.com/naver/mast3r) retain their own terms. Model weights are excluded.
