# Reproduce the experiments

[Results](../results) · [Detailed Korean instructions](SETUP.md)

## CPU check

Run from a fresh shell with Conda installed. The synthetic room uses ORB and known depth.

```bash
git clone https://github.com/hongzzang-Lab/keyframe-slam.git mini-kfslam && cd mini-kfslam
conda create -n kfslam python=3.10 -y && conda activate kfslam
pip install -r requirements.txt
python -m pytest -q
python scripts/make_synthetic_tum.py --out data/synthetic_room --frames 300 --laps 2
python scripts/run.py --seq data/synthetic_room --features orb --depth gt --out out/synthetic
```

## GPU setup

The reference environment used Ubuntu, Python 3.10, CUDA 12.1 and an RTX 4070 Laptop GPU with 8 GB of VRAM. Review upstream weight terms before downloading. Repeat the export in each new shell from the repository root.

```bash
pip install torch==2.5.1 torchvision==0.20.1 --index-url https://download.pytorch.org/whl/cu121
pip install git+https://github.com/cvg/LightGlue.git
git clone --recursive https://github.com/naver/mast3r ../mast3r
pip install -r ../mast3r/requirements.txt -r ../mast3r/dust3r/requirements.txt
export PYTHONPATH=$PWD/../mast3r:$PWD/../mast3r/dust3r:$PYTHONPATH
```

## Prepare two sequences

Run the cache jobs sequentially. The first model download and preprocessing add setup time. Timing runs use live inference. Cached sweeps can run on CPU.

```bash
bash scripts/get_tum.sh xyz room
python scripts/precache.py --what feat   --seqs fr1_xyz fr1_room
python scripts/precache.py --what mast3r --seqs fr1_xyz fr1_room
```

### Measure throughput and compare sequential FPS with ATE

```bash
python scripts/timing.py --seq fr1_xyz --frames 400 --out out/my_timing
```

### Compare map size, candidate count and error

```bash
python scripts/ablate.py --exp query --depth gt --seqs fr1_room --seeds 0 --out out/my_abl
```

### Change the initial focal length and inspect the estimate

```bash
python scripts/ablate.py --exp focal --depth gt --seqs fr1_room --seeds 0 --out out/my_abl
```

### Compare median and bounded scale updates

```bash
python scripts/ablate.py --exp scale --depth mast3r --seqs fr1_room --seeds 0 --out out/my_abl
```

### Read tracking loss alongside trajectory error

```bash
python scripts/ablate.py --exp conf --depth mast3r --seqs fr1_room --seeds 0 --out out/my_abl
```

## Full sweep

Allow roughly ten hours on the reference machine plus downloads. Use a fresh output directory if you have earlier runs. The plotter needs per-frame logs for timeline and map figures. The checked-in tables stay under results/.

```bash
bash scripts/get_tum.sh
python scripts/precache.py --what feat   --seqs fr1_desk fr1_room fr1_plant fr1_teddy fr1_xyz
python scripts/precache.py --what mast3r --seqs fr1_desk fr1_room fr1_plant fr1_teddy fr1_xyz
python scripts/ablate.py --depth gt     --exp query kfrules kfdepth scale focal
python scripts/ablate.py --depth mast3r --exp query kfrules kfdepth scale conf focal
python scripts/plots.py
```
