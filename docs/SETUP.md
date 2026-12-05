# 설치와 추천 실험

이 문서를 따라 하면 [experiments.md](experiments.md)의 실험을 직접 돌려 볼 수 있습니다. 전부 다시 돌리려면 GPU에서 하루가 걸리므로, 노벨티 하나를 직접 확인하는 **추천 실험**을 짧은 것부터 골라 두었습니다.

| 단계 | 필요한 것 | 걸리는 시간 (RTX 4070 Laptop 기준) |
|---|---|---|
| [1.1 동작 확인](#11-동작-확인-cpu-2분) | CPU | 2분 |
| [추천 실험 1~5](#4-추천-실험) | NVIDIA GPU (8 GB 이상), 디스크 약 6 GB | 준비 30분 + 실험마다 10분 안팎 |
| [전체 재현](#5-전체-재현) | 같음, 디스크 약 12 GB | 약 10시간 |

---

## 1. 설치

확인한 환경: Ubuntu, Python 3.10, PyTorch 2.5.1 + CUDA 12.1, NVIDIA 드라이버 530 이상.

```bash
git clone https://github.com/hongzzang-Lab/keyframe-slam.git mini-kfslam && cd mini-kfslam
conda create -n kfslam python=3.10 -y && conda activate kfslam
pip install -r requirements.txt                      # numpy, scipy, opencv, matplotlib, pytest
```

GPU 실험(ALIKED 특징점, MASt3R depth)에는 아래도 필요합니다.

```bash
pip install torch==2.5.1 torchvision==0.20.1 --index-url https://download.pytorch.org/whl/cu121
pip install git+https://github.com/cvg/LightGlue.git  # ALIKED
git clone --recursive https://github.com/naver/mast3r ../mast3r
pip install -r ../mast3r/requirements.txt -r ../mast3r/dust3r/requirements.txt
export PYTHONPATH=$PWD/../mast3r:$PWD/../mast3r/dust3r:$PYTHONPATH   # 새 터미널마다
```

- MASt3R 가중치(약 2.6 GB)는 처음 쓸 때 Hugging Face에서 자동으로 받습니다. 라이선스가 **CC BY-NC-SA 4.0(비상업)**입니다.
- `cannot find cuda-compiled version of RoPE2D` 경고는 무시해도 됩니다(조금 느릴 뿐 결과는 같습니다).
- Habitat-Sim 환경과는 numpy 버전이 충돌하므로 같은 환경에 섞지 마세요.

## 1.1 동작 확인 (CPU, 2분)

```bash
python -m pytest -q                                   # 8 passed
python scripts/make_synthetic_tum.py --out data/synthetic_room --frames 300 --laps 2
python scripts/run.py --seq data/synthetic_room --features orb --depth gt --out out/synthetic
cat out/synthetic/summary.json
```

## 2. 데이터 (TUM RGB-D)

```bash
bash scripts/get_tum.sh xyz room     # 추천 실험에 필요한 두 개 (약 1.2 GB)
bash scripts/get_tum.sh              # 문서의 5개 전부: desk room plant teddy xyz (약 3.2 GB)
```

`data/tum/fr1_<이름>/` 아래에 `rgb/`, `depth/`, `rgb.txt`, `groundtruth.txt`가 생깁니다.

## 3. 캐시 만들기 (GPU)

ablation은 같은 시퀀스를 수십 번 돌리므로, 특징점과 MASt3R 출력을 프레임마다 한 번만 계산해 `out/cache/`에 저장합니다. 이후 실행은 CPU만 쓰고 병렬로 돕니다. **MASt3R 작업은 GPU에서 한 번에 하나만** 돌리세요(8 GB에서는 두 개가 들어가지 않습니다).

```bash
python scripts/precache.py --what feat   --seqs fr1_xyz fr1_room   # 수 분
python scripts/precache.py --what mast3r --seqs fr1_xyz fr1_room   # 약 25분
```

캐시 용량은 시퀀스 하나에 약 0.6~1.4 GB입니다. 시퀀스와 캐시는 타임스탬프로 맞추므로 지우고 다시 만들어도 됩니다.

---

## 4. 추천 실험

각 실험은 **변형 하나만 바꾸고** 나머지는 논문 설정(`configs/default.yaml`)으로 둡니다. CPU 실험 시간은 12개 병렬 실행(`--workers 12`) 기준입니다. 결과는 `--out` 폴더 아래 `<depth>/<실험>/table.md`(요약표)와 `runs.csv`(실행별 지표)에 쌓입니다. 아래 "기대 결과"는 이 레포에서 seed 3개로 얻은 값입니다. seed 하나만 돌리면 fr1_room에서 ATE가 ±0.1 m까지 흔들리니, 숫자 하나보다 **방향**을 보세요.

표에서 볼 열:
- `ate_all`: 추적한 프레임의 궤적 오차(m). **`lost_pct`(추적 실패 비율)와 함께** 봐야 합니다.
- `old100`: inlier 지도점 중 100프레임 넘게 된 점의 비율. 옛 지도를 다시 쓰고 있는지를 보여 줍니다.
- `ms_match`: 매칭 시간. 후보 지도점 수에 비례합니다.

### 추천 1. 키프레임에서만 depth를 쓰는 이유 (가장 추천, 약 10분)

논문의 첫 번째 아이디어입니다. MASt3R를 키프레임에서만 돌릴 때와 매 프레임 돌릴 때의 속도를 캐시 없이 측정합니다.

```bash
python scripts/timing.py --seq fr1_xyz --frames 400 --out out/my_timing
cat out/my_timing/fr1_xyz.json
```

**기대 결과 (fr1_xyz)**

| 설정 | 키프레임 | 순차 FPS | ATE (m) |
|---|---|---|---|
| 키프레임에서만 depth | 9 | 7.4 | 0.021 |
| 매 프레임 depth | 400 | 1.1 | 0.022 |

ATE가 비슷한 조건에서 6.7배 빠릅니다. 매 프레임 depth를 쓰면 지도점이 계속 쌓여 매칭도 12 → 142 ms로 느려집니다. depth 호출만 아끼는 것이 아니라 **지도를 작게 유지하는** 효과도 있습니다(experiments.md 3절, 6절).

### 추천 2. 공간 쿼리가 옛 지도를 다시 찾는다 (약 10분, CPU)

시간 버퍼(최근 B개 키프레임)만 쓸 때와 공간 쿼리(보이는 3D 셀)만 쓸 때를 비교합니다. 방을 한 바퀴 도는 fr1_room에서 차이가 가장 잘 보입니다.

```bash
python scripts/ablate.py --exp query --depth gt --seqs fr1_room --seeds 0 --out out/my_abl
cat out/my_abl/gt/query/table.md
```

**기대 결과 (fr1_room, GT depth)**

| 변형 | ATE (m) | old100 | 매칭 (ms) |
|---|---|---|---|
| T B=1 | 0.22 | 0% | 2 |
| T B=100 | 0.23 | 3% | 18 |
| T B=1000 | 0.17 | 16% | 131 |
| S 32cm | 0.16 | 16% | 35 |
| T+S (논문) | 0.17 | 17% | 44 |

ATE는 `old100`을 따라갑니다. 공간 쿼리는 시간 버퍼를 1000으로 늘린 것과 같은 정확도를 매칭 비용 1/4로 얻습니다.

### 추천 3. 미보정 모드에서 초점거리가 관측되지 않는다 (약 7분, CPU)

초점거리 초깃값 f0만 바꿔서 돌립니다(실제 값은 525).

```bash
python scripts/ablate.py --exp focal --depth gt --seqs fr1_room --seeds 0 --out out/my_abl
cat out/my_abl/gt/focal/table.md
```

**기대 결과 (fr1_room, GT depth)**: f0=525일 때 ATE 0.15 m, f0=400일 때 0.42 m, f0=800일 때 0.31 m입니다. 추정 초점거리가 참값으로 돌아오지 않고 **초깃값을 따라갑니다**. depth를 K(f0)로 역투영해 지도를 만들기 때문에 f0가 틀려도 지도와 영상이 서로 맞아 버리기 때문입니다(experiments.md 5절).

### 추천 4. median 스케일 정렬이 MASt3R 스케일 흔들림을 쌓는다 (약 7분, CPU)

```bash
python scripts/ablate.py --exp scale --depth mast3r --seqs fr1_room --seeds 0 --out out/my_abl
cat out/my_abl/mast3r/scale/table.md
```

**기대 결과 (fr1_room, MASt3R depth)**

| 변형 | ATE (m) |
|---|---|
| median (논문) | 0.34 |
| none (s=1) | 0.27 |
| damp 0.5 | 0.24 |
| clamp 1.25 | 0.23 |

키프레임마다 다시 계산한 스케일을 그대로 곱하면 오차가 random walk처럼 누적됩니다. 보정 폭을 ±25%로 제한하는 것이 가장 좋았습니다(experiments.md 4절).

### 추천 5. confidence 필터: ATE와 lost는 같이 봐야 한다 (약 7분, CPU)

```bash
python scripts/ablate.py --exp conf --depth mast3r --seqs fr1_room --seeds 0 --out out/my_abl
cat out/my_abl/mast3r/conf/table.md
```

**기대 결과 (fr1_room)**: 기준이 엄격할수록 ATE가 0.29 → 0.06 m로 좋아지지만, 추적 실패 비율이 10% → 74%로 늘어납니다. ATE는 추적에 성공한 프레임만 세기 때문입니다.

### 넣지 않은 것

- **키프레임 규칙 3개 조합(`--exp kfrules`)**: 조합 간 차이가 seed 흔들림 수준이라 짧게 돌려서는 결론이 나지 않습니다. 전체 재현에서만 돌려 보세요.
- **fr1_xyz로 ablation**: 카메라가 거의 한 자리에서 움직여 대부분의 변형이 ATE 0.02 m 안팎으로 같게 나옵니다. 차이를 보려면 fr1_room을 쓰세요.

### 그림 그리기

```bash
python scripts/plots.py --depth gt mast3r --abl out/my_abl --fig out/my_figures
```

돌린 실험의 그림만 그려집니다. 기본값으로 실행하면 레포의 `docs/figures/`를 덮어쓰므로 `--fig`를 꼭 지정하세요.

---

## 5. 전체 재현

experiments.md의 840회(5개 시퀀스 × seed 3개)입니다. ablation은 기본 12개 프로세스로 병렬 실행되며(`--workers`), 이미 끝난 실행은 건너뛰므로 중간에 끊어도 다시 실행하면 이어서 돕니다.

```bash
bash scripts/get_tum.sh
python scripts/precache.py --what feat   --seqs fr1_desk fr1_room fr1_plant fr1_teddy fr1_xyz
python scripts/precache.py --what mast3r --seqs fr1_desk fr1_room fr1_plant fr1_teddy fr1_xyz   # 약 1시간 10분
python scripts/ablate.py --depth gt     --exp query kfrules kfdepth scale focal                 # 약 4시간
python scripts/ablate.py --depth mast3r --exp query kfrules kfdepth scale conf focal            # 약 4시간
for s in fr1_desk fr1_room fr1_xyz; do python scripts/timing.py --seq $s; done
python scripts/plots.py
```

## 문제 해결

| 증상 | 해결 |
|---|---|
| `ModuleNotFoundError: mast3r` | `PYTHONPATH`에 `mast3r`와 `mast3r/dust3r`를 넣었는지 확인 |
| CUDA out of memory | MASt3R를 쓰는 작업(precache mast3r, timing)이 두 개 이상 돌고 있지 않은지 확인 |
| ablation 결과가 이전과 똑같음 | 같은 `--out`에 이미 결과가 있으면 건너뜁니다. 폴더를 바꾸거나 지우세요 |
| 실행마다 숫자가 조금씩 다름 | 정상입니다. RANSAC 무작위성 때문이며 `--seeds`로 고정합니다 |
