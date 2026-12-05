# Habitat 녹화 스크립트 자리

노트북의 `~/slam_ws/habitat_to_tum_v2.py`(텀프 때 직접 만든 스크립트)를 이 폴더에 복사하세요.
출력이 이미 TUM 형식(rgb/, depth/, rgb.txt, depth.txt, groundtruth.txt, depth ×5000)이라 그대로 쓸 수 있습니다.

확인할 것
- 해상도 640×480, hfov 62.7266° → fx = fy = 525 (configs/default.yaml과 일치)
- depth는 z-depth(m) × 5000을 uint16 PNG로 저장
- Habitat 전용 conda 환경(numpy 1.x)에서 실행하고, SLAM은 kfslam 환경에서 실행

```bash
~/miniconda3/envs/habitat/bin/python scripts/habitat/habitat_to_tum_v2.py --start 1.96,0.21,14.94 ...   # 기존 옵션 그대로
conda activate kfslam
python scripts/run.py --seq data/habitat_castle --features aliked --depth gt --out out/castle_gt
```
